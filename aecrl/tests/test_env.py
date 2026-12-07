# -*- coding: utf-8 -*-
"""Smoke / unit tests (no pytest needed):  python -m tests.test_env
Covers: reward decomposition, masks, termination, E15 return == J, random-policy return == analytic value,
tabular Q-learning == enumerated optimum (K=2, 50 clips, one-hot clip) [02 p.23], featurizer whitelist and
train-only fitting, GAE identities, NN forward/backward/update, replay buffer + masked DDQN target,
rule-flag consistency, sealed test split, transition dataset consistency.
"""
import functools
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl import cpu_guard  # noqa: E402,F401  (must precede torch use; see rl/cpu_guard.py)
import torch  # noqa: E402
from rl import baselines as BL  # noqa: E402
from rl.buffers import ReplayBuffer, RolloutBuffer  # noqa: E402
from rl.data import DEP, Table, macro_metrics, reward_matrix  # noqa: E402
from rl.env import BanditEnv, CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate, evaluate_split  # noqa: E402
from rl.featurize import Featurizer, check_whitelist  # noqa: E402
from rl.dp_plugin import DPPlugIn  # noqa: E402
from rl.nets import ActorCritic, MLP, masked_dist, masked_max, normalized_entropy  # noqa: E402

torch.set_num_threads(2)
PASS = []


def ok(name, cond, detail=""):
    assert cond, "FAIL %s %s" % (name, detail)
    PASS.append(name)
    print("PASS %-58s %s" % (name, detail))


def exact_random_value(R, C, cols, i, B, mu):
    K = len(cols)

    @functools.lru_cache(None)
    def V(S, b):
        vals = [R[i, 0]] + [R[i, cols[k]] for k in range(K) if S >> k & 1]
        if b > 0:
            vals += [-mu * C[i, cols[k]] + V(S | 1 << k, b - 1) for k in range(K) if not S >> k & 1]
        return float(np.mean(vals))
    return V(0, B)


def exact_opt_value(R, C, cols, i, B, mu):
    """Enumerated optimum when the clip is known: best over 'submit identity' and 'execute set S, submit
    best in S' = max_j (R_ij - mu c_ij) with |S|=1 (executing more never helps when i is known)."""
    return max([R[i, 0]] + [R[i, c] - mu * C[i, c] for c in cols]) if B > 0 else R[i, 0]


def main():
    t0 = time.time()
    tab = Table()
    dev = tab.idx(tab.split_ids("dev"))
    tr0 = tab.idx(tab.split_ids("outer_train", 0)); te0 = tab.idx(tab.split_ids("outer_test", 0))

    # 1. reward decomposition
    for kind in ("maj", "soft"):
        for w, beta in ((0.5, 0.0), (0.7, 0.0), (0.5, 0.5)):
            R, rmax = reward_matrix(tab, tr0, kind=kind, w=w, beta=beta)
            IF = tab.IF if kind == "maj" else tab.IF_soft; CR = tab.CR if kind == "maj" else tab.CR_soft
            for c in range(tab.A):
                target = w * np.nanmean(IF[tr0, c]) + (1 - w) * np.nanmean(CR[tr0, c]) + beta * tab.EM[tr0, c].mean()
                assert abs(R[tr0, c].mean() - target) < 1e-12
            assert R.max() <= rmax + 1e-12
    ok("reward: (1/N) sum R_ij == J_j (maj/soft x 3 (w,beta), 9 arms)", True)
    R, rmax = reward_matrix(tab, dev, "maj")
    m = macro_metrics(tab, dev, np.full(len(dev), tab.arms.index("E15")))
    ok("reward: dev E15 macro J via R", abs(100 * R[dev, 1].mean() - m["J"]) < 1e-9, "J=%.3f R_max=%.4f" % (m["J"], rmax))

    # featurizer
    feat, Rs, _ = build_fold(tab, 0, DEP)
    ok("featurizer: whitelist assert passes", True, "dx=%d dphi=%d obs=%d" % (feat.dx, feat.dphi, feat.obs_dim))
    ok("featurizer: standardised on train rows only", np.allclose(feat.X[tr0].mean(0), 0, atol=1e-4)
       and not np.allclose(feat.X[te0].mean(0), 0, atol=1e-4))
    try:
        check_whitelist(["svd_00", "meta_complexity"], [])
        ok("featurizer: forbidden column rejected", False)
    except AssertionError:
        ok("featurizer: forbidden column rejected", True)
    names = feat.obs_names()
    ok("featurizer: obs names length == obs_dim", len(names) == feat.obs_dim)

    # 2. env masks / termination
    mu = 0.5 * tab.mu_star
    for B in (0, 1, 2, 3):
        env = CascadeEnv(tab, feat, tab.split_ids("outer_test", 0), DEP, B, mu, Rs, seed=1)
        rng = np.random.RandomState(B)
        for ep in range(300):
            obs, info = env.reset()
            assert obs.shape == (feat.obs_dim,) and np.isfinite(obs).all()
            steps = 0
            while True:
                mask = env.action_mask()
                assert mask[env.K], "SUBMIT_0 must always be valid"
                assert (mask[env.K + 1:] == env.m).all()
                if env.b == 0:
                    assert not mask[:env.K].any()
                a = rng.choice(np.flatnonzero(mask))
                obs, r, done, info = env.step(a); steps += 1
                if done:
                    break
            assert steps <= B + 1 and info["truncated"] is False
        try:
            env.reset(); env.step(env.K + 1)          # SUBMIT_E15 before CALL_E15
            bad = False
        except AssertionError:
            bad = True
        assert bad
    ok("env: masks, SUBMIT_0 always, b=0 blocks CALL, H<=B+1, invalid action raises", True)

    # 3. E15 agent return == official J at mu=0 (maj reward with eval-set constants)
    Rm, _ = reward_matrix(tab, te0, "maj")
    env = CascadeEnv(tab, feat, tab.split_ids("outer_test", 0), DEP, 3, 0.0, Rm)
    res, _ = evaluate(BL.AlwaysArm(0, 3, "E15"), env)
    ok("env: E15 return == official J (mu=0, maj)", abs(100 * res["ret"] - res["J"]) < 1e-9, "J=%.3f" % res["J"])
    env = CascadeEnv(tab, feat, tab.split_ids("outer_test", 0), DEP, 3, mu, Rm)
    res, _ = evaluate(BL.AlwaysArm(0, 3, "E15"), env)
    ok("env: E15 return == J - mu*cost (mu=0.5mu*)", abs(100 * res["ret"] - res["J_mu"]) < 1e-9,
       "J_mu=%.3f cost=%.3f" % (res["J_mu"], res["cost_min"]))

    # 4. random policy: analytic expected return vs Monte Carlo
    C = tab.cost["tool"]; cols = tab.arm_cols(DEP)
    for B, mu_ in ((3, 0.0), (3, mu), (1, tab.mu_star), (2, mu)):
        env = CascadeEnv(tab, feat, tab.split_ids("outer_test", 0), DEP, B, mu_, Rs, seed=7)
        exact = np.mean([exact_random_value(Rs, C, cols, i, B, mu_) for i in env.rows])
        pol = BL.RandomPolicy(seed=11); rets = []
        for ep in range(40000):
            obs, info = env.reset(); G = 0.0
            while True:
                obs, r, done, info = env.step(pol.act(obs, env.action_mask(), info)); G += r
                if done:
                    break
            rets.append(G)
        se = np.std(rets) / np.sqrt(len(rets))
        ok("random: MC return == analytic (B=%d, mu=%.3f)" % (B, mu_), abs(np.mean(rets) - exact) < 4 * se,
           "MC %.4f exact %.4f (4SE %.4f)" % (np.mean(rets), exact, 4 * se))

    # 5. tabular Q-learning converges to enumerated optimum (K=2, 50 clips, clip one-hot state)
    arms2 = ("E15", "E12"); cols2 = tab.arm_cols(arms2)
    rows50 = tr0[:50]; Kq = 2; B = 2; mu_ = 0.5 * tab.mu_star
    Q = {}
    rng = np.random.RandomState(0)
    def acts(S, b):
        return [k for k in range(Kq) if not S >> k & 1 and b > 0] + [Kq] + [Kq + 1 + k for k in range(Kq) if S >> k & 1]
    for ep in range(60000):
        i = rows50[rng.randint(50)]; S, b = 0, B
        eps = max(0.2, 1 - ep / 30000); alpha = 0.5
        while True:
            A_ = acts(S, b)
            a = A_[rng.randint(len(A_))] if rng.rand() < eps else max(A_, key=lambda x: Q.get((i, S, b, x), 0.0))
            if a < Kq:
                r = -mu_ * C[i, cols2[a]]; S2, b2 = S | 1 << a, b - 1
                target = r + max(Q.get((i, S2, b2, x), 0.0) for x in acts(S2, b2))
                Q[(i, S, b, a)] = Q.get((i, S, b, a), 0.0) + alpha * (target - Q.get((i, S, b, a), 0.0))
                S, b = S2, b2
            else:
                j = 0 if a == Kq else cols2[a - Kq - 1]
                Q[(i, S, b, a)] = Q.get((i, S, b, a), 0.0) + alpha * (Rs[i, j] - Q.get((i, S, b, a), 0.0))
                break
    greedy, opt = [], []
    for i in rows50:
        S, b, G = 0, B, 0.0
        while True:
            a = max(acts(S, b), key=lambda x: Q.get((i, S, b, x), 0.0))
            if a < Kq:
                G -= mu_ * C[i, cols2[a]]; S, b = S | 1 << a, b - 1
            else:
                G += Rs[i, 0 if a == Kq else cols2[a - Kq - 1]]; break
        greedy.append(G); opt.append(exact_opt_value(Rs, C, cols2, i, B, mu_))
    gap = np.abs(np.array(greedy) - np.array(opt))
    ok("tabular Q-learning == enumerated optimum (K=2, 50 clips)", gap.max() < 1e-6,
       "mean greedy %.5f opt %.5f, exact %d/50, max gap %.2e" % (np.mean(greedy), np.mean(opt), (gap < 1e-9).sum(), gap.max()))
    # oracle baseline attains the same enumerated optimum through the env
    feat2, Rs2, _ = build_fold(tab, 0, arms2)
    env2 = CascadeEnv(tab, feat2, [tab.ids[i] for i in rows50], arms2, B, mu_, Rs)
    res, rec = evaluate(BL.OracleOne(Rs, cols2, C, mu_), env2)
    # DP plug-in with the true reward (lookup) == enumerated optimum [MDP v2 transition unit check]
    for B_, mm in ((3, 0.5), (2, 0.25), (1, 1.0)):
        mu_ = mm * tab.mu_star; C_ = tab.cost["tool"]; cols_ = feat.arm_cols
        dp = DPPlugIn(tab, feat, Rs, C_, mu_, B_, tr0, specs=("lookup",))
        r_, _ = evaluate(dp, CascadeEnv(tab, feat, tab.split_ids("outer_train", 0), DEP, B_, mu_, Rs))
        opt_ = np.mean([max([Rs[i, 0]] + [Rs[i, c] - mu_ * C_[i, c] for c in cols_]) for i in tr0])
        assert abs(r_["ret"] - opt_) < 1e-9, (B_, r_["ret"], opt_)
    ok("DP plug-in (true reward) == enumerated optimum (B=1,2,3)", True)
    ok("oracle_one return == enumerated optimum", abs(np.mean(rec["ret"]) - np.mean(opt)) < 1e-9)

    # 6. GAE identities
    rb = RolloutBuffer(6, 3, 5)
    rew = [-0.1, -0.2, 1.0, -0.1, 0.7, 0.3]; dn = [0, 0, 1, 0, 1, 1]; vv = [0.4, 0.5, 0.6, 0.2, 0.1, 0.3]
    for k in range(6):
        rb.add(np.zeros(3), np.ones(5, bool), 0, 0.0, vv[k], rew[k], dn[k])
    adv1, _ = rb.compute(gamma=1.0, lam=1.0); G = rb.reward_to_go()
    ok("GAE lam=1 == reward-to-go - V", np.allclose(adv1, G - np.array(vv), atol=1e-6))
    adv0, _ = rb.compute(gamma=1.0, lam=0.0)
    td = [rew[t] + (1 - dn[t]) * (vv[t + 1] if t < 5 else 0) - vv[t] for t in range(6)]
    ok("GAE lam=0 == TD error", np.allclose(adv0, td, atol=1e-6))

    # 7. NN forward / backward / update with masks
    torch.manual_seed(0)
    env = CascadeEnv(tab, feat, tab.split_ids("outer_train", 0), DEP, 3, mu, Rs, seed=3)
    ac = ActorCritic(feat.obs_dim, env.n_actions)
    S_, M_, A_, G_ = [], [], [], []
    for ep in range(64):
        obs, info = env.reset(); traj = []
        while True:
            mask = env.action_mask(); a, lp, v = ac.act(obs, mask)
            assert mask[a]
            obs2, r, done, info = env.step(a); traj.append((obs, mask, a, r)); obs = obs2
            if done:
                break
        g = 0.0
        for (o, mk, a, r) in reversed(traj):
            g += r; S_.append(o); M_.append(mk); A_.append(a); G_.append(g)
    s = torch.tensor(np.array(S_)); mk = torch.tensor(np.array(M_)); a = torch.tensor(A_); g = torch.tensor(G_, dtype=torch.float32)
    d, v = ac(s, mk)
    ok("nets: invalid actions get zero probability", float(d.probs[~mk].max()) < 1e-12)
    ne = normalized_entropy(d, mk)
    ok("nets: normalised entropy in [0,1]", bool(((ne >= -1e-6) & (ne <= 1 + 1e-6)).all()), "mean %.3f" % float(ne.mean()))
    opt_ = torch.optim.Adam(ac.parameters(), lr=1e-3, weight_decay=1e-4)
    before = [p.detach().clone() for p in ac.parameters()]
    loss = -(d.log_prob(a) * (g - v.detach())).mean() + 0.5 * ((v - g) ** 2).mean() - 0.01 * d.entropy().mean()
    opt_.zero_grad(); loss.backward()
    grads = [p.grad for p in ac.parameters()]
    ok("nets: backward gives finite non-zero grads", all(gr is not None and torch.isfinite(gr).all() for gr in grads)
       and sum(float(gr.abs().sum()) for gr in grads) > 0)
    opt_.step()
    ok("nets: optimizer step changes every parameter tensor", all(not torch.equal(b0, p) for b0, p in zip(before, ac.parameters())))
    # REINFORCE-baseline loss decreases on a fixed batch after a few steps
    l0 = None
    for it in range(30):
        d, v = ac(s, mk)
        loss = -(d.log_prob(a) * (g - v.detach())).mean() + 0.5 * ((v - g) ** 2).mean()
        if l0 is None:
            l0 = float(((v - g) ** 2).mean())
        opt_.zero_grad(); loss.backward(); opt_.step()
    ok("nets: critic MSE decreases on fixed batch", float(((ac(s, mk)[1] - g) ** 2).mean()) < l0)

    # 8. replay buffer + masked Double-DQN target
    rb = ReplayBuffer(5000, feat.obs_dim, env.n_actions, seed=0)
    for ep in range(500):
        obs, info = env.reset()
        while True:
            mask = env.action_mask(); a_ = np.random.choice(np.flatnonzero(mask))
            obs2, r, done, info = env.step(a_)
            rb.add(obs, a_, r, obs2, float(done), mask, env.action_mask() if not done else np.zeros_like(mask))
            obs = obs2
            if done:
                break
    batch = rb.sample(128)
    q, qt = MLP(feat.obs_dim, env.n_actions), MLP(feat.obs_dim, env.n_actions)
    with torch.no_grad():
        m2 = batch["m2"].clone(); m2[batch["d"] > 0] = True          # terminal rows: value is zeroed by (1-d)
        a_star = q(batch["s2"]).masked_fill(~m2, -1e9).argmax(-1)
        assert bool(m2.gather(1, a_star[:, None]).all())
        y = batch["r"] + (1 - batch["d"]) * qt(batch["s2"]).gather(1, a_star[:, None]).squeeze(1)
    ok("replay: sample shapes + masked argmax picks valid next action", batch["s"].shape == (128, feat.obs_dim)
       and torch.isfinite(y).all() and len(rb) > 0, "len=%d" % len(rb))
    mx = masked_max(q(batch["s"]), batch["m"]).values
    ok("nets: masked max finite", bool(torch.isfinite(mx).all()))

    # 9. bandit env
    benv = BanditEnv(tab, feat, tab.split_ids("outer_test", 0), DEP, Rs, feedback="full")
    ctx, info = benv.reset(); _, r, done, info = benv.step(1)
    ok("bandit env: full feedback reveals K+1 rewards", done and len(info["all_rewards"]) == 4 and ctx.shape == (benv.ctx_dim,))

    # 10. rule flag consistency with the table
    pol = BL.RuleCascade(0, 3, tab.phi_names)
    flags = [BL.rule_flag(tab.phi[i, cols[0]], tab.phi_names) for i in range(tab.N)]
    ok("rule cascade flag == build_table rule_flag (E15)", np.array_equal(np.array(flags, float), tab.rule_flag[:, cols[0]]),
       "flagged %d" % int(np.sum(flags)))

    # 11. sealed test split. Point FREEZE at a missing file so this check never reads RL-test, even after
    #     the real FREEZE.json exists (before 2026-12-07 19:30 it evaluated identity on test once FREEZE existed).
    import rl.evaluate as EV
    real_freeze, EV.FREEZE = EV.FREEZE, os.path.join(os.path.dirname(EV.FREEZE), "__no_such_freeze__.json")
    try:
        evaluate_split(lambda c: BL.IdentityPolicy(c["K"]), tab, "test")
        sealed = False
    except PermissionError:
        sealed = True
    finally:
        EV.FREEZE = real_freeze
    ok("evaluate: split='test' refused without FREEZE.json", sealed)

    # 12. transition dataset
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "transitions_K3.npz")
    if os.path.exists(p):
        T = np.load(p)
        sub = T["done"] == 1
        Rm_all, _ = reward_matrix(tab, dev, "maj")
        # replaying the dataset's logged trajectories of E15 on dev reproduces E15 J on dev
        lg = (T["logged"] == 1) & sub & (T["arm_col"] == cols[0]) & (T["split"] >= 0)
        ok("dataset: logged E15 submits on dev reproduce J", abs(100 * Rm_all[T["row"][lg], cols[0]].mean()
                                                                 - macro_metrics(tab, dev, np.full(len(dev), cols[0]))["J"]) < 1e-9,
           "%d transitions" % len(T["row"]))
        ok("dataset: no test500-overlap rows, test rows labelled -1", set(np.unique(T["split"])) <= {-1, 0, 1, 2, 3, 4}
           and (T["split"] == -1).sum() == 300 * 32)
    ok("cpu_guard: no /dev/nvidia* fd opened by this process", cpu_guard.nvidia_fds() == [])
    print("\nALL %d CHECKS PASSED in %.1fs" % (len(PASS), time.time() - t0))


if __name__ == "__main__":
    main()
