# -*- coding: utf-8 -*-
"""Unit checks for the masked Double DQN.
1. masked Double-DQN target == hand computation (online argmax over A(s'), target-net evaluation) [06 p.37-38]
2. invalid next action with the largest Q is never selected; terminal -> y = r                    [06 p.15]
3. vanilla target == masked max of target net (ablation path)
4. checkpoint save -> load reproduces Q-values, optimizer state and update counter exactly
5. learning check: clip one-hot state (K=2, B=2, 50 clips, mu=0.5mu*) -> greedy return reaches the
   enumerated optimum (same check the shared tests run for tabular Q-learning [02 p.23])
"""
import os
import sys
import tempfile

ALG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/aecrl")); sys.path.insert(0, ALG)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from rl import cpu_guard  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.buffers import ReplayBuffer  # noqa: E402
from rl.data import Table  # noqa: E402
from rl.evaluate import build_fold  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from ddqn import DDQN  # noqa: E402

torch.set_num_threads(1)


def ok(name, cond, detail=""):
    assert cond, "FAIL %s %s" % (name, detail)
    print("PASS %-60s %s" % (name, detail))


def main():
    # 1-3 target
    ag = DDQN(4, 5, (8,), seed=0)
    s2 = torch.randn(6, 4)
    with torch.no_grad():
        q_on, q_t = ag.q(s2), ag.q_targ(s2)
        for p in ag.q_targ.parameters():        # make target != online so selection/evaluation differ
            p.add_(0.3 * torch.randn_like(p))
        q_t = ag.q_targ(s2)
    m2 = torch.ones(6, 5, dtype=torch.bool)
    best_on = q_on.argmax(-1)
    m2[torch.arange(6), best_on] = False        # forbid the unmasked online argmax
    d = torch.tensor([0, 0, 0, 0, 0, 1.0]); r = torch.arange(6).float() * 0.1
    m2[5] = False                               # terminal: env returns an all-False mask
    b = dict(s2=s2, m2=m2, d=d, r=r)
    y = ag.target(b)
    man = []
    for n in range(6):
        if d[n] > 0:
            man.append(float(r[n])); continue
        valid = torch.nonzero(m2[n]).flatten()
        a_star = valid[q_on[n, valid].argmax()]
        assert a_star != best_on[n]
        man.append(float(r[n] + q_t[n, a_star]))
    ok("masked Double-DQN target == hand computation", np.allclose(y.numpy(), man, atol=1e-6))
    ok("terminal transition: y = r", abs(float(y[5]) - 0.5) < 1e-7)
    ag.double = False
    yv = ag.target(b)
    man_v = [float(r[n]) if d[n] > 0 else float(r[n] + q_t[n][m2[n]].max()) for n in range(6)]
    ok("vanilla DQN target == masked max of target net", np.allclose(yv.numpy(), man_v, atol=1e-6))
    ag.double = True
    # 4 checkpoint
    buf = ReplayBuffer(100, 4, 5)
    for _ in range(64):
        m = np.ones(5, bool)
        buf.add(np.random.randn(4), np.random.randint(5), np.random.rand(), np.random.randn(4), 0.0, m, m)
    for _ in range(7):
        ag.update(buf.sample(32))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x.pt"); ag.save(p)
        ag2 = DDQN.load(p)
    x = torch.randn(10, 4)
    same = torch.equal(ag.q(x), ag2.q(x)) and torch.equal(ag.q_targ(x), ag2.q_targ(x)) and ag2.n_updates == 7
    st1, st2 = ag.opt.state_dict()["state"], ag2.opt.state_dict()["state"]
    same_opt = all(torch.equal(st1[k]["exp_avg"], st2[k]["exp_avg"]) for k in st1)
    ok("checkpoint save/load reproduces Q, Q_targ, Adam state, counter", same and same_opt)

    # 5 learning check with clip one-hot observation
    tab = Table(); arms = ("E15", "E12"); B = 2; mu = 0.5 * tab.mu_star
    feat, R, _ = build_fold(tab, 0, arms)
    rows = tab.idx(tab.split_ids("outer_train", 0))[:50]
    env = CascadeEnv(tab, feat, [tab.ids[i] for i in rows], arms, B, mu, R, seed=0)
    pos = {int(i): n for n, i in enumerate(rows)}

    def ob(info):
        o = np.zeros(50 + 2 + 1, np.float32); o[pos[info["row"]]] = 1
        o[50:52] = info["executed"]; o[52] = info["b"] / B
        return o
    C = tab.cost["tool"]; cols = feat.arm_cols
    opt = np.mean([max([R[i, 0]] + [R[i, c] - mu * C[i, c] for c in cols]) for i in rows])
    torch.manual_seed(0)
    ag = DDQN(53, env.n_actions, (64, 64), lr=1e-3, target_sync=250, seed=0)
    buf = ReplayBuffer(50000, 53, env.n_actions, seed=0); rng = np.random.RandomState(0)
    obs_i = env.reset()[1]; o = ob(obs_i); mask = env.action_mask()
    for step in range(1, 40001):
        eps = max(0.05, 1 - step / 20000)
        a = ag.act_eps(o, mask, eps, rng)
        _, r, done, info = env.step(a); m2 = env.action_mask(); o2 = ob(info)
        buf.add(o, a, r, o2, float(done), mask, m2)
        if done:
            info = env.reset()[1]; o = ob(info); mask = env.action_mask()
        else:
            o, mask = o2, m2
        if step > 500:
            ag.update(buf.sample(128))
    G = []
    for i in rows:
        _, info = env.reset(clip=int(i)); g = 0.0
        while True:
            a = ag.act(ob(info), env.action_mask())
            _, r, done, info = env.step(a); g += r
            if done:
                break
        G.append(g)
    rnd = np.mean([np.mean([R[i, 0]] + [R[i, c] for c in cols]) for i in rows])
    frac = (np.mean(G) - rnd) / (opt - rnd)
    ok("DDQN (clip one-hot) greedy return ~ enumerated optimum", frac > 0.95,
       "greedy %.4f opt %.4f (gap-closed %.1f%%)" % (np.mean(G), opt, 100 * frac))


if __name__ == "__main__":
    main()
