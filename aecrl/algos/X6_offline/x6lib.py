# -*- coding: utf-8 -*-
"""X6: offline RL on a fixed logged dataset D — BC vs naive offline DQN vs CQL, plus IS/WIS/PDIS/DR OPE.

All agents learn ONLY from D (no environment interaction during training). The simulator (CascadeEnv /
vectorised lookup) is used for (a) generating D once with a known behaviour policy pi_beta, (b) inner_val
early stopping / HP selection (as allowed by RL_WORKFLOW: selection on inner_val only), and (c) computing the
ground-truth value that the OPE estimators are compared with.

Lecture references (Fall 2026 RL):
  [12 p.6-8]  naive DQN on a fixed dataset: y = r + gamma max_a' Q(s',a') -> extrapolation error
  [12 p.15]   CQL: L(theta) = L_DQN(theta) + alpha E_{(s,a)~D}[log sum_a' exp Q(s,a') - Q(s,a)]
  [12 p.25]   OPE by importance sampling, rho = prod_t pi(a_t|s_t)/pi_beta(a_t|s_t), high variance
  [03 p.56]   rho_{t:T-1} = prod_k pi(A_k|S_k)/b(A_k|S_k),  E[rho G_t | S_t=s] = v_pi(s)
  [11 p.4-10] behaviour cloning: max_theta E_D log pi_theta(a|s)
  [06 p.37-38] Double DQN target y = r + (1-d) Q_theta'(s', argmax_{a' in A(s')} Q_theta(s',a'))
gamma = 1 (finite horizon <= B+1 = 4, MDP v2 §termination).
"""
import json
import os
import sys

import numpy as np

AECRL = os.path.expanduser("~/aecrl")
sys.path.insert(0, AECRL)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rl.baselines import rule_flag  # noqa: E402
from rl.data import DEP, Table, macro_metrics  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold  # noqa: E402
from rl.nets import MLP, masked_logits, masked_logsumexp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
B_MAIN, MU_MULT_MAIN = 3, 0.5


# ---------------------------------------------------------------- fold context
class Ctx:
    """Everything fold-specific: featurizer (fit on outer_train), soft training reward R, eval reward."""

    def __init__(self, tab, fold, B=B_MAIN, mu_mult=MU_MULT_MAIN, arms=DEP):
        self.tab, self.fold, self.B, self.arms = tab, fold, B, list(arms)
        self.mu = mu_mult * tab.mu_star
        self.feat, self.R, self.r_max = build_fold(tab, fold, arms)          # soft reward, outer_train constants
        self.cols = tab.arm_cols(arms); self.K = len(self.cols); self.nA = 2 * self.K + 1
        self.C = tab.cost["tool"]
        self.rows = {s: tab.idx(tab.split_ids(s, fold)) for s in ("inner_train", "inner_val", "outer_test", "outer_train")}
        self.obs_dim = self.feat.obs_dim

    def env(self, split, seed=0):
        return CascadeEnv(self.tab, self.feat, self.tab.split_ids(split, self.fold), self.arms, self.B, self.mu,
                          self.R, cost="tool", seed=seed)


# ---------------------------------------------------------------- behaviour policy pi_beta
def rule_action(info, K, phi_names):
    """Rule cascade (post-hoc gate) action in ANY state: run E15 if not yet run (else identity when the
    budget is gone); after E15, revert to identity if its trace shows a failure flag, else submit E15."""
    ex = info["executed"]
    if not ex[0]:
        return 0 if (info["b"] > 0) else K
    return K if rule_flag(info["phi_raw"][0], phi_names) else K + 1


def behaviour_probs(info, mask, K, phi_names, eps):
    """pi_beta(.|s) = (1-eps) 1[a = rule(s)] + eps * Uniform(A(s)). eps>0 guarantees support on A(s)."""
    p = eps * mask.astype(np.float64) / mask.sum()
    p[rule_action(info, K, phi_names)] += 1.0 - eps
    return p


def generate_log(ctx, split, n_trans, eps, seed):
    """Run pi_beta in the simulator ONCE and store the transitions. Episodes start at a uniformly random
    clip of `split` (so the OPE ground truth is the mean over that split's clips)."""
    env = ctx.env(split, seed=seed); rng = np.random.RandomState(seed + 7)
    names = ctx.tab.phi_names
    buf = {k: [] for k in ("s", "a", "r", "s2", "d", "m", "m2", "pb", "ep", "t", "row")}
    ep = 0
    while len(buf["a"]) < n_trans:
        obs, info = env.reset(); t = 0
        while True:
            mask = env.action_mask()
            p = behaviour_probs(info, mask, ctx.K, names, eps)
            a = int(rng.choice(len(p), p=p))
            obs2, r, done, info2 = env.step(a)
            for k, v in (("s", obs), ("a", a), ("r", r), ("s2", obs2), ("d", float(done)), ("m", mask),
                         ("m2", env.action_mask()), ("pb", p[a]), ("ep", ep), ("t", t), ("row", info["row"])):
                buf[k].append(v)
            obs, info, t = obs2, info2, t + 1
            if done:
                break
        ep += 1
    D = {k: np.asarray(v) for k, v in buf.items()}
    D["s"] = D["s"].astype(np.float32); D["s2"] = D["s2"].astype(np.float32)
    return D


# ---------------------------------------------------------------- vectorised greedy rollout (deterministic simulator)
def rollout(ctx, rows, score_fn, R=None, return_q0=False):
    """Greedy rollout of a deterministic policy a = argmax_{a in A(s)} score(s,a) on all `rows` at once.
    Bit-identical observations to CascadeEnv/Featurizer.obs (checked in tests). Returns metrics dict."""
    tab, feat, K, B = ctx.tab, ctx.feat, ctx.K, ctx.B
    R = ctx.R if R is None else R
    rows = np.asarray(rows); n = len(rows)
    m = np.zeros((n, K), bool); b = np.full(n, B); cum = np.zeros(n); ret = np.zeros(n)
    done = np.zeros(n, bool); choice = np.full(n, -1); a0 = None; q0 = None; ntool = np.zeros(n)
    for t in range(B + 1):
        obs = np.concatenate([feat.X[rows], m.astype(np.float32), (feat.PHI[rows] * m[:, :, None]).reshape(n, -1),
                              cum[:, None].astype(np.float32), (b / max(B, 1))[:, None].astype(np.float32)], 1).astype(np.float32)
        mask = np.zeros((n, 2 * K + 1), bool)
        mask[:, :K] = (~m) & (b > 0)[:, None]; mask[:, K] = True; mask[:, K + 1:] = m
        sc = score_fn(obs, mask)
        sc = np.where(mask, sc, -np.inf)
        a = sc.argmax(1)
        if t == 0:
            a0 = a.copy(); q0 = sc.max(1)
        for k in range(K):
            sel = (~done) & (a == k)
            c = ctx.C[rows[sel], ctx.cols[k]]
            m[sel, k] = True; b[sel] -= 1; cum[sel] += c; ret[sel] -= ctx.mu * c
            ntool[sel] += tab.phi[rows[sel], ctx.cols[k], 0]
        sub = (~done) & (a >= K)
        j = np.where(a == K, 0, np.array(ctx.cols + [0])[np.clip(a - K - 1, 0, K)])
        choice[sub] = j[sub]; ret[sub] += R[rows[sub], j[sub]]; done |= sub
        if done.all():
            break
    assert done.all()
    met = macro_metrics(tab, rows, choice)
    out = dict(J=met["J"], IF=met["IF"], CR=met["CR"], EMR=met["EMR"], J_mu=met["J"] - 100 * ctx.mu * cum.mean(),
               ret=float(ret.mean()), cost_min=float(cum.mean()), n_arms=float(m.sum(1).mean()),
               tool_calls=float(ntool.mean()), prestop=float((a0 == K).mean()), identity_rate=float((choice == 0).mean()),
               a0_dist=np.bincount(a0, minlength=2 * K + 1).tolist(),
               sub_dist={tab.arms[c]: int((choice == c).sum()) for c in [0] + ctx.cols})
    if return_q0:
        out["q0_mean"] = float(q0.mean())
    out["_choice"], out["_cost"], out["_ret"] = choice, cum, ret
    return out


# ---------------------------------------------------------------- networks / agents
def make_net(obs_dim, nA, hidden=(64, 64)):
    return MLP(obs_dim, nA, hidden)


def net_scores(net):
    @torch.no_grad()
    def f(obs, mask):
        return net(torch.as_tensor(obs)).numpy().astype(np.float64)
    return f


def to_t(D, idx):
    T = lambda k, dt=torch.float32: torch.as_tensor(D[k][idx], dtype=dt)
    return dict(s=T("s"), a=T("a", torch.int64), r=T("r"), s2=T("s2"), d=T("d"),
                m=T("m", torch.bool), m2=T("m2", torch.bool))


def q_loss(net, tgt, bt, algo, alpha):
    """algo: 'dqn_max'  y = r + (1-d) max_{a' in A(s')} Q_tgt(s',a')            [12 p.6, 06 p.?]
             'ddqn'     y = r + (1-d) Q_tgt(s', argmax_{a' in A(s')} Q(s',a'))   [06 p.37-38]
             'cql'      L_DDQN + alpha E_D[logsumexp_{a in A(s)} Q(s,a) - Q(s,a_D)]   [12 p.15]
    gamma = 1. Terminal transitions (d=1): y = r. Masks A(s) applied to max/argmax/logsumexp."""
    q = net(bt["s"]); qa = q.gather(1, bt["a"][:, None]).squeeze(1)
    with torch.no_grad():
        if algo == "dqn_max":
            q2 = masked_logits(tgt(bt["s2"]), bt["m2"]).max(1).values
        else:
            a2 = masked_logits(net(bt["s2"]), bt["m2"]).argmax(1, keepdim=True)
            q2 = tgt(bt["s2"]).gather(1, a2).squeeze(1)
        q2 = torch.where(bt["d"] > 0, torch.zeros_like(q2), q2)           # avoid -1e9 * 0 on empty masks
        y = bt["r"] + (1.0 - bt["d"]) * q2
    td = F.smooth_l1_loss(qa, y)
    cql = (masked_logsumexp(q, bt["m"]) - qa).mean()
    loss = td + (alpha * cql if algo == "cql" else 0.0)
    return loss, float(td), float(cql)


def bc_loss(net, bt):
    """BC [11]: maximise log pi_theta(a_D|s) with the masked softmax pi(a|s) over A(s)."""
    logits = masked_logits(net(bt["s"]), bt["m"])
    nll = F.cross_entropy(logits, bt["a"])
    return nll, float(nll), 0.0


def fqe(D, policy_scores, obs_dim, nA, steps=6000, batch=256, lr=1e-3, sync=250, seed=0):
    """Fitted Q Evaluation of a deterministic target policy pi on D:
    Q(s,a) <- r + (1-d) Q_tgt(s', pi(s')),  pi(s') = argmax_{a' in A(s')} score(s',a').  Used as Q-hat in DR / DM."""
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    pi2 = policy_scores(D["s2"], D["m2"]); pi2 = np.where(D["m2"], pi2, -np.inf).argmax(1)
    pi2 = torch.as_tensor(pi2, dtype=torch.int64)
    net = make_net(obs_dim, nA); tgt = make_net(obs_dim, nA); tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(D["a"])
    for it in range(steps):
        idx = rng.randint(0, n, batch)
        bt = to_t(D, idx)
        q = net(bt["s"]).gather(1, bt["a"][:, None]).squeeze(1)
        with torch.no_grad():
            q2 = tgt(bt["s2"]).gather(1, pi2[idx][:, None]).squeeze(1)
            y = bt["r"] + (1.0 - bt["d"]) * q2
        loss = F.mse_loss(q, y)
        opt.zero_grad(); loss.backward(); opt.step()
        if (it + 1) % sync == 0:
            tgt.load_state_dict(net.state_dict())
    return net


# ---------------------------------------------------------------- off-policy evaluation
def episodes(D):
    ep = D["ep"]; starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]]); ends = np.r_[starts[1:], len(ep)]
    return list(zip(starts, ends))


def ope(D, policy_scores, qhat=None, n_boot=1000, seed=0):
    """Trajectory-wise IS, weighted IS (WIS), per-decision IS (PDIS) and doubly robust (DR, Jiang & Li 2016)
    for a deterministic target pi; gamma = 1.
      rho_{0:T-1} = prod_t pi(a_t|s_t)/pi_beta(a_t|s_t)    [03 p.56, 12 p.25]
      IS  = mean_e rho_e G_e ;  WIS = sum_e rho_e G_e / sum_e rho_e
      PDIS = mean_e sum_t rho_{0:t} r_t
      DR  = mean_e sum_t [ rho_{0:t} (r_t - Qhat(s_t,a_t)) + rho_{0:t-1} Vhat(s_t) ],  Vhat(s) = Qhat(s, pi(s))
      DM  = mean_e Vhat(s_0)
    Bootstrap over episodes gives SEs. ESS = (sum rho)^2 / sum rho^2."""
    sc = policy_scores(D["s"], D["m"]); pa = np.where(D["m"], sc, -np.inf).argmax(1)
    match = (pa == D["a"]).astype(np.float64)
    ratio = match / D["pb"]
    if qhat is not None:
        with torch.no_grad():
            Q = qhat(torch.as_tensor(D["s"])).numpy().astype(np.float64)
        Qa = Q[np.arange(len(pa)), D["a"]]; V = Q[np.arange(len(pa)), pa]
    eps_ = episodes(D)
    n = len(eps_); w = np.zeros(n); G = np.zeros(n); pdis = np.zeros(n); dr = np.zeros(n); dm = np.zeros(n)
    for e, (s0, s1) in enumerate(eps_):
        cw = np.cumprod(ratio[s0:s1]); prev = np.r_[1.0, cw[:-1]]
        r = D["r"][s0:s1].astype(np.float64)
        w[e] = cw[-1]; G[e] = r.sum(); pdis[e] = (cw * r).sum()
        if qhat is not None:
            dr[e] = (cw * (r - Qa[s0:s1]) + prev * V[s0:s1]).sum(); dm[e] = V[s0]
    est = lambda ix: dict(IS=float((w[ix] * G[ix]).mean()), WIS=float((w[ix] * G[ix]).sum() / max(w[ix].sum(), 1e-12)),
                          PDIS=float(pdis[ix].mean()), DR=float(dr[ix].mean()) if qhat is not None else np.nan,
                          DM=float(dm[ix].mean()) if qhat is not None else np.nan)
    full = est(np.arange(n))
    rng = np.random.RandomState(seed)
    boots = [est(rng.randint(0, n, n)) for _ in range(n_boot)]
    se = {k: float(np.std([b[k] for b in boots])) for k in full}
    return dict(point=full, se=se, n_ep=n, ess=float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12)),
                frac_nonzero=float((w > 0).mean()), w_max=float(w.max()), behaviour_mean_G=float(G.mean()))
