# -*- coding: utf-8 -*-
"""Group D (generalization) job: REINFORCE (algos/reinforce, unmodified) + wrappers.
Extra knobs vs algos/reinforce/run_job.py:
  --train_frac f   nested stratified subset of inner_train (order fixed by --subset_seed;
                   strata = meta_complexity x meta_modality, used for stratification only, never in the state)
  --boot b         bootstrap resample of inner_train clips (b>=0), with replacement
  --wd             Adam weight decay (policy + V)
  --obs_dropout p  inverted dropout on x(54) and Phi(K*30) obs dims during training rollouts
                   (stored noisy obs are used in the update => on-policy for the noisy policy); evaluation without dropout
  --init_seed      network init seed (default = run seed); sampling streams stay seed+100*fold
  --reward v1|v23  train on one judge-vote subset; inner_val early stopping then uses the SAME vote subset (--sel_kind auto)
result.json: train (clips actually trained on), inner_val, outer_test metrics for best and final checkpoints,
and train/outer_test metrics under kinds v1/v23/soft. split='test' is never used.
"""
import argparse
import copy
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.expanduser("~/aecrl")
RE = os.path.join(ROOT, "algos", "reinforce")
sys.path.insert(0, ROOT); sys.path.insert(0, RE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.data import DEP, Table  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402
from reinforce import GreedyPolicy, PolicyNet, Reinforce  # noqa: E402

KEEP = ("IF", "CR", "EMR", "J", "J_mu", "ret", "cost_min", "identity_rate", "prestop_rate", "norm_entropy")


def ev(net, env, kind="maj", rows=False):
    res, rec = evaluate(GreedyPolicy(net), env, kind=kind)
    out = {k: res[k] for k in KEEP}
    if rows:
        out["rows"] = [int(x) for x in rec["row"]]
        out["choice"] = [int(x) for x in rec["choice"]]
        out["cost"] = [float(x) for x in rec["cost"]]
    return out


def strat_order(tab, ids, seed):
    """Nested stratified ordering: shuffle within strata, interleave by fractional rank (prefix = stratified subset)."""
    rs = np.random.RandomState(seed)
    idx = tab.idx(ids)
    key = np.array([str(x) + "|" + str(y) for x, y in zip(tab.meta_complexity[idx], tab.meta_modality[idx])])
    pos = np.zeros(len(ids))
    for k in np.unique(key):
        g = np.flatnonzero(key == k)
        g = g[rs.permutation(len(g))]
        pos[g] = (np.arange(len(g)) + rs.rand()) / len(g)
    order = np.lexsort((rs.rand(len(ids)), pos))
    return [ids[i] for i in order]


class DropEnv:
    """Wraps CascadeEnv for training rollouts: inverted dropout on feature dims of the observation."""

    def __init__(self, env, p, dims, seed):
        self.env, self.p, self.dims = env, p, dims
        self.rs = np.random.RandomState(seed)
        self.rows = env.rows

    def _d(self, obs):
        o = np.array(obs, dtype=np.float32, copy=True)
        keep = self.rs.rand(len(self.dims)) >= self.p
        o[self.dims] = o[self.dims] * keep / (1 - self.p)
        return o

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return self._d(obs), info

    def step(self, a):
        obs, r, d, info = self.env.step(a)
        return self._d(obs), r, d, info

    def action_mask(self):
        return self.env.action_mask()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--mu_mult", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_seed", type=int, default=-1)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--hidden", default="64,64")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--obs_dropout", type=float, default=0.0)
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--subset_seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=-1)
    ap.add_argument("--reward", default="soft")
    ap.add_argument("--sel_kind", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.flag")):
        print("done already"); return
    t0 = time.time()
    arms = DEP; B = a.B
    sel_kind = a.sel_kind if a.sel_kind != "auto" else ("maj" if a.reward in ("soft", "maj") else a.reward)
    baseline = "value" if a.G == 1 else "group"
    hidden = tuple(int(h) for h in a.hidden.split(",")) if a.hidden else ()
    tab = Table(); mu = a.mu_mult * tab.mu_star
    feat, R, r_max = build_fold(tab, a.fold, arms, reward=a.reward)
    tr_full, va_ids, te_ids = (tab.split_ids(s, a.fold) for s in ("inner_train", "inner_val", "outer_test"))
    tr_ids = tr_full
    if a.train_frac < 1.0:
        order = strat_order(tab, tr_full, 1000 * a.subset_seed + a.fold)
        tr_ids = order[:int(round(a.train_frac * len(tr_full)))]
    if a.boot >= 0:
        rs = np.random.RandomState(5000 + 100 * a.fold + a.boot)
        tr_ids = [tr_full[i] for i in rs.randint(len(tr_full), size=len(tr_full))]
    n_distinct = len(set(tr_ids))
    seed = a.seed + 100 * a.fold
    init_seed = seed if a.init_seed < 0 else a.init_seed + 100 * a.fold
    env_tr = CascadeEnv(tab, feat, tr_ids, arms, B, mu, R, seed=seed)
    env_tr_eval = CascadeEnv(tab, feat, sorted(set(tr_ids)), arms, B, mu, R)
    env_va = CascadeEnv(tab, feat, va_ids, arms, B, mu, R)
    env_te = CascadeEnv(tab, feat, te_ids, arms, B, mu, R)
    K = len(arms)
    dims = np.r_[0:54, 54 + K:54 + K + 30 * K]
    env_roll = DropEnv(env_tr, a.obs_dropout, dims, seed + 77) if a.obs_dropout > 0 else env_tr
    ag = Reinforce(env_tr.obs_dim, env_tr.n_actions, lr=a.lr, G=a.G, baseline=baseline, ent_coef=a.ent,
                   batch_episodes=64, hidden=hidden, weight_decay=a.wd, seed=init_seed)
    if init_seed != seed:   # decouple: init from init_seed, clip/action sampling from seed
        ag.rng = np.random.RandomState(seed); ag.tg = torch.Generator().manual_seed(seed)
    curves = []
    v0 = ev(ag.pi, env_va, sel_kind)
    best = dict(score=v0["J_mu"], step=0, state=copy.deepcopy(ag.pi.state_dict())); bad = 0
    next_eval = a.eval_every
    while ag.steps < a.steps:
        b = ag.collect(env_roll); ag.update(b)
        if ag.steps >= next_eval:
            next_eval += a.eval_every
            r = ev(ag.pi, env_va, sel_kind)
            curves.append(dict(step=ag.steps, val_J_mu=r["J_mu"], val_J=r["J"]))
            if r["J_mu"] > best["score"] + 1e-9:
                best = dict(score=r["J_mu"], step=ag.steps, state=copy.deepcopy(ag.pi.state_dict())); bad = 0
            else:
                bad += 1
            if bad >= a.patience:
                break
    out = dict(cfg=vars(a), mu=mu, sel_kind=sel_kind, baseline=baseline, n_train=len(tr_ids), n_distinct=n_distinct,
               steps=ag.steps, best_step=best["step"], val_sel_score=best["score"],
               early_stopped=ag.steps < a.steps, curves=curves)
    nets = {}
    nb = PolicyNet(env_tr.obs_dim, env_tr.n_actions, hidden); nb.load_state_dict(best["state"]); nets["best"] = nb
    nf = PolicyNet(env_tr.obs_dim, env_tr.n_actions, hidden); nf.load_state_dict(ag.pi.state_dict()); nets["final"] = nf
    for tag, net in nets.items():
        out["train_" + tag] = ev(net, env_tr_eval, "maj")
        out["val_" + tag] = ev(net, env_va, "maj")
        out["test_" + tag] = ev(net, env_te, "maj", rows=True)
        for kd in ("v1", "v23", "soft"):
            out["test_%s_%s" % (tag, kd)] = ev(net, env_te, kd)
            out["train_%s_%s" % (tag, kd)] = ev(net, env_tr_eval, kd)
    assert abs(ev(nb, env_va, sel_kind)["J_mu"] - best["score"]) < 1e-9
    torch.save(dict(pi=best["state"], step=best["step"]), os.path.join(a.out, "best.pt"))
    out["sec"] = time.time() - t0
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), default=float)
    open(os.path.join(a.out, "done.flag"), "w").write("%.1f\n" % out["sec"])
    print("val %.2f step %d test J %.2f J_mu %.2f train J_mu %.2f n=%d %.0fs" % (
        best["score"], best["step"], out["test_best"]["J"], out["test_best"]["J_mu"],
        out["train_best"]["J_mu"], n_distinct, out["sec"]))


if __name__ == "__main__":
    main()
