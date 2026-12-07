# -*- coding: utf-8 -*-
"""Phase-2 A1/A2 job: REINFORCE (unchanged agent from ~/aecrl/algos/reinforce) trained with the reward
R = w*IF + (1-w)*CR + beta*EM (soft, decomposed; rl.data.reward_matrix) and cost -mu*c.

Two checkpoints are tracked on inner_val (never outer_test):
  best_own : max inner_val return under the job's OWN training reward (w, beta, mu)  -> main
  best_off : max inner_val OFFICIAL J_mu (0.5/0.5, majority) at the same mu          -> secondary
Both are evaluated on outer_test with the common official metrics (IF, CR, EMR, J, J_mu, cost, ...).
  python run_w.py --w 0.7 --beta 0 --mu_mult 0.5 --fold 0 --seed 0 --out runs/A1/<cfg>/f0_s0
"""
import argparse, copy, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "algos", "reinforce"))
import numpy as np
import torch
torch.set_num_threads(1)
from rl.data import DEP, Table
from rl.env import CascadeEnv
from rl.evaluate import build_fold, evaluate
from reinforce import GreedyPolicy, PolicyNet, Reinforce

KEEP = ("IF", "CR", "EMR", "J", "J_mu", "ret", "cost_min", "n_arms", "identity_rate", "prestop_rate", "arm_dist", "norm_entropy")


def ev(net, env, rows=False):
    res, rec = evaluate(GreedyPolicy(net), env)
    out = {k: res[k] for k in KEEP}
    if rows:
        out.update(rows=[int(x) for x in rec["row"]], choice=[int(x) for x in rec["choice"]],
                   cost=[float(x) for x in rec["cost"]], prestop=[int(x) for x in rec["prestop"]],
                   executed=rec["executed"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, default=0.5); ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--mu_mult", type=float, default=0.5); ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000); ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=10); ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.flag")):
        return
    t0 = time.time(); tab = Table(); mu = a.mu_mult * tab.mu_star
    feat, R, r_max = build_fold(tab, a.fold, DEP, reward="soft", w=a.w, beta=a.beta)
    _, Rref, _ = build_fold(tab, a.fold, DEP)             # reference (0.5/0.5) reward for logging only
    tr, va, te = (tab.split_ids(s, a.fold) for s in ("inner_train", "inner_val", "outer_test"))
    seed = a.seed + 100 * a.fold
    env_tr = CascadeEnv(tab, feat, tr, DEP, a.B, mu, R, seed=seed)
    env_va = CascadeEnv(tab, feat, va, DEP, a.B, mu, R)
    env_te = CascadeEnv(tab, feat, te, DEP, a.B, mu, R)
    ag = Reinforce(env_tr.obs_dim, env_tr.n_actions, lr=a.lr, G=a.G, baseline="value" if a.G == 1 else "group",
                   ent_coef=a.ent, batch_episodes=64, hidden=(64, 64), seed=seed)
    curves = []
    r = ev(ag.pi, env_va); curves.append(dict(step=0, **{k: r[k] for k in KEEP if k != "arm_dist"}))
    best = {"own": dict(score=r["ret"], step=0, state=copy.deepcopy(ag.pi.state_dict())),
            "off": dict(score=r["J_mu"], step=0, state=copy.deepcopy(ag.pi.state_dict()))}
    bad = dict(own=0, off=0); nxt = a.eval_every
    while ag.steps < a.steps:
        b = ag.collect(env_tr); ag.update(b)
        if ag.steps >= nxt:
            nxt += a.eval_every
            r = ev(ag.pi, env_va); curves.append(dict(step=ag.steps, **{k: r[k] for k in KEEP if k != "arm_dist"}))
            for key, sc in (("own", r["ret"]), ("off", r["J_mu"])):
                if sc > best[key]["score"] + 1e-9:
                    best[key] = dict(score=sc, step=ag.steps, state=copy.deepcopy(ag.pi.state_dict())); bad[key] = 0
                else:
                    bad[key] += 1
            if min(bad.values()) >= a.patience:          # stop when neither criterion improved for `patience` evals
                break
    out = dict(cfg=vars(a), mu=mu, steps=ag.steps, sec=None)
    for key in ("own", "off"):
        net = PolicyNet(env_tr.obs_dim, env_tr.n_actions, (64, 64)); net.load_state_dict(best[key]["state"])
        torch.save(dict(pi=best[key]["state"], step=best[key]["step"], score=best[key]["score"]), os.path.join(a.out, "best_%s.pt" % key))
        out["val_" + key] = ev(net, env_va); out["test_" + key] = ev(net, env_te, rows=True)
        out["step_" + key] = best[key]["step"]
    out["sec"] = time.time() - t0
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), default=float)
    json.dump(curves, open(os.path.join(a.out, "curves.json"), "w"), default=float)
    open(os.path.join(a.out, "done.flag"), "w").write("%.1f\n" % out["sec"])
    print("w%.2f b%.2f mu%.2f f%d s%d  own: val ret %.4f test J %.2f IF %.2f  (%.0fs)" % (
        a.w, a.beta, a.mu_mult, a.fold, a.seed, best["own"]["score"], out["test_own"]["J"], out["test_own"]["IF"], out["sec"]))


if __name__ == "__main__":
    main()
