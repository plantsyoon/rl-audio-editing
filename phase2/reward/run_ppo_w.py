# -*- coding: utf-8 -*-
"""Task 5: PPO (unchanged agent from algos/PPO-clip ..., local copy algos/ppo) trained with the reward
R = w*IF + (1-w)*CR + beta*EM (soft) and cost -mu*c. eps/c2 = phase-1 P1 fold selection (results_summary.json).
Two inner_val checkpoints as in run_w.py: best_own (own-reward return) / best_off (official J_mu).
  python run_ppo_w.py --w 0.6 --beta 0 --mu_mult 0.5 --fold 0 --seed 0 --out runs/P5/<cfg>/f0_s0
"""
import argparse, copy, glob, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
PP = ([d for d in glob.glob(os.path.join(ROOT, "algos", "PPO-clip*"))] + [os.path.join(ROOT, "algos", "ppo")])[0]
sys.path.insert(0, ROOT); sys.path.insert(0, PP)
import numpy as np
import torch
torch.set_num_threads(1)
from rl.data import DEP, Table
from rl.env import CascadeEnv
from rl.evaluate import build_fold, evaluate
from ppo import PPO, PPOConfig, PPOPolicy

KEEP = ("IF", "CR", "EMR", "J", "J_mu", "ret", "cost_min", "n_arms", "identity_rate", "prestop_rate", "arm_dist", "norm_entropy")


def ev(ac, env, rows=False):
    res, rec = evaluate(PPOPolicy(ac, greedy=True), env)
    out = {k: res[k] for k in KEEP}
    if rows:
        out.update(rows=[int(x) for x in rec["row"]], choice=[int(x) for x in rec["choice"]],
                   cost=[float(x) for x in rec["cost"]], prestop=[int(x) for x in rec["prestop"]], executed=rec["executed"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=float, default=0.5); ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--mu_mult", type=float, default=0.5); ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=51200); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.flag")):
        return
    eps, c2 = json.load(open(os.path.join(PP, "results_summary.json")))["selection"]["P1"][str(a.fold)]
    t0 = time.time(); tab = Table(); mu = a.mu_mult * tab.mu_star
    feat, R, _ = build_fold(tab, a.fold, DEP, reward="soft", w=a.w, beta=a.beta)
    tr, va, te = (tab.split_ids(s, a.fold) for s in ("inner_train", "inner_val", "outer_test"))
    seed = a.seed + 1000 * a.fold; np.random.seed(seed)
    env = CascadeEnv(tab, feat, tr, DEP, a.B, mu, R, seed=seed)
    env_va = CascadeEnv(tab, feat, va, DEP, a.B, mu, R); env_te = CascadeEnv(tab, feat, te, DEP, a.B, mu, R)
    cfg = PPOConfig(eps=eps, c2=c2, total_steps=a.steps, hidden=(64, 64))
    ag = PPO(env.obs_dim, env.n_actions, cfg, seed=seed)
    r = ev(ag.ac, env_va); curves = [dict(update=0, **{k: r[k] for k in KEEP if k != "arm_dist"})]
    best = {"own": dict(score=r["ret"], u=0, st=copy.deepcopy(ag.ac.state_dict())),
            "off": dict(score=r["J_mu"], u=0, st=copy.deepcopy(ag.ac.state_dict()))}
    state = env.reset()[0], env.action_mask()
    for u in range(1, cfg.total_steps // cfg.rollout + 1):
        state, _ = ag.collect(env, state); ag.update()
        r = ev(ag.ac, env_va); curves.append(dict(update=u, **{k: r[k] for k in KEEP if k != "arm_dist"}))
        for key, sc in (("own", r["ret"]), ("off", r["J_mu"])):
            if sc > best[key]["score"] + 1e-9:
                best[key] = dict(score=sc, u=u, st=copy.deepcopy(ag.ac.state_dict()))
    out = dict(cfg=vars(a), eps=eps, c2=c2, mu=mu)
    for key in ("own", "off"):
        ag.ac.load_state_dict(best[key]["st"]); torch.save(best[key], os.path.join(a.out, "best_%s.pt" % key))
        out["val_" + key] = ev(ag.ac, env_va); out["test_" + key] = ev(ag.ac, env_te, rows=True); out["step_" + key] = best[key]["u"]
    out["sec"] = time.time() - t0
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), default=float)
    json.dump(curves, open(os.path.join(a.out, "curves.json"), "w"), default=float)
    open(os.path.join(a.out, "done.flag"), "w").write("%.1f\n" % out["sec"])
    print("PPO w%.2f b%.2f f%d s%d own test J %.2f IF %.2f (%.0fs)" % (a.w, a.beta, a.fold, a.seed, out["test_own"]["J"], out["test_own"]["IF"], out["sec"]))


if __name__ == "__main__":
    main()
