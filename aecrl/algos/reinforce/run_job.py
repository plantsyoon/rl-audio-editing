# -*- coding: utf-8 -*-
"""One training job: (config, outer fold, seed). CPU only.

Trains REINFORCE(+baseline) on inner_train(fold), early-stops / selects the checkpoint on inner_val(fold)
by official J_mu (majority vote, greedy policy), then evaluates that checkpoint on outer_test(fold) (OOF).
RL-test is never touched.

  python run_job.py --lr 3e-4 --G 4 --mu_mult 0.5 --B 3 --fold 0 --seed 0 --out runs/<tag>/<job>
Outputs in --out: result.json, curves.json, best.pt, final.pt, mid25k.pt, done.flag (resume.pt while running).
"""
import argparse
import copy
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/aecrl")
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from rl.data import DEP, DEP2, Table  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402
from reinforce import GreedyPolicy, PolicyNet, Reinforce  # noqa: E402


def ev(net, env, sample=False, seed=0, rows=True):
    res, rec = evaluate(GreedyPolicy(net, sample=sample, seed=seed), env)
    keep = ("IF", "CR", "EMR", "J", "J_mu", "IF_micro", "CR_micro", "ret", "cost_min", "wall_min", "n_arms",
            "tool_calls", "ep_len", "identity_rate", "prestop_rate", "arm_dist", "norm_entropy")
    out = {k: res[k] for k in keep}
    if rows:
        out["rows"] = [int(x) for x in rec["row"]]; out["choice"] = [int(x) for x in rec["choice"]]
        out["cost"] = [float(x) for x in rec["cost"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--G", type=int, default=1)
    ap.add_argument("--baseline", default="auto", choices=["auto", "value", "group", "none"])
    ap.add_argument("--mu_mult", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--arms", default="DEP", choices=["DEP", "DEP2"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=10, help="evals without inner_val improvement")
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", default="64,64")
    ap.add_argument("--reward", default="soft")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--shuffle", action="store_true", help="reward-shuffle control: permute R rows in inner_train")
    ap.add_argument("--final", action="store_true",
                    help="final model for RL-test: fit on all RL-dev, train on dev_inner.inner_train, select on dev_inner.inner_val; never touches RL-test (FREEZE.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.flag")):
        print("done already"); return
    t0 = time.time()
    arms = DEP if a.arms == "DEP" else DEP2
    B = min(a.B, len(arms))
    baseline = a.baseline if a.baseline != "auto" else ("value" if a.G == 1 else "group")
    hidden = tuple(int(h) for h in a.hidden.split(",")) if a.hidden else ()
    tab = Table()
    mu = a.mu_mult * tab.mu_star
    if a.final:   # featurizer/reward on all RL-dev; test slot = inner_val so RL-test is never read here
        feat, R, r_max = build_fold(tab, None, arms, reward=a.reward, w=a.w, beta=a.beta)
        tr_ids, va_ids = list(tab.splits["dev_inner"]["inner_train"]), list(tab.splits["dev_inner"]["inner_val"])
        te_ids = va_ids; a.fold = 5
    else:
        feat, R, r_max = build_fold(tab, a.fold, arms, reward=a.reward, w=a.w, beta=a.beta)   # fit on outer_train only
        tr_ids, va_ids, te_ids = (tab.split_ids(s, a.fold) for s in ("inner_train", "inner_val", "outer_test"))
    Rtr = R
    if a.shuffle:                                       # break x/phi -> R link on the training rows only
        Rtr = R.copy(); rows = tab.idx(tr_ids)
        perm = np.random.RandomState(1000 + a.seed).permutation(rows)
        Rtr[rows] = R[perm]
    seed = a.seed + 100 * a.fold
    env_tr = CascadeEnv(tab, feat, tr_ids, arms, B, mu, Rtr, seed=seed)
    env_va = CascadeEnv(tab, feat, va_ids, arms, B, mu, R)
    env_te = CascadeEnv(tab, feat, te_ids, arms, B, mu, R)
    # fixed subset of inner_train (same size as inner_val) for the train-vs-inner_val gap curve
    sub = list(np.random.RandomState(7).choice(tr_ids, size=min(len(va_ids), len(tr_ids)), replace=False))
    env_trsub = CascadeEnv(tab, feat, sub, arms, B, mu, Rtr)
    ag = Reinforce(env_tr.obs_dim, env_tr.n_actions, lr=a.lr, G=a.G, baseline=baseline, ent_coef=a.ent,
                   batch_episodes=a.batch, hidden=hidden, seed=seed)
    resume = os.path.join(a.out, "resume.pt")
    curves = dict(upd=[], ev=[])
    best = dict(score=-1e9, step=0, state=None); bad = 0
    init = dict(val=ev(ag.pi, env_va, rows=False), test_greedy=ev(ag.pi, env_te), test_sample=ev(ag.pi, env_te, sample=True, seed=seed))
    if os.path.exists(resume):                          # resume an interrupted job
        st = torch.load(resume, weights_only=False)
        ag.load(st["agent"]); curves, best, bad = st["curves"], st["best"], st["bad"]
        print("resumed at step", ag.steps)
    else:
        r0 = ev(ag.pi, env_trsub, rows=False)
        curves["ev"].append(dict(step=0, train_ret=r0["ret"], train_J_mu=r0["J_mu"], **{k: init["val"][k] for k in ("J", "J_mu", "ret", "cost_min", "prestop_rate", "identity_rate", "norm_entropy")}))
        best = dict(score=init["val"]["J_mu"], step=0, state=copy.deepcopy(ag.pi.state_dict()))
    next_eval = (ag.steps // a.eval_every + 1) * a.eval_every
    saved_mid = os.path.exists(os.path.join(a.out, "mid25k.pt"))
    while ag.steps < a.steps:
        b = ag.collect(env_tr)
        log = ag.update(b); log["step"] = ag.steps; curves["upd"].append(log)
        if not saved_mid and a.seed == 0 and ag.steps >= a.steps // 2:   # intermediate snapshot (seed 0 jobs)
            torch.save(ag.state(with_opt=False), os.path.join(a.out, "mid25k.pt")); saved_mid = True
        if ag.steps >= next_eval:
            next_eval += a.eval_every
            r = ev(ag.pi, env_va, rows=False); rtr = ev(ag.pi, env_trsub, rows=False)
            curves["ev"].append(dict(step=ag.steps, train_ret=rtr["ret"], train_J_mu=rtr["J_mu"],
                                     **{k: r[k] for k in ("J", "J_mu", "ret", "cost_min", "prestop_rate", "identity_rate", "norm_entropy")}))
            if r["J_mu"] > best["score"] + 1e-9:
                best = dict(score=r["J_mu"], step=ag.steps, state=copy.deepcopy(ag.pi.state_dict())); bad = 0
                torch.save(dict(pi=best["state"], step=ag.steps, score=r["J_mu"]), os.path.join(a.out, "best.pt"))
            else:
                bad += 1
            torch.save(dict(agent=ag.state(), curves=curves, best=best, bad=bad), resume)
            if bad >= a.patience:
                break
    torch.save(ag.state(with_opt=False), os.path.join(a.out, "final.pt"))
    if best["state"] is not None and not os.path.exists(os.path.join(a.out, "best.pt")):
        torch.save(dict(pi=best["state"], step=best["step"], score=best["score"]), os.path.join(a.out, "best.pt"))
    # ---- restore check: reload best.pt into a fresh network and re-evaluate on inner_val ----
    net = PolicyNet(env_tr.obs_dim, env_tr.n_actions, hidden)
    ck = torch.load(os.path.join(a.out, "best.pt"), weights_only=False)
    net.load_state_dict(ck["pi"])
    rv = ev(net, env_va, rows=False)
    restore_ok = abs(rv["J_mu"] - best["score"]) < 1e-9
    assert restore_ok, ("restore mismatch", rv["J_mu"], best["score"])
    rt = ev(net, env_te)
    final_net = PolicyNet(env_tr.obs_dim, env_tr.n_actions, hidden); final_net.load_state_dict(ag.pi.state_dict())
    rf_val = ev(final_net, env_va, rows=False); rf_te = ev(final_net, env_te)
    out = dict(cfg=vars(a), baseline=baseline, mu=mu, B=B, arms=list(arms), r_max=r_max, steps=ag.steps,
               updates=ag.updates, best_step=best["step"], val_best=rv, test_best=rt, val_final=rf_val,
               test_final=rf_te, init=init, restore_ok=restore_ok, sec=time.time() - t0,
               early_stopped=ag.steps < a.steps)
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), default=float)
    json.dump(curves, open(os.path.join(a.out, "curves.json"), "w"), default=float)
    if os.path.exists(resume):
        os.remove(resume)
    open(os.path.join(a.out, "done.flag"), "w").write("%.1f\n" % (time.time() - t0))
    print("val J_mu %.2f (step %d)  test J %.2f J_mu %.2f  init test %.2f  %.0fs" % (
        rv["J_mu"], best["step"], rt["J"], rt["J_mu"], init["test_greedy"]["J_mu"], time.time() - t0))


if __name__ == "__main__":
    main()
