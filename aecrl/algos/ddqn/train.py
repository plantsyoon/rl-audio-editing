# -*- coding: utf-8 -*-
"""One DDQN training job = (setting, HP config, outer fold, seed).

Protocol (RL_WORKFLOW v2): train on inner_train(k) with the soft decomposed reward (constants fitted on
outer_train(k)), evaluate the greedy policy on inner_val(k) every 2k env steps with the OFFICIAL metric
(majority-vote sample macro J_mu) and keep the best checkpoint (= early stopping by inner_val). The best
checkpoint is then evaluated once on outer_test(k) for the OOF table. RL-test is never touched.

python train.py --tag main_mu0.50 --mu_mult 0.5 --lr 5e-4 --sync 500 --fold 0 --seed 0
"""
import argparse
import json
import os
import sys
import time

ALG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/aecrl")
sys.path.insert(0, ROOT); sys.path.insert(0, ALG)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from rl import cpu_guard  # noqa: E402,F401   CPU guard (2nd line of defence; .venv torch is CPU build)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.buffers import ReplayBuffer  # noqa: E402
from rl.data import DEP, DEP2, Table  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402
from ddqn import DDQN  # noqa: E402

torch.set_num_threads(int(os.environ.get("AECRL_THREADS", "1")))


def run_dir(a):
    cfg = "lr%g_sync%d%s%s" % (a.lr, a.sync, "" if a.double else "_vanilla", "_shuf" if a.shuffle else "")
    return os.path.join(ALG, "runs", a.tag, cfg, "f%d_s%d" % (a.fold, a.seed))


def rec_small(rec):
    keep = ("row", "choice", "cost", "n_arms", "tool", "prestop", "len", "ret", "wall")
    return {k: [float(x) if not isinstance(x, (bool, np.bool_)) else bool(x) for x in rec[k]] for k in keep}


def strip(res):
    return {k: v for k, v in res.items() if k not in ("arms",)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mu_mult", type=float, default=0.5)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--arms", default="DEP", choices=["DEP", "DEP2"])
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--sync", type=int, default=500)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--buffer", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eps_steps", type=int, default=20000)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--learn_start", type=int, default=1000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--hidden", type=int, nargs="*", default=[64, 64])
    ap.add_argument("--double", type=int, default=1)
    ap.add_argument("--shuffle", type=int, default=0, help="reward-shuffle control: permute R rows within inner_train")
    ap.add_argument("--reward", default="soft")
    a = ap.parse_args(argv)
    out = run_dir(a)
    if os.path.exists(os.path.join(out, "done.flag")):
        print("skip (done)", out); return
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    rng = np.random.RandomState(1000 * a.seed + a.fold)
    tab = Table()
    arms = DEP if a.arms == "DEP" else DEP2
    mu = a.mu_mult * tab.mu_star
    feat, R, r_max = build_fold(tab, a.fold, arms, reward=a.reward)       # fitted on outer_train(k) only
    tr_ids, va_ids = tab.split_ids("inner_train", a.fold), tab.split_ids("inner_val", a.fold)
    te_ids = tab.split_ids("outer_test", a.fold)
    R_train = R
    if a.shuffle:                                                         # control: break x -> R link
        R_train = R.copy(); tr = tab.idx(tr_ids)
        R_train[tr] = R[rng.permutation(tr)]
    env = CascadeEnv(tab, feat, tr_ids, arms, a.B, mu, R_train, seed=a.seed)
    val_env = CascadeEnv(tab, feat, va_ids, arms, a.B, mu, R)
    sub = tab.idx(tr_ids)[np.random.RandomState(7 + a.fold).permutation(len(tr_ids))[:len(va_ids)]]
    trs_env = CascadeEnv(tab, feat, [tab.ids[i] for i in sub], arms, a.B, mu, R_train)   # train-subset (gap curve)
    te_env = CascadeEnv(tab, feat, te_ids, arms, a.B, mu, R)
    S0 = torch.as_tensor(np.stack([feat.obs(i, np.zeros(env.K, bool), 0.0, a.B, a.B) for i in tab.idx(va_ids)]))
    M0 = torch.as_tensor(np.stack([np.r_[np.ones(env.K, bool) if a.B > 0 else np.zeros(env.K, bool), True,
                                         np.zeros(env.K, bool)] for _ in va_ids]))

    ag = DDQN(env.obs_dim, env.n_actions, tuple(a.hidden), a.lr, 1e-4, a.sync, 1.0, bool(a.double), 10.0, a.seed)
    buf = ReplayBuffer(a.buffer, env.obs_dim, env.n_actions, seed=a.seed)

    def q0_diag():
        with torch.no_grad():
            q = ag.q(S0); q = torch.where(M0, q, torch.full_like(q, -1e9)).max(-1).values
        return float(q.mean()), float((q > r_max).float().mean()), float(q.max())

    def val_eval(step):
        rv, _ = evaluate(ag, val_env); rt, _ = evaluate(ag, trs_env)
        q0m, q0frac, q0max = q0_diag()
        return dict(step=step, val_J=rv["J"], val_Jmu=rv["J_mu"], val_ret=rv["ret"], val_cost=rv["cost_min"],
                    val_identity=rv["identity_rate"], val_prestop=rv["prestop_rate"], val_narms=rv["n_arms"],
                    tr_J=rt["J"], tr_Jmu=rt["J_mu"], tr_ret=rt["ret"], q0_mean=q0m, q0_frac_gt_rmax=q0frac, q0_max=q0max)

    curve, logs = [], []
    ev = val_eval(0); curve.append(ev)
    best = ev["val_Jmu"]; best_step = 0
    ag.save(os.path.join(out, "best.pt"), extra=dict(step=0, val_Jmu=best))
    r_init, rec_init = evaluate(ag, te_env)                               # untrained network (before learning)
    obs, info = env.reset(); mask = env.action_mask()
    ep_ret, ep_rets, losses, qsa = 0.0, [], [], []
    for step in range(1, a.steps + 1):
        eps = max(a.eps_end, 1.0 - (1.0 - a.eps_end) * step / a.eps_steps)
        act = ag.act_eps(obs, mask, eps, rng)
        obs2, r, done, info = env.step(act)
        mask2 = env.action_mask()
        buf.add(obs, act, r, obs2, float(done), mask, mask2)
        ep_ret += r
        if done:
            ep_rets.append(ep_ret); ep_ret = 0.0
            obs, info = env.reset(); mask = env.action_mask()
        else:
            obs, mask = obs2, mask2
        if step >= a.learn_start:
            l, qm = ag.update(buf.sample(a.batch)); losses.append(l); qsa.append(qm)
        if step % 1000 == 0:
            logs.append(dict(step=step, eps=eps, ep_return=float(np.mean(ep_rets)) if ep_rets else None,
                             n_ep=len(ep_rets), loss=float(np.mean(losses)) if losses else None,
                             q_sa=float(np.mean(qsa)) if qsa else None, sec=time.time() - t0))
            ep_rets, losses, qsa = [], [], []
        if step % a.eval_every == 0:
            ev = val_eval(step); curve.append(ev)
            if ev["val_Jmu"] > best:
                best, best_step = ev["val_Jmu"], step
                ag.save(os.path.join(out, "best.pt"), extra=dict(step=step, val_Jmu=best))
        if step == a.steps // 2:
            ag.save(os.path.join(out, "mid.pt"), extra=dict(step=step))
    ag.save(os.path.join(out, "final.pt"), extra=dict(step=a.steps))
    r_final, rec_final = evaluate(ag, te_env)
    bag = DDQN.load(os.path.join(out, "best.pt"))
    r_best, rec_best = evaluate(bag, te_env)
    # save/restore check: reloaded final net reproduces the in-memory greedy decisions exactly
    fag = DDQN.load(os.path.join(out, "final.pt"))
    r_f2, rec_f2 = evaluate(fag, te_env)
    restore_ok = rec_f2["choice"] == rec_final["choice"] and abs(r_f2["J_mu"] - r_final["J_mu"]) < 1e-12
    summ = dict(args=vars(a), r_max=r_max, mu=mu, best_step=best_step, best_val_Jmu=best,
                init_val=curve[0], final_val=curve[-1], restore_ok=bool(restore_ok),
                outer_test=dict(best=strip(r_best), final=strip(r_final), init=strip(r_init)),
                rec=dict(best=rec_small(rec_best), final=rec_small(rec_final), init=rec_small(rec_init)),
                sec=time.time() - t0)
    json.dump(dict(curve=curve, logs=logs), open(os.path.join(out, "curve.json"), "w"), default=float)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), default=float)
    open(os.path.join(out, "done.flag"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("done %s best_step %d val_Jmu %.2f test(best) J %.2f J_mu %.2f restore %s %.0fs" % (
        out, best_step, best, r_best["J"], r_best["J_mu"], restore_ok, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
