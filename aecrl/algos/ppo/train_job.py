# -*- coding: utf-8 -*-
"""One PPO training job = (setting, outer fold, eps, c2, seed[, control]).

Protocol (nested, RL-test never touched):
  train env  = CascadeEnv on inner_train(fold)  with soft decomposed reward (constants from outer_train)
  early stop = greedy inner_val(fold) official J_mu, evaluated every update (2,048 steps) incl. update 0
  report     = the best-inner_val checkpoint evaluated ONCE on outer_test(fold) (OOF), plus the untrained
               (update 0) policy on outer_test for the "before training" comparison.
Outputs (job dir): result.json, curve.json, best.pt (model), mid.pt (model+opt, update 12),
final.pt (model+opt), done.flag.
"""
import argparse
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
AEC = os.path.expanduser("~/aecrl")
sys.path.insert(0, AEC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rl import cpu_guard  # noqa: E402,F401  (sets threads, no CUDA)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.data import DEP, DEP2, Table  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold, evaluate  # noqa: E402
from ppo import PPO, PPOConfig, PPOPolicy, param_sha  # noqa: E402

SETTINGS = {  # name: (B, mu multiple of mu*, arms)
    "P2": (3, 0.0, DEP), "P1": (3, 0.5, DEP), "M1": (3, 1.0, DEP),
    "B1m0": (1, 0.0, DEP), "B1m05": (1, 0.5, DEP), "K2m0": (2, 0.0, DEP2),
}
KEEP = ("IF", "CR", "EMR", "J", "J_mu", "ret", "cost_min", "n_arms", "tool_calls", "ep_len", "identity_rate",
        "prestop_rate", "arm_dist", "norm_entropy", "IF_micro", "CR_micro")


def small(res):
    return {k: res[k] for k in KEEP if k in res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="P1", choices=list(SETTINGS))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--c2", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control", default="none", choices=["none", "shuffle"],
                    help="shuffle: permute reward rows among training clips (reward-shuffle control)")
    ap.add_argument("--steps", type=int, default=51200)
    ap.add_argument("--hidden", default="64,64")
    ap.add_argument("--final", action="store_true",
                    help="final model for RL-test: fit on all RL-dev, train on dev_inner.inner_train, select on dev_inner.inner_val; never touches RL-test (FREEZE.json)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done.flag")):
        print("done already"); return
    t0 = time.time()
    B, mm, arms = SETTINGS[a.setting]
    tab = Table()
    mu = mm * tab.mu_star
    if a.final:   # featurizer/reward on all RL-dev; test slot = inner_val so RL-test is never read here
        feat, R, r_max = build_fold(tab, None, arms, reward="soft")
        tr_ids, va_ids = list(tab.splits["dev_inner"]["inner_train"]), list(tab.splits["dev_inner"]["inner_val"])
        te_ids = va_ids; a.fold = 5
    else:
        feat, R, r_max = build_fold(tab, a.fold, arms, reward="soft", fit_split="outer_train")
        tr_ids = tab.split_ids("inner_train", a.fold)
        va_ids = tab.split_ids("inner_val", a.fold)
        te_ids = tab.split_ids("outer_test", a.fold)
    Rtr = R
    if a.control == "shuffle":
        Rtr = R.copy()
        rows = tab.idx(tr_ids)
        perm = np.random.RandomState(777 + a.seed).permutation(rows)
        Rtr[rows] = R[perm]                                    # reward decoupled from the observation
    seed = a.seed + 1000 * a.fold
    np.random.seed(seed)
    env = CascadeEnv(tab, feat, tr_ids, arms, B, mu, Rtr, seed=seed)
    env_val = CascadeEnv(tab, feat, va_ids, arms, B, mu, R)
    env_tr_eval = CascadeEnv(tab, feat, tr_ids, arms, B, mu, Rtr)
    env_te = CascadeEnv(tab, feat, te_ids, arms, B, mu, R)
    hidden = tuple(int(h) for h in a.hidden.split(",")) if a.hidden else ()
    cfg = PPOConfig(eps=a.eps, c2=a.c2, total_steps=a.steps, hidden=hidden)
    agent = PPO(env.obs_dim, env.n_actions, cfg, seed=seed)

    def ev(e, greedy=True):
        return evaluate(PPOPolicy(agent.ac, greedy=greedy, seed=seed), e)

    curve = []
    v0, _ = ev(env_val); tr0, _ = ev(env_tr_eval)
    te0g, rec0g = ev(env_te, True); te0s, rec0s = ev(env_te, False)
    curve.append(dict(update=0, steps=0, val=small(v0), train=small(tr0)))
    best = v0["J_mu"]; best_upd = 0
    agent.save(os.path.join(a.out, "best.pt"), with_opt=False, extra=dict(val_J_mu=best))
    state = env.reset()[0], env.action_mask()
    n_upd = cfg.total_steps // cfg.rollout
    for u in range(1, n_upd + 1):
        state, ep = agent.collect(env, state)
        st = agent.update()
        vr, _ = ev(env_val); trr, _ = ev(env_tr_eval)
        row = dict(update=u, steps=agent.steps, **st, roll_ret=float(np.mean(ep["ret"])) if ep["ret"] else None,
                   roll_prestop=float(np.mean(ep["prestop"])) if ep["prestop"] else None,
                   roll_identity=float(np.mean(ep["identity"])) if ep["identity"] else None,
                   roll_cost=float(np.mean(ep["cost"])) if ep["cost"] else None,
                   roll_len=float(np.mean(ep["len"])) if ep["len"] else None, n_ep=len(ep["ret"]),
                   val=small(vr), train=small(trr))
        curve.append(row)
        if vr["J_mu"] > best + 1e-9:
            best, best_upd = vr["J_mu"], u
            agent.save(os.path.join(a.out, "best.pt"), with_opt=False, extra=dict(val_J_mu=best))
        if u == n_upd // 2:
            agent.save(os.path.join(a.out, "mid.pt"), with_opt=True)
        print("u%02d steps %d ret %.4f vJmu %.2f trJmu %.2f kl %.4f clip %.3f Hn %.3f id %.2f pre %.2f (%.0fs)" % (
            u, agent.steps, row["roll_ret"] or 0, vr["J_mu"], trr["J_mu"], st["approx_kl"], st["clip_frac"],
            st["norm_entropy"], row["roll_identity"] or 0, row["roll_prestop"] or 0, time.time() - t0), flush=True)
    sha_final = agent.save(os.path.join(a.out, "final.pt"), with_opt=True)
    fin_te, _ = ev(env_te, True)

    # ---- restore checks: best.pt and final.pt reload bit-exactly and reproduce their evaluation ----
    ac_b, st_b = PPO.load_model(os.path.join(a.out, "best.pt"), env.obs_dim, env.n_actions)
    agent.ac.load_state_dict(ac_b.state_dict())
    vb, _ = ev(env_val)
    restore_ok = abs(vb["J_mu"] - st_b["val_J_mu"]) < 1e-9
    teb, recb = ev(env_te, True)                               # OOF report of the selected (best-val) model
    teb_s, recb_s = ev(env_te, False)
    ac_f, st_f = PPO.load_model(os.path.join(a.out, "final.pt"), env.obs_dim, env.n_actions)
    final_restore_ok = st_f["sha"] == sha_final and "opt" in st_f
    res = dict(args=vars(a), cfg=cfg.dict(), B=B, mu=mu, mu_mult=mm, arms=list(arms), best_update=best_upd,
               best_val_J_mu=best, restore_ok=bool(restore_ok), final_restore_ok=bool(final_restore_ok),
               val_init=small(v0), test_init_greedy=small(te0g), test_init_stoch=small(te0s),
               test_best=small(teb), test_best_stoch=small(teb_s), test_final=small(fin_te),
               rows=[int(x) for x in recb["row"]], choice=[int(x) for x in recb["choice"]],
               cost=[float(x) for x in recb["cost"]], choice_stoch=[int(x) for x in recb_s["choice"]],
               cost_stoch=[float(x) for x in recb_s["cost"]],
               choice_init_g=[int(x) for x in rec0g["choice"]], cost_init_g=[float(x) for x in rec0g["cost"]],
               choice_init_s=[int(x) for x in rec0s["choice"]], cost_init_s=[float(x) for x in rec0s["cost"]],
               sec=time.time() - t0)
    json.dump(curve, open(os.path.join(a.out, "curve.json"), "w"), default=float)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), default=float)
    open(os.path.join(a.out, "done.flag"), "w").write("ok\n")
    print("DONE best_upd %d val %.2f test %.2f restore %s (%.0fs)" % (best_upd, best, teb["J_mu"], restore_ok, time.time() - t0))


if __name__ == "__main__":
    main()
