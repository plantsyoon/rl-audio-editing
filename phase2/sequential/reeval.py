# -*- coding: utf-8 -*-
"""Re-evaluate SAVED RL checkpoints (no retraining) on outer_test to get full per-clip trajectories
(action sequence, executed set, cost, wall). Checks the re-evaluated choice == stored result choice.
  python reeval.py --algo reinforce --B 3   (B=1: runs/B1, B=2: phase2 runs/rf_B2, B=3: runs/sel)
  python reeval.py --algo ppo --B 3         (B=3: runs/grid/P1, B=1: runs/explore/B1m05)
"""
import argparse
import importlib.util
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.expanduser("~/aecrl")
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
from rl.data import DEP, Table  # noqa: E402
from rl.env import CascadeEnv  # noqa: E402
from rl.evaluate import build_fold  # noqa: E402

RFD = os.path.join(ROOT, "algos/reinforce")
PPOD = os.path.join(ROOT, "algos/PPO-clip (masked, GAE) — Track B 주 알고리즘")
HERE = os.path.dirname(os.path.abspath(__file__))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.path.insert(0, os.path.dirname(path)); spec.loader.exec_module(m)
    return m


def run_episodes(policy_act, env, rows):
    out = []
    for i in rows:
        obs, info = env.reset(clip=int(i)); acts = []; done = False
        while not done:
            mask = env.action_mask()
            a = policy_act(obs, mask, info); acts.append(int(a))
            obs, r, done, info = env.step(a)
        out.append(dict(row=int(i), acts=acts, choice=int(info["submitted"]), cost=float(info["cum_cost"]),
                        executed=info["executed"].astype(int).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["reinforce", "ppo"], required=True)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--mu_mult", type=float, default=0.5)
    a = ap.parse_args()
    tab = Table(); mu = a.mu_mult * tab.mu_star
    recs = {}; mism = 0
    for f in range(5):
        feat, R, _ = build_fold(tab, f, DEP)
        te = tab.split_ids("outer_test", f)
        env = CascadeEnv(tab, feat, te, DEP, a.B, mu, R)
        rows = tab.idx(te)
        for s in range(5):
            if a.algo == "reinforce":
                rf = load_mod("reinforce", os.path.join(RFD, "reinforce.py"))
                c = json.load(open(os.path.join(RFD, "sel.json")))["mu%.2f" % a.mu_mult][str(f)]
                cfg = c["cfg"].replace("_B3_", "_B%d_" % a.B)
                d = {3: os.path.join(RFD, "runs/sel", cfg), 1: os.path.join(RFD, "runs/B1", cfg),
                     2: os.path.join(HERE, "runs/rf_B2")}[a.B]
                jd = os.path.join(d, "f%d_s%d" % (f, s))
                net = rf.PolicyNet(env.obs_dim, env.n_actions, (64, 64))
                net.load_state_dict(torch.load(os.path.join(jd, "best.pt"), weights_only=False)["pi"])
                pol = rf.GreedyPolicy(net)
                stored = json.load(open(os.path.join(jd, "result.json")))["test_best"]
            else:
                pm = load_mod("ppo", os.path.join(PPOD, "ppo.py"))
                sel = json.load(open(os.path.join(PPOD, "runs/selection.json")))["P1"][str(f)]
                hp = "e%g_c%g" % (sel[0], sel[1])
                base = {3: "runs/grid/P1", 1: "runs/explore/B1m05"}[a.B]
                jd = os.path.join(PPOD, base, "f%d" % f, hp, "s%d" % s)
                ac, _ = pm.PPO.load_model(os.path.join(jd, "best.pt"), env.obs_dim, env.n_actions)
                pol = pm.PPOPolicy(ac, greedy=True)
                stored = json.load(open(os.path.join(jd, "result.json")))
            ep = run_episodes(lambda o, m, i: pol.act(o, m, i), env, rows)
            st = dict(zip(stored["rows"], stored["choice"]))
            mism += sum(int(st[e["row"]] != e["choice"]) for e in ep)
            recs.setdefault(s, []).extend(ep)
    os.makedirs(os.path.join(HERE, "runs/reeval"), exist_ok=True)
    fn = os.path.join(HERE, "runs/reeval/%s_B%d_mu%.2f.json" % (a.algo, a.B, a.mu_mult))
    json.dump(dict(algo=a.algo, B=a.B, mu=mu, mismatch_vs_stored=mism, seeds={str(k): v for k, v in recs.items()}), open(fn, "w"))
    print(fn, "mismatch", mism)


if __name__ == "__main__":
    main()
