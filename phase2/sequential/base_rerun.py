# -*- coding: utf-8 -*-
"""Re-run the shared non-RL baselines (rl.baselines / rl.dp_plugin, unchanged) through evaluate_oof to keep
full per-clip records (executed set, wall). Needed for C2 (episode stats) and A5 (wall-cost re-ranking).
Checks choices == the REINFORCE study's cached baseline records.
  python base_rerun.py --mu_mult 0.5 --B 3
"""
import argparse, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np
from rl import baselines as BL
from rl.data import DEP, Table
from rl.dp_plugin import DPPlugIn
from rl.evaluate import evaluate_oof

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--mu_mult", type=float, default=0.5); ap.add_argument("--B", type=int, default=3)
ap.add_argument("--only", default="")
a = ap.parse_args()
tab = Table(); mu = a.mu_mult * tab.mu_star; names = tab.phi_names
M = {"identity": lambda c: BL.IdentityPolicy(c["K"]),
     "E15": lambda c: BL.AlwaysArm(0, c["K"], "E15"),
     "rule_cascade": lambda c: BL.RuleCascade(0, c["K"], names),
     "prestop_x+E15": lambda c: BL.PrestopE15(tab, c["feat"], 0, c["K"], c["R"], c["sel_train_idx"], c["sel_val_idx"], c["fit_idx"], c["mu"], c["cost"]),
     "dp_plugin": lambda c: DPPlugIn(tab, c["feat"], c["R"], tab.cost[c["cost"]], c["mu"], c["B"], c["fit_idx"], c["sel_train_idx"], c["sel_val_idx"])}
cache = os.path.expanduser("~/aecrl/algos/reinforce/runs/cache/base_B%d_DEP_mu%.2f.json" % (a.B, a.mu_mult))
ref = json.load(open(cache)) if os.path.exists(cache) else {}
out = {}
for n, mk in M.items():
    if a.only and n not in a.only.split(","):
        continue
    r, rec = evaluate_oof(mk, tab, DEP, a.B, mu)
    mism = None
    if n in ref:
        st = dict(zip(ref[n]["rows"], ref[n]["choice"])); mism = int(sum(st[i] != c for i, c in zip(rec["row"], rec["choice"])))
    out[n] = dict(J=r["J"], J_mu=r["J_mu"], cost_min=r["cost_min"], wall_min=r["wall_min"], mismatch_vs_cache=mism,
                  rows=[int(x) for x in rec["row"]], choice=[int(x) for x in rec["choice"]], cost=[float(x) for x in rec["cost"]],
                  executed=rec["executed"], len=rec["len"], prestop=[bool(x) for x in rec["prestop"]], wall=rec["wall"])
    print(n, "J_mu %.2f mismatch %s" % (r["J_mu"], mism), flush=True)
os.makedirs(os.path.join(HERE, "runs/base"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "runs/base/base_B%d_mu%.2f%s.json" % (a.B, a.mu_mult, ("_" + a.only.replace(",", "_")) if a.only else "")), "w"), default=float)
