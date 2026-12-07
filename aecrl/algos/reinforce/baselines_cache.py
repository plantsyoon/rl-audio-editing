# -*- coding: utf-8 -*-
"""Per-clip OOF records of the non-RL baselines for every (B, arms, mu) setting the REINFORCE runs use,
so that aggregate.py can form paired comparisons on exactly the same 1,347 RL-dev clips.
Reuses rl.baselines / rl.dp_plugin unchanged (read-only). Cached in runs/cache/base_<key>.json."""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np  # noqa: E402

from rl import baselines as BL  # noqa: E402
from rl.data import DEP, DEP2, Table  # noqa: E402
from rl.dp_plugin import DPPlugIn  # noqa: E402
from rl.evaluate import evaluate_oof  # noqa: E402

SETTINGS = [(3, "DEP", m) for m in (0.5, 0.0, 1.0, 0.1, 0.25, 0.75, 1.5)] + \
           [(1, "DEP", m) for m in (0.0, 0.5, 1.0)] + [(2, "DEP2", m) for m in (0.0, 0.5)]


def key(B, arms, mm):
    return "B%d_%s_mu%.2f" % (B, arms, mm)


def main():
    tab = Table(); os.makedirs(os.path.join(HERE, "runs/cache"), exist_ok=True)
    only = sys.argv[1:]
    for B, an, mm in SETTINGS:
        k = key(B, an, mm)
        if only and k not in only:
            continue
        fn = os.path.join(HERE, "runs/cache/base_%s.json" % k)
        if os.path.exists(fn):
            continue
        t0 = time.time(); arms = DEP if an == "DEP" else DEP2; mu = mm * tab.mu_star
        M = {"E15": lambda c: BL.AlwaysArm(0, c["K"], "E15"),
             "identity": lambda c: BL.IdentityPolicy(c["K"]),
             "best_single": lambda c: BL.BestSingle(tab, c["fit_idx"], c["cols"], c["mu"], c["cost"], include_identity=c["mu"] > 0),
             "rule_cascade": lambda c: BL.RuleCascade(0, c["K"], tab.phi_names),
             "prestop_x+E15": lambda c: BL.PrestopE15(tab, c["feat"], 0, c["K"], c["R"], c["sel_train_idx"], c["sel_val_idx"],
                                                     c["fit_idx"], c["mu"], c["cost"]),
             "dp_plugin": lambda c: DPPlugIn(tab, c["feat"], c["R"], tab.cost[c["cost"]], c["mu"], c["B"], c["fit_idx"],
                                             c["sel_train_idx"], c["sel_val_idx"])}
        out = {}
        for n, mk in M.items():
            r, rec = evaluate_oof(mk, tab, arms, B, mu)
            out[n] = dict(J=r["J"], J_mu=r["J_mu"], cost_min=r["cost_min"], prestop_rate=r["prestop_rate"],
                          identity_rate=r["identity_rate"], rows=[int(x) for x in rec["row"]],
                          choice=[int(x) for x in rec["choice"]], cost=[float(x) for x in rec["cost"]])
            print(k, n, "%.2f %.2f %.0fs" % (r["J"], r["J_mu"], time.time() - t0), flush=True)
        rs = []
        for s in range(20):
            r, rec = evaluate_oof(lambda c, s=s: BL.RandomPolicy(s + 1000 * (c["fold"] or 0)), tab, arms, B, mu)
            rs.append(dict(J=r["J"], J_mu=r["J_mu"], choice=[int(x) for x in rec["choice"]], cost=[float(x) for x in rec["cost"]]))
        out["random"] = dict(J=float(np.mean([x["J"] for x in rs])), J_mu=float(np.mean([x["J_mu"] for x in rs])),
                             rows=out["E15"]["rows"], seeds=rs)
        json.dump(out, open(fn, "w"))
        print(k, "done %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
