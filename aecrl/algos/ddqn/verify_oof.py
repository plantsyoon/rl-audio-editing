# -*- coding: utf-8 -*-
"""Checkpoint restore + pipeline consistency: reload the selected best.pt of every fold (seed 0..4) and run the
shared rl.evaluate.evaluate_oof; the result must equal the OOF assembled from the training jobs' records."""
import json
import os
import sys

ALG = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/aecrl")); sys.path.insert(0, ALG)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from rl import cpu_guard  # noqa: E402,F401
import numpy as np  # noqa: E402

import analyze as AN  # noqa: E402
from ddqn import DDQN  # noqa: E402
from rl.data import DEP  # noqa: E402
from rl.evaluate import evaluate_oof  # noqa: E402

out = {}
tab = AN.TAB()
for mm in (0.5, 0.0):
    tag = "main_B3_mu%.2f" % mm; mu = mm * tab.mu_star
    sel = json.load(open(os.path.join(AN.RUNS, tag, "selection.json")))["per_fold"]
    for seed in range(5):
        mk = lambda c, seed=seed: DDQN.load(os.path.join(AN.RUNS, tag, AN.cfg_name(*sel[str(c["fold"])]), "f%d_s%d" % (c["fold"], seed), "best.pt"))
        r, _ = evaluate_oof(mk, tab, DEP, 3, mu)
        S = [s for s in AN.load(tag) if s["seed"] == seed]
        o = AN.oof(S, "best", {int(f): AN.cfg_name(*v) for f, v in sel.items()})
        m = AN.metr(o, mu)
        same = np.array_equal(r["rows"], o["rows"]) and abs(r["J_mu"] - m["J_mu"]) < 1e-9 and abs(r["J"] - m["J"]) < 1e-9
        out["%s_s%d" % (tag, seed)] = dict(evaluate_oof_J=r["J"], evaluate_oof_Jmu=r["J_mu"], records_Jmu=m["J_mu"], identical=bool(same))
        print(tag, seed, r["J"], r["J_mu"], m["J_mu"], same, flush=True)
json.dump(out, open(os.path.join(ALG, "verify_oof.json"), "w"), indent=1)
print("ALL IDENTICAL", all(v["identical"] for v in out.values()))
