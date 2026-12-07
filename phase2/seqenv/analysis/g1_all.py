# -*- coding: utf-8 -*-
"""G1 exactly as written in PREREG on all 120 clips: per clip, S1 and ALL its executed repair nodes (S2, and S3 where
the clip has depth 2) -> v1-best node, scored with v23, minus S1 v23 (no cost). Also the same split by subset."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/aecrl"))
import seqlib as L
from rl.stats import paired_bootstrap

meta = L.load_meta()
nodes = L.load_tree(["smoke", "p105", "L2x"])
by = {}
for k, n in nodes.items():
    by.setdefault(n["episode_id"], {})[n["node"]] = n
rows = []
for c, d in sorted(by.items()):
    cand = [x for x in d if x.startswith("S1") and x != "S1r" and d[x].get("score")]
    if "S1" not in cand:
        continue
    v1 = {x: L.value(d[x]["score"], "v1") for x in cand}
    top = max(v1.values()); ties = [x for x in cand if abs(v1[x] - top) < 1e-9]
    g = lambda b: L.value(d[b]["score"], "v23") - L.value(d["S1"]["score"], "v23")
    b = max(cand, key=lambda x: v1[x])
    rows.append(dict(clip=c, cat=meta[c]["complexity"], depth2=any(x.count(".") == 2 for x in cand), g=g(b), best=b,
                     g_tie_S1first=g("S1" if "S1" in ties else ties[0]), g_tie_deepest=g(sorted(ties, key=lambda x: -x.count("."))[0]),
                     g_tie_mean=float(np.mean([g(x) for x in ties])), n_ties=len(ties)))
out = {}
for nm, sel in (("all", lambda r: True), ("depth2 clips", lambda r: r["depth2"]), ("depth1-only clips", lambda r: not r["depth2"])):
    R = [r for r in rows if sel(r)]
    bt = paired_bootstrap([r["g"] for r in R], np.zeros(len(R)), strata=[r["cat"] for r in R])
    out[nm] = dict(n=len(R), **bt, ties_frac=float(np.mean([r["n_ties"] > 1 for r in R])))
    print(nm, len(R), "%.2f [%.2f, %.2f] p=%.4f" % (bt["mean"], bt["lo"], bt["hi"], bt["p_two"]), "tie>1 %.0f%%" % (100 * out[nm]["ties_frac"]))
    for tv in ("g_tie_S1first", "g_tie_deepest", "g_tie_mean"):
        b2 = paired_bootstrap([r[tv] for r in R], np.zeros(len(R)), strata=[r["cat"] for r in R])
        out[nm][tv] = b2
        print("   ", tv, "%.2f [%.2f, %.2f] p=%.4f" % (b2["mean"], b2["lo"], b2["hi"], b2["p_two"]))
json.dump(out, open(os.path.join(L.ROOT, "analysis", "results", "g1_all120.json"), "w"), indent=1)
