# -*- coding: utf-8 -*-
"""Cross-environment reproducibility: local (Windows, torch 2.11) A1 runs vs server (torch 2.5.1+cpu) A1 runs,
same script/split/seed. -> results/repl_check.json"""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}; same = 0; tot = 0; dJ = []
for f in glob.glob(os.path.join(HERE, "runs", "A1", "*", "f*_s*", "result.json")):
    rel = os.path.relpath(f, HERE); g = os.path.join(HERE, "_server_copy", rel)
    if not os.path.exists(g):
        continue
    a, b = json.load(open(f))["test_own"], json.load(open(g))["test_own"]
    tot += 1; same += a["choice"] == b["choice"]; dJ.append(a["J"] - b["J"])
    cfg = rel.split(os.sep)[2]
    out.setdefault(cfg, []).append(a["J"] - b["J"])
dJ = np.array(dJ)
res = dict(n_runs=tot, identical_choices=int(same), mean_dJ=float(dJ.mean()), sd_dJ=float(dJ.std()), max_abs_dJ=float(np.abs(dJ).max()),
           per_cfg_mean_dJ={k: float(np.mean(v)) for k, v in sorted(out.items())})
json.dump(res, open(os.path.join(HERE, "results", "repl_check.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_cfg_mean_dJ"}, indent=1))
