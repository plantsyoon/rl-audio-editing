# -*- coding: utf-8 -*-
"""Training curves (inner_val, greedy, official metrics) for run_w.py / run_ppo_w.py jobs.
  python curves_w.py --tag A2 --pattern "w0.6_*_mu0.5" "w0.6_b0_mu0.5@A1" --out A2
-> figs/<out>_curves.png, results/<out>_stability.json (seed sd of OOF metrics + best-step stats)"""
import argparse, glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="A2"); ap.add_argument("--pattern", nargs="+", default=["*"])
ap.add_argument("--out", default="A2"); a = ap.parse_args()
dirs = []
for p in a.pattern:
    tag = a.tag
    if "@" in p:
        p, tag = p.split("@")
    dirs += sorted(glob.glob(os.path.join(HERE, "runs", tag, p)))
grid = np.arange(0, 50001, 2000)
fig, ax = plt.subplots(1, 4, figsize=(19, 4.2)); stab = {}
cm = plt.get_cmap("tab10")
for i, d in enumerate(dirs):
    arr = {k: [] for k in ("IF", "CR", "EMR", "identity_rate")}; steps = []
    for c in glob.glob(os.path.join(d, "f*_s*", "curves.json")):
        cv = json.load(open(c)); key = "step" if "step" in cv[0] else "update"
        st = np.array([x[key] for x in cv]) * (1 if key == "step" else 2048)
        for k in arr:
            arr[k].append(np.interp(grid, st, [x[k] for x in cv], right=np.nan))
        r = json.load(open(c.replace("curves.json", "result.json"))); steps.append(r.get("step_own", 0))
    nm = os.path.basename(d)
    for j, k in enumerate(arr):
        m = np.nanmean(arr[k], 0) * (100 if k == "identity_rate" else 1)
        ax[j].plot(grid, m, color=cm(i % 10), label=nm); ax[j].set_title("inner_val " + k + " (mean over fold×seed)")
    stab[nm] = dict(best_step_own_mean=float(np.mean(steps)), best_step_own_sd=float(np.std(steps)), n_runs=len(steps),
                    final_val_IF_sd=float(np.nanstd([x[-1] if np.isfinite(x[-1]) else x[np.isfinite(x)][-1] for x in arr["IF"]])))
for x in ax:
    x.grid(alpha=.3); x.set_xlabel("env steps")
ax[0].legend(fontsize=7)
fig.tight_layout(); os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figs", "%s_curves.png" % a.out), dpi=120)
json.dump(stab, open(os.path.join(HERE, "results", "%s_stability.json" % a.out), "w"), indent=1)
print(json.dumps(stab, indent=1))
