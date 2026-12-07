# H-A4-1 check: precision of pre-stop under each A1 reward (own early stop), OOF, 5-seed mean
import glob, json, os, sys, numpy as np
sys.path.insert(0, os.path.expanduser("~/aecrl"))
from rl.data import Table, reward_matrix
tab = Table(); ALL = [0, 1, 2, 3]
out = {}
for d in sorted(glob.glob("runs/A1/*")):
    fp, idr, pre = [], [], []
    for s in range(5):
        rows, ch, ps = [], [], []
        for f in range(5):
            t = json.load(open("%s/f%d_s%d/result.json" % (d, f, s)))["test_own"]
            rows += t["rows"]; ch += t["choice"]; ps += t["prestop"]
        rows = np.array(rows); ps = np.array(ps, bool)
        R, _ = reward_matrix(tab, rows, kind="maj"); J = R[rows][:, ALL]
        better = J[:, 1:].max(1) > J[:, 0] + 1e-12
        fp.append(100 * better[ps].mean() if ps.any() else np.nan); pre.append(100 * ps.mean())
        idr.append(100 * (better & ps).mean())
    out[os.path.basename(d)] = dict(prestop=float(np.mean(pre)), false_prestop_given_prestop=float(np.nanmean(fp)), missed_by_prestop_all=float(np.mean(idr)))
json.dump(out, open("results/a1_prestop.json", "w"), indent=1)
for k, v in out.items(): print("%-18s prestop %5.1f  P(better edit|prestop) %5.1f  missed(all) %5.1f" % (k, v["prestop"], v["false_prestop_given_prestop"], v["missed_by_prestop_all"]))
