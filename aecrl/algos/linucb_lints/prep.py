# -*- coding: utf-8 -*-
"""Comparator cache for one outer fold (Track A, B=K, mu=0): choices of E15, best-single(train), plug-in ridge,
DP plug-in (FQI) on inner_train / inner_val / outer_test rows.  -> cache/comp_{arms}_f{fold}.npz
Run: python prep.py --fold k [--arms DEP|DEP2]
"""
import argparse, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
ROOT = os.path.expanduser("~/aecrl"); sys.path.insert(0, ROOT)
from rl.data import DEP, DEP2, Table  # noqa
from rl.evaluate import build_fold  # noqa
from rl import baselines as BL  # noqa
from rl.dp_plugin import DPPlugIn  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int); ap.add_argument("--arms", default="DEP")
a = ap.parse_args()
ARMS = DEP if a.arms == "DEP" else DEP2
t0 = time.time()
tab = Table(); k = a.fold
feat, R, r_max = build_fold(tab, k, ARMS)
cols = tab.arm_cols(ARMS); K = len(cols)
fit = tab.idx(tab.split_ids("outer_train", k)); itr = tab.idx(tab.split_ids("inner_train", k))
iva = tab.idx(tab.split_ids("inner_val", k)); ote = tab.idx(tab.split_ids("outer_test", k))
bs_in = BL.BestSingle(tab, itr, cols, 0.0)        # best single on the stream the bandit sees (inner_train)
bs_out = BL.BestSingle(tab, fit, cols, 0.0)       # best single on outer_train (OOF comparator)
pr = BL.PlugInTrackA(tab, feat, R, itr, iva, fit)
dp = DPPlugIn(tab, feat, R, tab.cost["tool"], 0.0, K, fit, itr, iva)
def pr_choice(rows):
    P = np.stack([m.predict(pr._design(rows, j)) for j, m in enumerate(pr.models)], 1)
    return np.array([0] + cols)[P.argmax(1)]
out = dict(cols=np.array(cols), bs_in_col=cols[bs_in.k], bs_out_col=cols[bs_out.k], dp_spec=str(dp.spec),
           pr_alpha=pr.alpha)
for nm, rows in (("itr", itr), ("iva", iva), ("ote", ote)):
    out["rows_" + nm] = rows
    out["dp_" + nm] = dp.model.rollout(rows)[0]
    out["pr_" + nm] = pr_choice(rows)
np.savez(os.path.join(HERE, "cache", "comp_%s_f%d.npz" % (a.arms, k)), **out)
print("fold", k, a.arms, "bs_in", tab.arms[out["bs_in_col"]], "dp", dp.spec, "pr alpha", pr.alpha, "%.0fs" % (time.time() - t0))
