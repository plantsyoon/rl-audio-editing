# -*- coding: utf-8 -*-
"""State-sufficiency diagnostic (no RL): how well does each state block predict the clairvoyant best output?
Target y_i = argmax_j R_ij over {identity, E15, E12, E13} (soft training reward, outer_train constants).
Model: multinomial logistic regression (C chosen on inner_train->inner_val from {0.01,0.1,1}), fit on
outer_train, scored on outer_test (OOF over 5 folds). Reports top-1 accuracy, OOF macro J (official, majority)
of submitting the predicted output (all arms assumed executed, mu=0 -> Track-A plug-in) and regret vs oracle.
Two context types: 'x' = initial state only; 'x+phi' = x plus trace phi of all 3 arms (post-hoc ceiling).
  python diag_predict.py  -> results/diag_predict.json
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl"))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from rl.data import DEP, Table, macro_metrics, per_clip_J  # noqa: E402
from rl.evaluate import build_fold  # noqa: E402
from rl.stats import paired_bootstrap  # noqa: E402
from statefeat import STATES, StateFeat  # noqa: E402

tab = Table()
VARS = sys.argv[1:] or ["T", "TS", "TSC", "SCP", "S1_bge", "S1_bge_rp", "S1_e5", "S1_clapt", "S2_bge", "S2_clapt",
                        "full_noise32"]
out = {}
cols_all = [0] + tab.arm_cols(DEP)
for v in VARS + ["const"]:
    for ctx in ("x", "x+phi"):
        rows, ch, acc = [], [], []
        for f in range(5):
            feat, R, _ = build_fold(tab, f, DEP)
            tr = tab.idx(tab.split_ids("outer_train", f)); te = tab.idx(tab.split_ids("outer_test", f))
            itr = tab.idx(tab.split_ids("inner_train", f)); iva = tab.idx(tab.split_ids("inner_val", f))
            if v == "const":
                X = np.zeros((tab.N, 1), np.float32)
            else:
                spec = dict(STATES[v]); spec["dyn"] = "none"
                X = StateFeat(feat, tab, tr, spec).X
            if ctx == "x+phi":
                X = np.concatenate([X, feat.PHI.reshape(tab.N, -1)], 1)
            y = np.argmax(R[:, cols_all], 1)
            best, bC = -1, None
            for C in (0.01, 0.1, 1.0):
                m = LogisticRegression(C=C, max_iter=2000).fit(X[itr], y[itr])
                s = R[iva, np.array(cols_all)[m.predict(X[iva])]].mean()
                if s > best:
                    best, bC = s, C
            m = LogisticRegression(C=bC, max_iter=2000).fit(X[tr], y[tr])
            p = m.predict(X[te])
            rows += te.tolist(); ch += np.array(cols_all)[p].tolist(); acc += (p == y[te]).tolist()
        rows, ch = np.array(rows), np.array(ch); o = np.argsort(rows); rows, ch = rows[o], ch[o]
        mm = macro_metrics(tab, rows, ch)
        out["%s|%s" % (v, ctx)] = dict(acc=float(np.mean(acc)), J=mm["J"], IF=mm["IF"], CR=mm["CR"],
                                      clip=per_clip_J(tab, rows, ch).tolist())
        print(v, ctx, "acc %.3f J %.2f" % (np.mean(acc), mm["J"]), flush=True)
# clairvoyant oracle (upper bound) under the majority-vote per-clip contribution
Rm = per_clip_J(tab, rows, np.zeros(len(rows), int))
best = np.max(np.stack([per_clip_J(tab, rows, np.full(len(rows), c)) for c in cols_all]), 0)
out["oracle_J_upper"] = float(best.mean())
strata = tab.meta_complexity[rows]
for k in list(out):
    if "|" in k and not k.startswith("T|"):
        ref = "T|" + k.split("|")[1]
        if ref in out:
            out[k]["vs_T"] = paired_bootstrap(out[k]["clip"], out[ref]["clip"], strata, 10000, seed=0)
for k in out:
    if isinstance(out[k], dict):
        out[k].pop("clip", None)
json.dump(out, open(os.path.join(HERE, "results", "diag_predict.json"), "w"), indent=1)
print("oracle J upper %.2f" % out["oracle_J_upper"])
