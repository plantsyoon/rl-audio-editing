# -*- coding: utf-8 -*-
"""P2 (false-prestop study with real edit-result features). Decision after the initial edit is executed:
keep S1 (STOP) or revert to the original (UNDO). Compare a ridge classifier on
  P0-like: text + original-audio features (what is known BEFORE editing), and
  P2:      text + original audio + ACTUAL first-edit result features (S1 audio change + S1 trace), observed only after the edit.
Target: v1 utility difference U(STOP)-U(UNDO); evaluation: v23 utility (crossfit), category-stratified 5-fold CV, clip bootstrap.
Initial-edit cost is paid in both branches (the edit was executed), so the comparison isolates the revert decision.
"""
import json
import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from gates import V, boot, cost_min, load, scored
from seqenv import audio_feats, change_feats, trace_feats

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
rng = np.random.RandomState(0)
T = load()
C = [c for c, t in T.items() if scored(t.get("S0")) and scored(t.get("S1"))]
cat = np.array([T[c]["S1"]["category"] for c in C])
txt = [T[c]["S1"]["instruction"] for c in C]
X0, X1 = [], []
for c in C:
    s0, s1 = T[c]["S0"], T[c]["S1"]
    tr = json.load(open(s1["trace"])) if s1.get("trace") and os.path.exists(s1["trace"]) else None
    f0 = audio_feats(s0["output_wav"])
    X0.append(f0)
    X1.append(np.concatenate([f0, audio_feats(s1["output_wav"]) - f0, change_feats(s0["output_wav"], s1["output_wav"]), trace_feats(tr)]))
X0, X1 = np.nan_to_num(np.array(X0)), np.nan_to_num(np.array(X1))
d1 = np.array([V(T[c]["S1"], "v1") - V(T[c]["S0"], "v1") for c in C])          # STOP - UNDO (same cost)
d23 = np.array([V(T[c]["S1"], "v23") - V(T[c]["S0"], "v23") for c in C])
folds = np.zeros(len(C), int)
for s in np.unique(cat):
    ix = np.flatnonzero(cat == s); rng.shuffle(ix); folds[ix] = np.arange(len(ix)) % 5
res = {}; G = {}
for nm, X in (("P0_text+orig_audio", X0), ("P2_+first_edit_result", X1)):
    keep = np.zeros(len(C), bool); pred = np.zeros(len(C))
    for k in range(5):
        tr_, te = folds != k, folds == k
        tv = TfidfVectorizer(min_df=2).fit([txt[i] for i in np.flatnonzero(tr_)])
        svd = TruncatedSVD(n_components=8, random_state=0)
        Ttr = svd.fit_transform(tv.transform([txt[i] for i in np.flatnonzero(tr_)])); Tte = svd.transform(tv.transform([txt[i] for i in np.flatnonzero(te)]))
        mu, sd = X[tr_].mean(0), X[tr_].std(0) + 1e-6
        m = Ridge(alpha=10.0).fit(np.c_[(X[tr_] - mu) / sd, Ttr], d1[tr_])
        pred[te] = m.predict(np.c_[(X[te] - mu) / sd, Tte]); keep[te] = pred[te] > 0
    gain = np.where(keep, d23, 0.0)        # utility relative to always-UNDO (v23)
    G[nm] = gain
    res[nm] = dict(keep_rate=float(keep.mean()), vs_always_UNDO=boot(gain, cat), vs_always_STOP=boot(gain - d23, cat),
                   corr_pred_vs_d23=float(np.corrcoef(pred, d23)[0, 1]),
                   false_revert_rate=float(((~keep) & (d23 > 0)).sum() / max((d23 > 0).sum(), 1)),
                   false_keep_rate=float((keep & (d23 < 0)).sum() / max((d23 < 0).sum(), 1)))
res["P2_minus_P0"] = boot(G["P2_+first_edit_result"] - G["P0_text+orig_audio"], cat)
res["base_rates"] = dict(n=len(C), S1_better_v23=float((d23 > 0).mean()), mean_d23=float(d23.mean()), oracle_keep_gain_vs_UNDO_v1sel=float(np.where(d1 > 0, d23, 0).mean()))
json.dump(res, open(os.path.join(ROOT, "results_p2_prestop.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
