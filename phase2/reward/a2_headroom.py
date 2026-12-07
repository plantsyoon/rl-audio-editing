# -*- coding: utf-8 -*-
"""A2 headroom / information analysis (no RL training). RL-dev only, same outer folds.
 - EM sparsity: fraction of clip x arm with EM=1 (majority), per arm
 - oracle EMR upper bound among executable arms (identity + DEP; B=3 executes all)
 - state information: can a classifier on the policy's observation predict EM / "edit beats identity"?
   logistic regression (and HistGB) fitted on outer_train(k) with the fold featurizer, evaluated on outer_test(k)
   (pooled OOF AUC). Feature sets: x (what the pre-stop decision sees) and x+phi (all arms executed).
-> results/a2_headroom.json, A2_HEADROOM.md
"""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl")); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from rl.data import DEP, Table, reward_matrix
from rl.evaluate import build_fold

tab = Table(); cols = tab.arm_cols(DEP); ALL = [0] + cols
dev = np.sort(tab.idx(tab.split_ids("dev")))
EM = tab.EM[:, ALL]
out = {}
out["EM_rate_per_arm"] = {tab.arms[c]: float(100 * tab.EM[dev, c].mean()) for c in ALL}
out["EM_sparsity_DEP_clipxarm"] = float(100 * tab.EM[dev][:, cols].mean())
out["oracle_EMR_any_of_identity_DEP"] = float(100 * EM[dev].max(1).mean())
out["oracle_EMR_any_of_DEP"] = float(100 * tab.EM[dev][:, cols].max(1).mean())
out["EMR_E15"] = float(100 * tab.EM[dev, 1].mean())
out["share_EM_E15_also_EM_identity"] = float(100 * (tab.EM[dev, 0][tab.EM[dev, 1] == 1]).mean())
# EM vs J alignment: among EM=1 arms, is that arm also the J-best?
Rm, _ = reward_matrix(tab, dev, kind="maj")
J = Rm[dev][:, ALL]
emany = EM[dev].max(1) == 1
jbest_em = EM[dev][np.arange(len(dev)), J.argmax(1)] == 1
out["P(J-best arm has EM=1 | some arm EM=1)"] = float(100 * jbest_em[emany].mean())

targets = {
    "any_DEP_EM": lambda r: tab.EM[r][:, cols].max(1) == 1,
    "E15_EM": lambda r: tab.EM[r, 1] == 1,
    "best_edit_beats_identity(J)": lambda r: (lambda Q: Q[:, 1:].max(1) > Q[:, 0] + 1e-12)(reward_matrix(tab, dev, kind="maj")[0][r][:, ALL]),
    "E15_beats_identity(J)": lambda r: (lambda Q: Q[:, 1] > Q[:, 0] + 1e-12)(reward_matrix(tab, dev, kind="maj")[0][r][:, ALL]),
    "E15_IF_gt_identity_IF": lambda r: np.nan_to_num(tab.IF[r, 1]) > np.nan_to_num(tab.IF[r, 0]),
}
res = {}
for tname, tf in targets.items():
    for fs in ("x", "x+phi"):
        for model in ("logreg", "hgb"):
            P, Y = [], []
            for k in range(5):
                feat, _, _ = build_fold(tab, k, DEP)
                tr = tab.idx(tab.split_ids("outer_train", k)); te = tab.idx(tab.split_ids("outer_test", k))
                F = (lambda r: feat.X[r]) if fs == "x" else (lambda r: np.stack([feat.bandit_context(i) for i in r]))
                ytr, yte = tf(tr).astype(int), tf(te).astype(int)
                clf = (LogisticRegression(C=0.1, max_iter=2000) if model == "logreg"
                       else HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0))
                clf.fit(F(tr), ytr); P += list(clf.predict_proba(F(te))[:, 1]); Y += list(yte)
            P, Y = np.array(P), np.array(Y)
            res["%s|%s|%s" % (tname, fs, model)] = dict(auc=float(roc_auc_score(Y, P)), ap=float(average_precision_score(Y, P)),
                                                      base_rate=float(Y.mean()))
            print(tname, fs, model, res["%s|%s|%s" % (tname, fs, model)], flush=True)
out["predictability_OOF"] = res
json.dump(out, open(os.path.join(HERE, "results", "a2_headroom.json"), "w"), indent=1)
L = ["# A2 headroom·상태 정보 분석 (RL-dev 1,347, 공식 다수결)", ""]
for k, v in out.items():
    if k != "predictability_OOF":
        L.append("- %s: %s" % (k, json.dumps(v) if isinstance(v, dict) else "%.2f" % v))
L += ["", "| 목표 | 특징 | 모형 | OOF AUC | AP | 양성 비율 |", "|---|---|---|---:|---:|---:|"]
for k, v in res.items():
    a, b, c = k.split("|"); L.append("| %s | %s | %s | %.3f | %.3f | %.3f |" % (a, b, c, v["auc"], v["ap"], v["base_rate"]))
open(os.path.join(HERE, "A2_HEADROOM.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
