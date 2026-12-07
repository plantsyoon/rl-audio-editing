# -*- coding: utf-8 -*-
"""EXPLORATORY (post hoc, not pre-registered): judge-noise analysis with 2 extra independent judge passes (A, B) on the
STOP outputs of S0, S1, S1.RR, S1.RV for 120 clips. Pre-registered gate verdicts are NOT changed by this.
Selection with the original pass (P0), evaluation with the mean of the independent passes A and B -> independent-call crossfit.
"""
import json
import os

import numpy as np

from gates import MU_PTS, boot, cost_min, load, scored

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
T = load()
SA = json.load(open(ROOT + "/pilot/rescore_passA/judge/scores.json")) if os.path.exists(ROOT + "/pilot/rescore_passA/judge/scores.json") else {}
SB = json.load(open(ROOT + "/pilot/rescore_passB/judge/scores.json")) if os.path.exists(ROOT + "/pilot/rescore_passB/judge/scores.json") else {}


def v(s, kind):
    IF, CR = (s.get("IF"), s.get("CR")) if kind == "maj" else (s.get("IF_" + kind), s.get("CR_" + kind))
    if IF is None and CR is None:
        return np.nan
    if IF is None:
        return 100 * CR
    if CR is None:
        return 100 * IF
    return 100 * (0.5 * IF + 0.5 * CR)


def v0(n, kind):
    s = dict(IF=n.get("IF"), CR=n.get("CR"))
    for k, x in (n.get("reward_components") or {}).items():
        s[k] = x
    return v(s, kind)


NODES = ("S0", "S1", "S1.RR", "S1.RV")
C = [c for c, t in T.items() if all(scored(t.get(k)) for k in NODES)]
cat = {c: T[c]["S1"]["category"] for c in C}
out = dict(n_clips=len(C), passes=dict(A=len(SA), B=len(SB)))
P = {}            # P[pass][node] -> array over clips (soft V)
for nm in ("P0", "A", "B"):
    P[nm] = {}
    for k in NODES:
        vals = []
        for c in C:
            n = T[c][k]
            if nm == "P0":
                vals.append(v0(n, "soft"))
            else:
                S = SA if nm == "A" else SB
                s = S.get("%s|%s" % (c, n["stop_output_hash"]))
                vals.append(v(s, "soft") if s else np.nan)
        P[nm][k] = np.array(vals)
# reliability per node type
rel = {}
for k in NODES:
    r = {}
    for a, b in (("P0", "A"), ("P0", "B"), ("A", "B")):
        x, y = P[a][k], P[b][k]; ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() > 3:
            r["%s-%s" % (a, b)] = dict(n=int(ok.sum()), r=float(np.corrcoef(x[ok], y[ok])[0, 1]), mean_abs=float(np.abs(x[ok] - y[ok]).mean()),
                                        mean_diff=float((y[ok] - x[ok]).mean()))
    rel[k] = r
out["reliability_soft"] = rel
# averaged (P0 + A + B) and independent-eval (A+B) values
AV = {k: np.nanmean(np.stack([P["P0"][k], P["A"][k], P["B"][k]]), 0) for k in NODES}
AB = {k: np.nanmean(np.stack([P["A"][k], P["B"][k]]), 0) for k in NODES}
st = [cat[c] for c in C]
diffs = {}
for nm, (a, b) in {"RV-RR": ("S1.RV", "S1.RR"), "S1-S0": ("S1", "S0"), "RR-S1": ("S1.RR", "S1"), "RV-S1": ("S1.RV", "S1")}.items():
    diffs[nm] = dict(single_pass_P0=boot(P["P0"][a] - P["P0"][b], st), averaged_3pass=boot(AV[a] - AV[b], st),
                     mean_abs_single=float(np.nanmean(np.abs(P["P0"][a] - P["P0"][b]))), mean_abs_averaged=float(np.nanmean(np.abs(AV[a] - AV[b]))))
out["action_differences_soft"] = diffs
# exploratory G1 (depth-1 repairs only) and G2 with independent-call crossfit: select on P0, evaluate on mean(A,B)
cost = {k: np.array([cost_min(T[c][k]) for c in C]) for k in NODES}
sel = np.where(P["P0"]["S1.RV"] >= P["P0"]["S1.RR"], 1, 0)
best_rep = np.where(sel == 1, AB["S1.RV"], AB["S1.RR"])
best_rep = np.where(np.maximum(P["P0"]["S1.RV"], P["P0"]["S1.RR"]) > P["P0"]["S1"], best_rep, AB["S1"])
out["G1_exploratory_depth1_independent_crossfit"] = boot(best_rep - AB["S1"], st)
opts = ["STOP", "UNDO", "REROUTE", "REPAIR_VERIFY"]
key = {"STOP": "S1", "UNDO": "S0", "REROUTE": "S1.RR", "REPAIR_VERIFY": "S1.RV"}
def U(src, o):
    k = key[o]; c_ = cost["S1"] if o == "UNDO" else cost[k]
    return src[k] - MU_PTS * c_
U0 = np.stack([U(P["P0"], o) for o in opts], 1); UAB = np.stack([U(AB, o) for o in opts], 1)
pick = np.nanargmax(U0, 1); bf = int(np.nanargmax(np.nanmean(UAB, 0)))
out["G2_exploratory_independent_crossfit"] = dict(**boot(UAB[np.arange(len(C)), pick] - UAB[:, bf], st), best_fixed=opts[bf],
                                                  mean_U_AB=dict(zip(opts, map(float, np.nanmean(UAB, 0)))),
                                                  frac_pick_differs=float((pick != np.bincount(pick).argmax()).mean()))
# how much of the original-pass per-clip action preference survives re-judging?
pr0 = np.sign(P["P0"]["S1.RV"] - P["P0"]["S1.RR"]); prAB = np.sign(AB["S1.RV"] - AB["S1.RR"])
ok = (pr0 != 0) & (prAB != 0)
out["RV_vs_RR_preference_agreement_P0_vs_AB"] = float((pr0[ok] == prAB[ok]).mean()) if ok.any() else None
json.dump(out, open(ROOT + "/results_rescore_exploratory.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
