# -*- coding: utf-8 -*-
"""Gate evaluation per PREREG_GATES.md (sha256 fa6027ea...). Reads pilot/nodes_all.jsonl (scored).
  python gates.py --tag smoke|final [--collections smoke p105 L2x]
V = 100*(0.5*IF + 0.5*CR) of the STOP-here (post-preserve) output; maj / v1 / v23 / soft versions.
Utility U = V - mu_pts * path cost (minutes), mu_pts = 100*0.5*mu* = 5.093 points per minute.
Clip-level paired bootstrap (stratified by category), 10,000 resamples; Holm over G1-G5.
Also: F4 judge validation (S0 rescored vs logged identity in table.npz), reward variants R0/R1/R2 summaries.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/aecrl"))
sys.path.insert(0, os.path.expanduser("~/aecrl/phase2/seqenv"))
ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
MU_STAR = 0.10185711500643208
MU_PTS = 100 * 0.5 * MU_STAR
rng = np.random.RandomState(0)


def V(n, kind="maj", w=0.5, eta=0.0):
    if kind == "maj":
        IF, CR = n.get("IF"), n.get("CR")
    else:
        rc = n.get("reward_components") or {}
        IF, CR = rc.get("IF_" + kind), rc.get("CR_" + kind)
    if IF is None and CR is None:
        return np.nan
    if IF is None:
        return 100 * CR
    if CR is None:
        return 100 * IF
    return 100 * (w * IF + (1 - w) * CR) + 100 * eta * (n.get("EM") or 0.0)


def boot(d, strata, B=10000):
    d = np.asarray(d, float); strata = np.asarray(strata)
    ok = ~np.isnan(d); d, strata = d[ok], strata[ok]          # missing category (e.g. no CR rubric) -> dropped pair
    if len(d) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), p=1.0, n=0)
    g = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    bs = np.zeros(B)
    for gi in g:
        bs += d[gi][rng.randint(0, len(gi), (B, len(gi)))].sum(1)
    bs /= len(d)
    return dict(mean=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                p=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), n=int(len(d)))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, k in enumerate(o):
        run = max(run, (m - r) * p[k]); adj[k] = min(1, run)
    return adj


def load():
    N = [json.loads(l) for l in open(os.path.join(ROOT, "pilot", "nodes_all.jsonl"))]
    T = collections.defaultdict(dict)
    for n in N:
        T[n["clip_id"]][n["node"]] = n
    return T


def cost_min(n):
    return (n.get("execution_time_s") or {}).get("path", 0.0) / 60.0


def util(n, kind, mu=MU_PTS, **kw):
    return V(n, kind, **kw) - mu * cost_min(n)


def s1_actions(t):
    """S1 decision options -> node whose STOP value is reached (UNDO -> S0)."""
    a = {"STOP": t.get("S1"), "UNDO": t.get("S0")}
    for code, nm in (("RR", "REROUTE"), ("RV", "REPAIR_VERIFY")):
        if "S1." + code in t:
            a[nm] = t["S1." + code]
    return a


def undo_util(t, kind, mu=MU_PTS, **kw):
    # UNDO after INITIAL_EDIT: submit original, but the initial edit's cost was paid
    return V(t["S0"], kind, **kw) - mu * cost_min(t["S1"])


def opt_util(t, name, node, kind, mu=MU_PTS, **kw):
    return undo_util(t, kind, mu, **kw) if name == "UNDO" else util(node, kind, mu, **kw)


def scored(n):
    return n is not None and not np.isnan(V(n, "v23"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    a = ap.parse_args()
    T = load()
    clips = [c for c, t in T.items() if scored(t.get("S0")) and scored(t.get("S1"))]
    cat = {c: T[c]["S1"]["category"] for c in clips}
    R = dict(tag=a.tag, n_clips=len(clips), mu_pts=MU_PTS)
    # ---------- F4 judge validation ----------
    try:
        from rl.data import Table
        tab = Table(); pos = tab.pos
        x, y = [], []
        for c in clips:
            if c in pos:
                i = pos[c]
                IF, CR = tab.IF[i, 0], tab.CR[i, 0]
                lv = 100 * (0.5 * IF + 0.5 * CR) if np.isfinite(IF) and np.isfinite(CR) else (100 * CR if np.isfinite(CR) else 100 * IF)
                x.append(lv); y.append(V(T[c]["S0"], "maj"))
        x, y = np.array(x), np.array(y)
        R["F4"] = dict(n=len(x), pearson=float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None, mean_logged=float(x.mean()),
                       mean_rescored=float(y.mean()), mean_diff=float((y - x).mean()), mad=float(np.abs(y - x).mean()))
        R["F4"]["pass"] = bool(R["F4"]["pearson"] is not None and R["F4"]["pearson"] >= 0.60 and abs(R["F4"]["mean_diff"]) <= 3.0)
    except Exception as e:
        R["F4"] = dict(error=repr(e))
    # ---------- descriptive: node values by action ----------
    desc = collections.defaultdict(list)
    for c in clips:
        for nm, node in s1_actions(T[c]).items():
            if node is not None and scored(node):
                desc[nm].append(opt_util(T[c], nm, node, "maj", mu=0))
    R["mean_V_maj_by_S1_option"] = {k: dict(mean=float(np.mean(v)), n=len(v)) for k, v in desc.items()}
    # run variance (S1 vs S1r) vs action difference (S1.RR vs S1)
    rv = [(V(T[c]["S1r"], "soft") - V(T[c]["S1"], "soft")) for c in clips if scored(T[c].get("S1r"))]
    R["run_variance_S1r_minus_S1"] = dict(n=len(rv), mean=float(np.mean(rv)) if rv else None, mean_abs=float(np.mean(np.abs(rv))) if rv else None,
                                         frac_same_hash=float(np.mean([T[c]["S1r"]["state_id"] == T[c]["S1"]["state_id"] for c in clips if scored(T[c].get("S1r"))])) if rv else None)
    # ---------- G1 repair headroom (crossfit, no cost) ----------
    g1 = []
    for c in clips:
        t = T[c]
        cand = [k for k in t if k.startswith("S1") and k != "S1r" and scored(t[k])]
        best = max(cand, key=lambda k: (V(t[k], "v1"), -len(k)))
        g1.append(V(t[best], "v23") - V(t["S1"], "v23"))
    st = [cat[c] for c in clips]
    G = {}
    b = boot(g1, st); G["G1"] = dict(metric="crossfit best repaired node - S1 (v23, no cost)", **b, pass_rule="mean>=2.0 & lo>0")
    G["G1"]["pass_raw"] = b["mean"] >= 2.0 and b["lo"] > 0
    # ---------- G2 different actions ----------
    acts = ["STOP", "UNDO", "REROUTE", "REPAIR_VERIFY"]
    full = [c for c in clips if all(k in s1_actions(T[c]) and scored(s1_actions(T[c])[k]) for k in acts)]
    U1 = np.array([[opt_util(T[c], k, s1_actions(T[c])[k], "v1") for k in acts] for c in full])
    U23 = np.array([[opt_util(T[c], k, s1_actions(T[c])[k], "v23") for k in acts] for c in full])
    pick = U1.argmax(1)
    best_fixed = int(U23.mean(0).argmax())
    d2 = U23[np.arange(len(full)), pick] - U23[:, best_fixed]
    modal = collections.Counter(pick).most_common(1)[0][0] if len(pick) else 0
    b = boot(d2, [cat[c] for c in full]) if len(full) else dict(mean=np.nan, lo=np.nan, hi=np.nan, p=1.0, n=0)
    G["G2"] = dict(metric="per-clip crossfit best S1 option - best fixed option (v23, cost incl.)", **b,
                   best_fixed=acts[best_fixed], frac_pick_differs_from_modal=float((pick != modal).mean()) if len(pick) else None,
                   mean_U23_by_option=dict(zip(acts, map(float, U23.mean(0)))) if len(full) else None, pass_rule="mean>=1.0 & lo>0 & differ>=30%")
    G["G2"]["pass_raw"] = bool(len(full) and b["mean"] >= 1.0 and b["lo"] > 0 and G["G2"]["frac_pick_differs_from_modal"] >= 0.30)
    # ---------- G3 observable features (CV) ----------
    try:
        from seqenv import audio_feats, change_feats, trace_feats
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.linear_model import Ridge
        Xo, Xi, txt = [], [], []
        for c in full:
            s0, s1 = T[c]["S0"], T[c]["S1"]
            tr = json.load(open(s1["trace"])) if s1.get("trace") and os.path.exists(s1["trace"]) else None
            f0 = audio_feats(s0["output_wav"]); f1 = audio_feats(s1["output_wav"]); ch = change_feats(s0["output_wav"], s1["output_wav"])
            Xi.append(f0); Xo.append(np.concatenate([f0, f1 - f0, ch, trace_feats(tr), [cost_min(s1)]])); txt.append(s1["instruction"])
        Xo, Xi = np.nan_to_num(np.array(Xo)), np.nan_to_num(np.array(Xi))
        strat = np.array([cat[c] for c in full])
        folds = np.zeros(len(full), int)
        for s in np.unique(strat):
            ix = np.flatnonzero(strat == s); rng.shuffle(ix); folds[ix] = np.arange(len(ix)) % 5
        res = {}
        for nm, Xb in (("obs", Xo), ("init_only", Xi)):
            ch_ = np.zeros(len(full), int)
            for k in range(5):
                tr_, te = folds != k, folds == k
                if te.sum() == 0:
                    continue
                tv = TfidfVectorizer(min_df=2 if tr_.sum() >= 30 else 1).fit([txt[i] for i in np.flatnonzero(tr_)])
                svd = TruncatedSVD(n_components=min(8, len(tv.vocabulary_) - 1), random_state=0)
                Ttr = svd.fit_transform(tv.transform([txt[i] for i in np.flatnonzero(tr_)])); Tte = svd.transform(tv.transform([txt[i] for i in np.flatnonzero(te)]))
                mu_, sd_ = Xb[tr_].mean(0), Xb[tr_].std(0) + 1e-6
                Ztr = np.concatenate([(Xb[tr_] - mu_) / sd_, Ttr], 1); Zte = np.concatenate([(Xb[te] - mu_) / sd_, Tte], 1)
                P = np.stack([Ridge(alpha=10.0).fit(Ztr, U1[tr_, j] - U1[tr_, 0]).predict(Zte) for j in range(len(acts))], 1)
                P[:, 0] = 0.0
                ch_[te] = P.argmax(1)
            res[nm] = U23[np.arange(len(full)), ch_]
        d3 = res["obs"] - U23[:, best_fixed]
        b = boot(d3, strat)
        G["G3"] = dict(metric="5-fold CV ridge policy on S1-observable features - best fixed option (v23, cost incl.)", **b,
                       obs_value=boot(res["obs"] - res["init_only"], strat), pass_rule="mean>=0.5 & lo>0")
        G["G3"]["pass_raw"] = b["mean"] >= 0.5 and b["lo"] > 0
        g5 = res["obs"] - U23[:, acts.index("STOP")]
    except Exception as e:
        G["G3"] = dict(error=repr(e), pass_raw=False, p=1.0); g5 = None
    # ---------- G4 lookahead vs greedy on depth-2 trees ----------
    deep = [c for c in full if all(scored(T[c].get("S1.%s.%s" % (x, y))) for x in ("RR", "RV") for y in ("RR", "RV"))]
    gl, ll, diff = [], [], []
    for c in deep:
        t = T[c]
        sub = {"STOP": [t["S1"]], "UNDO": [None], "REROUTE": [t["S1.RR"], t["S1.RR.RR"], t["S1.RR.RV"]],
               "REPAIR_VERIFY": [t["S1.RV"], t["S1.RV.RR"], t["S1.RV.RV"]]}
        u = lambda nm, n, kind: undo_util(t, kind) if n is None else util(n, kind)
        imm = {k: u(k, v[0], "v1") for k, v in sub.items()}
        g = max(imm, key=imm.get)
        gn = max(sub[g], key=lambda n: u(g, n, "v1"))
        look = {k: max(u(k, n, "v1") for n in v) for k, v in sub.items()}
        l = max(look, key=look.get)
        ln = max(sub[l], key=lambda n: u(l, n, "v1"))
        gl.append(u(g, gn, "v23")); ll.append(u(l, ln, "v23")); diff.append(g != l)
    if deep:
        b = boot(np.array(ll) - np.array(gl), [cat[c] for c in deep])
        G["G4"] = dict(metric="tree lookahead - greedy (v1 select, v23 eval, cost incl.) [upper-bound analysis]", **b,
                       frac_S1_choice_differs=float(np.mean(diff)), n_deep=len(deep), pass_rule="mean>=0.5 & lo>0 & differ>=10%")
        G["G4"]["pass_raw"] = b["mean"] >= 0.5 and b["lo"] > 0 and np.mean(diff) >= 0.10
    else:
        G["G4"] = dict(n_deep=0, pass_raw=False, p=1.0)
    # ---------- G5 ----------
    if g5 is not None:
        b = boot(g5, [cat[c] for c in full])
        G["G5"] = dict(metric="CV policy (G3) - initial-edit-only S1 STOP, cost incl. mu=0.5mu*", **b, pass_rule="mean>=0.5 & lo>0")
        G["G5"]["pass_raw"] = b["mean"] >= 0.5 and b["lo"] > 0
    else:
        G["G5"] = dict(pass_raw=False, p=1.0)
    adj = holm([G[g].get("p", 1.0) for g in ("G1", "G2", "G3", "G4", "G5")])
    for g, p in zip(("G1", "G2", "G3", "G4", "G5"), adj):
        G[g]["p_holm"] = float(p); G[g]["pass"] = bool(G[g]["pass_raw"] and p < 0.05)
    R["gates"] = G
    # ---------- reward variants on the S1 options (R0 / R1 / R2) ----------
    rv_ = {}
    for nm, kw in (("R0_0.5/0.5", dict(w=0.5)), ("R1_0.6/0.4", dict(w=0.6)), ("R2_0.6/0.4+0.5EM", dict(w=0.6, eta=0.5))):
        M = np.array([[opt_util(T[c], k, s1_actions(T[c])[k], "maj", **kw) for k in acts] for c in full]) if full else np.zeros((0, 4))
        rv_[nm] = dict(mean_by_option=dict(zip(acts, map(float, M.mean(0)))) if len(full) else None,
                       best_option=acts[int(M.mean(0).argmax())] if len(full) else None,
                       oracle_minus_best_fixed_naive=float(M.max(1).mean() - M.mean(0).max()) if len(full) else None)
    R["reward_variants"] = rv_
    json.dump(R, open(os.path.join(ROOT, "results_gates_%s.json" % a.tag), "w"), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
