# -*- coding: utf-8 -*-
"""RQ1-RQ6 metrics on the scored tree (REPAIR_HEADROOM / SEQUENTIAL_PILOT_RESULTS). Clip-clustered statistics.
  python headroom.py --tag final
All node values are STOP-here outputs (post-preserve). Crossfit = select with vote 1, evaluate with votes 2-3.
"""
import argparse
import collections
import json
import os

import numpy as np

from gates import MU_PTS, V, boot, cost_min, load, opt_util, s1_actions, scored, undo_util, util

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")


def comp(n, key, kind):
    if n is None:
        return np.nan
    if kind == "maj":
        v = n.get(key)
    else:
        v = (n.get("reward_components") or {}).get("%s_%s" % (key, kind))
    return np.nan if v is None else 100 * v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="final"); a = ap.parse_args()
    T = load()
    clips = [c for c, t in T.items() if scored(t.get("S0")) and scored(t.get("S1"))]
    cat = {c: T[c]["S1"]["category"] for c in clips}
    R = dict(n_clips=len(clips), by_category=dict(collections.Counter(cat.values())))
    # --- levels ---
    R["mean_V_maj"] = {k: float(np.nanmean([V(T[c][k], "maj") for c in clips if scored(T[c].get(k))])) for k in
                       ("S0", "S1", "S1r", "S1.RR", "S1.RV", "S1.RR.RR", "S1.RR.RV", "S1.RV.RR", "S1.RV.RV")}
    R["n_nodes_scored"] = {k: int(sum(scored(T[c].get(k)) for c in clips)) for k in R["mean_V_maj"]}
    # --- per-edge deltas (child - parent), maj and crossfit-free (same kind both sides) ---
    E = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in clips:
        t = T[c]
        for k, n in t.items():
            if k in ("S0", "S1", "S1r") or not scored(n):
                continue
            p = t.get(k.rsplit(".", 1)[0])
            if not scored(p):
                continue
            act = n["action"] + ("@d%d" % n["depth"])
            for key in ("IF", "CR"):
                E[act]["d" + key].append(comp(n, key, "maj") - comp(p, key, "maj"))
            E[act]["dEM"].append(100 * ((n.get("EM") or 0) - (p.get("EM") or 0)))
            E[act]["dV"].append(V(n, "maj") - V(p, "maj"))
            E[act]["success"].append(V(n, "maj") > V(p, "maj"))
            E[act]["IFup_CRkept"].append(comp(n, "IF", "maj") > comp(p, "IF", "maj") and comp(n, "CR", "maj") >= comp(p, "CR", "maj") - 5)
            E[act]["noop"].append(n["state_id"] == p["state_id"])
            E[act]["edge_min"].append(((n.get("execution_time_s") or {}).get("edge") or 0) / 60)
            E[act]["clip"].append(c)
    R["edges"] = {}
    for act, d in E.items():
        st = [cat[c] for c in d["clip"]]
        R["edges"][act] = dict(n=len(d["dV"]), dV=boot(d["dV"], st), dIF=boot(d["dIF"], st), dCR=boot(d["dCR"], st), dEM=boot(d["dEM"], st),
                               success_rate=float(np.mean(d["success"])), IFup_CRkept_rate=float(np.mean(d["IFup_CRkept"])),
                               noop_rate=float(np.mean(d["noop"])), edge_min_mean=float(np.mean(d["edge_min"])))
    # --- RQ1 recovery of initial failures ---
    fail_def = {"S1 worse than original (v1)": lambda t: V(t["S1"], "v1") < V(t["S0"], "v1"),
                "S1 IF < 50% (v1)": lambda t: comp(t["S1"], "IF", "v1") < 50}
    R["RQ1"] = {}
    for nm, f in fail_def.items():
        F = [c for c in clips if f(T[c])]
        rec_best, rec_any, gain = [], [], []
        for c in F:
            t = T[c]
            reps = [k for k in t if k.startswith("S1.") and scored(t[k])]
            if not reps:
                continue
            b = max(reps, key=lambda k: V(t[k], "v1"))
            g = V(t[b], "v23") - V(t["S1"], "v23")
            gain.append(g); rec_best.append(g > 0)
            rec_any.append(any(V(t[k], "v23") > V(t["S1"], "v23") for k in reps))
        R["RQ1"][nm] = dict(n_failed=len(F), recovery_rate_crossfit_best=float(np.mean(rec_best)) if rec_best else None,
                            any_repair_better_v23=float(np.mean(rec_any)) if rec_any else None,
                            mean_gain_crossfit=boot(gain, [cat[c] for c in F if any(k.startswith("S1.") for k in T[c])]) if gain else None)
    # --- RQ2 different repairs, different results: RR vs RV at S1 ---
    both = [c for c in clips if scored(T[c].get("S1.RR")) and scored(T[c].get("S1.RV"))]
    dd = [V(T[c]["S1.RV"], "maj") - V(T[c]["S1.RR"], "maj") for c in both]
    R["RQ2"] = dict(n=len(both), RV_minus_RR=boot(dd, [cat[c] for c in both]),
                    same_output_frac=float(np.mean([T[c]["S1.RV"]["stop_output_hash"] == T[c]["S1.RR"]["stop_output_hash"] for c in both])),
                    abs_diff_mean=float(np.mean(np.abs(dd))))
    rr = [c for c in clips if scored(T[c].get("S1r"))]
    if rr:
        R["RQ2"]["rerun_reference_abs_diff_S1r_vs_S1"] = float(np.mean([abs(V(T[c]["S1r"], "maj") - V(T[c]["S1"], "maj")) for c in rr]))
        R["RQ2"]["n_rerun"] = len(rr)
    # --- RQ3 repair success depends on current state (crossfit: state quality by v1, gain by v23) ---
    q, g_rr, g_rv = [], [], []
    for c in both:
        t = T[c]; q.append(V(t["S1"], "v1"))
        g_rr.append(V(t["S1.RR"], "v23") - V(t["S1"], "v23")); g_rv.append(V(t["S1.RV"], "v23") - V(t["S1"], "v23"))
    if len(both) > 5:
        q = np.array(q); lo = q <= np.median(q)
        R["RQ3"] = dict(corr_S1quality_v1_vs_gain_RR_v23=float(np.corrcoef(q, g_rr)[0, 1]), corr_vs_gain_RV_v23=float(np.corrcoef(q, g_rv)[0, 1]),
                        gain_RR_low_quality_half=float(np.mean(np.array(g_rr)[lo])), gain_RR_high_half=float(np.mean(np.array(g_rr)[~lo])),
                        gain_RV_low_quality_half=float(np.mean(np.array(g_rv)[lo])), gain_RV_high_half=float(np.mean(np.array(g_rv)[~lo])),
                        conditional_advantage_RV_minus_RR_low=float(np.mean((np.array(g_rv) - np.array(g_rr))[lo])),
                        conditional_advantage_RV_minus_RR_high=float(np.mean((np.array(g_rv) - np.array(g_rr))[~lo])))
    # --- RQ4 IF up while CR kept (from S1, any repair) ---
    R["RQ4"] = {act: R["edges"][act]["IFup_CRkept_rate"] for act in R["edges"]}
    # --- RQ6 fixed policies under cost (maj and crossfit-free v23), sequential regret vs tree oracle (upper bound) ---
    pol = {"identity(S0)": lambda t: (t["S0"], 0.0), "initial_only(S1 STOP)": lambda t: (t["S1"], None),
           "INIT>REROUTE>STOP": lambda t: (t.get("S1.RR"), None), "INIT>REPAIR_VERIFY>STOP": lambda t: (t.get("S1.RV"), None),
           "INIT>RV>RV>STOP": lambda t: (t.get("S1.RV.RV"), None), "INIT>RR>RR>STOP": lambda t: (t.get("S1.RR.RR"), None)}
    deep = [c for c in both if all(scored(T[c].get(k)) for k in ("S1.RR.RR", "S1.RV.RV", "S1.RR.RV", "S1.RV.RR"))]
    R["RQ6_fixed_policies"] = {}
    for mu_name, mu in (("mu=0", 0.0), ("mu=0.5mu*", MU_PTS), ("mu=mu*", 2 * MU_PTS)):
        rows = {}
        for nm, f in pol.items():
            cl = deep if "RR>RR" in nm or "RV>RV" in nm else both
            vals = [util(f(T[c])[0], "v23", mu) if nm != "identity(S0)" else V(T[c]["S0"], "v23") for c in cl if scored(f(T[c])[0])]
            rows[nm] = dict(n=len(vals), mean_U_v23=float(np.mean(vals)) if vals else None)
        orc = []
        for c in both:
            t = T[c]
            cands = [V(t["S0"], "v1") - 0.0] + [util(t[k], "v1", mu) for k in t if k.startswith("S1") and k != "S1r" and scored(t[k])]
            nodes = [("S0", None)] + [(k, t[k]) for k in t if k.startswith("S1") and k != "S1r" and scored(t[k])]
            b = int(np.argmax(cands)); k, n = nodes[b]
            orc.append(V(t["S0"], "v23") if k == "S0" else util(n, "v23", mu))
        rows["tree_oracle_crossfit(UPPER BOUND)"] = dict(n=len(orc), mean_U_v23=float(np.mean(orc)))
        R["RQ6_fixed_policies"][mu_name] = rows
    # --- extra tool cost ---
    R["cost_minutes"] = {k: float(np.mean([cost_min(T[c][k]) for c in clips if scored(T[c].get(k))])) for k in ("S1", "S1.RR", "S1.RV", "S1.RR.RR", "S1.RV.RV")}
    json.dump(R, open(os.path.join(ROOT, "results_headroom_%s.json" % a.tag), "w"), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float)[:8000])


if __name__ == "__main__":
    main()
