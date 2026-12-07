# -*- coding: utf-8 -*-
"""Score-free structure of the executed trees: per action, how often the state changes / is a no-op / fails,
cost, how different sibling outputs are (observable feature distances). python tree_stats.py smoke p105"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as L
from treedata import load_feats

names = [n for n in sys.argv[1:] if os.path.isdir(os.path.join(L.PILOT, n, "runs"))]
x0 = L.x0_paths()
F = load_feats(names)
rows = []
for name in ["all"]:
    nd = L.load_tree(names, x0)
    for k, n in nd.items():
        if n["node"] == "S0":
            continue
        last = n["node"].split(".")[-1]
        act = {"S1": "INITIAL_EDIT", "S1r": "INITIAL_RETRY"}.get(n["node"], last)
        f = F.get(k, {}).get("feats", {})
        rows.append(dict(name=name, key=k, act=act, depth=n["depth"], ok=n["ok"], noop=n["ok"] and n["state_id"] == n["parent_state_id"],
                         same_as_orig=n["ok"] and n["state_id"] == nd[n["episode_id"] + "|S0"]["state_id"], hash_ok=n.get("start_hash_ok"),
                         wall=n.get("edge_wall_s") or 0.0, n_failed=len(n.get("failed_calls") or []), err=bool(n.get("error")),
                         verify_no=(n.get("verify") or {}).get("n_no"), lsd_par=f.get("dp_lsd_all"), cos_par=f.get("clap_cos_par_cur"),
                         tools=n.get("tools") or []))
print("collections", names, "edges", len(rows))
print("start-hash check (child input md5 == parent state):", sum(1 for r in rows if r["hash_ok"]), "/", sum(1 for r in rows if r["hash_ok"] is not None))
print("| action | depth | n | ok% | no-op% (state unchanged) | = original% | failed tool calls/edge | wall s (mean) | LSD vs parent (changed only) | CLAP cos vs parent |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for act in ("INITIAL_EDIT", "INITIAL_RETRY", "RR", "RV"):
    for d in (1, 2, 3):
        R = [r for r in rows if r["act"] == act and r["depth"] == d]
        if not R:
            continue
        ok = [r for r in R if r["ok"]]
        ch = [r for r in ok if not r["noop"] and r["lsd_par"] is not None]
        print("| %s | %d | %d | %.0f | %.0f | %.0f | %.2f | %.1f | %s | %s |" % (
            act, d, len(R), 100 * len(ok) / len(R), 100 * np.mean([r["noop"] for r in ok]) if ok else 0, 100 * np.mean([r["same_as_orig"] for r in ok]) if ok else 0,
            np.mean([r["n_failed"] for r in R]), np.mean([r["wall"] for r in R]),
            "%.2f" % np.mean([r["lsd_par"] for r in ch]) if ch else "—", "%.3f" % np.mean([r["cos_par"] for r in ch]) if ch else "—"))
rv = [r for r in rows if r["act"] == "RV" and r["ok"]]
if rv:
    print("RV verify 'no' count distribution:", {k: sum(1 for r in rv if r["verify_no"] == k) for k in sorted({r["verify_no"] for r in rv}, key=lambda x: (x is None, x))})
# sibling divergence at S1: are RR and RV outputs different states?
by = {}
for r in rows:
    by.setdefault(r["key"].split("|")[0], {})[r["key"].split("|")[1]] = r
same = diff = 0
for c, d in by.items():
    if "S1.RR" in d and "S1.RV" in d and d["S1.RR"]["ok"] and d["S1.RV"]["ok"]:
        if d["S1.RR"]["noop"] and d["S1.RV"]["noop"]:
            same += 1
        else:
            diff += 1
print("S1 siblings: both no-op %d, at least one changed %d" % (same, diff))
tools = {}
for r in rows:
    for t in r["tools"]:
        tools[(r["act"], t)] = tools.get((r["act"], t), 0) + 1
print("tools per action:", {"%s:%s" % k: v for k, v in sorted(tools.items(), key=lambda x: -x[1])[:25]})
