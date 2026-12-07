# -*- coding: utf-8 -*-
"""Score-free tree statistics + feasibility checks F1-F3 (PREREG_GATES §2).  python tree_stats.py smoke [p105 L2x]"""
import collections
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
names = sys.argv[1:]
N = []
for nm in names:
    p = os.path.join(ROOT, "pilot", nm, "nodes.jsonl")
    if os.path.exists(p):
        N += [dict(json.loads(l), collection=nm) for l in open(p)]
edges = [n for n in N if n["node"] != "S0"]
calls = [n for n in edges]
ok = [n for n in calls if n["ok"]]
out = dict(collections=names, n_clips=len({n["episode_id"] for n in N}), n_nodes=len(N), n_edges=len(edges),
           F1_route_success=len(ok) / max(len(calls), 1),
           F2_start_hash_match=float(np.mean([bool(n.get("start_hash_ok")) for n in ok])) if ok else None,
           finalize_ok=float(np.mean([bool(n.get("final_ok")) for n in N if n["ok"]])) if N else None)
by_act = collections.defaultdict(list)
for n in ok:
    by_act[n["action"]].append(n)
out["by_action"] = {a: dict(n=len(v), changed=float(np.mean([bool(x.get("changed")) for x in v])),
                            noop=float(np.mean([x["state_id"] == x["parent_state_id"] for x in v])),
                            edge_wall_s_mean=float(np.mean([x.get("edge_wall_s") or 0 for x in v])),
                            edge_wall_s_median=float(np.median([x.get("edge_wall_s") or 0 for x in v])),
                            time_split_mean={k: float(np.mean([(x.get("edge_time") or {}).get(k, 0) for x in v])) for k in ("llm", "listen", "tool", "other")},
                            verify_n_no_mean=float(np.mean([(x.get("verify") or {}).get("n_no", 0) for x in v])) if a == "REPAIR_VERIFY" else None,
                            failed_tool_calls_mean=float(np.mean([len(x.get("failed_calls") or []) for x in v])))
                 for a, v in by_act.items()}
T = collections.defaultdict(dict)
for n in N:
    T[n["episode_id"]][n["node"]] = n
br = 0; diff_out = 0; tot_pairs = 0; ge2 = 0
for c, t in T.items():
    for parent in [k for k in t if k == "S1" or k.count(".") == 1]:
        kids = [t[k] for k in t if k.startswith(parent + ".") and k.count(".") == parent.count(".") + 1 and t[k]["ok"]]
        if len(kids) >= 2:
            br += 1; tot_pairs += 1
            diff_out += len({k["final_md5"] for k in kids}) > 1
    ge2 += any(k.count(".") == 2 and t[k]["ok"] for k in t)
out["branch_points_with_2_actions"] = br
out["branch_points_where_STOP_outputs_differ"] = diff_out
out["clips_with_2_followup_decisions"] = ge2
s1r = [(t["S1"], t["S1r"]) for t in T.values() if "S1r" in t and t["S1"]["ok"] and t["S1r"]["ok"]]
out["rerun_S1_vs_S1r_same_final"] = float(np.mean([a["final_md5"] == b["final_md5"] for a, b in s1r])) if s1r else None
out["S1_unchanged_frac"] = float(np.mean([not t["S1"].get("changed") for t in T.values() if t.get("S1", {}).get("ok")]))
try:
    m = os.path.join(ROOT, "pilot", ".marker_start")
    r = subprocess.run("timeout 170 find $HOME/aec-work $HOME/aec-baseline/repo/AuK -newer %s -type f 2>/dev/null | head -20" % m,
                       shell=True, capture_output=True, text=True)
    out["F3_new_files_in_aec_work"] = [l for l in r.stdout.splitlines() if l]
except Exception as e:
    out["F3_error"] = repr(e)
json.dump(out, open(os.path.join(ROOT, "results_tree_stats_%s.json" % "_".join(names)), "w"), indent=1)
print(json.dumps(out, indent=1))
