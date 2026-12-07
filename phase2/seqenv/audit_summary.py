# -*- coding: utf-8 -*-
"""Summarise audit/episodes.jsonl + files.jsonl -> audit/summary.json and audit/summary.md (tables for TRAJECTORY_AUDIT.md)."""
import collections
import json
import os

D = os.path.expanduser("~/aecrl/phase2/seqenv/audit")
E = [json.loads(l) for l in open(D + "/episodes.jsonl")]
F = [json.loads(l) for l in open(D + "/files.jsonl")]
C = collections.Counter
S = {}
S["files"] = dict(total=len(F), by_kind=C(f["kind"] for f in F), unreadable=sum(1 for f in F if not f["ok"] and f.get("err")),
                  empty_or_nonfinite=sum(1 for f in F if not f["ok"] and not f.get("err")),
                  silent=sum(1 for f in F if f.get("silent")),
                  unreadable_by_kind=C(f["kind"] for f in F if not f["ok"]))
ev = C(); tr_tot = 0; tr_valid = 0; tr_by_tool = C(); valid_by_tool = C()
for e in E:
    for c in e["chains"]:
        for t in c["transitions"]:
            tr_tot += 1; ev[t["evidence"]] += 1; tr_by_tool[t["tool"]] += 1
            ok = t["in_ok"] and t["out_ok"] and t["evidence"].split("+")[-1] in ("bitwise", "shape")
            tr_valid += ok; valid_by_tool[t["tool"]] += ok
S["transitions"] = dict(step_files_as_transitions=tr_tot, valid=tr_valid, evidence=ev,
                        trace_verified=sum(v for k, v in ev.items() if k.startswith("trace+")),
                        bitwise=sum(v for k, v in ev.items() if k.endswith("bitwise")),
                        shape_only=sum(v for k, v in ev.items() if k.endswith("shape")),
                        none=sum(v for k, v in ev.items() if k.endswith("none")),
                        by_tool=tr_by_tool.most_common(), valid_by_tool=valid_by_tool.most_common())
ep_any = [e for e in E if e["n_transitions"] > 0]
S["episodes"] = dict(work_dirs=len(E), with_step_files=len(ep_any), with_trace=sum(e["has_trace"] for e in E),
                     split_mode=sum(e["split_mode"] for e in E),
                     valid_prefix_ge1=sum(e["valid_prefix"] >= 1 for e in E), ge2=sum(e["valid_prefix"] >= 2 for e in E),
                     ge3=sum(e["valid_prefix"] >= 3 for e in E),
                     fully_valid=sum(e["n_transitions"] > 0 and e["valid_prefix"] == e["n_transitions"] for e in E),
                     final_exists=sum(bool(e["final"]) for e in E),
                     final_equals_preserved=sum(bool(e["final"] and e["final"]["equals_preserved"]) for e in E),
                     final_scored=sum(e["has_final_score"] for e in E), run_has_RS=sum(e["has_RS"] for e in E),
                     by_split=C(e["split"] for e in E), by_split_ge2=C(e["split"] for e in E if e["valid_prefix"] >= 2),
                     input_src=C(e["input_src"] for e in E),
                     mtime_span_gt_1h=sum(e["mtime_span_s"] > 3600 for e in E))
# unique trajectories (identical output chains across replay/variant runs)
sig = C(tuple((t["tool"], t["out_md5"]) for c in e["chains"] for t in c["transitions"]) for e in E if e["valid_prefix"] >= 1)
S["episodes"]["unique_chains_ge1"] = len(sig)
S["episodes"]["unique_clips_ge1"] = len({e["id"] for e in E if e["valid_prefix"] >= 1})
S["episodes"]["unique_clips_ge2"] = len({e["id"] for e in E if e["valid_prefix"] >= 2})
S["episodes"]["unique_clips_ge2_rl_dev"] = len({e["id"] for e in E if e["valid_prefix"] >= 2 and e["split"] == "rl_dev"})
S["episodes"]["unique_clips_ge2_rl_test"] = len({e["id"] for e in E if e["valid_prefix"] >= 2 and e["split"] == "rl_test"})
# category
cat = collections.defaultdict(C)
for e in E:
    k = e["cat"].get("complexity", "?")
    cat[k]["ep"] += 1; cat[k]["ge1"] += e["valid_prefix"] >= 1; cat[k]["ge2"] += e["valid_prefix"] >= 2; cat[k]["ge3"] += e["valid_prefix"] >= 3
    cat[k]["trans_valid"] += sum(1 for c in e["chains"] for t in c["transitions"]
                                  if t["in_ok"] and t["out_ok"] and t["evidence"].split("+")[-1] in ("bitwise", "shape"))
S["by_complexity"] = cat
ops = collections.defaultdict(C)
for e in E:
    for o in (e["cat"].get("ops") or "?").split("|"):
        ops[o]["ep"] += 1; ops[o]["ge2"] += e["valid_prefix"] >= 2
S["by_operation"] = ops
runs = collections.defaultdict(C)
for e in E:
    r = runs[e["run"]]; r["ep"] += 1; r["ge2"] += e["valid_prefix"] >= 2; r["trace"] += e["has_trace"]; r["scored"] += e["has_final_score"]
    r["rl_dev"] += e["split"] == "rl_dev"; r["rl_test"] += e["split"] == "rl_test"
S["top_runs_ge2"] = sorted(((k, dict(v)) for k, v in runs.items()), key=lambda kv: -kv[1]["ge2"])[:25]
S["n_runs"] = len(runs)
# reusable sets
reuse = dict(
    offline_transitions_rl_dev=sum(1 for e in E if e["split"] == "rl_dev" for c in e["chains"] for t in c["transitions"]
                                   if t["in_ok"] and t["out_ok"] and t["evidence"].split("+")[-1] in ("bitwise", "shape")),
    offline_transitions_rl_test_excluded=sum(1 for e in E if e["split"] == "rl_test" for c in e["chains"] for t in c["transitions"]),
    episodes_rl_dev_ge2_with_final_score=sum(1 for e in E if e["split"] == "rl_dev" and e["valid_prefix"] >= 2 and e["has_final_score"]),
    episodes_rl_dev_ge2_with_trace=sum(1 for e in E if e["split"] == "rl_dev" and e["valid_prefix"] >= 2 and e["has_trace"]))
S["reuse"] = reuse
json.dump(S, open(D + "/summary.json", "w"), indent=1, default=lambda o: dict(o))
print(json.dumps(S, indent=1, default=lambda o: dict(o))[:9000])
