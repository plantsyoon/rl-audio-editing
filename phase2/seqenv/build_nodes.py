# -*- coding: utf-8 -*-
"""Merge tree runs + judge scores into the shared per-node table pilot/nodes_all.jsonl (schema in pilot/SCHEMA.md).
  python build_nodes.py smoke p105 [L2x ...]
"""
import json
import os
import sys

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
META = os.path.expanduser("~/aec-agent-v2/splits/MMAE-meta-eval1686.json")
B_TOTAL = 3                                    # edit budget per episode (INITIAL + 2 follow-ups)
meta = {m["id"]: m for m in json.load(open(META))}


def instr(c):
    return " || ".join(x["text"] for msg in meta[c]["messages"] if msg["role"] == "user" for x in msg["content"] if x.get("type") == "text")


def main(names):
    out = []
    for name in names:
        P = os.path.join(ROOT, "pilot", name)
        if not os.path.exists(os.path.join(P, "nodes.jsonl")):
            continue
        sc = json.load(open(os.path.join(P, "judge", "scores.json"))) if os.path.exists(os.path.join(P, "judge", "scores.json")) else {}
        for l in open(os.path.join(P, "nodes.jsonl")):
            n = json.loads(l); c = n["episode_id"]
            s = sc.get("%s|%s" % (c, n.get("final_md5"))) if n.get("final_md5") else None
            r = dict(
                collection=name, episode_id=c, clip_id=c, category=meta[c]["complexity"], node=n["node"],
                state_id=n.get("state_id"), parent_state_id=n.get("parent_state_id"), parent_node=n.get("parent"), depth=n.get("depth"),
                instruction=instr(c), action=n.get("action") or ("ORIGINAL" if n["node"] == "S0" else None),
                action_parameters=dict(router_switches=n.get("action_parameter"), mode=n.get("mode")),
                input_wav_hash=n.get("input_md5"), start_hash_matches_parent=n.get("start_hash_ok"),
                output_wav=n.get("audio"), output_wav_hash=n.get("state_id"), next_state_id=n.get("state_id"),
                edit_spans_history=n.get("spans"), length_changed_history=n.get("length_changed"),
                stop_output_wav=n.get("final_audio"), stop_output_hash=n.get("final_md5"), preserve=n.get("preserve"),
                score_kind="STOP-here output (post-preserve)",
                IF=s and s.get("IF"), CR=s and s.get("CR"), EM=s and s.get("EM"),
                reward_components=s and {k: s.get(k) for k in ("IF_soft", "CR_soft", "IF_v1", "CR_v1", "IF_v23", "CR_v23", "n_IF", "n_CR")},
                execution_time_s=dict(edge=n.get("edge_wall_s"), path=n.get("cost_s"), split=n.get("edge_time")),
                remaining_budget=B_TOTAL - (n.get("depth") or 0), terminated=False,
                tool_execution_status="ok" if n.get("ok") else "failed", failure_reason=n.get("error"),
                tools=n.get("tools"), failed_tool_calls=n.get("failed_calls"), read_calls=n.get("read_calls"),
                verify=n.get("verify"), changed=n.get("changed"), model_version=n.get("versions"), random_seed=n.get("seed") or "default(AGENT_SEED .env)",
                trace=n.get("trace"))
            out.append(r)
    with open(os.path.join(ROOT, "pilot", "nodes_all.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print("nodes", len(out), "scored", sum(1 for r in out if r["IF"] is not None or r["CR"] is not None))


if __name__ == "__main__":
    main(sys.argv[1:])
