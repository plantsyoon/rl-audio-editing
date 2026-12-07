# -*- coding: utf-8 -*-
"""Second follow-up decision (depth 2) for a subset of p105 clips, from the REAL S1.RR / S1.RV waveforms.
Clip subset fixed before seeing any score: clips120.json positions 4..18 of each sequential category (15 x 3 = 45).
  python l2x.py --src p105 --name L2x --workers 8
"""
import argparse
import json
import os
import time

from tree import ACT, ROOT, V40L, merge, run_level, VERSIONS

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="p105")
ap.add_argument("--name", default="L2x")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
t0 = time.time()
cl = json.load(open(os.path.join(ROOT, "pilot", "clips120.json")))
sub = [c for cat in ("multi-instruction", "multi-round", "multi-part") for c in cl[cat][4:19]]
src = {}
for l in open(os.path.join(ROOT, "pilot", a.src, "nodes.jsonl")):
    n = json.loads(l); src[n["key"]] = n
P = os.path.join(ROOT, "pilot", a.name)
J, par = [], {}
for c in sub:
    for pn in ("S1.RR", "S1.RV"):
        pk = "%s|%s" % (c, pn)
        if pk not in src or not src[pk]["ok"]:
            continue
        for code, (mode, action) in ACT.items():
            k = "%s|%s.%s" % (c, pn, code)
            J.append(dict(key=k, id=c, mode=mode, action=action, input=src[pk]["audio"], x0=src["%s|S0" % c]["audio"], parent=pn,
                          env=V40L, work=os.path.join(P, "work", c, "%s.%s" % (pn, code))))
            par[k] = pk
res = run_level(a.name, "L2", J, a.workers)
nodes = {}
for k, r in res.items():
    c, node = k.split("|"); pr = src[par[k]]
    nodes[k] = dict(episode_id=c, node=node, parent=pr["node"], parent_state_id=pr["state_id"], action=r.get("action"), mode=r.get("mode"),
                    action_parameter=r.get("env"), seed=r.get("seed"), input_md5=r.get("md5_in"), start_hash_ok=(r.get("md5_in") == pr["state_id"]),
                    state_id=r.get("md5_out"), audio=r.get("output"), ok=bool(r.get("ok")), changed=r.get("changed"),
                    spans=merge(pr["spans"] + (r.get("spans") or [])), length_changed=bool(pr["length_changed"] or r.get("length_changed")),
                    depth=pr["depth"] + 1, cost_s=pr["cost_s"] + r.get("wall", 0.0), edge_wall_s=r.get("wall"), edge_time=r.get("time"),
                    tools=r.get("tools"), failed_calls=r.get("failed_calls"), read_calls=r.get("read_calls"), verify=r.get("verify"),
                    trace=r.get("trace"), error=r.get("error"))
F = []
for k, n in nodes.items():
    if not n["ok"]:
        continue
    c = n["episode_id"]; x0 = src["%s|S0" % c]
    F.append(dict(key=k, id=c, mode="FINALIZE", input=n["audio"], x0=x0["audio"], spans=n["spans"], length_changed=n["length_changed"],
                  changed=n["state_id"] != x0["state_id"], env={}, work=os.path.join(P, "final", c, n["node"])))
fin = run_level(a.name, "FIN", F, a.workers)
for k, r in fin.items():
    nodes[k].update(final_audio=r.get("output"), final_md5=r.get("md5_out"), preserve=r.get("preserve"), final_ok=r.get("ok"))
with open(os.path.join(P, "nodes.jsonl"), "w") as f:
    for k, n in nodes.items():
        f.write(json.dumps(dict(key=k, versions=VERSIONS, **n), default=str) + "\n")
print("done %.0fs nodes %d" % (time.time() - t0, len(nodes)))
