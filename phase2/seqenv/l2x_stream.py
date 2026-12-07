# -*- coding: utf-8 -*-
"""Depth-2 follow-up decisions for 45 p105 clips (subset fixed before any score: clips120 positions 4..18 of each
sequential category), streamed: as soon as a clip's S1.RR / S1.RV transition exists in p105's L1 results, its L2
children are executed (batches of up to `workers`). Parents are rebuilt from p105 run records (L0 + L1 results).
Writes pilot/L2x/nodes.jsonl and prints 'done' at the end (judge_phase.sh waits for it).
"""
import argparse
import glob
import hashlib
import json
import os
import time

from tree import ACT, ROOT, V40L, VERSIONS, merge, run_level

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
t0 = time.time()
P = os.path.join(ROOT, "pilot", "L2x"); SRC = os.path.join(ROOT, "pilot", "p105")
cl = json.load(open(os.path.join(ROOT, "pilot", "clips120.json")))
sub = [c for cat in ("multi-instruction", "multi-round", "multi-part") for c in cl[cat][4:19]]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def results(tag):
    R = {}
    for f in glob.glob(os.path.join(SRC, "runs", tag, "w*", "results.jsonl")):
        for l in open(f):
            r = json.loads(l); R[r["key"]] = r
    return R


x0 = {}
done_keys, nodes, batch = set(), {}, 0
while True:
    L0, L1 = results("L0"), results("L1")
    J, par = [], {}
    for c in sub:
        s1 = L0.get(c + "|S1")
        if not s1 or not s1.get("ok"):
            continue
        x0[c] = s1["input"]
        for pn in ("S1.RR", "S1.RV"):
            r1 = L1.get("%s|%s" % (c, pn))
            if not r1 or not r1.get("ok"):
                continue
            parent = dict(node=pn, state_id=r1["md5_out"], audio=r1["output"], spans=merge((s1.get("spans") or []) + (r1.get("spans") or [])),
                          length_changed=bool(s1.get("length_changed") or r1.get("length_changed")), depth=2, cost_s=s1["wall"] + r1["wall"])
            for code, (mode, action) in ACT.items():
                k = "%s|%s.%s" % (c, pn, code)
                if k in done_keys:
                    continue
                J.append(dict(key=k, id=c, mode=mode, action=action, input=parent["audio"], x0=x0[c], parent=pn, env=V40L,
                              work=os.path.join(P, "work", c, "%s.%s" % (pn, code))))
                par[k] = parent
    tot_expected = 4 * len(sub)
    if not J:
        l1_done = os.path.exists(os.path.join(SRC, "nodes.jsonl")) or open(os.path.join(ROOT, "logs", "tree_p105.log")).read().count("L1 done")
        if l1_done or len(done_keys) >= tot_expected:
            break
        time.sleep(20); continue
    J = J[: max(a.workers * 3, 1)]
    res = run_level("L2x", "L2_b%02d" % batch, J, a.workers); batch += 1
    for j in J:
        done_keys.add(j["key"])
        r = res.get(j["key"]); pr = par[j["key"]]
        if r is None:
            continue
        c, node = j["key"].split("|")
        nodes[j["key"]] = dict(episode_id=c, node=node, parent=pr["node"], parent_state_id=pr["state_id"], action=r.get("action"), mode=r.get("mode"),
                               action_parameter=r.get("env"), seed=r.get("seed"), input_md5=r.get("md5_in"), start_hash_ok=(r.get("md5_in") == pr["state_id"]),
                               state_id=r.get("md5_out"), audio=r.get("output"), ok=bool(r.get("ok")), changed=r.get("changed"),
                               spans=merge(pr["spans"] + (r.get("spans") or [])), length_changed=bool(pr["length_changed"] or r.get("length_changed")),
                               depth=3, cost_s=pr["cost_s"] + r.get("wall", 0.0), edge_wall_s=r.get("wall"), edge_time=r.get("time"),
                               tools=r.get("tools"), failed_calls=r.get("failed_calls"), read_calls=r.get("read_calls"), verify=r.get("verify"),
                               trace=r.get("trace"), error=r.get("error"))
    print("batch %d: %d nodes total, %.0fs" % (batch, len(nodes), time.time() - t0), flush=True)
F = []
for k, n in nodes.items():
    if not n["ok"]:
        continue
    c = n["episode_id"]
    F.append(dict(key=k, id=c, mode="FINALIZE", input=n["audio"], x0=x0[c], spans=n["spans"], length_changed=n["length_changed"],
                  changed=n["state_id"] != md5(x0[c]), env={}, work=os.path.join(P, "final", c, n["node"])))
fin = run_level("L2x", "FIN", F, a.workers)
for k, r in fin.items():
    nodes[k].update(final_audio=r.get("output"), final_md5=r.get("md5_out"), preserve=r.get("preserve"), final_ok=r.get("ok"))
with open(os.path.join(P, "nodes.jsonl"), "w") as f:
    for k, n in nodes.items():
        f.write(json.dumps(dict(key=k, versions=VERSIONS, **n), default=str) + "\n")
print("done %.0fs nodes %d" % (time.time() - t0, len(nodes)), flush=True)
