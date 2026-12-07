# -*- coding: utf-8 -*-
"""Real branching tree collection for SeqEditEnv (orchestrator, CPU; the router runs in route_worker.py).

Per clip:  S0 (original) --INITIAL_EDIT--> S1 ; S0 --INITIAL_RETRY(seed 7)--> S1r  (run-variance reference)
           S1 --REROUTE--> S1.RR , S1 --REPAIR_VERIFY--> S1.RV            (same start waveform, hash-checked)
           S1.X --REROUTE--> S1.X.RR , S1.X --REPAIR_VERIFY--> S1.X.RV     (second follow-up decision)
STOP is available at every node; UNDO returns to the parent node. Every node is finalised with the env terminal
transition preserve(x_node, x0, union of edit spans on the path) for scoring.
  python tree.py --clips pilot/smoke_clips.json --name smoke --workers 4
"""
import argparse
import hashlib
import json
import os
import subprocess
import time

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
H = os.path.expanduser("~")
V40L = dict(AGENT_NO_SEP_GLOBAL=1, AGENT_FIRST_LISTEN=1, AGENT_MR_NET=1, AGENT_READ_CAP=2, AGENT_DROP_DESCRIBE=1, AGENT_CLUES=1,
            AGENT_PLAN=1, AGENT_PICK_PRIMARY=1, AGENT_MIN_GAIN=10, AGENT_REPLACE_GATE=1, AGENT_CALIB=1, AGENT_MOVE=1,
            AGENT_SEP_GUARD=1, AGENT_EDIT_CAP=1, AGENT_MULTI_IN=1, AGENT_CLUE_SRFIX=1, AGENT_TOOLFIX=1)
ACT = {"RR": ("ROUTE", "REROUTE"), "RV": ("REPAIR_VERIFY", "REPAIR_VERIFY")}
VERSIONS = dict(router="newarch src/router/router.py (read-only, V40 switches, classifier=table)",
                router_llm="deepseek-v4-flash via AGENT_LLM_BASE_URL (temperature 0, seed)",
                listener="Qwen3-Omni-AWQ8 TP2 vLLM 0.30 :8002", sam="facebook/sam-audio-large 5f2cd3a",
                tta="declare-lab/TangoFlux", auk="AuK-base + SenseVoiceSmall", perception="newarch perception (clap, asr, E14)")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def merge(spans):
    s = sorted([list(map(float, x)) for x in spans if x and x[1] > x[0]])
    out = []
    for a, b in s:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def run_level(name, tag, jobs, workers):
    d = os.path.join(ROOT, "pilot", name, "runs", tag)
    os.makedirs(d, exist_ok=True)
    shards = [jobs[k::workers] for k in range(workers)]
    procs = []
    for k, sh in enumerate(shards):
        if not sh:
            continue
        jf = os.path.join(d, "jobs_%d.jsonl" % k)
        with open(jf, "w") as f:
            for j in sh:
                f.write(json.dumps(j) + "\n")
        log = open(os.path.join(d, "worker_%d.log" % k), "a")
        procs.append(subprocess.Popen(["bash", os.path.join(ROOT, "run_worker.sh"), jf, os.path.join(d, "w%d" % k)], stdout=log, stderr=log))
    for p in procs:
        p.wait()
    res = {}
    for k in range(workers):
        f = os.path.join(d, "w%d" % k, "results.jsonl")
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l); res[r["key"]] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--retry", type=int, default=1, help="also run INITIAL_RETRY (seed 7) from S0")
    ap.add_argument("--exclude", default="", help="json clip file whose clips are skipped (already collected)")
    a = ap.parse_args()
    t0 = time.time()
    clips = json.load(open(a.clips))
    ids = [c for v in clips.values() for c in v] if isinstance(clips, dict) else list(clips)
    if a.exclude:
        ex = json.load(open(a.exclude)); ex = set(c for v in ex.values() for c in v) if isinstance(ex, dict) else set(ex)
        ids = [c for c in ids if c not in ex]
    import csv
    af = {r["id"]: json.loads(r["audio_files"])[0] for r in csv.DictReader(open(H + "/aec/MMAE_data/metadata.csv"))}
    x0 = {c: os.path.join(H, "aec/MMAE_data", af[c]) for c in ids}
    P = os.path.join(ROOT, "pilot", a.name)
    nodes = {}                                     # node key "clip|S1.RR" -> record
    for c in ids:
        nodes[c + "|S0"] = dict(episode_id=c, node="S0", state_id=md5(x0[c]), parent_state_id=None, action=None, audio=x0[c],
                                spans=[], length_changed=False, depth=0, cost_s=0.0, ok=True)

    def add(level_res, parent_of):
        for k, r in level_res.items():
            c, node = k.split("|")
            par = nodes[parent_of[k]]
            rec = dict(episode_id=c, node=node, parent=par["node"], parent_state_id=par["state_id"], action=r.get("action"),
                       mode=r.get("mode"), action_parameter=r.get("env"), seed=r.get("seed"),
                       input_md5=r.get("md5_in"), start_hash_ok=(r.get("md5_in") == par["state_id"]),
                       state_id=r.get("md5_out"), audio=r.get("output"), ok=bool(r.get("ok")), changed=r.get("changed"),
                       spans=merge(par["spans"] + (r.get("spans") or [])), length_changed=bool(par["length_changed"] or r.get("length_changed")),
                       depth=par["depth"] + 1, cost_s=par["cost_s"] + r.get("wall", 0.0), edge_wall_s=r.get("wall"), edge_time=r.get("time"),
                       tools=r.get("tools"), failed_calls=r.get("failed_calls"), read_calls=r.get("read_calls"), verify=r.get("verify"),
                       trace=r.get("trace"), error=r.get("error"))
            nodes[k] = rec

    # level 0
    L0, par0 = [], {}
    for c in ids:
        for nm, env in ((("S1", V40L), ("S1r", dict(V40L, AGENT_SEED=7))) if a.retry else (("S1", V40L),)):
            k = c + "|" + nm
            L0.append(dict(key=k, id=c, mode="ROUTE", action="INITIAL_EDIT" if nm == "S1" else "INITIAL_RETRY", input=x0[c],
                           env=env, work=os.path.join(P, "work", c, nm)))
            par0[k] = c + "|S0"
    add(run_level(a.name, "L0", L0, a.workers), par0)
    print("L0 done %.0fs" % (time.time() - t0), flush=True)
    frontier = [k for k in nodes if k.endswith("|S1") and nodes[k]["ok"]]
    for depth in range(1, a.depth + 1):
        J, par = [], {}
        for pk in frontier:
            c = nodes[pk]["episode_id"]; pn = nodes[pk]["node"]
            for code, (mode, action) in ACT.items():
                k = "%s|%s.%s" % (c, pn, code)
                J.append(dict(key=k, id=c, mode=mode, action=action, input=nodes[pk]["audio"], x0=x0[c], parent=pn,
                              env=V40L, work=os.path.join(P, "work", c, "%s.%s" % (pn, code))))
                par[k] = pk
        add(run_level(a.name, "L%d" % depth, J, a.workers), par)
        frontier = [k for k in par if nodes[k]["ok"]]
        print("L%d done %.0fs (%d nodes)" % (depth, time.time() - t0, len(J)), flush=True)
    # finalize every node (terminal transition), scored later
    F, keys = [], []
    for k, n in nodes.items():
        if not n["ok"]:
            continue
        c = n["episode_id"]
        changed = n["state_id"] != nodes[c + "|S0"]["state_id"]
        F.append(dict(key=k, id=c, mode="FINALIZE", input=n["audio"], x0=x0[c], spans=n["spans"], length_changed=n["length_changed"],
                      changed=changed, env={}, work=os.path.join(P, "final", c, n["node"])))
    fin = run_level(a.name, "FIN", F, a.workers)
    for k, r in fin.items():
        nodes[k].update(final_audio=r.get("output"), final_md5=r.get("md5_out"), preserve=r.get("preserve"), final_ok=r.get("ok"))
    with open(os.path.join(P, "nodes.jsonl"), "w") as f:
        for k, n in nodes.items():
            f.write(json.dumps(dict(key=k, versions=VERSIONS, **n), default=str) + "\n")
    print("done %.0fs, nodes %d" % (time.time() - t0, len(nodes)), flush=True)


if __name__ == "__main__":
    main()
