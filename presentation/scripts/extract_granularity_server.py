# Read-only: run as  ssh fourier 'python3 -' < extract_granularity_server.py > ../figure_data/dataset_granularity_server.json
# Reads ~/aec-agent-v2/splits/MMAE-meta-{train,val,test}.json (dataset metadata) and ~/aecrl/data/splits.json.
import json, collections as C, os
S = os.path.expanduser("~/aec-agent-v2/splits/")
M = {}
for x in ["train", "val", "test"]:
    for r in json.load(open(S + "MMAE-meta-%s.json" % x)):
        M[r["id"]] = r
s = json.load(open(os.path.expanduser("~/aecrl/data/splits.json")))
out = {"_source": "server ~/aec-agent-v2/splits/MMAE-meta-*.json (operations[].granularity) x ~/aecrl/data/splits.json rl_dev",
       "_note": "granularity is per operation; clip-level label = set of granularities of its operations"}
for split in ["rl_dev", "rl_test"]:
    ids = s[split]
    gc, gop, oc, nops = C.Counter(), C.Counter(), C.Counter(), C.Counter()
    for i in ids:
        ops = M[i].get("operations", [])
        gs = sorted(set(o["granularity"] for o in ops))
        gc["+".join(gs) if gs else "none"] += 1
        for o in ops:
            gop[o["granularity"]] += 1; oc[o["operation"]] += 1
        nops[len(ops)] += 1
    out[split] = {"n": len(ids), "missing_meta": sum(i not in M for i in ids), "clip_granularity": dict(gc),
                  "op_granularity": dict(gop), "operation_counts": dict(oc), "n_ops_per_clip": {str(k): v for k, v in nops.items()}}
print(json.dumps(out, ensure_ascii=False, indent=1))
