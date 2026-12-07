# 개발 단계 요약 (train/val 만): 템플릿 계열(B0-B3), 신탁(O1-O3), 지도(B4-B8), RL — 과제별 val J
import json, glob, collections, os, numpy as np
R = os.path.expanduser("~/aecrl/phase3/active")
T = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(R + "/results/templates/part?.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["H"] == 4 and r["lam"] == 1.0: T[(r["pol"], r["split"])][r["task"]].append((r["J"], r["Q"], r["cost"], sum(r["reads"].values()), r["n_edit"]))
def m(p, s, k=0): return float(np.mean([x[k] for v in T[(p, s)].values() for x in v]))
pols = sorted({p for p, s in T}); tr = {p: m(p, "train") for p in pols}; out = {}
for fam, pre in (("B1", ("blind", "stop", "global")), ("B2", ("read_",)), ("B3", ("readdesc_",))):
    c = [p for p in pols if p.startswith(pre)]; b = max(c, key=tr.get)
    out[fam] = dict(choice=b, train=tr[b], val=m(b, "val"), val_Q=m(b, "val", 1), val_cost=m(b, "val", 2), val_reads=m(b, "val", 3),
                    by_task={k: round(float(np.mean([x[0] for x in v])), 2) for k, v in T[(b, "val")].items()})
out["B0"] = dict(val=float(np.mean([m("random_s%d" % s, "val") for s in range(5)])))
O = [json.loads(l) for f in glob.glob(R + "/results/oracle/part?.jsonl") for l in open(f)]
for H in (1, 2, 3, 4, 5):
    v = [o for o in O if o["H"] == H and o["lam"] == 1.0 and o["split"] == "val"]
    if v: out["oracle_H%d" % H] = dict(O1=float(np.mean([o["O1"] for o in v])), O2=float(np.mean([o["O2"] for o in v])) if H <= 4 else None,
                                        O3=float(np.mean([o["O3"] for o in v])) if H <= 4 else None, read_then_det=float(np.mean([o["O1_det_after_read"] for o in v])),
                                        O1_reads=float(np.mean([sum(o["O1_reads"].values()) for o in v])), n=len(v))
for f in glob.glob(R + "/results/supervised/*.json"):
    out["sup_" + os.path.basename(f)[:-5]] = {k: v.get("val_J") for k, v in json.load(open(f))["models"].items()}
for d in sorted(glob.glob(R + "/runs/*/summary.json")):
    s = json.load(open(d)); out.setdefault("runs", {})[s["tag"]] = round(s["best_val_J"], 3)
print(json.dumps(out, indent=1))
json.dump(out, open(R + "/results/DEV_SUMMARY.json", "w"), indent=1)
