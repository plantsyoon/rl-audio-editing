# 환경 퇴화 점검 (GT 레시피만, CLAP 없음): SNR 집합별로 "정확 구간 mute/vol", "1 s 칸 mute", "A 와 D 모두 mute" 의 품질 상한
import json, sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, env_core as E, build_env as B
inst = [json.loads(l) for l in open(B.R + "/data/instances.jsonl")]
tr = [x for x in inst if x["split"] == "train" and x["task"] in ("remove", "lower", "compound")][:40]
def hcs_of(spans): return sorted({h for a, b in spans for h in range(int(a * 2), min(20, int(np.ceil(b * 2))))})
def cells_of(spans): return sorted({h for a, b in spans for c in range(int(a), min(10, int(np.ceil(b)))) for h in (2 * c, 2 * c + 1)})
for snrs in ([-6, 0, 6], [3, 9, 15], [6, 12, 18]):
    res = {"halfcell": [], "cell": [], "withD": []}
    for x in tr:
        x = copy.deepcopy(x)
        for k, ev in x["events"].items(): ev["snr_db"] = snrs[[-6, 0, 6].index(ev["snr_db"])] if ev["snr_db"] in (-6, 0, 6) else ev["snr_db"]
        x0, gt, parts = B.render(x)
        tool = E.VOL if x["task"] == "lower" else E.MUTE
        for name, f in (("halfcell", hcs_of), ("cell", cells_of)):
            L = np.zeros(20, int)
            L = E.apply_level(L, f(x["events"]["A"]["spans"]), tool)
            if "B" in x["events"]: L = E.apply_level(L, f(x["events"]["B"]["spans"]), E.VOL)
            res[name].append(E.quality_db(x0, gt, L))
        if "D" in x["events"]:
            L = E.apply_level(L, hcs_of(x["events"]["D"]["spans"]), tool); res["withD"].append(E.quality_db(x0, gt, L))
    print(snrs, {k: (round(float(np.mean(v)), 2), round(float(np.percentile(v, 10)), 2), round(float(np.percentile(v, 90)), 2), len(v)) for k, v in res.items()})
