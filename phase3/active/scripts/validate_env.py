# -*- coding: utf-8 -*-
"""통제 환경 계측기 검증: 표 기반 Read 관측 == 실제 perception 함수(clap_detect + rerank_events, clap_describe) 를 렌더한 오디오 파일에 직접 부른 결과?
품질 빠른 계산 == 직접 계산? 결과: results/validate_env.json"""
import json, os, sys, random, tempfile
import numpy as np, soundfile as sf
import env_core as E
import build_env as B
R = B.R

def main(N):
    P = B.clap()
    inst = [json.loads(l) for l in open(R + "/data/instances.jsonl")]
    inst = [x for x in inst if x["split"] != "test" and os.path.exists(R + "/data/inst/%s.npz" % x["iid"])]   # test 는 보지 않는다
    rng = random.Random(7); xs = rng.sample(inst, min(N, len(inst)))
    tmpd = R + "/tmp_validate"; os.makedirs(tmpd, exist_ok=True)
    rows = []
    for x in xs:
        p = R + "/data/inst/%s.npz" % x["iid"]
        if not os.path.exists(p): continue
        z = np.load(p); x0, gt, _ = B.render(x)
        S = dict(full=z["full"], ramp=z["ramp"], E=z["E"], base=float(z["base"]), gg=float(z["gg"]))
        for t in range(4):
            L = np.zeros(E.NH, int)
            if t > 0:
                for h in rng.sample(range(E.NH), rng.choice([2, 5, 9])): L[h] = rng.choice([1, 2, 3])
            y = x0 * E.gain_curve(L); f = tmpd + "/v.wav"; sf.write(f, y.astype(np.float32), E.SR, subtype="FLOAT")
            for qi, q in enumerate([x["qA"], x["qB"] or x["qA"]]):
                real, _ = P.clap_detect(f, q, 10, None, None); real = P.rerank_events(real, 10.0)
                rel = np.array([z["det"][k, E.window_key(L, k), qi] for k in range(E.NW)])
                tab = E.detect_from_rel(rel)
                same = [(r["start"], r["end"]) for r in real] == [(r["start"], r["end"]) for r in tab]
                rows.append(dict(iid=x["iid"], t=t, q=qi, op="detect", same_spans=same,
                                 max_score_diff=max([abs(a["score"] - b["score"]) for a, b in zip(real, tab)] or [0.0]),
                                 real=[(r["start"], r["end"]) for r in real][:4], tab=[(r["start"], r["end"]) for r in tab][:4]))
            kept, _, _ = P.clap_describe(f, x["qA"], None, None)
            best = np.max(np.stack([z["desc"][k, E.window_key(L, k)] for k in range(E.NW)]), 0)
            bank = list(P.DESCRIBE_BANK); order = np.argsort(-best[:len(bank)])
            tab5 = [bank[i] for i in order if best[i] >= E.MIN_SCORE][:5]
            rows.append(dict(iid=x["iid"], t=t, op="describe", same_top5=[d["label"] for d in kept] == tab5,
                             q_score_real=None, q_score_tab=float(best[-1])))
            rows.append(dict(iid=x["iid"], t=t, op="quality", fast=E.quality_fast(S, L), direct=E.quality_db(x0, gt, L)))
    det = [r for r in rows if r["op"] == "detect"]; ds = [r for r in rows if r["op"] == "describe"]; q = [r for r in rows if r["op"] == "quality"]
    summ = dict(n_detect=len(det), detect_span_match=float(np.mean([r["same_spans"] for r in det])),
                detect_max_score_diff=float(max(r["max_score_diff"] for r in det)),
                n_describe=len(ds), describe_top5_match=float(np.mean([r["same_top5"] for r in ds])),
                quality_max_abs_diff=float(max(abs(r["fast"] - r["direct"]) for r in q)))
    print(json.dumps(summ, indent=1))
    json.dump(dict(summary=summ, rows=rows), open(R + "/results/validate_env.json", "w"), indent=1, default=float)
    os.remove(tmpd + "/v.wav")
