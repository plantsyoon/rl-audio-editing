import os
# -*- coding: utf-8 -*-
"""대리지표 ↔ judge(IF/CR) 상관. clip 단위 cluster bootstrap 10,000회 (clip 을 복원 추출).
  pooled: 전체 노드 Spearman.  within: clip 안 순위 (clip 별 평균 뺀 값의 Pearson, 노드 2개 이상 clip 만) — 행동 선택에 필요한 것.
  기준선: judge 자기 일치 (v1 표 vs v23 표)."""
import json, glob, sys
import numpy as np
from scipy.stats import spearmanr, rankdata
D = os.path.expanduser("~/aecrl/phase2/toolrl/proxy_judge")
rows = [json.loads(l) for f in sorted(glob.glob(D + "/proxies_part*.jsonl")) for l in open(f)]
cl = {(r["clip"], r["node"]): r for r in map(json.loads, open(D + "/clap.jsonl"))}
n_all = len(rows)
rows = [r for r in rows if r["IF"] is not None and r["CR"] is not None]
print("점수 있는 노드 %d / %d" % (len(rows), n_all))
for r in rows:
    c = cl.get((r["clip"], r["node"])); r["d_clap"] = c["d_clap"] if c else np.nan
    r["neg_wave"] = -r["wave_db"]; r["V"] = 0.5 * r["IF"] + 0.5 * r["CR"]
clips = sorted({r["clip"] for r in rows}); idx = {c: [i for i, r in enumerate(rows) if r["clip"] == c] for c in clips}
rng = np.random.default_rng(0)

def within(x, y, ids):
    xs, ys = [], []
    for c in ids:
        ii = [i for i in idx[c] if np.isfinite(x[i]) and np.isfinite(y[i])]
        if len(ii) < 2: continue
        a = rankdata(x[ii]); b = rankdata(y[ii])
        xs += list(a - a.mean()); ys += list(b - b.mean())
    xs, ys = np.array(xs), np.array(ys)
    d = np.sqrt((xs ** 2).sum() * (ys ** 2).sum())
    return float((xs * ys).sum() / d) if d > 0 else np.nan

def stat(x, y, mode, ids):
    if mode == "pooled":
        ii = [i for c in ids for i in idx[c]]
        m = np.isfinite(x[ii]) & np.isfinite(y[ii])
        return spearmanr(x[ii][m], y[ii][m]).correlation
    return within(x, y, ids)

def ci(x, y, mode, B=10000):
    est = stat(x, y, mode, clips)
    bs = [stat(x, y, mode, list(rng.choice(clips, len(clips)))) for _ in range(B)]
    bs = np.array([b for b in bs if np.isfinite(b)])
    return round(est, 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
print("노드 %d, clip %d, 길이 변경 노드 %d" % (len(rows), len(clips), sum(r["length_changed"] for r in rows)))
out = {}
for tgt in ("IF", "CR", "V"):
    y = np.array([r[tgt] for r in rows], float)
    for px in ("d_clap", "neg_wave", "chg_frac", "abs_stem", "voc_db", "nov_db", "mix_db"):
        x = np.array([r[px] for r in rows], float)
        for mode in ("pooled", "within"):
            out["%s|%s|%s" % (tgt, px, mode)] = ci(x, y, mode, B)
            print(tgt, px, mode, out["%s|%s|%s" % (tgt, px, mode)], flush=True)
# judge 자기 일치
for t in ("IF", "CR"):
    a = np.array([np.nan if r[t + "_v1"] is None else r[t + "_v1"] for r in rows], float); b = np.array([np.nan if r[t + "_v23"] is None else r[t + "_v23"] for r in rows], float)
    for mode in ("pooled", "within"):
        out["judge_self|%s|%s" % (t, mode)] = ci(a, b, mode, B)
        print("judge v1 vs v23", t, mode, out["judge_self|%s|%s" % (t, mode)], flush=True)
json.dump(out, open(D + "/CORR.json", "w"), indent=1)
