# -*- coding: utf-8 -*-
"""toolrl 파일럿 — 대리지표 단계. usage: python eval_metrics.py CLIP_KEY [OUTDIR]

사전 정의 (결과를 보기 전에 적음, 2026-11-28 14:45). 배포 때 관측 가능한 것만 쓴다 (출력 오디오 + 원본 입력).
  - 줄기 수준 Δ(dB): 출력과 원본을 같은 분리기로 다시 분리해, 영역 안 줄기 RMS 차. 분리기 2개(htd, dnr) 모두 보고.
  - 1차 평가 분리기: C1 은 htd (노래 목소리 — DnR 은 노래를 음악 줄기로 보냄), 나머지는 dnr. 행동이 같은 분리기를 쓰면 순환이므로
    교차 평가(htd 로 본 vocals/novocal)를 함께 보고한다.
  - 대리 보상 R (단위 dB-점):  Σ_{방향 있는 (영역, 줄기)} min(dir·Δ, CAP)  −  Σ_{유지 (영역, 줄기)} |Δ|
                               − 100·Δ(클립 비율, |x|>0.99)  − max(0, (영역 밖 변화 dB + 60)/10)
    CAP = 12 dB ("줄여라/키워라"는 12 dB 이상 더 바꿔도 점수 없음), 제거 지시(C3)는 CAP = 30.
    이 R 은 judge 로 검증된 것이 아니다. 질문 (1)–(5) 에 답하기 위한 결정적 측정 도구일 뿐이다.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
import toolrl_lib as L

SPEC = {
    "C1": dict(ev="htd", cap=12, regions={"all": None},
               dirs={("all", "vocals"): +1, ("all", "novocal"): -1}),
    "C2": dict(ev="dnr", cap=20, regions={"all": None},
               dirs={("all", "music"): -1, ("all", "speech"): 0}, clarity=("all", "speech")),
    "C3": dict(ev="dnr", cap=30, regions={"all": None},
               dirs={("all", "music"): -1, ("all", "speech"): 0}),
    "C4": dict(ev="dnr", cap=12, regions={"pre": [(0, 4.8)], "post": [(4.8, 99)]},
               dirs={("pre", "speech"): +1, ("pre", "music"): 0, ("post", "music"): -1, ("post", "speech"): 0}),
    "C5": dict(ev="dnr", cap=12, regions={"ai": [(1.90, 2.14), (5.02, 5.32)], "rest": "complement"},
               dirs={("ai", "speech"): +1, ("rest", "speech"): 0, ("rest", "music"): 0}),
    "C6": dict(ev="dnr", cap=12, regions={"all": None},
               dirs={("all", "music"): +1, ("all", "speech"): 0}),
}
for _k in ("C1", "C2", "C4"):
    SPEC[_k + "T"] = SPEC[_k]
XEV = {"htd": ("vocals", "novocal"), "dnr": ("speech", "music", "sfx")}

def masks(spec, n, sr):
    M = {}
    for k, v in spec["regions"].items():
        if v is None: M[k] = np.ones(n, bool)
        elif v == "complement": continue
        else: M[k] = L.mask_of(n, sr, v)
    for k, v in spec["regions"].items():
        if v == "complement":
            u = np.zeros(n, bool)
            for kk, m in M.items(): u |= m
            M[k] = ~u
    return M

def hf_ratio(x, sr, m):
    from scipy.signal import butter, sosfiltfilt
    s = L.C._2d(x).mean(1)
    sos = butter(4, [2000 / (sr / 2), min(8000, sr / 2 - 1) / (sr / 2)], btype="band", output="sos")
    h = sosfiltfilt(sos, s)
    return 10 * np.log10((np.mean(h[m] ** 2) + 1e-20) / (np.mean(s[m] ** 2) + 1e-20))

def metrics(ck, x0, y, sr, st0, st1, EVS=("htd", "dnr")):
    spec = SPEC[ck]; n = x0.shape[0]
    y = L.C._fit_len(L.C._fit_ch(y, x0.shape[1]), n) if y.shape[0] != n else y
    M = masks(spec, n, sr); out = {"delta": {}, "R": {}}
    for ev in EVS:
        d = {}
        for rk, m in M.items():
            for s in XEV[ev]:
                d["%s|%s" % (rk, s)] = round(L.lvl(st1[ev][s], m) - L.lvl(st0[ev][s], m), 2)
            d["%s|mix" % rk] = round(L.lvl(y, m) - L.lvl(x0, m), 2)
        out["delta"][ev] = d
    cf = float(np.mean(np.abs(y) > 0.99)) - float(np.mean(np.abs(x0) > 0.99))
    # 편집 영역 밖 (모든 방향 영역의 합집합 밖) 변화
    edited = np.zeros(n, bool)
    for (rk, s), dv in spec["dirs"].items():
        if dv != 0: edited |= M[rk]
    oos = None
    if (~edited).any():
        oos = round(L.lvl(y - x0, ~edited) - L.lvl(x0, ~edited), 2)
    out.update(clip_frac_delta=cf, oos_db=oos, peak=float(np.max(np.abs(y))))
    for ev in EVS:
        R = 0.0; G = 0.0; P = 0.0; d = out["delta"][ev]; parts = {}
        for (rk, s), dv in spec["dirs"].items():
            key = "%s|%s" % (rk, s)
            if ev == "htd": key = key.replace("speech", "vocals").replace("music", "novocal")
            if key not in d: continue
            v = d[key]
            if not np.isfinite(v): v = -200.0
            c = min(dv * v, spec["cap"]) if dv != 0 else -abs(v)
            parts[key] = round(c, 2); R += c
            if dv != 0: G += c
            else: P += c
        pen = 100 * max(0.0, cf) + (max(0.0, (oos + 60) / 10) if oos is not None else 0.0)
        R -= pen; P -= pen
        out["R"][ev] = round(R, 2); out.setdefault("R_parts", {})[ev] = parts
        out.setdefault("G", {})[ev] = round(G, 2); out.setdefault("P", {})[ev] = round(P, 2)
    if spec.get("clarity"):
        rk, s = spec["clarity"]
        if "dnr" in EVS:
            out["clarity_hf_db"] = round(hf_ratio(st1["dnr"][s], sr, M[rk]) - hf_ratio(st0["dnr"][s], sr, M[rk]), 2)
    return out

def main():
    import glob
    ck = sys.argv[1]; od = os.path.join(L.ROOT, "pilot", "out", ck)
    evs = [a[5:].split(",") for a in sys.argv if a.startswith("--ev=")]
    EVS = evs[0] if evs else ["htd", "dnr"]
    part = [a for a in sys.argv if a.startswith("--part=")]
    pi, pn = (map(int, part[0][7:].split("/")) if part else (0, 1))
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(od, "actions*.jsonl"))) for l in open(f)][pi::pn]
    x0, sr = sf.read(os.path.join(od, "S0.wav"), always_2d=True, dtype="float64")
    st0 = {ev: L.stems(x0, sr, ev) for ev in EVS}
    extra = []
    s1 = os.path.join(od, "S1_V40L.wav")
    if os.path.exists(s1): extra.append(dict(clip_key=ck, exp="S1_V40L(SAM)", family="reference", wav=s1))
    res = []
    for r in recs + extra:
        y, s = sf.read(r["wav"], always_2d=True, dtype="float64")
        if s != sr: y = L._rs(y, s, sr); s = sr
        lc = y.shape[0] != x0.shape[0]
        if lc: y = L.C._fit_len(L.C._fit_ch(y, x0.shape[1]), x0.shape[0])   # 길이 변경 출력: 원본 길이로 자르거나 0 채움 (표시함)
        st1 = {ev: L.stems(y, s, ev) for ev in EVS}
        m = metrics(ck, x0, y, sr, st0, st1, EVS)
        res.append(dict(clip_key=ck, exp=r["exp"], family=r["family"], md5_audio=r.get("md5_audio"), length_changed=bool(lc), **m))
        print(ck, r["exp"], m["R"], flush=True)
    with open(os.path.join(od, "metrics.jsonl" if pn == 1 else "metrics_part%d.jsonl" % pi), "w") as f:
        for r in res: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(L.TIMING, open(os.path.join(od, "eval_sep_timing.json"), "w"))

if __name__ == "__main__":
    main()
