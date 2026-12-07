# -*- coding: utf-8 -*-
"""toolrl 행동 수준 headroom 파일럿 — 실행 단계 (CPU 전용, GPU·서비스·judge 없음).

usage: python pilot_run.py CLIP_KEY [--repeat]
  CLIP_KEY 별로 같은 시작 상태(S0 = 원본 입력)에서 구체적 연산(세기·구간·도구·순서)을 실제 도구 함수로 실행한다.
  출력 wav: pilot/out/<clip>/<exp>.wav, 기록: pilot/out/<clip>/actions.jsonl

사전 정의 (결과를 보기 전에 적음, 2026-11-28 14:40):
  - 분리 기반 행동(gain_stem, residual)은 newarch 의 gain_stem()/residual() 함수에 CPU 결정적 분리기(HTDemucs-6s 또는 DnR)를
    separator 로 주입해 실행한다. V40L 의 SAM 과 다른 분리기이므로 "SAM 결과"로 주장하지 않는다.
  - 2단계 연산은 두 번째 연산이 **현재(1단계 후) 오디오를 다시 분리**한다 (실제 도구와 같다).
  - 종료 시 라우터 _finish 의 preserve 를 그대로 흉내 낸다 (누적 구간 밖 원본, 구간 안 blend_in_span, 길이 변경이면 건너뜀).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, soundfile as sf
import toolrl_lib as L

WAV = os.path.expanduser("~/aec/MMAE_data/wav/%s/audio1.wav")
CLIPS = {
    "C1": "69e8980ebd490e32ff0d6823",  # Reduce the background music, and enhance the human voice. (노래 목소리)
    "C2": "69e898101e675a73b8e1dc0d",  # Suppress the background music and boost the female speaker's vocal clarity
    "C3": "69e8980c910050e59545dd43",  # Remove the background music, and change the word ... (음악 제거 부분만)
    "C4": "69e89812f1844435bec7d537",  # Increase the speech volume before 4.8 s, lower the background music volume after 4.8 s, ...
    "C5": "69e89805bd490e32ff0d3c90",  # Emphasize all the words "AI" mentioned in the speech.
    "C6": "69e898013a050f39ac55bf32",  # Increase the volume of the background music and exchange the voice timbres ... (음악 키우기 부분만)
}
# [11-28 15:00 추가, 결과 보기 전] 작은 완전 트리: 행동 "종류" 3개, 종류마다 인자 1~2개, 종류는 한 번씩만, 깊이 <= 3, 모든 순서.
#   -> 단일 5 + 쌍 16 + 삼중 24 = 45 상태. greedy / DP(완전 탐색) / 고정 규칙 비교용.
TREES = {
    "C1T": ("C1", {"m": [("m-6", "GS('htd','novocal',-6)"), ("m-15", "GS('htd','novocal',-15)")],
                   "v": [("v+6", "GS('htd','vocals',6)"), ("v+15", "GS('htd','vocals',15)")],
                   "e": [("eqB", "EQ('bright')")]}),
    "C2T": ("C2", {"r": [("res", "RES('dnr','music')")],
                   "s": [("s+3", "GS('dnr','speech',3)"), ("s+6", "GS('dnr','speech',6)")],
                   "e": [("eqB", "EQ('bright')"), ("eqT", "EQ('treble_boost')")]}),
    "C4T": ("C4", {"s": [("s+6", "GS('dnr','speech',6,0,4.8)"), ("s+10", "GS('dnr','speech',10,0,4.8)")],
                   "m": [("m-6", "GS('dnr','music',-6,4.8,7.84)"), ("m-10", "GS('dnr','music',-10,4.8,7.84)")],
                   "e": [("eqB", "EQ('bright',start=0,end=4.8)")]}),
}
for _k, (_base, _t) in TREES.items():
    CLIPS[_k] = CLIPS[_base]

def GS(backend, stem, g, start=None, end=None):
    return ("gain_stem", dict(backend=backend, stem=stem, gain_db=g), dict(start=start, end=end))
def RES(backend, stem, start=None, end=None):
    return ("residual", dict(backend=backend, stem=stem), dict(start=start, end=end))
def VOL(g, start=None, end=None):
    return ("volume", dict(gain_db=g), dict(start=start, end=end))
def EQ(preset=None, band=None, g=None, start=None, end=None):
    A = {}
    if preset: A["preset"] = preset
    if band: A["band_hz"] = band
    if g is not None: A["gain_db"] = g
    return ("eq", A, dict(start=start, end=end))
def CUT(start, end):
    return ("cut", {}, dict(start=start, end=end))

def tree_experiments(ck):
    import itertools
    E = []
    T = TREES[ck][1]
    for depth in (1, 2, 3):
        for types in itertools.permutations(sorted(T), depth):
            for choice in itertools.product(*[T[t] for t in types]):
                E.append(dict(exp=">".join(c[0] for c in choice), family="tree%d" % depth, ops=[eval(c[1]) for c in choice]))
    return E

def experiments(ck):
    if ck in TREES:
        return tree_experiments(ck)
    E = []
    def add(eid, fam, ops): E.append(dict(exp=eid, family=fam, ops=ops))
    if ck == "C1":    # 음악 ↓ + 목소리 ↑ (전역). 노래라 vocals=HTDemucs, DnR 은 대조
        for g in (-3, -6, -10, -15, -20, -30):
            add("m%+d" % g, "strength_music", [GS("htd", "novocal", g)])
        add("m_res", "strength_music", [RES("htd", "novocal")])        # 목소리 아닌 것 전부 제거 (= vocals 만 남김)
        add("m_res_dnr", "tool_music", [RES("dnr", "music")])
        add("m-15_dnr", "tool_music", [GS("dnr", "music", -15)])
        add("vol-6", "tool_music", [VOL(-6)])
        add("eq_bass_cut", "tool_music", [EQ("bass_cut")])
        for g in (3, 6, 10, 15):
            add("v%+d" % g, "strength_voice", [GS("htd", "vocals", g)])
        add("eq_bright", "tool_voice", [EQ("bright")])
        for g1 in (-6, -15):
            for g2 in (3, 6, 10, 15):
                add("m%+d>v%+d" % (g1, g2), "order", [GS("htd", "novocal", g1), GS("htd", "vocals", g2)])
                add("v%+d>m%+d" % (g2, g1), "order", [GS("htd", "vocals", g2), GS("htd", "novocal", g1)])
        add("V40L_like", "replay", [GS("htd", "novocal", -15), GS("htd", "vocals", 15), GS("htd", "vocals", 15)])
    elif ck == "C2":  # 음악 억제 + 여성 화자 명료도
        add("res_dnr", "tool_music", [RES("dnr", "music")])
        add("res_htd", "tool_music", [RES("htd", "novocal")])
        for g in (-6, -15, -30):
            add("m%+d_dnr" % g, "strength_music", [GS("dnr", "music", g)])
        for p in ("bright", "treble_boost"):
            add("eq_%s" % p, "tool_voice", [EQ(p)])
        add("eq_2k5k+6", "tool_voice", [EQ(band=[2000, 5000], g=6)])
        add("sp+6_dnr", "tool_voice", [GS("dnr", "speech", 6)])
        for p in ("bright", "treble_boost"):
            add("res>eq_%s" % p, "order", [RES("dnr", "music"), EQ(p)])
            add("eq_%s>res" % p, "order", [EQ(p), RES("dnr", "music")])
        add("res>sp+6", "order", [RES("dnr", "music"), GS("dnr", "speech", 6)])
        add("sp+6>res", "order", [GS("dnr", "speech", 6), RES("dnr", "music")])
    elif ck == "C3":  # 배경 음악 제거 (세기·분리기)
        for b, st in (("dnr", "music"), ("htd", "novocal")):
            add("res_%s" % b, "tool_music", [RES(b, st)])
            for g in (-6, -10, -15, -20, -30):
                add("m%+d_%s" % (g, b), "strength_music", [GS(b, st, g)])
        add("res_dnr>res_dnr", "repeat", [RES("dnr", "music"), RES("dnr", "music")])
    elif ck == "C4":  # 구간: 말 ↑ [0,b], 음악 ↓ [b,end]. 정답 경계 b=4.8
        T = 7.84
        for b in (4.3, 4.8, 5.3):
            add("b%.1f" % b, "span", [GS("dnr", "speech", 10, 0, b), GS("dnr", "music", -10, b, T)])
        add("global", "span", [GS("dnr", "speech", 10), GS("dnr", "music", -10)])
        add("sent_spans", "span", [GS("dnr", "speech", 10, 0, 2.3), GS("dnr", "speech", 10, 3.1, 4.0), GS("dnr", "music", -10, 4.8, T)])
        add("rev_order", "order", [GS("dnr", "music", -10, 4.8, T), GS("dnr", "speech", 10, 0, 4.8)])
        add("A_only_s+10", "order", [GS("dnr", "speech", 10, 0, 4.8)])
        add("B_only_m-10", "order", [GS("dnr", "music", -10, 4.8, T)])
        for g in (3, 6, 15):
            add("b4.8_s%+d" % g, "strength", [GS("dnr", "speech", g, 0, 4.8), GS("dnr", "music", -10, 4.8, T)])
        add("b4.8_vol", "tool", [VOL(10, 0, 4.8), GS("dnr", "music", -10, 4.8, T)])
        add("cut>gs", "order_len", [CUT(0, 0.5), GS("dnr", "speech", 10, 0, 4.8)])
        add("gs>cut", "order_len", [GS("dnr", "speech", 10, 0, 4.8), CUT(0, 0.5)])
    elif ck == "C5":  # "AI" 강조: 단어 구간 (transcribe 결과 1.90-2.14, 5.02-5.32)
        W = [(1.90, 2.14), (5.02, 5.32)]
        for g in (3, 6, 10, 15):
            for pad in (0.0, 0.1, 0.3):
                add("vol%+d_pad%.1f" % (g, pad), "span_strength", [VOL(g, max(0, a - pad), b + pad) for a, b in W])
        add("vol+6_global", "span", [VOL(6)])
        add("vol+6_first_only", "span", [VOL(6, *W[0])])
        add("gs_sp+6", "tool", [GS("dnr", "speech", 6, a, b) for a, b in W])
        add("eq_bright", "tool", [EQ("bright", start=a, end=b) for a, b in W])
    elif ck == "C6":  # 음악 ↑
        for b, st in (("htd", "novocal"), ("dnr", "music")):
            for g in (3, 6, 10, 15):
                add("m%+d_%s" % (g, b), "strength_music", [GS(b, st, g)])
        add("vol+6", "tool_music", [VOL(6)])
        add("vol-6", "order", [VOL(-6)])
        add("vol-6>m+10", "order", [VOL(-6), GS("htd", "novocal", 10)])
        add("m+10>vol-6", "order", [GS("htd", "novocal", 10), VOL(-6)])
    return E

def run_op(op, y, sr):
    tool, A, span = op
    t0 = time.time()
    if tool == "gain_stem":
        out = L.S.gain_stem(y, sr, A["stem"], A["gain_db"], separator=L.separator(A["backend"], A["stem"]), **span)
    elif tool == "residual":
        out = L.S.residual(y, sr, A["stem"], separator=L.separator(A["backend"], A["stem"]), **span)
    elif tool == "volume":
        out = L.D.volume(y, sr, A["gain_db"], **span)
    elif tool == "eq":
        out = L.D.eq(y, sr, A, span)
    elif tool == "cut":
        out = L.D.cut(y, sr, **span)
    else:
        raise ValueError(tool)
    return out, time.time() - t0

def preserve(orig, o, spans, length_changed, sr):
    """router._finish 와 같은 규칙 (router.py:2475-2535)."""
    if length_changed or not spans:
        return o, ("skip_len" if length_changed else "skip_nospan")
    o = C2(o, orig)
    merged = np.array(orig, copy=True); n = orig.shape[0]
    for s0, s1 in spans:
        i0 = max(0, int(round(s0 * sr))); i1 = min(n, int(round(s1 * sr)))
        if i1 <= i0: continue
        merged = L.C.blend_in_span(merged, o, i0, i1, sr, glob=(i0 <= 1 and i1 >= n - 1))
    return merged, "applied"

def C2(o, r):
    return L.C._fit_len(L.C._fit_ch(o, r.shape[1]), r.shape[0])

def main():
    ck = sys.argv[1]; rep = "--repeat" in sys.argv
    part = [a for a in sys.argv if a.startswith("--part=")]
    pi, pn = (map(int, part[0][7:].split("/")) if part else (0, 1))
    clip = CLIPS[ck]
    x0, sr = sf.read(WAV % clip, always_2d=True, dtype="float64")
    info = sf.info(WAV % clip)
    od = os.path.join(L.ROOT, "pilot", "out" + ("_rep" if rep else ""), ck); os.makedirs(od, exist_ok=True)
    sf.write(os.path.join(od, "S0.wav"), x0, sr, subtype=info.subtype)
    recs = []
    exps = experiments(ck)[pi::pn]
    if rep:   # 재실행 변동: 캐시 없이 (분리기 새로 계산) 일부 실험 다시
        L.CACHE = L.ROOT + "/pilot/cache_rep_%s" % ck; os.makedirs(L.CACHE, exist_ok=True)
        exps = [e for e in exps if e["family"] in ("order", "tool_music")][:4]
    for e in exps:
        y = x0.copy(); spans = []; lc = False; times = []; notes = []
        for op in e["ops"]:
            n_before = {k: len(v) for k, v in L.TIMING.items()}
            out, dt = run_op(op, y, sr)
            sep_new = {k: L.TIMING[k][n_before[k]:] for k in L.TIMING}
            times.append(dict(tool=op[0], wall=round(dt, 3), sep_computed={k: [round(t, 2) for t in v] for k, v in sep_new.items() if v}))
            notes.append(out.get("note"))
            if not out["changed_spans"]:
                notes.append("NOCHANGE"); continue
            spans = L.C.accumulate(spans, out); lc = lc or out["length_changed"]; y = L.C._2d(out["y"])
        fin, pres = preserve(x0, y, spans, lc, sr)
        p = os.path.join(od, e["exp"].replace(">", "_then_") + ".wav")
        sf.write(p, fin, sr, subtype=info.subtype)
        recs.append(dict(clip_key=ck, clip=clip, exp=e["exp"], family=e["family"],
                         ops=[[o[0], o[1], o[2]] for o in e["ops"]], wav=p, md5=L.md5f(p), md5_audio=L.md5a(fin),
                         spans=spans, length_changed=lc, preserve=pres, op_times=times, notes=notes,
                         peak=float(np.max(np.abs(fin)))))
        print(ck, e["exp"], recs[-1]["md5_audio"][:10], [t["wall"] for t in times], flush=True)
    with open(os.path.join(od, "actions.jsonl" if pn == 1 else "actions_part%d.jsonl" % pi), "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(L.TIMING, open(os.path.join(od, "sep_timing%s.json" % ("" if pn == 1 else "_part%d" % pi)), "w"))

if __name__ == "__main__":
    main()
