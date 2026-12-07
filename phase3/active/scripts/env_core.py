# -*- coding: utf-8 -*-
"""Budgeted Active Audio Editing — 통제 환경 핵심 (numpy 만; 학습 venv 와 빌드 venv 에서 같이 쓴다).

오디오 상태 = 원본 x0 에 반칸(0.5 s) 단위 이득 마스크를 건 것: y(t) = g(t)·x0(t).
  레벨 L ∈ {0: 0 dB, 1: -12 dB, 2: -24 dB, 3: 무음}. 레벨이 바뀌는 반칸의 첫 20 ms 는 이전 이득에서 선형으로 넘어간다
  (dsp.volume / dsp.mute 의 구간 안 교차 페이드 20 ms 와 같은 성질; 연속 적용을 마스크로 합성하는 점이 실제 도구 연쇄와 다르다).
Read 관측 = 실제 CLAP detect_events / describe 와 같은 계산 (같은 모델·창 1 s/hop 0.5 s·대조문·mean+std 임계·하한 0.05·E14 재순위).
  창 k (반칸 k, k+1) 의 오디오는 (L[k-1], L[k], L[k+1]) 에만 달려 있으므로 64 가지를 미리 임베딩해 둔다 (빌드 단계).
정답(GT) 은 품질 계산(종료 보상) 에만 쓴다. 관측에는 절대 들어가지 않는다.
"""
import numpy as np

SR = 48000
DUR = 10.0
NH = 20                      # 반칸 수
HC = SR // 2                 # 반칸 샘플 수
NW = 19                      # CLAP 창 수 (0..9 s, hop 0.5)
RAMP = int(0.020 * SR)       # 20 ms
GAINS = np.array([1.0, 10 ** (-12 / 20), 10 ** (-24 / 20), 0.0])
MIN_SCORE = 0.05
COVER_MAX, MERGE_GAP = 0.80, 0.30

# ---------------- 행동 ----------------
READ_A, READ_B, READ_DESC = 0, 1, 2
DET0 = 3                     # 3..14: (질의 q∈{A,B}, 순위 j∈{0,1,2}, 도구 t∈{MUTE, VOL}) = 3 + q*6 + j*2 + t
BLIND0 = 15                  # 15..34: (1 s 칸 c∈0..9, 도구) = 15 + c*2 + t
GLOBAL_VOL = 35
UNDO, STOP = 36, 37
NA = 38
MUTE, VOL = 0, 1
COST_S = {"read_detect": 1.43, "read_describe": 1.59, "edit": 0.01, "undo": 0.0, "stop": 0.0}   # CPU 실측 (READ_TOOL_AUDIT §1)


def action_cost(a):
    if a in (READ_A, READ_B): return COST_S["read_detect"]
    if a == READ_DESC: return COST_S["read_describe"]
    if a == UNDO: return COST_S["undo"]
    if a == STOP: return COST_S["stop"]
    return COST_S["edit"]


def is_read(a): return a in (READ_A, READ_B, READ_DESC)
def is_edit(a): return DET0 <= a <= GLOBAL_VOL


def apply_level(L, hcs, tool):
    L = L.copy()
    for h in hcs:
        L[h] = 3 if tool == MUTE else min(2, L[h] + 1) if L[h] < 3 else 3
    return L


def gain_curve(L):
    """반칸 레벨 -> 표본 이득 (n,)."""
    g = np.repeat(GAINS[L], HC).astype(np.float64)
    for h in range(1, NH):
        if L[h] != L[h - 1]:
            i = h * HC
            g[i:i + RAMP] = np.linspace(GAINS[L[h - 1]], GAINS[L[h]], RAMP, endpoint=False)
    return g


def window_key(L, k):
    """창 k 의 오디오를 정하는 레벨 3개 -> 0..63 (L[k-1] 없으면 L[k] 로 둔다: 전이 없음)."""
    a = L[k - 1] if k > 0 else L[k]
    return int(a) * 16 + int(L[k]) * 4 + int(L[k + 1])


def window_audio(x0, L, k):
    i0 = k * HC
    return (x0 * gain_curve(L))[i0:i0 + SR]


# ---------------- Read 관측 (실제 clap_detect 와 같은 규칙) ----------------
def detect_from_rel(rel):
    """rel: (NW,) = sim(질의) - sim(대조). clap_detect (ps.py:444-512) + rerank_events(E14, durfix)."""
    thr = float(np.mean(rel) + np.std(rel)); hot = rel > thr
    items, i = [], 0
    while i < NW:
        if not hot[i]: i += 1; continue
        j = i
        while j + 1 < NW and hot[j + 1]: j += 1
        items.append(dict(start=round(i * 0.5, 3), end=round(min(DUR, j * 0.5 + 1.0), 3), score=round(float(rel[i:j + 1].max()), 4)))
        i = j + 1
    items.sort(key=lambda x: -x["score"])
    items = [it for it in items if it["score"] >= MIN_SCORE][:10]
    # E14 rerank (durfix): 넓은 구간 버리기 -> 시작순 병합 -> 점수순
    if items:
        narrow = [it for it in items if it["end"] - it["start"] <= COVER_MAX * DUR]
        xs = sorted(narrow or items, key=lambda it: it["start"]); out = []
        for it in xs:
            if out and it["start"] - out[-1]["end"] <= MERGE_GAP:
                out[-1]["end"] = max(out[-1]["end"], it["end"]); out[-1]["score"] = max(out[-1]["score"], it["score"])
            else: out.append(dict(it))
        out.sort(key=lambda o: -o["score"]); items = out
    return items


def item_hcs(it):
    return list(range(int(round(it["start"] * 2)), min(NH, int(round(it["end"] * 2)))))


# ---------------- 품질 (GT, 종료 보상 전용) ----------------
def quality_db(x0, gt, L, eps_rel=1e-3):
    """Q = 10log10((|x0-gt|^2 + ε) / (|y-gt|^2 + ε)), ε = eps_rel·|gt|^2. [-30, 30] 로 자름."""
    y = x0 * gain_curve(L)
    eps = eps_rel * float(np.sum(gt ** 2)) + 1e-12
    q = 10 * np.log10((float(np.sum((x0 - gt) ** 2)) + eps) / (float(np.sum((y - gt) ** 2)) + eps))
    return float(np.clip(q, -30, 30))


def quality_sums(x0, gt):
    """반칸별 합 (빌드 때 한 번): full (NH,3) = [Σx², Σx·G, ΣG²], ramp 구간 (NH,3), ramp 오차 E[h,a,b] = Σ_ramp (g_t x - G)²."""
    full = np.zeros((NH, 3)); ramp = np.zeros((NH, 3)); E = np.zeros((NH, 4, 4))
    w = np.linspace(0.0, 1.0, RAMP, endpoint=False)
    for h in range(NH):
        i = h * HC; xs, gs = x0[i:i + HC], gt[i:i + HC]
        full[h] = [np.sum(xs * xs), np.sum(xs * gs), np.sum(gs * gs)]
        xr, gr = xs[:RAMP], gs[:RAMP]
        ramp[h] = [np.sum(xr * xr), np.sum(xr * gr), np.sum(gr * gr)]
        for a in range(4):
            for b in range(4):
                g = GAINS[a] + (GAINS[b] - GAINS[a]) * w
                E[h, a, b] = np.sum((g * xr - gr) ** 2)
    base = float(np.sum((x0 - gt) ** 2)); gg = float(np.sum(gt ** 2))
    return dict(full=full, ramp=ramp, E=E, base=base, gg=gg)


def quality_fast(S, L, eps_rel=1e-3):
    err = 0.0
    for h in range(NH):
        g = GAINS[L[h]]; Sxx, SxG, SGG = S["full"][h]
        if h > 0 and L[h] != L[h - 1]:
            rx, rxg, rg = S["ramp"][h]
            err += g * g * (Sxx - rx) - 2 * g * (SxG - rxg) + (SGG - rg) + S["E"][h, L[h - 1], L[h]]
        else:
            err += g * g * Sxx - 2 * g * SxG + SGG
    eps = eps_rel * S["gg"] + 1e-12
    return float(np.clip(10 * np.log10((S["base"] + eps) / (max(err, 0.0) + eps)), -30, 30))
