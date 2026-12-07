# -*- coding: utf-8 -*-
"""인스턴스 빌드 (perception venv, CPU): 혼합 렌더 → CLAP 창 임베딩 표 (창 19 × 레벨 조합 64) → Read 점수 표, GT 품질 합.
usage: python build_env.py --part=i/n            (data/inst/<iid>.npz)
       python build_env.py --validate N          (표 기반 Read == 실제 perception 함수? 품질 빠른 계산 == 직접 계산?)
~/aec-work 에는 아무것도 쓰지 않는다 (perception 코드를 import 만, 캐시를 쓰는 엔드포인트 함수는 부르지 않는다)."""
import json, os, sys, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.expanduser("~/aec-work/newarch/src/perception")); sys.path.insert(0, os.path.expanduser("~/aec-work/newarch/src"))
import numpy as np, soundfile as sf
import env_core as E
R = os.path.expanduser("~/aecrl/phase3/active")
WAV = os.path.expanduser("~/aec/MMAE_data/wav/%s/audio1.wav")
P = None

def clap():
    global P
    if P is None:
        import perception_server as _P; P = _P
    return P

def load_src(sid):
    y, sr = sf.read(R + "/sources/%s.flac" % sid, dtype="float64"); assert sr == E.SR; return y

def render(x):
    """레시피 -> (x0, gt, parts)."""
    y, sr = sf.read(WAV % x["bg"], always_2d=True, dtype="float64"); assert sr == E.SR
    i0 = int(round(x["bg_off"] * sr)); bg = y[i0:i0 + E.SR * 10].mean(1)
    n = E.SR * 10; parts = {"bg": bg.copy()}
    fade = int(0.01 * sr)
    for role, ev in x["events"].items():
        s = load_src(ev["src"]); a = int(round(ev["excerpt_start"] * sr)); L = int(round(ev["len"] * sr))
        exc = s[a:a + L].copy()
        if len(exc) < L: exc = np.pad(exc, (0, L - len(exc)))
        w = np.ones(L); w[:fade] = np.linspace(0, 1, fade); w[-fade:] = np.linspace(1, 0, fade); exc *= w
        sig = np.zeros(n)
        for (t0, t1) in ev["spans"]:
            j = int(round(t0 * sr)); seg = bg[j:j + L]
            rb = np.sqrt(np.mean(seg ** 2)) + 1e-4; re_ = np.sqrt(np.mean(exc ** 2)) + 1e-9
            sig[j:j + L] += exc * (rb / re_) * 10 ** (ev["snr_db"] / 20)
        parts[role] = sig
    x0 = sum(parts.values())
    gtw = {"remove": {"A": 0.0, "B": 1.0}, "absent": {}, "lower": {"A": 10 ** (-12 / 20)},
           "compound": {"A": 0.0, "B": 10 ** (-12 / 20)}}[x["task"]]
    gt = parts["bg"] + parts.get("D", 0) + sum(gtw.get(r, 1.0) * parts[r] for r in ("A", "B") if r in parts)
    pk = max(np.max(np.abs(x0)), 1e-9)
    if pk > 0.99:
        sc = 0.99 / pk; x0, gt = x0 * sc, gt * sc; parts = {k: v * sc for k, v in parts.items()}
    return x0, gt, parts

def text_emb(texts):
    p = clap(); m, pr, torch = p._load_clap()
    with torch.inference_mode():
        ti = pr(text=texts, return_tensors="pt", padding=True)
        t = p._emb(m.get_text_features(**ti)); t = t / t.norm(dim=-1, keepdim=True)
    return t.float().numpy()

def audio_emb(segs):
    p = clap(); m, pr, torch = p._load_clap(); out = []
    with torch.inference_mode():
        for s in range(0, len(segs), 32):
            ai = pr(audio=[x.astype(np.float32) for x in segs[s:s + 32]], sampling_rate=E.SR, return_tensors="pt", padding=True)
            a = p._emb(m.get_audio_features(**ai)); a = a / a.norm(dim=-1, keepdim=True); out.append(a.float().numpy())
    return np.concatenate(out, 0)

def decode(k, key):
    """창 k 의 키 -> 그 창을 정하는 반칸 레벨 L (나머지는 0). 창 0 의 키는 b*4+c (앞 반칸 없음)."""
    L = np.zeros(E.NH, int)
    if k == 0:
        L[0], L[1] = key // 4, key % 4
    else:
        L[k - 1], L[k], L[k + 1] = key // 16, (key // 4) % 4, key % 4
    return L

def build(x):
    x0, gt, parts = render(x)
    keys = [(k, key) for k in range(E.NW) for key in (range(16) if k == 0 else range(64))]
    segs = [E.window_audio(x0, decode(k, key), k) for k, key in keys]
    ae = audio_emb(segs)
    qs = [x["qA"], x["qB"] or x["qA"]]
    nb = len(clap().DESCRIBE_BANK) + 1
    det = np.zeros((E.NW, 64, 2), np.float32); desc = np.zeros((E.NW, 64, nb), np.float32)
    T_det = [text_emb([q, "silence, background, nothing notable"]) for q in qs]
    T_desc = text_emb(list(clap().DESCRIBE_BANK) + [x["qA"], clap().DESCRIBE_CONTRAST])
    for i, (k, key) in enumerate(keys):
        dv = [float((ae[i] @ T_det[qi].T)[0] - (ae[i] @ T_det[qi].T)[1]) for qi in range(2)]
        s = ae[i] @ T_desc.T; ds = s[:-1] - s[-1]
        if k == 0:
            for a in range(4):            # 창 0 은 앞 반칸 레벨과 무관: 64 칸으로 펼친다 (window_key 는 a=L[0])
                det[0, a * 16 + key] = dv; desc[0, a * 16 + key] = ds
        else:
            det[k, key] = dv; desc[k, key] = ds
    S = E.quality_sums(x0, gt)
    rms0 = np.array([10 * np.log10(np.mean(x0[h * E.HC:(h + 1) * E.HC] ** 2) + 1e-12) for h in range(E.NH)], np.float32)
    return x0, gt, det, desc, S, rms0

def main_build(pi, pn):
    inst = [json.loads(l) for l in open(R + "/data/instances.jsonl")][pi::pn]
    od = R + "/data/inst"; os.makedirs(od, exist_ok=True)
    for x in inst:
        p = od + "/%s.npz" % x["iid"]
        if os.path.exists(p): continue
        t0 = time.time()
        x0, gt, det, desc, S, rms0 = build(x)
        np.savez_compressed(p, det=det, desc=desc, full=S["full"], ramp=S["ramp"], E=S["E"], base=S["base"], gg=S["gg"], rms0=rms0)
        print(x["iid"], "%.1fs" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    a = sys.argv
    if "--validate" in a:
        import validate_env; validate_env.main(int(a[a.index("--validate") + 1]))
    else:
        part = [s for s in a if s.startswith("--part=")]
        pi, pn = (map(int, part[0][7:].split("/")) if part else (0, 1))
        main_build(pi, pn)
