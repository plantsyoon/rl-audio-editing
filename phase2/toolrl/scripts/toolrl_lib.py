# -*- coding: utf-8 -*-
"""toolrl 공통: newarch 도구 함수 직접 호출 (라우터·LLM 없이) + CPU 결정적 분리기 + 대리지표.

- ~/aec-work 는 읽기만 한다. tools/__init__.py 를 실행하지 않으려고 가짜 패키지로 dsp/separation/common 만 불러온다.
- PYTHONDONTWRITEBYTECODE=1 로 실행할 것 (aec-work 에 __pycache__ 가 생기지 않게).
- 분리기: HTDemucs-6s (vocals; 나머지 = y - vocals), DBS-TIGER-DnR (music, sfx, speech; 모노 줄기를 채널마다, sep_dnr.py 와 같은 방식).
  둘 다 CPU, 결정적. 결과는 오디오 md5 로 디스크 캐시.
"""
import hashlib, importlib.util, os, sys, time, types
import numpy as np, soundfile as sf

SRC = os.path.expanduser("~/aec-work/newarch/src")
os.environ.setdefault("AGENT_TOOLFIX", "1")          # V40L 과 같게 (volume 램프 허용)
_pkg = types.ModuleType("tools"); _pkg.__path__ = [SRC + "/tools"]; sys.modules["tools"] = _pkg
def _load(name):
    spec = importlib.util.spec_from_file_location("tools." + name, "%s/tools/%s.py" % (SRC, name))
    m = importlib.util.module_from_spec(spec); sys.modules["tools." + name] = m; spec.loader.exec_module(m); return m
C = _load("common"); D = _load("dsp"); S = _load("separation")

ROOT = os.path.expanduser("~/aecrl/phase2/toolrl")
CACHE = ROOT + "/pilot/cache"
os.makedirs(CACHE, exist_ok=True)
TIMING = {"htd": [], "dnr": []}

def md5a(y):
    return hashlib.md5(np.ascontiguousarray(y, dtype=np.float32).tobytes()).hexdigest()

def md5f(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

_M = {}
def _htd_model():
    if "htd" not in _M:
        from demucs.states import load_model
        _M["htd"] = load_model(os.path.expanduser("~/aec-work/newarch/third_party/models/htdemucs/5c90dfd2-34c22ccb.th")).eval()
    return _M["htd"]

def _dnr_model():
    if "dnr" not in _M:
        from dbs.models import DBSTIGER
        _M["dnr"] = DBSTIGER.from_pretrained("JusperLee/DBS-TIGER-DnR", revision="22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b").eval()
    return _M["dnr"]

def _rs(x, a, b):
    if a == b: return x
    import librosa
    return np.stack([librosa.resample(np.ascontiguousarray(x[:, c]), orig_sr=a, target_sr=b) for c in range(x.shape[1])], 1)

def stems(y, sr, backend, use_cache=True):
    """dict name -> (n, ch) float64. htd: vocals, drums, bass, guitar, piano, other, novocal. dnr: music, sfx, speech."""
    import torch
    y = C._2d(y); n, ch = y.shape
    key = "%s_%s_%d" % (backend, md5a(y), sr); p = os.path.join(CACHE, key + ".npz")
    if use_cache and os.path.exists(p):
        z = np.load(p); return {k: z[k] for k in z.files}
    t0 = time.time()
    if backend == "htd":
        from demucs.apply import apply_model
        m = _htd_model()
        x = y if ch == 2 else np.repeat(y[:, :1], 2, 1)
        x = _rs(x, sr, m.samplerate)
        with torch.no_grad():
            o = apply_model(m, torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32))[None], device="cpu",
                            shifts=0, split=True, overlap=0.25, progress=False)[0].numpy()
        out = {}
        for i, s in enumerate(m.sources):
            v = C._fit_len(_rs(o[i].T.astype(np.float64), m.samplerate, sr), n)
            out[s] = C._fit_ch(v, ch)
        out["novocal"] = y - out["vocals"]
    else:
        from dbs.engine import separate
        import librosa
        m = _dnr_model()
        x = y.mean(1).astype(np.float32)
        x44 = librosa.resample(x, orig_sr=sr, target_sr=44100) if sr != 44100 else x
        with torch.inference_mode():
            mus, sfx, sp = separate(m, torch.from_numpy(np.ascontiguousarray(x44)).view(1, 1, -1),
                                    {"mode": "chunked", "chunk_seconds": 6.0, "hop_seconds": 3.0}, sample_rate=44100)[0]
        a = np.stack([np.asarray(v.detach().float().cpu()).ravel() for v in (mus, sfx, sp)], 1).astype(np.float64)
        if sr != 44100:
            a = librosa.resample(a.T, orig_sr=44100, target_sr=sr).T
        a = C._fit_len(a, n)
        out = {k: np.repeat(a[:, i:i + 1], ch, 1) for i, k in enumerate(("music", "sfx", "speech"))}
    TIMING[backend].append(time.time() - t0)
    np.savez_compressed(p, **{k: v.astype(np.float16) for k, v in out.items()})   # 11-28: 디스크 97% → 압축·half (캐시만, 결과에는 안 씀)
    return {k: v.astype(np.float32).astype(np.float64) for k, v in out.items()}

# 설명 -> (분리기, 줄기). separator(y, sr, description, span) -> target 콜러블을 만든다 (도구 함수에 그대로 주입).
def separator(backend, stem):
    def sep(y, sr, description, span=None):
        return stems(y, sr, backend)[stem]
    return sep

def lvl(x, mask=None):
    m = C._2d(x).mean(1)
    if mask is not None: m = m[mask]
    return 10.0 * np.log10(float(np.mean(m ** 2)) + 1e-20)

def mask_of(n, sr, spans):
    k = np.zeros(n, bool)
    for a, b in spans:
        k[max(0, int(round(a * sr))):min(n, int(round(b * sr)))] = True
    return k
