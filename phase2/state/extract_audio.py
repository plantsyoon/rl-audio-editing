# -*- coding: utf-8 -*-
"""B3: features of the ORIGINAL INPUT audio (deployment-observable before any edit).
  python extract_audio.py <table.npz> <clip_audio.json> <audio_root> <out_dir> [--limit N]
Writes:
  clap_audio.npz : X [N,512] CLAP (laion/clap-htsat-unfused) audio embedding, L2-normalised, mean over
                   deterministic 10 s chunks (<=6 per file) and over the clip's input files
  clap_zs.npz    : X [N,P] cosine(audio emb, text prompt emb) for fixed generic prompts (speech presence etc.)
  dsp.npz        : X [N,13] hand-crafted stats of audio1 (librosa): see names
  each with ids, names, sec_per_clip (per-part timing), device.
"""
import json
import sys
import time

import librosa
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

tabp, mapp, root, OUT = sys.argv[1:5]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
tab = np.load(tabp, allow_pickle=True)
ids = [str(i) for i in tab["ids"]]
amap = json.load(open(mapp, encoding="utf-8"))
if limit:
    ids_run = ids[:limit]
else:
    ids_run = ids
dev = "cuda" if torch.cuda.is_available() else "cpu"
mid = "laion/clap-htsat-unfused"
model = ClapModel.from_pretrained(mid).to(dev).eval(); proc = ClapProcessor.from_pretrained(mid)
PROMPTS = ["the sound of a person speaking", "the sound of music", "the sound of singing",
           "the sound of a musical instrument", "an environmental sound effect", "the sound of an animal",
           "background noise", "silence", "a vehicle or machine sound", "the sound of a crowd"]
with torch.no_grad():
    tp = proc(text=PROMPTS, return_tensors="pt", padding=True).to(dev)
    te = model.get_text_features(**tp); te = te if torch.is_tensor(te) else te.pooler_output
    te = torch.nn.functional.normalize(te, dim=-1)

DSP = ["dur_sec_log", "sr_khz", "n_channels", "rms_db_mean", "rms_db_std", "rms_db_p95", "silence_frac",
       "snr_proxy_db", "centroid_mean", "centroid_std", "bandwidth_mean", "zcr_mean", "flatness_mean"]


def dsp(path):
    info_sr = librosa.get_samplerate(path)
    y, sr = librosa.load(path, sr=16000, mono=False)
    ch = 1 if y.ndim == 1 else y.shape[0]
    y = y if y.ndim == 1 else y.mean(0)
    if len(y) < 512:
        y = np.pad(y, (0, 512 - len(y)))
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    db = 20 * np.log10(rms + 1e-8)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    cen = librosa.feature.spectral_centroid(S=S, sr=sr)[0] / 1000
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0] / 1000
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=512)[0]
    fl = librosa.feature.spectral_flatness(S=S)[0]
    return [np.log1p(len(y) / sr), info_sr / 1000, ch, db.mean(), db.std(), np.percentile(db, 95),
            (db < -50).mean(), np.percentile(db, 95) - np.percentile(db, 10), cen.mean(), cen.std(), bw.mean(),
            zcr.mean(), fl.mean()]


def clap_emb(path):
    y, _ = librosa.load(path, sr=48000, mono=True)
    L = 480000
    chunks = [y[k:k + L] for k in range(0, max(len(y), 1), L)][:6]
    chunks = [c for c in chunks if len(c) >= 48000] or [y[:L]]
    inp = proc(audio=chunks, sampling_rate=48000, return_tensors="pt", padding="repeatpad", truncation="rand_trunc")
    inp = {k: v.to(dev) for k, v in inp.items()}
    with torch.no_grad():
        e = model.get_audio_features(**inp); e = e if torch.is_tensor(e) else e.pooler_output
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
    return torch.nn.functional.normalize(e, dim=0)


N = len(ids_run)
EA = np.zeros((N, 512), np.float32); ZS = np.zeros((N, len(PROMPTS)), np.float32); D = np.zeros((N, len(DSP)), np.float32)
t_clap = t_dsp = 0.0
t00 = time.time()
for n, i in enumerate(ids_run):
    paths = [root + "/" + p for p in amap[i]]
    t0 = time.time()
    es = torch.stack([clap_emb(p) for p in paths]).mean(0)
    es = torch.nn.functional.normalize(es, dim=0)
    if dev == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    D[n] = dsp(paths[0])
    t2 = time.time()
    t_clap += t1 - t0; t_dsp += t2 - t1
    EA[n] = es.cpu().numpy(); ZS[n] = (te @ es).cpu().numpy()
    if n % 200 == 0:
        print(n, "%.1fs" % (time.time() - t00), flush=True)
suf = "_pilot" if limit else ""
common = dict(ids=np.array(ids_run), device=dev)
np.savez(f"{OUT}/clap_audio{suf}.npz", X=EA, names=np.array(["clapA_%03d" % k for k in range(512)]),
         sec_per_clip=t_clap / N, model=mid, **common)
np.savez(f"{OUT}/clap_zs{suf}.npz", X=ZS, names=np.array(["zs_" + p.replace(" ", "_") for p in PROMPTS]),
         sec_per_clip=t_clap / N, model=mid, **common)
np.savez(f"{OUT}/dsp{suf}.npz", X=D, names=np.array(DSP), sec_per_clip=t_dsp / N, model="librosa", **common)
print("done N=%d clap %.3fs/clip dsp %.3fs/clip total %.0fs" % (N, t_clap / N, t_dsp / N, time.time() - t00))
