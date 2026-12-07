# -*- coding: utf-8 -*-
"""CLAP 글-오디오 유사도 (laion/clap-htsat-unfused, CPU). usage: python clap_pass.py C1 C2 ...
사전 정의: 지시문의 목표 상태를 글로 적고 (아래 TEXT), Δ = sim(출력) − sim(원본). 방향만 보는 약한 지표 (C0 시험과 같은 용도)."""
import json, os, sys
import numpy as np, librosa, torch
from transformers import ClapModel, ClapProcessor
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
ROOT = os.path.expanduser("~/aecrl/phase2/toolrl/pilot/out")
TEXT = {"C1": "a woman singing loudly with very quiet background music",
        "C2": "clear female speech with no background music",
        "C3": "speech with no background music",
        "C4": "loud speech, then quiet background music",
        "C5": "speech where the word AI is spoken louder",
        "C6": "loud background music with speech"}
m = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval(); p = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
def ea(path):
    y, _ = librosa.load(path, sr=48000, mono=True)
    with torch.no_grad():
        o = m.get_audio_features(**p(audio=y, sampling_rate=48000, return_tensors="pt"))
    o = o if torch.is_tensor(o) else o.pooler_output
    return torch.nn.functional.normalize(o, dim=-1)[0].numpy()
def et(t):
    with torch.no_grad():
        o = m.get_text_features(**p(text=[t], return_tensors="pt", padding=True))
    o = o if torch.is_tensor(o) else o.pooler_output
    return torch.nn.functional.normalize(o, dim=-1)[0].numpy()
for ck in sys.argv[1:]:
    od = os.path.join(ROOT, ck); t = et(TEXT[ck])
    s0 = float(ea(os.path.join(od, "S0.wav")) @ t)
    recs = [json.loads(l) for l in open(os.path.join(od, "actions.jsonl"))]
    recs.append(dict(exp="S1_V40L(SAM)", wav=os.path.join(od, "S1_V40L.wav")))
    with open(os.path.join(od, "clap.jsonl"), "w") as f:
        for r in recs:
            s = float(ea(r["wav"]) @ t)
            f.write(json.dumps(dict(clip_key=ck, exp=r["exp"], clap=round(s, 4), clap_delta=round(s - s0, 4))) + "\n")
    print(ck, "done S0 %.3f" % s0, flush=True)
