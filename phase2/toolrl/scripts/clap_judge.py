# -*- coding: utf-8 -*-
"""735 노드 CLAP: d_clap = sim(지시문, 출력) - sim(지시문, 원본). CPU, sam venv."""
import json, os
import numpy as np, librosa, torch
from transformers import ClapModel, ClapProcessor
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
NODES = os.path.expanduser("~/aecrl/phase2/seqenv/pilot/nodes_all.jsonl")
OUT = os.path.expanduser("~/aecrl/phase2/toolrl/proxy_judge/clap.jsonl")
m = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval(); p = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
def nz(o):
    o = o if torch.is_tensor(o) else o.pooler_output
    return torch.nn.functional.normalize(o, dim=-1)[0].numpy()
cache = {}
def ea(path):
    if path not in cache:
        y, _ = librosa.load(path, sr=48000, mono=True)
        with torch.no_grad():
            cache[path] = nz(m.get_audio_features(**p(audio=y, sampling_rate=48000, return_tensors="pt")))
    return cache[path]
def et(t):
    with torch.no_grad():
        return nz(m.get_text_features(**p(text=[t], return_tensors="pt", padding=True, truncation=True)))
rows = [json.loads(l) for l in open(NODES)]
x0p = {r["clip_id"]: r["stop_output_wav"] for r in rows if r["node"] == "S0"}
with open(OUT, "w") as f:
    for r in rows:
        t = et(r["instruction"].replace("||", ". "))   # 전체 지시문 (77 토큰에서 잘림)
        s = float(ea(r["stop_output_wav"]) @ t); s0 = float(ea(x0p[r["clip_id"]]) @ t)
        f.write(json.dumps(dict(clip=r["clip_id"], node=r["node"], clap=round(s, 4), d_clap=round(s - s0, 4))) + "\n")
print("done", len(rows))
