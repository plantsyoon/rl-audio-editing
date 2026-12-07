# -*- coding: utf-8 -*-
"""CPU ASR (whisper-large-v3-turbo, English, first 30 s) for SPEECH-RELATED clips only (instruction regex).
Cache: analysis/feats/asr_transcripts.json {md5: {"text":..., "sec":...}}. Features are derived in treedata.
  CUDA_VISIBLE_DEVICES= .venv/bin/python analysis/asr_feats.py smoke p105 L2x [--loop 240] [--shard k/n]
"""
import json
import os
import re
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqlib as L

torch.set_num_threads(4)
SPEECH = re.compile(r"speech|speak|voice|vocal|dialog|word|\bsay|said|narrat|talk|sentence|phrase|lyric|conversation|utteran|announc|commentar|"
                    r"spoken|pronounc|whisper|shout|line\b|quote|\"", re.I)
OUT = os.path.join(L.ROOT, "analysis", "feats")


def speech_clip(meta_c):
    return bool(SPEECH.search(L.instruction(meta_c)))


def run(names, shard):
    k, n = shard
    meta = L.load_meta(); x0 = L.x0_paths()
    names = [x for x in names if os.path.isdir(os.path.join(L.PILOT, x, "runs"))]
    nodes = L.load_tree(names, x0)
    fo = os.path.join(OUT, "asr_transcripts.%d.json" % k)
    C = json.load(open(fo)) if os.path.exists(fo) else {}
    todo = {}
    for nd in nodes.values():
        if nd["ok"] and nd.get("audio") and os.path.isfile(nd["audio"]) and speech_clip(meta[nd["episode_id"]]):
            todo.setdefault(nd["state_id"], nd["audio"])
    todo = {m: p for m, p in sorted(todo.items()) if int(m[:8], 16) % n == k and m not in C}
    if not todo:
        return 0
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    mid = "openai/whisper-large-v3-turbo"
    p = WhisperProcessor.from_pretrained(mid); w = WhisperForConditionalGeneration.from_pretrained(mid).eval()
    for i, (m, path) in enumerate(todo.items()):
        t = time.time()
        y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(1)
        if sr != 16000:
            g = np.gcd(int(sr), 16000); y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
        y = y[:16000 * 30]
        f = p(y, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            ids = w.generate(f.input_features, language="en", task="transcribe", max_new_tokens=160)
        C[m] = dict(text=p.batch_decode(ids, skip_special_tokens=True)[0].strip(), sec=time.time() - t)
        if i % 10 == 0:
            json.dump(C, open(fo + ".tmp", "w")); os.replace(fo + ".tmp", fo)
    json.dump(C, open(fo + ".tmp", "w")); os.replace(fo + ".tmp", fo)
    print(time.strftime("%H:%M:%S"), "shard", k, "transcribed", len(todo), flush=True)
    return len(todo)


if __name__ == "__main__":
    loop = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    sh = sys.argv[sys.argv.index("--shard") + 1] if "--shard" in sys.argv else "0/1"
    shard = tuple(int(x) for x in sh.split("/"))
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in (str(loop), sh)]
    while True:
        run(args, shard)
        if not loop:
            break
        time.sleep(loop)
