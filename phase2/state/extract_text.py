# -*- coding: utf-8 -*-
"""B2: frozen public text encoders on the instruction texts (table.npz 'texts', deployment-observable).
Output feats/<name>.npz: X [N,d] float32 (L2-normalised), ids [N], names, model, sec_total, sec_per_text.
  python extract_text.py <table.npz> <out_dir>
"""
import sys
import time

import numpy as np
import torch

tab = np.load(sys.argv[1], allow_pickle=True)
OUT = sys.argv[2]
ids = np.array([str(i) for i in tab["ids"]]); texts = [str(t) for t in tab["texts"]]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def save(name, X, model, sec, extra=""):
    X = np.asarray(X, np.float32)
    np.savez(f"{OUT}/{name}.npz", X=X, ids=ids, names=np.array([f"{name}_{k}" for k in range(X.shape[1])]),
             model=model, device=dev, sec_total=sec, sec_per_text=sec / len(texts), note=extra)
    print(name, X.shape, "%.1fs" % sec, flush=True)


from sentence_transformers import SentenceTransformer  # noqa: E402
for name, mid, pre in [("bge", "BAAI/bge-small-en-v1.5", ""), ("e5", "intfloat/e5-small-v2", "query: ")]:
    m = SentenceTransformer(mid, device=dev)
    m.encode(["warmup"])
    t0 = time.time()
    X = m.encode([pre + t for t in texts], batch_size=64, normalize_embeddings=True)
    if dev == "cuda":
        torch.cuda.synchronize()
    save(name, X, mid, time.time() - t0, "prefix=%r" % pre)

from transformers import ClapModel, ClapProcessor  # noqa: E402
mid = "laion/clap-htsat-unfused"
model = ClapModel.from_pretrained(mid).to(dev).eval(); proc = ClapProcessor.from_pretrained(mid)
t0 = time.time(); outs = []
with torch.no_grad():
    for k in range(0, len(texts), 64):
        inp = proc(text=texts[k:k + 64], return_tensors="pt", padding=True, truncation=True).to(dev)
        e = model.get_text_features(**inp)
        e = e if torch.is_tensor(e) else e.pooler_output
        outs.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
save("clap_text", np.concatenate(outs), mid, time.time() - t0)
