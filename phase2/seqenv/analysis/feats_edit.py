# -*- coding: utf-8 -*-
"""Deployment-observable features of tree nodes (CPU only). Incremental cache: analysis/feats/<name>.jsonl
One row per node key, computed from: instruction text, original audio x0, CURRENT node audio x_n, its parent audio,
the path's edit spans, and the node's own router trace record (tools, failed calls, verify answers, wall time).
NEVER uses: judge scores, rubrics, unexecuted siblings/children, future audio.
  CUDA_VISIBLE_DEVICES= nice -n 19 .venv/bin/python analysis/feats_edit.py smoke p105 [--loop 300]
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
assert not torch.cuda.is_available()
OUT = os.path.join(L.ROOT, "analysis", "feats")
os.makedirs(OUT, exist_ok=True)
MID = os.path.join(L.ROOT, "analysis/models/clap-htsat-unfused")  # laion/clap-htsat-unfused, safetensors rev 79b58ed
PROMPTS = ["the sound of a person speaking", "the sound of music", "the sound of singing",
           "the sound of a musical instrument", "an environmental sound effect", "the sound of an animal",
           "background noise", "silence", "a vehicle or machine sound", "the sound of a crowd"]
TOOLS = ["residual", "separate", "gain_stem", "volume", "generative_edit", "generate_sound", "cut", "insert", "mix",
         "reverb", "eq", "speed", "pitch", "stretch_span", "swap", "voice_stem", "fade"]
_model = _proc = None
_audio_c, _emb_c, _txt_c = {}, {}, {}


def clap():
    global _model, _proc
    if _model is None:
        from transformers import ClapModel, ClapProcessor
        _model = ClapModel.from_pretrained(MID).eval(); _proc = ClapProcessor.from_pretrained(MID)
    return _model, _proc


def load(path, sr):
    k = (path, sr)
    if k in _audio_c:
        return _audio_c[k]
    y, s0 = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if s0 != sr:
        g = np.gcd(int(s0), int(sr)); y = resample_poly(y, sr // g, s0 // g).astype(np.float32)
    if len(_audio_c) > 64:
        _audio_c.clear()
    _audio_c[k] = y
    return y


def text_emb(texts):
    m, p = clap()
    key = tuple(texts)
    if key not in _txt_c:
        with torch.no_grad():
            tp = p(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77)
            te = m.get_text_features(**tp)
            _txt_c[key] = torch.nn.functional.normalize(te, dim=-1).numpy()
    return _txt_c[key]


def audio_emb(path):
    h = L.md5(path)
    if h in _emb_c:
        return _emb_c[h]
    m, p = clap()
    y = load(path, 48000)
    Lc = 480000
    ch = [y[k:k + Lc] for k in range(0, max(len(y), 1), Lc)][:6]
    ch = [c for c in ch if len(c) >= 48000] or [y[:Lc] if len(y) else np.zeros(48000, np.float32)]
    with torch.no_grad():
        inp = p(audio=ch, sampling_rate=48000, return_tensors="pt", padding="repeatpad", truncation="rand_trunc")
        e = m.get_audio_features(**inp)
        e = torch.nn.functional.normalize(e, dim=-1).mean(0)
        e = torch.nn.functional.normalize(e, dim=0).numpy()
    _emb_c[h] = e
    return e


def logspec(y, sr=16000, n_fft=1024, hop=512, nb=64):
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    nfr = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(y[idx] * np.hanning(n_fft), axis=1)) ** 2          # [T, F]
    edges = np.unique(np.geomspace(1, S.shape[1] - 1, nb + 1).astype(int))
    B = np.stack([S[:, a:b].sum(1) for a, b in zip(edges[:-1], edges[1:]) if b > a], 1)
    return 10 * np.log10(B + 1e-10), hop / sr


def diff_feats(ya, yb, spans, pre):
    """change of yb vs reference ya (16 kHz mono), inside vs outside edit spans."""
    n = min(len(ya), len(yb))
    o = {}
    o[pre + "len_ratio"] = float(len(yb) / max(len(ya), 1))
    o[pre + "same_sample_frac"] = float(np.mean(ya[:n] == yb[:n])) if n else 0.0
    A, hs = logspec(ya[:n]); Bm, _ = logspec(yb[:n])
    T = min(len(A), len(Bm)); A, Bm = A[:T], Bm[:T]
    t = np.arange(T) * hs
    ins = np.zeros(T, bool)
    for a, b in spans:
        ins |= (t >= a) & (t < b)
    d = Bm - A
    lsd = np.sqrt(np.mean(d ** 2, 1))
    e_a, e_b = 10 * np.log10(np.mean(10 ** (A / 10), 1) + 1e-10), 10 * np.log10(np.mean(10 ** (Bm / 10), 1) + 1e-10)
    o[pre + "lsd_all"] = float(lsd.mean())
    o[pre + "lsd_in"] = float(lsd[ins].mean()) if ins.any() else 0.0
    o[pre + "lsd_out"] = float(lsd[~ins].mean()) if (~ins).any() else 0.0
    o[pre + "dE_in_db"] = float((e_b - e_a)[ins].mean()) if ins.any() else 0.0
    o[pre + "dE_out_db"] = float((e_b - e_a)[~ins].mean()) if (~ins).any() else 0.0
    o[pre + "changed_frame_frac"] = float(np.mean(lsd > 3.0))
    o[pre + "changed_frame_frac_out"] = float(np.mean(lsd[~ins] > 3.0)) if (~ins).any() else 0.0
    o[pre + "span_cover"] = float(ins.mean())
    return o


def level_feats(y, pre):
    if len(y) < 1024:
        y = np.pad(y, (0, 1024 - len(y)))
    fr = y[: len(y) // 512 * 512].reshape(-1, 512)
    db = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-10)
    return {pre + "rms_db": float(10 * np.log10(np.mean(y ** 2) + 1e-10)), pre + "silence_frac": float(np.mean(db < -50)),
            pre + "dyn_db": float(np.percentile(db, 95) - np.percentile(db, 10)), pre + "dur_s": float(len(y) / 16000),
            pre + "clip_frac": float(np.mean(np.abs(y) > 0.99))}


RM = re.compile(r"\b(remove|delete|eliminate|erase|mute|get rid of|take out|cut out|extract|isolate|keep only|separate)\s+(?:the\s+|all\s+|any\s+)?([a-z' \-]{3,60}?)(?=[,.;]| and | from | in | so | while | to | throughout | but |$)", re.I)
AD = re.compile(r"\b(add|insert|introduce|overlay|include|layer|mix in|replace [a-z' \-]{3,40}? with)\s+(?:a\s+|an\s+|the\s+|some\s+)?([a-z' \-]{3,60}?)(?=[,.;]| and | to | at | in | throughout | that | which | so | but |$)", re.I)


def targets(instr):
    rm = [m.group(2).strip() for m in RM.finditer(instr)]
    ad = [m.group(2).strip() for m in AD.finditer(instr)]
    ext = [m.group(2).strip() for m in RM.finditer(instr) if m.group(1).lower() in ("extract", "isolate", "keep only", "separate")]
    rm = [r for r in rm if r not in ext]
    return rm[:3], (ad + ext)[:3]


def node_feats(n, nodes, instr, x0):
    t0 = time.time()
    cur, par = n["audio"], nodes[n["parent_key"]]["audio"] if n.get("parent_key") in nodes else x0
    y0, yc, yp = load(x0, 16000), load(cur, 16000), load(par, 16000)
    f = {}
    f.update(level_feats(yc, "cur_")); f.update(level_feats(y0, "orig_"))
    f.update(diff_feats(y0, yc, n["spans"], "d0_"))           # vs original
    f.update(diff_feats(yp, yc, n["spans"], "dp_"))           # vs parent (this edge only)
    t_dsp = time.time() - t0
    t1 = time.time()
    e0, ec, ep = audio_emb(x0), audio_emb(cur), audio_emb(par)
    P = text_emb(PROMPTS); I = text_emb([instr[:400]])[0]
    rm, ad = targets(instr)
    f["clap_cos_orig_cur"] = float(e0 @ ec); f["clap_cos_par_cur"] = float(ep @ ec)
    f["clap_instr_cur"] = float(I @ ec); f["clap_instr_orig"] = float(I @ e0); f["clap_instr_delta"] = f["clap_instr_cur"] - f["clap_instr_orig"]
    zc, z0 = P @ ec, P @ e0
    for k, p in enumerate(PROMPTS):
        nm = p.replace("the sound of ", "").replace(" ", "_")
        f["zs_cur_" + nm] = float(zc[k]); f["zs_orig_" + nm] = float(z0[k]); f["zs_delta_" + nm] = float(zc[k] - z0[k])
    f["n_rm_targets"], f["n_add_targets"] = len(rm), len(ad)
    for tag, lst, sign in (("rm", rm, -1), ("add", ad, 1)):
        if lst:
            T = text_emb(["the sound of " + x for x in lst])
            f["tgt_%s_cur" % tag] = float((T @ ec).mean()); f["tgt_%s_orig" % tag] = float((T @ e0).mean())
            f["tgt_%s_delta" % tag] = f["tgt_%s_cur" % tag] - f["tgt_%s_orig" % tag]
            f["tgt_%s_progress" % tag] = sign * f["tgt_%s_delta" % tag]
        else:
            for s in ("cur", "orig", "delta", "progress"):
                f["tgt_%s_%s" % (tag, s)] = 0.0
    t_clap = time.time() - t1
    # trace / failure / history (observable after executing the edge)
    v = n.get("verify") or {}
    f.update(tr_changed=float(bool(n.get("changed"))), tr_n_tools=float(len(n.get("tools") or [])),
             tr_n_failed=float(len(n.get("failed_calls") or [])), tr_n_read=float(len(n.get("read_calls") or [])),
             tr_error=float(bool(n.get("error"))), tr_verify_n_no=float(v.get("n_no") or 0), tr_verify_ran=float(bool(v)),
             tr_edge_wall_s=float(n.get("edge_wall_s") or 0.0), tr_cost_s=float(n.get("cost_s") or 0.0),
             tr_length_changed=float(bool(n.get("length_changed"))), h_depth=float(n["depth"]),
             h_same_as_parent=float(n.get("state_id") == n.get("parent_state_id")),
             h_same_as_orig=float(n.get("state_id") == nodes[n["episode_id"] + "|S0"]["state_id"]))
    for tl in TOOLS:
        f["tool_" + tl] = float(tl in (n.get("tools") or []))
    path = n["node"].split(".")[1:]
    f["h_n_RR"] = float(path.count("RR")); f["h_n_RV"] = float(path.count("RV"))
    f["h_last_RR"] = float(bool(path) and path[-1] == "RR"); f["h_last_RV"] = float(bool(path) and path[-1] == "RV")
    # count of no-op edges on the path (state unchanged by an action)
    k, noop = n["key"], 0
    while nodes[k].get("parent_key"):
        if nodes[k].get("state_id") == nodes[k].get("parent_state_id"):
            noop += 1
        k = nodes[k]["parent_key"]
    f["h_n_noop"] = float(noop)
    return f, dict(t_dsp=t_dsp, t_clap=t_clap)


def run(names):
    meta = L.load_meta(); x0 = L.x0_paths()
    names = [n for n in names if os.path.isdir(os.path.join(L.PILOT, n, "runs"))]
    if not names:
        return 0
    done = set()
    import glob as _g
    for fo in _g.glob(os.path.join(OUT, "*.jsonl")):
        for l in open(fo):
            try:
                r = json.loads(l); done.add((r["key"], r["state_id"]))
            except Exception:
                pass
    nodes = L.load_tree(names, x0)          # merged collections (depth-2 extensions attach to their parents)
    todo = [n for n in nodes.values() if n["ok"] and n.get("audio") and os.path.isfile(n["audio"])
            and (n["key"], n["state_id"]) not in done]
    fh = {}
    tot = 0
    for n in todo:
        try:
            ft, tm = node_feats(n, nodes, L.instruction(meta[n["episode_id"]]), x0[n["episode_id"]])
        except Exception as e:
            print("FAIL", n["key"], repr(e)[:200], flush=True); continue
        src = n.get("src") or "S0"
        if src not in fh:
            fh[src] = open(os.path.join(OUT, src + ".jsonl"), "a")
        fh[src].write(json.dumps(dict(key=n["key"], state_id=n["state_id"], episode_id=n["episode_id"], node=n["node"], feats=ft, time=tm)) + chr(10))
        fh[src].flush(); tot += 1
    for f in fh.values():
        f.close()
    print(time.strftime("%H:%M:%S"), names, "nodes", len(nodes), "new feats", tot, flush=True)
    return tot


if __name__ == "__main__":
    loop = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a != str(loop)]
    while True:
        run(args)
        if not loop:
            break
        time.sleep(loop)
