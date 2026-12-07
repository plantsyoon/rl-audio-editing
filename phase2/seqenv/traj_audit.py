# -*- coding: utf-8 -*-
"""Step 1 (CPU only, read-only on ~/aec-work): audit every intermediate wav under newarch outputs/*/work/**.

Router invariant (src/router/router.py `_exec_tool`): state["step"] += 1 for EVERY tool call (read/failed included);
only a SUCCESSFUL edit writes  work/<id>/step<N>_<tool>.wav  and sets state["current"] = that file, so the input of
successful edit k is the output of successful edit k-1 (or the episode's primary input). After the loop, preserve()
writes work/<id>/preserved.wav (= final output, copied/hard-linked to audio/<id>.wav). With AGENT_SPLIT_MULTI the
children live in work/<id>/split<k>/ and child k's input is child k-1's final output.
Other files (lp_*, vs_*, d_step, *_after_removal, *_mix, *_final ...) are tool-internal temporaries, NOT states.

Linkage evidence per transition (input file -> output file):
  trace   : the run's trace lists the step with this output path (authoritative, args known)
  bitwise : >= 5% of samples are bit-identical between input and output at the same index (span edits keep the
            rest bit-exact; two independently generated audios essentially never share exact float samples)
  shape   : same sample rate and (if not a length-changing tool) same length, but no bit-identical samples
  none    : cannot be read / sr mismatch
Writes ~/aecrl/phase2/seqenv/audit/{episodes.jsonl, files.jsonl, summary.json}.
"""
import collections
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
from scipy.io import wavfile

H = os.path.expanduser("~")
OUT = H + "/aec-work/newarch/outputs"
DATA = H + "/aec/MMAE_data"
DST = H + "/aecrl/phase2/seqenv/audit"
os.makedirs(DST, exist_ok=True)
STEP_RE = re.compile(r"^step(\d+)_(.+)\.wav$")
LEN_TOOLS = {"speed", "cut", "insert", "repeat", "stretch_span", "move", "swap", "generate_sound", "mix"}

meta = {}
with open(DATA + "/metadata.csv") as f:
    for r in csv.DictReader(f):
        ops = "|".join(sorted({o["operation"] for o in json.loads(r["operations"])}))
        meta[r["id"]] = dict(complexity=r["complexity"], modality=r["modality"], ops=ops, n_audio=int(r["num_audios"]),
                             instruction=r["instruction"], audio_files=json.loads(r["audio_files"]))
sp = json.load(open(H + "/aecrl/data/splits.json"))
DEV, TEST = set(sp["rl_dev"]), set(sp["rl_test"])
EVAL = set(
           [m["id"] for m in json.load(open(H + "/aec-agent-v2/splits/MMAE-meta-eval1686.json"))])


def split_of(cid):
    return "rl_dev" if cid in DEV else "rl_test" if cid in TEST else "eval1686_excluded" if cid in EVAL else "not_in_eval1686"


_cache = {}


def load(p):
    if p in _cache:
        return _cache[p]
    r = dict(path=p, ok=False)
    try:
        st = os.stat(p); r.update(size=st.st_size, mtime=st.st_mtime, ino=st.st_ino)
        sr, y = wavfile.read(p, mmap=False)
        y = np.asarray(y)
        r.update(sr=int(sr), n=int(y.shape[0]), ch=int(y.shape[1]) if y.ndim > 1 else 1, dtype=str(y.dtype))
        yf = y.astype(np.float64)
        r["finite"] = bool(np.isfinite(yf).all()); r["silent"] = bool(np.abs(yf).max() == 0) if y.size else True
        r["md5"] = hashlib.md5(y.tobytes()).hexdigest()
        r["ok"] = r["n"] > 0 and r["finite"]
        r["_y"] = y
    except Exception as e:
        r["err"] = repr(e)[:160]
    if len(_cache) > 64:
        _cache.pop(next(iter(_cache)))
    _cache[p] = r
    return r


def link(a, b, tool):
    """evidence that file b was produced from file a."""
    if not (a.get("ok") and b.get("ok")):
        return "none", None
    if a["sr"] != b["sr"]:
        return "none", None
    ya, yb = a["_y"], b["_y"]
    if ya.ndim == 1: ya = ya[:, None]
    if yb.ndim == 1: yb = yb[:, None]
    m = min(len(ya), len(yb)); c = min(ya.shape[1], yb.shape[1])
    if m == 0:
        return "none", None
    eq = float((ya[:m, :c] == yb[:m, :c]).all(1).mean())
    if eq >= 0.05:
        return "bitwise", eq
    if tool not in LEN_TOOLS and len(ya) != len(yb):
        return "none", eq
    return "shape", eq


def primary_input(cid, trace):
    if trace and trace.get("input_audio") and os.path.isfile(trace["input_audio"]):
        return trace["input_audio"], "trace"
    af = meta.get(cid, {}).get("audio_files") or ["wav/%s/audio1.wav" % cid]
    return os.path.join(DATA, af[0]), ("audio1_assumed" if len(af) > 1 else "single_input")


def trace_steps(trace):
    """successful edit steps from a trace (with output path), including split children."""
    if not trace:
        return None
    rows = []
    for s in trace.get("steps", []):
        if s.get("stage") == "tool" and s.get("output"):
            rows.append(dict(step=s.get("step"), tool=s.get("tool"), args=s.get("args"), output=s["output"]))
    return rows


t0 = time.time()
wavs = sorted(set(glob.glob(OUT + "/*/work/**/*.wav", recursive=True)) | set(glob.glob(OUT + "/*/*/work/**/*.wav", recursive=True)))
print("wav files", len(wavs), flush=True)
by_ep = collections.defaultdict(list)
for p in wavs:
    rel = os.path.relpath(p, OUT).split(os.sep)         # RUN[/VARIANT]/work/ID/[splitK/]file
    w = rel.index("work")
    by_ep[("/".join(rel[:w]), rel[w + 1])].append(p)

files_out = open(DST + "/files.jsonl", "w"); eps_out = open(DST + "/episodes.jsonl", "w")
S = collections.Counter(); per_cat = collections.defaultdict(collections.Counter)
for n_ep, ((run, cid), ps) in enumerate(sorted(by_ep.items())):
    rd = os.path.join(OUT, run)
    tp = os.path.join(rd, "traces", cid + ".json")
    trace = json.load(open(tp)) if os.path.isfile(tp) else None
    tsteps = trace_steps(trace)
    wd = os.path.join(rd, "work", cid)
    # group files by sub-route directory ('' = main route, 'splitK' = split child K)
    groups = collections.defaultdict(list)
    for p in ps:
        sub = os.path.relpath(os.path.dirname(p), wd)
        groups["" if sub == "." else sub].append(p)
    kinds = collections.Counter()
    for p in ps:
        b = os.path.basename(p)
        k = "step" if STEP_RE.match(b) else "preserved" if b == "preserved.wav" else "internal"
        kinds[k] += 1
    # chain(s)
    chains = []
    order = sorted(groups, key=lambda g: (g != "", int(re.sub(r"\D", "", g) or 0)))
    split_mode = any(g.startswith("split") for g in groups)
    inp, inp_src = primary_input(cid, trace)
    cur_in = inp
    for g in order:
        if split_mode and g == "":
            continue                                       # parent dir of a split episode holds no step files of its own
        st = sorted([(int(STEP_RE.match(os.path.basename(p)).group(1)), STEP_RE.match(os.path.basename(p)).group(2), p)
                     for p in groups[g] if STEP_RE.match(os.path.basename(p))])
        pres = [p for p in groups[g] if os.path.basename(p) == "preserved.wav"]
        trans = []
        a = load(cur_in)
        for (k, tool, p) in st:
            b = load(p)
            ev, eq = link(a, b, tool)
            in_trace = None
            if tsteps is not None:
                in_trace = any(os.path.basename(str(t["output"])) == os.path.basename(p) and
                               (g == "" or ("/" + g + "/") in str(t["output"])) for t in tsteps)
                if in_trace:
                    ev = "trace+" + ev
            trans.append(dict(step=k, tool=tool, input=a["path"], output=p, evidence=ev, eq_frac=eq,
                              in_ok=a.get("ok", False), out_ok=b.get("ok", False), out_md5=b.get("md5"),
                              out_silent=b.get("silent"), mtime=b.get("mtime")))
            a = b
        last = a
        fin = load(pres[0]) if pres else None
        chains.append(dict(group=g, input=cur_in, transitions=trans, preserved=pres[0] if pres else None,
                           preserved_ok=fin.get("ok") if fin else None,
                           preserved_from_last=(link(last, fin, "preserve")[0] if fin else None)))
        if split_mode and fin and fin.get("ok"):
            cur_in = fin["path"]                           # next child starts from this child's final output
        elif split_mode and st:
            cur_in = st[-1][2]
    # final audio linkage
    fa = os.path.join(rd, "audio", cid + ".wav")
    final = None
    if os.path.isfile(fa):
        fr = load(fa)
        same = [c["preserved"] for c in chains if c["preserved"] and load(c["preserved"]).get("md5") == fr.get("md5")]
        final = dict(path=fa, ok=fr.get("ok"), md5=fr.get("md5"), equals_preserved=bool(same))
    # scores
    has_score = False
    rp = os.path.join(rd, "scores", "per_sample.json")
    if os.path.isfile(rp):
        try:
            has_score = any(str(x.get("sample_id")) == cid for x in json.load(open(rp)))
        except Exception:
            pass
    has_rs = os.path.isdir(os.path.join(OUT, "RS_" + run))
    tr_all = [t for c in chains for t in c["transitions"]]
    valid = [t for t in tr_all if t["in_ok"] and t["out_ok"] and t["evidence"].split("+")[-1] in ("bitwise", "shape")]
    # longest fully-valid prefix chain from the original input
    pref = 0
    for t in tr_all:
        if t in valid:
            pref += 1
        else:
            break
    mt = [t["mtime"] for t in tr_all if t.get("mtime")]
    ep = dict(run=run, id=cid, split=split_of(cid), cat=meta.get(cid, {}), has_trace=trace is not None,
              input=inp, input_src=inp_src, split_mode=split_mode, n_files=len(ps), kinds=dict(kinds),
              n_transitions=len(tr_all), n_valid=len(valid), valid_prefix=pref,
              evidence=dict(collections.Counter(t["evidence"] for t in tr_all)),
              tools=[t["tool"] for t in tr_all], final=final, has_final_score=has_score, has_RS=has_rs,
              wall_trace=(trace or {}).get("timing", {}).get("wall_seconds"),
              mtime_span_s=(max(mt) - min(mt)) if len(mt) > 1 else 0.0,
              chains=[dict(c, transitions=[{k: v for k, v in t.items() if k != "mtime"} for t in c["transitions"]]) for c in chains])
    ep["cat"] = {k: v for k, v in ep["cat"].items() if k in ("complexity", "modality", "ops", "n_audio")}
    eps_out.write(json.dumps(ep, default=float) + "\n")
    for p in ps:
        r = load(p)
        files_out.write(json.dumps(dict(path=p, ok=r.get("ok"), err=r.get("err"), size=r.get("size"), sr=r.get("sr"),
                                        n=r.get("n"), silent=r.get("silent"), kind=("step" if STEP_RE.match(os.path.basename(p)) else
                                        "preserved" if os.path.basename(p) == "preserved.wav" else "internal"))) + "\n")
    if n_ep % 200 == 0:
        print(n_ep, len(by_ep), "%.0fs" % (time.time() - t0), flush=True)
files_out.close(); eps_out.close()
print("done %.0fs" % (time.time() - t0))
