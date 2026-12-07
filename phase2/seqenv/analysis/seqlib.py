# -*- coding: utf-8 -*-
"""Shared loader for the SeqEditEnv pilot trees (READ-ONLY on pilot/; analysis side).

Rebuilds tree nodes incrementally from pilot/<name>/runs/L*/w*/results.jsonl exactly like tree.py add()
(so analysis can start before tree.py writes nodes.jsonl), then overlays nodes.jsonl (final_audio/final_md5)
and judge/scores.json ({"clip|final_md5": {IF, CR, EM, IF_v1, IF_v23, CR_v1, CR_v23, ...}}) when present.
"""
import csv
import glob
import hashlib
import json
import os
import re

H = os.path.expanduser("~")
ROOT = os.path.join(H, "aecrl/phase2/seqenv")
PILOT = os.path.join(ROOT, "pilot")
META = os.path.join(H, "aec-work/newarch/splits/MMAE-meta-eval1686.json")
MU_PTS = 5.09            # J-points per router minute (PREREG §1: 100*0.5*mu*, mu*=0.10186)
_md5c = {}


def md5(p):
    if p in _md5c:
        return _md5c[p]
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    _md5c[p] = h.hexdigest()
    return _md5c[p]


def merge(spans):
    s = sorted([list(map(float, x)) for x in spans if x and x[1] > x[0]])
    out = []
    for a, b in s:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def load_meta():
    return {m["id"]: m for m in json.load(open(META))}


def instruction(m):
    return ". ".join(c["text"].strip().rstrip(".") for msg in m["messages"] if msg["role"] == "user" for c in msg["content"] if c.get("type") == "text")


def x0_paths():
    af = {r["id"]: json.loads(r["audio_files"])[0] for r in csv.DictReader(open(H + "/aec/MMAE_data/metadata.csv"))}
    return {c: os.path.join(H, "aec/MMAE_data", p) for c, p in af.items()}


def parent_key(k):
    c, node = k.split("|")
    if node in ("S1", "S1r"):
        return c + "|S0"
    return c + "|" + node.rsplit(".", 1)[0]


def load_tree(name, x0=None):
    """-> dict key -> node record (tree.py schema). name = one collection or a list of collections; collections
    are merged before linking so a depth-2 extension (e.g. L2x) attaches to its parents in another collection."""
    names = [name] if isinstance(name, str) else list(name)
    x0 = x0 or x0_paths()
    res = {}
    for nm in names:
        P = os.path.join(PILOT, nm)
        for lvl in sorted(glob.glob(os.path.join(P, "runs", "L*"))):
            tag = os.path.basename(lvl)
            mt = re.match(r"L(\d+)", tag)          # L0, L1, L2, L2_b00 ... (FIN excluded)
            if not mt:
                continue
            for f in sorted(glob.glob(os.path.join(lvl, "w*", "results.jsonl"))):
                for l in open(f):
                    try:
                        r = json.loads(l)
                    except Exception:
                        continue                 # partially written line
                    if r.get("key", "").count("|") != 1 or r.get("mode") == "FINALIZE":
                        continue
                    res.setdefault(r["key"], (int(mt.group(1)), r, nm))
    clips = sorted({k.split("|")[0] for k in res})
    nodes = {}
    for c in clips:
        nodes[c + "|S0"] = dict(key=c + "|S0", episode_id=c, node="S0", state_id=md5(x0[c]), parent_state_id=None, action=None,
                                audio=x0[c], spans=[], length_changed=False, depth=0, cost_s=0.0, ok=True, changed=False,
                                tools=[], failed_calls=[], read_calls=[], verify=None, edge_wall_s=0.0)
    for k in sorted(res, key=lambda k: (res[k][0], k.count("."))):
        lv, r, src = res[k]
        pk = parent_key(k)
        if pk not in nodes:
            continue
        par = nodes[pk]
        c, node = k.split("|")
        nodes[k] = dict(key=k, episode_id=c, node=node, parent=par["node"], parent_key=pk, parent_state_id=par["state_id"],
                        action=r.get("action"), mode=r.get("mode"), seed=r.get("seed"), input_md5=r.get("md5_in"),
                        start_hash_ok=(r.get("md5_in") == par["state_id"]), state_id=r.get("md5_out"), audio=r.get("output"),
                        ok=bool(r.get("ok")), changed=r.get("changed"),
                        spans=merge(par["spans"] + (r.get("spans") or [])),
                        length_changed=bool(par["length_changed"] or r.get("length_changed")), depth=par["depth"] + 1,
                        cost_s=par["cost_s"] + (r.get("wall") or 0.0), edge_wall_s=r.get("wall"), edge_time=r.get("time"),
                        tools=r.get("tools") or [], failed_calls=r.get("failed_calls") or [], read_calls=r.get("read_calls") or [],
                        verify=r.get("verify"), trace=r.get("trace"), error=r.get("error"), src=src)
    S = {}
    for nm in names:
        P = os.path.join(PILOT, nm)
        nj = os.path.join(P, "nodes.jsonl")
        if os.path.exists(nj):
            for l in open(nj):
                try:
                    n = json.loads(l)
                except Exception:
                    continue
                if n.get("key") in nodes and n.get("final_md5"):
                    for f in ("final_audio", "final_md5", "preserve", "final_ok"):
                        nodes[n["key"]][f] = n.get(f)
        for f in sorted(glob.glob(os.path.join(P, "runs", "FIN", "w*", "results.jsonl"))):   # before nodes.jsonl exists
            for l in open(f):
                try:
                    r = json.loads(l)
                except Exception:
                    continue
                if r.get("key") in nodes and r.get("ok") and not nodes[r["key"]].get("final_md5"):
                    nodes[r["key"]].update(final_audio=r.get("output"), final_md5=r.get("md5_out"), preserve=r.get("preserve"), final_ok=True)
        sj = os.path.join(P, "judge", "scores.json")
        if os.path.exists(sj):
            S.update(json.load(open(sj)))
    for k, n in nodes.items():
        fm = n.get("final_md5")
        if fm is None and n["node"] == "S0":
            fm = n["state_id"]            # S0 final = original (no edit -> original)
        s = S.get("%s|%s" % (n["episode_id"], fm)) if fm else None
        n["score"] = s
    return nodes


def value(s, which="maj"):
    """V = 0.5 IF + 0.5 CR (x100). which in maj|v1|v23|soft."""
    if s is None:
        return None
    if which == "maj":
        i, c = s.get("IF"), s.get("CR")
    else:
        i, c = s.get("IF_" + which), s.get("CR_" + which)
    if i is None and c is None:
        return None
    i = c if i is None else i            # clip without rubrics of one category -> the other (as gates.py)
    c = i if c is None else c
    sc = 100.0                              # judge per-clip IF/CR are fractions (gates.py: 100*IF)
    return 0.5 * i * sc + 0.5 * c * sc


def comps(s, which="maj"):
    if s is None:
        return None
    if which == "maj":
        i, c = s.get("IF"), s.get("CR")
    else:
        i, c = s.get("IF_" + which), s.get("CR_" + which)
    if i is None and c is None:
        return None
    i = c if i is None else i
    c = i if c is None else c
    sc = 100.0                              # judge per-clip IF/CR are fractions (gates.py: 100*IF)
    return dict(IF=i * sc, CR=c * sc, EM=100.0 * float(s.get("EM") or 0.0))
