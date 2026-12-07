# -*- coding: utf-8 -*-
"""Reliability tiers for the logged transitions (TRAJECTORY_AUDIT update), CPU, read-only.
Bitwise linkage is recomputed EXCLUDING silence and common padding: only samples where input or output is
non-silent (|x| > 1e-4) count, and >= 0.1 s of such active samples must be bit-identical AND they must be >= 5%
of the active samples. Tiers per transition:
  A = verified link + action params (trace args) + reward (terminal transition whose post-preserve final output is scored)
  B = verified link + action params, no reward
  C = verified link + action type only (file name; no trace)
  D = path/shape inference only (no content verification)
A/B are RL candidates; C/D are environment analysis only.
"""
import collections
import json
import os

import numpy as np
from scipy.io import wavfile

D = os.path.expanduser("~/aecrl/phase2/seqenv/audit")
E = [json.loads(l) for l in open(D + "/episodes.jsonl")]


def rd(p):
    sr, y = wavfile.read(p)
    y = np.asarray(y)
    if y.dtype.kind == "i":
        y = y.astype(np.float64) / np.iinfo(y.dtype).max
    y = y.astype(np.float64)
    return sr, (y if y.ndim > 1 else y[:, None])


def active_eq(a, b):
    try:
        sa, ya = rd(a); sb, yb = rd(b)
    except Exception:
        return None, None
    if sa != sb:
        return 0.0, 0.0
    m = min(len(ya), len(yb)); c = min(ya.shape[1], yb.shape[1])
    ya, yb = ya[:m, :c], yb[:m, :c]
    act = (np.abs(ya) > 1e-4).any(1) | (np.abs(yb) > 1e-4).any(1)
    if act.sum() == 0:
        return 0.0, 0.0
    eq = (ya == yb).all(1) & act
    return float(eq.sum() / act.sum()), float(eq.sum() / sa)


T = []
seen_out = collections.Counter()
for e in E:
    for c in e["chains"]:
        tr = c["transitions"]
        for k, t in enumerate(tr):
            frac, secs = active_eq(t["input"], t["output"]) if (t["in_ok"] and t["out_ok"]) else (None, None)
            bit = frac is not None and frac >= 0.05 and secs >= 0.1
            traced = t["evidence"].startswith("trace+")
            terminal = (k == len(tr) - 1)
            reward = terminal and e["has_final_score"] and bool(e.get("final") and e["final"].get("equals_preserved"))
            verified = traced or bit
            if verified and traced and reward:
                tier = "A"
            elif verified and traced:
                tier = "B"
            elif verified:
                tier = "C"
            else:
                tier = "D"
            seen_out[t["out_md5"]] += 1
            T.append(dict(run=e["run"], id=e["id"], split=e["split"], step=t["step"], tool=t["tool"], tier=tier, traced=traced,
                          bit_active=bit, active_eq=frac, active_eq_s=secs, terminal=terminal, reward=reward, out_md5=t["out_md5"],
                          cx=e["cat"].get("complexity", "?")))
for t in T:
    t["dup_output"] = seen_out[t["out_md5"]] > 1
json.dump(T, open(D + "/tiers.json", "w"))
C = collections.Counter
out = dict(n=len(T), tier=C(t["tier"] for t in T), tier_rl_dev=C(t["tier"] for t in T if t["split"] == "rl_dev"),
           tier_rl_test=C(t["tier"] for t in T if t["split"] == "rl_test"),
           bit_old_vs_new=dict(old_bitwise=sum(1 for e in E for c in e["chains"] for t in c["transitions"] if t["evidence"].endswith("bitwise")),
                               new_active_bitwise=sum(t["bit_active"] for t in T)),
           traced=sum(t["traced"] for t in T), terminal=sum(t["terminal"] for t in T), with_reward=sum(t["reward"] for t in T),
           dup_output_transitions=sum(t["dup_output"] for t in T), unique_outputs=len(seen_out),
           unique_A_B_rl_dev=len({t["out_md5"] for t in T if t["tier"] in "AB" and t["split"] == "rl_dev"}),
           tier_by_cx=collections.defaultdict(C))
for t in T:
    out["tier_by_cx"][t["cx"]][t["tier"]] += 1
json.dump(out, open(D + "/tiers_summary.json", "w"), indent=1, default=dict)
print(json.dumps(out, indent=1, default=dict))
