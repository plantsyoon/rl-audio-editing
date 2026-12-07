# per-tool wall-time estimate from seqenv results.jsonl (time.tool ~ sum_k n_k * t_k, NNLS) + SAM per-call stats from aec-agent-v2 traces
import json, glob, collections, numpy as np, os
from scipy.optimize import nnls
rows = []
for p in glob.glob(os.path.expanduser("~/aecrl/phase2/seqenv/pilot/*/runs/*/w*/results.jsonl")):
    for l in open(p):
        try: r = json.loads(l)
        except Exception: continue
        if not r.get("ok") or not r.get("time") or not r.get("trace"): continue
        try: t = json.load(open(r["trace"]))
        except Exception: continue
        c = collections.Counter(s["tool"] for s in t.get("steps", []) if s.get("stage") == "tool" and not s.get("rule"))
        rows.append((c, r["time"]["tool"], r["wall"]))
names = sorted({k for c, _, _ in rows for k in c})
X = np.array([[c.get(k, 0) for k in names] for c, _, _ in rows], float); y = np.array([t for _, t, _ in rows])
w, res = nnls(X, y)
print("n runs", len(rows), "median wall %.1f  median tool-time %.1f" % (np.median([r[2] for r in rows]), np.median(y)))
for k, v in sorted(zip(names, w), key=lambda z: -z[1]): print("  %-15s n=%4d  est %.1f s/call" % (k, int(X[:, names.index(k)].sum()), v))
# single-tool runs: direct
one = collections.defaultdict(list)
for c, t, _ in rows:
    ed = [k for k in c if k not in ("transcribe", "detect_events", "diarize", "describe", "analyze_music")]
    if len(ed) == 1 and c[ed[0]] == 1 and sum(c.values()) == 1: one[ed[0]].append(t)
print("single-call-only runs:", {k: (len(v), round(float(np.median(v)), 2)) for k, v in one.items()})
per = collections.defaultdict(list)
for p in glob.glob(os.path.expanduser("~/aec-agent-v2/outputs/*/traces/*.json")):
    try: t = json.load(open(p))
    except Exception: continue
    for s in t.get("steps", []):
        sm = s.get("sam") or {}
        if sm.get("sam_calls"): per[s.get("tool")].append(sm["sam_seconds"] / sm["sam_calls"])
for k, v in per.items():
    v = np.array(v); print("aec-agent-v2 SAM s/call %-10s n=%d median %.2f p90 %.2f" % (k, len(v), np.median(v), np.percentile(v, 90)))
