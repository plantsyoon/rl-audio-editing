import json, glob, collections, os, sys
keys = collections.Counter(); tools = collections.Counter(); samsec = collections.defaultdict(list)
fails = collections.Counter(); notes = collections.defaultdict(collections.Counter)
paths = glob.glob(os.path.expanduser("~/aecrl/phase2/seqenv/pilot/*/work/*/*/trace.json"))
for p in paths:
    try: t = json.load(open(p))
    except Exception: continue
    for s in t.get("steps") or []:
        keys.update(s.keys())
        if s.get("stage") == "tool":
            tl = s.get("tool"); tools[tl] += 1
            if s.get("sam"): samsec[tl].append(s["sam"].get("sam_seconds", 0))
            if not s.get("changed_spans"): fails[tl] += 1
            n = (s.get("note") or "")[:40]; notes[tl][n] += 1
        elif s.get("stage") not in (None,):
            pass
print("n traces", len(paths)); print("step keys", keys.most_common(40))
print("tool counts", tools.most_common())
print("nochange (empty spans)", fails.most_common())
import statistics as st
for k, v in samsec.items():
    v = sorted(v); print("sam_seconds", k, len(v), "median %.1f p90 %.1f" % (st.median(v), v[int(.9*len(v))-1] if len(v)>1 else v[0]))
for k in ["volume","eq","gain_stem","residual","separate","mix","cut","insert","mute","fade","normalize","reverb","speed","pitch","stretch_span","repeat","reverse"]:
    if k in notes: print(k, notes[k].most_common(4))
