import json, glob, collections, os, statistics as st
D = os.path.expanduser("~/aec-work/newarch/cache/perception")
rt = set(json.load(open(os.path.expanduser("~/aecrl/data/splits.json")))["rl_test"])
fs = sorted(glob.glob(D + "/*.json")); bad = 0
ops = collections.Counter(); secs = collections.defaultdict(list); clips = collections.defaultdict(set); backends = collections.defaultdict(collections.Counter)
nitems = collections.defaultdict(list)
for f in fs:
    sid = os.path.basename(f)[:-5].split("#")[0]
    try: d = json.load(open(f))
    except Exception: bad += 1; continue
    for op, v in d.items():
        if not isinstance(v, dict): continue
        for k, r in v.items():
            if not isinstance(r, dict): continue
            ops[op] += 1; clips[op].add(sid)
            if r.get("seconds") is not None and not r.get("cached"): secs[op].append(r["seconds"])
            backends[op][(r.get("backend") or "")[:60]] += 1
            nitems[op].append(len(r.get("items") or []))
allc = set().union(*clips.values())
print("files", len(fs), "unparseable", bad, "clips", len(allc), "in_rl_test", len(allc & rt), "rl_dev", len(allc - rt))
for op in ops:
    s = secs[op]
    print("%-14s calls %5d clips %4d (dev %d) sec median %s p90 %s items median %s" % (op, ops[op], len(clips[op]), len(clips[op] - rt),
          round(st.median(s), 2) if s else None, round(sorted(s)[int(.9 * len(s))], 2) if s else None, st.median(nitems[op])))
    print("   backends", backends[op].most_common(3))
