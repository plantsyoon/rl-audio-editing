# seqenv pilot trace 615개: Read 결과가 편집 인자(구간·대상 설명)에 실제로 쓰였나
import json, glob, os, collections
READ = {"transcribe", "detect_events", "diarize", "describe", "analyze_music"}
paths = glob.glob(os.path.expanduser("~/aecrl/phase2/seqenv/pilot/*/work/*/*/trace.json"))
C = collections.Counter(); by = collections.defaultdict(collections.Counter)
for p in paths:
    try: t = json.load(open(p))
    except Exception: continue
    seen = []   # (tool, start, end, label)
    # pre_read 결과도 포함
    for k in ("pre_read", "first_listen"):
        v = t.get(k)
        if isinstance(v, dict):
            for it in (v.get("items") or []):
                if it.get("start") is not None: seen.append((k, it["start"], it["end"], str(it.get("label", ""))))
    for s in t.get("steps") or []:
        if s.get("stage") != "tool": continue
        tl = s.get("tool")
        if tl in READ:
            for it in ((s.get("result") or {}).get("items") or []):
                if it.get("start") is not None: seen.append((tl, it["start"], it["end"], str(it.get("label", ""))))
            continue
        if s.get("error") or s.get("rule"): continue
        a = s.get("args") or {}
        st, en = a.get("start"), a.get("end")
        C["edit"] += 1
        if st is None and en is None:
            C["edit_global"] += 1; by[tl]["global"] += 1; continue
        src = None
        for (rt, s0, e0, lab) in seen:
            if (st is None or abs(float(st) - s0) < 0.06 or abs(float(st) - e0) < 0.06) and (en is None or abs(float(en) - e0) < 0.06 or abs(float(en) - s0) < 0.06):
                src = rt; break
        if src: C["span_from_read"] += 1; by[tl]["from_" + src] += 1
        else: C["span_not_from_read"] += 1; by[tl]["span_other"] += 1
    C["traces"] += 1
    C["traces_with_read"] += bool(seen)
print(dict(C))
for k, v in sorted(by.items(), key=lambda kv: -sum(kv[1].values())): print(k, dict(v))
