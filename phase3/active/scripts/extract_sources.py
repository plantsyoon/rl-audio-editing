# seqenv pilot trace 의 generate_sound(mix) 단계에서 "더해진 생성음" 을 정확히 되살린다: g = out - in (구간 안), 구간 밖 차 = 0 확인.
# soft clip 이 걸린 단계는 버린다 (덧셈이 아니게 됨). RL-dev clip 만. 출력: sources/<id>.flac (모노 48k) + sources.jsonl
import json, glob, os, hashlib, numpy as np, soundfile as sf
OUT = os.path.expanduser("~/aecrl/phase3/active/sources"); os.makedirs(OUT, exist_ok=True)
rt = set(json.load(open(os.path.expanduser("~/aecrl/data/splits.json")))["rl_test"])
recs, seen = [], set(); skip = {}
PATHS = sorted(glob.glob(os.path.expanduser("~/aecrl/phase2/seqenv/pilot/*/work/*/*/trace.json")))
PATHS += sorted(glob.glob(os.path.expanduser("~/aec-work/newarch/outputs/*/traces/*.json")))
seen_cp = set()
for p in PATHS:
    try: clip = json.load(open(p)).get("id") or p.split("/")[-3]
    except Exception: continue
    if clip in rt: skip["rl_test"] = skip.get("rl_test", 0) + 1; continue
    t = json.load(open(p)); prev = t.get("input_audio")
    for s in t.get("steps") or []:
        if s.get("stage") != "tool" or not s.get("output"): continue
        cp = (clip, str((s.get("args") or {}).get("prompt"))[:40])
        if s.get("tool") == "generate_sound" and cp in seen_cp: prev = s["output"]; continue
        if s.get("tool") == "generate_sound": seen_cp.add(cp)
        if s["tool"] == "generate_sound" and (s.get("args") or {}).get("mode", "mix") == "mix" and not s.get("length_changed") and os.path.exists(s["output"]) and os.path.exists(prev or ""):
            note = s.get("note") or ""
            if "soft clip" in note: skip["softclip"] = skip.get("softclip", 0) + 1
            else:
                try:
                    a, sra = sf.read(prev, always_2d=True, dtype="float64"); b, srb = sf.read(s["output"], always_2d=True, dtype="float64")
                except Exception: skip["io"] = skip.get("io", 0) + 1; prev = s["output"]; continue
                if sra == srb == 48000 and a.shape == b.shape:
                    d = (b - a).mean(1); sp = s["changed_spans"][0]; i0, i1 = int(round(sp[0] * 48000)), int(round(sp[1] * 48000))
                    outside = np.concatenate([d[:i0], d[i1:]]); g = d[i0:i1]
                    eo = float(np.sqrt(np.mean(outside ** 2))) if outside.size else 0.0; eg = float(np.sqrt(np.mean(g ** 2)))
                    h = hashlib.md5(np.round(g, 5).astype(np.float32).tobytes()).hexdigest()[:12]
                    if eg > 1e-4 and eo < 1e-6 and h not in seen and len(g) >= 48000:
                        seen.add(h)
                        sf.write(os.path.join(OUT, h + ".flac"), (g / (np.max(np.abs(g)) + 1e-9) * 0.5).astype(np.float32), 48000, subtype="PCM_24")
                        recs.append(dict(id=h, prompt=s["args"].get("prompt"), from_clip=clip, dur=round(len(g) / 48000, 2), trace=p))
                    else: skip["check"] = skip.get("check", 0) + 1
                else: skip["sr"] = skip.get("sr", 0) + 1
        prev = s["output"]
with open(os.path.join(OUT, "sources.jsonl"), "w") as f:
    for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("sources", len(recs), "from clips", len({r["from_clip"] for r in recs}), "skip", skip)
for r in recs[:40]: print(r["id"], r["dur"], r["prompt"][:70])
