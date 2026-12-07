# -*- coding: utf-8 -*-
"""통제 환경 인스턴스 레시피 생성 (오디오 계산 없음, 결정적 seed). 출력: data/instances.jsonl, data/split.json
사전 고정 (CONTROLLED_ENV_DESIGN.md §3): seed 20261130, 배경 RL-dev clip (RL-test·소스 clip 제외, 48 kHz, ≥ 10.5 s),
소스 그룹(=소스가 나온 clip) 23개를 train 13 / val 4 / test 6, 배경 train 120 / val 40 / test 80, 배경당 인스턴스 3개."""
import json, os, re, random
import soundfile as sf, numpy as np
R = os.path.expanduser("~/aecrl/phase3/active")
WAV = os.path.expanduser("~/aec/MMAE_data/wav/%s/audio1.wav")
SEED = 20261130
sp = json.load(open(os.path.expanduser("~/aecrl/data/splits.json")))
rt = set(sp["rl_test"]); dev = [c for c in sp["rl_dev"] if c not in rt]
src = [json.loads(l) for l in open(R + "/sources/sources.jsonl")]
src_clips = {s["from_clip"] for s in src}

def short(p):
    p = re.sub(r'["()]', "", p.split(",")[0]).strip()
    w = p.split()
    return " ".join(w[:6]).lower()

for s in src: s["query"] = short(s["prompt"])
rng = random.Random(SEED)
groups = sorted({s["from_clip"] for s in src}); rng.shuffle(groups)
gsplit = {g: ("train" if i < 13 else "val" if i < 17 else "test") for i, g in enumerate(groups)}
bgs = []
for c in sorted(dev):
    if c in src_clips: continue
    try: i = sf.info(WAV % c)
    except Exception: continue
    if i.samplerate == 48000 and i.duration >= 10.5: bgs.append((c, i.duration))
rng.shuffle(bgs)
bsplit = {}
for i, (c, d) in enumerate(bgs[:240]): bsplit[c] = "train" if i < 120 else "val" if i < 160 else "test"
dur = dict(bgs)
TASKS = [("remove", 0.40), ("lower", 0.20), ("compound", 0.25), ("absent", 0.15)]

def pick_task(r):
    u, a = r.random(), 0.0
    for t, p in TASKS:
        a += p
        if u < a: return t
    return "remove"

def place(r, n, L, taken):
    out = []
    for _ in range(200):
        if len(out) == n: break
        t0 = round(r.uniform(0.2, 9.8 - L), 3)
        if all(t0 + L + 0.3 <= a or t0 >= b + 0.3 for a, b in taken + out): out.append((t0, round(t0 + L, 3)))
    return out

inst = []
for c, splt in sorted(bsplit.items()):
    pool = [s for s in src if gsplit[s["from_clip"]] == splt]
    for j in range(3):
        r = random.Random("%d|%s|%d" % (SEED, c, j))
        task = pick_task(r)
        bg_off = round(r.uniform(0, dur[c] - 10.0 - 0.01), 3)
        A = r.choice(pool)
        k2 = lambda s: " ".join(s["query"].split()[:2])          # 비슷한 소리 (doorbell ringing / doorbell ringing chime) 는 다른 대상으로 쓰지 않는다
        others = [s for s in pool if k2(s) != k2(A) and s["from_clip"] != A["from_clip"]]
        B = r.choice(others) if task == "compound" else None
        D = r.choice([s for s in others if B is None or (k2(s) != k2(B) and s["from_clip"] != B["from_clip"])]) if (task == "absent" or r.random() < 0.5) else None
        taken, ev = [], {}
        for role, s in (("A", A if task != "absent" else None), ("B", B), ("D", D)):
            if s is None: continue
            L = round(r.uniform(0.6, min(2.0, s["dur"])), 3); k = r.choice([1, 2, 3])
            spans = place(r, k, L, taken); taken += spans
            ev[role] = dict(src=s["id"], query=s["query"], excerpt_start=round(r.uniform(0, max(0.0, s["dur"] - L)), 3), len=L,
                            spans=spans, snr_db=r.choice([3, 9, 15]))
        qA = A["query"]; qB = B["query"] if B else None
        instr = {"remove": "Remove the %s." % qA, "lower": "Make the %s quieter." % qA, "absent": "Remove the %s." % qA,
                 "compound": "Remove the %s and make the %s quieter." % (qA, qB)}[task]
        inst.append(dict(iid="%s_%d" % (c[-10:], j), bg=c, split=splt, task=task, bg_off=bg_off, qA=qA, qB=qB, events=ev,
                         instruction=instr, src_group_A=A["from_clip"]))
os.makedirs(R + "/data", exist_ok=True)
with open(R + "/data/instances.jsonl", "w") as f:
    for x in inst: f.write(json.dumps(x, ensure_ascii=False) + "\n")
json.dump(dict(seed=SEED, source_groups=gsplit, backgrounds=bsplit, n_bg_candidates=len(bgs)), open(R + "/data/split.json", "w"), indent=1)
from collections import Counter
print(len(inst), Counter((x["split"], x["task"]) for x in inst))
print("queries", sorted({s["query"] for s in src}))
