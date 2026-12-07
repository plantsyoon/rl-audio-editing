# -*- coding: utf-8 -*-
"""Pilot clip selection (RL-dev only; RL-test sealed), seed 20261128, single-input clips, random within category
(NOT failure-conditioned). Sequential candidates: multi-instruction, multi-round, multi-part (most multi-step
transitions in the audit) + single as weak-sequential control.  120 = 35 + 35 + 35 + 15.
Smoke = the first 4/4/4/3 of each list (re-used as part of the 120)."""
import csv, json, os, random
H = os.path.expanduser("~")
meta = {m["id"]: m for m in json.load(open(H + "/aec-work/newarch/splits/MMAE-meta-eval1686.json"))}
sp = json.load(open(H + "/aecrl/data/splits.json")); dev = set(sp["rl_dev"]); test = set(sp["rl_test"])
NA = {r["id"]: int(r["num_audios"]) for r in csv.DictReader(open(H + "/aec/MMAE_data/metadata.csv"))}
cats = {"multi-instruction": 35, "multi-round": 35, "multi-part": 35, "single": 15}
rng = random.Random(20261128); sel = {}
for c, k in cats.items():
    pool = sorted(i for i, m in meta.items() if i in dev and i not in test and NA.get(i) == 1 and m["complexity"] == c)
    sel[c] = rng.sample(pool, k); print(c, "pool", len(pool), "take", k)
assert not (set(sum(sel.values(), [])) & test)
os.makedirs("pilot", exist_ok=True)
json.dump(sel, open("pilot/clips120.json", "w"), indent=1)
json.dump({c: v[:(3 if c == "single" else 4)] for c, v in sel.items()}, open("pilot/smoke_clips.json", "w"), indent=1)
