# -*- coding: utf-8 -*-
"""Judge stage for SeqEditEnv trees (CPU side; the judge itself is the vLLM server).
  python judge_stage.py prepare <name>   -> pilot/<name>/judge/round_<k>/predictions.json (one unique final waveform per clip per round)
  python judge_stage.py collect <name>   -> pilot/<name>/judge/scores.json  {"clip|final_md5": {...}}
Scoring itself (same scorer, metadata and judge config as the logged table.npz scores):
  cd ~/aec/MMAE && ~/anaconda3/envs/aec/bin/python -m eval.score --metadata ~/aec-agent-v2/splits/MMAE-meta-eval1686.json
     --predictions <round>/predictions.json --base_urls http://localhost:8001/v1 --output_dir <round>/scores --retries 3
Per-clip IF/CR/EM are recomputed exactly like build/build_table.py (majority per rubric -> mean; soft = vote mean;
v1 = first vote; v23 = mean of votes 2-3).
"""
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
META = os.path.expanduser("~/aec-agent-v2/splits/MMAE-meta-eval1686.json")


def prepare(name):
    P = os.path.join(ROOT, "pilot", name)
    nodes = [json.loads(l) for l in open(os.path.join(P, "nodes.jsonl"))]
    meta = {m["id"]: m for m in json.load(open(META))}
    uniq = collections.defaultdict(dict)                 # clip -> md5 -> path
    for n in nodes:
        if n.get("final_ok") and n.get("final_md5"):
            uniq[n["episode_id"]].setdefault(n["final_md5"], n["final_audio"])
    rounds = collections.defaultdict(list)
    for c, d in uniq.items():
        for k, (m, p) in enumerate(sorted(d.items())):
            rounds[k].append((c, m, p))
    mp = {}
    for k, items in rounds.items():
        d = os.path.join(P, "judge", "round_%d" % k)
        os.makedirs(d, exist_ok=True)
        preds = []
        for c, m, p in items:
            user = [msg for msg in meta[c]["messages"] if msg["role"] == "user"]
            preds.append({"id": c, "messages": meta[c]["messages"] + [{"role": "assistant", "content": [{"type": "audio", "audio_url": os.path.abspath(p)}]}]})
            mp["%d|%s" % (k, c)] = "%s|%s" % (c, m)
        json.dump(preds, open(os.path.join(d, "predictions.json"), "w"), ensure_ascii=False)
    json.dump(mp, open(os.path.join(P, "judge", "map.json"), "w"), indent=1)
    print("rounds", {k: len(v) for k, v in rounds.items()}, "unique audios", sum(len(v) for v in rounds.values()))


def per_clip(score_dir):
    ps = {x["sample_id"]: x for x in json.load(open(os.path.join(score_dir, "per_sample.json")))}
    rub = collections.defaultdict(dict)
    for line in open(os.path.join(score_dir, "results.jsonl")):
        x = json.loads(line)
        votes = [v for v in (x.get("scores") or []) if v in (0, 1)]
        rub[x["sample_id"]][x["rubric_id"]] = (x["category"], int(x.get("score") == 1), votes)
    out = {}
    for sid, x in ps.items():
        r = rub[sid]; o = dict(IF=x["instruction_following"], CR=x["consistency"], EM=float(x["exact_match"]))
        for cat, key in (("Instruction Following", "IF"), ("Consistency", "CR")):
            rows = [v for v in r.values() if v[0] == cat]
            if not rows:
                o.update({key + "_soft": None, key + "_v1": None, key + "_v23": None, "n_" + key: 0}); continue
            soft, v1, v23 = [], [], []
            for _, m_, votes in rows:
                if not votes:
                    soft.append(float(m_)); v1.append(float(m_)); v23.append(float(m_)); continue
                soft.append(float(np.mean(votes))); v1.append(float(votes[0]))
                v23.append(float(np.mean(votes[1:])) if len(votes) > 1 else float(votes[0]))
            o.update({key + "_soft": float(np.mean(soft)), key + "_v1": float(np.mean(v1)), key + "_v23": float(np.mean(v23)), "n_" + key: len(rows)})
        out[sid] = o
    return out


def collect(name):
    P = os.path.join(ROOT, "pilot", name)
    mp = json.load(open(os.path.join(P, "judge", "map.json")))
    S = {}
    for kc, cm in mp.items():
        k, c = kc.split("|")
        sd = os.path.join(P, "judge", "round_%s" % k, "scores")
        if not os.path.exists(os.path.join(sd, "per_sample.json")):
            continue
        pc = per_clip(sd)
        if c in pc:
            S[cm] = pc[c]
    json.dump(S, open(os.path.join(P, "judge", "scores.json"), "w"), indent=1)
    print("scored", len(S), "of", len(mp))


if __name__ == "__main__":
    {"prepare": prepare, "collect": collect}[sys.argv[1]](sys.argv[2])
