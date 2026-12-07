# [사후 기술 통계, 확증 아님] 기여 분해용 추가 대비 (test, 배경 그룹 bootstrap) + 결정 시간 측정 (val 20 인스턴스)
import json, os, sys, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/aecrl"))
import numpy as np, torch
from collections import defaultdict
import active_env as A, supervised as SUP
from rl_train import PiV, greedy_policy
R = A.R; rng = np.random.default_rng(1)
insts = {json.loads(l)["iid"]: json.loads(l) for l in open(R + "/data/instances.jsonl")}
def per(name):
    by = defaultdict(list)
    for l in open(R + "/results/final/%s.jsonl" % name): r = json.loads(l); by[r["iid"]].append(r["J"])
    return {k: float(np.mean(v)) for k, v in by.items()}
def boot(a, b):
    ids = sorted(a); G = defaultdict(list)
    for i in ids: G[insts[i]["bg"]].append(a[i] - b[i])
    G = list(G.values()); s = np.array([sum(g) for g in G]); n = np.array([len(g) for g in G]); idx = rng.integers(0, len(G), (10000, len(G)))
    bs = s[idx].sum(1) / n[idx].sum(1); return round(float(s.sum() / n.sum()), 3), [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
P = {n: per(n) for n in ("RL_reinforce", "RL_abl_noreadact", "RL_hsweep_H1", "B4", "B4_noread", "B4_H1", "B1", "X_explo_bc_b4", "RL_ppo", "RL_abl_H2")}
out = {}
for a, b in (("RL_reinforce", "B1"), ("B4", "B1"), ("B4_noread", "B1"), ("X_explo_bc_b4", "B4"), ("RL_reinforce", "B4_noread"), ("RL_reinforce", "B4_H1"),
             ("RL_hsweep_H1", "B4_H1"), ("RL_reinforce", "RL_ppo"), ("RL_reinforce", "RL_abl_H2"), ("B4", "B4_noread")):
    out["%s - %s" % (a, b)] = boot(P[a], P[b]); print(a, "-", b, out["%s - %s" % (a, b)])
va = A.load_insts("val")[:20]; env = A.Env()
net = PiV(A.OBS_DIM, 38); d = sorted(__import__("glob").glob(R + "/runs/main_reinforce_lr0.0003_x0.0_seed0"))[0]; net.load_state_dict(torch.load(d + "/best.pt"))
b4 = SUP.greedy_from(pickle.load(open(R + "/results/supervised/main_B4.pkl", "rb")), "B4", 1.0)
for name, pol in (("REINFORCE", greedy_policy(net, "pi")), ("B4", b4)):
    t = time.time(); steps = sum(A.run_policy(env, i, pol)["len"] for i in va); out["decision_ms_per_step_" + name] = round(1000 * (time.time() - t) / steps, 3)
    print(name, out["decision_ms_per_step_" + name], "ms/step")
json.dump(out, open(R + "/results/EXTRA_CONTRASTS.json", "w"), indent=1)
