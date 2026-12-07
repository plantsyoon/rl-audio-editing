# -*- coding: utf-8 -*-
"""test 1회 평가 결과로 사전 등록 게이트 G1–G5 와 탐색적 Δ 6개를 계산한다 (배경 그룹 cluster bootstrap 10,000회, Holm).
"최선"은 모두 val 로 고른다 (test 로 고르지 않는다). 출력: results/FINAL_ANALYSIS.json"""
import json, os, glob
from collections import defaultdict
import numpy as np
R = os.path.expanduser("~/aecrl/phase3/active"); B = 10000; rng = np.random.default_rng(20261130)
def jl(p): return [json.loads(l) for l in open(p)]
fz = json.load(open(R + "/FREEZE.json")); items = fz["items"]
insts = {x["iid"]: x for x in jl(R + "/data/instances.jsonl")}

# ---- test 에피소드 (인스턴스별 평균: seed 여러 개면 평균) ----
test, extra = {}, {}
for name in items:
    p = R + "/results/final/%s.jsonl" % name
    if not os.path.exists(p): continue
    rows = jl(p); by = defaultdict(list)
    for r in rows: by[r["iid"]].append(r)
    test[name] = {i: float(np.mean([r["J"] for r in v])) for i, v in by.items()}
    extra[name] = dict(Q=float(np.mean([r["Q"] for r in rows])), cost=float(np.mean([r["cost"] for r in rows])),
                       reads=float(np.mean([sum(r["reads"].values()) for r in rows])), read_rate=float(np.mean([sum(r["reads"].values()) > 0 for r in rows])),
                       n_edit=float(np.mean([r["n_edit"] for r in rows])), len=float(np.mean([r["len"] for r in rows])),
                       first={i: [r["hist"][0] for r in v] for i, v in by.items()},
                       by_task={t: float(np.mean([r["J"] for r in rows if insts[r["iid"]]["task"] == t])) for t in ("remove", "lower", "compound", "absent")},
                       seed_means=[float(np.mean([r["J"] for r in rows if r.get("seed") == s])) for s in sorted({r.get("seed") for r in rows if r.get("seed") is not None})])
ids = sorted(test["B1"]); bg = {i: insts[i]["bg"] for i in ids}

# ---- val (선택용) ----
def val_of(name):
    it = items[name]
    if it["kind"] == "template":
        H = it.get("H", 4)
        v = [json.loads(l)["J"] for f in glob.glob(R + "/results/templates/part?.jsonl") for l in open(f)
             if (lambda r: r["pol"] == it["name"] and r["H"] == H and r["lam"] == 1.0 and r["split"] == "val")(json.loads(l))]
        return float(np.mean(v))
    if it["kind"] == "random":
        v = [json.loads(l)["J"] for f in glob.glob(R + "/results/templates/part?.jsonl") for l in open(f)
             if (lambda r: r["pol"].startswith("random_s") and r["H"] == 4 and r["lam"] == 1.0 and r["split"] == "val")(json.loads(l))]
        return float(np.mean(v))
    if it["kind"] == "sup":
        return json.load(open(R + "/results/supervised/%s.json" % it["tag"]))["models"][it["model"]]["val_J"]
    dirs = [x["dir"] for x in it["runs"]] if it["kind"] == "rl" else [it["dir"]]
    return float(np.mean([json.load(open(d + "/summary.json"))["best_val_J"] for d in dirs]))
val = {n: val_of(n) for n in test}

oracle = {}
for f in glob.glob(R + "/results/oracle/part*_test.jsonl"):
    for r in jl(f):
        if r["H"] == 4 and r["lam"] == 1.0: oracle[r["iid"]] = r

def boot(d, thr):
    G = defaultdict(list)
    for i in ids: G[bg[i]].append(d[i])
    G = list(G.values()); s = np.array([sum(g) for g in G]); n = np.array([len(g) for g in G])
    est = s.sum() / n.sum(); idx = rng.integers(0, len(G), (B, len(G))); bs = s[idx].sum(1) / n[idx].sum(1)
    x = np.array([d[i] for i in ids])
    return dict(est=round(float(est), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                p_le0=float(np.mean(bs <= 0)), thr=thr, pass_num=bool(est >= thr and np.percentile(bs, 2.5) > 0), dz=round(float(x.mean() / (x.std() + 1e-12)), 3))
def diff(a, b): return {i: test[a][i] - test[b][i] for i in ids}
def pick(cands): cands = [c for c in cands if c in test]; return max(cands, key=lambda c: val[c])
def holm(G, keys):
    ps = sorted((G[k]["p_le0"], k) for k in keys if k in G); m = len(ps); run = 0.0
    for r, (p, k) in enumerate(ps):
        run = max(run, min(1.0, (m - r) * p)); G[k]["p_holm"] = run

RLM = ["RL_dqn", "RL_ddqn", "RL_reinforce", "RL_ppo"]; NONRL = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]
G = {}
best_read = pick(NONRL + RLM); best_noread = pick(["B1", "RL_abl_noreadact"])
G["G1"] = dict(compare="%s - %s" % (best_read, best_noread), **boot(diff(best_read, best_noread), 1.0))
best_adapt = pick(["B4", "B5", "B6", "B7", "B8"] + RLM)
G["G2"] = dict(compare="%s - B2" % best_adapt, **boot(diff(best_adapt, "B2"), 0.3),
               read_cost_adaptive=extra[best_adapt]["cost"], read_cost_B2=extra["B2"]["cost"])
best_h1 = pick(["TPL_H1", "B4_H1", "B5_H1", "B6_H1", "B7_H1", "B8_H1", "RL_hsweep_H1"])
G["G3a"] = dict(compare="%s(H4) - %s(H1)" % (best_read, best_h1), **boot(diff(best_read, best_h1), 1.0))
if oracle: G["G3b_oracle_read_then_det_frac"] = float(np.mean([oracle[i]["O1_det_after_read"] for i in ids]))
if oracle: G["G4a"] = dict(compare="O1 - O2 (oracle)", **boot({i: oracle[i]["O1"] - oracle[i]["O2"] for i in ids}, 0.5))
bm = pick(["B4", "B5"]); bn = pick(["B6"] + RLM)
G["G4b"] = dict(compare="%s - %s" % (bn, bm), **boot(diff(bn, bm), 0.5))
G["G4c_first_action_differs"] = float(np.mean([np.mean([a != b for a in extra[bn]["first"][i] for b in extra[bm]["first"][i]]) for i in ids]))
best_rl = pick(RLM); best_nonrl = pick(NONRL)
G["G5"] = dict(compare="%s - %s" % (best_rl, best_nonrl), **boot(diff(best_rl, best_nonrl), 0.5))
holm(G, ["G1", "G2", "G3a", "G4b", "G5"])
for k in ("G1", "G2", "G3a", "G4b", "G5"):
    G[k]["PASS"] = bool(G[k]["pass_num"] and G[k]["p_holm"] < 0.05)
G["G3_PASS"] = bool(G["G3a"]["PASS"] and G.get("G3b_oracle_read_then_det_frac", 0) >= 0.30)
G["G4_PASS"] = bool(G.get("G4a", {}).get("pass_num") and G["G4b"]["PASS"] and G["G4c_first_action_differs"] >= 0.10)
case = "A" if not G["G1"]["PASS"] else ("B" if not (G["G3_PASS"] and G["G4_PASS"]) else ("C" if not G["G5"]["PASS"] else "D"))

# ---- 탐색적 Δ (사전 등록 뒤 추가) ----
X = {}
def xd(name, a, b):
    if a in test and b in test: X[name] = dict(compare="%s - %s" % (a, b), **boot(diff(a, b), 0.0))
xd("D_imitation (BC - supervised action-value B6)", "X_explo_bc_b4", "B6")
xd("D_DAgger (DAgger - BC)", "X_explo_dagger_b4", "X_explo_bc_b4")
xd("D_RL (BC+PPO - BC)", "X_explo_bcppo_b4", "X_explo_bc_b4")
xd("D_offline (CQL - offline DQN, narrow, 1 seed)", "X_pilot_off_cql_narrow", "X_pilot_off_dqn_narrow")
off_best = pick(["X_pilot_off_cql_narrow", "X_pilot_off_dqn_narrow", "X_pilot_off_bc_narrow"])
xd("D_interaction (online PPO - best offline on narrow)", "RL_ppo", off_best)
xd("D_sequential (best RL - strong myopic)", best_rl, bm)
xd("BC+PPO - PPO scratch (same steps)", "X_explo_bcppo_b4", "RL_ppo")
xd("REINFORCE - Read-blocked REINFORCE (info gain inside RL)", "RL_reinforce", "RL_abl_noreadact")
holm(X, list(X))
regret = {n: float(np.mean([oracle[i]["O1"] - test[n][i] for i in ids])) for n in test} if oracle else {}
out = dict(case=case, gates=G, exploratory=X, best=dict(read=best_read, noread=best_noread, adaptive=best_adapt, h1=best_h1, myopic=bm, nonmyopic=bn, rl=best_rl, nonrl=best_nonrl),
           policies={n: dict(val=val[n], test=float(np.mean(list(test[n].values()))), regret=regret.get(n), **{k: v for k, v in extra[n].items() if k != "first"}) for n in test},
           oracle_test=dict(O1=float(np.mean([oracle[i]["O1"] for i in ids])), O2=float(np.mean([oracle[i]["O2"] for i in ids])), O3=float(np.mean([oracle[i]["O3"] for i in ids]))) if oracle else None)
json.dump(out, open(R + "/results/FINAL_ANALYSIS.json", "w"), indent=1)
print("CASE", case); print(json.dumps(G, indent=1)); print(json.dumps(X, indent=1))
for n in sorted(test, key=lambda n: -out["policies"][n]["test"]): print("%-28s val %7.3f test %7.3f reads %.2f" % (n, val[n], out["policies"][n]["test"], extra[n]["reads"]))
