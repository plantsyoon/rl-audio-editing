# -*- coding: utf-8 -*-
"""그림: (1) RL 학습 곡선 (val J), (2) DAgger 반복, (3) BC→PPO vs PPO scratch, (4) 오프라인 maxQ(s0) vs 실제 J, (5) test 비교 막대 (FINAL_ANALYSIS 있으면)."""
import json, os, glob
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.expanduser("~/aecrl/phase3/active"); OD = R + "/results/figs"; os.makedirs(OD, exist_ok=True)
def jl(p): return [json.loads(l) for l in open(p)]
best = json.load(open(R + "/results/rl_best_cfg.json"))
fig, ax = plt.subplots(figsize=(7, 4))
for i, algo in enumerate(("reinforce", "ppo", "dqn", "ddqn")):
    for d in sorted(glob.glob(R + "/runs/%s_seed*" % best[algo]["cfg"])):
        L = [x for x in jl(d + "/log.jsonl") if "step" in x]
        ax.plot([x["step"] for x in L], [x["val_J"] for x in L], color="C%d" % i, alpha=0.5, label=algo if d.endswith("seed0") else None)
for d in sorted(glob.glob(R + "/runs/abl_noreadact_seed*")):
    L = jl(d + "/log.jsonl"); ax.plot([x["step"] for x in L], [x["val_J"] for x in L], color="k", ls=":", alpha=0.6, label="REINFORCE, Read blocked" if d.endswith("seed0") else None)
ax.axhline(0, color="gray", lw=0.8); ax.set_xlabel("env steps"); ax.set_ylabel("val J (dB)"); ax.legend(fontsize=8); ax.set_title("RL learning curves (val, greedy)")
fig.tight_layout(); fig.savefig(OD + "/rl_curves.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for d in sorted(glob.glob(R + "/runs/explo_dagger_b4_seed*")):
    L = [x for x in jl(d + "/log.jsonl") if "iter" in x]; ax[0].plot([x["expert_queries"] for x in L], [x["val_J"] for x in L], "o-", alpha=0.7)
ax[0].axhline(json.load(open(glob.glob(R + "/runs/explo_dagger_b4_seed0/summary.json")[0]))["expert_val_J"], color="r", ls="--", label="expert B4 (val)")
ax[0].set_xlabel("expert queries"); ax[0].set_ylabel("val J"); ax[0].set_title("DAgger iterations (iter 0 = BC)"); ax[0].legend(fontsize=8)
for d in sorted(glob.glob(R + "/runs/explo_bcppo_b4_seed*")):
    L = [x for x in jl(d + "/log.jsonl") if "step" in x]; ax[1].plot([x["step"] for x in L], [x["val_J"] for x in L], color="C1", alpha=0.6)
for d in sorted(glob.glob(R + "/runs/%s_seed*" % best["ppo"]["cfg"])):
    L = [x for x in jl(d + "/log.jsonl") if "step" in x]; ax[1].plot([x["step"] for x in L], [x["val_J"] for x in L], color="C0", alpha=0.6)
ax[1].plot([], [], color="C1", label="BC→PPO"); ax[1].plot([], [], color="C0", label="PPO scratch"); ax[1].legend(fontsize=8)
ax[1].set_xlabel("env steps"); ax[1].set_title("BC-initialised PPO vs scratch (val)")
fig.tight_layout(); fig.savefig(OD + "/il_curves.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(6, 4))
for d in sorted(glob.glob(R + "/runs/pilot_off_*")):
    L = [x for x in jl(d + "/log.jsonl") if "maxQ_s0" in x]
    if L: ax.plot([x["step"] for x in L], [x["maxQ_s0"] for x in L], label=os.path.basename(d)[10:])
ax.set_yscale("symlog"); ax.set_xlabel("updates"); ax.set_ylabel("mean max_a Q(s0,a)"); ax.set_title("Offline: predicted value at start states"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OD + "/offline_q.png", dpi=130); plt.close(fig)
p = R + "/results/FINAL_ANALYSIS.json"
if os.path.exists(p):
    F = json.load(open(p)); P = F["policies"]; names = sorted(P, key=lambda n: P[n]["test"])
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(names) + 1))
    ax.barh(names, [P[n]["test"] for n in names], color=["C3" if n.startswith("X_") else "C0" if n.startswith("RL_") else "C7" for n in names])
    if F.get("oracle_test"): ax.axvline(F["oracle_test"]["O1"], color="r", ls="--", label="oracle O1 (hindsight)")
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("test J (dB, controlled env)"); ax.legend(fontsize=8); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(OD + "/test_compare.png", dpi=130); plt.close(fig)
print("figs ->", OD)
