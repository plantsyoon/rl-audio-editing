# -*- coding: utf-8 -*-
"""Figures for SEQUENTIAL_EXPERIMENTS.md (static PNG; numbers also in the report tables)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results"); F = os.path.join(HERE, "figs"); os.makedirs(F, exist_ok=True)
BLUE, ORANGE, AQUA, INK, GRID = "#257de0", "#f47230", "#00b894", "#333333", "#e5e5e5"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

# --- fig 1: Delta_seq forest (REINFORCE and PPO vs non-RL comparators) ---
d = json.load(open(os.path.join(R, "c1_main.json")))
for rl, col in (("REINFORCE", BLUE), ("PPO", ORANGE)):
    c = d["cmp"][rl]
    names = [n for n in sorted(c, key=lambda n: d["methods"][n]["J_mu"]) if not n.startswith("LinUCB")]
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(names) + 1.0))
    for y, n in enumerate(names):
        ax.plot([c[n]["lo"], c[n]["hi"]], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(c[n]["mean"], y, "o", color=col, ms=6, mec="white", mew=1.5)
        ax.text(c[n]["hi"] + 0.05, y, "%+.2f" % c[n]["mean"], va="center", fontsize=8, color=INK)
    ax.axvline(0, color="#777777", lw=1)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("ΔJ_μ = %s − comparator (95%% paired bootstrap CI)" % rl)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("%s − non-RL (OOF n=1,347, μ=0.5μ*, B=3; LinUCB Δ>+4 omitted)" % rl, fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(F, "c1_delta_%s.png" % rl.lower()), dpi=150); plt.close(fig)

# --- fig 2: variance decomposition of per-clip differences between arms ---
c3 = json.load(open(os.path.join(R, "c3_diversity.json")))
nz = c3["noise"]; jv = nz["judge_var_soft3"]
pairs = ["E15|E12", "E15|E13", "E12|E13"]; rr = ["E5b|E5bR", "E5b|E5bR2", "E5bR|E5bR2"]
labels, judge, run, func = [], [], [], []
for p in pairs:
    a, b = p.split("|"); j = jv[a] + jv[b]; v = nz["functional"][p]["var_diff"]
    labels.append(p); judge.append(j); func.append(max(nz["functional"][p]["functional_var"], 0)); run.append(v - j - func[-1])
for p in rr:
    a, b = p.split("|"); j = jv[a] + jv[b]; v = nz["rerun"][p]["var_diff"]
    labels.append(p + "\n(same config)"); judge.append(j); func.append(0); run.append(v - j)
fig, ax = plt.subplots(figsize=(6.6, 3.2))
x = range(len(labels))
ax.bar(x, judge, color=AQUA, width=0.6, label="judge noise (vote split)", edgecolor="white", linewidth=2)
ax.bar(x, run, bottom=judge, color=BLUE, width=0.6, label="run-to-run noise", edgecolor="white", linewidth=2)
ax.bar(x, func, bottom=[a + b for a, b in zip(judge, run)], color=ORANGE, width=0.6, label="functional difference", edgecolor="white", linewidth=2)
for i in x:
    tot = judge[i] + run[i] + func[i]
    ax.text(i, tot + 4, "%.0f" % tot + ("\nfunc %.0f%%" % (100 * func[i] / tot) if func[i] > 0 else ""), ha="center", fontsize=7.5, color=INK)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Var(per-clip soft J diff), J pts²")
ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 1.18), ncol=3)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_ylim(0, max(a + b + c for a, b, c in zip(judge, run, func)) * 1.2)
fig.tight_layout(); fig.savefig(os.path.join(F, "c3_variance_decomposition.png"), dpi=150); plt.close(fig)
print("ok")
