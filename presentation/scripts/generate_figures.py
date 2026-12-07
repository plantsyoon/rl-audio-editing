# -*- coding: utf-8 -*-
"""Generate deck figures from figure_data/*.json only (no other inputs).

Run from presentation/:  PYTHONUTF8=1 python scripts/generate_figures.py
Output: figures/<name>.png (200 dpi) and figures/<name>.svg
Intended display: full slide width ~ 11 in (figsize width 11-12 in), so 15-17 pt text stays >= 14 pt.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
PRES = os.path.dirname(HERE)
FD = os.path.join(PRES, "figure_data")
OUT = os.path.join(PRES, "figures")
os.makedirs(OUT, exist_ok=True)

FONT = r"C:\Windows\Fonts\malgun.ttf"
if os.path.exists(FONT):
    fm.fontManager.addfont(FONT)
    fm.fontManager.addfont(r"C:\Windows\Fonts\malgunbd.ttf") if os.path.exists(r"C:\Windows\Fonts\malgunbd.ttf") else None
plt.rcParams.update({
    "font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 16,
    "axes.titlesize": 19, "axes.titleweight": "bold", "axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8C8C8C",
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "svg.fonttype": "none", "figure.dpi": 100, "savefig.facecolor": "white", "axes.titlecolor": "#1F3A5F",
})
NAVY, BLUE, TEAL, GRAY, AMBER, RED = "#1F3A5F", "#2E6FBF", "#1A9E8F", "#8C8C8C", "#E0A030", "#C0504D"
LBLUE = "#9DBBE3"; LGRAY = "#CFCFCF"; LRED = "#E3A5A3"; LTEAL = "#96D3CB"; TXT = "#333333"
MADE, SKIPPED = [], []


def J(name):
    with open(os.path.join(FD, name), encoding="utf8") as f:
        return json.load(f)


def caption(fig, text, y=0.01):
    fig.text(0.01, y, text, fontsize=12, color="#555555", ha="left", va="bottom", wrap=True)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    MADE.append(name)


def kind_color(kind):
    return BLUE if kind.startswith("RL") or "offline" in kind or kind == "imitation" else GRAY


def ci_color(lo, hi):
    if lo is None or hi is None:
        return GRAY
    if lo > 0:
        return TEAL
    if hi < 0:
        return RED
    return GRAY


# ---------------------------------------------------------------- fig01 dataset
def fig01():
    d = J("fig01_dataset.json")
    ko = {"single": "single", "multi-instruction": "multi-instruction", "multi-hop": "multi-hop", "multi-part": "multi-part", "multi-round": "multi-round", "multi-audio": "multi-audio"}
    panels = [("복잡도 (complexity)", d["complexity"]), ("모달리티 (modality)", d["modality"]), ("편집 범위 (granularity)", {"local": d["granularity"]["local"], "global": d["granularity"]["global"], "local+global": d["granularity"]["global+local"]})]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1, 1.1, 0.8]})
    for ax, (title, c) in zip(axes, panels):
        items = sorted(c.items(), key=lambda kv: kv[1])
        labels = [ko.get(k, k) for k, _ in items]; vals = [v for _, v in items]
        ax.barh(labels, vals, color=NAVY, height=0.62, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.02, i, "%d (%.0f%%)" % (v, 100 * v / d["n"]), va="center", fontsize=14, color=TXT)
        ax.set_xlim(0, max(vals) * 1.42); ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
        ax.set_xlabel("clip 수")
    fig.suptitle("RL-dev 데이터 구성 (n = 1,347)", x=0.01, ha="left", fontsize=21, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    caption(fig, "RL-dev 1,347 clip(eval1686 − test500 겹침 39 = 1,647 → RL-test 300 봉인). complexity·modality: aecrl/data/table.npz meta_*; granularity: 데이터셋 메타(연산 단위, clip 라벨 = 연산 granularity 집합). 메타는 분할 층화·결과 분해에만 쓰고 상태에는 넣지 않음.")
    save(fig, "fig01_dataset_categories")


# ---------------------------------------------------------------- fig04 algorithms
def fig04():
    d = J("fig04_algorithms.json")
    for key, metric, title, fname, ref_name in (("mu05", "J_mu", "비용 반영 점수 J_μ (μ = 0.5μ*)", "fig04a_algorithms_Jmu", "E15 (LLM agent)"),
                                                ("mu05", "J", "편집 품질 J (μ = 0.5μ*로 학습한 정책)", "fig04b_algorithms_J_mu05", "E15 (LLM agent)"),
                                                ("mu0", "J", "편집 품질 J (μ = 0, 품질만 학습)", "fig04c_algorithms_J_mu0", "E15 (LLM agent)")):
        rows = [r for r in d[key] if not r["policy"].startswith("random")]
        rows = sorted(rows, key=lambda r: r[metric])
        fig, ax = plt.subplots(figsize=(12, 7.2))
        ref = [r for r in rows if r["policy"] == ref_name][0][metric]
        ax.axvline(ref, color=GRAY, ls="--", lw=1.5, zorder=1)
        ax.text(ref, -0.75, " E15 %.2f" % ref, color="#555555", fontsize=13, va="center")
        for i, r in enumerate(rows):
            col = kind_color(r["kind"])
            ci = r.get(metric + "_ci")
            if ci:
                ax.plot(ci, [i, i], color=col, lw=3, solid_capstyle="round", zorder=2)
            mk = "o" if r["kind"] != "non-RL" else "s"
            ax.plot(r[metric], i, mk, color=col, ms=11, mec="white", mew=1.5, zorder=3)
            ax.text((ci[1] if ci else r[metric]) + 0.08, i, "%.2f" % r[metric], va="center", fontsize=14, color=TXT)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["policy"] for r in rows])
        ax.set_xlabel(metric.replace("J_mu", "J_μ") + "  (×100, 높을수록 좋음)")
        lo = min(min(r.get(metric + "_ci") or [r[metric]]) for r in rows); hi = max(max(r.get(metric + "_ci") or [r[metric]]) for r in rows)
        ax.set_xlim(lo - 0.4, hi + 0.7); ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
        ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=3, ms=10, label="RL (온라인·오프라인·밴딧)"), Line2D([], [], marker="s", color=GRAY, lw=0, ms=10, label="비RL 기준선 (결정적, CI 없음)")],
                  loc="lower right", frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        caption(fig, "RL-dev 바깥 5-fold OOF, n = 1,347, B = 3, 공식 sample macro ×100. 막대 = seed 5개 t-CI(학습 난수만). 축은 차이를 보이기 위해 60 부근에서 시작(점 그림, 막대 아님). "
                     + ("LinUCB/LinTS는 세 arm을 모두 실행(비용 0.885분)하는 Track A." if key == "mu0" else "random(20 seed) J_μ 58.81은 축 밖이라 생략."))
        save(fig, fname)


# ---------------------------------------------------------------- fig05 curves
def band(ax, c, color, label, ls="-", scale=1e3):
    x = np.array(c["x"]) / scale
    ax.fill_between(x, c["min"], c["max"], color=color, alpha=0.18, lw=0)
    ax.plot(x, c["mean"], color=color, lw=2.4, ls=ls, label=label)


def fig05():
    d = J("fig05_curves.json")
    for mu, rk, pk, fname in (("0.5μ*", "REINFORCE_mu0.50", "PPO_P1", "fig05a_learning_curves_mu05"), ("0", "REINFORCE_mu0.00", "PPO_P2", "fig05b_learning_curves_mu0")):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
        for ax, key, name in ((axes[0], rk, "REINFORCE"), (axes[1], pk, "PPO-clip")):
            c = d[key]
            band(ax, c["train_J_mu"], NAVY, "학습 clip (train)", ls="--")
            band(ax, c["val_J_mu"], BLUE, "inner-val (조기 종료 기준)")
            ax.set_title(name, loc="left"); ax.set_xlabel("환경 step (×1,000)")
            n = c["val_J_mu"]["n_runs"]
            if min(n) < max(n):
                ax.text(0.98, 0.04, "뒤쪽 점은 조기 종료 안 된 run만 평균\n(마지막 점 n = %d / 25)" % n[-1], transform=ax.transAxes, ha="right", fontsize=12, color="#555555")
        axes[0].set_ylabel("J_μ (×100)" if mu != "0" else "J (×100, μ = 0)")
        axes[1].legend(loc="lower right", frameon=False)
        fig.suptitle("학습 곡선 — μ = %s, 선택된 설정 (5 fold × 5 seed = 25 run)" % mu, x=0.01, ha="left", fontsize=20, fontweight="bold", color=NAVY)
        fig.tight_layout(rect=(0, 0.07, 1, 0.94))
        caption(fig, "실선 = 25 run 평균, 음영 = run 간 최소–최대. REINFORCE train은 inner_train 부분집합(216 clip), PPO train은 inner_train 전체(≈861). step 0 = 학습 전 정책. 서버 runs/*/curves.json.gz, curve.json 원기록.")
        save(fig, fname)


# ---------------------------------------------------------------- fig06/07 learning evidence
def fig06_07():
    d = J("fig06_learning_evidence.json")["rows"]
    rows = [r for r in d if r["mu"] == 0.5]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    labels, y = [], 0
    for r in rows:
        for key, lab in (("d_before", "학습 후 − 학습 전"), ("d_shuffle", "정상 보상 − 보상 셔플")):
            m, lo, hi = r[key]
            col = ci_color(lo, hi) if lo is not None else TEAL
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=col, lw=3.2, solid_capstyle="round")
                ax.plot(m, y, "o", color=col, ms=11, mec="white", mew=1.5)
                ax.text(hi + 0.08, y, "%+.2f [%+.2f, %+.2f]" % (m, lo, hi), va="center", fontsize=14)
            else:
                ax.plot(m, y, "o", mfc="white", mec=AMBER, mew=2.5, ms=11)
                ax.text(m + 0.08, y, "%+.2f (점추정만, CI 미저장)" % m, va="center", fontsize=14, color=TXT)
            labels.append("%s: %s" % (r["algo"], lab)); y += 1
        y += 0.4
    ys = [i + 0.4 * (i // 2) for i in range(len(labels))]
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.axvline(0, color=TXT, lw=1.2)
    ax.set_xlim(-0.3, 5.6); ax.set_xlabel("ΔJ_μ (×100)"); ax.grid(axis="y", visible=False)
    ax.set_title("학습이 실제로 일어났는가 (μ = 0.5μ*)", loc="left")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    caption(fig, "OOF n = 1,347, B = 3, seed 5개. 95% clip 층화 paired bootstrap. 정의: REINFORCE 셔플 = 같은 fold별 선택 설정을 셔플 보상으로 학습; PPO 셔플 = 고정 HP(ε 0.2, c2 0.01) 정상 62.39 vs 셔플 60.66 (선택된 PPO 62.29와 다른 기준);\n"
                 "DDQN 셔플 = seed 평균 점추정 60.57 − 59.54. 학습 전 = 같은 망 초기값(greedy). REINFORCE CI는 RESULT_TABLES.md(aggregate.py 출력)에서, 점추정은 원 run에서 재계산.", y=0.0)
    save(fig, "fig06_learning_vs_init_and_shuffle")

    # fig07 levels
    fig, ax = plt.subplots(figsize=(12, 5.2))
    names = ["REINFORCE", "PPO", "Double DQN"]
    for i, r in enumerate(rows):
        pts = [("학습 전", r["before"], GRAY, "s"), ("보상 셔플", r["shuffle"], AMBER, "D"), ("학습 후", r["trained"], BLUE, "o")]
        if r.get("shuffle_ref") is not None:
            pts.append(("셔플과 같은 HP의 정상 보상", r["shuffle_ref"], NAVY, "^"))
        ax.plot([min(p[1] for p in pts), max(p[1] for p in pts)], [i, i], color=LGRAY, lw=2, zorder=1)
        for lab, v, col, mk in pts:
            ax.plot(v, i, mk, color=col, ms=13, mec="white", mew=1.5, zorder=3, label=lab if i == 1 or (i == 0 and lab != "셔플과 같은 HP의 정상 보상") else None)
            ax.text(v, i - 0.22, "%.2f" % v, ha="center", fontsize=13, color=TXT)
    ax.set_yticks(range(3)); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_ylim(2.5, -0.6)
    ax.set_xlabel("OOF J_μ (×100, μ = 0.5μ*)"); ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels(); uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.set_title("학습 전 · 보상 셔플 · 학습 후 J_μ", loc="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    caption(fig, "OOF n = 1,347, B = 3, seed 5개 평균. 셔플은 clip 특징과 보상의 연결만 끊고 arm별 평균 보상·비용은 남긴다. 축은 58 부근에서 시작(점 그림).")
    save(fig, "fig07_learning_levels")


# ---------------------------------------------------------------- fig08 pareto
def fig08():
    d = J("fig08_pareto.json")
    fig, ax = plt.subplots(figsize=(12, 7))
    sw = d["reinforce_sweep"]
    ax.plot([p["cost"] for p in sw], [p["J"] for p in sw], "-", color=BLUE, lw=2, alpha=0.6, zorder=2)
    soff = {0.1: (0, -24), 0.25: (0, -24), 0.75: (-78, 6), 1.0: (-70, -4), 1.5: (10, -6)}
    for p in sw:
        if p["mu_mult"] == 0.5:
            continue
        ax.plot(p["cost"], p["J"], "o", color=BLUE, ms=9, mfc="white", mew=2, zorder=3)
        ax.annotate("μ=%gμ*" % p["mu_mult"], (p["cost"], p["J"]), xytext=soff.get(p["mu_mult"], (6, 6)), textcoords="offset points", fontsize=12.5, color=BLUE, ha="center" if soff.get(p["mu_mult"], (1, 0))[0] == 0 else "left")
    e15 = [p for p in d["points"] if p["policy"].startswith("E15")][0]
    mu_pts = 5.0928557503216
    xs = np.linspace(0, 0.47, 10)
    ax.plot(xs, e15["J"] - mu_pts * (e15["cost"] - xs), ":", color=GRAY, lw=1.6)
    ax.text(0.497, 62.95, "점선 = E15와 같은 J_μ (μ = 0.5μ*)" + chr(10) + "점선 위쪽 = J_μ가 E15보다 높음", fontsize=12, color="#555555", ha="right", va="top")
    tpos = {"REINFORCE": (0.105, 63.52), "PPO": (0.115, 62.55), "CQL α=0.1 (selected)": (0.315, 63.52), "BC": (0.335, 63.05), "Double DQN": (0.30, 61.95),
            "offline DQN (naive)": (0.40, 62.20), "rule_cascade": (0.175, 63.40), "prestop_x+E15": (0.150, 62.40), "DP plug-in (FQI)": (0.34, 63.28),
            "E15 (LLM agent)": (0.262, 62.45), "REINFORCE (μ=0 학습)": (0.335, 62.80), "PPO (μ=0 학습)": (0.205, 63.62)}
    for p in d["points"]:
        if p["policy"] == "identity":
            continue
        col = kind_color(p["kind"]); mk = "o" if col == BLUE else "s"
        ax.plot(p["cost"], p["J"], mk, color=col, ms=12, mec="white", mew=1.5, zorder=4)
        tx, ty = tpos.get(p["policy"], (p["cost"] + 0.01, p["J"]))
        ax.annotate(p["policy"], (p["cost"], p["J"]), xytext=(tx, ty), textcoords="data", fontsize=13, color=TXT,
                    arrowprops=dict(arrowstyle="-", color=LGRAY, lw=1, shrinkA=2, shrinkB=6))
    ax.set_ylim(61.4, 63.75)
    ax.set_xlabel("평균 실행 비용 (분/clip, 도구 횟수 NNLS 모형)"); ax.set_ylabel("편집 품질 J (×100)")
    ax.set_xlim(-0.02, 0.5); ax.set_title("품질–비용 평면: RL은 같은 품질을 더 적은 실행으로", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=0, ms=10, label="RL 정책"), Line2D([], [], marker="s", color=GRAY, lw=0, ms=10, label="비RL 기준선"),
                       Line2D([], [], marker="o", color=BLUE, mfc="white", lw=2, ms=9, label="REINFORCE μ 격자")], loc="lower right", frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    caption(fig, "OOF n = 1,347, B = 3, seed 5개 평균(비RL은 결정적). 정책은 μ = 0.5μ*로 학습(표시한 것 제외). μ 격자는 μ = 0.5 선택 HP 고정. identity(비용 0, J 60.09)는 축 밖이라 생략. y축은 61.4부터(점 그림). 선택된 REINFORCE = μ 격자의 μ=0.5μ* 점.")
    save(fig, "fig08_quality_cost_pareto")


# ---------------------------------------------------------------- fig09 IF/CR/EMR
def fig09():
    d = J("fig09_if_cr_emr.json")["rows"]
    cols = {"E15 (LLM agent)": GRAY, "REINFORCE (w=0.5)": BLUE, "PPO (w=0.5)": NAVY, "REINFORCE w=0.6": BLUE, "PPO w=0.6 (로컬 학습)": NAVY}
    hatch = {"REINFORCE w=0.6": "//", "PPO w=0.6 (로컬 학습)": "//"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.4))
    for ax, (m, lab) in zip(axes, (("IF", "지시 수행 IF"), ("CR", "보존 CR"), ("EMR", "완전 일치 EMR"))):
        vals = [r[m] for r in d]
        x = np.arange(len(d))
        for i, r in enumerate(d):
            ax.bar(i, r[m], color="white" if r["policy"] in hatch else cols[r["policy"]], edgecolor=cols[r["policy"]], hatch=hatch.get(r["policy"]), lw=2, width=0.72)
            ax.text(i, r[m] + max(vals) * 0.015, "%.1f" % r[m] if m != "EMR" else "%.2f" % r[m], ha="center", fontsize=13)
        ax.set_xticks(x); ax.set_xticklabels([r["policy"].replace(" (", "\n(").replace(" w=", "\nw=") for r in d], fontsize=12)
        ax.set_ylim(0, max(vals) * 1.15); ax.set_title(lab, loc="left"); ax.grid(axis="x", visible=False)
    fig.suptitle("품질 성분별 비교 (μ = 0.5μ*): RL은 IF·EMR을 잃고 CR을 얻는다", x=0.01, ha="left", fontsize=20, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    caption(fig, "OOF n = 1,347, B = 3, seed 5개 평균. w = 학습 보상의 IF 가중(w·IF + (1−w)·CR). REINFORCE w=0.6 = 실험 A1(서버); PPO w=0.6 = Task 5(서버 재부팅 중 로컬 학습, 탐색적). 막대는 0에서 시작.")
    save(fig, "fig09_if_cr_emr")


# ---------------------------------------------------------------- fig10 prestop decomposition
def fig10():
    d = J("fig10_prestop.json")["rates"]
    cats = [("C1_correct_abstention", "올바른 기권", TEAL, None), ("C2b_false_prestop", "잘못된 사전 정지\n(더 나은 편집을 놓침)", RED, None),
            ("C2a_false_identity_after_exec", "실행 후 잘못 되돌림", RED, "//"), ("C3_reasonable_fallback", "합리적 fallback", GRAY, None),
            ("C3b_fallback_but_unexecuted_better", "fallback(미실행 arm이 더 나음)", GRAY, "//"), ("C5_correct_edit", "올바른 편집", BLUE, None),
            ("C5b_edit_ok_but_unexecuted_better", "편집(미실행 arm이 더 나음)", BLUE, "//"), ("C4a_wrong_edit_identity_better", "잘못된 편집(원본이 더 나음)", AMBER, None),
            ("C4b_wrong_edit_other_executed_better", "잘못된 편집(다른 실행 arm)", AMBER, "//")]
    fig, ax = plt.subplots(figsize=(15, 5.6))
    for yi, alg in enumerate(["reinforce", "ppo"]):
        left = 0
        for k, lab, col, h in cats:
            v = d[alg][k][0]
            if v <= 0:
                continue
            ax.barh(yi, v, left=left, color=col if not h else "white", edgecolor=col if h else "white", hatch=h, lw=2, height=0.6)
            if v >= 4:
                ax.text(left + v / 2, yi, "%.1f" % v, ha="center", va="center", fontsize=14, color="white" if not h else TXT, fontweight="bold")
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["REINFORCE", "PPO"]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("전체 clip 대비 % (5 seed 평균)"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(facecolor=c if not h else "white", edgecolor=c, hatch=h, label=l) for k, l, c, h in cats if max(d["reinforce"][k][0], d["ppo"][k][0]) > 0],
              loc="upper left", bbox_to_anchor=(0, -0.2), ncol=4, frameon=False, fontsize=13)
    r, p = d["reinforce"], d["ppo"]
    ax.set_title("결정 분해: 사전 정지의 절반가량이 틀렸다 (false-prestop | prestop = %.1f%% / %.1f%%)" % (r["false_prestop_rate|prestop"][0], p["false_prestop_rate|prestop"][0]), loc="left", fontsize=18)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, "OOF n = 1,347, μ = 0.5μ*, B = 3, phase-1 선택 정책(best.pt 재평가, 저장 선택과 50/50 일치). '더 좋다' = 공식 다수결 0.5·IF+0.5·CR 기여, 동점은 원본 쪽. 4% 미만 칸은 숫자 생략. phase2/reward/results/a4_identity.json.", y=-0.06)
    save(fig, "fig10_prestop_decomposition")


# ---------------------------------------------------------------- fig11 reward weight
def fig11():
    d = J("fig11_reward_weight.json")
    fig, ax = plt.subplots(figsize=(12, 7))
    styles = {0.0: (LGRAY, 1.6), 0.25: (LBLUE, 1.6), 0.5: (BLUE, 2.6), 1.0: (NAVY, 1.6)}
    for muv, (col, lw) in styles.items():
        g = sorted([r for r in d["grid"] if r["mu_mult"] == muv], key=lambda r: r["w"])
        ax.plot([r["IF"] for r in g], [r["CR"] for r in g], "-o", color=col, lw=lw, ms=8 if muv == 0.5 else 6, label="μ = %gμ*" % muv, zorder=3 if muv == 0.5 else 2)
        if muv == 0.5:
            wo = {0.5: ((-12, -24), "w=0.5"), 0.6: ((-12, -26), "w=0.6"), 0.7: ((-40, 16), "w=0.7"), 0.9: ((-60, 42), "w=0.8–0.9")}
            for r in g:
                if round(r["w"], 1) in wo:
                    off, t = wo[round(r["w"], 1)]
                    ax.annotate(t, (r["IF"], r["CR"]), xytext=off, textcoords="offset points", fontsize=13, color=BLUE)
    ax.plot(d["E15"]["IF"], d["E15"]["CR"], "s", color=GRAY, ms=14, mec="white", zorder=5)
    ax.annotate("E15 (LLM agent)", (d["E15"]["IF"], d["E15"]["CR"]), xytext=(-150, -6), textcoords="offset points", fontsize=14, color=TXT)
    ax.plot(d["REINFORCE_p1"]["IF"], d["REINFORCE_p1"]["CR"], "*", color=NAVY, ms=18, zorder=5)
    ax.annotate("REINFORCE phase-1", (d["REINFORCE_p1"]["IF"], d["REINFORCE_p1"]["CR"]), xytext=(8, 6), textcoords="offset points", fontsize=14, color=NAVY)
    ax.set_xlabel("지시 수행 IF (×100)"); ax.set_ylabel("보존 CR (×100)")
    ax.legend(loc="upper right", frameon=False, title="학습 비용 가중", title_fontsize=14)
    ax.set_title("보상 가중 w는 IF↔CR 직선 위를 움직일 뿐 (E15를 넘는 점 없음)", loc="left", fontsize=18)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    caption(fig, "실험 A1: REINFORCE(lr 1e-3, G=4), 학습 보상 w·IF + (1−w)·CR − μc, w ∈ {0.5,…,0.9}, OOF n = 1,347, B = 3, seed 5개 평균. 축은 데이터 범위(점·선 그림). phase2/reward/results/A1_own.json.")
    save(fig, "fig11_reward_weight_tradeoff")


# ---------------------------------------------------------------- fig12 state ablation
def fig12():
    d = J("fig12_state.json")
    names = {"TSP": "−cls (TSP)", "TSC": "−trace Φ (TSC)", "TS": "text+struct (TS)", "SCP": "−text (SCP)", "init": "초기상태만 open-loop (init)", "TP": "text+Φ (TP)",
             "full_noise32": "full + 잡음 32차원", "CP": "cls+Φ (CP)", "T": "text만 (T)", "P": "trace Φ만 (P)", "S1_bge": "bge로 대체", "S1_bge_rp": "bge RP 대체", "S1_e5": "e5로 대체",
             "S1_clapt": "CLAP-text로 대체", "S2_bge": "+bge", "S2_clapt": "+CLAP-text", "A_only": "오디오만", "TA_nophi": "text+오디오 (Φ 없음)", "TA_all": "full+오디오",
             "TA_dsp": "full+DSP", "TA_clap": "full+CLAP", "TA_clap_rp": "full+CLAP RP"}
    rows = {r["state"]: r for r in d["rows"] if r["mu"] == 0.5}
    order = [("B1 기존 상태 절제", d["groups"]["B1"]), ("B2 의미 텍스트 임베딩", d["groups"]["B2"]), ("B3 원본 입력 오디오", d["groups"]["B3"])]
    fig, ax = plt.subplots(figsize=(13, 10.5))
    y, ticks, labs = 0, [], []
    for gname, sts in order:
        ax.text(-3.05, y - 0.15, gname, fontsize=15, fontweight="bold", color=NAVY, va="bottom")
        y += 0.9
        for st in sts:
            r = rows[st]; m, lo, hi = r["d_vs_full"]; col = ci_color(lo, hi)
            ax.plot([lo, hi], [y, y], color=col, lw=3, solid_capstyle="round"); ax.plot(m, y, "o", color=col, ms=10, mec="white", mew=1.5)
            ax.text(0.75, y, "%+.2f" % m, va="center", fontsize=13, color=TXT)
            ticks.append(y); labs.append(names.get(st, st)); y += 1
        y += 0.4
    ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=14); ax.invert_yaxis()
    ax.axvline(0, color=TXT, lw=1.3); ax.set_xlim(-3.1, 1.1)
    ax.set_xlabel("ΔJ_μ vs 기존 full 상태 (149차원; full J_μ = %.2f)" % rows["full"]["J_mu"]); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], color=RED, lw=3, marker="o", label="CI가 0 아래 (손해)"), Line2D([], [], color=GRAY, lw=3, marker="o", label="CI가 0 포함")], loc="lower left", frameon=False)
    ax.set_title("상태 표현 실험: 기존 상태를 이긴 변형 없음 (μ = 0.5μ*)", loc="left", pad=34)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, "REINFORCE(fold별 선택 설정) 5 fold × 5 seed, OOF n = 1,347, B = 3. 막대 = paired bootstrap 95% CI(Holm 전). B4(편집 출력 오디오)는 출력 wav가 삭제돼 수행 불가. phase2/state/results/state_summary.json.")
    save(fig, "fig12_state_ablation")


# ---------------------------------------------------------------- fig13 data size
def fig13():
    d = J("fig13_datasize.json")["D1"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, m, lab in ((axes[0], "0.5", "μ = 0.5μ* (J_μ)"), (axes[1], "0.0", "μ = 0 (J)")):
        rows = [d[m][k] for k in ("frac 0.10", "frac 0.25", "frac 0.50", "frac 0.75", "frac 1.00")]
        n = [int(round(r["n_distinct"]["mean"])) if isinstance(r["n_distinct"], dict) else r["n_distinct"] for r in rows]
        for key, col, ls, name in (("train_J_mu", NAVY, "--", "학습 clip"), ("val_J_mu", LBLUE, ":", "inner-val"), ("oof_J_mu", BLUE, "-", "OOF (보고값)")):
            v = np.array([r[key] for r in rows])
            ax.plot(n, v[:, 0], ls, color=col, lw=2.4, marker="o", ms=8, label=name)
            if key == "oof_J_mu":
                ax.fill_between(n, v[:, 1], v[:, 2], color=BLUE, alpha=0.18, lw=0)
        ax.set_xscale("log"); ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n]); ax.minorticks_off()
        ax.set_xlabel("학습 고유 clip 수 (inner_train 부분집합, 로그 축)"); ax.set_title(lab, loc="left")
    axes[0].set_ylabel("점수 (×100)"); axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle("학습 데이터 크기: 격차는 줄지만 OOF 이득은 작다", x=0.01, ha="left", fontsize=20, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    caption(fig, "실험 D1: REINFORCE, 층화 중첩 부분집합 10/25/50/75/100%, 5 fold × 5 seed, OOF n = 1,347. 음영 = OOF seed t-CI. μ = 0.5: 100% 대비 10% −1.14 [−1.67, −0.62]; μ = 0: 25% 이상 포화.")
    save(fig, "fig13_training_size")


# ---------------------------------------------------------------- fig14 gap
def fig14():
    d = J("fig14_gap.json"); cur = J("fig05_curves.json")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    items = [("선형", d["D2"]["0.5"]["linear"]), ("32×32", d["D2"]["0.5"]["32x32"]), ("64×64 (기본)", d["D2"]["0.5"]["64x64"]), ("128×128", d["D2"]["0.5"]["128x128"])]
    for k in ("wd 1e-3", "wd 1e-2", "obs dropout 0.3", "ent 0.03"):
        items.append((k, d["D3"][k]))
    for i, (lab, r) in enumerate(items):
        m, lo, hi = r["gap_train_oof"]; col = BLUE if i < 4 else NAVY
        ax.bar(i, m, color=col, width=0.66, edgecolor="white")
        ax.plot([i, i], [lo, hi], color=TXT, lw=1.8)
        ax.text(i, hi + 0.06, "%.2f" % m, ha="center", fontsize=13)
        ax.text(i, -0.42, "OOF\n%.2f" % r["oof_J_mu"][0], ha="center", fontsize=12, color="#555555")
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _ in items], rotation=30, ha="right", fontsize=13)
    ax.axhline(0, color=TXT, lw=1); ax.set_ylim(-0.6, 2.3); ax.set_ylabel("train − OOF 격차 (J_μ)"); ax.grid(axis="x", visible=False)
    ax.set_title("REINFORCE: 용량(D2)·정규화(D3)와 격차", loc="left", fontsize=17)
    ax = axes[1]
    c = cur["PPO_P2_200k"]
    band(ax, c["train_J_mu"], NAVY, "학습 clip (inner_train)", ls="--"); band(ax, c["val_J_mu"], BLUE, "inner-val")
    ax.axvline(51.2, color=AMBER, lw=1.8, ls="-."); ax.text(53, ax.get_ylim()[0] + 0.3, "기본 예산\n51,200 step", color="#7a5a10", fontsize=12)
    ax.set_xlabel("환경 step (×1,000)"); ax.set_ylabel("J (×100, μ = 0)"); ax.legend(loc="upper left", frameon=False)
    ax.set_title("PPO 200k step 진단 (μ = 0)", loc="left", fontsize=17)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    caption(fig, "왼쪽: OOF n = 1,347, μ = 0.5μ*, 5 fold × 5 seed, 막대 = 격차 평균, 선 = seed t-CI, 아래 숫자 = OOF J_μ (64×64 기본 62.69). 오른쪽: PPO ε 0.2, c2 0.01, 2 seed × 5 fold = 10 run,\n"
                 "평균 ± 최소–최대. 마지막 update train 67.64 vs val 62.24, best checkpoint OOF 63.05. 출처: generalization/results/summary.json, 서버 PPO runs/diag/P2/*/curve.json.", y=0.0)
    save(fig, "fig14_train_val_gap")


# ---------------------------------------------------------------- fig15 budget
def fig15():
    d = J("fig15_budget.json")["rows"]
    fig, ax = plt.subplots(figsize=(12, 6.6))
    spec = {"REINFORCE": (BLUE, "o", "-"), "PPO": (NAVY, "o", "-"), "dp_plugin": (GRAY, "s", "--"), "myopic_ridge": (GRAY, "D", ":"), "oneshot_ridge": (LGRAY, "^", "-")}
    names = {"dp_plugin": "DP plug-in (FQI)", "myopic_ridge": "myopic ridge", "oneshot_ridge": "one-shot ridge (B 무관)"}
    for pol, (col, mk, ls) in spec.items():
        rr = sorted([r for r in d if r["policy"] == pol], key=lambda r: r["B"])
        if not rr:
            continue
        ax.plot([r["B"] for r in rr], [r["J_mu"] for r in rr], ls=ls if pol != "PPO" else "none", marker=mk, color=col, lw=2.4, ms=10, label=names.get(pol, pol) + (" (B=2 미실행)" if pol == "PPO" else ""))
        last = rr[-1]
        if last.get("call2") is not None:
            ax.annotate("2번째 CALL %.1f%%" % (100 * last["call2"]), (last["B"], last["J_mu"]), xytext=(10, -4), textcoords="offset points", fontsize=12, color=col if col != LGRAY else GRAY)
    ax.set_xticks([1, 2, 3]); ax.set_xlim(0.8, 3.75); ax.set_xlabel("실행 예산 B (최대 arm 실행 수)"); ax.set_ylabel("OOF J_μ (×100, μ = 0.5μ*)")
    ax.legend(loc="lower left", frameon=False); ax.set_title("예산 B를 늘려도 RL은 두 번째 실행을 거의 하지 않는다", loc="left", fontsize=18)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    caption(fig, "실험 C2, OOF n = 1,347. REINFORCE B=1·2·3 각 5 seed(B=2는 새로 학습), PPO B=1·3. Δ_adapt(전체 − open-loop 절단) REINFORCE B3 +0.01 [−0.15, +0.18]. DP B3−B1 −1.04 [−1.42, −0.67]. y축은 61.3부터(선 그림). PPO는 B=1·3만 학습(점만 표시).")
    save(fig, "fig15_budget_B")


# ---------------------------------------------------------------- fig16 tree
def fig16():
    d = J("fig16_tree.json")
    nodes = {n["node"]: n for n in d["nodes"]}
    pos = {"S0": (0, 0), "S1": (1.3, 0), "S1.RR": (2.6, 1.25), "S1.RV": (2.6, -1.25), "S1.RR.RR": (3.9, 1.9), "S1.RR.RV": (3.9, 0.6), "S1.RV.RR": (3.9, -0.6), "S1.RV.RV": (3.9, -1.9)}
    act = {"INITIAL_EDIT": "INITIAL_EDIT", "REROUTE": "REROUTE", "REPAIR_VERIFY": "REPAIR_VERIFY"}
    fig, ax = plt.subplots(figsize=(16, 8.4))
    ax.set_xlim(-0.45, 4.35); ax.set_ylim(-2.55, 2.55); ax.axis("off")
    for k, n in nodes.items():
        if n["parent"] and k in pos:
            (x0, y0), (x1, y1) = pos[n["parent"]], pos[k]
            ax.annotate("", (x1 - 0.36, y1), (x0 + 0.36, y0), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.8))
            lab = act.get(n["action"], n["action"]) + ("\n(no-op)" if n["changed"] is False else "") + "\n+%.0f s" % n["edge_s"]
            xm, ym = (x0 + 0.36 + x1 - 0.36) / 2, (y0 + y1) / 2
            ax.text(xm, ym + (0.08 if y1 >= y0 else -0.08), lab, ha="center", va="bottom" if y1 >= y0 else "top", fontsize=11.5, color="#555555",
                    bbox=dict(fc="white", ec="none", pad=0.5))
    vals = [n["V_maj"] for n in nodes.values()]
    for k, (x, y) in pos.items():
        n = nodes[k]
        base = nodes["S1"]["V_maj"]
        col = TEAL if n["V_maj"] > base + 1e-9 and k not in ("S0", "S1") else (RED if n["V_maj"] < base - 1e-9 and k not in ("S0", "S1") else NAVY)
        box = FancyBboxPatch((x - 0.35, y - 0.42), 0.70, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=col, lw=2.4)
        ax.add_patch(box)
        ax.text(x, y + 0.24, k, ha="center", fontsize=13.5, fontweight="bold", color=col)
        ax.text(x, y - 0.02, "V %.1f" % n["V_maj"], ha="center", fontsize=15, fontweight="bold", color=TXT)
        ax.text(x, y - 0.27, "IF %.0f · CR %.0f" % (n["IF"], n["CR"]), ha="center", fontsize=12, color=TXT)
        ax.text(x, y - 0.58, "오디오 %s" % n["stop_hash"], ha="center", fontsize=10.5, color="#777777")
    ins = d["instruction"]
    ax.text(-0.45, 2.5, "실제 파일럿 clip %s… (%s): \"%s\"" % (d["clip_id"][:10], d["category"], ins), fontsize=14, color=NAVY, va="top")
    ax.set_title("SeqEditEnv 실제 분기 트리 한 개 (모든 노드 = STOP 출력의 judge 점수)", loc="left", fontsize=19)
    st = d["selection_stats"]
    fig.text(0.01, 0.005, "V = 100·(0.5·IF + 0.5·CR), 다수결 judge, 비용 미포함. 테두리: 초록 = S1보다 높음, 빨강 = 낮음. 같은 오디오(같은 해시)가 다른 채점 묶음(p105 / L2x)에서 다른 점수를 받은 경우가 있다(예: %s: 58.3 vs 75.0) → judge 잡음.\n"
             "clip 선택 규칙(사전 고정, 결정적): depth-2 clip 60개 중 'S1−S0'와 '최선 후손−S1'이 둘 다 중앙값에 가장 가까운 clip(백분위 %.2f, %.2f). 출처: phase2/seqenv/pilot/nodes_all.jsonl."
             % (nodes["S1.RR"]["stop_hash"], st["percentiles"][0], st["percentiles"][1]), fontsize=12, color="#555555")
    save(fig, "fig16_branching_tree_example")


# ---------------------------------------------------------------- fig17 gates
def fig17():
    d = J("fig17_gates.json")
    lab = {"G1": "G1 수리 headroom\n(crossfit oracle − S1, 비용 제외)", "G2": "G2 clip별 최선 행동\n− 최선 고정 행동(STOP)", "G3": "G3 관측 특징 CV 정책\n− 최선 고정 행동",
           "G4": "G4 lookahead − greedy\n(상한 분석, 60 clip)", "G5": "G5 배포 가능 정책\n− initial-edit-only"}
    rows = [(lab[g["gate"]], g["mean"], g["lo"], g["hi"], g["threshold"], g["p_holm"], False) for g in d["gates"]]
    ex = d["exploratory_rescore"]
    rows.append(("G1′ 탐색적 (깊이 1, 독립\njudge 재채점 crossfit)", ex["G1prime"]["mean"], ex["G1prime"]["lo"], ex["G1prime"]["hi"], 2.0, None, True))
    rows.append(("G2′ 탐색적 (독립 judge\n재채점 crossfit)", ex["G2prime"]["mean"], ex["G2prime"]["lo"], ex["G2prime"]["hi"], 1.0, None, True))
    fig, ax = plt.subplots(figsize=(14, 8.6))
    for i, (l, m, lo, hi, th, ph, exp) in enumerate(rows):
        y = i + (0.6 if exp else 0)
        col = AMBER if exp else NAVY
        ax.plot([lo, hi], [y, y], color=col, lw=3.2, solid_capstyle="round")
        ax.plot(m, y, "o", color=col, ms=12, mfc="white" if exp else col, mew=2.5)
        ax.plot([th, th], [y - 0.32, y + 0.32], color=RED, lw=3)
        txt = "%+.2f [%+.2f, %+.2f]" % (m, lo, hi) + ("   Holm p = %.2f → 실패" % ph if ph is not None else "   (사후 분석, 판정 아님)")
        ax.text(6.4, y, txt, va="center", fontsize=13.5, color=RED if ph is not None else "#7a5a10")
    ys = [i + (0.6 if r[6] else 0) for i, r in enumerate(rows)]
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=13.5); ax.invert_yaxis()
    ax.axvline(0, color=TXT, lw=1.3); ax.set_xlim(-6, 15.5); ax.set_xticks(range(-6, 7, 2))
    ax.axhline(4.8, color=LGRAY, lw=1)
    ax.set_xlabel("효과 (J점, 95% CI)"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], color=NAVY, marker="o", lw=3, ms=10, label="사전 등록 판정값 (gates.py)"), Line2D([], [], color=AMBER, marker="o", mfc="white", lw=3, ms=10, label="사후 탐색 (판정 불변)"),
                       Line2D([], [], color=RED, lw=3, label="사전 등록 통과 기준(평균 ≥)")], loc="lower left", frameon=False, fontsize=13)
    ax.set_title("사전 등록 게이트 G1–G5: 모두 미달 → 순차 RL 확증 학습 중단", loc="left", fontsize=19)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    caption(fig, "SeqEditEnv 파일럿, RL-dev 무작위 120 clip(G4는 깊이 2 60 clip), μ = 0.5μ*(5.09점/분), 표1로 선택·표2·3으로 평가, clip 층화 bootstrap 10,000회, Holm(G1–G5). 통과 = 평균·CI 하한·Holm 모두 충족.\n"
                 "분석 담당의 별도 계산(깊이 1 트리 G1 +0.87, G4 0; 전 깊이 G1 +1.51~+1.73)은 운영 정의 차이이며 판정은 동일(전부 실패). 출처: results_gates_final.json, results_rescore_exploratory.json.", y=0.0)
    save(fig, "fig17_gates_forest")


# ---------------------------------------------------------------- fig18 ABC
def fig18():
    d = J("fig18_abc.json"); cp = J("fig18_cprime.json")
    keys = [("A0 pre-edit skip decision: PA0 - P0", "A 편집 전 건너뛰기 (PA0 − P0)"), ("A initial-decision gain: PA - P0", "A′ 편집 뒤 UNDO 결정 (PA − P0)"),
            ("B observation gain: P3[S4] - P3[S1]", "B 관측 이득 (P3[S4] − P3[S1])"), ("B' observation gain vs one-shot: P3[S4] - P2", "B′ 관측 vs one-shot (P3[S4] − P2)"),
            ("C sequential-planning gain: P5 - P4 [S4]", "C 순차 계획 (P5 FQI − P4 greedy)")]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.6), sharey=True)
    for ax, dk, title, ckeys in ((axes[0], "d1", "후속 결정 1회 (120 clip)", ["REINFORCE (S1 start) - P4", "PPO (S1 start) - P4"]),
                                 (axes[1], "d2", "후속 결정 2회 (60 clip)", ["REINFORCE (S1 start) - P4", "PPO (S1 start) - P4"])):
        rows = [(lab, d[dk][k]["U"]["mean"], d[dk][k]["U"]["lo"], d[dk][k]["U"]["hi"], False) for k, lab in keys]
        for ck in ckeys:
            m, lo, hi = cp[dk][ck]; rows.append(("C′ %s (편집 강제) − P4" % ck.split(" ")[0], m, lo, hi, True))
        for i, (lab, m, lo, hi, isrl) in enumerate(rows):
            col = ci_color(lo, hi) if not isrl else (BLUE if lo <= 0 <= hi else ci_color(lo, hi))
            ax.plot([lo, hi], [i, i], color=col, lw=3.2, solid_capstyle="round"); ax.plot(m, i, "o", color=col, ms=11, mec="white", mew=1.5)
            ax.text(14.3, i, "%+.2f [%+.2f, %+.2f]" % (m, lo, hi), va="center", fontsize=13, ha="right")
        ax.axvline(0, color=TXT, lw=1.3); ax.set_xlim(-6, 14.5); ax.set_xticks(range(-6, 11, 2)); ax.set_title(title, loc="left", fontsize=17); ax.set_xlabel("ΔU (J점, 비용 포함 μ = 0.5μ*)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[0] for r in rows], fontsize=13.5); axes[0].invert_yaxis()
    fig.suptitle("순차 RL 기여 분해: 순차 계획(C)의 몫은 0이거나 음수", x=0.01, ha="left", fontsize=20, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    caption(fig, "SeqEditEnv 캐시 트리 위 분석 담당 진단(게이트 실패 환경의 탐색적 결과). U = V(v23) − 5.09·라우터 분, clip 그룹 5-fold OOF(v1 선택·v23 평가), 범주 층화 paired bootstrap. 파랑 = RL(fold seed 0, seed 3개).\n"
                 "B′(2회)의 +5.18은 P2가 비싼 고정열을 자주 고른 탓(ΔV +2.64 [−1.19, +6.24]). 출처: analysis/results/tree_d1·d2.json gains, rl_d1·d2.json(SUMMARY_SECTIONS 부록).", y=0.0)
    save(fig, "fig18_sequential_gain_ABC")


# ---------------------------------------------------------------- fig19 noise
def fig19():
    d = J("fig19_noise.json")["items"]
    colk = {"action": BLUE, "run": AMBER, "judge": GRAY}
    fig, ax = plt.subplots(figsize=(13, 7))
    for i, it in enumerate(d):
        col = colk[it["kind"]]; exp = it.get("exploratory", False)
        ax.barh(i, it["value"], color="white" if exp else col, edgecolor=col, hatch="//" if exp else None, lw=2, height=0.62)
        ax.text(it["value"] + 0.2, i, "%.1f  (n = %d)" % (it["value"], it["n"]), va="center", fontsize=14)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([it["label"] for it in d], fontsize=13.5); ax.invert_yaxis()
    ax.set_xlim(0, 16.5); ax.set_xlabel("clip 단위 평균 |차이| (V 점수, ×100)"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=BLUE, label="행동 사이 차이"), Patch(color=AMBER, label="같은 설정 재실행(run) 차이"), Patch(color=GRAY, label="같은 오디오 judge 재채점 차이"),
                       Patch(facecolor="white", edgecolor=TXT, hatch="//", label="사후 탐색 재채점(2 pass, soft V)")], loc="lower right", frameon=False, fontsize=13)
    ax.set_title("잡음 바닥: 행동 차이 ≈ 재실행 차이 ≈ judge 재채점 차이", loc="left", fontsize=19)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    caption(fig, "SeqEditEnv 파일럿. 다수결 값은 사전 등록 분석(results_headroom_final.json RQ2, results_judge_retest.json; 재실행은 smoke 15 clip, soft V로는 7.3). 빗금 = 사후 독립 judge 2 pass(373 출력,\n"
                 "results_rescore_exploratory.json): 3 pass 평균에도 |RV−RR|은 10.6 → 9.2로만 줄어 결과 차이 대부분은 judge가 아니라 편집 결과(run) 변동. 막대는 0에서 시작.", y=0.0)
    save(fig, "fig19_noise_floor")


if __name__ == "__main__":
    for f in (fig01, fig04, fig05, fig06_07, fig08, fig09, fig10, fig11, fig12, fig13, fig14, fig15, fig16, fig17, fig18, fig19):
        try:
            f()
        except Exception as e:
            import traceback; traceback.print_exc(); SKIPPED.append((f.__name__, repr(e)))
    print("made:", MADE); print("failed:", SKIPPED)
