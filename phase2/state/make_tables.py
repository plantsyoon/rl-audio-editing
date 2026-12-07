# -*- coding: utf-8 -*-
"""results/state_summary.json -> results/TABLES.md + figs/jmu_by_state.png. Holm within each family."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("AECRL_ROOT", os.path.expanduser("~/aecrl")))
import numpy as np  # noqa: E402
from rl.stats import holm  # noqa: E402

S = json.load(open(os.path.join(HERE, "results", "state_summary.json")))
FAM = {
    "B1 기존 상태 ablation": ["full", "T", "TS", "TSC", "TP", "TSP", "SCP", "CP", "P", "init", "full_noise32"],
    "B2 의미 텍스트 임베딩": ["full", "S1_bge", "S1_bge_rp", "S1_e5", "S1_clapt", "S2_bge", "S2_clapt", "full_noise32"],
    "B3 원본 입력 오디오": ["full", "TSC", "A_clap", "A_dsp", "A_zs", "A_only", "TA_nophi", "TA_dsp", "TA_zs", "TA_clap", "TA_all",
                       "TA_clap_rp", "full_noise32"],
}
COST = json.load(open(os.path.join(HERE, "results", "extract_cost.json"))) if os.path.exists(os.path.join(HERE, "results", "extract_cost.json")) else {}


def f(c):
    return "%.2f [%.2f, %.2f]" % (c["mean"], c["lo"], c["hi"])


lines = []
for mu in ("0.50", "0.00"):
    for fam, states in FAM.items():
        tags = [s for s in states if "%s_mu%s" % (s, mu) in S]
        if len(tags) < 2:
            continue
        comp = [t for t in tags if t != "full" and "vs_ref" in S["%s_mu%s" % (t, mu)]]
        p = holm([S["%s_mu%s" % (t, mu)]["vs_ref"]["p_two"] for t in comp]) if comp else []
        padj = dict(zip(comp, p))
        lines += ["", "### %s, μ=%s·μ* (OOF n=1,347, 5 fold × 5 seed)" % (fam, mu.rstrip("0").rstrip(".") if mu != "0.00" else "0"), "",
                  "| state | obs dim | J_μ [seed t-CI] | seed sd | J | IF | CR | EMR | ΔJ_μ vs full [paired bootstrap 95%] | Holm p | gen gap | 비용/clip | 사전정지 | regret | stop acc t=0 / t≥1 | 제출선택 acc (호출 후) | shuffle gap |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|"]
        for t in tags:
            o = S["%s_mu%s" % (t, mu)]
            v = o.get("vs_ref"); b = o.get("behav") or {}
            sh = S.get("%s_mu%s_shuf" % (t, mu), {}).get("shuffle_gap")
            lines.append("| %s | %s | %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %s | %s | %.3f | %.1f%% | %s | %s | %s | %s |" % (
                t, o.get("obs_dim", ""), f(o["J_mu"]), o["J_mu"]["sd"], o["J"]["mean"], o["IF"]["mean"], o["CR"]["mean"], o["EMR"]["mean"],
                "—" if t == "full" else "%+.2f [%+.2f, %+.2f]" % (v["mean"], v["lo"], v["hi"]),
                "—" if t == "full" else "%.3f" % padj.get(t, np.nan),
                "%.2f" % o["gen_gap"] if o["gen_gap"] is not None else "",
                o["cost"]["mean"], 100 * o["prestop"]["mean"],
                "%.2f" % b["regret"] if b else "", "%.3f / %.3f" % (b["stop0"], b["stop1"]) if b else "",
                "%.3f (%.3f)" % (b["choice"], b["choice_after_call"] or np.nan) if b else "",
                "%+.2f [%+.2f, %+.2f]" % (sh["mean"], sh["lo"], sh["hi"]) if sh else ""))
open(os.path.join(HERE, "results", "TABLES.md"), "w").write(
    "# State 실험 표 (자동 생성: make_tables.py)\n\n- J_μ = J − 100·μ·평균 비용. gen gap = inner_train 부분집합 J_μ(최고 체크포인트 시점) − OOF J_μ, fold×seed 평균.\n"
    "- regret/stop acc/제출선택 acc는 학습 보상 R(soft, fold 상수) 기준 clairvoyant 최적과 비교(×100 J 단위). shuffle gap = 원 보상 − 보상 셔플 대조(J_μ).\n"
    + "\n".join(lines) + "\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, mu in zip(axes, ("0.50", "0.00")):
        tags = [k.rsplit("_mu", 1)[0] for k in S if k.endswith("_mu" + mu)]
        vals = [S[t + "_mu" + mu]["J_mu"] for t in tags]
        o = np.argsort([v["mean"] for v in vals])
        for r, k in enumerate(o):
            v = vals[k]
            ax.errorbar(v["mean"], r, xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]], fmt="o",
                        color="#c0392b" if tags[k] == "full" else "#2c3e50", capsize=3)
        ax.set_yticks(range(len(o))); ax.set_yticklabels([tags[k] for k in o])
        ax.set_title("OOF J_mu, mu=%s mu*" % mu); ax.grid(axis="x", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "figs", "jmu_by_state.png"), dpi=120)
except Exception as e:  # noqa: BLE001
    print("fig skipped", e)
print("ok")
