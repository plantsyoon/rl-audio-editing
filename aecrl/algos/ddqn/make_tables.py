# -*- coding: utf-8 -*-
"""results.json -> markdown tables (tables.md) used in RESULT.md (avoids hand transcription)."""
import json
import os

ALG = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(ALG, "results.json")))
L = []


def ci(d, f="%.2f"):
    return (f + " [" + f + ", " + f + "]") % (d["mean"], d["lo"], d["hi"])


def sci(d):
    return "%+.2f [%+.2f, %+.2f] (p=%.4f)" % (d["mean"], d["lo"], d["hi"], d.get("p_two", float("nan"))) if "p_two" in d else \
        "%+.2f [%+.2f, %+.2f]" % (d["mean"], d["lo"], d["hi"])


for tag in ("main_B3_mu0.50", "main_B3_mu0.00", "main_B3_mu1.00"):
    if tag not in R:
        continue
    r = R[tag]
    L += ["### HP 비교: %s (B=3, μ/μ*=%s)" % (tag, tag[-4:]), "",
          "| 설정 | inner-val 선택 점수 J_μ (25 run 평균±sd) | OOF J_μ (5 seed 평균 [t 95% CI]) | OOF J | 비용(분) | identity 제출률 | 최선 step 평균 | 소요(초/job) |",
          "|---|---:|---|---:|---:|---:|---:|---:|"]
    for h in r["hp_table"]:
        L.append("| %s | %.2f ± %.2f | %s | %.2f | %.3f | %.1f%% | %.0f | %.0f |" % (
            h["cfg"], h["inner_val"], h["inner_val_sd"], ci(h["oof_Jmu"]), h["oof_J"], h["cost"], 100 * h["ident"], h["best_step"], h["sec"]))
    L += ["", "fold별 선택(inner-val): " + ", ".join("f%s=lr%g/sync%d" % (f, v[0], v[1]) for f, v in sorted(r["selection"].items())), ""]

L += ["### 선택된 정책 요약 (fold별 inner-val 선택 HP, 5 seed)", "",
      "| 실험 | n seed | OOF J | OOF J_μ (seed t-CI) | IF | CR | EMR | 비용(분) | arm 실행 | 도구 호출 | identity 제출 | 사전 정지 | inner-val 선택 점수 | 학습 전 J_μ | 복원 검증 |",
      "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for tag, r in R.items():
    if not isinstance(r, dict) or "mean_metrics" not in r:
        continue
    m = r["mean_metrics"]
    L.append("| %s | %d | %.2f | %s | %.2f | %.2f | %.2f | %.3f | %.2f | %.2f | %.1f%% | %.1f%% | %.2f | %.2f | %s |" % (
        tag, r["n_seeds"], m["J"], ci(r["seed_ci_Jmu"]), m["IF"], m["CR"], m["EMR"], m["cost"], m["n_arms"], m["tool_calls"],
        100 * m["identity_rate"], 100 * m["prestop"], r["inner_val_sel_Jmu"], r["init_seed_ci_Jmu"]["mean"], "OK" if r["restore_ok"] else "FAIL"))

L += ["", "### 비교 (clip 단위 complexity 층화 paired bootstrap 95%, 10,000회; seed 평균 정책의 clip별 J_μ 차) / 이중 bootstrap(seed×clip, 2,000회)", "",
      "| 실험 | 기준 J_μ: E15 / DP / random / identity | Δ vs E15 | Δ vs DP plug-in | Δ vs random(기댓값) | Δ vs identity | Δ vs 학습 전 | 이중 bootstrap Δ vs E15 | 이중 bootstrap Δ vs DP |",
      "|---|---|---|---|---|---|---|---|---|"]
for tag, r in R.items():
    if not isinstance(r, dict) or "boot" not in r:
        continue
    b, db, rf = r["boot"], r["dboot"], r["refs"]
    dp = rf.get("DP plug-in")
    L.append("| %s | %.2f / %s / %.2f / %.2f | %s | %s | %s | %s | %s | %s | %s |" % (
        tag, rf["E15"], "%.2f" % dp if dp is not None else "—", rf["random(기댓값)"], rf["identity"], sci(b["vs_E15"]),
        sci(b["vs_DP plug-in"]) if "vs_DP plug-in" in b else "—", sci(b["vs_random(기댓값)"]), sci(b["vs_identity"]), sci(b["vs_init"]),
        sci(db["vs_E15"]), sci(db["vs_DP plug-in"]) if "vs_DP plug-in" in db else "—"))

L += ["", "### 과대추정 진단 (inner-val s0, soft 보상 척도)", "",
      "| 실험 | R_max | 학습 전 mean max_a Q(s0,a) | 최종 mean max_a Q(s0,a) | 최종 실제 greedy 리턴(inner-val) | 편향 (Q−리턴) | max Q > R_max 비율 | 최선 step 평균 | best=step0 비율 | best vs final ΔJ_μ |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for tag, r in R.items():
    if not isinstance(r, dict) or "q0" not in r:
        continue
    L.append("| %s | %.3f | %.3f | %.3f | %.3f | %+.3f | %.1f%% | %.0f | %.0f%% | %s |" % (
        tag, r["r_max"], r["q0"]["init"], r["q0"]["final"], r["val_ret_final"], r["q0"]["final"] - r["val_ret_final"],
        100 * r["q0_frac_gt_rmax_final"], r["best_step_mean"], 100 * r["best_step_0_frac"], sci(r["boot"]["best_vs_final"])))
if "holm_P1like_P2like" in R:
    h = R["holm_P1like_P2like"]
    L += ["", "Holm 보정(DDQN판 P1형·P2형, 탐색적): raw p = %s → adj = %s" % (["%.4f" % x for x in h["raw"]], ["%.4f" % x for x in h["adj"]])]
L += ["", "### 제출 분포 (선택 정책, 5 seed 합산)", ""]
for tag, r in R.items():
    if isinstance(r, dict) and "submit_dist" in r:
        L.append("- %s: " % tag + ", ".join("%s %.1f%%" % (k, 100 * v) for k, v in r["submit_dist"].items()))
open(os.path.join(ALG, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
