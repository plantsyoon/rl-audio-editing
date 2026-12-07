# -*- coding: utf-8 -*-
"""Render results_gates_<tag>.json + results_headroom_<tag>.json into markdown tables (tables_<tag>.md)."""
import json
import os
import sys

ROOT = os.path.expanduser("~/aecrl/phase2/seqenv")
tag = sys.argv[1] if len(sys.argv) > 1 else "final"
G = json.load(open(os.path.join(ROOT, "results_gates_%s.json" % tag)))
H = json.load(open(os.path.join(ROOT, "results_headroom_%s.json" % tag)))
f = lambda d: "%+.2f [%+.2f, %+.2f]" % (d["mean"], d["lo"], d["hi"]) if d and d.get("mean") is not None else "—"
L = ["# 표 (%s), clip %d개" % (tag, G["n_clips"]), ""]
F4 = G.get("F4", {})
L += ["## F4 judge 검증 (원본 재채점 vs table.npz identity)", "",
      "n=%s, Pearson r=%s, 기록 평균 %.2f, 재채점 평균 %.2f, 평균 차 %+.2f, 평균 절대차 %.2f → %s" % (
          F4.get("n"), "%.3f" % F4["pearson"] if F4.get("pearson") is not None else "—", F4.get("mean_logged", float("nan")),
          F4.get("mean_rescored", float("nan")), F4.get("mean_diff", float("nan")), F4.get("mad", float("nan")),
          "통과" if F4.get("pass") else "실패"), ""]
L += ["## 게이트", "", "| 게이트 | 지표 | 값 [95% CI] | n | p | p_Holm | 기준 | 판정 |", "|---|---|---|---:|---:|---:|---|---|"]
for g in ("G1", "G2", "G3", "G4", "G5"):
    d = G["gates"][g]
    L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (g, d.get("metric", d.get("error", "")), f(d), d.get("n", d.get("n_deep", "")),
             "%.4f" % d["p"] if "p" in d else "—", "%.4f" % d["p_holm"], d.get("pass_rule", ""), "통과" if d.get("pass") else "실패"))
g2 = G["gates"]["G2"]
L += ["", "- G2: 최선 고정 행동=%s, v1 최선 행동이 최빈 행동과 다른 clip 비율=%s, 행동별 평균 U(v23)=%s" % (
    g2.get("best_fixed"), g2.get("frac_pick_differs_from_modal"), json.dumps({k: round(v, 2) for k, v in (g2.get("mean_U23_by_option") or {}).items()}))]
if "obs_value" in G["gates"]["G3"]:
    L.append("- G3 관측 가치(S1 관측 정책 − 초기 상태만 정책): %s" % f(G["gates"]["G3"]["obs_value"]))
if "frac_S1_choice_differs" in G["gates"]["G4"]:
    L.append("- G4: lookahead와 greedy의 S1 선택이 다른 clip 비율 %.2f (n=%d). **트리 위 사후 점수 분석이므로 상한이다.**" % (
        G["gates"]["G4"]["frac_S1_choice_differs"], G["gates"]["G4"]["n_deep"]))
L += ["", "## 노드 평균 V(maj, STOP 출력)", "", "| 노드 | n | 평균 V |", "|---|---:|---:|"]
for k, v in H["mean_V_maj"].items():
    L.append("| %s | %d | %.2f |" % (k, H["n_nodes_scored"][k], v) if v == v else "| %s | 0 | — |" % k)
L += ["", "## 간선(행동)별 변화: 자식 − 부모 (maj, clip 층화 bootstrap)", "",
      "| 행동@깊이 | n | ΔV | ΔIF | ΔCR | ΔEMR | 개선 비율 | IF↑·CR 유지 | no-op | 간선 시간(분) |", "|---|---:|---|---|---|---|---:|---:|---:|---:|"]
for k, d in sorted(H["edges"].items()):
    L.append("| %s | %d | %s | %s | %s | %s | %.2f | %.2f | %.2f | %.2f |" % (k, d["n"], f(d["dV"]), f(d["dIF"]), f(d["dCR"]), f(d["dEM"]),
             d["success_rate"], d["IFup_CRkept_rate"], d["noop_rate"], d["edge_min_mean"]))
L += ["", "## RQ1 초기 실패 회복 (crossfit)", ""]
for k, d in H["RQ1"].items():
    L.append("- %s: 실패 %d clip. 회복률(v1 최선 수리 노드가 v23에서 S1보다 높음)=%s. 어떤 수리든 v23에서 더 높음=%s. 평균 이득=%s" % (
        k, d["n_failed"], d["recovery_rate_crossfit_best"], d["any_repair_better_v23"], f(d["mean_gain_crossfit"]) if d["mean_gain_crossfit"] else "—"))
R2 = H["RQ2"]
L += ["", "## RQ2 수리 행동마다 결과가 다른가 (S1에서 RV − RR, maj)", "",
      "n=%d, 평균 차 %s, 평균 |차| %.2f, 같은 STOP 출력 비율 %.2f. 같은 설정 재실행(S1r vs S1)의 평균 |차|=%s (n=%s)" % (
          R2["n"], f(R2["RV_minus_RR"]), R2["abs_diff_mean"], R2["same_output_frac"], R2.get("rerun_reference_abs_diff_S1r_vs_S1"), R2.get("n_rerun"))]
if "RQ3" in H:
    L += ["", "## RQ3 수리 성공이 현재 상태에 달렸는가 (상태 품질 v1, 이득 v23)", "", "```", json.dumps(H["RQ3"], indent=1), "```"]
L += ["", "## RQ6 고정 정책과 트리 oracle (v23, 비용 포함). oracle은 상한이다", ""]
for mu, rows in H["RQ6_fixed_policies"].items():
    L += ["| %s | n | 평균 U |" % mu, "|---|---:|---:|"]
    for k, d in rows.items():
        L.append("| %s | %d | %s |" % (k, d["n"], "%.2f" % d["mean_U_v23"] if d["mean_U_v23"] is not None else "—"))
    L.append("")
L += ["## 보상 변형 (S1 선택지, maj, 비용 포함)", "", "```", json.dumps(G["reward_variants"], indent=1), "```",
      "", "## 실행 비용(경로 누적, 분)", "", "```", json.dumps(H["cost_minutes"], indent=1), "```"]
L += ["", "## 실행 변동과 결과", "", "```", json.dumps(G.get("run_variance_S1r_minus_S1"), indent=1), json.dumps(G.get("mean_V_maj_by_S1_option"), indent=1), "```"]
open(os.path.join(ROOT, "tables_%s.md" % tag), "w").write("\n".join(L) + "\n")
print("\n".join(L))
