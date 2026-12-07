# -*- coding: utf-8 -*-
"""summary.json + cache/selected.json -> tables.md (markdown tables pasted into RESULT.md)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "summary.json")))
SEL = json.load(open(os.path.join(HERE, "cache", "selected.json")))
L = []
fmt = lambda c: "%+.2f [%+.2f, %+.2f]" % (c["mean"], c["lo"], c["hi"])
L += ["### 기준선(같은 OOF 1,347 clip, Track A, B=3, μ=0)", "", "| 정책 | J |", "|---|---:|"]
for k, v in S["refs"].items():
    L.append("| %s | %.2f |" % (k, v["J"]))
L += ["", "Track A는 세 arm을 모두 실행하므로 평균 비용 %.3f분/clip이 모든 정책에 같다. μ=0.5μ*이면 J_μ = J − %.2f." % (
    S["cost_all_arms"], 100 * 0.5 * S["mu_star"] * S["cost_all_arms"]), ""]
for grid in ("spec", "ext"):
    L += ["### 주 결과: nested 선택 후 OOF (%s)" % ("명세 격자 λ{0.1,1,10}" if grid == "spec" else "확장 격자 λ{0.1,…,1000}, 탐색적"), "",
          "| 알고리즘 | inner-val 선택 점수 | OOF J (5 seed 평균) | seed 95% t-CI | IF / CR / EMR | ΔJ vs E15: clip bootstrap | ΔJ vs E15: seed×clip 이중 bootstrap | ΔJ vs best-single | ΔJ vs DP plug-in | ΔJ vs plugin_ridge | ΔJ vs random | ΔJ vs 학습 전(θ=0→identity) |",
          "|---|---:|---:|---|---|---|---|---|---|---|---|---|"]
    for key, r in S["fam"].items():
        if not key.endswith("|" + grid):
            continue
        vs = r["vs"]
        db = vs["E15 (기존 LLM agent)"]["double_boot"]
        L.append("| %s | %.2f | %.2f | [%.2f, %.2f] | %.2f / %.2f / %.2f | %s | %s | %s | %s | %s | %s | %s |" % (
            key.split("|")[0], r["innerval_sel_J"], r["J_tci"]["mean"], r["J_tci"]["lo"], r["J_tci"]["hi"], r["IF"], r["CR"], r["EMR"],
            fmt(vs["E15 (기존 LLM agent)"]["clip_boot"]), fmt(db) if db else "—",
            fmt(vs["best_single(train)"]["clip_boot"]), fmt(vs["dp_plugin (FQI, B=3, μ=0)"]["clip_boot"]),
            fmt(vs["plugin_ridge (Track A, batch ridge)"]["clip_boot"]), fmt(vs["random (팔 4개 균등, 기댓값)"]["clip_boot"]),
            fmt(vs["identity (=학습 전 greedy, θ=0)"]["clip_boot"])))
    L.append("")
L += ["seed별 OOF J:", ""]
for key, r in S["fam"].items():
    L.append("- %s: %s (arm 분포 %s)" % (key, ", ".join("%.2f" % j for j in r["J_seeds"]),
                                        ", ".join("%s %.0f%%" % (a, 100 * p) for a, p in r["arm_dist"].items())))
L += ["", "Holm 보정 p(E15 대비, 명세 격자 4개 판, 탐색적): " + ", ".join("%s %.3f" % (k, v) for k, v in S["holm_vsE15_spec_families_exploratory"].items()), ""]
L += ["### fold별 선택 설정 (inner-val, seed 5개 평균)", "", "| 알고리즘 | fold0 | fold1 | fold2 | fold3 | fold4 |", "|---|---|---|---|---|---|"]
for key, s in SEL.items():
    L.append("| %s | %s |" % (key, " | ".join("%s, λ=%g" % tuple(s["sel"][str(f)]) for f in range(5))))
L += ["", "### 하이퍼파라미터 비교 (inner-val J, 5 fold × 5 seed 평균 ± sd, 조기 종료 시점 기준 / t=50k 최종)", ""]
for fam in ("LinUCB-bandit", "LinTS-bandit", "LinUCB-full", "LinTS-full"):
    tb = SEL[fam + "|ext"]["table"]
    L += ["**%s**" % fam, "", "| 설정 | 조기 종료 val J | sd | t=50k val J | 조기 종료 step 중앙값 |", "|---|---:|---:|---:|---:|"]
    for k, v in tb.items():
        L.append("| %s | %.2f | %.2f | %.2f | %g |" % (k, v["mean"], v["sd"], v["finalT_val"], v["best_t_median"]))
    L.append("")
L += ["### 온라인 후회(학습 stream, soft 보상, J점/step; 양수 = 비교 정책보다 나쁨)", "",
      "| 알고리즘 | t | vs best-single(train) [주] | vs DP plug-in [주] | vs 사후 최선 [보조] |", "|---|---:|---:|---:|---:|"]
for key, r in S["regret_per_step_Jpts"].items():
    for t in ("1000", "10000", "50000"):
        L.append("| %s | %s | %.2f | %.2f | %.2f |" % (key.split("|")[0], t, r[t]["bs"], r[t]["dp"], r[t]["oracle"]))
L.append("")
L += ["조기 종료 vs 50k 최종(outer_test J, fold×seed 평균): " + "; ".join(
    "%s best %.2f / final %.2f (조기 종료 step 중앙값 %g)" % (k.split("|")[0], r["final_vs_best_ote_J"]["best"], r["final_vs_best_ote_J"]["final"], r["best_t_median"])
    for k, r in S["regret_per_step_Jpts"].items()), ""]
L += ["### 보상 셔플 대조 (inner_train 안에서 clip 간 보상 행 순열)", "",
      "| 알고리즘 | 실제: 조기종료 val J | 셔플: 조기종료 val J | 실제: t=50k train J | 셔플: t=50k train J | 셔플: t=50k val J | 셔플: outer_test J |",
      "|---|---:|---:|---:|---:|---:|---:|"]
for key, r in S["shuffle"].items():
    L.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |" % (key.split("|")[0], r["real_best_val_J"], r["best_val_J"], r["real_train_J_T"],
                                                             r["train_J_T"], r["finalT_val_J"], r["ote_J"]))
L += ["", "### K=2 강건성 (E13 제외, 같은 선택 설정)", "", "| 알고리즘 | OOF J [seed t-CI] | ΔJ vs E15 | DP plug-in K2 J | ΔJ vs DP plug-in K2 |", "|---|---|---|---:|---|"]
for key, r in S["K2"].items():
    L.append("| %s | %.2f [%.2f, %.2f] | %s | %.2f | %s |" % (key.split("|")[0], r["J_tci"]["mean"], r["J_tci"]["lo"], r["J_tci"]["hi"],
                                                     fmt(r["vsE15"]), r["dp_plugin_K2_J"], fmt(r["vs_dp"])))
L += ["", "체크포인트: %s" % json.dumps(S["ckpt"])]
open(os.path.join(HERE, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
