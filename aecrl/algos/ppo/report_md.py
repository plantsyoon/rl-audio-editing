# -*- coding: utf-8 -*-
"""Renders RESULT.md tables from aggregate.py objects. The interpretation section is in INTERP (edited by hand
after looking at the numbers) and inserted verbatim."""
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def ci(d):
    return "%+.2f [%+.2f, %+.2f]" % (d["mean"], d["lo"], d["hi"])


def ms(v):
    v = np.asarray(v, float)
    return "%.2f ± %.2f" % (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


def render(sel, T, S, explore, diag, d200, figs, tab, SETTINGS):
    L = []
    L += ["# PPO-clip (masked, GAE) — Track B 주 알고리즘: 결과", "",
          "생성 %s, `aggregate.py report`. 모든 수치는 **RL-dev 바깥 5-fold OOF (n=1,347)**, 공식 sample macro(다수결) ×100이다. "
          "**RL-test(300)는 건드리지 않았다**(FREEZE.json 없음, `split='test'` 호출 0회). CPU 전용(CUDA_VISIBLE_DEVICES=\"\", torch 2.5.1+cpu, 1 thread/job, 동시 ≤5 job), 챌린지 서비스 HTTP 호출 0건." % time.strftime("%Y-%m-%d %H:%M"), ""]
    L += ["## 1. 구현 요약", "",
          "- 코드: `ppo.py`(PPO 업데이트), `train_job.py`(job 1개 = 설정·fold·HP·seed), `launch.py`(작업 큐, done.flag 재개), `aggregate.py`·`report_md.py`(선택·통계·그림).",
          "- 목적함수: L = E[min(ρA, clip(ρ,1±ε)A)] − c1(V−V^targ)² + c2H [09 p.24, p.30]. ρ=π_θ/π_old, old log-prob은 수집 시 계산해 고정한다. A는 GAE(γ=1, λ=0.95 고정) [09 p.38], V^targ=A+V_old.",
          "- 마스크: 수집 때 저장한 행동 마스크를 매 epoch의 새 log-prob·ρ·엔트로피 계산에 그대로 쓴다(무효 로짓 −1e9). 정규화 엔트로피 H/ln|A(s)| 기록 [10 p.24].",
          "- 고정 설정: rollout 2,048, K_epoch 4, mb 256, lr 3e-4, Adam wd 1e-4, c1 0.5, grad clip 0.5, 배치 단위 advantage 정규화, MLP 64×64 ReLU(actor·critic 분리), 25 update = 51,200 env step(50k 동일 예산). 강의 ex022(수집 T step → π_old로 GAE 1회 → K epoch) 구조에 minibatch·분리망을 더했다.",
          "- 학습/선택/보고 분리(중첩): 각 바깥 fold에서 inner_train(≈861 clip)으로 학습(학습 보상 = soft 3표 평균 분해 보상, 상수는 outer_train), 매 update(2,048 step, update 0 포함) inner_val(≈216)에서 greedy 정책의 공식 J_μ로 조기 종료 checkpoint(best.pt)를 고르고, 그 checkpoint만 outer_test에서 1회 평가해 OOF를 만든다. HP(ε, c2)는 fold마다 5 seed 평균 best inner_val J_μ의 argmax로 고른다(outer_test 미사용).",
          "- 기준선은 공용 `rl/baselines.py`, `rl/dp_plugin.py`를 같은 fold·같은 행 순서로 다시 돌렸다(`runs/baseline_cache_*.npz`).", ""]
    L += ["## 2. 하이퍼파라미터 비교 (선택은 inner_val만)", ""]
    for st in ("P2", "P1"):
        B, mm, arms = SETTINGS[st]
        L += ["### %s (B=%d, μ=%.1fμ*)" % (st, B, mm), "",
              "| ε | c2 | best inner_val J_μ (25 run) | 마지막 update inner_val J_μ | OOF J_μ (5 seed, 참고·선택 미사용) | 평균 best update | 마지막 정규화 엔트로피 | 선택된 fold 수 |",
              "|---:|---:|---|---|---|---:|---:|---:|"]
        for h in T[st]["hp"]:
            L.append("| %g | %g | %.2f ± %.2f | %.2f ± %.2f | %.2f ± %.2f | %.1f | %.3f | %d |" % (
                h["eps"], h["c2"], h["val_best"], h["val_best_sd"], h["val_last"], h["val_last_sd"], h["oof"], h["oof_sd"],
                h["best_upd"], h["ent_last"] or np.nan, h["n_sel"]))
        L += ["", "fold별 선택: " + ", ".join("f%s=(ε %g, c2 %g)" % (f, *v) for f, v in sorted(sel[st].items())), ""]
    L += ["## 3. 주 결과 (선택 HP, 5 seed 독립 학습, OOF n=1,347)", ""]
    for st in ("P2", "P1"):
        R = T[st]; B, mm, arms = SETTINGS[st]; bl = R["bl"]
        L += ["### %s (B=%d, μ=%.1fμ*)" % (st, B, mm), "",
              "| 정책 | J | J_μ | IF | CR | EMR | 비용(분) | identity 제출 |", "|---|---|---|---|---|---|---:|---:|"]
        m = R["mets"]
        L.append("| **PPO (greedy, 5 seed mean ± sd)** | %s | %s | %s | %s | %s | %.3f | %.1f%% |" % (
            ms([x["J"] for x in m]), ms([x["J_mu"] for x in m]), ms([x["IF"] for x in m]), ms([x["CR"] for x in m]),
            ms([x["EMR"] for x in m]), np.mean([x["cost_min"] for x in m]), 100 * np.mean([x["identity_rate"] for x in m])))
        m = R["stoch_m"]
        L.append("| PPO (확률적 실행) | %s | %s | %s | %s | %s | %.3f | %.1f%% |" % (
            ms([x["J"] for x in m]), ms([x["J_mu"] for x in m]), ms([x["IF"] for x in m]), ms([x["CR"] for x in m]),
            ms([x["EMR"] for x in m]), np.mean([x["cost_min"] for x in m]), 100 * np.mean([x["identity_rate"] for x in m])))
        for k, nm in (("E15", "E15 (기존 LLM agent)"), ("identity", "identity"), ("rule_cascade", "rule_cascade(사후 게이트)"),
                      ("prestop", "prestop_x+E15"), ("dp_plugin", "DP plug-in (FQI)")):
            b = bl[k]
            L.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.1f%% |" % (nm, b["J"], b["J_mu"], b["IF"], b["CR"], b["EMR"], b["cost_min"], 100 * b["identity_rate"]))
        L.append("| random (20 seed 평균) | — | %.2f | | | | | |" % bl["random"]["J_mu"])
        L.append("| 학습 전 PPO (update 0, greedy / 확률적) | — | %.2f / %.2f | | | | | |" % (np.mean(R["init_g"]), np.mean(R["init_s"])))
        L += ["", "seed t-CI(학습 난수만 반영) J_μ: %.2f [%.2f, %.2f]. inner_val 선택 점수(선택된 HP의 best inner_val 평균) %.2f → OOF %.2f (낙관 편향 %.2f)." % (
            R["tci"]["mean"], R["tci"]["lo"], R["tci"]["hi"], R["sel_val"], R["tci"]["mean"], R["sel_val"] - R["tci"]["mean"]), "",
              "| 비교 (PPO − X, J_μ) | paired bootstrap 95% CI (seed 평균 정책, clip 재표집) | 이중 bootstrap 95% CI (seed+clip) |", "|---|---|---|"]
        names = dict(E15="E15", identity="identity", random="random", init_greedy="학습 전(greedy)", init_stoch="학습 전(확률적)",
                     rule_cascade="rule_cascade", prestop="prestop_x+E15", dp_plugin="DP plug-in")
        for k, nm in names.items():
            c = R["comp"][k]
            L.append("| %s | %s | %s |" % (nm, ci(c["paired"]), ci(c["double"])))
        L += ["", "보상 셔플 대조(ε 0.2, c2 0.01, 5 seed): 셔플 OOF J_μ %s vs 같은 HP 정상 보상 %s, 차이 %s." % (
            ms(R["sh_J"]), ms(R["dft_J"]), ci(R["comp"]["shuffle_vs_default"]["paired"])),
              "행동 분석: 제출 분포 " + ", ".join("%s %.1f%%" % (k, 100 * v) for k, v in R["armd"].items()) + "; 사전 정지율 %.1f%%. 기준선과 clip별 제출 일치율: " % (100 * R["prestop"])
              + ", ".join("%s %.1f%%" % (k, 100 * v) for k, v in R["agree"].items()) + ".",
              "checkpoint 복원 검증: %s (best.pt 재로드 후 inner_val J_μ 일치 + final.pt sha·optimizer 포함)." % ("전부 통과" if all(R["restore"]) else "실패 있음"), ""]
    L += ["## 4. 사전 지정 주 비교 P1·P2 (dev OOF 단계 판정, test 아님)", "",
          "- P1 (B=3, μ=0.5μ*) PPO − DP plug-in: %+.2f J_μ, 90%% CI [%+.2f, %+.2f], 95%% CI [%+.2f, %+.2f]; 동등성 여유 ±1.0 TOST bootstrap p=%.4f, Holm 보정 p=%.4f → **%s**. 이중 bootstrap 95%% %s." % (
              S["P1"]["diff"], *S["P1"]["ci90"], *S["P1"]["ci95"], S["P1"]["p_tost"], S["P1"]["p_holm"],
              "동등(±1 J 안)" if S["P1"]["equivalent"] else "동등 판정 실패", ci(S["P1"]["double"])),
          "  - 비열등성(하한 > −1): %s. 우월 방향(95%% CI가 0 초과): %s (사전 지정 가설이 아니므로 탐색적)." % (
              "성립" if S["P1"]["ci90"][0] > -1 else "불성립", "예" if S["P1"]["ci95"][0] > 0 else "아니오"),
          "- P2 (B=3, μ=0) PPO − E15: %+.2f J, 95%% CI [%+.2f, %+.2f], 양측 bootstrap p=%.4f, Holm 보정 p=%.4f. 이중 bootstrap 95%% %s." % (
              S["P2"]["diff"], *S["P2"]["ci95"], S["P2"]["p"], S["P2"]["p_holm"], ci(S["P2"]["double"])),
          "- 검정력: OOF 1,347에서 MDE ≈ 1.5 J. ±1.2%p는 판정 기준이 아니라 재실행 시 기대 변동 참고치다.", ""]
    if explore:
        L += ["## 5. 탐색적 설정 (P1 fold별 선택 HP 고정, 5 seed)", "",
              "| 설정 | PPO J_μ (seed mean ± sd) | vs E15 | vs DP plug-in | vs prestop | vs random | 기준선 J_μ (E15 / DP / prestop) |", "|---|---|---|---|---|---|---|"]
        for st, e in explore.items():
            B, mm, arms = SETTINGS[st]
            L.append("| %s (B=%d, μ=%.1fμ*, K=%d) | %s | %s | %s | %s | %s | %.2f / %.2f / %.2f |" % (
                st, B, mm, len(arms), ms([m["J_mu"] for m in e["mets"]]), ci(e["vs_E15"]), ci(e["vs_dp_plugin"]), ci(e["vs_prestop"]),
                ci(e["vs_random"]), e["bl"]["E15"]["J_mu"], e["bl"]["dp_plugin"]["J_mu"], e["bl"]["prestop"]["J_mu"]))
        L += [""]
    L += ["## 6. 진단", ""]
    if diag:
        L += ["- 망 크기(P1, ε 0.2, c2 0.01, 3 seed OOF J_μ): " + ", ".join("%s %s" % (k, ms(v)) for k, v in diag.items() if v)]
    for st, d in d200.items():
        L += ["- 200k step 예산(%s, ε 0.2, c2 0.01, 2 seed): best-val checkpoint OOF J_μ %s (평균 best update %.1f / 100), 마지막 update의 inner_train J_μ %.2f vs inner_val %.2f, 최종(200k) 모델 fold 평균 outer_test J_μ %s." % (
            st, ms(d["best_oof"]), d["best_upd"], d["last_train"], d["last_val"], ms(d["final_fold_mean"]))]
    L += ["", "## 7. 그림", ""] + ["- `%s`" % os.path.relpath(p, HERE) for p in figs] + [""]
    interp = os.path.join(HERE, "INTERP.md")
    if os.path.exists(interp):
        L += [open(interp).read()]
    return "\n".join(L) + "\n"
