# VERIFIED_NUMBERS — 발표 덱 수치 검증표

- 작성 2026-11-28 (15시대). 기계 판독본: `figure_data/numbers.json` (124 항목, 항목마다 value / source / setting / status). 추출 스크립트: `scripts/extract_numbers.py` (원 결과 JSON만 읽음), 서버 읽기 전용 추출기: `scripts/extract_server_curves.py`, `scripts/extract_granularity_server.py`. 서버 파일 사본: `figure_data/server_copies/` (md5 일치 확인).
- 상태 표기: **raw** = 원 결과 JSON/로그에서 직접 확인 · **raw-recomputed** = 원 run 파일에서 다시 계산해 문서와 일치 확인 · **doc-CI** = 점추정은 raw, CI는 집계 스크립트가 쓴 표(`*.md`)에만 있음 · **doc-only** = 문서 값, raw 미저장 · **exploratory** = 사전 등록 아님.
- 경로는 ROOT(`audio_rl/`) 기준. "서버" = `~/aecrl/…`(읽기만 함).
- 로컬 사본과 서버 비교: `aecrl/data/*`, 알고리즘 요약 JSON, `phase2/seqenv/*.json|md`의 md5가 서버와 같다(14:56 갱신분 포함). 서버에만 있던 `algos/reinforce/results/*.json`, `seqenv/analysis/results/*.json`은 사본을 `figure_data/server_copies/`에 두었다.
- 코드 검증 정정(MATH_AND_IMPLEMENTATION.md)과 일치시킴: μ* = 0.10186/분, 겹침 39, RL-dev 1,347, REINFORCE 그룹 기준선은 **RLOO**(GRPO식 LOO, std 정규화 없음), DDQN 손실 **Huber**, 행동 이름 **REPAIR_VERIFY**, **RL-test는 개발 중 평가하지 않음(2026-12-07 FREEZE 후 1회 평가, 아래 끝 절)**.

## 0. 공통 설정 (모든 Phase 1·2 로그 시뮬레이터 수치)

| 항목 | 값 | 출처 | 상태 |
|---|---|---|---|
| 평가 단위 | RL-dev 바깥 5-fold OOF, n = 1,347 clip | aecrl/data/splits.json | raw |
| 지표 척도 | 공식 sample macro(다수결 judge) ×100 | aecrl/data/build_report.md | raw |
| J | 0.5·IF + 0.5·CR (clip 평균) | build_report.md, rl/evaluate.py | raw |
| J_μ | J − 100·μ·평균 비용(분) | mu_star.json `unit` | raw |
| μ* | **0.10186 /분** (= 10.19 J점/분; ΔJ(E15−identity)/비용(E15) = 0.02548/0.2501) | aecrl/data/mu_star.json | raw |
| 주 설정 μ | 0.5μ* = 0.0509 /분 (5.09 J점/분) | mu_star.json | raw |
| 예산·행동 | B = 3, K = 3 arm(E15, E12, E13), 행동 7개(CALL×3, SUBMIT×3, SUBMIT identity), γ = 1 | INTEGRATED_RESULTS.md, rl/env.py | raw(코드) |
| seed | 0–4 (5개). seed t-CI = 학습 난수만 반영 | 각 RESULT | raw |
| 비교 CI | clip 단위 complexity 층화 paired bootstrap 95%, 10,000회 | 각 RESULT | raw |
| EM / EMR | clip별 모든 rubric 통과(0/1) / 그 평균 ×100 | build_report.md | raw |

## 1. 데이터·분할

| 수치 | 값 | 출처 | 상태 |
|---|---|---|---|
| eval1686 | 1,686 clip | aecrl/data/table.npz `ids` | raw |
| test500 겹침 제외 | **39** | splits.json `excluded_test500_overlap` | raw |
| pool | 1,647 | splits.json `n_pool` | raw |
| RL-dev | **1,347** (해시 4876d60d5239) | splits.json | raw |
| RL-test | **300** (해시 04529a71899e), 2026-12-07 1회 평가 | splits.json | raw |
| RL-test 상태 | **2026-12-07 1회 평가 완료.** FREEZE.json을 먼저 커밋한 뒤 scripts/final_test.py로 한 번만 평가(test_once.json에 기록). 그 전(11/28 기준)에는 FREEZE.json·test_once.json이 없었고 evaluate.py는 FREEZE.json 없이 split='test'를 거부 | aecrl/FREEZE.json, aecrl/test_once.json, aecrl/runs/final/FINAL_TEST.md | raw |
| outer fold | 5 (outer_test 269/270/270/270/268) | splits.json folds | raw |
| inner 분할 | outer_train의 ≈80/20: inner_train 861–863 / inner_val 216–217 | splits.json folds | raw |
| 입력 wav md5 공유 그룹 | **137 그룹 / 370 clip**(그룹은 한 분할에만). RL-dev 안 119 그룹 / 325 clip | splits.json `groups` | raw-recomputed |
| 분할 seed | 20261127 | splits.json | raw |
| RL-dev complexity | single 710 · multi-instruction 154 · multi-hop 128 · multi-part 128 · multi-round 119 · multi-audio 108 | table.npz meta_complexity | raw-recomputed (splits_report.md와 일치) |
| RL-dev modality | speech 301 · sound 299 · music 295 · sound-speech 121 · sound-music 111 · music-speech 110 · sound-music-speech 110 | table.npz meta_modality | raw-recomputed |
| RL-dev granularity (clip) | local 774 · global 452 · local+global 121 (연산 단위: local 1,015 / global 619) | 서버 데이터셋 메타 → figure_data/dataset_granularity_server.json | raw-recomputed |

주의: `table.npz`에는 granularity 열이 없다(meta_complexity, meta_modality, meta_ops만). granularity는 데이터셋 메타의 operation별 필드라 서버에서 읽어 왔다.

## 2. 비용 모형 (R² 0.40 vs 0.28 해소)

| 수치 | 값 | 정의 | 출처 |
|---|---|---|---|
| NNLS 적합 R² | **0.399 (≈0.40)** | E15/E12/E13, SAM 캐시 미적중, **5% trim 뒤 적합 표본(n=3,815/4,016) 안의 R²** | aecrl/data/mu_star.json `r2` |
| 도구 비용 vs 기록 wall-clock R² | **0.280** | 같은 NNLS 비용을 trim 없이 전체 4,041 (clip, arm) 칸의 실측 wall과 비교한 **검증 R²** | phase2/sequential/results/a5_cost.json `fit.r2_all` |
| 단가(초/호출) | read 1.50, sam 10.03, auk 6.70, dsp 1.80, llm 0 | NNLS | mu_star.json |
| 평균 비용(분/clip) | E15 0.250 · E12 0.336 · E13 0.298 | RL-dev | mu_star.json |
| 정책 순위 일치 Kendall τ | wall·같은 μ 0.846 / wall·μ*_wall 0.974 / 공유 고정비 포함 0.795 | 13 정책 | a5_cost.json |
| 공유 고정비 포함 REINFORCE − E15 | **+0.41 [−0.22, +1.08]**, p_Holm 0.21 | 절편 13.6 s(0.226분)를 x 사용 정책 전부에 더함(상한 근사) | a5_cost.json reinforce_cmp |

→ 두 값은 모두 맞고 다른 양이다. 덱: "비용 모형 R² 0.40(적합) / 실측 wall 대비 0.28(검증)".

## 3. Phase 1 주 결과 (P1: B=3, μ=0.5μ*, OOF n=1,347, seed 5)

| 정책 | 종류 | IF | CR | EMR | J | J_μ [seed t-CI] | 비용(분) | identity % | 사전정지 % | vs E15 ΔJ_μ [paired 95%] |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| REINFORCE (V/RLOO 기준선) | RL | 37.17 | 89.55 | 6.68 | 63.36 | **62.69** [62.35, 63.04] | 0.130 | 46.1 | 41.0 | **+1.33 [+0.70, +1.99]** |
| PPO-clip (GAE) | RL | 35.88 | 89.76 | 6.34 | 62.82 | **62.29** [62.14, 62.44] | 0.105 | 54.4 | 50.6 | +0.93 [+0.22, +1.67] |
| CQL α=0.1 (선택) | 오프라인 RL | 39.02 | 87.46 | 7.45 | 63.24 | 61.77 [61.67, 61.86] | 0.289 | 32.6 | 1.4 | +0.41 [−0.08, +0.91] |
| BC | 모방 | 39.22 | 86.86 | 7.48 | 63.04 | 61.72 [61.68, 61.75] | 0.260 | 30.4 | 0.6 | +0.36 [−0.12, +0.83] |
| Double DQN (Huber) | RL | 35.72 | 88.29 | 6.79 | 62.01 | 60.57 [60.30, 60.84] | 0.282 | 43.2 | 30.7 | −0.79 [−1.50, −0.08] |
| offline DQN (naive) | 오프라인 RL | 36.85 | 87.97 | 6.73 | 62.41 | 60.16 [59.85, 60.47] | 0.443 | 35.3 | 15.6 | −1.21 [−1.89, −0.49] |
| rule_cascade | 비RL | 39.41 | 86.76 | 7.50 | 63.08 | 61.81 | 0.250 | 30.1 | 0 | |
| prestop_x+E15 | 비RL | 39.68 | 85.87 | 7.57 | 62.78 | 61.74 | 0.204 | 16.3 | 16.3 | |
| DP plug-in (FQI) | 비RL | 38.22 | 88.11 | 6.98 | 63.17 | 61.57 | 0.314 | 34.9 | 19.7 | |
| E15 (LLM agent) | 비RL | 41.64 | 83.63 | 7.65 | 62.64 | 61.36 | 0.250 | 0 | 0 | |
| identity | 비RL | 26.35 | 93.83 | 3.49 | 60.09 | 60.09 | 0 | 100 | 100 | |
| random (20 seed) | — | 32.12 | 89.16 | 5.09 | 60.64 | 58.81 | 0.359 | 55.1 | 24.8 | |

출처: REINFORCE `server_copies/reinforce_results/main.json` mu0.50.summary(+cmp) · PPO `aecrl/algos/ppo/results_summary.json` per_setting.P1(J_μ, CI, vs E15); PPO의 IF/CR/EMR/비용/비율은 서버 25 run `test_best`의 fold 크기 가중 평균(`figure_data/curves_raw.json`)으로 다시 계산했고 PPO RESULT.md와 소수 둘째 자리까지 같다 · CQL/BC/offline DQN `aecrl/algos/X6_offline/summary.json` tables(+selection: 5 fold 모두 cql_a0.1) · DDQN `aecrl/algos/ddqn/results.json` main_B3_mu0.50 · 비RL `aecrl/runs/baselines/oof_baselines.json` B3_mu0.50. 모두 raw.

추가 비교(raw): REINFORCE − rule_cascade +0.88 [+0.29, +1.48]; − prestop +0.95 [+0.42, +1.53]; − DP plug-in +1.13 [+0.68, +1.58]; double bootstrap vs E15 [+0.65, +2.03]. PPO − rule_cascade +0.48 [−0.17, +1.14]; − DP +0.72 [+0.22, +1.21].
사전 지정 확증 검정(PPO만): P1 PPO − DP plug-in +0.72, 90% CI [+0.31, +1.13], 동등성(±1) TOST p = 0.1385 → **동등 판정 실패**(상한 > +1). P2 PPO − E15 +0.48 [+0.00, +0.97], Holm p = 0.099 → 유의 아님.

비용 절감(파생): REINFORCE 0.130 vs E15 0.250분 = **−47.9%**, PPO 0.105 = **−58.1%** (덱 "48–58%").

### μ = 0 (P2, 품질만)

| 정책 | J [seed t-CI] | vs E15 |
|---|---|---|
| PPO | **63.12** [62.88, 63.36] | +0.48 [+0.00, +0.97] |
| REINFORCE | 62.86 [62.52, 63.21] | +0.23 [−0.22, +0.68] |
| LinUCB/LinTS-full (Track A) | 62.69 [62.37, 63.01] | (+0.05 [−0.65, +0.75], doc) |
| LinTS-bandit | 62.40 [61.69, 63.11] | (−0.24, doc) |
| Double DQN | 62.10 [61.82, 62.38] | −0.53 [−1.25, +0.19] |
| LinUCB-bandit | 62.08 [61.81, 62.36] | (−0.55, doc) |
| rule_cascade / prestop / E15 / DP / identity | 63.08 / 62.97 / 62.64 / 62.50 / 60.09 | |

출처: 위와 같음(+ `aecrl/algos/linucb_lints/summary.json` fam). LinUCB/LinTS는 세 arm을 모두 실행(비용 0.885분)하므로 μ>0 표에 없음; μ=0.5에서 J_μ 57.6–58.2.

## 4. 학습이 일어났는가 (정의 확인)

| 알고리즘 (μ=0.5μ*) | 학습 전 J_μ | 학습 후 | Δ 학습 전 대비 | 셔플 J_μ | Δ 정상 − 셔플 | 비교 정의 |
|---|---:|---:|---|---:|---|---|
| REINFORCE | 59.01 | 62.69 | **+3.68 [+3.06, +4.31]** | 60.60 | **+2.09 [+1.58, +2.61]** | 학습 전 = 같은 망 초기값 greedy(확률 표집 초기값 대비 +3.91). 셔플 = **선택된 fold별 설정 그대로** 셔플 보상으로 학습 |
| PPO | 59.23 | 62.29 | **+3.06 [+2.53, +3.61]** | 60.66 | **+1.73 [+1.25, +2.23]** | 학습 전 = update 0 greedy. 셔플 = **고정 HP(ε 0.2, c2 0.01)**의 정상 보상 62.39 − 같은 HP 셔플 60.66 (선택된 PPO 62.29가 기준이 아님) |
| Double DQN | 59.37 | 60.57 | **+1.20 [+0.71, +1.70]** | 59.54 | **+1.04 [+0.58, +1.50]** (seed 단위 Welch, p .0012; 문서의 +1.03은 반올림된 60.57−59.54) | clip별 기록이 없어 paired bootstrap 불가 → seed 5 대 5 Welch 구간(`presentation/scripts/ddqn_shuffle_seed_ci.py`) |

μ = 0: REINFORCE +2.38 [+1.73, +3.03](greedy 초기값 대비; INTEGRATED의 +2.28은 확률 표집 초기값 대비) / 셔플 +0.59 [+0.19, +1.01]; PPO +2.36 [+1.75, +2.96] / +1.03 [+0.58, +1.50]; DDQN +1.58 [+1.08, +2.09] / +1.09 [+0.76, +1.42](seed 단위 Welch).
상태: REINFORCE 점추정 raw(초기값 = main.json `init_greedy`; 셔플 60.60/62.27은 서버 runs/shuffle 25 run에서 재계산), CI는 **doc-CI**(`aecrl/algos/reinforce/RESULT_TABLES.md`, aggregate.py 출력). PPO·DDQN은 raw(`results_summary.json` comp.init_greedy / shuffle_vs_default, `ddqn/results.json`).

## 5. 통계 핵심

| 주장 | 값 | 출처 | 상태 |
|---|---|---|---|
| REINFORCE − E15 (J_μ) | +1.33 [+0.70, +1.99], p_Holm 0.0014 | phase2/sequential/results/c1_main.json cmp.E15 | raw (2026-12-07 덱·README의 비교 CI·Holm p를 c1_main 한 곳으로 통일. 알고리즘별 main.json은 다른 bootstrap 난수로 [+0.68, +1.99]) |
| REINFORCE − direct_mlp (Δ_seq) | **+0.39 [+0.10, +0.69]**, p_Holm 0.016 | phase2/sequential/results/c1_main.json cmp | raw |
| PPO − direct_mlp | **−0.01 [−0.36, +0.33]**, p_Holm 1.0 | c1_main.json | raw |
| direct_mlp (x만 보는 MLP 라우터) | J_μ 62.30 [61.96, 62.65], J 63.01, 비용 0.139 | c1_main.json methods | raw |
| REINFORCE − E15, 공유 분류기 비용 포함 | **+0.41 [−0.22, +1.08]** | a5_cost.json | raw |
| 검정력 | OOF 1,347에서 MDE ≈ 1.5 J (RL-test 300은 ≈3.2 J) | PPO RESULT.md §4, §8.4 | doc-only |

## 6. Phase 2 — 보상·상태·순차성·일반화 (모두 탐색적, OOF n=1,347, μ=0.5μ*, B=3)

### A4 identity 진단 (`phase2/reward/results/a4_identity.json`, raw)
- false prestop(C2b, 전체 clip 대비) **REINFORCE 19.4 ± 2.5 / PPO 24.6 ± 2.1 %** (원값 24.647 → 덱은 24.6으로 반올림; 이전 표기 24.7은 정정); 올바른 기권 C1 21.6 / 26.0; 올바른 편집 C5 32.8 / 27.4; 잘못된 편집 C4a 11.4 / 9.6.
- false-prestop | prestop = **47.2 / 48.7 %**; 사전정지율 41.0 / 50.6; identity 46.1 / 54.4.
- E15 대비 ΔIF **−4.47(REINFORCE)** 중 사전정지 identity 몫 **−3.72**(83%); PPO −5.76 중 −5.11(89%). 같은 그룹 ΔCR +5.14 / +5.53.
- C2 판정이 3표 평균에서도 유지: 92.0 / 93.2 %.

### A1 보상 가중 w (`phase2/reward/results/A1_own.json`, raw, 서버 500 job)
| w (μ=0.5) | IF | CR | EMR | J | J_μ | 비용 | identity % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 36.82 | 89.58 | 6.65 | 63.20 | 62.57 | 0.123 | 48.0 |
| **0.6** | **39.87** | **85.96** | **7.32** | **62.91** | **61.91** | 0.196 | 19.7 |
| 0.7 | 41.19 | 83.90 | 7.50 | 62.54 | 61.31 | 0.241 | 3.7 |
| 0.8 / 0.9 | 41.51 / 41.61 | 83.59 / 83.62 | 7.59 / 7.65 | 62.55 / 62.61 | 61.27 / 61.33 | 0.252 | ≈0 |
- w0.6 − E15: ΔIF −1.78 [−2.40, −1.18], ΔJ_μ **+0.55 [+0.19, +0.92]**; w0.6 − REINFORCE phase-1: ΔIF +2.70 [+1.99, +3.40], ΔJ_μ −0.78 [−1.22, −0.35].
- 20개 (w, μ) 어느 것도 IF에서 E15(41.64)를 넘지 않음(최댓값 41.64 = w0.9·μ0.25). 사전정지 정밀도는 모든 (w, μ)에서 47–52% (`a1_prestop.json`).
- PPO w0.6(Task 5, **로컬 학습**): IF 39.10, CR 86.71, EMR 7.02, J 62.90, J_μ 62.03; vs PPO phase-1 ΔJ +0.08 [−0.37, +0.53] (`P5_cmp.json`).

### A2 EM 보상 / A3 CMDP (raw)
- EM 희소성 7.03%(clip×DEP arm), 오라클 EMR 14.11 vs E15 7.65; "최선 편집 > identity" 예측 AUC(x, logreg) **0.539** (`a2_headroom.json`). β>0 어느 설정도 EMR에서 E15를 넘지 못함(`A2_own.json`).
- A3 REINFORCE-Lagrangian: 6개 (τ, b) 모두 A1 곡선 위/아래; 최고 J_μ τ0.85·b0.15 62.05 (`A3.json`). 쌍대 변수 미수렴.

### B 상태 (`phase2/state/results/state_summary.json`, `prestop_state.json`, raw)
- full(149차원) J_μ 62.69. μ=0.5에서 모든 변형이 full보다 낮음: TSC(−Φ) −0.30 [−0.57, −0.04], init(open-loop) −0.46 [−0.73, −0.18], full+잡음32 −0.54, P(Φ만) −2.23 [−2.72, −1.73], S1_bge −0.62, S2_clapt −0.21 [−0.49, +0.05], A_only −2.22, TA_all −0.64.
- P0/P1 false prestop: **P0 full 47.23 % / P1 TA_all(텍스트+오디오) 48.15 %**(prestop 중 오류); C2b 19.38 → 21.28, Δ +1.90 [+0.77, +3.04]. A_only 52.68 %.
- B4(편집 출력 오디오): 5,058개 파일 0개 존재 → 수행 불가.

### C 순차성 (`phase2/sequential/results/c1_main.json`, `c2_horizon.json`, `c3_diversity.json`, raw)
- 2번째 CALL 비율: REINFORCE B3 **0.10 %**, PPO B3 **0.28 %**, REINFORCE B2 0.03 %, B1 0 % (덱 "0–0.3%"; SEQUENTIAL 표의 B2 "0%"는 반올림).
- open-loop 절단 Δ_adapt: REINFORCE B3 +0.01 [−0.15, +0.18], B1 −0.03, B2 +0.02; PPO B3 −0.01 [−0.15, +0.13].
- 예산: REINFORCE B3−B1 +0.15 [−0.05, +0.35]; PPO −0.15 [−0.38, +0.09]; DP plug-in B3−B1 **−1.04 [−1.42, −0.67]** (DP B3 2번째 CALL 30.5%).
- B1 vs B3 J_μ: REINFORCE 62.54 / 62.37(B2) / 62.69; PPO 62.44 / 62.29; DP 62.61 / 61.98 / 61.57.
- C3 headroom(identity+E15/E12/E13): naive **+9.28 → crossfit +3.59**; 배포 3 arm만 +7.25 → +2.22 ≈ 같은 설정 재실행 3회 +2.18. 기능적 분산 몫 10–16%.

### D 일반화 (`phase2/generalization/results/summary.json`, `noise.json`, raw)
- D1 μ=0.5: 86 clip 61.55, 215 61.96, 430 62.00, 646 62.54, 861 62.69; 100% 대비 10% −1.14 [−1.67, −0.62]; 격차 5.57 → 1.21. μ=0은 215 clip부터 포화. 적합(가설) 2배당 +0.33 J.
- D2 μ=0.5: 선형 61.48(−1.21), 32×32 62.31(−0.39), 64×64 62.69, 128×128 62.52(−0.18 [−0.38, +0.03]); 격차 1.06–1.28로 일정.
- D3: wd 1e-2 격차 0.15·OOF −2.46; 나머지 ±0.25; 중첩 선택 −0.15 [−0.35, +0.07].
- D4 잡음 SD(J): judge 0.14–0.17, 편집 재실행 0.30, init 0.25, 표집 0.18, init+표집 0.27, 학습 bootstrap 0.26, 평가 표본 OOF 0.51 / fold 1.14 / inner_val 1.27.
- PPO 200k: 마지막 update train 67.64 vs val 62.24(P2), best OOF 63.05 (`results_summary.json` diag_200k).

## 7. SeqEditEnv (실제 순차 편집 환경)

### 기존 로그 감사 (`phase2/seqenv/audit/summary.json`, `tiers_summary.json`)
| 수치 | 값 | 상태 |
|---|---|---|
| wav 파일 | **10,588** (step 5,122 / preserved 2,514 / 내부 2,952) | raw |
| 라우터 step 출력 = 전이 | **5,122** | raw |
| 일관 연결 / 강한 연결 | 4,528 / **2,172** (= trace 1,225 + bitwise만 947) | raw-recomputed |
| 강한 연결 ≥2단계 | 368 에피소드 / 85 clip / **RL-dev 31 clip** | doc-only (TRAJECTORY_AUDIT.md §3.2; summary.json 미저장). 단순화한 규칙으로 서버 episodes.jsonl 재계산 시 366–372 / 83–84 / 31–32 |
| 강한 연결 ≥3단계 | 99 / 26 / **RL-dev 9** | doc-only (재계산 90 / 19 / 8) |
| 등급 A/B/C/D (전체) | 38 / 1,193 / 926 / 2,965; **RL-dev A = 0**, B 372 | raw |
| 중간 오디오 점수 | 0개 | doc |

### 파일럿 (`phase2/seqenv/pilot/nodes_all.jsonl`, 재계수)
- 120 clip (multi-instruction 35, multi-round 35, multi-part 35, single 15), 노드 **735**, 실제 라우터 전이 **615**(시작 md5 615/615 일치), 분기점 **240**(출력이 다른 곳 218 = 91%), 깊이 2 clip **60**(smoke 15 + L2x 45), 재실행 S1r 15 clip. RL-dev 무작위, RL-test 미사용. (raw-recomputed)
- F4 judge 검증: 원본 재채점 vs 기록 identity r **0.896**, 평균 차 +0.24 (`results_gates_final.json`).

### G1–G5 (사전 등록 공식값, `results_gates_final.json`, raw)
| 게이트 | 값 [95% CI] | n | p_Holm | 기준 | 판정 |
|---|---|---:|---:|---|---|
| G1 수리 headroom | +2.23 [+0.41, +4.10] | 120 | 0.090 | ≥2.0, 하한>0, Holm<0.05 | 실패 |
| G2 clip별 최선 − STOP | +1.53 [−0.77, +3.88] (다른 clip 47%) | 120 | 0.38 | ≥1.0 | 실패 |
| G3 관측 CV 정책 − 고정 | −2.60 [−5.25, −0.01] | 120 | 0.17 | ≥0.5 | 실패 |
| G4 lookahead − greedy (상한) | +0.87 [−0.82, +2.69] (다른 clip 38%) | 60 | 0.38 | ≥0.5 | 실패 |
| G5 CV 정책 − initial-only | −2.60 [−5.33, −0.07] | 120 | 0.17 | ≥0.5 | 실패 |

**분석 담당(helper) 값과의 차이 — 확인 결과**(`figure_data/server_copies/seqenv_analysis_results/`):
- "G1 +0.87, G4 0.00"(FOUR_HOUR_SUMMARY §4, SUMMARY_SECTIONS 부록) = `tree_d1.json` gates. **max_depth = 1 트리**(S1.RR, S1.RV만; 깊이 2 노드 제외)로 계산. 2번째 결정이 없으므로 G4 lookahead = greedy → **0은 정의상 0**. G3/G5 −0.57은 S4 특징 one-step 지도 정책(공식은 ridge CV).
- "G1 +1.51 ~ +1.73" = `g1_all120.json`: **전 깊이** 노드 대상, v1 동점 처리 3가지(S1 우선 +1.51 [−0.31, +3.37] / 깊은 노드 우선 +1.66 / 동점 평균 +1.73). 60% clip에서 v1 최고가 동점.
- G4 +0.82 [−0.80, +2.61](다른 clip 35%) = `tree_d2.json`(깊이 2 60 clip 부분집합). 같은 파일 G1은 +4.49(60 clip 한정).
- 공식 +2.23은 `gates.py` 규칙(S1 포함 전 후손, 동점은 짧은 이름=S1 우선)으로 nodes_all.jsonl에서 **직접 재현함**(+2.2339). helper의 S1 우선 +1.51과의 차이는 helper 쪽 노드 점수 처리 차이로 보이며 원인 미확정. **어느 계산에서도 Holm 통과 없음 → 판정 동일.** 덱은 공식값 + 각주.

### 사후 탐색 재채점 (11/28 14:09–14:55, `results_rescore_exploratory.json`, exploratory, 판정 불변)
- 독립 judge 2 pass × 373 STOP 출력(S0, S1, S1.RR, S1.RV × 120 clip). 재채점 r 0.85–0.93; |Δ| 원본 4.3–5.1, 편집본 6.3–7.5.
- **G1′(깊이 1) +1.88 [+0.31, +3.55]**, **G2′ +2.55 [+0.80, +4.44]**(다른 clip 53%). RV vs RR 우열 pass 간 일치 62%.
- 3 pass 평균 RV−RR +1.48 [−1.00, +4.03]; |차| 10.57 → 9.23.

### 고정 정책 효용 (U = V(v23) − 5.09·라우터 분, `results_headroom_final.json` RQ6, raw)
| 정책 | μ=0 | μ=0.5μ* | μ=μ* | n |
|---|---:|---:|---:|---:|
| identity (S0) | 61.01 | **61.01** | 61.01 | 120 |
| initial-only (S1 STOP) | 65.66 | **61.32** | 56.98 | 120 |
| INIT→REPAIR_VERIFY→STOP | 65.90 | 60.07 | 54.24 | 120 |
| INIT→REROUTE→STOP | 63.72 | 56.57 | 49.41 | 120 |
| RV→RV / RR→RR (2단계) | 62.93 / 64.27 | 52.91 / 52.78 | 42.89 / 41.29 | 60 |
| 트리 oracle crossfit (**상한**) | 69.06 | 65.02 | 63.62 | 120 |
- **같은 120 clip, 같은 v23 평가**(2단계 경로만 60 clip). identity 61.01은 v23(표2·3) 기준이라 다수결 S0 평균 60.59와 다르다.
- 다수결 노드 평균(비용 미포함): S0 60.59, S1 66.54, S1.RR 63.31, S1.RV 67.10.
- 행동 효과: REPAIR_VERIFY@S1 ΔV +0.56 [−0.84, +1.98], no-op 70%; REROUTE@S1 ΔCR **−6.84 [−10.92, −2.85]**.
- helper 쪽 oracle 62.43은 깊이 1 트리 기준(공식 65.02는 깊이 2 포함).

### A/B/C 분해 (helper, exploratory, `tree_d1.json`/`tree_d2.json` gains; C′는 SUMMARY_SECTIONS 부록 = rl_d*.json에서 자동 생성)
| | 후속 1회 (120) | 후속 2회 (60) |
|---|---|---|
| A PA0 − P0 | +0.70 [−0.95, +2.62] | +0.22 [−1.88, +2.34] |
| A′ PA − P0 | −0.71 [−1.70, +0.36] | −1.02 [−2.66, +0.64] |
| B P3[S4] − P3[S1] | +0.37 [−1.64, +2.52] | +0.50 [−3.21, +3.67] |
| B′ P3[S4] − P2 | +0.25 [−1.37, +1.86] | +5.18 [+0.70, +9.90] |
| **C P5 − P4** | **−0.24 [−1.14, +0.52]** | **−1.61 [−3.83, +0.41]** |
| C′ REINFORCE(S1 시작) − P4 | +0.14 [−1.37, +1.70] | −0.51 [−3.46, +2.12] |
| C′ PPO(S1 시작) − P4 | −1.14 [−3.06, +0.84] | −1.23 [−4.45, +1.67] |
- RL 진단(fold seed 0, seed 3): REINFORCE(S0 시작) U 62.66 vs P4 61.11; 보상 셔플 대조 59.80 → 차이 −2.86(B1), B2 −0.09 (`rl_d*.json` conditions).

### 잡음 바닥
| 항목 | 값 | 출처 |
|---|---|---|
| 행동 차이 \|RV−RR\| (S1, 다수결) | **13.2** (n 120) | results_headroom_final.json RQ2 |
| 같은 설정 재실행 \|S1r−S1\| | **8.6** (다수결, n 15; 같은 출력 27%) / soft V로는 7.31 | headroom RQ2 / gates run_variance |
| judge 재채점 \|Δ\| (같은 오디오) | **9.8** (다수결, smoke 43, r 0.80) / soft 7.6 | results_judge_retest.json |
| 사후 재채점 \|Δ\| (soft) | 원본 4.3–5.1, 편집본 6.3–7.5 | results_rescore_exploratory.json |

## 8. 도구 단위 감사 (`phase2/toolrl/TOOL_LEVEL_ACTION_AUDIT.md`, `tool_time.txt`; 코드 읽기, doc)
- 편집 도구: DSP 14 + 숨은 DSP 2(move, swap) = **DSP 16개**, 모두 결정적·CPU·ms 단위(volume 단독 run 중앙값 0.01 s); 분리 3개(SAM, seed 고정 확률적), generative_edit(AuK), generate_sound(TTA), Read 5개.
- 라우터(V40L)가 LLM 인자를 덮어씀: |gain|<10 → ±10, 세기 미지정 시 ±15, speed ≥2/≤0.5, pitch ±7, Read 구간 없으면 전역 → 세기·구간은 규칙이 고름.
- 파일럿 615 trace 편집 호출 908회 중 759회(83.6%)가 GPU 서비스 도구. separate 141회 중 63회 무변화.
- NEW_MDP_CANDIDATES.md / RESEARCH_PIVOT_PLAN.md / ACTION_HEADROOM_PILOT.md: 이후 최종본이 로컬 `phase2/toolrl/`에 생겼다. 원래 덱(슬라이드 34)과 Final 덱(본문 슬라이드 30 향후 연구, 부록 A17)은 이 **문서 값**만 쓴다: 6 clip·트리 3개 CPU 대리 지표 파일럿(greedy = 전수 DP가 3트리 중 2), 기존 726 노드에서 대리–judge 상관(IF 대리 ρ ≤ 0.27, CLAP–IF 0.15). 모두 **CPU 대리 지표이며 IF/CR/EMR이 아니다**. 원 raw json은 이번 검증에서 재계산하지 않았다(doc-only).

## 9. 문서 간 충돌과 해결

| # | 충돌 | 해결 |
|---|---|---|
| 1 | 비용 R² "0.40"(PPO RESULT §8.4) vs "0.28"(SEQUENTIAL A5) | 0.40 = trim 적합 표본 안 R²(mu_star.json), 0.28 = 실측 wall 대비 검증 R²(a5_cost.json). 둘 다 표기, 의미 구분 |
| 2 | REINFORCE μ=0 학습 전 대비 "+2.28"(INTEGRATED) vs "+2.38" | +2.28 = 확률 표집 초기값 대비, +2.38 = greedy 초기값 대비. μ=0.5의 +3.68은 greedy 기준 → 덱은 greedy로 통일(+2.38) |
| 3 | 셔플 대조 정의가 알고리즘마다 다름 | REINFORCE = 선택 설정 그대로; PPO = 고정 HP 정상 62.39 vs 셔플 60.66; DDQN = seed 단위 Welch 구간(clip별 기록 없음). 그림 각주에 명시 |
| 4 | REINFORCE − E15 CI [0.68, 1.99](RESULT) vs [0.70, 1.99](SEQUENTIAL C1) | 같은 데이터 다른 bootstrap 난수. 원 RESULT 값 사용 |
| 5 | G1 +2.23(공식) vs +0.87 / +1.51–1.73(helper), G4 +0.87 vs 0.00 / +0.82 | §7 참조: 트리 깊이·노드 집합·동점 규칙 차이. 공식값 사용 + 각주 |
| 6 | 트리 oracle 65.02(gates.py) vs 62.43(helper) | 깊이 2 포함 vs 깊이 1 트리 |
| 7 | 재실행 \|차\| 8.6 vs 7.31 | 다수결 V vs soft V. 덱 8.6(다수결), 각주 |
| 8 | identity 61.01(파일럿 표) vs S0 60.59 | v23 평가 vs 다수결. 같은 120 clip |
| 9 | smoke-15 초안(13:46, "항상 원본 59.81 > P0 52.00") | **폐기**. 120 clip 최종판(14:01–14:06) 수치만 사용 |
| 10 | E15 IF/CR 40.56/83.56(build_report) vs 41.64/83.63 | 1,686 전체 vs RL-dev 1,347. 덱은 1,347 값 |
| 11 | "GRPO식 그룹 baseline" 명칭 | 구현은 LOO 평균, std 정규화 없음 = **RLOO**. 덱 표기 "GRPO식 그룹 기준선(LOO, =RLOO)" |
| 12 | DDQN 손실 MSE(강의/docstring) | 구현은 **Huber** + grad clip 10 |
| 13 | MDP_FORMULATION의 μ* ≈ 0.066(wall 추정) | 동결값 **0.10186/분**(tool 모형), wall 기준 0.0824 |
| 14 | 강한 연결 체인 수(85/31, 26/9) | summary.json에 없음 → doc 값 사용, 재계산은 ±1–7 에피소드 차이(규칙 단순화) |
| 15 | PPO w0.6(Task 5) | 로컬 학습(torch 2.11) — 서버 phase-1 PPO와 환경 다름, 탐색적 |
| 16 | 상태 실험 Φ 제거 효과 −0.30 | 로컬 재현 +0.02로 재현 안 됨(STATE §2.7) → 확정 주장 금지 |

## 10. 그림 (figures/, PNG 200 dpi + SVG; `scripts/generate_figures.py`는 figure_data/*.json만 읽음)

fig01_dataset_categories · fig04a_algorithms_Jmu · fig04b_algorithms_J_mu05 · fig04c_algorithms_J_mu0 · fig05a_learning_curves_mu05 · fig05b_learning_curves_mu0 · fig06_learning_vs_init_and_shuffle · fig07_learning_levels · fig08_quality_cost_pareto · fig09_if_cr_emr · fig10_prestop_decomposition · fig11_reward_weight_tradeoff · fig12_state_ablation · fig13_training_size · fig14_train_val_gap · fig15_budget_B · fig16_branching_tree_example · fig17_gates_forest · fig18_sequential_gain_ABC · fig19_noise_floor.

- 색: navy 1F3A5F(제목·강조), blue 2E6FBF(RL), teal 1A9E8F(CI > 0), gray 8C8C8C(비RL·CI가 0 포함), amber E0A030(사후/한계), red C0504D(CI < 0·실패·기준선). 지정 팔레트는 색약 검사에서 teal↔gray가 구분이 약하므로(ΔE 1.9 deutan) 모든 그림에 숫자 직접 표기·마커 모양(원/사각)·빗금을 함께 썼다.
- 막대그래프는 0에서 시작. 점·선 그림(J ≈ 60–63)만 데이터 범위 축을 쓰고 캡션에 시작값을 적었다. 비RL 기준선은 결정적이라 CI 없음.
- fig16 clip(69e898013a…, multi-part, "Swap the order of the two human voices")은 깊이 2 clip 60개 중 'S1−S0'와 '최선 후손−S1'이 둘 다 중앙값에 가장 가까운 clip을 규칙으로 골랐다(백분위 0.55, 0.47). 같은 출력 오디오(f900f4d7)가 다른 채점 묶음에서 V 58.3 / 75.0을 받은 사례가 이 트리에 있다 — judge 잡음의 실제 예로 캡션에 명시.
- 요청 목록 중 만들지 못한 그림: 없음. fig05의 REINFORCE 곡선 뒤쪽은 조기 종료로 남은 run만 평균(마지막 점 n = 17/25, 캡션 명시). 기존 결과 폴더 그림(algos/*/figures, phase2/*/figs)은 스타일·폰트가 달라 재사용하지 않고 같은 데이터로 다시 그렸다.


## 덱 감사 대응 추가 값 (2026-11-28, `figure_data/audit_extra.json`, `figure_data/hp_grid.json`, 원 파일 직접 추출)

| 값 | 출처 | 상태 |
|---|---|---|
| REINFORCE − PPO (μ=0.5μ*, B=3) +0.40 [+0.15, +0.66], p 0.0014 (탐색적, 비조정) | phase2/sequential/results/c1_main.md L63 | doc (자동 생성 표) |
| μ-sweep REINFORCE − DP plug-in: 0.1μ* +0.32, 0.25μ* +0.98, 0.5μ* +1.13, 0.75μ* +0.58, 1.0μ* +0.25 [−0.20, +0.70], 1.5μ* −0.37 [−0.79, +0.06] | aecrl/algos/reinforce/RESULT_TABLES.md (Pareto) | doc-CI |
| DP plug-in B=1 Jμ 62.61 | fig15_budget.json ← c2_horizon.json | raw |
| 잘못된 사전 정지(상태별): full 19.4, TA_clap 19.0, TA_dsp 20.7, TA_all 21.3, TA_nophi 23.0, A_only 27.4 | phase2/state/results/prestop_state.json | raw |
| DDQN − identity +0.48 [−0.17, +1.13]; best − final −0.50 [−0.80, −0.21]; final OOF 61.07; inner_val 선택 61.63 | aecrl/algos/ddqn/results.json main_B3_mu0.50 | raw |
| plugin_ridge(Track A, μ=0) J 62.88 | aecrl/runs/baselines/oof_baselines.json | raw |
| naive offline DQN − π_β: wide +0.05 [−0.43, +0.53], narrow −1.30 [−1.91, −0.70] | aecrl/algos/X6_offline/summary.json | raw |
| HP 격자 OOF Jμ (PPO 9, REINFORCE 9, DDQN 6 설정) | hp_grid.json ← ppo results_summary.json per_setting.P1.hp, ddqn results.json hp_table, RESULT_TABLES.md | raw / doc |
| Jμ 이득 분해(vs E15): REINFORCE +1.33 = 품질 +0.72 + 비용 +0.61, PPO +0.93 = 품질 +0.19 + 비용 +0.74 | p1.* J·cost × μ_pts 5.09 | 파생 |
| paired MDE ≈ 1.1 (Jμ, sd_diff 0.39) / ≈ 0.7 (J, P2 CI 반폭) | noise.json e_eval_sample | 파생 |

## 부록: Final 덱(2026-11-30) 추가 확인
- 잘못된 사전 정지 실제 사례(Final 슬라이드 23): `presentation/scripts/extract_prestop_example.py` → `figure_data/prestop_example.json`. 고정 규칙(REINFORCE seed 0, C2b 291 clip 중 IF 이득이 중앙값 1/3에 가장 가까운 clip, 동률은 작은 행). 결과 행 1, id 69e897fbf1844435bec75ece, E15 arm, IF 1/3→2/3, CR 1→1, EM 0. 지시문은 `aecrl/data/table.npz` `texts[1]`에서 id 일치를 assert한 뒤 기록(공개 벤치마크 MMAE 지시문). clip J 66.7 vs 83.3, E15 추정 비용 0.274분.
- 전처리 적합 범위: `build_fold(fit_split="outer_train")`이 TF-IDF·SVD·표준화·보상 정규화 상수를 outer_train 전체(inner_val 포함)에서 적합 → HP 선택은 엄밀한 nested CV가 아님. Final 슬라이드 5에 명시.

## RL-test 300 1회 평가 (덱 5·26·27·61·63장, README §3)

출처: `aecrl/runs/final/test_results.json`, `FINAL_TEST.md` (2026-12-07 17:32:44, FREEZE.json sha1 897823128cce, n = 300). 등급: raw.

| 항목 | 값 |
|---|---|
| 선택 설정 | REINFORCE μ0.5 lr1e-3·M1, μ0 lr1e-3·M8; PPO μ0.5 eps0.3·c2 0.05, μ0 eps0.3·c2 0.01 |
| μ = 0.5μ* J / J_μ / 비용 / 사전 정지 / 오판 비율 | REINFORCE 62.35 / 61.73 / 0.123 / 42.7% / 48.3%; PPO 61.98 / 61.41 / 0.110 / 48.4% / 49.5% |
| 기준선 J / J_μ | identity 60.04/60.04; E15 60.80/59.47; rule_cascade 61.20/59.87; prestop_x+E15 61.94/60.99; dp_plugin 62.97/61.20 |
| REINFORCE − E15 / rule_cascade / prestop / DP (J_μ, Holm 4) | +2.26 [+0.68, +3.98] .009 / +1.86 [+0.66, +3.20] .008 / +0.74 [−0.42, +2.03] .42 / +0.52 [−0.28, +1.36] .42 |
| REINFORCE − E15 품질 J / 실측 시간 + 고정비 | +1.55 [−0.02, +3.27] p .054 / +1.28 [−0.30, +3.02] p .12 |
| P1 PPO − DP (J_μ, 동등 ±1) / P2 PPO − E15 (J, μ = 0) | +0.21 [−0.78, +1.20] Holm .67, 동등 아님 / +1.22 [−0.02, +2.61] Holm .11 |
