# SLIDE_EVIDENCE_MAP — 주장 ↔ 근거 대응표 (최종, 슬라이드 번호 포함)

- 기준: VERIFIED_NUMBERS.md, `figure_data/numbers.json`(키 = 마지막 열 괄호). 상태: raw / raw-recomputed / doc-CI / doc-only / exploratory (정의는 VERIFIED_NUMBERS.md 머리말).
- 공통 설정 약어: **OOF** = RL-dev 바깥 5-fold OOF n = 1,347, 공식 sample macro ×100, B = 3, K = 3, seed 0–4. **P1** = OOF + μ = 0.5μ*. **P2** = OOF + μ = 0. **SEQ** = SeqEditEnv 파일럿 RL-dev 무작위 120 clip, μ = 0.5μ*, v1 선택 → v23 평가.
- RL-test 300은 한 번도 평가하지 않았다: 모든 덱 수치 옆에 "dev(OOF) 결과 · Final held-out evaluation pending".

| Slide | Claim | Metric | Dataset / n / split / seeds | Source file | Verification status |
|---|---|---|---|---|---|
| 4, 5 | 데이터: eval1686 − 겹침 39 = pool 1,647 → RL-dev 1,347 / RL-test 300 봉인 | clip 수 | splits seed 20261127 | aecrl/data/splits.json (data.*) | raw |
| 1, 4, 5, A12, A14 | RL-test는 평가하지 않았다 (Final held-out evaluation pending) | FREEZE.json·test_once.json 부재 | 서버 ~/aecrl find | splits.json note + server find (data.rl_test_status) | raw |
| 5 | 같은 입력 wav는 한 분할에만 (137 그룹, 370 clip) | md5 그룹 | eval1686 | splits.json groups (data.md5_groups) | raw-recomputed |
| 5 | 5 outer fold, inner 80/20 (861–863 / 216–217) | fold 크기 | RL-dev | splits.json folds (data.fold_sizes) | raw |
| 4, A2 | RL-dev 범주 분포 (그림 fig01) | complexity/modality/granularity 개수 | RL-dev 1,347 | table.npz meta_*, dataset_granularity_server.json | raw-recomputed |
| 6 | 손익분기 비용 μ* = 0.10186/분, 주 설정 μ = 0.5μ* | μ | RL-dev, E15 vs identity | aecrl/data/mu_star.json (metric.mu_star) | raw |
| 22, A9 | 비용 모형: NNLS 적합 R² 0.40, 실측 wall 대비 0.28 | R² | RL-dev (clip, arm) 3,815 trim / 4,041 | mu_star.json r2; a5_cost.json fit.r2_all (cost.*) | raw |
| 21 | REINFORCE가 E15보다 비용 반영 점수에서 높다 +1.33 [+0.68, +1.99] | ΔJ_μ | P1 | server_copies/reinforce_results/main.json (stat.REINFORCE_minus_E15) | raw |
| 21 | PPO도 E15보다 높다 +0.93 [+0.21, +1.67] | ΔJ_μ | P1 | aecrl/algos/ppo/results_summary.json (stat.PPO_minus_E15) | raw |
| 21, A6 | REINFORCE J_μ 62.69 [62.35, 63.04], J 63.36, 비용 0.130분, 사전정지 41.0%, identity 46.1% | J_μ, J, cost, 비율 | P1 | main.json mu0.50.summary (p1.REINFORCE) | raw |
| 21, A6 | PPO J_μ 62.29 [62.14, 62.44], J 62.82, 비용 0.105분, 사전정지 50.6%, identity 54.4% | 〃 | P1 | results_summary.json + 25 run test_best (p1.PPO) | raw / raw-recomputed |
| 16, 21, A5, A6 | CQL 61.77, BC 61.72, DDQN 60.57, offline DQN 60.16 — E15 대비 개선 없음 | J_μ, ΔJ_μ | P1 | X6_offline/summary.json; ddqn/results.json (p1.*) | raw |
| 16, 21, A6 | 비RL: rule_cascade 61.81, prestop 61.74, DP 61.57, E15 61.36, identity 60.09, random 58.81 | J_μ | P1 | runs/baselines/oof_baselines.json (p1.*) | raw |
| 21 | REINFORCE는 rule_cascade(+0.88 [+0.30, +1.47])·prestop(+0.95)·DP(+1.13)도 넘는다 | ΔJ_μ | P1 | main.json cmp (stat.REINFORCE_minus_*) | raw |
| 22 | 비용 절감 REINFORCE −48%, PPO −58% (0.130 / 0.105 vs 0.250분) | 비용 | P1 | 파생 (cost.reduction) | raw (파생) |
| 21, A6, A12 | 품질만(μ=0)으로는 어떤 RL도 E15와 구분 안 됨; PPO 63.12, +0.48 [+0.00, +0.97], Holm p 0.099 | J, ΔJ | P2 | results_summary.json, main.json, linucb summary, ddqn (p2.*) | raw |
| 21, A12 | 사전 지정 P1: PPO − DP +0.72, 90% CI [+0.31, +1.13] → 동등성 판정 실패 | ΔJ_μ, TOST | P1 | results_summary.json summary.P1 (stat.PPO_P1_prereg_vs_DP) | raw |
| 20 | 학습이 일어났다: REINFORCE 학습 전 대비 +3.68 [+3.06, +4.31], 셔플 대비 +2.09 [+1.58, +2.61] | ΔJ_μ | P1 | main.json init_greedy; RESULT_TABLES.md; server runs/shuffle (learn.REINFORCE.mu0.5) | doc-CI (점추정 raw) |
| 20 | PPO 학습 전 대비 +3.06 [+2.53, +3.61], 셔플 대비 +1.73 [+1.25, +2.23] (셔플은 고정 HP ε0.2·c2 0.01 기준) | ΔJ_μ | P1 | results_summary.json comp (learn.PPO.mu0.5) | raw |
| 20, A3 | DDQN 학습 전 대비 +1.20 [+0.71, +1.70], 셔플 대비 +1.03(점추정) | ΔJ_μ | P1 | ddqn/results.json (learn.Double DQN.mu0.5) | raw |
| 19 | 학습 곡선: inner-val J_μ 상승, train > val (fig05) | J_μ vs step | 선택 설정 25 run | server runs/*/curves.json.gz, curve.json → curves_raw.json | raw |
| 19 | PPO 200k step: train 67.64 vs val 62.24 — 조기 종료 필요 | J | P2, ε0.2 c2 0.01, 2 seed | results_summary.json diag_200k (curve.PPO_200k_last) | raw |
| 22, 23 | 이득은 "언제 실행하지 않을지"에서 온다: 사전정지 41–51% | prestop | P1 | p1.REINFORCE/PPO | raw |
| 23 | 사전정지의 절반이 틀렸다: false-prestop|prestop 47.2% / 48.7% | 비율 | P1, 5 seed | phase2/reward/results/a4_identity.json (A4.rates) | raw |
| 23 | false prestop(전체 대비) 19.4% / 24.7%; IF 손실 −4.47 중 −3.72가 사전정지 | %, ΔIF | P1 | a4_identity.json (A4.attrib) | raw |
| 24, A7 | w를 올리면 IF↔CR만 교환; w=0.6: IF 39.87, CR 85.96, EMR 7.32, J 62.91, J_μ 61.91 | IF/CR/EMR/J | P1, REINFORCE G4, 5 seed | phase2/reward/results/A1_own.json (A1.*) | raw (exploratory) |
| 24 | w0.6 − E15: ΔJ_μ +0.55 [+0.19, +0.92], ΔIF −1.78 | Δ | P1 | A1_own.json comparisons (A1.w0.6_vs_E15) | raw (exploratory) |
| 24, A7 | 어떤 (w, μ)도 IF에서 E15(41.64)를 넘지 못함 | IF | OOF, 20 설정 | A1_own.json (A1.grid) | raw (exploratory) |
| 24 (노트) | PPO w0.6: ΔJ +0.08 [−0.37, +0.53], IF +3.21 (로컬 학습) | Δ | P1 | phase2/reward/results/P5_cmp.json (P5.*) | raw (exploratory) |
| 24, A7 | EM 보상(A2)으로도 EMR은 E15를 못 넘는다; 오라클 EMR 14.11 vs 7.65; AUC 0.54 | EMR, AUC | OOF | A2_own.json, a2_headroom.json (A2.*) | raw (exploratory) |
| 24, A7 | CMDP(A3)는 Pareto를 개선하지 않는다 | IF/CR/J_μ | P1, 5 seed | A3.json (A3.configs) | raw (exploratory) |
| 25, A8 | 상태 변형 중 full을 이긴 것 없음 (−0.21 ~ −0.68; Φ만 −2.23) | ΔJ_μ vs full | P1, 5 seed | phase2/state/results/state_summary.json (B.states) | raw (exploratory) |
| 25 | 오디오를 넣어도 false prestop 그대로: P0 47.2% vs P1 48.2% | 비율 | P1 | prestop_state.json (B.prestop_P0_P1) | raw (exploratory) |
| 26 | 강한 비순차 기준선 대비: REINFORCE − direct_mlp +0.39 [+0.10, +0.69], PPO −0.01 [−0.36, +0.33] | Δ_seq | P1 | phase2/sequential/results/c1_main.json (C1.*) | raw |
| 26 | 2번째 CALL 0–0.3%, open-loop 절단 Δ_adapt +0.01 [−0.15, +0.18] | 비율, ΔJ_μ | OOF, μ=0.5, B=1–3 | c2_horizon.json (C2.rl) | raw |
| 26 | 예산 B: REINFORCE B3−B1 +0.15 [−0.05, +0.35]; DP −1.04 [−1.42, −0.67] | ΔJ_μ | OOF | c2_horizon.json (C2.budget) | raw |
| 27 | arm 다양성: headroom naive 9.28 → crossfit 3.59; 3 arm 2.22 ≈ 재실행 2.18 | J | RL-dev 1,347 | c3_diversity.json (C3.headroom) | raw |
| 21, 22, A9 | 분류기 공유 비용 포함 시 REINFORCE − E15 +0.41 [−0.22, +1.08] (유의 아님) | ΔJ_μ | P1, wall 비용 | a5_cost.json (stat.REINFORCE_minus_E15_with_shared_cost) | raw |
| 27 | 데이터 크기: 10% −1.14 [−1.67, −0.62], 75% −0.16 (n.s.); 격차 5.57 → 1.21 | ΔJ_μ, gap | P1, D1 | generalization/results/summary.json (D1) | raw |
| 27 | 용량: 격차 1.06–1.28로 일정, 선형 −1.21 | gap, ΔJ_μ | P1, D2 | summary.json (D2) | raw |
| 27 | 정규화로 개선 없음 (wd 1e-2 −2.46) | ΔJ_μ | P1, D3 | summary.json (D3) | raw |
| A10 | 잡음: 설정 간 차이 SD ≈ 0.5 J → ±1 J가 경계선 | SD | P1, D4 | noise.json (D4.noise) | raw (합산은 doc) |
| 28 | 기존 로그 10,588 wav, 전이 5,122, 강한 연결 2,172 | 개수 | newarch outputs | seqenv/audit/summary.json (audit.*) | raw |
| 28 | 원 입력부터 2단계 이상 강한 연결: RL-dev 31 clip, 3단계 9 | clip 수 | 〃 | TRAJECTORY_AUDIT.md §3.2 (audit.strong_chains) | doc-only (재계산 ±1) |
| 28 | RL-dev에 연결+인자+보상(A등급) 전이 0 → 기존 로그로 RL 불가 | 등급 | 〃 | audit/tiers_summary.json (audit.tiers) | raw |
| 30 | 파일럿: 120 clip, 735 노드, 615 전이, 240 분기점(91% 출력 다름), 깊이 2 60 clip | 개수 | SEQ | pilot/nodes_all.jsonl (pilot.counts) | raw-recomputed |
| 30 (노트) | judge 검증 F4 통과: r 0.896, 평균 차 +0.24 | r | SEQ 120 | results_gates_final.json (gate.F4) | raw |
| 30 | 실제 분기 트리 예시 (fig16) | V/IF/CR per node | SEQ 1 clip (중앙값 규칙으로 선택) | nodes_all.jsonl (pilot.example_tree_clip) | raw |
| 31 | 사전 등록 G1–G5 모두 실패 (G1 +2.23 Holm 0.09, G2 +1.53, G3 −2.60, G4 +0.87, G5 −2.60) | Δ J점 | SEQ (G4 60) | results_gates_final.json (gate.official) | raw |
| 31 | (각주) 분석 담당 계산 G1 +0.87(깊이 1)/+1.51–1.73(전 깊이), G4 0(깊이 1)/+0.82(깊이 2) — 판정 동일 | Δ | SEQ | server_copies/seqenv_analysis_results (gate.helper_*) | raw (alternative) |
| 31 | (사후) 독립 재채점: G1′ +1.88 [+0.31, +3.55], G2′ +2.55 [+0.80, +4.44] — 판정 불변 | Δ | SEQ, 373 출력 × 2 pass | results_rescore_exploratory.json (gate.exploratory_rescore) | raw (exploratory) |
| A11 | 고정 정책: identity 61.01, initial-only 61.32, INIT→RV 60.07, INIT→RR 56.57, 2단계 52.8–52.9, oracle 65.02(상한) | U | SEQ, 같은 120 clip(2단계 60) | results_headroom_final.json RQ6 (pilot.fixed_policies) | raw |
| 30, A11 | 수리 행동: RV no-op 70%·ΔV +0.56; RR ΔCR −6.84 [−10.92, −2.85] | ΔV, ΔCR | SEQ 120 | results_headroom_final.json edges (pilot.edges) | raw |
| 32 | 순차 계획 이득 C = P5 − P4: −0.24 [−1.14, +0.52] (1회), −1.61 [−3.83, +0.41] (2회) | ΔU | SEQ 120 / 60 | tree_d1/d2.json gains (abc.*) | raw (exploratory) |
| 32 | 캐시 트리 RL: REINFORCE(편집 강제) − greedy +0.14, PPO −1.14 (1회) | ΔU | SEQ, fold seed 0, 3 seed | SUMMARY_SECTIONS 부록 ← rl_d1.json (abc.Cprime_RL) | doc (자동 생성) |
| 32, A10 | 잡음 바닥: 행동 차 13.2 ≈ 재실행 8.6 ≈ judge 재채점 9.8 | 평균 |차| | SEQ | headroom RQ2, judge_retest (noise.*) | raw |
| A10 (노트) | (사후) 3 pass 평균해도 |RV−RR| 10.6 → 9.2 → 결과 차이는 주로 편집 결과 변동 | |차| | SEQ 120 | results_rescore_exploratory.json | raw (exploratory) |
| 34 | 도구 감사: DSP 16개 결정적·CPU·ms, SAM seed 고정 확률적, 라우터가 세기·구간을 덮어씀 | 코드 | newarch 코드, pilot 615 trace | phase2/toolrl/TOOL_LEVEL_ACTION_AUDIT.md, tool_time.txt | doc (코드 인용) |
| 34 | 다음 MDP 후보 / 연구 전환 계획 | — | — | phase2/toolrl/NEW_MDP_CANDIDATES.md, RESEARCH_PIVOT_PLAN.md, ACTION_HEADROOM_PILOT.md | doc (계획 단계, CPU 대리 지표; 결과 주장 아님) |

## 그림 ↔ 근거

| 그림 (figures/) | 데이터 (figure_data/) | 주장 |
|---|---|---|
| fig01_dataset_categories | fig01_dataset.json | RL-dev 구성 |
| fig04a_algorithms_Jmu / fig04b_algorithms_J_mu05 / fig04c_algorithms_J_mu0 | fig04_algorithms.json | 알고리즘 비교 (J_μ, J) |
| fig05a/b_learning_curves_mu05/mu0 | fig05_curves.json (← curves_raw.json) | 실제 학습 곡선 |
| fig06_learning_vs_init_and_shuffle, fig07_learning_levels | fig06_learning_evidence.json | 학습 전/셔플 대조 |
| fig08_quality_cost_pareto | fig08_pareto.json | 품질–비용 |
| fig09_if_cr_emr | fig09_if_cr_emr.json | IF/CR/EMR 교환 |
| fig10_prestop_decomposition | fig10_prestop.json | false prestop |
| fig11_reward_weight_tradeoff | fig11_reward_weight.json | w 격자 |
| fig12_state_ablation | fig12_state.json | 상태 실험 |
| fig13_training_size | fig13_datasize.json | 데이터 크기 |
| fig14_train_val_gap | fig14_gap.json + fig05_curves.json | 과적합 격차 |
| fig15_budget_B | fig15_budget.json | 예산 B |
| fig16_branching_tree_example | fig16_tree.json | 실제 트리 |
| fig17_gates_forest | fig17_gates.json | G1–G5 |
| fig18_sequential_gain_ABC | fig18_abc.json, fig18_cprime.json | A/B/C 분해 |
| fig19_noise_floor | fig19_noise.json | 잡음 바닥 |


- 슬라이드 번호 = 본 덱 `Reinforcement_Learning_Project.pptx` 기준(본문 1–36, 부록 37 구분 + A1–A14 = 38–51; 감사 대응판). Compact 덱 번호는 DECK_OUTLINE.md 참조. "(노트)" = 슬라이드 본문이 아니라 Speaker Notes에만 쓴 근거.
- 빌더가 덱에서 바로잡은 표기: PPO 잘못된 사전 정지 = 24.6%(24.647, 반올림; 초안의 24.7% 아님). PPO 200k 진단은 평균 검증 곡선 최고점 P2 ≈29k, P1 ≈66k step(fig05_curves.json). REINFORCE vs PPO 우열은 주장하지 않음.

## 덱 추가 항목 (초안에 없던 주장)

| Slide | Claim | Metric | Dataset / n / split / seeds | Source file | Verification status |
|---|---|---|---|---|---|
| 2 | 편집은 IF↑ CR↓: E15 41.64/83.63 vs identity 26.35/93.83 | IF, CR | OOF | oof_baselines.json (p1.E15, p1.identity) | raw |
| 6 | 분해 보상 평균 = 공식 J (오차 < 1e−12) | assert | 1,686 × 9 arm | MATH_AND_IMPLEMENTATION.md §2.1, data/build_report.md | doc (assert) |
| 7 | arm 평균 비용 E15 0.250 / E12 0.336 / E13 0.298분 | 분 | RL-dev | data/mu_star.json (cost.mean_min_dev) | raw |
| 10 | 관측 149 = 54 + 3 + 90 + 2 | 차원 | — | rl/featurize.py L63–71 | code |
| 13–15 | DDQN·REINFORCE·PPO 구현 세부(Huber, RLOO, λ-return 등) | — | — | MATH_AND_IMPLEMENTATION.md §3–5, docs/CODE_PROVENANCE.md | code |
| 16 | LinUCB/LinTS μ=0 J: full 62.69, TS-bandit 62.40, UCB-bandit 62.08 | J | P2 | linucb summary (p2.*) | raw |
| 16, A5 | narrow 로그에서 naive DQN이 행동정책보다 −1.30 | ΔJ_μ | P1 | INTEGRATED_RESULTS.md §5 | doc |
| 17 | 최소 검출 효과 ≈ 1.5 J | MDE | OOF | INTEGRATED_RESULTS.md §7 | doc |
| 23 | IF 변화 −4.47 중 사전 정지 −3.72; CR +5.92 | ΔIF, ΔCR | P1 | a4_identity.json (A4.attrib) | raw |
| 24 | CMDP 평균 제약 29/30 충족, clip별 69–74% | 비율 | P1 | phase2/reward/REWARD_EXPERIMENTS.md L180–195 | doc |
| 25 | full 62.69, init 62.24, T 61.63, P 60.47; 잘못된 사전 정지 19.4 → 21.3(텍스트+오디오) → 27.4(오디오만) | J_μ, % | P1 | state_summary.json, prestop_state.json | raw (exploratory) |
| 27 | D1 추세: 2배당 +0.33 J (외삽 가설) | J | P1 | GENERALIZATION_EXPERIMENTS.md L72 | doc (가설) |
| 31 | PREREG_GATES.md sha256 fa6027ea…, 2026-11-28 11:55:47 KST | 해시 | — | phase2/seqenv/PREREG_GATES.sha256 | raw |
| 34 | DSP 16 결정적·CPU, 편집 호출 908 중 GPU 도구 759 (83.6%) | 개수 | pilot 615 trace | TOOL_LEVEL_ACTION_AUDIT.md §0, §5 | doc (코드) |
| 34 | 6 clip CPU 파일럿: 트리 3개 중 2개 greedy = 전수 DP; IF 대리 ρ ≤ 0.27, CLAP–IF 0.15 (726 노드); 후보 D 게이트 V0–V4 | ρ, 개수 | CPU 대리 (IF/CR/EMR 아님) | ACTION_HEADROOM_PILOT.md, RESEARCH_PIVOT_PLAN.md L24–46, NEW_MDP_CANDIDATES.md | doc (중간, 계획) |
| A9 | NNLS 단가 read 1.50, SAM 10.03, AuK 6.70, DSP 1.80, LLM 0 s; Kendall τ 0.85/0.97/0.79 | s, τ | RL-dev | mu_star.json, a5_cost.json | raw |
| A10 | clip별 sd judge 6.17 / 전체 12.47, 재실행 시 점수 변하는 clip 70% | sd | RL-dev | noise.json (D4.noise) | raw |


## 감사 대응으로 추가된 주장

| Slide | Claim | Metric | Dataset / n / split / seeds | Source file | Verification status |
|---|---|---|---|---|---|
| 18 | HP 비교: REINFORCE lr 1e-4→1e-3 약 +2.6, G 차이 ≤0.1; PPO ε×c₂ 62.06–62.51; DDQN lr×sync 60.31–60.86 | OOF Jμ (설정별) | P1, 5 seed × 5 fold | figure_data/hp_grid.json ← ppo results_summary.json, ddqn results.json, reinforce RESULT_TABLES.md | raw / doc |
| 21 | REINFORCE − E15 Holm p 0.0014, PPO − E15 Holm p 0.069 | p_Holm | P1 | phase2/sequential/results/c1_main.md | doc (자동 생성) |
| 21 | P1은 동등성 검정(TOST p 0.1385, 실패), P2 이중 bootstrap [−0.05, +1.03] | p, CI | P1/P2 | ppo results_summary.json summary.P1/P2, RESULT.md L112–115 | raw |
| 21 | DP plug-in B=1 Jμ 62.61 (최선 B 기준선) | Jμ | OOF, B=1 | fig15_budget.json ← c2_horizon.json | raw |
| 22 | μ-sweep REINFORCE − DP: μ* +0.25 [−0.20, +0.70], 1.5μ* −0.37 [−0.79, +0.06] | ΔJμ | OOF, seed 3 | reinforce RESULT_TABLES.md Pareto | doc-CI |
| 23 | Jμ 이득 분해: REINFORCE 품질 +0.72 + 비용 +0.61; PPO +0.19 + +0.74 | J, 비용×μ_pts | P1 | p1.* (파생) | 파생 |
| 21 (노트), 14 (노트) | REINFORCE − PPO +0.40 [+0.15, +0.66] (μ=0.5μ*, 탐색적) — 우열 주장은 하지 않음(μ=0에서 역전) | ΔJμ | P1 | c1_main.md L63 | doc |
| 25 | 잘못된 사전 정지 TA_clap 19.0, TA_dsp 20.7 포함 | % | P1 | prestop_state.json | raw |
| 16 | plugin_ridge(Track A) J 62.88; naive DQN − π_β wide +0.05, narrow −1.30 | J, ΔJμ | P2 / P1 | oof_baselines.json, X6 summary.json | raw |
| A3 | DDQN − identity +0.48 [−0.17, +1.13]; best − final −0.50 [−0.80, −0.21] | ΔJμ | P1 | ddqn results.json | raw |
| 17, A12 | paired MDE ≈ 1.1 (Jμ) / 0.7 (J); 선택 점수 − OOF −0.1 ~ +1.1 (DDQN +1.06) | — | OOF | noise.json; ddqn/reinforce/ppo 결과 | 파생 |
| 31, 32 | 사후 재채점 G2′ +2.55 [+0.80, +4.44]가 G2 수치 기준 충족, judge 잡음 설명 대체로 기각 | Δ | SEQ 120 | GATE_FINAL_RESULTS.md §7, FAILURE_ANALYSIS_V3.md §5 | raw (exploratory) |
| 32 | 캐시 트리 재생 RL S0 시작판 REINFORCE +1.30 [−0.68, +3.34], PPO −0.18 | ΔU | SEQ, fold seed 0, 3 seed | SUMMARY_SECTIONS.md | doc |


---

# Final 덱 (`Reinforcement_Learning_Project_Final.pptx`, 62장, 2026-11-30 Active Editing 반영 빌드, 2026-12-07 A20 추가)

위의 표는 원본 51장 덱 기준이다. 아래는 Final 번호 기준이다. 슬라이드 하단에는 짧은 출처만 있고, 파일 경로·JSON 키·해시는 각 슬라이드 노트의 "근거:" 줄과 이 표에 있다.

| # | 제목 | 근거 파일 |
|---|---|---|
| 1 | Reinforcement Learning Project | — |
| 2 | 연구 배경 | aecrl/runs/baselines/oof_baselines.json (B3_mu0.50: E15, identity). |
| 3 | 연구 목적 및 연구 질문 | 과제 안내문 p.4–6 (HANDOUT_REQUIREMENTS.md) |
| 4 | 데이터셋 | aecrl/data/table.npz(texts, meta_*), splits.json; 지시문 예는 table 행 1(id 69e897fbf1844435bec75ece). |
| 5 | 데이터 전처리 및 분할 | aecrl/data/splits.json, splits_report.md; rl/evaluate.py L75–82(build_fold, fit_split="outer_train"); aecrl/algos/reinforce/run_job.py L77. |
| 6 | 기존 Audio Editing Agent | aecrl/runs/baselines/oof_baselines.json(B3_mu0.00: E12 60.48, E13† 60.65; E15, identity); data/mu_star.json(mean_min_dev). |
| 7 | Cascade Environment | aecrl/rl/env.py L59–75(tab.phi[i, col], C[i, col] 조회). |
| 8 | Reinforcement Learning Workflow | aecrl/rl/{data,featurize,env,nets,buffers,evaluate,stats}.py. |
| 9 | MDP Formulation | rl/env.py docstring·step, rl/evaluate.py L36–37, MATH_AND_IMPLEMENTATION.md §1. |
| 10 | State Representation | rl/featurize.py L13–24, L28–71; table_meta.json. |
| 11 | Action Space and Masking | rl/env.py L4–7, L51–57; rl/nets.py L8, L24–37; ddqn.py L53–71; ppo.py L149; x6lib.py L177. |
| 12 | Reward Function | rl/data.py L58–73; build/unit_costs.py L31–49; data/mu_star.json; rl/evaluate.py L64–65. |
| 13 | 강화학습 알고리즘 구성 | aecrl/algos/{ddqn,reinforce,ppo,linucb_lints,X6_offline}, rl/dp_plugin.py, HYPERPARAMS.md. |
| 14 | Double DQN | algos/ddqn/ddqn.py L35, L47–85; train.py L98–140; rl/buffers.py. |
| 15 | REINFORCE | reinforce.py L82–149; run_job.py L57, L112–124; sel.json. |
| 16 | PPO | ppo.py L32–45, L114–171; buffers.py L56–68; nets.py L48–52; train_job.py L87–107. |
| 17 | 실험 설정 및 비교군 | HYPERPARAMS.md; figure_data/hp_grid.json ← aecrl/algos/ppo/results_summary.json(per_setting.P1.hp), aecrl/algos/ddqn/results.json(hp_table), aecrl/algos/reinforce/RESULT_TABLES.md. |
| 18 | 학습 곡선 | figure_data/fig05_curves.json(평균), figure_data/curves_raw.json(run별 곡선 → ±1 sd) ← 서버 runs/*/curves.json.gz 읽기 전용 추출; aecrl/algos/ppo/results_summary.json(diag_200k). |
| 19 | 실제 정책 학습 검증 | figure_data/server_copies/reinforce_results/main.json(init_greedy), aecrl/algos/reinforce/RESULT_TABLES.md, aecrl/algos/ppo/results_summary.json(comp, shuffle), aecrl/algos/ddqn/results.json. |
| 20 | 알고리즘별 성능 비교 | figure_data/fig04_algorithms.json; aecrl/runs/baselines/oof_baselines.json, oof_baselines_B1.json(B1_mu0.50 dp_plugin: J 63.50, Jμ 62.61, 비용 0.176); phase2/sequential/results/c1_main.md; aecrl/algos/ppo/results_summary.json(summary.P1/P2); phase2/sequential/results/a5_cost.json. |
| 21 | 비용–품질 관계 | figure_data/fig08_pareto.json; aecrl/algos/reinforce/RESULT_TABLES.md(Pareto 표); data/mu_star.json; phase2/sequential/results/a5_cost.json. |
| 22 | IF·CR·EMR 비교와 보상 변형 | figure_data/fig09_if_cr_emr.json; phase2/reward/results/{A1_own,A2_own,A3}.json; phase2/reward/REWARD_EXPERIMENTS.md. |
| 23 | 잘못된 사전 정지 | phase2/reward/results/a4_identity.json(rates, attrib), phase2/reward/a4_identity.py; 사례: figure_data/prestop_example.json ← scripts/extract_prestop_example.py, 서버 reinforce runs/sel/*/f0_s0/result.json(test_best) 읽기 전용 사본, aecrl/data/table.npz 행 1(id 69e897fbf1844435bec75ece). |
| 24 | 상태 표현 비교 | phase2/state/results/state_summary.json, prestop_state.json; phase2/state/STATE_EXPERIMENTS.md. |
| 25 | 순차 의사결정 검증 | phase2/sequential/results/c2_horizon.json, c1_main.json, c3_diversity.json; figure_data/fig15_budget.json. |
| 26 | 실제 순차 편집 환경 | phase2/seqenv/tree.py L23, L113–146; route_worker.py L100–136; SEQUENTIAL_MDP_V2.md; MATH_AND_IMPLEMENTATION.md §9. |
| 27 | 분기 데이터 수집 | phase2/seqenv/pilot/nodes_all.jsonl; figure_data/fig16_tree.json; results_headroom_final.json; PREREG_DEVIATIONS.md. |
| 28 | 순차 환경 평가 | phase2/seqenv/results_gates_final.json, GATE_FINAL_RESULTS.md, PREREG_GATES.md(sha256 fa6027ea…, PREREG_GATES.sha256), PREREG_DEVIATIONS.md, results_rescore_exploratory.json; analysis/SUMMARY_SECTIONS.md(rl_d1); figure_data/fig17_gates.json, fig18_cprime.json. |
| 29 | 통제 환경 실험: Active Editing (G1 +0.18 [0.00, 0.38] Holm .098; G3 +0.09 [−0.14, 0.30] Holm .219; G5 +0.49 [−0.10, 1.09] Holm .149; test J REINFORCE 0.796 / PPO 0.614 / B4 0.304 / STOP 0 / DQN·DDQN −0.70; 신탁 6.644; Case A) | phase3/active/results/FINAL_ANALYSIS.json(case, gates.G1/G3a/G5); RL_NECESSITY_ANALYSIS.md §1; FINAL_ADDITIONAL_EXPERIMENT_REPORT.md(핵심 수치 표); INDEPENDENT_EVALUATION.md(분할, FREEZE sha256 e3680ae4…d264); PREREG_EXPERIMENTS.md(+ .sha256 34ff0afb…254d); PREREG_DEVIATIONS.md D1; ACTIVE_EDITING_MDP.md. 상태: raw(JSON) + doc. 정답 dB 통제 환경, IF/CR/EMR 아님. |
| 30 | 오프라인 RL: DQN과 CQL (max Q DQN 7.5×10⁶ / 1.5×10⁶ / 3.9×10⁸ vs CQL 1.87 / 0.17 / 2.05; CQL − DQN narrow +4.06 [3.08, 5.10]; BC −0.366 / CQL −0.428 / DQN −4.489; CascadeEnv naive offline DQN − π_β narrow −1.30 [−1.91, −0.70], wide +0.05; CQL 61.77, BC 61.72, rule_cascade 61.81) | phase3/active/OFFLINE_RL_RESULTS.md(결과 표, seed 1); results/FINAL_ANALYSIS.json(exploratory.D_offline); CONTRIBUTION_DECOMPOSITION.md; CascadeEnv: VERIFIED_NUMBERS.md(naive offline DQN − π_β ← aecrl/algos/X6_offline/summary.json), INTEGRATED_RESULTS.md §5. 상태: doc(통제 환경 max Q는 문서 값) / raw(JSON Δ) / exploratory. |
| 31 | 결과 해석 및 한계 | INTEGRATED_RESULTS.md §3, §7; COURSE_PROJECT_FINAL_RESULTS.md §0, §3.2, §4, §4.2, §7; phase2/seqenv/GATE_FINAL_RESULTS.md, FAILURE_ANALYSIS_V3.md §2, §5, §7; phase3/active/RL_NECESSITY_ANALYSIS.md §1, §4. |
| 32 | 결론 및 향후 연구 | 슬라이드 19–30의 근거 파일; COURSE_PROJECT_FINAL_RESULTS.md §0, §4, §6; phase2/toolrl/RESEARCH_PIVOT_PLAN.md. |
| 33 | References | REFERENCES_VERIFIED.md |
| 34 | Appendix | — |
| 35 | A1 데이터 통계 | aecrl/data/table.npz(meta_modality, meta_ops) × splits.json rl_dev; figure_data/dataset_granularity_server.json(편집 범위, 서버 메타데이터 읽기 전용). |
| 36 | A2 전체 상태 표현 | rl/featurize.py L13–24, L28–71; aecrl/data/table_meta.json. |
| 37 | A3 DQN·DDQN 세부 | aecrl/algos/ddqn/results.json, tables.md; INTEGRATED_RESULTS.md §3, §5; algos/ddqn/train.py L98–101. |
| 38 | A4 REINFORCE 기울기 유도 | aecrl/algos/reinforce/reinforce.py L108–149. |
| 39 | A5 RLOO 기준선 | aecrl/algos/reinforce/reinforce.py docstring L15–17, L129–133. |
| 40 | A6 PPO·GAE | aecrl/algos/ppo/ppo.py L32–45, L114–171; rl/buffers.py L56–68; INTEGRATED_RESULTS.md §5. |
| 41 | A7 문맥 밴딧 (LinUCB, LinTS) | aecrl/algos/linucb_lints/summary.json; aecrl/runs/baselines/oof_baselines.json(B3_mu0.00, plugin_ridge); INTEGRATED_RESULTS.md §2, §5. |
| 42 | A8 오프라인 RL·CQL | aecrl/algos/X6_offline/summary.json, RESULT.md §6; X6_offline/x6lib.py L69–250; 강의 [11 p.4], [12 p.6–8, p.15, p.25]. |
| 43 | A9 전체 하이퍼파라미터 | HYPERPARAMS.md §1–8; algos/ddqn/run_grid.py; aecrl/algos/reinforce/sel.json; aecrl/algos/ppo/ppo.py(PPOConfig); X6_offline/train.py; phase2/reward/jobs_*.txt. |
| 44 | A9 하이퍼파라미터 비교 (전체 격자) | figure_data/hp_grid.json ← aecrl/algos/ppo/results_summary.json(per_setting.P1.hp), aecrl/algos/ddqn/results.json(hp_table), aecrl/algos/reinforce/RESULT_TABLES.md. |
| 45 | A10 전체 실험 결과 (μ = 0.5μ*) | figure_data/fig04_algorithms.json; aecrl/runs/baselines/oof_baselines.json; aecrl/algos/X6_offline/summary.json(오프라인 행, 문서 값). |
| 46 | A11 보상 가중·EM·CMDP (IF–CR) | phase2/reward/results/{A1_own,A2_own,A3}.json; phase2/reward/REWARD_EXPERIMENTS.md. |
| 47 | A11 보상 가중·EM·CMDP 전체 표 | phase2/reward/results/{A1_own,A2_own,A3}.json; phase2/reward/run_lag.py L6–84; REWARD_EXPERIMENTS.md. |
| 48 | A12 상태 Ablation 전체 (1/2) | phase2/state/results/state_summary.json(B.states), prestop_state.json; phase2/state/STATE_EXPERIMENTS.md. |
| 49 | A12 상태 Ablation 전체 (2/2) | phase2/state/results/state_summary.json(B.states); phase2/state/STATE_EXPERIMENTS.md. |
| 50 | A13 데이터 크기와 개선 가능성의 상한 | phase2/generalization/results/{summary,noise}.json, GENERALIZATION_EXPERIMENTS.md L72; phase2/sequential/results/c3_diversity.json. |
| 51 | A13 평가·실행의 변동성 | phase2/generalization/results/noise.json(D4); phase2/seqenv/results_judge_retest.json, results_headroom_final.json(RQ2), results_rescore_exploratory.json. |
| 52 | A14 비용 모형 검증 | data/mu_star.json(NNLS, n_fit 3,815/4,016); phase2/sequential/results/a5_cost.json(r2_all, Kendall τ, OLS 절편 13.56 s); build/unit_costs.py L31–49. |
| 53 | A15 기존 로그의 궤적 감사 | phase2/seqenv/audit/summary.json, tiers_summary.json; TRAJECTORY_AUDIT.md §3.2. |
| 54 | A15 순차 환경: A·B·C 분해와 변동성 | figure_data/server_copies/seqenv_analysis_results/tree_d1.json(abc.d1_gains), rl_d1.json; phase2/seqenv/results_headroom_final.json, results_judge_retest.json, results_rescore_exploratory.json. |
| 55 | A15 순차 환경: 고정 정책·행동 효과·경로 비용 | phase2/seqenv/results_headroom_final.json(RQ6, edges); GATE_FINAL_RESULTS.md §4–5. |
| 56 | A16 통계 방법과 비교의 성격 | INTEGRATED_RESULTS.md §7; MDP_FORMULATION.md §6–7; aecrl/algos/ppo/results_summary.json(summary.P1/P2); phase2/sequential/results/c1_main.md; PREREG_GATES.md; rl/stats.py. |
| 57 | A17 도구 단위 행동 조사 (종료) | phase2/toolrl/{TOOL_LEVEL_ACTION_AUDIT, ACTION_HEADROOM_PILOT, NEW_MDP_CANDIDATES, RESEARCH_PIVOT_PLAN}.md(문서 값); COURSE_PROJECT_FINAL_RESULTS.md §4("조건을 만족하는 문제가 없었다. RL 학습하지 않음"). V0–V4 실행 기록은 없음(파일럿 값만). |
| 58 | A17 Active Editing 세부: 모방학습·Ablation·사전 등록 변경 | phase3/active/FINAL_ADDITIONAL_EXPERIMENT_REPORT.md(핵심 수치 표); CONTRIBUTION_DECOMPOSITION.md(BC − B4 −0.94, BC→PPO − PPO −1.09, 사후 B4 대비 +0.24/+0.20); results/FINAL_ANALYSIS.json(exploratory.D_DAgger +0.032); RL_NECESSITY_ANALYSIS.md §2; PREREG_DEVIATIONS.md D1–D8. 상태: exploratory / doc. |
| 59 | A18 강의 예제 ↔ 구현 대응 | MATH_AND_IMPLEMENTATION.md; docs/CODE_PROVENANCE.md. |
| 60 | A18 재현성·실행 환경 | HYPERPARAMS.md §9; aecrl/README.md; HANDOUT_REQUIREMENTS.md §2; algos/*/RESULT.md; REWARD_EXPERIMENTS.md. |
| 61 | A19 약어 목록 | scripts/abbr.js; REFERENCES_VERIFIED.md; MATH_AND_IMPLEMENTATION.md. |
| 62 | A20 RL-test 300 1회 평가 | aecrl/FREEZE.json; aecrl/runs/final/FINAL_TEST.md, test_results.json, selection.json; aecrl/test_once.json; aecrl/scripts/final_train.py, final_test.py. |
