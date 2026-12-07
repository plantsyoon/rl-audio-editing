# HYPERPARAMS — 알고리즘별 실제 설정 (코드·RESULT 파일 기준)

작성 2026-11-28. 값은 코드 기본값 위에 실제 job 인자를 덮어쓴 것이다.
- 출처는 각 행의 파일이다.
- 경로는 `audio_rl/` 기준이다.

## 0. 모든 알고리즘에 공통인 설정

| 항목 | 값 | 출처 |
|---|---|---|
| 데이터 | MMAE eval1686, RL-dev 1,347 / RL-test 300(봉인, **미사용**). 분할 seed 20261127 | `aecrl/data/splits_report.md` |
| 교차검증 | 바깥 5-fold. 각 fold의 outer_train(≈1,077)을 inner_train(≈861)과 inner_val(≈216)로 한 번 나눈다 | 동상 |
| 역할 분리 | 학습 = inner_train. HP 선택과 조기 종료 = inner_val. 보고 = outer_test(OOF 1,347). featurizer와 보상 상수는 outer_train에서만 적합 | `rl/evaluate.py` `build_fold` |
| arm / 행동 | K=3 (E15, E12, E13), \|A\|=7, obs 149차원 | `rl/env.py`, `rl/featurize.py` |
| 보상 | 학습 soft, 평가 공식 다수결. 주 설정 w=0.5, β=0 | `rl/data.py` |
| 할인 | γ=1 (전 알고리즘, 튜닝 안 함) | 각 코드 |
| 예산·비용 | 주 B=3. μ = {0, 0.5, 1.0}·μ*(주), Pareto {0.1, 0.25, 0.75, 1.5}·μ*. μ*=0.10186 /분 | `data/mu_star.json` |
| 환경 step 예산 | 약 50k (PPO는 51,200 = 25×2,048) | 각 코드 |
| seed | 0–4 (5개). Pareto와 일부 확장 실험은 0–2 | 각 RESULT.md |
| 신경망 | MLP 64×64 ReLU (민감도: 128×128, 선형) | `rl/nets.py` |
| 최적화 | Adam, weight decay 1e-4 | 각 코드 |
| 통계 | seed t-CI, clip 층화 paired bootstrap 10,000회, Holm | `rl/stats.py` |

## 1. Double DQN (masked) — `algos/ddqn/train.py`, `ddqn.py`, `run_grid.py`

| 항목 | 값 |
|---|---|
| 망 | Q-MLP 149→64→64→7, 타깃망 hard copy |
| 손실 | Huber(smooth L1), grad-norm clip 10 |
| lr × target_sync (격자) | {1e-4, 5e-4, 1e-3} × {250, 500} gradient step |
| 버퍼 / 배치 | 50,000 / 128 |
| ε-greedy | 1.0 → 0.05, 환경 step 20,000에 걸쳐 선형 감소 |
| learn_start / 갱신 빈도 | 1,000 step / 환경 step마다 1회 |
| 총 step | 50,000 |
| 평가·조기 종료 | 2,000 step마다 inner_val 공식 J_μ로 best.pt 저장(조기 중단은 없고 best checkpoint만 고름) |
| HP 선택 규칙 | fold마다 argmax_cfg mean_seed(max_step inner_val J_μ) (`analyze.py` L58) |
| 선택 결과 μ=0.5μ* | 모든 fold에서 lr 1e-3. sync는 f0/f2 500, f1/f3/f4 250 |
| 선택 결과 μ=0 | f0 lr1e-4/500, f1 5e-4/500, f2 1e-3/500, f3 5e-4/500, f4 1e-3/500 |
| job 수 | 격자 3 μ × 6 cfg × 5 fold × 5 seed = 450 |
| 추가 실험 | vanilla DQN(`--double 0`), 보상 셔플 대조, h128, 선형, Pareto(μ 4개 × seed 3) |
| 진단 | max_a Q(s₀,a) > R_max 비율 기록 |

## 2. REINFORCE + baseline — `aecrl/algos/reinforce/run_job.py`, `reinforce.py`, `sel.json`

| 항목 | 값 |
|---|---|
| 정책 / critic | 149→64→64→7 마스크 softmax / V-MLP 149→64→64→1 (lr_v 1e-3, 배치당 4 step) |
| 격자 | lr {1e-4, 3e-4, 1e-3} × M {1 (V baseline), 4, 8 (LOO 그룹)}. M = 같은 clip의 rollout 수(코드 변수·인자는 `G`, 예: `--G 4`) |
| 배치 | 64 에피소드 = (64/M) clip × M rollout |
| 엔트로피 c_H | 0.01 |
| grad clip | 없음(노름만 로그) |
| 총 step / 평가 / patience | 50,000 / 2,000 step마다 / 10회 연속 무개선이면 중단 |
| HP 선택 | fold별로 9개 설정 중 seed 평균 best inner_val J_μ가 최대인 것 |
| 선택 결과 μ=0.5μ* | 전 fold lr 1e-3. M: f0=1, f1=8, f2=4, f3=4, f4=4 |
| 선택 결과 μ=0 | 전 fold lr 1e-3. M: f0=8, f1=8, f2=1, f3=4, f4=4 |
| job 수 | 2 μ × 9 cfg × 5 fold × 5 seed = 450 |
| seed 효과 | `seed + 100·fold`로 정책 초기화, clip 표집, 행동 표집을 바꾼다 |

## 3. PPO-clip (masked, GAE) — `aecrl/algos/ppo/ppo.py` (PPOConfig), `train_job.py`

| 항목 | 값 |
|---|---|
| 망 | actor와 critic 분리 MLP 64×64, 하나의 Adam(lr 3e-4, wd 1e-4) |
| rollout T / K_epoch / minibatch | 2,048 / 4 / 256 |
| ε_clip × c2 (격자) | {0.1, 0.2, 0.3} × {0, 0.01, 0.05} |
| c1 / grad clip | 0.5 / 0.5 |
| γ / λ_GAE | 1 / 0.95 (고정) |
| advantage 정규화 | 배치 단위 사용 |
| 총 step | 51,200 (25 update) |
| 평가 | update마다(0 포함) inner_val J_μ |
| 설정(SETTINGS) | P2 (B3, μ0), P1 (B3, 0.5μ*), M1 (B3, 1.0μ*), B1m0, B1m05, K2m0 |
| 선택 결과 P1 | f0 (0.3, 0.05), f1 (0.3, 0.01), f2 (0.1, 0.05), f3 (0.2, 0.05), f4 (0.2, 0.05) |
| 선택 결과 P2 | f0 (0.3, 0.05), f1 (0.2, 0), f2 (0.2, 0), f3 (0.3, 0), f4 (0.3, 0.05) |
| seed 효과 | `seed + 1000·fold` |

## 4. LinUCB / LinTS (Track A) — `aecrl/algos/linucb_lints/train.py`, `summary.json`

| 항목 | 값 |
|---|---|
| 문맥 | [x(54), φ×3(90), 1] = 145차원. 팔 4개 {identity, E15, E12, E13} |
| 설정 | B=3, μ=0 (모든 정책이 비용 0.885분으로 같다) |
| 격자(명세) | LinUCB α {0.1, 0.5, 1, 2}, LinTS v {0.1, 0.5, 1} × λ_ridge {0.1, 1, 10} |
| 확장 격자(탐색적) | λ {100, 1000}, seed 0–2만 |
| feedback | bandit(replay) / full |
| T | 50,000 (inner_train에서 복원 추출 stream) |
| 평가 시점 | t ∈ {0, 100, 250, 500, 1000, 2000, 4000, …, 50000} |
| A⁻¹ 재계산 | 2,000 update마다 |
| 선택 결과(명세 격자) | UCB-bandit f0 (α2, λ10), f1 (α1, λ0.1), f2 (α0.5, λ1), f3 (α1, λ1), f4 (α0.5, λ10)<br>TS-bandit f0 (v1, λ0.1), f1 (v1, λ0.1), f2 (v0.5, λ1), f3 (v1, λ10), f4 (v0.1, λ10) |
| job 수 | 격자 1,294 + 셔플 100 + K2 100 + checkpoint 60 |
| 수치 정밀도 | PyTorch float64 |

## 5. 오프라인 RL (X6) — `aecrl/algos/X6_offline/train.py`, `gen_logs.py`

| 항목 | 값 |
|---|---|
| 로그 D | fold마다 inner_train 20,000 전이. 평가용 OPE 로그는 inner_val 5k, outer_test 5k |
| 커버리지 | ε_β = 0.5 (wide), 0.05 (narrow) |
| 설정 | B=3, μ=0.5μ* |
| 알고리즘 | BC, DQN(max), DDQN(α=0), CQL α {0.1, 1, 3} |
| 학습 | MLP 64×64, Adam lr 5e-4 (wd 1e-4), batch 128, 15,000 gradient step, target sync 500, Huber |
| 평가 | 500 step마다 inner_val J_μ로 best 선택 |
| FQE (OPE용) | 6,000 step, batch 256, lr 1e-3, sync 250, MSE |
| bootstrap | 에피소드 단위 1,000회 |
| job 수 | 12 설정 × 5 fold × 5 seed = 300 |

## 6. DP plug-in (FQI 기준선) — `rl/dp_plugin.py`

| 항목 | 값 |
|---|---|
| 회귀기 | ridge α {1, 10, 100, 1000}, HistGBM (max_iter 100, lr 0.05, leaves 15, min_leaf 20, l2 1.0) |
| 부트스트랩 타깃 | 학습부 안 5-fold OOF |
| 선택 | inner_val J_μ로 고른 뒤 outer_train에서 다시 적합 |

## 7. Phase 2: 보상과 CMDP — `phase2/reward/`

| 실험 | 값 |
|---|---|
| A1 보상 가중 | w {0.5, …, 0.9} × μ/μ* {0, 0.25, 0.5, 1.0}. REINFORCE lr 1e-3, M=4, 50k step, seed 0–4 (500 job). 사전 규칙으로 w=0.6 선택 |
| A2 EM 보상 | β {0.1, 0.25, 0.5, 1.0} × w {0.6, 0.5}, μ=0.5μ* (200 job) |
| A3 CMDP | τ {0.8363, 0.85, 0.87} × b_cost {0.25, 0.15}분. 본실험 lr_dual 0.01(파일럿 {0.01, 0.05, 0.2}). EMA 0.9, 위반 ×10. REINFORCE lr 1e-3, M=4, ent 0.01, 50k step, patience 15. 5 fold × 5 seed (150 job) |
| P5 PPO 보상 재학습 | w0.6·β0, w0.5·β0.5, ε와 c2는 phase-1 P1 선택값, 51,200 step |

## 8. SeqEditEnv 파일럿 — `phase2/seqenv/` (학습 없음, 데이터 수집과 채점만)

- 120 clip, 노드 735, 실제 전이 615회, 워커 4개.
- 라우터 LLM: deepseek-v4-flash(temperature 0).
- 청취기: Qwen3-Omni-AWQ8 TP2 (vLLM, :8002).
- judge: Qwen3-Omni bf16 TP4.
- 도구: SAM-audio-large, TangoFlux, AuK.
- 출처: `tree.py` VERSIONS, AUTONOMOUS_PROGRESS.md.

## 9. 연산 환경

| 항목 | 값 | 근거 |
|---|---|---|
| 서버 CPU | 48 코어 (`nproc`=48). 실행 당시 load 69–88 | 11/28 ssh 확인, INITIAL_AUDIT.md |
| 서버 Python / 라이브러리 | **Python 3.11.15, torch 2.5.1+cpu**, numpy 2.4.6, scikit-learn 1.9.0, scipy 1.17.1 (`~/aecrl/.venv`) | 11/28 ssh 확인 |
| 서버 실행 방식 | CPU 전용(`CUDA_VISIBLE_DEVICES=""`), job당 1 스레드, nice 19, 동시 5–11 job | 각 RESULT.md |
| 서버 GPU | RTX 5090 ×4. RL 학습에는 쓰지 않았다. SeqEditEnv 편집 서비스와 judge에만 썼다 | AUTONOMOUS_PROGRESS.md |
| 로컬 | Windows, conda `ai_env`, **torch 2.11 CPU**. Phase 2 A1과 P5 PPO 재현 실행에 썼다. 서버와 선택이 완전히 같은 run은 76/500이다(부동소수 경로 차이) | REWARD_EXPERIMENTS.md L14, L285; P5_CMP.md |
| 로컬 GPU | RTX 5070 Laptop. Phase 2 상태 실험의 bge-small-en-v1.5, e5-small-v2, CLAP 특징 추출에만 썼다 | phase2/state/STATE_EXPERIMENTS.md L43 |
| RL 라이브러리 | 없음. Gymnasium, SB3 등을 쓰지 않았다 | 코드 |
