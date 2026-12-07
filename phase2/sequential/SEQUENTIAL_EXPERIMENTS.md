# Audio RL Phase 2 — 실험군 C(순차성 필요성·강한 지도학습 기준선·행동 다양성·실제 순차 환경 타당성) + A5(비용 모형 검증)

- 작성 2026-11-28. 서버 `~/aecrl/phase2/sequential/`, 로컬 사본 `audio_rl/phase2/sequential/`.
- 모든 수치는 **RL-dev 바깥 5-fold OOF(n=1,347)**, 공식 sample macro(다수결)×100이다. 주 설정은 μ=0.5μ*, B=3, K=3(E15/E12/E13), 도구 횟수 비용이다.
- **RL-test(300)는 쓰지 않았다**(`split="test"` 호출 0회, FREEZE.json 미작성). HP·문턱은 inner_val로만 골랐다. 분할·fold·seed(0–4)는 기존 연구와 같다.
- CPU만 썼다(`.venv` torch 2.5.1+cpu, `CUDA_VISIBLE_DEVICES=""`, 1 thread, nice 19, 동시 ≤10 프로세스). nvidia-smi 0회, 챌린지 서비스 HTTP 호출 0회. `~/aecrl/rl`, `data`, 기존 `algos`는 고치지 않았다. `~/aec-work`, `~/aec-agent-v2`는 읽기만 했다. 패키지 설치는 하지 않았다(lightgbm 4.6.0은 이미 있었다. CatBoost는 없어서 생략).
- 표시: **[확증형]** = 과제 지시서에 미리 정의된 비교(Δ_seq). 나머지는 **[탐색]**. "유의하지 않음"은 "동등"이 아니다.

---

## 0. 요약 (먼저 읽을 것)

| 질문 | 답 | 근거 |
|---|---|---|
| C1 순차 RL이 최선 비순차 정책보다 나은가 | **REINFORCE만 근소하게 낫고 PPO는 구분되지 않는다. 그러나 그 차이는 순차성에서 오지 않는다(C2).** Δ_seq(REINFORCE − direct_mlp) = **+0.39 [+0.10, +0.69]** J_μ, p_Holm=0.016. Δ_seq(PPO − direct_mlp) = **−0.01 [−0.36, +0.33]**, p_Holm=1.0. B=1·2와 μ=0에서는 REINFORCE의 Δ_seq도 CI가 0을 포함한다 | §2.1 |
| 최선 비순차 정책 | **direct_mlp**: x만 보는 MLP(64×64) 라우터가 {identity, E15, E12, E13} 위 기대 효용 Σπ_k(R_k−μc_k)를 직접 최대화(같은 inner_val 조기 종료). J_μ 62.30 [61.96, 62.65]. 그다음 **oneshot_ridge**(x → arm별 R−R_identity·비용 ridge 회귀, argmax+문턱) 62.23. 둘 다 기존 최선 비RL(rule_cascade 61.81)보다 높다 | §2.1 |
| C2 중간 관측의 가치 | **RL 정책은 중간 관측을 사실상 쓰지 않는다.** REINFORCE(B=3)의 P(CALL≥2)=0.1%, 평균 arm 실행 0.59. 첫 행동만 남기고 첫 CALL 뒤 바로 그 arm을 내는 open-loop 절단과의 차이 Δ_adapt = **+0.01 [−0.15, +0.18]**(B=1 −0.03, B=2 +0.02; PPO B=3 −0.01 [−0.15, +0.13]). 예산 효과 REINFORCE B3−B1 +0.15 [−0.05, +0.35], PPO −0.15 [−0.38, +0.09]. 두 번째 CALL을 실제로 하는 정책(DP plug-in, myopic_ridge)은 B를 늘리면 나빠진다(DP B3−B1 −1.04 [−1.42, −0.67]) | §2.2 |
| C3 arm 다양성 | E15/E12/E13 쌍별 clip 차이 분산의 **기능적 몫은 10–16%뿐**이고 나머지는 run 잡음(≈60%)+judge 잡음(≈30%)이다. 배포 가능 3 arm의 crossfit headroom(+2.22 J)은 **같은 설정 3회 재실행의 headroom(+2.18 J)과 같다** | §2.3 |
| A5 비용 모형 | NNLS 도구 횟수 비용은 wall-clock을 잘 설명하지 못한다(R² 0.28, LLM 단가 0). 그래도 **주요 정책 순위는 유지된다**(Kendall τ 0.85–0.97, REINFORCE 1위 유지). 공유 고정비(분류기 등 x 계산 비용)를 넣으면 REINFORCE − E15가 +0.41 [−0.22, +1.08]로 유의성을 잃는다 | §2.4 |
| C5 실제 순차 환경 | **지금은 실행 불가(설계만 검증)**. 재부팅 전에는 judge(vLLM :8001)가 포트를 열지 않았고 GPU 드라이버가 멈춰 있었다. 11:07 재부팅 뒤에는 서비스가 하나도 떠 있지 않다(기동하면 파일럿 가능). 라우터에는 이미 "앞 단계 출력 → 다음 입력" 순차 편집 경로(`AGENT_SPLIT_MULTI`)가 있고, 일부 run에 중간 단계 오디오 10,588개가 남아 있으나 중간 오디오에는 점수가 없다 | §2.5, §5 |

---

## 1. 확인된 사실 (코드·데이터로 확인, 재현 가능)

1. 저장된 RL 기록 재사용이 정확하다. REINFORCE(B=1,3)·PPO(B=1,3)의 best.pt를 다시 불러 outer_test를 재평가한 제출 선택이 저장된 result.json과 **1,347×5 seed 전부 일치**했다(`reeval.py`, mismatch 0). 공용 기준선(identity, E15, rule_cascade, prestop, dp_plugin)을 `evaluate_oof`로 다시 돌린 선택도 REINFORCE 연구의 캐시와 전부 일치했다(`base_rerun.py`, mismatch 0).
2. 새 비순차 기준선은 같은 `evaluate_oof` 파이프라인(같은 featurizer fit, 같은 fold, 같은 공식 J_μ)으로 평가했다. 정책은 `info["row"]`로 x_i와 **이미 실행한 arm의 φ만** 읽는다(공용 `PrestopE15`와 같은 방식). meta_*, 점수, 미실행 arm 결과는 쓰지 않는다.
3. LinUCB(Track A)는 세 arm을 모두 실행하므로 비용이 0.885분/clip으로 고정이다. μ=0.5μ*에서 J_μ 57.6–58.2로 모든 비교 대상보다 4점 이상 낮다.
4. 라우터(`~/aec-work/newarch/src/router/router.py`)의 외부 의존은 다음과 같다(읽기만 함): LLM은 `AGENT_LLM_BASE_URL`(연구실 중계 API, GPU 불필요), SAM `:8305`, AuK `:8310`, perception `:8320`, TTA `:8330`(+ 선택 서비스 MSS :8340, STEPX :8350, MMAudio :8360, HIVE :8370, DOTS :8380, DNR :8390). judge는 Qwen3-Omni vLLM `:8001`이다.
5. 소켓 목록(`ss -ltn`, 요청 전송 없음): 11/28 10:5x(재부팅 전)에는 8305/8310/8320/8330/8340/8370/8390/8396이 LISTEN, **8001(judge)과 8000(라우터)은 LISTEN이 아니었고** vLLM 워커 2개가 D state였다. **서버가 11/28 11:07에 재부팅됐고, 11:15 확인 시 위 포트가 하나도 LISTEN이 아니며 vLLM 프로세스도 없다.** GPU 상태는 지시에 따라 확인하지 않았다(nvidia-smi 금지).

---

## 2. 실험 결과

### 2.1 C1 순차성 필요성 검정 [확증형: Δ_seq / 나머지 탐색]

**새로 만든 비순차 기준선** (`nonseq.py`):
- (a) **oneshot_{ridge, lgbm, mlp}**: 초기 상태 x(54차원)만으로 arm k마다 D_k = R_k − R_identity(soft 분해 보상)와 도구 비용 c_k를 회귀한다. 효용 u_k = D̂_k − μ ĉ_k의 최대가 문턱 τ0보다 크면 CALL_k → SUBMIT_k, 아니면 CALL 없이 identity를 낸다. 결정은 t=0에 고정된다(중간 관측 미사용).
- (b) **myopic_{ridge, lgbm, mlp}**: 관측 상태 s=(x, m, m⊙φ)에서 D_j와 c_j를 예측하는 모형을 도달 가능한 모든 실행 부분집합 S 위에서 학습한다. 매 step 한 단계 앞보기를 한다: 제출 가치 = max(0, 실행한 j의 D̂_j), CALL_j 가치 = D̂_j − μĉ_j − τ_t(t=0이면 τ0, 이후 τ1). 더 큰 쪽을 고르고, 예산이 없으면 제출한다. 첫 CALL 뒤 "제출 / identity 복귀 / 다른 arm 호출"을 판단하지만 다단계 가치 역전파(DP·RL)는 없다. γ=0 + 종료 보상 같은 허수아비가 아니다.
- HP: ridge α{1,10,100,1000,3000}, LightGBM {leaves 4,8,16}×{100,300 trees}(lr 0.03), MLP(64) α{0.01,0.1,1,10}. τ0∈[−0.06,0.10] step 0.005, τ1∈[−0.06,0.10] step 0.01. inner_train에서 맞추고 inner_val 공식 J_μ로 (HP, τ)를 고른 뒤 outer_train으로 다시 맞춰 outer_test에 1회 적용한다. LightGBM·MLP는 seed 0–4를 돌려 clip별 효용을 평균했다(ridge는 결정적이라 1회).
- (a') **direct_mlp** (`direct.py`, H1 검정용으로 추가): x만 입력하는 MLP 64×64(REINFORCE/PPO와 같은 크기) softmax 정책 π(k|x), k∈{identity, E15, E12, E13}. 손실 −mean_i Σ_k π(k|x_i)(R_ik − μc_ik)(soft 보상, full-information 1단계 정책 최적화). Adam lr 1e-3, batch 64, inner_train 학습, 매 epoch inner_val 공식 J_μ(greedy)로 checkpoint 선택(patience 40), weight decay {1e-4, 1e-3, 1e-2}는 fold마다 5 seed 평균 inner_val로 선택. RL job과 같은 학습/선택/보고 분리다. CALL은 최대 1번이라 B=1,2,3에서 같은 정책이다.
- 기존 기준선: prestop_x+E15(d), rule_cascade, DP plug-in(FQI)(e), LinUCB(c, Track A), E15, identity.

**결과** (μ=0.5μ*, B=3, `results/c1_main.md`):

| 정책 | 종류 | seed | J | J_μ [seed t-CI] | 비용(분) | identity 제출 | inner-val J_μ |
|---|---|---:|---:|---|---:|---:|---:|
| REINFORCE | 순차 RL | 5 | 63.36 | **62.69** [62.35, 63.04] | 0.130 | 46.1% | — |
| **direct_mlp** | 초기 상태만 | 5 | 63.01 | **62.30** [61.96, 62.65] | 0.139 | 38.1% | 62.53 |
| PPO | 순차 RL | 5 | 62.82 | 62.29 [62.14, 62.44] | 0.105 | 54.4% | — |
| **oneshot_ridge** | 초기 상태만 | 1 | 62.92 | **62.23** | 0.135 | 39.9% | 62.29 |
| rule_cascade | 중간 관측·근시안 | 1 | 63.08 | 61.81 | 0.250 | 30.1% | — |
| oneshot_lgbm | 초기 상태만 | 5 | 62.46 | 61.74 [61.50, 61.99] | 0.140 | 39.5% | 62.22 |
| prestop_x+E15 | 초기 상태만 | 1 | 62.78 | 61.74 | 0.204 | 16.3% | — |
| dp_plugin | 순차 DP(FQI) | 1 | 63.17 | 61.57 | 0.314 | 34.9% | — |
| myopic_lgbm | 중간 관측·근시안 | 5 | 62.44 | 61.56 [61.31, 61.80] | 0.173 | 32.2% | 62.26 |
| oneshot_mlp | 초기 상태만 | 5 | 62.14 | 61.49 [61.27, 61.71] | 0.127 | 47.0% | 61.85 |
| E15 (= best_single) | 초기 상태만 | 1 | 62.64 | 61.36 | 0.250 | 0.0% | — |
| myopic_ridge | 중간 관측·근시안 | 1 | 62.18 | 61.36 | 0.162 | 54.4% | 61.61 |
| myopic_mlp | 중간 관측·근시안 | 5 | 61.98 | 61.21 [60.73, 61.68] | 0.152 | 49.5% | 61.81 |
| identity | 초기 상태만 | 1 | 60.09 | 60.09 | 0.000 | 100% | — |
| LinUCB_full | 전부 실행(Track A) | 5 | 62.69 | 58.18 [57.86, 58.51] | 0.885 | 24.7% | — |
| LinUCB_bandit | 전부 실행(Track A) | 5 | 62.08 | 57.58 [57.30, 57.85] | 0.885 | 25.6% | — |

**Δ_seq 정의**: Δ_seq = J_μ(순차 RL) − J_μ(최선 비순차 정책). "최선 비순차"는 초기 상태만·중간 관측 근시안·Track A 정책 중 **OOF J_μ가 가장 높은 것**(= direct_mlp)으로 정했다. OOF로 고르면 비교 대상에 유리하게 편향되므로(winner's curse) Δ_seq는 보수적이다. clip 효용 u_i = per_clip_J − 100μ·cost_i(seed 평균), complexity 층화 paired bootstrap 10,000회, Holm은 RL 알고리즘별 비교 15개 안에서 했다.

| | Δ_seq [95% CI] | p | p_Holm |
|---|---|---:|---:|
| **REINFORCE − direct_mlp** (최선 비순차) | **+0.39 [+0.10, +0.69]** | 0.008 | 0.016 |
| REINFORCE − oneshot_ridge | +0.46 [+0.04, +0.89] | 0.032 | 0.032 |
| **PPO − direct_mlp** (최선 비순차) | **−0.01 [−0.36, +0.33]** | 0.93 | 1.00 |
| PPO − oneshot_ridge | +0.06 [−0.36, +0.48] | 0.79 | 1.00 |
| REINFORCE − PPO | +0.40 [+0.15, +0.66] | 0.001 | — |

REINFORCE 대비 다른 비교(전부 Holm 후에도 유의): rule_cascade +0.88 [+0.29, +1.48], oneshot_lgbm +0.95, prestop +0.95, dp_plugin +1.13, myopic_lgbm +1.14 [+0.64, +1.63], E15 +1.33 [+0.70, +1.99]. PPO 대비: rule_cascade +0.48 [−0.17, +1.14], prestop +0.55 [−0.08, +1.21], E15 +0.93 [+0.22, +1.67](p_Holm 0.069), dp_plugin +0.72, myopic_lgbm +0.73(둘 다 p_Holm 0.045). 그림: `figs/c1_delta_reinforce.png`, `figs/c1_delta_ppo.png`.

**주의 — Δ_seq의 "seq"는 이름뿐이다.** C2에서 REINFORCE를 open-loop로 잘라도(첫 결정만 x로 하고 φ를 보지 않음) J_μ가 62.68로 그대로다. 즉 open-loop REINFORCE 자체가 x만 쓰는 비순차 정책이고, 이것을 "최선 비순차 정책"으로 치면 순차 몫은 **+0.01 [−0.15, +0.18]**이다. REINFORCE − direct_mlp의 +0.39는 같은 x→arm 분류 문제를 푸는 두 학습 방법(정책 기울기 50k step vs full-information 기대 효용 경사) 사이의 차이다. direct_mlp는 대부분 5–60 epoch에서 inner_val 최고점을 찍고 멈춘다(과적합이 빠르다). 이 차이가 RL 고유의 성질(탐험 잡음에 의한 정규화 등)인지, 단순한 최적화·정규화 차이인지는 이번 실험으로 가를 수 없다.

[탐색] 비RL 정책 안에서 중간 관측의 가치: 최선 "관측 사용"(rule_cascade) − 최선 "초기 상태만"(direct_mlp) = −0.49 [−1.11, +0.13]. 지도학습 근시안 정책(myopic_*)은 같은 모형족의 oneshot보다 낫지 않았다(ridge 61.36 vs 62.23, lgbm 61.56 vs 61.74).

[탐색] ridge 격자 끝(α=3000이 5 fold 중 4번 선택) 확인: α를 1e5까지 넓혀 다시 고르면 OOF J_μ 62.03이다(주 결과 62.23보다 낮다). 격자 끝 때문에 기준선이 약하게 나온 것은 아니다(`runs/explore/oneshot_ridge_wide_s0.json`, 선택에 쓰지 않음).

[탐색] **다른 설정에서의 Δ_seq** (같은 절차, `results/c1_{B1,B2,mu0}.md`):

| 설정 | 최선 비순차 | REINFORCE − 최선 비순차 | PPO − 최선 비순차 | 참고 |
|---|---|---|---|---|
| μ=0.5μ*, B=1 | direct_mlp 62.30 | +0.24 [−0.06, +0.53], p_H 0.33 | +0.13 [−0.19, +0.46], p_H 1.0 | DP plug-in(B=1, 순차 DP라 비순차 집합에서 뺌) 62.61이 REINFORCE 62.54보다 높다(−0.06 [−0.43, +0.31]) |
| μ=0.5μ*, B=2 | direct_mlp 62.30 | +0.06 [−0.23, +0.38], p_H 1.0 | (PPO B=2 없음) | REINFORCE B=2 J_μ 62.37 [62.21, 62.53] (이번에 새로 학습). B=2 공용 기준선 캐시가 없어 rule/prestop/E15는 이 표에서 빠졌다(값은 B와 무관) |
| μ=0, B=3 | oneshot_ridge 63.23 | **−0.36 [−0.78, +0.05]**, p_H 0.86 | (PPO μ=0 기록은 넣지 않음) | 품질만 보면 x만 보는 ridge 라우터가 REINFORCE(62.86)보다 높다. direct_mlp(μ=0) 62.83 |

→ Δ_seq가 CI 하한 0을 넘는 경우는 주 설정의 REINFORCE 하나뿐이다.

### 2.2 C2 지평·예산 B ∈ {1,2,3} (`c2_horizon.py`, `results/c2_horizon.md`) [탐색]

REINFORCE B=2는 기존 선택 설정(sel.json μ=0.5, fold별 lr·G) 그대로 5 fold×5 seed를 새로 학습했다(`runs/rf_B2/`, job당 15–30초). RL의 궤적 통계는 저장된 best.pt를 다시 굴려 얻었다(선택 일치 확인).

**open-loop 절단**: 정책의 첫 행동만 그대로 두고, 첫 행동이 CALL_k이면 φ_k를 보지 않고 곧바로 SUBMIT_k 한다(추가 CALL, identity 복귀 없음). 같은 x 의존 첫 결정을 유지하므로, Δ_adapt = J_μ(정책) − J_μ(open-loop)는 정책이 **중간 관측에 반응해서 얻는 몫**만 잰다.

| 정책 | B | J_μ | 평균 길이 | 평균 arm 실행 | P(CALL≥2) | 사전 정지 | CALL 뒤 identity 복귀 | 첫 arm과 다른 arm 제출 | open-loop J_μ | Δ_adapt [95% CI] | 첫 CALL한 clip의 조건부 개선 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| REINFORCE | 1 | 62.54 | 1.66 | 0.66 | 0% | 33.7% | 13.1% | 0% | 62.57 | −0.03 [−0.25, +0.19] | −0.07 |
| REINFORCE | 2 | 62.37 | 1.57 | 0.57 | 0% | 42.7% | 10.3% | 0% | 62.35 | +0.02 [−0.16, +0.20] | −0.09 |
| REINFORCE | 3 | 62.69 | 1.59 | 0.59 | 0.1% | 41.0% | 8.7% | 0.1% | 62.68 | +0.01 [−0.15, +0.18] | −0.03 |
| PPO | 1 | 62.44 | 1.59 | 0.59 | 0% | 40.9% | 13.9% | 0% | 62.35 | +0.09 [−0.12, +0.30] | +0.12 |
| PPO | 3 | 62.29 | 1.50 | 0.50 | 0.3% | 50.6% | 7.6% | 0.6% | 62.30 | −0.01 [−0.15, +0.13] | −0.08 |

비RL 정책(실행 집합만 기록):

| 정책 | B | J_μ | 평균 arm 실행 | P(CALL≥2) | 사전 정지 | 실행 후 identity 제출 |
|---|---:|---:|---:|---:|---:|---:|
| dp_plugin | 1 | 62.61 | 0.75 | 0% | 24.6% | 18.5% |
| dp_plugin | 2 | 61.98 | 1.03 | 23.2% | 20.6% | 19.6% |
| dp_plugin | 3 | 61.57 | 1.29 | **30.5%** | 19.7% | 18.9% |
| myopic_ridge | 1 | 62.13 | 0.63 | 0% | 37.3% | 3.6% |
| myopic_ridge | 2 | 61.55 | 0.67 | 8.2% | 40.9% | 4.9% |
| myopic_ridge | 3 | 61.36 | 0.66 | 12.5% | 51.9% | 5.2% |
| myopic_lgbm | 1 | 61.30 | 0.60 | 0% | 40.3% | 0.4% |
| myopic_lgbm | 2 | 61.46 | 0.65 | 3.0% | 38.3% | 1.8% |
| myopic_lgbm | 3 | 61.56 | 0.73 | 2.9% | 30.5% | 2.4% |
| myopic_mlp | 1 / 2 / 3 | 61.32 / 61.36 / 61.21 | 0.61 / 0.62 / 0.61 | 0 / 4.8 / 6.4% | 38.9 / 43.1 / 47.3% | 9.6 / 6.8 / 4.2% |
| direct_mlp | 1–3 | 62.30 | 0.62 | 0% | 38.1% | 0% |
| oneshot_ridge | 1/2/3 | 62.23 | 0.60 | 0% | 39.9% | 0% |
| rule_cascade | 1/3 | 61.81 | 1.00 | 0% | 0% | 30.1% |
| prestop_x+E15 | 1/3 | 61.74 | 0.84 | 0% | 16.3% | 0% |

예산 효과(같은 정책 계열, paired bootstrap):

| 정책 | B2 − B1 | B3 − B1 | B3 − B2 |
|---|---|---|---|
| REINFORCE | −0.17 [−0.39, +0.05] | +0.15 [−0.05, +0.35] | +0.33 [+0.13, +0.52] |
| PPO | — | −0.15 [−0.38, +0.09] | — |
| DP plug-in | −0.62 [−0.96, −0.29] | **−1.04 [−1.42, −0.67]** | −0.42 [−0.68, −0.16] |
| myopic_ridge | −0.58 [−0.89, −0.29] | −0.77 [−1.26, −0.30] | −0.19 [−0.59, +0.21] |
| myopic_lgbm | +0.16 [−0.09, +0.42] | +0.25 [−0.04, +0.55] | +0.10 [−0.18, +0.35] |

- REINFORCE의 B별 차이(B2가 B1·B3보다 낮음)는 B에 따라 단조롭지 않다. 세 B 모두 두 번째 CALL이 0–0.1%라 정책이 사실상 같으므로, 이 차이는 학습 run 사이의 변동(seed·조기 종료)으로 읽는다. B3−B2 +0.33 [+0.13, +0.52]의 CI가 0을 넘지만 탐색적 비교 여러 개 중 하나다.
- 두 번째 CALL을 실제로 하는 정책(DP 23–31%, myopic_ridge 8–13%)은 B를 늘리면 나빠진다. 추가 실행의 기대 이득이 비용(μ·c)보다 작고, 그 이득을 φ로 미리 알아볼 수 없기 때문이다(C3: arm 사이 기능 차이가 작다).

중간 관측 사용 vs 초기 상태만(같은 B): REINFORCE − oneshot_ridge는 B=1 +0.31 [−0.12, +0.76], B=2 +0.14 [−0.31, +0.60], B=3 +0.46 [+0.04, +0.89]. rule_cascade − prestop(둘 다 E15만 실행, 사후 게이트 유무) +0.07 [−0.52, +0.67]. myopic_ridge − oneshot_ridge: B=1 −0.11, B=2 −0.68 [−1.14, −0.24], B=3 −0.88 [−1.43, −0.33].

서버가 11/28 11:07에 재부팅돼 B=2 비RL job, REINFORCE B=2 재평가, B=1·μ=0 myopic_mlp seed 4가 중단됐다. 같은 명령으로 다시 돌려 모두 채웠다(출력이 없던 job만 재실행, 완료 job은 건너뜀).

### 2.3 C3 행동 다양성 (`c3_diversity.py`, `results/c3_diversity.md`) [탐색]

clip 효용 U_ij = 100·R_ij(분해 보상, 상수는 RL-dev 전체) — 평균이 공식 J와 같다. meta_*는 범주별 분해에만 썼다.

**arm 평균과 상보성**

| arm | J | 비용 tool(분) | E15보다 나은 clip | 나쁜 clip | 나을 때 평균 이득 |
|---|---:|---:|---:|---:|---:|
| E15 | 62.64 | 0.250 | — | — | — |
| E12 | 60.48 | 0.336 | 26.8% | 32.7% | 18.6 |
| E13 | 60.65 | 0.298 | 26.3% | 33.7% | 18.9 |
| E10 | 60.86 | 0.366 | 28.2% | 34.2% | 19.8 |
| E10b | 61.85 | 0.306 | 29.7% | 31.0% | 19.9 |
| E5b / E5bR / E5bR2 | 61.24 / 61.80 / 61.41 | 0.27–0.29 | 27–29% | 31–33% | 19.4–20.0 |
| identity | 60.09 | 0 | — | — | — |

**쌍별 결과 상관·행동 유사도**

| 쌍 | Pearson(maj) | 평균 \|ΔU\| | 결과 다른 clip | trace 서명 동일 | φ cos | 첫 도구 동일 |
|---|---:|---:|---:|---:|---:|---:|
| E15–E12 | 0.548 | 12.14 | 59.5% | 30.8% | 0.899 | 87.5% |
| E15–E13 | 0.596 | 11.94 | 60.0% | 34.4% | 0.917 | 87.0% |
| E12–E13 | 0.606 | 11.19 | 56.6% | 33.7% | 0.912 | 87.4% |
| E5b–E5bR (같은 설정) | 0.656 | 10.31 | 54.1% | 36.2% | 0.944 | 91.6% |
| E5b–E5bR2 (같은 설정) | 0.672 | 10.03 | 53.2% | 39.9% | 0.952 | 91.7% |
| E5bR–E5bR2 (같은 설정) | 0.611 | 11.30 | 57.5% | 35.0% | 0.939 | 91.1% |

→ 서로 다른 설정 E15/E12/E13의 결과 차이(상관 0.55–0.61, |ΔU| 11.2–12.1)는 **같은 설정을 다시 돌렸을 때의 차이(상관 0.61–0.67, |ΔU| 10.0–11.3)보다 약간 클 뿐**이다. 같은 설정 재실행도 trace 서명이 60% 넘게 달라진다(LLM 루프의 비결정성).

**분산 분해** (clip별 soft J 차이의 분산, J점²; 그림 `figs/c3_variance_decomposition.png`)
- judge 잡음: 같은 오디오의 표1과 표2·3 평균 차이로 추정했다. Var(v1 − v23) = 1.5σ²_vote이므로 3표 평균의 judge 분산 = Var/4.5. E15 39.4, E12 37.8, E13 35.0, E5b 40.5.
- run 잡음: 같은 설정 쌍의 Var(diff) = 2σ²_run + judge 두 개. 평균 Var(diff) 224.2 → σ²_run 62–88.
- 기능적 차이 = Var(기능 쌍 diff) − 같은 설정 쌍 평균 Var(diff).

| 기능 쌍 | Var(diff) | 기능적 분산 | 기능적 몫 [95% CI] |
|---|---:|---:|---|
| E15–E12 | 266.6 | 42.3 | **15.9%** [1.8%, 28.2%] |
| E15–E13 | 249.3 | 25.0 | **10.0%** [−5.2%, 22.9%] |
| E12–E13 | 248.1 | 23.9 | **9.6%** [−7.0%, 23.1%] |

가정: E5b 계열(메타 제공·Read stub)의 run 잡음이 E15/E12/E13의 run 잡음과 같고, 표가 clip 안에서 독립이다. 3표는 같은 세션이라 judge 잡음은 과소추정됐을 수 있다(그러면 기능적 몫은 더 작다).

**oracle headroom** (naive = 다수결로 고르고 다수결로 평가 / crossfit = 표1로 고르고 표2·3으로 평가, judge 잡음만 걷어 냄)

| 후보 집합 | naive headroom | crossfit headroom |
|---|---:|---:|
| E15, E12, E13 | +7.25 | **+2.22** |
| identity + E15, E12, E13 | +9.28 | +3.59 |
| identity + E15 | +5.46 | +2.75 |
| **같은 설정 재실행 3개(E5b, E5bR, E5bR2)** | +7.39 | **+2.18** |
| identity + 재실행 3개 | +9.71 | +3.59 |
| identity + 확장 8 arm | +13.44 | +4.88 |

→ **배포 가능 3 arm 사이의 잡음 보정 headroom(+2.22)은 같은 설정을 세 번 돌린 것의 headroom(+2.18)과 같다.** crossfit은 judge 잡음만 걷어 내고 run 잡음은 못 걷어 내므로, 이 headroom의 대부분은 "어떤 arm이 기능적으로 나은가"가 아니라 "같은 arm을 여러 번 돌리면 운 좋은 run이 있다"에서 온다. identity를 넣었을 때 생기는 추가 headroom(+1.4)은 재실행 집합에서도 똑같이 생긴다.

**범주별 arm 강점** (ΔE15 ± SE, 요약 — 전체 표는 `results/c3_diversity.md`)
- complexity: identity가 E15보다 나은 칸은 multi-round(+4.3±2.1)뿐이다. single(n=710)과 multi-instruction에서는 E15가 identity보다 4–5점 높다. E12·E13이 E15보다 유의하게 나은 complexity 칸은 없다.
- modality: sound에서 E12 +1.1±1.0, music-speech에서 E12 +1.2±1.6(모두 SE 안). speech에서는 E12가 −6.8±1.3으로 크게 나쁘다.
- ops: addition에서 E13 +2.5±1.6, extraction에서 E13 +0.5±1.5. removal·alteration·replacement에서는 E15가 가장 좋다(replacement에서 E12 −7.1±2.0).
- → 범주별로 E15를 확실히 이기는 대안 arm은 거의 없다. "E15를 내지 말아야 할 clip"(identity가 나은 clip)을 찾는 것이 주된 기회다.

**추가 arm 선별** [탐색, 배포 불가]: 깨끗한 추가 arm(누설 없음, 출처 확인)은 로그에 없다. E6oracle/E6lite는 제외했고, E10/E10b/E5b*는 메타데이터를 써서 배포할 수 없다. 참고로 각 fold의 outer_train에서 crossfit 이득이 가장 큰 4번째 arm을 고르면 5 fold 모두 E10b가 뽑히고, outer_test crossfit 이득은 평균 +0.75 J(+0.48~+1.23)다. 메타 없이 같은 효과를 내는 arm은 아직 없으므로 지금 행동 공간에 더할 수 없다.

### 2.4 A5 비용 모형 검증 (`a5_cost.py`, `results/a5_cost.md`) [탐색]

**도구 횟수 NNLS 비용 vs 기록 wall-clock** ((clip, arm) 4,041칸, RL-dev, E15/E12/E13)
- R²(전체) **0.280**, R²(캐시 미적중) 0.281, Pearson 0.550, Spearman 0.676. 캐시 적중 칸은 0.6%뿐이다.
- 잔차(wall − tool, 분): 평균 +0.041, sd 0.258, MAE 0.176. 분위수 p5 −0.26 / p50 −0.03 / p95 **+0.61**(오른쪽 꼬리가 길다).
- arm별 편향: E15 +0.059, E12 +0.029, E13 +0.034분(모든 arm에서 tool 모형이 wall을 과소추정; E15가 가장 크다). arm별 R² 0.26–0.30.
- 단가 0인 단위: **tta·other는 해당 arm들에서 한 번도 쓰이지 않았다(횟수 분산 0)**. **llm은 모든 칸에서 쓰이는데(평균 3.78 라운드) NNLS 단가가 0**이다. 절편을 넣은 OLS로 보면 llm 계수가 −9.1초[−10.5, −7.7]로 음수가 되고 절편이 13.6초[11.6, 15.4]다. 즉 LLM 라운드 수가 다른 도구 횟수와 공선적이고, LLM 시간은 "도구 단가"와 "고정비"에 흡수돼 있다. 절편 포함 OLS R²도 0.345에 그친다.
- 다른 단가(OLS, 초): read 8.7, sam 18.2, auk 13.7, dsp 10.2 — NNLS(1.5/10.0/6.7/1.8)보다 크다. NNLS는 절편이 없어 고정비가 도구 단가로 새지 않는 대신 wall 평균을 과소추정한다.

**비용 정의별 J_μ와 순위** (주요 정책, OOF, seed 평균)

| 정책 | tool, μ=0.5μ* | wall, 같은 μ | wall, μ=0.5μ*_wall | wall + 공유 고정비 |
|---|---:|---:|---:|---:|
| REINFORCE | 62.69 (1) | 62.55 (1) | 62.71 (1) | 61.77 (1) |
| PPO | 62.29 (2) | 62.17 (2) | 62.30 (2) | 61.36 (2) |
| oneshot_ridge | 62.23 (3) | 62.06 (3) | 62.23 (3) | 61.30 (4) |
| rule_cascade | 61.81 (4) | 61.51 (5) | 61.81 (4) | 60.88 (5) |
| prestop_x+E15 | 61.74 (6) | 61.50 (6) | 61.74 (5) | 60.81 (6) |
| dp_plugin | 61.57 (7) | 61.18 (9) | 61.56 (7) | 60.63 (8) |
| E15 | 61.36 (10) | 61.06 (12) | 61.36 (10) | **61.36 (3)** |
| identity | 60.09 (13) | 60.09 (13) | 60.09 (13) | 60.09 (13) |

Kendall τ(tool 순위 대비, 13 정책): wall·같은 μ 0.846, wall·μ*_wall 0.974, 공유 고정비 포함 0.795.

- wall 비용으로 바꿔도 REINFORCE > PPO > oneshot_ridge 순서와 REINFORCE의 비교 결과(전부 유의)는 그대로다. DP plug-in은 여러 arm을 실행하므로 wall 비용에서 순위가 가장 많이 떨어진다(7→9).
- **공유 고정비**: x에는 E15 분류기 출력(cls_*)이 들어간다. 그러므로 x를 쓰는 모든 정책은 identity를 낼 때도 분류기를 돌려야 한다. 로그에 분류기 시간이 따로 없어서 절편 13.6초(0.226분)를 상한 근사로 x 사용 정책 전부에 더했다(E15는 자기 wall에 이미 포함, identity는 0). 이렇게 하면 **REINFORCE − E15 = +0.41 [−0.22, +1.08], p_Holm 0.21**로 유의하지 않고, REINFORCE − oneshot_ridge도 +0.48 [+0.06, +0.91], p_Holm 0.053이 된다(x 사용 정책 사이 비교는 상수 이동이라 Δ가 같고, Holm 집합 안 p 순서만 바뀐다).
- 공유 고정비 추정은 거칠다(절편은 분류기 + LLM 계획 + 파일 입출력의 합). 라우터 LLM의 실제 비용(API 토큰)은 로그에 없다.

### 2.5 C4/C5 실제 순차 편집 환경 — 타당성 점검 (읽기 전용) 

**지금 가능한가: 아니다.** "설계 검증"까지만 했고 "실험 실행"은 하지 않았다.

| 필요 요소 | 상태 (11/28 확인 방법) |
|---|---|
| 편집 함수 f_a(x_t, instruction) | 있다. `Router.route(sample, wav_root, work_dir)`가 오디오 하나와 지시문 하나를 받아 출력 오디오를 낸다. `AGENT_SPLIT_MULTI=1`이면 `_route_split`이 하위 지시마다 `route()`를 다시 부르고 **앞 단계 출력을 다음 단계 입력으로** 쓴다. 즉 x_{t+1} = f(x_t, sub_t)가 코드에 이미 있다 |
| 라우터 LLM | 외부 중계 API(`AGENT_LLM_BASE_URL`, .env에 설정 있음). GPU 불필요. 호출하지 않았다 |
| SAM :8305 / AuK :8310 / perception :8320 / TTA :8330 | 재부팅 전 LISTEN(드라이버 정지로 추론 가능 여부 미확인). **재부팅(11:07) 뒤 꺼져 있다** → 다시 기동해야 한다 |
| judge(Qwen3-Omni vLLM :8001) | 재부팅 전 LISTEN 아님(워커 D state). **재부팅 뒤 프로세스 없음** → 기동 전에는 보상을 계산할 수 없다 |
| 중간 오디오 | newarch outputs 중 일부 run의 `work/`에 단계별 wav 10,588개가 남아 있다(예: DELB_R0 101 clip 중 36 clip이 2단계 이상, ATTRB_R0 54 clip 중 36, VSU_edit, DELX_*_tr). 대부분 **점수 없음**(최종 출력만 채점). split-multi(_h) run은 trace에 하위 단계 출력 경로가 있으나 `work/`가 지워져 중간 오디오가 없다 |
| aec-agent-v2(E15 등) | trace `steps`에 단계별 출력 경로만 있고 오디오(audio/, work/)는 삭제됐다 |
| RS_ 재채점 그룹(345개) | 같은 최종 오디오를 judge만 다시 돌린 것 → judge 잡음 외부 검증용. 순차 궤적은 아니다 |

결론:
- 과거 출력을 이어 붙여 가짜 궤적을 만들지 않았다. 서로 독립적으로 생성된 arm 출력은 x_t → x_{t+1} 관계가 없기 때문이다.
- 진짜 순차 rollout에는 judge가 반드시 필요하다. 재부팅 뒤에는 (i) 남아 있는 중간 단계 wav를 judge로 채점해 "도구 단위 궤적의 단계별 보상" 데이터셋을 오프라인으로 만들 수 있고, (ii) 새 rollout을 돌릴 수 있다. 설계와 계획은 §5에 있다.

---

## 3. 해석

1. **순차 RL의 이득은 작고 알고리즘에 따라 다르다.** 강한 비순차 기준선(x만 보는 기대 효용 MLP 라우터, ridge 효용 라우터)을 넣으면 REINFORCE의 우위가 E15 대비 +1.33에서 +0.39로 줄고, PPO는 이 기준선과 구분되지 않는다(−0.01). B=1·2, μ=0에서는 REINFORCE도 구분되지 않는다(μ=0에서는 ridge 라우터가 오히려 0.36 높다). 기존 보고의 "RL > 기준선" 대부분은 비교 대상(E15, prestop, DP B=3)이 약했던 데서 왔다.
2. **이득의 출처는 "언제 아예 실행하지 않을지"(사전 정지)다.** oneshot_ridge는 40%에서 CALL 없이 identity를 내고 나머지는 거의 E15를 낸다(E15 767, E12 17, E13 25 clip). REINFORCE도 사전 정지 41%, 평균 arm 실행 0.59로 같은 형태다. 정책들이 실질적으로 푸는 문제는 "E15를 돌릴까 말까"라는 1단계 결정이고, 다단계 순차 구조는 쓰이지 않는다. C2에서 학습된 RL 정책은 두 번째 CALL을 거의 하지 않고(0.1–0.3%), 첫 CALL 뒤 identity로 되돌리는 결정(8–14%)을 지워도 J_μ가 변하지 않는다(Δ_adapt ≈ 0). **즉 이 로그 시뮬레이터에서 RL이 학습한 것은 사실상 x→{identity, E15(가끔 E12/E13)} 분류기이고, REINFORCE − oneshot_ridge의 +0.46은 순차성에서 오지 않는다.** 남은 차이는 함수 근사(MLP vs ridge)나 목적함수(J_μ 직접 최적화 vs 회귀 후 argmax)의 차이로 보는 것이 맞다(H1).
3. **중간 관측(φ)의 가치는 어느 정책에서도 드러나지 않았다.** φ를 쓰는 myopic 정책은 x만 쓰는 oneshot보다 낫지 않았고, 두 번째 CALL을 실제로 하는 정책(DP B=3, myopic_ridge B=3)은 B=1보다 나빠졌다. myopic은 τ 격자가 커서(33×17) inner_val 216 clip에 과적합했을 수 있다(inner_val 62.26 vs OOF 61.56). 그러나 RL의 open-loop 절단은 선택 과적합과 무관한 직접 측정이고 역시 0이다. C3의 결론(arm 차이의 84–90%가 잡음)과 맞물린다: φ_k가 "이 출력이 좋은가"를 알려 주더라도, 대안 arm이 기능적으로 거의 같아 다른 arm을 불러도 기대 이득이 비용을 넘지 못한다.
4. **arm 사이 기능적 다양성이 작다.** clip별 차이 분산의 84–90%가 run·judge 잡음이고, 잡음 보정 headroom이 같은 설정 재실행과 같다. 그러므로 "어떤 arm을 고를까"라는 행동 공간 자체에 배울 신호가 적다. 이는 RL뿐 아니라 어떤 선택기에도 상한을 건다. 재실행 분산이 크다는 사실은 반대로 "같은 arm을 다시 돌리고 더 나은 것을 고르는" 행동(재시도)에 headroom이 있음을 뜻하지만, 그 선택에는 judge 신호가 필요하다(배포 시 없음).
5. **비용 모형은 거칠지만 결론은 견고하다.** tool 비용은 wall 분산의 28%만 설명하고 LLM 시간을 가격 매기지 못한다. 그래도 순위와 REINFORCE의 우위는 유지된다. 단, 분류기 같은 공유 고정비를 넣으면 "E15 대비 이득"이 사라질 수 있다. 사전 정지 정책은 x를 계산하는 비용을 피할 수 없기 때문이다.

## 4. 미검증 가설

- H1(일부 검정됨): REINFORCE의 우위는 순차성에서 오지 않는다(C2 Δ_adapt ≈ 0 — 확인). "MLP + J_μ 직접 최적화"만으로 설명되는지는 direct_mlp로 시험했으나 REINFORCE가 여전히 +0.39 [+0.10, +0.69] 높다. 남은 차이가 정책 기울기의 탐험 잡음·긴 학습(50k step)에 의한 암묵적 정규화인지 확인하려면 direct_mlp에 엔트로피 정규화·라벨 스무딩·작은 lr을 주고 같은 조기 종료로 비교한다. 이것이 REINFORCE와 같아지면 "RL 알고리즘"의 몫도 0이다.
- H2: φ에는 증분 예측력이 있으나 216-clip inner_val로 문턱 두 개를 고르는 과정에서 사라진다. 검정: τ1을 고정(0)하거나 inner 5-fold 교차 선택.
- H3: run 분산이 크므로 "E15를 두 번 돌리고 φ로 더 나은 쪽 고르기"는 E12/E13을 고르는 것과 같은 이득을 낸다. 검정에는 E15 재실행 로그가 필요하다(현재 E5b 계열만 3회 재실행, 메타 제공 설정).
- H4: 분류기 비용을 정확히 재면 사전 정지 정책의 이득이 줄어든다. 검정: 재부팅 뒤 분류기 단계 시간 계측.
- H5: 실제 순차 편집(하위 지시별 편집 + 되돌리기)은 multi-instruction·multi-round 칸에서 단일 실행보다 낫다(E15가 identity 대비 −4.1/+4.3인 칸). §5 파일럿에서 검정.

## 5. 다음 실험 (C5 설계 — 재부팅 뒤 실행)

**정식화** (검증 상태: 설계·코드 경로 확인까지. 실행·수치 없음)
- 상태 s_t = (원 지시문 q, 원 오디오 x_0, 현재 오디오 x_t, 남은 하위 지시 목록, 지금까지의 행동·trace 요약 φ_{0:t}, 누적 비용 C_t, 남은 예산 b_t). 오디오는 perception 서버의 read 결과와 길이·RMS 같은 CPU 신호 특징으로 요약한다.
- 행동(실제로 있는 도구만):
  - EDIT_k(sub): 라우터 설정 k ∈ {E15, E12, E13}(같은 `Router.route`, 환경변수만 다름)로 현재 오디오 x_t에 하위 지시 sub를 적용한다. x_{t+1} = f_k(x_t, sub). 하위 지시는 라우터의 `_split_multi`(LLM)가 t=0에 1회 만든다.
  - RETRY_k: 같은 하위 지시를 같은 설정으로 다시 실행한다(run 분산 활용).
  - REVERT: x_{t+1} = x_{t−1}(직전 상태로 되돌리기; 파일 복사, 비용 0).
  - SUBMIT: x_t를 제출하고 종료한다. identity = t=0에서 SUBMIT.
- 보상: 종료 시 R = 0.5·IF + 0.5·CR(공식 judge, 3표, 분해 보상) − μ·Σ 비용(wall 분). 중간 judge 점수는 분석용으로만 기록하고 정책 입력과 평가에 쓰지 않는다(배포 시 judge 없음).
- 공정 비교: 같은 clip에서 (i) 기존 cascade(EDIT_k on x_0 with q, 한 번), (ii) 순차 정책을 **같은 예산 B와 같은 judge 세션**으로 돌린다. 각 조건을 2회 반복해 run 분산을 같이 잰다. 최종 오디오는 셔플된 순서로 같은 judge 세션에서 채점한다. clip 단위 paired bootstrap + Holm.

**파일럿 계획**
- 범주(층화·선정에만 meta 사용): multi-instruction(E15가 identity보다 +4.1), multi-round(identity가 +4.3로 E15보다 나은 유일한 칸), single-removal(E15 vs identity 차이가 가장 큰 칸). 범주마다 RL-dev에서 40 clip(총 120). RL-test는 쓰지 않는다.
- 조건: cascade E15 ×2회, 순차(split → EDIT_E15 연쇄) ×2회, 순차 + REVERT/RETRY 규칙 정책 ×1회.
- 저장: 단계별 wav(`work/` 보존 플래그), 단계별 trace(JSON), 단계별 wall, 최종 및 중간 judge 3표(rubric별), 하위 지시 목록, LLM 토큰 수(비용 모형 보정용), 분류기 단계 시간(A5 H4).
- 비용 추정(가정 명시): 편집 1회 wall ≈ 0.31분(E15 RL-dev 평균). 120 clip × (cascade 2 + 순차 평균 2.5단계 × 3조건) ≈ 120 × 9.5 ≈ 1,140회 편집 ≈ 6시간(직렬, GPU 1장). judge 채점은 최종 600개 + 중간 약 900개. judge 처리량은 로그에 없으므로 재부팅 뒤 10개로 먼저 잰다.
- 선행 조건: (1) 서버 재부팅으로 GPU 드라이버 복구, (2) judge :8001 기동, (3) SAM/AuK/perception/TTA 재기동과 smoke test 1 clip, (4) `work/` 정리 스크립트가 중간 오디오를 지우지 않게 설정.
- 오프라인 선행 실험(서비스 기동 직후, 새 편집 없이): 남아 있는 중간 단계 wav(DELB_R0, ATTRB_R0, DELX_*_tr 등 RL-dev 포함 run)를 judge로 채점해 "단계를 더 진행할수록 점수가 오르는가/떨어지는가"를 먼저 본다. 이것은 실제 궤적의 단계별 보상이다(이어 붙인 가짜 궤적이 아니다).

---

## 6. 재현 명령

```bash
cd ~/aecrl/phase2/sequential
P=~/aecrl/.venv/bin/python; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
# C1/C2 비순차 기준선 (jobs1.txt / jobs2.txt에 전체 목록)
nice -n 19 $P nonseq.py --family oneshot --model ridge --mu_mult 0.5 --B 3 --seed 0 --out runs/main/oneshot_ridge_s0.json
nice -n 19 $P nonseq.py --family myopic  --model lgbm  --mu_mult 0.5 --B 3 --seed 0 --out runs/main/myopic_lgbm_s0.json
# 저장된 RL checkpoint 재평가(재학습 없음), 공용 기준선 재실행(실행 집합 기록)
nice -n 19 $P reeval.py --algo reinforce --B 3 ; nice -n 19 $P reeval.py --algo ppo --B 3
nice -n 19 $P base_rerun.py --mu_mult 0.5 --B 3
# REINFORCE B=2 (기존 sel.json 설정, 5 fold x 5 seed)
nice -n 19 $P ~/aecrl/algos/reinforce/run_job.py --lr 0.001 --G 4 --mu_mult 0.5 --B 2 --arms DEP --fold 0 --seed 0 --out runs/rf_B2/f0_s0
nice -n 19 $P direct.py --mu_mult 0.5 --B 3 ; nice -n 19 $P direct.py --mu_mult 0.0 --B 3   # x-only 기대 효용 MLP 라우터
# 분석
$P compare.py --mu_mult 0.5 --B 3 --tag main     # C1
$P c2_horizon.py                                  # C2
$P c3_diversity.py                                # C3
$P a5_cost.py                                     # A5
$P figs.py
```

파일: `results/c1_main.{md,json}`, `results/c1_main_clip.npz`(clip별 효용), `results/c2_horizon.{md,json}`, `results/c3_diversity.{md,json}`, `results/a5_cost.{md,json}`, `figs/*.png`, 원자료 `runs/`(서버만).
