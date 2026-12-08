# COURSE_PROJECT_FINAL_RESULTS — 강화학습 수업 프로젝트 최종 결과 정리

작성 2026-11-30. 이 문서는 프로젝트 전체(Phase 1 → Phase 2 → SeqEditEnv → tool-level → active editing)의 결론을 한곳에 모은다. 수치는 각 원문서에서 그대로 옮겼고 새로 계산한 값은 없다. 원문서 위치는 표마다 적었다.

## 0. 한 줄 결론

- **RL은 학습했고, 비용 반영 점수에서는 기존 LLM 에이전트를 넘었다.** CascadeEnv에서 REINFORCE의 J_μ − E15 = +1.33 [+0.70, +1.99]다. 이득은 "언제 실행하지 않을지"를 배운 데서 왔다(비용 −48~58%).
- **편집 품질(J) 자체는 올리지 못했다.** μ = 0에서 어떤 RL도 E15와 구분되지 않는다(PPO +0.48, Holm p 0.099).
- **"순차 RL이 필요한가"를 사전 등록 게이트로 세 번 따로 시험했고, 세 번 모두 아니었다.** SeqEditEnv는 G1–G5가 모두 실패했다. tool-level은 조건을 만족하는 문제가 없었다. Active editing은 Case A였다.

## 1. 증거 등급 (읽기 전에)

| 등급 | 뜻 | 해당 결과 |
|---|---|---|
| 확증(사전 지정) | 결과를 보기 전에 정한 검정 | Phase 1 PPO P1·P2, SeqEditEnv G1–G5, active editing G1–G5(test 1회) |
| 탐색적 | 사후 비교, 여러 설정 중 선택 | REINFORCE의 J_μ 이득, 대부분의 알고리즘 비교, Phase 2, 모방·오프라인 파일럿 |
| test 1회 (사전 고정) | 계획을 FREEZE.json에 고정한 뒤 1회 평가 | **과목 RL-test 300 (2026-12-07).** RL-test 300은 평가 계획 `aecrl/FREEZE.json`을 먼저 커밋한 뒤 2026-12-07에 한 번 평가했다(`aecrl/runs/final/FINAL_TEST.md`). REINFORCE − E15 J_μ +2.26 [+0.68, +3.98](Holm .009), − rule_cascade +1.86(Holm .008)은 재현됐고, 사전 정지 분류기(+0.74)·DP plug-in(+0.52) 대비 우위와 사전 등록 P1(동등성)·P2(PPO − E15 품질, Holm .11)는 확인되지 않았다. Phase 1의 나머지 결과는 RL-dev 1,347의 5-fold OOF다 |

- 주의: Phase 1의 TF-IDF/SVD/스케일러는 outer-train(inner-val 포함)에 맞췄으므로 엄밀한 nested CV는 아니다.
- E15는 전체 1,686 clip을 보고 고른 조건이라 기준선이 부풀어 있다(winner's curse). E15 대비 비교는 RL에 불리한 쪽으로 기운다.

## 2. 환경 설계 (핸드아웃 "데이터로 환경 설계")

| 환경 | 데이터 | 상태 / 행동 / 보상 | 원문서 |
|---|---|---|---|
| **CascadeEnv** (주 환경) | GC-4/MMAE eval 1,686 clip의 실제 편집 로그. RL-dev 1,347 / RL-test 300(2026-12-07 1회 평가) | 상태 149차원(지시 54 + 예산 3 + 관측 90 + 2). 마스크된 행동 7개(CALL ×3, SUBMIT ×3, identity). γ = 1. 보상: CALL −μc, SUBMIT R_ij. J = 0.5·IF + 0.5·CR, J_μ = J − 100·μ·C̄. μ* = 0.10186/분 | `MDP_FORMULATION.md`, `INTEGRATED_RESULTS.md` |
| SeqEditEnv | 120-clip 파일럿(실제 편집 서비스 + judge) | INITIAL_EDIT, REROUTE, REPAIR_VERIFY, UNDO, STOP | `phase2/seqenv/GATE_FINAL_RESULTS.md` |
| Tool-level | DSP 16종 + CPU 분리기, 726 노드 | 도구 단위 행동, CPU 대리 보상 | `phase2/toolrl/RESEARCH_PIVOT_PLAN.md` |
| Active editing | 실제 RL-dev 배경 + 생성음 38종, 720 인스턴스(train 360/val 120/test 240) | 행동 38개(Read 3 · 구간 이득 편집 33 · UNDO · STOP). 보상 −λ·CPU s + 종료 시 dB 품질 | `phase3/active/ACTIVE_EDITING_MDP.md` |

## 3. 주 결과 — CascadeEnv (RL-dev OOF 1,347, seed 5개)

### 3.1 비용 반영 (P1: B = 3, μ = 0.5μ*)

| 정책 | J | J_μ | 비용(분/clip) | vs E15 |
|---|---:|---|---:|---|
| **REINFORCE** | 63.36 | **62.69** | 0.130 | **+1.33 [+0.70, +1.99]** |
| **PPO-clip** | 62.82 | **62.29** | 0.105 | +0.93 [+0.22, +1.67] |
| CQL (wide) | 63.24 | 61.77 | 0.289 | +0.41 [−0.08, +0.91] |
| BC (wide) | 63.04 | 61.72 | 0.260 | +0.36 [−0.12, +0.83] |
| Double DQN | 62.01 | 60.57 | 0.282 | −0.79 [−1.50, −0.08] |
| naive offline DQN | 62.41 | 60.16 | 0.443 | −1.21 [−1.89, −0.49] |
| rule_cascade / prestop / DP plug-in / **E15** / identity | 63.08 / 62.78 / 63.17 / **62.64** / 60.09 | 61.81 / 61.74 / 61.57 / **61.36** / 60.09 | | |

- REINFORCE는 가장 강한 단순 규칙도 넘었다: rule_cascade +0.88 [+0.29, +1.48], prestop +0.95, DP plug-in +1.13.
- 이득 분해(vs E15, 점차이 회계): REINFORCE +1.33 = J 점차이 +0.72 + 비용 +0.61. PPO +0.93 = J 점차이 +0.19 + 비용 +0.74. J 점차이는 검정하지 않은 값이며 품질 개선 주장이 아니다(μ=0에서 RL − E15는 모두 비유의).
- **한계:** 분류기 고정비(13.6 s)까지 비용에 넣으면 REINFORCE − E15 = +0.41 [−0.22, +1.08], Holm p 0.21로 유의하지 않다(`presentation/VERIFIED_NUMBERS.md`).
- 확증 검정(PPO만 사전 지정): P1 PPO와 DP plug-in의 동등성 TOST는 p = 0.1385로 동등 판정에 **실패**했다. P2(μ = 0) PPO − E15는 +0.48 [+0.00, +0.97], Holm p 0.099로 **유의하지 않다**.

### 3.2 학습이 실제로 일어났는가

| 알고리즘 | 정상 보상 − 보상 셔플 (μ = 0.5) |
|---|---|
| REINFORCE | **+2.09 [+1.58, +2.61]** |
| PPO | **+1.73 [+1.25, +2.23]** |
| Double DQN | +1.04 [+0.58, +1.50] (seed 단위 Welch, `presentation/VERIFIED_NUMBERS.md` §4) |

보상 셔플은 clip 특징과 보상의 연결만 끊는다. 정상 학습이 1~2점 높다는 것은 정책이 clip마다 다른 신호를 보고 판단했다는 뜻이다.

### 3.3 왜 품질은 오르지 않았나 (Phase 2)

- **순차성이 없다.** 두 번째 CALL을 쓰는 비율이 0–0.3%라 사실상 1단계 문제다. REINFORCE − direct_mlp(1단계 지도) = +0.39 [+0.10, +0.69]이고 PPO는 −0.01이다.
- **주된 IF 손실은 잘못된 사전 정지다.** 전체 clip 중 REINFORCE 19.4%, PPO 24.6%가 실행해야 할 때 멈췄다. 사전 정지 중 오류율은 47–49%다.
- **보상·상태·일반화를 바꿔도 소용없었다.** 보상 가중치 20개 조합 어느 것도 IF에서 E15를 넘지 않았다. 상태 제거 실험도 마찬가지였다(`phase2/{reward,state,generalization}/`).

## 4. 추가 연구 — "순차 RL이 정말 필요한가"를 세 번 시험

| 연구 | 사전 등록 | 핵심 수치 | 판정 | 원문서 |
|---|---|---|---|---|
| **SeqEditEnv**(실제 편집 서비스 + judge, 120 clip) | sha `fa6027ea…`, G1–G5 | 수리 headroom G1 +2.23 [+0.41, +4.10](Holm 0.09). 관측 정책 G3 −2.60. 같은 오디오 judge 재채점 \|Δ\| 9.8점 ≈ 행동 효과 | **G1–G5 모두 실패.** 병목은 결과 분산과 관측 불가능성 | `phase2/seqenv/GATE_FINAL_RESULTS.md`, `FAILURE_ANALYSIS_V3.md` |
| **Tool-level**(DSP·CPU 분리기) | V0–V4 계획 | 도구는 결정적이고 제어 가능. 그러나 완전 트리 3개 중 2개에서 greedy = DP. 대리 지표–judge IF ρ ≤ 0.27 | **조건을 만족하는 문제가 없었다.** RL 학습하지 않음 | `phase2/toolrl/*.md` |
| **Active editing**(통제 환경, 정답 dB) | sha `34ff0afb…254d`, FREEZE `e3680ae4…d264`, test 1회 | 정보 가치 G1 +0.18 [0.00, 0.38], H4 − H1 +0.09, RL − 최강 비-RL +0.49 [−0.10, 1.09](Holm 0.149) | **Case A: 순차 RL 불필요** | `phase3/active/FINAL_ADDITIONAL_EXPERIMENT_REPORT.md`, `RL_NECESSITY_ANALYSIS.md` |

### 4.1 Active editing test 결과 (J, dB)

| 정책 | J |
|---|---|
| 신탁 O1 (정답을 미리 앎, 배포 불가) | 6.64 (Read 0.05회) |
| REINFORCE (5 seeds) | 0.80 (Read 0회) |
| REINFORCE, H = 1 / Read 금지 | 0.71 / 0.62 |
| PPO | 0.61 |
| Immediate Greedy B4 (사전 규칙의 최강 비-RL) | 0.30 |
| B4 Read 금지 / H1 (사후) | 0.55 / 0.60 |
| STOP | 0 |
| DQN / DDQN | −0.70 |
| BC / DAgger / BC→PPO (탐색적) | −0.64 / −0.61 / −0.48 |
| Always-Read / Greedy VOI | −2.54 / −3.20 |

- val → test에서 REINFORCE가 1.51 → 0.80으로 줄었다. val 선택 편향과 새 그룹 일반화 손실이 섞여 있다.
- 사전 등록 뒤 바꾼 것은 D1–D8로 기록했다. 특히 D1(SNR을 +3/+9/+15 dB로 바꿈. 처음 환경은 STOP이 항상 최적인 퇴화 환경)과 D7(R0 Q-learning 스텝 크기를 count 기반으로 바꿈)이다.

### 4.2 세 연구에 공통된 원인

1. **행동 효과보다 잡음이나 관측 부족이 크다.** SeqEditEnv에서는 judge 재채점 잡음(≈ 9.8점)이 행동 효과와 비슷했다. Active editing에서는 Read 관측이 에너지 특징보다 나은 위치 정보를 주지 못했다.
2. **좋은 정책이 1단계로 줄어든다.** CascadeEnv에서는 두 번째 CALL이 0–0.3%였다. Tool-level에서는 greedy = DP였다. Active editing에서는 H1 ≈ H4였다.
3. **정답을 아는 상한과 배포 가능 정책의 간격은 크다.** 이 간격은 RL로 메워지지 않는다. Active editing에서 신탁은 6.64, 정책은 0.80이었다. 간격은 학습 방법이 아니라 환경·도구의 정보 한계에서 온다.

## 5. 강의 이론과 연결된 관찰 (탐색적)

| 강의 | 관찰 |
|---|---|
| 05 밴딧 | LinUCB/LinTS의 bandit feedback판이 full-info판보다 0.3~0.6 낮다 = 탐험 비용 |
| 06 DQN | Double DQN은 학습은 되지만(+1.2~1.6) 대조군을 못 넘는다. 과대추정 편향은 +0.07로 작다 |
| 07 REINFORCE | 학습률이 지배적이다. V baseline과 RLOO baseline 차이는 ±0.1이다 |
| 09 PPO | KL 0.001~0.004, clip fraction 2~4%로 신뢰 영역이 정상이다. 조기 종료가 필수다(train 67.6 vs val 62.2) |
| 11 모방학습 | BC가 자기 전문가보다 −0.94 낮다(오류 누적). DAgger − BC = +0.03. 신탁을 모방하면 실패한다(정보 비대칭) |
| 12 오프라인 RL | 오프라인 DQN의 Q가 10⁶–10⁸로 폭발하고 CQL이 이를 억제한다(+4.06 dB). CascadeEnv에서도 naive offline DQN이 행동 정책보다 나빠졌다 |
| 04 Q-learning | 고정 α에서는 지연된 Read 가치를 못 배웠다. Robbins–Monro(count) 일정에서는 정확한 DP와 일치했다(D7) |

강의자료 대응은 덱 60장(A18)과 `presentation/MATH_AND_IMPLEMENTATION.md`에 있다.

## 6. 보고서·발표에 쓸 주장과 쓰지 않을 주장

**쓴다**
- "비용 인지형 RL 에이전트가 기존 LLM 편집 에이전트와 비슷한 품질을 실행 비용 48~58% 절감으로 달성해, 비용 반영 점수에서 우수했다(dev OOF, 탐색적)."
- "보상 셔플 대조로 정책이 clip별 신호를 학습했음을 확인했다."
- "세 개의 사전 등록 연구에서 순차 RL의 이득을 찾지 못했다. 병목은 알고리즘이 아니라 관측 정보와 결과 잡음이다."

**쓰지 않는다**
- 편집 품질(J, IF)을 RL이 올렸다는 주장
- PPO가 E15를 "이겼다"는 주장(Holm p 0.099)
- PPO가 DP plug-in과 "동등하다"는 주장(TOST 실패)
- RL-test 300에서 REINFORCE가 분류기·DP plug-in보다 낫다는 주장(재현 안 됨)
- Active editing 결과를 실제 벤치마크(IF/CR/EMR) 결과로 쓰는 것(통제 환경의 정답 dB다)

## 7. 한계

- 주 결과는 dev OOF다. RL-test 300 1회 확인에서는 E15·규칙 정책 대비 우위만 재현됐다(n = 300 최소 검출 효과 ≈ 3.2 J). OOF 검정력: 최소 검출 효과 ≈ 1.5 J.
- 분류기 고정비를 넣으면 J_μ 이득이 유의하지 않다.
- 대부분의 비교는 탐색적이다. inner-val 216 clip의 잡음 때문에 HP 선택에 낙관 편향이 있다(0.1~0.7 J).
- Active editing은 통제 환경(구간 이득 편집만, CLAP 창 검출 Read만)이다. 더 강한 도구에서는 결론이 달라질 수 있다. 실제 오디오 판정은 judge가 필요해서 하지 않았다.

## 8. 제출 전 남은 일 (사용자)

- (완료, 2026-12-07) 발표자료(`presentation/Reinforcement_Learning_Project_Final.pptx`)에 이름, 학번, GitHub URL, 제출일, 모델 URL을 넣고 PDF를 다시 내보냈다.
- GitHub 저장소를 만들고 모델 묶음(`release/model_bundle.tar.gz`, 약 56 MB)을 올린다. (완료) `table.npz`는 2026-12-07 공개했다.
- `docs/CODE_PROVENANCE.md` 2부의 학생 확인 항목을 확인한다.
- Active editing 결과는 Final 덱 25장(본문 요약)과 58·59장(부록 A17)에 반영했다(§4.1 표 + "Case A").
- 제출 기한 12/9를 확인한다.
