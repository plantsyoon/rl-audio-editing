# FINAL_ADDITIONAL_EXPERIMENT_REPORT — "Is Sequential RL Actually Necessary? — Budgeted Active Audio Editing via RL"

작성 2026-11-30. 과목 프로젝트와 별도의 추가 연구다. 위치: `~/aecrl/phase3/active/`(서버), 로컬 `audio_rl/phase3/active/`.

## 한 줄 결론

정답이 알려진 통제 환경(실제 RL-dev 배경 + 실제 생성음, 실제 CLAP Read 도구, 실제 DSP 의미의 구간 이득 편집)에서 사전 등록 판정은 **Case A**다.

- Read(정보 획득)에 가치가 없었다: 관측 이득 +0.18 dB [0.00, 0.38]. 학습된 정책은 Read를 한 번도 쓰지 않았다.
- 순차 계획 이득이 없었다: H4 − H1 = +0.09 [−0.14, 0.30].
- RL은 최강 비-RL과 구별되지 않았다: +0.49 [−0.10, 1.09].
- **이 환경에서 순차 RL은 필요하지 않았다.** 이것은 실제 벤치마크(judge) 결과가 아니다.

## 무엇을 했나

1. **READ_TOOL_AUDIT**:
   - Read 5종을 CPU에서 실측했다(detect 1.43 s, describe 1.59 s, transcribe 7.7–8.1 s, analyze_music 2.3 s).
   - perception 캐시(2,280파일, 1,892 clip)를 재고 조사했다. 경로 키라서 새 오디오에는 재사용할 수 없다.
   - 실제 trace에서 Read가 편집 구간을 정한 비율은 12%였다.
2. **환경**(CONTROLLED_ENV_DESIGN, ACTIVE_EDITING_MDP):
   - 인스턴스 720개(train 360 / val 120 / test 240, 그룹 분할).
   - 행동 38개(Read 3 · 편집 33 · UNDO · STOP).
   - Read 관측은 실제 perception 코드와 160/160 일치한다.
   - 품질은 정답 대비 dB 개선이다.
   - SNR을 한 번 고쳤다(D1, 퇴화 환경).
3. **사전 등록**(PREREG_EXPERIMENTS, sha 34ff0afb…): 게이트 G1–G5와 Case A–D를 정했다. 변경 기록은 D1–D8이다.
4. **실험**: 기준선 9종, 신탁 3종(H 1–5, λ 3종), R0 표 기반 검증, RL 4종 × 5 seeds, 제거 실험 5종, H = 1 RL. 탐색적으로 BC, DAgger, BC→PPO, 오프라인 BC·DQN·CQL × 3 데이터셋.
5. **독립 확인**: FREEZE(sha e3680ae4…d264) 뒤 test를 한 번 평가했다.

## 핵심 수치 (test 240, J dB)

| | J |
|---|---|
| 신탁 O1 (정답 미래) | 6.644 (Read 0.05회) |
| REINFORCE (5 seeds) | **0.796** (Read 0회, 편집 0.48개) |
| REINFORCE, Read 금지 | 0.616 |
| REINFORCE, H = 1 | 0.708 |
| PPO | 0.614 |
| B4 Immediate Greedy (사전 규칙의 최강 비-RL) | 0.304 |
| B4 Read 금지 / H1 (사후) | 0.554 / 0.595 |
| STOP | 0.000 |
| DQN / DDQN | −0.70 / −0.70 |
| BC / DAgger / BC→PPO (B4 전문가) | −0.64 / −0.61 / −0.48 |
| BC (신탁 전문가) | −0.84 |
| Always-Read | −2.54 (absent −19.9) |
| Greedy VOI | −3.20 |
| 오프라인 BC / CQL / DQN (narrow) | −0.37 / −0.43 / −4.49 |

게이트: G1 실패 · G2 수치 통과(읽지 않아서 이김) · G3 실패 · G4 실패(신탁 상한 +0.91만 통과) · G5 실패 → **Case A.**

## RQ 답

- **RQ1** 적응형 정보 획득: 이 환경에서는 유용하지 않다.
  - 정보원(CLAP 1 s 창, 상대 임계)이 에너지 특징보다 위치 정보를 거의 더 주지 못한다.
  - "없음"을 말하지 못한다.
  - 비용(1.43 dB)이 이득보다 크다.
- **RQ2** 미래를 고려한 순차 정책: 정답을 알면 +0.9 dB 가치가 있다. 배포 가능한 관측으로는 끌어내지 못했다(H1 ≈ H4).
- **RQ3** RL vs 지도·모방:
  - RL scratch(0.61–0.80)가 모방(BC, DAgger, BC→PPO, 신탁 BC: −0.48 ~ −0.84)보다 1.1–1.6 dB 낫다(탐색적).
  - 최강 비-RL과는 구별되지 않는다.
  - 모방이 실패한 이유: 배포 가능 전문가는 BC로도 재현되지 않았고(−0.94 [−1.72, −0.20]), 신탁은 정보 비대칭 때문에 모방할 수 없었다.
- **RQ4** 새 오디오·새 음원: 순위는 대체로 유지되고 크기는 val의 약 절반이다. 새 지시 문구는 시험하지 않았다.

## 강의 이론과의 연결 (페이지를 직접 확인함)

- BC 오류 누적 [11 p.8–10]: BC가 전문가보다 0.94 dB 낮았다(train 정확도 92%).
- DAgger [11 p.24/26]: 분포 이동을 고쳐도 이득이 없었다(+0.03). 신탁 DAgger는 정보 비대칭 때문에 val이 나빠졌다. 전문가 질의 비용 1,004 s.
- BC는 전문가를 넘으려 하지 않는다 [11 p.27]: RL이 전문가 B4를 넘었다(0.80 vs 0.30).
- 오프라인 외삽 오차와 Q 폭발 [12 p.6–9]: 세 데이터셋 모두 Q가 10⁶–10⁸로 커졌다. CQL은 억제했다 [12 p.15–17]. "범위 > 품질" [12 p.10]은 행동 38개 환경에서 재현되지 않았다. OPE의 어려움 [12 p.25] 때문에 검증은 환경 접근으로 했다고 명시했다.
- 탐험과 Q-learning [04 p.33]: 고정 α와 감소 ε로는 지연된 Read 가치를 학습하지 못했다. Robbins–Monro 일정에서 정확한 DP와 일치했다.

## 한계 (반드시 함께 읽을 것)

- 통제 환경 결과일 뿐이다. 실제 벤치마크(judge IF/CR/EMR)와 실제 오디오 판정은 하지 않았다(GPU 금지, NO_GPU_LAUNCH).
- 편집 도구가 구간 이득뿐이다(분리·생성 없음). Read 도구는 CLAP 창 검출뿐이다. 더 강한 도구에서는 결론이 달라질 수 있다.
- 대상은 생성음을 실제 배경에 더한 것이고, SNR은 +3/+9/+15 dB의 전경 소리다(D1).
- 오프라인과 일부 모방 실험은 seed 1개짜리 파일럿이다.
- 디스크: 이 연구의 출력은 398 MB다(≤ 10 GB). GPU를 쓰지 않았고, `~/aec-work`에 쓰지 않았다(읽기와 import만).

## 산출물

- 문서: READ_TOOL_AUDIT, CONTROLLED_ENV_DESIGN, ACTIVE_EDITING_MDP, PREREG_EXPERIMENTS(+ .sha256), PREREG_DEVIATIONS, INFORMATION_VALUE_RESULTS, BASELINE_COMPARISON, RL_TRAINING_RESULTS, NON_MYOPIC_VALUE_ANALYSIS, RL_NECESSITY_ANALYSIS, IMITATION_LEARNING_RESULTS, DAGGER_RESULTS, OFFLINE_RL_RESULTS, BC_RL_FINETUNING_RESULTS, DATA_COVERAGE_ANALYSIS, EXPERIMENT_SELECTION, CONTRIBUTION_DECOMPOSITION, STRONG_BASELINE_COMPARISON, INDEPENDENT_EVALUATION, FREEZE.json.
- 코드: `scripts/`(env_core, build_env, validate_env, active_env, policies, oracle_all, run_templates, supervised, rl_train, tabular, il_offline, final_eval, analyze_final, extra_contrasts, make_figs 등).
- 결과: `results/`(FINAL_ANALYSIS.json, EXTRA_CONTRASTS.json, final/*.jsonl, oracle, templates, supervised, figs/*.png).
- 체크포인트와 로그: `runs/*/`(best.pt, log.jsonl, summary.json). 데이터: `data/`(instances.jsonl, inst/*.npz, offline/*).
