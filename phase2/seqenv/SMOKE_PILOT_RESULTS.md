# SMOKE_PILOT_RESULTS — 15 clip 실제 분기 트리 (실행 가능성)

- 작성 2026-11-28 12:30. 원자료 `pilot/smoke/`, 통계 `results_tree_stats_smoke.json`(`tree_stats.py smoke`).
- 판정 기준은 `PREREG_GATES.md` §2다(sha256 fa6027ea…, 11:55:47 등록).
- **이 문서는 점수 없이 판정할 수 있는 것만 담는다.** judge 점수(F4, G1–G5 참고값)는 judge 단계(편집 서비스를 내린 뒤) 이후에 `GATE_PRELIMINARY_RESULTS.md`로 따로 쓴다.

## 설계 (실제로 돌린 것)

- clip: RL-dev 무작위 15개. multi-instruction 4, multi-round 4, multi-part 4, single 3. 단일 입력이고, 120-clip 표본의 앞부분이다.
- clip마다 노드 9개:
  - S0
  - S1(INITIAL_EDIT)
  - S1r(INITIAL_RETRY, seed 7)
  - S1.RR, S1.RV
  - S1.RR.RR, S1.RR.RV, S1.RV.RR, S1.RV.RV
- 모든 노드에 대해 STOP 출력(preserve 뒤)을 만들었다.
- 합계: 노드 135개, 라우터 호출(전이) 120회, FINALIZE 135회.

## 실행 가능성 판정

| 기준 | 결과 | 판정 |
|---|---|---|
| F1 라우터 호출 성공률 ≥ 90% | 120/120 = 100% | 통과 |
| F2 같은 부모에서 나간 가지의 입력 md5 = 부모 state_id | 120/120 = 100% (S0에서 나간 INITIAL 30 포함, 모든 호출) | 통과 |
| F3 `~/aec-work`에 새 파일 0개 | 0개(`find -newer`, AuK 저장소 포함) | 통과 |
| F4 judge 검증(identity 재채점 vs 기록) | (13:37 판정) smoke 15 clip: r 0.967, 평균 차 +0.89. 120 clip: r 0.896, 평균 차 +0.24 | 통과 |

## 관측된 사실 (점수 없이)

| 행동 | 실행 수 | 실제로 파형을 바꾼 비율 | no-op 비율 | wall 평균 / 중앙값(초) | 시간 구성 평균(초): LLM / 청취 / 도구 / 기타 |
|---|---:|---:|---:|---|---|
| INITIAL_EDIT | 15 | 93% | 7% | 46.8 / 30.7 | 3.0 / 0.5 / 43.1 / 0.2 |
| INITIAL_RETRY (seed 7) | 15 | 87% | 13% | 47.7 / 24.8 | 2.8 / 0.5 / 44.1 / 0.2 |
| REROUTE | 45 | 93% | 7% | 55.7 / 45.6 | 2.9 / 0.4 / 52.2 / 0.2 |
| REPAIR_VERIFY | 45 | 29% | **71%** | 29.6 / 1.4 | 1.6 / 0.7 / 27.3 / 0.1 |

- **분기에서 결과가 실제로 갈린다.** 행동 두 개를 실행한 분기점 45곳 중 41곳(91%)에서 두 가지의 STOP 출력 파형이 다르다.
- **2단계 후속 결정**(S1 → 수리 → 수리)이 15 clip 전부에 있다.
- **같은 설정 재실행**(S1 vs S1r, seed만 다름) 15쌍 중 STOP 출력이 같은 것은 27%(4쌍)뿐이다. 라우터 run 변동이 크므로, 행동 사이 차이를 해석할 때 이것을 기준으로 삼아야 한다(점수 비교는 judge 뒤).
- REPAIR_VERIFY의 71%는 no-op이다. 청취기가 '빠진 항목 없음'이라고 답한 경우이고, 'no' 답 수는 평균 0.47개다. 이 행동은 싸지만(중앙값 1.4초) 대부분 상태를 바꾸지 않는다.
- 시간의 대부분(약 90%)은 도구 실행이다. 라우터 LLM은 호출당 약 3초, 청취기는 0.5초다.
- 동시 라우터 워커 8개에서 SAM(GPU2) 하나가 병목이다. 처리량은 분당 6–8 전이다.
- preserve: 적용 68 노드, 길이 변경 편집이 있어 건너뜀 43 노드, 편집 없음(원본 그대로) 24 노드.
  - 길이를 바꾸는 편집(generative_edit, cut, swap 등)이 있으면 원본 복원이 되지 않는다. 라우터 규칙 그대로다.
- S1에서 쓰인 도구: residual 8, generative_edit 4, separate 3, volume 2, gain_stem 2, generate_sound 2, swap 1, cut 1.

## 결론

- F1–F3을 통과했다. 120-clip 수집은 이미 진행 중이다(PREREG_DEVIATIONS 1행).
- 점수 판정(F4, G1–G5)은 judge 단계 뒤에 한다.
