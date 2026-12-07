# GATE_PRELIMINARY_RESULTS — smoke 15 clip (참고용, 결정에 쓰지 않음)

- 작성 2026-11-28 13:40. 사전 등록 `PREREG_GATES.md` §0에 따라 **smoke의 G1–G5는 참고값**이다. 판정은 120-clip(`GATE_FINAL_RESULTS.md`)에서 한다.
- 원자료와 재현 명령:
  - `results_gates_smoke.json`, `results_headroom_smoke.json`, `tables_smoke.md`
  - `python gates.py --tag smoke; python headroom.py --tag smoke; python make_tables.py smoke`
- 점수는 STOP-here 출력(preserve 뒤)에 대한 것이다. judge 설정은 기록된 점수와 같다(bf16 TP4, vLLM 0.28.0, 3표). util만 0.88이고, VRAM 편차는 PREREG_DEVIATIONS에 적었다.
- 비용은 **라우터 호출의 실측 wall 전체(분)**다. μ_pts = 5.09점/분. Phase 1의 도구 횟수 비용 모형보다 비싸게 잡힌다.

## F4 judge 검증 — 통과

원본(S0) 15개를 다시 채점해 table.npz의 identity 점수와 비교했다.
- clip 단위 Pearson r = **0.967**.
- 평균: 기록 61.47, 재채점 62.36. 차이 +0.89, 평균 절대차 3.12.
- 기준(r ≥ 0.60, |평균 차| ≤ 3.0)을 만족한다. 이후 새 점수를 쓴다.

## 게이트 (참고, n=15 clip)

| 게이트 | 값 [95% CI] | p_Holm | 기준 충족 |
|---|---|---:|---|
| G1 수리 headroom(crossfit, 비용 제외) | +7.21 [+1.64, +13.74] | 0.042 | 충족 |
| G2 clip별 최선 S1 행동 − 최선 고정 행동 | +2.44 [−4.40, +10.36] | 1.0 | 미충족(CI가 0 포함). 최선 행동이 최빈 행동과 다른 clip 40% |
| G3 S1 관측 CV 정책 − 최선 고정 | +1.23 [−2.73, +4.95] | 1.0 | 미충족. 관측 가치 +0.36 [−3.34, +4.46] |
| G4 lookahead − greedy (상한 분석) | +1.77 [−0.04, +4.30] | 0.25 | 미충족. S1 선택이 다른 clip 33% |
| G5 CV 정책 − initial-only (비용 포함) | +5.07 [−2.60, +13.23] | 0.59 | 미충족 |

## smoke에서 보인 것 (참고)

- **초기 편집이 평균적으로 원본보다 나쁘다.** V(maj): S0 62.36, S1 56.38.
  - 최선 고정 행동은 UNDO(= 원본 제출)다. 비용 포함 U(v23): UNDO 55.84, STOP 52.0, REROUTE 52.39, REPAIR_VERIFY 50.16.
  - 이 15 clip은 multi-instruction, multi-round, multi-part 중심이다. C3에서 identity가 E15에 가까웠던 범주들이다.
- **재실행 잡음이 행동 차이만큼 크다.**
  - 같은 설정·다른 seed의 S1r − S1 평균 |차| = 8.58점.
  - REPAIR_VERIFY − REROUTE의 평균 |차| = 10.72점.
- 수리 headroom(G1)은 있다. 그러나 이 상한(노드 최대 2–7개 중 고르기)에는 run 잡음에서 온 몫이 섞여 있다. judge 잡음은 crossfit이 걷어 내지만 run 잡음은 걷어 내지 못한다.
- RQ3(참고): S1 품질(v1)이 낮을수록 REROUTE 이득(v23)이 크다(상관 −0.54).
  - 품질 하위 절반 +12.1, 상위 절반 −0.7.
  - 하위 절반에서는 RV − RR = −8.1이다.
  - 상태에 따라 고를 행동이 달라질 여지를 시사하지만, 15 clip이라 결론을 내리지 않는다.
