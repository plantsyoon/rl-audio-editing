# FREEZE (sealed 평가 전 고정)

- 고정 시각: 2026-12-01 22:52:23 KST (`date`). sealed 69 는 이 시각까지 열지 않았다.
- docs/FREEZE.json sha256 458d0f35d17a…, PROTOCOL.md 73a8c0b4b506…, split.json 80cdaad3…
- 코드 sha256: lib.py 8ef98fdc5a2d, run_cv.py 62e0fe0e00bb, run_pol.py c9105d9e880a, build_freeze.py 976734f75f3c, run_sealed.py 2c78082a21de
- 이 아래 설정은 OOF 결과 (results/cv_*.json, pol_*.json) 와 PROTOCOL 2 절 규칙으로만 정했다. sealed 평가 뒤에는 고치지 않는다.

## 12-02 09:55:24 정정 (설정은 바꾸지 않음)
- 12-01 22:52 첫 실행은 22:56 에 GB1 mv 참고 평가에서 멈췄다 (SEALED_ABORT rc 1). GB1 mv 한 클립 (69e897fb…) 한 행동의 확인기 pk 목록에 None 이 하나 있었다. c11 sealed 값은 메모리에서 계산됐으나 파일로 쓰이거나 출력되기 전에 멈춰 아무도 보지 않았다.
- 고침: lib.py feats 가 None 을 뺀다 (sha 4442a7739c50, 옛 8ef98fdc5a2d). 옛 lib 와 견주어 c11·GB1 전체 1,116 (행, 특징 집합) 의 특징이 같고, 다른 것은 그 한 행 × 3 뿐이다. FREEZE.json 은 그대로 (458d0f35d17a). 같은 seed 로 다시 돌린다.

## 고정한 것
| 항목 | c11 (주) | GB1 (참고) |
|---|---|---|
| 최종 RM | emp (EM 확률 로지스틱) C=1, F2 | emp C=1, F0 |
| 최종 정책 | M3 (τ=0.5 문턱 교체) | M2 (argmax) |
| KL 계수 β (M4–M7) | 0.3 (M5GT 는 3) | 0.3 |
| π_ref | 기준 행동 0.9 + 균등 0.1 | 같음 |
| 주 지표 | ΔJ, J = (IF + CR)/2, 기준 정책 대비 | 같음 |
| 보조 지표 | ΔEM, ΔIF, ΔCR, 교체·잘못 교체·바른 교체 비율, KL(π‖π_ref) | 같음 |
| 통계 | 원본 묶음 부트스트랩 5000, seed 0, 95% 구간. 정책 학습은 seed 0–4 분포 평균 | 같음 |
| 성공 | sealed ΔJ > 0 이고 구간 하한 > 0 | 참고값만 |

비교군 (같은 학습 자료, 같은 특징, 같은 π_ref, 같은 평가):
기존 확인기 RM0 argmax / 직접 지도학습 RM6 (J 회귀) / BT 선호 RM / 주 (고른 RM + 고른 정책) / 고른 RM argmax / M4 정확한 KL 해 / M5 REINFORCE-KL / M6 PPO-KL / M7 DPO / M5GT 심사기 보상 REINFORCE (보상 모델 없음).

## 선택 편향
- c11 주 설정은 보상 모델 설정 70 개 × 정책 7 개 = 490 조합 가운데 OOF ΔJ 최대로 골랐다 (GB1 은 76 × 7 = 532). 정책 학습 β 는 3 개 중 골랐다.
- 그래서 OOF ΔJ (c11 +0.96, GB1 +1.85) 는 낙관적이다. 같은 자료에서 고르고 잰 값이므로 실제 효과의 추정으로 쓰지 않는다. sealed 69 값만 확증 값이다.
- 많은 조합의 OOF ΔJ 가 ±1 안에 몰려 있어, 1위와 다른 상위 설정의 차는 잡음 크기 안이다.

## 정해 둔 해석 (결과 보기 전)
- 효과 분리: 보상 모델 = RM0 대 고른 RM argmax / 선호 학습 = BT 선호 RM 대 RM6 직접 회귀 / KL 규제 = 고른 RM argmax 대 M4 / RL 정책 학습 = M5·M6 대 M4 (M4 가 상한, KL(M4‖M5) 로 근사 오차) / DPO = M7 대 M4 / 보상 모델 없이 RL = M5GT / 잘못 교체 감소 = 각 비교군의 잘못 교체 비율.
- 주 결과가 성공 조건을 못 넘으면 "확증 실패" 로 적고, 다른 비교군 가운데 좋아 보이는 것을 골라 주 결과로 바꾸지 않는다.
