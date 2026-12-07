# 표 (smoke), clip 15개

## F4 judge 검증 (원본 재채점 vs table.npz identity)

n=15, Pearson r=0.967, 기록 평균 61.47, 재채점 평균 62.36, 평균 차 +0.89, 평균 절대차 3.12 → 통과

## 게이트

| 게이트 | 지표 | 값 [95% CI] | n | p | p_Holm | 기준 | 판정 |
|---|---|---|---:|---:|---:|---|---|
| G1 | crossfit best repaired node - S1 (v23, no cost) | +7.21 [+1.64, +13.74] | 15 | 0.0084 | 0.0420 | mean>=2.0 & lo>0 | 통과 |
| G2 | per-clip crossfit best S1 option - best fixed option (v23, cost incl.) | +2.44 [-4.40, +10.36] | 15 | 0.5470 | 1.0000 | mean>=1.0 & lo>0 & differ>=30% | 실패 |
| G3 | 5-fold CV ridge policy on S1-observable features - best fixed option (v23, cost incl.) | +1.23 [-2.73, +4.95] | 15 | 0.5540 | 1.0000 | mean>=0.5 & lo>0 | 실패 |
| G4 | tree lookahead - greedy (v1 select, v23 eval, cost incl.) [upper-bound analysis] | +1.77 [-0.04, +4.30] | 15 | 0.0618 | 0.2472 | mean>=0.5 & lo>0 & differ>=10% | 실패 |
| G5 | CV policy (G3) - initial-edit-only S1 STOP, cost incl. mu=0.5mu* | +5.07 [-2.60, +13.23] | 15 | 0.1970 | 0.5910 | mean>=0.5 & lo>0 | 실패 |

- G2: 최선 고정 행동=UNDO, v1 최선 행동이 최빈 행동과 다른 clip 비율=0.4, 행동별 평균 U(v23)={"STOP": 52.0, "UNDO": 55.84, "REROUTE": 52.39, "REPAIR_VERIFY": 50.16}
- G3 관측 가치(S1 관측 정책 − 초기 상태만 정책): +0.36 [-3.34, +4.46]
- G4: lookahead와 greedy의 S1 선택이 다른 clip 비율 0.33 (n=15). **트리 위 사후 점수 분석이므로 상한이다.**

## 노드 평균 V(maj, STOP 출력)

| 노드 | n | 평균 V |
|---|---:|---:|
| S0 | 15 | 62.36 |
| S1 | 15 | 56.38 |
| S1r | 15 | 59.96 |
| S1.RR | 15 | 59.92 |
| S1.RV | 15 | 58.42 |
| S1.RR.RR | 15 | 56.69 |
| S1.RR.RV | 15 | 56.39 |
| S1.RV.RR | 15 | 60.73 |
| S1.RV.RV | 15 | 60.25 |

## 간선(행동)별 변화: 자식 − 부모 (maj, clip 층화 bootstrap)

| 행동@깊이 | n | ΔV | ΔIF | ΔCR | ΔEMR | 개선 비율 | IF↑·CR 유지 | no-op | 간선 시간(분) |
|---|---:|---|---|---|---|---:|---:|---:|---:|
| REPAIR_VERIFY@d2 | 15 | +2.04 [-0.42, +4.86] | +1.33 [+0.00, +4.00] | +2.93 [-0.89, +7.02] | +6.67 [+0.00, +20.00] | 0.13 | 0.07 | 0.67 | 0.59 |
| REPAIR_VERIFY@d3 | 30 | -0.85 [-3.97, +1.92] | +0.67 [-5.33, +8.00] | -2.53 [-7.59, +1.79] | +0.00 [+0.00, +0.00] | 0.10 | 0.00 | 0.73 | 0.44 |
| REROUTE@d2 | 15 | +3.54 [-5.00, +12.10] | +5.44 [-6.78, +17.00] | -1.83 [-8.93, +5.91] | +0.00 [+0.00, +0.00] | 0.33 | 0.13 | 0.07 | 1.12 |
| REROUTE@d3 | 30 | -0.46 [-7.54, +6.34] | +6.47 [-2.50, +16.06] | -7.92 [-15.51, -1.47] | +0.00 [-10.00, +10.00] | 0.33 | 0.13 | 0.07 | 0.83 |

## RQ1 초기 실패 회복 (crossfit)

- S1 worse than original (v1): 실패 5 clip. 회복률(v1 최선 수리 노드가 v23에서 S1보다 높음)=0.8. 어떤 수리든 v23에서 더 높음=0.8. 평균 이득=+6.88 [+2.68, +11.07]
- S1 IF < 50% (v1): 실패 6 clip. 회복률(v1 최선 수리 노드가 v23에서 S1보다 높음)=0.6666666666666666. 어떤 수리든 v23에서 더 높음=0.8333333333333334. 평균 이득=+12.81 [+0.10, +25.52]

## RQ2 수리 행동마다 결과가 다른가 (S1에서 RV − RR, maj)

n=15, 평균 차 -1.50 [-9.83, +6.94], 평균 |차| 10.72, 같은 STOP 출력 비율 0.13. 같은 설정 재실행(S1r vs S1)의 평균 |차|=8.583333333333334 (n=15)

## RQ3 수리 성공이 현재 상태에 달렸는가 (상태 품질 v1, 이득 v23)

```
{
 "corr_S1quality_v1_vs_gain_RR_v23": -0.540033102669647,
 "corr_vs_gain_RV_v23": -0.18172517314552644,
 "gain_RR_low_quality_half": 12.09077380952381,
 "gain_RR_high_half": -0.7185374149659854,
 "gain_RV_low_quality_half": 4.017857142857143,
 "gain_RV_high_half": -2.0535714285714297,
 "conditional_advantage_RV_minus_RR_low": -8.072916666666666,
 "conditional_advantage_RV_minus_RR_high": -1.3350340136054442
}
```

## RQ6 고정 정책과 트리 oracle (v23, 비용 포함). oracle은 상한이다

| mu=0 | n | 평균 U |
|---|---:|---:|
| identity(S0) | 15 | 59.81 |
| initial_only(S1 STOP) | 15 | 55.97 |
| INIT>REROUTE>STOP | 15 | 62.08 |
| INIT>REPAIR_VERIFY>STOP | 15 | 57.15 |
| INIT>RV>RV>STOP | 15 | 55.36 |
| INIT>RR>RR>STOP | 15 | 58.11 |
| tree_oracle_crossfit(UPPER BOUND) | 15 | 68.41 |

| mu=0.5mu* | n | 평균 U |
|---|---:|---:|
| identity(S0) | 15 | 59.81 |
| initial_only(S1 STOP) | 15 | 52.00 |
| INIT>REROUTE>STOP | 15 | 52.39 |
| INIT>REPAIR_VERIFY>STOP | 15 | 50.16 |
| INIT>RV>RV>STOP | 15 | 45.92 |
| INIT>RR>RR>STOP | 15 | 44.17 |
| tree_oracle_crossfit(UPPER BOUND) | 15 | 62.46 |

| mu=mu* | n | 평균 U |
|---|---:|---:|
| identity(S0) | 15 | 59.81 |
| initial_only(S1 STOP) | 15 | 48.03 |
| INIT>REROUTE>STOP | 15 | 42.70 |
| INIT>REPAIR_VERIFY>STOP | 15 | 43.17 |
| INIT>RV>RV>STOP | 15 | 36.48 |
| INIT>RR>RR>STOP | 15 | 30.23 |
| tree_oracle_crossfit(UPPER BOUND) | 15 | 60.98 |

## 보상 변형 (S1 선택지, maj, 비용 포함)

```
{
 "R0_0.5/0.5": {
  "mean_by_option": {
   "STOP": 52.40962998391714,
   "UNDO": 58.38978871407588,
   "REROUTE": 50.227034375499336,
   "REPAIR_VERIFY": 51.42458255889044
  },
  "best_option": "UNDO",
  "oracle_minus_best_fixed_naive": 7.646271038223844
 },
 "R1_0.6/0.4": {
  "mean_by_option": {
   "STOP": 48.97788395217112,
   "UNDO": 53.473122047409205,
   "REROUTE": 47.177034375499346,
   "REPAIR_VERIFY": 47.85236033666822
  },
  "best_option": "UNDO",
  "oracle_minus_best_fixed_naive": 8.640807809085779
 },
 "R2_0.6/0.4+0.5EM": {
  "mean_by_option": {
   "STOP": 52.31121728550445,
   "UNDO": 60.13978871407587,
   "REROUTE": 50.510367708832675,
   "REPAIR_VERIFY": 54.51902700333489
  },
  "best_option": "UNDO",
  "oracle_minus_best_fixed_naive": 8.640807809085779
 }
}
```

## 실행 비용(경로 누적, 분)

```
{
 "S1": 0.7797830120722453,
 "S1.RR": 1.9025931159655252,
 "S1.RV": 1.3729201160536872,
 "S1.RR.RR": 2.7370388227038918,
 "S1.RV.RV": 1.853614632288615
}
```

## 실행 변동과 결과

```
{
 "n": 15,
 "mean": 2.1468253968253967,
 "mean_abs": 7.313492063492066,
 "frac_same_hash": 0.26666666666666666
}
{
 "STOP": {
  "mean": 56.38095238095239,
  "n": 15
 },
 "UNDO": {
  "mean": 62.36111111111111,
  "n": 15
 },
 "REROUTE": {
  "mean": 59.91666666666666,
  "n": 15
 },
 "REPAIR_VERIFY": {
  "mean": 58.416666666666664,
  "n": 15
 }
}
```
