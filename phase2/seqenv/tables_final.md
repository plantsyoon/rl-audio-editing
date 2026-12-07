# 표 (final), clip 120개

## F4 judge 검증 (원본 재채점 vs table.npz identity)

n=120, Pearson r=0.896, 기록 평균 60.35, 재채점 평균 60.59, 평균 차 +0.24, 평균 절대차 4.24 → 통과

## 게이트

| 게이트 | 지표 | 값 [95% CI] | n | p | p_Holm | 기준 | 판정 |
|---|---|---|---:|---:|---:|---|---|
| G1 | crossfit best repaired node - S1 (v23, no cost) | +2.23 [+0.41, +4.10] | 120 | 0.0180 | 0.0900 | mean>=2.0 & lo>0 | 실패 |
| G2 | per-clip crossfit best S1 option - best fixed option (v23, cost incl.) | +1.53 [-0.77, +3.88] | 120 | 0.1886 | 0.3772 | mean>=1.0 & lo>0 & differ>=30% | 실패 |
| G3 | 5-fold CV ridge policy on S1-observable features - best fixed option (v23, cost incl.) | -2.60 [-5.25, -0.01] | 120 | 0.0484 | 0.1728 | mean>=0.5 & lo>0 | 실패 |
| G4 | tree lookahead - greedy (v1 select, v23 eval, cost incl.) [upper-bound analysis] | +0.87 [-0.82, +2.69] | 60 | 0.3384 | 0.3772 | mean>=0.5 & lo>0 & differ>=10% | 실패 |
| G5 | CV policy (G3) - initial-edit-only S1 STOP, cost incl. mu=0.5mu* | -2.60 [-5.33, -0.07] | 120 | 0.0432 | 0.1728 | mean>=0.5 & lo>0 | 실패 |

- G2: 최선 고정 행동=STOP, v1 최선 행동이 최빈 행동과 다른 clip 비율=0.4666666666666667, 행동별 평균 U(v23)={"STOP": 61.32, "UNDO": 56.67, "REROUTE": 56.57, "REPAIR_VERIFY": 60.07}
- G3 관측 가치(S1 관측 정책 − 초기 상태만 정책): -1.27 [-3.50, +0.73]
- G4: lookahead와 greedy의 S1 선택이 다른 clip 비율 0.38 (n=60). **트리 위 사후 점수 분석이므로 상한이다.**

## 노드 평균 V(maj, STOP 출력)

| 노드 | n | 평균 V |
|---|---:|---:|
| S0 | 120 | 60.59 |
| S1 | 120 | 66.54 |
| S1r | 15 | 59.96 |
| S1.RR | 120 | 63.31 |
| S1.RV | 120 | 67.10 |
| S1.RR.RR | 60 | 64.57 |
| S1.RR.RV | 60 | 61.90 |
| S1.RV.RR | 60 | 62.31 |
| S1.RV.RV | 60 | 66.22 |

## 간선(행동)별 변화: 자식 − 부모 (maj, clip 층화 bootstrap)

| 행동@깊이 | n | ΔV | ΔIF | ΔCR | ΔEMR | 개선 비율 | IF↑·CR 유지 | no-op | 간선 시간(분) |
|---|---:|---|---|---|---|---:|---:|---:|---:|
| REPAIR_VERIFY@d2 | 120 | +0.56 [-0.84, +1.98] | +2.35 [-0.38, +5.42] | -1.24 [-3.70, +1.03] | -0.83 [-4.17, +1.67] | 0.12 | 0.06 | 0.70 | 0.29 |
| REPAIR_VERIFY@d3 | 120 | +1.17 [-1.73, +4.02] | +2.43 [-2.42, +7.32] | -0.09 [-2.76, +2.60] | +1.67 [-1.67, +5.00] | 0.36 | 0.22 | 0.67 | 0.43 |
| REROUTE@d2 | 120 | -3.23 [-7.07, +0.33] | -0.09 [-6.11, +5.66] | -6.84 [-10.92, -2.85] | -0.83 [-5.83, +4.17] | 0.33 | 0.14 | 0.10 | 0.55 |
| REROUTE@d3 | 120 | +0.55 [-3.26, +4.44] | +5.78 [-0.68, +12.22] | -4.75 [-8.29, -1.30] | +0.83 [-3.33, +5.00] | 0.37 | 0.21 | 0.10 | 0.75 |

## RQ1 초기 실패 회복 (crossfit)

- S1 worse than original (v1): 실패 29 clip. 회복률(v1 최선 수리 노드가 v23에서 S1보다 높음)=0.41379310344827586. 어떤 수리든 v23에서 더 높음=0.5517241379310345. 평균 이득=+0.88 [-3.34, +5.23]
- S1 IF < 50% (v1): 실패 44 clip. 회복률(v1 최선 수리 노드가 v23에서 S1보다 높음)=0.5. 어떤 수리든 v23에서 더 높음=0.6590909090909091. 평균 이득=+3.56 [-0.51, +7.75]

## RQ2 수리 행동마다 결과가 다른가 (S1에서 RV − RR, maj)

n=120, 평균 차 +3.79 [+0.33, +7.41], 평균 |차| 13.23, 같은 STOP 출력 비율 0.08. 같은 설정 재실행(S1r vs S1)의 평균 |차|=8.583333333333334 (n=15)

## RQ3 수리 성공이 현재 상태에 달렸는가 (상태 품질 v1, 이득 v23)

```
{
 "corr_S1quality_v1_vs_gain_RR_v23": -0.20789342633280472,
 "corr_vs_gain_RV_v23": -0.11480237158092006,
 "gain_RR_low_quality_half": 0.3347414234511012,
 "gain_RR_high_half": -4.35909277504105,
 "gain_RV_low_quality_half": 0.31057987711213536,
 "gain_RV_high_half": 0.16522988505747144,
 "conditional_advantage_RV_minus_RR_low": -0.024161546338965587,
 "conditional_advantage_RV_minus_RR_high": 4.524322660098522
}
```

## RQ6 고정 정책과 트리 oracle (v23, 비용 포함). oracle은 상한이다

| mu=0 | n | 평균 U |
|---|---:|---:|
| identity(S0) | 120 | 61.01 |
| initial_only(S1 STOP) | 120 | 65.66 |
| INIT>REROUTE>STOP | 120 | 63.72 |
| INIT>REPAIR_VERIFY>STOP | 120 | 65.90 |
| INIT>RV>RV>STOP | 60 | 62.93 |
| INIT>RR>RR>STOP | 60 | 64.27 |
| tree_oracle_crossfit(UPPER BOUND) | 120 | 69.06 |

| mu=0.5mu* | n | 평균 U |
|---|---:|---:|
| identity(S0) | 120 | 61.01 |
| initial_only(S1 STOP) | 120 | 61.32 |
| INIT>REROUTE>STOP | 120 | 56.57 |
| INIT>REPAIR_VERIFY>STOP | 120 | 60.07 |
| INIT>RV>RV>STOP | 60 | 52.91 |
| INIT>RR>RR>STOP | 60 | 52.78 |
| tree_oracle_crossfit(UPPER BOUND) | 120 | 65.02 |

| mu=mu* | n | 평균 U |
|---|---:|---:|
| identity(S0) | 120 | 61.01 |
| initial_only(S1 STOP) | 120 | 56.98 |
| INIT>REROUTE>STOP | 120 | 49.41 |
| INIT>REPAIR_VERIFY>STOP | 120 | 54.24 |
| INIT>RV>RV>STOP | 60 | 42.89 |
| INIT>RR>RR>STOP | 60 | 41.29 |
| tree_oracle_crossfit(UPPER BOUND) | 120 | 63.62 |

## 보상 변형 (S1 선택지, maj, 비용 포함)

```
{
 "R0_0.5/0.5": {
  "mean_by_option": {
   "STOP": 62.19900850772486,
   "UNDO": 56.25307596804229,
   "REROUTE": 56.15509846970966,
   "REPAIR_VERIFY": 61.26883294832192
  },
  "best_option": "STOP",
  "oracle_minus_best_fixed_naive": 7.62702919480909
 },
 "R1_0.6/0.4": {
  "mean_by_option": {
   "STOP": 59.2036050685714,
   "UNDO": 49.29170030666665,
   "REROUTE": 53.786943707804895,
   "REPAIR_VERIFY": 58.631465223454214
  },
  "best_option": "STOP",
  "oracle_minus_best_fixed_naive": 7.990262661510236
 },
 "R2_0.6/0.4+0.5EM": {
  "mean_by_option": {
   "STOP": 64.62027173523808,
   "UNDO": 52.62503363999999,
   "REROUTE": 58.786943707804895,
   "REPAIR_VERIFY": 63.631465223454214
  },
  "best_option": "STOP",
  "oracle_minus_best_fixed_naive": 10.073595994843558
 }
}
```

## 실행 비용(경로 누적, 분)

```
{
 "S1": 0.8522740287250943,
 "S1.RR": 1.4048937810791864,
 "S1.RV": 1.1442947108546895,
 "S1.RR.RR": 2.25611067712307,
 "S1.RV.RV": 1.967423838244544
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
  "mean": 66.5395171957672,
  "n": 120
 },
 "UNDO": {
  "mean": 60.593584656084644,
  "n": 120
 },
 "REROUTE": {
  "mean": 63.31001984126985,
  "n": 120
 },
 "REPAIR_VERIFY": {
  "mean": 67.09656084656083,
  "n": 120
 }
}
```
