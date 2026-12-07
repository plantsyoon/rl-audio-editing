# A4 identity 진단 표 (OOF n=1,347, B=3, μ=0.5μ*, 5 seed mean ± sd, 공식 다수결)

## 분류 (전체 clip 대비 %)

| 항목 | REINFORCE | PPO |
|---|---|---|
| C1_correct_abstention | 21.57 ± 1.97 | 25.95 ± 1.14 |
| C2b_false_prestop | 19.38 ± 2.50 | 24.65 ± 2.10 |
| C2a_false_identity_after_exec | 1.78 ± 0.68 | 1.26 ± 0.57 |
| C3_reasonable_fallback | 2.61 ± 0.82 | 1.90 ± 0.63 |
| C3b_fallback_but_unexecuted_better | 0.74 ± 0.29 | 0.64 ± 0.24 |
| C5_correct_edit | 32.75 ± 1.91 | 27.38 ± 1.13 |
| C5b_edit_ok_but_unexecuted_better | 9.74 ± 0.67 | 8.58 ± 0.32 |
| C4a_wrong_edit_identity_better | 11.42 ± 1.59 | 9.55 ± 0.73 |
| C4b_wrong_edit_other_executed_better | 0.00 ± 0.00 | 0.09 ± 0.16 |
| identity_rate | 46.09 ± 3.93 | 54.40 ± 1.97 |
| prestop_rate | 40.95 ± 4.42 | 50.60 ± 3.19 |
| false_prestop_rate|prestop | 47.23 ± 1.30 | 48.66 ± 1.08 |
| false_identity_rate|identity_after_exec | 34.30 ± 3.63 | 32.25 ± 5.46 |
| missed_opportunity_rate(all) | 21.90 ± 2.10 | 26.55 ± 1.41 |
| identity_better_than_all_edits(clip prior) | 47.51 ± 0.00 | 47.51 ± 0.00 |
| identity_better_than_E15(clip prior) | 26.35 ± 0.00 | 26.35 ± 0.00 |
| tie_identity_E15(clip prior) | 36.97 ± 0.00 | 36.97 ± 0.00 |

## judge 잡음 점검

| 항목 | REINFORCE | PPO |
|---|---|---|
| robust_share_of_C2(soft agrees) | 92.0 ± 0.5 | 93.2 ± 0.5 |
| C1_soft_agrees | 65.9 ± 2.4 | 66.0 ± 1.2 |

## E15 대비 IF/CR/EMR 변화의 결정 그룹별 분해 (점, ×100)

| 항목 | REINFORCE | PPO |
|---|---|---|
| dIF_identity_prestop | -3.72 ± 0.70 | -5.11 ± 0.60 |
| dCR_identity_prestop | +5.14 ± 0.46 | +5.53 ± 0.39 |
| dEMR_identity_prestop | -0.79 ± 0.33 | -1.19 ± 0.23 |
| dIF_identity_after_exec | -0.77 ± 0.35 | -0.58 ± 0.29 |
| dCR_identity_after_exec | +0.78 ± 0.24 | +0.57 ± 0.15 |
| dEMR_identity_after_exec | -0.16 ± 0.06 | -0.09 ± 0.10 |
| dIF_E15 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| dCR_E15 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| dEMR_E15 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| dIF_E12/E13 | +0.01 ± 0.01 | -0.08 ± 0.10 |
| dCR_E12/E13 | +0.00 ± 0.01 | +0.04 ± 0.05 |
| dEMR_E12/E13 | -0.01 ± 0.03 | -0.03 ± 0.04 |
| dIF_total | -4.47 ± 0.55 | -5.76 ± 0.49 |
| dCR_total | +5.92 ± 0.53 | +6.14 ± 0.27 |
| dEMR_total | -0.97 ± 0.26 | -1.31 ± 0.19 |
| fix_C2_dIF | +8.75 ± 0.93 | +10.78 ± 0.73 |
| fix_C2_dCR | -0.06 ± 0.16 | +0.14 ± 0.16 |
| fix_C2_dEMR | +3.65 ± 0.54 | +4.62 ± 0.44 |
| fix_C2_dJ | +4.35 ± 0.52 | +5.46 ± 0.41 |
| idToE15_dIF | +4.48 ± 0.55 | +5.68 ± 0.47 |
| idToE15_dCR | -5.92 ± 0.52 | -6.10 ± 0.27 |
| idToE15_dEMR | +0.95 ± 0.27 | +1.28 ± 0.21 |
| idToE15_dJ | -0.72 ± 0.27 | -0.21 ± 0.14 |

## 범주별 identity 제출률 (meta_*: 결과 분해 전용, 상태 아님)

| 범주 | n | identity 최선 비율(사전) | REINFORCE identity | REINFORCE prestop | REINFORCE C2(놓친 편집) | PPO identity | PPO C2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| complexity=multi-audio | 108 | 52.8 | 76.5 | 71.5 | 34.4 | 81.1 | 37.6 |
| complexity=multi-hop | 128 | 53.9 | 49.5 | 41.6 | 20.2 | 60.9 | 25.6 |
| complexity=multi-instruction | 154 | 40.9 | 49.0 | 40.4 | 26.8 | 58.1 | 32.2 |
| complexity=multi-part | 128 | 55.5 | 49.4 | 41.1 | 21.2 | 56.4 | 25.2 |
| complexity=multi-round | 119 | 54.6 | 85.7 | 84.0 | 37.8 | 93.3 | 40.8 |
| complexity=single | 710 | 44.4 | 33.0 | 29.1 | 15.3 | 41.5 | 20.5 |
| modality=music | 295 | 45.8 | 37.6 | 33.1 | 18.1 | 43.7 | 20.9 |
| modality=music-speech | 110 | 45.5 | 41.5 | 36.5 | 19.1 | 51.6 | 24.0 |
| modality=sound | 299 | 51.8 | 55.1 | 49.0 | 24.7 | 63.0 | 29.4 |
| modality=sound-music | 111 | 52.3 | 54.6 | 49.5 | 19.5 | 63.1 | 25.0 |
| modality=sound-music-speech | 110 | 40.0 | 59.1 | 50.5 | 31.5 | 67.8 | 36.9 |
| modality=sound-speech | 121 | 43.0 | 55.9 | 51.7 | 28.4 | 63.1 | 33.2 |
| modality=speech | 301 | 48.5 | 35.3 | 31.2 | 15.3 | 45.7 | 21.5 |
| op=addition | 194 | 53.1 | 84.3 | 80.0 | 38.8 | 93.2 | 43.9 |
| op=alteration | 409 | 46.5 | 36.5 | 31.4 | 17.7 | 46.6 | 22.4 |
| op=background change | 207 | 44.9 | 53.2 | 46.7 | 26.0 | 61.5 | 30.9 |
| op=extraction | 220 | 40.5 | 51.3 | 47.3 | 26.7 | 60.5 | 33.3 |
| op=foreground change | 194 | 56.7 | 43.3 | 38.0 | 14.2 | 51.4 | 17.9 |
| op=removal | 204 | 43.1 | 34.0 | 28.0 | 18.2 | 39.5 | 21.7 |
| op=replacement | 194 | 47.4 | 56.7 | 48.9 | 26.8 | 64.0 | 32.0 |
