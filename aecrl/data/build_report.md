# build_table 보고 (자동 생성)

clip 1686, arm 9 (identity, E15, E12, E13, E10, E10b, E5b, E5bR, E5bR2). 오디오는 열지 않았다.

## 공식 sample macro 재현 (×100, NaN 제외, has_prediction=False는 공식대로 0점 포함)

| arm | IF macro | CR macro | EMR | J | IF micro | CR micro | has_pred=False | trace 없음 | timing 없음 | 3표 미만 rubric |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identity | 26.09 | 93.97 | 3.62 | 60.03 | 27.25 | 94.09 | 0 | - | - | 0 |
| E15 | 40.56 | 83.56 | 7.24 | 62.06 | 41.89 | 84.49 | 0 | 0 | 0 | 0 |
| E12 | 36.09 | 84.29 | 6.11 | 60.19 | 37.99 | 84.76 | 0 | 0 | 0 | 0 |
| E13 | 37.66 | 82.76 | 7.24 | 60.21 | 38.98 | 83.31 | 0 | 0 | 0 | 0 |
| E10 | 36.07 | 85.22 | 6.35 | 60.65 | 37.64 | 85.89 | 0 | 0 | 0 | 0 |
| E10b | 37.89 | 84.87 | 7.18 | 61.38 | 39.57 | 85.69 | 0 | 0 | 0 | 0 |
| E5b | 38.32 | 83.79 | 7.47 | 61.06 | 40.25 | 84.54 | 0 | 0 | 0 | 0 |
| E5bR | 39.30 | 83.83 | 6.94 | 61.57 | 40.79 | 84.82 | 0 | 0 | 0 | 0 |
| E5bR2 | 38.84 | 83.56 | 7.06 | 61.20 | 40.20 | 84.65 | 0 | 0 | 0 | 0 |

## 결측 (모든 arm 공통, rubric 집합이 arm 간 동일함을 assert)

- IF rubric 없는 clip: 1, CR rubric 없는 clip: 8, 둘 다 없음: 0
- rubric 총 15007 (IF 6070 / CR 8937)
- 분해 보상 assert: 9 arm 모두 (1/N)Σ_i R_ij = J_j (오차 < 1e-12, 전체 1,686)

## 확인 항목

- identity 26.80 출처: `identity_baseline/taxonomy.json` overall = 2,000 clip sample macro IF 26.80 / CR 93.76 / EMR 3.75. eval1686 부분집합으로 다시 내면 26.09 / 93.97이다. 즉 26.80은 집합이 다른 값이고, 이 프로젝트 표에서는 쓰지 않는다.
- E15 classifier 누락: 0 / 1686
- 예측표 출처: `~/aec-agent-v2/src/classifier/e9_llm.py`. gpt-oss-20b에 지시문 텍스트와 입력 오디오 수만 넣는 zero-shot 호출이다(build()가 instruction, n_audio만 사용). 정답 라벨은 프롬프트에 들어가지 않는다. 다만 시스템 프롬프트 문구는 개발자가 정답과 비교해 고쳤다(재현율 측정 후 정정). → 분류기 특징은 **사용 가능**(배포 시 같은 호출로 얻을 수 있음), 한계로 '프롬프트가 이 데이터로 다듬어짐'을 적는다.
- trace의 금지 키 출현(상태에 넣지 않음, 기록만): {'E15:e10b': 1686, 'E15:reduction': 1686, 'E15:forced_read': 1686, 'E15:instruction_augmented': 1170, 'E15:forced_b': 1686, 'E15:modality': 1686, 'E15:forced_a': 1686, 'E12:e10b': 1686, 'E12:reduction': 1686, 'E12:forced_read': 1686, 'E12:instruction_augmented': 1170, 'E12:forced_b': 1686, 'E12:modality': 1686, 'E12:forced_a': 1686, 'E13:e10b': 1686, 'E13:reduction': 1686, 'E13:forced_read': 1686, 'E13:instruction_augmented': 1170, 'E13:forced_b': 1686, 'E13:modality': 1686, 'E13:forced_a': 1686, 'E10:e10': 1686, 'E10:forced_c': 1686, 'E10:reduction': 1686, 'E10:forced_read': 1686, 'E10:forced_b': 1686, 'E10:modality': 1686, 'E10:forced_a': 1686, 'E10b:e10b': 1686, 'E10b:reduction': 1686, 'E10b:forced_read': 1686, 'E10b:instruction_augmented': 1229, 'E10b:forced_b': 1686, 'E10b:modality': 1686, 'E10b:forced_a': 1686, 'E5b:reduction': 1686, 'E5b:modality': 1686, 'E5bR:reduction': 1686, 'E5bR:modality': 1686, 'E5bR2:reduction': 1686, 'E5bR2:modality': 1686}
- SAM cache_hits>0 비율: E15 0.5%, E12 0.8%, E13 0.5%, E10 0.7%, E10b 0.4%, E5b 0.0%, E5bR 0.0%, E5bR2 0.0%
- trace 도구 수와 timing.n_tool_calls 불일치 clip: E15 0, E12 0, E13 0, E10 0, E10b 0, E5b 0, E5bR 0, E5bR2 0

## trace 동일성(도구·인자 시퀀스 해시 일치 비율, 배포 3팔)

- E15 vs E12: 시퀀스 동일 30.2%, 그중 점수(IF/CR) 완전 동일 52.4%
- E15 vs E13: 시퀀스 동일 33.4%, 그중 점수(IF/CR) 완전 동일 49.7%
- E12 vs E13: 시퀀스 동일 33.3%, 그중 점수(IF/CR) 완전 동일 53.1%
- E5b vs E5bR: 시퀀스 동일 36.1%, 그중 점수(IF/CR) 완전 동일 52.6%
- E5b vs E5bR2: 시퀀스 동일 39.4%, 그중 점수(IF/CR) 완전 동일 54.4%
