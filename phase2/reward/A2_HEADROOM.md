# A2 headroom·상태 정보 분석 (RL-dev 1,347, 공식 다수결)

- EM_rate_per_arm: {"identity": 3.4892353377876764, "E15": 7.646622123236822, "E12": 6.087602078693393, "E13": 7.349665924276169}
- EM_sparsity_DEP_clipxarm: 7.03
- oracle_EMR_any_of_identity_DEP: 14.11
- oracle_EMR_any_of_DEP: 13.21
- EMR_E15: 7.65
- share_EM_E15_also_EM_identity: 18.45
- P(J-best arm has EM=1 | some arm EM=1): 100.00

| 목표 | 특징 | 모형 | OOF AUC | AP | 양성 비율 |
|---|---|---|---:|---:|---:|
| any_DEP_EM | x | logreg | 0.606 | 0.167 | 0.132 |
| any_DEP_EM | x | hgb | 0.592 | 0.187 | 0.132 |
| any_DEP_EM | x+phi | logreg | 0.627 | 0.181 | 0.132 |
| any_DEP_EM | x+phi | hgb | 0.624 | 0.204 | 0.132 |
| E15_EM | x | logreg | 0.577 | 0.091 | 0.076 |
| E15_EM | x | hgb | 0.580 | 0.092 | 0.076 |
| E15_EM | x+phi | logreg | 0.584 | 0.092 | 0.076 |
| E15_EM | x+phi | hgb | 0.611 | 0.104 | 0.076 |
| best_edit_beats_identity(J) | x | logreg | 0.539 | 0.556 | 0.525 |
| best_edit_beats_identity(J) | x | hgb | 0.538 | 0.561 | 0.525 |
| best_edit_beats_identity(J) | x+phi | logreg | 0.557 | 0.573 | 0.525 |
| best_edit_beats_identity(J) | x+phi | hgb | 0.582 | 0.584 | 0.525 |
| E15_beats_identity(J) | x | logreg | 0.583 | 0.421 | 0.367 |
| E15_beats_identity(J) | x | hgb | 0.555 | 0.398 | 0.367 |
| E15_beats_identity(J) | x+phi | logreg | 0.594 | 0.432 | 0.367 |
| E15_beats_identity(J) | x+phi | hgb | 0.614 | 0.457 | 0.367 |
| E15_IF_gt_identity_IF | x | logreg | 0.639 | 0.512 | 0.399 |
| E15_IF_gt_identity_IF | x | hgb | 0.611 | 0.481 | 0.399 |
| E15_IF_gt_identity_IF | x+phi | logreg | 0.640 | 0.512 | 0.399 |
| E15_IF_gt_identity_IF | x+phi | hgb | 0.640 | 0.505 | 0.399 |
