# 분할 보고 (make_splits.py, seed 20261127)

- eval1686 − test500 겹침 39 = pool 1647
- 입력 wav md5 공유 그룹: 137개 그룹, 공유 그룹에 속한 clip 370 (그룹은 한 분할에만)
- RL-test(봉인) 300 (v2 train_eval에서만, complexity×modality 층화, 해시 04529a71899e)
- RL-dev 1347 (v2 val200 중 195 포함, 해시 4876d60d5239)

| fold | outer_train | outer_test | inner_train | inner_val |
|---|---:|---:|---:|---:|
| 0 | 1078 | 269 | 861 | 217 |
| 1 | 1077 | 270 | 861 | 216 |
| 2 | 1077 | 270 | 861 | 216 |
| 3 | 1077 | 270 | 861 | 216 |
| 4 | 1079 | 268 | 863 | 216 |

complexity 분포 (dev / test):

- multi-audio: 108 / 21
- multi-hop: 128 / 28
- multi-instruction: 154 / 37
- multi-part: 128 / 25
- multi-round: 119 / 24
- single: 710 / 165
