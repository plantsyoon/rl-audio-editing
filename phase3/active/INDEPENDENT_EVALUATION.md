# INDEPENDENT_EVALUATION — 독립 확인(test 1회) 절차와 기록

## 분할

- train 360 / val 120 / test 240 인스턴스다.
- 그룹 단위로 나눴다: 배경 RL-dev clip(train 120 / val 40 / test 80), 음원 출처 clip(train 13 / val 4 / test 6).
- test는 **새 배경 + 새 음원 그룹**이다. 지시 템플릿 4종은 같다. 새 지시 문구로의 일반화는 시험하지 않았다.
- 과목 프로젝트의 RL-test 300은 이 연구에서 **한 번도 쓰지 않았다**(배경·음원 후보에서 제외, `make_instances.py`, `extract_sources.py`의 rl_test 필터).

## 절차

1. 사전 등록 `PREREG_EXPERIMENTS.md`(sha256 34ff0afb…254d, 2026-11-30T11:28:12+09:00). 바뀐 것은 모두 `PREREG_DEVIATIONS.md`(D1–D8)에 있다.
2. 개발(튜닝·선택·체크포인트 선택)은 train/val만 썼다. 개발 단계의 신탁·템플릿·지도·RL 스크립트에서 test 평가를 뺐다(D4). 계측기 검증(`validate_env`)도 test 인스턴스를 빼고 했다.
3. `FREEZE.json`(sha256 **e3680ae4885169a97f1dbbe9c55882ad355bbc5c1aad01d234a458101326d264**, 2026-11-30T15:26:21+0900)에 평가 대상 46개를 고정했다. 설정, 체크포인트 sha256, 스크립트 sha256, 사전 등록 sha256이 들어 있다.
4. `final_eval.py run`: FREEZE 해시를 확인한 뒤 test를 한 번 평가했다. 다시 실행하지 못하도록 `results/final/DONE` 표지를 둔다. 신탁과 템플릿의 test 실행(`--splits=test`)은 FREEZE 뒤에 했다.
5. `analyze_final.py`: 게이트는 val로 고른 정책으로만 판정했다. test로 정책을 고르지 않았다.

## 예외와 한계

- `pilot_dagger_oracle`은 FREEZE 시점에 학습 중이어서 test에서 빼고 val만 보고한다(D8).
- 사후 대비(`EXTRA_CONTRASTS.json`)는 test를 본 뒤 계산한 기술 통계다. 확증이 아니다.
- **val → test 하락**(REINFORCE 1.51 → 0.80): val로 고른 선택 편향과 새 그룹 일반화 손실이 섞여 있다. 두 가지를 분리하는 추가 분할은 없다.

## 실제 오디오

통제 환경과 따로 둔다. judge 없이는 판정할 수 없으므로 **판정하지 않았다**(사전 등록 §6).
