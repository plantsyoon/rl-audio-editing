# Reinforcement Learning Project — 오디오 편집 에이전트의 강화학습

강화학습 (2026년 2학기) 기말 프로젝트 · 1인 프로젝트 · 윤경주 (320260094) · 제출일 2026-12-09

실제 오디오 편집 데이터로 강화학습 환경을 만들고, 편집 도구를 실행하거나 종료하는 정책을 학습했습니다. 추정 도구 비용을 반영한 개발 실험에서는 REINFORCE가 기존 정책보다 높은 점수를 받았고, 평가 계획을 먼저 고정한 뒤 한 번만 평가한 독립 test(300 clip)에서도 기존 에이전트 대비 우위가 재현됐습니다(+2.26 [+0.68, +3.98]). 편집 품질 향상과 분류기 비용까지 포함한 우위는 확인하지 못했습니다.

주 문제는 **비용을 고려해 편집 없이 정지할지, 어떤 편집 결과를 제출할지 정하는 결정**입니다(RQ1–3). 환경은 최대 3번까지 도구 결과를 열어 볼 수 있게(B = 3) 만들어, 이 결정을 여러 단계로 늘리면 추가 가치가 있는지(RQ4)도 함께 검증했습니다. RQ4에서는 이 데이터와 관측 조건에서 추가 가치를 확인하지 못했습니다. 학습된 정책은 두 번째 호출을 0.3% 이하로만 써서 스스로 1단계 결정(정지 또는 E15 실행)을 택했고, 예산을 1회로 줄인 문제와도 차이가 없었습니다(+0.15 [−0.05, +0.35]). 실제 오디오가 바뀌는 순차 편집 환경과 정답이 있는 통제 환경에서도 순차 확장의 추가 이득은 확인되지 않았습니다.

**이득은 품질이 아니라 비용에서 나왔습니다.** 품질 점수 J는 기존 LLM 에이전트 E15와 차이가 검출되지 않았고(63.36 vs 62.64), 우위는 **같은 품질을 더 적은 비용으로 낸 데**만 있습니다. clip당 추정 도구 비용을 0.250분에서 0.130분으로 48% 줄여, 비용 반영 점수 J_μ에서 E15보다 +1.33 [+0.70, +1.99] 높았고, 규칙 정책(+0.88), 사전 정지 분류기(+0.95), 예산 3회 DP plug-in(+1.13)도 넘었습니다. 그러나 같은 예산(3회) 조건에서 가장 강한 비RL 기준선인 지도학습 MLP(초기 지시문 특징만 보고 한 번에 고르는 `direct_mlp`)와의 차이는 +0.39 [+0.10, +0.69]로 작았고, PPO는 이 MLP와 같았습니다(−0.01 [−0.36, +0.33]). 다만 예산을 1회로 같게 두면 REINFORCE와 DP plug-in은 차이가 없었고(−0.06 [−0.43, +0.31]), test에서는 사전 정지 분류기·DP 대비 우위가 재현되지 않았습니다. 이 절감은 주로 41%의 clip에서 도구를 실행하지 않고 원본을 제출한 사전 정지에서 나왔고, 그만큼 지시 수행(IF)은 낮아졌지만 내용 보존(CR)이 높아져 품질 점수가 유지됐습니다. 다만 사전 정지의 약 절반은 편집했다면 더 나았던 clip이라, 정지 판단 자체는 정확하지 않았습니다. 보상을 clip끼리 섞어 학습한 대조군은 점수가 2.09 낮아 E15보다도 아래였고, 이로써 정책이 clip별 신호를 실제로 학습했다는 것도 확인했습니다.

| 바로가기 | 위치 |
|---|---|
| 최종 PPT 보고서 (63장, 본문 28 + 부록 35) | [`presentation/Reinforcement_Learning_Project_Final.pptx`](presentation/Reinforcement_Learning_Project_Final.pptx) · [PDF](presentation/Reinforcement_Learning_Project_Final.pdf) |
| 학습 모델 다운로드 | [GitHub Release v1.0 — `model_bundle.tar.gz`](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0) (56 MB, checkpoint 285개) · RL-test 최종 모델 `final_test_models.tar.gz` (1.8 MB, 20개) |
| 상세 재현 문서 | [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) (데이터·환경·알고리즘별 명령·전체 결과) |
| 핸드아웃 점검표 | [`docs/HANDOUT_CHECKLIST.md`](docs/HANDOUT_CHECKLIST.md) |
| 코드 출처 정리 | [`docs/CODE_PROVENANCE.md`](docs/CODE_PROVENANCE.md) |
| RL-test 300 평가 결과 | [`aecrl/runs/final/FINAL_TEST.md`](aecrl/runs/final/FINAL_TEST.md) · 사전 고정한 계획 [`aecrl/FREEZE.json`](aecrl/FREEZE.json) |

**처음 읽는 순서 (약 15분).** ① 이 README §2–3 → ② 덱 본문 28장(특히 7–12 환경, 18–25 결과, 26–27 결론) → ③ 숫자를 확인하려면 [`presentation/VERIFIED_NUMBERS.md`](presentation/VERIFIED_NUMBERS.md) → ④ 실행은 §1.

저장소 구성: `aecrl/`(환경·알고리즘·결과, 과제의 중심) · `phase2/`(보상·상태·순차성 분석, 실제 순차 편집 환경) · `phase3/active/`(통제 환경 실험) · `presentation/`(보고서와 그림) · `docs/`(재현·점검·출처, `docs/background/`는 개발 중 정리 문서) · `MDP_FORMULATION.md`(정식화와 사전 지정 계획). `extra/phase4_rlaif/`는 덱 이후의 과제 범위 밖 추가 연구입니다.

---

## 1. 설치와 실행

모든 명령은 **저장소 루트**에서 실행합니다. 학습·평가는 모두 CPU로 했고 GPU는 필요 없습니다.

### 1.1 설치 (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # torch 2.5.1(CPU), numpy, scipy, scikit-learn, matplotlib, pandas
export CUDA_VISIBLE_DEVICES=""
```

2026-12-07에 Windows 11의 새 가상환경에서 위 버전 그대로 설치하고 아래 1.2–1.3을 실행해 확인했습니다. 학습은 Linux 서버(Python 3.11.15, 같은 버전)에서 했습니다.

### 1.2 필요한 데이터

CascadeEnv는 실제 편집 로그를 표로 만든 `aecrl/data/table.npz`(+ `transitions_K3.npz`, `cost_tool.npy`, `cost_wall.npy`)를 읽습니다. 이 파일들은 저장소에 들어 있어(2026-12-07 공개), 별도 데이터 없이 아래 테스트·재평가·학습을 모두 실행할 수 있습니다. 표에는 MMAE(GC-4) 평가 세트의 clip별 지시문과 심사 점수, 기존 에이전트 설정 8개와 원본 제출(identity), 즉 arm 9개의 로그 요약이 들어 있고, 원본 오디오는 없습니다.

### 1.3 테스트와 학습된 모델 재평가

```bash
# (1) 모델 묶음 받기·무결성 확인 — 데이터 불필요
#     Release에서 model_bundle.tar.gz를 받아 저장소 루트에 둔다
tar -xzf model_bundle.tar.gz && (cd model_bundle && sha256sum -c SHA256SUMS)

# (2) 환경·보상·알고리즘 단위 테스트 — table.npz 필요
export AECRL_ROOT="$PWD/aecrl"       # Windows Git Bash: export AECRL_ROOT="$(cd aecrl && pwd -W)"
(cd aecrl && python -W ignore -m tests.test_env)

# (3) 선택 checkpoint 285개를 로드해 OOF 점수 재현 — table.npz 필요, 학습 없음
python -W ignore model_bundle/load_and_eval.py --bundle model_bundle --code aecrl --report verify.json
# 빠르게: --algo reinforce --setting mu0.50 --folds 0  (1 fold × 5 seed)

# (4) RL-test 300 최종 모델 — 계획은 aecrl/FREEZE.json
#     학습된 모델: Release의 final_test_models.tar.gz (selection.json의 설정 × seed 0–4, 20개, SHA256SUMS 포함)
#     다시 학습하려면(16코어 CPU로 약 10분, test 미접근):
python -W ignore aecrl/scripts/final_train.py --par 12
#     test는 2026-12-07에 이미 1회 사용했습니다. final_test.py는 기록용으로만 남겨 두었고 다시 실행하지 않습니다
#     (실행하면 test를 읽고 aecrl/test_once.json에 호출이 추가됩니다). 결과는 aecrl/runs/final/FINAL_TEST.md.
```

Windows에서 저장소 경로에 한글이 있으면 `AECRL_ROOT`가 Python에 전달되지 않거나 torch 캐시 폴더 생성이 실패할 수 있습니다. 이때는 영문 경로로 옮기거나 `export TORCHINDUCTOR_CACHE_DIR=<영문 임시 폴더>`를 함께 지정합니다.

예상 출력 (2026-12-07 실제 실행 결과):
- (1) 285개 파일 모두 `OK`.
- (2) `PASS` 31줄, 마지막 줄 `ALL 31 CHECKS PASSED`. Windows 11에서도 31개 모두 통과합니다(2026-12-07 확인, 약 11초).
- (3) 마지막 줄 `bit-exact 285 / 285 runs`. 평균은 `MEAN reinforce|mu0.50| ... J 63.36  J_mu 62.69`, `MEAN ppo|P1| ... J 62.82  J_mu 62.29` 등 아래 표와 같습니다. CPU 1개로 약 1분.

학습 명령(REINFORCE·PPO·DDQN·LinUCB/LinTS·CQL/BC), 데이터 생성, 서버 경로 규칙은 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) §5–6에 있습니다. 진입점 예: `aecrl/algos/reinforce/run_job.py`, `aecrl/algos/ppo/train_job.py`, `aecrl/algos/ddqn/train.py`.

---

## 2. 환경과 학습 정책

데이터는 MMAE 오디오 편집 벤치마크의 eval 1,686 clip입니다. 각 clip에서 기존 LLM 편집 에이전트 설정 8개가 남긴 실행 로그(원본 제출 identity를 더해 arm 9개)와 공식 심사 점수(IF = 지시 수행, CR = 내용 보존)를 썼습니다. 같은 원본을 공유하는 clip을 묶어 RL-dev 1,347 / RL-test 300으로 나눴습니다. 학습·선택·주요 분석은 RL-dev의 바깥 5-fold 교차검증(OOF)으로 했고, RL-test 300은 끝까지 봉인했다가 평가 계획(`aecrl/FREEZE.json`)을 먼저 공개 커밋한 뒤 2026-12-07에 한 번만 평가했습니다(§3 끝).

**CascadeEnv** (`aecrl/rl/env.py`, Gymnasium·RL 라이브러리 없이 직접 구현)

| 요소 | 정의 |
|---|---|
| State | 149차원: 지시문 특징 54 + 실행 마스크 3 + 실행한 arm의 로그 요약 3×30 + 누적 비용 + 남은 예산 비율 |
| Action | 7개, 유효 행동 마스크 적용: CALL_{E15, E12, E13}(arm 실행), SUBMIT_identity(원본 제출), SUBMIT_k(실행한 결과 제출) |
| Reward | CALL: −μ × 추정 도구 비용(분). SUBMIT: IF·CR 가중 점수. γ = 1, 예산 B = 3 |
| 지표 | J = ½IF + ½CR(×100), J_μ = J − 100·μ·평균 비용. 주 설정 μ = 0.5μ\* (μ\* = 0.10186/분). 비용 단가와 μ\*는 fold를 나누기 전 RL-dev 전체(outer_test 포함)로 한 번 적합해 고정한 보상 상수입니다(경미한 누설, 덱 5장). |

직접 구현한 정책: REINFORCE(가치 기준선), PPO-clip(GAE), Double DQN, LinUCB/LinTS, 오프라인 CQL. 비교 대상: 기존 LLM 에이전트 E15, 규칙 기반 정책, DP plug-in, 행동 복제(BC). 하이퍼파라미터는 fold마다 inner validation으로 골랐습니다(`presentation/HYPERPARAMS.md`).

---

## 3. 주요 결과

CascadeEnv, RL-dev OOF n = 1,347, seed 5개, μ = 0.5μ\*, B = 3. 괄호는 E15 대비 차이의 95% 신뢰구간입니다. 비교의 신뢰구간과 Holm p는 모두 [`phase2/sequential/results/c1_main.md`](phase2/sequential/results/c1_main.md)(정책별 15개 비교, 같은 bootstrap)에서 가져왔습니다. 알고리즘별 결과 파일(`aecrl/algos/*/RESULT*.md`)은 bootstrap 난수가 달라 하한이 0.01–0.02 다를 수 있습니다(CQL·DDQN 행은 해당 파일 값).

| 정책 | J | J_μ | 비용(분/clip) | J_μ − E15 |
|---|---:|---:|---:|---|
| REINFORCE | 63.36 | 62.69 | 0.130 | +1.33 [+0.70, +1.99] |
| PPO-clip | 62.82 | 62.29 | 0.105 | +0.93 [+0.22, +1.67] |
| CQL (오프라인) | 63.24 | 61.77 | 0.289 | +0.41 [−0.08, +0.91] |
| Double DQN | 62.01 | 60.57 | 0.282 | −0.79 [−1.50, −0.08] |
| 지도학습 MLP (`direct_mlp`, 비RL) | 63.01 | 62.30 | 0.139 | (REINFORCE − MLP +0.39 [+0.10, +0.69]) |
| E15 (기존 에이전트) | 62.64 | 61.36 | 0.250 | — |
| identity (편집 안 함) | 60.09 | 60.09 | 0 | — |

**우위가 나온 곳 (추정 도구 비용 기준)**

- **기존 에이전트와 비RL 정책들보다 높았습니다.** REINFORCE의 J_μ 차이(95% CI)는 E15 대비 +1.33 [+0.70, +1.99](Holm p .0014), 예산 3회 조건에서 가장 강한 비RL인 지도학습 MLP(`direct_mlp`) 대비 +0.39 [+0.10, +0.69](Holm p .016), 규칙 정책 rule_cascade 대비 +0.88 [+0.29, +1.48], 사전 정지 분류기 대비 +0.95 [+0.42, +1.53], DP plug-in 대비 +1.13 [+0.68, +1.58]입니다. PPO도 E15 대비 +0.93 [+0.22, +1.67]입니다(Holm p .07). PPO와 지도학습 MLP는 차이가 없습니다(−0.01 [−0.36, +0.33]). 즉 같은 예산 조건의 가장 강한 비RL 대비 RL의 우위는 0.4점 이하입니다. 예산 1회의 DP plug-in(J_μ 62.61)은 이 MLP보다 높고 REINFORCE와 같습니다.
- **품질은 지키고 비용을 줄였습니다.** 품질 점수 J는 REINFORCE 63.36, E15 62.64로 비슷합니다. 비용은 clip당 0.250분에서 REINFORCE 0.130분(−48%), PPO 0.105분(−58%)으로 줄었습니다. 같은 비용 조건에서 오프라인 CQL·BC는 비용을 거의 줄이지 못해(0.26~0.29분) E15와 차이가 검출되지 않았습니다.
- **어디서 비용을 아꼈나.** REINFORCE는 41%, PPO는 51%의 clip에서 도구를 하나도 실행하지 않고 원본을 제출했습니다(사전 정지). 도구를 실행해 본 뒤 원본을 낸 경우까지 합친 원본 제출 비율은 46.1%·54.4%입니다(`phase2/sequential/results/c1_main.md`의 "identity 제출"). E15 대비 IF는 −4.47 낮아졌지만(그중 83%가 사전 정지 clip에서 발생), CR은 +5.92 높아져 J가 유지됐습니다.
- **정책이 실제로 학습했습니다.** 학습 전 같은 망보다 REINFORCE +3.68 [+3.06, +4.31], PPO +3.06 [+2.53, +3.61] 높았습니다. 보상을 clip끼리 섞어 학습한 대조군보다 REINFORCE +2.09 [+1.58, +2.61], PPO +1.73 [+1.25, +2.23] 높아, 이득이 clip별 신호에서 왔다는 것을 확인했습니다.

**확인하지 못한 것**

- 이 비교들은 사전 지정 주 가설이 아닌 탐색적 비교입니다(정책별 15개 비교 안에서 Holm 보정, 덱 20장).
- 위 비용은 도구 호출로 추정한 값입니다. 비용을 실측 시간으로 바꾸고, 상태 계산에 드는 공유 고정비(사전 정지 판단에 쓰는 분류기 등, 회귀 절편 13.6초/clip)를 더하면 REINFORCE − E15는 **+0.41 [−0.22, +1.08], Holm p 0.21로 유의하지 않습니다.** 13.6초는 상한 근사라, 실제 고정비가 이보다 작으면 차이는 커집니다.
- 비용을 빼고(μ = 0) 품질 J만 보면 어떤 RL도 E15와 차이가 검출되지 않았습니다(PPO +0.48, Holm p 0.099).
- 사전 정지한 clip의 약 절반(47–49%)은 편집했다면 더 나았던 clip이라, 정지 판단에는 개선 여지가 남아 있습니다.
- 두 번째 CALL을 쓰는 비율은 0.1~0.3%로, 학습된 정책은 사실상 한 번만 결정했습니다. 순차 의사결정의 추가 이득은 확인하지 못했습니다.
- DP plug-in 대비 +1.13은 예산 B = 3 조건의 비교입니다. 예산을 1회로 같게 두면 REINFORCE와 DP plug-in은 차이가 없습니다(−0.06 [−0.43, +0.31], `aecrl/algos/reinforce/RESULT_TABLES.md`).

**RL-test 300 1회 확인 (2026-12-07)**

평가 계획(`aecrl/FREEZE.json`: 학습·HP 선택 규칙, seed 0–4, 비교 목록, 다중비교 보정)을 먼저 커밋한 뒤, RL-dev로만 최종 모델을 학습하고 test를 한 번 평가했습니다. 결과는 아래 그대로이며 다시 돌리지 않았습니다(`aecrl/runs/final/FINAL_TEST.md`, 호출 기록 `aecrl/test_once.json`). FREEZE.json 커밋(17:23) 뒤 첫 test 실행 7초 전에 `final_test.py`를 한 번 고쳤습니다(커밋 9f41e9e: inner_val 리허설에서 찾은 버그 2개, 사전 정지가 없는 seed의 오판율 평균과 출력 형식). J·J_μ와 비교 통계 계산은 바뀌지 않았습니다. 호출 기록의 마지막 두 건(2026-12-07 19:29·19:30, policy identity)은 평가가 아니라 단위 테스트 `tests/test_env.py`의 봉인 확인이 FREEZE.json이 생긴 뒤 test를 실제로 읽은 것입니다. 학습하지 않는 고정 정책(원본 그대로 제출)이고 값은 FINAL_TEST의 identity 행(J 60.04)과 같아, 모델·설정 선택에는 쓰이지 않았습니다. 기록은 지우지 않았고, 테스트는 test를 읽지 않도록 고쳤습니다. 학습은 로컬 Windows CPU에서 했고 서버 OOF 실행과 비트 단위로 같지는 않습니다. 최종 학습의 inner_train 1,077 / inner_val 270은 RL-dev 전체를 8:2로 나눈 고정 분할(`aecrl/data/splits.json`의 `dev_inner`)이고, 5-fold OOF 안의 inner_train ≈861 / inner_val ≈216과는 다른 분할입니다.

| 정책 (μ = 0.5μ\*) | J | J_μ | 비용(분/clip) | 사전 정지 |
|---|---:|---:|---:|---:|
| REINFORCE | 62.35 | 61.73 | 0.123 | 42.7% |
| PPO-clip | 61.98 | 61.41 | 0.110 | 48.4% |
| DP plug-in (B = 3) | 62.97 | 61.20 | 0.348 | 18.7% |
| 사전 정지 분류기 + E15 | 61.94 | 60.99 | 0.188 | 22.0% |
| rule_cascade | 61.20 | 59.87 | 0.262 | 0% |
| E15 (기존 에이전트) | 60.80 | 59.47 | 0.262 | 0% |
| identity | 60.04 | 60.04 | 0 | 100% |

| 비교 (paired bootstrap, 복잡도 층화) | Δ [95% CI] | Holm p |
|---|---|---|
| REINFORCE − E15, J_μ | **+2.26 [+0.68, +3.98]** | .009 |
| REINFORCE − rule_cascade, J_μ | **+1.86 [+0.66, +3.20]** | .008 |
| REINFORCE − 사전 정지 분류기, J_μ | +0.74 [−0.42, +2.03] | .42 |
| REINFORCE − DP plug-in, J_μ | +0.52 [−0.28, +1.36] | .42 |
| REINFORCE − E15, 품질 J | +1.55 [−0.02, +3.27] | (p .054, 보정 전) |
| REINFORCE − E15, 실측 시간 + 공유 고정비 | +1.28 [−0.30, +3.02] | (p .12, 보정 전) |
| 사전 등록 P1: PPO − DP plug-in, J_μ (동등 한계 ±1) | +0.21 [−0.78, +1.20] | .67, 동등성 미확인 |
| 사전 등록 P2: PPO − E15, J (μ = 0) | +1.22 [−0.02, +2.61] | .11 |

- 재현된 것: 추정 비용 기준 기존 에이전트(E15)와 규칙 정책보다 높다는 결과, 약 40%대 사전 정지와 그중 약 절반이 오판이라는 행동 특성.
- 재현되지 않은 것: 사전 정지 분류기·DP plug-in 대비 우위. 사전 등록 주 가설 P1(동등성)과 P2(품질 우위)도 확인되지 않았습니다.
- 품질 J와 실측 시간 기준 우위는 OOF와 마찬가지로 유의하지 않습니다. n = 300의 최소 검출 효과는 약 3.2점이라, 1점 안팎의 차이는 test만으로 판정하기 어렵습니다.

같은 순위표에 넣지 않은 별도 실험(표본·지표·비용 정의가 다릅니다):

| 실험 | 표본 | 지표 | 결과 | 근거 |
|---|---|---|---|---|
| SeqEditEnv (실제 순차 편집) | RL-dev 120 clip 파일럿 | 심사 점수 − 실측 시간 비용 | 사전 등록 게이트 G1–G5 모두 미달 | 덱 25장, 부록 A15(50–55장), `phase2/seqenv/` |
| Active Editing (통제 환경) | test 240 (과목 RL-test와 별개) | 정답 오디오 대비 dB | REINFORCE − 최강 비RL 규칙 +0.49 [−0.10, +1.09], Case A | 덱 25장, 부록 A17(58장), `phase3/active/results/FINAL_ANALYSIS.json` |
| RLAIF 후보 선택 (덱 이후 추가 연구) | 봉인 69 clip | 기존 verifier 대비 ΔJ(%p) | 주 정책 −0.69 [−2.70, +1.43], 사전 기준 미달 | [`extra/phase4_rlaif/docs/FINAL_RLHF_REPORT.md`](extra/phase4_rlaif/docs/FINAL_RLHF_REPORT.md) |

---

## 4. 자료

- **최종 PPT:** `presentation/Reinforcement_Learning_Project_Final.pptx` / `.pdf`. 슬라이드별 수치 근거는 `presentation/SLIDE_EVIDENCE_MAP.md`, 수치 검증표는 `presentation/VERIFIED_NUMBERS.md`입니다.
- **학습 모델:** [Release v1.0](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0)의 `model_bundle.tar.gz` (55,949,870 B, sha256 `8aee3a392dfda593c61a731704784d7884083444aa1cc195f2a8d389f324f1fc`). 구성과 선택 규칙은 묶음 안 `README.md`와 `presentation/MODEL_CHECKPOINTS.md`에 있습니다. RL-test 300 평가에 쓴 최종 모델 20개는 같은 Release의 `final_test_models.tar.gz` (1,752,491 B, sha256 `db910dbb817a7e4740aed9424f9f490961993daef3a0ad5b4617ef825e023c69`)입니다. test 평가 뒤인 2026-12-08에 추가했고, 묶음 안 파일은 `aecrl/runs/final/`의 학습 산출물을 그대로 복사한 것입니다.
- **상세 실험:** 전체 결론 [`docs/background/COURSE_PROJECT_FINAL_RESULTS.md`](docs/background/COURSE_PROJECT_FINAL_RESULTS.md), MDP 정의 [`MDP_FORMULATION.md`](MDP_FORMULATION.md), 수식–코드 대조 `presentation/MATH_AND_IMPLEMENTATION.md`.
- **참고문헌:** 덱 28장(References)과 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) §12. 강화학습 강의자료 01–12(2026년 2학기)를 이론 기준으로 썼습니다.
- **외부 코드·데이터·모델:** RL 라이브러리는 쓰지 않았습니다(PyTorch·numpy·scikit-learn만 사용). 데이터는 MMAE 벤치마크(GC-4 대회) 편집 로그와 Qwen3-Omni 심사기 점수에서 만들었습니다. 원본 오디오, 실행 로그 원본, 심사 원응답은 넣지 않았습니다. 학습·평가에 쓰는 표(`aecrl/data/table.npz`: clip별 지시문·심사 점수·arm 로그 요약)와 비용 파일, clip ID, 집계 결과 JSON, Active Editing 합성 지시문(`phase3/active/data/instances.jsonl`)은 들어 있습니다. 자세한 출처는 [`docs/CODE_PROVENANCE.md`](docs/CODE_PROVENANCE.md)에 있습니다.
