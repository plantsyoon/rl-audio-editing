# Reinforcement Learning Project — 오디오 편집 에이전트의 강화학습

강화학습 (2026년 2학기) 기말 프로젝트 · 1인 프로젝트 · [이름] ([학번]) · 제출일 2026-12-09

실제 오디오 편집 데이터로 강화학습 환경을 만들고, 편집 도구를 실행하거나 종료하는 정책을 학습했습니다. 추정 도구 비용을 반영한 개발 실험에서는 REINFORCE가 기존 정책보다 높은 점수를 받았습니다. 분류기 비용까지 포함한 우위와 편집 품질 향상은 확인하지 못했습니다.

| 바로가기 | 위치 |
|---|---|
| 최종 PPT 보고서 (61장) | [`presentation/Reinforcement_Learning_Project_Final.pptx`](presentation/Reinforcement_Learning_Project_Final.pptx) · [PDF](presentation/Reinforcement_Learning_Project_Final.pdf) |
| 학습 모델 다운로드 | [GitHub Release v1.0 — `model_bundle.tar.gz`](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0) (56 MB, checkpoint 285개) |
| 상세 재현 문서 | [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) (데이터·환경·알고리즘별 명령·전체 결과) |
| 핸드아웃 점검표 | [`docs/HANDOUT_CHECKLIST.md`](docs/HANDOUT_CHECKLIST.md) |
| 코드 출처 정리 | [`docs/CODE_PROVENANCE.md`](docs/CODE_PROVENANCE.md) |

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

CascadeEnv는 실제 편집 로그를 표로 만든 `aecrl/data/table.npz`(+ `transitions_K3.npz`, `cost_tool.npy`, `cost_wall.npy`)를 읽습니다. **이 표는 저장소에 넣지 않았습니다.** 대회 평가 세트의 지시문 원문과 clip별 심사 점수가 들어 있고, 재배포 허락을 확인하지 못했기 때문입니다. 표가 없으면 아래 명령은 `FileNotFoundError: ... table.npz`로 멈춥니다. 표를 받으면 `aecrl/data/`에 넣습니다.

저장소만으로 할 수 있는 것: 코드·설정·결과 JSON·그림 확인, 모델 묶음 무결성 확인(1.3의 첫 줄).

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
```

Windows에서 저장소 경로에 한글이 있으면 `AECRL_ROOT`가 Python에 전달되지 않거나 torch 캐시 폴더 생성이 실패할 수 있습니다. 이때는 영문 경로로 옮기거나 `export TORCHINDUCTOR_CACHE_DIR=<영문 임시 폴더>`를 함께 지정합니다.

예상 출력 (2026-12-07 실제 실행 결과):
- (1) 285개 파일 모두 `OK`.
- (2) `PASS` 31줄. Windows에서는 30개가 통과하고, 마지막 `cpu_guard` 검사가 `/proc/self/fd`가 없어 멈춥니다(Linux 전용 검사).
- (3) 마지막 줄 `bit-exact 285 / 285 runs`. 평균은 `MEAN reinforce|mu0.50| ... J 63.36  J_mu 62.69`, `MEAN ppo|P1| ... J 62.82  J_mu 62.29` 등 아래 표와 같습니다. CPU 1개로 약 1분.

학습 명령(REINFORCE·PPO·DDQN·LinUCB/LinTS·CQL/BC), 데이터 생성, 서버 경로 규칙은 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) §5–6에 있습니다. 진입점 예: `aecrl/algos/reinforce/run_job.py`, `aecrl/algos/ppo/train_job.py`, `aecrl/algos/ddqn/train.py`.

---

## 2. 환경과 학습 정책

데이터는 MMAE 오디오 편집 벤치마크의 eval 1,686 clip입니다. 각 clip에서 기존 LLM 편집 에이전트 설정(arm) 9개가 남긴 실행 로그와 공식 심사 점수(IF = 지시 수행, CR = 내용 보존)를 썼습니다. 같은 원본을 공유하는 clip을 묶어 RL-dev 1,347 / RL-test 300으로 나눴고, **RL-test 300은 한 번도 평가하지 않았습니다.** 아래 결과는 모두 RL-dev의 바깥 5-fold 교차검증(OOF)입니다.

**CascadeEnv** (`aecrl/rl/env.py`, Gymnasium·RL 라이브러리 없이 직접 구현)

| 요소 | 정의 |
|---|---|
| State | 149차원: 지시문 특징 54 + 실행 마스크 3 + 실행한 arm의 로그 요약 3×30 + 누적 비용 + 남은 예산 비율 |
| Action | 7개, 유효 행동 마스크 적용: CALL_{E15, E12, E13}(arm 실행), SUBMIT_identity(원본 제출), SUBMIT_k(실행한 결과 제출) |
| Reward | CALL: −μ × 추정 도구 비용(분). SUBMIT: IF·CR 가중 점수. γ = 1, 예산 B = 3 |
| 지표 | J = ½IF + ½CR(×100), J_μ = J − 100·μ·평균 비용. 주 설정 μ = 0.5μ\* (μ\* = 0.10186/분) |

직접 구현한 정책: REINFORCE(가치 기준선), PPO-clip(GAE), Double DQN, LinUCB/LinTS, 오프라인 CQL. 비교 대상: 기존 LLM 에이전트 E15, 규칙 기반 정책, DP plug-in, 행동 복제(BC). 하이퍼파라미터는 fold마다 inner validation으로 골랐습니다(`presentation/HYPERPARAMS.md`).

---

## 3. 주요 결과

CascadeEnv, RL-dev OOF n = 1,347, seed 5개, μ = 0.5μ\*, B = 3. 괄호는 E15 대비 차이의 95% 신뢰구간입니다.

| 정책 | J | J_μ | 비용(분/clip) | J_μ − E15 |
|---|---:|---:|---:|---|
| REINFORCE | 63.36 | 62.69 | 0.130 | +1.33 [+0.68, +1.99] |
| PPO-clip | 62.82 | 62.29 | 0.105 | +0.93 [+0.21, +1.67] |
| CQL (오프라인) | 63.24 | 61.77 | 0.289 | +0.41 [−0.08, +0.91] |
| Double DQN | 62.01 | 60.57 | 0.282 | −0.79 [−1.50, −0.08] |
| E15 (기존 에이전트) | 62.64 | 61.36 | 0.250 | — |
| identity (편집 안 함) | 60.09 | 60.09 | 0 | — |

- 이 비교는 사전 지정 주 가설이 아닌 탐색적 비교입니다. 정책별 15개 비교 안에서 Holm 보정하면 REINFORCE p .001, PPO p .07로 REINFORCE만 유의합니다(덱 20장).
- REINFORCE와 PPO의 J_μ 이득은 주로 비용 절감(−48~58%)에서 나왔습니다. 41~51%의 clip에서 아무것도 실행하지 않고 원본을 제출했고, 그중 약 절반은 편집했다면 더 나았던 clip입니다.
- 이 비용은 도구 호출 수로 추정한 값입니다. 정책이 쓰는 분류기의 고정비(13.6초/clip)까지 넣으면 REINFORCE − E15는 **+0.41 [−0.22, +1.08], Holm p 0.21로 유의하지 않습니다.**
- 비용을 빼고(μ = 0) 품질 J만 보면 어떤 RL도 E15와 차이가 검출되지 않았습니다(PPO +0.48, Holm p 0.099).
- 보상과 clip을 섞은 대조 학습보다 REINFORCE +2.09 [+1.58, +2.61], PPO +1.73 [+1.25, +2.23] 높아, 정책이 clip별 신호를 학습한 것은 확인했습니다.
- 두 번째 CALL을 쓰는 비율은 0.1~0.3%로, 학습된 정책은 사실상 한 번만 결정했습니다.

같은 순위표에 넣지 않은 별도 실험(표본·지표·비용 정의가 다릅니다):

| 실험 | 표본 | 지표 | 결과 | 근거 |
|---|---|---|---|---|
| SeqEditEnv (실제 순차 편집) | RL-dev 120 clip 파일럿 | 심사 점수 − 실측 시간 비용 | 사전 등록 게이트 G1–G5 모두 미달 | 덱 26–28장, `phase2/seqenv/` |
| Active Editing (통제 환경) | test 240 (과목 RL-test와 별개) | 정답 오디오 대비 dB | REINFORCE − 최강 비RL 규칙 +0.49 [−0.10, +1.09], Case A | 덱 29장, `phase3/active/results/FINAL_ANALYSIS.json` |
| RLAIF 후보 선택 (덱 이후 추가 연구) | 봉인 69 clip | 기존 verifier 대비 ΔJ(%p) | 주 정책 −0.69 [−2.70, +1.43], 사전 기준 미달 | [`phase4_rlaif/docs/FINAL_RLHF_REPORT.md`](phase4_rlaif/docs/FINAL_RLHF_REPORT.md) |

---

## 4. 자료

- **최종 PPT:** `presentation/Reinforcement_Learning_Project_Final.pptx` / `.pdf`. 대본은 `presentation/PRESENTATION_SCRIPT_KR.md`, 슬라이드별 수치 근거는 `presentation/SLIDE_EVIDENCE_MAP.md`, 수치 검증표는 `presentation/VERIFIED_NUMBERS.md`입니다.
- **학습 모델:** [Release v1.0](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0)의 `model_bundle.tar.gz` (55,949,870 B, sha256 `8aee3a392dfda593c61a731704784d7884083444aa1cc195f2a8d389f324f1fc`). 구성과 선택 규칙은 묶음 안 `README.md`와 `presentation/MODEL_CHECKPOINTS.md`에 있습니다.
- **상세 실험:** 전체 결론 [`COURSE_PROJECT_FINAL_RESULTS.md`](COURSE_PROJECT_FINAL_RESULTS.md), MDP 정의 [`MDP_FORMULATION.md`](MDP_FORMULATION.md), 수식–코드 대조 `presentation/MATH_AND_IMPLEMENTATION.md`.
- **참고문헌:** 덱 33장(References)과 [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) §12. 강화학습 강의자료 01–12(2026년 2학기)를 이론 기준으로 썼습니다.
- **외부 코드·데이터·모델:** RL 라이브러리는 쓰지 않았습니다(PyTorch·numpy·scikit-learn만 사용). 데이터는 MMAE 벤치마크(GC-4 대회) 편집 로그와 Qwen3-Omni 심사기 점수에서 만들었습니다. 원본 오디오, 전체 지시문, 실행 로그, 심사 원점수, `table.npz`는 넣지 않았고, clip ID, 집계 결과 JSON, 그림용 지시문 예시 2개와 Active Editing 합성 지시문(`phase3/active/data/instances.jsonl`)은 들어 있습니다. 자세한 출처는 [`docs/CODE_PROVENANCE.md`](docs/CODE_PROVENANCE.md)에 있습니다.
