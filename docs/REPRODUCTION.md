# 상세 재현 문서 — Reinforcement Learning Project

> 저장소 첫 화면은 [README.md](../README.md)다. 이 문서는 데이터·환경·알고리즘·명령·결과를 자세히 적은 재현 문서이고, 경로는 모두 **저장소 루트 기준**이다.

## Reinforcement Learning for Audio Editing Agents: Learning Cost-Aware Stop-or-Edit Decisions and Testing Sequential Value

**오디오 편집 강화학습 에이전트: 비용 인지형 정지·편집 결정 학습과 순차성 검증**

강화학습 (2026년 2학기) 기말 프로젝트 · 1인 프로젝트
GitHub: https://github.com/plantsyoon/rl-audio-editing · 학습 모델: [Release v1.0 — model_bundle.tar.gz](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0)

> **평가 범위.** CascadeEnv 주요 비교(§7)는 **RL-dev 1,347 clip의 바깥 5-fold OOF(out-of-fold)** 결과다. 실제 순차 편집 환경 SeqEditEnv(§3.2)의 수치는 이와 별도인 **RL-dev 120 clip 파일럿** 결과다. 따로 떼어 둔 RL-test 300 clip은 모든 개발이 끝날 때까지 봉인했다. `rl/evaluate.py`는 `FREEZE.json`이 없으면 `split="test"` 요청을 거부한다. RL-test 300은 평가 계획 `aecrl/FREEZE.json`을 먼저 커밋한 뒤 2026-12-07에 한 번 평가했다(`aecrl/runs/final/FINAL_TEST.md`). REINFORCE − E15 J_μ +2.26 [+0.68, +3.98](Holm .009), − rule_cascade +1.86(Holm .008)은 재현됐고, 사전 정지 분류기(+0.74)·DP plug-in(+0.52) 대비 우위와 사전 등록 P1(동등성)·P2(PPO − E15 품질, Holm .11)는 확인되지 않았다. 재현 명령은 `aecrl/scripts/final_train.py`, `final_test.py`다(README §1.3 (4)).

---

## 1. Research Objective (연구 목표)

자연어 지시로 오디오를 편집하는 LLM(Large Language Model) 에이전트(MMAE(Massive Multitask Audio Editing benchmark) 벤치마크, 지표 IF = Instruction Following, CR = Content Retention)가 있다. 이 에이전트의 **"어떤 편집 시도를 실행하고, 언제 멈추고, 무엇을 제출할지"**를 강화학습 문제로 정식화했다. 그리고 실제 편집 로그와 judge 채점 결과로 agent를 학습시켰다.

1. **수업 목표.** 실제 데이터로 RL(Reinforcement Learning) 환경(state, action, reward)을 직접 설계한다. 여러 RL 알고리즘을 직접 구현해 학습하고, 같은 프로토콜로 평가한다.
2. **연구 질문.**
   - 비용을 고려한 정책이 기존 LLM 에이전트(E15)보다 나은가?
   - 이득은 어디서 오는가?
   - 순차 의사결정 자체가 이득을 주는가?
   - 실제로 오디오가 바뀌는 순차 환경에서는 결과가 어떻게 달라지는가?

핵심 구분:
- (1) RL 알고리즘이 정책을 **학습했다**는 것은 확인했다.
- (2) **순차** RL이 비순차 방법보다 이점을 준다는 것은 **확인하지 못했다**(§7.4).

---

## 2. Dataset & Preprocessing (데이터셋과 전처리)

| 단계 | 값 | 근거 |
|---|---|---|
| 원천 | MMAE eval1686: 1,686 clip. arm 9개(identity, E15, E12, E13, E10, E10b, E5b, E5bR, E5bR2)의 편집 로그(trace)와 공식 judge 채점(rubric별 3표) | `aecrl/data/build_report.md` |
| 제외 | newarch test500과 겹치는 clip **39개**를 뺐다. test500 겹침 53개 중 eval1686 안에 있는 것이 39개다 | `aecrl/data/splits.json` `excluded_test500_overlap` |
| pool | 1,647 | 동상 |
| 분할 | **RL-dev 1,347** (해시 4876d60d5239) / **RL-test 300** (해시 04529a71899e, 2026-12-07 1회 평가). 분할 seed 20261127 | `aecrl/data/splits_report.md` |
| 그룹 | 입력 wav md5가 같은 clip은 한 분할에만 넣었다. 137 그룹 / 370 clip이고, 분할을 가로지르는 그룹은 0개다 | `splits.json` `groups` |
| 교차검증 | RL-dev 바깥 5-fold(outer_test 269/270/270/270/268). 각 outer_train을 inner_train(≈80%)과 inner_val(≈20%)로 나눈다 | `splits.json` `folds` |
| 표(시뮬레이터) | `table.npz`: [1,686 × 9 arm] 배열. IF/CR/EM(Exact Match; 다수결·soft·vote 분할), trace 요약 φ(30차원), 도구 호출 수, wall-clock, 지시문 텍스트, 분류기 특징 | `aecrl/build/build_table.py` |
| 비용 | 도구 단가를 NNLS(Non-Negative Least Squares)로 추정했다(SAM(Segment Anything Model, SAM-Audio 분리기) 캐시 미적중 RL-dev trace, 5% trim, 적합 R² 0.40). 단가(초/호출)는 read 1.50, sam 10.03, auk 6.70, dsp 1.80, llm 0이다. 손익분기점 **μ\* = 0.10186 /분** | `aecrl/data/mu_star.json` |
| 누설 방지 | featurizer(TF-IDF(Term Frequency–Inverse Document Frequency)→SVD(Singular Value Decomposition), 표준화)와 보상 상수는 fold 학습부에서만 적합한다. `meta_*` 열과 점수 열은 상태에 넣지 않는다(화이트리스트 assert) | `aecrl/rl/featurize.py` |

### 이 저장소에 **포함하지 않은** 데이터와 이유

- **원본/편집 오디오(WAV(Waveform Audio File Format))를 넣지 않았다.** 상태 실험 캐시 `phase2/state/audio_cache/`만 해도 약 4.7 GB(1,831 파일)라 GitHub 용량 한도를 넘는다. 또 MMAE 챌린지 오디오는 재배포 권한을 확인하지 못했다.
- **챌린지 원천 데이터를 넣지 않았다.** 대상은 원본 편집 trace, `per_sample.json` 채점, `MMAE-meta-eval1686.json` 지시문이다. 챌린지 참가 과정에서 얻은 비공개 산출물이고, 재배포 권한을 확인하지 못했다. 서버 경로(`~/aec-agent-v2/…`, `~/aec/…`)에만 있다.
- **파생 표 `aecrl/data/table.npz`, `transitions_K3.npz`, `cost_*.npy`는 저장소에 들어 있다(2026-12-07 공개).** 지시문 텍스트와 clip별 judge 점수(RL-test 300 포함)가 들어 있어, §6의 학습·평가 명령을 저장소만으로 실행할 수 있다.
- **RL-test 300 평가 결과**는 `aecrl/runs/final/`(FINAL_TEST.md, test_results.json)와 호출 기록 `aecrl/test_once.json`에 있다. 평가에 쓴 최종 모델 20개(`best.pt`)는 Release v1.0의 `final_test_models.tar.gz`에 있다(2026-12-08 추가, SHA256SUMS 포함). test는 이미 1회 사용했으므로 `final_test.py`는 다시 실행하지 않는다. FREEZE 커밋 뒤 첫 test 실행 전에 `final_test.py`를 한 번 고쳤다(9f41e9e, 사전 정지 없는 seed의 오판율 평균·출력 형식 버그, J·J_μ·비교 계산은 불변). 기록의 마지막 두 건(12-07 19:29·19:30, identity)은 단위 테스트의 봉인 확인이 FREEZE 뒤 test를 읽은 것으로, 고정 정책이라 선택에 쓰이지 않았고 값은 FINAL_TEST의 identity 행과 같다. 테스트는 이후 test를 읽지 않도록 고쳤다. 최종 모델 checkpoint(`*.pt`)는 넣지 않았고 `final_train.py`로 다시 만든다.

---

## 3. Environment Design (환경 설계)

Gymnasium과 RL 라이브러리 없이 numpy/PyTorch로 직접 구현했다(`aecrl/rl/env.py`).

### 3.1 CascadeEnv (Phase 1 주 환경, Track B)

로그로 만든 **후보 선택형 순차 환경**이다.
- 에이전트는 arm(E15, E12, E13)의 **독립 로그 실행 결과**를 하나씩 "열어 볼지" 정한다.
- 열어 본 것 중 하나를 제출하거나, 원본(identity)을 제출한다.
- CALL_E12는 E15 출력을 입력으로 받지 않는다. 즉 각 arm은 원본 입력에서 독립 실행된 logged realization이다. **실제 도구 수준의 연쇄 편집이 아니다.**

| 요소 | 정의 |
|---|---|
| State(관측) | $`o_t=(x_i, m_t, \Phi_t, C_t, b_t/B)`$ = **149차원**<br>· $`x_i`$ 54 = 지시문 TF-IDF→SVD 32 + 구조 3 + 분류기 19<br>· 실행 마스크 3<br>· 실행한 arm의 trace 요약 3×30<br>· 누적 비용 1<br>· 남은 예산 비율 1<br>clip 정체 $`i`$는 관측에 없다(정보 상태 MDP(Markov Decision Process)) |
| Action | 7개(유효 행동 마스크 적용)<br>· `0–2` CALL_{E15,E12,E13}: 미실행이고 b>0일 때 유효<br>· `3` SUBMIT_identity: 항상 유효<br>· `4–6` SUBMIT_k: 실행한 arm만 유효 |
| Reward | CALL_k → $`-\mu c_{ik}`$ (분 단위 추정 도구 비용)<br>SUBMIT_j → $`R_{ij}=w\frac{N}{N_{IF}}\mathrm{IF}_{ij}+(1-w)\frac{N}{N_{CR}}\mathrm{CR}_{ij}+\beta\,\mathrm{EM}_{ij}`$ (분해 보상, 주 설정 w=0.5, β=0)<br>학습에는 soft(3표 평균)를, 평가에는 공식 다수결을 쓴다 |
| 전이·종료 | 같은 $`i`$에서는 결정적 lookup이다. SUBMIT이면 terminated다(truncation 없음). 예산 B=3, 지평 ≤ 4 step, **γ = 1** |
| 목적·지표 | $`J=0.5\,\mathrm{IF}+0.5\,\mathrm{CR}`$ (공식 sample macro ×100)<br>$`J_\mu=J-100\,\mu\,\bar C`$<br>주 설정 μ = 0.5μ\* |

`BanditEnv`(Track A)도 있다. 세 arm을 모두 실행한 뒤 고르는 1단계 문맥 밴딧이다. 문맥은 [x, φ×3]이다.

### 3.2 SeqEditEnv (Phase 2/3, 실제 순차 편집)

CascadeEnv에는 "편집 결과가 다음 입력이 되는" 구조가 없다. 그래서 실제 라우터와 도구로 $`x_{t+1}=f_{a_t}(x_t,q)`$를 실행하는 환경을 따로 만들었다(`phase2/seqenv/`).

| 항목 | 내용 |
|---|---|
| 행동 | INITIAL_EDIT, REROUTE, REPAIR_VERIFY, UNDO, STOP<br>· REPAIR_VERIFY: 청취기 확인 후 수리. 덱 표기는 "REPAIR-VERIFY"(50장)<br>· INITIAL_RETRY: run 분산 측정용, smoke 15 clip만 |
| 보상 | STOP 시 judge 점수(×100)에서 μ·실측 편집 시간을 뺀다. preserve는 행동이 아니라 종료 후처리다 |
| 파일럿 | RL-dev 120 clip, 노드 735, 실제 전이 615회, 분기점 240 |
| 결론 | 사전 등록 게이트 G1–G5가 모두 미달해서 **계획했던 본격 RL 학습은 중단했다.** 실패 원인을 확인하는 탐색적·진단용 분석에서만, 파일럿에서 수집한 실제 분기 트리 캐시로 REINFORCE·PPO(Proximal Policy Optimization) 정책을 학습해 보았다(§7.4-6) |

---

## 4. Implemented Algorithms (구현한 알고리즘)

모두 직접 구현했다(PyTorch, RL 라이브러리 미사용). 강의 예제와의 대응은 덱 60장(A18)과 `docs/CODE_PROVENANCE.md`에 정리했다.

| 분류 | 알고리즘 | 코드 | 비고 |
|---|---|---|---|
| **RL – value-based** | Double DQN(Deep Q-Network) (masked, Huber) / vanilla DQN | `aecrl/algos/ddqn/` | 유효 행동 마스크 max, 타깃망, replay |
| **RL – policy gradient** | REINFORCE + V baseline / LOO 그룹 기준선(RLOO(REINFORCE Leave-One-Out)) | `aecrl/algos/reinforce/` | "GRPO(Group Relative Policy Optimization)식" 폴더명이지만 구현은 RLOO다(std 정규화 없음) |
| **RL – actor-critic** | PPO-clip (masked, GAE(Generalized Advantage Estimation)) | `aecrl/algos/ppo/` | 분리 actor/critic, minibatch 256 |
| **RL – contextual bandit** | LinUCB(Linear Upper Confidence Bound) / LinTS(Linear Thompson Sampling) (bandit·full feedback) | `aecrl/algos/linucb_lints/` | Track A |
| **Offline RL** | CQL(Conservative Q-Learning) (α ∈ {0.1, 1, 3}), naive offline DQN/DDQN(Double Deep Q-Network), IS/WIS(Weighted Importance Sampling)/DR(Doubly Robust) OPE(Off-Policy Evaluation) | `aecrl/algos/X6_offline/` | 고정 로그 D에서만 학습 |
| **RL (강의 범위 밖)** | REINFORCE-Lagrangian (CMDP(Constrained Markov Decision Process)) | `phase2/reward/run_lag.py` | Altman 1999, Tessler et al. 2019 |
| 비RL – 모방 | BC(Behavior Cloning) | `aecrl/algos/X6_offline/` | RL 성능으로 세지 않는다 |
| 비RL – 지도학습 | direct MLP(Multi-Layer Perceptron) 라우터(x만 보는 비순차 정책) | `phase2/sequential/direct.py` | 순차성 검정의 대조군 |
| 비RL – 계획/회귀 | DP(Dynamic Programming) plug-in(부분집합 FQI(Fitted Q Iteration) 역방향 귀납) | `aecrl/rl/dp_plugin.py` | 회귀 기반 기준선 |
| 비RL – 규칙/기존 | E15(기존 LLM 에이전트), identity, rule_cascade, prestop_x+E15, random, oracle(상한 전용) | `aecrl/rl/baselines.py` | oracle은 학습된 성능이 아니다 |

하이퍼파라미터 격자와 fold별 선택값은 `presentation/HYPERPARAMS.md`에 있다.

---

## 5. Installation (설치)

학습은 모두 **CPU(Central Processing Unit)**로 했다. 서버 기준 환경은 다음과 같다.
- Python 3.11.15
- torch 2.5.1+cpu
- numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0, matplotlib 3.11.0, pandas 2.3.3

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.0 matplotlib==3.11.0 pandas==2.3.3
export CUDA_VISIBLE_DEVICES=""
```

- CUDA(Compute Unified Device Architecture) 빌드 torch는 쓰지 않는다. 서버 드라이버가 잠겨서 프로세스가 D state로 멈춘 일이 있었다(`aecrl/README.md` 서두).
- 상태 실험의 텍스트·오디오 임베딩(bge-small-en-v1.5, e5-small-v2, LAION-CLAP)을 다시 뽑으려면 추가 패키지(transformers 등)와 원본 오디오가 필요하다. 이 저장소만으로는 재현할 수 없다.

### 경로 규칙 (중요)

- 스크립트 다수가 루트 경로를 `~/aecrl`로 **하드코딩**한다. `rl/data.py`만 환경 변수 `AECRL_ROOT`로 바꿀 수 있다.
- `phase2/` 스크립트는 `~/aecrl/phase2/...`를 기대한다.
- 따라서 저장소를 받은 뒤 아래처럼 연결한다.

```bash
ln -s "$PWD/aecrl" ~/aecrl                 # 저장소의 aecrl/ 를 ~/aecrl 로
ln -s "$PWD/phase2" ~/aecrl/phase2         # phase2 스크립트용 (git에는 올리지 않음)
# phase2/sequential/compare.py, reeval.py, phase2/reward/a4_identity.py, cmp_ppo.py 는
# 서버 원래 폴더명 'algos/PPO-clip (masked, GAE) — Track B 주 알고리즘' 을 찾는다:
ln -s ppo "$HOME/aecrl/algos/PPO-clip (masked, GAE) — Track B 주 알고리즘"
```

- `aecrl/` 안의 코드(`rl/`, `tests/`, `scripts/`, 체크포인트 로더)만 쓸 때는 symlink 없이 `export AECRL_ROOT="$PWD/aecrl"`로도 된다. `tests.test_env`는 이 방식으로 Windows(로컬 conda, torch 2.11)에서도 31개 중 30개가 통과했다. 실패한 1개는 `/proc/self/fd`를 읽는 Linux 전용 GPU(Graphics Processing Unit) 가드 검사다.
- Double DQN 코드(`ddqn.py`, `train.py`, `run_grid.py`, `analyze.py`, `verify_oof.py` 등)는 이 저장소에서 결과 폴더 `aecrl/algos/ddqn/`에 함께 있다.
- `linucb_lints/runq.sh`와 `X6_offline/run_all.sh`는 인터프리터를 `~/aecrl/.venv/bin/python`으로 고정해 두었다. 다른 환경에서는 그 줄을 고친다.

---

## 6. Training & Evaluation Commands (학습·평가 명령)

### 6.0 무엇이 어디까지 재현되는가

| 수준 | 필요한 것 | 할 수 있는 것 |
|---|---|---|
| ① 저장소만 | 이 저장소 + CPU torch | 코드·수식 검토, 문서·결과 JSON(JavaScript Object Notation)·그림 확인, `presentation/scripts/generate_figures.py`로 그림 재생성(`figure_data/`만 읽는다. 이번에 다시 실행해 보지는 않았다) |
| ② + 파생 표 📊 | `aecrl/data/table.npz`(+ `transitions_K3.npz`, `cost_*.npy`). 저장소에 포함(§2) | smoke test, 비RL 기준선, 모든 CascadeEnv 학습·평가(REINFORCE, PPO, DDQN, LinUCB/LinTS, CQL/BC), Phase 2 보상·순차성·일반화 실험 |
| ③ + checkpoint 💾 | ② + 모델 묶음(§9) | 학습 없이 선택 checkpoint를 로드해 OOF 수치 재현(`load_and_eval.py`) |
| ④ + 원천 데이터 🔒 | 챌린지 원본 trace·judge 채점·지시문·오디오(재배포 불가) | `build/build_table.py`, `make_splits.py`로 표 재생성, 상태 실험 임베딩 재추출 |
| ⑤ + 편집 서비스·GPU | 챌린지 라우터, GPU 편집 서비스, judge 모델 | SeqEditEnv 트리 수집(`tree.py`, `route_worker.py`, `judge_stage.py`). **이 저장소만으로는 실행할 수 없다** |

학습은 모두 CPU로 했다. GPU가 필요한 것은 ⑤뿐이다.

아래 명령은 모두 코드에 실제로 있는 진입점과 인자를 확인한 것이다(argparse, docstring, launcher 기준. 2026-11-30 서버 사본에서 다시 확인).
- 공통 접두는 `cd ~/aecrl; P=python; export CUDA_VISIBLE_DEVICES=""`다.
- 서버에서는 `nice -n 19`를 붙여 1 job = 1 thread로 돌렸다.
- **표시:**
  - 🔒 **원천 데이터 필요.** 서버의 챌린지 원천 파일이 있어야 한다.
  - 📊 **`data/table.npz` 필요.** 파생 표가 있어야 한다. 저장소에 포함돼 있다(§2).
  - 💾 **checkpoint 필요.** 학습된 모델이 있어야 한다(§9 다운로드).

### 6.1 데이터셋 생성 (`aecrl/build/`)

```bash
$P build/build_table.py              # 🔒 → data/table.npz, table_meta.json, build_report.md (공식 macro 재현 assert)
$P -W ignore build/make_splits.py    # 🔒 (MMAE-meta-eval1686.json, 입력 wav md5) → data/splits.json, splits_report.md
$P build/unit_costs.py               # 📊 → data/mu_star.json, cost_tool.npy, cost_wall.npy (μ* 동결)
$P build/export_transitions.py       # 📊 → data/transitions_K3.npz (전이 52,704개)
```

### 6.2 smoke test와 기준선

```bash
$P -W ignore -m tests.test_env                                                   # 📊 31개 단위 테스트
$P -W ignore -m scripts.run_baselines --mu_mult 0 0.5 1.0 --B 3                  # 📊 비RL 기준선 OOF (주 설정)
$P -W ignore -m scripts.run_baselines --mu_mult 0 0.5 1.0 --B 1 --tag _B1
$P -W ignore -m scripts.run_baselines --mu_mult 0 0.5 --B 2 --arms DEP2 --tag _K2  # E13 제외 강건성
```

### 6.3 REINFORCE (`aecrl/algos/reinforce/`) 📊

```bash
cd ~/aecrl/algos/reinforce
python run_job.py --lr 1e-3 --G 4 --mu_mult 0.5 --B 3 --fold 0 --seed 0 --out runs/sel/<cfg>/f0_s0   # 단일 job
python launch.py sel --par 6        # 주 격자 lr{1e-4,3e-4,1e-3} × M{1,4,8} × μ{0,0.5} × 5 fold × 5 seed
python aggregate.py --select        # inner_val 기준 fold별 HP 선택 → sel.json
python launch.py abl                # no-baseline 절제 + 보상 셔플 대조 (sel.json 필요)
python launch.py ext                # Pareto μ, B=1, K=2, 민감도 (sel.json 필요)
python aggregate.py --report        # OOF 표·CI·그림 → results/*.json, RESULT_TABLES.md
python verify_ckpt.py               # 💾 checkpoint 복원 검증 → results/ckpt_verify.json
```

### 6.4 PPO (`aecrl/algos/ppo/`) 📊

```bash
cd ~/aecrl/algos/ppo
python train_job.py --setting P1 --fold 0 --eps 0.2 --c2 0.01 --seed 0 --out runs/grid/P1/f0/e0.2_c0.01/s0
python launch.py grid --par 12      # P2(μ=0), P1(μ=0.5μ*) × 5 fold × ε{0.1,0.2,0.3} × c2{0,0.01,0.05} × 5 seed
python aggregate.py select          # → runs/selection.json
python launch.py control diag explore
python aggregate.py report          # → results_summary.json, RESULT.md
```

### 6.5 Double DQN (`aecrl/algos/ddqn/`) 📊

```bash
cd ~/aecrl/algos/ddqn
python train.py --tag main_B3_mu0.50 --mu_mult 0.5 --lr 5e-4 --sync 500 --fold 0 --seed 0
python run_grid.py grid --mu_mult 0.5 0 1.0 --workers 10     # lr{1e-4,5e-4,1e-3} × sync{250,500}
python analyze.py select main_B3_mu0.50 main_B3_mu0.00 main_B3_mu1.00
python run_grid.py extra --workers 10                         # vanilla DQN, 셔플 대조, h128, 선형, Pareto
python analyze.py report                                      # → results.json, tables.md
python verify_oof.py                                          # 💾 선택된 best.pt 복원 → OOF 재계산 일치 확인
```

### 6.6 LinUCB / LinTS (`aecrl/algos/linucb_lints/`) 📊

```bash
cd ~/aecrl/algos/linucb_lints
python prep.py --fold 0                                        # fold별 비교군 캐시
python train.py --fold 0 --mode ucb --feedback bandit --alpha 1 --lam 1 --seed 0 [--save_ckpt 1]
python mkjobs.py && bash runq.sh jobs_grid.txt 10              # 격자 일괄 실행
python agg.py --stage select && python agg.py --stage final     # → summary.json, tables.md
```

### 6.7 Offline RL / BC (`aecrl/algos/X6_offline/`) 📊

```bash
cd ~/aecrl/algos/X6_offline
python gen_logs.py                                              # 고정 로그 D 생성 (fold × coverage)
python train.py --algo cql --alpha 0.1 --cov wide --fold 0 --seed 0   # algo ∈ {bc, dqn_max, ddqn, cql}
bash run_all.sh                                                 # 6 설정 × 2 coverage × 5 fold × 5 seed
python aggregate.py                                             # → summary.json, figs/
```

### 6.8 Phase 2 분석 (`phase2/`, 모두 탐색적)

| 실험 | 명령 | 필요 |
|---|---|---|
| A1/A2 보상 가중·EM 보상 | `phase2/reward/run_w.py` 각 job → `python agg_w.py --tags A1 --which own --out A1` | 📊 |
| A3 CMDP | `phase2/reward/run_lag.py` → `agg_lag.py` | 📊 |
| A4 identity 진단 | `python phase2/reward/a4_identity.py` | 📊💾 (REINFORCE·PPO best.pt) |
| B 상태 표현 | `python phase2/state/launch_state.py --states T TS ... --mu 0.5 0 --par 12` → `python agg_state.py` | 📊 + 임베딩 특징(`state/feats/`, 기본 미포함) |
| C 순차성 | `python phase2/sequential/compare.py --mu_mult 0.5 --B 3 --tag main`, `direct.py`, `c2_horizon.py`, `c3_diversity.py`, `a5_cost.py` | 📊💾 (reeval·compare는 checkpoint 재평가) |
| D 일반화·잡음 | `python phase2/generalization/launch.py --par 10` → `aggregate.py`, `noise.py` | 📊 |
| SeqEditEnv 게이트 | `python phase2/seqenv/gates.py --tag final`, `python phase2/seqenv/headroom.py --tag final` | `pilot/nodes_all.jsonl`(clip별 지시문 포함, 기본 미포함) |
| SeqEditEnv 수집 | `tree.py`, `route_worker.py`, `judge_stage.py` | 🔒 챌린지 라우터·GPU 편집 서비스·judge. **이 저장소만으로는 실행할 수 없다** |

### 6.9 발표 그림·수치

```bash
cd presentation
PYTHONUTF8=1 python scripts/extract_numbers.py     # 원 결과 JSON → figure_data/numbers.json
PYTHONUTF8=1 python scripts/generate_figures.py    # figure_data/*.json → figures/*.png|svg
```

덱 생성 스크립트(Node.js)는 작성자 PC의 외부 테마 파일을 절대 경로로 불러오므로 저장소에 넣지 않았다. 최종 산출물은 `.pptx`/`.pdf` 파일 자체다.

> **실행 확인(2026-11-30).** 결과 파일을 덮어쓰지 않는 명령만 실제로 돌렸다.
> - `python -W ignore -m tests.test_env`: 서버(torch 2.5.1+cpu)에서 **31/31 통과**(7.9 s). 로컬 Windows에서는 30/31(위 §5 참고).
> - `python load_and_eval.py ...`(§9): 선택 checkpoint 285개를 로드해 재평가. 서버와 로컬 모두 **285/285 비트 단위 일치**.
> - 나머지 학습·집계 명령은 결과 파일을 다시 쓰기 때문에 이번에는 실행하지 않았다. 진입점과 인자만 확인했다. 원 결과는 서버 실행 로그와 각 `RESULT.md`에 있다.

---

## 7. Reproducibility & Main Results (재현성과 주요 결과)

### 7.1 재현성 규칙

| 항목 | 내용 |
|---|---|
| seed | 학습 seed 0–4(5개). Pareto·일부 확장은 0–2. 분할 seed 20261127. 파일럿 clip 선택 seed 20261128 |
| fold | RL-dev 바깥 5-fold. outer_test를 이어 붙인 OOF n = 1,347로 보고한다 |
| 선택 규칙 | HP(Hyperparameter) 선택과 조기 종료/best checkpoint는 **inner_val에서만** 한다. 기준은 fold별 seed 평균 best inner_val J_μ다. outer_test는 보고에만 쓴다 |
| 예산 | 알고리즘당 환경 step 약 50k(PPO 51,200). 같은 seed·fold·특징을 쓴다 |
| 통계 | seed t-CI(학습 난수만 반영). clip 단위 complexity 층화 paired bootstrap 95%, 10,000회. Holm 보정(`aecrl/rl/stats.py`) |
| test | RL-test 300은 개발 내내 봉인했고, FREEZE.json 커밋 후 2026-12-07에 1회 평가했다(머리말). FREEZE 전에는 평가 코드가 거부한다 |
| 수치 출처 | 덱과 README의 수치는 모두 `presentation/VERIFIED_NUMBERS.md`(`figure_data/numbers.json`, 124 항목)에서 왔다 |

### 7.2 주 결과 (P1: B = 3, μ = 0.5μ\*, RL-dev OOF n = 1,347, seed 5)

| 정책 | 종류 | IF | CR | J | J_μ [seed t-CI] | 추정 비용(분) | vs E15 ΔJ_μ [paired 95%] |
|---|---|---:|---:|---:|---|---:|---|
| REINFORCE (V/RLOO) | RL | 37.17 | 89.55 | 63.36 | **62.69** [62.35, 63.04] | 0.130 | **+1.33 [+0.70, +1.99]** |
| PPO-clip (GAE) | RL | 35.88 | 89.76 | 62.82 | **62.29** [62.14, 62.44] | 0.105 | +0.93 [+0.22, +1.67] |
| CQL α=0.1 | 오프라인 RL | 39.02 | 87.46 | 63.24 | 61.77 [61.67, 61.86] | 0.289 | +0.41 [−0.08, +0.91] |
| BC | 모방(비RL) | 39.22 | 86.86 | 63.04 | 61.72 [61.68, 61.75] | 0.260 | +0.36 [−0.12, +0.83] |
| Double DQN | RL | 35.72 | 88.29 | 62.01 | 60.57 [60.30, 60.84] | 0.282 | −0.79 [−1.50, −0.08] |
| offline DQN (naive) | 오프라인 RL | 36.85 | 87.97 | 62.41 | 60.16 [59.85, 60.47] | 0.443 | −1.21 [−1.89, −0.49] |
| rule_cascade | 비RL | 39.41 | 86.76 | 63.08 | 61.81 | 0.250 | |
| prestop_x+E15 | 비RL | 39.68 | 85.87 | 62.78 | 61.74 | 0.204 | |
| DP plug-in (FQI) | 비RL | 38.22 | 88.11 | 63.17 | 61.57 | 0.314 | |
| E15 (기존 LLM 에이전트) | 비RL | 41.64 | 83.63 | 62.64 | 61.36 | 0.250 | |
| identity (무편집) | 비RL | 26.35 | 93.83 | 60.09 | 60.09 | 0 | |
| random (20 seed) | — | 32.12 | 89.16 | 60.64 | 58.81 | 0.359 | |

- 추가 비교: REINFORCE − rule_cascade **+0.88 [+0.29, +1.48]**, REINFORCE − DP plug-in +1.13 [+0.68, +1.58], PPO − rule_cascade +0.48 [−0.17, +1.14](유의 아님).
- μ = 0(품질만, P2)에서는 PPO J 63.12, REINFORCE 62.86, E15 62.64, rule_cascade 63.08이다.
  - PPO − E15 +0.48 [+0.00, +0.97], Holm p = 0.099로 **유의하지 않다**.
  - **어떤 RL 정책도 품질(J)에서 E15와 통계적으로 구분되지 않았다.**
- REINFORCE와 PPO의 우열은 주장하지 않는다.
  - μ = 0.5μ\*에서는 REINFORCE − PPO +0.40 [+0.15, +0.66]이다(탐색적, 비조정).
  - μ = 0에서는 순서가 반대다.

### 7.3 학습이 실제로 일어났다는 증거 (μ = 0.5μ\*)

| 알고리즘 | 학습 전 대비 ΔJ_μ | 정상 − 보상 셔플 |
|---|---|---|
| REINFORCE | +3.68 [+3.06, +4.31] | +2.09 [+1.58, +2.61] |
| PPO | +3.06 [+2.53, +3.61] | +1.73 [+1.25, +2.23] (고정 HP 기준) |
| Double DQN | +1.20 [+0.71, +1.70] | +1.04 [+0.58, +1.50] (seed 단위 Welch; `presentation/scripts/ddqn_shuffle_seed_ci.py`) |

보상 셔플은 clip 특징과 보상의 연결만 끊는다. 정상 학습이 셔플보다 높다는 것은 정책이 **clip별 신호를 학습했다**는 뜻이다. 순차 RL이 필요하다는 증거는 아니다.

### 7.4 해석과 주의 (덱과 같은 단서)

1. **비용은 추정 도구 비용이다.**
   - NNLS 도구 호출 수 모형이고, LLM 라우터 시간은 0으로 잡힌다.
   - 실제 전체 실행 시간이 아니다. 실측 wall-clock 대비 검증 R²는 0.28이다.
   - REINFORCE −48%, PPO −58%의 비용 절감은 이 모형 기준이다.
2. **분류기 비용 단서.**
   - 비용을 실측 wall 시간으로 바꾸고 정책이 쓰는 분류기 특징의 공유 고정비(13.6 s/clip, 상한 근사)를 더하면 REINFORCE − E15는 **+0.41 [−0.22, +1.08], p_Holm 0.21로 유의하지 않다.**
3. **비유의 ≠ 동등.**
   - CI(Confidence Interval)가 0을 포함하는 차이(CQL, BC, PPO − rule_cascade, μ=0의 모든 RL − E15)는 "차이를 검출하지 못했다"는 뜻이지 "같다"는 뜻이 아니다.
   - PPO − DP plug-in 동등성은 사전 등록 기준(95% CI ⊂ [−1, +1])으로도, 보조 TOST(Two One-Sided Tests, p = 0.1385, 90% CI에 해당)로도 동등 판정에 **실패**했다. test도 사전 등록 기준인 95% CI로 판정했다.
4. **이득의 출처는 주로 사전 정지다.**
   - 사전 정지는 아무것도 실행하지 않고 원본을 제출하는 것이다. REINFORCE 41%, PPO 51%다.
   - E15 대비 IF 손실 −4.47 중 −3.72(83%)가 사전 정지 identity에서 나왔다.
   - 사전 정지의 약 47–49%는 편집했으면 나았을 clip이다(false prestop).
5. **순차 의사결정의 이점은 확인하지 못했다.**
   - 2번째 CALL 비율은 0.10%(REINFORCE)와 0.28%(PPO)다.
   - open-loop 절단과의 차이는 +0.01 [−0.15, +0.18]이다.
   - B=3 − B=1은 +0.15 [−0.05, +0.35]로 유의하지 않다.
   - x만 보는 비순차 direct MLP 대비 REINFORCE는 +0.39 [+0.10, +0.69]이고, PPO는 −0.01 [−0.36, +0.33]이다.
6. **SeqEditEnv 사전 등록 게이트 G1–G5는 모두 실패했다**(예: G1 수리 headroom +2.23 [+0.41, +4.10], Holm p 0.090).
   - 사후 재채점(탐색적)에서는 G2′ +2.55 [+0.80, +4.44]가 수치 기준을 넘었다. 그러나 사전 등록이 아니므로 판정은 유지한다.
   - 게이트 미달 뒤 진단용으로 수집된 트리 캐시에서 REINFORCE·PPO를 학습했다(탐색적, 후속 1회 120 clip). 고정 정책 P4 대비 REINFORCE(S1 시작) +0.14 [−1.37, +1.70], PPO −1.14 [−3.06, +0.84]로 차이를 검출하지 못했다. 이 진단용 RL의 fold·seed 조건은 위 기준선과 다를 수 있다.
7. 수치의 평가 단위: CascadeEnv는 RL-dev OOF(n = 1,347), SeqEditEnv는 120 clip 파일럿이다. 두 수치는 합치지 않는다.

---

## 8. Repository Layout (저장소 구조)

```
README.md                  ← 개요·설치·주요 결과
docs/                      ← REPRODUCTION.md(이 파일), HANDOUT_CHECKLIST.md, CODE_PROVENANCE.md
aecrl/                     ← 서버 ~/aecrl 과 같은 구조 (~/aecrl 로 symlink)
  README.md                  환경 API·데이터 필드·규칙 상세
  rl/                        env.py(CascadeEnv/BanditEnv), data.py, featurize.py, evaluate.py, stats.py,
                             nets.py, buffers.py, baselines.py, dp_plugin.py
  build/  scripts/  tests/   데이터셋 생성, 기준선, smoke test
  data/                      mu_star.json, splits.json, *_report.md  (table.npz 등은 §2 참조)
  algos/{reinforce,ppo,ddqn,linucb_lints,X6_offline}/   코드 + RESULT.md + 집계 JSON + 그림
phase2/                    ← 보상(reward)·상태(state)·순차성(sequential)·일반화(generalization)
                             ·SeqEditEnv(seqenv)·도구 수준 감사(toolrl, 종료)
presentation/              ← 보고서 PPT/PDF, 그림, 수치 검증표, MODEL_CHECKPOINTS.md
phase3/active/             ← Active Editing 통제 환경(덱 25·58·59)
extra/phase4_rlaif/        ← 과제 범위 밖: RLAIF 후보 선택 추가 연구(덱 이후, 원자료 jsonl 제외)
(release/)                 ← 로컬 모델 묶음 사본. .gitignore로 제외, Release 자산/외부 링크로만 배포(§9)
MDP_FORMULATION.md         ← MDP 정식화·사전 지정 비교(P1·P2) 계획서
docs/background/           ← 개발 중 정리 문서: COURSE_PROJECT_FINAL_RESULTS.md, INTEGRATED_RESULTS.md, THEORY_NOTES.md
```

---

## 9. Trained Checkpoints (학습된 모델)

**다운로드: [GitHub Release v1.0](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0)** (묶음 `model_bundle.tar.gz`, 55,949,870 B ≈ 56 MB, sha256 `8aee3a392dfda593c61a731704784d7884083444aa1cc195f2a8d389f324f1fc`)

checkpoint는 git에 넣지 않는다(파일 수가 많고, 단일 파일은 최대 0.69 MB). 주 결과에 쓴 **선택 checkpoint만** 묶음 하나로 배포한다. 묶음은 서버에서 만들었고(2026-11-28), 자세한 목록·검증 결과는 `presentation/MODEL_CHECKPOINTS.md`에 있다.

### 9.1 묶음 내용 (checkpoint 285개, 압축 전 70.9 MB)

| 폴더 (`checkpoints/…`) | 알고리즘 | 설정 | 선택 근거 (묶음 안 `selection/`) | 개수 |
|---|---|---|---|---:|
| `reinforce/mu0.50`, `mu0.00` | REINFORCE (V / RLOO 기준선) | μ = 0.5μ\* (주 설정), μ = 0 | `selection/reinforce_sel.json` (fold별 lr·G) | 25 + 25 |
| `ppo/P1`, `P2` | PPO-clip (GAE) | P1 = μ 0.5μ\*, P2 = μ 0 | `selection/ppo_selection.json` (fold별 ε·c2) | 25 + 25 |
| `ddqn/main_B3_mu{0.50,0.00,1.00}` | Double DQN | μ = 0.5μ\*, 0, 1.0μ\* | `selection/ddqn_*_selection.json` (fold별 lr·sync) | 75 |
| `X6_offline/wide/{cql_a0.1,bc}` | CQL α=0.1 / BC(비RL) | μ = 0.5μ\*, wide 로그 | α=0.1이 inner_val로 5/5 fold 선택(X6 RESULT §3) | 25 + 25 |
| `linucb_lints/{LinUCB,LinTS}-{bandit,full}` | LinUCB / LinTS (Track A) | μ = 0 | `selection/linucb_selected.json` | 4 × 15 |

- 각 설정은 **5 fold × 5 seed**다(fold k 모델은 outer_train(k)의 inner_train으로 학습하고 inner_val로 조기 종료·HP 선택, outer_test(k)로 OOF 평가). LinUCB/LinTS만 checkpoint 저장 run이 seed 0–2(3개)다. 보고 수치(seed 5개)와 seed 수가 다르다.
- 상태 149차원, 행동 7개(CALL×3, SUBMIT_identity, SUBMIT×3), 망은 MLP 64-64(ReLU(Rectified Linear Unit)). LinUCB/LinTS는 문맥 145차원, arm 4개(identity, E15, E12, E13)의 선형 모형이다.
- 묶음에는 `MANIFEST.json`(파일별 sha256·크기·fold·seed·cfg·차원), `SHA256SUMS`, `selection/`, `expected.json`(학습 job이 기록한 outer_test 선택과 J/J_μ; 지시문·오디오·judge 점수는 없음), `load_and_eval.py`, `VERIFY_REPORT.json`이 들어 있다.

### 9.2 로드·재평가 (📊 `table.npz` 필요, GPU·편집 서비스 불필요)

```bash
tar -xzf model_bundle.tar.gz && cd model_bundle
sha256sum -c SHA256SUMS --quiet
export CUDA_VISIBLE_DEVICES=""
# 주 설정 REINFORCE·PPO, fold 0 (seed 0–4)
python load_and_eval.py --bundle . --code <저장소>/aecrl --algo reinforce ppo --setting mu0.50 P1 --folds 0
# 전체 285개 + seed별 OOF(n = 1,347) 재계산
python load_and_eval.py --bundle . --code <저장소>/aecrl --report verify.json
```

`load_and_eval.py`는 fold의 featurizer와 보상을 outer_train에서 다시 적합하고, checkpoint를 새 망에 로드해 greedy 정책으로 outer_test를 평가한다. 그리고 clip별 선택과 J/J_μ를 학습 job 기록과 비교한다.

**확인 결과(2026-11-28 서버 torch 2.5.1+cpu, 2026-11-30 기준 묶음과 같은 파일; 로컬 Windows torch 2.11 CPU에서도 같음):** 285/285 run에서 clip별 선택과 J/J_μ가 저장값과 **비트 단위로 같았다**. 재계산한 OOF 평균 J_μ(μ = 0.5μ\*)는 REINFORCE 62.69, PPO 62.29, CQL 61.77, BC 61.72, Double DQN 60.57이다. μ = 0의 J는 PPO 63.12, REINFORCE 62.86이다. 모두 §7.2와 같다.

학습 폴더 안의 원래 검증 스크립트 `algos/reinforce/verify_ckpt.py`, `aecrl/algos/ddqn/verify_oof.py`도 같은 확인을 한다. 다만 결과 JSON을 학습 폴더에 다시 쓴다.

### 9.3 서버에 있는 전체 checkpoint (배포하지 않음)

| 위치(서버 `~/aecrl/`) | 파일 | 개수 | 크기 |
|---|---|---:|---:|
| `algos/reinforce/runs/` | best.pt / final.pt / mid25k.pt | 1,000 / 712 / 188 | 59.5 / 82.9 / 22.0 MB (계 164.4 MB) |
| `algos/PPO-clip …/runs/` | best.pt / final.pt / mid.pt | 625 / 125 / 50 | 73.5 / 42.6 / 17.5 MB (계 133.6 MB) |
| `algos/Double DQN (masked)/runs/` | best.pt / final.pt / mid.pt | 660 × 3 | 계 478.0 MB |
| `algos/linucb_lints/ckpt/` | ck_*_{best,mid,final}.pt | 180 | 124.2 MB |
| `algos/X6/runs/` | ckpt_{init,mid,best,final}.pt | 300 × 4 | 계 71.0 MB |
| `phase2/` (reward·state·generalization·sequential·seqenv analysis) | best / final / best_own / best_off / mid25k 등 | 5,274 | 374.6 MB |

---

## 10. Presentation Files (보고서)

| 파일 | 내용 |
|---|---|
| `presentation/Reinforcement_Learning_Project_Final.pptx` / `.pdf` | **최종 보고서**, 63장(본문 28 + 부록 35), 한국어 Speaker Notes |
| `presentation/VERIFIED_NUMBERS.md`, `figure_data/numbers.json` | 모든 수치의 출처·상태 검증표 |
| `presentation/MATH_AND_IMPLEMENTATION.md`, `HYPERPARAMS.md` | 수식–코드 대조, 하이퍼파라미터 |
| `presentation/figures/` | 그림 PNG(Portable Network Graphics; 200 dpi)/SVG. `scripts/generate_figures.py`로 다시 만들 수 있다 |

---

## 11. Limitations (한계)

- **로그 시뮬레이터.** CascadeEnv는 이미 실행된 logged realization 중에서 고르는 환경이다. 실제 도구 수준의 순차 편집이 아니다. 또 순서 무관성 가정(보상·관측이 실행 집합에만 의존)이 필요하다.
- **추정 비용.** NNLS 도구 호출 수 모형이고, LLM 시간은 0으로 잡힌다. 실측 wall 대비 검증 R²는 0.28이다. 분류기 비용을 넣으면 주 이득이 유의하지 않다.
- **학습 보상과 평가 지표가 다르다.** 학습은 soft(3표 평균) 보상의 대리 목적이고, 평가는 공식 다수결이다. judge 잡음이 있다. 같은 오디오 재채점 |Δ|는 다수결 기준 9.8이다.
- **단일 데이터셋, 작은 표본.** MMAE eval1686 하나만 썼다. OOF 1,347에서 검출 가능한 최소 효과는 Jμ 약 1.1, J 약 0.7이다(덱 56장, `phase2/generalization/results/noise.json`의 seed 간 차 표준편차 기준).
- **E15 선택 편향(winner's curse).** E15는 1,686 전체에서 고른 조건이다. 그래서 E15와의 비교가 독립적이지 않다.
- **순차성 부재.** 학습된 정책은 사실상 1단계 결정(실행할지 말지)만 한다. SeqEditEnv의 사전 등록 게이트는 120 clip 파일럿에서 모두 미달했다. 작은 표본의 비유의 결과는 효과가 없다는 뜻이 아니다.
- **관측 정보.** 상태를 바꿔 본 실험(텍스트·오디오 임베딩 추가)으로 false prestop이 줄지 않았다. 다만 이것은 "현재 방식으로 활용하지 못했다"는 것이다. 정보가 원천적으로 없다는 뜻은 아니다.
- **환경 차이.** Phase 2의 일부(A1 재현, P5 PPO)는 로컬 torch 2.11 CPU에서 돌렸다. 서버 torch 2.5.1과 선택이 완전히 같은 run은 76/500이다.
- **test 1회.** 주요 분석은 RL-dev 안에서 했다. RL-test 300 1회 평가에서는 E15·규칙 정책 대비 우위만 재현됐고, 분류기·DP 대비 우위와 사전 등록 P1·P2는 확인되지 않았다. n = 300의 최소 검출 효과는 약 3.2 J다. 최종 학습은 로컬 Windows CPU에서 했고 서버 실행과 비트 단위로 같지 않다.
- **도구 수준 RL**(행동 = 도구·파라미터·구간) 조사는 RL 학습 조건을 만족하는 문제를 찾지 못해 종료했다(덱 57장). 정보 획득 구조는 Active Editing 통제 환경에서 따로 시험했다(덱 25장·58장, `phase3/active/`).

---

## 12. References (참고문헌)

모든 항목은 `presentation/REFERENCES_VERIFIED.md`에서 검증 수준과 사용처를 확인했다.

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. 강화학습 강의자료 01–12 (2026년 2학기).
3. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
4. van Hasselt, H., Guez, A., & Silver, D. (2016). Deep Reinforcement Learning with Double Q-Learning. *AAAI-16*.
5. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256.
6. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
7. Schulman, J., et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR 2016*.
8. Kool, W., van Hoof, H., & Welling, M. (2019). Buy 4 REINFORCE Samples, Get a Baseline for Free! *ICLR 2019 Workshop drlStructPred*.
9. Shao, Z., et al. (2024). DeepSeekMath. arXiv:2402.03300. (GRPO 개념. 구현한 것은 RLOO다)
10. Liu, Z., et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective. arXiv:2503.20783.
11. Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. *WWW 2010*.
12. Agrawal, S., & Goyal, N. (2013). Thompson Sampling for Contextual Bandits with Linear Payoffs. *ICML 2013*.
13. Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). Conservative Q-Learning for Offline Reinforcement Learning. *NeurIPS 2020*.
14. Fujimoto, S., Meger, D., & Precup, D. (2019). Off-Policy Deep Reinforcement Learning without Exploration. *ICML 2019*.
15. Ernst, D., Geurts, P., & Wehenkel, L. (2005). Tree-Based Batch Mode Reinforcement Learning. *JMLR*, 6, 503–556.
16. Jiang, N., & Li, L. (2016). Doubly Robust Off-policy Value Evaluation for Reinforcement Learning. *ICML 2016*.
17. Altman, E. (1999). *Constrained Markov Decision Processes*. Chapman & Hall/CRC.
18. Tessler, C., Mankowitz, D. J., & Mannor, S. (2019). Reward Constrained Policy Optimization. *ICLR 2019*.
19. Ray, A., Achiam, J., & Amodei, D. (2019). Benchmarking Safe Exploration in Deep Reinforcement Learning. OpenAI.
20. Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT. arXiv:2305.05176.
21. Ong, I., et al. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665.
22. Ma, Z., et al. (2026). MMAE: A Massive Multitask Audio Editing Benchmark. arXiv:2606.07229. (데이터·지표 출처)
23. Wu, Y., et al. (2023). Large-scale Contrastive Language-Audio Pretraining (LAION-CLAP). *ICASSP 2023*.
24. Xiao, S., et al. (2023). C-Pack (BGE(BAAI General Embedding)). arXiv:2309.07597.
25. Wang, L., et al. (2022). Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5). arXiv:2212.03533.

**코드 출처.** 강의 예제(ex009, ex014–ex017, ex022, ex023)의 갱신식과 구조를 바탕으로 직접 다시 구현했다. 출처 분류와 확인할 항목은 `docs/CODE_PROVENANCE.md`에 있다. AI(Artificial Intelligence) 코딩 도구의 도움을 받았고, 수식과 코드는 `presentation/MATH_AND_IMPLEMENTATION.md`에서 줄 단위로 대조했다.
