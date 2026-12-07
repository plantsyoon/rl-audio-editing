# CODE_PROVENANCE — 코드 출처 점검표

작성 2026-12-07. 이 저장소 사본(`rl-audio-editing/`)의 코드를 직접 읽고 작성했다.

**점검 방법**
- 강의 예제(`01_code/ex016, ex017, ex022, ex023`, `ex014/ex015`)와 줄 단위로 비교했다.
- 널리 알려진 공개 구현(CleanRL `ppo.py`·`dqn.py`, Spinning Up `vpg`/`ppo` 버퍼, PyTorch 공식 DQN 튜토리얼, Stable-Baselines3 `RolloutBuffer`)과도 비교했다. 단, 작성자가 기억하는 구조·변수명·특징적 주석 수준에서만 비교했다. 원문을 내려받아 diff하지는 않았다.
- 유사도 수치는 내지 않았다(검사기 없음).

**분류 기준**
- 표준 공식: 교재·논문의 식을 그대로 코드로 옮긴 것. 누가 짜도 비슷한 한두 줄 관용구도 여기에 넣었다.
- 일반 PyTorch API 사용: `gather`, `Categorical`, `clip_grad_norm_` 같은 API를 문서대로 호출한 것.
- 외부 패키지 사용: import해서 호출만 한다. 코드를 저장소에 복사하지 않았다.
- 외부 코드 직접 복사: 함수 단위 이상으로 같은 코드. **이번 점검에서는 찾지 못했다.**
- 프로젝트 고유 로직: 이 문제에 맞춰 새로 설계한 부분.

**결론 요약**
- 함수 단위로 외부 코드를 그대로 옮긴 곳은 찾지 못했다.
- 공개 구현과 **형태가 같은 한 줄 관용구**는 있다. PPO 진단 지표(approx KL k3, clip fraction, explained variance, advantage 정규화), 링 버퍼 포인터 갱신, GAE 역방향 루프다. 모두 표준 공식이다. 출처를 물으면 "표준 식, CleanRL/SB3에도 같은 형태가 있다"고 답할 수 있게 아래 표에 적었다.
- 저장소에 vendoring(복사 포함)한 외부 코드나 LICENSE 파일은 없다(`third_party/` 없음, 소스에 copyright/SPDX 헤더 없음).

---

## 1. 파일·함수별 출처표

경로는 저장소 루트 기준이다. 줄 번호는 2026-12-07 사본 기준이다.

### 1.1 환경·보상·상태 (최우선)

| 파일·함수 | 역할 | 분류 | 대조한 출처 | 프로젝트에서 바꾼/고유한 동작 | 남은 확인 사항 |
|---|---|---|---|---|---|
| `aecrl/rl/env.py` `CascadeEnv` (L17–93) | Track B MDP. 로그 표를 조회하는 결정적 시뮬레이터 | 프로젝트 고유 로직 | Gymnasium `reset/step` 관례만 따름. 강의 예제에는 자체 환경 없음 | Gymnasium 미사용. `|A|=2K+1`(CALL_k, SUBMIT_0, SUBMIT_j). terminated만 쓰고 truncation 없음. `info["row"]`(clip 정체)는 특권 기준선만 쓰도록 주석으로 제한 | `info["phi_raw"]`(L86)를 비특권 `RuleCascade`가 읽는다. 실행한 arm의 trace 요약이라 관측 가능하다는 근거를 설명할 수 있어야 함 |
| `env.py` `action_mask` (L51–57) | 유효 행동 마스크 | 프로젝트 고유 로직 | — | CALL_k ⇔ m_k=0 ∧ b>0, SUBMIT_0 항상, SUBMIT_j ⇔ m_j=1. 종료 뒤 전부 False | 종료 상태의 빈 마스크를 DDQN 타깃에서 처리하는 방식(`ddqn.py` L63–64)과 함께 설명 |
| `env.py` `step` (L59–75) | 전이·보상 | 프로젝트 고유 로직 | — | CALL 보상 `−μ·c_ik`(L70), SUBMIT 보상 `R[i,j]`(L73), γ=1 | 없음(테스트 `test_env.py` §2–§4가 덮음) |
| `env.py` `BanditEnv` (L96–130) | Track A 한 단계 선택 | 프로젝트 고유 로직 | — | full/bandit feedback 두 판 | — |
| `aecrl/rl/data.py` `reward_matrix` (L58–73) | 분해 보상 R_ij | 프로젝트 고유 로직(식 설계) | MMAE 공식 지표(IF/CR macro) 정의 | 상수 N/N_IF, N/N_CR를 fold 학습부에서만 계산 → 학습부 평균이 공식 macro와 정확히 같아짐 | `n_if`·`n_cr`를 `kind`와 무관하게 다수결 `tab.IF`의 NaN 패턴으로 센다(L70). soft/v1/v23의 NaN 위치가 같다는 전제를 확인 |
| `data.py` `macro_metrics`, `per_clip_J` (L76–94) | 공식 지표 재계산 | 프로젝트 고유 로직 | MMAE 지표 정의 | J = 0.5·IF + 0.5·CR, micro는 보조 | — |
| `aecrl/rl/featurize.py` `Featurizer` (L27–80), `check_whitelist` (L13–24) | 상태 인코더 | 외부 패키지 사용(scikit-learn TF-IDF·TruncatedSVD) + 프로젝트 고유 로직 | scikit-learn 문서 | 적합은 fold 학습부에서만. 금지 열 assert. obs = [x, m, m⊙Φ, C_t, b/B] | 금지 문자열 검사에서 x 열만 "IF"를 예외로 둔다(L21; phi 열은 L23에서 "IF"도 검사). 이 예외의 이유를 설명할 수 있어야 함 |
| `aecrl/rl/nets.py` `MLP`, `masked_logits`, `masked_dist`, `normalized_entropy`, `ActorCritic` (L11–62) | 망·마스크 분포 | 일반 PyTorch API 사용 + 표준 공식 | 강의 ex017 `PolicyNet`(softmax+Categorical), ex022 `pi/v`. CleanRL·SB3의 invalid-action masking 관용(로짓에 큰 음수) | 무효 로짓 −1e9, 정규화 엔트로피 H/ln|A(s)| [10 p.24] | — |
| `aecrl/rl/buffers.py` `ReplayBuffer` (L7–35) | 균등 재현 버퍼 | 표준 공식(관용구) | 강의 ex016은 `deque`. Spinning Up `ReplayBuffer`의 `ptr=(ptr+1)%max_size; size=min(size+1,max_size)`와 같은 두 줄 관용구(L22) | mask(s), mask(s′) 저장. numpy 링 버퍼 | — |
| `buffers.py` `RolloutBuffer.compute` (L56–68) | GAE | 표준 공식 | 강의 ex022 L71–76(역방향 누적). SB3 `compute_returns_and_advantage`, CleanRL GAE 루프와 같은 알고리즘·구조(`ret = adv + v`) | 종료 마스크를 현재 step의 `d[t]`로 둔다(SB3는 `episode_starts[t+1]`). 변수명 다름 | 없음(`test_env.py` §6: λ=1 → G−V, λ=0 → TD 오차) |
| `buffers.py` `reward_to_go` (L70–76) | MC 리턴 | 표준 공식 | 강의 ex017 `calc_returns` | γ·(1−d) 마스크 | — |

### 1.2 알고리즘 핵심 갱신

| 파일·함수 | 역할 | 분류 | 대조한 출처 | 프로젝트에서 바꾼/고유한 동작 | 남은 확인 사항 |
|---|---|---|---|---|---|
| `aecrl/algos/ddqn/ddqn.py` `DDQN.target` (L60–72) | (Double) DQN 타깃 | 표준 공식 | 강의 ex016 `train_double_dqn` L120–121(주망 argmax → 타깃망 gather). PyTorch DQN 튜토리얼은 vanilla max 타깃, soft update라 다름 | 다음 상태 argmax를 **마스크 안에서만**(L68). 종료 행의 빈 마스크를 True로 채운 뒤 (1−d)로 0을 곱함(L63–64). γ=1 | L63–64가 왜 필요한지(빈 마스크면 argmax가 −1e9 행을 고름) 설명 |
| `ddqn.py` `DDQN.update` (L74–86) | 손실·최적화·타깃 동기화 | 일반 PyTorch API 사용 | ex016(MSE, Adam, hard copy). Huber(`smooth_l1_loss`)는 PyTorch 튜토리얼·CleanRL에도 있음 | Huber, grad-norm clip 10, gradient step 기준 hard copy(`target_sync`) | — |
| `ddqn/train.py` `main` (L48–160) | 학습 루프·조기 종료 | 프로젝트 고유 로직 | ex016 루프 | step 단위 ε 1.0→0.05(L118), step마다 1회 갱신, inner_val로 best 선택, reward-shuffle 대조군(L83–85) | — |
| `aecrl/algos/reinforce/reinforce.py` `Reinforce.update` (L120–155) | REINFORCE + baseline | 표준 공식 + 프로젝트 고유 로직 | 강의 ex017 L87–112(주석 처리된 baseline 판). Spinning Up `simple_pg`는 `-(logp*weights).mean()`로 다름 | baseline 3종: V(detach)(L125–128), **leave-one-out 그룹 평균(RLOO)**(L129–133), none. 손실을 에피소드 수로 나눔(L140). 엔트로피 0.01 | `baseline="group"`이고 M(코드 변수 `G`) = 1이면 L131에서 0으로 나눈다. 설정 파일에서 group일 때 M≥2인지 확인. L143의 `clip_grad_norm_(…, 1e9)`는 로그용(실제 clip 없음) |
| `reinforce.py` `collect`, `reward_to_go` (L82–117) | 같은 clip M회 rollout | 프로젝트 고유 로직 | — | 에피소드 경계를 `ep` 배열로 판정 | — |
| `aecrl/algos/ppo/ppo.py` `PPO.collect` (L101–134) | 수집·GAE 1회 | 표준 공식 + 프로젝트 고유 로직 | 강의 ex022 구조(T step → GAE → K epoch). rollout이 에피소드를 자르면 V(s_T)로 bootstrap하는 방식은 CleanRL/SB3와 같은 개념 | 수집 시 마스크 저장, 같은 마스크로 old log-prob 고정(L114) | — |
| `ppo.py` `PPO.update` (L137–174) | PPO-clip 손실 | 표준 공식 | 강의 ex022 L82–86·ex023(`surr1/surr2` 이름, `min`·`clamp`). 진단 지표 L163–165·L171과 advantage 정규화 L143은 CleanRL `ppo.py`의 해당 줄과 **수식 형태가 같다**(`((ratio-1)-logratio).mean()`, `((ratio-1).abs()>clip).float().mean()`, `1-var(y-ŷ)/var(y)`, `(A-mean)/(std+1e-8)`) | advantage 정규화를 **배치 전체에서 한 번**(CleanRL·SB3는 minibatch마다). 분리 actor/critic. 마스크 엔트로피 | 한 줄 관용구라 복사로 보지 않았다. 다만 발표에서 출처를 물으면 "표준 식(Schulman의 k3 KL 근사 등), CleanRL에도 같은 형태"라고 답할 것. `PPOConfig` 기본값(2048, ε 0.2, c1 0.5, c2 0.01, λ 0.95, grad 0.5, lr 3e-4)은 PPO 논문·SB3 기본값과 같다(코드가 아니라 하이퍼파라미터) |
| `aecrl/algos/linucb_lints/linbandit.py` `LinBandit` (L26–111) | LinUCB / LinTS | 표준 공식 | 강의 ex014/ex015(UCB, TS). Li et al. 2010 Alg.1, Agrawal & Goyal 2013 | Sherman–Morrison 갱신 + 주기적 재역행렬, TS는 스칼라 점수만 표집(L51–56) | — |
| `aecrl/algos/X6_offline/x6lib.py` `q_loss`, `bc_loss`, `fqe`, `ope` (L162–250) | 오프라인 RL·OPE | 표준 공식 | 강의 11(BC)·12(CQL) 식. Kumar et al. 2020(CQL(H)), Jiang & Li 2016(DR) | 마스크 logsumexp, ε-혼합 행동정책으로 로그 생성(L69–99) | DR 식(L241)을 Jiang & Li 식과 대조해 설명 |
| `aecrl/rl/dp_plugin.py` `FQIModel` (L61–131) | DP plug-in 기준선 | 외부 패키지 사용(scikit-learn) + 프로젝트 고유 로직 | Ernst et al. 2005(FQI) 개념 | 실행 부분집합 S별 회귀기, OOF bootstrap 타깃 | — |
| `aecrl/rl/baselines.py` (전체) | 비RL 기준선 | 외부 패키지 사용(scikit-learn) + 프로젝트 고유 로직 | — | 특권 기준선에 `privileged=True` | `PrestopE15.act`(L178), `PlugInTrackA.act`(L206)가 `info["row"]`로 `feat.X`를 인덱싱한다. 값은 `obs[:dx]`와 같지만 clip 정체를 인덱스로 쓴다. 비특권으로 분류한 근거를 설명 |

### 1.3 평가·통계

| 파일·함수 | 역할 | 분류 | 대조한 출처 | 프로젝트에서 바꾼/고유한 동작 | 남은 확인 사항 |
|---|---|---|---|---|---|
| `aecrl/rl/evaluate.py` `evaluate` (L31–72) | 정책 평가 | 프로젝트 고유 로직 | — | 각 clip 1회, 고정 순서. J_μ = J − 100·μ·평균 비용(L65) | — |
| `evaluate.py` `build_fold`, `evaluate_split`, `evaluate_oof` (L75–153) | nested 5-fold OOF, test 봉인 | 프로젝트 고유 로직 | — | FREEZE.json 없으면 test 거부(L85–89) | — |
| `aecrl/rl/stats.py` `paired_bootstrap` (L7–22) | 층화 paired bootstrap | 표준 공식 | 강의 10 p.29 | 층별 재표집 합 / N | `p_two`(L22)는 bootstrap 분포의 부호 비율로 만든 근사 p값이다. 정확 검정이 아님을 설명 |
| `stats.py` `seed_t_ci`, `holm` (L25–38) | t-CI, Holm 보정 | 표준 공식 | scipy `t.ppf` 사용 | — | — |
| `aecrl/rl/cpu_guard.py` | CPU 강제 | 프로젝트 고유 로직(운영용) | — | `/proc/self/fd` 검사는 Linux 전용 | — |

### 1.4 Phase 2·3 (가벼운 점검)

| 파일·함수 | 역할 | 분류 | 대조한 출처 | 프로젝트에서 바꾼/고유한 동작 | 남은 확인 사항 |
|---|---|---|---|---|---|
| `phase3/active/scripts/env_core.py` (전체) | 통제 오디오 편집 환경 핵심 | 프로젝트 고유 로직 | 주석이 챌린지 코드 `ps.py:444-512`(CLAP detect)·E14 rerank 규칙을 **같은 규칙으로 재구현**했다고 적음. 챌린지 코드는 저장소에 없음 | 반칸 레벨 마스크, 20 ms ramp, 품질 dB, 반칸별 합으로 빠른 품질 계산 | `detect_from_rel`(L75–96)이 챌린지 `ps.py`와 줄 단위로 얼마나 같은지는 이번에 대조하지 않았다(서버 `~/aec-work` 코드). 챌린지 코드 라이선스·공개 여부 미확인 |
| `phase3/active/scripts/active_env.py` `Env` (L52–141), `oracle_dp` (L153–182) | 실행 환경·신탁 DP | 프로젝트 고유 로직 | — | Read/편집/UNDO/STOP 38행동, 비용 λ·c | — |
| `phase3/active/scripts/rl_train.py` (L63–137) | DQN/DDQN/REINFORCE/PPO 재구현(압축판) | 표준 공식 + 일반 PyTorch API 사용 | `aecrl` 판과 같은 식 | γ=1. 종료 행 next-mask를 STOP one-hot으로 채움(L75) | `--lam`은 **비용 가중치**이고 GAE λ는 0.95로 고정(L119)이다. PPO clip 0.2(L131), value 계수 0.5도 하드코딩. REINFORCE는 정책·가치를 한 optimizer로 같이 갱신(L125) |
| `phase3/active/scripts/il_offline.py` | BC, DAgger, BC→PPO, offline DQN/CQL | 표준 공식 | 강의 11·12 | 마스크 cross-entropy, CQL(H)(L150–151) | — |
| `phase3/active/scripts/tabular.py`, `policies.py` | 표 Q-learning 검증, 비RL 기준선 | 표준 공식 / 프로젝트 고유 로직 | 강의 ex009 | — | — |
| `phase2/seqenv/seqenv.py` `SeqEditEnv` (L82–145) | 실제 순차 편집 환경(캐시) | 프로젝트 고유 로직 | — | 실행된 전이만 사용, 없으면 KeyError | 온라인 모드는 `NotImplementedError`(L127–128). 실제 실행은 챌린지 라우터(`route_worker.py`, 저장소 밖 코드 import) |
| `phase2/seqenv/analysis/rl_tree.py` `CachedTreeEnv` (L85–146), `train_one` (L166–237) | 트리 캐시 환경에서 REINFORCE/PPO | 프로젝트 고유 로직(알고리즘은 `aecrl` 모듈 재사용) | — | 보상 /10 스케일(L146) | — |
| `phase2/reward/run_lag.py` `LagReinforce` | CMDP 라그랑지안 | 표준 공식 | Altman 1999, Tessler et al. 2019 | dual 갱신 `max(0, l + lr·violation)` | — |

---

## 2. 학생이 직접 설명·검증할 핵심 코드 위치와 확인 방법

아래 확인은 학생이 직접 해야 한다. 이 문서는 확인을 대신하지 않는다.

**실행 준비(공통)**
- 테스트는 파생 표 `data/table.npz`를 읽는다. 이 표는 저장소에 들어 있다(2026-12-07 공개).
- `aecrl` 폴더를 `AECRL_ROOT`로 지정하고 `aecrl/`에서 실행한다. 예: `cd aecrl && AECRL_ROOT=$(pwd) CUDA_VISIBLE_DEVICES="" python -W ignore -m tests.test_env`
- Windows Git Bash에서는 한글 경로를 환경 변수로 넘기면 Python이 값을 받지 못한 일이 있었다. 이때는 Python 안에서 `os.environ["AECRL_ROOT"]`를 설정한 뒤 `runpy`로 실행한다. torch가 `pwd` 모듈 오류를 내면 `TORCHINDUCTOR_CACHE_DIR`를 지정한다.
- 참고: 문서 작성 중 로컬(Windows, torch 2.11 CPU)에서 실행한 결과는 다음과 같다.
  - `tests.test_env`: 마지막 Linux 전용 검사(`cpu_guard`, `/proc/self/fd`) 직전까지 모두 PASS.
  - `algos/ddqn/test_ddqn.py`: 5개 PASS(학습 검사 gap-closed 99.1%).

| # | 위치 | 확인할 내용 | 확인 방법 |
|---|---|---|---|
| 1 | `aecrl/rl/env.py` L51–75 | 마스크 규칙 3개, CALL 보상 −μc, SUBMIT 보상 R_ij, 에피소드 길이 ≤ B+1 | `tests.test_env` §2–§4 PASS 확인. 손으로 B=0일 때 CALL이 막히는지 한 에피소드 따라가기 |
| 2 | `aecrl/rl/data.py` L58–73 | 학습부 평균 R == w·macroIF + (1−w)·macroCR + β·EMR | `tests.test_env` §1(9개 arm × 6조합 assert) |
| 3 | `aecrl/rl/featurize.py` L31–53 | TF-IDF·SVD·표준화가 fold 학습부에서만 적합되는지 | `tests.test_env` "featurizer: standardised on train rows only" |
| 4 | `aecrl/algos/ddqn/ddqn.py` L60–72 | 주망 argmax(마스크 안) → 타깃망 평가, 종료 행 y=r | `python algos/ddqn/test_ddqn.py`(검사 1–3). ex016 L120–121과 나란히 놓고 차이(마스크) 설명 |
| 5 | `aecrl/rl/buffers.py` L56–68 | GAE 재귀, (1−d) 위치, `ret = adv + v` | `tests.test_env` §6(λ=1, λ=0 항등식) |
| 6 | `aecrl/algos/reinforce/reinforce.py` L120–141 | baseline 3종, RLOO 식 `R_g − mean_{−g}R`, 손실 부호·정규화 | 손 계산: M=4, 리턴 [1,2,3,4] → advantage [−2, −0.667, 0.667, 2]. L130–132 식을 그대로 Python에서 계산해 비교 |
| 7 | `aecrl/algos/ppo/ppo.py` L141–157 | ratio, clip, `−min(surr1,surr2)`, value·entropy 부호 | 손 계산: ε=0.2에서 (ratio 1.5, A=+1) → 항 1.2를 써서 손실 −1.2, (ratio 0.5, A=−1) → 손실 +0.8. `torch.min(r*A, r.clamp(0.8,1.2)*A)`로 확인 |
| 8 | `ppo.py` L114, L149 | old log-prob을 수집 때 고정하고, 갱신 때 **같은 저장 마스크**로 새 log-prob 계산 | 코드 읽기. 마스크를 바꾸면 ratio가 달라지는 이유 설명 |
| 9 | `aecrl/rl/evaluate.py` L31–72, L85–89 | greedy 평가, J_μ 식, test 봉인 | `tests.test_env` "E15 return == official J", "split='test' refused" |
| 10 | `aecrl/rl/stats.py` L7–22 | 층화 bootstrap, p값의 의미(근사) | 같은 배열 a=b를 넣으면 mean 0, CI가 0을 포함하는지 실행 |
| 11 | `phase3/active/scripts/rl_train.py` L114–133 | γ=1 GAE(λ 0.95 고정), `--lam`의 의미 | 코드 읽기. `phase3/active/scripts/validate_env.py` 결과(`results/validate_env.json`) 확인 |

---

## 3. 외부 코드·패키지·데이터·모델 목록

### 3.1 저장소에 포함한 외부 코드

- 없음. 외부 소스 파일을 복사해 넣은 폴더나 LICENSE 파일이 없다.
- 강의 예제 코드(`01_code/`)도 저장소에 넣지 않았다. 구조와 식만 참고했다(덱 60장 A18).

### 3.2 import만 하는 외부 패키지 (저장소에 미포함)

라이선스는 일반적으로 알려진 값이다. 제출 전 설치 버전의 LICENSE로 확인할 것.

| 패키지 | 사용 위치 | 알려진 라이선스 |
|---|---|---|
| PyTorch | 모든 RL 코드 | BSD-3-Clause |
| NumPy, SciPy, pandas | 전반, `stats.py` | BSD-3-Clause |
| scikit-learn | `featurize.py`, `baselines.py`, `dp_plugin.py` | BSD-3-Clause |
| matplotlib | 그림 스크립트 | Matplotlib License(PSF 계열) |
| LightGBM | `phase2/sequential/nonseq.py` | MIT |
| transformers, sentence-transformers | `phase2/state/extract_*.py`, `phase2/seqenv/analysis/*` | Apache-2.0 |
| librosa, soundfile | 오디오 특징 추출 | ISC, BSD-3-Clause |
| demucs | `phase2/toolrl/scripts/toolrl_lib.py` | MIT |
| `dbs`(DBS-TIGER) | `toolrl_lib.py` L40–41 | **미확인** |
| pptxgenjs (npm) | `presentation/scripts/*.js` | MIT |
| 챌린지 코드 `router`, `tools`, `perception_server` | `phase2/seqenv/route_worker.py`, `phase3/active/scripts/build_env.py`가 서버 경로 `~/aec-work/newarch/src`에서 import | **미확인(비공개 챌린지 코드)**. 저장소에 없음 |

### 3.3 데이터

| 데이터 | 출처 | 저장소에 있는 것 | 저장소에 없는 것 | 남은 확인 사항 |
|---|---|---|---|---|
| MMAE eval1686 (GC-4 Track 2) | Ma et al. 2026, arXiv:2606.07229. 챌린지 참가로 받음 | clip ID(`aecrl/data/splits.json`, `phase2/seqenv/pilot/*.json`, `phase3/active/data/instances.jsonl`), 집계 지표·보고서, clip별 J 기여값(`phase2/sequential/results/c1_*_clip.npz`, RL-dev 1,347개), 발표용 지시문 예시 몇 개(`presentation/figure_data/prestop_example.json`, `fig16_tree.json`, `instances.jsonl`의 지시문) | 오디오(WAV), 원본 지시문 전체(`MMAE-meta-eval1686.json`), 편집 trace, judge 원점수(`per_sample.json`). 파생 표 `table.npz`·`cost_*.npy`·`transitions_K3.npz`는 2026-12-07 공개(사용자 결정) | 데이터 라이선스·재배포 조건 미확인. clip별 J 기여값과 지시문 예시를 공개해도 되는지 챌린지 규정 확인 |
| Phase 3 통제 환경 음원 | MMAE 배경 오디오 + 챌린지 파이프라인의 TTA 생성음에서 추출(`extract_sources.py`) | 레시피·프롬프트·서버 경로(`phase3/active/sources/sources.jsonl`, `data/instances.jsonl`), 오프라인 데이터 요약(`data/offline/*.json`) | 음원 `.flac`, 인스턴스 `.npz` | 생성음을 만든 TTA 모델의 출력 이용 조건 미확인 |

### 3.4 모델

| 모델 | 용도 | 저장소에 있는 것 | 알려진 라이선스(미확인) |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct (bf16, vLLM) | 공식 judge(보상 원천) | 실행 스크립트 `phase2/seqenv/launch_judge.sh`(서버 경로가 들어 있어 저장소 비공개), 설정 기록 | Apache-2.0로 알려짐. 가중치 없음 |
| Qwen3-Omni AWQ8 양자화본 | 편집 에이전트의 청취기 | 설정 기록만 | 양자화 배포자 조건 **미확인** |
| laion/clap-htsat-unfused | 상태 특징, Phase 3 Read 관측 | 모델 ID·revision만 | Apache-2.0로 알려짐 |
| openai/whisper-large-v3-turbo | ASR 특징(`asr_feats.py`) | 모델 ID만 | MIT로 알려짐 |
| BAAI/bge-small-en-v1.5, intfloat/e5-small-v2 | 텍스트 임베딩(상태 실험) | 모델 ID만 | MIT로 알려짐 |
| htdemucs (Demucs) | 도구 수준 파일럿 | 서버 경로만 | MIT로 알려짐 |
| JusperLee/DBS-TIGER-DnR | 도구 수준 파일럿 | 모델 ID·revision만 | **미확인** |
| facebook/sam-audio-large | 챌린지 편집 도구(분리) | 버전 기록만(`phase2/seqenv/tree.py`) | **미확인** |
| 학습된 RL checkpoint (285개) | 결과 재현 | 없음(.gitignore, README §9 별도 배포) | 학생 본인 산출물 |
