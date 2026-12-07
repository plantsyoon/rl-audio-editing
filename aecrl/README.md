# aecrl — 비용 인지형 편집 조건 연쇄(cost-aware editing cascade) RL

멀티모달 챌린지 GC-4 Audio Editing Track 2의 **실제 편집 로그와 공식 judge 채점 결과**로 만든 RL 환경과 공용 평가 파이프라인이다.
정식화는 저장소 루트의 `MDP_FORMULATION.md`(v2)를 따른다.

- Gymnasium과 RL 라이브러리는 쓰지 않는다. 환경(`rl/env.py`)과 알고리즘은 numpy/PyTorch로 직접 구현한다.
- 원천 데이터는 읽기만 한다. 오디오는 복사하지 않는다(입력 wav는 분할용 md5 계산에만 읽음). 챌린지 서비스 HTTP 호출은 0건이다.
- CPU 전용이다. 근거는 아래 항목에 있다.
- **반드시 `~/aecrl/.venv/bin/python`(CPU 빌드 torch)을 쓴다.** 서버 NVIDIA 드라이버 잠금이 멈춰 있어서, CUDA 빌드 torch(tabsplit env)는 `CUDA_VISIBLE_DEVICES=""`여도 첫 연산 전후(manual_seed/Adam step 구간)에 `/dev/nvidiactl`을 열고 D state(wchan `os_acquire_rwlock_write`)로 영구 정지한다(11/27 18:36·18:40 실측 2회, kill -9 불가). `torch.cuda.is_available` 등을 패치하는 `rl/cpu_guard.py`만으로는 막지 못했다. CPU 빌드 torch(`.venv`)에서는 같은 probe가 nvidia fd 0개로 끝났다. `cpu_guard`는 2차 방어·검사용으로만 남긴다.

## 1. 빠른 실행

```bash
cd ~/aecrl
P=~/aecrl/.venv/bin/python   # CPU 전용 torch 2.5.1+cpu (+ tabsplit env의 numpy 2.4/sklearn 1.9/scipy)
export CUDA_VISIBLE_DEVICES=""
# (1) 데이터셋 재생성 (분 단위, 이미 data/에 있음)
nice -n 19 $P build/build_table.py              # data/table.npz, build_report.md (공식 macro 재현 assert)
nice -n 19 $P -W ignore build/make_splits.py    # data/splits.json, splits_report.md
nice -n 19 $P build/unit_costs.py               # data/mu_star.json, cost_tool.npy, cost_wall.npy (동결)
nice -n 19 $P build/export_transitions.py       # data/transitions_K3.npz (경험 데이터셋)
# (2) smoke test
nice -n 19 $P -W ignore -m tests.test_env
# (3) 기준선 OOF
nice -n 19 $P -W ignore -m scripts.run_baselines --mu_mult 0 0.5 1.0 --B 3                 # 주 설정 (약 12분, DP plug-in이 대부분)
nice -n 19 $P -W ignore -m scripts.run_baselines --mu_mult 0 0.5 1.0 --B 1 --tag _B1
nice -n 19 $P -W ignore -m scripts.run_baselines --mu_mult 0 0.5 --B 2 --arms DEP2 --tag _K2   # E13 제외 강건성
```

## 2. 디렉터리

| 경로 | 내용 |
|---|---|
| `build/build_table.py` | 9 arm(identity, E15, E12, E13 + 확장 E10, E10b, E5b, E5bR, E5bR2) × 1,686 clip 표. IF/CR(NaN 보존), soft(3표 평균), 표1/표2·3, EM, has_pred, φ(30차원), 도구 횟수, wall, trace 서명, 지시문 텍스트, E15 분류기 특징. 공식 macro 재현과 분해 보상을 assert |
| `build/make_splits.py` | seed 20261127. test500 겹침 39개 제외(eval1686 안에 있는 것은 53개 중 39개) → pool 1,647. 입력 wav md5 공유 그룹을 한 분할에 묶음. RL-test 300 봉인, RL-dev 1,347 = 바깥 5-fold + fold별 inner 80/20 |
| `build/unit_costs.py` | 도구 단가 NNLS(캐시 미적중 RL-dev trace) → 비용 c_ik(분), μ* 동결 |
| `build/export_transitions.py` | K=3 연쇄의 도달 가능한 모든 (clip, 실행 집합 S, 행동) 전이 52,704개 + 원 로그 행동 표시 |
| `data/` | 위 산출물(약 3MB). `table.npz`가 시뮬레이터다 |
| `rl/data.py` | `Table`, `reward_matrix`(분해 보상), `macro_metrics`(공식 macro), `per_clip_J` |
| `rl/featurize.py` | `Featurizer`: TF-IDF(1–2gram)→SVD 32 + 구조 3 + 분류기 19 = x 54차원, φ 표준화. fold 학습부에만 fit, 화이트리스트 assert |
| `rl/env.py` | `CascadeEnv`(Track B), `BanditEnv`(Track A) |
| `rl/buffers.py` | `ReplayBuffer`(마스크 포함), `RolloutBuffer`(GAE, reward-to-go) |
| `rl/nets.py` | `MLP`, `ActorCritic`, `masked_dist`, `normalized_entropy`, `masked_max`, `masked_logsumexp` |
| `rl/baselines.py` | random, identity, AlwaysArm(E15=기존 LLM agent), BestSingle, RuleCascade, PrestopE15, PlugInTrackA, OracleOne*, OracleAll* |
| `rl/dp_plugin.py` | `DPPlugIn`(Track B, P1 비교 대상): 실행 부분집합 S 위 역방향 귀납(FQI). 부트스트랩 타깃은 학습부 안 5-fold OOF, 모형(ridge α{1,10,100,1000}/GBM)은 inner_val J_μ로 선택. `specs=("lookup",)`은 참 보상을 쓰는 단위검증용 오라클 |
| `rl/evaluate.py` | `evaluate`, `evaluate_split`, `evaluate_oof`, test 잠금 |
| `rl/stats.py` | 층화 paired bootstrap, seed t-CI, Holm |
| `tests/test_env.py` | smoke/단위 테스트 |
| `scripts/run_baselines.py` | X1 기준선 OOF 표 → `checkpoints/BASELINES_VAL{,_B1,_K2}.md`. 옵션 `--B`, `--mu_mult`, `--arms DEP|DEP2`(K=2 강건성), `--tag` |

## 3. 환경 API (`rl/env.py`)

```python
from rl.data import Table, reward_matrix, DEP          # DEP = ("E15", "E12", "E13")
from rl.evaluate import build_fold
from rl.env import CascadeEnv

tab = Table()                                            # data/ 전체 로드
feat, R, r_max = build_fold(tab, fold=0, arms=DEP)       # outer_train(0)에만 fit한 featurizer + soft 분해 보상
env = CascadeEnv(tab, feat, tab.split_ids("inner_train", 0), DEP, B=3, mu=0.5 * tab.mu_star, R=R,
                 cost="tool", seed=0)
obs, info = env.reset()                                  # obs: float32[feat.obs_dim] (=149)
mask = env.action_mask()                                 # bool[2K+1]
obs, r, terminated, info = env.step(a)                   # 4-tuple, truncated은 항상 False(info에 기록)
```

- 행동 번호(K=3, |A|=7): `0..K-1` = CALL_k(E15, E12, E13 순), `K` = SUBMIT_identity, `K+1..2K` = SUBMIT_k.
- 마스크: CALL_k는 m_k=0이고 b>0일 때, SUBMIT_identity는 항상, SUBMIT_k는 m_k=1일 때만.
- 보상: CALL_k → −μ·c_ik(분), SUBMIT_j → R_ij. γ=1. SUBMIT이면 terminated=True.
- obs = [x_i(54), m(K), Φ=[m_k φ_ik](K·30), C_t(분), b_t/B].
- `info`: `row`(clip 행 번호, **oracle 전용**), `clip`, `mask`, `cost`(이번 step 비용), `cum_cost`, `n_tool_calls`, `executed`, `b`, `t`, `action`, `submitted`(제출한 표 열), `truncated`, `phi_raw`(실행한 arm의 원 φ).
- `reset(clip=...)`로 특정 clip을 고정할 수 있다. `order="sequential"`이면 분할을 순서대로 돈다.
- `BanditEnv(tab, feat, ids, arms, R, feedback="bandit"|"full")`: 문맥 [x, φ_1..φ_K], 팔 0 = identity. `step(a)` → `(None, r, True, info)`, full이면 `info["all_rewards"]`.

보상 행렬 `reward_matrix(tab, fit_idx, kind, w=0.5, beta=0.0)`:
R_ij = w·(N/N_IF)·1[IF≠NaN]·IF_ij + (1−w)·(N/N_CR)·1[CR≠NaN]·CR_ij + β·EM_ij. 상수는 `fit_idx`에서 계산하므로 fit 행에서 (1/N)Σ_i R_ij = J_j가 정확히 성립한다. `kind`: `soft`(학습), `maj`(공식 평가), `v1`, `v23`(crossfit). 반환값 `r_max`는 DDQN 과대추정 진단용 상한이다.

## 4. 정책 인터페이스와 평가 (`rl/evaluate.py`)

정책은 `act(obs, mask, info) -> int` 하나만 있으면 된다. `probs(obs, mask, info)`가 있으면 정규화 엔트로피를 기록한다.

```python
from rl.evaluate import evaluate, evaluate_split, evaluate_oof
res, rec = evaluate(policy, env)                         # env 분할의 clip을 한 번씩 순서대로
res, rec = evaluate_split(make_policy, tab, "outer_test", fold=0, arms=DEP, B=3, mu=0.0)
res, rec = evaluate_oof(make_policy, tab, arms=DEP, B=3, mu=0.0)   # 주 비교: RL-dev 5-fold OOF
```

`make_policy(ctx)`가 받는 `ctx`: `tab, feat, R(soft 학습 보상), r_max, fold, arms, cols, K, B, mu, cost, split, fit_idx`(학습 가능 행), `sel_train_idx`/`sel_val_idx`(HP 선택·조기 종료용 inner 분할). RL 에이전트는 `make_policy` 안에서 `fit_idx`의 inner_train으로 학습하고 inner_val로 조기 종료한 뒤 정책을 돌려주면 된다.

`res`의 지표: `IF, CR, EMR, J`(공식 sample macro, 다수결, ×100), `J_mu`(= J − 100·μ·평균 비용), `IF_micro, CR_micro`(보조), `ret`(학습 보상 기준 평균 리턴), `cost_min`(도구 횟수 모형 분/clip), `wall_min`(민감도), `n_arms`, `tool_calls`, `ep_len`, `identity_rate`, `prestop_rate`, `arm_dist`, `norm_entropy`, `eval_sec`. OOF는 `per_fold_J`, `per_clip_J`(평균이 J와 같은 clip별 기여, bootstrap용), `rows`도 준다.

`split="test"`는 `~/aecrl/FREEZE.json`이 없으면 `PermissionError`를 낸다. 실행하면 `test_once.json`에 시각과 FREEZE 해시를 남긴다.

## 5. 데이터셋 (`data/`)

| 파일 | 내용 |
|---|---|
| `table.npz` | [N=1686, A=9] 배열: `IF, CR, EM, IF_soft, CR_soft, IF_v1, CR_v1, IF_v23, CR_v23, EM_v1, EM_v23, IF_pass, CR_pass, has_pred, has_trace, wall, sam_cache_hits, rule_flag, trace_sig`, [N,A,30] `phi`, [N,A,7] `cnt`(read, sam, auk, tta, dsp, other, llm), [N] `n_IF_rub, n_CR_rub, texts`, `x_cls`(19), `x_struct`(3), `meta_*`(층화·결과 분해 전용, 상태 금지) |
| `splits.json` | `rl_test`(300, 봉인), `rl_dev`(1,347), `folds[k]`(outer_train/outer_test/inner_train/inner_val), `dev_inner`, `groups`, 해시 |
| `mu_star.json` | 도구 단가, arm별 평균 비용, μ* |
| `cost_tool.npy`, `cost_wall.npy` | [N, A] 분 단위 비용 |
| `transitions_K3.npz` | 전이 52,704개(1,647 clip × 32). 필드 `row, split(k=fold, −1=test), S, a, S2, done, arm_col, cost_tool, cost_wall, IF, CR, EM, IF_soft, CR_soft, logged` |
| `build_report.md`, `splits_report.md` | 재현·결측·확인 항목 보고 |

## 6. 지켜야 할 규칙

- HP 선택과 조기 종료는 `sel_val_idx`(inner_val)로만 한다. outer_test는 OOF 보고용이고, RL-test는 FREEZE 뒤 1회만 쓴다.
- `meta_*` 열과 trace의 `modality, e10*, instruction_augmented, forced_*`, 점수 열은 상태에 넣지 않는다(`featurize.check_whitelist`).
- 새 transition 수집은 하지 않는다(라우터 :8000 꺼짐, bf16 judge 기동 불가, 출력 오디오 삭제). 시뮬레이터는 로그 실현값 행렬이다.

## 7. 검증 기록 (11/27)

- 공식 macro: `build_table.py` assert와 별도로, 원천 `per_sample.json`만 읽는 독립 스크립트로 다시 계산해 일치를 확인했다. E15 40.56/83.56/EMR 7.24 → J 62.06, E12 36.09/84.29 → 60.19, E13 37.66/82.76 → 60.21, identity 26.09/93.97/3.62 → 60.03. 결측은 IF 1 clip, CR 8 clip(모든 arm 공통).
- 분할: RL-dev 1,347 ∩ RL-test 300 = ∅. 바깥 5-fold의 outer_test 합집합 = RL-dev. 각 fold에서 inner_train ∪ inner_val = outer_train. 입력 wav md5 공유 그룹 137개 중 분할을 가로지르는 그룹 0. newarch test500 겹침 53개 중 eval1686 안에 있는 39개를 모두 뺐다(dev·test 어디에도 없음). 정식화 문서의 "1,633"은 53개 전부가 eval1686 안에 있다고 본 추정이었고, 실제 pool은 1,647이다.
- smoke test 31개 통과(`tests/test_env.py`): 분해 보상 평균=J, 마스크·종료, E15 리턴=공식 J, 무작위 정책 MC 리턴=해석값(4 SE 이내, B=1,2,3), tabular Q-learning=열거 최적(K=2, 50 clip), **DP plug-in(참 보상)=열거 최적(B=1,2,3)**, GAE 항등식, 망 forward/backward/파라미터 갱신, replay 마스크 argmax, test 봉인, 전이 데이터셋 일관성, nvidia fd 0.
- 수정: `PlugInTrackA.act`가 B<K에서 실행하지 않은 arm을 제출하려던 버그를 고쳤다(실행한 arm만 후보).
- 새 transition 수집(서비스 호출)은 하지 않았다. 라우터 :8000이 꺼져 있고, bf16 judge를 띄울 수 없으며(GPU 4장 점유, nvidia-smi D state), 출력 오디오가 지워져 재채점도 할 수 없다. 서비스 HTTP 호출은 0건이다.
