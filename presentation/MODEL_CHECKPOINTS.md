# MODEL_CHECKPOINTS — 최종 선택 checkpoint와 로드 검증

작성 2026-11-30. 묶음과 재평가는 2026-11-28 16:47–16:51에 서버에서 만들고 돌렸다. 같은 묶음을 로컬에서 한 번 더 재평가했다.

- 서버 작업 폴더는 `~/aecrl/release_check/` 하나다. 그 밖의 서버 파일은 읽기만 했다. GPU는 쓰지 않았다(CPU, `CUDA_VISIBLE_DEVICES=""`, `nice -n 19`).
- RL-test 300은 건드리지 않았다. 재평가 대상은 RL-dev outer_test 5 fold뿐이다.
- 다운로드: [GitHub Release v1.0 `model_bundle.tar.gz`](https://github.com/plantsyoon/rl-audio-editing/releases/tag/v1.0) (55,949,870 B, sha256 `8aee3a39…f324f1fc`).
- RL-test 300 최종 모델: 같은 Release의 `final_test_models.tar.gz` (1,752,491 B, sha256 `db910dbb…5e023c69`). `aecrl/runs/final/selection.json`의 설정 × seed 0–4 = 20개 `best.pt`와 `result.json`, `SHA256SUMS`. 2026-12-08 추가(test 평가 뒤, 파일은 학습 산출물 그대로).

## 1. 선택 checkpoint 표

공통 사항:
- 분할: fold k 모델은 outer_train(k)의 inner_train으로 학습했다. 조기 종료(best checkpoint)와 HP 선택은 inner_val(k)에서 했다. featurizer와 보상 상수는 outer_train(k)에서 적합했다. 평가는 outer_test(k)이고, 5 fold를 이어 붙이면 OOF n = 1,347이다.
- 환경: CascadeEnv, B = 3, arm E15/E12/E13. 행동 7개 = CALL×3, SUBMIT_identity, SUBMIT×3.
- 망: `rl/nets.py`의 MLP(은닉 64-64, ReLU).
- 크기는 묶음 안의 checkpoint 합계다. 파일별 sha256은 묶음의 `MANIFEST.json`에 있다.

| 알고리즘 | 설정 (μ) | 선택 파일 | fold 0–4 선택 설정 | seed | 상태 / 행동 차원 | 망·형식 | 개수 | 크기 |
|---|---|---|---|---|---|---|---:|---:|
| REINFORCE (M=1: V 기준선, M>1: RLOO) | **mu0.50 (0.5μ\*, 주)** | `reinforce/sel.json` | lr 1e-3, M = 1 / 8 / 4 / 4 / 4 | 0–4 | 149 / 7 | PolicyNet MLP 149-64-64-7. `{pi, step, score}` | 25 | 1,485,000 B |
| REINFORCE | mu0.00 (μ = 0) | 같음 | lr 1e-3, M = 8 / 8 / 1 / 4 / 4 | 0–4 | 149 / 7 | 같음 | 25 | 1,485,000 B |
| PPO-clip (GAE λ 0.95, lr 3e-4) | **P1 (0.5μ\*, 주)** | `PPO…/runs/selection.json` | (ε, c2) = (0.3, 0.05) / (0.3, 0.01) / (0.1, 0.05) / (0.2, 0.05) / (0.2, 0.05) | 0–4 | 149 / 7 | ActorCritic: actor 149-64-64-7, critic 149-64-64-1. `{model, cfg, sha, val_J_mu}` | 25 | 2,916,450 B |
| PPO-clip | P2 (μ = 0) | 같음 | (0.3, 0.05) / (0.2, 0) / (0.2, 0) / (0.3, 0) / (0.3, 0.05) | 0–4 | 149 / 7 | 같음 | 25 | 2,916,450 B |
| Double DQN (Huber) | **main_B3_mu0.50** | `Double DQN…/runs/main_B3_mu0.50/selection.json` | (lr, sync) = (1e-3, 500) / (1e-3, 250) / (1e-3, 500) / (1e-3, 250) / (1e-3, 250) | 0–4 | 149 / 7 | Q MLP 149-64-64-7 + 타깃망 + optimizer | 25 | 5,913,500 B |
| Double DQN | main_B3_mu0.00 | 같은 위치 | (1e-4, 500) / (5e-4, 500) / (1e-3, 500) / (5e-4, 500) / (1e-3, 500) | 0–4 | 149 / 7 | 같음 | 25 | 5,913,500 B |
| Double DQN | main_B3_mu1.00 | 같은 위치 | (1e-3, 250) / (1e-3, 250) / (5e-4, 250) / (1e-3, 250) / (5e-4, 500) | 0–4 | 149 / 7 | 같음 | 25 | 5,913,500 B |
| CQL α = 0.1 (오프라인 RL, wide 로그) | 0.5μ\* | 선택 파일 없음. X6 RESULT.md §3: α = 0.1이 inner_val로 5/5 fold 선택 | 전 fold α = 0.1 | 0–4 | 149 / 7 | MLP 149-64-64-7 state_dict | 25 | 1,478,600 B |
| BC (비RL, 모방) | 0.5μ\* | HP 격자 없음 | — | 0–4 | 149 / 7 | 같음 | 25 | 1,478,600 B |
| LinUCB-bandit (Track A) | μ = 0 | 묶음 `selection/linucb_selected.json`(서버 `linucb_lints/cache/selected.json` 사본), `summary.json` fam | (α, λ) = (2, 10) / (1, 0.1) / (0.5, 1) / (1, 1) / (0.5, 10) | **0–2** | 문맥 145 / arm 4 | 선형. `{state: A, b, θ, …}`, A⁻¹은 로드 때 다시 계산 | 15 | 10,350,921 B |
| LinTS-bandit | μ = 0 | 같음 | (v, λ) = (1, 0.1) / (1, 0.1) / (0.5, 1) / (1, 10) / (0.1, 10) | 0–2 | 145 / 4 | 같음 | 15 | 10,350,840 B |
| LinUCB-full | μ = 0 | 같음 | (1, 10) × 4, fold 4 = (1, 1) | 0–2 | 145 / 4 | 같음 | 15 | 10,350,543 B |
| LinTS-full | μ = 0 | 같음 | (0.5, 10) × 4, fold 4 = (0.5, 1) | 0–2 | 145 / 4 | 같음 | 15 | 10,350,678 B |
| **합계** | | | | | | | **285** | **70,903,582 B** |

서버 원위치는 다음과 같다.
- REINFORCE: `~/aecrl/algos/reinforce/runs/sel/<cfg>/f<k>_s<s>/best.pt`
- PPO: `algos/PPO-clip (masked, GAE) — Track B 주 알고리즘/runs/grid/<P1|P2>/f<k>/e<ε>_c<c2>/s<s>/best.pt`
- Double DQN: `algos/Double DQN (masked)/runs/<tag>/lr<lr>_sync<n>/f<k>_s<s>/best.pt`
- CQL/BC: `algos/X6/runs/wide/<cql_a0.1|bc>/f<k>_s<s>/ckpt_best.pt`
- LinUCB/LinTS: `algos/linucb_lints/ckpt/ck_DEP_<mode>_<feedback>_<hp>_l<λ>_f<k>_s<s>_best.pt`

LinUCB/LinTS 주의: checkpoint 저장 재실행(`ck_` run)은 seed 0–2뿐이다. 보고 수치(덱·README, seed 0–4)와 seed 수가 다르다. 원래 run과 선택이 같다는 기록은 `summary.json ckpt.identical_to_grid = true`다.

## 2. 실제로 실행한 명령

모두 성공했다(exit 0).

```bash
# (서버) 묶음 만들기: 선택 파일을 따라 checkpoint, 선택 JSON, 학습 job 기록(expected.json)을 복사
cd ~/aecrl/release_check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 nice -n 19 ~/aecrl/.venv/bin/python -I build_bundle.py --out ~/aecrl/release_check/model_bundle

# (서버) fold 0 빠른 확인 → 285개 전체 재평가
cd ~/aecrl/release_check/model_bundle
CUDA_VISIBLE_DEVICES="" nice -n 19 ~/aecrl/.venv/bin/python -I load_and_eval.py --bundle . --code ~/aecrl --folds 0 --seeds 0
CUDA_VISIBLE_DEVICES="" nice -n 19 ~/aecrl/.venv/bin/python -I load_and_eval.py --bundle . --code ~/aecrl --report ../verify_full.json

# (서버) manifest, 체크섬, 압축
~/aecrl/.venv/bin/python -I make_manifest.py ~/aecrl/release_check/model_bundle verify_full.json
(cd model_bundle && sha256sum -c SHA256SUMS --quiet)        # SUMS_OK
tar -czf model_bundle.tar.gz model_bundle                   # gzip -t OK, 풀어서 diff -rq 결과 원본 폴더와 동일

# (서버) 압축을 새 폴더에 풀어 REINFORCE·PPO 주 설정 fold 0 재확인 (10/10 일치)
python -I load_and_eval.py --bundle . --code ~/aecrl --algo reinforce ppo --setting mu0.50 P1 --folds 0

# (로컬, Windows conda ai_env, torch 2.11 CPU, 저장소 폴더 구조) 압축 사본을 스크래치에 풀어 전체 재평가
export CUDA_VISIBLE_DEVICES=""
python -I load_and_eval.py --bundle . --code "<audio_rl>/aecrl" --report ../local_verify.json
```

- 로컬 구조에서는 PPO가 `algos/ppo`, X6가 `algos/X6_offline`에 있다. DDQN 코드는 최상위 `algos/ddqn`에 있다.
- `load_and_eval.py`는 이 위치들과 서버 원래 폴더명을 모두 찾는다. 모듈 파일이 있는 폴더를 고른다.
- 처음 로컬에서 돌렸을 때는 결과 파일만 있는 `aecrl/algos/ddqn/`을 먼저 골라서 `ModuleNotFoundError`가 났다. 모듈 파일이 있는지 확인하게 고친 뒤 다시 돌렸다. 묶음에는 고친 판이 들어 있다.

## 3. 재평가 결과

평가 방법:
- fold마다 `build_fold`(outer_train 적합)를 새로 만든다.
- checkpoint를 새 망에 로드한다. PPO는 저장된 parameter sha도 assert한다.
- greedy 정책으로 `rl.evaluate.evaluate`를 돌린다. CQL/BC는 학습 때와 같은 `x6lib.rollout`을 쓴다. 공유 파이프라인과의 선택 차이도 셌는데 0건이었다.

| 항목 | 서버 (torch 2.5.1+cpu) | 로컬 (torch 2.11 CPU, Windows) |
|---|---|---|
| clip별 선택이 저장값과 같은 run | **285 / 285** | **285 / 285** |
| outer_test J·J_μ 차이 | 모두 0.0 (비트 단위 동일) | 모두 0.0 |
| seed별 OOF J_μ 차이 (57개 묶음) | 최대 0.0 | 최대 0.0 |
| 소요 시간 | 15–16 s | 25 s |

fold 0, seed 0의 예시(서버):

| run | 선택 cfg | n | 재평가 J_μ | 저장 J_μ |
|---|---|---:|---:|---:|
| REINFORCE mu0.50 | lr 1e-3, G 1 | 269 | 63.012729 | 63.012729 |
| PPO P1 | ε 0.3, c2 0.05 | 269 | 63.129513 | 63.129513 |
| DDQN mu0.50 | lr 1e-3, sync 500 | 269 | 60.897259 | 60.897259 |
| CQL α 0.1 | — | 269 | 61.686577 | 61.686577 |
| BC | — | 269 | 61.238995 | 61.238995 |
| LinUCB-bandit (J, μ = 0) | α 2, λ 10 | 269 | 61.352089 | 61.352089 |

재계산한 OOF(n = 1,347) seed 평균이다. 마지막 열은 `VERIFIED_NUMBERS.md`와 대조한 것이다.

| 설정 | seed | J | J_μ | VERIFIED_NUMBERS |
|---|---:|---:|---:|---|
| REINFORCE mu0.50 | 5 | 63.36 | **62.69** | J 63.36, J_μ 62.69 ✓ |
| PPO P1 | 5 | 62.82 | **62.29** | 62.82 / 62.29 ✓ |
| CQL α 0.1 (wide) | 5 | 63.24 | **61.77** | 63.24 / 61.77 ✓ |
| BC (wide) | 5 | 63.04 | **61.72** | 63.04 / 61.72 ✓ |
| Double DQN mu0.50 | 5 | 62.01 | **60.57** | 62.01 / 60.57 ✓ |
| PPO P2 (μ = 0) | 5 | 63.12 | 63.12 | 63.12 ✓ |
| REINFORCE mu0.00 | 5 | 62.86 | 62.86 | 62.86 ✓ |
| Double DQN mu0.00 / mu1.00 | 5 | 62.10 / 62.16 | 62.10 / 60.42 | (덱 주 표에는 없음) |
| LinUCB-bandit / LinTS-bandit / LinUCB-full / LinTS-full | **3** | 62.06 / 62.61 / 62.71 / 62.71 | (μ = 0) | 보고값은 5 seed 기준이다: LinUCB-bandit 62.08, full 62.69. seed 수가 달라 직접 비교하지 않는다 |

## 4. 묶음 (업로드하지 않음)

| 항목 | 값 |
|---|---|
| 서버 | `~/aecrl/release_check/model_bundle.tar.gz` |
| 로컬 사본 | `audio_rl/release/model_bundle.tar.gz` (`.gitignore`의 `release/`, `*.tar.gz`로 제외) |
| 크기 | **55,949,870 B (≈ 56 MB)**. 압축 전 74.65 MB, 297 파일(checkpoint 285개, 70.9 MB) |
| sha256 | `8aee3a392dfda593c61a731704784d7884083444aa1cc195f2a8d389f324f1fc` (서버와 로컬 일치) |
| 내용 | `checkpoints/`, `selection/`(선택 JSON 6개), `expected.json`, `load_and_eval.py`, `MANIFEST.json`, `SHA256SUMS`, `VERIFY_REPORT.json`, `README.md` |
| 민감 정보 검사 | 묶음 전체(바이너리 포함)에서 `/home/`·계정명 0건. 지시문·오디오·judge 점수 없음 |

- `expected.json`에는 clip 행 번호, 선택 arm, clip별 추정 도구 비용이 있다. 원천 데이터는 아니지만 비공개 trace에서 나온 파생값이다(PUBLICATION_SCAN §3 참고).
- 재평가에는 `table.npz`가 필요하다. 표를 공개하지 않으면 묶음만으로는 로드 확인까지만 되고, 점수 재현은 되지 않는다.

서버 `release_check/`의 나머지 파일:
- `build_bundle.py`, `make_manifest.py`
- `verify_full.json`·`.log`
- `test_env.log`(2026-11-30, 31/31 통과)

11/28 네트워크 끊김 뒤에 확인했다. 남은 프로세스는 없었다. 압축 파일도 완전했다(`gzip -t`, 풀어서 비교).
