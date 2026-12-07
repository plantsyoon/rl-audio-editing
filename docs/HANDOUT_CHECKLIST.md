# HANDOUT_CHECKLIST — 과제 안내문 대조표

- 대조 기준: `../project_handout.pdf` p.3(팀 구성), p.5(제출 방법), p.6(보고서 내용), p.7(평가 기준), p.8(주의사항).
- 대상 덱: `presentation/Reinforcement_Learning_Project_Final.pptx`(61장) / 같은 내용의 PDF(2026-12-07 슬라이드 29·32·46 수정 후 다시 렌더링).
- 점검일: 2026-12-07. 슬라이드 번호 = Final 덱 번호. 경로 = 저장소 루트 기준.
- 상태: 완료 / 부분 / 미완료.

## 1. 보고서 내용 (안내문 p.6)

| 요구 항목 | 상태 | 슬라이드 | 근거 (코드 · 결과 파일) |
|---|---|---|---|
| 프로젝트 주제·목표 | 완료 | 1, 2, 3 (RQ1–4 → 슬라이드 대응), 32 | `README.md` 첫 문단, `docs/REPRODUCTION.md` §1 |
| 환경·데이터셋 설명 | 완료 | 4, 6, 7, 8, 26, 27, 29, 35(A1), 53(A15) | `aecrl/rl/env.py`, `aecrl/build/build_table.py`, `phase2/seqenv/seqenv.py`, `phase3/active/scripts/active_env.py` · `aecrl/data/build_report.md` |
| 데이터 전처리 | 완료 | 5 (분할·그룹·fold별 적합, nested CV 아님 명시), 10, 36(A2), 52(A14 비용 모형) | `aecrl/build/make_splits.py`, `aecrl/rl/featurize.py`, `aecrl/build/unit_costs.py` · `aecrl/data/splits.json`, `splits_report.md`, `mu_star.json` |
| State·Action·Reward 설계 | 완료 | 9, 10, 11, 12, 36(A2); SeqEditEnv 26; Active Editing 29 | `aecrl/rl/env.py`(관측·마스크·보상), `MDP_FORMULATION.md` |
| 알고리즘·하이퍼파라미터 | 완료 | 13, 14, 15, 16, 17, 37–43(A3–A9), 59(A18 강의 예제 대응) | `aecrl/algos/ddqn/ddqn.py`, `aecrl/algos/reinforce/reinforce.py`, `aecrl/algos/ppo/ppo.py`, `aecrl/algos/linucb_lints/linbandit.py`, `aecrl/algos/X6_offline/x6lib.py`, `aecrl/rl/dp_plugin.py` · `presentation/HYPERPARAMS.md`, `aecrl/algos/reinforce/sel.json` |
| 실험 셋업 (실험 환경) | 완료 | 5, 8, 17, 60(A18: CPU·버전·seed 규칙) | `aecrl/rl/evaluate.py`, `README.md` §1, `docs/REPRODUCTION.md` §5, §7.1 |
| 평가 지표 | 완료 | 2, 12 (IF·CR·EM, J, Jμ, μ*), 56(A16 통계 방법) | `aecrl/rl/evaluate.py`, `aecrl/rl/stats.py` |
| 결과 시각화 (그래프·테이블) | 완료 | 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 44–51, 54, 55 | `presentation/figures/`, `presentation/figure_data/*.json`, `presentation/scripts/generate_figures.py` |
| 여러 알고리즘 비교 | 완료 | 20, 21, 41(A7), 42(A8), 45(A10 전체 표) | `aecrl/algos/*/results*.json`, `summary.json`, `aecrl/runs/baselines/oof_baselines.json` |
| hyperparameter별 결과 비교 | 완료 | 17, 44(A9 전체 격자), 46–47(보상 변형), 48–49(상태 Ablation), 50(용량·데이터 크기) | `presentation/figure_data/hp_grid.json`, `aecrl/algos/reinforce/RESULT_TABLES.md`, `aecrl/algos/ddqn/tables.md`, `phase2/reward/results/A1_own.json`, `phase2/state/results/state_summary.json` |
| seed 변경 실험·신뢰구간 | 완료 | 17(5 seeds), 18(±1 sd, 25 run), 19, 20, 24, 45(seed t-CI + paired bootstrap 95%), 51(학습 난수 sd), 29(RL 5 seeds) | `aecrl/rl/stats.py` · `presentation/figure_data/server_copies/reinforce_results/main.json`, `aecrl/algos/ppo/results_summary.json`, `phase2/generalization/results/noise.json` |
| 토의: 결과에 대한 생각 | 완료 | 31 (근거 있는 해석 / 미검증 가설 구분), 25, 28 | `COURSE_PROJECT_FINAL_RESULTS.md` §4.2 |
| 토의: 보완·개선 사항 | 완료 | 31 (적용 범위·한계), 32 (향후 연구), 56(A16 한계) | `README.md` 첫 문단, `docs/REPRODUCTION.md` §11 |

## 2. 제출 방법 (안내문 p.5, p.3)

| 요구 항목 | 상태 | 근거 / 남은 일 |
|---|---|---|
| 팀원 1명의 GitHub에 코드 게시 | **미완료** | 로컬 git은 staging만 되어 있고 커밋·remote가 없다(사용자 승인 후 진행). 저장소 `https://github.com/plantsyoon/rl-audio-editing`을 **private**으로 만들면 교수님과 AI 평가자(안내문 p.7)가 코드를 열 수 없다. 공개로 바꾸거나 교수님 계정을 collaborator로 추가해야 하며, AI 평가자는 private 저장소를 읽을 수 없다. |
| README에 설치·실행 방법 | 부분 | `README.md` §1(설치·데이터·명령·예상 출력, 2026-12-07 새 가상환경에서 실행 확인), 알고리즘별 명령은 `docs/REPRODUCTION.md` §6. 한계: `aecrl/data/table.npz`를 넣지 않아 저장소만으로는 테스트·학습·재평가를 실행할 수 없다(공개 여부는 사용자 결정). |
| 학습 모델 다운로드 링크 (README) | **미완료** | 링크는 `README.md` 바로가기 표와 §4에 있다(`releases/tag/v1.0`). Release가 아직 없고, 저장소가 private이면 Release 자산도 외부에서 받을 수 없다. |
| 보고서 PPT를 GitHub에서 볼 수 있게 | 부분 | Final pptx·pdf를 staging했고 README 첫 표에 링크했다. push 전이다. |
| Cyber Campus 제출 | 미완료 | 사용자가 직접 제출(기한 2026-12-09). |
| 첫 슬라이드에 학번·이름·GitHub 링크 | **미완료 (본인 작성 예정)** | 슬라이드 1: GitHub URL·제출일 기입 완료. 이름·학번은 본인이 직접 작성한다. `README.md` 3행의 `[이름] ([학번])`도 같다. |
| 다인 팀 기여도 기재 | 해당 없음 | 1인 프로젝트(`README.md` 3행). |
| AI 코딩 사용·검증 (p.8) | 완료 | `docs/REPRODUCTION.md` 끝부분, `presentation/MATH_AND_IMPLEMENTATION.md`(수식–코드 줄 단위 대조), 덱 59(A18), `docs/CODE_PROVENANCE.md`(출처 분류·학생 확인 항목). |

## 3. 평가 기준 (안내문 p.7)

| 항목 (배점) | 상태 | 코드 | 결과 파일 | 슬라이드 |
|---|---|---|---|---|
| 문제 정의·환경 구현 (25) | 완료 | `aecrl/rl/env.py`, `featurize.py`, `data.py`, `aecrl/build/*.py`, `aecrl/tests/test_env.py`, `phase2/seqenv/seqenv.py`, `phase3/active/scripts/{active_env,env_core}.py` | `aecrl/data/splits.json`, `mu_star.json`, `build_report.md`, `phase3/active/results/validate_env.json` | 2–12, 26–27, 29, 35–36, 52–53 |
| 알고리즘 구현·실험 설계 (30) | 완료 | `aecrl/algos/{ddqn,reinforce,ppo,linucb_lints,X6_offline}/`, `aecrl/rl/{dp_plugin,stats,evaluate,buffers,nets}.py`, `phase2/reward/run_lag.py`, `phase2/sequential/direct.py`, `phase3/active/scripts/rl_train.py` | `presentation/HYPERPARAMS.md`, `presentation/figure_data/hp_grid.json`, `phase2/seqenv/PREREG_GATES.md`(+sha256), `phase3/active/PREREG_EXPERIMENTS.md`(+sha256), `FREEZE.json` | 13–17, 37–44, 56, 59–60 |
| 결과 분석·해석 (30) | 완료 | `aecrl/algos/*/aggregate.py`·`analyze.py`, `phase2/*/`, `phase3/active/scripts/analyze_final.py` | `aecrl/algos/reinforce/RESULT_TABLES.md`, `aecrl/algos/ppo/results_summary.json`, `aecrl/algos/ddqn/results.json`, `aecrl/algos/X6_offline/summary.json`, `aecrl/algos/linucb_lints/summary.json`, `aecrl/runs/baselines/oof_baselines.json`, `phase2/sequential/results/*.json`, `phase2/seqenv/results_gates_final.json`, `phase3/active/results/FINAL_ANALYSIS.json`, `presentation/VERIFIED_NUMBERS.md` | 18–32, 45–58 |
| 보고서·코드 완성도, README (15) | 부분 | `README.md`, `requirements.txt`, `.gitignore`, `docs/` | `presentation/Reinforcement_Learning_Project_Final.pptx`/`.pdf` | 1, 33(참고문헌), 60 |

평가 항목 4의 남은 일: 이름·학번 기입(본인), 저장소 공개 범위 결정과 push, Release 업로드, `table.npz` 공개 여부 결정.

## 4. 수치·표기 대조 결과 — 2026-12-07 반영 상태

| 위치 | 문제 | 조치 |
|---|---|---|
| 옛 README 79, 359, 422, 436, 442, 451행 | SELF_CHECK 표기, 도구 수준 RL "진행 중", §10 옛 덱, MDE 1.5 J, 강의자료 01–13 | 옛 README를 `docs/REPRODUCTION.md`로 옮기며 수정함(REPAIR-VERIFY, 종료, Final 덱만, MDE Jμ≈1.1/J≈0.7, 01–12). 새 `README.md` 작성 |
| 덱 32 결론 2 | 고정비 단서 없음 | 같은 문장에 "+0.41 [−0.22, +1.08]로 유의하지 않다" 추가함 |
| 덱 29 | 통과 게이트 생략 | 각주에 "G2 +3.34 [2.16, 4.51]·G4a 통과, G4b 미달" 추가함 |
| 덱 46 | AUC 0.54–0.63 | 0.58–0.63으로 고침 |
| `INTEGRATED_RESULTS.md` 79행 | "유의하게" | Holm 후 PPO 비유의, 고정비 단서 추가함 |
| `COURSE_PROJECT_FINAL_RESULTS.md` 46, 56, 138행 | 품질 +0.72 / DDQN +1.03 / Active editing 덱 미반영 | "J 점차이(검정 안 함)" / +1.04 / 덱 29·30·57·58 반영으로 고침 |

## 5. 평가 표본 구분 (혼동 금지)

| 환경 | 표본 | 지표·비용 | 덱 |
|---|---|---|---|
| CascadeEnv | RL-dev 바깥 5-fold OOF, n = 1,347, seed 5 | J, Jμ (×100, 공식 다수결); 비용 = NNLS 추정 도구 시간 | 2–25, 35–52, 56 |
| SeqEditEnv | RL-dev 120 clip 파일럿 (2단계 60) | V, U (J점); 비용 = 실측 라우터 시간 × 같은 μ | 26–28, 51(n 43·15), 54–55 |
| Active Editing | 통제 환경 test 240 (과목 RL-test 300과 별개) | 정답 대비 dB (IF·CR·EMR 아님) | 29, 30, 57, 58 |
| RL-test 300 | 봉인, 평가 미실시 | — | 5, 31, 60 |
| RLAIF (Phase 4, 덱 미포함) | c11 내부 보류 69 clip(66 묶음) | ΔJ %p vs 기존 verifier, Qwen3-Omni 심사기 | 없음. 저장소 `phase4_rlaif/`(코드·문서·결과, 원자료 jsonl 제외), README 별도 실험 표에 링크 |
