# HANDOUT_CHECKLIST — 과제 안내문 대조표

- 대조 기준: 수업에서 배포한 프로젝트 안내문 PDF(저장소에는 넣지 않음) p.3(팀 구성), p.5(제출 방법), p.6(보고서 내용), p.7(평가 기준), p.8(주의사항).
- 대상 덱: `presentation/Reinforcement_Learning_Project_Final.pptx`(63장, 본문 28장) / 같은 내용의 PDF(2026-12-07 RL-test 결과 반영·A20 추가 후 다시 렌더링).
- 점검일: 2026-12-07. 슬라이드 번호 = Final 덱 번호. 경로 = 저장소 루트 기준.
- 상태: 완료 / 부분 / 미완료.

## 1. 보고서 내용 (안내문 p.6)

| 요구 항목 | 상태 | 슬라이드 | 근거 (코드 · 결과 파일) |
|---|---|---|---|
| 프로젝트 주제·목표 | 완료 | 1, 2, 3 (RQ1–4 → 슬라이드 대응), 27 | `README.md` 첫 문단, `docs/REPRODUCTION.md` §1 |
| 환경·데이터셋 설명 | 완료 | 4, 6, 7, 8, 25, 30(A1), 50–51(A15), 53(A15), 58(A17) | `aecrl/rl/env.py`, `aecrl/build/build_table.py`, `phase2/seqenv/seqenv.py`, `phase3/active/scripts/active_env.py` · `aecrl/data/build_report.md` |
| 데이터 전처리 | 완료 | 5 (분할·그룹·fold별 적합, nested CV 아님 명시), 10, 31(A2), 49(A14 비용 모형) | `aecrl/build/make_splits.py`, `aecrl/rl/featurize.py`, `aecrl/build/unit_costs.py` · `aecrl/data/splits.json`, `splits_report.md`, `mu_star.json` |
| State·Action·Reward 설계 | 완료 | 9, 10, 11, 12, 31(A2); SeqEditEnv 50; Active Editing 58 | `aecrl/rl/env.py`(관측·마스크·보상), `MDP_FORMULATION.md` |
| 알고리즘·하이퍼파라미터 | 완료 | 13, 14, 15, 16, 17, 32–37, 39(A3–A9), 60(A18 강의 예제 대응) | `aecrl/algos/ddqn/ddqn.py`, `aecrl/algos/reinforce/reinforce.py`, `aecrl/algos/ppo/ppo.py`, `aecrl/algos/linucb_lints/linbandit.py`, `aecrl/algos/X6_offline/x6lib.py`, `aecrl/rl/dp_plugin.py` · `presentation/HYPERPARAMS.md`, `aecrl/algos/reinforce/sel.json` |
| 실험 셋업 (실험 환경) | 완료 | 5, 8, 17, 61(A18: CPU·버전·seed 규칙) | `aecrl/rl/evaluate.py`, `README.md` §1, `docs/REPRODUCTION.md` §5, §7.1 |
| 평가 지표 | 완료 | 2, 12 (IF·CR·EM, J, Jμ, μ*), 56(A16 통계 방법) | `aecrl/rl/evaluate.py`, `aecrl/rl/stats.py` |
| 결과 시각화 (그래프·테이블) | 완료 | 18–24, 38, 40–48, 52, 54, 58, 55 | `presentation/figures/`, `presentation/figure_data/*.json`, `presentation/scripts/generate_figures.py` |
| 여러 알고리즘 비교 | 완료 | 20, 21, 36(A7), 37(A8), 41(A10 전체 표) | `aecrl/algos/*/results*.json`, `summary.json`, `aecrl/runs/baselines/oof_baselines.json` |
| hyperparameter별 결과 비교 | 완료 | 17, 40(A9 전체 격자), 42–43(보상 변형), 45–46(상태 Ablation), 47(용량·데이터 크기) | `presentation/figure_data/hp_grid.json`, `aecrl/algos/reinforce/RESULT_TABLES.md`, `aecrl/algos/ddqn/tables.md`, `phase2/reward/results/A1_own.json`, `phase2/state/results/state_summary.json` |
| seed 변경 실험·신뢰구간 | 완료 | 17(5 seeds), 18(±1 sd, 25 run), 19, 20, 41(seed t-CI + paired bootstrap 95%), 44, 48(학습 난수 sd), 58(RL 5 seeds) | `aecrl/rl/stats.py` · `presentation/figure_data/server_copies/reinforce_results/main.json`, `aecrl/algos/ppo/results_summary.json`, `phase2/generalization/results/noise.json` |
| 토의: 결과에 대한 생각 | 완료 | 26 (근거 있는 해석 / 미검증 가설 구분), 24, 25, 52 | `docs/background/COURSE_PROJECT_FINAL_RESULTS.md` §4.2 |
| 토의: 보완·개선 사항 | 완료 | 26 (적용 범위·한계), 27 (향후 연구), 56(A16 한계) | `README.md` 첫 문단, `docs/REPRODUCTION.md` §11 |

## 2. 제출 방법 (안내문 p.5, p.3)

| 요구 항목 | 상태 | 근거 / 남은 일 |
|---|---|---|
| 팀원 1명의 GitHub에 코드 게시 | 완료 | `https://github.com/plantsyoon/rl-audio-editing` (public, 2026-12-07). 로그인 없이 접근 확인. |
| README에 설치·실행 방법 | 완료 | `README.md` §1(설치·데이터·명령·예상 출력, 2026-12-07 새 가상환경에서 실행 확인), 알고리즘별 명령은 `docs/REPRODUCTION.md` §6. `aecrl/data/table.npz` 등 학습용 표를 2026-12-07 공개해 저장소만으로 테스트·학습·재평가·RL-test 재현을 실행할 수 있다. |
| 학습 모델 다운로드 링크 (README) | 완료 | Release v1.0 `model_bundle.tar.gz`. 로그인 없이 받아 크기 55,949,870 B, sha256 일치 확인(2026-12-07). |
| 보고서 PPT를 GitHub에서 볼 수 있게 | 완료 | Final pptx·pdf가 저장소 `presentation/`에 있고 README 첫 표에 링크. 로그인 없이 접근 확인. |
| Cyber Campus 제출 | 미완료 | 사용자가 직접 제출(기한 2026-12-09). |
| 첫 슬라이드에 학번·이름·GitHub 링크 | 완료 | 슬라이드 1: 이름 윤경주, 학번 320260094, GitHub URL, 제출일 2026-12-09. `README.md` 3행에도 같은 정보. |
| 다인 팀 기여도 기재 | 해당 없음 | 1인 프로젝트(`README.md` 3행). |
| AI 코딩 사용·검증 (p.8) | 완료 | `docs/REPRODUCTION.md` 끝부분, `presentation/MATH_AND_IMPLEMENTATION.md`(수식–코드 줄 단위 대조), 덱 60(A18), `docs/CODE_PROVENANCE.md`(출처 분류·학생 확인 항목). |

## 3. 평가 기준 (안내문 p.7)

| 항목 (배점) | 상태 | 코드 | 결과 파일 | 슬라이드 |
|---|---|---|---|---|
| 문제 정의·환경 구현 (25) | 완료 | `aecrl/rl/env.py`, `featurize.py`, `data.py`, `aecrl/build/*.py`, `aecrl/tests/test_env.py`, `phase2/seqenv/seqenv.py`, `phase3/active/scripts/{active_env,env_core}.py` | `aecrl/data/splits.json`, `mu_star.json`, `build_report.md`, `phase3/active/results/validate_env.json` | 2–12, 25, 30–31, 49–51, 53, 58 |
| 알고리즘 구현·실험 설계 (30) | 완료 | `aecrl/algos/{ddqn,reinforce,ppo,linucb_lints,X6_offline}/`, `aecrl/rl/{dp_plugin,stats,evaluate,buffers,nets}.py`, `phase2/reward/run_lag.py`, `phase2/sequential/direct.py`, `phase3/active/scripts/rl_train.py` | `presentation/HYPERPARAMS.md`, `presentation/figure_data/hp_grid.json`, `phase2/seqenv/PREREG_GATES.md`(+sha256), `phase3/active/PREREG_EXPERIMENTS.md`(+sha256), `FREEZE.json` | 13–17, 32–37, 39–40, 56, 60–61 |
| 결과 분석·해석 (30) | 완료 | `aecrl/algos/*/aggregate.py`·`analyze.py`, `phase2/*/`, `phase3/active/scripts/analyze_final.py` | `aecrl/algos/reinforce/RESULT_TABLES.md`, `aecrl/algos/ppo/results_summary.json`, `aecrl/algos/ddqn/results.json`, `aecrl/algos/X6_offline/summary.json`, `aecrl/algos/linucb_lints/summary.json`, `aecrl/runs/baselines/oof_baselines.json`, `phase2/sequential/results/*.json`, `phase2/seqenv/results_gates_final.json`, `phase3/active/results/FINAL_ANALYSIS.json`, `presentation/VERIFIED_NUMBERS.md` | 18–27, 38, 41–59 |
| 보고서·코드 완성도, README (15) | 부분 | `README.md`, `requirements.txt`, `.gitignore`, `docs/` | `presentation/Reinforcement_Learning_Project_Final.pptx`/`.pdf` | 1, 28(참고문헌), 61 |

평가 항목 4의 남은 일: Cyber Campus 제출(본인). `table.npz`는 2026-12-07 공개로 결정을 바꿈(README §1.2).

## 4. 수치·표기 대조 결과 — 2026-12-07 반영 상태

| 위치 | 문제 | 조치 |
|---|---|---|
| 옛 README 79, 359, 422, 436, 442, 451행 | SELF_CHECK 표기, 도구 수준 RL "진행 중", §10 옛 덱, MDE 1.5 J, 강의자료 01–13 | 옛 README를 `docs/REPRODUCTION.md`로 옮기며 수정함(REPAIR-VERIFY, 종료, Final 덱만, MDE Jμ≈1.1/J≈0.7, 01–12). 새 `README.md` 작성 |
| 덱 27 결론 2 | 고정비 단서 없음 | 같은 문장에 "+0.41 [−0.22, +1.08]로 유의하지 않다" 추가함 |
| 덱 58 | 통과 게이트 생략 | 각주에 "G2 +3.34 [2.16, 4.51]·G4a 통과, G4b 미달" 추가함 |
| 덱 42 | AUC 0.54–0.63 | 0.58–0.63으로 고침 |
| `docs/background/INTEGRATED_RESULTS.md` 79행 | "유의하게" | Holm 후 PPO 비유의, 고정비 단서 추가함 |
| `docs/background/COURSE_PROJECT_FINAL_RESULTS.md` 46, 56, 138행 | 품질 +0.72 / DDQN +1.03 / Active editing 덱 미반영 | "J 점차이(검정 안 함)" / +1.04 / 덱 29·30·57·58 반영으로 고침 |

## 5. 평가 표본 구분 (혼동 금지)

| 환경 | 표본 | 지표·비용 | 덱 |
|---|---|---|---|
| CascadeEnv | RL-dev 바깥 5-fold OOF, n = 1,347, seed 5 | J, Jμ (×100, 공식 다수결); 비용 = NNLS 추정 도구 시간 | 2–24, 30–37, 39–49, 56 |
| SeqEditEnv | RL-dev 120 clip 파일럿 (2단계 60) | V, U (J점); 비용 = 실측 라우터 시간 × 같은 μ | 25, 48(n 43·15), 50–55 |
| Active Editing | 통제 환경 test 240 (과목 RL-test 300과 별개) | 정답 대비 dB (IF·CR·EMR 아님) | 25, 38, 57–59 |
| RL-test 300 | FREEZE.json 커밋 후 2026-12-07 1회 평가, n = 300 | J, Jμ (CascadeEnv와 같음), `aecrl/runs/final/FINAL_TEST.md` | 5, 26, 27, 61, 63 |
| RLAIF (Phase 4, 덱 미포함) | c11 내부 보류 69 clip(66 묶음) | ΔJ %p vs 기존 verifier, Qwen3-Omni 심사기 | 없음. 저장소 `extra/phase4_rlaif/`(코드·문서·결과, 원자료 jsonl 제외), README 별도 실험 표에 링크 |
