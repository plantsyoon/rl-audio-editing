# SEQUENTIAL_MDP_V2 — 실제 순차 오디오 편집 환경 정식화와 구현 (Step 2)

- 작성 2026-11-28. 코드 `~/aecrl/phase2/seqenv/`: `seqenv.py`(SeqEditEnv, CPU), `route_worker.py`(온라인 전이 실행기, newarch 라우터 venv), `make_pilot.py`.
- CascadeEnv(Phase 1, 로그 lookup)와 **별개**다. Phase 1에서는 "arm 선택"만 행동이었다. 여기서는 **현재 오디오 x_t에 실제 편집을 적용**해 x_{t+1}을 만든다.

## 1. 전이

x_{t+1} = f_{a_t}(x_t, q). q는 원 지시문(메타 항목 그대로, rubric은 정책에 주지 않는다)이고, f는 **실제 newarch 라우터와 도구**다.
- 온라인 모드: `route_worker.py`가 `Router.route(sample', wav_root, work)`를 부른다. sample'은 그 clip의 메타 항목에서 주 입력 오디오 URL을 **모두**(multi-round는 같은 오디오를 턴마다 참조한다) x_t의 절대경로로 바꾼 것이다. 이렇게 하면 라우터 도구가 정확히 x_t를 읽어 출력 파일을 쓴다. 이것은 라우터 자신의 `_route_split`(앞 단계 출력 → 다음 입력)과 같은 방식이다.
- 오프라인 모드: 실제로 실행된 전이만 캐시에서 다시 쓴다(키 = (clip, 입력 md5, 행동)). 출처는 이번 파일럿 전이 전부와 TRAJECTORY_AUDIT의 강한 연결 전이(RL-dev만)다. 캐시에 없는 (상태, 행동)은 **만들지 않고** `KeyError`로 거부한다. 과거 출력을 이어 붙인 가짜 궤적은 쓰지 않는다.

## 2. 행동 — 라우터가 실제로 지원하는 것만

| 행동 | 실제 구현 | 상태 |
|---|---|---|
| INITIAL_EDIT | t=0에서 route(x_0, q), 설정 V40L(아래) | 지원 |
| REPAIR_VERIFY (targeted) | 라우터의 최종 확인 수리(`_caption_prepare`)와 같은 프롬프트(`_FC_ASK`, `_FC_LISTEN`, `_FC_FIX`)를 **현재 상태 x_t에서** 쓴다. (1) 라우터 LLM이 지시문에서 확인 질문을 만든다. (2) Omni 청취기가 원본 x_0과 현재 x_t를 듣고 질문마다 yes/no로 답한다. (3) 'no'가 있으면 그 답을 수리 요청으로 지시문 끝에 붙여 route(x_t)를 돌린다. 'no'가 없으면 no-op이다(x_{t+1} = x_t). 라우터 안의 최종 확인은 그 실행의 입력과 결과만 비교하므로, 원본과 비교하게 하려고 같은 부품을 바깥에서 조합했다 | 지원(`route_worker.py` mode REPAIR_VERIFY) |
| REROUTE (alternative repair) | route(x_t, q): 현재 결과를 새 입력으로 삼아 라우터를 처음부터 다시 돌린다(새 청취, 새 계획) | 지원 |
| RETRY | route(x_{t−1}, q), 시드만 다르게(`AGENT_SEED=7`) — 같은 상태에서 같은 행동을 다시 표집한다 | 파일럿에서는 S0에서만(INITIAL_RETRY, smoke 15 clip): run 변동 기준 |
| UNDO | x_{t+1} = x_{t−1}(파일 복사, 도구 비용 0) | 지원 |
| STOP | x_t 제출, 종료 | 지원 |
| SWITCH_TOOL | 라우터는 도구 금지 목록(`state["rejected"]`)을 내부에서만 만든다. 외부에서 "이 도구 말고 다른 도구"를 주입하는 인터페이스가 없다. 라우터를 고치지 않고는 만들 수 없으므로 **뺐다**. REROUTE가 가장 가까운 실제 대안이다 | 미지원 |
| ADJUST_PARAMETER | 도구 함수(`TOOLS[name].run`)를 인자만 바꿔 다시 부르는 것은 가능하다. 그러나 라우터 경로 밖의 호출이고, 어떤 인자를 얼마나 바꿀지 정할 근거(정책)가 아직 없다. **파일럿에서는 뺐다**. 수치 인자(gain_db 등)가 있는 단계에 한해 확장 후보로 남긴다 | 보류 |

**V40L 설정** = newarch `run_v40.sh`의 V40 스위치 전부(`AGENT_NO_SEP_GLOBAL AGENT_FIRST_LISTEN AGENT_MR_NET AGENT_READ_CAP=2 AGENT_DROP_DESCRIBE AGENT_CLUES AGENT_PLAN AGENT_PICK_PRIMARY AGENT_MIN_GAIN=10 AGENT_REPLACE_GATE AGENT_CALIB AGENT_MOVE AGENT_SEP_GUARD AGENT_EDIT_CAP AGENT_MULTI_IN AGENT_CLUE_SRFIX AGENT_TOOLFIX`), classifier=table(`splits/classifier_table.json`, LLM 분류 호출 없음), 청취기 = Qwen3-Omni-**AWQ8** TP2(`OMNI_URL=127.0.0.1:8002`, v40 편집 단계와 같은 모델과 설정). 청취기는 judge(bf16)와 다른 인스턴스이고 rubric을 보지 않는다.

## 3. 상태 s_t (`seqenv.py` `featurize`)

| 블록 | 내용 | 관측 시점 |
|---|---|---|
| 지시문 | TF-IDF→SVD 32 + 구조 3(기존 Featurizer, fold 학습부에만 fit) | t=0 |
| 원 오디오 x_0 | 길이, RMS dB, peak, 스펙트럼 중심·대역폭·평탄도, 무음 비율, 영교차율(numpy/scipy, CPU) | t=0 |
| 현재 오디오 x_t | 같은 특징 + x_0 대비 변화: 길이 비, RMS 차, 비트 동일 샘플 비율, 바뀐 구간 비율, 스펙트럼 거리 | 편집 실행 뒤 |
| 이력 | 실행한 행동 열, 마지막 run의 도구 목록·편집 단계 수, 단계 수 t, 남은 예산 b_t/B, 누적 비용 | 매 step |
| 실패 특징 | 마지막 trace의 error, fallback, budget_hit, 무변화로 버린 호출 수, sep_guard, edit_cap 차단, 청취 결과 "빠진 항목" 여부(최종 확인이 있었을 때) | 편집 실행 뒤 |

judge 점수, rubric, 미실행 행동의 결과, meta_*는 상태에 넣지 않는다.

## 3b. preserve = 환경의 종료 전이

- preserve는 행동이 아니다. 행동(INITIAL_EDIT/REROUTE/REPAIR_VERIFY)은 라우터를 `preserve=False`로 돌린다. 상태 x_t는 raw 편집 결과이고, 경로의 편집 구간은 상태의 일부(`edit_spans_history`)로 들고 다닌다.
- STOP 시 x_final = preserve(x_T, x_0, ⋃ spans)를 적용한다. 라우터 자신의 `_finish`를 같은 규칙으로 부른다(길이를 바꾼 편집이 경로에 있으면 건너뛴다).
- UNDO 뒤 STOP도 같은 후처리를 쓴다. 부모 노드의 STOP 출력이 그대로 그 값이다.
- 평가 구분: 노드 점수는 모두 "그 노드에서 STOP했을 때의 출력(preserve 뒤)" 점수다(`score_kind`). raw 중간 상태 자체는 채점하지 않았다.

## 4. 보상

- 종료(STOP) 시 R = 분해 보상(Phase 1 §4.1과 같은 정의: w·IF + (1−w)·CR, 다수결 또는 3표 평균, β·EM은 A1–A3 결과에 따라 고른다)을 **제출한 오디오에 대해 같은 judge**로 매긴 값이다.
- 비용: −μ·c(a_t). c는 실측 도구 시간(분)이다. `route_worker`가 단계별 시간을 나눠 기록한다(라우터 LLM API / 청취기 / 도구 실행 / 기타). judge 시간은 학습용 비용에 넣지 않고 따로 기록한다(배포 시 judge는 없다).
- 중간 상태의 judge 점수는 분석(RQ1–RQ6)과 오프라인 학습 데이터로만 쓰고, 상태에는 넣지 않는다.

## 5. 공정 비교 규약

같은 clip, 같은 도구·서비스, 같은 관측, 같은 예산 B, 같은 judge 세션으로 비교한다. 정책은 inner 분할에서만 고르고, RL-test 300은 봉인한다(파일럿 clip은 RL-dev에서만 뽑았다, `pilot/clips.json`). 통계는 clip 단위 paired bootstrap + Holm이다.

## 6. 구현 상태

- `route_worker.py`: 구현했다. aec-work에는 아무것도 쓰지 않는다(`PYTHONDONTWRITEBYTECODE=1`, work/trace/결과는 seqenv 아래). 단계별 시간을 기록하고, 입력·출력 md5를 남긴다.
- `seqenv.py`: SeqEditEnv(reset/step/action_mask, offline·online 모드), 오디오 특징, 오프라인 캐시 로더. 온라인 모드는 `route_worker`를 subprocess로 부른다.
- 검증 상태(14:25 갱신): **구현하고 실제로 실행해 검증했다.**
  - 120 clip, 노드 735, 실제 전이 615회. 시작 md5 일치 100%, 라우터 호출 성공 100%.
  - judge 검증: 원본 재채점 vs 기록 r 0.896.
  - 파일럿 결과와 게이트는 SEQUENTIAL_PILOT_RESULTS.md, GATE_FINAL_RESULTS.md에 있다. G1–G5는 모두 미달했고, 규칙에 따라 순차 RL 학습은 하지 않았다.
  - 실제 실행에는 `seqenv.py`의 온라인 모드 대신 `tree.py`, `l2x_stream.py`, `route_worker.py`를 썼다. `SeqEditEnv`의 오프라인 캐시 로더는 파일럿 이전 형식이라 `pilot/nodes_all.jsonl`에 맞게 바꾸는 작업이 남았다(도우미 에이전트 RL 파이프라인과 맞출 것).
