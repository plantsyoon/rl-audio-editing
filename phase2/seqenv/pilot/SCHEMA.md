# pilot/ 파일 설명 (SeqEditEnv 실제 분기 트리) — 다른 에이전트는 읽기만 할 것

갱신 2026-11-28. 작성: seqenv 담당.

## 묶음(collection)

| 폴더 | clip | 설계 |
|---|---|---|
| `pilot/smoke/` | 15 (`smoke_clips.json`: multi-instruction 4, multi-round 4, multi-part 4, single 3) | depth 2 전체 트리 + INITIAL_RETRY |
| `pilot/p105/` | 105 (`clips120.json`에서 smoke를 뺀 나머지) | depth 1(S1에서 행동 2개). 시간이 되면 일부 clip에 depth 2를 붙인다(`pilot/L2x/`) |

- 120 clip = RL-dev 무작위 표본(범주 안 무작위, seed 20261128, 단일 입력)이다. **대표 표본이고 실패 조건부 표본이 아니다.** RL-test는 쓰지 않았다.

## 트리 (clip마다)

- `S0`: 원본.
- `S1`: S0에서 INITIAL_EDIT(V40L 설정).
- `S1r`: S0에서 INITIAL_RETRY(같은 설정, AGENT_SEED=7). run 변동 기준이다. smoke에만 있다.
- `S1.RR`: S1에서 REROUTE. 현재 오디오를 입력으로 라우터를 다시 돌린다.
- `S1.RV`: S1에서 REPAIR_VERIFY. 청취기가 원본과 현재를 비교해 빠진 항목이 있으면 그것만 고치게 해서 라우터를 돌리고, 없으면 no-op이다.
- `S1.X.RR`, `S1.X.RV`: 두 번째 후속 결정이다(smoke, L2x).
- STOP은 모든 노드에서 가능하다. 그 값은 그 노드의 **STOP-here 출력**(preserve 뒤)이다. UNDO는 부모 노드로 돌아간다(부모의 STOP 값). **실행하지 않은 행동은 행이 없다(= 사용 불가).** 값을 만들어 넣지 않았다.
- 분기 조건: 같은 부모에서 나간 가지는 입력 wav md5가 부모 `state_id`와 같다(`start_hash_matches_parent`). 복원 가능한 env 상태 = (부모 파형, 원본, 경로의 편집 구간 합집합 `edit_spans_history`, 길이 변경 여부, 남은 예산). 라우터 내부 상태(대화, 거부 도구 목록)는 호출마다 새로 시작한다. 즉 행동 사이에 이어지지 않는다.

## 파일

- `pilot/nodes_all.jsonl` — 노드 한 줄 = 한 상태. judge 채점 뒤 점수가 채워진다. 필드:
  - 식별: `episode_id`(= clip), `clip_id`, `category`, `node`, `depth`, `collection`
  - 트리 구조: `state_id`(출력 wav md5), `parent_state_id`, `parent_node`, `next_state_id`
  - 행동: `instruction`, `action`, `action_parameters`
  - 파형: `input_wav_hash`, `start_hash_matches_parent`, `output_wav`(raw 상태, preserve 전), `output_wav_hash`, `edit_spans_history`, `length_changed_history`
  - STOP 출력: `stop_output_wav`, `stop_output_hash`(preserve 뒤 STOP-here 출력), `preserve`
  - 점수: `score_kind`, `IF`, `CR`, `EM`(다수결), `reward_components`(soft, v1, v23, rubric 수)
  - 비용: `execution_time_s`(edge = 이 행동의 wall 초, path = 루트부터 누적, split = llm·listen·tool·other)
  - 상태: `remaining_budget`(총 3), `terminated`(노드는 종료 상태가 아니다. STOP 값은 별도 필드), `tool_execution_status`, `failure_reason`
  - 실행 기록: `tools`, `failed_tool_calls`, `read_calls`, `verify`(REPAIR_VERIFY의 질문·답·'no' 수), `changed`
  - 재현: `model_version`, `random_seed`, `trace`
- **점수는 raw 중간 상태가 아니라 STOP-here 출력의 점수다**(`score_kind`).
- 원자료: `pilot/<name>/nodes.jsonl`(트리 실행 기록), `pilot/<name>/runs/L*/w*/results.jsonl`(호출별 기록), `pilot/<name>/work/<clip>/<node>/`(모든 중간·최종 wav와 trace.json, 지우지 않음), `pilot/<name>/final/<clip>/<node>/preserved.wav`(STOP 출력), `pilot/<name>/judge/`(라운드별 predictions·scores, `scores.json` = "clip|stop_output_hash" → 점수).
- 통계 주의: 같은 clip의 가지들은 독립 표본이 아니다. **clip 단위로 묶어서** 계산할 것.
