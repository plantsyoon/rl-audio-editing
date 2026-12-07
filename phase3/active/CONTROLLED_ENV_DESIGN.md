# CONTROLLED_ENV_DESIGN — 정답이 알려진 통제 환경 (Budgeted Active Audio Editing)

작성 2026-11-30. 코드: `~/aecrl/phase3/active/scripts/` (`env_core.py`, `make_instances.py`, `build_env.py`, `validate_env.py`, `extract_sources.py`). 데이터: `data/instances.jsonl`, `data/split.json`, `data/inst/<iid>.npz`.
**이 환경은 실제 벤치마크가 아니다.** 실제 오디오(RL-dev 배경, 실제 생성 음원)로 만들지만, 과제·행동·품질은 정답이 있도록 통제한다. 실제 벤치마크와의 차이는 §7에 있다.

## 1. 목적

Read(정보 획득) 행동과 실제 편집 행동을 한 순차 행동 공간에 넣는다. "미래를 고려한 결정에 가치가 있는가"를 **정답 신호**로 잰다. Phase 2의 결론은 CPU 대리지표가 목표 달성을 재지 못한다는 것이었다. 그래서 여기서는 품질을 대리지표가 아니라 정답 대비 신호 수준 지표로 정의한다. 대신 이 결과를 실제 벤치마크(judge)로 일반화하지 않는다.

## 2. 재료 (전부 실제 오디오)

- **배경**: RL-dev clip의 `audio1.wav`(48 kHz)에서 10 s를 잘라 모노로 섞는다. RL-test 300과 소스 clip은 제외한다. 길이 ≥ 10.5 s인 후보 중 무작위 240개를 쓴다(seed 20261130).
- **대상 음원**: seqenv 파일럿과 newarch 출력의 `generate_sound`(TangoFlux, mix 모드) 단계에서 **더해진 생성음을 정확히 되살렸다**: g = 출력 − 입력(구간 안). 구간 밖 차이 < 1e-6을 확인했다. soft clip 단계(53+31개)는 덧셈이 아니므로 버렸다.
  - 결과: 고유 음원 38개, 출처 clip 23개(RL-dev), `sources/sources.jsonl`, 합계 26 MB.
  - 라벨 = 생성 프롬프트의 첫 구절(예: "a lion roaring loudly", "doorbell ringing", "solo violin playing a lyrical melody"). 사람이 붙인 라벨이 아니라 **생성에 쓴 텍스트**다.
- **분할**(그룹 단위, 누설 없음):
  - 소스 그룹(출처 clip) 23개를 train 13 / val 4 / test 6으로 나눈다.
  - 배경은 train 120 / val 40 / test 80으로 나눈다.
  - 배경마다 인스턴스 3개: train 360, val 120, test 240.
  - test는 **새 배경 + 새 음원**이다(F 일반화).

## 3. 과제 (인스턴스 레시피, `make_instances.py`)

| 과제 | 비율(사전 고정) | 지시문 | 정답 GT |
|---|---|---|---|
| remove | 0.40 | "Remove the {A}." | bg (+ D) |
| lower | 0.20 | "Make the {A} quieter." | bg + 10^(−12/20)·A (+ D) |
| compound | 0.25 | "Remove the {A} and make the {B} quieter." | bg + 10^(−12/20)·B (+ D) |
| absent | 0.15 | "Remove the {A}." (A가 **없음**. 관측상 remove와 구별되지 않는다) | x0 그대로 |

- 대상마다 발생 k ∈ {1,2,3}회, 길이 U[0.6, 2.0] s, 시작 시각은 연속 무작위(반칸 격자에 정렬하지 않음), 겹치지 않게 간격 ≥ 0.3 s를 둔다. 발생 구간의 배경 RMS 대비 SNR ∈ {−6, 0, +6} dB, 양끝 10 ms 페이드.
- 방해 소리 D(지시와 무관, **보존 대상**): absent에는 항상, 나머지에는 50% 확률로 넣는다. 앞 두 단어가 같은 비슷한 소리와 같은 출처 clip은 A·B·D로 겹쳐 쓰지 않는다.
- 피크가 0.99를 넘으면 x0와 GT를 같은 배율로 줄인다.
- 생성 결과 720개: train 360(remove 142, compound 77, lower 76, absent 65), val 120, test 240(remove 90, lower 65, compound 58, absent 27).

## 4. 행동과 전이 (`env_core.py`)

**편집 행동(실제 DSP 의미)**: 상태 오디오는 y = g(t)·x0(t)다. g는 반칸(0.5 s) 20개의 레벨 L ∈ {0 dB, −12 dB, −24 dB, 무음}에서 만든다. 레벨이 바뀌는 반칸의 처음 20 ms는 선형으로 넘어간다. 이는 `dsp.volume`·`dsp.mute`의 "구간 안 20 ms 교차 페이드, 구간 밖 비트 동일"(`common.py:78-106`)과 같은 성질이다. 차이는 여러 편집을 **레벨 마스크로 합성**한다는 점이다. 실제 도구를 차례로 부르면 페이드가 곱해지는데, 여기서는 합성 결과가 순서와 무관하다. 길이를 바꾸는 도구와 분리 기반 도구는 넣지 않았다(분리 유사 도구는 Phase 2에서 측정 문제가 있었다).

| id | 행동 | 비용 c(a) (CPU 실측 s) |
|---|---|---|
| 0, 1 | READ_DETECT(A), READ_DETECT(B): 실제 detect_events(query = 지시 대상) | 1.43 |
| 2 | READ_DESCRIBE(question = A): 실제 describe | 1.59 |
| 3–14 | 검출 항목 편집: (질의 A/B) × (점수 순위 1–3) × (MUTE / VOL −12 dB). 구간 = 그 항목의 [start, end](0.5 s 격자) | 0.01 |
| 15–34 | 맹목 편집: 1 s 칸 10개 × (MUTE / VOL −12) | 0.01 |
| 35 | 전역 VOL −12 | 0.01 |
| 36 | UNDO (마지막 편집 되돌리기) | 0 |
| 37 | STOP | 0 |

- VOL −12는 레벨을 한 단계 내린다(0 → −12 → −24, 바닥 −24). MUTE는 무음으로 만든다.
- 마스크: 검출 항목 편집은 그 질의를 읽은 적이 있고 항목이 있을 때만 쓸 수 있다. READ_B와 B 항목 편집은 compound에서만 쓸 수 있다. UNDO는 되돌릴 편집이 있을 때만 쓸 수 있다.

**Read 전이**: 오디오는 그대로다(x_{t+1} = x_t). 관측은 **현재 오디오**에서 계산한다(z_{t+1} = observe(x_t, a_t)).
- 실제 perception 코드와 같은 계산이다: CLAP `laion/clap-htsat-unfused`, 창 1 s·hop 0.5 s(19창), 대조문 "silence, background, nothing notable", 임계 mean+std, 하한 0.05, E14 재순위(durfix)(`ps.py:444-512`, `123-155`, `539-605`).
- 창 k의 오디오는 반칸 (k−1, k, k+1)의 레벨에만 달려 있다. 그래서 창 19개 × 레벨 조합 64개 = 1,216개 창을 빌드 때 미리 임베딩해 둔다(창 0은 16개).
- **검증**(`results/validate_env.json`, 빌드한 인스턴스 2개 × 레벨 마스크 4개):
  - 표 기반 detect_events가 렌더한 오디오 파일에 실제 `clap_detect` + `rerank_events`를 부른 결과와 구간 16/16 일치, 점수 차 최대 0.0.
  - describe 상위 5개 8/8 일치.
  - 빠른 품질 계산과 직접 계산의 차 최대 1.9e-15 dB.
  - 전체 빌드가 끝나면 더 큰 표본으로 다시 검증한다.
- **정보의 유효성**: 편집 뒤에도 앞서 받은 관측은 남지만 **stale 표시**(그 관측 뒤 편집 횟수)가 붙는다. 다시 읽으면 현재 오디오 기준의 새 관측을 받는다(예: 첫 발생을 무음으로 만든 뒤 다시 읽으면 다른 발생이 1순위가 된다).

## 5. 품질 (종료 보상, 정답 사용)

- Q = 10·log10((‖x0 − GT‖² + ε) / (‖y_T − GT‖² + ε)), ε = 10⁻³·‖GT‖². [−30, 30] dB로 자른다. 아무것도 안 하면 0이다. 정답에 가까울수록 커진다. absent에서는 무엇이든 바꾸면 음수다.
- 이 지표는 정답이 있는 통제 환경 안에서만 타당하다(구성상). **judge(IF/CR)와는 따로 두고, IF/CR 향상으로 주장하지 않는다.**

## 6. 관측 (정책 입력; 정답 없음)

과제 유형(remove / lower / compound, 3) · 반칸별 현재 레벨(20) · 반칸별 원본 RMS dB(20, 오디오에서 계산) · 질의 A/B 검출 결과의 반칸별 점수 마스크(20 + 20) · 읽음 여부(2) · stale(2) · 항목 수(2) · describe 실행 여부와 질의 점수(2) · 남은 단계(1) · 남은 계산 예산(1). 합계 93차원(`ACTIVE_EDITING_MDP.md` §2).

## 7. 실제 벤치마크와 다른 점 (반드시 함께 보고)

1. 과제가 4종(제거·줄이기·복합·부재)으로 좁다. 실제 벤치마크에는 추가·교체·속도·음색 등이 있다.
2. 대상은 생성음(TangoFlux)을 실제 배경에 **덧셈으로** 섞은 것이다. 실제 녹음의 겹침·잔향·마스킹과 다르다. 라벨은 생성 프롬프트다.
3. 편집 도구는 구간 이득(mute·volume)뿐이다. 분리·생성 도구가 없으므로 대상과 배경이 겹친 구간을 깨끗이 지울 수 없다. 그래서 품질 상한이 낮다.
4. 품질은 정답 대비 신호 지표다. judge가 아니다.
5. Read는 detect_events와 describe 둘뿐이다(READ_TOOL_AUDIT §4). 실제 시스템에서 Read가 편집 구간을 정한 비율은 12%였다.
6. 비용은 CPU 실측 시간을 상수로 쓴다. GPU 서버 시간(detect 0.57 s 중앙값)과 다르다.
