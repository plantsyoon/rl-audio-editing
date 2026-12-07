# TOOL_LEVEL_ACTION_AUDIT — 도구 단위 행동 후보 감사 (읽기 전용 코드 분석)

작성 2026-11-28 (toolrl 담당). GPU·서비스는 쓰지 않았다. `~/aec-work`는 읽기만 했다.
근거 표기 `dsp.py:369` = `~/aec-work/newarch/src/tools/dsp.py` 369행. `sep.py` = `tools/separation.py`, `router.py` = `src/router/router.py`, `common.py` = `tools/common.py`, `__init__.py` = `tools/__init__.py`.
실행 시간 근거: (a) seqenv pilot 615 trace + `results.jsonl`의 `time.tool`(스크립트 `~/aecrl/phase2/toolrl/scripts/survey_traces.py`, `tool_time.py`, 출력 `tool_time.txt`), (b) `~/aec-agent-v2/outputs/*/traces`의 SAM 호출당 초, (c) 과제 2에서 직접 잰 CPU 시간(`PILOT_RESULTS` 참조).

## 0. 요약 (먼저 읽을 것)

1. **도구 목록은 `tools/__init__.py:50-75`의 `_ORDER` 한 곳이다.** 편집 도구 = DSP 14개(volume speed pitch cut mute insert mix repeat stretch_span reverb eq fade normalize reverse) + 숨은 DSP 2개(move, swap: `__init__.py:94`, LLM에는 `AGENT_MOVE=1`일 때만 보임. V40L은 켬) + 분리 3개(separate residual gain_stem, SAM :8305) + generative_edit(AuK :8310) + generate_sound(TangoFlux :8330). Read 5개(transcribe detect_events diarize describe analyze_music, perception :8320). 선택적: stem_fx(`AGENT_STEM_FX=1`), voice_convert(`AGENT_VC=1`).
2. **모든 편집 도구는 라우터 없이 직접 부를 수 있다.** 계약은 `run(ctx, A, y, sr, state, span) -> ToolOut`(`__init__.py:8`, `common.py:33-37`). DSP는 순수 numpy/scipy/librosa 함수라 `from tools import dsp; dsp.volume(y, sr, gain_db, start, end)`로 바로 된다(`dsp.py:5-6` "서비스 없음, 단위 시험 가능"). 과제 2에서 실제로 이렇게 불렀다.
3. **결정성**: DSP 16개는 전부 결정적이다(reverb도 IR 잡음 seed 0 고정, `dsp.py:574`). SAM 분리는 flow matching이라 본질적으로 확률적이고, 클라이언트가 (sample_id, 문구, stem, 구간, 호출 순번)으로 seed를 만들어 고정한다(`sep.py:274-287`, `sam_server.py:134-138`) → "seed 고정 확률적"이다. 같은 seed면 같은 출력이 기대되지만 GPU 커널 비결정성·OOM 시 bf16/CPU 우회(`sam_server.py:141-196`)로 달라질 수 있다. AuK·TTA도 seed 고정 생성 모델이다.
4. **CPU vs GPU**: DSP 16개 = CPU, ms~초. 분리 3개·generative_edit·generate_sound·Read 5개 = GPU 서비스 필요. **지금(14:10) SAM :8305, AuK :8310, perception :8320, TTA :8330, MSS :8340, DnR :8390 모두 꺼져 있다.** :8001(vLLM judge, 다른 에이전트)만 떠 있고 GPU 4장 각 27.9 GB를 쓴다(상한 29.5 GB까지 여유 1.6 GB). 따라서 이번 감사의 실제 실행은 DSP와 CPU 대체 모델(아래 5)에 한정된다.
5. **CPU에서 쓸 수 있는 분리기·대리지표가 있다**: DBS-TIGER-DnR(말/음악/효과음 3줄기, 결정적, HF 캐시에 있음, `sep_dnr.py`, CPU 샘플당 약 1분 — `docs/research/c0_smoke_results.md:22`), CLAP `laion/clap-htsat-unfused`(캐시에 있음, detect_events와 같은 모델). 이들은 서비스 없이 프로세스 안에서 `CUDA_VISIBLE_DEVICES=""`로 돌릴 수 있다(C0 시험이 그렇게 했다). 이것으로 gain_stem/residual과 같은 **"분리→이득→되섞기" 연산을 CPU에서 결정적으로 재현**할 수 있다(단, V40L이 쓰는 SAM과는 다른 분리기다).
6. **라우터가 LLM 인자를 덮어쓴다(V40L)**: `AGENT_MIN_GAIN=10`(|gain|<10 → ±10, `router.py:2125-2131`), `AGENT_CALIB=1`(지시문에 세기가 없으면 volume/gain_stem |gain|<15 → ±15, speed ≥2 또는 ≤0.5, pitch ±7, `router.py:2133-2150`), Read 구간이 없으면 LLM이 준 start/end를 버리고 전역으로(`router.py:2437-2441`). 즉 **지금 시스템에서 세기·구간은 사실상 LLM이 고르지 않고 규칙이 고른다.** 도구 단위 RL이 직접 정할 수 있는 연속 인자가 바로 이것들이다.

## 1. 후보 행동 표 (사용자 지정 목록)

| 후보 | 존재 | 실제 시그니처 (구현) | 인자·범위·기본값 | 파형에 하는 일 (코드) | 결정성 | 의존 | 전형 실행 시간 | 라우터 없이 호출 | 실패 모드 |
|---|---|---|---|---|---|---|---|---|---|
| **gain_stem** | 있음 | `gain_stem(y, sr, description, gain_db, start=None, end=None, separator=None, ref_peak=None, residual_fn=None)` `sep.py:118` | description: str(필수), gain_db: float 또는 [시작dB, 끝dB](구간 안 선형, `sep.py:173-178`), 범위 제한 없음(V40L은 ±10/±15로 끌어올림). span 생략 = 전역 | target = separator(y) → out = (y − target) + g·target (`sep.py:180,187`), 구간 안만 20 ms 내부 crossfade로 섞고 구간 밖 비트 동일(`common.py:78-106`), 구간 한정 soft clip(`sep.py:213`). `AGENT_GAIN_RESID=1/2`면 SAM residual 스템 사용(V40L은 끔) | SAM seed 고정 확률적. 분리기를 바꾸면(DnR/MelBand) 결정적 | SAM :8305(GPU) 또는 MSS/DnR/Hive | SAM 단계 중앙값 16.1 s, p90 37.2 s(pilot 88회). SAM 호출당 1.96 s(aec-agent-v2, n=1644) | 예: `separation.gain_stem(y, sr, d, g, separator=SamClient(url).separator)` 또는 CPU 분리기 콜러블 주입 | 분리 결과 shape 불일치 → 무변화(`sep.py:155`); target이 약하면 요청 −12 dB가 실제 −0.1 dB(`sep.py:189-190` 주석의 공개 2,000 감사); SAM이 후보 전부 부적격이면 **입력을 target으로 돌려줌**(`sep.py:547-550`) → y−y=0 + g·y = 전역 volume이 됨; 10초 넘는 입력에서 무음 붕괴(`sep.py:395-396`) |
| **residual** | 있음 | `residual(y, sr, description, start=None, end=None, separator=None, residual_fn=None)` `sep.py:219` | description(필수), span | residual_fn이 있으면 SAM의 stem='residual'을 받아 구간에 넣음(`sep.py:236-242`), 없으면 y − target(`sep.py:243-249`). SamClient.residual_fn: target 2~3회 + residual 2~3회 수집, target과 닮은 residual 후보 버림(corr>0.3), 합의<0.5면 y − target으로 후퇴(`sep.py:559-595`) | seed 고정 확률적 | SAM :8305 | SAM 단계 중앙값 33.1 s, p90 85.8 s(pilot 214회); 단독 실행 run의 tool 시간 중앙값 34.4 s(n=8) | 위와 같음 | "결정 다수가 후퇴": pilot 예시 trace에서 6회 호출 후 합의 0.00 → mix−target 후퇴, note에는 고정 문구 "잔여 −36.7dB"가 찍힘(`sep.py:242`, 실제 경로와 무관). 무변화 13/227(빈 구간). 효과음까지 같이 빠짐(MelBand 경로 CR −10.16, `sep_dnr.py:4-5`) |
| **separate** | 있음 | `run_separate` → `extract_stem(y, sr, description, start, end, separator)` `sep.py:254,702` | description(필수), span | 전역이면 target 그대로 출력, 구간이면 구간 안만 target(`sep.py:264-267`) | seed 고정 확률적 | SAM :8305 | SAM 중앙값 28.3 s(pilot 78회) | 위와 같음 | **pilot 141회 중 63회 무변화**, 그중 57회는 라우터의 SEP_GUARD가 "남긴 에너지 0%"로 버림(`router.py:2306-2322`) → 분리 실패가 가장 흔한 도구 |
| **mix** | 있음(DSP) | `mix(y, sr, src, gain_db=0.0, start=None, end=None, loop=False, src_sr=None, ref_peak=None)` `dsp.py:328` | source: 'ref'/'inputN'(필수), gain_db float 기본 0, loop bool, span | y[i0:i1] + 10^(g/20)·src(리샘플·채널 맞춤), 내부 crossfade, 구간 soft clip | 결정적 | CPU. **두 번째 입력 오디오가 있어야 함**(`dsp.py:855-858`) | pilot 2회(단일 입력 표본이라 거의 없음); 직접 측정 ms | `dsp.mix(...)` 바로 | 참조 오디오 없으면 "변경 없음"(빈 spans) → 라우터가 실패 처리. 120-clip 표본은 단일 입력이라 **이 표본에서는 사용 불가** |
| **volume** | 있음 | `volume(y, sr, gain_db, start=None, end=None, ref_peak=None)` `dsp.py:369` | gain_db float(필수; `AGENT_TOOLFIX=1`이면 [시작,끝] 램프 허용 `dsp.py:377-380`), span | 구간(또는 전체)에 상수 이득, 내부 crossfade, **전역 peak limit 없음**, 원본 peak 넘는 부분만 tanh soft clip(`common.py:109-125`) | 결정적 | CPU | 단독 run tool 시간 중앙값 0.01 s(n=8) | `dsp.volume` | +이득에서 soft clip이 일어나면 실제 이득이 요청보다 작음(pilot 36회 중 23회 soft clip 적용 note). 음원 간 상대 크기는 못 바꿈(스키마가 gain_stem을 권함 `dsp.py:28-29`) |
| **eq** | 있음 | `eq(y, sr, A, span)` `dsp.py:663` (`AGENT_EQ_FIX=1`이면 `_eq_fixed` `dsp.py:593`) | preset ∈ {bass_boost(20–250 Hz,+6), bass_cut(−6), treble_boost(4k–16k,+6), treble_cut(−6), telephone(300–3400 대역통과), radio(200–5000), muffled(20–2000), bright(3k–16k,+4)} 또는 band_hz [lo,hi] + gain_db. `AGENT_TOOLQ=1`이면 더 강한 표(`dsp.py:675-680`) | 4차 Butterworth 대역 신호 b를 만들어 y + b·(g−1)(`dsp.py:701`). 대역통과 프리셋은 b 자체. 기본판은 **위상이 있는 sosfilt**라 y와 b를 더할 때 효과가 약하거나 부호가 뒤집힐 수 있다고 코드 주석이 인정(`dsp.py:596`) | 결정적 | CPU | 직접 측정 수십 ms | `dsp.eq(y, sr, {"preset":..}, {"start":..,"end":..})` | 기본판(V40L은 EQ_FIX 끔): *_cut에 양수 gain이 오면 키움, band_hz+gain 0이면 대역 밖을 지움(`dsp.py:597-598`); 무변화 24.5%(a42, `router.py:2324` 주석) |
| **cut** | 있음 | `cut(y, sr, start=None, end=None, keep_only=False)` `dsp.py:208` | span 필수(전역이면 무변화), keep_only bool | 구간 삭제 후 20 ms crossfade로 잇기(길이 감소) 또는 구간만 남김. TimeMap 반환 | 결정적 | CPU | ms | `dsp.cut` | 길이 변경 → **preserve가 건너뜀**(`router.py:2488-2502`) → 구간 밖 원본 복원 없음. 전역 span이면 무변화 |
| **insert** | 있음 | `insert(y, sr, src, at=None, src_sr=None)` `dsp.py:259` | source(필수), at 초(생략=끝) | src를 at에 끼우고 양쪽 crossfade(길이 증가) | 결정적 | CPU, 두 번째 입력 필요 | ms | `dsp.insert` | 참조 없으면 무변화; 길이 변경 → preserve 건너뜀; `AGENT_AT_GUARD=1`이면 근거 없는 at 버림 |
| **STOP** | 도구 아님 | LLM의 `finish` 함수 호출(`router.py:170`, `_dispatch_parsed` `router.py:1448`) 또는 seqenv의 STOP(노드에서 preserve 적용 후 종료) | 없음 | `_finish`: 누적 changed_spans 밖을 원본으로 되돌림(blend_in_span), 길이 변경 도구가 하나라도 있으면 건너뜀(`router.py:2453-2539`) | 결정적 | CPU | ms | seqenv가 이미 FINALIZE로 구현 | 누적 구간이 거의 전체면 보존 효과 없음(SPAN_NARROW는 V40L에서 꺼짐) |
| **UNDO** | 도구 아님 | 라우터에 없음. seqenv가 부모 노드로 되돌리는 env 행동으로 구현(`pilot/SCHEMA.md`) | 없음 | 이전 파형으로 복귀(상태 저장만 하면 비용 0) | 결정적 | 없음 | 0 | env 수준에서 트리비얼 | 없음(다만 S1에서 UNDO = S0 = identity) |

## 2. 나머지 DSP 도구 (14개 중 위에 없는 것 + 숨은 2개)

| 도구 | 시그니처 (구현 위치) | 인자·기본값 | 파형 동작 | 길이 변화 | 비고 / 실패 |
|---|---|---|---|---|---|
| speed | `speed(y, sr, factor, stretcher)` `dsp.py:408`; run은 `time_stretch` 주입 `dsp.py:782` | factor>0(필수), 범위 검사 없음 | librosa `time_stretch`(위상 보코더, 채널별) 또는 `AGENT_STRETCHER=rb`면 Rubber Band R3(`dsp.py:716-767`) | 예 | 전역만. CALIB가 1.2를 2.0으로 바꿈. preserve 건너뜀 |
| pitch | `pitch(y, sr, semitones, start, end, shifter)` `dsp.py:390` | semitones(필수) | librosa `pitch_shift`(또는 rb), 구간 안 내부 crossfade | 아니오 | CALIB ±7 강제. 무변화 기록 0/11 |
| stretch_span | `stretch_span(y, sr, factor, start, end, preserve_total_length=None, stretcher)` `dsp.py:421` | factor(필수), preserve_total_length 기본 미정→False | 구간만 time-stretch 후 앞뒤 이음(`AGENT_STRETCH_FIX=1`이면 이음매 crossfade) | 기본 예 | 기본판은 crossfade 계산만 하고 안 씀(`dsp.py:477-480` 주석, 딸깍) |
| mute | `mute(y, sr, start, end)` `dsp.py:247` | span | 구간을 0으로(내부 crossfade) | 아니오 | 결정적, ms |
| repeat | `repeat(y, sr, times=2, start, end)` `dsp.py:307` | times int≥1 | 구간을 times번 이어 붙임 | 예 | 이음매 crossfade 없음 |
| reverb | `reverb(y, sr, A, span)` `dsp.py:555` | room ∈ {small(rt60 .35), medium(.8), hall(1.8), cathedral(3.2), plate(1.2)} 기본 medium, wet 0–1 기본 0.3 | 지수 감쇠 잡음 IR(seed 0)과 FFT 컨볼루션, dry·wet 선형 혼합, 꼬리는 구간 끝에서 잘림(`[:seg.shape[0]]`) | 아니오 | 결정적 |
| fade | `fade(y, sr, kind="both", seconds=1.0, start, end)` `dsp.py:521` | kind in/out/both, seconds | 구간 양끝 선형 램프 | 아니오 | 결정적 |
| normalize | `normalize(y, sr, target_db=-20.0, mode="rms")` `dsp.py:541` | target_db, mode rms/peak | 전체에 상수 이득 + 전역 soft clip | 아니오 | 전역만. pilot에서 −25.8 → −1.0 dB RMS 요청 사례 있음(과도 증폭) |
| reverse | `reverse(y, sr, start, end)` `dsp.py:357` | span | 구간 역재생 | 아니오 | 결정적 |
| move | `move(y, sr, start, end, at)` `dsp.py:917` | start,end,at 필수 | 구간을 잘라 at으로 옮김, 10 ms 코사인 페이드 | 총 길이 유지 | V40L에서 노출 |
| swap | `swap(y, sr, start, end, b_start, b_end)` `dsp.py:935` | 두 구간 | 두 구간 자리 교환 | 총 길이 유지 | pilot 18회 사용 |

DSP 공통 성질(코드로 확인):
- 구간 밖은 **비트 단위로 원본과 동일**하다(`blend_in_span`, `common.py:78-106`). 따라서 "비편집 구간 보존"은 DSP에서 구조적으로 보장되고 행동 선택의 대상이 아니다. 보존 문제가 생기는 것은 (a) 구간이 넓을 때, (b) 길이 변경 도구 뒤 preserve가 꺼질 때, (c) 분리 기반 도구가 구간 안에서 비대상 소리를 손상할 때뿐이다.
- `changed_spans`가 비면 라우터는 실패로 보고 그 도구를 거부 목록에 넣는다(`router.py:2296-2302`).

## 3. 분리(SAM) 도구 세부

- SamClient 수집 규칙(`sep.py:509-533`): 2회 호출해 상관 ≥ 0.80이면 채택, 아니면 k_max=3까지 부르고 medoid. degenerate(거의 무음 < −60 dB 또는 mix와 상관 > 0.98) 후보는 버린다(`sep.py:337-347`).
- 측정된 비결정성(모듈 머리말, `sep.py:4-9`): 같은 입력·문구에서 target 상관 0.80~0.94(문구 모호하면 0.06), y−target 잔여 −12.7~−27.4 dB(범위 14.8 dB), stem='residual' 잔여 −43.1~−1.2 dB(범위 35.9 dB). **즉 seed를 바꾸면 결과가 크게 흔들리는 도구다.** seed 고정으로 재현은 되지만, "같은 행동을 다시 하면 같은 품질"이라는 것은 seed 하나에 대한 우연한 고정일 뿐이다.
- 같은 샘플 안에서 같은 (문구, 구간)은 캐시(`sep.py:602-621`). 오디오 지문은 `AGENT_SEPCACHE_FIX=1`일 때만 키에 들어간다 → V40L에서는 **다른 오디오 상태에서도 같은 문구면 이전 분리 결과를 재사용**할 수 있다(한 라우터 호출 안에서). seqenv는 호출마다 라우터를 새로 띄우므로 행동 사이에는 이어지지 않는다.
- gain_stem 축소의 물리적 한계(`sep.py:197-199` 주석): 대상을 다 지워도 믹스 변화는 −10·log10(1−p)(p = 대상 에너지 비율)까지만. 대상 비율이 낮으면 어떤 gain을 줘도 믹스 변화가 작다 → **행동 효과의 상한이 상태(대상 에너지 비율)로 정해진다.** 이것은 "현재 상태로 결과를 예측할 수 있는가"(질문 2)에 긍정적인 구조다.
- 대체 분리기: `AGENT_SEP_MSS=1`(MelBand-RoFormer, 목소리/나머지, 결정적, 목소리+나머지=입력 정확 성립, `sep_mss.py:1-16`), `AGENT_SEP_DNR=1`(DnR 3줄기, 결정적), Hive(AudioSep, 특정 소리). 모두 GPU 서비스로 설계됐지만 C0 시험에서 CPU 프로세스 안 실행이 확인됐다(`c0_smoke_results.md`).

## 4. 생성·Read 도구 (참고)

| 도구 | 위치 | 서비스 | 결정성 | 비고 |
|---|---|---|---|---|
| generative_edit | `generative.py:299` (`auk_edit` 193) | AuK :8310 | seed 고정(`ctx.seed`=44) | 입력 > 30 s면 Read 구간으로 자르거나 거부(`generative.py:31,203-213`); pilot 139회 중 51회 무변화 |
| generate_sound | `t2a.py:116,161` | TangoFlux :8330 | seed 고정(`seed_for`, `t2a.py:110`) | 생성음을 구간 활성 RMS에 맞춘 뒤 gain_db(상대값) 적용 → dsp.mix 또는 insert(`t2a.py:144-155`). 단독 run 3.5 s |
| transcribe / detect_events / diarize / describe / analyze_music | `read.py:31-74,166` | perception :8320 | ASR·CLAP 추론 결정적(서버 GPU) | 오디오 불변. detect_events = CLAP 1 s 창/0.5 s hop(`perception_server.py:69,422`). 추정 7.5 / 5.4 / 2.1 s/호출(NNLS, 잡음 큼) |

## 5. pilot에서 실제로 쓰인 빈도 (615 trace, 1,603 도구 호출)

residual 227, generate_sound 164, separate 141, generative_edit 139, gain_stem 88, volume 36, swap 18, eq 18, cut 17, speed 13, pitch 11, mute 10, stretch_span 7, reverb 5, insert 4, normalize 3, fade 3, mix 2, reverse 2 (Read: transcribe 322, detect_events 266, diarize 68, analyze_music 39).
무변화(빈 changed_spans): separate 63, generative_edit 51, residual 13, generate_sound 9, 나머지 DSP 각 0~1.
→ **편집 호출 908회 중 759회(83.6%)가 GPU 서비스 도구(분리·생성)이고, DSP는 소수다.** DSP만으로 된 행동 공간은 "실제 과제 분포의 일부"만 덮는다는 점을 과제 3에서 고려한다.

## 6. 직접 제어 가능성 판정

| 묶음 | 라우터 없이 호출 | 결정적 | CPU만 | 지금 실행 가능 |
|---|---|---|---|---|
| DSP 16개 (volume, eq, cut, mute, fade, normalize, reverb, pitch, speed, stretch_span, repeat, reverse, move, swap, mix, insert) | 예 (numpy 함수) | 예 | 예 | **예** |
| gain_stem / residual / separate + SAM | 예 (SamClient HTTP 또는 separator 주입) | seed 고정 확률적 | 아니오 (SAM GPU) | 아니오 (:8305 꺼짐) |
| gain_stem / residual 연산 + DnR·MelBand 분리기 (CPU 프로세스 안) | 예 (`separator=` 콜러블 주입) | 예 | 예 (느림: DnR ~1 분/클립) | **예** (V40L의 SAM과 다른 분리기임을 명시해야 함) |
| generative_edit / generate_sound | 예 (HTTP) | seed 고정 | 아니오 | 아니오 |
| Read 5개 | 예 (HTTP) | 예 | 아니오 | 아니오 |
| STOP / UNDO | env 수준 | 예 | 예 | 예 |

## 7. 도구 단위 RL 설계에 주는 함의

1. 연속 인자(gain_db, 구간 경계, wet, band, factor)와 이산 선택(도구, 프리셋, 문구)은 현재 LLM이 아니라 규칙(MIN_GAIN, CALIB, span drop)이 사실상 정한다. 도구 단위 행동 공간을 정의할 여지가 있다.
2. DSP 행동은 결정적이라 **실행 잡음 = 0**이다. 따라서 질문 1(효과 > 잡음)은 DSP에서는 judge 잡음(≈9.8, seqenv)만이 문제이고, 결정적 대리지표로 보면 잡음이 0이다.
3. 분리 행동의 실행 잡음은 SAM seed 의존(잔여 범위 14.8~35.9 dB)으로 크다. 결정적 분리기(DnR/MelBand)로 바꾸면 행동 효과를 잡음 없이 잴 수 있다.
4. 보존(비편집 구간)은 DSP·분리 모두 구간 밖 비트 동일이라 구간 선택 자체가 보존 문제의 전부다.
5. 길이 변경 도구(cut, insert, speed, stretch_span, repeat) 뒤에는 preserve가 꺼진다 → **순서 의존성이 코드에 실재한다**(길이 변경 도구를 먼저 쓰면 그 뒤 모든 편집의 구간 밖 복원이 사라짐). 과제 2에서 실측한다.
