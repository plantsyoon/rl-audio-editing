# READ_TOOL_AUDIT — Read(정보 획득) 도구 감사

작성 2026-11-30 (phase3/active). 코드는 읽기만 했다(`~/aec-work` 수정 0; `find -newer`로 확인). GPU와 서비스는 쓰지 않았다. CPU 프로세스 안에서 perception 코드를 직접 import해 실측했다(`CUDA_VISIBLE_DEVICES=""` → `DEV=cpu`, `perception_server.py:39`).
근거 표기: `ps.py` = `~/aec-work/newarch/src/perception/perception_server.py`, `read.py` = `src/tools/read.py`.
산출물: `~/aecrl/phase3/active/results/cache_inventory.txt`, `results/read_effect_traces.txt`, 스크립트 `scripts/inv_cache.py`, `read_cpu_test.py`, `read_effect.py`.

## 1. 도구별 요약

| 도구 | 입력 (`read.py` 스키마) | 출력 | 관측 가능한 정보 | 백엔드 (`ps.py`) | 실행 시간: GPU 서버 기록(캐시 `seconds` 중앙값/p90) | 실행 시간: **CPU 실측**(14.0 s clip, 프로세스 안) | 편집 결정에 옮길 수 있는 정보 |
|---|---|---|---|---|---|---|---|
| detect_events | query(str), top_k(기본 10), start/end | items[{label, start, end, score}] | **질의 소리의 시간 구간**(0.5 s 격자: 1 s 창·0.5 s hop) + 상대 점수 | CLAP `laion/clap-htsat-unfused`. 창마다 (질의 − 대조문 "silence, background, nothing notable") 유사도 → 평균+표준편차를 넘는 창을 잇는다(`ps.py:444-512`). E14 재순위: 넓은 구간 버리기·병합(`ps.py:123-155`) | 0.57 s / 1.42 s (n=4,854) | 1.43 s (첫 호출 3.59 s, 모델 적재 포함) | **구간**(편집 start/end), 존재 여부(점수 하한 0.05 미만이면 "없다") |
| transcribe | granularity(word/sentence/segment), start/end | items[{label=단어/문장, start, end}], text | 말의 내용·단어/문장 시각 | whisper-large-v3-turbo(`ps.py:606-639`) | 1.53 s / 2.26 s (n=7,723) | word 7.69 s, segment 8.06 s | 말 대상 편집의 **구간**(단어·문장), 교체 문구 |
| diarize | num_speakers, start/end | items[{label=화자, start, end}] | 화자별 발화 구간 | pyannote 3.1(venv-pyannote 하위 프로세스, `ps.py:666-695`) | 6.63 s / 7.86 s (n=753) | 측정 안 함(아래 §3에서 제외 결정) | 특정 화자의 **구간** |
| describe | question, start/end | items[{label, score}](시각 없음) | 47개 고정 어휘 중 상위 5개 소리 종류(`ps.py:516-536`) | CLAP 제로샷(같은 모델) | 0.31 s / 0.84 s (n=814) | 1.59 s | 분리 도구의 description 문구(**대상 이름**). 구간 정보는 없다 |
| analyze_music | segments, start/end | items[{segment i/n, start, end, score=음량}], BPM, key | 음악 구조 경계와 구간 음량 | librosa(`ps.py:869-880`) | 0.26 s / 1.64 s (n=745) | 2.30 s | 음악 구간(intro, 가장 큰 부분) |

- **모두 오디오를 바꾸지 않는다**(라우터가 READ_TOOLS로 분리, `router.py:2229-2256`). 결과는 LLM에게 600자까지만 전달된다(`router.py:2251`).
- **CPU로 돌릴 수 있다.** 다섯 개 모두 GPU 없이 동작함을 확인했다. 서비스를 띄울 필요가 없다. diarize는 `diarize_available()=True`(CPU 파이프라인 생성 성공)였지만 실행 시간은 재지 않았다.
- **결정성**: CLAP(detect_events, describe)는 같은 오디오면 같은 결과다(두 번 호출, 동일 출력 확인). whisper는 기본 greedy 디코딩이다.

## 2. 캐시 재고 (`~/aec-work/newarch/cache/perception/`, 읽기 전용)

- 파일 2,280개(파싱 불가 2), clip 1,892개(이 중 RL-test 235, RL-dev 1,657). 18 MB.
- 형식: `<sample_id>.json` → {op: {키 md5[:16]: 결과}}. 키는 (op, **오디오 경로**, 인자)다(`ps.py:746-772`). 오디오 내용 해시는 `PERC_CACHE_KEYFIX=1`일 때만 들어간다(`ps.py:750-755`, 기본 꺼짐). 그래서 **같은 경로에 다른 오디오가 오면 옛 결과가 나올 수 있다**. 편집 뒤 같은 work 경로를 다시 Read하면 stale 결과가 생길 위험이 있다.

| op | 호출 수 | clip 수 (RL-dev) |
|---|---|---|
| transcribe | 7,723 | 1,375 (1,214) |
| detect_events | 4,854 | 1,126 (981) |
| describe | 814 | 193 (165) |
| diarize | 753 | 398 (353) |
| analyze_music | 745 | 328 (281) |

- 재사용 범위: 캐시는 **원본 clip(과 그 work 파일) 경로**에 대한 결과뿐이다. 통제 환경의 합성 혼합 오디오에는 재사용할 수 없다. 그래서 통제 환경은 같은 CLAP 코드로 CPU에서 계산하고, 오디오 내용 해시로 메모이즈한다(CONTROLLED_ENV_DESIGN §4). 캐시는 실제 오디오 쪽 분석(원본 clip의 Read 결과 분포, 실행 시간 기록)에 썼다.

## 3. 작은 점검: Read 결과가 실제로 편집 선택을 바꾸나?

seqenv pilot trace 615개(V40L 라우터, RL-dev)에서, 성공한 편집 호출 826개의 start/end가 앞선 Read 결과 경계와 0.06 s 안에서 일치하는지 봤다(`results/read_effect_traces.txt`).

| 편집 구간의 출처 | 호출 수 | 비율 |
|---|---|---|
| 전역(구간 없음) | 547 | 66.2% |
| Read 결과 경계와 일치 | 99 | 12.0% (detect_events 51, transcribe 34, diarize 12, analyze_music 2) |
| 그 밖(지시문에 적힌 시각, 병합·여유를 준 구간 등) | 180 | 21.8% |

- 도구별로 보면 detect_events는 residual 26건, generate_sound 17건, mute 4건의 구간을 정했다. transcribe는 volume 11건, mute 5건, swap 5건의 구간을 정했다. **describe와 analyze_music이 편집 인자에 쓰인 경우는 analyze_music 2건뿐이다**(describe는 구간이 없어 이 방법으로는 0건; V40L은 `AGENT_DROP_DESCRIBE=1`로 describe를 아예 목록에서 뺀다).
- 지금 시스템에서 Read는 대부분의 편집에 영향을 주지 않는다(2/3가 전역 편집). 영향을 줄 때는 **구간**으로만 준다. Phase 2 파일럿(C5)에서 구간 정확도가 대리 R에 크게 작용했다(정확 구간 8.5 vs ±0.3 s −1.8 vs 전역 −9.9). 따라서 구간 정보가 편집 품질을 좌우할 수 있다.

## 4. 통제 환경에 남길 Read 도구 (결정)

| 도구 | 결정 | 이유 |
|---|---|---|
| detect_events(query = 지시 대상) | **유지(주 Read 행동)** | 편집 구간을 직접 정한다. CPU 1.4 s. 결정적이고 메모이즈할 수 있다 |
| describe | **유지(쓸모없을 수도 있는 Read)** | 구간을 주지 않는다. 대상의 존재와 종류 단서만 준다. 행동을 바꾸지 않는 Read를 정책이 피하는지(선택적 획득, G2) 시험하는 대조로 둔다 |
| transcribe | 제외 | 통제 환경의 대상은 비언어 소리라서 단어 시각이 편집 구간을 바꾸지 않는다. CPU 8 s로 가장 비싸다. 말 대상 과제를 추가할 때 다시 넣는다 |
| diarize | 제외 | 화자 과제가 없다. 하위 프로세스 pyannote라 무겁다 |
| analyze_music | 제외 | 실제 trace에서 편집 인자에 쓰인 것이 826건 중 2건이다 |

실제 Read 도구(같은 코드, 같은 모델, 같은 창·임계값)를 CPU에서 쓴다. 근거 없는 "가짜 Read"는 쓰지 않는다. 통제 환경의 Read 관측은 **오디오에서만** 계산하고 정답(GT)은 보지 않는다.
