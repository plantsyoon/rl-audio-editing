# INFORMATION_VALUE_RESULTS — 실험 A: Read(정보 획득)의 가치 (E1, RQ1)

통제 환경, test 240(새 배경 + 새 음원 그룹), FREEZE 뒤 1회 평가(`FREEZE.json` sha256 e3680ae4…d264). J = Q − λ·비용(dB), H = 4, λ = 1. CI는 배경 그룹 80개 cluster bootstrap 10,000회다. **모든 수치는 정답 기반 신호 지표다(IF/CR/EMR 아님; judge 채점 없음).**

## 1. No / Always / Adaptive Read

| 정책 (val로 선택) | test J | Q | 비용(s) | Read/에피소드 | 편집/에피소드 | 과제별 J (remove / lower / compound / absent) |
|---|---|---|---|---|---|---|
| No-Read 최선: STOP (B1, train에서 고름) | 0.000 | 0.000 | 0.00 | 0 | 0 | 0 / 0 / 0 / 0 |
| No-Read RL (REINFORCE, Read 행동 금지, 5 seeds) | 0.616 | 0.620 | 0.004 | 0 | 0.43 | 0.56 / −0.69 / 3.88 / −3.09 |
| Always-Read (B2 = DETECT 뒤 상위 3개, τ 0.12) | −2.541 | −0.750 | 1.79 | 1.24 | 1.57 | 0.46 / −0.46 / −1.47 / **−19.87** |
| Always-Read + describe (B3) | −4.559 | — | — | 2.24 | — | — |
| Adaptive 최선 (REINFORCE, Read 허용, 5 seeds) | 0.796 | 0.800 | 0.005 | **0.00** | 0.48 | 0.85 / −0.42 / 4.08 / −3.49 |
| 신탁 O1 (정답 미래, 배포 불가) | 6.644 | — | — | 0.05 | — | — |

## 2. 사전 등록 게이트

- **G1 정보 가치: 실패.**
  - 관측 이득 = REINFORCE(Read 허용) − REINFORCE(Read 금지) = **+0.18 dB [0.00, 0.38]**, d_z 0.13, Holm p 0.098. 기준 ≥ +1.0을 크게 밑돈다.
  - 그리고 Read 허용 REINFORCE는 test에서 **Read를 한 번도 쓰지 않았다**(Read 비율 0.00). 0.18 dB 차이는 정보를 써서 생긴 것이 아니다. 같은 알고리즘의 행동 공간·학습 경로가 달라 생긴 차이다(seed 간 sd ≈ 0.2와 같은 크기).
- **G2 선택적 획득: 수치 통과(+3.34 dB [2.16, 4.51], Holm p < 0.001).** 그러나 해석에 주의해야 한다. 이 이득은 "적응적으로 **읽어서**"가 아니라 "**읽지 않아서**" 생긴다. Always-Read가 absent 과제에서 −19.9 dB로 무너지기 때문이다.
  - CLAP detect_events는 임계가 상대값(mean + std)이라 대상이 없어도 구간을 낸다(`ps.py:444-512`).
  - 그 구간을 편집하면 배경이 지워진다.

## 3. 해석 (RQ1: 적응형 정보 획득이 오디오 편집에 유용한가?)

- **이 통제 환경에서는 유용하지 않았다.** 학습된 정책도 신탁도 거의 읽지 않는다(신탁 Read 0.05회/에피소드, λ = 0.25에서도 0.16회).
- 이유 세 가지(측정으로 확인):
  1. Read 관측(CLAP 1 s 창)의 구간 정밀도가 0.5 s 격자다. 원본 RMS(관측에 있는 에너지 특징)만으로도 큰 대상의 위치를 대체로 맞힌다. 실제로 No-Read RL이 STOP보다 +0.62 dB 낫다.
  2. detect_events는 "없음"을 잘 말하지 못한다(상대 임계). 그래서 읽은 뒤 편집하면 absent 과제를 망친다.
  3. 비용이 크다. DETECT 1.43 s × λ 1 = 1.43 dB인데, 편집 품질 이득이 평균 1 dB 미만이다.
- Read 정보 특징만 지운 REINFORCE(제거 실험 i)는 0.541이다. Read 허용판(0.796)과의 차이도 정보 사용이 아니다(Read 0회). seed 변동이다.
- 이 결론은 **이 Read 도구(CLAP 창 검출)와 이 편집 도구(구간 이득)**에 대한 것이다. 더 정확한 검출기나 분리 기반 편집이 있으면 결론이 달라질 수 있다(측정하지 않았다).

## 4. 실제 오디오 (따로)

사전 등록 §6대로 **판정 불가(judge 필요)**다. 실제 RL-dev 오디오에는 정답이 없다. CPU 대리지표는 Phase 2에서 IF와의 clip 안 ρ가 0.15–0.27로 타당하지 않았다. judge는 쓰지 않았다(GPU 금지, NO_GPU_LAUNCH 존재).

근거 파일: `results/FINAL_ANALYSIS.json`, `results/final/*.jsonl`, `results/oracle/part*_test.jsonl`, 그림 `results/figs/test_compare.png`.
