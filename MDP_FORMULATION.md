# MDP 정식화(MDP Formulation) — 비용 인지형 편집 조건 연쇄(Cost-aware Editing Cascade) v2

> **읽기 전에 (2026-12-07 덧붙임).** 이 문서는 실험 전에 쓴 정식화·사전 지정 계획이다. 'H+n'은 계획 시점 기준의 작업 시각 표기다. 계획 본문(§6 사전 지정 비교 P1·P2 포함)은 바꾸지 않았다. 계획 단계에서 '확인한다'고 적은 항목의 결과는 해당 줄 아래 **[확인 결과]**로 덧붙였다. 최종 결과는 `README.md`, 덱, `aecrl/runs/final/FINAL_TEST.md`에 있다.

표기는 강의자료를 따른다. MDP $`(S,A,P,R,\gamma)`$ [01 p.29, p.32], 리턴 $`R(\tau)=\sum_t r_t`$ [01 p.43], 가치·Q 함수 [01 p.47, p.52], 벨만 방정식 [02 p.7, p.11, p.13, p.16].
데이터 근거는 `INITIAL_AUDIT.md`에 있다. v1과 달라진 점은 맨 끝 §11 변경 이력에 정리했다.

**문서 우선순위**: 이 문서(v2)가 `docs/background/THEORY_NOTES.md`, `INITIAL_AUDIT.md`의 해당 문장보다 우선한다. 특히 THEORY_NOTES B2(γ를 val에서 고름), B3·B10(보고 지표는 micro이고 보상은 통과 개수)은 이 문서의 §4(γ=1 고정, macro 분해 보상)로 대체된다.

---

## 0. 문제 한 문장

clip $`i`$ 하나(지시문 + 입력 오디오)가 주어진다. 에이전트는 미리 만들어 둔 편집 조건(완성된 LLM 도구 에이전트 설정이 **로그에 남긴 출력**) 중 어느 것을 열어 볼지 하나씩 정한다. 열어 본 결과의 trace 요약을 보고 언제 멈출지, 어떤 출력(또는 원본 그대로인 identity)을 제출할지 정한다. 보상은 제출한 출력의 공식 judge 점수(sample macro와 정확히 일치하도록 분해한 값)에서 실행 비용을 뺀 값이다.

차용한 기존 연구(출처 명시):
- FrugalGPT/LLM cascade(Chen et al. 2023, arXiv 2305.05176): 멈추거나 다음 모델을 호출
- OTC(arXiv 2504.14870): 도구 호출 페널티
- Router-R1(arXiv 2506.09033): 보상의 비용 항
- RouteLLM(arXiv 2406.18665): 비용–품질 Pareto 곡선
- LinUCB(Li et al. 2010)
- Fitted Q Iteration(Ernst et al. 2005): DP plug-in 기준선

**정직한 기대치**: 배포 가능 arm 사이 headroom은 같은 설정을 반복 실행했을 때의 분산과 거의 같은 크기다(§10). 그래서 이 정식화는 먼저 **판단 실험 G0**(§7.1)을 통과해야 순차 MDP를 주 문제로 유지한다. 통과하지 못하면 축소안으로 가고 음성 결과로 보고한다.

## 1. 집합과 데이터

- clip 집합 $`\mathcal{I}`$. 분할은 §6에서 정한다.
- arm 집합 $`\mathcal{K}=\{1,\dots,K\}`$와 무편집 $`0`$(identity).
- **arm의 정의: 로그에 남은 출력 실현값(logged realization).** "그 설정을 다시 실행하면 나올 출력"이 아니다. 재실행 분산은 §10과 X7에서 따로 다룬다.
- **주 실험 arm $`\mathcal{K}_{dep}`$ = {E15, E12, E13}**, $`K=3`$, $`|\mathcal A|=7`$.
  - E13은 AuK 캐시가 오염된 run이다. logged realization으로는 유효하지만 재현 가능한 설정은 아니다. 표에 †로 표기한다.
  - 강건성 확인으로 E13을 뺀 $`\mathcal K=\{\text{E15},\text{E12}\}`$($`K=2`$)도 돌린다.
- **E10은 메타를 쓰는 조건으로 확정했다.**
  - E10_1686 trace의 최상위 `modality`가 metadata와 1,686/1,686 일치한다. E15는 0/1,686이다.
  - E10 trace에는 `classifier`, `instruction_augmented` 필드가 없다.
  - 그래서 $`\mathcal K_{dep}`$에서 빼고 $`\mathcal K_{ext}`$로 옮긴다.
- 확장 실험 $`\mathcal{K}_{ext}=\mathcal{K}_{dep}\cup`$ {E10, E10b, E5b, E5bR, E5bR2}, $`K\le 8`$. 배포 불가 참고 결과로만 표기한다.
  - E5b×3(E5b, E5bR, E5bR2)은 같은 설정을 다시 샘플한(resample) arm이다. "재샘플 연쇄"의 가장 깨끗한 예다.
- 제외: E6oracle(rubric 누설), E6lite(trace 없음, 출처 불명).
- 각 $`(i,k)`$에서 로그로 얻는 값:
  - 점수. rubric $`r`$별 judge 3표 $`v^{(1..3)}_{ikr}\in\{0,1\}`$, 공식 다수결 $`\mathrm{maj}_{ikr}`$, 3표 평균 $`\mathrm{soft}_{ikr}`$.
  - 카테고리 점수 $`\mathrm{IF}_{ik},\mathrm{CR}_{ik}\in[0,1]`$(통과 rubric 비율), 또는 해당 카테고리 rubric이 없으면 **NaN**.
  - $`\mathrm{EM}_{ik}\in\{0,1\}`$. `has_prediction=False`는 별도 플래그로 둔다.
  - 비용 $`c_{ik}`$(§4.2), 관측 특징 $`\phi_{ik}`$(§2.2).
- identity의 단일 원천은 `~/aec/outputs/identity_baseline`의 per_sample이다. 같은 1,686 rubric 집합에 맞춰 다시 정렬한다. $`c_{i0}=0`$이고 $`\phi_{i0}`$는 없다.

## 2. 상태(State)

```math
s_t=\big(x_i,\; m_t,\; \Phi_t,\; C_t,\; b_t\big)
```

| 구성 | 정의 | 차원(예) |
|---|---|---:|
| $`x_i`$ 지시문 문맥 | TF-IDF(1–2gram, 바깥 fold의 학습부에만 fit) → TruncatedSVD **32차원**(민감도 16/64), 지시문 길이, 입력 오디오 수, 턴 수, 분류기 예측(operation one-hot, 예측 modality, needs_span, read_tool). 분류기 특징은 출처 확인(§2.1) 뒤에만 쓴다 | ≈ 55 |
| $`m_t\in\{0,1\}^K`$ | 지금까지 실행한 arm 표시 | K |
| $`\Phi_t=[m_{t,k}\,\phi_{ik}]_{k=1}^{K}`$ | 실행한 arm의 trace 요약(미실행은 0) | $`K\cdot d_\phi`$ |
| $`C_t=\sum_k m_{t,k}c_{ik}`$ | 누적 비용(분, §4.2) | 1 |
| $`b_t=B-\lVert m_t\rVert_1`$ | 남은 실행 예산 | 1 |

$`b_t`$와 $`C_t`$의 지위: 한 실험 안에서 $`B`$가 고정이면 $`b_t`$는 $`m_t`$의 함수라 정보가 중복된다. $`C_t`$도 $`\Phi_t`$ 안의 도구 횟수로 결정된다. **둘 다 편의 특징(convenience feature)이다.** $`b_t`$가 꼭 필요한 경우는 $`B`$를 바꿔 가며 정책 하나로 일반화할 때뿐이다. 이 연구는 $`B`$마다 따로 학습한다.

### 2.1 누설 금지
- 메타(complexity / modality / granularity / operations)는 비공개 test에 오지 않는다. 그래서 state에 넣지 않고 층화 분할과 결과 분해에만 쓴다.
- 금지 열(블랙리스트)은 열 이름 화이트리스트로 assert한다:
  - trace 최상위 `modality`
  - `e10`, `e10b.*`
  - `instruction_augmented`
  - `forced_*`
  - 점수·rubric·judge 출력 전부
- 분류기 특징은 **E15 trace의 `classifier` 필드에서만** 가져온다.
  - E15의 `e10b.decision_source`는 1,678건이 '예측표'이고 `pred_hit`=1090이다. 즉 출력이 미리 만든 표(classifier_table.json류)에서 나온다.
  - H+6에 이 표가 무엇으로 만들어졌는지 확인한다. 2,000개 전체, 메타 라벨, 정답으로 만들었거나 보정했다면 $`x_i`$에서 분류기 특징을 빼고 텍스트 특징만 쓴다.
  - **[확인 결과, 2026-12-07 덧붙임]** 확인함(`aecrl/data/build_report.md`). 예측표는 gpt-oss-20b에 지시문과 입력 오디오 수만 넣은 zero-shot 호출(`e9_llm.py`)로 만들어졌고 정답 라벨은 들어가지 않는다. 다만 시스템 프롬프트는 개발자가 정답과 비교해 고쳤다. 그래서 분류기 특징을 썼고, 이 점을 한계로 적었다. 분류기 특징을 빼도 REINFORCE는 E15보다 높았다(덱 44장·A12).
- 분류기·라우터 LLM을 한 번 호출해 $`x_i`$를 만드는 비용은 $`x`$를 쓰는 모든 정책에 공통인 상수다. 그래서 최적 정책은 바뀌지 않는다. 다만 "항상 identity"는 이 비용이 0이라는 점을 비용 표 각주에 적는다.

### 2.2 arm 실행 후 관측 특징 $`\phi_{ik}`$
trace에서 배포 시에도 얻을 수 있는 값만 쓴다.
- 호출 수: `n_tool_calls`, `n_read_calls`, `n_sep_calls`, `n_auk_calls`, LLM 단계 수
- 실패·제약 표시: `fallback_used`, `budget_hit`, `error`, `|failure_kinds|`, `alternates_used`, `gate_block`
- stage 수: `no_tool_call`, `llm_loop_error`, `llm_text_stop`
- 편집 도구: 편집 도구 수, 첫/마지막 편집 도구 계열 one-hot(generative / separate·residual·gain_stem / DSP / TTA / 없음)
- 출력 범위: `changed_spans`의 총 길이와 개수, preserve 적용 여부

$`d_\phi\approx 22`$다. wall_seconds는 비용 모형과 겹치고 캐시 상태에 좌우되므로 $`\phi`$에서 뺀다. 민감도 분석에서만 넣는다.

### 2.3 마르코프 성질 — 성립 조건을 한정한다
- 이 MDP는 **유한 지평 이력 MDP(finite-horizon history MDP)**다 [01 p.29, p.42]. 상태 $`s_t`$는 관측 이력 $`(x_i,\{(k,\phi_{ik})\}_{k\in S_t})`$ 그 자체를 집합으로 쓴 것이다.
- 전이 $`P(\phi_{ik}\mid s,\mathrm{CALL}_k)`$는 학습 분포 위에서만 정의되는 **경험적 커널**이다. 시뮬레이터에서는 clip $`i`$를 고정하면 결정적이고, 에이전트가 $`i`$를 모르기 때문에 확률적으로 보인다.
- 필요한 가정 두 가지(보고서 §2.3에 그대로 적는다):
  - (A1) **순서 무관성.** 보상과 관측은 실행한 arm의 **집합**에만 의존한다. 이것은 로그 행렬 시뮬레이터에서만 성립한다. 실제 배포에서는 perception·SAM 캐시를 공유하므로 비용이 순서에 의존하고, 가산적이지 않다(§4.2).
  - (A2) **숨은 품질에 대한 belief-MDP 해석.** 집합형 이력이 belief의 충분 통계량이 되려면 시뮬레이터의 결정성만 있으면 된다. 다만 "arm끼리 독립인 신호"라는 해석은 하지 않는다. 같은 라우터 계열이라 clip별 J 상관이 0.41~0.60이기 때문이다. 이 상관이 오히려 CALL의 정보 가치(다른 arm에 대한 예측)의 원천이다.

## 3. 행동(Action)과 행동 마스크(action mask)

```math
\mathcal{A}=\{\mathrm{CALL}_k\}_{k=1}^{K}\;\cup\;\{\mathrm{SUBMIT}_j\}_{j=0}^{K},\qquad |\mathcal{A}|=2K+1\ (\text{주 실험 }7)
```

유효 행동 마스크 $`\mathbb{1}[a\in\mathcal{A}(s_t)]`$:
- $`\mathrm{CALL}_k`$: $`m_{t,k}=0`$이고 $`b_t>0`$일 때만 유효하다.
- $`\mathrm{SUBMIT}_0`$(identity): 항상 유효하다.
- $`\mathrm{SUBMIT}_j`$ ($`j\ge1`$): $`m_{t,j}=1`$일 때만 유효하다. 실행한 출력만 제출할 수 있다.

같은 마스크를 정책 확률, PPO 비율, DQN 타깃의 max, CQL logsumexp, 엔트로피에 똑같이 적용한다.

```math
\pi_\theta(a\mid s)=\frac{\mathbb{1}[a\in\mathcal{A}(s)]\,e^{z_\theta(s)_a}}{\sum_{b}\mathbb{1}[b\in\mathcal{A}(s)]\,e^{z_\theta(s)_b}},\qquad \max_{a'}Q(s',a')\;\to\;\max_{a'\in\mathcal{A}(s')}Q(s',a').
```

엔트로피 상한은 상태마다 $`\ln|\mathcal{A}(s)|`$로 다르다. 그래서 정규화 엔트로피 $`H(\pi(\cdot|s))/\ln|\mathcal A(s)|`$를 기록한다 [10 p.24].

## 4. 전이(Transition)·보상(Reward)·종료(Termination)

에피소드 시작: $`i\sim\mathrm{Unif}(\mathcal{I}_{split})`$, $`s_0=(x_i,\mathbf{0},\mathbf{0},0,B)`$.

| 행동 | 다음 상태 | 즉시 보상 | 종료 |
|---|---|---|---|
| $`\mathrm{CALL}_k`$ | $`m_k\!\leftarrow\!1`$, $`\phi_{ik}`$ 공개, $`C\!\mathrel{+}=c_{ik}`$, $`b\!\mathrel{-}=1`$ | $`r_t=-\mu\,c_{ik}`$ | 아니오 |
| $`\mathrm{SUBMIT}_j`$ | 종료 상태 | $`r_t=R_{ij}`$ | terminated |

### 4.1 제출 보상 — 공식 지표와 정확히 일치하는 분해
주 지표는 **공식 `eval.score`의 sample macro 하나**로 정한다. 정의는 이렇다. IF macro는 IF rubric이 있는 clip들에 대한 clip별 IF 비율의 평균이고, CR macro도 같은 방식이다.

```math
J=\tfrac12\,\overline{\mathrm{IF}}^{\,macro}+\tfrac12\,\overline{\mathrm{CR}}^{\,macro}\quad(\times100)
```

어떤 clip 집합 $`\mathcal I'`$(크기 $`N`$)에서 IF가 있는 clip 수를 $`N_{IF}`$, CR이 있는 clip 수를 $`N_{CR}`$라 하자. clip별 보상을 다음처럼 정한다.

```math
R_{ij}=w\cdot\frac{N}{N_{IF}}\,\mathbb 1[\mathrm{IF}_{ij}\ne\mathrm{NaN}]\,\mathrm{IF}_{ij}+(1-w)\cdot\frac{N}{N_{CR}}\,\mathbb 1[\mathrm{CR}_{ij}\ne\mathrm{NaN}]\,\mathrm{CR}_{ij}+\beta\,\mathrm{EM}_{ij}
```

그러면 $`\frac1N\sum_{i\in\mathcal I'}R_{ij}=w\,\overline{\mathrm{IF}}_j+(1-w)\,\overline{\mathrm{CR}}_j+\beta\,\mathrm{EMR}_j`$가 **정확히** 성립한다. 정책 목적이 보고 지표와 같아진다.

- v1의 두 방식은 모두 버린다. "결측을 0으로"(`matrix_v2.py` 38~42행. 행렬 평균이 E15 J 61.85, identity 59.80으로 공식값과 어긋남)와 "결측 항을 빼고 다른 항 가중치를 1로"(clip 평균이 macro J와 다름)다.
- $`N/N_{IF}`$와 $`N/N_{CR}`$는 **학습에 쓰는 fold의 값**으로 계산한 상수다. 평가에서는 정책이 고른 출력으로 공식 macro를 직접 계산하므로 이 상수가 필요 없다.
- 결측 clip 수(IF 없음, CR 없음, `has_prediction=False`)는 arm별로 보고서에 적는다.
- **학습 보상과 평가 보상을 나눈다(test 전에 고정).**
  - 학습: rubric별 3표 평균(soft)으로 만든 $`\mathrm{IF}^{soft},\mathrm{CR}^{soft}`$를 쓴다. 분산이 작아져 잡음 암기를 줄인다.
  - 평가: 공식 다수결 점수를 쓴다.
  - soft 보상을 쓰는 것은 공식 목적의 대리(proxy) 최적화다. 이 점을 한계로 명시한다.
- 주 설정은 $`w=0.5,\ \beta=0`$이다. 민감도 분석은 $`(w,\beta)\in\{(0.7,0),(0.5,0.5)\}`$다. 보상 가중치는 **목적의 정의**이므로 튜닝하지 않고 세 설정을 모두 보고한다.
- 보상 상한(DDQN 과대추정 진단용): $`R_{\max}=w\,N/N_{IF}+(1-w)\,N/N_{CR}+\beta`$. v1의 $`1+\beta`$는 틀렸다.

### 4.2 비용 모형
- **주 비용은 도구 횟수 기반의 결정적 모형**이다.
  ```math
  c_{ik}=\frac{1}{60}\sum_{u\in\text{tools}\cup\{\text{llm}\}} n_{u,ik}\,\bar t_u
  ```
  - $`\bar t_u`$는 도구 $`u`$의 **캐시 미적중(`cache_hits=0`) 호출 시간 중앙값**이다. RL-dev 학습부의 trace timing으로 추정한다(예: SAM 약 29.9 s, DSP 약 6.7 s).
  - 이렇게 하면 wall_seconds의 캐시 적중·공유 GPU 부하·E13 캐시 오염으로 생기는 과소추정과 들쭉날쭉함을 피한다(400표본 평균 E15 18.7 s, E12 22.4 s, E13 18.2 s).
- wall_seconds/60 기반 비용은 민감도 분석으로만 쓴다.
- 비용은 가산적이라고 가정한다. 실제 연쇄에서는 캐시 공유 때문에 준가산적(subadditive)이므로 시뮬레이터 비용은 **상한**이다. 한계로 명시한다.

### 4.3 할인·종료·리턴
- 할인율 $`\gamma=1`$로 고정한다(튜닝하지 않음). 지평이 $`H\le B+1\le K+1`$로 유한한 에피소드형 과제이고 [01 p.42], 보상이 끝에 몰려 있다. 그래서 $`\gamma<1`$은 숨은 길이 페널티가 된다. 비용은 $`\mu`$로 명시한다.
- 예산을 다 쓰면 마스크가 CALL을 막아 SUBMIT만 남는다. 그래서 모든 에피소드는 **terminated**로 끝나고 truncated는 없다. 타깃은 $`y=r+\gamma(1-d)V(s')`$이고, $`d=1`$이면 $`y=r`$이다 [10 p.7, 06 p.15].
- 리턴: $`G_0=\sum_{t=0}^{T-1}r_t=R_{ij^\pi}-\mu\sum_{k:m_{T,k}=1}c_{ik}`$.
- 중간 보상 형성은 쓰지 않는다. 쓴다면 잠재 기반 $`F=\Phi(s')-\Phi(s)`$에 **$`\Phi(\text{terminal})=0`$(또는 상수)**을 둘 때만 $`\gamma=1`$ 유한 지평에서 최적 정책이 보존된다 [10 p.15].

### 4.4 목적 함수와 μ 격자
```math
J_\mu(\pi)=\mathbb{E}_{i\sim\mathcal{I}}\,\mathbb{E}_{\tau\sim\pi}\Big[R_{i,j_\tau}-\mu\,C_T(\tau)\Big].
```

- **손익분기점** $`\mu^*=(J_{E15}-J_{id})/\bar c_{E15}`$.
  - wall 비용 기준 추정은 $`2.03\text{ J점}/0.31\text{분}\approx0.066`$/분이다.
  - 주 비용 모형(§4.2)으로 H+6에 RL-dev에서 한 번 계산하고 `config/mu_star.json`에 동결한다. *(주석 2026-12-07: 실제 동결 파일은 `aecrl/data/mu_star.json`이다.)*
  - **[확인 결과, 2026-12-07 덧붙임]** 2026-11-27 RL-dev에서 계산해 `aecrl/data/mu_star.json`에 동결했다. μ* = 0.10186/분.
- μ 격자는 $`\{0,0.1,0.25,0.5,0.75,1.0,1.5\}\times\mu^*`$다.
  - v1의 {0,…,0.1} 격자는 0.05부터 "항상 identity"가 거의 최적이 되어 곡선의 오른쪽 절반이 자명해졌다.
  - $`\mu\gtrsim\mu^*`$에서 identity가 최적이 되는 것은 **자명한 끝점**이다. 그림에 그렇게 표기한다.

## 5. 벨만 방정식, 정보의 가치, 특수 경우

최적 Q [02 p.16], $`\gamma=1`$:

```math
Q^*(s,\mathrm{SUBMIT}_j)=\mathbb{E}[R_{ij}\mid s],\qquad Q^*(s,\mathrm{CALL}_k)=-\mu\,\mathbb{E}[c_{ik}\mid s]+\mathbb{E}\Big[\max_{a'\in\mathcal{A}(s')}Q^*(s',a')\;\Big|\;s,\mathrm{CALL}_k\Big].
```

**정보의 가치(value of information, VOI)**:

```math
\mathrm{VOI}_k(s)=\mathbb E\big[\max_{a'}Q^*(s',a')\mid s,\mathrm{CALL}_k\big]-\max_{a\in\mathcal A(s),a\ne\mathrm{CALL}}Q^*(s,a)\ \ge 0.
```

CALL은 $`\mathrm{VOI}_k(s)>\mu\,\mathbb E[c_{ik}|s]`$일 때만 가치가 있다. VOI는 두 부분으로 나뉜다.
- (i) 선택지 확장: 실행한 출력을 제출할 수 있게 된다.
- (ii) 정보: $`\phi_{ik}`$가 $`R_{ik}`$나 다른 arm의 $`R_{ik'}`$에 대한 예측을 바꾼다.

$`\phi`$에 증분 예측력이 없으면 (ii)가 0이다. 그러면 $`Q^*(s,\mathrm{CALL}_k)`$는 $`x`$만의 함수가 되고, 최적 정책은 "$`x`$로 미리 정한 고정 집합 실행 후 사전 기대값 최대 제출"로 퇴화한다. 순차 구조가 의미를 가지는지는 G0(§7.1)에서 **측정**한다.

| 특수 경우 | 의미 | 비고 |
|---|---|---|
| $`B=0`$ | 항상 identity | 비용 0 |
| $`\mu=0`$, $`B=K`$ | 다 실행한 뒤 고르기. 최적 정책이 자명하게 "전부 실행"이 되어 **Track B = Track A(1단계 contextual bandit)** | 순차성은 $`\mu>0`$에서만 의미가 있다 |
| $`B=1`$, $`\mathcal{K}=\{\text{E15}\}`$, E15 실행 후 되돌리기 | **사후 게이트(post-hoc gate)**. 품질만 바꾸고 비용 절감은 0이다(실행 비용은 이미 들었다) | rule cascade가 여기에 속한다 |
| $`s_0`$에서 $`\mathrm{SUBMIT}_0`$ 선택 | **사전 정지(0단계 정지)**. 비용을 실제로 줄이는 유일한 경로다. 사실상 $`x`$만 보는 지도 분류 문제다 | 이전 train→val 최대 +0.86 J |
| $`\phi`$를 안 보고 첫 CALL 하나만 고름 | 사전 라우팅(route-then-run) | 메타 선택 결과 −3.6~+0.9 J |

### 5.1 1단계 contextual bandit 하위 문제 (Track A)
- 문맥 $`\tilde x_i=[x_i,\phi_{i1},\dots,\phi_{iK}]`$, 팔 $`j\in\{0,\dots,K\}`$, 보상 $`R_{ij}`$ [05 p.38].
- 두 버전을 모두 보고한다.
  - full-info: 모든 팔의 보상을 공개한다. 같은 특징의 ridge와 같은 정보다.
  - bandit feedback replay: 고른 팔의 보상만 공개한다. 탐험 비용을 정량화하려는 목적이다. 같은 clip을 여러 epoch 재사용하므로 i.i.d. 가정이 깨진다는 점을 명시한다.
- **주 후회(regret)**는 비교 정책 $`\pi^{ref}`$ 대비로 정의한다. $`\pi^{ref}`$는 RL-dev 학습부에서 최선인 단일 팔, 그리고 DP plug-in 정책이다.
  ```math
  \mathrm{Reg}(T)=\sum_t\big(R_{i_t,\pi^{ref}(i_t)}-R_{i_t,j_t}\big)\ \ [05\ p.5]
  ```
- 사후 최선 $`j^*`$ 대비 후회는 잡음 때문에 선형으로 자라므로 보조로만 둔다.

### 5.2 정확한 해: 부분집합 DP plug-in (fitted Q iteration)
$`K=3`$이면 도달 가능한 실행 집합 $`S\subseteq\mathcal K`$는 8개이고 지평은 4 이하다. 그래서 학습된 회귀기 위에서 역방향 귀납(backward induction)으로 정확히 풀 수 있다. 이는 학습된 모형 위에서 가치 반복을 하는 것이다 [02 p.23]. 오프라인 관점에서 보면 FQI다(Ernst et al. 2005).
1. $`|S|`$가 큰 것부터 처리한다. 각 $`S`$와 $`j\in S\cup\{0\}`$에 대해 $`\hat Q_S(x,\Phi_S,\mathrm{SUBMIT}_j)=g_{S,j}(x,\Phi_S)\approx\mathbb E[R_{ij}^{soft}|x,\Phi_S]`$를 적합한다.
2. $`\hat V_S=\max_{a\in\mathcal A(s)}\hat Q_S`$. CALL은 $`|S|<B`$일 때만 후보에 넣는다.
3. $`k\notin S`$에 대해 $`\hat Q_S(\cdot,\mathrm{CALL}_k)=h_{S,k}(x,\Phi_S)`$를 적합한다. 타깃은 $`-\mu c_{ik}+\hat V_{S\cup k}(x_i,\Phi_{S\cup k})`$다.
4. 타깃은 **학습부 안의 out-of-fold 예측**으로 만든다(cross-fitting). in-sample max의 낙관 편향을 막기 위해서다.
5. 회귀기는 ridge와 소형 GBM 두 종을 쓴다.

이것이 같은 특징을 쓰는 가장 강한 비RL 비교군이다. 주 가설은 "PPO/DDQN ≈ DP plug-in(동등)"으로 미리 정한다(§10).

## 6. 데이터 분할(고정, seed 20261127)

- 대상은 eval1686(v2 행렬 1,686 clip)이다.
- **newarch test500과 겹치는 53개는 모든 분할에서 뺀다.** 비용은 미미하다. 남는 것은 1,633개다.
- **RL-test(봉인) 300**: v2 train_eval에서 complexity × modality로 층화해 뽑는다. 확인용으로 1회만 쓴다.
- **RL-dev ≈ 1,333** = v2 val 200 + 나머지 train_eval. 정확한 수는 H+6에 확정한다. 주 비교는 RL-dev 위의 **nested 5-fold CV**로 한다.
  - **[확인 결과, 2026-12-07 덧붙임]** 확정 수: RL-dev 1,347 / RL-test 300(`aecrl/data/splits_report.md`). 전처리를 inner_val 포함 outer_train에 맞춰 엄밀한 nested CV는 아니다(덱 5장).
  - 바깥 5-fold: 층화. 각 fold의 out-of-fold(OOF) 점수를 모아 1,333개 전체 OOF 성능을 만든다. SE는 약 0.54 J, 80% 검정력 MDE는 약 1.5 J다.
  - 안쪽 선택: 바깥 학습부(≈1,066)를 80/20으로 한 번 나눈다. inner-val(≈213)로 하이퍼파라미터 선택과 조기 종료를 한다. 계산량 때문에 안쪽은 전체 CV가 아니라 단일 holdout이다(한계로 명시).
  - 텍스트 벡터화, 특징 표준화, 비용 단가, $`N/N_{IF}`$ 상수는 **바깥 학습부에서만** 적합한다.
- RL-test 절차:
  - (1) HP 격자·선택 규칙·주 비교를 `FREEZE.json`에 동결한다.
  - (2) 같은 선택 규칙을 RL-dev 전체에 적용한다(80/20 inner).
  - (3) seed 5개를 학습한다.
  - (4) RL-test를 1회 평가한다.
  - n=300의 MDE는 약 3.2 J라서 "차이 없음"이 예상된다. 이 점을 미리 적어 두며, test는 확인용이다.
- 한계(보고서에 명시):
  - (a) arm 자체가 과거 챌린지 개발 중 v2 val/train을 본 산물이다(E3~E5bt0 val 조건).
  - (b) **E15는 1,686 전체(RL-test 포함) 결과를 보고 E10에서 골라낸 조건이다.** 그래서 E15 기준선은 winner's curse로 부풀려져 있고, 비교는 RL에 불리한 방향으로 기운다.

## 7. 평가 정의

- 주 지표:
  - $`J`$(공식 sample macro, 다수결, ×100)
  - 순 목적 $`J_\mu`$
  - 평균 비용(분/clip, §4.2 모형)
  - 평균 arm 실행 수, 평균 도구 호출 수
- 보조 지표:
  - rubric micro IF·CR(보조 열로만)
  - EMR
  - identity 제출률, 사전 정지율
  - arm 선택 분포, 정규화 엔트로피
- **기준선 수치는 모든 표에서 macro로 통일한다**: E15 IF 40.56 / CR 83.56(J 62.06), identity 26.09 / 93.97(J 60.03). micro(E15 41.89 / 84.49, identity 27.25 / 94.09)는 보조 열에만 둔다. 문서에 있던 identity 26.80은 출처를 H+6에 확인하고, 확인되지 않으면 폐기한다.
  - **[확인 결과, 2026-12-07 덧붙임]** 26.80은 2,000 clip 전체의 값이라 eval1686 부분집합(26.09)과 집합이 달라 쓰지 않았다(`aecrl/data/build_report.md`).
- 상한(oracle)은 이름을 정확히 붙인다.
  - naive(사후 최선): 잡음으로 부풀려진다.
  - **judge 잡음만 보정한 상한(judge-noise-corrected bound)**: vote-split crossfit. 표1로 고르고 표2·3 평균으로 평가한다.
    - 3표가 같은 judge 세션·같은 프롬프트에서 나와 양의 상관이 있으므로 편향이 남는다.
    - run(생성) 잡음은 원리상 걷어 낼 수 없다(반복 run mean|dJ| 10.35 > judge 7.58).
    - 그래서 이 값도 "재실행 기준 상한"으로는 여전히 부풀려져 있다. newarch DEV 300·MT 202의 RS 쌍 crossfit과 함께 적는다.
  - run 잡음은 E5b×3 반복으로 따로 분해한다(X7).
- 실제 다양성 headroom: arm 간 trace 동일성(steps의 도구·인자 시퀀스 일치)으로 "출력이 사실상 같은 clip" 비율을 계산한다. 오디오가 삭제되었으므로 md5 대신 이 방법을 쓴다.
- **통계**:
  - 판정은 clip 단위 **층화 paired bootstrap** 95% CI만으로 한다(10,000회) [10 p.29]. 정책 쪽은 seed 평균 정책의 clip별 점수를 쓴다.
  - 학습 seed 5개의 평균 ± 95% CI(t)는 따로 보고한다. 표 각주에 의미를 적는다. seed CI는 학습 난수만, clip bootstrap은 표본 변동만 반영한다.
  - 주 표에는 seed와 clip을 동시에 재표집하는 이중 bootstrap CI를 함께 둔다.
  - ±1.2%p는 판정 기준이 아니다. "같은 설정 재실행 시 기대 변동"이라는 참고 문장으로만 쓴다.
  - 낙관 편향 표시: inner-val 선택 점수, 바깥 OOF 점수, test 점수를 나란히 보고한다.
- **주 비교(사전 지정, 이 두 개만 확증적)**. 나머지는 모두 탐색적이라고 표기한다.
  - **P1**: $`B=3`$, $`\mu=0.5\mu^*`$에서 PPO − DP plug-in의 $`J_\mu`$. 동등성 여유 ±1.0 J. 95% CI가 [−1, +1] 안이면 "동등"으로 판정한다.
  - **P2**: $`B=3`$, $`\mu=0`$에서 PPO − E15의 $`J`$(paired).
  - P1·P2에는 Holm 보정을 적용한다.
- 공정 비교 규칙: 같은 환경 step 예산, 같은 seed 집합, 같은 특징, 같은 fold [10 p.31].

### 7.1 판단 실험 G0 (H+6~12, 분 단위 작업)
RL-dev의 바깥 5-fold로 측정한다. ridge와 GBM을 쓰고, 지표는 CV R²/AUC다.

| 질문 | 측정 |
|---|---|
| Q1 문맥 예측력 | $`R_{ij}\sim f(x_i)`$, arm별 R² |
| Q2 자기 arm 증분 | $`R_{ij}\sim f(x_i,\phi_{ij})`$의 ΔR²(Q1 대비, bootstrap CI) |
| Q3 게이트 | $`\mathrm{sign}(R_{i,E15}-R_{i0})\sim f(x_i,\phi_{i,E15})`$의 AUC |
| Q4 교차 arm VOI | $`R_{ik'}\sim f(x_i,\phi_{ik})`$, $`k\ne k'`$의 ΔR² |
| Q5 달성 가능 이득 | plug-in 선택기(Track A, full-info) OOF $`J`$ − E15, paired CI |
| Q6 다양성 | arm 간 trace 동일 비율 |

**결정 규칙(사전 고정)**:
- **유지**: Q5 ≥ +1.0 J **이고** (Q2 또는 Q4의 ΔR² CI가 0을 넘는다). 이 경우 §5 순차 MDP를 주 문제로 유지한다.
- **축소**: 위 조건이 아니면 축소한다.
  - 주 문제를 "비용 인지 게이트"로 바꾼다. $`B=1`$, 사전 정지 + E15 + 사후 게이트다.
  - Track A를 함께 둔다.
  - 결과의 중심을 Pareto, 잡음 분해, "RL ≈ plug-in ≈ rule"이라는 음성 결과로 옮긴다.
  - 알고리즘 비교는 축소된 행렬로 그대로 수행한다(핸드아웃 요구).

## 8. 수학적 정합성 점검표

| 항목 | 확인 내용 | 강의 근거 |
|---|---|---|
| 리턴 | $`\gamma=1`$, 유한 지평, 종료 시 부트스트랩 없음 | [01 p.43], [10 p.7] |
| 보상 분해 | $`\frac1N\sum_iR_{ij}=J_j`$를 build 단계에서 assert | — |
| REINFORCE | $`\nabla J=\mathbb{E}[\sum_t\nabla\log\pi(a_t\vert s_t)(G_t-b(s_t))]`$, $`G_t=\sum_{t'\ge t}r_{t'}`$(무할인 reward-to-go) | [07 p.31, p.33–37] |
| Actor-Critic | $`\delta_t=r_t+\gamma V(s_{t+1})(1-d_t)-V(s_t)`$, 종료 시 $`V=0`$ | [08 p.5–7] |
| GAE | $`\hat A_t=\sum_k(\gamma\lambda)^k\delta_{t+k}`$. $`\gamma=1`$이고 종료 보상, 지평 ≤4이므로 λ는 critic 편향–분산 절충일 뿐이다. λ=0.95로 고정한다 | [09 p.38, p.40, p.50] |
| PPO-clip | $`L=\mathbb{E}[\min(\rho_tA_t,\mathrm{clip}(\rho_t,1\pm\epsilon)A_t)]`$, 전체 손실 $`L^{CLIP}-c_1(V-V^{targ})^2+c_2H`$. old 확률은 수집 시 고정 | [09 p.24, p.30] |
| Double DQN | $`y=r+(1-d)\,Q_{\theta'}(s',\arg\max_{a'\in\mathcal{A}(s')}Q_\theta(s',a'))`$. 상한 진단은 $`R_{\max}`$(§4.1) | [06 p.37–38] |
| 부분집합 DP | 학습 모형 위 역방향 귀납, OOF 타깃 | [02 p.23] |
| UCB 계열 | LinUCB $`\hat\theta_a^\top x+\alpha\sqrt{x^\top A_a^{-1}x}`$ (강의 UCB의 선형 일반화) | [05 p.26, p.38] |
| Thompson | 강의는 Beta 사후분포. 여기서는 연속 보상이라 가우스 선형 사후분포로 확장 | [05 p.36] |
| CQL | $`L=L_{DDQN}+\alpha\,\mathbb{E}_s[\log\sum_{a\in\mathcal{A}(s)}e^{Q(s,a)}-\mathbb{E}_{a\sim D}Q(s,a)]`$ | [12 p.15] |
| BC | $`\max_\theta\mathbb{E}_{(s,a)\sim D}\log\pi_\theta(a\vert s)`$ | [11 p.4–10] |
| IS/WIS/DR OPE | $`\hat J_{IS}=\frac1n\sum\prod_t\frac{\pi(a_t\vert s_t)}{\pi_\beta(a_t\vert s_t)}G`$. 행동 정책은 ε 혼합이라 지지 집합이 보장된다 | [03 p.56], [12 p.25] |
| 보상 형성 | 쓰지 않음. 쓴다면 잠재 기반, $`\Phi(\text{terminal})=0`$ | [10 p.15] |

## 9. 왜 이 정식화인가 (대안과 기각 이유)

| 대안 | 기각/보류 이유 |
|---|---|
| 도구 단위 MDP(다음 도구·인자) | 도구 단위 반사실 보상이 없다. 중간 오디오가 삭제됐고 라우터가 결정적이라 원 로그에서는 IS OPE가 정의되지 않는다. 새 rollout도 불가능하다 → 토의에서 정식화만 |
| gain 크기 bandit(newarch gain_bandit) | 실제 judge 보상이 없고 verifier proxy(judge와 상관 +0.15~0.26)만 있다 → 보상 해킹 분석 사례로 토의 |
| 메타를 문맥으로 쓰는 조건 선택 | 누설이고 이미 효과가 없었다(−3.6~+0.9 J) |
| 단일 단계 best-of-K만 | 비용 차원이 없어 순차 결정이 아니다 → 하위 문제(Track A)로 포함. G0에서 축소되면 이것과 게이트가 주 문제가 된다 |

환경 디자인 평가(25점) 대응: "점수 표 조회 + 선택"으로 보이지 않도록 세 가지를 보인다. (1) VOI를 정량화한다(G0 Q2·Q4, 학습된 정책의 CALL이 다른 arm의 $`\hat R`$을 얼마나 바꾸는지). (2) 소규모에서 정확한 DP 최적과 RL을 대조한다. (3) 도구 단위 MDP 확장을 토의한다.

## 10. 예상 결과에 대한 사전 진술(pre-registration 성격)

- headroom 사실(로컬 행렬로 확인):
  - E12/E13/E15 naive oracle은 69.34이고, 같은 설정 3회 반복 oracle은 68.78이다. 단일 최선 대비 이득은 각각 +7.49, +7.42로 거의 같다.
  - clip별 상관은 E15–E12 0.53, E15–E13 0.59, 반복 run끼리 0.65다.
  - 해석: 조건 다양성이 재실행 분산과 거의 같다. 그래서 crossfit "+1~3 J"는 기대치가 아니라 **상한**이다.
- 예측:
  - (a) 품질 $`J`$에서 RL은 E15와 통계적으로 구분되지 않는다(P2 CI가 0을 포함).
  - (b) PPO ≈ DP plug-in(P1 동등).
  - (c) 사후 게이트는 비용을 줄이지 못한다. 비용 절감은 사전 정지에서만 나오며 그 이득은 작다.
  - (d) $`\mu\gtrsim\mu^*`$에서는 identity가 자명하게 최적이다.
- 의미 있는 결과가 나올 수 있는 축:
  - $`0<\mu<\mu^*`$ 구간의 Pareto 곡선
  - 잡음 분해(judge 대 run)
  - 학습 정책이 잡음을 외우는 현상(train 대 OOF 격차, 보상 셔플 대조)
  - 오프라인 절의 OPE 분산
- 이전 RL×테뷸러 결론("RL은 정확도 기여 없음, 실패는 MDP 정식화")이 되풀이될 가능성이 높다는 점을 보고서에 미리 적는다. RL이 이기지 못하면 그대로 적는다.

## 11. 변경 이력

| 날짜 | 판 | 변경 | 근거 |
|---|---|---|---|
| 2026-11-27 | v1 | 최초 정식화(K≤4, μ∈{0..0.1}, val 200/test 300) | INITIAL_AUDIT |
| 2026-11-27 | v2 | **보상**: 결측 0 채움·"가중치 1" 방식을 폐기. NaN 보존 + macro 정확 분해 $`R_{ij}`$ 도입. 학습은 soft vote, 평가는 공식 다수결 | 검토1 #1·#5, 검토2 #5·#6 |
| | | **지표**: 주 지표를 공식 sample macro로 단일화. E15 기준선은 40.56/83.56으로 통일, micro는 보조. THEORY_NOTES B3·B10, B2(γ 튜닝)는 이 문서가 우선 | 검토1 #2·#17, 검토2 #5 |
| | | **arm**: E10 메타 사용 확정(1,686/1,686 일치) → $`\mathcal K_{ext}`$로. $`\mathcal K_{dep}`$={E15,E12,E13}, K=3, 행동 7개. arm을 logged realization으로 정의. E13† 표기, K=2 강건성 확인 | 검토2 #1, 검토1 #10 |
| | | **누설**: 금지 열 목록 추가, 분류기 특징은 E15 trace에서만, 예측표 출처 확인 전에는 사용 보류 | 검토2 #1·#12, 검토1 #11 |
| | | **순차성 검증**: VOI 정의와 판단 실험 G0(Q1~Q6), 유지/축소 결정 규칙 사전 고정. μ=0·B=K이면 Track B=Track A임을 명시 | 검토1 #3, 검토2 #2 |
| | | **기준선**: 부분집합 DP plug-in(FQI, OOF 타깃) 추가. 주 가설을 "PPO ≈ DP plug-in"으로 | 검토1 #4, 검토2 #11 |
| | | **분할·통계**: test500 겹침 53개를 전 분할에서 제외. [확인 결과, 2026-12-07 덧붙임: 최종 분할에서 실제 겹침은 39개였다(`aecrl/data/splits_report.md`, 1,686 − 39 = 1,647).] RL-dev nested 5-fold OOF를 주 비교로, RL-test 300은 봉인 확인용. paired bootstrap만으로 판정, ±1.2%p는 참고로 격하. 주 비교 P1·P2 사전 지정(Holm), seed CI와 bootstrap 역할 분리, 이중 bootstrap | 검토1 #6·#18·#19, 검토2 #3·#8 |
| | | **비용**: 도구 횟수 × 캐시 미적중 중앙 단가 모형을 주 비용으로, wall은 민감도. 가산성은 상한 가정. 분류기 비용은 공통 상수 | 검토1 #7, 검토2 #9 |
| | | **μ 격자**: $`\mu^*`$ 배수 {0,0.1,0.25,0.5,0.75,1,1.5}로. 사후 게이트는 비용 절감 0, 사전 정지만 비용을 줄인다 | 검토2 #4, 검토1 #7 |
| | | **이론 문장**: $`b_t`$·$`C_t`$는 편의 특징. 이력 MDP의 가정 A1·A2 명시. 형성은 Φ(terminal)=0. GAE λ 고정. 정규화 엔트로피. DDQN 상한 $`R_{\max}`$. 후회 기준을 best-single/DP plug-in으로 | 검토1 #8·#9·#14·#15·#16·#17 |
| | | **상한 명칭**: crossfit을 "judge 잡음만 보정한 상한"으로. run 잡음은 X7에서 분해. trace 동일성으로 다양성 headroom 계산 | 검토1 #12, 검토2 #2·#6 |
| | | **E15 기준선 편향**: E15가 RL-test를 포함한 1,686을 보고 선택된 조건임을 한계에 명시 | 검토2 #8 |

반영하지 않았거나 수정해서 반영한 지적:
- 검토1 #6(b)의 "1,686 전체 outer CV"는 받아들이지 않았다. 봉인 test 300을 남기는 검토2 #3안을 택했다. test 원칙이 더 분명하기 때문이다.
- 검토2 #3의 inner fold 전체 CV는 단일 80/20 holdout으로 줄였다(계산량).
- 결측 처리 뒤 E15 행렬 J가 61.85(검토2)인지 62.06(공식)인지는 두 검토의 서술이 엇갈린다. `matrix_v2.py`의 macro는 None을 빼고 계산하지만 행렬 csv는 0으로 채운다. 그래서 H+6에 per_sample.json에서 직접 재계산해 확정한다.
  - **[확인 결과, 2026-12-07 덧붙임]** per_sample에서 재계산한 공식 macro는 E15 J 62.06이다(`aecrl/data/build_report.md` 표).
