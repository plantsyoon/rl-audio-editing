# MATH_AND_IMPLEMENTATION — 수식·구현 검증본 (발표 자료용)

작성 2026-11-28. 모든 수식은 실제 코드(파일:행)와 강의 슬라이드(장 p.N)에 대조했다. 문서끼리 어긋나면 **코드를 기준**으로 적고, 그 차이를 §11에 모았다.

## 0. 표기와 출처 규칙

- **코드 경로**는 `02_프로젝트/audio_rl/` 기준이다.
  - 로컬 사본과 서버 `~/aecrl/` 원본의 md5가 같은지 11/28에 확인했다. 대상: `rl/*.py` 8개, reinforce, ppo, linbandit, X6, run_lag, tree, seqenv, ddqn.
  - 서버 경로 대응
    - `algos/ddqn/` = `~/aecrl/algos/Double DQN (masked)/`
    - `aecrl/algos/ppo/` = `~/aecrl/algos/PPO-clip (masked, GAE) — Track B 주 알고리즘/`
    - `aecrl/algos/X6_offline/` = `~/aecrl/algos/X6/`
- **강의 인용** `[06 p.15]` = `00_강의자료`의 최신판 PDF 페이지다. 표기 대응은 아래와 같다.
  - 01 = Fall2026_RL_Slides_01
  - 02 = RL_Slides_02_r1
  - 03 = RL_Slides_03_r2
  - 04 = RL_Slides_04
  - 05 = RL_Slides_05
  - 06 = RL_Slides_06_r1
  - 07 = Fall2026_RL_Slides_07_PG_r2
  - 08 = Fall2026_RL_Slides_08_AC
  - 09 = Fall2026_RL_Slides_09_PPO_v2 (1)
  - 10 = Fall2026_RL_Slides_10_RL_Practice
  - 11 = LectureScript_11_IL
  - 12 = LectureScript_12_OfflineRL
- **이번에 페이지를 직접 렌더링하거나 텍스트로 대조한 인용**
  - [01 p.29, 42, 43]
  - [02 p.13, 16, 23]
  - [05 p.5, 26, 36, 38]
  - [06 p.13–18, 21, 30–32, 36–39]
  - [07 p.22, 23, 28, 31, 33–37]
  - [08 p.5, 6, 35]
  - [09 p.23, 24, 27, 30, 31, 33, 38, 40, 42, 49, 50]
  - [10 p.7, 15, 24, 29, 31]
  - [11 p.4]
  - [12 p.8, 15, 25]
  - 그 밖의 인용은 THEORY_NOTES.md의 값을 그대로 옮겼다.

### 0.1 기호표 (덱 전체에서 이 기호만 쓴다)

| 기호 | 의미 | 값/단위 | 코드 이름 |
|---|---|---|---|
| $`i`$ | clip(에피소드) 인덱스 | — | `env.i`, `row` |
| $`K`$ | 배포 arm 수 | 3 (E15, E12, E13) | `K`, `DEP` |
| $`B`$ | CALL 예산 | 주 설정 3, 민감도 1 | `B` |
| $`x_i`$ | 지시문 문맥 벡터 | 54차원 | `feat.X[i]` |
| $`\phi_{ik}`$ | arm $`k`$ 실행 뒤 공개되는 trace 요약 | 30차원 | `feat.PHI[i,k]` |
| $`m_t`$ | 실행한 arm 표시 | $`\{0,1\}^K`$ | `env.m` |
| $`C_t`$ | 누적 비용 | 분 | `cum_cost` |
| $`b_t`$ | 남은 예산 | 관측에는 $`b_t/B`$ | `b` |
| $`c_{ik}`$ | arm $`k`$의 비용(도구 횟수 모형) | 분 | `tab.cost["tool"]` |
| $`\mu`$ | **비용 계수**(cost coefficient) | J 분율/분, $`\mu=m\cdot\mu^*`$ | `mu`, `mu_mult` |
| $`\mu^*`$ | 손익분기 비용 계수 | 0.10186 /분 (×100 = 10.19 J점/분) | `tab.mu_star` |
| $`R_{ij}`$ | 분해 제출 보상 | [0,1] 근처 | `R[i,j]` |
| $`w,\ \beta`$ | IF 가중, EM 가중 | 주 설정 0.5, 0 | `w`, `beta` |
| $`J,\ J_\mu`$ | 공식 macro 지표, 비용 차감 지표 | ×100 | `J`, `J_mu` |
| $`\gamma`$ | 할인율 | 1 (전 알고리즘) | `gamma` |
| $`\lambda_{GAE}`$ | GAE λ | 0.95 | `lam` |
| $`\epsilon_{clip}`$ | PPO clip 폭 | {0.1, 0.2, 0.3} | `eps` |
| $`\epsilon_{expl}`$ | DQN ε-greedy 탐험률 | 1.0 → 0.05 | `eps` (train.py) |
| $`\epsilon_\beta`$ | 오프라인 로그 행동정책의 혼합률 | 0.5 / 0.05 | `COV` |
| $`c_1,\ c_2`$ | PPO 가치 손실 계수, 엔트로피 계수 | 0.5, {0, 0.01, 0.05} | `c1`, `c2` |
| $`c_H`$ | REINFORCE 엔트로피 계수 | 0.01 | `ent_coef` |
| $`M`$ | 같은 clip의 rollout 수(그룹 크기). 반환값 $`G_t`$와 구분하려고 문서·덱에서는 M으로 쓴다 | 1, 4, 8 | `G` (인자 `--G`) |
| $`\alpha_{UCB}`$, $`v`$, $`\lambda_{ridge}`$ | LinUCB 보너스, LinTS 분산, ridge 정규화 | 격자 | `alpha`, `v`, `lam` |
| $`\alpha_{CQL}`$ | CQL 계수 | {0, 0.1, 1, 3} | `alpha` |
| $`\lambda_{CR},\ \lambda_C`$ | CMDP 라그랑주 승수(CR 제약, 비용 제약) | ≥0 | `l_cr`, `l_c` |
| $`\tau,\ b_{cost}`$ | CMDP CR 하한, 비용 상한 | τ∈{0.8363, 0.85, 0.87}, b∈{0.15, 0.25}분 | `tau`, `budget` |

**λ 충돌 주의.** λ가 세 군데에 나온다($`\lambda_{GAE}`$, $`\lambda_{ridge}`$, $`\lambda_{CR}/\lambda_C`$). 덱에서는 반드시 아래첨자를 붙인다. 강의 GAE 표기도 λ다 [09 p.38].

**ε 충돌 주의.** ε도 세 가지다($`\epsilon_{clip}`$, $`\epsilon_{expl}`$, $`\epsilon_\beta`$). 같은 방식으로 아래첨자를 붙인다.

---

## 1. MDP 정식화 (Track B: CascadeEnv)

### 1.1 실제 환경 상태 vs 에이전트 관측

- **진짜 환경 상태**는 $`(i, S_t)`$다. $`S_t`$는 실행한 arm 집합이다.
  - clip 정체 $`i`$를 알면 전이와 보상은 **결정적 lookup**이다. `env.py` docstring L11–12, `step` L59–75.
  - `info["row"]`에 $`i`$가 있지만, 이것은 특권(oracle) 기준선만 쓴다(`env.py` L83; `baselines.py` L4–6).
- **에이전트 관측** $`o_t=(x_i,\,m_t,\,\Phi_t,\,C_t,\,b_t/B)`$에는 $`i`$가 없다. 그래서 에이전트에게 다음 $`\phi`$는 **경험적 커널** $`P(\phi_{ik}\mid o_t)`$로 보인다. 즉 확률적이다.
  - 정확한 이름은 **"$`i`$를 숨긴 POMDP의 정보 상태(information-state) MDP"**다.
  - 관측이 관측 이력 $`(x_i,\{(k,\phi_{ik})\}_{k\in S_t})`$를 집합으로 그대로 담는다. 따라서 결정적 시뮬레이터 위에서는 이력의 충분통계량이고 마르코프다.
  - 단 두 가정이 필요하다(MDP_FORMULATION §2.3).
    - **(A1) 순서 무관성.** 보상과 관측이 실행 집합에만 의존한다. 로그 시뮬레이터에서만 성립하고, 실배포에서는 캐시를 공유하므로 비용이 순서에 의존한다.
    - **(A2) belief-MDP 해석.** 집합형 이력을 belief의 충분통계량으로 본다.
  - 강의 근거: 상태는 예측에 필요한 과거를 모두 담아야 한다 [10 p.4]. 남은 예산을 상태에 넣는다 [10 p.7].
- $`C_t`$와 $`b_t`$는 고정 $`B`$에서 $`m_t`$와 $`\Phi_t`$로 결정된다. 그래서 **편의 특징(redundant)**이다.
- **arm은 독립 logged realization이다.**
  - CALL_E12를 CALL_E15 뒤에 해도 E12는 **원본 입력**에서 실행된 로그 출력을 공개할 뿐이다. E15 출력을 입력으로 받지 않는다. `env.py` L65–71은 `tab.phi[i, col]`, `C[i, col]`을 읽기만 한다.
  - 즉 "연쇄 편집"이 아니라 **"어떤 독립 시도를 열어 볼지"**의 순차 결정이다.
  - 실제 연쇄 편집은 §9 SeqEditEnv에서 다룬다.

### 1.2 관측 차원 (코드로 확인)

`featurize.py` L63–71: `obs_dim = dx + K + K·dphi + 2`.

| 블록 | 구성 | 차원 | 코드 |
|---|---|---:|---|
| $`x_i`$ 텍스트 | TF-IDF(1–2gram, min_df 2, sublinear) → TruncatedSVD | 32 | L34–37 (`svd_dim=32`, L28) |
| $`x_i`$ 구조 | log1p(지시문 단어 수), 입력 오디오 수, 턴 수 | 3 | L58–59, `table_meta.x_struct_names` |
| $`x_i`$ 분류기 | E15 trace의 classifier 예측: operation 8, modality 3, needs_span, needs_ref, read tool 6 | 19 | `table_meta.x_cls_names` |
| **$`x_i`$ 소계** | 표준화는 바깥 fold 학습부 통계로 한다(L44–45) | **54** | |
| $`m_t`$ | 실행 마스크 | 3 | L69–71 |
| $`\Phi_t=[m_k\phi_{ik}]_k`$ | arm마다 30개 trace 요약. 미실행은 0이다. span_total_sec는 log1p 뒤 표준화한다(L47–50) | 3×30 = 90 | `table_meta.phi_names` |
| $`C_t`$ | 누적 비용(분, **표준화 안 함**) | 1 | L71 |
| $`b_t/B`$ | 남은 예산 비율 | 1 | L71 |
| **합계** | | **149** | PPO·REINFORCE 문서의 "MLP 149→64→64→7"과 같다 |

- **누설 방지.** x와 φ 열은 이름 화이트리스트와 블랙리스트로 assert한다(`featurize.py` L13–24). 블랙리스트에는 complexity, operations, meta_, e10, forced, score, judge, wall 등이 있다. 모든 적합(TF-IDF, SVD, 표준화)은 fit_idx(바깥 fold 학습부)에서만 한다.
- **Track A 문맥.** $`[x_i,\phi_{i1},\phi_{i2},\phi_{i3}]`$ = 54 + 90 = 144다(`featurize.py` L73–75, `env.py` L109). LinUCB/LinTS는 여기에 상수 1을 붙여 **145차원**을 쓴다(`linucb_lints/train.py`의 `X = concatenate([feat.X, feat.PHI…, ones])`).

### 1.3 행동, 인덱스, 마스크 (`env.py` L4–7, L51–57)

$`|\mathcal A|=2K+1=7`$이다. arm 순서는 `DEP = ("E15","E12","E13")`이다(`data.py` L10).

| 인덱스 | 행동 | 유효 조건 |
|---:|---|---|
| 0 | CALL_E15 | $`m_0=0`$ 그리고 $`b_t>0`$ |
| 1 | CALL_E12 | $`m_1=0`$ 그리고 $`b_t>0`$ |
| 2 | CALL_E13 | $`m_2=0`$ 그리고 $`b_t>0`$ |
| 3 | SUBMIT_identity (무편집) | 항상 |
| 4 | SUBMIT_E15 | $`m_0=1`$ |
| 5 | SUBMIT_E12 | $`m_1=1`$ |
| 6 | SUBMIT_E13 | $`m_2=1`$ |

- 마스크된 정책은 아래 식이다. 무효 로짓은 $`-10^9`$로 둔다(`nets.py` L8, L24–30).
```math
\pi_\theta(a|s)=\frac{\mathbb 1[a\in\mathcal A(s)]e^{z_a}}{\sum_b\mathbb 1[b\in\mathcal A(s)]e^{z_b}}
```
- 같은 마스크를 아래 모든 계산에 똑같이 쓴다.
  - 정책 확률
  - PPO ratio·엔트로피(수집 때 저장한 마스크, `ppo.py` L149)
  - DQN 타깃의 argmax/max(`ddqn.py` L63–71)
  - CQL logsumexp(`x6lib.py` L177)
  - 정규화 엔트로피 $`H/\ln|\mathcal A(s)|`$(`nets.py` L33–37) [10 p.24]

### 1.4 전이·종료·지평·초기 분포

- **CALL_k**(`env.py` L65–71)
  - 상태 변화: $`m_k\leftarrow1`$, $`b\leftarrow b-1`$, $`C\leftarrow C+c_{ik}`$, $`\phi_{ik}`$ 공개
  - 보상: $`r=-\mu c_{ik}`$
  - 종료하지 않는다(done=False).
- **SUBMIT_j**(L72–75)
  - 보상: $`r=R_{ij}`$
  - **terminated=True**다. truncation은 없다. 예산을 다 쓰면 마스크에 SUBMIT만 남는다(docstring L9).
- **지평** $`T\le B+1`$. 주 설정 B=3에서 4 step이다.
- **할인** γ=1로 고정한다(튜닝하지 않음). 이유는 두 가지다.
  - 유한 지평이므로 리턴이 유한하다 [01 p.43].
  - 종료 보상에 γ<1을 쓰면 암묵적 길이 벌점이 된다 [10 p.8–9]. 그래서 비용은 μ로 명시한다.
- **초기 상태 분포**
  - 학습: $`i\sim\mathrm{Unif}(\text{split})`$를 복원추출한다. `reset`에서 `rng.randint`(L45)를 쓴다. $`s_0=(x_i,\mathbf 0,\mathbf 0,0,1)`$이다.
  - 평가: split의 모든 clip을 정해진 순서로 정확히 한 번씩 돈다(`evaluate.py` L36–37).
  - REINFORCE·CMDP는 clip을 균등 복원추출한 뒤 clip마다 M번 rollout한다(`reinforce.py` L86–91).
- **리턴**: $`G_0=R_{i,j_\tau}-\mu\,C_T`$.

### 1.5 특수 경우 (MDP_FORMULATION §5와 코드가 일치)

- μ=0, B=K이면 "모두 실행 후 선택"이 최적이다. 이때 Track B는 Track A(1단계 문맥 밴딧)와 같다.
- s₀에서 SUBMIT_identity를 고르는 것이 **사전 정지**다. 비용을 실제로 줄이는 유일한 경로다.
- E15를 실행한 뒤 identity를 제출하는 것은 **사후 게이트**다. 비용 절감은 0이다.

---

## 2. 보상과 평가 지표

### 2.1 분해 제출 보상 (`data.py` L58–73)

```math
R_{ij}=w\frac{N}{N_{IF}}\mathbb 1[\mathrm{IF}_{ij}\ne\mathrm{NaN}]\mathrm{IF}_{ij}+(1-w)\frac{N}{N_{CR}}\mathbb 1[\mathrm{CR}_{ij}\ne\mathrm{NaN}]\mathrm{CR}_{ij}+\beta\,\mathrm{EM}_{ij}
```

- $`N`$, $`N_{IF}`$, $`N_{CR}`$은 **fit_idx(바깥 fold 학습부)**에서 센다(L69–70).
  - NaN 판정에는 공식(다수결) IF/CR의 identity 열을 쓴다. rubric 집합은 arm마다 같다는 것을 build 단계에서 assert했다.
  - NaN은 `nan_to_num`으로 0이 된다(L71). 그러나 $`N/N_{IF}`$ 배율 덕분에 $`\frac1N\sum_iR_{ij}=w\overline{\mathrm{IF}}_j+(1-w)\overline{\mathrm{CR}}_j+\beta\,\mathrm{EMR}_j`$가 **정확히** 성립한다.
  - 1,686 전체에서 9 arm 모두 오차 1e-12 미만임을 assert로 확인했다(`data/build_report.md`).
  - 결측 clip 수: IF 없음 1개, CR 없음 8개(1,686 기준).
- **단위.** IF와 CR은 clip별 통과 rubric 비율이고 [0,1]이다. $`R`$도 J 분율 단위다. 보고 지표만 ×100이다.
- **학습과 평가의 분리**
  - 학습은 `kind="soft"`다. rubric별 judge 3표의 평균으로 만든 IF/CR을 쓴다(L66, `build_fold` 기본값 `reward="soft"`, `evaluate.py` L75–82).
  - 평가는 `kind="maj"`다. 공식 다수결이다(`macro_metrics` L76–88).
  - soft 보상은 공식 목적의 대리(proxy)다. 이 점을 한계로 적는다.
- **보상 상한**: $`R_{\max}=wN/N_{IF}+(1-w)N/N_{CR}+\beta`$(L72). DDQN의 Q 과대추정 진단 $`\Pr[\max_aQ(s_0,a)>R_{\max}]`$에 쓴다(`algos/ddqn/train.py` L98–101).

### 2.2 비용 (`build/unit_costs.py`)

```math
c_{ik}=\frac1{60}\sum_u n_{u,ik}\,\hat t_u
```

- $`n_{u,ik}`$는 trace의 도구 단위별 호출 수다.
- $`\hat t_u`$는 아래처럼 추정했다(L31–36).
  - 대상: RL-dev의 E15/E12/E13 실행 중 SAM cache_hits=0이고 timing이 있는 실행.
  - 방법: wall_seconds를 호출 수 벡터에 **NNLS로 회귀**한다. 잔차 상위 5%를 잘라 한 번 더 적합한다(n=3,815/4,016, R²=0.40).
- **고정된 단가(초)**: read 1.50, sam 10.03, auk 6.70, dsp 1.80, tta 0, other 0, llm 0(`data/mu_star.json`).
  - **LLM 라우터 시간은 이 비용에 들어가지 않는다**(NNLS 계수가 0으로 나옴).
- identity 비용은 0이다(L44–45). wall/60 비용은 민감도 분석에만 쓴다.
- RL-dev 평균 비용(분): E15 0.250, E12 0.336, E13 0.298.
- **손익분기점** $`\mu^*=(J_{E15}-J_{id})/\bar c_{E15}=0.02548/0.2501=0.10186`$ /분이다(L49; `mu_star.json`).
- μ 격자는 $`\{0,0.1,0.25,0.5,0.75,1,1.5\}\mu^*`$다.

### 2.3 목적과 보고 지표 (`evaluate.py` L64–65, L141)

```math
J=\tfrac12\overline{\mathrm{IF}}^{macro}+\tfrac12\overline{\mathrm{CR}}^{macro}\ (\times100),\qquad J_\mu=J-100\,\mu\,\bar C,\quad \bar C=\text{평가 clip 평균 누적 비용(분)}
```

- 학습 목적 $`\mathbb E[G_0]=\mathbb E[R_{ij}]-\mu\mathbb E[C_T]`$는 soft 보상 기준으로 $`J_\mu/100`$에 해당한다.
- OOF 지표는 5개 outer_test(총 1,347 clip)의 선택을 이어 붙여 **한 번에 다시 계산**한다(`evaluate_oof` L129–153).
- 통계
  - clip 단위 **층화 paired bootstrap** 10,000회(`stats.py` L7–22; 층은 complexity)
  - seed t-CI(L25–30)
  - Holm 보정(L33–38) [10 p.29–31]
- 주 기준선 수치(RL-dev OOF, ×100): E15 J 62.64(IF 41.64, CR 83.63), identity 60.09.
  - 1,686 전체로는 E15 62.06, identity 60.03이다. 덱에서 둘을 섞지 않는다.

---

## 3. DQN / Double DQN (`algos/ddqn/ddqn.py`, `train.py`)

### 3.1 강의 수식

- **Bellman 최적 방정식** [02 p.13, p.16]
```math
Q^*(s,a)=\sum_{s'}P(s'|s,a)[R+\gamma\max_{a'}Q^*(s',a')]
```
- **Q-learning** [04 p.33]
- **DQN 손실** [06 p.15]
```math
L(\theta)=\frac1K\sum_i(y_i-Q_\theta(s_i,a_i))^2,\qquad y_i=\begin{cases}r_i & s'\text{ 종료}\\ r_i+\gamma\max_{a'}Q(s'_i,a')&\text{그 외}\end{cases}
```
  - 타깃 정의는 [06 p.14]에 있다.
- **타깃망** θ'를 두고 주기적으로 θ→θ' 복사한다 [06 p.16–17]. 알고리즘은 [06 p.18]에 있다.
- **Double DQN** [06 p.37–38]
```math
y=r+\gamma Q_{\theta'}(s',\arg\max_{a'}Q_\theta(s',a'))
```
  - 행동 선택은 주망이, 평가는 타깃망이 한다.
  - 코드에서는 target 계산 줄만 바뀐다 [06 p.39].
  - 과대추정이 학습을 늦춘다 [06 p.36–37].

### 3.2 구현 (코드 그대로)

- **타깃**(`ddqn.py` L60–72)
```math
y=r+\gamma(1-d)\,Q_{\theta'}\big(s',\ \arg\max_{a'\in\mathcal A(s')}Q_\theta(s',a')\big),\quad \gamma=1
```
  - 마스크 argmax에서 무효 행동은 −1e9다(L66–69).
  - 종료 전이는 빈 마스크를 all-True로 바꾼다. 그 값은 $`(1-d)`$로 0이 된다(L63–64).
  - ablation `double=False`는 마스크 max를 쓴다: $`y=r+(1-d)\max_{a'\in\mathcal A(s')}Q_{\theta'}(s',a')`$(L70–71).
- **손실은 Huber**(`F.smooth_l1_loss`, L77)다. 강의 MSE와 다르다. grad-norm clip 10(L80–81), Adam weight decay 1e-4(L35).
- **타깃 동기화**: gradient step마다 센다. `target_sync` ∈ {250, 500}마다 hard copy(L84–85).
- **재현 버퍼**: 균등 표집, 용량 50,000. $`(s,a,r,s',d,\text{mask}(s),\text{mask}(s'))`$를 저장한다(`rl/buffers.py` L7–31).
- **ε-greedy**: 유효 행동 안에서만 무작위로 고른다(`ddqn.py` L53–57). 스케줄은 아래와 같다.
  - **환경 step 단위 선형 감소**: $`\epsilon_{expl}=\max(0.05,\ 1-0.95\cdot\text{step}/20000)`$(`train.py` L118)
- 학습 시작 1,000 step(L129). step마다 batch 128로 1회 갱신한다.
- **선택**: 2,000 step마다 inner_val의 공식 $`J_\mu`$로 best checkpoint를 저장한다(L136–140).
- 평가 정책은 greedy 마스크 argmax다(L47–51).

---

## 4. REINFORCE (`aecrl/algos/reinforce/reinforce.py`, `run_job.py`)

### 4.1 강의 수식

- **정책 경사** [07 p.22]: $`\nabla J=\mathbb E[\sum_t\nabla\log\pi_\theta(a_t|s_t)R(\tau)]`$. REINFORCE 알고리즘은 [07 p.23].
- **reward-to-go** [07 p.28, p.31]
```math
\nabla J\approx\frac1N\sum_i\sum_t\nabla\log\pi_\theta(a_t|s_t)R_t,\qquad R_t=\sum_{t'=t}^{T-1}r_{t'}
```
  - 슬라이드 정의는 무할인이다.
- **기준선** [07 p.33–35]
  - 행동에 의존하지 않는 $`b`$면 된다. 예: $`b=\frac1N\sum R(\tau)`$ [07 p.34].
  - 가치망 $`V_\phi`$는 $`\frac1N\sum\sum(R_t-V_\phi(s_t))^2`$로 학습한다 [07 p.36]. 알고리즘은 [07 p.37].
- **GRPO** [09 p.49]: $`\hat A_i=(r_i-\mathrm{mean})/\mathrm{std}`$. 같은 질문에 대한 G개 답의 보상을 쓴다(Shao et al. 2024).

### 4.2 구현

- **reward-to-go**: γ=1, 에피소드 경계에서 0으로 초기화한다(`reinforce.py` L109–117).
- **baseline 'value' (M=1)**
  - $`A_t=G_t-V_\psi(s_t)`$이고, $`V`$는 `torch.no_grad()`로 **detach**한다(L125–128).
  - 정책 갱신 뒤 critic을 같은 배치에서 MSE$`(V_\psi(s_t),G_t)`$로 4번 Adam step(lr_v 1e-3) 학습한다(L146–149).
  - 정책 갱신에는 갱신 **전** V를 쓴다.
- **baseline 'group' (M=4, 8)**: **leave-one-out 평균**이다(L129–133).
```math
A^{(g)}_t=G_0^{(g)}-\frac1{G-1}\sum_{g'\ne g}G_0^{(g')}\quad(\text{에피소드의 모든 step에 같은 값})
```
  - 이것은 **RLOO(Kool et al. 2019)**이고 표준 GRPO가 아니다. std로 나누지 않는다. 이 선택은 Dr. GRPO(Liu et al. 2025)의 지적을 따른다.
  - reward-to-go와의 정합: 첫 CALL부터 쌓인 과거 보상은 $`\sum_{t'<t}r_{t'}=-\mu C_t`$다. 그래서 $`b_t=\overline{G_0}^{(-g)}-\sum_{t'<t}r_{t'}`$는 $`s_t`$(=$`C_t`$ 포함)와 다른 rollout의 함수다. 즉 $`a_t`$에 의존하지 않는 유효한 기준선이다 [07 p.34]. 이때 $`G_t-b_t=G_0^{(g)}-\overline{G_0}^{(-g)}`$가 된다(docstring L15–17).
  - 덱 표기: "**GRPO식 그룹 기준선(LOO, =RLOO)**"으로 적는다. "GRPO"만 쓰면 틀린다.
- **'none'**은 $`A_t=G_t`$로 둔 ablation이다.
- **손실 부호**(L140–141)
```math
\mathcal L=-\frac1{N_{ep}}\sum_{\text{steps}}\log\pi_\theta(a_t|s_t)A_t-c_H\,\overline{H}
```
  - 최소화하면 경사 상승이 된다. $`c_H=0.01`$이다. 엔트로피는 마스크 분포의 엔트로피다.
  - 배치는 64 에피소드 = (64/M) clip × M rollout이다(L82–91).
  - 정책 grad clip은 없다. 1e9로 두고 로그만 남긴다(L143).
- **선택·조기 종료**: 2,000 step마다 inner_val의 공식 $`J_\mu`$를 잰다. 10회 연속 개선이 없으면 멈춘다(`run_job.py` L57, L112–124).

---

## 5. PPO-clip (`aecrl/algos/ppo/ppo.py`, `train_job.py`)

### 5.1 강의 수식

- **비율** [09 p.23]: $`r_t(\theta)=\pi_\theta(a_t|s_t)/\pi_{\theta_{old}}(a_t|s_t)`$
- **clip 목적** [09 p.24]: $`L=\mathbb E_t[\min(r_tA_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)A_t)]`$
  - min을 쓰는 이유: 비관적 하한이고, clip은 멈추기만 할 뿐 밀지 않는다 [09 p.27].
- **전체 손실** [09 p.30]: $`L^{CLIP}-c_1(V_\phi(s_t)-V_t^{targ})^2+c_2H`$
  - ex022는 $`V^{targ}=r+\gamma V(s')`$, $`c_1=1`$이고 엔트로피 항이 없다.
- **알고리즘** [09 p.31]: 수집 → 이점 → K epoch × 미니배치 → π_old 교체
- **GAE** [09 p.38, p.40]: $`\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}`$, $`\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)`$
  - λ=0이면 1-step TD, λ=1이면 MC다 [09 p.50].
- **critic 타깃은 상수 취급**하고, 종료에서는 $`V(s_{t+1})=0`$이다 [08 p.6].

### 5.2 구현

- **old log-prob**은 수집 때 계산해 고정한다(`ppo.py` L114). ratio는 `exp(logp − logp_old)`다(L151).
  - 마스크는 수집 때 저장한 것을 매 epoch에 다시 쓴다(L149).
- **GAE**는 π_old 아래에서 한 번만 계산한다(L133; `buffers.py` L56–68). 종료 마스크는 재귀와 δ 양쪽에 다 곱한다.
```math
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t),\qquad \hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}
```
  - γ=1, λ=0.95로 고정한다.
  - rollout 경계에서 에피소드가 잘리면 $`V(s_T)`$로 부트스트랩한다(L131–132).
- **critic 타깃**: $`V^{targ}_t=\hat A_t+V_{old}(s_t)`$(λ-return, `buffers.py` L67). 가치 손실은 clip하지 않은 MSE이고 $`c_1=0.5`$다(L155).
- **advantage 정규화**: 배치 단위로 (A−mean)/(std+1e-8)을 한다(L142–143).
- **손실**(L152–157): $`\mathcal L=-\overline{\min(\rho A,\mathrm{clip}(\rho,1\pm\epsilon)A)}+c_1\overline{(V-V^{targ})^2}-c_2\bar H`$
- **구조**: actor와 critic은 **분리된 MLP**(각 64×64 ReLU)이고, 하나의 Adam(lr 3e-4, wd 1e-4)으로 학습한다(`nets.py` L48–52). grad-norm clip은 0.5다(L160).
- **크기**: rollout T=2,048, K_epoch=4, minibatch 256, 25 update = 51,200 step(L32–45).
- **로깅**: approx-KL(k3 추정량), clip fraction, 정규화 엔트로피, explained variance(L162–171) [10 p.24].
- **선택**: update마다(0 포함) inner_val의 greedy $`J_\mu`$로 best를 고른다(`train_job.py` L87–107).

---

## 6. Track A 문맥 밴딧: LinUCB / LinTS (`aecrl/algos/linucb_lints/linbandit.py`)

- **강의**
  - UCB: $`\mathrm{UCB}(a)=Q(a)+\sqrt{2\log t/N(a)}`$이고, 각 팔을 최소 1회 당긴다 [05 p.26].
  - Thompson 샘플링은 Beta 사후분포를 쓴다 [05 p.36].
  - 문맥 밴딧은 d차원 문맥을 보고 팔을 고른다 [05 p.38].
  - regret은 [05 p.5].
- **LinUCB**(Li et al. 2010, Alg.1)
  - 팔별 분리 ridge: $`A_a=\lambda I+\sum x x^\top`$, $`b_a=\sum r x`$, $`\hat\theta_a=A_a^{-1}b_a`$
  - 점수: $`p_a=\hat\theta_a^\top x+\alpha\sqrt{x^\top A_a^{-1}x}`$(L43–50)
  - A⁻¹은 Sherman–Morrison으로 갱신하고, 2,000 update마다 정확히 다시 역행렬을 구한다(L68–93).
- **LinTS**(Agrawal & Goyal 2013)
  - $`\tilde\theta_a\sim\mathcal N(\hat\theta_a,v^2A_a^{-1})`$를 뽑고 argmax $`\tilde\theta_a^\top x`$를 고른다.
  - 구현은 동치인 스칼라 표집 $`\mathcal N(\hat\theta^\top x, v^2x^\top A^{-1}x)`$이다(L51–56).
- **feedback 두 가지**
  - bandit: 고른 팔만 갱신한다. logged replay다.
  - full: 모든 팔을 갱신한다(L78–87). 이 경우 탐험 보너스는 학습 내용에 영향을 주지 않는다(온라인 ridge와 같음).
- **배포 정책**: CALL×3 다음 greedy $`\hat\theta^\top x`$로 SUBMIT한다(L114–131). B=3, μ=0이다.
- **한계 표시**
  - 861 clip stream을 약 58회 반복하므로 i.i.d. 문맥 가정이 깨진다.
  - full-info 데이터를 일부러 가려서 밴딧 피드백을 만든 것이다(THEORY_NOTES B5).

---

## 7. 모방·오프라인 RL (X6, `aecrl/algos/X6_offline/x6lib.py`)

- **행동정책**: $`\pi_\beta(a|s)=(1-\epsilon_\beta)\mathbb 1[a=\mathrm{rule}(s)]+\epsilon_\beta\,\mathrm{Unif}(\mathcal A(s))`$(L69–73).
  - rule은 rule cascade다. ε_β=0.5(wide), 0.05(narrow)이다(`gen_logs.py` L19).
  - D는 fold마다 inner_train에서 20k 전이로 한 번만 만든다(`gen_logs.py` L20).
- **BC** [11 p.4]: $`\max_\theta\sum\log\pi_\theta(a^*|o)`$. 마스크 softmax 교차엔트로피를 쓴다(L182–186).
- **naive offline DQN** [12 p.6–8]: $`y=r+(1-d)\max_{a'\in\mathcal A(s')}Q_{tgt}(s',a')`$(L169–170).
  - **외삽 오차(extrapolation error)**: 데이터에 없는 행동의 Q에 max가 걸려 과대추정된다 [12 p.8]. Fujimoto et al. 2019가 원 출처다.
- **offline DDQN**(α=0): 마스크 Double 타깃이다(L171–173).
- **CQL** [12 p.15]: 강의 식은 $`L=L_{DQN}+\alpha\,\mathbb E_{(s,a)\sim D}[\log\sum_{a'}e^{Q(s,a')}-Q(s,a)]`$다.
  - **구현은 두 가지가 다르다**(L176–178).
    - (i) logsumexp를 **유효 행동 $`\mathcal A(s)`$에서만** 계산한다.
    - (ii) 기본 TD 손실이 **Double-DQN 타깃 + Huber**다.
  - α∈{0, 0.1, 1, 3}을 썼다. 강의 실험은 α=1이다.
- **OPE**: IS, WIS, PDIS, DR(Jiang & Li 2016), DM(L218–250). Q̂는 FQE(MSE, 6k step, L189–209)다.
  - $`\rho_{0:t}=\prod\pi/\pi_\beta`$ [03 p.56; 12 p.25]
  - π가 결정적이라 $`\pi(a|s)=\mathbb 1[a=\pi(s)]`$다.
  - $`\epsilon_\beta>0`$이라 지지집합이 보장된다.
- **주의**: 조기 종료는 시뮬레이터의 inner_val $`J_\mu`$로 했다. 그래서 "순수 오프라인"은 아니다(RESULT.md §6).

---

## 8. 비RL·강의 범위 밖 기법

### 8.1 DP plug-in (`rl/dp_plugin.py`) — 분류를 정확히

- **무엇인가**
  - 실행 부분집합 $`S\subseteq\{1..K\}`$($`|S|\le B`$, K=3이면 8개)를 큰 것부터 처리하는 **역방향 귀납(backward induction)**이다(L26).
  - 각 단계는 **지도 회귀**로 적합한다. 그래서 FQI(Ernst et al. 2005) 계열의 **fitted backward induction**이다.
  - 전이 모형을 학습하지 않는다. 학습된 Q 회귀기 위에서 DP를 하는 것이다. 이 점에서 "model-based"라고 부르는 것은 부정확하다. 정확한 이름은 **"회귀 기반 근사 DP / batch-mode FQI"**다.
- **적합식**(L82–99)
  - $`\hat Q(S,\mathrm{SUBMIT}_j)=f_{S,j}(x,\Phi_S)`$, 타깃은 $`R_{ij}`$(soft, 학습 행)
  - $`\hat Q(S,\mathrm{CALL}_k)=g_{S,k}(x,\Phi_S)`$, 타깃은 $`-\mu c_{ik}+\hat V(S\cup k)`$
  - $`\hat V(S)=\max_{\text{valid}}\hat Q`$
  - 부트스트랩 타깃은 **학습부 안 5-fold OOF 예측**으로 만든다(cross-fitting, L73–80). in-sample max의 낙관 편향을 막기 위해서다.
- **회귀기**: ridge α∈{1, 10, 100, 1000}, HistGBM(L50–58). inner_val $`J_\mu`$로 고른 뒤 outer_train 전체로 다시 적합한다(L145–152).
- **결정 시점**에는 obs만 쓴다(L155–164). **참 보상을 쓰는 것은 `model='lookup'`뿐이다.** 이것은 clip 정체를 쓰는 특권 단위 테스트용 오라클이다(L30–36, L161).
- 정식화 근거로 [02 p.23](가치 반복)을 든다. 단 강의 DP는 P를 아는 경우이고, 여기서는 회귀 근사다.

### 8.2 CMDP 라그랑지안 (`phase2/reward/run_lag.py`) — **강의 범위 밖**

- **출처**
  - Altman 1999(CMDP)
  - Tessler et al. 2019(RCPO): 승수를 느린 시간 척도로 움직이는 방식
  - Ray et al. 2019(Safety Gym): Lagrangian PPO와 (1+λ) 정규화. 정규화는 공개 구현의 관례다. 논문 본문 수식은 확인하지 못했다.
- **문제**(L6): $`\max_\pi\mathbb E[\mathrm{IF}]\ \text{s.t.}\ \mathbb E[\mathrm{CR}]\ge\tau,\ \mathbb E[C]\le b_{cost}`$
  - 제약은 **기댓값(평균) 제약**이고, 표본(clip)별 제약이 아니다.
- **라그랑지안**(L7): $`\mathcal L(\pi,\lambda)=\mathbb E[\mathrm{IF}]+\lambda_{CR}(\mathbb E[\mathrm{CR}]-\tau)-\lambda_C(\mathbb E[C]-b_{cost})`$, $`\lambda\ge0`$
  - CR은 하한 제약이라 +, 비용은 상한 제약이라 −다.
- **primal**: 에피소드 종료 보상을 스칼라화한다(L53–56). 이것을 M=4 LOO REINFORCE로 최대화한다.
```math
r=\frac{\mathrm{IF}_i+\lambda_{CR}\mathrm{CR}_i-\lambda_C\,C_i}{1+\lambda_{CR}}
```
  - 학습 env는 μ=0이다. 비용은 λ_C로만 들어간다(L106).
  - IF_i와 CR_i는 각각 w=1, w=0 분해 soft 보상이다(L100–102).
- **dual**: 배치 평균을 EMA 0.9로 추정한 위반량에 사영 경사 상승을 한다(L63–70).
```math
\lambda_{CR}\leftarrow\max(0,\lambda_{CR}+10\,\eta_d(\tau-\widehat{\mathrm{CR}})),\qquad \lambda_C\leftarrow\max(0,\lambda_C+10\,\eta_d(\hat C-b_{cost}))
```
  - 위반이 양수면 승수가 커진다.
  - 실제 사용값은 $`\eta_d=0.01`$이다(jobs_A3.txt). 코드 기본값 0.1과 다르다.
- **checkpoint**: inner_val에서 두 제약을 모두 만족하는 것 중 IF가 최대인 것을 고른다. 없으면 위반이 최소인 것을 고른다(L82–84).
- **결과 해석의 핵심**: 평균 제약은 OOF에서 29/30 충족했다. 하지만 clip별 $`\mathrm{CR}_i\ge\tau`$ 충족은 69–74%였다. "평균 충족 ≠ 표본별 충족"이다(REWARD_EXPERIMENTS.md).

---

## 9. SeqEditEnv (실제 순차 편집, `phase2/seqenv/`)

- **전이**: $`x_{t+1}=f_{a_t}(x_t,q)`$. f는 실제 newarch 라우터와 도구다. 편집 결과 오디오가 다음 입력이 된다. **CascadeEnv와 달리 진짜 연쇄다.**
- **실제로 실행한 행동**(`tree.py` L23, L113–134; `route_worker.py` L100–136)

| 행동 | 구현 | 비고 |
|---|---|---|
| INITIAL_EDIT | t=0에서 route(x₀, q), V40L 설정 | 120 clip |
| INITIAL_RETRY | 같은 S0에서 seed 7로 재실행 | smoke 15 clip만. run 분산 기준선 |
| REROUTE | route(x_t, q): 현재 출력을 입력으로 라우터를 처음부터 다시 돈다 | |
| **REPAIR_VERIFY** | (1) 라우터 LLM이 지시문에서 확인 질문을 만든다(`_FC_ASK`). (2) Omni 청취기가 원본 x₀와 현재 x_t를 듣고 yes/no로 답한다(`_FC_LISTEN`). (3) 'no'가 있으면 수리 요청(`_FC_FIX`)을 지시문 끝에 붙여 route(x_t)를 돈다. 없으면 no-op이다 | 라우터의 **최종 확인(self-check) 부품을 바깥에서 조합**한 것이다. 덱에서 "SELF_CHECK"로 부른다면 코드명이 REPAIR_VERIFY임을 각주로 적는다. no-op 비율 70% |
| UNDO | x_{t+1}=x_{t−1}, 비용 0 | 부모 노드의 STOP 값으로 평가 |
| STOP | 제출 | 모든 노드에서 가능 |
| SWITCH_TOOL | **구현하지 않았다**(뺐다). 외부에서 도구 금지를 주입할 인터페이스가 없다 | |
| ADJUST_PARAMETER | **보류**. 인자를 정할 정책 근거가 없다 | |

- **preserve는 행동이 아니라 결정적 종료 후처리다.**
  - 행동은 `preserve=False`로 실행한다.
  - STOP하면 $`x_{final}=\mathrm{preserve}(x_T,x_0,\cup\text{spans})`$를 적용한다. 길이를 바꾼 편집이 경로에 있으면 건너뛴다(`route_worker.py` L100–114, `tree.py` L136–146).
  - 노드 점수는 모두 "그 노드에서 STOP했을 때(preserve 뒤)" 출력의 점수다.
- **보상**
  - STOP 시 같은 judge로 매긴 w·IF+(1−w)·CR(×100)에서 μ·(실측 편집 시간, 분)을 뺀다.
  - **비용은 실측 시간**(라우터 LLM, 청취기, 도구, 기타)이다. Phase 1의 NNLS 도구 횟수 모형과 다르다(`seqenv.py` `load_cache`, `load_from_nodes`).
- **규모와 결론**
  - 120 clip, 노드 735, 실제 전이 615회.
  - 사전 등록한 게이트 G1–G5가 모두 미달했다. 그래서 **SeqEditEnv에서 RL 학습은 하지 않았다**(SEQUENTIAL_MDP_V2.md §6, GATE_FINAL_RESULTS.md).
- **코드 불일치**: §11 참조.

---

## 10. 강의 예제 ↔ 구현 대응 요약

덱 60장(A18)과 `docs/CODE_PROVENANCE.md`에 정리했다.

---

## 11. 문서–코드 불일치 목록 (정답 = 코드)

| # | 위치(문서) | 문서 내용 | 실제(코드/데이터) | 덱에 쓸 값 |
|---|---|---|---|---|
| 1 | MDP_FORMULATION §2 표 | $`x_i`$ ≈ 55차원 | 32+3+19 = **54** (`featurize.py`, table_meta) | 54 |
| 2 | MDP_FORMULATION §2.2 | $`d_\phi\approx22`$ | **30** (`phi_names`) | 30; obs 합계 **149** |
| 3 | MDP_FORMULATION §4.2 | 단가 = 캐시 미적중 호출 시간 **중앙값**(SAM ≈29.9 s, DSP ≈6.7 s), llm 포함 | wall을 호출 수에 **NNLS 회귀**(5% trim). SAM 10.03, DSP 1.80, read 1.50, auk 6.70, **llm·tta·other = 0 s** (`unit_costs.py` L31–36, mu_star.json) | NNLS 모형. "LLM 시간은 비용 0"을 한계로 명시 |
| 4 | MDP_FORMULATION §4.4 | μ* ≈ 0.066/분(wall 추정), `config/mu_star.json` | 동결값 **μ*=0.10186/분**(tool 모형), wall 기준 0.0824. 파일은 `data/mu_star.json` | 0.102/분 |
| 5 | MDP_FORMULATION §6 | test500 겹침 53개 → 1,633, RL-dev ≈1,333 | 겹침 **39** → pool 1,647, **RL-dev 1,347**, RL-test 300 (`splits_report.md`) | 1,347 / 300 |
| 6 | ddqn.py docstring, 강의 | 손실 MSE [06 p.15] | **Huber**(smooth L1) + grad clip 10 | "Huber(강의 MSE에서 변경)" |
| 7 | THEORY_NOTES A8, folder 이름 "GRPO식" | GRPO = (r−mean)/std [09 p.49] | **LOO 평균, std 정규화 없음 = RLOO** | "RLOO(GRPO식 그룹 기준선의 LOO 변형)" |
| 8 | 강의 CQL [12 p.15] | logsumexp over 모든 a′, L_DQN | **유효 행동 A(s)만**, 기본 손실 **Double DQN + Huber** | 변경 사항 명시 |
| 9 | ex022 / [09 p.30] | $`V^{targ}=r+\gamma V(s')`$, c1=1, 엔트로피 없음, 공유 fc1 | $`V^{targ}=\hat A+V_{old}`$(λ-return), c1=0.5, c2 격자, **분리 actor/critic**, advantage 정규화, minibatch 256 | 코드 값 |
| 10 | `seqenv.py` L21 ACTIONS | {INITIAL_EDIT, **REPAIR**, REROUTE, **RETRY**, UNDO, STOP} | 실제 실행(tree.py)은 INITIAL_EDIT, INITIAL_RETRY(S0·15 clip만), REROUTE, **REPAIR_VERIFY**, (UNDO/STOP은 노드값으로 평가). seqenv.py의 오프라인 로더는 파일럿 이전 형식이라 미갱신 | tree.py 기준 행동 집합 |
| 11 | SeqEditEnv 보상 vs Phase 1 | — | seqenv는 ×100 단위. NaN이면 다른 항으로 대체($`N/N_{IF}`$ 배율 없음). 비용은 STOP 때 한 번에 뺌. 실측 시간 비용 | 두 환경의 보상 정의가 다름을 명시 |
| 12 | run_lag.py 기본값 | lr_dual 0.1 | 본실험 **0.01**(파일럿에서 0.05·0.2는 쌍대 과충돌로 붕괴) | 0.01 |
| 13 | ddqn.py docstring [06 p.30–32] | ε-greedy 근거 | ex016은 에피소드 단위 0.08→0.01. 구현은 **step 단위 1.0→0.05 / 20k step** | 코드 값 |
| 14 | x6lib.py q_loss docstring | "[12 p.6, 06 p.?]" | 자리표시자. 올바른 인용은 [06 p.15], [12 p.6–8] | — |
| 15 | THEORY_NOTES A8 | GRPO를 [09 p.49; 08 p.35]에 인용 | 08 p.35 슬라이드 본문은 "Which method to use"이고, GRPO는 하단 참고문헌 줄에만 있다 | [09 p.49]만 인용 |
| 16 | THEORY_NOTES B2·B3·B10 | γ를 val에서 고름; 보상 = micro 통과 개수 | γ=1 고정, **macro 분해 보상**(MDP v2가 우선한다고 명시) | 코드 값 |
| 17 | RESOURCES / 과제 서술 | "GPU는 SeqEditEnv 편집·judge에만" | Phase 2 상태 표현 실험의 bge/e5/CLAP 특징 추출은 **로컬 RTX 5070 Laptop GPU**에서 했다(STATE_EXPERIMENTS.md L43) | 정정해서 표기 |
| 18 | 발표 문구 일반 | "test 성능" | 대조 당시(11/28) RL-test는 평가 전이었다(FREEZE.json·test_once.json 없음). 이후 2026-12-07 FREEZE 후 1회 평가(aecrl/runs/final/FINAL_TEST.md, 덱 A20) | OOF 수치는 "RL-dev 5-fold OOF", test 수치는 "RL-test 300 1회 평가"로 구분 |
| 19 | REINFORCE THEORY 표기 | baseline 학습 | critic은 정책 갱신 **후**에 갱신한다. 정책은 갱신 전 V(detach)를 쓴다 | 코드 순서 |
| 20 | CMDP (1+λ) 정규화 출처 | "Ray et al. 2019" | Safety Gym 공개 구현(safety-starter-agents)의 관례로 알려져 있다. 논문 본문 수식은 이번에 확인하지 못했다 | "Safety Gym 구현 관례" |

**검증했으나 문제가 없는 항목**
- 마스크를 모든 경로에 일관되게 적용했다.
- terminal에서 부트스트랩하지 않는다(DDQN `(1−d)`, GAE `nonterm`, offline `torch.where(d>0,0,q2)`).
- 분해 보상의 평균이 공식 J와 같다(assert).
- 특징과 보상 상수는 바깥 학습부에서만 적합했다.
- checkpoint를 복원하면 결정이 재현된다(각 RESULT.md).
