# ACTIVE_EDITING_MDP — Budgeted Active Audio Editing의 정식화 (POMDP)

작성 2026-11-30. 표기는 `~/aecrl/audit/THEORY_NOTES.md`를 따른다(MDP $`(S,A,P,R,\gamma)`$ [01 p.29]; Bellman [02 p.13, p.16]; 탐험·밴딧 [05]; DQN/DDQN [06]; REINFORCE [07]; PPO [09]).

## 1. 숨은 상태와 관측

- 숨은 상태: $`\bar s_t=(x_0, GT, c, L_t, \mathcal Z_t, h_t, b_t)`$. $`x_0`$ = 원본 혼합, GT = 정답 오디오, $`c`$ = 지시문(과제 유형, 질의 A/B), $`L_t\in\{0,1,2,3\}^{20}`$ = 반칸 레벨, $`\mathcal Z_t`$ = 지금까지 받은 Read 관측, $`h_t`$ = 행동 이력, $`b_t`$ = 남은 예산(단계 수 $`H-t`$, 계산 초 $`C_{\max}-\sum c`$).
- 정책이 보는 것: $`s_t=(c,\ \phi(y_t),\ \mathcal Z_t,\ h_t,\ b_t)`$. 지시문, 현재 오디오 특징, 획득한 정보, 행동 이력, 남은 예산이다. **GT와 대상의 실제 위치는 보이지 않는다.** 그래서 이 문제는 POMDP다. 관측 이력 $`s_t`$를 상태로 쓰는 MDP로 다룬다(belief 대신 충분 통계에 가까운 이력 특징).

## 2. 행동 $`A = A_{read}\cup A_{edit}\cup\{\text{STOP},\text{UNDO}\}`$ (38개, 마스크)

- $`A_{read}`$ = {DETECT(A), DETECT(B), DESCRIBE(A)}
- $`A_{edit}`$ = {검출 항목 j ∈ {1,2,3} × 도구 {MUTE, VOL−12} × 질의 {A,B}} ∪ {1 s 칸 10개 × 도구} ∪ {전역 VOL−12}
- 인자(구간)는 행동 id로 이산화한다. 검출 항목 편집의 구간은 **관측에서** 온다. 그래서 같은 행동 id라도 이전 Read에 따라 실제 편집이 달라진다. 정보와 편집이 이어지는 지점이 바로 여기다.

## 3. 전이 $`P`$ (인스턴스가 정해지면 결정적)

- Read: $`x_{t+1}=x_t`$, $`\mathcal Z_{t+1}=\mathcal Z_t\cup\{(a_t,\ \text{observe}(x_t,a_t),\ t)\}`$. observe는 실제 CLAP 계산이다(CONTROLLED_ENV_DESIGN §4).
- Edit: $`L_{t+1}=\text{apply}(L_t,a_t)`$, $`x_{t+1}=g(L_{t+1})\cdot x_0`$. 관측은 유지되지만 stale 표시가 늘어난다.
- UNDO: $`L_{t+1}=L_{t-1}`$(마지막 편집 전). STOP: 종료.
- 정책 입장에서는 인스턴스 분포 때문에 확률적이다($`P(s'|s,a)`$는 같은 관측 이력을 가진 인스턴스들에 대한 평균).

## 4. 보상과 목적

- $`r_t=-\lambda\,c(a_t)+\mathbb 1[\text{종료}]\cdot Q(y_T)`$. Q는 정답 대비 dB 개선(CONTROLLED_ENV_DESIGN §5). **Read 자체에는 양의 보상이 없다.** Read의 가치는 뒤의 편집이 좋아져야만 나타난다.
- $`\gamma=1`$, 최대 $`H`$ 단계(H번째 행동 뒤 강제 STOP). 주 설정은 $`H=4`$, $`\lambda=1`$ dB/s다. 실험 B에서 $`H=1..5`$, 민감도로 $`\lambda\in\{0.25, 1, 4\}`$를 본다.
- 목적: $`J(\pi)=\mathbb E_{\text{인스턴스}}\big[\sum_t r_t\big]=\mathbb E[Q]-\lambda\,\mathbb E[\text{비용}]`$.

## 5. Bellman과 상한

- 인스턴스마다 전이가 결정적이므로, 정답을 아는 신탁(oracle)은 $`V^\star_{or}(\bar s)=\max\{Q(\bar s),\ \max_a[-\lambda c(a)+V^\star_{or}(f_a(\bar s))]\}`$를 완전 탐색(메모이즈 DP)으로 정확히 구한다. **이것은 미래를 아는 상한이고 배포할 수 없다.**
- 배포 가능한 최적은 관측 이력 위의 Bellman 최적 $`Q^\star(s,a)=\mathbb E[r+\max_{a'}Q^\star(s',a')\mid s,a]`$다. 기대는 같은 관측을 주는 인스턴스들에 대해 취한다. 작은 결정적 버전(인스턴스 집합 고정, H=3, 행동 부분집합)에서는 관측 이력 트리를 펼쳐 정확히 계산할 수 있다. 표 기반 Q-learning [04 p.33]이 이 값에 수렴하는지로 구현을 검증한다.

## 6. 근시안 vs 비근시안 (무엇을 시험하나)

- Read의 즉시 보상은 $`-\lambda c<0`$다. 즉시 이득만 보는 greedy는 절대 읽지 않는다. 읽기의 가치는 $`Q^\star(s,\text{READ})-Q^\star(s,\text{best edit})`$로, 미래 편집을 통해서만 나타난다.
- 비근시안 구조가 생길 수 있는 곳:
  1. 읽기 → 그 결과로 편집. 두 단계 의존이다.
  2. 예산 H가 작으면 "읽기에 한 단계를 쓸 것인가, 맹목 편집을 하나 더 할 것인가"의 교환.
  3. 편집 뒤 관측이 stale해져 다시 읽을지.
  4. compound에서 두 질의 중 무엇을 먼저 읽을지.
  5. absent에서 읽은 뒤 멈출지(정보로 손해를 피함).
- 이것이 **1단계 정책(밴딧)이나 고정 규칙("항상 읽고 상위 n개 편집")으로 충분한지**가 핵심 질문이다. 충분하면 RL은 필요 없다.
