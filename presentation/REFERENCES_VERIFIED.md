# REFERENCES_VERIFIED — 실제로 쓴 참고문헌만

작성 2026-11-28.

**검증 수준 표기**
- **[웹]**: 이번 작업에서 arXiv 페이지나 검색으로 직접 확인했다.
- **[슬라이드]**: 강의 슬라이드에 서지가 인쇄되어 있어 대조했다.
- **[표준]**: 널리 알려진 고전 서지이고, 저자·제목·연도·venue를 확인했다. DOI나 arXiv id는 기억에 근거하며, 덱 최종본 전에 한 번 더 클릭으로 확인하기를 권한다.
- **[미검증]**: 프로젝트 문서에 적힌 값을 옮겼고, 이번에 확인하지 않았다.

**"사용처"** 열은 해당 문헌이 실제로 인용된 코드나 문서다. 덱에는 사용처가 있는 것만 싣는다.

## A. 교재·강의

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 1 | Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. | MDP, Bellman, MC/TD 일반 배경 | [표준] |
| 2 | 강의자료: Fall 2026 RL slides 01–13 (서강대). 각 장의 최신판 | 모든 수식 인용 | 직접 렌더링 |

## B. 가치 기반·정책 경사

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 3 | Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533. doi:10.1038/nature14236 | DQN (재현 버퍼, 타깃망) | [표준] |
| 4 | van Hasselt, H., Guez, A., & Silver, D. (2016). Deep Reinforcement Learning with Double Q-Learning. *AAAI-16*. arXiv:1509.06461 | `ddqn.py` Double 타깃 | [슬라이드] 06 p.36에 "AAAI 2016"이 인쇄됨 + [표준] |
| 5 | Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256. doi:10.1007/BF00992696 | REINFORCE | [표준] |
| 6 | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347 | `ppo.py` | [표준] |
| 7 | Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR 2016*. arXiv:1506.02438 | GAE λ=0.95 | [슬라이드] 09 p.38에 "Schulman et al., 2015"(arXiv 연도)로 인쇄됨 + [표준] |
| 8 | Kool, W., van Hoof, H., & Welling, M. (2019). Buy 4 REINFORCE Samples, Get a Baseline for Free! *ICLR 2019 Workshop: Deep RL Meets Structured Prediction* (drlStructPred). arXiv 판 없음(OpenReview) | `reinforce.py` LOO 그룹 기준선(RLOO) | [웹] 저자 포스터와 workshop 목록으로 확인 |
| 9 | Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300 | GRPO 개념 (강의 09 p.49) | [슬라이드] 09 p.49에 "Shao et al., 2024, arXiv:2402.03300"이 인쇄됨 |
| 10 | Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., & Lin, M. (2025). Understanding R1-Zero-Like Training: A Critical Perspective. arXiv:2503.20783 ("Dr. GRPO") | std 정규화를 뺀 근거 (`reinforce.py` docstring) | [웹] arXiv 확인 |

## C. 밴딧·오프라인·OPE

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 11 | Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. *WWW 2010*, 661–670. arXiv:1003.0146 | LinUCB | [표준] |
| 12 | Agrawal, S., & Goyal, N. (2013). Thompson Sampling for Contextual Bandits with Linear Payoffs. *ICML 2013* (PMLR 28). arXiv:1209.3352 | LinTS | [표준] |
| 13 | Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). Conservative Q-Learning for Offline Reinforcement Learning. *NeurIPS 2020*. arXiv:2006.04779 | X6 CQL | [슬라이드] 12 p.15에 "Kumar, Zhou, Tucker & Levine, NeurIPS 2020"이 인쇄됨 |
| 14 | Fujimoto, S., Meger, D., & Precup, D. (2019). Off-Policy Deep Reinforcement Learning without Exploration. *ICML 2019*. arXiv:1812.02900 | 외삽 오차 설명 | [슬라이드] 12 p.8에 "Fujimoto, Meger & Precup, ICML 2019"가 인쇄됨 |
| 15 | Ernst, D., Geurts, P., & Wehenkel, L. (2005). Tree-Based Batch Mode Reinforcement Learning. *JMLR*, 6, 503–556. | DP plug-in(FQI) | [표준] |
| 16 | Jiang, N., & Li, L. (2016). Doubly Robust Off-policy Value Evaluation for Reinforcement Learning. *ICML 2016*. arXiv:1511.03722 | X6 DR OPE | [표준] |
| 17 | Levine, S., Kumar, A., Tucker, G., & Fu, J. (2020). Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems. arXiv:2005.01643 | OPE의 어려움 | [슬라이드] 12 p.25에 "Levine et al., 2020, Section 3"이 인쇄됨. 덱에서 OPE를 다룰 때만 싣는다 |

## D. 제약 MDP (강의 범위 밖)

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 18 | Altman, E. (1999). *Constrained Markov Decision Processes*. Chapman & Hall/CRC. | `run_lag.py` 정식화 | [표준] (ISBN은 확인하지 않음) |
| 19 | Tessler, C., Mankowitz, D. J., & Mannor, S. (2019). Reward Constrained Policy Optimization. *ICLR 2019*. arXiv:1805.11074 | 쌍대 변수의 느린 시간 척도 | [표준] |
| 20 | Ray, A., Achiam, J., & Amodei, D. (2019). Benchmarking Safe Exploration in Deep Reinforcement Learning. OpenAI technical report (Safety Gym). arXiv 판 없음 | Lagrangian PPO, (1+λ) 정규화 | [표준]. (1+λ) 정규화는 공개 구현에서 온 것이고, 논문 본문 식은 확인하지 못했다 |

## E. 라우팅·비용 인지 (정식화 아이디어 차용)

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 21 | Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176 | cascade MDP(멈춤/다음 호출) | [표준]. venue(TMLR)는 [미검증] |
| 22 | Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., & Stoica, I. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665 (ICLR 2025) | 비용–품질 Pareto 보고 방식 | [표준]. 저자 목록 전체는 [미검증] |
| 23 | OTC (arXiv:2504.14870), Router-R1 (arXiv:2506.09033) | MDP_FORMULATION §0의 차용 목록(도구 호출 벌점, 비용 보상 항) | [미검증]. RESOURCES_AND_LIT.md 값. 덱에 싣는다면 확인이 필요하다 |

## F. 데이터·특징 모델

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 24 | Ma, Z., Yan, R., Xu, R., et al. (2026). MMAE: A Massive Multitask Audio Editing Benchmark. arXiv:2606.07229 (저자 38명, 2026-06-05 제출) | **데이터·지표의 원 출처. 반드시 인용** | [웹] arXiv 확인 |
| 25 | Wu, Y., Chen, K., Zhang, T., Hui, Y., Berg-Kirkpatrick, T., & Dubnov, S. (2023). Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation. *ICASSP 2023*. arXiv:2211.06687 | **LAION-CLAP.** 실제로 쓴 모델은 `laion/clap-htsat-unfused`다(`phase2/state/extract_audio.py` L30) | [표준]. **Elizalde et al. 2023(MS-CLAP)은 쓰지 않았으므로 인용하지 않는다** |
| 26 | Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding. arXiv:2309.07597 | BGE: `BAAI/bge-small-en-v1.5` (`extract_text.py` L26) | [표준]. 저자 목록은 [미검증] |
| 27 | Wang, L., Yang, N., Huang, X., Jiao, B., Yang, L., Jiang, D., Majumder, R., & Wei, F. (2022). Text Embeddings by Weakly-Supervised Contrastive Pre-training. arXiv:2212.03533 | E5: `intfloat/e5-small-v2` (`extract_text.py` L26) | [표준] |

## G. 통계 (강의가 권장)

| # | 서지 | 사용처 | 검증 |
|---|---|---|---|
| 28 | Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep Reinforcement Learning at the Edge of the Statistical Precipice. *NeurIPS 2021*. arXiv:2108.13264 | 신뢰구간·IQM 권고 [10 p.30]. 프로젝트는 bootstrap CI만 썼다. IQM을 보고하지 않았다면 인용을 생략해도 된다 | [표준] |

## 인용하지 말 것

- **Elizalde et al. 2023 (MS-CLAP).** 사용한 모델이 LAION-CLAP이다.
- **GRPO를 "구현했다"고 인용하는 것.** 구현은 RLOO다. GRPO는 "강의에 나온 관련 기법"으로만 인용한다.
- **"AudioGenie".** RESOURCES_AND_LIT에서 존재를 확인하지 못했다.

## 웹 확인 출처

- [arXiv 2606.07229 (MMAE)](https://arxiv.org/abs/2606.07229)
- [arXiv 2503.20783 (Dr. GRPO)](https://arxiv.org/abs/2503.20783)
- [Kool et al. poster (ICLR 2019 workshop)](https://wouterkool.github.io/pdf/poster-buy-4-samples-free-baseline.pdf)
- [paperswithcode: Buy 4 REINFORCE samples](https://cs.paperswithcode.com/paper/buy-4-reinforce-samples-get-a-baseline-for)
