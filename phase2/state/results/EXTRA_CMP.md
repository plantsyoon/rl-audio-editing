# 차원 일치·동일 동역학 paired 비교 (ΔJ_μ = a − b, 층화 paired bootstrap 95%, Holm은 가족 내)

## μ=0.50·μ*

| a | b | 비교 | ΔJ_μ [95%] | Holm p |
|---|---|---|---|---:|
| S1_bge | full | 같은 149차원: SVD32 → bge PCA32 | -0.62 [-0.96, -0.29] | 0.001 |
| S1_e5 | full | 같은 149차원: SVD32 → e5 PCA32 | -0.63 [-0.95, -0.32] | 0.000 |
| S1_clapt | full | 같은 149차원: SVD32 → CLAP-text PCA32 | -0.54 [-0.88, -0.20] | 0.007 |
| S1_bge | S1_bge_rp | PCA32 vs 고정 random projection 32 | +0.06 [-0.24, +0.35] | 0.964 |
| S2_bge | full_noise32 | 같은 181차원: +bge PCA32 vs +잡음32 | +0.11 [-0.20, +0.41] | 0.964 |
| S2_clapt | full_noise32 | 같은 181차원: +CLAP-text PCA32 vs +잡음32 | +0.33 [+0.02, +0.64] | 0.113 |
| TA_clap | full_noise32 | 같은 181차원: +CLAP-audio PCA32 vs +잡음32 | +0.16 [-0.17, +0.48] | 0.969 |
| TA_clap | TA_clap_rp | CLAP-audio PCA32 vs RP32 | +0.02 [-0.23, +0.27] | 0.969 |
| TA_dsp | full | +dsp 13 | -0.38 [-0.65, -0.11] | 0.020 |
| TA_all | full | +오디오 전체 55 | -0.64 [-0.98, -0.30] | 0.004 |
| TA_nophi | TSC | Φ 없음: text vs text+audio | -0.17 [-0.54, +0.18] | 0.969 |
| A_only | TSC | Φ 없음: audio vs text | -1.92 [-2.41, -1.43] | 0.000 |

## μ=0.00·μ*

| a | b | 비교 | ΔJ_μ [95%] | Holm p |
|---|---|---|---|---:|
| S1_bge | full | 같은 149차원: SVD32 → bge PCA32 | -0.19 [-0.47, +0.08] | 0.520 |
| S1_e5 | full | 같은 149차원: SVD32 → e5 PCA32 | -0.11 [-0.37, +0.15] | 0.798 |
| S1_clapt | full | 같은 149차원: SVD32 → CLAP-text PCA32 | -0.39 [-0.66, -0.11] | 0.032 |
| S1_bge | S1_bge_rp | PCA32 vs 고정 random projection 32 | -0.04 [-0.30, +0.23] | 0.798 |
| S2_bge | full_noise32 | 같은 181차원: +bge PCA32 vs +잡음32 | +0.24 [-0.02, +0.50] | 0.292 |
| S2_clapt | full_noise32 | 같은 181차원: +CLAP-text PCA32 vs +잡음32 | +0.36 [+0.12, +0.61] | 0.023 |
| TA_all | full | +오디오 전체 55 | +0.01 [-0.26, +0.28] | 0.917 |
| TA_nophi | TSC | Φ 없음: text vs text+audio | -0.17 [-0.42, +0.07] | 0.306 |
| A_only | TSC | Φ 없음: audio vs text | -0.68 [-1.00, -0.36] | 0.001 |
