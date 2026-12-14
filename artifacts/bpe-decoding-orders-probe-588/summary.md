# BPE Decoding-Order Legality and Diversity Probe (#588)

*Shared by every arm: 1 token per pass, plain carry-over, `temperature = 1.0`, `top_p = 1.0`, `tables = False`, `lookahead = False`, `repair = False`, 60 draws per `(checkpoint, order, guidance)` across 5 asks × 3 seeds.*

## Pretrained Ettin 17M, all-global WSD cooldown (#580) — unguided (`g = 1.0`)

| Decoding order | Code ID | 5-ask legal | 4-ask in-support legal | High-win (12/24 & 0.531) legal | Unreadable | Err / team | Distinct LU (12/24 / 0.531) | 5-team eff. species (high-win) | 214k copies | Stat Align fights moves (would repair) | Mid-slot `[PAD]` | Sec / arm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-2 margin set after species | `species_then_margin` | 71.7% (43/60) | 89.6% | 91.7% | 20.0% | 0.32 | 43/48 (11/11) | 13.46 (11.42) | 0.0% | 11.1% (19.4%) | 3.73% | 145.1s |
| Confidence set after species | `species_then_confidence` | 71.7% (43/60) | 89.6% | 100.0% | 20.0% | 0.28 | 23/48 (6/5) | 9.90 (7.89) | 0.0% | 11.1% (14.6%) | 2.86% | 133.6s |
| Species-first order | `species_first` | 66.7% (40/60) | 83.3% | 95.8% | 20.0% | 0.35 | 39/48 (10/8) | 15.63 (11.49) | 0.0% | 10.4% (17.0%) | 1.67% | 72.3s |
| Confidence order | `confidence` | 65.0% (39/60) | 81.2% | 91.7% | 20.0% | 0.35 | 19/48 (5/7) | 8.46 (7.16) | 0.0% | 10.1% (13.2%) | 1.73% | 120.4s |
| Left-to-right order | `left_to_right` | 63.3% (38/60) | 79.2% | 83.3% | 20.0% | 0.38 | 45/48 (11/11) | 15.98 (13.83) | 0.0% | 13.2% (19.8%) | 1.96% | 72.9s |
| Lowest entropy | `entropy` | 63.3% (38/60) | 79.2% | 75.0% | 20.0% | 0.37 | 44/48 (12/9) | 14.88 (11.95) | 0.0% | 16.7% (27.1%) | 2.66% | 144.7s |
| Random permutation | `random_perm` | 61.7% (37/60) | 77.1% | 83.3% | 20.0% | 0.47 | 38/48 (10/6) | 12.53 (9.58) | 0.0% | 17.7% (29.2%) | 6.17% | 74.0s |
| Top-2 probability margin | `margin` | 56.7% (34/60) | 70.8% | 79.2% | 21.7% | 0.52 | 42/47 (12/9) | 14.18 (11.79) | 0.0% | 8.5% (15.2%) | 2.80% | 142.7s |
| Position-tempered confidence, temperature 1 | `tempered_confidence_t1` | 53.3% (32/60) | 66.7% | 87.5% | 20.0% | 0.57 | 36/48 (8/7) | 13.87 (11.39) | 0.0% | 16.7% (24.3%) | 5.20% | 129.0s |

## Pretrained Ettin 17M, all-global WSD cooldown (#580) — guided (`g = 2.0`)

| Decoding order | Code ID | 5-ask legal | 4-ask in-support legal | High-win (12/24 & 0.531) legal | Unreadable | Err / team | Distinct LU (12/24 / 0.531) | 5-team eff. species (high-win) | 214k copies | Stat Align fights moves (would repair) | Mid-slot `[PAD]` | Sec / arm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confidence set after species | `species_then_confidence` | 80.0% (48/60) | 100.0% | 100.0% | 20.0% | 0.20 | 21/48 (5/2) | 10.65 (6.79) | 0.0% | 16.3% (19.8%) | 3.41% | 271.4s |
| Left-to-right order | `left_to_right` | 71.7% (43/60) | 89.6% | 95.8% | 20.0% | 0.30 | 42/48 (12/10) | 14.73 (12.84) | 0.0% | 14.2% (22.9%) | 0.81% | 145.1s |
| Species-first order | `species_first` | 70.0% (42/60) | 87.5% | 87.5% | 20.0% | 0.32 | 35/48 (7/8) | 13.87 (10.20) | 0.0% | 16.0% (25.3%) | 0.95% | 147.9s |
| Top-2 margin set after species | `species_then_margin` | 70.0% (42/60) | 87.5% | 91.7% | 20.0% | 0.33 | 35/48 (9/7) | 13.48 (9.35) | 0.0% | 12.2% (20.5%) | 2.32% | 275.3s |
| Confidence order | `confidence` | 70.0% (42/60) | 87.5% | 100.0% | 20.0% | 0.30 | 11/48 (2/2) | 11.07 (6.21) | 0.0% | 11.1% (14.9%) | 3.87% | 273.3s |
| Position-tempered confidence, temperature 1 | `tempered_confidence_t1` | 63.3% (38/60) | 79.2% | 87.5% | 20.0% | 0.43 | 36/48 (9/5) | 14.57 (10.44) | 0.0% | 8.0% (17.0%) | 4.19% | 280.1s |
| Conditional-decoupled Top-2 probability margin | `cond_margin` | 63.3% (38/60) | 79.2% | 87.5% | 21.7% | 0.48 | 41/47 (10/11) | 14.22 (10.60) | 0.0% | 9.2% (17.0%) | 4.60% | 333.0s |
| Top-2 probability margin | `margin` | 61.7% (37/60) | 77.1% | 91.7% | 20.0% | 0.48 | 40/48 (11/8) | 14.65 (11.42) | 0.0% | 8.7% (18.1%) | 4.82% | 294.3s |
| Lowest entropy | `entropy` | 58.3% (35/60) | 72.9% | 79.2% | 20.0% | 0.52 | 41/48 (11/9) | 13.33 (9.04) | 0.0% | 12.8% (20.1%) | 4.38% | 300.5s |
| Conditional-decoupled Lowest entropy | `cond_entropy` | 55.0% (33/60) | 68.8% | 79.2% | 20.0% | 0.55 | 44/48 (10/12) | 14.93 (10.94) | 0.0% | 12.2% (21.2%) | 4.38% | 363.5s |
| Random permutation | `random_perm` | 51.7% (31/60) | 64.6% | 75.0% | 20.0% | 0.55 | 39/48 (10/7) | 15.22 (11.50) | 0.0% | 12.8% (20.1%) | 3.87% | 146.0s |

## Small from-scratch [CLS] + [EOS]-padded BPE, WSD cooldown (#594) — unguided (`g = 1.0`)

| Decoding order | Code ID | 5-ask legal | 4-ask in-support legal | High-win (12/24 & 0.531) legal | Unreadable | Err / team | Distinct LU (12/24 / 0.531) | 5-team eff. species (high-win) | 214k copies | Stat Align fights moves (would repair) | First `[EOS]` pos | Sec / arm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Left-to-right order | `left_to_right` | 35.0% (21/60) | 33.3% | 50.0% | 11.7% | 0.98 | 44/53 (12/7) | 14.25 (13.39) | 0.0% | 7.9% (14.5%) | 231.2 | 25.9s |
| Lowest entropy | `entropy` | 33.3% (20/60) | 33.3% | 41.7% | 28.3% | 0.75 | 33/43 (7/7) | 13.28 (10.97) | 0.0% | 13.6% (22.5%) | 229.2 | 81.7s |
| Top-2 probability margin | `margin` | 28.3% (17/60) | 29.2% | 45.8% | 23.3% | 1.02 | 40/46 (8/12) | 13.51 (13.32) | 0.0% | 14.9% (25.0%) | 232.2 | 78.4s |
| Position-tempered confidence, temperature 1 | `tempered_confidence_t1` | 21.7% (13/60) | 18.8% | 25.0% | 28.3% | 1.12 | 41/43 (8/9) | 14.43 (13.38) | 0.0% | 16.3% (30.6%) | 232.1 | 69.2s |
| Random permutation | `random_perm` | 18.3% (11/60) | 20.8% | 33.3% | 33.3% | 1.28 | 36/40 (8/6) | 14.49 (9.95) | 0.0% | 18.3% (35.8%) | 233.6 | 24.4s |
| Confidence order | `confidence` | 10.0% (6/60) | 6.2% | 8.3% | 90.0% | 0.90 | 4/6 (2/0) | 7.33 (3.37) | 0.0% | 0.0% (5.6%) | 178.1 | 67.2s |

## Small from-scratch [CLS] + [EOS]-padded BPE, WSD cooldown (#594) — guided (`g = 2.0`)

| Decoding order | Code ID | 5-ask legal | 4-ask in-support legal | High-win (12/24 & 0.531) legal | Unreadable | Err / team | Distinct LU (12/24 / 0.531) | 5-team eff. species (high-win) | 214k copies | Stat Align fights moves (would repair) | First `[EOS]` pos | Sec / arm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confidence order | `confidence` | 60.0% (36/60) | 52.1% | 100.0% | 40.0% | 0.40 | 12/36 (6/4) | 8.07 (7.63) | 0.0% | 0.0% (0.5%) | 209.3 | 125.1s |
| Lowest entropy | `entropy` | 43.3% (26/60) | 45.8% | 75.0% | 26.7% | 0.73 | 25/44 (6/6) | 10.23 (9.12) | 0.0% | 8.3% (14.8%) | 222.8 | 145.6s |
| Conditional-decoupled Top-2 probability margin | `cond_margin` | 40.0% (24/60) | 39.6% | 54.2% | 20.0% | 0.80 | 34/48 (11/5) | 10.79 (9.15) | 0.0% | 8.3% (21.2%) | 235.9 | 152.2s |
| Conditional-decoupled Lowest entropy | `cond_entropy` | 38.3% (23/60) | 37.5% | 50.0% | 33.3% | 0.87 | 25/40 (6/5) | 11.05 (9.24) | 0.0% | 8.8% (18.8%) | 222.7 | 159.8s |
| Left-to-right order | `left_to_right` | 36.7% (22/60) | 35.4% | 45.8% | 5.0% | 0.98 | 46/57 (8/9) | 14.19 (10.68) | 0.0% | 10.8% (16.7%) | 233.2 | 47.6s |
| Position-tempered confidence, temperature 1 | `tempered_confidence_t1` | 36.7% (22/60) | 37.5% | 54.2% | 21.7% | 1.00 | 33/47 (8/6) | 11.51 (9.21) | 0.0% | 10.6% (17.4%) | 235.8 | 130.9s |
| Top-2 probability margin | `margin` | 30.0% (18/60) | 29.2% | 41.7% | 26.7% | 0.98 | 31/44 (7/7) | 11.61 (10.49) | 0.0% | 6.4% (12.9%) | 234.8 | 141.4s |
| Random permutation | `random_perm` | 25.0% (15/60) | 22.9% | 25.0% | 28.3% | 1.23 | 35/43 (9/8) | 13.85 (10.39) | 0.0% | 7.8% (17.4%) | 234.2 | 48.0s |

