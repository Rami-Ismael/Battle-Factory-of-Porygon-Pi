# BPE sampling comparison across cooled checkpoints

Every arm ran with frozen weights, 1 token per pass, `top_p = 1.0`, and default unconstrained sampling with no legal construction tables or repair.

## Pretrained Ettin 17M, all-global clean 1/t ELBO Warmup-Stable-Decay cooldown

Checkpoint `enc_mdlm_full_17m_allglobal_wsd_cooldown.pt` with SHA-256 prefix `84d68f02de28`.
Advancing shortlist to Battle Stage 1: Guidance 2.0, confidence order (`ettin_conf_g2_t1`); Uniform random order, guidance 2.0 (`ettin_rand_g2_t1`); Species-first temperature 1.25, sets guidance 2.0 and temperature 0.75 (`ettin_stc_gsp10_tsp125_tset075`).

| Role | Reader name | Code ID | Legal `12/24` | Legal `0.531` | `eff5` `12/24` | `eff5` `0.531` | Distinct LU `12/24` / `0.531` | Line-up copy | Set copy | Exact copy | Redraw delta `eff5` | Gate A |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| control | Guidance 2.0, confidence order | `ettin_conf_g2_t1` | 100.0% | 100.0% | 6.46 | 6.53 | 3 / 3 | 100.0% | 0.5% | 0.0% | +0.00 | Pass |
| reference | Guidance 1.0, confidence order | `ettin_conf_g1_t1` | 81.6% | 89.2% | 7.18 | 7.35 | 6 / 12 | 99.7% | 0.0% | 0.0% | +0.24 | Pass |
| candidate | Guidance 1.5, confidence order | `ettin_conf_g15_t1` | 90.3% | 100.0% | 8.56 | 6.61 | 14 / 3 | 100.0% | 0.0% | 0.0% | +0.02 | Pass |
| candidate | Species-first temperature 1.0, sets guidance 2.0 and temperature 0.75 | `ettin_stc_gsp10_tsp100_tset075` | 99.7% | 100.0% | 8.55 | 7.69 | 23 / 22 | 99.7% | 0.0% | 0.0% | -0.01 | Pass |
| candidate | Species-first temperature 1.125, sets guidance 2.0 and temperature 0.75 | `ettin_stc_gsp10_tsp1125_tset075` | 98.6% | 99.3% | 9.03 | 8.12 | 35 / 31 | 99.7% | 0.0% | 0.0% | -0.01 | Pass |
| candidate | Species-first temperature 1.25, sets guidance 2.0 and temperature 0.75 | `ettin_stc_gsp10_tsp125_tset075` | 99.3% | 99.3% | 9.18 | 8.35 | 38 / 42 | 99.2% | 0.0% | 0.0% | -0.08 | Pass |
| candidate | Pass-scheduled first 25% guidance 1.0 and temperature 1.0, last 75% guidance 2.0 and temperature 0.75 | `ettin_sched_g1_to_g2_t075` | 100.0% | 100.0% | 6.46 | 6.63 | 4 / 4 | 100.0% | 0.3% | 0.0% | +0.00 | Pass |
| candidate | Uniform random order, guidance 2.0 | `ettin_rand_g2_t1` | 89.6% | 88.9% | 10.67 | 9.17 | 116 / 82 | 91.7% | 0.8% | 0.0% | -0.29 | Pass |

## Pretrained Ettin 17M, epoch-50 Warmup-Stable-Decay cooldown

Checkpoint `enc_mdlm_full_17m_phase_bundle_cd50.pt` with SHA-256 prefix `70e44cec6f1a`.
Advancing shortlist to Battle Stage 1: Guidance 2.0, confidence order (`ettin_conf_g2_t1`); Uniform random order, guidance 2.0 (`ettin_rand_g2_t1`); Species-first temperature 1.25, sets guidance 2.0 and temperature 0.75 (`ettin_stc_gsp10_tsp125_tset075`).

| Role | Reader name | Code ID | Legal `12/24` | Legal `0.531` | `eff5` `12/24` | `eff5` `0.531` | Distinct LU `12/24` / `0.531` | Line-up copy | Set copy | Exact copy | Redraw delta `eff5` | Gate A |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| control | Guidance 2.0, confidence order | `ettin_conf_g2_t1` | 95.1% | 96.2% | 6.02 | 6.35 | 2 / 2 | 100.0% | 0.0% | 0.0% | -0.02 | Pass |
| reference | Guidance 1.0, confidence order | `ettin_conf_g1_t1` | 21.9% | 16.3% | 6.62 | 6.84 | 3 / 11 | 99.7% | 0.0% | 0.0% | +0.26 | Fail |
| candidate | Guidance 1.5, confidence order | `ettin_conf_g15_t1` | 60.4% | 81.9% | 8.29 | 8.57 | 26 / 26 | 92.4% | 0.0% | 0.0% | -0.37 | Pass |
| candidate | Species-first temperature 1.0, sets guidance 2.0 and temperature 0.75 | `ettin_stc_gsp10_tsp100_tset075` | 93.4% | 87.5% | 9.02 | 8.61 | 34 / 38 | 98.7% | 0.3% | 0.0% | -0.29 | Pass |
| candidate | Species-first temperature 1.125, sets guidance 2.0 and temperature 0.75 | `ettin_stc_gsp10_tsp1125_tset075` | 89.6% | 88.9% | 8.98 | 9.19 | 39 / 52 | 98.2% | 0.3% | 0.0% | -0.24 | Pass |
| candidate | Species-first temperature 1.25, sets guidance 2.0 and temperature 0.75 | `ettin_stc_gsp10_tsp125_tset075` | 86.5% | 85.8% | 9.36 | 9.42 | 53 / 53 | 97.9% | 0.5% | 0.0% | -0.27 | Pass |
| candidate | Pass-scheduled first 25% guidance 1.0 and temperature 1.0, last 75% guidance 2.0 and temperature 0.75 | `ettin_sched_g1_to_g2_t075` | 93.4% | 95.8% | 6.03 | 6.26 | 2 / 2 | 100.0% | 0.0% | 0.0% | +0.01 | Pass |
| candidate | Uniform random order, guidance 2.0 | `ettin_rand_g2_t1` | 75.0% | 75.3% | 10.12 | 9.04 | 90 / 73 | 93.8% | 1.6% | 0.0% | -0.36 | Pass |

## Small from-scratch [CLS]-anchored [SEP]-padded BPE, Warmup-Stable-Decay cooldown

Checkpoint `net84_bpe50k_cls_endpad_wsd_cooldown_best.pt` with SHA-256 prefix `c1567610e149`.
Verdict: stop at Stage 0 because zero candidate arms cleared Gate A and beat the control on all 3 seeds.

| Role | Reader name | Code ID | Legal `12/24` | Legal `0.531` | `eff5` `12/24` | `eff5` `0.531` | Distinct LU `12/24` / `0.531` | Line-up copy | Set copy | Exact copy | Redraw delta `eff5` | Gate A |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| control | Guidance 2.0, confidence order | `bpe_conf_g2_t1` | 91.7% | 98.3% | 7.80 | 7.15 | 29 / 22 | 100.0% | 1.6% | 0.0% | +0.07 | Pass |
| reference | Guidance 1.0, confidence order | `bpe_conf_g1_t1` | 13.9% | 9.4% | 7.82 | 8.71 | 25 / 34 | 99.3% | 0.0% | 0.0% | +0.83 | Fail |
| candidate | Guidance 1.5, confidence order | `bpe_conf_g15_t1` | 16.7% | 21.9% | 10.74 | 10.39 | 53 / 47 | 99.2% | 0.3% | 0.0% | -0.14 | Fail |
| candidate | Pass-scheduled first 25% guidance 1.0 and temperature 1.0, last 75% guidance 2.0 and temperature 0.75 | `bpe_sched_g1_to_g2_t075` | 8.3% | 6.6% | 8.07 | 9.02 | 31 / 27 | 99.7% | 0.0% | 0.0% | +0.38 | Fail |
| candidate | Pass-scheduled first 25% guidance 1.0 and temperature 1.25, last 75% guidance 2.0 and temperature 0.75 | `bpe_sched_g1_t125_to_g2_t075` | 13.9% | 13.2% | 9.20 | 9.97 | 37 / 47 | 99.5% | 0.0% | 0.0% | +0.37 | Fail |
| candidate | Uniform random order, guidance 2.0, temperature 1.0 | `bpe_rand_g2_t1` | 29.2% | 29.5% | 9.61 | 8.76 | 89 / 82 | 94.3% | 0.0% | 0.0% | -0.89 | Fail |
| candidate | Uniform random order, guidance 2.0, temperature 0.75 | `bpe_rand_g2_t075` | 50.0% | 60.8% | 8.26 | 8.01 | 68 / 55 | 96.6% | 0.3% | 0.0% | -0.92 | Fail |

## Figures

- `legality_vs_eff5_pareto.html`
- `eff5_by_ask.html`
- `rule_violations_breakdown.html`
- `copy_rates_and_redraw_delta.html`
