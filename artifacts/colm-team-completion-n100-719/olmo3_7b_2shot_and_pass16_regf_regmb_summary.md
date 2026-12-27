# COLM n=100 Team-Completion Evaluation Summary (#719)

- Primary benchmark SHA-256: `5ca0078408bcd418412a04d83d0bce7b2f7482e74dd1462c2a05b56356d80a09`
- Generated: `2026-12-27T02:56:52.105357+00:00`
- Confidence intervals: legality rates report 95% Wilson intervals; mean win rates (on battled legal teams) report 95% percentile bootstrap intervals (omitted when `n < 2`).
- Differences in paired tests are reported as Run B minus Run A in percentage points (pp). Paired win-rate permutation tests assign 0.0 to illegal completions and are computed only when both runs have complete battle coverage under the same policy.

## Per-arm legality, novelty, pass@k, and Foul Play win rate

| Model & setting | Arm | Strict legal (95% Wilson CI) | Syntax-normalized legal (95% Wilson CI) | Novel block legal | Novel species legal | Exact block copy | pass@1 / pass@8 / pass@16 (normalized) | Mean win rate (95% bootstrap CI, battled) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B Base (2-shot raw, T=0.6) (`olmo3_7b_base`) | Regulation M-B (2026), 2-shot random weak exemplars | 5.0% (2.1–11.2%) | 5.0% (2.1–11.2%) | 4.0% | 4.0% | 3.0% | 5.0% / — / — | 33.2% (28.4–37.2%, n=5) |
| OLMo 3 7B Base (2-shot raw, T=0.6) (`olmo3_7b_base`) | Regulation F (2024), 2-shot meta exemplars | 24.0% (16.7–33.2%) | 24.0% (16.7–33.2%) | 15.0% | 1.0% | 14.0% | 24.0% / — / — | 43.8% (39.9–47.4%, n=24) |
| OLMo 3 7B Base (2-shot raw, T=0.6) (`olmo3_7b_base`) | Regulation M-B (2026), 2-shot meta exemplars | 28.0% (20.1–37.5%) | 28.0% (20.1–37.5%) | 15.0% | 2.0% | 14.0% | 28.0% / — / — | 46.1% (42.0–50.1%, n=28) |
| OLMo 3 7B Instruct (2-shot chat, T=0.6) (`olmo3_7b_instruct`) | Regulation M-B (2026), 2-shot random weak exemplars | 1.0% (0.2–5.5%) | 1.0% (0.2–5.5%) | 1.0% | 1.0% | 0.0% | 1.0% / — / — | 30.0% (n=1) |
| OLMo 3 7B Instruct (2-shot chat, T=0.6) (`olmo3_7b_instruct`) | Regulation F (2024), 2-shot meta exemplars | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.0% / — / — | — |
| OLMo 3 7B Instruct (2-shot chat, T=0.6) (`olmo3_7b_instruct`) | Regulation M-B (2026), 2-shot meta exemplars | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.0% / — / — | — |
| OLMo 3 7B Think (2-shot, 32k budget, T=0.6) (`olmo3_7b_think`) | Regulation M-B (2026), 2-shot random weak exemplars | 4.0% (1.6–9.8%) | 18.0% (11.7–26.7%) | 17.0% | 16.0% | 1.0% | 18.0% / — / — | 43.0% (37.9–48.1%, n=18) |
| OLMo 3 7B Think (2-shot, 32k budget, T=0.6) (`olmo3_7b_think`) | Regulation F (2024), 2-shot meta exemplars | 4.0% (1.6–9.8%) | 14.0% (8.5–22.1%) | 14.0% | 14.0% | 0.0% | 14.0% / — / — | 49.0% (43.9–53.7%, n=14) |
| OLMo 3 7B Think (2-shot, 32k budget, T=0.6) (`olmo3_7b_think`) | Regulation M-B (2026), 2-shot meta exemplars | 4.0% (1.6–9.8%) | 14.0% (8.5–22.1%) | 14.0% | 11.0% | 0.0% | 14.0% / — / — | 37.9% (30.9–43.7%, n=14) |
| OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) (`olmo3_7b_base_pass16`) | Regulation M-B (2026), 2-shot random weak exemplars | 2.0% (0.5–7.0%) | 2.0% (0.5–7.0%) | 2.0% | 2.0% | 1.0% | 2.3% / 17.6% / 33.0% | — |
| OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) (`olmo3_7b_base_pass16`) | Regulation F (2024), 2-shot meta exemplars | 18.0% (11.7–26.7%) | 18.0% (11.7–26.7%) | 12.0% | 1.0% | 8.0% | 11.7% / 55.9% / 77.0% | — |
| OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) (`olmo3_7b_base_pass16`) | Regulation M-B (2026), 2-shot meta exemplars | 18.0% (11.7–26.7%) | 18.0% (11.7–26.7%) | 12.0% | 3.0% | 7.0% | 11.8% / 51.6% / 70.0% | — |
| OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) (`olmo3_7b_instruct_pass16`) | Regulation M-B (2026), 2-shot random weak exemplars | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.4% / 3.0% / 6.0% | — |
| OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) (`olmo3_7b_instruct_pass16`) | Regulation F (2024), 2-shot meta exemplars | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 1.2% / 9.0% / 17.0% | — |
| OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) (`olmo3_7b_instruct_pass16`) | Regulation M-B (2026), 2-shot meta exemplars | 1.0% (0.2–5.5%) | 1.0% (0.2–5.5%) | 1.0% | 1.0% | 0.0% | 1.2% / 9.3% / 18.0% | — |

## Paired significance tests (Run B minus Run A; exact McNemar and permutation)

| Arm | Run A vs. Run B | n | Δ syntax-normalized legal (McNemar p) | Δ novel species legal (McNemar p) | Δ win rate with 0 for illegal (permutation p) |
| --- | --- | ---: | --- | --- | --- |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, T=0.6) | 100 | -4.0 pp (p=0.2188) | -3.0 pp (p=0.375) | -1.4 pp (p=0.09589) |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, T=0.6) | 100 | -24.0 pp (p=1.192e-07) | -1.0 pp (p=1) | -10.5 pp (p=9.999e-05) |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, T=0.6) | 100 | -28.0 pp (p=7.451e-09) | -2.0 pp (p=0.5) | -12.9 pp (p=9.999e-05) |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Think (2-shot, 32k budget, T=0.6) | 100 | +13.0 pp (p=0.007197) | +12.0 pp (p=0.01182) | +6.1 pp (p=0.0017) |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Think (2-shot, 32k budget, T=0.6) | 100 | -10.0 pp (p=0.1325) | +13.0 pp (p=0.0009766) | -3.6 pp (p=0.2042) |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Think (2-shot, 32k budget, T=0.6) | 100 | -14.0 pp (p=0.02431) | +9.0 pp (p=0.02246) | -7.6 pp (p=0.0027) |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | -3.0 pp (p=0.375) | -2.0 pp (p=0.625) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | -6.0 pp (p=0.2379) | +0.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | -10.0 pp (p=0.04139) | +1.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -5.0 pp (p=0.0625) | -4.0 pp (p=0.125) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -24.0 pp (p=1.192e-07) | -1.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -27.0 pp (p=1.118e-07) | -1.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Think (2-shot, 32k budget, T=0.6) | 100 | +17.0 pp (p=7.629e-05) | +15.0 pp (p=0.0002747) | +7.4 pp (p=9.999e-05) |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Think (2-shot, 32k budget, T=0.6) | 100 | +14.0 pp (p=0.0001221) | +14.0 pp (p=0.0001221) | +6.9 pp (p=0.0003) |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Think (2-shot, 32k budget, T=0.6) | 100 | +14.0 pp (p=0.0001221) | +11.0 pp (p=0.0009766) | +5.3 pp (p=0.0002) |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | +1.0 pp (p=1) | +1.0 pp (p=1) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | +18.0 pp (p=7.629e-06) | +1.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | +18.0 pp (p=7.629e-06) | +3.0 pp (p=0.25) | — |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -1.0 pp (p=1) | -1.0 pp (p=1) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | +0.0 pp (p=1) | +0.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Instruct (2-shot chat, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | +1.0 pp (p=1) | +1.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Think (2-shot, 32k budget, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | -16.0 pp (p=0.0004025) | -14.0 pp (p=0.001312) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Think (2-shot, 32k budget, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | +4.0 pp (p=0.5847) | -13.0 pp (p=0.0009766) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Think (2-shot, 32k budget, T=0.6) vs. OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) | 100 | +4.0 pp (p=0.5572) | -8.0 pp (p=0.05737) | — |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Think (2-shot, 32k budget, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -18.0 pp (p=7.629e-06) | -16.0 pp (p=3.052e-05) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Think (2-shot, 32k budget, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -14.0 pp (p=0.0001221) | -14.0 pp (p=0.0001221) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Think (2-shot, 32k budget, T=0.6) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -13.0 pp (p=0.0009766) | -10.0 pp (p=0.006348) | — |
| Regulation M-B (2026), 2-shot random weak exemplars | OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -2.0 pp (p=0.5) | -2.0 pp (p=0.5) | — |
| Regulation F (2024), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -18.0 pp (p=7.629e-06) | -1.0 pp (p=1) | — |
| Regulation M-B (2026), 2-shot meta exemplars | OLMo 3 7B Base (2-shot raw, pass@16, T=0.8) vs. OLMo 3 7B Instruct (2-shot chat, pass@16, T=0.8) | 100 | -17.0 pp (p=7.629e-05) | -2.0 pp (p=0.625) | — |
