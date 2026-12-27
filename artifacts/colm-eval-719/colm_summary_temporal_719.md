# COLM n=100 Team-Completion Evaluation Summary (#719)

- Primary benchmark SHA-256: `3d6432dfba7c2dda0d75f21373381097be278f5656f12d09e5ad4364398e67ed`
- Generated: `2026-12-27T03:03:43.567153+00:00`
- Confidence intervals: legality rates report 95% Wilson intervals; mean win rates (on battled legal teams) report 95% percentile bootstrap intervals (omitted when `n < 2`).
- Differences in paired tests are reported as Run B minus Run A in percentage points (pp). Paired win-rate permutation tests assign 0.0 to illegal completions and are computed only when both runs have complete battle coverage under the same policy.

## Per-arm legality, novelty, pass@k, and Foul Play win rate

| Model & setting | Arm | Strict legal (95% Wilson CI) | Syntax-normalized legal (95% Wilson CI) | Novel block legal | Novel species legal | Exact block copy | pass@1 / pass@8 / pass@16 (normalized) | Mean win rate (95% bootstrap CI, battled) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B Base (temporal 2-shot raw, T=0.6) (`olmo3_7b_base_temporal_2shot`) | Regulation D (2023), 2-shot meta exemplars | 7.0% (3.4–13.8%) | 7.0% (3.4–13.8%) | 2.0% | 0.0% | 5.0% | 7.0% / — / — | 33.1% (23.1–42.3%, n=7) |
| OLMo 3 7B Base (temporal 2-shot raw, T=0.6) (`olmo3_7b_base_temporal_2shot`) | Regulation H (2024), 2-shot meta exemplars | 12.0% (7.0–19.8%) | 12.0% (7.0–19.8%) | 10.0% | 0.0% | 2.0% | 12.0% / — / — | 43.5% (38.7–48.0%, n=12) |
| OLMo 3 7B Base (temporal 2-shot raw, T=0.6) (`olmo3_7b_base_temporal_2shot`) | Regulation I (2025), 2-shot meta exemplars | 10.0% (5.5–17.4%) | 10.0% (5.5–17.4%) | 6.0% | 1.0% | 7.0% | 10.0% / — / — | 36.8% (32.4–41.4%, n=10) |
| OLMo 3 7B Base (temporal 2-shot raw, T=0.6) (`olmo3_7b_base_temporal_2shot`) | Series 12 (2022), 2-shot meta exemplars | 21.0% (14.2–30.0%) | 21.0% (14.2–30.0%) | 14.0% | 4.0% | 13.0% | 21.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) (`olmo3_7b_instruct_temporal_2shot`) | Regulation D (2023), 2-shot meta exemplars | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) (`olmo3_7b_instruct_temporal_2shot`) | Regulation H (2024), 2-shot meta exemplars | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) (`olmo3_7b_instruct_temporal_2shot`) | Regulation I (2025), 2-shot meta exemplars | 0.0% (0.0–3.7%) | 1.0% (0.2–5.5%) | 1.0% | 0.0% | 0.0% | 1.0% / — / — | 36.0% (n=1) |
| OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) (`olmo3_7b_instruct_temporal_2shot`) | Series 12 (2022), 2-shot meta exemplars | 3.0% (1.0–8.5%) | 3.0% (1.0–8.5%) | 3.0% | 3.0% | 0.0% | 3.0% / — / — | — |
| OLMo 3 7B Base (temporal 0-shot format header, T=0.6) (`olmo3_7b_base_temporal_0shot_hdr`) | Regulation D (2023), 0-shot (format-named header) | 3.0% (1.0–8.5%) | 3.0% (1.0–8.5%) | 3.0% | 3.0% | 0.0% | 3.0% / — / — | — |
| OLMo 3 7B Base (temporal 0-shot format header, T=0.6) (`olmo3_7b_base_temporal_0shot_hdr`) | Regulation F (2024), 0-shot (format-named header) | 3.0% (1.0–8.5%) | 3.0% (1.0–8.5%) | 3.0% | 3.0% | 0.0% | 3.0% / — / — | — |
| OLMo 3 7B Base (temporal 0-shot format header, T=0.6) (`olmo3_7b_base_temporal_0shot_hdr`) | Regulation H (2024), 0-shot (format-named header) | 1.0% (0.2–5.5%) | 1.0% (0.2–5.5%) | 1.0% | 1.0% | 0.0% | 1.0% / — / — | — |
| OLMo 3 7B Base (temporal 0-shot format header, T=0.6) (`olmo3_7b_base_temporal_0shot_hdr`) | Regulation I (2025), 0-shot (format-named header) | 3.0% (1.0–8.5%) | 3.0% (1.0–8.5%) | 3.0% | 3.0% | 0.0% | 3.0% / — / — | — |
| OLMo 3 7B Base (temporal 0-shot format header, T=0.6) (`olmo3_7b_base_temporal_0shot_hdr`) | Regulation M-B (2026), 0-shot (format-named header) | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.0% / — / — | — |
| OLMo 3 7B Base (temporal 0-shot format header, T=0.6) (`olmo3_7b_base_temporal_0shot_hdr`) | Series 12 (2022), 0-shot (format-named header) | 5.0% (2.1–11.2%) | 5.0% (2.1–11.2%) | 5.0% | 5.0% | 0.0% | 5.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) (`olmo3_7b_instruct_temporal_0shot_hdr`) | Regulation D (2023), 0-shot (format-named header) | 3.0% (1.0–8.5%) | 5.0% (2.1–11.2%) | 5.0% | 5.0% | 0.0% | 5.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) (`olmo3_7b_instruct_temporal_0shot_hdr`) | Regulation F (2024), 0-shot (format-named header) | 2.0% (0.5–7.0%) | 2.0% (0.5–7.0%) | 2.0% | 2.0% | 0.0% | 2.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) (`olmo3_7b_instruct_temporal_0shot_hdr`) | Regulation H (2024), 0-shot (format-named header) | 1.0% (0.2–5.5%) | 2.0% (0.5–7.0%) | 2.0% | 2.0% | 0.0% | 2.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) (`olmo3_7b_instruct_temporal_0shot_hdr`) | Regulation I (2025), 0-shot (format-named header) | 3.0% (1.0–8.5%) | 3.0% (1.0–8.5%) | 3.0% | 3.0% | 0.0% | 3.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) (`olmo3_7b_instruct_temporal_0shot_hdr`) | Regulation M-B (2026), 0-shot (format-named header) | 0.0% (0.0–3.7%) | 0.0% (0.0–3.7%) | 0.0% | 0.0% | 0.0% | 0.0% / — / — | — |
| OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) (`olmo3_7b_instruct_temporal_0shot_hdr`) | Series 12 (2022), 0-shot (format-named header) | 8.0% (4.1–15.0%) | 8.0% (4.1–15.0%) | 8.0% | 8.0% | 0.0% | 8.0% / — / — | — |

## Paired significance tests (Run B minus Run A; exact McNemar and permutation)

| Arm | Run A vs. Run B | n | Δ syntax-normalized legal (McNemar p) | Δ novel species legal (McNemar p) | Δ win rate with 0 for illegal (permutation p) |
| --- | --- | ---: | --- | --- | --- |
| Regulation D (2023), 2-shot meta exemplars | OLMo 3 7B Base (temporal 2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) | 100 | -7.0 pp (p=0.01562) | +0.0 pp (p=1) | -2.3 pp (p=0.0135) |
| Regulation H (2024), 2-shot meta exemplars | OLMo 3 7B Base (temporal 2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) | 100 | -12.0 pp (p=0.0004883) | +0.0 pp (p=1) | -5.2 pp (p=0.0004) |
| Regulation I (2025), 2-shot meta exemplars | OLMo 3 7B Base (temporal 2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) | 100 | -9.0 pp (p=0.01172) | -1.0 pp (p=1) | -3.3 pp (p=0.007899) |
| Series 12 (2022), 2-shot meta exemplars | OLMo 3 7B Base (temporal 2-shot raw, T=0.6) vs. OLMo 3 7B Instruct (temporal 2-shot chat, T=0.6) | 100 | -18.0 pp (p=0.0001211) | -1.0 pp (p=1) | — |
| Regulation D (2023), 0-shot (format-named header) | OLMo 3 7B Base (temporal 0-shot format header, T=0.6) vs. OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) | 100 | +2.0 pp (p=0.7266) | +2.0 pp (p=0.7266) | — |
| Regulation F (2024), 0-shot (format-named header) | OLMo 3 7B Base (temporal 0-shot format header, T=0.6) vs. OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) | 100 | -1.0 pp (p=1) | -1.0 pp (p=1) | — |
| Regulation H (2024), 0-shot (format-named header) | OLMo 3 7B Base (temporal 0-shot format header, T=0.6) vs. OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) | 100 | +1.0 pp (p=1) | +1.0 pp (p=1) | — |
| Regulation I (2025), 0-shot (format-named header) | OLMo 3 7B Base (temporal 0-shot format header, T=0.6) vs. OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) | 100 | +0.0 pp (p=1) | +0.0 pp (p=1) | — |
| Regulation M-B (2026), 0-shot (format-named header) | OLMo 3 7B Base (temporal 0-shot format header, T=0.6) vs. OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) | 100 | +0.0 pp (p=1) | +0.0 pp (p=1) | — |
| Series 12 (2022), 0-shot (format-named header) | OLMo 3 7B Base (temporal 0-shot format header, T=0.6) vs. OLMo 3 7B Instruct (temporal 0-shot format header, T=0.6) | 100 | +3.0 pp (p=0.5811) | +3.0 pp (p=0.5811) | — |
