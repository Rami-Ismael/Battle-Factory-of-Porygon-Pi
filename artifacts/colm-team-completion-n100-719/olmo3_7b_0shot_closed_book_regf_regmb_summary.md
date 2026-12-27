# COLM n=100 Team-Completion Evaluation Summary (#719)

- Primary benchmark SHA-256: `c938607e74f43f1f6128b856f455bca784a0e7f470017ce0ef829e06f640cfdc`
- Generated: `2026-12-27T02:56:52.252729+00:00`
- Confidence intervals: legality rates report 95% Wilson intervals; mean win rates (on battled legal teams) report 95% percentile bootstrap intervals (omitted when `n < 2`).
- Differences in paired tests are reported as Run B minus Run A in percentage points (pp). Paired win-rate permutation tests assign 0.0 to illegal completions and are computed only when both runs have complete battle coverage under the same policy.

## Per-arm legality, novelty, pass@k, and Foul Play win rate

| Model & setting | Arm | Strict legal (95% Wilson CI) | Syntax-normalized legal (95% Wilson CI) | Novel block legal | Novel species legal | Exact block copy | pass@1 / pass@8 / pass@16 (normalized) | Mean win rate (95% bootstrap CI, battled) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B Base (0-shot raw, T=0.6) (`olmo3_7b_base_0shot`) | Regulation F (2024), 0-shot (generic header) | 3.0% (1.0–8.5%) | 3.0% (1.0–8.5%) | 3.0% | 3.0% | 0.0% | 3.0% / — / — | 51.3% (42.0–58.0%, n=3) |
| OLMo 3 7B Base (0-shot raw, T=0.6) (`olmo3_7b_base_0shot`) | Regulation M-B (2026), 0-shot (generic header) | 4.0% (1.6–9.8%) | 4.0% (1.6–9.8%) | 4.0% | 4.0% | 0.0% | 4.0% / — / — | 31.0% (23.0–39.0%, n=4) |
| OLMo 3 7B Instruct (0-shot chat, T=0.6) (`olmo3_7b_instruct_0shot`) | Regulation F (2024), 0-shot (generic header) | 1.0% (0.2–5.5%) | 2.0% (0.5–7.0%) | 2.0% | 2.0% | 0.0% | 2.0% / — / — | 42.0% (40.0–44.0%, n=2) |
| OLMo 3 7B Instruct (0-shot chat, T=0.6) (`olmo3_7b_instruct_0shot`) | Regulation M-B (2026), 0-shot (generic header) | 1.0% (0.2–5.5%) | 2.0% (0.5–7.0%) | 2.0% | 2.0% | 0.0% | 2.0% / — / — | 36.0% (28.0–44.0%, n=2) |
| OLMo 3 7B Think (0-shot, 32k budget, T=0.6) (`olmo3_7b_think_0shot`) | Regulation F (2024), 0-shot (generic header) | 8.0% (4.1–15.0%) | 19.0% (12.5–27.8%) | 19.0% | 19.0% | 0.0% | 19.0% / — / — | 46.8% (43.2–50.6%, n=19) |
| OLMo 3 7B Think (0-shot, 32k budget, T=0.6) (`olmo3_7b_think_0shot`) | Regulation M-B (2026), 0-shot (generic header) | 8.0% (4.1–15.0%) | 18.0% (11.7–26.7%) | 18.0% | 18.0% | 0.0% | 18.0% / — / — | 39.9% (34.4–44.3%, n=18) |

## Paired significance tests (Run B minus Run A; exact McNemar and permutation)

| Arm | Run A vs. Run B | n | Δ syntax-normalized legal (McNemar p) | Δ novel species legal (McNemar p) | Δ win rate with 0 for illegal (permutation p) |
| --- | --- | ---: | --- | --- | --- |
| Regulation F (2024), 0-shot (generic header) | OLMo 3 7B Base (0-shot raw, T=0.6) vs. OLMo 3 7B Instruct (0-shot chat, T=0.6) | 100 | -1.0 pp (p=1) | -1.0 pp (p=1) | -0.7 pp (p=0.5053) |
| Regulation M-B (2026), 0-shot (generic header) | OLMo 3 7B Base (0-shot raw, T=0.6) vs. OLMo 3 7B Instruct (0-shot chat, T=0.6) | 100 | -2.0 pp (p=0.6875) | -2.0 pp (p=0.6875) | -0.5 pp (p=0.5989) |
| Regulation F (2024), 0-shot (generic header) | OLMo 3 7B Base (0-shot raw, T=0.6) vs. OLMo 3 7B Think (0-shot, 32k budget, T=0.6) | 100 | +16.0 pp (p=0.0008554) | +16.0 pp (p=0.0008554) | +7.4 pp (p=0.0012) |
| Regulation M-B (2026), 0-shot (generic header) | OLMo 3 7B Base (0-shot raw, T=0.6) vs. OLMo 3 7B Think (0-shot, 32k budget, T=0.6) | 100 | +14.0 pp (p=0.004344) | +14.0 pp (p=0.004344) | +5.9 pp (p=0.0008999) |
| Regulation F (2024), 0-shot (generic header) | OLMo 3 7B Instruct (0-shot chat, T=0.6) vs. OLMo 3 7B Think (0-shot, 32k budget, T=0.6) | 100 | +17.0 pp (p=7.629e-05) | +17.0 pp (p=7.629e-05) | +8.1 pp (p=9.999e-05) |
| Regulation M-B (2026), 0-shot (generic header) | OLMo 3 7B Instruct (0-shot chat, T=0.6) vs. OLMo 3 7B Think (0-shot, 32k budget, T=0.6) | 100 | +16.0 pp (p=0.000145) | +16.0 pp (p=0.000145) | +6.5 pp (p=0.0002) |
