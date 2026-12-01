# Scoring the 270-task Mask Lab candidates with the Foul Play ridge predictor and shuffled-slot Foul Play battles

Pre-registration, 2026-11-29, before scoring any candidate under the Foul Play ridge predictor or launching any shuffled-slot battle. Issue: [Score the completed 270-task Inkling 2 Mini, Ling, and Diffusion v3 Mask Lab candidates with the Foul Play ridge predictor and shuffled-slot Foul Play battles](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/474), on the map [Inkling 2 Mini masked completion: does DSPy prompting or Unsloth fine-tuning beat base prompting and the 84-field diffusion model under the Foul Play ridge predictor?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/473). Mode: **confirmatory** for arm-level net win-rate deltas and ridge-vs-battle calibration on the fixed 270-task Mask Lab grid; **exploratory** for per-family breakdowns and within-task selection analysis that inform pre-registration ticket #477.

## Why this run

Our completed 270-task Mask Lab benchmark (`Inkling 2 Mini`, `Ling 3.0 Flash VL`, `Diffusion v3`, `Random fill`, and the 5 unmasked starting teams) was previously scored only under the legacy listed-slot behaviour-cloning policy (`policy_id = 1`, `bc_100.zip`). Under that legacy scorer, Inkling 2 Mini led in net delta vs. the unmasked team (`+1.30 pp` across 270 tasks at `47.4%` legality vs. Diffusion v3 `+1.08 pp` at `100%` legality and Ling 3.0 Flash VL `+0.49 pp` at `55.2%` legality).

Before we invest paid budget in DSPy prompt optimization (#478) and Unsloth supervised fine-tuning and reinforcement learning (#479), we need two baselines on the exact same already-generated 270-task candidates:

1. **Fast surrogate scores** from the issue #419 Foul Play ridge matchup predictors: **Team only, no behaviour-cloning win rate** (`predictor_team_only`, 0 battles required) and **Team and behaviour-cloning win rate** (`predictor_team_bc`, using shuffled-slot behaviour-cloning `policy_id = 8`).
2. **Ground-truth battle win rates** from **shuffled-slot Foul Play deterministic argmax** (`policy_id = 10`, `rust_foulplay_det`, 30,000 iterations, 1 sample) recorded in the shared `~/vgc-data/matchup_regmb.sqlite` database (owner decision 2026-11-29), so all downstream arms (#478, #479) and future surrogate retraining reuse these exact cached cells automatically.

Measuring both lets us answer (a) how the existing Mask Lab arms actually rank under shuffled-slot Foul Play battles and (b) how accurately `predictor_team_only` and `predictor_team_bc` rank both arms and individual masked completions against real Foul Play battles.

## Arms

Shared by every completion arm: the fixed 270-task Mask Lab grid (5 random legal hierarchical product sampling (HPS) teams `HPS003641`, `HPS005944`, `HPS006846`, `HPS007623`, `HPS007850` × 54 masks across the 6 masked families `stats`, `items`, `moves`, `pokemon`, `abilities`, `natures`, seed `22`), battled against the 49 distinct top-50 meta teams (`top50`, duplicated team weighted 2×, split into 39 training opponents and 10 validation opponents per `code/docs/opponent-split.json`).

| Reader name | Code ID | Source and legal count |
| --- | --- | --- |
| Inkling 2 Mini, Reg M-B prompt | `inkling_regmb` | `thinkingmachines/inkling-2-mini` (`regmb@16384`, `eval-masklab-darkbloom.jsonl`), 128/270 `showdown.cjs` legal (127/270 battle-scored; 126 distinct canonical pastes, 125 battle-legal after 1 neutral-nature 0-Stat-Point canonicalization edge case `df5eeab8bf0f33c5`) |
| Ling 3.0 Flash VL, Reg M-B prompt | `ling_regmb` | `inclusionai/ling-3.0-flash-vl` (`regmb@16384` in `notes/Blog/visuals/mask-lab-ling/data.json`), 149/270 legal (146 distinct canonical pastes) |
| Diffusion v3, 84-field masked completion | `diffusion_v3` | `diffusion@v3` in `notes/Blog/visuals/mask-lab-ling/data.json`, 270/270 legal (264 distinct canonical pastes) |
| Random legal fill | `random_fill` | Uniform legal fill control (`random` in `notes/Blog/visuals/mask-lab-ling/data.json`), 270/270 legal (264 distinct canonical pastes) |
| Unmasked starting teams | `unmasked` | The 5 starting HPS teams (`starts` in `notes/Blog/visuals/mask-lab-ling/data.json`), reference baseline |

### Scorers compared on the same candidates

| Reader name | Code ID | Definition |
| --- | --- | --- |
| Foul Play deterministic argmax, shuffled slots (ground truth) | `foul_play_det` | `policy_id = 10` (`rust_foulplay_det`, 30,000 iterations, 1 sample, shuffled slots) in `~/vgc-data/matchup_regmb.sqlite`: 4 battles per meta opponent for the 5 unmasked starts; 1 battle per meta opponent for each of the 771 distinct legal completions |
| Team only, no behaviour-cloning win rate (ridge predictor) | `predictor_team_only` | Issue #419 ridge predictor fitted on all 500 issue #447 pilot teams (`policy_id = 10` over the 39 training opponents), taking only the team's 84 fields |
| Team and behaviour-cloning win rate (ridge predictor) | `predictor_team_bc` | Issue #419 multi-fidelity ridge predictor fitted on all 500 issue #447 pilot teams, taking the team's 84 fields plus its shuffled-slot behaviour-cloning win rate (`policy_id = 8`, 39 training opponents) |
| Behaviour cloning, shuffled slots | `bc_shuffled` | `policy_id = 8` (`bc_100.zip`, shuffled slots) in `~/vgc-data/matchup_regmb.sqlite`, 1 battle per meta opponent (4 per opponent for the 5 unmasked starts) |
| Behaviour cloning, listed slots (historical) | `bc_listed_legacy` | Historical `policy_id = 1` (`bc_100.zip`, listed slots) scores stored in `data.json` and `eval-masklab-darkbloom.panels.json` (reference only; no new listed-slot battles run) |

## Contract

| Row | Value |
| --- | --- |
| Claim | On the 270-task Mask Lab grid, (1) we measure the exact arm-level conditional win rates and net win-rate deltas vs. the unmasked starting teams under shuffled-slot Foul Play deterministic argmax (`policy_id = 10`), and (2) **Team only, no behaviour-cloning win rate** (`predictor_team_only`) and **Team and behaviour-cloning win rate** (`predictor_team_bc`) positively correlate with ground-truth Foul Play win rates across individual completions and preserve the arm-level ranking against real Foul Play battles. **Refuted** for surrogate utility if `predictor_team_only` has 95% bootstrap CI for Pearson *r* ≤ 0 against ground-truth Foul Play across the 776 legal teams or reverses the top arm ranking by more than battle noise. **If it holds**, `predictor_team_only` is validated as the fast scorer for DSPy (#478) and Unsloth RL reward design (#477, #479); if it fails on specific masked families (e.g., Stat Points or single moves), #477 adjusts the reward accordingly. **Scope:** stops at the 270-task Mask Lab completion grid against the 49 distinct top-50 meta teams under `policy_id = 10`, with an explicit unseen-opponent check on the 10 validation opponents kept out of ridge training. |
| Fields | All 84 team fields decoded from each candidate's canonical Showdown paste (6 Pokémon × species, ability, item, 4 moves, Stat Alignment, 6 Stat Points). No new teams are generated; every candidate is reconstructed verbatim from `eval-masklab-darkbloom.jsonl` and `notes/Blog/visuals/mask-lab-ling/data.json`. |
| Vocabulary | Fixed to the issue #419 ridge `FeatureMap` fitted on the 500 issue #447 pilot teams (`min_pair = 5`, single-field indicators, species pairs, and 10 permutation-invariant Stat Point summaries). Mask Lab candidates never touch the vocabulary or ridge fit. |
| Training teams | For the ridge predictors: the exact 500 pilot teams from `~/vgc-data/foul_play_label_pilot_447/pilot_teams.json` (seed `447`, `policy_id = 10` over the 39 training opponents). Excludes meta teams, held-out tournament teams (ranks 51–100), VGCPastes pool teams, and all 777 Mask Lab teams. |
| Scorer | Ground truth: `policy_id = 10` (`rust_foulplay_det`, 30,000 iterations, 1 sample, shuffled slots, `seed = 474`) in `~/vgc-data/matchup_regmb.sqlite` against all 49 distinct top-50 meta teams (`top50` weighted 50, plus 39 training and 10 validation splits from `code/docs/opponent-split.json`). Auxiliary BC input: `policy_id = 8` (`bc_100.zip`, shuffled slots, `seed = 474`) in `~/vgc-data/matchup_regmb.sqlite`. |
| Search region | No search or generation loop. Fixed union of 777 distinct canonical teams across the 5 groups (776 Showdown-legal under `showdown_validator.Validator`, plus 1 documented neutral-nature 0-Stat-Point canonicalization edge case `df5eeab8bf0f33c5` from `inkling_regmb` scored by `predictor_team_only` and excluded from battles as illegal after canonicalization). |
| Settings | **Scientific:** completion method (`inkling_regmb`, `ling_regmb`, `diffusion_v3`, `random_fill`, `unmasked`) and scorer (`foul_play_det`, `predictor_team_only`, `predictor_team_bc`, `bc_shuffled`, `bc_listed_legacy`). **Nuisance:** none tuned on Mask Lab teams (ridge regularization `lam_s` is chosen purely by inner exact LOOCV inside the 500 pilot teams). **Fixed:** 270 Mask Lab tasks (`seed = 22`), 49 meta opponents (`top50`), 39/10 opponent split (`code/docs/opponent-split.json`), `seed = 474` for battles and 10,000-resample bootstraps. |
| Plan | **Primary measures:** (a) arm-level net win-rate delta vs. unmasked starting team across all 270 tasks (illegal completion = 0 Δ) and conditional win rate on legal completions under `foul_play_det`, `predictor_team_only`, and `predictor_team_bc`; (b) team-level RMSE, MAE, bias, R², Pearson *r*, Spearman ρ, and within-task pairwise selection accuracy of `predictor_team_only` and `predictor_team_bc` against `foul_play_det`. **Battle budget:** 5 unmasked starts × 49 × 4 = 980 battles + 771 distinct completions × 49 × 1 = 37,779 battles = **38,759** Foul Play battles (~91 min at ~7.1 battles/sec) and **38,759** shuffled-slot BC battles (~7 min at ~90 battles/sec). **Smallest effect worth acting on:** 1.0 pp net delta between arms (0.010 win rate) and 0.05 Pearson *r* difference between scorers. **Stopping rule:** run all 776 battle-legal teams to full 49-opponent coverage once; no early stopping or subset cherry-picking. |

## Probes

Each probe runs inside `code/src/mask_lab_foul_play_474.py preflight` and writes its pass/fail verdict and numbers under `preflight` in `~/vgc-data/mask_lab_foul_play_474/results.json` before full battles launch.

| Probe | Check | Pass criterion |
| --- | --- | --- |
| **Inputs & coverage** | Verify SHA-256 of `eval-masklab-darkbloom.jsonl` and `data.json`, reconstruct all 270 tasks × 4 arms + 5 starts, verify 100% hash match against `mask_lab_matrix.sqlite`, and validate all 777 canonical pastes with `showdown_validator.Validator`. | 776/777 Showdown-legal; the 1 illegal paste is strictly the documented `df5eeab8bf0f33c5` edge case; 0 missing hashes. |
| **Round trip** | Parse 20 Mask Lab pastes through `foul_play_matchup_predictor._parse_paste` and verify all 84 fields (species, ability, item, 4 moves, nature, 6 Stat Points) match the source JSON teams. | 0 field mismatches across 20 teams. |
| **Separation** | Verify 0 held-out tournament teams (ranks 51–100) via `heldout.is_heldout_text`, and 0 overlap with the 500 pilot teams from #447. | 0 held-out hits, 0 pilot-team overlap. |
| **Invariance** | Randomly permute the 6 Pokémon slots on 50 Mask Lab teams and compare `predictor_team_only` predictions. | Max absolute prediction diff = `0.0`. |
| **Repeat** | Fit `predictor_team_only` twice on the 500 pilot teams and score all 777 teams twice. | Max absolute prediction diff = `0.0`. |
| **Controls** | (1) Verify 5-fold OOF RMSE on the 500 pilot teams reproduces #419 (`0.0913` team-only, `0.0818` team+BC); (2) verify `RMR.get_rust_policy(con) == 10` and stored `policy_id = 10` meta × meta win rate is near 0.500; (3) run a 2-team × 2-opponent Foul Play smoke battle on a temporary SQLite copy. | OOF RMSE matches to 4 decimals; `policy_id == 10`; smoke completes with `unattributed == 0`, `fallbacks == 0`, `errors == 0`. |
| **Training smoke / condition / copies** | Skipped with reason: this run evaluates fixed already-generated candidate teams with frozen ridge predictors and direct battles; no new generative model is trained or sampled. | n/a (written reason saved in `preflight`). |

## Noise floor and budget

- **Per-team battle noise:** Mask Lab random legal HPS starters and their single-family edits typically win `p ≈ 0.04–0.12` against top-50 meta teams (rising to `~0.25` on Whole Pokémon fills). At 49 battles (`per_cell = 1`), one team's battle-noise standard error is `sqrt(p(1-p)/49) ≈ 0.039` at `p = 0.08` (and `0.019` for the 5 unmasked starts at `per_cell = 4`, 196 battles each).
- **Arm-level precision:** Across 127–270 tasks per arm, battle noise contributes `~0.35 pp` SE to an arm's conditional mean and `~0.55 pp` SE to a paired head-to-head difference on ~100 jointly legal tasks, giving > 80% power to detect arm differences of ~1.5 pp (and we report 95% bootstrap CIs resampling tasks).
- **Team-level surrogate noise floor:** The single-battle Foul Play noise RMSE across the 776 teams (`sqrt(mean(p(1-p)/N_opp))`) is computed directly from the observed cells and reported alongside each predictor's RMSE so predictor error is separated from single-battle variance.
- **Compute cost:** Zero paid API or Modal spend (**$0.00**). All battles run locally on the laptop: ~7 minutes for 38,759 shuffled-slot BC battles (`policy_id = 8`) and ~91 minutes for 38,759 shuffled-slot Foul Play battles (`policy_id = 10`).

## Figures (storyboarded before results)

| Frame | Sentence the reader takes | Expected | Surprise |
| --- | --- | --- | --- |
| 1. Arm net delta and conditional win rate across scorers (grouped bar with 95% CIs) | How the 4 Mask Lab arms rank under shuffled-slot Foul Play battles vs. the team-only ridge predictor, team+BC ridge predictor, and legacy listed-slot BC. | Diffusion v3 and Inkling 2 Mini sit at the top in net delta; Inkling leads conditional win rate when legal; Random fill sits near or below unmasked. | Inkling's legacy listed-slot BC lead vanishes under shuffled-slot Foul Play, or `predictor_team_only` flips the arm ordering. |
| 2. Predicted vs. measured Foul Play win rate across all 776 Mask Lab teams (scatter by arm + calibration metrics) | How tightly `predictor_team_only` and `predictor_team_bc` track real Foul Play win rates on out-of-distribution Mask Lab completions (and on the 10 unseen validation opponents). | Positive linear relationship (*r* ≈ 0.65–0.85), with `predictor_team_bc` tighter than `predictor_team_only`; slight compression near low HPS win rates. | `predictor_team_only` fails to separate low-win-rate HPS edits (flat cloud or strong systematic bias), warning against using it alone as an RL reward in #477. |
| 3. Net delta by masked family (6-family heatmap/grouped comparison: Foul Play vs. `predictor_team_only`) | Which masked families (e.g., Whole Pokémon vs. Moves vs. Stat Points) actually move Foul Play win rate and where the ridge predictor tracks or misses those gains. | Whole Pokémon drives the largest real and predicted gain; single-move/ability/nature/item edits have smaller deltas. | Ridge predictor over-credits or misses Stat Point or Item edits relative to real Foul Play battles. |

## Commands

```bash
PY=/tmp/vgc-pilot/.venv/bin/python
$PY code/scripts/test_mask_lab_foul_play_474.py
$PY code/src/mask_lab_foul_play_474.py preflight
$PY code/src/mask_lab_foul_play_474.py score-ridge
$PY code/src/mask_lab_foul_play_474.py battle-bc
$PY code/src/mask_lab_foul_play_474.py battle-fp
$PY code/src/mask_lab_foul_play_474.py report
```

## Result (2026-12-01)

**Contract check:** All planned counts matched exactly: **777** distinct canonical teams reconstructed (`776` Showdown-legal + `1` documented neutral-nature 0-Stat-Point edge case `df5eeab8bf0f33c5`), **38,759 / 38,759** shuffled-slot behaviour-cloning battles (`policy_id = 8`, `38,024` distinct cells), and **38,759 / 38,759** shuffled-slot Foul Play deterministic argmax battles (`policy_id = 10`, `38,024` distinct cells; `38,713` new battles across 26 audited chunks + `46` cached battles; **0 errors**, **0 failed samples**, **2 fallbacks** out of `630,859` decisions = `0.0003%`; `170.9 min` active battle time on 8 laptop workers). All 6 preflight probes passed (`preflight.json`: `all_passed: true`, including 0 held-out tournament hits, 0 pilot-team overlap, 0.0 slot-order invariance diff, 0.0 repeatability diff, pilot OOF RMSE `0.0913` team-only / `0.0818` team+BC, `policy_id = 10`, and 2-team smoke battle with 0 errors / 0 fallbacks).

**Headline verdict:**
1. **Shuffled-slot Foul Play battles (`policy_id = 10`) reverse the legacy listed-slot behaviour-cloning top spot, and all three learned models sit within bootstrap noise on full 270-task net Δ.** Across all 270 tasks (illegal completion = `0 pp` fallback to the unmasked starting team, whose mean Foul Play win rate is **1.30%** across 980 battles), **Diffusion v3, 84-field masked completion** (`diffusion_v3`) leads at **+1.92 pp** [+1.17, +2.79] (270/270 legal; 3.22% legal-only win rate), followed by **Ling 3.0 Flash VL, Reg M-B prompt** (`ling_regmb`) at **+1.59 pp** [+0.80, +2.49] (149/270 legal; 4.17% legal-only), **Inkling 2 Mini, Reg M-B prompt** (`inkling_regmb`) at **+1.50 pp** [+0.81, +2.30] (128/270 legal, 127 scored; **4.47%** legal-only — highest conditional win rate), and **Random legal fill** (`random_fill`) at **−0.19 pp** [−0.37, −0.01] (1.11%). All three pairwise full-270-task net gaps span zero (`Inkling − Diffusion v3`: −0.42 pp [−1.08, +0.25]; `Ling − Diffusion v3`: −0.33 pp [−1.09, +0.44]; `Inkling − Ling`: −0.09 pp [−0.73, +0.52]). On jointly legal tasks, Ling beats Diffusion v3 (**+1.30 pp** [+0.42, +2.41], `n = 149`) while Inkling sits +0.65 pp [−0.41, +1.83] vs. Diffusion v3 (`n = 127`) and −0.82 pp [−1.84, +0.08] vs. Ling (`n = 98`).
2. **Both ridge predictors pass their confirmatory criterion and preserve the exact 4/4 arm ordering, with an important per-family caveat for #477.** Across all 776 legal Mask Lab teams against the 49 distinct top-50 meta teams (single-battle Foul Play noise RMSE floor **0.0222**):
   - **Team only, no behaviour-cloning win rate** (`predictor_team_only`): Pearson *r* = **0.695** [0.608, 0.758], Spearman ρ = **0.341**, RMSE = **0.0514** (noise-corrected **0.0464**, bias `+0.0061`); on the 10 unseen validation opponents, *r* = **0.600** [0.487, 0.681]. Within-task top-1 selection over ≥2 distinct legal candidates (`n = 269` tasks) gains **+1.06 pp** [+0.72, +1.45] over random pick (3.81% vs. 2.75%; oracle ceiling 5.04%).
   - **Team and behaviour-cloning win rate** (`predictor_team_bc`): Pearson *r* = **0.871** [0.827, 0.900], Spearman ρ = **0.379**, RMSE = **0.0341** (noise-corrected **0.0259**, bias `−0.0010`); on the 10 unseen validation opponents, *r* = **0.764** [0.677, 0.822] (66.4% within-task pairwise accuracy). Beats raw shuffled-slot behaviour cloning (*r* = 0.845, RMSE = 0.0397).
3. **Per-family mechanism & #477 RL reward implication:** Nearly all real Foul Play gain on these 1.30%-win-rate HPS teams comes from **Whole Pokémon** (`diffusion_v3` +14.37 pp, `inkling_regmb` +13.12 pp, `ling_regmb` +12.33 pp, `random_fill` −0.17 pp), with a smaller gain on **Moves** (`diffusion_v3` +0.78 pp, `ling_regmb` +0.63 pp, `inkling_regmb` +0.10 pp). Real deltas on **Stat Points** (+0.07 pp mean), **Items** (+0.01 pp), **Abilities** (+0.12 pp), and **Natures** (−0.41 pp) sit near zero, and `predictor_team_only` has near-zero delta correlation on those four families (`r` from −0.063 to +0.049), while tracking **Whole Pokémon** strongly (`r = 0.796, ρ = 0.845`) and **Moves** moderately (`r = 0.404, ρ = 0.318`). `predictor_team_only` also exhibits an in-distribution bias favoring `diffusion_v3` (`+2.19 pp` mean bias; over-crediting Diffusion v3 Moves at `+4.27 pp` predicted vs. `+0.78 pp` real) while under-crediting LLM Whole Pokémon picks (`inkling_regmb` `+6.41 pp` predicted vs. `+13.12 pp` real; `ling_regmb` `+6.56 pp` vs. `+12.33 pp` real). **Consequence for #477:** Showdown legality is the dominant lever for Inkling 2 Mini (47.4% legal today vs. 100% for Diffusion v3), so Unsloth RL should make legality the primary reward across all 6 families, use `predictor_team_only` only as a legality-gated secondary bonus (meaningful mainly on Whole Pokémon and Moves), and always confirm final arms with direct `policy_id = 10` battles.

### What this result cannot show

- Scores measure masked completion on 5 random legal HPS starting teams (1.30% baseline win rate) against the 49 distinct top-50 meta teams under `policy_id = 10`; they do not measure edits on already-strong meta teams (where Stat Points, Items, Abilities, and Natures can carry larger real effects) or performance against held-out tournament teams (ranks 51–100, kept locked out per contamination barrier).
- Individual candidate completions have 1 battle per meta opponent (`SE ≈ 0.039` at `p = 0.08`), so team-level ranking among near-0% HPS teams is heavily battle-noise limited even for the ground-truth label.

## Deviations

- **Launchd environment fix (before battles ran):** Initial `launchd` launch on 2026-11-30 failed immediately in `heldout.py` (`OSError: [Errno 11] Resource deadlock avoided`) because macOS blocks `launchd` jobs from reading `~/Documents`. Fixed by exporting `TOP50_EVS=$HOME/vgc-data/results/top50_evs.json` and `HELDOUT_EVS=$HOME/vgc-data/results/heldout_next50_evs.json` in `~/vgc-data/mask_lab_foul_play_474/mask_lab_474.zsh` before running the full 38,759-battle sweep on 2026-12-01.
- **Figure layout refinement (after seeing results):** Upgraded Figure 2 to a two-panel scatter (`predictor_team_only` alongside `predictor_team_bc`) and Figure 3 to a two-panel 6-family bar chart (`foul_play_det_top50` above `predictor_team_only`) to match the pre-registered storyboard frames directly; no statistical analysis, candidate set, or battle count changed.
