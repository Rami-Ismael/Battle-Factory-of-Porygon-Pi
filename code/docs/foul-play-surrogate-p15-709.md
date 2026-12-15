# Regulation M-B win-rate surrogate model for Rust Foul Play `policy_id = 15` (#709)

**Decision:** Register two complementary `policy_id = 15` Regulation M-B surrogates trained on the **1,000-team combined diverse panel** (`500` canonical `policy_id = 15` pilot teams + `500` disjoint `policy_id = 13` expansion teams, zero held-out ranks 51–100 leakage, `0/5` Mask Lab unmasked starts, `0/40` `#521` prompt source teams), leaving historical `policy_id = 10` predictor `foul_play_det_ridge_team_bc_v1` (`predictor_id = 1`) intact:

1. **Corpus relabeler (`Team + behaviour-cloning win rate, species-bound ridge`, `foul_play_p15_species_bound_ridge_team_bc_v1`, `input_policy_id = 8`):** achieves **`0.0720`** 5-fold `policy_id = 15` RMSE (`0.0757` under 1-battle deployment behaviour-cloning input; Spearman $\rho = 0.858$), exact Bayesian uncertainty calibration (`z`-SD `1.00`, `95%` within 2 SD; 1-battle `z`-SD `1.01`, `93%` within 2 SD), `96%` sign-aligned clean-to-dead held-item swap sensitivity (`-1.34 pp`), `3.27 s` full 1,000-team fit (`1.56 s` per 8,000 teams), and cuts strictly out-of-sample `#522` bias from **`-22.7 pp` (`r = 0.441`)** to **`-8.8 pp` (`r = 0.579`, RMSE `0.1300`)**.
2. **Zero-battle team-only surrogate (`Deep Sets 3-MLP ensemble`, `foul_play_p15_deepsets_team_only_v1`, `input_policy_id = NULL`):** achieves the lowest team-only `policy_id = 15` RMSE (**`0.0762`**, Spearman $\rho = 0.842$), fits 1,000 teams in `6.92 s` (`1.20 s` per 8,000 teams), and cuts strictly out-of-sample `#522` bias from **`-22.7 pp`** to **`-13.0 pp`** (RMSE `0.1709`, `r = 0.492`) with zero battle evaluations required.

## 1. Policy shift (`policy_id = 15` vs. historical policies)

Before training surrogates, we verified overlap agreement between default `policy_id = 15` (`rust_foulplay_det`, 10,000 turn iterations, leads-first Team Preview `2,500 + 500`, lazy node expansion, early stop) and historical policies on identical teams in `~/vgc-data/matchup_regmb.sqlite`, including `6,419` newly battled `policy_id = 15` games and `6,419` backfilled behaviour-cloning (`policy_id = 8`) games across all `131` unique legal `#522` OLMo-generated teams.

| Panel and comparison | Teams | `policy_id = 15` mean (SD) | Reference mean (SD) | Mean shift (`p15 - ref`) | MAD | RMSE | Pearson *r* / Spearman $\rho$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diverse pilot: `policy_id = 15` vs. `policy_id = 11` | 500 | 0.2650 (0.1519) | 0.2638 (0.1504) | `+0.12 ± 0.25 pp` | 4.24 pp | 0.0559 | 0.932 / 0.922 |
| Diverse pilot: `policy_id = 15` vs. `policy_id = 10` | 500 | 0.2650 (0.1519) | 0.2673 (0.1525) | `-0.23 ± 0.26 pp` | 4.32 pp | 0.0580 | 0.927 / 0.915 |
| Diverse pilot: `policy_id = 15` vs. behaviour cloning (`policy_id = 8`) | 500 | 0.2650 (0.1519) | 0.3144 (0.1772) | `-4.94 ± 0.48 pp` | 8.61 pp | 0.1178 | 0.799 / 0.774 |
| Meta round-robin: `policy_id = 15` vs. `policy_id = 11` | 49 | 0.5000 (0.0936) | 0.5000 (0.0975) | `+0.00 ± 0.51 pp` | 2.96 pp | 0.0352 | 0.933 / 0.917 |
| Meta round-robin: `policy_id = 15` vs. `policy_id = 10` | 49 | 0.5000 (0.0936) | 0.5000 (0.0963) | `+0.00 ± 0.55 pp` | 2.97 pp | 0.0382 | 0.919 / 0.876 |
| `#522` OLMo teams: `policy_id = 15` vs. `policy_id = 14` | 131 | 0.4415 (0.1159) | 0.4420 (0.1127) | `-0.05 ± 0.79 pp` | 7.06 pp | 0.0902 | 0.688 / 0.662 |
| `#522` OLMo teams: `policy_id = 15` vs. behaviour cloning (`policy_id = 8`) | 131 | 0.4415 (0.1159) | 0.4219 (0.1175) | `+1.96 ± 1.00 pp` | 9.22 pp | 0.1156 | 0.524 / 0.514 |

**Takeaway:** `policy_id = 15` exhibits zero systematic win-rate shift against `policy_id = 11` (`+0.12 ± 0.25 pp`, `r = 0.932`, right at the two-battle reliability ceiling $\sqrt{0.934 \times 0.931} = 0.933$) and against `policy_id = 14` on `#522` (`-0.05 ± 0.79 pp`). Therefore, pooling the `500` disjoint `policy_id = 13` expansion teams (`foul_play_label_pilot_1000`) directly with the `500` `policy_id = 15` pilot teams adds 500 diverse teams with zero shift distortion, avoiding the ~6% errors-in-variables slope attenuation (`slope = 0.941`) introduced by noisy OLS policy recalibration.

## 2. 5-fold cross-validation across feature regimes and `#507` model families

All models are evaluated strictly on the same 5-fold `policy_id = 15` held-out pilot targets (`500` teams, `49,000` battles, `seed = 419`; irreducible two-battle noise RMSE floor **`0.0391`**, split-half `r = 0.876`, Spearman–Brown reliability `0.934`).

### Team-features-only (zero battle inputs)

| Model (pure `policy_id = 15`, 500 teams) | Code ID | 500-team RMSE [95% CI] | 500-team *r* / $\rho$ | 1,000-team (`p15 + p13` raw) RMSE | 1,000-team $\rho$ | Uncertainty *z*-SD (within 2 SD) | 500 / 1,000 fit time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No features, training-fold mean | `surr_train_mean` | 0.1520 [0.1447, 0.1591] | -0.055 / -0.049 | — | — | 1.00 (99%) | 0.00s / — |
| Bag-of-fields ridge (49-opponent baseline) | `surr_ridge_bag49` | 0.0898 [0.0844, 0.0952] | 0.808 / 0.770 | 0.0831 | 0.811 | 0.99 (96%) | 0.15s / 0.45s |
| Species-bound ridge | `surr_ridge_species_bound` | 0.0859 [0.0809, 0.0910] | 0.826 / 0.800 | 0.0783 | 0.837 | 1.00 (95%) | 0.92s / 3.35s |
| Species-bound XGBoost | `surr_xgb_species_bound` | 0.0842 [0.0789, 0.0897] | 0.835 / 0.815 | 0.0788 | 0.839 | 21.26 (20%) | 28.15s / 89.18s |
| Deep Sets 3-MLP ensemble | `surr_deepsets_mlp` | **0.0826** [0.0776, 0.0877] | **0.842** / 0.814 | **0.0762** | **0.842** | 7.19 (57%) | 2.63s / 6.92s |

### Team + behaviour cloning (`policy_id = 8`)

| Model | Code ID | 500-team 2-battle RMSE | 500-team 1-battle deploy RMSE | 1,000-team (`p15 + p13` raw) 2-battle RMSE | 1,000-team 1-battle deploy RMSE | 1,000-team $\rho$ | 1,000-team *z*-SD (2 SD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No training, behaviour-cloning win rate as the guess | `surr_bc_identity` | 0.1179 | 0.1270 | — | — | 0.774 | 0.91 (92%) |
| No team features, linear behaviour-cloning calibration | `surr_bc_calibrate` | 0.0914 | 0.0981 | — | — | 0.773 | 1.00 (94%) |
| Team + BC win rate, bag-of-fields ridge | `surr_ridge_bag49_bc` | 0.0775 | 0.0827 | 0.0731 | 0.0765 | 0.849 | 0.98 (94%) |
| Team + BC win rate, species-bound ridge | `surr_ridge_species_bound_bc` | 0.0755 | 0.0808 | **0.0720** | **0.0757** | **0.858** | **1.00 (95%)** |
| Team + BC win rate, species-bound XGBoost | `surr_xgb_species_bound_bc` | **0.0751** | **0.0781** | 0.0716 | 0.0743 | 0.859 | 20.56 (19%) |
| Team + BC win rate, Deep Sets 3-MLP ensemble | `surr_deepsets_mlp_bc` | 0.0782 | 0.0793 | **0.0715** | **0.0729** | **0.863** | 4.64 (55%) |

Lineup-grouped 5-fold CV (unseen 6-species lineups) confirms the same ordering (`surr_ridge_species_bound_bc`: `0.0759`, beating bag-of-fields `0.0769`, XGBoost `0.0771`, and Deep Sets `0.0804`), exact `0.0` slot-order invariance holds across all arms, and `surr_ridge_species_bound` leads clean-to-dead item swap sensitivity (`-1.34 pp`, `96%` sign-aligned, canonical `Kingambit @ Black Glasses` / `Whimsicott @ Focus Sash` swap `-0.88 pp` vs. wrong-sign `+1.20 pp` for Deep Sets).

## 3. Out-of-distribution validation on the 131 `#522` OLMo-generated teams

Strictly out-of-sample scoring (trained on diverse pilot panels only) decomposes the historical `-22.7 pp` downward bias into three distinct effects:

| Training panel and model | vs. `policy_id = 14` bias | vs. `policy_id = 14` RMSE | vs. `policy_id = 14` *r* / $\rho$ | vs. `policy_id = 15` bias | vs. `policy_id = 15` RMSE | vs. `policy_id = 15` *r* / $\rho$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical `policy_id = 10` bag-of-fields ridge (`#522` baseline) | `-22.7 pp` | 0.2504 | 0.441 / 0.425 | `-22.6 pp` | 0.2510 | 0.440 / 0.428 |
| `policy_id = 15` 500 team-only: bag-of-fields ridge | `-22.0 pp` | 0.2447 | 0.424 / 0.409 | `-21.9 pp` | 0.2452 | 0.430 / 0.413 |
| `policy_id = 15` 500 team-only: species-bound ridge | `-15.4 pp` | 0.1853 | 0.430 / 0.390 | `-15.3 pp` | 0.1867 | 0.423 / 0.390 |
| `policy_id = 15 + 13` 1,000 raw team-only: Deep Sets 3-MLP | `-13.1 pp` | 0.1737 | 0.437 / 0.399 | **`-13.0 pp`** | **0.1709** | **0.492** / 0.460 |
| `policy_id = 15` 500 team + BC: species-bound ridge | **`-7.2 pp`** | **0.1215** | 0.533 / 0.491 | **`-7.1 pp`** | **0.1188** | **0.587** / **0.571** |
| `policy_id = 15 + 13` 1,000 raw team + BC: species-bound ridge | `-8.8 pp` | 0.1325 | 0.524 / 0.461 | `-8.8 pp` | 0.1300 | **0.579** / 0.543 |
| Prompt-grouped mixed CV (team-only, species-bound ridge) | `-5.1 pp` | 0.1243 | 0.420 / 0.395 | `-5.1 pp` | 0.1235 | 0.413 / 0.392 |
| Prompt-grouped mixed CV (team-only, Deep Sets 3-MLP) | `-3.9 pp` | 0.1204 | 0.391 / 0.382 | **`-3.9 pp`** | **0.1199** | 0.389 / 0.383 |
| Prompt-grouped mixed CV (team + BC, species-bound ridge) | **`-2.4 pp`** | **0.1031** | **0.556** / 0.526 | **`-2.4 pp`** | **0.1010** | **0.567** / **0.547** |

1. **Stale policy was not the main culprit:** switching only from `policy_id = 10` to `policy_id = 15` on bag-of-fields ridge moved bias only from `-22.7 pp` to `-22.0 pp`.
2. **Better team features cut bias nearly in half:** species-bound indicators and Deep Sets 3-MLP (1,000 diverse teams) cut zero-battle bias to `-13.0 pp` (RMSE `0.1709`, `r = 0.492`).
3. **Behaviour-cloning input and domain coverage close the remaining gap:** adding `policy_id = 8` win rate slashes strictly out-of-sample bias to `-7.1` to `-8.8 pp` (`r = 0.579–0.587`), and mixing prompt-disjoint `#522` completions (grouped strictly by all 37 `task_id` templates) eliminates almost all residual shift (`-2.4 pp` bias, RMSE `0.1010`) with **zero regression on the diverse 500-team pilot folds** (`0.0753` vs. `0.0755`, `-0.0002`).

## 4. Registered predictors in `~/vgc-data/matchup_regmb.sqlite`

Historical `predictor_id = 1` (`foul_play_det_ridge_team_bc_v1`, `target_policy_id = 10`, `459,681` rows) was left untouched.

| `predictor_id` | Predictor name | Model family | Target / input policy | Training panel | 5-fold RMSE (1-battle deploy) | Corpus teams scored (`team_predicted_score`) |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 1 | `foul_play_det_ridge_team_bc_v1` *(preserved)* | `ridge_multi_fidelity_loocv` | `10` / `8` | 500 (`p10`) | 0.0818 (0.0846) | 459,681 |
| **2** | **`foul_play_p15_species_bound_ridge_team_bc_v1`** | `ridge_species_bound_bc` | **`15` / `8`** | `1,000` (`p15 + p13` raw) | `0.0720 (0.0757)` | `499,058` (`0` held-out) |
| **3** | **`foul_play_p15_deepsets_team_only_v1`** | `deepsets_mlp` | **`15` / `NULL`** | `1,000` (`p15 + p13` raw) | `0.0762 (0.0762)` | 0 *(zero-battle v1 bundle)* |
| **4** | **`foul_play_p15_species_bound_ridge_team_bc_v2`** *(current corpus default)* | `ridge_species_bound_bc` | **`15` / `8`** | **`6,325` (`+325` human + `5k` strat)** | **`0.0662 (0.0681)`** | **`499,058`** (`0` held-out) |
| **5** | **`foul_play_p15_deepsets_team_only_v2`** *(current zero-battle default)* | `deepsets_mlp` | **`15` / `NULL`** | **`6,325` (`+325` human + `5k` strat)** | **`0.0684 (0.0684)`** | 0 *(zero-battle v2 bundle, `-0.2 pp` `#522` bias)* |
| **6** | **`foul_play_p15_species_bound_ridge_team_only_v2`** *(calibrated zero-battle linear)* | `ridge_species_bound` | **`15` / `NULL`** | **`6,325` (`+325` human + `5k` strat)** | **`0.0697 (0.0697)`** | 0 *(zero-battle v2 bundle, `r = 0.611` on `#522`)* |

## 5. Expanded 6,325-team training panel: solving `#522` strictly out-of-sample

Because `policy_id = 15` runs at **`~3,380 battles/min`** on 10 laptop CPU workers, we expanded the `policy_id = 15` training set by battling `260,925` additional games (`1` game per `top50` opponent = `49` battles/team) across two leak-free slices (strictly excluding `top50`, held-out ranks 51–100, Mask Lab unmasked starts, and every `#521` source team, `#521` perplexity control team, and `#522` fill):

- **`325` clean `vgcpastes` human tournament teams** (`15,925` battles in `4m 45s`, mean `policy_id = 15` win rate `0.483`).
- **`5,000` win-rate-stratified synthetic corpus teams** (`1,250` per behaviour-cloning win-rate band `<0.25`, `0.25–0.40`, `0.40–0.55`, `>=0.55`; `245,000` battles in `~72 min`, mean `policy_id = 15` win rate `0.333`).

Evaluating nested training stages (`500 → 1,000 → 1,325 → 3,325 → 6,325`) strictly on the canonical `500`-team `policy_id = 15` pilot folds (2-battle floor `0.0391`) and **strictly out-of-sample on all `131` `#522` OLMo-generated teams** (single-battle `p15` vs. `p14` floor `0.0902`, `r = 0.688`):

| Stage (`N`) | Model | Regime | `p15` 5-fold RMSE | `p15` $\rho$ | 1-battle deploy RMSE | `#522` vs. `p15` bias | `#522` vs. `p15` RMSE | `#522` vs. `p15` *r* / $\rho$ | Fit (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical (`500` `p10`) | Bag-of-fields ridge (`#522` baseline) | Team-only | — | — | — | `-22.6 pp` | 0.2510 | 0.440 / 0.428 | — |
| `500` pilot (`p15`) | Deep Sets 3-MLP | Team-only | 0.0825 | 0.816 | — | `-15.1 pp` | 0.1877 | 0.389 / 0.391 | 4.08 |
| `1,000` (`p15 + p13`) | Deep Sets 3-MLP | Team-only | 0.0762 | 0.842 | — | `-12.1 pp` | 0.1664 | 0.465 / 0.448 | 4.27 |
| `1,325` (`+325` human) | Species-bound ridge | Team-only | 0.0849 | 0.811 | — | `+0.2 pp` | 0.0999 | 0.540 / 0.466 | 4.74 |
| `3,325` (`+325` human + `2k` strat) | Deep Sets 3-MLP | Team-only | 0.0701 | 0.879 | — | `-0.2 pp` | 0.0979 | 0.546 / 0.493 | 8.38 |
| **`6,325` full expanded** | **Deep Sets 3-MLP** | **Team-only** | **`0.0684`** | **`0.884`** | — | **`-0.2 pp`** | **`0.0994`** | `0.551` / `0.525` | 14.15 |
| **`6,325` full expanded** | **Species-bound ridge** | **Team-only** | **`0.0697`** | **`0.878`** | — | `-3.3 pp` | **`0.0980`** | **`0.611` / `0.567`** | 166.19 |
| `1,000` (`p15 + p13`) | Team + BC, species-bound ridge | Team + BC | 0.0720 | 0.858 | 0.0757 | `-8.8 pp` | 0.1300 | 0.579 / 0.544 | 2.13 |
| **`6,325` full expanded** | **Team + BC, species-bound ridge** | **Team + BC** | **`0.0662`** | **`0.883`** | **`0.0681`** | **`-2.4 pp`** | **`0.0912`** | **`0.656` / `0.632`** | 162.50 |
| **`6,325` full expanded** | **Team + BC, Deep Sets 3-MLP** | **Team + BC** | **`0.0650`** | **`0.890`** | **`0.0671`** | **`-1.1 pp`** | `0.0951` | `0.588` / `0.572` | 11.80 |

**Verdict on `#522`:** **Solved strictly out-of-sample.** Adding `325` clean human tournament teams snapped `#522` bias from `-12.1 pp` to near zero immediately, and adding `5,000` win-rate-stratified corpus teams drove both in-distribution `policy_id = 15` RMSE (`0.0684` team-only / `0.0650–0.0662` team + BC, $\rho = 0.883–0.890$) and `#522` OOD RMSE (`0.0980–0.0994` team-only, `-0.2 pp` bias for Deep Sets, `r = 0.611` for Species-bound ridge; `0.0912` / `r = 0.656` for Team + BC species-bound ridge) right to the single-battle noise floor (`0.0902`).

## 6. Reproducibility and artifacts

- **Expanded scaling CLI:** `code/src/foul_play_surrogate_scale_p15.py` (`select-panel`, `battle-panel`, `evaluate`, `figures`, `register`)

- **Validation & registration CLI:** `code/src/foul_play_surrogate_validation.py` (`preflight`, `run`, `figures`, `register`)
- **Surrogate library:** `code/src/foul_play_surrogates.py` (adds optional `bc_wr` across all `#507` families and pickle-free `save_surrogate` / `load_surrogate` with `#677` version stamps)
- **Local results & ECharts visuals:** `~/vgc-data/foul_play_surrogate_p15_709/` (`results.json`, `report.md`, `figures/0_policy_shift.html`, `1_cv_families_regimes.html`, `2_ood_olmo522.html`, `3_calibration_throughput.html`, and version-stamped model bundles under `models/`)
