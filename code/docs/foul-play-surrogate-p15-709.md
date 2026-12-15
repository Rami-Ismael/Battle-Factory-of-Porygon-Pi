# Regulation M-B win-rate surrogate model for Rust Foul Play `policy_id = 15` (#709)

**Decision:** Register versioned `policy_id = 15` Regulation M-B win-rate surrogates in `~/vgc-data/matchup_regmb.sqlite` trained on the **6,322-team leak-free expanded panel** (`500` canonical `policy_id = 15` pilot teams + `500` disjoint `policy_id = 13` pilot teams + `325` clean `vgcpastes` human tournament teams + `4,997` win-rate-stratified corpus teams; zero held-out ranks 51–100 leakage, `0/5` Mask Lab unmasked starts including 48-field variants, `0/290` `#521` prompt sources and perplexity controls, `0/131` `#522` fills, with real battle turn counts stored in SQLite `cell_turns`), leaving historical `policy_id = 10` predictor `foul_play_det_ridge_team_bc_v1` (`predictor_id = 1`) and `1,000`-team `v1` baselines (`predictor_id = 2, 3`) intact:

1. **Zero-battle default (`Deep Sets 3-MLP ensemble`, `foul_play_p15_deepsets_team_only_v2`, `predictor_id = 5`, `input_policy_id = NULL`):** achieves **`0.0627`** 5-fold `policy_id = 15` RMSE (Spearman $\rho = 0.899$, beating every team-only and Team + Behavior Cloning linear model with zero battle inputs), fits `6,322` teams in `25.0 s`, scores `1,000` pastes in `0.18 s` on CPU (`~4,800×` faster wall-clock than 10-core Rust Foul Play), cuts strictly out-of-distribution (OOD) `#522` bias from **`-22.6 pp`** (`r = 0.440`, RMSE `0.2510`) to **`+0.8 pp`** (`r = 0.602`, $\rho = 0.586$, RMSE `0.0957`), and leads per-edit dead-item sensitivity (`r = +0.429` across `304` battled edits).
2. **Behavior-cloning-assisted corpus relabeler (`Species-bound ridge`, `foul_play_p15_species_bound_ridge_team_bc_v2`, `predictor_id = 4`, `input_policy_id = 8`):** achieves **`0.0662`** 5-fold RMSE (`0.0681` under 1-battle deployment Behavior Cloning input, $\rho = 0.883$), calibrated Bayesian uncertainty, `#522` OOD RMSE **`0.0913`** (`-2.5 pp` bias, `r = 0.655`, $\rho = 0.631$), `6/7` dead-item categories inside the real battled 95% confidence interval (`r = +0.402`), and relabels all `499,058` non-held-out corpus teams using `top50`-weighted unpooled Behavior Cloning (`policy_id = 8`) win rates matching training.
3. **Zero-battle calibrated linear model (`Species-bound ridge`, `foul_play_p15_species_bound_ridge_team_only_v2`, `predictor_id = 6`, `input_policy_id = NULL`):** achieves **`0.0697`** 5-fold RMSE ($\rho = 0.878$), `#522` OOD RMSE **`0.0981`** (`-3.3 pp` bias, `r = 0.611`, $\rho = 0.566$), and `6/7` dead-item categories inside the real battled 95% confidence interval (`0.90 pp` category mean absolute error).

## 1. Policy shift (`policy_id = 15` vs. historical policies)

Before training surrogates, we verified overlap agreement between default `policy_id = 15` (`rust_foulplay_det`, 10,000 turn iterations, leads-first Team Preview `2,500 + 500`, lazy node expansion, early stop) and historical policies on identical teams in `~/vgc-data/matchup_regmb.sqlite`, including `6,419` newly battled `policy_id = 15` games and `6,419` backfilled Behavior Cloning (`policy_id = 8`, abbreviated BC below) games across all `131` unique legal `#522` OLMo-generated teams.

| Panel and comparison | Teams | `policy_id = 15` mean (SD) | Reference mean (SD) | Mean shift (`policy_id = 15 - ref`) | Mean absolute difference | RMSE | Pearson *r* / Spearman $\rho$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diverse pilot: `policy_id = 15` vs. `policy_id = 11` | 500 | 0.2650 (0.1519) | 0.2638 (0.1504) | `+0.12 ± 0.25 pp` | 4.24 pp | 0.0559 | 0.932 / 0.922 |
| Diverse pilot: `policy_id = 15` vs. `policy_id = 10` | 500 | 0.2650 (0.1519) | 0.2673 (0.1525) | `-0.23 ± 0.26 pp` | 4.32 pp | 0.0580 | 0.927 / 0.915 |
| Diverse pilot: `policy_id = 15` vs. Behavior Cloning (`policy_id = 8`) | 500 | 0.2650 (0.1519) | 0.3144 (0.1772) | `-4.94 ± 0.48 pp` | 8.61 pp | 0.1178 | 0.799 / 0.774 |
| Meta round-robin: `policy_id = 15` vs. `policy_id = 11` | 49 | 0.5000 (0.0936) | 0.5000 (0.0975) | `+0.00 ± 0.51 pp` | 2.96 pp | 0.0352 | 0.933 / 0.917 |
| Meta round-robin: `policy_id = 15` vs. `policy_id = 10` | 49 | 0.5000 (0.0936) | 0.5000 (0.0963) | `+0.00 ± 0.55 pp` | 2.97 pp | 0.0382 | 0.919 / 0.876 |
| `#522` OLMo teams: `policy_id = 15` vs. `policy_id = 14` | 131 | 0.4415 (0.1159) | 0.4420 (0.1127) | `-0.05 ± 0.79 pp` | 7.06 pp | 0.0902 | 0.688 / 0.662 |
| `#522` OLMo teams: `policy_id = 15` vs. Behavior Cloning (`policy_id = 8`) | 131 | 0.4415 (0.1159) | 0.4219 (0.1175) | `+1.96 ± 1.00 pp` | 9.22 pp | 0.1156 | 0.524 / 0.514 |

**Takeaway:** `policy_id = 15` exhibits zero systematic win-rate shift against `policy_id = 11` (`+0.12 ± 0.25 pp`, `r = 0.932`, right at the two-battle reliability ceiling $\sqrt{0.934 \times 0.931} = 0.933$) and against `policy_id = 14` on `#522` (`-0.05 ± 0.79 pp`). Therefore, pooling the `500` disjoint `policy_id = 13` expansion teams (`foul_play_label_pilot_1000`) directly with the `500` `policy_id = 15` pilot teams adds 500 diverse teams with zero shift distortion, avoiding the ~6% errors-in-variables slope attenuation (`slope = 0.941`) introduced by noisy Ordinary Least Squares (OLS) policy recalibration.

## 2. Pilot 5-fold cross-validation across feature regimes and model families (`500` and `1,000` teams)

All models are evaluated strictly on the same 5-fold `policy_id = 15` held-out pilot targets (`500` teams, `49,000` battles, `seed = 419`; irreducible two-battle noise RMSE floor **`0.0391`**, split-half `r = 0.876`, Spearman–Brown reliability `0.934`).

### Team-features-only (zero battle inputs)

| Model | Code ID | 500-team RMSE [95% CI] | 500-team *r* / $\rho$ | 1,000-team (raw `policy_id = 15 + 13`) RMSE | 1,000-team $\rho$ | Uncertainty *z*-SD (within 2 SD) | 500 / 1,000 fit time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training-fold mean (no features) | `surr_train_mean` | 0.1520 [0.1447, 0.1591] | -0.055 / -0.049 | — | — | 1.00 (99%) | 0.00s / — |
| Bag-of-fields ridge (49-opponent baseline) | `surr_ridge_bag49` | 0.0898 [0.0844, 0.0952] | 0.808 / 0.770 | 0.0832 | 0.811 | 0.99 (96%) | 0.14s / 0.37s |
| Species-bound ridge | `surr_ridge_species_bound` | 0.0860 [0.0809, 0.0910] | 0.826 / 0.800 | 0.0783 | 0.837 | 1.00 (95%) | 0.65s / 1.95s |
| Species-bound XGBoost | `surr_xgb_species_bound` | 0.0844 [0.0789, 0.0897] | 0.835 / 0.812 | 0.0783 | 0.843 | 21.26 (20%) | 14.19s / 20.85s |
| Deep Sets 3-MLP ensemble | `surr_deepsets_mlp` | **0.0820** [0.0776, 0.0877] | **0.842** / 0.819 | **0.0762** | **0.844** | 7.19 (57%) | 2.19s / 6.40s |

### Team + Behavior Cloning (`policy_id = 8`)

| Model | Code ID | 500-team 2-battle RMSE | 500-team 1-battle deploy RMSE | 1,000-team (raw `policy_id = 15 + 13`) 2-battle RMSE | 1,000-team 1-battle deploy RMSE | 1,000-team $\rho$ | 1,000-team *z*-SD (2 SD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behavior Cloning win rate as guess (no training) | `surr_bc_identity` | 0.1179 | 0.1270 | — | — | 0.774 | 0.91 (92%) |
| Linear Behavior Cloning calibration (no team features) | `surr_bc_calibrate` | 0.0914 | 0.0981 | — | — | 0.773 | 1.00 (94%) |
| Bag-of-fields ridge | `surr_ridge_bag49_bc` | 0.0775 | 0.0827 | 0.0732 | 0.0765 | 0.849 | 0.98 (94%) |
| Species-bound ridge | `surr_ridge_species_bound_bc` | 0.0757 | 0.0808 | **0.0720** | **0.0757** | **0.858** | **1.00 (95%)** |
| Species-bound XGBoost | `surr_xgb_species_bound_bc` | **0.0746** | **0.0781** | 0.0718 | 0.0743 | 0.856 | 20.56 (19%) |
| Deep Sets 3-MLP ensemble | `surr_deepsets_mlp_bc` | 0.0776 | 0.0793 | **0.0716** | **0.0729** | **0.862** | 4.64 (55%) |

Lineup-grouped 5-fold cross-validation (unseen 6-species lineups) confirms the same ordering (`Team + BC, species-bound ridge` at `0.0759`, beating bag-of-fields `0.0769`, XGBoost `0.0771`, and Deep Sets `0.0804`), and exact `0.0` slot-order invariance holds across every model family.

## 3. Expanded 6,322-team training panel: solving `#522` strictly out-of-sample

Because `policy_id = 15` runs at **`3,431 battles/min`** on 10 laptop CPU workers, we expanded the `policy_id = 15` training set by battling `260,925` additional games (`1` game per `top50` opponent = `49` battles/team), storing all battle turn counts in SQLite `cell_turns` (`293,020` `policy_id = 15` cells, `325,752` battles, 100% turn coverage), and filtering strictly on both `canon_hash` and 48-field `grid_hash` against every benchmark (`top50`, held-out ranks 51–100, Mask Lab unmasked starts, `#521` sources/controls, and `#522` fills):

- **`325` clean `vgcpastes` human tournament teams** (`15,925` battles in `4m 45s`, mean `policy_id = 15` win rate `0.483`).
- **`4,997` win-rate-stratified synthetic corpus teams** (`~1,250` per Behavior Cloning win-rate band `<0.25`, `0.25–0.40`, `0.40–0.55`, `>=0.55`, after pruning 3 teams whose 48-field `grid_hash` matched Mask Lab starts; mean `policy_id = 15` win rate `0.333`).

Evaluating nested training stages (`500 → 1,000 → 1,325 → 3,324 → 6,322`, with per-fold 48-field `grid_hash` deduplication) strictly on the canonical `500`-team `policy_id = 15` pilot folds (two-battle floor `0.0391`) and **strictly out-of-sample on all `131` `#522` OLMo-generated teams** (1-battle `policy_id = 15` vs. `policy_id = 14` empirical reference `0.0902` / `r = 0.688`; irreducible 1-battle oracle floor `0.0902 / √2 = 0.0638` / oracle `r = 0.829`):

| Training stage (`N`) | Model | Feature regime | `policy_id = 15` 5-fold RMSE | `policy_id = 15` $\rho$ | 1-battle deploy RMSE | `#522` vs. `policy_id = 15` bias | `#522` vs. `policy_id = 15` RMSE | `#522` vs. `policy_id = 15` *r* / $\rho$ | Fit (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical (`500`, `policy_id = 10`) | Bag-of-fields ridge (`#522` baseline) | Team-only | — | — | — | `-22.6 pp` | 0.2510 | 0.440 / 0.428 | — |
| `500` pilot | Deep Sets 3-MLP | Team-only | 0.0820 | 0.819 | — | `-16.0 pp` | 0.1963 | 0.366 / 0.351 | 2.19 |
| `1,000` pilot (raw `policy_id = 15 + 13`) | Deep Sets 3-MLP | Team-only | 0.0762 | 0.844 | — | `-14.6 pp` | 0.1856 | 0.494 / 0.471 | 6.40 |
| `1,325` (`+325` human) | Deep Sets 3-MLP | Team-only | 0.0740 | 0.857 | — | `+2.7 pp` | 0.1050 | 0.545 / 0.490 | 7.22 |
| `3,324` (`+325` human, `+2k` stratified) | Deep Sets 3-MLP | Team-only | 0.0678 | 0.881 | — | `+1.6 pp` | 0.0983 | 0.580 / 0.561 | 14.97 |
| **`6,322` full expanded** | **Deep Sets 3-MLP** | **Team-only** | **`0.0627`** | **`0.899`** | — | **`+0.8 pp`** | **`0.0957`** | **`0.602` / `0.586`** | **24.98** |
| **`6,322` full expanded** | **Species-bound ridge** | **Team-only** | **`0.0697`** | **`0.878`** | — | `-3.3 pp` | **`0.0981`** | **`0.611` / `0.566`** | 138.65 |
| `1,000` pilot (raw `policy_id = 15 + 13`) | Species-bound ridge | Team + BC | 0.0720 | 0.858 | 0.0757 | `-9.2 pp` | 0.1322 | 0.586 / 0.553 | 1.93 |
| **`6,322` full expanded** | **Species-bound ridge** | **Team + BC** | **`0.0662`** | **`0.883`** | **`0.0681`** | **`-2.5 pp`** | **`0.0913`** | **`0.655` / `0.631`** | 131.72 |
| **`6,322` full expanded** | **Deep Sets 3-MLP** | **Team + BC** | **`0.0617`** | **`0.900`** | **`0.0631`** | **`+0.3 pp`** | **`0.0917`** | **`0.638` / `0.614`** | **24.27** |

**Key findings:**
1. **Real battle turns + SD floors unlocked a major Deep Sets gain:** replacing dummy constant turns with real `cell_turns` from SQLite and flooring sparse functional-indicator SDs cut **Team-only Deep Sets** 5-fold RMSE from `0.0684` to **`0.0627`** ($\rho = 0.899$) and boosted `#522` OOD correlation from `0.551` to **`0.602`** (`+0.8 pp` bias), outperforming Team + BC species-bound ridge (`0.0662`) without requiring any Behavior Cloning battles.
2. **Dead-item sensitivity (`304` real battled edits across 7 categories):** Team-only Deep Sets `v2` achieves the highest per-edit correlation (**`r = +0.429`**, `1.00 pp` category MAE, `5/7` inside 95% CI, wrong Mega Stone `-5.23 pp` vs. real `-7.32 pp`); both Species-Bound Ridge `v2` models reach **`6/7` inside the real 95% CI** (`0.90 pp` / `1.05 pp` category MAE, `r = +0.400` / `+0.402`, with `empty_item` now inside the real 95% CI at `+0.59 pp` thanks to rare-category regularization).
3. **Verdict on `#522`:** **Solved strictly out-of-sample.** Adding clean human tournament teams snapped `#522` bias from `-14.6 pp` to near zero immediately, and scaling to `6,322` teams brought both zero-battle Deep Sets (`0.0957`, `r = 0.602`) and Team + BC surrogates (`0.0913–0.0917`, `r = 0.638–0.655`) right alongside the 1-battle `policy_id = 15` vs. `policy_id = 14` empirical reference (`0.0902`, `r = 0.688`; irreducible 1-battle oracle floor `0.0638`).

## 4. Registered predictors in `~/vgc-data/matchup_regmb.sqlite`

Historical `predictor_id = 1` (`foul_play_det_ridge_team_bc_v1`, `target_policy_id = 10`, `459,681` rows) was left untouched.

| `predictor_id` | Predictor name | Model family | Target / input policy | Training panel | 5-fold RMSE (1-battle deploy) | Corpus teams scored (`team_predicted_score`) |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 1 | `foul_play_det_ridge_team_bc_v1` *(preserved)* | `ridge_multi_fidelity_loocv` | `10` / `8` | 500 (`policy_id = 10`) | 0.0818 (0.0846) | 459,681 |
| 2 | `foul_play_p15_species_bound_ridge_team_bc_v1` | `ridge_species_bound_bc` | `15` / `8` | `1,000` (raw `15 + 13`) | 0.0720 (0.0757) | 499,058 (`0` held-out) |
| 3 | `foul_play_p15_deepsets_team_only_v1` | `deepsets_mlp` | `15` / `NULL` | `1,000` (raw `15 + 13`) | 0.0762 (0.0762) | 0 *(zero-battle v1 bundle)* |
| **4** | **`foul_play_p15_species_bound_ridge_team_bc_v2`** *(current corpus default)* | `ridge_species_bound_bc` | **`15` / `8`** | **`6,322`** (`+325` human, `+4,997` stratified) | **`0.0662 (0.0681)`** | **`499,058`** (`0` held-out, weighted unpooled BC) |
| **5** | **`foul_play_p15_deepsets_team_only_v2`** *(current zero-battle default)* | `deepsets_mlp` | **`15` / `NULL`** | **`6,322`** (`+325` human, `+4,997` stratified) | **`0.0627 (0.0627)`** | 0 *(zero-battle v2 bundle, `+0.8 pp` `#522` bias, `r = 0.602`)* |
| **6** | **`foul_play_p15_species_bound_ridge_team_only_v2`** *(calibrated zero-battle linear)* | `ridge_species_bound` | **`15` / `NULL`** | **`6,322`** (`+325` human, `+4,997` stratified) | **`0.0697 (0.0697)`** | 0 *(zero-battle v2 bundle, `r = 0.611` on `#522`)* |

## 5. Reproducibility and artifacts

- **Database battle-turns storage:** `code/src/matchup_db.py` (`cell_turns` table, `matchup.mean_turns` view column, `backfill_turns_from_evidence`) and `code/src/rust_matchup_runner.py` (records `turns` by default for all Rust Foul Play battles).
- **Expanded scaling CLI:** `code/src/foul_play_surrogate_scale_p15.py` (`select-panel`, `battle-panel`, `evaluate`, `figures`, `register`).
- **Validation & registration CLI:** `code/src/foul_play_surrogate_validation.py` (`preflight`, `run`, `figures`, `register`).
- **Surrogate library:** `code/src/foul_play_surrogates.py` (optional `bc_wr` across all model families, primal/dual Cholesky LOOCV via `scipy.linalg`, `NaN`-masked turns loss, SD floors, rare-category regularization, and safe weights-only `save_surrogate` / `load_surrogate` with `#677` version stamps).
- **Local results & ECharts visuals:** `~/vgc-data/foul_play_surrogate_p15_709/` (`results.json`, `report.md`, `scaling_results.json`, `scaling_report.md`, `figures/0_policy_shift.html` through `5_scaling_ood_522.html`, and version-stamped model bundles under `models/`).
