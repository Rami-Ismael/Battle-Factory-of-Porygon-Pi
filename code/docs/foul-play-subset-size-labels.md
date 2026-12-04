# Subset-size Foul Play training labels on the early-phase-change recipe: does a variable meta-pool subset (`k` to 39) help or hurt?

Pre-registration, 2026-12-03, before any of these Modal trainings or battles started. Follows [Subset size for training labels](subset-size-labels.md) (issue [#118](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/118), map [Opponent prompt: does telling the diffusion model its opponents help it beat them?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/115)) and incorporates the Foul Play label and early-phase-change lessons from [Absorbing mask diffusion on ridge-predicted Foul Play labels](foul-play-ridge-84-fields.md) and [Pokémon-to-field matching circuit emergence](slot-binding-circuit.md). Mode: **exploratory**, one training seed (`seed = 0`) per arm.

## Why this rerun

In the original 2026-11-07 subset-size experiment (the behaviour-cloning subset-size checkpoints `stat65_subset_39`, `stat65_subset_10_39`, and `stat65_subset_1_39`), training used the old per-field masking schedule, legal Pokémon construction tables in the loss, a `4e-4` learning rate, and single-battle behaviour-cloning labels (`policy_id = 8`). On that setup, subsampling `10 to 39` or `1 to 39` opponents added large single-battle noise (`SD = 0.063` and `0.122` around the all-39 label), every arm stopped near a `0.50` behaviour-cloning win rate, and both subset arms increased ask-versus-got mean squared error (MSE).

Since then, three findings changed the 84-field discrete diffusion baseline:

1. **Early phase-change recipe:** Switching from per-field masking with tables in the loss (`4e-4`) to the **linear masking schedule (`1 − α(t) = t`), table-free loss (`NO_TABLE_LOSS`), GIDD-style cosine learning rate (`5e-4 → 5e-5`, 1,000-step warm-up, fixed `0.999` exponential moving average)**, and **smooth ridge-predicted Foul Play labels** moved the slot-binding phase transition **14–22 epochs earlier** (epoch ~31–33 vs. ~46–54), doubled active Pokémon-to-field matching heads, raised unconstrained first-try legality to `88.3%`, and raised peak Foul Play deterministic argmax win rate by `+0.095` (`0.4335 → 0.5285`).
2. **Foul Play opponent-difficulty subset labels:** Because real Foul Play deterministic argmax battles (`policy_id = 10`) exist for 2,092 teams while all 276,166 subset-experiment teams have aggregate Foul Play ridge predictions (`foul_play_det_ridge_team_bc_v1`, `predictor_id = 1`) and per-opponent behaviour-cloning counts (`policy_id = 8`), we model each subset-of-39 Foul Play label from the 500 Foul Play pilot teams' real `policy_id = 10` battles against the 39 training opponents (zero validation-opponent cells read):
   $$\hat{y}_{\text{FP}}(i, S) = \operatorname{clip}\!\Big(\hat{y}_{\text{FP}, i} + \frac{1}{|S|} \sum_{j \in S} \big(d_j + \beta\,(\text{wr}_{\text{BC}, i, j} - \overline{\text{wr}}_{\text{BC}, i})\big),\; 0,\; 1\Big)$$
   where $d_j \in [-0.119, +0.380]$ (`SD = 0.1014`, exact zero mean) is the Foul Play opponent difficulty offset of training opponent $j$ and $\beta = 0.04255$ is the shrunk per-cell behaviour-cloning deviation slope. On 5-fold cross-validation over the 500 pilot teams (same folds as issue #419; note that $\hat{y}_{\text{FP}, i}$ comes from the full-pilot ridge fit, so absolute root mean squared error (RMSE) levels are mildly optimistic while fold-local $d_j$ and $\beta$ are unaffected because $\hat{y}_{\text{FP}, i}$ cancels in centering), this model beats the constant all-39 prediction at every subset size (`k = 1, 5, 10, 20`). At `k = 39`, full-coverage rows match `pred_win_rate` within `5e-6` (`float16` deviation rounding; the `fp_subset_39` control reads `all_W` directly), while the 39 training meta teams missing a self-matchup differ by up to `0.01`.
3. **Cleaner subset-label spread (dominated by opponent difficulty):** Because single-battle coin-flip variance is shrunk rather than amplified, the spread of each variable-pool label around the all-39 Foul Play label drops from `0.063 → 0.0155` (`10 to 39`) and from `0.122 → 0.0306` (`1 to 39`). **Important structural property:** setting $\beta = 0$ shows that the team-independent opponent-difficulty offsets $d_j$ alone explain **97% of the subset label-shift variance** in both subset arms. Without an opponent prompt, the model therefore sees nearly team-independent per-epoch label jitter of standard deviation `0.0155` or `0.0306`.

This experiment tests whether variable meta-pool subset labels (`k` to 39) help, match, or hurt the no-prompt 84-field model under Foul Play labels and the confirmed early-phase-change recipe before carrying subsets into cross-attention opponent-prompt models (#119).

## Arms

Named following `.claude/skills/name-experiments/SKILL.md` (difference first, shared settings in the caption).

**Shared by all three arms:** 84-field absorbing mask transformer (`Net84`, `d = 256`, 6 layers, 8 heads, dropout `0.1`, per-field learned position vectors), linear masking schedule (`1 − α(t) = t`), table-free training loss (`table_loss = False`, `legality_tables = False`, `legality_copies = True`), GIDD-style cosine learning rate (`peak = 5e-4`, `1,000` warm-up steps, cosine to `5e-5`), AdamW (`wd = 0.01`, `betas = (0.9, 0.98)`, batch `256`, grad clip `1.0`, fixed `0.999` exponential moving average, bfloat16 autocast), zero extra uniform label noise (`label_noise = 0.0`), ask dropout `0.15`, training seed `0`, cap `80` epochs, patience `3` (`early_stopping_threshold = 0.0`), every epoch saved, per-epoch 64-team unconstrained legality and all 8 `rule_shares` logged to JSON and Weights & Biases. Trained on `results/lossdata84_foul_play_subset.npz` (`264,623` training rows, `5,386` validation rows; validation rows always carry the exact all-39 Foul Play ridge label).

| Reader name | Code ID | Checkpoint | Subset rule | SD around all-39 label |
| --- | --- | --- | --- | ---: |
| **All 39 opponents per label** (control) | `fp_subset_39` | `stat84_fp_subset_39_linear_lr5e4_min5e5_no_table_loss_es3_cap80` | Fixed all-39 Foul Play ridge label every epoch (`label_noise = 0.0`) | `0.0000` |
| **10 to 39 opponents per label** | `fp_subset_10_39` | `stat84_fp_subset_10_39_linear_lr5e4_min5e5_no_table_loss_es3_cap80` | Fresh random subset each epoch, size uniform in `[10, 39]` (`seed = 6500 + epoch`) | `0.0155` |
| **1 to 39 opponents per label** | `fp_subset_1_39` | `stat84_fp_subset_1_39_linear_lr5e4_min5e5_no_table_loss_es3_cap80` | Fresh random subset each epoch, size uniform in `[1, 39]` (`seed = 6500 + epoch`) | `0.0306` |

## Contract

| Row | Value |
| --- | --- |
| Claim | Under the Foul Play deterministic argmax scorer against the 39 training opponents (`docs/opponent-split.json`), training the no-prompt 84-field table-free model on opponent-difficulty Foul Play subset labels (`10 to 39` or `1 to 39` opponents per epoch) either improves or maintains Foul Play calibration and peak win rate relative to the fixed all-39 control without delaying the slot-binding phase transition or hurting held-out nats / unconstrained legality. **Decisive harm** if a subset arm raises support-range Foul Play ask-versus-got MSE (`2/24–14/24`) by `≥ 0.001` or drops peak-ask Foul Play win rate by `≥ 0.015` (95% bootstrap confidence interval clear of zero) or delays the phase-change midpoint by `> 3` epochs. **Decisive win** if a subset arm lowers support-range MSE by `≥ 0.0005` or improves peak win rate / diversity at equal win rate while keeping held-out nats and legality within noise of the control. **Scope:** Foul Play deterministic argmax win rate against the 39 training opponents (primary) and 10 validation opponents (secondary), plus held-out nats, unconstrained legality, and per-epoch rule-breaking curves. |
| Fields | All 84 fields generated; none copied. For Foul Play battle evaluation, sampling uses species-first decoding in 84 passes, guidance `2.0`, temperature `1.0`, legal Pokémon construction filter on, and Stat Alignment repair (`foul_play_ridge_eval.py` protocol). Per-epoch and `nats_check` unconstrained legality probes draw with tables off and no repair. |
| Vocabulary | Regulation M-B vocabulary from `team84.regulation_vocab` (`F1_final_medium_noheldout_regmb_v3`), identical to all 84-field runs. |
| Training teams | `results/lossdata84_foul_play_subset.npz` (`sha256: 1dc2a78b8028e2d63c30b533a7bf72adf1ef7e4e9b2e604ce2c842d22f0a913d`), built by `code/src/lossdata84_foul_play_subset.py` from `lossdata65.npz` (`276,166` rows). Drops `5,672` rows within 1 species swap of a validation opponent, `8` `test_500` rows, `558` wrong-Mega-Stone rows (`Tables.rejects`), `0` ranks 51–100 rows, leaving `270,009` rows (`264,623` train / `5,386` val). All `4,281` overlapping validation rows of `lossdata84_shuffled_only.npz` are pinned to `all_val = True`, giving **`0` overlap with `nats_check.py`'s 1,024 held-out teams**. |
| Scorer | Primary battles: **Foul Play deterministic argmax** (`rust_foulplay_det`, 30,000 iterations, 1 sample, slots shuffled), 1 battle against each of the 49 distinct top-50 meta teams (pre-registered as a private SQLite database; see Deviations for use of the shared SQLite cache), split into the **39 training opponents** (primary) and **10 validation opponents** (secondary). Asks: `2/24, 4/24, 6/24, 8/24, 10/24, 12/24, 14/24, 16/24` × 3 seeds (`1, 2, 3`) × 32 Showdown-legal non-held-out teams (`768` teams and `37,632` battles per arm; `112,896` battles total). |
| Secondary evaluations | (1) Exact held-out nats check (`nats_check.py`, 1,024 shared held-out teams, `0` leakage, tables on & off, 16-order gap, 256-team unconstrained first-try legality); (2) Per-epoch training/validation loss, phase-change midpoint epoch (halfway down steepest 10-epoch validation-loss drop), and unconstrained 64-team rule-breaking curves (`rule_shares`). |
| Compute & cost | Estimated before launch: ~55–65 min/arm (~`$0.80–$1.20/arm`, ~`$2.40–$3.60` total on Modal L4/A10G). Actual: `~110` min/arm on Modal L4 (`$6.55` total free credit used, `$0.00` billed). Laptop evaluations: ~22 min `nats_check` + sampling; ~2.5 h Foul Play deterministic argmax head-to-head (`112,896` battles on 8–10 workers). |

## Probes (preflight before Modal launch)

| Probe | Result | Pass |
| --- | --- | --- |
| 5-fold cross-validation of subset labeler (500 pilot teams) | Beats constant all-39 at every `k < 39`: `k=1` `0.3038` vs `0.3211` (`−0.0173`), `k=5` `0.1439` vs `0.1502` (`−0.0063`), `k=10` `0.1086` vs `0.1118` (`−0.0033`), `k=20` `0.0840` vs `0.0853` (`−0.0013`); full-coverage `k=39` matches `all_W` within `5e-6` (`float16` rounding). Fold betas `0.0398–0.0456`, full fit `β = 0.04255`, `opp_diff ∈ [−0.1190, +0.3800]` (`SD = 0.1014`, mean `0.0`). | yes |
| Hygiene & separation | `0` wrong-Mega-Stone rows (`Tables.rejects`), `0` ranks 51–100 rows, `0` `test_500` rows, `0` rows within 1 species swap of validation opponents, `0 / 1,024` `nats_check` held-out teams in training (even ignoring slot and move order). | yes |
| Unit tests & lint | `test_foul_play_subset_labels.py` (7/7), `test_train84_modal.py` (12/12), `test_train84_tables.py` (27/27), and `ruff==0.17.2 check` all passed. | yes |
| Modal 1-epoch CUDA smoke (`fp_subset_1_39 --smoke`) | Passed on Modal NVIDIA L4 (`ap-x8bMBLiDHLna3WtNlUtt2p`, `0.4` min): `0 of 270,009` wrong-stone rows, `0` dropped by tables, `labels_each_epoch` redrawn, `64`-team unconstrained legality + all 8 `rule_shares` logged to JSON and W&B, volume committed. | yes |

## Predictions written before training

1. **Early phase transition holds across all three arms:** All three arms will hit the slot-binding phase transition around epochs **28–34** (close to the 214,055-row ridge-predicted Foul Play baseline `foul_play_ridge_214k_gidd_lr_no_table_loss`'s epoch `31.6–33.0`, and well ahead of the 214,055-row behaviour-cloning table-free baseline `shuffled_linear_filtered_gidd_lr_no_table_loss`'s epoch `46–47`). `10 to 39 opponents per label` (`SD = 0.0155`) will match the control's transition timing within `±2` epochs; `1 to 39 opponents per label` (`SD = 0.0306`) may shift later by `0–3` epochs if higher label variance modestly slows early conditioning alignment.
2. **Calibration and peak Foul Play win rate:** Unlike the original 2026-11-07 behaviour-cloning subset run (where `10 to 39` and `1 to 39` added `0.063` and `0.122` noise and degraded calibration), `10 to 39 opponents per label` (`SD = 0.0155`, near the `±1/48` `0.012` noise band) will match or slightly beat the zero-noise `All 39 opponents per label` control on support-range Foul Play MSE (`2/24–14/24`, ~`0.0010–0.0016`) and peak win rate (~`0.51–0.53`), while preserving or modestly widening high-ask distinct line-ups. `1 to 39 opponents per label` (`SD = 0.0306`) will remain well calibrated with a small attenuation (`~0.005–0.015`) at peak ask `16/24` due to high-label regression toward the mean.
3. **Held-out likelihood & unconstrained legality:** All three arms on `264,623` training rows will land between the 214,055-row ridge-predicted Foul Play baseline (`97.64 / 98.61` nats, `88.3%` legal) and the 449,831-row full-corpus ridge-predicted Foul Play model (`94.75 / 95.59` nats, `86.7%` legal) — around **`96.5–97.5` tables-on / `97.5–98.5` tables-off nats** and **`84–90%` unconstrained first-try legality**, with `All 39` and `10 to 39` nearly tied.

## Commands

```bash
PY=/tmp/vgc-pilot/.venv/bin/python
$PY code/src/lossdata84_foul_play_subset.py
$PY code/scripts/test_foul_play_subset_labels.py
modal run code/scripts/train84_modal.py::main --arm fp_subset_1_39 --smoke
modal run --detach code/scripts/train84_modal.py::main --arm fp_subset_39
modal run --detach code/scripts/train84_modal.py::main --arm fp_subset_10_39
modal run --detach code/scripts/train84_modal.py::main --arm fp_subset_1_39
$PY code/src/foul_play_subset_eval.py nats
$PY code/src/foul_play_subset_eval.py sample
$PY code/src/foul_play_subset_eval.py battle --workers 10
$PY code/src/foul_play_subset_eval.py report
```

## Deviations

1. **Epoch-61 Modal resume (with averaged-weight reset):** A local session restart at 20:05 CST interrupted the initial foreground Modal clients cleanly right after epoch 61 on all three arms (every epoch checkpoint `ep01`–`ep61` and full 61-epoch curve history were preserved on Modal volume `vgc-train84`). All three arms were resumed identically from `ep61.pt` through epoch 80 (`--resume-epoch 61`, 200-step AdamW moment re-warmup, exact 80-epoch cosine LR schedule preserved) with `modal run --detach`. Because `ep61.pt` stores the exponential moving average (EMA) weights, resuming replaced raw weights with the epoch-61 averaged weights and reset AdamW moments and random streams; all three phase changes occurred well before epoch 61 (`ep 27.6–33.4`), and validation-loss curves were smooth across epoch 61. Actual wall-clock training time was `~110` minutes per arm (vs. the pre-launch `55–65` min estimate); total Modal credit used across all three 80-epoch runs was `$6.55` (`$0.00` billed).
2. **Shared SQLite battle cache instead of a private DB:** Full head-to-head Foul Play battles ran in the shared database `~/vgc-data/matchup_regmb.sqlite` (`policy_id = 10`, matching `foul_play_ridge_eval.py`) rather than a dedicated private SQLite file (used only for `--smoke`). Every evaluated team has exact 1-battle coverage against all 49 distinct top-50 meta teams (`policy_id = 10`, slots shuffled), so no opponent was over- or under-weighted.

## Results (2026-12-04)

### Verdict & scope caveats (exploratory, one training seed per arm)

- **Label-jitter confound (critical for interpreting this run):** Because the team-independent opponent-difficulty offsets $d_j$ explain **97% of the subset label-shift variance** (`beta = 0.04255` contributes only 3%) and the `All 39 opponents per label` control used `label_noise = 0.0` (no noise-matched control arm), this no-prompt run **cannot separate variable-meta-pool conditioning from general per-epoch label jitter** (`SD = 0.0155` or `0.0306`). Every effect below should be read as the effect of opponent-difficulty-scaled label jitter until tested against a noise-matched control or inside a cross-attention opponent-prompt model (#119).
- **`10 to 39 opponents per label` (`fp_subset_10_39`):** No measured Foul Play win-rate difference relative to the `All 39 opponents per label` control (`peak −0.0104`, team 95% CI `[−0.0323, +0.0123]`, line-up-clustered 95% CI `[−0.0587, +0.0307]`; note the interval still allows the pre-registered `−0.015` harm bar, and the share of high-ask teams `≥ 0.50` fell `8.7` percentage points). It reached the phase change `3.8` epochs earlier (`ep 29.58` vs. `ep 33.35`), lowered held-out nats (`96.34 / 97.30` vs. `96.66 / 97.68`), and preserved more distinct six-species line-ups **only at `14/24` and `16/24`** (`22` vs. `13` at `14/24`; `20` vs. `6` at `16/24`). Note that `16/24` (`0.667`) lies **outside** the corpus label range (max `0.616`), and only `19` of `264,623` training teams reach `14/24` (`0.583`); inside the core label range (`10/24` and `12/24`), the control was as varied or more varied (`74 / 50` vs. `63 / 45` line-ups).
- **`1 to 39 opponents per label` (`fp_subset_1_39`):** Reached the earliest phase change (`ep 27.59`, `−5.8` epochs), lowest final validation loss (`1.16274`), lowest held-out nats (`96.02 / 96.96`), highest 256-team unconstrained legality (`85.5%`), and highest `14/24–16/24` line-up count (`44 / 52`), while scoring slightly worse than the control on last-10-epoch illegal share (`22.2%` vs. `21.2%`), repeated items, unlearnable moves, repeated species, and 16-order gap (`+2.95 / +2.77` vs. `+2.93 / +2.75`). On Foul Play deterministic argmax win rate against the 39 training opponents, it stays tied on `2/24–12/24` (`12/24`: `0.4899` vs. `0.4893`), but **drops sharply at `16/24`** (`0.4706` vs. `0.5262`, appearing in all 3 sampling seeds): the pre-registered `−0.015` harm bar **trips under team-level resampling** (`peak −0.0254 [−0.0489, −0.0016]`; `12–16/24 −0.0268 [−0.0417, −0.0123]`), but **does not trip under line-up-clustered resampling** (`peak [−0.0954, +0.0139]`, `12–16/24 [−0.0771, +0.0312]`, reflecting that 76/96 and 82/96 of the control's teams at `14/24` and `16/24` share a single line-up).

### 1. Training dynamics, early phase change, held-out nats, and unconstrained rule-breaking log

All three arms ran 80 epochs (`264,623` training / `5,386` validation rows, `~110` min/arm total on Modal L4, `0` wrong-stone rejections, `0 / 1,024` `nats_check` held-out leakage, `copied_share = 0.0%` at every epoch). Per-epoch unconstrained rule-breaking (`64` teams at ask `0.531`, guidance `2.0`, tables off) is archived in each run's JSON, W&B offline log, and `artifacts/foul-play-subset-size-labels/01_training_and_phase_change.html`.

| Reader name (Code ID) | Phase midpoint | First `illegal < 95%` | Best `val_loss` (ep 80) | Held-out nats (on / off) | `16`-order gap (on / off) | First-try legal (`256` teams) | Last-10 illegal % (`ep 71–80`) | Last-10 Stat Points over 66 | Last-10 move can't learn | Last-10 item > 1 | Last-10 species > 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 39 opponents per label** (`fp_subset_39`, control) | `ep 33.35` | `ep 34` | `1.17214` | `96.66 / 97.68` | `+2.93 / +2.75` | `82.8%` | **`21.2%`** | `19.1%` | **`1.6%`** | `2.0%` | **`0.0%`** |
| **10 to 39 opponents per label** (`fp_subset_10_39`) | **`ep 29.58`** (`−3.8`) | **`ep 31`** | `1.16741` | `96.34 / 97.30` | **`+2.90 / +2.73`** | `83.2%` | `22.2%` | `15.8%` | `4.1%` | **`1.7%`** | `2.8%` |
| **1 to 39 opponents per label** (`fp_subset_1_39`) | **`ep 27.59`** (`−5.8`) | **`ep 28`** | **`1.16274`** | **`96.02 / 96.96`** | `+2.95 / +2.77` | **`85.5%`** | `22.2%` | **`13.1%`** | `3.3%` | `3.3%` | `1.1%` |

*(Last-10 mean `ability the species can't have` ≤ `0.2%`, `other item the species can't hold` `0.0%`, and `wrong Mega Stone` `0.6–1.6%` across all three arms.)*

### 2. Primary comparison: Foul Play deterministic argmax head-to-head (`39` training opponents)

`768` Showdown-legal non-held-out teams per arm (`8 asks × 3 seeds × 32 teams`), `37,632` Foul Play deterministic argmax battles per arm (`112,896` total, `policy_id = 10`, shared SQLite cache), 10,000-resample bootstrap 95% CIs reported under **both** team-level resampling and line-up-clustered resampling (resampling whole 6-species line-up clusters, because the control concentrates 76/96 and 82/96 teams on a single line-up at `14/24` and `16/24`). Note on `2–14/24` ("support range"): the maximum training label in the corpus is `0.616`, and only `19` of `264,623` training rows reach `14/24` (`0.583`), so `14/24` sits at the extreme upper edge of training support and `16/24` (`0.667`) sits outside it.

| Metric (`39` training opponents) | All 39 opponents (control) | 10 to 39 opponents | 1 to 39 opponents | `10 to 39 − All 39` [95% CI] | `1 to 39 − All 39` [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Peak-ask Foul Play win rate (team CI)** | **0.5286** (`14/24`) | 0.5182 (`16/24`) | 0.5032 (`14/24`) | −0.0104 [−0.0323, +0.0123] | **−0.0254** [−0.0489, −0.0016] |
| **Peak-ask diff (line-up-clustered CI)** | — | — | — | −0.0104 [−0.0587, +0.0307] | −0.0254 [−0.0954, +0.0139] |
| **High-ask band `12–16/24` (team CI)** | **0.5147** | 0.5072 | 0.4879 | −0.0075 [−0.0217, +0.0069] | **−0.0268** [−0.0417, −0.0123] |
| **High-ask band diff (line-up-clustered CI)** | — | — | — | −0.0075 [−0.0511, +0.0458] | −0.0268 [−0.0771, +0.0312] |
| **Share of high-ask teams ≥ 0.50** | **61.1%** | 52.4% | 49.0% | −8.7 pp | −12.1 pp |
| **Pooled win rate (all 8 asks)** | **0.3615** | 0.3571 | 0.3513 | −0.0044 [−0.0227, +0.0139] | −0.0102 [−0.0278, +0.0078] |
| **Ask-vs-got MSE (`2–14/24`, upper edge at `14/24`)** | **0.00089** | 0.00114 | 0.00144 | +0.00026 [−0.00042, +0.00094] | +0.00055 [−0.00020, +0.00131] |
| **Ask-vs-got MSE (`2–16/24`, all 8)** | **0.00324** | 0.00376 | 0.00606 | +0.00052 | +0.00282 |
| Calibration slope / Pearson *r* | 0.788 / **0.970** | **0.797** / 0.961 | 0.723 / 0.936 | +0.009 / −0.009 | −0.065 / −0.034 |
| Distinct line-ups at `10/24` / `12/24` (inside core) | **74 / 50** | 63 / 45 | 64 / 50 | −11 / −5 | −10 / 0 |
| Distinct line-ups at `14/24` / `16/24` (edge / outside) | 13 / 6 | **22 / 20** | **44 / 52** | **+9 / +14** | **+31 / +46** |
| Effective species at `14/24` / `16/24` | 6.7 / 6.4 | 7.3 / 7.1 | **9.7 / 10.5** | +0.6 / +0.7 | +3.0 / +4.1 |
| Novel line-up share (vs. own 265k table) | **36.1%** | 34.9% | 35.7% | −1.2 pp | −0.4 pp |

**Per-ask Foul Play win rate (`39` training opponents; `96` teams per ask):**

| Ask | Target | All 39 (control) | 10 to 39 | 1 to 39 | Distinct line-ups (of 96: `39` / `10–39` / `1–39`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `2/24` | `0.083` | `0.0783` | `0.0630` | `0.0716` | `96 / 96 / 96` |
| `4/24` | `0.167` | `0.1859` | `0.1816` | `0.1870` | `96 / 96 / 96` |
| `6/24` | `0.250` | `0.2893` | `0.2727` | `0.2797` | `95 / 96 / 95` |
| `8/24` | `0.333` | `0.3646` | `0.3723` | `0.3769` | `82 / 82 / 82` |
| `10/24` | `0.417` | `0.4300` | `0.4458` | `0.4316` | `74 / 63 / 64` |
| `12/24` | `0.500` | `0.4893` | `0.4856` | `0.4899` | `50 / 45 / 50` |
| `14/24` | `0.583` | **`0.5286`** | `0.5179` | `0.5032` | **`13 / 22 / 44`** |
| `16/24` | `0.667` | **`0.5262`** | `0.5182` | `0.4706` | **`6 / 20 / 52`** |

### 3. Secondary comparison: `10` unseen held-out validation opponents

| Metric (`10` validation opponents) | All 39 (control) | 10 to 39 | 1 to 39 | `10 to 39 − All 39` [team / cluster 95% CI] | `1 to 39 − All 39` [team / cluster 95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Peak-ask Foul Play win rate** | `0.5333` (`14/24`) | **`0.5448`** (`14/24`) | `0.5240` (`12/24`) | `+0.0115` (`[−0.0354, +0.0573]` / `[−0.1099, +0.0372]`) | `−0.0094` (`[−0.0542, +0.0354]` / `[−0.1069, +0.0192]`) |
| **High-ask band (`12–16/24`)** | `0.5288` (`67.7% ≥ 0.50`) | **`0.5326`** (**`72.2% ≥ 0.50`**) | `0.5128` (`67.7% ≥ 0.50`) | `+0.0038` (`[−0.0229, +0.0295]` / `[−0.0497, +0.0274]`) | `−0.0160` (`[−0.0424, +0.0101]` / `[−0.0826, +0.0106]`) |
| **Support-range MSE (`2–14/24`)** | `0.00352` | **`0.00345`** | `0.00390` | `−0.00007 [−0.00217, +0.00199]` | `+0.00037 [−0.00180, +0.00257]` |

### 4. Verdict on pre-registered predictions

- **Prediction 1 (Early phase transition holds):** **Partly wrong.** All three arms did transition early (epochs `27.6–33.4`), well ahead of the 214,055-row behaviour-cloning table-free baseline (`ep 46–47`). However, the directional prediction missed: we predicted `10 to 39` within `±2` epochs of the control and `1 to 39` `0–3` epochs *later*, whereas the observed midpoints moved monotonically *earlier* (`ep 33.35 → 29.58 → 27.59`, `−3.8` and `−5.8` epochs; exploratory 1-seed finding). One untested hypothesis is that per-epoch label jitter prevents early fixed-label memorization shortcuts on the plateau, though this requires a noise-matched control and multi-seed replication to confirm.
- **Prediction 2 (Calibration and peak Foul Play win rate):** **Partly wrong.** `10 to 39` matched the control within noise on support MSE (`0.00114` vs. `0.00089`) and peak win rate (`0.5182` vs. `0.5286` training; `0.5448` vs. `0.5333` validation) and stayed well calibrated on `2–12/24`, as predicted. However, `1 to 39`'s drop at `16/24` was **`−0.0556`** (`0.4706` vs. `0.5262`), nearly four times larger than the predicted `0.005–0.015` attenuation.
- **Prediction 3 (Held-out likelihood & unconstrained legality):** **Partly met.** Only the control's held-out nats (`96.66 / 97.68`) and `1 to 39`'s 256-team unconstrained legality (`85.5%`) fell inside the pre-registered bands (`96.5–97.5` / `97.5–98.5` nats and `84–90%` legality). Both subset arms beat (fell below) the predicted nats band (`96.34 / 97.30` and `96.02 / 96.96`), while `All 39` (`82.8%`) and `10 to 39` (`83.2%`) landed slightly below the `84–90%` legality band.

### 5. Provenance

- Training table: `results/lossdata84_foul_play_subset.npz` (`sha256: 1dc2a78b8028e2d63c30b533a7bf72adf1ef7e4e9b2e604ce2c842d22f0a913d`), built by `code/src/lossdata84_foul_play_subset.py`.
- Checkpoints (`~/.local/share/vgc-pilot-runtime/lossdown/`): `stat84_fp_subset_{39,10_39,1_39}_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt` (all ep 80).
- Authoritative evaluation summary & battle cache: `~/vgc-data/foul_play_subset_eval/summary.json`, `~/vgc-data/foul_play_subset_eval/fp_subset_h2h.json`, `~/vgc-data/foul_play_subset_eval/nats_summary.json`, shared DB `~/vgc-data/matchup_regmb.sqlite` (`policy_id = 10`).
- Interactive ECharts figures: `artifacts/foul-play-subset-size-labels/01_training_and_phase_change.html`, `02_foul_play_got_vs_ask.html`, `03_diversity_across_asks.html`.
