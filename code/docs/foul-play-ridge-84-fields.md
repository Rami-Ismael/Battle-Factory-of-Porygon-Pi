# Absorbing mask diffusion on ridge-predicted Foul Play labels: does it outperform behaviour-cloning labels?

Pre-registered 2026-11-28, before full training starts. Run type: **exploratory-to-confirmatory comparison** comparing an 84-field absorbing mask diffusion model trained on the full scored corpus with **ridge-predicted Foul Play deterministic argmax labels** (`predictor_id = 1`, `foul_play_det_ridge_team_bc_v1` from PR #471 / issue #419) against the existing **behaviour-cloning-labelled** table-free 5e-4 model (`shuffled_linear_filtered_gidd_lr_no_table_loss` from issue #451).

## Arms

Named following `.claude/skills/name-experiments/SKILL.md` (difference first, shared settings in the caption).

**Shared by both primary models:** 84-field absorbing mask transformer (`Net84`, `d = 256`, 6 layers, 8 heads, dropout `0.1`, per-field learned position vectors), linear masking schedule (`1 − α(t) = t` across all 84 fields), table-free training loss (`table_loss = False`, `legality_tables = False`, `legality_copies = True`), GIDD-style cosine learning rate (`peak = 5e-4`, `1,000` warm-up steps, cosine to `5e-5`), AdamW (`wd = 0.01`, `betas = (0.9, 0.98)`, batch `256`, grad clip `1.0`, EMA `0.999`, bfloat16 autocast), matched uniform label noise `±1/48` (validation exact), ask dropout `0.15`, seed `0`, early stopping on validation loss (`patience = 3`, `threshold = 0`, `cap = 80`), every epoch saved, per-epoch unconstrained rule-breaking check (64 teams at `ask = 0.531`, guidance `2`). Sampling uses species-first decoding in 84 passes with the legal Pokémon construction filter on, temperature `1.0`, guidance `2.0`, and Stat Alignment repair.

| Reader name | Code ID | Checkpoint | Training rows / val rows | Labels |
| --- | --- | --- | ---: | --- |
| Ridge-predicted Foul Play labels, table-free 5e-4 recipe | `foul_play_ridge_gidd_lr_no_table_loss` | `stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80` | `449,831` / `9,180` | `foul_play_det_ridge_team_bc_v1` (`pred_win_rate`, mean `0.2667`, SD `0.1298`, max `0.6333`) |
| Behaviour-cloning labels, table-free 5e-4 recipe (control) | `shuffled_linear_filtered_gidd_lr_no_table_loss` | `stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80` | `214,055` / `4,368` | Shuffled-slot behaviour cloning (`policy_id = 8`, mean `0.2844`, SD `0.1785`, max `0.8400`) |
| Behaviour-cloning labels, table-masked 5e-4 recipe (stored BC grid reference) | `shuffled_linear_filtered_gidd_lr` | `stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80` | `214,055` / `4,368` | Shuffled-slot behaviour cloning (`policy_id = 8`); already has full 23-ask BC battle grid |

> **Important scope note:** By owner choice (2026-11-28), the new model trains on the full newly scored corpus (`449,831` training rows, ~2.1× the `214,055` rows of `lossdata84_shuffled_only.npz`). Therefore any gain over the existing behaviour-cloning controls reflects the **combined effect** of switching to ridge-predicted Foul Play labels and doubling the training corpus, which we report explicitly alongside every comparison.

## Contract

| Row | Value |
| --- | --- |
| Training table | `results/lossdata84_foul_play_ridge.npz` (`sha256: 65cafcbae2ea5189c5b630e9d17308f31bf0dca63d84e95713862f35214808c1`), built by `code/src/lossdata84_foul_play_ridge.py` from `~/vgc-data/matchup_regmb.sqlite` (`predictor_id = 1`, `foul_play_det_ridge_team_bc_v1`). `459,681` scored DB rows → dropped `8` test-500 rows and `662` wrong-Mega-Stone rows (`Tables.rejects`, every field visible) → `459,011` clean unique rows (`449,831` train / `9,180` val). All `214,055` train and `4,368` val rows of `lossdata84_shuffled_only.npz` keep their exact side (`0` overlap between `nats_check.py`'s 1,024 held-out teams and training; `0` held-out ranks 51–100). |
| Primary comparison (Foul Play head-to-head) | `code/src/foul_play_ridge_eval.py`: 8 asks (`2/24, 4/24, 6/24, 8/24, 10/24, 12/24, 14/24, 16/24`) × 3 seeds (`1, 2, 3`) × 32 Showdown-legal non-held-out teams (`768` teams per model), battled in a dedicated private SQLite DB with **Foul Play deterministic argmax** (`rust_foulplay_det`, 30,000 iterations, 1 sample, 1 battle per 49 distinct top-50 meta teams, slots shuffled = `37,632` battles per model). Compares: (a) ask-vs-got MSE on `2/24–14/24` (inside ridge support), (b) pooled Foul Play win rate, (c) high-ask (`12/24–16/24`) and peak-ask Foul Play win rate (controlling for label scale shift), and (d) diversity, novelty, and Stat Points spent. |
| Secondary evaluations | (1) Full behaviour-cloning 23-ask grid (`ask_grid84.py`, guidance 2, `4,416` teams, `216,384` BC battles) on the new model vs stored `shuffled_linear_filtered_gidd_lr`; (2) Exact held-out nats check (`nats_check.py`) on the shared 1,024 held-out teams (tables on & off, 16-order gap, 256-team unconstrained first-try legality); (3) Per-epoch validation loss and rule-breaking curves (`rule_shares`) across 80 epochs. |
| Compute & cost | Modal L4/A10G (`code/scripts/train84_modal.py`), ~2.3 h for 80 epochs on `449,831` rows (~`$1.85–$2.60`). Laptop evaluations: ~8 min nats check, ~50 min BC 23-ask grid, ~3.2 h Foul Play head-to-head (`75,264` battles total across both models). |

## Predictions written before training

1. **Calibration under Foul Play:** Because the behaviour-cloning-trained model was conditioned on labels averaging `+0.047` higher with wider spread (SD `0.179` vs `0.130`), its got-vs-ask curve under Foul Play will sit below the diagonal (`got < ask`) at high asks (`10/24–16/24`), whereas the ridge-Foul-Play-trained model will cut Foul Play ask-vs-got MSE on `2/24–14/24`.
2. **Peak Foul Play strength:** At each model's peak ask, the ridge-Foul-Play-trained model will match or beat the behaviour-cloning-trained model on Foul Play win rate, because ridge weights explicitly upweight features Foul Play rewards (such as full Stat Point investment and Foul Play-favoured Mega Stones/moves) and the model sees ~2.1× more training teams.
3. **Held-out nats & unconstrained legality:** With ~2.1× training teams and 2.1× optimizer steps across 80 epochs under the table-free 5e-4 recipe, the new model will lower held-out nats (tables on and off) below `99.27 / 100.62` and improve unconstrained first-try legality above `68.8%` while driving per-epoch rule-breaking shares down earlier in training.
4. **Behaviour-cloning 23-ask grid:** Under the old behaviour-cloning battle judge, the ridge-Foul-Play model's got-vs-ask curve will sit *above* the diagonal at mid-asks (since a team predicted to win `0.45` under Foul Play typically wins `~0.55+` under behaviour cloning), increasing BC ask-vs-got MSE even if team quality is high.

## Deviations from pre-registration

1. **Training stopped at epoch 42 instead of epoch 80 (Modal free-credit cap):** The full Modal A10 run (`ap-tYRhMgB5ftvYsRWzwPGERx`) ran cleanly for 74.2 min (`42` epochs, `73,836` optimizer steps = **1.10×** the `66,960` steps of the 80-epoch 214k behaviour-cloning control) before Modal reached its monthly free credit cap (`$30.91` metered, `-$29.14` credits, `$0.00` billed) and stopped the job. Every epoch checkpoint (`ep01`–`ep42`), the best checkpoint (`best_epoch = 42`, `val_loss = 1.2155`), and the full 42-epoch log were recovered from Modal volume `vgc-train84`, and the authoritative run JSON was reconstructed at `results/stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.json`. Validation loss was still falling steeply at epoch 42 (`-0.0042` from epoch 41 to 42), so all results below are a **lower bound** on what an 80-epoch run would reach.
2. **Added matched behaviour-cloning 23-ask grid for the table-free control:** In addition to comparing against the stored table-masked BC reference (`shuffled_linear_filtered_gidd_lr`), we also ran the full 23-ask BC battle grid (`4,416` teams, `216,384` battles) on the matched table-free BC control (`shuffled_linear_filtered_gidd_lr_no_table_loss`) so every secondary metric has a direct table-free control.

## Results (2026-11-28)

### 1. Primary comparison: Foul Play deterministic argmax head-to-head

`768` Showdown-legal non-held-out teams per model (`8 asks × 3 seeds × 32 teams`), `37,632` Foul Play deterministic argmax battles per model (`75,264` battles total) against the 49 distinct top-50 meta teams in `~/vgc-data/foul_play_ridge_eval/fp_head_to_head.sqlite`. Bootstrap 95% intervals use 10,000 resamples across teams.

| Metric (Foul Play deterministic argmax) | Ridge-predicted Foul Play labels, table-free 5e-4 (ep 42, 450k) | Behaviour-cloning labels, table-free 5e-4 (ep 80, 214k) | Difference [95% CI] |
| --- | ---: | ---: | ---: |
| **Peak-ask Foul Play win rate** | **0.5223** [0.5046, 0.5396] (at `16/24`) | 0.4335 [0.4135, 0.4540] (at `12/24`) | **+0.0888** [+0.0619, +0.1148] |
| **High-ask band (`12/24–16/24`, 288 teams)** | **0.5052** [0.4957, 0.5150] | 0.4233 [0.4122, 0.4343] | **+0.0819** [+0.0673, +0.0969] |
| **Share of teams ≥ 0.50 (high asks `12–16/24`)** | **58.7%** (`65.6%` at `16/24`) | 22.2% (`15.6%` at `16/24`) | **+36.5 pp** (**4.2×** at `16/24`) |
| **Pooled Foul Play win rate (all 8 asks)** | **0.3570** [0.3446, 0.3692] | 0.3356 [0.3246, 0.3462] | **+0.0214** [+0.0053, +0.0377] |
| **Ask-vs-got MSE (`2/24–14/24`, inside support)** | **0.0012** [0.0009, 0.0018] | 0.0055 [0.0045, 0.0068] | **−0.0043** [−0.0056, −0.0032] (**4.6× lower**) |
| **Ask-vs-got MSE (all 8 asks `2/24–16/24`)** | **0.0037** [0.0030, 0.0045] | 0.0126 [0.0113, 0.0142] | **−0.0089** (**3.4× lower**) |
| Calibration slope / Pearson *r* (`2/24–14/24`) | **0.771** / **0.969** | 0.539 / 0.874 | +0.232 / +0.095 |
| Showdown-legal rate | 100.0% | 100.0% | 0.0 pp |
| Overall effective species / distinct line-ups (of 768) | 14.51 / 439 | 14.94 / 494 | −0.44 / −55 |
| High-ask (`16/24`) effective species / distinct line-ups (of 96) | 7.88 / 29 | 11.55 / 84 | −3.67 / −55 |
| Novel team share (vs shared 214k table) | 36.3% (`34.0%` vs own 450k) | 39.6% | −3.3 pp |

**Per-ask Foul Play win rate (96 teams, 4,704 battles per model per ask):**

| Ask | Target | Ridge Foul Play (450k, ep 42) | Behaviour-cloning (214k, ep 80) | Gap (Ridge FP − BC) [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| `2/24` | 0.083 | 0.0744 [0.0627, 0.0867] | 0.0894 [0.0744, 0.1046] | −0.0150 [−0.0346, +0.0044] |
| `4/24` | 0.167 | 0.1948 [0.1769, 0.2129] | 0.2138 [0.1940, 0.2342] | −0.0190 [−0.0465, +0.0081] |
| `6/24` | 0.250 | 0.2794 [0.2600, 0.2998] | 0.3031 [0.2838, 0.3219] | −0.0237 [−0.0506, +0.0040] |
| `8/24` | 0.333 | 0.3565 [0.3373, 0.3752] | 0.3752 [0.3525, 0.3981] | −0.0187 [−0.0485, +0.0104] |
| `10/24` | 0.417 | 0.4352 [0.4169, 0.4542] | 0.4333 [0.4135, 0.4531] | +0.0019 [−0.0256, +0.0288] |
| `12/24` | 0.500 | **0.4852** [0.4683, 0.5023] | 0.4335 [0.4135, 0.4540] | **+0.0517** [+0.0252, +0.0779] |
| `14/24` | 0.583 | **0.5081** [0.4927, 0.5238] | 0.4185 [0.3971, 0.4390] | **+0.0896** [+0.0642, +0.1160] |
| `16/24` | 0.667 | **0.5223** [0.5046, 0.5396] | 0.4177 [0.4023, 0.4338] | **+0.1046** [+0.0808, +0.1275] |

**Where the high-ask difference happens (`12/24–16/24`, 288 teams per model):** The Ridge-predicted Foul Play model drops the slow status/RNG stall archetypes that fool behaviour cloning (`Chandelure −58.3 pp`, `Milotic −44.1 pp`, `Floette-Mega −31.9 pp`, `Leftovers −51.7 pp`, `Will-O-Wisp −83.7 pp`, `Hypnosis −55.6 pp`, `HP ≥ 28 −17.0 pp`) and pivots to fast, `Protect`-heavy hyper-offense (`Basculegion +49.3 pp`, `Floette-Eternal +44.1 pp`, `Charizard +41.3 pp`, `Whimsicott +39.9 pp`, `Kingambit +26.4 pp`, `Garchomp +25.0 pp` to `97.6%`, `Charizardite Y +41.3 pp`, `Life Orb +30.6 pp`, `Protect +63.5 pp`, `Speed ≥ 28 +13.4 pp`, high-ask mean Stat Points `64.81 → 65.38`), closely mirroring the #419 ridge residual weights.

### 2. Secondary evaluation: behaviour-cloning 23-ask grid (`4,416` teams, `216,384` BC battles per model)

| Model | Pooled BC win | Peak BC win (ask) | Top asks `15–17/24` | BC MSE (`1–17/24`) | BC MSE (`18–23/24`) | Legal | Novel share | Distinct line-ups | Eff. species | Mean SP (share = 66) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ridge-predicted Foul Play labels, table-free 5e-4 (ep 42, 450k)** | **0.4291** | 0.5574 (`19/24`) | 0.5401 | 0.0067 | 0.1091 | 100.0% | 28.6% | 1,395 | 13.15 | 63.90 (75.5%) |
| Behaviour-cloning labels, table-free 5e-4 (ep 80, 214k) | 0.4200 | **0.5811** (`18/24`) | **0.5676** | 0.0025 | **0.1026** | 100.0% | **38.3%** | 1,588 | 14.57 | **64.96** (86.2%) |
| Behaviour-cloning labels, table-masked 5e-4 (ep 80, 214k) | 0.4000 | 0.5722 (`18/24`) | 0.5649 | **0.0022** | 0.1207 | 100.0% | 20.7% | **1,625** | **15.11** | 63.62 (75.4%) |

Cross-judge transfer is strongly asymmetric in favour of Foul Play labels: training on Ridge Foul Play gains **+0.0888** at peak under Foul Play while giving up only **−0.0237** at peak under behaviour cloning (and actually beating both BC models on pooled BC win rate `0.4291` vs `0.4200`/`0.4000`, and holding `0.4958` vs `0.4647`/`0.3771` at extreme ask `23/24`). As predicted, BC MSE rises (`0.0067` vs `0.0025`) specifically because mid-ask Foul Play-calibrated teams overshoot the softer BC judge (`ask 9/24 = 0.375 → got 0.498 BC`, `ask 11/24 = 0.458 → got 0.549 BC`).

### 3. Held-out likelihood and unconstrained legality (`nats_check`, 1,024 shared held-out teams, `0` leakage)

| Model | Held-out status | Nats (tables on) | Nats (tables off) | 16-order gap (on) | First-try legal (tables off, 256 teams) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Ridge-predicted Foul Play labels, table-free 5e-4 (ep 42, 450k)** | held out | **98.36** | **99.57** | 3.25 | **72.7%** |
| Behaviour-cloning labels, table-free 5e-4 (ep 80, 214k) | held out | 99.27 | 100.62 | 3.25 | 68.8% |
| Behaviour-cloning labels, table-masked 5e-4 (ep 80, 214k) | held out | 98.51 | 162.73 | 4.91 | 0.0% |

84% of the `−0.90` nats improvement (tables on) comes from Stat Points (`31.79 → 31.02` nats), with smaller gains in items (`−0.13`) and moves (`−0.12`).

### 4. Training & unconstrained rule-breaking log over training

Per-epoch unconstrained rule-breaking log (`64` teams per epoch at `ask = 0.531`, guidance `2`, legality tables off) mirrored to run JSON `results/stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.json`:

| Checkpoint milestone | Step | Val loss | Illegal % | Stat Points > 66 | Move can't learn | Same move twice | Item > 1 | Species > 1 | Wrong Mega Stone | Ability can't have |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge FP ep 1 | 1.8k | 2.2551 | 100.0% | 100.0% | 100.0% | 54.7% | 31.2% | 34.4% | 93.8% | 100.0% |
| Ridge FP ep 25 (pre-transition) | 44.0k | 1.8983 | 100.0% | 100.0% | 100.0% | 78.1% | 1.6% | 4.7% | 95.3% | 100.0% |
| Ridge FP ep 29 (transition) | 51.0k | 1.3677 | 85.9% | 54.7% | 57.8% | 6.2% | 7.8% | 3.1% | 23.4% | 17.2% |
| Ridge FP ep 35 | 61.5k | 1.2552 | 50.0% | 39.1% | 4.7% | 7.8% | 6.2% | 1.6% | 1.6% | 1.6% |
| **Ridge FP ep 42 (final)** | **73.8k** | **1.2155** | **25.0%** | **10.9%** | **6.2%** | **6.2%** | **4.7%** | **0.0%** | **1.6%** | **1.6%** |
| BC control ep 47 (transition) | 39.3k | 1.4598 | 92.2% | 73.4% | 56.2% | 14.1% | 3.1% | 4.7% | 15.6% | 9.4% |
| BC control ep 80 (final) | 67.0k | 1.2159 | 25.0% | 17.2% | 3.1% | 0.0% | 3.1% | 3.1% | 0.0% | 0.0% |

Both models experience the same sharp slot-binding phase transition (epoch 28–30 / ~50k steps for Ridge FP on 450k rows vs epoch 47 / ~39k steps for BC on 214k rows) and reach `1.2155` vs `1.2159` validation loss and `25.0%` unconstrained illegal share at their final checkpoints.

### 5. Verdict on pre-registered predictions

- **Prediction 1 (Foul Play calibration):** **Confirmed.** Foul Play ask-vs-got MSE (`2/24–14/24`) dropped **4.6×** (`0.0055 → 0.0012`, diff `−0.0043` [`−0.0056`, `−0.0032`]); BC plateaued at `0.434` and fell to `0.418` at `16/24`.
- **Prediction 2 (Peak Foul Play strength):** **Confirmed.** Peak Foul Play win rate jumped **+0.0888** [`+0.0619`, `+0.1148`] (`0.4335 → 0.5223`), with high-ask `≥ 0.50` team share climbing from `22.2%` to `58.7%` (`15.6% → 65.6%` at `16/24`).
- **Prediction 3 (Held-out nats & unconstrained legality):** **Confirmed** even after stopping at epoch 42 (`73.8k` steps): nats dropped `99.27 → 98.36` (tables on) and `100.62 → 99.57` (tables off), and 256-team unconstrained legality rose `68.8% → 72.7%`.
- **Prediction 4 (BC 23-ask transfer):** **Confirmed.** Mid-ask teams overshot the BC diagonal (`ask 9/24 → 0.498`, `ask 11/24 → 0.549`), raising BC MSE (`0.0025 → 0.0067`) while retaining `0.5574` peak BC win rate and beating both BC models on pooled BC win rate (`0.4291`).

### 6. Provenance

- Training table: `results/lossdata84_foul_play_ridge.npz` (`sha256: 65cafcbae2ea5189c5b630e9d17308f31bf0dca63d84e95713862f35214808c1`), built by `code/src/lossdata84_foul_play_ridge.py`.
- Training run JSON: `/Users/ramiismael/Documents/code/vgc-team-generator-pilot/results/stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.json` (Modal app `ap-tYRhMgB5ftvYsRWzwPGERx` ep 1–42; Colab L4 resume ep 43–80).
- Summary & evaluation data: `~/vgc-data/foul_play_ridge_eval/summary.json`, `~/vgc-data/foul_play_ridge_eval/fp_head_to_head.sqlite`.
- Storyboard figures (verified in light & dark, desktop & phone): `artifacts/foul-play-ridge-diffusion/0_teaser.html` through `5_where_the_difference_happens.html` generated by `code/src/foul_play_ridge_storyboard.py`.

## Follow-up: Full 80-epoch completion & matched-214k pure label ablation (pre-registered 2026-11-28)

Owner decision (2026-11-28): (1) complete epochs 43–80 of the 450k full-corpus ridge-predicted Foul Play model on Colab L4, and (2) add and train a **matched-dataset label ablation arm** on the **exact same 214,055 training rows and 4,368 validation rows** as `lossdata84_shuffled_only.npz` with ridge-predicted Foul Play labels (`lossdata84_foul_play_ridge_214k.npz`), isolating the **pure label effect** separately from the **2.1× data-scaling effect**.

### 450k full-corpus epoch-80 completion (Colab L4 resume)

Resumed cleanly from epoch 42 (`best_val_loss = 1.2155`) through epoch 80 (`140,640` optimizer steps, `7.96` Colab compute units, VM stopped). Validation loss fell every single epoch from **`1.2155` → `1.1582`** (`best_epoch = 80`, `−0.0577` below the 80-epoch 214k BC control's `1.2159`). Across the last 10 epochs (`ep 71–80`), unconstrained illegal share dropped from `38.9%` (`ep 33–42`) to **`26.1%`** (`Stat Points > 66`: `26.6% → 16.2%`, `move can't learn`: `3.9% → 1.1%` / `0.0%` at ep 80, `species > 1`: `1.1% → 0.0%` across all 10 epochs). Epoch-42 checkpoint and JSON are archived as `*_ep42_backup.{pt,json}`.

### Three-arm matched ablation design

**Shared by all three arms:** identical `Net84` (`d = 256`, 6 layers, 8 heads), linear masking schedule, table-free loss (`NO_TABLE_LOSS`), GIDD cosine LR (`peak 5e-4`, `1,000` warmup, floor `5e-5`), matched `±1/48` uniform label noise, `patience = 3`, `threshold = 0`, `cap = 80`, seed `0`, and per-epoch 64-team unconstrained legality + all 8 `rule_shares` logged every epoch.

| Reader name | Code ID | Training / val rows | Labels | What it isolates |
| --- | --- | ---: | --- | --- |
| Behaviour-cloning labels, 214k rows (control, ep 80) | `shuffled_linear_filtered_gidd_lr_no_table_loss` | `214,055` / `4,368` | Behaviour cloning (`policy_id = 8`) | Baseline |
| **Ridge-predicted Foul Play labels, matched 214k rows (ep 80)** | `foul_play_ridge_214k_gidd_lr_no_table_loss` | **`214,055` / `4,368`** (identical rows & split) | Ridge-predicted Foul Play (`predictor_id = 1`) | **Pure label effect** (vs 214k BC control) |
| **Ridge-predicted Foul Play labels, full 450k corpus (ep 80)** | `foul_play_ridge_gidd_lr_no_table_loss` | `449,831` / `9,180` | Ridge-predicted Foul Play (`predictor_id = 1`) | **+2.1× corpus-scaling effect** (vs matched 214k ridge) |

### Predictions for the matched-214k ablation (written before training)

1. **Pure label effect drives the Foul Play calibration and peak win-rate gain:** On identical 214k rows, switching labels from behaviour cloning to ridge-predicted Foul Play will still cut Foul Play ask-vs-got MSE (`2/24–14/24`) sharply and raise peak Foul Play win rate well above BC's `0.4335`, because the archetype pivot (away from status stall toward fast `Protect` offense) comes from the label target rather than dataset size.
2. **Corpus scaling drives the held-out nats & unconstrained legality gain:** On matched 214k rows, `foul_play_ridge_214k` will stay near the 214k BC control on held-out nats (`~99.3 / 100.6`) and unconstrained legality (`~69%`), whereas the 450k epoch-80 model will push held-out nats significantly lower than both (`< 98.36` ep 42) and capture any additional peak Foul Play win-rate headroom beyond the 214k ridge arm.

*(Training and head-to-head evaluation completed 2026-11-28 — full three-arm results below.)*

### Three-arm matched ablation results (all three arms at 80 epochs, 2026-11-28)

Both Colab L4 runs completed through epoch 80 (`0` active Colab VMs; total Colab compute used: `7.96` units for 450k resume ep 43–80 + `3.62` units for matched-214k ep 1–80). Every arm below was evaluated on the exact same 8-ask Foul Play deterministic argmax benchmark (`768` Showdown-legal non-held-out teams, `37,632` battles per arm in `~/vgc-data/foul_play_ridge_eval/fp_head_to_head.sqlite`, 10,000-resample bootstrap 95% CIs) and on the exact same 1,024 shared held-out teams in `nats_check.py` (`0` leakage).

#### 1. Foul Play deterministic argmax head-to-head: Pure label effect vs. +2.1× data-scaling effect

| Metric (Foul Play deterministic argmax, all ep 80) | Behaviour-cloning labels, 214k rows (control) | Matched-214k ridge Foul Play labels | Full-corpus 450k ridge Foul Play labels | **Pure label effect** (`214k ridge − 214k BC`) [95% CI] | **+2.1× data-scaling effect** (`450k ridge − 214k ridge`) [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Peak-ask Foul Play win rate** | 0.4335 (`12/24`) | **0.5285** (`16/24`) | 0.5210 (`16/24`) | **+0.0950** [+0.0690, +0.1200] | −0.0075 [−0.0287, +0.0140] |
| **High-ask band (`12/24–16/24`, 288 teams)** | 0.4233 | **0.5190** | 0.5118 | **+0.0958** [+0.0814, +0.1099] | −0.0072 [−0.0197, +0.0054] |
| **Share of teams ≥ 0.50 (high asks `12–16/24`)** | 22.2% (`15.6%` at `16/24`) | **64.9%** (`67.7%` at `16/24`) | 63.5% (`65.6%` at `16/24`) | **+42.7 pp** (**4.3×** at `16/24`) | −1.4 pp (−2.1 pp at `16/24`) |
| **Pooled Foul Play win rate (all 8 asks)** | 0.3356 | **0.3667** | 0.3651 | **+0.0312** [+0.0147, +0.0479] | −0.0017 [−0.0193, +0.0162] |
| **Ask-vs-got MSE (`2/24–14/24`, inside support)** | 0.0055 | **0.0012** | 0.0013 | **−0.0043** [−0.0056, −0.0030] (**4.6× lower**) | +0.0000 [−0.0007, +0.0006] |
| **Ask-vs-got MSE (all 8 asks `2/24–16/24`)** | 0.0126 | **0.0035** | 0.0037 | **−0.0091** [−0.0107, −0.0076] (**3.6× lower**) | +0.0003 [−0.0006, +0.0012] |
| Calibration slope / Pearson *r* (`2/24–16/24`) | 0.539 / 0.874 | **0.791** / 0.963 | 0.758 / **0.966** | +0.252 / +0.089 | −0.033 / +0.003 |
| High-ask mean Stat Points spent (`12–16/24`) | 64.81 | **65.83** | 65.75 | **+1.02** | −0.08 |
| Overall effective species / distinct line-ups (of 768) | **14.94** / **494** | 13.77 / 448 | 14.27 / 442 | −1.17 / −46 | +0.50 / −6 |
| Peak-ask (`16/24`) effective species / distinct line-ups (of 96) | **11.55** / **84** | 7.06 / 14 | 7.54 / **24** | −4.49 / −70 | **+0.48** / **+10** (**+71% line-ups**) |
| Novel team share (vs shared 214k table) | **39.6%** | 35.9% | 36.1% (`32.9%` vs own 450k) | −3.7 pp | +0.2 pp |

**Per-ask Foul Play win rate across all three 80-epoch arms (96 teams, 4,704 battles per model per ask):**

| Ask | Target | Behaviour-cloning, 214k (ep 80) | Matched-214k ridge Foul Play (ep 80) | Full-450k ridge Foul Play (ep 80) | Pure label gap (`214k ridge − BC`) | Scaling gap (`450k − 214k ridge`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2/24` | 0.083 | 0.0894 | 0.0777 | 0.0898 | −0.0117 | +0.0121 |
| `4/24` | 0.167 | 0.2138 | 0.1846 | 0.2027 | −0.0292 | +0.0181 |
| `6/24` | 0.250 | 0.3031 | 0.2948 | 0.2806 | −0.0083 | −0.0142 |
| `8/24` | 0.333 | 0.3752 | 0.3858 | 0.3710 | +0.0106 | −0.0148 |
| `10/24` | 0.417 | 0.4333 | 0.4340 | 0.4408 | +0.0006 | +0.0069 |
| `12/24` | 0.500 | 0.4335 | **0.5025** | 0.4979 | **+0.0690** | −0.0046 |
| `14/24` | 0.583 | 0.4185 | **0.5260** | 0.5165 | **+0.1075** | −0.0096 |
| `16/24` | 0.667 | 0.4177 | **0.5285** | 0.5210 | **+0.1108** | −0.0075 |

**Headline decomposition:** **100% of the Foul Play calibration and win-rate breakthrough is the pure label effect.** On the exact same `214,055` training teams and `4,368` validation teams, swapping only the labels from behaviour cloning to ridge-predicted Foul Play drives the entire **+0.0950** peak win-rate jump (`0.4335 → 0.5285`), the entire **+0.0958** high-ask jump (`0.4233 → 0.5190`), the entire **4.6×** reduction in support-range calibration MSE (`0.0055 → 0.0012`), and the exact same high-ask archetype pivot away from slow status stall (`Chandelure −67.4 pp`, `Milotic −57.3 pp`, `Leftovers −66.0 pp`, `Will-O-Wisp −68.8 pp`, `Hypnosis −61.1 pp`) into fast `Protect`/Tailwind hyper-offense (`Basculegion +56.2 pp`, `Charizard +52.1 pp`, `Whimsicott +47.9 pp`, `Floette-Eternal +46.5 pp`, `Charizardite Y +52.4 pp`, `Life Orb +40.6 pp`). Doubling the corpus (`214k → 450k` with identical ridge labels) adds no further Foul Play win-rate headroom (diff `−0.0075` [`−0.0287`, `+0.0140`], statistically tied), but preserves **+71% more distinct line-ups at peak ask `16/24`** (`24` vs `14` of 96) and drives substantially lower held-out nats.

#### 2. Held-out likelihood and unconstrained legality (`nats_check`, 1,024 shared held-out teams, `0` leakage)

| Model (all table-free 5e-4, ep 80) | Nats (tables on) | Nats (tables off) | 16-order gap (on) | First-try legal (tables off, 256 teams) | Stat Points > 66 (256 teams) | Wrong Mega Stone / Ability / Other item |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behaviour-cloning labels, 214k rows (control) | 99.27 | 100.62 | +3.25 | 68.8% | 21.5% | 0.4% / 0.4% / 0.0% |
| **Matched-214k ridge Foul Play labels** | **97.64** (`−1.63`) | **98.61** (`−2.01`) | **+2.72** (`−0.53`) | **88.3%** (`+19.5 pp`) | **7.4%** (`−14.1 pp`) | **0.0% / 0.0% / 0.0%** |
| **Full-corpus 450k ridge Foul Play labels** | **94.75** (`−2.89` more) | **95.59** (`−3.02` more) | +2.99 | 86.7% | 8.2% | 0.4% / 0.4% / 0.0% |

**Per-field nats decomposition (tables on):** Switching labels on identical 214k rows saves **`−1.63` nats** (`−1.00` Stat Points `31.79 → 30.79`, `−0.38` moves `27.76 → 27.38`, `−0.12` items, `−0.10` Stat Alignment). Scaling `214k → 450k` saves another **`−2.89` nats** (`−2.08` Stat Points `30.79 → 28.72`, `−0.49` moves `27.38 → 26.89`, `−0.23` items). Thus **36%** of the total `−4.52` nats reduction comes from cleaner conditioning labels and **64%** comes from +2.1× corpus size.

#### 3. 80-epoch training & per-epoch rule-breaking log comparison

| Model (all table-free 5e-4, cap 80) | Steps | Slot-binding transition (`illegal < 95%`) | Best val loss (ep 80) | Last-10 mean illegal % (`ep 71–80`) | Ep-80 illegal % | Last-10 `Stat Points > 66` | Last-10 `Move can't learn` | Last-10 `Species > 1` | Last-10 `Item > 1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behaviour-cloning labels, 214k rows (control) | 67.0k | ep 47 (`39.3k` steps) | 1.2159 | 25.9% | 25.0% | 16.6% | 4.8% | 3.0% | 2.2% |
| **Matched-214k ridge Foul Play labels** | 67.0k | **ep 33** (`27.6k` steps, **14 ep earlier**) | **1.1840** (`−0.0319`) | **19.8%** | **18.8%** | **12.8%** | 3.0% | 2.7% | **1.9%** |
| **Full-corpus 450k ridge Foul Play labels** | 140.6k | **ep 29** (`51.0k` steps) | **1.1582** (`−0.0577`) | 26.1% | 25.0% | 16.2% | **1.1%** | **0.0%** | 4.5% |

#### 4. Matched-214k cross-judge transfer: 23-ask behaviour-cloning grid (`4,416` teams, `216,384` BC battles)

| Model | Pooled BC win | Peak BC win (ask) | Top asks `15–17/24` | BC MSE (`1–17/24`) | BC MSE (`18–23/24`) | Legal | Novel share | Distinct line-ups | Eff. species | Mean SP (share = 66) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Matched-214k ridge Foul Play labels, table-free 5e-4 (ep 80)** | 0.4114 | 0.5531 (`12/24`) | 0.5335 | 0.0056 | 0.1385 | 100.0% | 29.5% | 1,509 | 12.66 | **65.30 (90.9%)** |
| Ridge-predicted Foul Play labels, full 450k corpus, table-free 5e-4 (ep 42) | **0.4291** | 0.5574 (`19/24`) | 0.5401 | 0.0067 | 0.1091 | 100.0% | 28.6% | 1,395 | 13.15 | 63.90 (75.5%) |
| Behaviour-cloning labels, 214k rows, table-free 5e-4 (control, ep 80) | 0.4200 | **0.5811** (`18/24`) | **0.5676** | 0.0025 | **0.1026** | 100.0% | **38.3%** | 1,588 | 14.57 | 64.96 (86.2%) |
| Behaviour-cloning labels, 214k rows, table-masked 5e-4 (stored reference, ep 80) | 0.4000 | 0.5722 (`18/24`) | 0.5649 | **0.0022** | 0.1207 | 100.0% | 20.7% | **1,625** | **15.11** | 63.62 (75.4%) |

On identical 214k rows, asymmetric cross-judge transfer holds just as strongly: switching to ridge-predicted Foul Play labels gains **+0.0950** at peak under Foul Play while giving up only **−0.0280** at peak under behaviour cloning (`0.5531` at `12/24` vs. `0.5811` at `18/24`), reaches **`90.9%`** of Pokémon spending all 66 Stat Points (`mean 65.30`, highest of all four models), and exhibits the expected mid-ask overshoot on the softer BC judge (`ask 9/24 = 0.375 → got 0.475`, `ask 11/24 = 0.458 → got 0.537`, `ask 12/24 = 0.500 → got 0.553`).

#### 5. Verdict on matched-214k pre-registered predictions

- **Matched Prediction 1 (Pure label effect drives Foul Play calibration and peak strength):** **Strongly confirmed.** Matched-214k ridge Foul Play captured **100%** of the Foul Play calibration and win-rate gain (`+0.0950` peak, `+0.0958` high-ask, `4.6×` lower support MSE) with zero extra rows.
- **Matched Prediction 2 (Corpus scaling drives held-out nats & unconstrained legality):** **Partially confirmed, with an unexpected pure-label bonus.** As predicted, +2.1× corpus scaling drove the majority (**64%**) of the held-out nats drop (`97.64 → 94.75` tables on; `98.61 → 95.59` tables off) and kept **+71% more distinct line-ups** at peak ask `16/24` (`24` vs `14`). **Unexpectedly**, switching to smooth, deterministic ridge labels on identical 214k rows *also* triggered the slot-binding phase transition **14 epochs earlier** (`ep 33` vs `ep 47`), cut held-out nats by **`−1.63 / −2.01`**, improved the 16-order gap to a best-in-class **`+2.72`**, and jumped 256-team unconstrained legality by **`+19.5 pp`** (`68.8% → 88.3%`, with `0.0%` wrong Mega Stone / ability / other item and `Stat Points > 66` cut `2.9×` from `21.5% → 7.4%`)—likely because noiseless linear labels stop the conditioning pathway from overfitting per-team battle variance, freeing transformer capacity for team-structure and legality constraints.

#### 6. Updated provenance (3-arm ablation)

- Matched-214k table: `results/lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`), built by `code/src/lossdata84_foul_play_ridge.py --matched-214k` (`214,055` train / `4,368` val, `0` cross-split mismatches).
- Checkpoints (`~/.local/share/vgc-pilot-runtime/lossdown/`): `stat84_foul_play_ridge_214k_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt` (ep 80), `stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt` (ep 80; ep 42 archived as `*_ep42_backup.pt`).
- Authoritative 3-arm summary JSON: `~/vgc-data/foul_play_ridge_eval/summary_3arm_ablation.json`.
- Matched-214k 23-ask BC cross-judge grid JSON: `~/vgc-data/results/stat_points_84_foul_play_ridge_214k_gidd_lr_no_table_loss.json`.
- Held-out `nats_check` JSONs (`~/vgc-data/results/nats_check/`): `no_table_loss_gidd_lr.json` (BC 214k), `foul_play_ridge_214k_no_table_loss.json` (Matched-214k ridge FP), `foul_play_ridge_no_table_loss.json` (Full-450k ridge FP ep 80; ep 42 archived as `foul_play_ridge_no_table_loss_ep42_backup.json`).
- Three-arm ablation ECharts artifact: `artifacts/foul-play-ridge-diffusion/6_three_arm_ablation_frontier.html`.
