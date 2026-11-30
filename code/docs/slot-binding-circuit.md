# Pokémon-to-Field Matching Circuit Emergence in 84-Field Discrete Diffusion

This exploratory mechanistic study (one training seed per arm) examines how 84-field discrete diffusion transformers learn within-slot Pokémon-to-field matching (binding each Pokémon's species to its own ability, item, moves, and Stat Point budget) across the three shared `5e-4 -> 5e-5` cosine learning-rate recipe checkpoints ([issue #431](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/431), [issue #438](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/438), map [#270](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/270)):

- **Masked, no tables in loss** (`stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80`): absorbing `[MASK]` noise, trained without the legal Pokémon construction tables in the loss and sampled without tables in this study.
- **Uniform** (`stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80`): uniform discrete diffusion (`α(t) = 1 − t`), trained and sampled without the legal Pokémon construction tables.
- **Masked, full filter** (`stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80`): absorbing `[MASK]` noise trained with the legal Pokémon construction tables masking illegal tokens inside the cross-entropy loss.

All layer and head indices below (`Layer 0..5`, `Head 0..7`) are **0-based**. All stored measurements (`~/vgc-data/results/slot_binding_*.json`) and interactive figures are generated directly by `code/src/slot_binding_circuit84.py`.

## Summary of findings

### 1. Joint training + validation loss cliff precedes legality turn-on

Training loss (running epoch mean on live weights with dropout on) and validation loss (evaluated on exponential moving average (EMA) weights with dropout off) stay locked together on a flat plateau for ~40 epochs, then fall together over ~5–10 epochs as unconstrained first-try legality turns on from `0.0%`:
- **Uniform:** `43.8%` at epoch 80 (`50.0%` peak at epoch 70) on the per-epoch legality probe (`ask = 0.531`, guidance `1`, `128` passes; `copied_share = 0.0%` across all 80 epochs).
- **Masked, no tables in loss:** `75.0%` at epoch 80 (`78.1%` peak at epoch 77) on the per-epoch legality probe (`ask = 0.531`, guidance `2`, `84` passes; `copied_share = 0.0%` across all 80 epochs; `Masked, full filter` does not log `copied_share`).

Because the two per-epoch legality probes run at different guidance weights (`1` vs `2`) and pass counts (`128` vs `84`), their absolute legality heights are not directly comparable on the same axis; Figure 1 shows them to align each model's legality turn-on against its own loss cliff. Unlike classic grokking on small algorithmic datasets (Power et al., 2022) — though with `214,055` teams and random-mask/uniform-noise loss an early memorization gap is not expected here — the brief 1-epoch crossover where validation loss rises above training loss at the cliff (`ep 45–46` on Masked, `ep 48` on Uniform) reflects EMA lag rather than overfitting.

- Interactive figure: [`figures/slot_binding_circuit/01_train_val_phase_transition.html`](figures/slot_binding_circuit/01_train_val_phase_transition.html)

### 2. Pokémon-to-field matching heads snap from `1/6` chance to `97%–99%` selectivity during the cliff

On a fixed random sample of `64` validation teams (`seed = 2026`) with the 6 species columns clean and the remaining 78 fields corrupted (`[MASK]` for masked models, fixed random real tokens for Uniform, `t = 78/84`), we measure **own-slot species selectivity** — attention from slot `i`'s ability, item, and move queries onto `species_i` divided by attention onto all 6 species. Active matching heads are defined as heads with `> 25%` own-species attention and `> 70%` selectivity.

- Interactive figure: [`figures/slot_binding_circuit/02_slot_binding_head_emergence.html`](figures/slot_binding_circuit/02_slot_binding_head_emergence.html)

| Model (shared `5e-4 -> 5e-5` cosine recipe) | Last epoch at `≤ 18%` (`1/6` chance) | Selectivity jump (`> 20% -> ≥ 90%`) | Epoch-80 lead head (0-based): own / other 5 / selectivity | Peak own-species attn (epoch): own / other 5 | Active matching heads (epoch 80 / peak) | Epoch-80 raw own-slot ability mass (#438 probe) |
| --- | ---: | --- | --- | --- | ---: | ---: |
| **Masked, no tables in loss** | `ep 44` | `ep 45 -> 48` (3 epochs) | `Layer 2, Head 7`: `88.7%` / `0.7%` / `99.2%` | `ep 51`: `91.0%` / `0.9%` | **`15 / 48`** (`17 / 48` peak, ep 54–60) | **`99.8%`** |
| **Uniform** | `ep 46` | `ep 48 -> 51` (3 epochs) | `Layer 2, Head 4`: `64.9%` / `1.6%` / `97.6%` | `ep 70`: `65.3%` / `1.7%` | **`8 / 48`** (`10 / 48` peak, ep 65–70) | `54.8%` |
| **Masked, full filter** (tables in loss) | `ep 52` | `ep 54 -> 58` (4 epochs) | `Layer 2, Head 5`: `75.2%` / `1.6%` / `97.9%` | `ep 80`: `75.2%` / `1.6%` | **`7 / 48`** (`8 / 48` peak, ep 60–65) | `18.6%` |

Key observations and caveats:
- **Loss drops before the `t = 78/84` probe heads leave `1/6` chance:** Validation loss on EMA weights begins falling `2–8` epochs *before* these matching heads move off `16.7%` chance (`ep 42–44` vs `ep 45` on Masked, no tables; `ep 38–46` vs `ep 47–48` on Uniform; `ep 48–52` vs `ep 54` on Masked, full filter). Either lower-level features drive the initial loss decrease before species-to-field routing forms, or this single high-noise probe (`t = 78/84`) lags earlier emergence at lower noise levels — an ordering worth contrasting with Chen et al. (2024), where syntactic attention structure appears ahead of the main loss drop.
- **Layer spread:** While the sharpest lead head emerges in `Layer 2` across all three checkpoints, active matching heads in **Masked, no tables** span **`Layers 1–5`** (`L1H6`, `L2H0/1/2/5/6/7`, `L3H0/1/7`, `L4H4`, `L5H3`, etc.) rather than only Layers 2–3.
- **Exploratory rule-table suppression:** In this single-seed comparison, training with rule tables in the loss (**Masked, full filter**) leaves selectivity at `1/6` chance for `8` epochs longer (`ep 52` vs `ep 44`), recruits roughly half as many active matching heads both at epoch 80 (`7` vs `15`) and at peak (`8` vs `17`), and yields `18.6%` vs `99.8%` raw unmasked own-slot ability mass at epoch 80 (#438 probe). Because learning-rate changes alone shift Uniform's cliff by ~10 epochs (`#431`) and each arm has one training seed, the 8-epoch timing gap remains exploratory until replicated across seeds.

### 3. Causal head ablation: within-slot rules vs cross-slot Species Clause

At epoch 80, we zero-ablate the top-`k` Pokémon-to-field matching heads (`k ∈ {0, 1, 2, 4, 8, 12}` of 48) by zeroing their exact columns in `self_attn.out_proj.weight`, sampling `64` unconstrained teams per condition at `ask = 12/24`, `guidance = 1` (paired sampling seed `1234`; Wilson 95% intervals are ~`±12` pp wide near `50%`). Controls average `3` draws of `k` non-matching heads (`selectivity < 70%`) selected from the nearest layer (matching exact layers where available and falling back to adjacent layers when `Layer 2` is saturated with matching heads).

- Interactive figure: [`figures/slot_binding_circuit/03_causal_head_ablation.html`](figures/slot_binding_circuit/03_causal_head_ablation.html)

#### Masked, no tables in training or sampling (`checkpoint_sha256: bb59981f…`)

| `k` ablated | Matching ablated: legal `[95% Wilson CI]` | Matching: illegal ability / move / >66 EV / dup. species | Nearest-layer control (3× mean): legal | Control: illegal ability / move / >66 EV / dup. species |
| ---: | --- | ---: | ---: | ---: |
| `0` | `59.4%` `[47.1%, 70.5%]` | `0.0%` / `10.9%` / `20.3%` / `10.9%` | `59.4%` | `0.0%` / `10.9%` / `20.3%` / `10.9%` |
| `1` | `53.1%` `[41.1%, 64.8%]` | `1.6%` / `14.1%` / `26.6%` / `10.9%` | `62.5%` | `0.0%` / `10.9%` / `20.8%` / `10.9%` |
| `2` | `35.9%` `[25.3%, 48.2%]` | `1.6%` / `25.0%` / `35.9%` / `25.0%` | `64.1%` | `0.0%` / `10.4%` / `21.4%` / `9.4%` |
| `4` | `18.8%` `[11.1%, 30.0%]` | `4.7%` / `45.3%` / `39.1%` / `26.6%` | `57.3%` | `0.0%` / `9.4%` / `19.8%` / `18.8%` |
| `8` | **`1.6%`** `[0.3%, 8.3%]` | `32.8%` / `92.2%` / `57.8%` / `42.2%` | `50.5%` | `0.0%` / `13.5%` / `15.1%` / `31.2%` |
| `12` | **`0.0%`** `[0.0%, 5.7%]` | **`89.1%`** / **`100.0%`** / **`81.2%`** / `42.2%` | `33.3%` | **`0.0%`** / `12.0%` / `17.7%` / **`51.0%`** |

#### Uniform (`checkpoint_sha256: 3e461893…`, 84 passes)

| `k` ablated | Matching ablated: legal `[95% Wilson CI]` | Matching: illegal ability / move / >66 EV / dup. species | Nearest-layer control (3× mean): legal | Control: illegal ability / move / >66 EV / dup. species |
| ---: | --- | ---: | ---: | ---: |
| `0` | `42.2%` `[30.9%, 54.4%]` | `6.2%` / `23.4%` / `23.4%` / `20.3%` | `42.2%` | `6.2%` / `23.4%` / `23.4%` / `20.3%` |
| `1` | `42.2%` `[30.9%, 54.4%]` | `4.7%` / `28.1%` / `23.4%` / `17.2%` | `32.8%` | `4.7%` / `20.3%` / `31.2%` / `25.0%` |
| `2` | `26.6%` `[17.3%, 38.5%]` | `14.1%` / `35.9%` / `20.3%` / `26.6%` | `40.6%` | `4.7%` / `25.0%` / `21.9%` / `25.0%` |
| `4` | `25.0%` `[16.0%, 36.8%]` | `15.6%` / `43.8%` / `21.9%` / `23.4%` | `35.4%` | `4.7%` / `20.8%` / `26.6%` / `24.5%` |
| `8` | **`1.6%`** `[0.3%, 8.3%]` | `43.8%` / `62.5%` / `57.8%` / `29.7%` | `14.6%` | `5.2%` / `23.4%` / `30.2%` / **`57.3%`** |
| `12` | **`0.0%`** `[0.0%, 5.7%]` | **`81.2%`** / **`89.1%`** / **`75.0%`** / `40.6%` | `2.1%` | `13.0%` / `31.8%` / `47.9%` / **`86.5%`** |

#### Mean-ablation verification (`k ∈ {8, 12}`, paired head-for-head)

To check whether zero ablation introduced off-distribution residual-stream artifacts, we repeated `k ∈ {8, 12}` replacing each ablated head's output with its position-specific validation mean (averaged over `64` validation teams across `t ∈ {0.25, 0.5, 0.75}`) on the exact same matching and nearest-layer control head sets (`~/vgc-data/results/slot_binding_mean_ablation.json`):

| Model & condition (`k` ablated) | Zero ablation: legal / ability / move / >66 EV / dup. species | **Mean ablation:** legal / ability / move / >66 EV / dup. species |
| --- | ---: | ---: |
| **Masked, no tables** — matching (`k = 8`) | `1.6%` / `32.8%` / `92.2%` / `57.8%` / `42.2%` | **`1.6%` / `32.8%` / `93.8%` / `56.2%` / `32.8%`** |
| **Masked, no tables** — control (`k = 8`) | `50.5%` / `0.0%` / `13.5%` / `15.1%` / `31.2%` | **`48.4%` / `0.0%` / `11.5%` / `15.6%` / `32.3%`** |
| **Masked, no tables** — matching (`k = 12`) | `0.0%` / `89.1%` / `100.0%` / `81.2%` / `42.2%` | **`0.0%` / `84.4%` / `98.4%` / `70.3%` / `43.8%`** |
| **Masked, no tables** — control (`k = 12`) | `33.3%` / `0.0%` / `12.0%` / `17.7%` / `51.0%` | **`23.4%` / `0.0%` / `14.6%` / `21.9%` / `55.7%`** |
| **Uniform** — matching (`k = 8`) | `1.6%` / `43.8%` / `62.5%` / `57.8%` / `29.7%` | **`4.7%` / `46.9%` / `70.3%` / `65.6%` / `34.4%`** |
| **Uniform** — control (`k = 8`) | `14.6%` / `5.2%` / `23.4%` / `30.2%` / `57.3%` | **`20.8%` / `4.7%` / `22.4%` / `20.8%` / `30.7%`** |
| **Uniform** — matching (`k = 12`) | `0.0%` / `81.2%` / `89.1%` / `75.0%` / `40.6%` | **`0.0%` / `81.2%` / `92.2%` / `71.9%` / `35.9%`** |
| **Uniform** — control (`k = 12`) | `2.1%` / `13.0%` / `31.8%` / `47.9%` / `86.5%` | **`14.6%` / `3.6%` / `24.5%` / `30.2%` / `37.5%`** |

Key takeaways and methodological caveats:
- **Within-slot Pokémon-to-field matching necessity holds under both zero and mean ablation:** In both models, knocking out `8–12` high-selectivity matching heads collapses legality (`0.0%` at `k = 12`) and drives within-slot rule violations to `84.4% / 98.4% / 70.3%` (Masked, mean-ablated) and `81.2% / 92.2% / 71.9%` (Uniform, mean-ablated), while mean-ablating `12` nearest-layer low-selectivity controls leaves abilities and moves right at baseline (`0.0% / 14.6%` in Masked; `3.6% / 24.5%` in Uniform vs `6.2% / 23.4%` baseline).
- **Zero-ablation artifact caught on Uniform's duplicate species:** Under zero ablation, Uniform's control duplicate-species rate spiked to `57.3%` (`k = 8`) / `86.5%` (`k = 12`), dropping control legality to `2.1%`. Under mean ablation, that spike disappears (`30.7%` / `37.5%`, matching the matching-head ablation's `34.4%` / `35.9%`) and control legality recovers `7×` to `14.6%` — showing the `86.5%` spike was an off-distribution residual-stream shift rather than specific cross-slot head damage. In **Masked, no tables**, the reverse Species Clause increase on controls (`55.7%` vs `43.8%` at `k = 12`, with `0.0%` illegal abilities) does persist under mean ablation.
- **Redundancy at small `k`:** Knocking out a single head (`k = 1`) stays within sampling noise (`n = 64`, `SE ≈ 6` pp) because the remaining matching heads compensate; in Uniform, legality collapses right at `k = 8` (`25.0% -> 1.6%` zero; `4.7%` mean), matching its exact epoch-80 count of `8` active matching heads.
- **Probe caveat:** On the attention probe, the Uniform input corrupts all 78 non-species fields at `t = 78/84` rather than drawing a fresh forward-process sample with random corrupted species.

## Reproduction

```bash
# From code/
/tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --measure-attention --measure-ablation --measure-mean-ablation
/tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --figures-only
/tmp/vgc-pilot/.venv/bin/python scripts/test_slot_binding_circuit84.py
```

Stored provenance-stamped measurements under `~/vgc-data/results/`:
- `slot_binding_training_curves.json`
- `slot_binding_attention_circuit.json`
- `slot_binding_causal_ablation.json`
- `slot_binding_mean_ablation.json`

## References

- Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv:2201.02177.
- Olsson et al. (2022), *In-context Learning and Induction Heads*, Transformer Circuits Thread.
- Barak et al. (2022), *Hidden Progress in Deep Learning: SGD Learns Parities Near the Computational Limit*, NeurIPS 2022.
- Chen et al. (2024), *Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs*, ICLR 2024.
