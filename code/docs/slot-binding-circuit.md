# Sudden Slot-Binding Circuit Formation in 84-Field Discrete Diffusion

This note documents a four-stage mechanistic study of how 84-field discrete diffusion transformers learn within-slot species-to-field rules (abilities, items, and moves) across the three shared `5e-4 -> 5e-5` learning-rate recipe checkpoints ([issue #431](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/431), [issue #438](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/438), map [#270](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/270)):

- **Masked, no tables in loss** (`stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80`): absorbing `[MASK]` noise, trained and evaluated without the legal Pokémon construction tables.
- **Uniform** (`stat84_udlm_loglinear_lr5e4_min5e5_es3_cap80`): uniform discrete diffusion (`α(t) = 1 − t`), trained and evaluated without the legal Pokémon construction tables.
- **Masked, full filter** (`stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_es3_cap80`): absorbing `[MASK]` noise trained with the legal Pokémon construction tables masking illegal tokens inside the cross-entropy loss.

## Summary of findings

1. **Joint train + validation phase transition, not classic grokking.**
   In classic grokking (Power et al., 2022), training loss collapses to near zero early while validation loss stays high and flat. Here, training and validation loss stay locked together on a flat *"bag-of-Pokémon"* saddle for ~42 epochs (`val_loss` stays ~`0.04–0.05` nats below `train_loss` due to EMA weights and dropout-off evaluation; `copied_share = 0.0%`), then plunge off a cliff in lockstep as unconstrained legality jumps from `0.0%` to `45%–77%`. This matches **sudden circuit formation / saddle-to-saddle phase transitions** (Olsson et al., 2022; Barak et al., 2022; Chen et al., 2024).
   - Interactive figure: [`figures/slot_binding_circuit/01_train_val_phase_transition.html`](figures/slot_binding_circuit/01_train_val_phase_transition.html)

2. **Layer 2–3 slot-binding attention heads snap from exact `1/6` chance to `95%–99%` right at the cliff.**
   On 64 validation teams with the 6 species tokens clean and the remaining 78 fields corrupted (`t = 78/84`), we measure **own-slot species selectivity** — attention from slot `i`'s ability, item, and move queries onto `species_i` divided by attention onto all 6 species.
   - Interactive figure: [`figures/slot_binding_circuit/02_slot_binding_head_emergence.html`](figures/slot_binding_circuit/02_slot_binding_head_emergence.html)

   | Model (shared `5e-4 -> 5e-5` recipe) | Last epoch at `16.7%` (`1/6`) chance | Transition (`>20% -> >90%` selectivity) | Lead head & peak own-species attn | Active slot-binding heads (`>25%` own, `>70%` sel) | Epoch-80 raw own-slot ability mass (#438 probe) |
   | --- | ---: | --- | --- | ---: | ---: |
   | **Masked, no tables in loss** | `ep 44` | `ep 45 -> 48` (3 epochs) | `L2H7`: **`90.8%`** (`0.7%` other 5) | **`16 / 48`** | **`99.8%`** |
   | **Uniform** | `ep 46` | `ep 48 -> 52` (4 epochs) | `L2H4`: **`63.9%`** (`1.6%` other 5) | **`8 / 48`** | `54.8%` |
   | **Masked, full filter** (tables in loss) | `ep 52` | `ep 54 -> 58` (4 epochs) | `L2H5`: **`75.2%`** (`1.5%` other 5) | **`7 / 48`** | `18.6%` |

3. **Rule tables in the training loss suppress slot-binding circuit formation.**
   Masking illegal tokens before the softmax removes gradient pressure for routing slot `i`'s ability/moves to `species_i`. Consequently, **Masked, full filter** stays at `1/6` chance selectivity for **8 epochs longer** than **Masked, no tables in loss** (`ep 52` vs `ep 44`), recruits less than half as many slot-binding heads (`7` vs `16`), and ends epoch 80 with `18.6%` raw unmasked own-slot ability probability (vs `99.8%` without tables).

4. **Causal head ablation confirms necessity with a clean double dissociation.**
   Zero-ablating exact head slices of `self_attn.out_proj.weight` at epoch 80 (`64` unconstrained teams per condition at ask `12/24`, guidance `1`) collapses legality and drives species→ability and species→move violations to `81%–100%`, while ablating matched random draws from the bottom 24 non-slot-binding heads leaves species→ability binding flat.
   - Interactive figure: [`figures/slot_binding_circuit/03_causal_head_ablation.html`](figures/slot_binding_circuit/03_causal_head_ablation.html)

   | Heads ablated (`k` of 48) | Masked, no tables: SB ablated (legal / illegal ability / illegal move) | Masked, no tables: Random ctrl (3× mean) | Uniform: SB ablated (legal / illegal ability / illegal move) | Uniform: Random ctrl (3× mean) |
   | ---: | ---: | ---: | ---: | ---: |
   | `0` | `59.4%` / `0.0%` / `10.9%` | `59.4%` / `0.0%` / `10.9%` | `42.2%` / `6.2%` / `23.4%` | `42.2%` / `6.2%` / `23.4%` |
   | `1` | `53.1%` / `1.6%` / `14.1%` | `63.5%` / `0.0%` / `8.9%` | `42.2%` / `4.7%` / `28.1%` | `42.2%` / `4.7%` / `19.8%` |
   | `2` | `35.9%` / `1.6%` / `25.0%` | `60.4%` / `0.0%` / `8.8%` | `26.6%` / `14.1%` / `35.9%` | `35.4%` / `3.6%` / `22.9%` |
   | `4` | `18.8%` / `4.7%` / `45.3%` | `59.4%` / `0.5%` / `14.1%` | `25.0%` / `15.6%` / `43.8%` | `26.6%` / `6.8%` / `26.6%` |
   | `8` | **`1.6%`** / `32.8%` / `92.2%` | `32.3%` / `3.6%` / `29.2%` | **`1.6%`** / `43.8%` / `62.5%` | `28.1%` / `5.7%` / `26.6%` |
   | `12` | **`0.0%`** / **`81.2%`** / **`100.0%`** | `21.3%` / `1.6%` / `18.8%` | **`0.0%`** / **`81.2%`** / **`89.1%`** | `12.5%` / `5.7%` / `28.6%` |

   Both models exhibit a redundant committee (`k = 1` barely dents legality because the remaining Layer 2–3 heads compensate), followed by a steep drop once the active committee is removed (`k = 8` in Uniform matches its exact count of `8` active slot-binding heads).

## Reproduction

```bash
# From code/
/tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --measure-attention --measure-ablation
/tmp/vgc-pilot/.venv/bin/python src/slot_binding_circuit84.py --figures-only
/tmp/vgc-pilot/.venv/bin/python scripts/test_slot_binding_circuit84.py
```

Stored measurements live under `~/vgc-data/results/`:
- `slot_binding_training_curves.json`
- `slot_binding_attention_circuit.json`
- `slot_binding_causal_ablation.json`

## References

- Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, arXiv:2201.02177.
- Olsson et al. (2022), *In-context Learning and Induction Heads*, Transformer Circuits Thread.
- Barak et al. (2022), *Hidden Progress in Deep Learning: SGD Learns Parities Near the Computational Limit*, NeurIPS 2022.
- Chen et al. (2024), *Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs*, ICLR 2024.
