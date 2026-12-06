# Pre-registration: Early-stopped Warmup–Stable–Decay (WSD) cooldown on the small from-scratch BPE diffusion model (#572)

Parent map: [Pretrained Ettin text encoder as a masked diffusion model: does scaling 17M to 150M beat the 84-field from-scratch discrete diffusion baseline? (#499)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/499)
Ticket: [Can an early-stopped Warmup–Stable–Decay cooldown on the standard single-example layout push the small from-scratch BPE diffusion model past 50% diverse legality? (#572)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/572)
Status: **Pre-registered (Exploratory single-seed controlled learning-rate test)** — locked 2026-12-06 before launching Colab L4 compute.

---

## 1. Prior-work & literature check (`build-experiment` Step 1)

- **Project docs (`code/docs/`):**
  - `code/docs/net84-bpe-50k-phase-change.md` (`#566`) trained the stored baseline **Cosine decay (`5e-4 → 5e-5`)** (`net84_bpe50k_endpad_shuffled`) on the exact 6-layer `Net84` transformer body (`d = 256, 8 heads, FFN = 1024, 4.88M` non-vocab / `17.82M` total parameters) with Ettin's `50,280`-token Byte-Pair Encoding (BPE) vocabulary, 1 tied output head, and standard single-example `272`-token `[EOS]`-padded layout. Validation loss was still dropping every single epoch at epoch 80 (`0.4302 → 0.4301 → 0.4300`) while its cosine learning rate (`gidd_cosine`) had already shrunk 10× down to `5e-5`. Among parseable guided teams at epoch 80, legality reached `83.3%` in `bf16` (`100.0%` in `fp32` on Mac MPS), with `0.0%` violations on Stat Points > 66, illegal moves, illegal abilities, duplicate moves, Species Clause, and Item Clause.
  - A zero-retraining `fp32` decoding-order diagnostic on `#566`'s epoch-80 checkpoint (`n = 64`, `272` passes, `tables = False`, `repair = False`) documented the baseline failure modes:
    - **Standard confidence order (`standard_conf`):** `78.1%` guided legal (`2/64` line-ups, `effective_species = 6.3` — Classifier-Free Guidance mode collapse) vs. `20.3%` unguided legal (`86.7%` of parseable, `10/64` line-ups, `effective_species = 9.4`, `76.6%` truncated early to 5 Pokémon with mean first `[EOS]` at token `183.8` vs. `228.2` training mean).
    - **Uniform random order (`random_order`):** restored real diversity (`34/64` guided / `35/64` unguided distinct line-ups, `effective_species = 14.1` guided / `35.8` unguided, exact unguided length `226.8`), but suffered pipe-delimiter breaks (`43.8%` unparseable unguided) and multi-token name splicing (`58.3%` illegal moves, `30.6%` unknown names).
  - `code/docs/ettin-17m-phase-change.md` (`#559`) showed on Pretrained Ettin 17M that switching from a constant WSD plateau (`beta2 = 0.98`) to a `1 − √progress` cooldown (`beta2 = 0.99`, decaying to `0`) matched ~20 extra trunk epochs of validation loss and eliminated unknown-species and unknown-item BPE splicing (`78.1%–90.6% → 0.0%`).
  - No prior run in `code/docs/` tests an early-stopped WSD `1 − √progress` cooldown on the `Net84` + 50k BPE single-example `[EOS]`-padded model (`#566` setup) while holding layout, masking, and loss weighting strictly fixed.
- **External literature:** Warmup–Stable–Decay (WSD; Hu et al. 2024; Hägele et al., NeurIPS 2024; Wen et al., ICLR 2025; Bergsma et al., ICLR 2025; ModernBERT, Warner et al., ACL 2025; Ettin, Weller et al., ICLR 2026) holds peak learning rate during the stable exploration phase (`beta2 = 0.98`) and applies a short `1 − √progress` cooldown to `0` (`beta2 = 0.99`) to contract stochastic variance and drop validation loss sharply in a river-valley landscape. Standard single-example masked diffusion supervised fine-tuning (LLaDA, Nie et al. 2025, Eq. 3; MDLM, Sahoo et al., NeurIPS 2024) masks trailing `[EOS]` padding under the linear `1 − α(t) = t` schedule and includes it in the ELBO loss.

---

## 2. Experiment contract

| Row | Contract |
| --- | --- |
| **Claim** | Holding `#566`'s exact from-scratch 6-layer BPE diffusion architecture (`4.88M` non-vocab / `17.82M` total parameters), `214k` Foul Play ridge dataset, `272`-token single-example `[EOS]`-padded compact layout, independent (`i.i.d.`) token masking, and `1/t` Evidence Lower Bound (ELBO) loss strictly fixed, replacing cosine decay (`5e-4 → 5e-5`, `gidd_cosine`) with a Warmup–Stable–Decay (WSD) constant `5e-4` trunk (`beta2 = 0.98`, cap `80` epochs) whose `15`-epoch `1 − √progress` cooldown to `0` (`beta2 = 0.99`) triggers on validation early stopping (`patience = 3`, `threshold = 0.0`, or at the `80`-epoch cap) from the best trunk checkpoint will lower deterministic validation loss and improve unconstrained first-try legality and spelling under diverse (`random_order` / unguided) decoding toward Gate A (`≥ 50%` legal with `≥ 20/64` distinct line-ups, `effective_species ≥ 15`, and `0%` exact training copies). **Refutation / escalation:** If WSD cooldown improves validation loss / parseable legality yet diverse generation (`effective_species ≥ 15`) still stalls below `35%` first-try legality, inspect whether remaining failures are early `[EOS]` truncation / subword splicing (pointing to inference-time length handling or span masking) vs. model capacity (pointing to an intermediate `d = 384, 8`-layer `~14M`-body rung before revisiting Pretrained Ettin 68M `#505`). **Scope:** Training dynamics, deterministic 8-stratum validation loss, and unconstrained (`tables = False`, `repair = False`) blank-canvas legality, diversity, `[EOS]` diagnostics, and rule-breaking curves across `standard_conf` and `random_order` decoding (plus temperature ablation). Stage 3 Mask Lab and Stages 4–5 Showdown battles run only if Gate A passes. |
| **Fields** | All `84` team fields (`6` Pokémon × `(species, ability, item, 4 moves, Stat Alignment, 6 Stat Points)`) are generated from a fully masked `272`-token blank canvas. **Zero** fields are copied; `IVs = 31` and `Level = 50` are fixed by Regulation M-B rules. No legal construction tables and no post-hoc Stat Alignment repair (`tables = False`, `repair = False`). |
| **Vocabulary** | Ettin's native `50,280`-token BPE vocabulary (`jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c`, `50,368` padded embedding rows, `[MASK] = 50284`, `[SEP]`/`[EOS] = 50282`, `padding_idx = None`, 1 tied output head). Table-free. |
| **Training teams** | `lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`): `214,055` training rows and `3,344` clean validation rows (`1,024` `nats_check_1024.npz` held-out rows excluded, `sha256: 5a0878ed971b0604bc50856c40296d54f3c0dfa780f89913a87d90e2816f0231`). Zero overlap across train, clean validation, and `nats_check_1024`. |
| **Scorer** | Pinned Pokémon Showdown TeamValidator (`validator-913da36`, format `gen9championsvgc2026regmb`), 17-rule `inplace_prompt_grid.RULES` audit (`code/scripts/inplace_prompt_grid.py`), `copied_share` against canonical slot- and move-order-invariant training keys, `effective_species = exp(H)`, `distinct_lineups`, and `[EOS]` commit-rank diagnostics. No battle scorer unless Gate A passes. |
| **Search region** | Per-epoch tracking: `64` guided (`ask = 0.53, g = 2.0, T = 1.0`, seeds `12345..12408`) + `64` unguided (`ask = n/a, g = 1.0, T = 1.0`, seeds `22345..22408`) blank-canvas teams at `1` token/pass (`272` passes, `standard_conf`, `tables = False`, `repair = False`). Post-training audit (`code/scripts/net84_bpe_decode_audit.py`): `64` guided + `64` unguided teams across both `standard_conf` and `random_order` on best trunk checkpoint (`T = 1.0`), final cooldown checkpoint (`T = 1.0`), and best cooled checkpoint across temperature grid `T ∈ {0.6, 0.8, 0.9, 1.0}`. |
| **Settings** | **Scientific (the single variable changed vs. `#566`):** Learning-rate schedule & cooldown AdamW `beta2` — replacing `gidd_cosine` (`5e-4 → 5e-5`, `beta2 = 0.98`) with WSD (`1,000`-step linear warmup → constant `5e-4` trunk at `beta2 = 0.98` until early stopping `patience = 3, threshold = 0.0` or epoch `80` → `15`-epoch `1 − √progress` cooldown `5e-4 → 0.0` at `beta2 = 0.99` continuing from best trunk weights + AdamW moments with `0` cooldown warmup steps). **Nuisance (auto-tuned on CUDA without altering optimization or sampling draws):** `micro_batch` (divisor of `global_batch = 256`), `val_batch`, `legality_batch` targeting ~80% / ceiling `85%` VRAM (`AGENTS.md`). **Fixed identical to `#566`:** 6-layer `Net84` body (`d = 256, 8 heads, FFN = 1024, RoPE`, explicit `t` and Fourier `w` conditioning), `272`-token compact `[EOS]`-padded layout, Pokémon-slot + non-empty move-slot shuffling, linear `1 − α(t) = t` i.i.d. token masking, `1 / (t + 1e-6)` table-free ELBO, `±1/48` label noise, `15%` ask dropout, `global_batch = 256`, `wd = 0.01`, `grad_clip = 1.0`, `EMA = 0.999`, `amp_bf16`, seed `0`. |
| **Plan** | **Primary measures:** Deterministic 8-stratum validation loss, unconstrained blank-canvas first-try legality (`legal_share` with Wilson 95% CI), parseable-conditional legality (`legal_given_parseable`), `distinct_lineups`, `effective_species`, `copied_share`, `[EOS]` position/rank diagnostics, and all `17` `rule_shares` across `standard_conf` and `random_order` (guided + unguided). **Pass bar (Gate A with diversity):** `legal_share ≥ 50.0%` AND `distinct_lineups ≥ 20/64` AND `effective_species ≥ 15.0` AND `copied_share == 0.0%`. **Smallest effect worth acting on:** Reaching Gate A (`≥ 50%` diverse legality, a `+15–30 pp` jump over `#566`'s `20.3%` unguided `standard_conf` / `< 30%` `random_order` legality) or reducing `val_loss` clearly below `#566`'s `0.4300` while materially reducing unparseable / BPE-splicing rates. **Stopping rule:** Trunk early stops on deterministic 8-stratum fixed-`t` validation loss (`patience = 3`, `threshold = 0.0`, cap `80` epochs), immediately triggering a fixed `15`-epoch `1 − √progress` cooldown to `0` from the best trunk checkpoint (no early stopping during cooldown so the full decay curve completes). **Run type:** Exploratory (single training seed `0`). |

---

## 3. Arms (`name-experiments`)

*Shared by both arms: from-scratch 6-layer `Net84` transformer body (`d = 256, 8 heads, FFN = 1024, 4.88M` non-vocab / `17.82M` total parameters), Ettin `50,280`-token BPE vocabulary (`50,368` rows, 1 tied head), `#566`'s `272`-token single-example `[EOS]`-padded compact text layout, independent (`i.i.d.`) token masking, `1/t` ELBO loss, `214,055` train / `3,344` clean val rows, Pokémon + move shuffling, `global_batch = 256`, `EMA = 0.999`, `amp_bf16`, seed `0`.*

| Role | Reader name | Code ID | Learning-rate schedule & `beta2` |
| --- | --- | --- | --- |
| Stored baseline (`#566`) | **Cosine decay (`5e-4 → 5e-5`)** | `net84_bpe50k_endpad_shuffled` | `gidd_cosine`: `1,000`-step warmup → cosine decay `5e-4 → 5e-5` over `80` epochs (`beta2 = 0.98`) |
| Primary run (Arm 1) | **Early-stopped WSD cooldown (`5e-4 → 0`)** | `net84_bpe50k_endpad_wsd` | WSD: `1,000`-step warmup → constant `5e-4` trunk (`beta2 = 0.98`, cap `80` ep, early stop `patience = 3, threshold = 0.0`) → `15`-epoch `1 − √progress` cooldown to `0` (`beta2 = 0.99`) from best trunk checkpoint |

---

## 4. Tokenizer & model primary-source audit (`AGENTS.md`)

Identical to `#566` (`code/docs/net84-bpe-50k-phase-change.md` §4) and re-verified live on Apple M4 Pro MPS (`2026-12-06`):
- Tokenizer: `jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c` (`50,280` vocab / `50,368` rows, `chat_template = None`, no `<think>` reasoning tokens, `[SEP]`/`[EOS] = 50282`, `[MASK] = 50284`, `padding_idx = None`).
- Exact sequence length across all `218,423` rows: `min = 191`, `mean = 228.21 ± 8.17`, `p99 = 245`, `max = 258`, `0 / 218,423` exceeding `MAX_SEQ_LEN = 272`, `mean_eos_share = 16.1%`.
- WSD cooldown continuation mechanics (`code/scripts/net84_bpe_train.py`): during the trunk phase, every new best validation epoch snapshots raw model weights, EMA weights, and live AdamW moments (`{run_name}_trunk_best_state.pt`). When early stopping fires (or epoch `80` is reached), the trainer restores that exact best trunk state (not a post-plateau degraded epoch), updates AdamW `beta2` from `0.98 → 0.99`, keeps EMA continuous at `0.999`, and runs `15` full epochs of `lr_schedule84.make_lr_at('wsd_sqrt', peak_lr=5e-4, min_lr=0.0, warmup_steps=0)` (`5e-4 × (1 − √progress)`).

---

## 5. Noise floor & compute budget (`build-experiment` Step 3)

- **Sampling noise floor:** At `n = 64` teams per decoding mode, binomial standard error is `≤ 6.25 pp` (Wilson 95% CI width `±12 pp` at `p = 0.50`). Separating a `≥ 20–30 pp` jump toward Gate A (`≥ 50%`) from `#566`'s `20.3%` unguided `standard_conf` baseline is `> 3–4 SD` above sampling noise; smaller differences (`< 10 pp`) remain directional/exploratory under single training seed `0`.
- **Compute budget (Google Colab L4, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--auto-batch --target-vram-frac 0.85`):**
  - Measured on `#566` Stage 2 (`net84_bpe50k_endpad_shuffled`): `~11.1 min/epoch` on NVIDIA L4 (`micro_batch = 128`, `val_batch = 128`, `legality_batch = 64`, `78.8–91.1%` VRAM).
  - Worst-case total (full `80`-epoch trunk + `15`-epoch cooldown = `95` epochs): `~17.6 hours` (`~35–40` Colab compute units out of `1,283.57` available balance). If early stopping triggers earlier (e.g., epoch `40–60`), total runtime is `~10–14 hours`.
  - Post-training `272`-pass decoding-order + temperature audit runs on the same warm Colab L4 GPU (`~5–10 min`) before stopping the VM.

---

## 6. Local Mac MPS preflight & smoke-decode receipts (`build-experiment` Step 2)

Executed on Apple M4 Pro MPS (`2026-12-06`, saved in `~/vgc-data/net84_bpe_572/preflight/preflight_net84_bpe50k_endpad_shuffled.json`):

| Probe | Result | Key measurements |
| --- | --- | --- |
| **Separation** | **PASS** | `0` overlaps across `214,055` train / `3,344` clean val / `1,024` `nats_check` excluded; SHA-256 `91908441...` & `5a0878ed...` |
| **Coverage** | **PASS** | `218,423 / 218,423` rows fit `MAX_SEQ_LEN = 272` (`min = 191, mean = 228.21, max = 258, 0` dropped, `mean_eos_share = 16.1%`) |
| **Round trip** | **PASS** | `20/20` real + empty-move teams bit-for-bit BPE encode/decode/parse legal in pinned Showdown `validator-913da36` |
| **Ordering bias** | **PASS** | `species_pair_asc_share = 0.496` train / `0.497` val; `moves_pair_asc_share = 0.500` train / `0.499` val; `0` misplaced empty moves |
| **Sparse tied head** | **PASS** | `tied_weights = True`, `max_abs_diff = 0.0` vs. dense logits |
| **Val batch invariance** | **PASS** | `val_b8 = 10.5037208` vs `val_b16 = 10.5037205` (`abs_diff = 3.37e-7`) |
| **Training smoke** | **PASS** | `init_unweighted_ce = 10.8203` (vs `ln(50368) = 10.8271`) → `4.4692` after `40` steps |
| **Condition (`w`)** | **PASS** | `max_hidden_diff_w01_vs_w09 = 0.044959` |
| **Eye-read smoke decodes (3 prompts)** | **PASS** | `ask = 0.33, 0.53, None`: `mask_count = 0` on all 3; `[SEP]` emitted `4, 3, 4` times; pipe delimiters `|`, newlines `\n`, Stat Point `0`, and Pokémon BPE fragments (`Adam`, `archil`) emerging |
| **Ceiling / Controls / Invariance (battle)** | Skipped | Pre-Gate-A legality & diversity evaluation; battle probes run only if Gate A passes and graduates to Stages 4–5 |
| **Unit tests (`code/scripts/test_net84_bpe.py`)** | **PASS** | `14/14` passing (including early-stop-triggered WSD cooldown from best trunk checkpoint, `beta2 = 0.98 → 0.99`, exact `1 − √progress` LR curve, 4-segment resume parity across trunk→cooldown boundary, `random_order` batch invariance, and Gate A checks) |
| **Local MPS WSD trunk→cooldown CLI smoke** | **PASS** | `2`-epoch `wsd_constant` trunk (`lr = 5.00e-04, beta2 = 0.98`) → resumed cleanly across exact trunk→cooldown boundary (`phase=cooldown, cd_ep=0`) → `2`-epoch `wsd_sqrt` cooldown (`lr = 1.94e-04 → 3.23e-05, beta2 = 0.99`): monotonic `val_loss` `9.3628 → 8.7292 → 8.3010 → 8.1225` (`stop_reason = wsd_cooldown_complete`, saved in `~/vgc-data/net84_bpe_572/preflight/wsd_smoke/net84_bpe50k_endpad_wsd_smoke.json`) |
| **Colab L4 CUDA preflight & VRAM auto-tune** | **PASS** | NVIDIA L4 (`amp_bf16 = True`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--target-vram-frac 0.85`): `8/8` probes passed (`val_batch_invariance = 0.0`, `sparse_head_parity = 0.0`, `init_ce = 10.8203 → 4.4692`), tuned `micro_batch = 128` (`76.6%` est.), `val_batch = 128` (`73.0%`), `legality_batch = 64` (`62.8%`); saved in `~/vgc-data/net84_bpe_572/cuda_preflight_net84_bpe50k_endpad_shuffled.json` |
| **Live Colab L4 Epoch 1 verification** | **RUNNING** | Session `net84_bpe572_wsd` (detached supervisor PID `1083`), [W&B run `0265e02i`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/0265e02i): Epoch `1` finished in `11.12 min` (`98–100%` GPU util, peak VRAM **`81.4%`** = `16,075.9 MiB` alloc / `18,370.0 MiB` reserved), `train_loss = 4.3270`, `val_loss = 1.6519` (`val_content_ce = 2.3006`, `val_eos_ce = 0.0160`), `lr = 4.18e-4`, `beta2 = 0.98`, `17/17` `rule_shares` logged |
