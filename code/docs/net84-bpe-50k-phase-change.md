# Pre-registration: BPE 50,280-token language vocabulary on the Net84 backbone (#566)

Parent map: [Pretrained Ettin text encoder as a masked diffusion model: does scaling 17M to 150M beat the 84-field from-scratch discrete diffusion baseline? (#499)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/499)
Ticket: [Test BPE 50,280-token language vocabulary on the Net84 backbone: does atomic tokenization cause the epoch-33 phase change? (#566)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/566)
Status: **Completed (Confirmatory)** — plan, compact serialization, arms, and decision rule locked with owner on 2026-12-04; optional atomic Stage 3 (`net84_atomic_onehead_shuffled`) dropped per owner decision on 2026-12-05; Stage 1 and Stage 2 both completed 80/80 epochs on 2026-12-05.

---

## 1. Prior-work & literature check (`build-experiment` Step 1)

- **Project docs (`code/docs/`):**
  - `code/docs/foul-play-ridge-84-fields.md` established the stored reference (`foul_play_ridge_214k_gidd_lr_no_table_loss`): 6-layer `Net84` (`4.90M` non-vocab params, `84` atomic fields, `6` typed heads, sorted moves) hits a sharp unconstrained legality phase transition at **epoch 33** (`val_loss` drops from `1.8547` at ep 30 to `1.3801` at ep 33 and `1.1840` at ep 80; guided unconstrained legality jumps from `0.0%` at ep 30 to `29.7%` at ep 33, `57.8%` at ep 35, and `81.2%` at ep 80).
  - `code/docs/ettin-encoder-diffusion.md` (`#499` / `#504`) and `#559` showed that `jhu-clsp/ettin-encoder-17m` (`3.97M` non-vocab params, `50,280`-token Byte-Pair Encoding (BPE), `644`-token per-field-`[PAD]` JSON canvas) exhibits **no developmental phase transition** through 80 epochs (`26.2%` pretrained, `18.0%` random-init at `128` passes; smooth power-law crawl even with all-global attention + `50/20/30` span masking + WSD constant LR on `#559`).
  - No prior experiment in `code/docs/` tests Ettin's `50,280`-token BPE vocabulary on the exact `Net84` transformer backbone (`d = 256, nhead = 8, FFN = 1024`) with standard MDLM/LLaDA end-only `[EOS]` padding, nor isolates move-order shuffling on atomic `Net84`.
- **External literature:** Standard masked diffusion language models (MDLM, Sahoo et al., NeurIPS 2024; LLaDA, Nie et al., 2025) use fixed-length end-padded sequences with `[EOS]` masked under the same linear `1 - alpha(t) = t` schedule (LLaDA Eq. 3) rather than per-field mid-sequence `[PAD]` spans. No external study tests atomic vs. 50k BPE tokenization on an identical transformer body for structured constraint phase transitions.

---

## 2. Experiment contract

| Row | Contract |
| --- | --- |
| **Claim** | Holding the `214k` Foul Play ridge dataset and the 6-layer `Net84` transformer backbone (`d = 256`, `8` heads, `FFN = 1024`, `~4.9M` non-vocab parameters) fixed, replacing atomic 1-token-per-field 6-head tokenization with Ettin's `50,280`-token BPE vocabulary, 1 shared tied output head, and standard end-only `[SEP]`/`[EOS]` padding directly tests whether atomic tokenization causes the epoch-33 unconstrained legality phase transition. **Refutation / decision rule:** (1) If the sharp legality jump (`>= +25 pp` over `<= 8` epochs alongside a validation-loss inflection) persists on **BPE 50,280-vocab, 1 tied head, end-padded `[EOS]`**, BPE 50k tokenization + end-only padding is *not* what blocked Ettin 17M (pointing instead to Ettin 17M's narrower `FFN = 384` / `4`-head geometry or the `644`-token per-field-`[PAD]` JSON scaffold); (2) if it persists on **Atomic 84-field, 6 typed heads, shuffled moves** (`net84_atomic_shuffled_moves`) but disappears on **BPE 50,280-vocab, 1 tied head, end-padded `[EOS]`** (`net84_bpe50k_endpad_shuffled`), tokenization and/or the 1-head `50k` vocabulary causes the phase-change gap at `~5M` non-vocab scale (triggering optional Stage 3 **Atomic union-vocab, 1 tied head, shuffled moves** to separate 1 head vs. 6 heads from multi-token BPE); (3) if it already disappears on Stage 1, move-order shuffling alone pushes the transition threshold past `4.9M` params / `80` epochs. **Scope:** Training dynamics, deterministic fixed-`t` validation loss, and unconstrained (`tables = False`) blank-canvas first-try legality, rule-breaking curves, copy share, and effective species diversity (no Showdown battle scoring in this diagnostic). |
| **Fields** | All `84` team fields are generated from a fully masked blank canvas (`6` Pokémon × `(species, ability, item, 4 moves, Stat Alignment, 6 Stat Points)`). **Zero** fields are copied; `IVs = 31` and `Level = 50` are fixed by Regulation M-B rules (`mask_paste.team_paste`). No Stat Alignment repair or legal construction tables are used during generation (`tables = False`, `repair = False`). |
| **Vocabulary** | **Stage 1 (`net84_atomic_shuffled_moves`):** Regulation M-B atomic vocabulary (`code/data/regmb-vocabulary.json`: `347` species, `200` abilities, `149` items, `497` moves, `26` natures, `33` Stat Points `0..32`, plus `[MASK]`). **Stage 2 (`net84_bpe50k_endpad_shuffled`):** Ettin's native `50,280`-token BPE vocabulary (`jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c`, `50,368` embedding rows, `[MASK] = 50284`, `[SEP]`/`[EOS] = 50282`, `padding_idx = None`), table-free. **Stage 3 (optional, `net84_atomic_onehead_shuffled`):** Shared union of all Regulation M-B atomic values (`1,253` tokens including `[MASK] = 0`). |
| **Training teams** | `lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`): `214,055` training rows (wrong Mega Stones already filtered) and `3,344` clean validation rows (`4,368` raw validation rows minus the `1,024` pinned `nats_check_1024.npz` held-out teams, `sha256: 5a0878ed971b0604bc50856c40296d54f3c0dfa780f89913a87d90e2816f0231`). Zero overlap across train, clean validation, and `nats_check_1024`. |
| **Scorer** | Pinned Pokémon Showdown TeamValidator (`validator-913da36`, format `gen9championsvgc2026regmb`) plus the 17-rule `inplace_prompt_grid.RULES` audit (`code/scripts/inplace_prompt_grid.py`), `copied_share` against canonical training keys (`slot`- and `move`-order invariant), and `effective_species = exp(H)`. No battle scorer is used in this phase-change diagnostic. |
| **Search region** | Blank-canvas generation (`all 6 Pokémon masked`): `64` guided teams (`ask = 0.53, g = 2.0, T = 1.0`) and `64` unguided teams (`ask = n/a, g = 1.0, T = 1.0`) per epoch, `tables = False`, `repair = False`, exact confidence-order decoding at `1` token/pass (`84` passes for atomic arms, `272` passes for Stage 2 BPE), batch-size-invariant per-team Gumbel seeds (`12345..12408` guided, `22345..22408` unguided). |
| **Settings** | **Scientific (varied one at a time across stages):** Move-slot shuffling (Ref → Stage 1); atomic 6-head → 50,280-token BPE 1-head with end-only `[SEP]`/`[EOS]` padding + RoPE (Stage 1 → Stage 2); optional atomic 1-head union vocab (Stage 3). **Nuisance (auto-tuned on CUDA without altering optimization semantics):** `micro_batch` (exact divisor of `global_batch = 256`), `val_batch`, `legality_batch` targeting ~80% / ceiling `85%` VRAM (`AGENTS.md`). **Fixed across all arms:** 6-layer `Net84` body (`d = 256, nhead = 8, FFN = 1024, Pre-LN, GELU, dropout = 0.1`, explicit continuous `t` and Fourier `w` conditioning), linear `1 - alpha(t) = t` masking, `1 / (t + 1e-6)` table-free ELBO, `±1/48` uniform label noise, `15%` ask dropout, GIDD cosine LR (`5e-4 -> 5e-5`, `1,000` warmup steps), fused AdamW (`betas = (0.9, 0.98), wd = 0.01, grad_clip = 1.0`), `EMA = 0.999`, `bfloat16` autocast on CUDA, `global_batch = 256`, early stopping (`patience = 3, threshold = 0, cap = 80`), seed `0`. |
| **Plan** | **Primary measures:** Presence/absence, onset epoch, and magnitude of the unconstrained blank-canvas first-try legality phase transition (both guided `ask = 0.53, g = 2.0` and unguided `ask = n/a, g = 1.0` at `1` token/pass), paired with deterministic 8-stratum validation loss, per-rule violation curves (`rule_shares`), `copied_share`, and `effective_species`. **Smallest effect worth acting on:** A sharp developmental legality jump of `>= +25 pp` (SE `<= 6.2 pp` at `n = 64` teams per epoch, so a `>= 25 pp` transition is `> 4 SD` above sampling noise) accompanied by a validation-loss inflection. **Stopping rule:** Early stopping on deterministic 8-stratum fixed-`t` validation loss (`patience = 3`, `threshold = 0.0`, `cap = 80` epochs). **Staged execution:** Run Stage 1 first, then Stage 2, and Stage 3 only if Stage 2 loses the phase transition while Stage 1 preserves it. |

---

## 3. Arms (`name-experiments`)

Shared by all arms: From-scratch 6-layer `Net84` body (`d = 256, 8 heads, FFN = 1024, ~4.9M non-vocab`), `214,055` train / `3,344` clean val rows, linear `1 - alpha(t) = t` table-free ELBO, GIDD cosine `5e-4 -> 5e-5`, `global_batch = 256`, `EMA = 0.999`, seed `0`, early stopping `patience = 3, cap = 80`.

| Stage | Reader name | Code ID | Non-vocab / Total params | Sequence & head | Shuffling |
| --- | --- | --- | --- | --- | --- |
| Reference (stored) | **Atomic 84-field, 6 typed heads, sorted moves** | `net84_atomic_sorted_moves` | `4.90M` / `5.54M` | `84` atomic fields, `6` typed heads | Pokémon slots only |
| Stage 1 (control) | **Atomic 84-field, 6 typed heads, shuffled moves** | `net84_atomic_shuffled_moves` | `4,897,536` / `5,542,633` | `84` atomic fields, `6` typed heads | Pokémon slots + non-empty moves |
| Stage 2 (primary) | **BPE 50,280-vocab, 1 tied head, end-padded `[EOS]`** | `net84_bpe50k_endpad_shuffled` | `4,876,032` / `17,820,608` | `272` BPE tokens (end-only `[SEP]`/`[EOS]`), RoPE, `1` tied `50,368`-way head | Pokémon slots + non-empty moves |
| Stage 3 (optional) | **Atomic union-vocab, 1 tied head, shuffled moves** | `net84_atomic_onehead_shuffled` | `4,897,536` / `5,219,557` | `84` atomic fields, `1` tied `1,253`-way union head | Pokémon slots + non-empty moves |

---

## 4. Tokenizer audit & compact end-padded BPE format (`AGENTS.md` #1–#3)

1. **Tokenizer & model card inspection (`jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c`):**
   - Base MLM BPE tokenizer (`vocab_size = 50,280`, `len(tokenizer) = 50,368` padded rows).
   - `chat_template = None`; no `<think>` reasoning tokens; `eos_token = None`, `bos_token = None`.
   - Native special tokens: `[UNK] = 50280`, `[CLS] = 50281`, `[SEP] = 50282`, `[PAD] = 50283`, `[MASK] = 50284`.
   - Because ModernBERT/Ettin defines `[SEP]` (`50282`) as its native sequence terminator (`eos_token` is `None`), Stage 2 uses `[SEP]` (`50282`, alias `[EOS]`) as the end-only padding token with `Embedding(50368, 256, padding_idx=None)` so trailing `[SEP]` tokens receive symmetric embeddings and gradients under the linear `1 - alpha(t) = t` masking schedule.
2. **Compact delimited serialization (`code/scripts/net84_bpe_data.py`):**
   - Six newline-separated (`\n`) Pokémon lines, each with nine pipe-delimited (`|`) fields:
     ```text
     Species|Ability|Item|Move1|Move2|Move3|Move4|Nature|hp atk def spa spd spe
     ```
   - Empty item, move, or nature fields serialize as `None` (1 BPE token `['None']`; unlike `-` which merges with `|` into `['|-']`, `None` has zero BPE boundary merges).
   - Audited across **all 347 species, 200 abilities, 149 items, 497 moves, 26 natures, and 33 Stat Points (`0..32`)**: **zero** delimiter collisions and **zero** BPE boundary merges across `|` or `\n`. Fast pre-tokenized assembly matches `tokenizer(text, add_special_tokens=False)` bit-for-bit (`0` mismatches on `497` edge/longest/empty-move rows).
   - **Exact token-length distribution across all `218,423` rows** (`214,055` train + `3,344` clean val + `1,024` `nats_check`):
     - `min = 191`, `p1 = 210`, `p5 = 214`, `p25 = 222`, `p50 = 229`, `mean = 228.21 ± 8.17`, `p75 = 235`, `p90 = 239`, `p99 = 245`, `p99.9 = 249`, `max = 258`.
   - **`MAX_SEQ_LEN = 272`** (multiple of 8): fits **100.00%** (`218,423 / 218,423`, `0` dropped teams) with `14..81` trailing `[SEP]` tokens per team (`mean_eos_share = 16.1%`, `2.37x` shorter than Ettin's `644`-token per-field-`[PAD]` JSON canvas).

---

## 5. Noise floor & budget (`build-experiment` Step 3)

- **Sampling noise floor per epoch:** At `n = 64` blank-canvas teams per mode (guided and unguided), the binomial standard error on legality share is `sqrt(p(1-p)/64) <= 0.0625` (`±6.25 pp`). Detecting the `~60–80 pp` epoch-33 phase transition (e.g., `0% -> 80%`) has signal-to-noise ratio `> 10 SD`; even a `>= 25 pp` jump is `> 4 SD`.
- **Single training seed (`seed = 0`):** This diagnostic uses one training seed per arm (matching `#499` / `#504` / `#559`) because the target effect is a qualitative developmental phase transition (`+25–80 pp` legality inflection), not a `1–2 pp` win-rate delta. Small quantitative shifts (`< 10 pp`) without a phase transition will be treated as exploratory.
- **Compute budget (Google Colab L4, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--target-vram-frac 0.85`):**
  - Stage 1 (`net84_atomic_shuffled_moves`, `5.54M` params, `L = 84`, `global_batch = 256`): `~15–25 min` for up to 80 epochs.
  - Stage 2 (`net84_bpe50k_endpad_shuffled`, `17.82M` params, `L = 272`, `global_batch = 256`, sparse masked logits): `~60–110 min` for up to 80 epochs.

---

## 6. Local preflight & eye-read smoke decode receipts (`build-experiment` Step 2)

Executed on Apple M4 Pro MPS (`2026-12-04`) against the real `lossdata84_foul_play_ridge_214k.npz` and pinned Showdown validator `validator-913da36` (saved in `~/vgc-data/net84_bpe_566/preflight/`):

| Probe | Stage 1 (`net84_atomic_shuffled_moves`) | Stage 2 (`net84_bpe50k_endpad_shuffled`) |
| --- | --- | --- |
| **Separation** | **PASS** (`0` train/val/nats overlaps; `214,055` train / `3,344` clean val / `1,024` nats excluded) | **PASS** (`0` overlaps; identical split & SHA-256) |
| **Coverage** | **PASS** (`217,399` rows, `0` dropped, `L = 84`) | **PASS** (`218,423` rows, `0` exceeding `272`, `max = 258`, `mean_eos_share = 16.1%`) |
| **Round trip** | **PASS** (`20/20` real + empty-move teams legal in Showdown) | **PASS** (`20/20` bit-for-bit BPE encode/decode/parse legal in Showdown) |
| **Ordering bias** | **PASS** (shuffled train & deterministic val clear all species/move order bounds) | **PASS** (identical shuffling pipeline) |
| **Sparse tied head** | Skipped (`6` typed heads) | **PASS** (`tied_weights = True`, `max_abs_diff = 0.0` vs dense logits) |
| **Val batch invariance** | **PASS** (`abs_diff = 4.54e-08`, `val_batch = 8` vs `16`) | **PASS** (`abs_diff = 3.37e-07`, `val_batch = 8` vs `16`) |
| **Training smoke** | **PASS** (init CE `4.7959` → `2.3491` after 40 steps on 8 teams) | **PASS** (init CE `10.8203` vs theoretical `ln(50368) = 10.8271` → `4.4692` after 40 steps) |
| **Condition (`w`)** | **PASS** (`max_hidden_diff = 5.8066` between `w = 0.1` and `w = 0.9`) | **PASS** (`max_hidden_diff = 0.0450` between `w = 0.1` and `w = 0.9`) |
| **Eye-read smoke decodes (3 prompts)** | **PASS** (`mask_count = 0`, valid Reg M-B fields decoded cleanly across `ask = 0.33, 0.53, None`) | **PASS** (`mask_count = 0`, `[SEP]` emitted `3–4` times per sample, pipe/newline structure & Pokémon BPE fragments emerging after 40 steps) |
| **Ceiling / Controls / Invariance (battle)** | Skipped: diagnostic measures training-time legality phase transition, not Showdown battles. | Skipped: diagnostic measures training-time legality phase transition, not Showdown battles. |
| **Unit tests (`code/scripts/test_net84_bpe.py`)** | **PASS** (`9/9` tests passing, including bit-for-bit resume parity) | **PASS** (`9/9` tests passing) |

CUDA `amp_bf16` + VRAM auto-tune preflight (`--target-vram-frac 0.85`) ran on NVIDIA L4 before training and wrote its receipts alongside the runs.

---

## 7. Final Reconciled Results (`run-experiment` Step 4)

### Verdict: **Tokenization eliminates the epoch-33 phase change**

Holding the `214,055`-team training split, `3,344`-team clean validation split, 6-layer `Net84` transformer body (`d = 256, 8 heads, FFN = 1024, ~4.9M` non-vocab params), linear `1 - alpha(t) = t` ELBO, GIDD cosine schedule (`5e-4 -> 5e-5`), `global_batch = 256`, `EMA = 0.999`, and `seed = 0` fixed across 80 epochs:

1. **Move-order shuffling preserves the sharp phase transition on atomic `Net84`** (**Atomic 84-field, 6 typed heads, shuffled moves**, `net84_atomic_shuffled_moves`, [W&B `9hpdrg1b`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/9hpdrg1b)):
   - Onset shifted by **+5 epochs** relative to the stored sorted-moves reference (epoch 33 → **epoch 38**).
   - Validation loss plunged **`-0.3042`** in a single epoch (`1.9573` at ep 37 → `1.6531` at ep 38 → `1.5651` at ep 39 → `1.4077` at ep 80).
   - Unconstrained first-try legality (`1` token/pass confidence-order, `tables = False`, `repair = False`, `n = 64`, `0.0%` exact training copies) exploded from **`0.0%` (ep 1–37) → `79.7%` (ep 38) → `98.4%` (ep 39) → `100.0%` (ep 45–80)** guided (`ask = 0.53, g = 2.0`), and **`0.0%` (ep 1–37) → `45.3%` (ep 38) → `68.8%` (ep 39) → `100.0%` (ep 45–80)** unguided (`ask = n/a, g = 1.0`).
   - Note on apples-to-apples sampler comparison vs. the stored sorted-moves reference (`81.2%` at ep 80): the stored reference (`code/src/epoch_legality.py`) evaluated per-epoch legality with species-first ordering (`tables = False`, Stat Alignment repair on), whereas Stage 1 and Stage 2 used `1`-token/pass confidence-order decoding (`repair = False`), which yields `100.0%` legality with narrow blank-canvas diversity (`effective_species = 6.1`). Both atomic arms exhibit the identical delayed validation-loss and legality cliff.
2. **Replacing atomic 6-head tokenization with Ettin's 50,280-token BPE vocabulary, 1 tied head, and end-only `[SEP]`/`[EOS]` padding eliminates the phase change** (**BPE 50,280-vocab, 1 tied head, end-padded `[EOS]`**, `net84_bpe50k_endpad_shuffled`, [W&B `uwoefloe`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/uwoefloe)):
   - **Zero developmental phase change through epoch 80:** validation loss fell smoothly and monotonically from `1.6607` (ep 1) → `0.5328` (ep 6) → `0.4727` (ep 15) → `0.4497` (ep 30) → `0.4300` (ep 80), with a maximum 1-epoch drop after epoch 10 of only **`-0.0055`** (ep 11) — **55×** smaller than Stage 1's `-0.3042` cliff at epoch 38.
   - **High early semantic legality (2× Ettin 17M's 80-epoch ceiling):** Guided legality ramped smoothly from `0.0%` (ep 1–3) → `10.9%` (ep 6) → `42.2%` (ep 10) → **`64.1%` peak (ep 19, `41/64`)**, then oscillated in `32.8%–62.5%` (`46.9%` at ep 80, `53.0%` ep 71–80 mean, `0.0%` exact training copies, `effective_species = 6.6–11.1`). Unguided legality peaked at **`34.4%` (ep 24)** before collapsing to **`4.7%` at ep 80** (`3.8%` ep 71–80 mean) even while validation loss kept falling every epoch.
3. **Optional atomic Stage 3 (`net84_atomic_onehead_shuffled`) dropped:** Per owner decision (2026-12-05, recorded on `#566` and `#499`), optional atomic Stage 3 and all further atomic `Net84` phase-shift research are dropped so future compute focuses exclusively on standard BPE diffusion models.

### Summary comparison table (80/80 epochs, `n = 64` teams/mode/epoch, `0.0%` exact copies across all arms)

| Arm | Code ID | Best / Final Val Loss | Max 1-ep Val Drop (ep > 10) | Phase Transition? | Guided Legal Peak / Ep 80 | Unguided Legal Peak / Ep 80 | Ep 80 Unreadable (g2 / g1) | Ep 80 Legal \| Parseable (g2 / g1) | Ep 80 `eff_sp` (g2 / g1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Atomic 84-field, 6 typed heads, sorted moves (reference)** | `net84_atomic_sorted_moves` | `1.1840` (ep 80) | `-0.3038` (ep 31) / `-0.1383` (ep 33) | **Yes (ep 33)** | `85.9%` (ep 57) / `81.2%` | — (not logged) | `0.0%` / — | `81.2%` / — | — |
| **Atomic 84-field, 6 typed heads, shuffled moves** | `net84_atomic_shuffled_moves` | `1.4077` (ep 80) | **`-0.3042` (ep 38)** | **Yes (ep 38, +5 ep)** | `100.0%` (ep 43) / **`100.0%`** | `100.0%` (ep 43) / **`100.0%`** | `0.0%` / `0.0%` | `100.0%` / `100.0%` | `6.1` / `6.1` |
| **BPE 50,280-vocab, 1 tied head, end-padded `[EOS]`** | `net84_bpe50k_endpad_shuffled` | `0.4300` (ep 80) | `-0.0055` (ep 11) | **No (smooth)** | `64.1%` (ep 19) / **`46.9%`** | `34.4%` (ep 24) / **`4.7%`** | `43.8%` / `92.2%` | **`83.3%`** (`30/36`) / `60.0%` (`3/5`) | `6.6` / `10.4` |

*(Validation ELBO magnitudes are not comparable across different tokenizers/vocabularies; compare trajectory shape within each arm.)*

---

## 8. Rule-Breaking Curves & the `[EOS]` Truncation Mechanism (`AGENTS.md`)

Interactive ECharts figures (`echarts@6.1.0`, `code/src/echarts_chart.py`, verified light/dark in headless Chrome via `verify-figure-pages`):
- [artifacts/net84-bpe-50k-phase-change-566/phase-change-legality.html](../../artifacts/net84-bpe-50k-phase-change-566/phase-change-legality.html) — Unconstrained first-try legality across Reference, Stage 1, and Stage 2.
- [artifacts/net84-bpe-50k-phase-change-566/phase-change-loss.html](../../artifacts/net84-bpe-50k-phase-change-566/phase-change-loss.html) — Dual-axis validation ELBO showing atomic cliffs vs. smooth BPE decay.
- [artifacts/net84-bpe-50k-phase-change-566/phase-change-eos-truncation.html](../../artifacts/net84-bpe-50k-phase-change-566/phase-change-eos-truncation.html) — Stage 2 parseable-conditional legality vs. mean first `[EOS]` position.
- [artifacts/net84-bpe-50k-phase-change-566/rules-net84_atomic_shuffled_moves.html](../../artifacts/net84-bpe-50k-phase-change-566/rules-net84_atomic_shuffled_moves.html) — Stage 1 per-rule violation curves over epochs 1–80.
- [artifacts/net84-bpe-50k-phase-change-566/rules-net84_bpe50k_endpad_shuffled.html](../../artifacts/net84-bpe-50k-phase-change-566/rules-net84_bpe50k_endpad_shuffled.html) — Stage 2 per-rule violation curves over epochs 1–80.

### Rule-by-rule trajectories (guided `ask = 0.53, g = 2.0`)

- **Stage 1 (`net84_atomic_shuffled_moves`):** Every constraint stayed pinned near `100%` through epoch 32 (`Stat Points > 66 = 96.9%`, `ability = 100.0%`, `illegal move = 100.0%`, `duplicate move = 98.4%`, `wrong Mega Stone = 98.4%`), then snapped simultaneously at epochs 35–39 (`Stat Points > 66` hit `0.0%` at ep 35; `ability` `0.0%` and `illegal move` `4.7%` at ep 38; every rule `0.0%` from ep 45–80).
- **Stage 2 (`net84_bpe50k_endpad_shuffled`):** Semantic Pokémon constraints dropped smoothly and early without any cliff — by epoch 19 (and unchanged through epoch 80), among parseable guided teams:
  - `Stat Points over 66`: **`0.0%`** (solved from ep 11 onward, vs. Ettin 17M's `~12–13%` error rate on `#504`/`#559`).
  - `move the species can't learn`, `ability the species can't have`, `same move twice`, `Species Clause`, `Item Clause`: all **`0.0%`** at ep 19 and ep 80.
  - Remaining semantic error on parseable guided teams: `16.7%` (`6/36` teams) `not a Reg M-B species` / `wrong Mega Stone` (BPE subword clipping).
  - **Dominant failure mode: `does not parse as a team` (`26.6%` at ep 19 → `43.8%` at ep 80 guided; `20.3%` at ep 6 → `92.2%` at ep 80 unguided).**

### Why BPE 50k legality drifted downward while validation loss kept falling

Our pre-registered `[EOS]` commit-rank diagnostics (`summarize_eos_diagnostics`) and decoded sample previews pinpoint the exact mechanism:

1. **Trailing `[SEP]`/`[EOS]` tokens commit first under confidence-order decoding:** Across all 80 epochs, `[EOS]` tokens commit in the **first 8–12% of passes** (guided, normalized rank `0.08–0.12` vs. content `0.56–0.58`) and **first 15–24% of passes** (unguided, `0.15–0.24` vs. content `0.60–0.66`), because end-padding positions have the sharpest token marginals.
2. **Inward `[EOS]` boundary creep truncates teams before 6 Pokémon fit:**
   - **Guided (`g = 2.0`):** `mean_first_eos_pos` stays near `230–236` tokens (vs. dataset mean `228.2 ± 8.2`), frequently cutting off the final 1–3 tokens of Pokémon #6 (e.g., `Whimsicott|...|2 0 0 32 0[SEP]` — missing only the final Speed Stat Point integer; at ep 80, `18/64` failed with `expected N Stat Point integers` and `10/64` with `expected N pipe-delimited fields`). Among the `36/64` teams that escaped tail clipping, **`30/36 = 83.3%`** were 100% Showdown-legal.
   - **Unguided (`g = 1.0`):** `mean_first_eos_pos` collapsed from `211.9` (ep 6) → `206.1` (ep 24) → `173.7` (ep 38) → **`177.2` (ep 80)** — **51 tokens shorter** than a 6-Pokémon team! At ep 80, `59/64` (`92.2%`) unguided teams truncated to fewer than 6 Pokémon lines (`expected N Pokémon lines, got N`), whereas `3/5` (`60.0%`) of the un-truncated teams were Showdown-legal.

---

## 9. Execution Deviations, Compute & VRAM Telemetry

1. **Compute platform split (documented deviation from single-Colab plan):**
   - **Stage 1 (`net84_atomic_shuffled_moves`)** ran 80/80 epochs on **Modal NVIDIA L4** (`ap-N0UgMhTHkNVqYFnqD0otNM`, `99.9 min`, `micro_batch = 256`, `val_batch = 512`, `legality_batch = 64`, `amp_bf16`, actual peak VRAM `1,644 MiB / 22,614 MiB = 7.3%`, capped by `micro_batch == global_batch = 256` on the small 5.5M model).
   - **Stage 2 (`net84_bpe50k_endpad_shuffled`)** ran epochs `1–6` on **Modal NVIDIA L4** (`67.1 min`) and resumed seamlessly from its exact resume checkpoint (`_resume.pt`, bit-for-bit verified by unit test) on **Google Colab NVIDIA L4** (`session net84_bpe566_s2`, epochs `7–80`, total `891.0 min` across both platforms, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `micro_batch = 128`, `val_batch = 128`, `legality_batch = 64`, `amp_bf16`, actual peak VRAM `16,076 MiB` allocated / `17,810–20,550 MiB` reserved = **`78.8–91.1%` VRAM**).
2. **Sampler memory & supervisor fixes during execution (zero change to model/loss math):**
   - Freed intermediate CFG sampling logits in-place in `sample_single_head_confidence` and matched `_probe_leg` to peak CFG+Gumbel+softmax VRAM (`9b1c5359`).
   - Fixed `colab_net84_bpe_supervisor.py` to use `colab new`, fallback `--gpu A100,L4`, and recursive `rglob('offline-run-*')` so Colab offline `.wandb` logs synced automatically every epoch to `uwoefloe` (`a98980cc`, `aab83d5b`, `26689741`).
3. **Optional Stage 3 dropped:** Removed from execution scope per owner decision on 2026-12-05 (`#566`, `#499`).

---

## 10. Actionable Takeaways for Standard BPE Diffusion (`#499` / `#505`)

1. **The epoch-33 legality cliff is specific to atomic 84-field tokenization** (still present on shuffled-move atomic `Net84` at epoch 38, completely absent on the identical `Net84` transformer body trained with Ettin's 50,280-token BPE vocabulary). Future research under `#499` / `#505` should not expect or chase an atomic-style grokking cliff on standard BPE diffusion models.
2. **Backbone geometry & compact length mattered enormously for semantic Pokémon learning:** From-scratch `Net84` + BPE (`4.88M` non-vocab, `FFN = 1024`, `8` heads, `L = 272`) hit `64.1%` peak guided legality (`83.3%` legal given parseable at ep 80, `0.0%` `Stat Points > 66`, `0.0%` illegal moves/abilities/clauses) — more than **2×** Pretrained Ettin 17M's `26.2%` ceiling (`3.97M` non-vocab, narrower `FFN = 384`, `4` heads, `L = 644`), strongly reinforcing `#505` scaling to wider backbones (`Ettin 68M` / `150M`).
3. **Avoid unconstrained confidence-order `[EOS]` end-padding on variable-length structured text:** End-only `[EOS]` padding causes `[EOS]` tokens to commit first and creep inward, silently destroying unguided legality (`34.4% → 4.7%`) while validation loss improves. Keep fixed-width structured scaffolds (as in `#499` / `#505`) or enforce content-before-`[EOS]` commit scheduling if variable-length end-padding is ever tested again.
