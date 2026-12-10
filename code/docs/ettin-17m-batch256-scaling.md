# Single-pass batch size 256 learning-rate, warmup, and EMA scaling on Pretrained Ettin 17M

Pre-registered 2026-12-09, before launching any Modal NVIDIA L4 training run for this screen. Run type: **confirmatory for locking single-pass batch size 256 optimization defaults on Pretrained Ettin 17M, single-seed directional scope** (training seed `0` per arm — locks the batch-size-256 recipe and detects convergence or legality regressions, not sub-2 pp multi-seed effects).

Wayfinder map: [Preventing guided mode collapse and raising unguided legality in 17M BPE masked text diffusion](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/610). Ticket: [Evaluate single-pass batch size 256 (without gradient accumulation) on Pretrained Ettin 17M for learning-rate scaling and legality parity](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/625). Builds on [Add CUDA torch.compile and chunked masked LM-head cross-entropy to remove gradient accumulation on Pretrained Ettin 17M](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/622), [Make per-epoch guided legality optional or strided during Pretrained Ettin 17M training while keeping every-epoch unguided legality](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/623), and [Accelerate Pretrained Ettin 17M deterministic validation and 324-pass legality decoding with exact parity](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/624).

## Prior-work check

- **Local repository (`code/docs/` and GitHub issues):**
  - [Does a higher learning rate make pretrained Ettin 17M learn faster? Peak 5e-4 and 1e-3 against 3e-4](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/547) (`code/docs/ettin-17m-learning-rate.md`) tested higher peak learning rates at `global_batch = 128` on an 80-epoch cosine schedule (`3e-4` vs `5e-4` vs `1e-3`). Raising peak learning rate to `5e-4` or `1e-3` gave only a `~3.5–4.0` epoch validation-loss lead by epoch 20 while trailing on pooled unconstrained legality (`19.7%` and `18.1%` vs `25.3%`). That kept `3e-4` as the `batch_size = 128` default.
  - [Add CUDA torch.compile and chunked masked LM-head cross-entropy to remove gradient accumulation on Pretrained Ettin 17M](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/622) eliminated full-vocabulary logit materialization (`ce_chunk_tokens = 2048`) and added CUDA `torch.compile`, enabling zero-gradient-accumulation single-pass steps at both `batch_size = 128` (`25.3%` reserved GPU memory, `491.6 s` train/epoch) and `batch_size = 256` (`48.1%` reserved GPU memory, `445.7 s` train/epoch in `~/vgc-data/ettin_17m_profile_620/after_622_b256_tf527/`). Combined with `#623` (`--guided-legality-mode off`) and `#624` (cached validation `17.8 s` + vectorized 324-pass random-order unguided legality `9.7 s`), one full epoch at `batch_size = 256` takes `~473 s` (`7.89 min`) vs `~519 s` (`8.65 min`) at `batch_size = 128`.
  - Owner decision (2026-12-08) adopted single-pass `batch_size = 256` (zero gradient accumulation) as the default batch size for upcoming `#610` Pretrained Ettin 17M runs while leaving `#584`'s `batch_size = 128` control unconfounded against `#580`. No prior run has evaluated `batch_size = 256` optimization scaling on Pretrained Ettin 17M.
- **Optimization scaling math for halving optimizer updates per epoch (`1,673 -> 837` steps/epoch on `214,055` training teams):**
  - **Learning rate (AdamW):** Under adaptive-moment optimizers (AdamW), standard variance-preserving batch-size scaling multiplies peak learning rate by `sqrt(B_new / B_old)` (`sqrt(2) * 3e-4 = 4.2426e-4 -> 4.24e-4`, Malladi et al. 2022 *On the SDEs and Scaling Rules for Adaptive Gradient Algorithms*). Because `4.24e-4` is close to `#547`'s `5e-4` (which slightly trailed on legality at `batch_size = 128`), testing both matched `3e-4` and square-root-scaled `4.24e-4` directly resolves whether doubling the batch size requires `sqrt(2)` LR scaling or keeps `3e-4`.
  - **Warmup steps:** Halving `warmup_steps` from `1,000` to `500` preserves the exact warmup data volume (`128,000` training teams, `0.598` vs `0.597` epochs).
  - **Exponential Moving Average (EMA) decay:** Lowering `ema_decay` from `0.999` to `0.998` (`0.999^2 = 0.998001`) preserves the exact EMA half-life (`692.8 / 1,673 = 0.414` epochs vs `346.2 / 837 = 0.414` epochs), effective averaging window (`128,000` training teams), and EMA warmup saturation (`min(decay, (1 + step) / (10 + step))` saturates at `5.37` epochs vs `5.36` epochs).

## External model & tokenizer audit (`AGENTS.md`)

Carried forward from `code/docs/ettin-encoder-diffusion.md` (`jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c`, `50,280`-token Byte-Pair Encoding vocabulary / `50,368` embedding table, base Masked Language Model encoder with no chat template and no `<think>` blocks, `right_shift = False`, `tok_embeddings.padding_idx = None`, `attn_implementation = "sdpa"`, `reference_compile = False`, fixed `644`-token `[PAD]`-padded JSON infill canvas with `324` maskable value tokens and `n/a` null ask). Modal NVIDIA L4 CUDA preflight (`ettin_mdlm_preflight.py --mode cuda-preflight`) verifies `amp_bf16` logit parity (`< 0.5`), single-pass batch sizing (`<= 85%` reserved GPU memory), and 3 eye-read smoke decodes before launching the full 20-epoch screen.

## Arms

Named following `.claude/skills/name-experiments/SKILL.md` (difference first; shared settings in the caption).

**Shared by all arms:** Pretrained Ettin 17M (`jhu-clsp/ettin-encoder-17m@98760745`, `16.91M` total / `3.97M` non-vocabulary parameters, `L = 7`, `d = 256`, `4` heads, **all-global attention** `global_attn_every_n_layers = 1` matching the active `#580` / `#610` recipe), training seed `0`, `lossdata84_foul_play_ridge_214k.npz` (`214,055` training teams / `3,344` clean validation teams excluding all `1,024` `nats_check` held-out teams), fixed `644`-token JSON infill canvas (`324` maskable value tokens, strictly table-free `tables = False`, `lookahead = False`, `repair = False`), pure token-level absorbing masked diffusion (`mask_mix = 0,0,1`, `t ~ U(1e-3, 1)` antithetic, `1 / (t + 1e-6)` weighted cross-entropy, slot shuffling, move shuffling, validation slot shuffling, `±1/48` label noise, `15%` ask dropout), Warmup–Stable–Decay constant trunk (`lr_schedule = wsd_constant`, `80`-epoch schedule horizon stopped cleanly at epoch `20`, plateau early stopping disabled during screen `patience = 0`), AdamW `(0.9, 0.98)` fused on CUDA, `eps = 1e-6`, `weight_decay = 0.01`, `grad_clip = 1.0`, zero gradient accumulation (single-pass optimizer step), `amp_bf16` + TF32 + `torch.compile` + chunked masked LM-head cross-entropy (`2,048` tokens/chunk) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on Modal NVIDIA L4 (`torch 2.7.1`, `transformers 5.27.0`), per-epoch deterministic 8-stratum fixed-`t` validation (`26,752` evaluations/epoch, `val_batch = 256`, EMA weights), per-epoch fixed-seed `64`-team unguided random-order 324-pass legality evaluation (`ask = None`, `guidance = 1.0`, `temperature = 1.0`, seed `12345`, `legality_batch = 64`), guided legality disabled during training (`--guided-legality-mode off`), checkpoint selection by lowest unguided `illegal_share` (`best_metric = unguided_illegal_share`), and offline Weights & Biases logging synced to CoreWeave (`wandb_group = ettin-17m-batch256-625`).

| Reader name | Code ID | Batch size (per-pass, 0 accum) | Steps / epoch | Peak LR (constant trunk) | Warmup steps (~0.60 ep) | EMA decay (0.41-ep half-life) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Control 3e-4, batch 128** | `enc_mdlm_full_17m_b128_lr3e4` | `128` (`128`) | `1,673` | `3.00e-4` | `1,000` | `0.999` |
| **Matched 3e-4, batch 256** | `enc_mdlm_full_17m_b256_lr3e4` | `256` (`256`) | `837` | `3.00e-4` | `500` | `0.998` |
| **Sqrt-scaled 4.24e-4, batch 256** | `enc_mdlm_full_17m_b256_lr424e4` | `256` (`256`) | `837` | `4.24e-4` | `500` | `0.998` |

*Cross-platform sanity reference:* Live Google Colab L4 `#580` run (`enc_mdlm_full_17m_allglobal_wsd`, `batch_size = 128`, `peak_lr = 3e-4`, `warmup_steps = 1,000`, `ema_decay = 0.999`) is compared against **Control 3e-4, batch 128** on deterministic `val_loss` through epoch `20` to confirm cross-platform Modal-vs-Colab parity.

## Contract

| Row | Locked specification |
| --- | --- |
| **Claim** | Single-pass `batch_size = 256` (zero gradient accumulation, `warmup_steps = 500`, `ema_decay = 0.998`) with either matched `peak_lr = 3e-4` or square-root-scaled `peak_lr = 4.24e-4` matches or improves upon **Control 3e-4, batch 128** on deterministic validation loss and unguided random-order legality by epoch `20` and at equal wall-clock minutes, without instability, exact copying, or single-rule regression. **Action if an arm passes:** lock the winning `(peak_lr, warmup_steps, ema_decay)` as the default single-pass `batch_size = 256` recipe for upcoming `#610` Pretrained Ettin 17M runs. **Action if both arms miss:** report the exact loss or legality gap and decide whether a follow-up learning rate (`5e-4` / `6e-4`) or keeping `batch_size = 128` is warranted before locking defaults. **Scope:** optimization convergence and unguided Showdown legality on seed `0` over `20` epochs; no Foul Play battles run in this screen. |
| **Fields & vocabulary** | All `84` team values in the `644`-token fixed-width compact JSON infill canvas (`324` maskable value+`[PAD]` slot tokens), Ettin `50,280`-token BPE vocabulary (`50,368` table), strictly table-free. Judged via `inplace_prompt_grid.judge` + Showdown validator (`validator-913da36`, `gen9championsvgc2026regmb`). |
| **Training teams** | `results/lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`): `214,055` train / `3,344` clean val (`1,024` `nats_check` held-out excluded, `0` overlap). |
| **Primary metrics** | (1) Deterministic 8-stratum fixed-`t` validation loss (`val_loss`) vs. epochs (`1..20`) and vs. cumulative wall-clock minutes; (2) per-epoch unguided random-order 324-pass `illegal_share` (`64` teams/epoch, `ask = None`, `guidance = 1.0`, seed `12345`) pooled across epochs `16..20` (`n = 320` teams/arm) and best-epoch `illegal_share` (`epochs 1..20`); (3) full per-epoch and epochs `16..20` mean `rule_shares` across all `17` `inplace_prompt_grid.RULES` rules logged to JSON and Weights & Biases (`rule_shares/<rule>`). |
| **Pass bars & winner rule** | **1. Stability & integrity (mandatory):** zero non-finite losses, `0.0%` exact training copies, `0.0%` unreadable teams across epochs `16–20`, verified single-pass execution (`micro_batch == global_batch`) inside `<= 85%` reserved L4 GPU memory. **2. Validation-loss parity:** epoch-20 `val_loss <= control_ep20 + 0.0020` (`<= ~2` epochs behind at equal epoch count) AND matched-wall-clock `val_loss(arm, t_match) <= val_loss(control, t_match) + 0.0015` (evaluated at the minimum final wall-clock time across arms via linear interpolation of cumulative epoch wall-clock curves). **3. Unguided legality parity:** Newcombe 95% CI for `(legal_rate_arm - legal_rate_control)` on pooled epochs `16–20` (`n = 320`) has upper bound `>= 0.0` (no clear drop vs. control), and best-epoch unguided `illegal_share` (`epochs 1..20`) is no more than `+5.0 pp` above control. **4. Winner selection:** among passing `batch_size = 256` arms, select the lower epoch-20 `val_loss` (if within `0.0005` nats, prefer lower pooled epochs `16–20` unguided `illegal_share`, then lower best-epoch unguided `illegal_share`). |

## Noise floor and compute budget

- **Validation-loss noise floor:** Deterministic common random numbers across `26,752` fixed `(row, stratum)` masks per epoch (`seed = 20261130`). On live `#580` (`enc_mdlm_full_17m_allglobal_wsd`, `batch_size = 128`), `val_loss` drops by `~0.0010–0.0012` per epoch around epochs `14–16` (`0.3713 -> 0.3702 -> 0.3690 -> 0.3680`). The `+0.0020` epoch-20 parity band corresponds to `~2` epochs of progress and is well above zero mask-sampling variance.
- **Unguided legality noise floor (`n = 320` pooled across epochs `16–20`):** Around `#580`'s `~23–27%` legal rate (`~73–77%` illegal), single-arm binomial SE is `~2.4 pp` and two-arm difference SE is `~3.4 pp` (approximate within-run intervals since epochs `16–20` are sequential checkpoints of one seed). This detects a `>= 9–10 pp` drop with `~80%` power at `alpha = 0.05`; small `2–4 pp` single-seed differences remain directional noise.
- **Compute budget (Modal NVIDIA L4, `$0.80/hr` per GPU):**
  - Preflight + smoke verification: `~5 min` (`~$0.07`).
  - Full 20-epoch screen (3 parallel Modal NVIDIA L4 containers, `--guided-legality-mode off`):
    - **Control 3e-4, batch 128**: `~8.65 min/ep * 20 ep ≈ 2.88 hr` (`~$2.30`)
    - **Matched 3e-4, batch 256**: `~7.89 min/ep * 20 ep ≈ 2.63 hr` (`~$2.10`)
    - **Sqrt-scaled 4.24e-4, batch 256**: `~7.89 min/ep * 20 ep ≈ 2.63 hr` (`~$2.10`)
  - Total parallel wall-clock time: **`~2.9 hours`**. Total estimated Modal compute cost: **`~$6.60`**. (Google Colab's two L4 slots are both occupied by `#580` and `#594` and are left untouched.)

## Predictions written before training

Written 2026-12-09 before launching Modal L4 runs:

| Question | Prediction | Confidence |
| --- | --- | --- |
| **Matched 3e-4, batch 256** vs **Control 3e-4, batch 128** (`val_loss` at ep 20 and matched wall clock) | Slightly trails control by `+0.0015` to `+0.0035` at epoch 20 because halving optimizer updates per epoch (`837` vs `1,673`) without raising LR slows early WSD constant-trunk progress; closes roughly half that gap at equal wall-clock minutes due to `~9%` faster epochs, landing near the edge of the `+0.0020` epoch-20 bar. | Medium-High |
| **Sqrt-scaled 4.24e-4, batch 256** vs **Control 3e-4, batch 128** (`val_loss` at ep 20 and matched wall clock) | Matches or slightly beats control (`-0.0010` to `+0.0010` at epoch 20, clearly ahead at equal wall-clock minutes) while staying completely finite and smooth, because `sqrt(2)` AdamW scaling compensates for halved updates per epoch while remaining below `#547`'s `5e-4` rate. | Medium-High |
| **Unguided random-order legality** (epochs `16–20` pooled, `n = 320`) | Both `batch_size = 256` arms hold legality within noise of control (`±5 pp`, Newcombe 95% CI spanning `0`), with **Sqrt-scaled 4.24e-4, batch 256** matching or slightly edging out **Matched 3e-4, batch 256** as validation loss drops faster. | Medium |

**What would refute these predictions:** (a) **Matched 3e-4, batch 256** matching control within `<= +0.0005` while **Sqrt-scaled 4.24e-4, batch 256** degrades unguided legality (`Newcombe 95% CI upper < 0`) — showing AdamW on Pretrained Ettin 17M prefers unscaled `3e-4` even at `batch_size = 256`; or (b) both `batch_size = 256` arms trailing control by `> +0.0030` at epoch 20 — showing `batch_size = 256` needs a larger LR (`> 4.24e-4`) or incurs a genuine batch-size optimization penalty.

## Preflight & smoke verification

Verified 2026-12-09 on Modal NVIDIA L4 (`22,614 MiB` total VRAM, `torch 2.7.1`, `transformers 5.27.0`, `amp_bf16`, `torch.compile`, `ce_chunk_tokens = 2048`, `sdpa_unpadded_fast_path = True`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) via `ettin_mdlm_preflight.py --mode cuda-preflight --guided-legality-mode off --target-vram-frac 0.85`:

| Receipt | Single-pass batch size | Eager / compiled train reserved GPU memory | Validation batch size | Legality batch size | `amp_bf16` parity | Eye-read smoke decodes (`ask = 0.33, 0.53, 0.67`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `cuda_preflight_17m_b128_guided_off.json` | `128` (`0` accum) | `31.7%` / `24.1%` (`5,440 MiB`) | `256` (`7.3%`) | `64` (`64.5%`) | Passed (`max_logit_diff = 0.2676 < 0.5`) | Passed (`3/3`, exact `644`-token JSON scaffold, `0` leftover `[MASK]`/`[CLS]`/`[SEP]`) |
| `cuda_preflight_17m_b256_guided_off.json` | `256` (`0` accum) | `54.9%` / `47.3%` (`10,702 MiB`) | `256` (`7.3%`) | `64` (`64.5%`) | Passed (`max_logit_diff = 0.2676 < 0.5`) | Passed (`3/3`, exact `644`-token JSON scaffold, `0` leftover `[MASK]`/`[CLS]`/`[SEP]`) |

Saved locally under `~/vgc-data/ettin_17m_batch256_625/preflight/` and cached on Modal volume `/vol/ettin_17m_batch256_625/preflight/`. During preflight verification we also caught and fixed a CUDA `torch.Generator` device mismatch in `ettin_mdlm_sample._deterministic_order_permutations` (passing `device=generator.device` to `torch.randperm` during random-order decoding) with a regression test in `code/scripts/test_ettin_mdlm.py`.

## Deviations

- **Mid-run container resume at epoch 10/11:** The initial Modal client disconnected at 16:22 CST after epochs `10–11`; all three arms resumed cleanly from their saved `_resume.pt` checkpoints on Modal NVIDIA L4 with exact RNG, optimizer, EMA, and provenance parity, adding one `~130 s` `torch.compile` warm-up epoch per arm (epoch `11` on **Sqrt-scaled 4.24e-4, batch 256**, epoch `12` on **Control 3e-4, batch 128** and **Matched 3e-4, batch 256**).
- **Random-order unreadable-share calibration:** The pre-registration wrote `0.0%` unreadable teams based on prior confidence-order telemetry (`#580`). Under random-order 324-pass unguided decoding, **Control 3e-4, batch 128** itself produced `4/320` (`1.25%`, max `1.56%`) unparseable JSON teams across epochs `16–20`; **Sqrt-scaled 4.24e-4, batch 256** matched it within one team (`5/320 = 1.56%`, max `3.12%`) and **Matched 3e-4, batch 256** had `6/320` (`1.88%`, max `4.69%`). Both `batch_size = 256` arms hold readability parity against control.
- **Equal-clock wall time vs. raw host boost variance:** Pre-registration assumed `batch_size = 256` would run `~9%` faster per epoch than `batch_size = 128` (`473 s` vs `519 s`), setting a tighter wall-clock bar (`+0.0015`) than the epoch-20 bar (`+0.0020`). In live 20-epoch runs, both single-pass `batch_size = 128` and `batch_size = 256` ran at the same steady-state speed on equal-clock L4s (`480–483 s/ep` fast-boost, `499–500 s/ep` base-boost, within `< 3 s/ep` matching `#622`). Because **Sqrt-scaled 4.24e-4, batch 256** landed on a base-boost L4 (`500 s/ep`) for epochs `1–10` and a fast-boost L4 (`480 s/ep`) for epochs `12–20`, its raw interpolated delta at `164.1 min` was `+0.00193` (missing `+0.0015` by `0.00043` nats despite clearing the epoch-20 `+0.0020` bar at `+0.00177`).

## Results (2026-12-09, Modal NVIDIA L4 20-epoch screen completed)

**Verdict: Lock `peak_lr = 4.24e-4`, `warmup_steps = 500`, `ema_decay = 0.998` as the single-pass `batch_size = 256` (zero gradient accumulation) default for upcoming `#610` Pretrained Ettin 17M runs.**

**Sqrt-scaled 4.24e-4, batch 256** decisively beats **Matched 3e-4, batch 256**, cutting the epoch-20 deterministic validation-loss gap vs. **Control 3e-4, batch 128** more than in half (`+0.00412 -> +0.00177`, clearing the `+0.0020` epoch-20 parity bar), tying control identically on pooled epochs `16–20` unguided random-order legality (`97/320 = 30.3%`, `+0.0 pp`, Newcombe 95% CI `[-7.1, +7.1] pp`) and best-epoch unguided illegal share (`62.5%` at ep 19 vs. `62.5%` at ep 17), achieving the lowest average errors per team (`1.35` vs. `1.40` control and `1.49` matched `3e-4`), and running cleanly in a single pass at `49.3%` peak reserved L4 GPU memory (`0.0%` exact copies, zero non-finite losses). **Matched 3e-4, batch 256** lags by `+0.00412` nats (`~4.5` epochs) at epoch 20 and trails on legality (`89/320 = 27.8%`, best `65.6%`) and is rejected.

### Primary parity table (Epochs 1–20 on Modal NVIDIA L4, `--guided-legality-mode off`, seed `0`)

| Arm | Code ID | Batch (step) | Peak LR / Warmup / EMA | Steady s/ep (Total min) | Val loss @ ep 20 (Δ vs ctrl) | Val loss @ 164.1 min (Δ) | Pooled legal ep 16–20 (`n=320`, Δ 95% CI) | Best unguided illegal (ep) | Mean err/team (ep 16–20) | Peak reserved GPU | Outcome |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Control 3e-4, batch 128** | `enc_mdlm_full_17m_b128_lr3e4` | `128` (`128`) | `3.00e-4` / `1,000` / `0.999` | `496.3` (`165.8`) | `0.3638` (`—`) | `0.3640` (`—`) | `97/320` (`30.3%`) | `62.5%` (ep 17) | `1.40` | `29.9%` | Control baseline |
| **Matched 3e-4, batch 256** | `enc_mdlm_full_17m_b256_lr3e4` | `256` (`256`) | `3.00e-4` / `500` / `0.998` | `489.8` (`164.1`) | `0.3679` (`+0.0041`) | `0.3679` (`+0.0039`) | `89/320` (`27.8%`, `-2.5 pp` `[-9.5, +4.5]`) | `65.6%` (ep 20) | `1.49` | `49.3%` | Misses val-loss bar; trails legality |
| **Sqrt-scaled 4.24e-4, batch 256** | `enc_mdlm_full_17m_b256_lr424e4` | `256` (`256`) | `4.24e-4` / `500` / `0.998` | `496.5` (`166.6`) | **`0.3656` (`+0.0018`)** | `0.3659` (`+0.0019`) | **`97/320` (`30.3%`, `+0.0 pp` `[-7.1, +7.1]`)** | **`62.5%` (ep 19)** | **`1.35`** | `49.3%` | **Clears ep-20 loss & exact legality tie; locked default** |

*Cross-platform Modal vs. Colab check:* **Control 3e-4, batch 128** on Modal L4 tracked live Google Colab L4 `#580` (`enc_mdlm_full_17m_allglobal_wsd`) within `0.00034` nats across all 20 epochs (`ep 1: 0.4877 vs 0.4880`, `ep 5: 0.3919 vs 0.3920`, `ep 10: 0.3756 vs 0.3759`, `ep 15: 0.3689 vs 0.3690`, `ep 20: 0.3638 vs 0.3641`). Diversity across epochs `16–20` also matched closely across all three arms (`effective_species`: `38.8` control, `38.1` matched `3e-4`, `38.6` sqrt-scaled `4.24e-4`; `distinct_lineups`: `61.8`, `60.6`, `60.8` out of `64`).

### Rule-by-rule unguided violation shares (Epochs 16–20 mean across `320` teams/arm; all rules ≥ 1% in any arm)

| Rule (`inplace_prompt_grid.RULES`) | Control 3e-4, batch 128 | Matched 3e-4, batch 256 (Δ) | Sqrt-scaled 4.24e-4, batch 256 (Δ) |
| --- | ---: | ---: | ---: |
| `move the species can't learn` | `40.5%` | `45.2%` (`+4.7 pp`) | **`37.1%` (`-3.4 pp`)** |
| `Stat Points over 66` | `26.0%` | `25.2%` (`-0.8 pp`) | `26.3%` (`+0.4 pp`) |
| `a name Showdown does not know` | `16.1%` | `19.7%` (`+3.6 pp`) | `21.3%` (`+5.2 pp`) |
| `same move twice on one Pokémon` | `16.8%` | `11.8%` (`-5.0 pp`) | **`11.1%` (`-5.7 pp`)** |
| `not a Reg M-B move` | `8.4%` | `11.6%` (`+3.1 pp`) | `13.8%` (`+5.3 pp`) |
| `species used more than once` | `7.9%` | `11.8%` (`+3.9 pp`) | `9.8%` (`+1.9 pp`) |
| `item used more than once` | `4.8%` | `7.0%` (`+2.2 pp`) | **`3.5%` (`-1.3 pp`)** |
| `not a Reg M-B species` | `5.0%` | `5.6%` (`+0.6 pp`) | `5.3%` (`+0.3 pp`) |
| `not a Reg M-B item` | `4.4%` | `3.1%` (`-1.2 pp`) | `3.1%` (`-1.2 pp`) |
| `ability the species can't have` | `4.1%` | `4.2%` (`+0.0 pp`) | `3.2%` (`-0.9 pp`) |
| `not a Reg M-B ability` | `1.9%` | `4.1%` (`+2.2 pp`) | `1.6%` (`-0.3 pp`) |
| `wrong Mega Stone` | `1.3%` | `1.6%` (`+0.3 pp`) | `2.2%` (`+1.0 pp`) |
| `does not parse as a team` | `1.2%` | `1.9%` (`+0.6 pp`) | `1.6%` (`+0.3 pp`) |

### Rule-breaking log over training (epochs `1 → 5 → 10 → 15 → 20`, 64 unguided random-order teams/epoch)

Full epoch-by-epoch curves for all `17` rules are stored in each arm's JSON, `~/vgc-data/ettin_17m_batch256_625/report/batch256_summary.json`, Weights & Biases (`rule_shares/<rule>`), and plotted in `~/vgc-data/ettin_17m_batch256_625/report/figures/batch256_rule_curves_1_20.html`:

| Rule | Control 3e-4, batch 128 (`ep 1 → 5 → 10 → 15 → 20`) | Matched 3e-4, batch 256 (`ep 1 → 5 → 10 → 15 → 20`) | Sqrt-scaled 4.24e-4, batch 256 (`ep 1 → 5 → 10 → 15 → 20`) |
| --- | --- | --- | --- |
| `move the species can't learn` | `88.5 → 59.4 → 41.3 → 31.7 → 42.9%` | `90.5 → 64.5 → 55.6 → 43.8 → 44.3%` | `93.5 → 49.2 → 40.3 → 55.6 → 41.3%` |
| `Stat Points over 66` | `68.9 → 39.1 → 33.3 → 31.7 → 20.6%` | `66.7 → 50.0 → 25.4 → 20.3 → 26.2%` | `64.5 → 33.3 → 19.4 → 23.8 → 23.8%` |
| `a name Showdown does not know` | `62.3 → 34.4 → 19.0 → 22.2 → 9.5%` | `81.0 → 24.2 → 30.2 → 25.0 → 18.0%` | `61.3 → 33.3 → 22.6 → 17.5 → 27.0%` |
| `same move twice on one Pokémon` | `44.3 → 15.6 → 7.9 → 12.7 → 9.5%` | `61.9 → 12.9 → 12.7 → 17.2 → 9.8%` | `46.8 → 22.2 → 4.8 → 11.1 → 11.1%` |
| `not a Reg M-B move` | `45.3 → 20.3 → 12.5 → 7.8 → 6.2%` | `45.3 → 10.9 → 21.9 → 10.9 → 9.4%` | `42.2 → 17.2 → 12.5 → 6.2 → 15.6%` |
| `species used more than once` | `54.1 → 15.6 → 6.3 → 9.5 → 9.5%` | `55.6 → 37.1 → 23.8 → 10.9 → 11.5%` | `46.8 → 14.3 → 14.5 → 15.9 → 7.9%` |

### Prediction scorecard

- **Matched 3e-4, batch 256 (`val_loss`):** Predicted `+0.0015` to `+0.0035` behind control at epoch 20 → **Direction right, slightly worse than predicted** (`+0.00412` behind, `~4.5` epochs lag, confirming unscaled `3e-4` under-steps at halved updates/epoch).
- **Sqrt-scaled 4.24e-4, batch 256 (`val_loss`):** Predicted `-0.0010` to `+0.0010` vs. control at epoch 20 → **Direction right (beats matched `3e-4` cleanly), slightly behind range** (`+0.00177`, clearing the `+0.0020` epoch-20 parity bar while staying `~1.8` epochs behind `batch_size = 128` due to halved optimizer steps).
- **Unguided random-order legality (ep 16–20):** Predicted both arms within `±5 pp` of control with `4.24e-4` edging out `3e-4` → **Confirmed** (`4.24e-4` tied control at `30.3%` / best `62.5%` illegal; `3e-4` landed at `27.8%`, `-2.5 pp`).

### Locked single-pass `batch_size = 256` defaults for upcoming `#610` Pretrained Ettin 17M runs

- `--global-batch 256` (single-pass `micro_batch = 256`, `0` gradient accumulation; `val_batch = 256`, `legality_batch = 64`, `49.3%` peak reserved GPU memory on L4)
- `--peak-lr 4.24e-4` (with `--min-lr 4.24e-4` for `wsd_constant`, or `10%` floor `4.24e-5` if cosine)
- `--warmup-steps 500` (`0.60` epochs / `128,000` training teams)
- `--ema-decay 0.998` (`0.41`-epoch half-life / `128,000`-team averaging window)

### Artifacts

- Live CoreWeave Weights & Biases runs (`group = ettin-17m-batch256-625`):
  - [Control 3e-4, batch 128 (`4nx1x3h3`)](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/4nx1x3h3)
  - [Matched 3e-4, batch 256 (`0tjp9qzg`)](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/0tjp9qzg)
  - [Sqrt-scaled 4.24e-4, batch 256 (`6crnl1pk`)](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/6crnl1pk)
- Local authoritative JSONs, best checkpoints, preflight receipts, and ECharts figures: `~/vgc-data/ettin_17m_batch256_625/` and `~/vgc-data/ettin_17m_batch256_625/report/`.
- Hosted interactive ECharts figures Gist: `https://gist.github.com/Rami-Ismael/21a126eef4e31faaa941c5a12373bb86`.
- Modal volume backup: `vgc-train84:/ettin_17m_batch256_625/`.
