# Pretrained Ettin 17M baseline with fixed MDLM loss, batch size 512, and WSD cooldown

Pre-registered on 2026-12-15 before Colab preflight and training launch.

Parent Wayfinder map: [Preventing guided mode collapse and raising unguided legality in 17M BPE masked text diffusion](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/610). Ticket: [Train clean Pretrained Ettin 17M baseline with fixed MDLM loss, batch size 512, and WSD cooldown](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/728).

## Research question

When Pretrained Ettin 17M trains from `jhu-clsp/ettin-encoder-17m` on the 644-token JSON canvas using the fixed Masked Diffusion Language Model loss from [mdlm-objective-agent-errors.md](mdlm-objective-agent-errors.md) and the locked single-pass batch-size-512 defaults, does an 80-epoch constant-rate Warmup-Stable-Decay trunk followed by a 15-epoch `1 - sqrt(progress)` cooldown match or clear the 50% unguided first-try Regulation M-B legality target with zero exact copies?

## Why this run is needed

Direct commit inspection of all 24 local Ettin training receipts in [ettin-trained-checkpoints-inventory.md](ettin-trained-checkpoints-inventory.md) shows that zero checkpoints on disk include the 2026-12-11 Masked Diffusion Language Model loss fixes:

- The latest cooled model, `enc_mdlm_full_17m_allglobal_wsd_cooldown.pt`, trained at commit `373a97c25987` with `[MASK]` unblocked in the cross-entropy loss and shared-offset `antithetic_t`, and ran at batch size 128 with `float32` weights.
- The 20-epoch batch-size-512 learning-rate screen winner, `enc_mdlm_full_17m_b512_lr600e4.pt`, trained at commit `5264c6f02dde`, also before the loss fix merged, and stopped at epoch 20 with no cooldown.

This run produces the first error-free full cooled checkpoint under the current training stack so later guidance and post-training interventions start from a clean baseline.

## External model and tokenizer audit

1. Base checkpoint: `jhu-clsp/ettin-encoder-17m` at revision `987607455c61e7a5bbc85f7758e0512ea6d0ae4c`, `16.91M` total parameters and `3.97M` non-vocabulary parameters across 7 layers. All-global attention sets `global_attn_every_n_layers = 1` with `layer_types = ['full_attention'] * 7` and `local_rope_theta = global_rope_theta = 160000.0`.
2. Tokenizer and template: native `50,280`-token Byte-Pair Encoding vocabulary, `50,368` padded embedding rows, base masked language model encoder with no chat template and no thinking tokens. The fixed `644`-token JSON infill canvas has `320` fixed scaffold tokens and `324` maskable value tokens filled at 1 token per pass, with `right_shift = False` and `tok_embeddings.padding_idx = None`.
3. Small-sample smoke decode gate: Colab L4 CUDA preflight decodes 3 un-fine-tuned `324`-pass teams and blocks paid training until the raw text and emitted special-token counts are inspected by eye and confirmed with `--confirm-eye-read`.

## Run configuration

The table below lists the locked training and evaluation settings alongside the earlier pre-fix cooled reference.

| Arm | Code ID | Loss and masking | Batch size and precision | Schedule and optimizer | Conditioning and evaluation |
| --- | --- | --- | --- | --- | --- |
| Fixed MDLM loss, batch 512, peak 6.0e-4, 80-epoch WSD plus 15-epoch cooldown | `enc_mdlm_full_17m_b512_wsd` into `enc_mdlm_full_17m_b512_wsd_cooldown` | Fixed `weighted_ce`, `[MASK]` set to `-inf`, independent per-slot `antithetic_t`, `mask_mix = 0,0,1` | Single-pass `512`, `--weights-mode bf16_master`, `torch.compile`, chunked CE `2048`, TF32 | `peak_lr = 6.0e-4`, `warmup_steps = 250`, `ema_decay = 0.996`, `adam_beta2 = 0.98`, 80-epoch `wsd_constant` with `patience = 3` on `val_loss`, auto 15-epoch `wsd_sqrt` cooldown with `cooldown_beta2 = 0.99` | `ask_dropout = 0.15`, shuffled slots and non-empty moves, `--guided-legality-mode off`, 64-team 324-pass unguided random-order legality from LLaDA Algorithm 4 every epoch, checkpoint selected by lowest unguided `illegal_share`, automatic Stage 2 evaluation on the cooled checkpoint |
| Pre-fix reference, batch 128, peak 3.0e-4, 80-epoch WSD plus 15-epoch cooldown | `enc_mdlm_full_17m_allglobal_wsd_cooldown` | Pre-fix `inv_t`, `[MASK]` unblocked, shared-offset `antithetic_t` | Single-pass `128`, `float32` weights | `peak_lr = 3.0e-4`, `warmup_steps = 1000`, `ema_decay = 0.999`, 80 + 15 epochs | `ask_dropout = 0.15`, 59.0% unconditional Stage 2 legality on 256 teams |

Dataset: `lossdata84_foul_play_ridge_214k.npz`, `sha256` `91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`, with `214,055` training teams, `3,344` clean validation teams, and `0` overlap with the `1,024` held-out `nats_check` teams or ranks 51 to 100.

## Budget and noise floor

- Per-epoch unguided legality uses `64` fixed-seed teams, giving a `1.56` percentage point step size and `6.25` percentage point standard error near `50%`. Stage 2 expands to `256` teams, narrowing the standard error to `3.12` percentage points.
- Prior batch-size-512 `bf16_master` timing on Google Colab L4 in [Pick the learning rate for Pretrained Ettin 17M at batch size 512](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/692) measured `443` seconds of training plus roughly `27` seconds of validation and unguided legality per epoch, or about `7.8` minutes per epoch. A full 95-epoch run takes roughly `12.5` hours, or about `35` Colab compute units out of `955.3` available.

## Pre-registered predictions

1. Training stays numerically clean with zero non-finite losses and roughly `80%` to `85%` peak reserved GPU memory on Colab L4 at single-pass batch size `512`.
2. Unconditional random-order Stage 2 legality on `256` teams clears the `50%` map target with `0.0%` exact copies and at least `150` distinct line-ups, landing near the earlier `59.0%` pre-fix benchmark or slightly below if taking one-quarter as many optimizer steps per epoch leaves minor remaining under-training at 80 epochs.
3. Guided `g = 2.0` confidence-order Stage 2 sampling still collapses below `16` distinct line-ups, confirming that guided collapse is a sampler and guidance property rather than an artifact of the pre-fix loss.

Refuted if unguided Stage 2 legality stalls below `45%`, if `bf16_master` at batch size `512` causes training instability past epoch 20, or if guided confidence-order sampling stops collapsing on its own.

## Preflight and launch record

- Bundle built 2026-12-15 at `~/vgc-data/ettin_17m_b512_wsd/ettin_17m_colab_bundle.tar.gz` from commit `6ad1f43473ce`, `bundle_sha256` `37e146b16120be4d1bf368775ccc9c8c0cbe78d9d100f2ef9336168b60789aea`.
- Colab L4 CUDA preflight passed at `~/vgc-data/ettin_17m_b512_wsd/cuda_preflight_17m.json`: `NVIDIA L4`, `compile_model = true`, `ce_chunk_tokens = 2048`, `global_attn_every_n_layers = 1`, all 7 layers in `full_attention`, compiled `bfloat16` parity `max_logit_diff = 0.2710` against the `0.5` limit, `ordering_bias_check.passed = true`, and all 3 un-fine-tuned `324`-pass smoke decodes verified at `seq_len = 644` with zero leaked special tokens under confirmation digest `59995dc59090`.
- Detached supervisor launched on 2026-12-15 at 11:34 CST as `PID 87792` on Colab session `ettin17m_b512_728`, logging to `~/vgc-data/ettin_17m_b512_wsd/supervisor_728.log` with Weights & Biases group `ettin-17m-b512-wsd-728`.
- Live NVIDIA L4 telemetry verified on 2026-12-15 at 11:51 CST: remote trainer `PID 2216` running cleanly past `torch.compile` warmup at `100%` GPU utilization and `18,822 MiB` of `23,034 MiB` GPU memory (`81.7%`), offline Weights & Biases run `wwvu8cdv`.
- The first Colab VM expired while the laptop slept before Epoch 1 synced; supervisor `PID 87792` auto-recovered on a fresh L4 VM under trunk Weights & Biases run [`ga4bnfxr`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/ga4bnfxr) and cooldown run [`lomsrxi0`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/lomsrxi0), completing all 80 trunk epochs, 15 cooldown epochs, and Stage 2 at `2026-12-16 05:40 CST` at `83.6%` peak GPU memory and stopping the VM cleanly.

## Final results

The cooled checkpoint `enc_mdlm_full_17m_b512_wsd_cooldown.pt`, `sha256` `a6a35232f9f6`, cleared the `50%` unguided legality target on 256 Stage 2 draws at `60.55%` first-try Regulation M-B legality with `237` distinct line-ups, `45.69` effective species, and `0.0%` exact copies.

### Stage 1 training and cooldown summary

The table below compares the trunk, cooldown, and earlier pre-fix batch-128 reference checkpoints from their primary JSON receipts.

| Stage and checkpoint | Checkpoint SHA-256 | Epochs | Wall time | Best unguided illegal share | Best val loss | Weights & Biases |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed MDLM trunk `enc_mdlm_full_17m_b512_wsd.pt` | `11d8f19ef984` | 80 of 80 | 792.3 min | 46.9% at ep 79 | 0.34798 at ep 80 | [`ga4bnfxr`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/ga4bnfxr) |
| Fixed MDLM cooled `enc_mdlm_full_17m_b512_wsd_cooldown.pt` | `a6a35232f9f6` | 15 of 15 | 149.0 min | 39.1% at ep 13 | 0.34379 at ep 15 | [`lomsrxi0`](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/lomsrxi0) |
| Pre-fix cooled batch-128 reference `enc_mdlm_full_17m_allglobal_wsd_cooldown.pt` | `84d68f02de28` | 80 + 15 | 809.9 min | 37.5% at ep 15 | 0.34210 at ep 15 | Pre-fix loss, not directly comparable on `val_loss` |

### Stage 2 evaluation on 256 teams

The table below gives the automatic Stage 2 receipt at `~/vgc-data/ettin_17m_b512_wsd/stage2_enc_mdlm_full_17m_b512_wsd_cooldown.json`, 324 passes on seed `20261202` in CUDA `bfloat16`.

| Sampling condition | First-try legality | 95% interval | Distinct line-ups | Effective species | Top line-up share | Exact copies | Novel legal line-ups | Gate A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unconditional `ask = None`, `g = 1.0`, random order | 60.55%, 155 of 256 | 54.4% to 66.3% | 237 | 45.69 | 3.9% | 0.0% | 66 of 240 | Not gated |
| Guided `ask = 0.53`, `g = 2.0`, confidence order | 100.0%, 256 of 256 | 98.5% to 100.0% | 5 | 7.03 | 62.1% | 0.0% | 1 of 256 | Fail |

Held-out 1,024-team diffusion bound loss measured `0.34866`, with `value_ce = 0.92612` and `pad_ce = 0.05761`. Top remaining unguided Stage 2 rule breaks are move the species cannot learn at `19.9%`, Stat Points over 66 at `10.9%`, same move twice on one Pokémon at `6.2%`, a name Showdown does not know at `6.2%`, species used more than once at `4.3%`, and not a Regulation M-B move at `3.9%`.

### Rule-breaking log over training

The table below tracks deterministic validation loss and 64-team unguided random-order rule-breaking shares across the 80-epoch trunk and 15-epoch cooldown.

| Phase and epoch | Validation loss | Overall illegal | Move species cannot learn | Stat Points over 66 | Duplicate species | Duplicate move | Not a Reg M-B move |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Trunk ep 1 | 0.52064 | 100.0% | 92.1% | 61.9% | 50.8% | 58.7% | 45.3% |
| Trunk ep 10 | 0.37983 | 84.4% | 41.0% | 31.1% | 23.0% | 11.5% | 9.4% |
| Trunk ep 20 | 0.36704 | 56.2% | 33.3% | 15.9% | 12.7% | 7.9% | 6.2% |
| Trunk ep 40 | 0.35689 | 57.8% | 37.5% | 15.6% | 4.7% | 6.2% | 4.7% |
| Trunk ep 60 | 0.35149 | 51.6% | 26.6% | 20.3% | 3.1% | 9.4% | 4.7% |
| Trunk ep 79, best trunk | 0.34808 | 46.9% | 28.6% | 17.5% | 3.2% | 7.9% | 7.8% |
| Trunk ep 80 | 0.34798 | 50.0% | 30.2% | 12.7% | 9.5% | 3.2% | 3.1% |
| Cooldown ep 1 | 0.34938 | 51.6% | 30.2% | 15.9% | 3.2% | 3.2% | 9.4% |
| Cooldown ep 5 | 0.34608 | 43.8% | 22.2% | 14.3% | 3.2% | 6.3% | 6.2% |
| Cooldown ep 10 | 0.34456 | 45.3% | 20.3% | 12.5% | 6.2% | 6.2% | 0.0% |
| Cooldown ep 13, best cooled | 0.34400 | 39.1% | 14.3% | 14.3% | 3.2% | 4.8% | 6.2% |
| Cooldown ep 15 | 0.34379 | 40.6% | 28.1% | 12.5% | 3.1% | 9.4% | 4.7% |

### Against pre-registered predictions

1. Stability and memory: confirmed. Zero non-finite losses across all 95 epochs at single-pass batch size `512` and `83.6%` peak reserved GPU memory.
2. Unconditional Stage 2 legality: confirmed. Reached `60.55%`, `155` of `256` teams, clearing the `50%` map target with `237` distinct line-ups, `45.69` effective species, and `0.0%` exact copies, slightly above the pre-fix batch-128 checkpoint's `59.0%`.
3. Guided confidence-order collapse: confirmed. Guided `g = 2.0` confidence order still collapsed to `5` distinct line-ups and `7.03` effective species, confirming collapse is a sampler and guidance effect rather than an artifact of the pre-fix loss.

## Matched decoding-order comparison against the pre-fix cooled model

Run on 2026-12-16 with `bpe_decoding_orders_probe588.py` on Apple MPS in `float32` across the exact same 5 asks (`4/24`, `10/24`, `12/24`, `0.531`, `16/24`), 3 seeds, and 60 draws per arm as the stored December 13 probe in `~/vgc-data/bpe_decoding_orders_probe_588/probe_results.json`. New model receipt: `~/vgc-data/ettin_17m_b512_wsd/decoding_orders_compare_728/probe_results.json`.

| Decoding order and guidance | High-win legality, old to new | All-5-ask legality, old to new | Out-of-support `16/24` legality, old to new | Distinct line-ups of 60, old to new | High-win `eff5`, old to new |
| --- | --- | --- | --- | --- | --- |
| Left-to-right, `g = 2.0` | 95.8% to 87.5% | 71.7% to 76.7% | 0.0% to 58.3% | 42 to 47 | 12.84 to 11.43 |
| Species then margin, `g = 2.0` | 91.7% to 91.7% | 70.0% to 86.7% | 0.0% to 100.0% | 35 to 40 | 9.35 to 9.27 |
| Top-2 margin, `g = 2.0` | 91.7% to 91.7% | 61.7% to 70.0% | 0.0% to 83.3% | 40 to 52 | 11.42 to 10.79 |
| Random order, `g = 2.0` | 75.0% to 79.2% | 51.7% to 66.7% | 0.0% to 66.7% | 39 to 47 | 11.50 to 9.73 |
| Confidence order, `g = 2.0` | 100.0% to 100.0% | 70.0% to 95.0% | 0.0% to 100.0% | 11 to 16 | 6.21 to 6.81 |
| Left-to-right, `g = 1.0` | 83.3% to 79.2% | 63.3% to 65.0% | 0.0% to 66.7% | 45 to 52 | 13.83 to 12.16 |
| Species then margin, `g = 1.0` | 91.7% to 83.3% | 71.7% to 80.0% | 0.0% to 66.7% | 43 to 55 | 11.42 to 13.02 |
| Top-2 margin, `g = 1.0` | 79.2% to 75.0% | 56.7% to 71.7% | 0.0% to 83.3% | 42 to 54 | 11.79 to 12.93 |
| Random order, `g = 1.0` | 83.3% to 87.5% | 61.7% to 81.7% | 0.0% to 91.7% | 38 to 45 | 9.58 to 9.45 |
| Confidence order, `g = 1.0` | 91.7% to 70.8% | 65.0% to 88.3% | 0.0% to 100.0% | 19 to 15 | 7.16 to 6.98 |

All 10 arms had `0.0%` exact training copies and `0.0%` unreadable teams on the new checkpoint. Two findings stand out:

- In the competitive high-win band (`12/24` and `0.531`), the new model matches the previous model closely across non-collapsed orders, tying at `91.7%` under both `species_then_margin` and `margin` at `g = 2.0` and rising `+4.2` points under `random_perm` at both `g = 2.0` and `g = 1.0`, while `confidence` still collapses to `3` distinct line-ups per 12 high-win draws.
- At out-of-support ask `16/24`, or `0.67`, above the dataset ceiling of `0.654`, the previous pre-fix model broke completely into `100%` unparseable JSON across every order (`0` of `120` legal), whereas the new model produced `0.0%` unreadable teams and `98` of `120` legal teams (`81.7%`). Because the new run changed the MDLM loss, batch size, learning rate, and `bf16_master` together, this extrapolation gain is a combined-recipe result rather than an isolated single-variable attribution.

## Foul Play policy 15 ask-versus-got battle check

Run on 2026-12-16 with `ettin_mdlm_eval.py stage4-sample` and `stage4-battle` on `enc_mdlm_full_17m_b512_wsd_cooldown.pt`, `sha256` `a6a35232f9f6`, using `species_then_margin` at `g = 2.0`, 3 seeds, 8 legal teams per cell (`24` teams per ask, `96` teams total, `4,704` fresh shuffled-slot battles against the top-50 meta under `policy_id = 15`, `0.0%` cache hits, `0` exact training copies). Receipt: `~/vgc-data/ettin_17m_b512_wsd/foul_play_ask_check_728/stage4_state.json`.

| Requested ask | Measured Foul Play win rate, got | Seed means | Standard error | Teams at or above 0.500 elite cut | Max team win rate | Distinct line-ups of 24 | Battles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `4/24`, `0.167` | 0.179 | 0.203, 0.162, 0.173 | 0.019 | 0 of 24, 0.0% | 0.380 | 24 | 1,176 |
| `12/24`, `0.500` | 0.484 | 0.513, 0.483, 0.458 | 0.016 | 11 of 24, 45.8% | 0.660 | 17 | 1,176 |
| `0.531` | 0.552 | 0.540, 0.562, 0.552 | 0.014 | 20 of 24, 83.3% | 0.700 | 13 | 1,176 |
| `16/24`, `0.667`, unseen | 0.387 | 0.385, 0.382, 0.393 | 0.020 | 3 of 24, 12.5% | 0.620 | 16 | 1,176 |

Verdict:

- Inside training support (`4/24`, `12/24`, `0.531`), the fixed-MDLM batch-512 model with `species_then_margin` at `g = 2.0` tracks the requested win rate tightly, with 3-ask mean squared error `0.000276`. At `ask = 0.531`, it reaches `0.552` mean win rate with `20` of `24` teams clearing the `0.500` elite cut, a peak team at `0.700`, `13` distinct line-ups, and `0` exact training copies.
- Outside training support at `16/24`, or `0.667`, win rate drops by `0.165` below `0.531` to `0.387` across every seed (`0.385`, `0.382`, `0.393`), with only `3` of `24` elite teams. The model stays cleanly legal on the unseen ask by falling back toward a broader, weaker prior rather than extrapolating past the `0.6032` training ceiling.
