# Does a higher learning rate make pretrained Ettin 17M learn faster? Peak 5e-4 and 1e-3 against 3e-4

Pre-registered 2026-12-03, before launching either new learning-rate arm. Run type: **confirmatory for the 20-epoch screening decision, single-seed directional scope** (training seed `0` per arm — detects a large learning-rate speedup, not a small multi-seed effect).

Wayfinder map: [Pretrained Ettin text encoder as a masked diffusion model: does scaling 17M to 150M beat the 84-field from-scratch discrete diffusion baseline?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/499). Ticket: [Does a higher learning rate make pretrained Ettin 17M learn faster? Peak 5e-4 and 1e-3 against 3e-4](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/547). Builds on the locked Ettin Masked Diffusion Language Model (MDLM) contract in `code/docs/ettin-encoder-diffusion.md` (`#500`, `#502`, `#503`, `#504`).

## Prior-work check (`build-experiment` step 1)

- **Local repository (`code/docs/`):** Checked `ettin-encoder-diffusion.md`, `cosine-lr-no-tables-in-the-loss.md`, `label-noise-84-fields.md`, and `subset-size-labels.md`. No prior learning-rate sweep exists for Ettin MDLM (`#504` trained only `3e-4 -> 3e-5`). Issue `#542` plans an analogous learning-rate question on the 84-field from-scratch model (`Net84`), where a higher rate may move a late phase transition earlier; Ettin 17M has no such phase-transition delay (it matched moves and abilities to their Pokémon by epoch 5).
- **External sources:** Ettin's authors pretrained `jhu-clsp/ettin-encoder-17m` at peak `3e-3` with `4,608` texts per step ([`encoder_very_tiny.yaml`](https://github.com/JHU-CLSP/ettin-encoder-vs-decoder/blob/main/pretraining/configs/standard/very_tiny/encoder_very_tiny.yaml)). Scaling to our global batch of `128` gives `8.3e-5` under linear scaling (`128 / 4608`) and `5.0e-4` under square-root scaling (`sqrt(128 / 4608)`). Web search on ModernBERT / masked diffusion fine-tuning confirms `3e-4` to `5e-4` is the upper range for full-weight adaptation with warmup (`1,000` steps), while `1e-3` tests past the standard stability range for full pretrained parameters.

## External model & tokenizer audit (`AGENTS.md`)

Carried forward unchanged from `code/docs/ettin-encoder-diffusion.md` (`#500` / `#503` / `#504`, `jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c`, `transformers 4.57.3`, 50,280-token Byte-Pair Encoding (BPE) vocabulary / `50,368` embedding table, base MLM encoder with no chat template and no `<think>` blocks, `right_shift = False`, `tok_embeddings.padding_idx = None`, `attn_implementation = "sdpa"`, `reference_compile = False`, fixed `644`-token `[PAD]`-padded JSON infill layout with `n/a` null ask, CUDA `amp_bf16` parity `max_logit_diff = 0.3474 < 0.5` verified on Colab L4 in `~/vgc-data/ettin_17m_runs/cuda_preflight_17m.json`, and 3 eye-read smoke decodes verified in `#503` and `#504`).

## Arms

Named following `.claude/skills/name-experiments/SKILL.md` (difference first; shared settings in the caption).

**Shared by all arms:** `Pretrained Ettin 17M` (`jhu-clsp/ettin-encoder-17m@98760745`, `16.91M` total / `3.97M` non-vocab parameters, `L = 7`, `d = 256`, `4` heads, global attention layers `[0, 3, 6]`), training seed `0`, `lossdata84_foul_play_ridge_214k.npz` (`214,055` train / `3,344` clean validation rows excluding all `1,024` `nats_check` held-out rows), 644-token fixed-width JSON infill template with `n/a` null ask, pure token-level absorbing MDLM (`t ~ U(1e-3, 1)` antithetic, `1 / (t + 1e-6)` masked CE on the `324` slot tokens, table-free loss, slot shuffling, `±1/48` label noise, `15%` ask dropout), AdamW `(0.9, 0.98)`, `eps = 1e-6`, `wd = 0.01`, `grad_clip = 1.0`, EMA `0.999` with `min(0.999, (1 + step) / (10 + step))` warmup, global batch `128` (`micro_batch = 32`, `val_batch = 32`, `legality_batch = 16`, `1,673` steps/epoch), `1,000`-step warmup, **80-epoch Generalized Interpolating Discrete Diffusion (GIDD) cosine schedule** (`133,840` schedule steps), Colab L4 `float32` master weights + `amp_bf16`, per-epoch deterministic 8-stratum fixed-`t` validation (`26,752` evals/epoch), and per-epoch 64-team unconstrained table-free confidence-order legality logging (`ask = 0.53`, `guidance = 2.0`, `temperature = 1.0`, `128` passes, seed `12345`).

| Reader name | Code ID | Peak LR → floor | Schedule / screen stop | State at pre-registration |
| --- | --- | --- | --- | --- |
| **Peak 3e-4, floor 3e-5 (control)** | `enc_mdlm_full_17m` | `3e-4` → `3e-5` | 80-epoch cosine; full 80 epochs completed in `#504` | Completed (`val 0.306925` at ep 20, `0.300631` at ep 30, `81/320 = 25.3%` legal ep 16–20) |
| **Peak 5e-4, floor 5e-5** | `enc_mdlm_full_17m_lr5e4` | `5e-4` → `5e-5` | 80-epoch cosine; stop after epoch `20` to screen | To train on Colab L4 |
| **Peak 1e-3, floor 1e-4** | `enc_mdlm_full_17m_lr1e3` | `1e-3` → `1e-4` | 80-epoch cosine; stop after epoch `20` to screen | To train on Colab L4 |

## Contract (`build-experiment` step 1)

| Row | Locked specification |
| --- | --- |
| **Claim** | Raising the peak learning rate of pretrained Ettin 17M from `3e-4` (`3e-5` floor) to `5e-4` (`5e-5` floor) or `1e-3` (`1e-4` floor) on the identical 80-epoch cosine schedule reaches at least the control's epoch-30 deterministic validation loss (`≤ 0.300631`) by epoch `20` without a clear drop in epochs 16–20 pooled unconstrained legality (`81/320 = 25.3%`). **Refuted if:** neither new arm reaches `≤ 0.300631` at epoch 20 with no clear legality drop (or stops early for non-finite loss or 3 consecutive epochs worse than control after epoch 5). **Action if it holds:** resume the passing arm seamlessly from epoch `20` to `80` (same 80-epoch cosine schedule and resume state), evaluate it under `#504`'s 5-stage protocol, and carry the winning peak scaling forward into `#505` (Ettin 68M / 150M). **Action if refuted:** keep `3e-4` as the 17M recipe; slow convergence is not a learning-rate bottleneck. **Scope:** stops at optimization speed and unconstrained first-try legality on seed `0`; no battles run in the 20-epoch screen (battles run only if a continued arm later clears Gate A `≥ 50%` Stage 2 legality). |
| **Fields** | All `84` team values are generated inside the `644`-token fixed-width compact JSON infill template (`species`, `item`, `ability`, `nature`/Stat Alignment, `4` moves, `6` Stat Points × `6` Pokémon; `324` maskable value+`[PAD]` slot tokens). Nothing is copied; the `320` JSON scaffold and `Target win rate vs top meta teams: <ask>.` header tokens are fixed. |
| **Vocabulary** | Ettin's native `50,280`-token BPE vocabulary (`50,368` embedding table, `sha256: 9fd55248...`), table-free (`[MASK]` forbidden post-CFG only). Pokémon Champions Regulation M-B (`gen9championsvgc2026regmb`) names and legality are judged post-hoc via `inplace_prompt_grid.judge` and Showdown's validator (`validator-913da36`). |
| **Training teams** | `results/lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`): `214,055` training teams / `3,344` clean validation teams after excluding all `1,024` pinned `nats_check` held-out teams (`code/data/nats_check_1024.npz`, `sha256: 5a0878ed...`). Exact `0` overlap with held-out ranks `51–100`, `heldout_grid`, and `nats_check`. |
| **Scorer** | No battles in the 20-epoch screen. Primary: deterministic 8-stratum fixed-`t` validation loss (`26,752` evaluations/epoch on `3,344` clean validation rows, exact noise-free labels, fixed slot order, fixed per-`(row, stratum)` seed `20261130`, EMA weights). Co-primary guard: `inplace_prompt_grid.judge` + Showdown validator on `64` unconstrained blank-canvas teams/epoch (`ask = 0.53`, `guidance = 2.0`, `temperature = 1.0`, `128` passes, seed `12345`), pooled across epochs `16..20` (`n = 320` teams/arm). |
| **Search region** | Unconstrained blank-canvas generation (`324/324` slot tokens initially `[MASK]`, no legal construction tables, no repair, no rejection sampling). |
| **Settings** | **Scientific:** `(peak_lr, min_lr)` = `(3e-4, 3e-5)` control vs `(5e-4, 5e-5)` vs `(1e-3, 1e-4)`. **Nuisance:** none varied (`seed = 0`). **Fixed:** pretrained `ettin-encoder-17m@98760745`, global batch `128`, `micro_batch = 32`, `val_batch = 32`, `legality_batch = 16`, `warmup_steps = 1000`, `epochs = 80` cosine schedule horizon (`stop_after_epoch = 20`), `weight_decay = 0.01`, `grad_clip = 1.0`, `ema_decay = 0.999` with warmup, `shuffle_slots = True`, `label_noise = 1/48`, `ask_dropout = 0.15`, `amp_bf16` on Colab L4. |
| **Plan** | Single-endpoint optimization speed test gated on legality preservation (not a Pareto battle frontier). **Primary pass criterion at epoch 20:** deterministic validation loss `≤ 0.300631` (matching control's epoch-30 loss `0.300631`, a `≥ 0.006294` gain over control's epoch-20 `0.306925` — equivalent to `≥ 10` epochs saved). **Co-primary guard:** epochs 16–20 pooled unconstrained legal share (`n = 320`) shows **no clear drop** vs. control's `81/320` (`25.31%`), operationalized as Newcombe 95% CI for `(arm − control)` having upper bound `≥ 0` (i.e. not strictly below zero). **Early-stopping rules (enforced in trainer):** (1) immediate stop on any non-finite (`NaN`/`inf`) training or validation loss (`stop_reason = non_finite_loss`); (2) stop if validation loss is strictly above control's validation loss at the same epoch for `3` consecutive epochs after epoch `5` (epochs `6..20`, `stop_reason = worse_than_control`); (3) standard plateau early stopping (`patience = 3`, `min_delta = 0.0`); (4) planned screen stop at epoch `20` (`stop_reason = scheduled_stop`). **Comparisons planned:** `Peak 5e-4, floor 5e-5` vs `Peak 3e-4, floor 3e-5 (control)` and `Peak 1e-3, floor 1e-4` vs `Peak 3e-4, floor 3e-5 (control)`. **Also reported every epoch:** `train_loss`, `val_value_ce`, `val_pad_ce`, all `17` `rule_shares` (authoritative JSON + Weights & Biases `rule_shares/<rule>`), `[PAD]` commit rank, mid-slot `[PAD]` rate, exact training copies, and epoch wall-clock time. |

## Noise floor and budget (`build-experiment` step 3)

- **Validation loss noise floor:** Evaluated with common random numbers on `26,752` fixed `(row, stratum)` masks per epoch. Around epoch `20`, control `enc_mdlm_full_17m` drops monotonically by `~0.0006–0.0009` per epoch (`0.3102 → 0.3092 → 0.3087 → 0.3077 → 0.3069 → 0.3061`). The required pass margin (`0.006294`, i.e., `0.306925 → 0.300631`) is `~8–10×` one epoch's change, well above mask-sampling noise (which is zero across arms at matched epochs because masks are fixed).
- **Legality noise floor (`n = 320` pooled across epochs 16–20):** At control `p = 81/320 = 25.31%` (Wilson 95% CI `[20.86%, 30.35%]`), single-arm standard error is `2.43 pp` and two-arm difference SE is `3.44 pp`. This gives `~80%` power at `α = 0.05` to detect a `~9.6 pp` legality drop (`25.3% → 15.7%`), and cannot reliably separate small `2–4 pp` shifts on one seed. Because epochs 16–20 come from sequential checkpoints of one run (autocorrelated weights), the Wilson/Newcombe CI is an approximate within-run interval; single-seed directional caveats apply.
- **Compute budget:** Two parallel Colab L4 sessions (`~16.8 min/epoch × 20 epochs ≈ 5.6 h` wall-clock per arm, `~11.2` L4-hours total if neither trips the early kill rule). Account balance at launch: `1,444.87` compute units (`0.00/hr` active burn before launch; two L4s burn ~`4–5` compute units/hr total, `< 2%` of balance).

## Prediction written before training

Written 2026-12-03 before either new arm starts:

| Question | Prediction | Confidence |
| --- | --- | --- |
| **Peak 5e-4, floor 5e-5** (`enc_mdlm_full_17m_lr5e4`) stability & epoch-20 validation loss | Stays finite and beats control (`0.3069`) across epochs `6–20`, landing near `0.3015–0.3040` at epoch `20` — faster than `3e-4` by ~4–8 epochs, but likely **narrowly missing** the `≤ 0.3006` (10-epoch) pass bar. | Medium |
| **Peak 1e-3, floor 1e-4** (`enc_mdlm_full_17m_lr1e3`) stability & epoch-20 validation loss | Runs noticeably noisier at `2×` above the `√batch`-scaled pretraining rate (`5e-4`); either trips the 3-consecutive-epochs-worse-than-control kill rule after epoch 5 or finishes epoch 20 at `0.304–0.312` (behind `5e-4` and short of `0.3006`). | Medium-High |
| Epochs 16–20 pooled legal teams (`n = 320`) | Neither arm lifts legality meaningfully above control (`25.3%`); `5e-4` lands within noise (`21–29%`), `1e-3` matches or drops slightly (`15–26%`), because `#504` showed 17M's legality ceiling is driven by simultaneous from-scratch commitment (`Stat Points > 66`, duplicate items, BPE item splicing) rather than optimizer step size. | High |

**What would refute this prediction:** either `5e-4` or `1e-3` cleanly beating `0.3006` at epoch 20 AND maintaining (or lifting) legality — showing learning rate really was leaving ≥ 10 epochs of convergence on the table — OR `5e-4` diverging / tripping the worse-than-control stop rule.

## Preflight probes (`build-experiment` step 2)

| Probe | Status | Evidence / reason |
| --- | --- | --- |
| **Ceiling** | Passed (`#504` reference) | Control `enc_mdlm_full_17m` dropped from `0.3069` (ep 20) to `0.2891` (ep 79), proving at least `0.0178` of reachable loss reduction beyond epoch 20 (`2.8×` the `0.0063` pass threshold). |
| **Round trip** | Passed (`#503` receipt) | Verified 0/256 fast-vs-slow token mismatches and 100% exact decode in `~/vgc-data/ettin_17m_preflight/preflight_17m.json`; identical data/tokenizer pipeline. |
| **Coverage** | Passed (`#503` receipt) | Verified 50,280-token Ettin BPE + zero quote crossings + 644-token alignment across all 101 numeric asks and `n/a`. |
| **Read teams** | Passed (`#503` + `#504` receipts) | 3 eye-read smoke decodes verified on MPS (`#503`) and Colab L4 CUDA (`#504`, `cuda_preflight_17m.json`); Stage 2 decoded teams audited in `#504`. |
| **Training smoke** | Passed (re-verified for `#547` code changes) | `16`-team blank-canvas memorization & `256`-team overfit verified in `#503`; new `--stop-after-epoch`, NaN kill guard, and 3-epoch worse-than-control kill guard unit-tested in `code/scripts/test_ettin_mdlm.py` before Colab launch. |
| **Controls** | Skipped (no battles in 20-epoch screen) | No Showdown battles run in the 20-epoch screen; Showdown validator (`validator-913da36`) is verified on real teams and used identically to `#504`. |
| **Invariance** | Passed (`#503` + `#504`) | Slot-order shuffling is enabled every training batch; validation uses fixed deterministic slot order and fixed masks identically across all three arms. |
| **Repeat** | Passed (unit-tested) | Training seed `0`, per-epoch RNG seeds (`seed * 100_003 + epoch`), mask generator (`seed * 1_000_003 + epoch`), validation mask seed (`20261130`), and legality seed (`12345`) are identical across arms. |
| **Separation** | Passed (`#503` receipt) | `0` overlap between `214,055` train, `3,344` clean val, `1,024` `nats_check` held-out, and ranks `51–100`. |
| **Condition** | Skipped (fixed ask `0.53` in 20-epoch screen) | Ask-conditioning sweep runs only if an arm passes and enters full evaluation. |
| **Copies** | Logged every epoch | `copied_share` against all `214,055` training teams is logged at every epoch (`0.0%` on control `enc_mdlm_full_17m`). |

## Note on `#547`'s fill-rule redraw prerequisite

Issue `#547` noted reading the `#504` fill-rule redraw (`ettin_redraw.zsh`) before starting. As of 2026-12-03 13:30 CST, `ettin_redraw.zsh` is still queued locally behind `#541`'s local MPS training run (`foul_play_ridge_214k_edm2_diag`), while both Colab L4 slots became free after `#504` finished. The owner explicitly requested launching `#547` on Google Colab now ("Please run this on google colab"). Once `ettin_redraw.zsh` posts on `#504`, its sampler findings will be interpreted alongside `#547`'s epoch-20 results.

## Deviations

- **Launch timing relative to `#504`'s fill-rule redraw (`ettin_redraw.zsh`):** As noted above, the owner explicitly requested running `#547` on Google Colab L4 while `ettin_redraw.zsh` remained queued locally behind `#541`'s local MPS training run (`foul_play_ridge_214k_edm2_diag`). No training, data, schedule, or stopping-rule setting deviated from the pre-registered contract.

## Results (2026-12-03, Colab L4 screen completed)

**Verdict: Neither higher learning rate passes the epoch-20 screen — keep `3e-4` (`3e-5` floor) for pretrained Ettin 17M (and do not raise the `#500` learning-rate scaling for `#505`).** Both new arms ran stably for all 20 epochs of the 80-epoch GIDD cosine schedule (`~1,002 s/epoch`, `~5.6 h` wall-clock each, `~31.4` compute units total across both L4s, zero NaNs, zero worse-than-control strikes, `0.0%` exact training copies, `0.0%` mid-slot `[PAD]`), and both VMs shut down automatically at `scheduled_stop`.

### Primary screen table (Epoch 20 of 80-epoch cosine schedule; pass bar = control epoch 30 `0.300631`)

| Arm | Code ID | Stop | Ep 20 val loss (`value CE` / `[PAD] CE`) | Delta vs control ep 20 | Control-equivalent epoch | Pooled legal, ep 16–20 (`n=320`) | Legality diff vs control (approximate Newcombe 95% CI) | Outcome |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| **Peak 3e-4, floor 3e-5 (control)** | `enc_mdlm_full_17m` | `epoch_cap` @ 80 (`#504`) | `0.306925` (`0.8022` / `0.0485`) | — | ep `20.0` | `81/320` (`25.3%`, `[20.9%, 30.3%]`) | — | Control baseline |
| **Peak 5e-4, floor 5e-5** | `enc_mdlm_full_17m_lr5e4` | `scheduled_stop` @ 20 | `0.304425` (`0.7960` / `0.0483`) | `-0.00250` (`+0.00379` above pass bar) | ~ep `23.5` (`+3.5` ep) | `63/320` (`19.7%`, `[15.7%, 24.4%]`) | `-5.6 pp` (`[-12.0, +0.9] pp`) | **Misses loss bar, trails legality** |
| **Peak 1e-3, floor 1e-4** | `enc_mdlm_full_17m_lr1e3` | `scheduled_stop` @ 20 | `0.304027` (`0.7942` / `0.0488`) | `-0.00290` (`+0.00340` above pass bar) | ~ep `24.0` (`+4.0` ep) | `58/320` (`18.1%`, `[14.3%, 22.7%]`) | **`-7.2 pp` (`[-13.5, -0.8] pp`)** | **Misses loss bar, loses legality** |

### Rule-by-rule violation shares (Epochs 16–20 mean across `320` unconstrained teams/arm; all rules ≥ 1% in any arm)

| Rule (`inplace_prompt_grid.RULES`) | Peak 3e-4 (control) | Peak 5e-4 | Peak 1e-3 | Direction at higher LR |
| --- | ---: | ---: | ---: | --- |
| `Stat Points over 66` | `48.8%` | `44.4%` | `48.8%` | Flat (~half of teams) |
| `a name Showdown does not know` | `28.1%` | `34.4%` | `33.8%` | **Higher (`+5.6` to `+6.3 pp`)** |
| `item used more than once` | `24.4%` | `32.8%` | `32.5%` | **Higher (`+8.1` to `+8.4 pp`)** |
| `not a Reg M-B item` | `25.9%` | `30.9%` | `31.9%` | **Higher (`+5.0` to `+6.0 pp`)** |
| `species used more than once` | `6.6%` | `10.6%` | `3.8%` | Mixed |
| `move the species can't learn` | `8.4%` | `3.1%` | `2.2%` | Lower (`-5.3` to `-6.3 pp`) |
| `not a Reg M-B move` | `2.2%` | `3.4%` | `1.2%` | Small / mixed |
| `ability the species can't have` | `1.2%` | `0.0%` | `0.0%` | Lower (`-1.2 pp`) |

### Rule-breaking log over training (epochs `1 → 5 → 10 → 15 → 20`, 64 unconstrained teams/epoch)

Full epoch-by-epoch curves for all 17 rules are saved in each run JSON, `~/vgc-data/ettin_17m_lr_sweep/report/lr_sweep_summary.json`, Weights & Biases (`rule_shares/<rule>`), and plotted in `~/vgc-data/ettin_17m_lr_sweep/report/figures/lr_sweep_rule_curves.html`:

| Rule | Peak 3e-4 (`ep 1 → 5 → 10 → 15 → 20`) | Peak 5e-4 (`ep 1 → 5 → 10 → 15 → 20`) | Peak 1e-3 (`ep 1 → 5 → 10 → 15 → 20`) |
| --- | --- | --- | --- |
| `Stat Points over 66` | `67.2 → 40.6 → 51.6 → 51.6 → 51.6%` | `57.8 → 54.7 → 50.0 → 39.1 → 31.2%` | `35.9 → 53.1 → 56.2 → 46.9 → 40.6%` |
| `a name Showdown does not know` | `20.3 → 21.9 → 40.6 → 35.9 → 14.1%` | `21.9 → 32.8 → 35.9 → 39.1 → 26.6%` | `14.1 → 39.1 → 31.2 → 37.5 → 39.1%` |
| `item used more than once` | `98.4 → 21.9 → 32.8 → 25.0 → 26.6%` | `100.0 → 32.8 → 21.9 → 34.4 → 39.1%` | `100.0 → 45.3 → 28.1 → 32.8 → 26.6%` |
| `not a Reg M-B item` | `12.5 → 10.9 → 40.6 → 31.2 → 14.1%` | `7.8 → 25.0 → 29.7 → 34.4 → 21.9%` | `10.9 → 20.3 → 29.7 → 35.9 → 34.4%` |
| `species used more than once` | `100.0 → 32.8 → 28.1 → 15.6 → 14.1%` | `100.0 → 15.6 → 20.3 → 10.9 → 6.2%` | `100.0 → 14.1 → 7.8 → 3.1 → 3.1%` |
| `move the species can't learn` | `18.8 → 1.6 → 1.6 → 3.1 → 4.7%` | `12.5 → 4.7 → 4.7 → 1.6 → 1.6%` | `42.2 → 4.7 → 0.0 → 0.0 → 0.0%` |

### Interpretation & scorecard against pre-registered predictions

- **Single-seed directional interpretation:** Raising peak LR from `3e-4` to `5e-4` or `1e-3` gave only a ~3.5–4.0 epoch head start on deterministic validation loss by epoch 20 (less than half the 10-epoch gain needed to reach `0.3006`). On this single seed (`0`), `5e-4` trailed control on pooled epochs 16–20 legality within approximate interval noise (`-5.6 pp`, `[-12.0, +0.9] pp`), while `1e-3` dropped further (`-7.2 pp`, approximate autocorrelated CI `[-13.5, -0.8] pp`). Across rules, higher LRs dropped single-Pokémon learnset errors (`move the species can't learn` `8.4% → 2.2%–3.1%`) faster, while cross-team duplicate items (`+8.1` to `+8.4 pp`), non-Reg M-B items (`+5.0` to `+6.0 pp`), and unknown BPE-spliced names (`+5.6` to `+6.3 pp`) were higher. Because this is a single-seed screen with approximate autocorrelated legality intervals, small differences are not established — what the screen shows is that raising the learning rate does not deliver the large speedup needed, pointing away from learning rate as the primary bottleneck on Ettin 17M.
- **Prediction scorecard:**
  - `5e-4` stability & epoch-20 loss: predicted finite, beating control, narrowly missing `0.3006` (`0.3015–0.3040`) → **Direction right, range missed** (landed at `0.3044`, slightly slower than the predicted `0.3015–0.3040` band).
  - `1e-3` stability & epoch-20 loss: predicted noisier/worse than `5e-4` (`0.304–0.312`) → **Partially surprised on stability** (`1e-3` stayed completely finite and slightly beat `5e-4` on validation loss at `0.3040`, at the lower edge of the predicted range).
  - Epochs 16–20 legality: predicted no lift above control (`25.3%`), with `5e-4` in `21–29%` and `1e-3` matching or dropping slightly (`15–26%`) → **Direction right; `5e-4` range missed** (`5e-4` landed at `19.7%`, slightly below `21–29%`; `1e-3` landed at `18.1%`, inside `15–26%`).
- **Artifacts:**
  - Live CoreWeave W&B runs: [Peak 3e-4 control (q6jtkxfp)](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/q6jtkxfp), [Peak 5e-4 (ekaj5ldc)](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/ekaj5ldc), [Peak 1e-3 (kzptgaib)](https://forge.coreweave.com/wandb/compress_rl/battle-factory-of-porygon-pi/runs/kzptgaib).
  - Local authoritative JSONs, checkpoints, and report: `~/vgc-data/ettin_17m_lr_sweep/` and `~/vgc-data/ettin_17m_lr_sweep/report/`.
  - Verified hosted figures gist: `https://gist.github.com/Rami-Ismael/6ffdfa1f6c3a47c67bc12a4174a7ce81`.

