# Pretrained Ettin 17M on bfloat16 weights: does a low learning-rate cooldown survive, and does the speed gain survive the safe optimizer?

Pre-registered 2026-12-10, before any run. Confirmatory for the adopt-or-skip verdict; the gradient-norm comparison is descriptive. One seed.

Ticket: [Evaluate pure bfloat16 weights with stochastic rounding or optimizer-resident float32 master weights on Pretrained Ettin 17M](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/629) (`#629`). Wayfinder map: [Preventing guided mode collapse and raising unguided legality in 17M BPE masked text diffusion](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/610) (`#610`).

## Question

Today's trainer keeps float32 weights and runs the forward and backward pass under bfloat16 autocast. Plain bfloat16 weights trained faster in the profiler. But a bfloat16 weight has 8 significant bits, so an update smaller than half its spacing rounds away. Can Pretrained Ettin 17M train on bfloat16 weights through a low learning-rate cooldown without losing validation loss or legality? And does the speed gain survive once the optimizer is made safe?

## Contract

| Row | Value |
| --- | --- |
| Claim | A bfloat16-weight mode with a safe update (a float32 master copy, or stochastic rounding) matches today's float32-weight training on final validation loss and unguided legality after a compressed cooldown to learning rate 0. It also keeps at least half of the unsafe bfloat16 speedup. A mode is refuted if its final `val_loss` or its 2,048-team illegal share falls outside the margins below, or if it keeps less than half the speedup. If the claim holds, the mode becomes the CUDA training default for `#610` runs. If not, training stays on float32 weights with autocast. The claim covers this model, this data and this schedule only. No battles run. |
| Fields | Unchanged from the cooldown run (`code/docs/ettin-17m-644-wsd-cooldown.md:60`). The model generates all 84 team values in the 644-token JSON canvas (324 maskable slot tokens). Nothing is copied. The 320 scaffold tokens and the ask header are fixed. |
| Vocabulary | Ettin's 50,280-token Byte-Pair Encoding vocabulary, table-free. `inplace_prompt_grid.judge` and Showdown's validator `validator-913da36` judge legality (`ettin-17m-644-wsd-cooldown.md:61`). |
| Training teams | The first 85,760 rows of `results/lossdata84_foul_play_ridge_214k.npz` (`sha256 91908441…`), which is 40.1% of the 214,055 training rows, selected with `--max-train-rows` (`_slice_dataset` in `ettin_mdlm_train.py` keeps the first N rows). Every arm gets the same rows in the same order. Validation keeps the 3,344 clean rows, with the 1,024 `nats_check` teams excluded (`ettin-17m-644-wsd-cooldown.md:62`). |
| Scorer | No battles. After every pass: deterministic 8-stratum validation loss of the float32 EMA (fixed mask seed `20261130`), and unguided 324-pass random-order legality on 64 teams (seed `12345`). At the end: unguided 324-pass random-order legality on 2,048 teams per arm from `ettin_mdlm_eval.py stage2`. Its seed, `20261202`, is fixed in `ettin_mdlm_eval.py:66`, so every arm decodes the same 2,048 seeds. |
| Search region | Blank canvas, all 324 slot tokens masked, `ask = n/a`, guidance 1.0, no tables, no repair, no rejection. |
| Settings | Scientific: weights mode (`--weights-mode`). Nuisance: CUDA run-to-run nondeterminism, which the repeat run measures. Fixed: everything under "Shared settings". |
| Plan | Two axes: training seconds per step and final `val_loss`. The 2,048-team illegal share is a second quality check. The decision is a non-inferiority test on quality plus a speed bar, set out under "Decision rule". This repo has no earlier frontier for bfloat16 weights: `code/docs/` holds only the float32-weights-with-autocast recipe (`ettin-encoder-diffusion.md:27`). Budget, noise floor and stopping rule follow below. |

## Arms

Every arm runs the forward and backward pass in bfloat16 and keeps a float32 EMA. The control gets bfloat16 through autocast; the other arms hold their weights in bfloat16. Names follow `.claude/skills/name-experiments/SKILL.md` and take the form "<how an update is handled>, <weight type> weights".

| Reader name | Code ID (run names) | `--weights-mode` | What it does |
| --- | --- | --- | --- |
| No rounding, float32 weights | `fp32_autocast` (`enc_mdlm_full_17m_bf16w_fp32_r1`, `enc_mdlm_full_17m_bf16w_fp32_r2`) | `fp32` with `--amp-bf16` | Control. Today's recipe, run twice with the same seed. CUDA training here is not bit-reproducible, so the two runs measure run-to-run noise. |
| Master copy, bfloat16 weights | `bf16_master` (`enc_mdlm_full_17m_bf16w_master`) | `bf16_master` | The optimizer keeps float32 weights and float32 AdamW moments. After each step, the masters round to nearest into the bfloat16 model. |
| Stochastic rounding, bfloat16 weights | `bf16_sr` (`enc_mdlm_full_17m_bf16w_sr`) | `bf16_sr` | AdamW runs in float32 on flat buffers, and the result is stochastically rounded into the bfloat16 weights. Updates smaller than one spacing still move the weights in expectation. |
| Nearest rounding, bfloat16 weights | `bf16_nearest` (`enc_mdlm_full_17m_bf16w_nearest`) | `bf16_nearest` | Positive control. The same path as stochastic rounding, but it rounds to nearest, so updates below half a spacing are lost. It should stall late in the cooldown. |

The mode definitions come from the module docstring of `code/scripts/ettin_mdlm_precision.py:1-18`. In the two rounding modes, the EMA averages the float32 weights before rounding (see the `_StochasticRoundingWeights` docstring in the same file).

## Starting checkpoint

`~/vgc-data/ettin_17m_644_wsd/enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd.pt` is the best EMA checkpoint of the 644-token constant-learning-rate trunk. On 2026-12-10 I checked it on disk against the run JSON beside it (`enc_mdlm_full_17m_allglobal_wsd.json`):

- `best_epoch` 75
- `best_metric_value` 0.4375 (unguided illegal share on 64 teams)
- `best_val_loss_at_best_epoch` 0.346857
- sha256 `e387fae3470f0118df310c439d3ace244f7bcba2fa036891fead632cb2f1714f`

The cooldown doc does not hold these results yet; its results section still says they will be filled in (`ettin-17m-644-wsd-cooldown.md:130`). The trunk trained at batch size 128 (`ettin-17m-644-wsd-cooldown.md:41`). This test runs at 256.

## Shared settings

- Schedule: `--lr-schedule wsd_sqrt --peak-lr 3e-4 --min-lr 0 --warmup-steps 0 --adam-beta2 0.99 --patience 0 --epochs 5`, with a fresh AdamW in every arm. The production cooldown ran the same way (config block of `enc_mdlm_full_17m_allglobal_wsd_cooldown.json`).
- Batch size 256 in one pass, with no gradient accumulation (owner decision 2026-12-08, `#610` body). 85,760 rows give exactly `85,760 / 256 = 335` full steps per pass (the step count in `_build_run_context`, `ettin_mdlm_train.py`). That makes 1,675 steps in total.
- The learning rate at step `s` is `3e-4 * (1 - sqrt(s / 1675))` (`code/src/lr_schedule84.py:46-57`). Of the 1,675 steps, 318 run below `3e-5` and 33 below `3e-6`. Pass 5 runs from `3.2e-5` down to `9e-8`.
- EMA decay 0.998. At batch size 256 this keeps the EMA half-life at 0.41 epochs (`ettin-17m-batch256-scaling.md:16,145`). Weight decay 0.01, gradient clipping 1.0, seed 0.
- Loss and data match the trunk (cooldown JSON config): all-global attention (`--global-attn-every-n-layers 1`), `--mask-mix 0,0,1`, `--loss-weighting inv_t`, shuffled slots and moves, validation slot shuffling, `±1/48` label noise and 15% ask dropout.
- `torch.compile` on, chunked cross-entropy at 2,048 tokens on, TF32 on, guided legality off (`--guided-legality-mode off`), and unguided random-order decoding.
- Every arm evaluates the same way: the float32 EMA is scored under bfloat16 autocast, as today. The epoch-0 entry, logged before the first step, must give the same `val_loss` in all five runs. A mismatch means the evaluation path changed with the weights mode, and the run stops.
- GPU memory: batch size 256 in one pass peaked at 49.3% of the L4's memory reserved (`ettin-17m-batch256-scaling.md:91`). `AGENTS.md` exempts a run whose per-pass batch size equals the global batch size from the 80% target. Validation and legality batch sizes still auto-tune to `--target-vram-frac 0.85` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Measured

After every pass, the trainer writes these to the run JSON and logs them to Weights & Biases (`rule_shares/<rule>` plus the other fields that `code/src/wandb_tracking.py` logs):

- deterministic `val_loss` of the float32 EMA;
- unguided 324-pass `illegal_share`, `unreadable_share`, `errors_per_team`, `effective_species` and all 17 `rule_shares`, on 64 teams;
- `grad_norm_mean` and `grad_norm_max` over the pass. These fields are new; before `#629` the JSON kept only the last step's `grad_norm`;
- `train_seconds` and `epoch_seconds`.

At the end of each arm, `stage2` scores 2,048-team unguided legality on `<run>_final.pt`, the EMA at the end of pass 5. It does not use the lowest-illegal-share checkpoint, so all arms compare at the same step count. `stage2` also reports the 1,024-team `nats_check` held-out loss.

Throughput comes from a separate run, not the parity runs. The `ettin_mdlm_profile.py` weights-mode sweep runs on one L4 at batch size 256, compiled, with chunked cross-entropy. In one process it times `fp32` with autocast first and last, and between them the unsafe pure-bfloat16 reference (bfloat16 AdamW state and a bfloat16 EMA, the arm `#620` measured), `bf16_master` and `bf16_sr`. It repeats the five timings on the eager model at batch size 64 with full cross-entropy, the `#620` setup, so the receipt can be read against the issue's figures. Each timing uses 30 steps (`--train-timing-steps 30`).

The issue's figures of `959.3 s/epoch` and `849.4 s/epoch` came from an eager run at batch size 64 without chunked cross-entropy ([`#620` comment 7531013941](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/620#issuecomment-7531013941), the two "batch=64 (no accum)" rows). On the compiled stack at batch size 256, the same comparison gave `753.5 s` with autocast against `700.7 s` with pure bfloat16, a gain of 52.8 s or 7.0% ([`#620` comment 7534510947](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/620#issuecomment-7534510947)). The sweep measures that gap again in one process instead of trusting either receipt.

## Why underflow should show here

Over the tensors of rank 2 or more, the checkpoint's median absolute weight is 0.0289 (read from `model_state_dict` on 2026-12-10). A bfloat16 number near 0.029 has a spacing of `2^-13 = 1.22e-4`, so nearest rounding drops any update smaller than `6.1e-5`. An AdamW step moves each element by at most about one learning rate. Once the learning rate falls below `6.1e-5`, nearest rounding starts dropping full-size steps on a median weight. That covers step 1,063 onward, or 612 of the 1,675 steps. Decoupled weight decay (`lr × 0.01 × w`, at most `8.7e-8` here) is lost on every step.

Zamirai et al. ([Revisiting BFloat16 Training](https://arxiv.org/abs/2010.06192), 2020) found that nearest rounding of weight updates causes this failure. They fixed it with stochastic rounding or with Kahan summation.

## Decision rule

1. Noise floor: `δ = |val_loss(r1) − val_loss(r2)|` at the end of pass 5. Baseline: `b = (val_loss(r1) + val_loss(r2)) / 2`.
2. Validation loss check. A bfloat16 arm passes if its final `val_loss ≤ b + max(δ, 0.0005)`. For scale, the full 15-epoch cooldown lowered `val_loss` from 0.346857 to 0.342098, a drop of 0.00476 (`enc_mdlm_full_17m_allglobal_wsd_cooldown.json`, epochs 0 and 15). The margin is about a tenth of what a full cooldown gains.
3. Legality check. The pooled baseline illegal share is the mean of the two baseline runs. A bfloat16 arm passes if the 95% Newcombe hybrid-score interval for (arm illegal share − pooled baseline illegal share) excludes +5 percentage points. Both baseline runs decode the same 2,048 seeds, so the interval counts the pooled baseline as n = 2,048, not 4,096.
4. Validity. The test can see underflow only if the nearest-rounding control fails check 2, fails check 3, or stalls. It stalls if its pass-5 drop in `val_loss` is less than half the baselines' mean pass-5 drop, while that mean drop exceeds `δ`. If the control passes both checks and does not stall, the result reads "underflow not visible on this schedule". In that case stochastic rounding is not adopted on this evidence. The master copy may still be adopted, because it updates float32 weights and float32 moments with the same fused AdamW as the baseline. Its gradients are still summed in bfloat16 (see Known limits).
5. Speed. Let `g_unsafe = t(fp32) − t(bf16_unsafe_reference)` and `g_mode = t(fp32) − t(mode)`, where `t` is the profiler's training seconds per step and `t(fp32)` is the mean of its two timings. A mode keeps its speed if `g_mode ≥ g_unsafe / 2`. If `g_unsafe` is no larger than twice the gap between the two `fp32` timings, there is no speedup to keep, and every mode is skipped.
6. Adopt a mode only if it passes checks 2, 3 and 5 and check 4 holds. Otherwise skip it and name the condition that failed. If both safe modes pass, prefer the faster one. If their training times fall within 1% of each other, prefer the master copy, which is deterministic and saves checkpoints that load as today's do.

How much the legality check can resolve: near the cooled checkpoint's 41.0% illegal share (`stage2_enc_mdlm_full_17m_allglobal_wsd_cooldown.json`, `unguided_256`, 105 of 256 illegal), one arm's standard error at 2,048 teams is 1.09 points. The difference between two such arms has a standard error of 1.54 points and a 95% half-width of 3.01 points. So a mode with no true effect passes the +5-point bound when its observed difference is below +1.99 points. Under the independent-samples approximation, that happens about 90% of the time. The shared seeds make the real variance smaller, so 90% is a floor. At 1,024 teams the same figure was 63%, which is why the check uses 2,048.

## Noise floor and budget

- Validation loss: the deterministic validator adds no mask-sampling noise (`ettin-17m-644-wsd-cooldown.md:86`). The repeat run measures the noise CUDA nondeterminism adds. One pair gives only one sample of that noise, which is why check 2 has a floor of 0.0005. A single training seed cannot measure seed-to-seed variance. Every arm shares seed 0 and the data order, so the arms differ only in weights mode.
- Per-pass legality at 64 teams moves in steps of 1.56 points, with a standard error near 6 points. It shows a trajectory and is not a test.
- Time per arm, estimated: a batch-size-256 epoch of 214,055 rows trained in about 452 s on an L4. That is a 480 s full epoch minus about 28 s of validation and legality (`ettin-17m-batch256-scaling.md:11,85`). At that rate 85,760 rows take about 181 s, and a pass with validation and 64-team legality takes about 210 s. Five passes, the epoch-0 evaluation and about 130 s of compile warm-up (`ettin-17m-batch256-scaling.md:83`) add up to about 20 minutes. The 2,048-team evaluation adds about 11 minutes: 256 unguided teams took 82.1 s (`legality_seconds` in `stage2_enc_mdlm_full_17m_allglobal_wsd_cooldown.json`).
- Total, estimated: 5 runs × 20 min + 5 evaluations × 11 min + 10 min of setup + 25 min of profiling ≈ 190 minutes of L4 time. At about 2.8 compute units per L4 hour (`ettin-17m-644-wsd-cooldown.md:88`), that costs about 9 compute units. `ettin-17m-learning-rate.md:45` implies 2.0 to 2.5 units per hour, which would bring it down to about 6 to 8. The balance is 1,031.66 compute units, with no active session (`~/vgc-data/whats_running.py`, 2026-12-10). Modal is not used: $41.24 is metered this cycle (same output).
- Stopping rule: each run stops at the end of pass 5 (`--patience 0`), with no early stop and no extension. The cooldown has a fixed length by design, as in production.

## Known limits

- One seed.
- 1,675 steps, against 25,095 in the production cooldown (15 epochs × 1,673 steps at batch size 128). Production spends 4,768 steps below `3e-5` and 499 below `3e-6`, against 318 and 33 here, so slow drift over a full cooldown goes untested.
- The trunk trained at batch size 128, and this test runs at 256. It also keeps the `3e-4` peak, not the `4.24e-4` locked for batch-size-256 trunks (`ettin-17m-batch256-scaling.md:143`). The lower rate makes underflow more likely, which suits this test.
- In the bfloat16 modes, gradients add up in bfloat16 before the optimizer upcasts them. Chunked cross-entropy runs one backward pass per 2,048 masked tokens, about 20 per step at batch size 256, so the LM head and the tied embedding sum about 20 chunk gradients in bfloat16. The control sums them in float32. A synthetic 20-chunk check during code review put the relative error at 0.55%, against 0.17% for one final rounding. This is a difference between the control and every bfloat16 arm, the master copy included, and gradient accumulation would add to it.
- The first 85,760 rows form one fixed subset. If the table's row order is not random, the subset is not a uniform sample. Every arm uses the same subset.
- In the production cooldown, `val_loss` rose from 0.346857 to 0.348221 in the first epoch before it fell (cooldown JSON, epochs 0 and 1). Expect the same bump in pass 1 here.

## Launch

First check the queue with `python3 ~/vgc-data/whats_running.py`, and wait behind anything running. The run root is `~/vgc-data/ettin_17m_bf16_weights_629/`, new and never reused. The Weights & Biases group is `ettin-17m-bf16-weights-629`. The throughput sweep runs first, because it also shows whether the bfloat16 modes compile and run on the L4 before any parity arm spends time. Then the arms run one at a time, each on a fresh L4 session, in the order `r1`, `bf16_master`, `bf16_sr`, `bf16_nearest`, `r2`, so the two control runs bracket the others.

The supervisor template below takes one call per arm. The supervisor uploads the local `--init-from-checkpoint` file to the VM, checks its SHA-256, and always passes `--amp-bf16`; the trainer applies autocast to training only in `fp32` mode and to evaluation in every mode.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=~/vgc-data/ettin_17m_bf16_weights_629
python3 code/scripts/colab_ettin_supervisor.py \
  --session ettin17m_bf16w_629 --gpu L4 --max-active-sessions 1 \
  --bundle "$ROOT/ettin_17m_colab_bundle.tar.gz" --runs-root "$ROOT" \
  --scale 17m --init-mode pretrained \
  --arm enc_mdlm_full_17m_bf16w_<id> --reader-name "<reader name>" \
  --init-from-checkpoint ~/vgc-data/ettin_17m_644_wsd/enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd.pt \
  --epochs 5 --cooldown-epochs 0 --global-batch 256 --max-train-rows 85760 \
  --lr-schedule wsd_sqrt --peak-lr 3e-4 --min-lr 0 --warmup-steps 0 \
  --adam-beta2 0.99 --ema-decay 0.998 --weight-decay 0.01 --grad-clip 1.0 --patience 0 \
  --best-metric unguided_illegal_share --stop-metric val_loss \
  --global-attn-every-n-layers 1 --mask-mix 0,0,1 --loss-weighting inv_t \
  --shuffle-moves --val-shuffle-slots --seed 0 \
  --compile --ce-chunk-tokens 2048 --tf32 --target-vram-frac 0.85 \
  --guided-legality-mode off --unguided-decoding-order random \
  --legality-steps 324 --unguided-legality-teams 64 \
  --weights-mode <fp32|bf16_master|bf16_sr|bf16_nearest> \
  --wandb-group ettin-17m-bf16-weights-629 \
  --stage2-checkpoint final --stage2-args "--n-teams 2048 --ask n/a --guidance 1.0" \
  --confirm-eye-read <12-char sha from preflight>
# Stage 2 scores <arm>_final.pt on 2,048 unguided teams; its standalone form is shown below.
```

The equivalent bare trainer command runs on the VM. Every flag appears in `ettin_mdlm_train.py --help` (checked 2026-12-10).

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python code/scripts/ettin_mdlm_train.py \
  --scale 17m --init-mode pretrained --device cuda --amp-bf16 \
  --table results/lossdata84_foul_play_ridge_214k.npz \
  --out-dir /content/outputs/ettin_17m_bf16_weights_629 \
  --run-name enc_mdlm_full_17m_bf16w_fp32_r1 \
  --reader-name "No rounding, float32 weights (run 1)" \
  --init-from-checkpoint /content/outputs/enc_mdlm_full_17m_allglobal_wsd.pt \
  --epochs 5 --cooldown-epochs 0 --global-batch 256 --micro-batch 256 --max-train-rows 85760 \
  --lr-schedule wsd_sqrt --peak-lr 3e-4 --min-lr 0 --warmup-steps 0 \
  --adam-beta2 0.99 --ema-decay 0.998 --weight-decay 0.01 --grad-clip 1.0 --patience 0 \
  --best-metric unguided_illegal_share --stop-metric val_loss \
  --global-attn-every-n-layers 1 --mask-mix 0,0,1 --loss-weighting inv_t \
  --shuffle-moves --val-shuffle-slots --seed 0 \
  --compile --ce-chunk-tokens 2048 --tf32 --auto-batch --target-vram-frac 0.85 \
  --guided-legality-mode off --unguided-decoding-order random \
  --legality-steps 324 --unguided-legality-teams 64 \
  --wandb-group ettin-17m-bf16-weights-629
# bf16 arms: add --weights-mode bf16_master|bf16_sr|bf16_nearest and keep --amp-bf16 (evaluation uses it).
```

The final 2,048-team legality check takes one call per arm. With `ask = n/a`, guidance 1.0 and random order on both streams, `stage2` reuses the guided draw as the unguided one (`ettin_mdlm_eval.py:494-500`), so it decodes the 2,048 teams only once. `--n-teams` takes any integer (`ettin_mdlm_eval.py:1839`), so 2,048 works.

```bash
python code/scripts/ettin_mdlm_eval.py stage2 \
  --checkpoint /content/outputs/ettin_17m_bf16_weights_629/<run>_final.pt \
  --table results/lossdata84_foul_play_ridge_214k.npz \
  --out /content/outputs/ettin_17m_bf16_weights_629/stage2_<run>_2048.json \
  --device cuda --amp-bf16 --n-teams 2048 --ask n/a --guidance 1.0 --steps 324 \
  --guided-decoding-order random --unguided-decoding-order random \
  --auto-batch --target-vram-frac 0.85
```

Throughput receipt, through the supervisor's `--profile-args` path (no preflight, trainer or Stage 2):

```bash
python3 code/scripts/colab_ettin_supervisor.py \
  --session ettin17m_bf16w_629_profile --gpu L4 --max-active-sessions 1 \
  --bundle "$ROOT/ettin_17m_colab_bundle.tar.gz" --runs-root "$ROOT/profile" \
  --scale 17m --arm weights_mode_sweep_l4 \
  --profile-args "--phases none --weights-mode-sweep --train-timing-steps 30 --global-attn-every-n-layers 1"
```

## Reporting

Post each arm's result on `#629` as a comment as soon as it finishes. Open with figures made with `storyboard-figures`, in light and dark versions, checked with `verify-figure-pages`. The numbers follow the figures. Planned figures:

- `val_loss` per pass for all five runs, with the noise band.
- A matrix of arms against the three checks (validation loss, legality, speed), each cell colored pass or fail.
- Training seconds per step against final `val_loss`, one point per arm, with intervals on both axes.

Every report shows the rule-breaking shares over the five passes. When all arms are in, post the Wayfinder resolution comment, close `#629`, and add one line to Decisions so far in `#610`.

## Preflight

Fill this in before launch, and save each result under `preflight` in the run JSON.

| Probe | Result |
| --- | --- |
| Ceiling | Skipped: no decoding or legality fix is under test, so the control sets the ceiling. |
| Round trip | |
| Coverage | |
| Read teams | |
| Training smoke | |
| Controls | Skipped: no battles. The nearest-rounding arm is this test's control. |
| Invariance | |
| Repeat | Covered by the control's second run. |
| Separation | |
| Condition | Skipped: unguided only, no ask. |
| Copies | Logged as `copied_share` every pass. |
| Epoch-0 match | All five runs log the same epoch-0 `val_loss`. |

## Deviations

Record every change of plan here, with its date and whether it came before or after any result.

- 2026-12-10, before any result: the queue script was renamed from `.zsh` to `.sh` and restarted during VM provisioning, because the waiting Foul Play battle queue for `#645` counts any `*.zsh` process as busy. The restart left one unused L4 session alive from 13:07 to about 13:21; it was released by hand.
- 2026-12-10, after the throughput sweep finished: the sweep's `profile_receipt.json` was not downloaded. The supervisor read a Colab CLI update notice where it expected the log tail, found no exit code, and stopped the VM. The full log was downloaded, with exit code 0 and the complete result table, so the throughput numbers come from `weights_mode_sweep_l4.log` (table copied to `weights_mode_sweep_l4/profile_summary_from_log.md`). The per-arm operator tables beyond the `aten::copy_` columns are lost. The supervisor now reads the exit code from the downloaded log when the tail has none. The sweep was not rerun.
- 2026-12-10, after the first control run: every arm overfits. Five passes over the first 85,760 rows raise `val_loss` from 0.34686 to about 0.3619, so there is no pass-5 drop and the "stalls" test in check 4 cannot be applied. The nearest-rounding control is judged on checks 2 and 3 only.
- 2026-12-10, after the first control run: the queue's Stage 2 arguments left out `--guided-decoding-order random`, so each arm also decoded 2,048 teams in confidence order (about 14 minutes per arm). The flag was left as it was so all five arms stay comparable. The verdict uses only the random-order unguided decode.
- 2026-12-10, during the master-copy arm: the laptop slept during Stage 2 and the VM was lost. The supervisor then looped on a fresh VM that lacked the matched-epoch checkpoint. The queue was stopped, the supervisor was patched to keep a matched-epoch file that is already on the laptop, and the queue was relaunched at 17:29. The rescored final EMA checkpoint is identical, tensor for tensor, to the one saved before the sleep. The laptop slept again at the start of the stochastic-rounding arm (18:10 to 19:09); the supervisor retried on a fresh VM and training started at 19:16 with no partial state reused.
- 2026-12-10, at the owner's request, before the parity verdict: a batch-size-512 timing sweep was added after the queue (`--weights-mode-batch 512`), to test whether the memory bfloat16 weights free can buy a faster step on the L4. It does not enter the decision rule.

## Throughput result (2026-12-10, NVIDIA L4, one process)

Compiled model with chunked cross-entropy at batch size 256, 30 timed steps per arm. Source: `~/vgc-data/ettin_17m_bf16_weights_629/weights_mode_sweep_l4.log`.

| Arm | ms per step | Projected epoch (s) | Gain over control mean (ms) | Share of unsafe gain kept | Optimizer ms per step | `aten::copy_` ms and calls per step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No rounding, float32 weights (control, first) | 573.8 | 480.2 | | | 4.5 | 2.26, 27 |
| No rounding, float32 weights (control, last) | 578.3 | 484.0 | | | 4.6 | 2.26, 27 |
| Unsafe reference: nearest rounding, bfloat16 AdamW state and EMA | 505.5 | 423.1 | 70.5 | 100% | 3.2 | 1.71, 15 |
| Master copy, bfloat16 weights | 506.5 | 423.9 | 69.6 | 99% | 5.3 | 1.71, 15 |
| Stochastic rounding, bfloat16 weights | 513.4 | 429.7 | 62.6 | 89% | 12.9 | 1.71, 15 |

The control mean is 576.0 ms per step and its two timings differ by 4.6 ms, so the unsafe gain of 70.5 ms is well above twice that gap. Both safe modes pass check 5. The master copy trains 12.1% faster than the control mean and stochastic rounding 10.9% faster. On the eager model at batch size 64 (the `#620` setup) the control took 963.5 and 963.8 s per epoch against 959.3 in `#620`, the unsafe reference 869.1, the master copy 870.2 and stochastic rounding 894.8.


## Parity result (2026-12-10, NVIDIA L4)

Verdict: adopt the master copy (`--weights-mode bf16_master`). Both safe modes pass every check; the master copy is the faster of the two and the deterministic one.

Five passes at batch size 256 from `enc_mdlm_full_17m_allglobal_wsd.pt`, each scored on its float32 EMA after pass 5. Sources: `enc_mdlm_full_17m_bf16w_<arm>/enc_mdlm_full_17m_bf16w_<arm>.json` and `stage2_enc_mdlm_full_17m_bf16w_<arm>_final.json` under `~/vgc-data/ettin_17m_bf16_weights_629/`.

| Arm | Final `val_loss` | Illegal teams of 2,048 | Illegal share | Difference from pooled control, 95% Newcombe interval | Mean gradient norm, pass 5 | Training seconds per pass | Peak GPU memory allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No rounding, float32 weights (control), run 1 | 0.36190 | 949 | 46.3% | | 0.1545 | 197.3 | 10.7 GB |
| No rounding, float32 weights (control), run 2 | 0.36191 | 978 | 47.8% | | 0.1545 | 200.6 | 10.7 GB |
| Master copy, bfloat16 weights | 0.36194 | 938 | 45.8% | −1.25 (−4.30 to +1.81) | 0.1545 | 174.2 | 9.4 GB |
| Stochastic rounding, bfloat16 weights | 0.36223 | 961 | 46.9% | −0.12 (−3.18 to +2.93) | 0.1541 | 175.2 | 9.5 GB |
| Nearest rounding, bfloat16 weights (positive control) | 0.35641 | 1,018 | 49.7% | +2.66 (−0.40 to +5.71) | 0.1488 | 172.9 | 9.5 GB |

The checks, in the order of the decision rule:

1. Noise floor. `δ = 0.000008` and `b = 0.361903`, so the validation-loss limit is `b + 0.0005 = 0.362403`.
2. Validation loss. All three bfloat16 arms are under the limit. The master copy is 0.00004 above `b` and stochastic rounding 0.00033 above it.
3. Legality. The pooled control illegal share is 47.05%. Both safe modes have intervals that end below +5 points. Nearest rounding's interval reaches +5.71, so it fails.
4. Validity. The nearest-rounding control fails check 3, so the test can see lost updates. The margin is thin: its interval also includes zero, and the two control runs, which share every seed and end 0.00001 apart in `val_loss`, differ by 1.4 points of illegal share between themselves. The clearer sign of lost updates is how far the weights moved. Nearest rounding's `val_loss` moved 0.00955 from the start against 0.01504 for the control (63%), and its pass-5 gradient norm is 0.1488 against 0.1545. The low `val_loss` is not a win: every arm overfits (see Deviations), and lost updates mean less overfitting. Check 2 is one-sided, so it could not catch this.
5. Speed. Both safe modes keep more than half of the unsafe gain (99% and 89%, Throughput result above). In the parity runs the master copy trains 12.4% faster than the control mean of 198.9 s per pass and stochastic rounding 11.9% faster.
6. Both safe modes pass. In the profiler the master copy is 1.4% faster than stochastic rounding (506.5 against 513.4 ms per step), so the rule picks the master copy.

What this does not show: the runs trained on 40% of the rows for five passes with one training seed, so the result covers a compressed cooldown, not a full production run. Gradients are still summed in bfloat16 in both safe modes (Known limits).

## Batch size 512 timing (2026-12-10, NVIDIA L4, one process)

Added at the owner's request (see Deviations). Batch size 512 costs the same per team as batch size 256 within timing noise, so batch size 256 stays. Source: `weights_mode_sweep_l4_b512/profile_receipt.json`.

| Arm | Projected epoch (s), batch size 256 | Projected epoch (s), batch size 512 | ms per step, batch size 512 | Reserved GPU memory, batch size 512 |
| --- | ---: | ---: | ---: | ---: |
| No rounding, float32 weights (control, first) | 480.2 | 484.2 | 1155.6 | 94.9% |
| No rounding, float32 weights (control, last) | 484.0 | 497.1 | 1186.4 | 94.9% |
| Unsafe reference: nearest rounding, bfloat16 AdamW state and EMA | 423.1 | 448.4 | 1070.2 | 79.9% |
| Master copy, bfloat16 weights | 423.9 | 449.2 | 1072.0 | 80.9% |
| Stochastic rounding, bfloat16 weights | 429.7 | 444.6 | 1061.2 | 81.2% |

Time per step doubles with the batch size, so the L4 is saturated at batch size 256. Only speed was measured; no training or legality run used batch size 512.

The two columns above come from different L4 machines, and the gap between them (about 6% for the bfloat16 arms) is not a batch-size effect. A rerun of the batch size 256 sweep on 2026-12-11 (`weights_mode_sweep_l4_b256_receipt/profile_receipt.json`) timed the master copy at 438.7 s per epoch and the float32 control at 484.4 and 506.4, so batch size 512 is within −2% to +3.5% of batch size 256 per team across arms. The float32 control timed twice in one process differs by 4.5%, which is as large as those differences. In the per-operation breakdown only flash attention costs more per team at batch size 512 (about 8% more, 1.5% of a step); cross-entropy, matrix multiplies and layer norms cost the same.

## Full bfloat16 arm (2026-12-11, NVIDIA L4)

Added after the verdict at the owner's request ("Why not use full bfloat16"), so it is not part of the pre-registered rule. `--weights-mode bf16_full` keeps bfloat16 weights, bfloat16 AdamW moments and a bfloat16 EMA; EMA checkpoints are saved upcast to float32. Same recipe as the five parity runs. Run: `enc_mdlm_full_17m_bf16w_full`.

| Arm | Final `val_loss` | Illegal teams of 2,048 | Illegal share | Difference from pooled control, 95% Newcombe interval | Mean gradient norm, pass 5 | Training seconds per pass | Peak GPU memory allocated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bfloat16 weights, AdamW state and EMA (unsafe diagnostic) | 0.35528 | 1,025 | 50.0% | +3.00 (−0.06 to +6.06) | 0.1488 | 175.7 | 9.2 GB |

It fails check 3 (the interval reaches past +5), sits beside the nearest-rounding control, and is no faster than the master copy (174.2 s). Its `val_loss` moved 0.00842 from the start, 56% of the control's 0.01504. The verdict is unchanged.

## Batch size 512 quality test

Added 2026-12-11 at the owner's request, after the timing sweep showed batch size 512 takes the same time per pass. Runs repeat the parity recipe (5-pass cooldown, same data, 2,048 unguided teams) with `--global-batch 512` and `--weights-mode bf16_master`, at the cooldown's learning rate (3e-4) and at 1.41 times it (4.24e-4).

The first pair (`enc_mdlm_full_17m_bf16w_b512_lr300`, `enc_mdlm_full_17m_bf16w_b512_lr424`) trained with gradient accumulation, two halves of 256 per step: the memory tuner probes with float32 weights, where 512 in one step runs out of memory on the L4. The owner asked for no gradient accumulation, so the supervisor gained a `--micro-batch` flag and the pair was rerun with 512 in one step (`enc_mdlm_full_17m_bf16w_b512_single_lr300`, `enc_mdlm_full_17m_bf16w_b512_single_lr424`).

| Run | Batch size | Batch per optimizer step | Learning rate | Illegal share, 2,048 teams | Difference from pooled float32 control, 95% interval | Validation loss after 5 passes | Training seconds per pass | Peak reserved GPU memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Float32 weights (control, pooled) | 256 | 256 | 3e-4 | 47.05% | | 0.36190 | 199.0 | 10.7 GB |
| Master weights | 256 | 256 | 3e-4 | 45.80% (938) | −1.25 (−4.30 to +1.81) | 0.36194 | 174.2 | 9.4 GB (42%) |
| Master weights, gradient accumulation | 512 | 2 × 256 | 3e-4 | 46.39% (950) | −0.66 (−3.71 to +2.39) | 0.36000 | 177.1 | 10.4 GB (46%) |
| Master weights, gradient accumulation | 512 | 2 × 256 | 4.24e-4 | 46.24% (947) | −0.81 (−3.86 to +2.25) | 0.36178 | 183.4 | 10.4 GB (46%) |
| Master weights, no gradient accumulation | 512 | 512 | 3e-4 | 48.05% (984) | +1.00 (−2.06 to +4.06) | 0.36001 | 172.0 | 18.6 GB (82%) |
| Master weights, no gradient accumulation | 512 | 512 | 4.24e-4 | 47.85% (980) | +0.81 (−2.25 to +3.86) | 0.36178 | 174.4 | 18.6 GB (82%) |

- Legality: every batch size 512 run ends below the +5 point bound. The two runs without gradient accumulation sit 1.6 points above the two accumulated runs and 2.1 to 2.3 points above batch size 256. A gap that size between two runs of 2,048 teams has a 95% interval of about ±3 points, and the two float32 control runs differ by 1.4, so it is not a detected difference.
- Accumulated and single-step runs reach the same validation loss to four decimals (0.36000 and 0.36001; 0.36178 and 0.36178). The weights are near identical, so the 1.6-point legality gap is sampling noise from tiny weight differences, not a training effect.
- Learning rate: multiplying by 1.41 brings validation loss back to the batch size 256 value. Legality is the same at both rates.
- Time and memory: 512 in one step takes 172 to 174 seconds per pass, the same as batch size 256 (174.2), and uses 82% of the L4's memory.

Owner decision, 2026-12-11: train at batch size 512 in one step, no gradient accumulation. The owner's reasons: it is slightly faster (172.0 against 174.2 seconds per pass at 3e-4, about 1%) and it reaches a lower validation loss (0.36001 against 0.36194). The illegal share is 2.1 to 2.3 points higher than at batch size 256, inside the ±3 point noise between two runs. A batch size 512 run on the L4 needs `--global-batch 512 --micro-batch 512 --weights-mode bf16_master`; without `--micro-batch 512` the memory tuner falls back to gradient accumulation.

Reading: batch size 512 is safe for legality in this cooldown; the speed and validation loss gains are small. Limits: one seed per run, a 5-pass cooldown from a trained checkpoint and not a full training run, and no float32 control at batch size 512.
