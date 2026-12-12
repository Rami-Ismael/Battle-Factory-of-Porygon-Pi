# Learning rate for Pretrained Ettin 17M at batch size 512

Issue: [Pick the learning rate for Pretrained Ettin 17M at batch size 512](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/692) (`#692`). Written 2026-12-11, before launch.

## Why

On 2026-12-11 the owner chose batch size 512 in one step, with no gradient accumulation, after the cooldown test in `ettin-17m-bf16-weights-629.md`. That test started from a trained checkpoint. The learning rate for training from the pretrained encoder at batch size 512 is untested. `ettin-17m-batch256-scaling.md` (`#625`) locked 4.24e-4 at batch size 256.

## Runs

Both repeat the 20-epoch screen of `#625` (same data, seed 0, constant learning rate after warmup, AdamW betas 0.9 and 0.98, per-epoch validation and 64 unguided random-order teams) on a Google Colab L4, with `--weights-mode bf16_master` and `--global-batch 512 --micro-batch 512`.

| Run | Run name | Batch size (per optimizer step) | Steps per epoch | Peak learning rate | Warmup steps | EMA decay |
|---|---|---:|---:|---:|---:|---:|
| Unchanged 4.24e-4, batch size 512 | `enc_mdlm_full_17m_b512_lr424e4` | 512 (512) | 419 | 4.24e-4 | 250 | 0.996 |
| Scaled 6.0e-4, batch size 512 | `enc_mdlm_full_17m_b512_lr600e4` | 512 (512) | 419 | 6.0e-4 | 250 | 0.996 |
| Reference from `#625`: 4.24e-4, batch size 256 | `enc_mdlm_full_17m_b256_lr424e4` | 256 (256) | 837 | 4.24e-4 | 500 | 0.998 |

Warmup steps halve (128,000 training teams either way) and the EMA decay is squared (0.998² = 0.996), so both cover the same number of training teams as at batch size 256. The reference is not rerun.

## Decision rule

Set before launch, the same as `#625`.

1. A run is eligible if every loss is finite, it trains 512 in one step at or below 85% reserved GPU memory, and its legal share over epochs 16 to 20 (320 unguided teams) is not clearly below the reference: the upper end of the Newcombe 95% interval for the difference is at or above 0.
2. Among eligible runs the lower epoch-20 validation loss wins. If the two are within 0.0005, the lower illegal share over epochs 16 to 20 wins.
3. If neither is eligible, report the gap and ask the owner.

## Prediction

Both runs trail the reference on epoch-20 validation loss, because they take half as many optimizer steps (`#625` saw +0.0018 for the same halving). The scaled 6.0e-4 run trails by less. Legality stays within 5 points of the reference for both. Refuted if 6.0e-4 has a clearly lower legal share, as 5e-4 did at batch size 128 in `#547`.

## Limits known before launch

- The reference ran on Modal with float32 weights. `#629` showed master weights match float32 in a 5-epoch cooldown, not in a run from the pretrained encoder.
- One seed, 20 epochs, no cooldown. A 320-team difference in legal share has a 95% interval of about ±7 points.
- AdamW beta2 stays at 0.98. Two papers suggest lowering it when the batch size doubles; that is not tested here.

## Result (2026-12-11, both runs finished 21:30)

Both runs trained 512 in one step (`micro_batch = 512` on every epoch, 82.3% peak reserved GPU memory), with no non-finite loss.

| Run | Epoch-20 validation loss (difference from reference) | Legal teams, epochs 16 to 20 | Difference in legal share from reference, 95% interval | Lowest illegal share (epoch) | Unreadable teams, epochs 16 to 20 | Training seconds per epoch | Eligible |
|---|---:|---:|---:|---:|---:|---:|---|
| Reference: 4.24e-4, batch size 256 (Modal, float32 weights) | 0.36556 | 97/320 (30.3%) | | 62.5% (19) | 5 | 465 | |
| Unchanged 4.24e-4, batch size 512 | 0.36946 (+0.00391) | 74/320 (23.1%) | −7.2 (−14.0 to −0.3) | 71.9% (19) | 6 | 451 | No: legal share clearly below the reference |
| Scaled 6.0e-4, batch size 512 | 0.36713 (+0.00157) | 90/320 (28.1%) | −2.2 (−9.2 to +4.8) | 62.5% (19) | 5 | 443 | Yes |

Winner by the pre-registered rule: **Scaled 6.0e-4, batch size 512**, the only eligible run.

Validation loss and unguided illegal share at epochs 1, 5, 10, 15 and 20 (64 teams per epoch):

| Run | Epoch 1 | Epoch 5 | Epoch 10 | Epoch 15 | Epoch 20 |
|---|---|---|---|---|---|
| Reference: 4.24e-4, batch size 256 | 0.5022 / 100% | 0.3945 / 87.5% | 0.3772 / 82.8% | 0.3708 / 82.8% | 0.3656 / 68.8% |
| Unchanged 4.24e-4, batch size 512 | 0.5524 / 100% | 0.4076 / 96.9% | 0.3834 / 81.2% | 0.3750 / 79.7% | 0.3695 / 81.2% |
| Scaled 6.0e-4, batch size 512 | 0.5228 / 100% | 0.3994 / 90.6% | 0.3799 / 81.2% | 0.3727 / 73.4% | 0.3671 / 70.3% |

Against the prediction:

- Both runs trail the reference on validation loss, and 6.0e-4 trails by less: **confirmed**. The 6.0e-4 gap (+0.0016) is the same size as the gap `#625` found when going from batch size 128 to 256 (+0.0018).
- Legality within 5 points of the reference for both: **refuted for 4.24e-4**, which is 7.2 points lower with an interval that excludes 0. 6.0e-4 is 2.2 points lower, inside noise.
- 6.0e-4 hurting legality, as 5e-4 did at batch size 128: **not seen**. 6.0e-4 is 5.0 points above 4.24e-4 (interval −1.8 to +11.7).

Limits: the reference ran on a different machine (Modal) with float32 weights, so the 5% per-epoch speed difference is not a clean batch-size effect. One seed. At equal epochs batch size 512 takes half as many optimizer steps and is still about 1.5 epochs behind batch size 256 on validation loss at epoch 20.
