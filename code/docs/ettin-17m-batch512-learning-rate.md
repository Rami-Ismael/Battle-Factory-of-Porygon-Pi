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
