# Three departures from MDLM in the Ettin training loss, written by AI agents

Recorded 2026-12-11. The Ettin masked diffusion trainer (`code/scripts/ettin_mdlm_objective.py`) is meant to train with the loss from MDLM, *Simple and Effective Masked Diffusion Language Models* (Sahoo et al., 2024). A line-by-line comparison with MDLM's reference code (`kuleshov-group/mdlm`, `diffusion.py`) found three places where the agent-written trainer did something else. Errors 1 and 2 came in with the first trainer commit, `3962b6ea` (2026-12-01, "Build Ettin 17M MDLM trainer, sampler, preflight, and Colab L4/A100 bundle (#503)"). Error 3 came in with `baa5e4ec` (2026-12-03, #559). All three are implementation errors and are now fixed.

The owner's rule from this review: use MDLM as published, and do not invent new training ideas.

## Error 1: the loss let the model predict `[MASK]` as the clean token

| | |
|---|---|
| **MDLM** | `_subs_parameterization` sets the `[MASK]` logit to `-inf` before the loss ("zero masking"). The clean token is never `[MASK]`, so no probability goes to it. |
| **What the agents wrote** | Cross-entropy over the full vocabulary, `[MASK]` included. `[MASK]` was blocked only at sampling time (`ettin_mdlm_sample.py`), not in the training or validation loss. |
| **Effect** | The training and validation loss included probability the model put on an impossible answer, so it was not MDLM's loss. Sampling never chose `[MASK]`, so generated teams were not directly affected. |
| **Fix** | `ettin_mdlm_checkpoint.block_mask_logit` sets the `[MASK]` logit to `-inf` on every loss path: the sparse masked-token head, the chunked head (eager and `torch.compile`), and validation. |
| **Test** | `test_mask_logit_never_changes_the_loss`: raising the `[MASK]` logit by 50 leaves the loss unchanged on the sparse and chunked paths. The reference-loss tests now block `[MASK]` the same way. |

## Error 2: stratified `t` shared one random offset across the batch

| | |
|---|---|
| **MDLM** | `_sample_t` with antithetic sampling: split `[0, 1)` into `B` equal slots and draw one independent point inside each slot, `u_k = (rand_k / B + k / B) mod 1`. |
| **What the agents wrote** | One random offset shared by the whole batch, `u_k = (offset + k / B) mod 1`, so the `B` values were always exactly `1/B` apart. Carried over from the earlier 84-field trainer. |
| **Effect** | Each batch still covered every masking level once, but the spacing was fixed instead of random within each slot. This is a different estimator from MDLM's, not a large change to training. |
| **Fix** | `antithetic_t` now draws one independent point per slot, as MDLM does. Rows are still shuffled afterwards so a micro-batch slice is not sorted by `t`; rows are exchangeable, so the shuffle does not change the distribution. |
| **Test** | `test_antithetic_t_matches_mdlm_sample_t`: exactly one `t` per slot, with different positions inside the slots. |

## Error 3: a flat loss weight (`uniform`) instead of MDLM's 1/t

| | |
|---|---|
| **MDLM** | Each row's masked cross-entropy is weighted by `dsigma / expm1(sigma)`, which is exactly `1/t` for the log-linear schedule. This makes the loss a bound on negative log-likelihood, and every masking level counts equally per token. |
| **What the agents wrote** | A `--loss-weighting uniform` option that put a flat weight of `2.0` on every masked token, added in `baa5e4ec` for the bundled #559 run and used as that run's setting (`50/20/30` masking with flat `w(t) = 2.0`). |
| **Effect** | Rows with many masked tokens (high `t`) dominated the loss, rows with few (low `t`) barely trained, and the loss was no longer MDLM's bound. The #559 run trained on this loss, so its result does not test MDLM; it was also bundled with three other changes. The trunk (#580 onwards) went back to `inv_t`. |
| **Fix** | The option is gone: `LOSS_WEIGHTINGS` is now `('weighted_ce',)`, asking for `uniform` raises an error, and the #559 supervisor and preflight smoke configs now use `weighted_ce`. The 1/t weighting was named `inv_t` until 2026-12-12, when it took SDDC's selector name `weighted_ce`; `inv_t` is still accepted, so older commands and checkpoints keep working. |
| **Test** | The reference-loss test checks that `uniform` is rejected by both `compute_mdlm_loss` and `EttinMdlmObjective`. |

## Still different from MDLM, on purpose or too small to matter

- MDLM masks each token with probability `(1 − 10⁻³)·t`; the trainer uses `t`. With `t ≥ 10⁻³` the two differ by at most 0.1%.
- The trainer weights by `1 / (t + 10⁻⁶)` instead of exactly `1/t`, to avoid dividing by zero.
- Ask conditioning with `ask_dropout` (classifier-free guidance) and random-order unmasking for checkpoint selection are owner decisions about conditioning and sampling, not part of MDLM's loss.

## Not yet fixed

`code/scripts/net84_bpe_train.py` (the small from-scratch BPE trainer) has its own copy of the shared-offset `antithetic_t` and computes cross-entropy without blocking `[MASK]`. It needs the same two fixes before its next run.

## What this means for earlier results

Every Ettin run before this change (#504 onwards) trained on the agent-written loss. Their loss curves are not directly comparable with runs after this change, because the validation loss now excludes `[MASK]`. Legality and battle results come from sampling, which already blocked `[MASK]`, so they stand as recorded.
