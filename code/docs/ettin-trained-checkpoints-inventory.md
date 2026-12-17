# Inventory of trained Pretrained Ettin masked diffusion checkpoints

As of 2026-12-16, the project holds 26 local Ettin masked diffusion training runs under `~/vgc-data/ettin_*` and zero active Ettin training jobs on Google Colab or Modal.

The latest full cooled model ready for evaluation is `enc_mdlm_full_17m_b512_wsd_cooldown.pt`, `sha256` `a6a35232f9f6`, finished on 2026-12-16 at 05:31 CST from [Train clean Pretrained Ettin 17M baseline with fixed MDLM loss, batch size 512, and WSD cooldown](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/728). It is the first and only full Ettin checkpoint trained after the 2026-12-11 Masked Diffusion Language Model loss fixes and single-pass batch-size-512 defaults.

## Latest checkpoints by role

The table below compares the primary Ettin checkpoints on disk across all 26 runs, verified directly from each run's JSON receipt and checkpoint SHA-256 hash.

| Role | Run ID and checkpoint SHA-256 | Finished CST | Scale and recipe | Epochs | Best val loss | Best unguided illegal share | Primary source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Latest full cooled model, fixed MDLM loss | `enc_mdlm_full_17m_b512_wsd_cooldown`, `a6a35232f9f6` | 2026-12-16 05:31 | `17M`, all-global, fixed `weighted_ce`, batch 512, `lr = 6.0e-4`, `bf16_master`, `wsd_sqrt` cooldown | 80 + 15 | 0.34379 at ep 15 | 39.1% at ep 13 | `~/vgc-data/ettin_17m_b512_wsd/enc_mdlm_full_17m_b512_wsd/enc_mdlm_full_17m_b512_wsd_cooldown.json` |
| Plateau parent of fixed MDLM model | `enc_mdlm_full_17m_b512_wsd`, `11d8f19ef984` | 2026-12-16 05:27 | `17M`, all-global, fixed `weighted_ce`, batch 512, `lr = 6.0e-4`, `bf16_master`, `wsd_constant` | 80 of 80 | 0.34798 at ep 80 | 46.9% at ep 79 | `~/vgc-data/ettin_17m_b512_wsd/enc_mdlm_full_17m_b512_wsd/enc_mdlm_full_17m_b512_wsd.json` |
| Earlier pre-fix full cooled model | `enc_mdlm_full_17m_allglobal_wsd_cooldown`, `84d68f02de28` | 2026-12-10 09:07 | `17M`, all-global, pre-fix `1/t`, batch 128, `lr = 3e-4`, `wsd_sqrt` cooldown | 80 + 15 | 0.34210 at ep 15 | 37.5% at ep 15 | `~/vgc-data/ettin_17m_644_wsd/enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd_cooldown.json` |
| Plateau parent of cooled model | `enc_mdlm_full_17m_allglobal_wsd`, `e387fae3470f` | 2026-12-10 09:03 | `17M`, all-global, `1/t`, batch 128, `lr = 3e-4`, `wsd_constant` | 80 of 80 | 0.34622 at ep 80 | 43.8% at ep 75 | `~/vgc-data/ettin_17m_644_wsd/enc_mdlm_full_17m_allglobal_wsd/enc_mdlm_full_17m_allglobal_wsd.json` |
| Latest trained calibration winner | `enc_mdlm_full_17m_b512_lr600e4`, `7c3b448e8e8f` | 2026-12-11 21:25 | `17M`, `1/t`, single-pass batch 512, `lr = 6.0e-4`, `bf16_master`, `wsd_constant` | 20 of 20 | 0.36713 at ep 20 | 62.5% at ep 19 | `~/vgc-data/ettin_17m_batch512_lr_692/enc_mdlm_full_17m_b512_lr600e4/enc_mdlm_full_17m_b512_lr600e4.json` |
| Latest trained calibration control | `enc_mdlm_full_17m_b512_lr424e4`, `2782778924be` | 2026-12-11 21:27 | `17M`, `1/t`, single-pass batch 512, `lr = 4.24e-4`, `bf16_master`, `wsd_constant` | 20 of 20 | 0.36946 at ep 20 | 71.9% at ep 19 | `~/vgc-data/ettin_17m_batch512_lr_692/enc_mdlm_full_17m_b512_lr424e4/enc_mdlm_full_17m_b512_lr424e4.json` |
| Latest bfloat16 cooldown check | `enc_mdlm_full_17m_bf16w_master`, `e7e769fc465a` | 2026-12-10 17:45 | `17M`, `1/t`, batch 256, `lr = 3e-4`, `bf16_master`, 5-ep cooldown from ep 75 | 5 of 5 | 0.34686 at ep 0 | 40.6% at ep 4 | `~/vgc-data/ettin_17m_bf16_weights_629/enc_mdlm_full_17m_bf16w_master/enc_mdlm_full_17m_bf16w_master.json` |
| Batch-256 calibration winner | `enc_mdlm_full_17m_b256_lr424e4`, `b2e0c784c3dc` | 2026-12-09 18:43 | `17M`, `1/t`, single-pass batch 256, `lr = 4.24e-4`, `wsd_constant` | 20 of 80 | 0.36556 at ep 20 | 62.5% at ep 19 | `~/vgc-data/ettin_17m_batch256_625/enc_mdlm_full_17m_b256_lr424e4/enc_mdlm_full_17m_b256_lr424e4.json` |
| Earlier cooled reference, retired objective | `enc_mdlm_full_17m_phase_bundle_cd50`, `70e44cec6f1a` | 2026-12-04 22:11 | `17M`, all-global, flat loss, `50/20/30` mask mix, batch 128, `wsd_sqrt` | 50 + 10 | 0.35374 at ep 10 | Not logged | `~/vgc-data/ettin_17m_phase_change/enc_mdlm_full_17m_phase_bundle_cd50/enc_mdlm_full_17m_phase_bundle_cd50.json` |
| Original baseline Pretrained Ettin 17M | `enc_mdlm_full_17m`, `057846ee83be` | 2026-12-03 12:25 | `17M`, default ModernBERT sliding window, batch 128, `lr = 3e-4` | 80 of 80 | 0.28913 at ep 79 | Not logged | `~/vgc-data/ettin_17m_runs/enc_mdlm_full_17m/enc_mdlm_full_17m.json` |
| Largest scale attempt | `enc_mdlm_full_68m`, `bd9b29aed957` | 2026-12-04 14:25 | `68M`, `jhu-clsp/ettin-encoder-68m`, batch 128, `lr = 2e-4`, stopped early | 1 of 80 | 0.43610 at ep 1 | Not logged | `~/vgc-data/ettin_scale_runs/enc_mdlm_full_68m/enc_mdlm_full_68m.json` |

## Evaluated performance of the latest cooled model

The table below gives the 256-team Stage 2 evaluation receipts for `enc_mdlm_full_17m_allglobal_wsd_cooldown.pt`, `sha256` `84d68f02de28`, across 324 passes on seed `20261202`.

| Sampling condition | Device and precision | First-try legality | Distinct line-ups | Effective species | Top line-up share | Exact copies | Gate A | Receipt file |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unconditional `ask = None`, `g = 1.0`, random order | CUDA `bfloat16`, batch 48 | 59.0%, 151 of 256 | 231 | 43.35 | 5.5% | 0.0% | Not gated | `~/vgc-data/ettin_17m_644_wsd/stage2_enc_mdlm_full_17m_allglobal_wsd_cooldown.json` |
| Guided `ask = 0.53`, `g = 2.0`, confidence order | CUDA `bfloat16`, batch 48 | 100.0%, 256 of 256 | 5 | 6.70 | 72.3% | 0.0% | Fail | `~/vgc-data/ettin_17m_644_wsd/stage2_enc_mdlm_full_17m_allglobal_wsd_cooldown.json` |
| Guided `ask = 0.53`, `g = 2.0`, random order | MPS `float32`, batch 16 | 91.0%, 233 of 256 | 101 | 12.02 | 47.8% | 0.0% | Pass | `~/vgc-data/ettin_17m_644_wsd/random_guided_test/guided_random_256.json` |

The 1,024-team unconditional diffusion loss check on this checkpoint measures `0.34728` on CUDA `bfloat16` and `0.34720` on MPS `float32`. Because the guided confidence-order and random-order runs used different devices and sample batch sizes, [Pre-register and train Pretrained Ettin 17M on the 644-token JSON canvas with all-global attention, clean 1/t ELBO, and early-stopped WSD cooldown](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/580#issuecomment-7655699427) notes that a matched-device rerun is still needed to attribute the full line-up gap to decoding order alone.

## Complete inventory of all 24 local Ettin runs

Every trained Ettin directory on disk under `~/vgc-data/` breaks down into seven experiment groups:

- `ettin_17m_batch512_lr_692`, 2 runs finished 2026-12-11. Two 20-epoch constant-rate screens from `jhu-clsp/ettin-encoder-17m` at single-pass batch size 512 with `--weights-mode bf16_master`. Peak learning rate `6.0e-4` won at 90 legal teams in 320 unguided draws across epochs 16 to 20 and 0.36713 epoch-20 validation loss, while unchanged `4.24e-4` reached 74 of 320 and 0.36946.
- `ettin_17m_bf16_weights_629`, 10 runs finished 2026-12-10 and 2026-12-11. Short 5-epoch `wsd_sqrt` cooldown probes starting from epoch 75 of `enc_mdlm_full_17m_allglobal_wsd` to compare float32 weights, bfloat16 master weights, stochastic rounding, nearest rounding, full bfloat16 state, and batch size 512. On 2,048 unguided teams, `--weights-mode bf16_master` reached 54.20% legality, 1,110 of 2,048, matching the two float32 controls at 53.66% and 52.25%.
- `ettin_17m_644_wsd`, 2 runs finished 2026-12-10. The current production `17M` plateau run over 80 epochs plus its 15-epoch `wsd_sqrt` cooldown. This checkpoint is included in the active Stage 0 screen tracked in [Run battle-free 3-seed tables-off BPE sampling screen on Pretrained Ettin 17M and the cooled end-padded BPE checkpoint](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/585).
- `ettin_17m_batch256_625`, 3 runs finished 2026-12-09. Twenty-epoch single-pass batch-size-256 scaling screens against batch size 128. Square-root scaled `4.24e-4` tied the batch-128 control at 97 legal teams in 320 unguided draws and 62.5% lowest illegal share before batch size 512 superseded 256.
- `ettin_17m_phase_change`, 2 runs finished 2026-12-04. Eighty-epoch plateau plus 10-epoch cooldown from epoch 50 using flat loss weighting and `50/20/30` grouped masking. Both are kept as frozen historical references after the 2026-12-11 decision retired non-standard objectives.
- `ettin_scale_runs`, 1 run stopped 2026-12-04. `enc_mdlm_full_68m` completed only epoch 1 of 80 on `jhu-clsp/ettin-encoder-68m`. No `150M` run has been trained, though `~/vgc-data/ettin_68m_colab_bundle.tar.gz` and `~/vgc-data/ettin_150m_colab_bundle.tar.gz` exist on disk.
- `ettin_17m_lr_sweep` and `ettin_17m_runs`, 4 runs finished 2026-12-03. Initial 80-epoch pretrained and random-init `17M` baselines plus 20-epoch `5e-4` and `1e-3` learning-rate probes under ModernBERT's original sliding-window attention.

## MDLM loss-fix provenance

Every one of the 24 local Ettin runs predates the 2026-12-11 MDLM objective fixes recorded in [mdlm-objective-agent-errors.md](mdlm-objective-agent-errors.md). Direct checks of `git_commit` inside each run's JSON receipt confirm that none of the checkpoints on disk include `block_mask_logit` or independent per-slot `antithetic_t`:

- `enc_mdlm_full_17m_allglobal_wsd_cooldown.json` trained at commit `373a97c25987`, before the MDLM loss fix merged.
- `enc_mdlm_full_17m_bf16w_b512_single_lr424.json` and `enc_mdlm_full_17m_b512_lr600e4.json` both trained at commit `5264c6f02dde`, also before the MDLM loss fix merged.
- Sampling already blocked `[MASK]`, so recorded legality and battle results stand, but validation loss curves from all 24 runs are not directly comparable to new runs trained after the fix.

## Live compute and remote volume check

Verified on 2026-12-15 against primary status sources:

- `python3 ~/vgc-data/whats_running.py` reports 0 active Google Colab runtimes and 1 unrelated Modal job for `proto_jaxtyping_beartype_bench.py`.
- `modal volume ls vgc-textdiff` lists only earlier Qwen and profiling directories, with no Ettin checkpoints newer than local `~/vgc-data/`.
- [Pre-register and train Pretrained Ettin 17M on the 644-token JSON canvas with the typical GIDD cosine schedule, all-global attention, and clean 1/t ELBO](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/584) remains open and has not launched yet.
