---
title: Checkpoint selection by lowest unguided illegal share
status: implemented
created_at: 2026-12-07
updated_at: 2026-12-08
issues: [499, 505, 572, 619]
---

## Problem Statement

Training loops in this repository currently select the saved best checkpoint (`{run_name}.pt`) by lowest held-out validation loss (`val_loss` or `val_unweighted_ce`), coupling best-checkpoint selection and early-stopping patience inside a single `EarlyStopper`.

Validation loss measures token-level cross-entropy under masked-diffusion noise, not whether full generated teams obey the rules of Pokémon Champions VGC 2026 Regulation M-B (`gen9championsvgc2026regmb`). In `#566`, **BPE 50,280-vocab, 1 tied head, end-padded `[EOS]`** (`net84_bpe50k_endpad_shuffled`) showed this divergence directly: validation loss fell through epoch 80 (`0.4302 -> 0.4301 -> 0.4300`), yet table-free unconstrained first-try legality peaked earlier (`64.1%` guided / `34.4%` unguided) and then dropped to `46.9%` guided / `4.7%` unguided by epoch 80 as early `[EOS]` confidence-order commits truncated teams inward. Selecting checkpoints by validation loss therefore kept a worse rule-following model than an earlier epoch from the same training run.

**Owner decision (2026-12-07):** *"We measure the checkpoint of model base on the lowest illegal share instead of loss rate because illegal share show the model is following the rule of the dataset instead of loss."*

## Scope

**In scope:** Every future training run on the standard Byte-Pair Encoding (BPE) text diffusion stack (`AGENTS.md`, 2026-12-05):

- `code/scripts/ettin_mdlm_train.py` (Ettin `17M` / `68M` / `150M` full fine-tuning and WSD cooldown, `#499`, `#505`, `#543`)
- `code/scripts/net84_bpe_train.py` (from-scratch 6-layer BPE diffusion trainer; `#572` will add the WSD schedule and cooldown path on top of this selection contract)
- Any future text diffusion trainer once it logs per-interval rule-breaking shares (including `code/scripts/masked_lora_trainer.py` after `#467`)

**Out of scope:**

- Legacy atomic `Net84` discrete diffusion (`code/src/train84.py`) and already-completed `#504`/`#547`/`#559`/`#566` checkpoints. Those remain frozen as historical reference baselines and are never retroactively overwritten.
- Early-stopping patience and Warmup–Stable–Decay (WSD) cooldown triggers. Those stay on deterministic validation loss (see Selection Rule below).
- Dedicated ablation experiments comparing validation-loss-selected vs. illegal-share-selected trunk checkpoints (explicitly skipped per owner decision on 2026-12-07; adopt lowest unguided `illegal_share` directly).

## Selection Rule

### 1. Decouple checkpoint selection from early stopping

Every standard BPE text diffusion trainer maintains two independent trackers:

1. **Checkpoint selector (`CheckpointSelector`):** Decides which epoch overwrites the deliverable best checkpoint `{run_name}.pt` and sets `best_epoch`, `best_metric`, `best_metric_value`, and the tie-break metadata.
2. **Early stopper (`EarlyStopper`):** Watches smooth deterministic held-out validation loss (`val_loss` by default, or `val_unweighted_ce` via `--stop-metric`) solely to trigger plateau early stopping (`patience`, `early_stopping_threshold`), WSD cooldown transitions (`#572`), and `ControlCurveGuard`. It records `best_val_loss` and `best_val_loss_epoch` separately from `best_epoch`.

**Why decoupled:** Early in training, `illegal_share` can remain flat at `1.0` (`100%` illegal) for `3+` epochs while validation loss falls steeply, and on `n = 64` sampled teams it moves in discrete `1/64 = 1.5625%` steps. Driving early stopping from `illegal_share` would risk halting runs at epoch 3 while still at `100%` illegal or stopping on finite-sample noise. Decoupling lets training run until validation loss plateaus while guaranteeing `{run_name}.pt` is the best rule-following checkpoint seen along the trajectory.

### 2. Default stream: unguided illegal share (`ask = None`, `guidance = 1.0`, random order)

By default across all standard BPE text diffusion trainers (`best_metric = 'unguided_illegal_share'`):

- Unguided table-free generation (`ask = None`, `guidance = 1.0`, `tables = False`, `repair = False`, fixed per-team seed) **must run at every evaluation epoch** (`unguided_legality_teams >= 1`, default `64`) using **random-order unmasking (LLaDA Algorithm 4, `unguided_decoding_order = 'random'`)** (`#619`).
- Selecting on **unguided** `illegal_share` prevents Classifier-Free Guidance (`guidance = 2.0`) mode collapse from selecting a checkpoint that gains guided legality by collapsing onto a handful of high-win line-ups (`effective_species` collapse). Using **random-order** unmasking on the unguided stream prevents high-confidence `[PAD]` / `[EOS]` token lock-in from masking true generative quality (in `#613`, switching unguided decoding from confidence order to random order lifted legality from `0.0%` to `34.4%` on the 17M pretrained Ettin Warmup–Stable–Decay checkpoint and from `7.8%` to `25.0%` on the 17M `[CLS]`-anchored BPE checkpoint without changing weights).
- Guided legality (`illegal_share` at `ask`, `guidance = 2.0`) continues to be logged every epoch using **confidence-order** unmasking by default (`guided_decoding_order = 'confidence'`), and `--unguided-decoding-order confidence`, `--guided-decoding-order random`, or `--best-metric guided_illegal_share` / `val_loss` / `val_unweighted_ce` remain available only as explicit CLI overrides for targeted ablations or legacy reproductions.
- Per-team seeded unmasking permutations (keyed strictly by `(row_seed, 'order')`) and per-team seeded Gumbel noise ensure `unguided_illegal_share`, `unreadable_share`, `errors_per_team`, and `commit_rank` are strictly invariant to `legality_batch` (matching `AGENTS.md`'s CUDA VRAM auto-batching contract). Under random order, only the positions chosen for that step are projected through the LM head (`[B, k_eff, d] -> [B, k_eff, V]` for Ettin, `[B, 1, d] -> [B, 1, V]` for from-scratch BPE 50k).

### 3. Lexicographic ranking and tie-breaking

At each evaluated epoch, `CheckpointSelector` (owned by `TrainingSelection`) forms a 4-element minimization tuple from the selected stream (default: unguided) and deterministic validation loss:

```python
key = (illegal_share, unreadable_share, errors_per_team, val_loss)
```

where:

1. `illegal_share` — fraction of the `n` unguided sampled teams breaking at least one Regulation M-B / Showdown rule (`0.0` = all legal, `1.0` = all illegal).
2. `unreadable_share` — fraction of the `n` unguided sampled teams that fail to parse as a 6-Pokémon team (`0.0` = all parseable, `1.0` = all unreadable). Placed ahead of `errors_per_team` because unparseable or `[EOS]`-truncated samples count only `1` parse error whereas readable illegal teams accumulate `>= 1` Showdown errors; putting `unreadable_share` second prevents untrained epoch-0 garbage or inward `[EOS]` truncation from outranking readable teams.
3. `errors_per_team` — mean total rule violations per sampled team on the **same** unguided batch (counting `max(1, len(showdown_errors))` for readable illegal teams so Regulation M-B failures never score `0`). Breaks ties among checkpoints with identical `illegal_share` and `unreadable_share` using a strictly rule-based signal.
4. `val_loss` — deterministic held-out validation loss. Breaks remaining ties when legality, readability, and average error counts all match (including early all-unreadable epochs or multiple `0.0`-error epochs).

**Update rule:**

- All four tuple values, `val_loss`, `stop_metric`, and (for epochs `>= 1`) `train_loss` must be finite floats. If any tracked value is `NaN` or infinite (including at epoch `0`), abort cleanly with `stop_reason = 'non_finite_loss'` without updating `TrainingSelection` or overwriting `{run_name}.pt`.
- The first evaluated epoch (epoch `0` in `ettin_mdlm_train.py`, epoch `1` in `net84_bpe_train.py`) initializes `best_key` and saves `{run_name}.pt`.
- Every subsequent epoch overwrites `{run_name}.pt` **if and only if** `key < best_key` under strict Python lexicographic comparison. On an exact 4-way tie, the earlier checkpoint is kept.
- For explicit legacy overrides (`best_metric` in `('val_loss', 'val_unweighted_ce')`), the comparison key reduces to `(metric_value,)` so legacy behavior stays reproducible.

### 4. Warmup–Stable–Decay (WSD) cooldown handoff (`#572` and `ettin_mdlm_train.py`)

- The constant-LR trunk triggers cooldown via `EarlyStopper` on deterministic validation loss (`patience = 3`, cap `80` epochs).
- Cooldown initializes weights directly from `{trunk_run_name}.pt`, which is the trunk's **lowest unguided `illegal_share` checkpoint** (with the tie-breakers above), rather than the trunk's lowest-loss epoch. This avoids starting cooldown from a late epoch already degraded by early `[EOS]` truncation. Per owner decision (2026-12-07), adopt this directly without running a separate trunk-selection ablation experiment.
- Cooldown itself selects its final deliverable `{cooldown_run_name}.pt` using the same lowest unguided `illegal_share` rule.
- *Note:* `ettin_mdlm_train.py` already implements `wsd_constant`, `wsd_sqrt`, and `--init-from-checkpoint`; `#572` will add WSD schedule + cooldown initialization to `net84_bpe_train.py` on top of this selection contract.

## Implementation Decisions

- **Deep `TrainingSelection` coordinator in `code/src/early_stopping.py`:** Add `CheckpointSelector` and `TrainingSelection` alongside the existing standalone `EarlyStopper` (kept intact for legacy `diffusion84.py` / `masked_lora_trainer.py`).
  - `TrainingSelection.observe_entry(index, entry, *, step=None, train_loss=None) -> StepDecision` validates finiteness across `train_loss`, `val_loss`, `stop_metric`, and the 4-tuple selection key before mutating state, tracks true run-wide `min_val_loss` / `min_val_loss_epoch` independently of `stop_metric`, and updates both `EarlyStopper` and `CheckpointSelector`.
  - `TrainingSelection.summary()` returns canonical top-level fields (`best_epoch`, `best_metric`, `best_metric_value`, `best_selection_key`, `best_illegal_share`, `best_unreadable_share`, `best_errors_per_team`, `best_val_loss_at_best_epoch`, `stop_metric`, `best_stop_metric_value`, `best_stop_metric_epoch`, `best_val_loss`, `best_val_loss_epoch`).
  - `TrainingSelection.state_dict()` / `load_state_dict()` / `load_legacy_stopper_state()` use plain JSON/`weights_only=True`-safe primitives and guard against hydrating illegal-share metrics from legacy stopper-only resume files.
  - `selection_key_from_entry(entry, best_metric)` reads unguided metrics from either `entry['unguided_legality']` (`ettin_mdlm_train.py`) or `entry['unguided']` (`net84_bpe_train.py`), raising `ValueError` if required fields are missing.
- **`code/scripts/ettin_mdlm_train.py`, `code/scripts/ettin_mdlm_sample.py`, & `code/scripts/ettin_mdlm_eval.py` (`#619`):**
  - Default `TrainConfig.best_metric` and `--best-metric` to `'unguided_illegal_share'`; `--stop-metric` defaults to `--best-metric` when it is a loss metric (`val_loss` / `val_unweighted_ce`), else `'val_loss'`.
  - Default `TrainConfig.unguided_legality_teams` and `--unguided-legality-teams` to `None`, resolving in `__post_init__` to `int(legality_teams)` (`64` in production, matching smoke/unit `legality_teams` without 32x test blowup). Reject `best_metric == 'unguided_illegal_share'` when `unguided_legality_teams == 0`.
  - Default `unguided_decoding_order = 'random'` (`--unguided-decoding-order`) and `guided_decoding_order = 'confidence'` (`--guided-decoding-order`) in `TrainConfig`, `ettin_mdlm_eval.py stage2`, and WSD cooldown handoff. Keep paired `seed = cfg.legality_seed` for unguided legality draws.
- **`code/scripts/net84_bpe_train.py` (`#619`):**
  - Add `best_metric: str = 'unguided_illegal_share'` (`--best-metric`), `stop_metric: str = 'val_loss'` (`--stop-metric`), `unguided_decoding_order: str = 'random'` (`--unguided-decoding-order`), `guided_decoding_order: str = 'confidence'` (`--guided-decoding-order`), and optional `--prepend-cls` to `RunConfig` and CLI, wired through `TrainingSelection`. Random-order unmasking permutes strictly over maskable positions `[prefix_len, seq_len)` so an unmasked `[CLS]` anchor at position `0` stays fixed (`commit_rank[:, 0] == -1`).
- **`code/scripts/ettin_mdlm_checkpoint.py` & conditional resume provenance:**
  - `save_ema_checkpoint` stores `best_epoch`, `best_val_loss` (always run-wide minimum `val_loss`), `best_val_loss_at_best_epoch`, `best_metric`, `best_metric_value`, `best_selection_key`, `best_illegal_share`, `best_unreadable_share`, `best_errors_per_team`, `guided_decoding_order`, and `unguided_decoding_order`.
  - `load_ema_checkpoint` preserves read-only compatibility with legacy `#504`/`#547`/`#559` checkpoints that omit newer fields (defaulting `best_metric` to `'val_loss'`, `best_epoch` to `epoch`, and `guided_decoding_order` / `unguided_decoding_order` to `'confidence'`).
  - `save_resume_state` / `load_resume_state` persist both `stopper_state` and `selection_state`, deriving missing legacy `stop_metric` from saved `best_metric` when it is in `('val_loss', 'val_unweighted_ce')` and defaulting missing legacy `unguided_decoding_order` / `guided_decoding_order` to `'confidence'` so legacy runs refuse silent order splicing unless resumed with explicit `--unguided-decoding-order confidence`.
  - `_resume_provenance` emits legality provenance keys (`unguided_legality_teams` / `legality_teams`, `unguided_decoding_order` / `guided_decoding_order`, `legality_seed`, `legality_steps`) conditionally only when `best_metric` depends on them.
- **Run JSON, Weights & Biases (`code/src/wandb_tracking.py`), evaluation (`ettin_mdlm_eval.py`), and Colab supervisors (`colab_ettin_supervisor.py`, `colab_net84_bpe_supervisor.py`):**
  - Both Colab supervisors omit `--unguided-decoding-order` and `--guided-decoding-order` by default so trainers inherit their own defaults automatically, and forward them when explicitly overridden. `colab_ettin_supervisor.py` also forwards optional `--best-metric`, `--stop-metric`, and explicit `--unguided-legality-teams` and logs `best_illegal_share` in sync/terminal lines.
  - `wandb_tracking.py` adds `best_metric`, `best_metric_value`, `best_selection_key`, `best_illegal_share`, `best_unreadable_share`, `best_errors_per_team`, `best_val_loss_at_best_epoch`, `best_stop_metric_value`, `best_stop_metric_epoch`, `best_val_loss_epoch`, `stop_metric`, `guided_decoding_order`, and `unguided_decoding_order` to summary metrics, and disambiguates best-epoch snapshots as `best_guided_*` and `best_unguided_*` so guided and unguided metrics never collide.
  - `ettin_mdlm_eval.py` surfaces `best_metric`, `best_metric_value`, `best_selection_key`, `best_illegal_share`, `best_unreadable_share`, `best_errors_per_team`, and `best_val_loss_epoch` in Stage 1 summaries, and records `decoding_order` in both `unconstrained_256` (default `'confidence'`) and `unguided_256` (default `'random'`) Stage 2 blocks.
  - `ettin_mdlm_preflight.py` exercises the default `best_metric='unguided_illegal_share'` and `unguided_decoding_order='random'` path in its phase-bundle trunk + cooldown smoke preflight.
- **Compute & VRAM impact:**
  - Unguided sampling (`guidance = 1.0`, `n = 64`) runs a single forward pass per diffusion step (half the compute and peak activation memory of guided `guidance = 2.0` CFG). Reusing the CUDA autotuned `--legality-batch` (probed under guided CFG) is strictly VRAM-safe with zero extra OOM risk.

## Testing Decisions

All tests run on CPU without network access and are registered in `code/scripts/ci_tests.txt`:

1. **`CheckpointSelector` & `TrainingSelection` ordering and tie-breaking (`code/scripts/test_early_stopping.py`):**
   - Strictly lower `illegal_share` wins even when readability, errors, and `val_loss` worsen.
   - Equal `illegal_share` breaks by strictly lower `unreadable_share` (preventing untrained epoch-0 garbage or `[EOS]` truncation from outranking readable teams with `>= 2` Showdown errors).
   - Equal `illegal_share` and `unreadable_share` breaks by strictly lower `errors_per_team`, then strictly lower `val_loss`.
   - Exact 4-way ties keep the earlier epoch (`is_best == False`).
   - Non-finite elements raise `RuntimeError` in `CheckpointSelector` and return `non_finite=True` without mutating state in `TrainingSelection`.
   - `state_dict()` / `load_state_dict()` round-trip through JSON and `torch.load(..., weights_only=True)`, and `load_legacy_stopper_state()` refuses illegal-share metrics.
2. **Decoupled selection vs. early stopping (`test_ettin_mdlm.py`, `test_net84_bpe.py`):**
   - Monotonically falling `val_loss` with `unguided_illegal_share` bottoming at epoch 1 then rising -> `best_epoch == 1`, `{run_name}.pt` holds epoch-1 EMA weights, `best_val_loss_epoch == final_epoch`, and training does not stop early.
   - Unreadable epoch 0 (`unreadable_share = 1.0`, `errors_per_team = 1.0`) vs. readable illegal epoch 1 (`unreadable_share = 0.0`, `errors_per_team = 5.0`) -> epoch 1 replaces epoch 0; mid-training `1/64` tie with `[EOS]` truncation favors lower `unreadable_share`.
   - Readable illegal team with `showdown_errors == []` (e.g. `failed == 'regmb'`) still counts `>= 1` error in both `ettin_mdlm_sample.py` and `net84_bpe_data.py`.
   - Non-finite metrics at epoch 0 or epoch `>= 1` cleanly abort with `non_finite_loss` without overwriting `{run_name}.pt`.
   - Plateauing `val_loss` triggers `stop_reason == 'early_stopping'` while keeping the earlier lowest-illegal-share `{run_name}.pt`.
3. **Resume parity & provenance (`test_ettin_mdlm.py`, `test_ettin_mdlm_checkpoint.py`, `test_net84_bpe.py`):**
   - Interrupting and resuming mid-run reproduces identical `best_epoch`, `best_selection_key`, `best_val_loss_epoch`, and `{run_name}.pt` weights as an uninterrupted run.
   - Legacy `#559` resume with saved `best_metric='val_unweighted_ce'` derives legacy `stop_metric='val_unweighted_ce'` without mixing loss scales.
   - Mismatched `best_metric` or `unguided_legality_teams` on resume raises `ValueError`; config validation rejects `best_metric='unguided_illegal_share'` when `unguided_legality_teams == 0`.
   - Legacy `#504`/`#547`/`#559` checkpoints without `best_selection_key` still load cleanly in read-only mode.
4. **Batch-size invariance, supervisor flags, & W&B/JSON schema (`test_ettin_mdlm.py`, `test_wandb_tracking.py`):**
   - Unguided decoded `raw_text`, `illegal_share`, `unreadable_share`, and `errors_per_team` (`keep_samples=4`) are bit-for-bit identical across `legality_batch = 1` and `4`.
   - `colab_ettin_supervisor.build_train_cmd` omits `--unguided-legality-teams` when `None`, forwards `--unguided-legality-teams 0` when explicitly `0`, and forwards `--best-metric` / `--stop-metric`.
   - Run JSON and `wandb_tracking.summary_metrics` include `best_epoch`, `best_metric`, `best_metric_value`, `best_selection_key`, `best_illegal_share`, `best_unreadable_share`, `best_errors_per_team`, `best_val_loss`, `best_val_loss_epoch`, `best_guided_illegal_share`, `best_unguided_illegal_share`, `guided_decoding_order`, and `unguided_decoding_order` without key collisions.
5. **Random-order unguided decoding (`#619`, `test_ettin_mdlm.py`, `test_ettin_mdlm_eval.py`, `test_ettin_mdlm_checkpoint.py`, `test_ettin_mdlm_launch.py`, `test_net84_bpe.py`, `test_wandb_tracking.py`):**
   - Ettin and from-scratch BPE 50k trainers default unguided validation to `'random'` and guided validation to `'confidence'`, recording `guided_decoding_order` and `unguided_decoding_order` in run JSONs, checkpoints, and W&B summaries.
   - Under `'random'`, a `[PAD]`-biased synthetic model no longer commits `[PAD]` systematically ahead of content, emits zero `[MASK]` tokens, never overwrites already-visible tokens (including an unmasked `[CLS]` anchor at position `0` with `commit_rank[:, 0] == -1`), and rejects invalid `decoding_order` values with `ValueError`.
   - Batch-size invariance (`legality_batch = 1` vs. `4`) and interrupt/resume parity hold under `'random'`; mismatched `--unguided-decoding-order` raises `ValueError`, while legacy checkpoints/resume files omitting decoding-order provenance default safely to `'confidence'`.
   - Ettin Stage 2 evaluation defaults `unguided_256` to `'random'` and `unconstrained_256` to `'confidence'`, honoring explicit CLI overrides, and both Colab supervisors omit decoding-order flags by default and forward explicit overrides.

## Changes to Repository Rules and Open Issues

- **`AGENTS.md`:** Added the owner rule `# Checkpoint selection by lowest unguided illegal share` (2026-12-07).
- **`#572`:** Updated trunk best-checkpoint selection and cooldown best-checkpoint selection to lowest unguided `illegal_share` (tie-broken by `errors_per_team`, then `val_loss`), while keeping the trunk's WSD cooldown trigger on deterministic validation-loss early stopping.
- **`#505`:** Added the checkpoint-selection requirement for all future Ettin `68M`/`150M` runs (default `--best-metric unguided_illegal_share`, `--unguided-legality-teams 64`).
- **`#499`:** Updated settled design choices and the `#572` active-focus note to record decoupled unguided illegal-share checkpoint selection.

## Implementation Status

Implemented and verified with Ruff (`0.17.2`) and CPU CI unit tests on branch `t3/checkpoint-selection-illegal-share` (`2026-12-07`), ready for the `#572` Google Colab L4 Warmup–Stable–Decay run.
