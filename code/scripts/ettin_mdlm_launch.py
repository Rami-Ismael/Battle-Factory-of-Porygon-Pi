"""Deep in-process Ettin MDLM launch contract shared by trainer, Colab supervisor, and notebook.

Public interface (three types):
  - `TrainConfig`: flat training & recipe specification, invariants, and single CLI parser/extractor.
  - `EttinLaunch`: three-stage Colab launch contract (`preflight`, `train`, `stage2`), receipt checks,
    and CUDA subprocess environment policy holding `config: TrainConfig` directly.
  - `ReceiptStatus`: structured CUDA preflight receipt verdict separating hard validity gates
    (`valid`) from GPU-matched batch reuse (`batches_reusable`).

Internally, a private declarative `_TRAIN_KNOBS` table drives CLI registration, `Namespace`
extraction, canonical `argv` rendering, and receipt-key matching from one definition so adding a
future recipe option propagates across trainer, supervisor, preflight receipts, and notebook cells.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from pydantic import BaseModel, ConfigDict, model_validator
from pathlib import Path
from typing import Any, Literal

import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import cuda_vram_autotune as vram_tune
import ettin_mdlm_data as edata
import ettin_mdlm_objective as eobj
import ettin_mdlm_precision as eprec
import ettin_mdlm_sample as esample
import lr_schedule84 as lr_sched
import wandb_tracking as wandb_track
from early_stopping import BEST_METRICS, STOP_METRICS

DEFAULT_EPOCHS = 80
DEFAULT_COOLDOWN_BETA2 = 0.99
DEFAULT_VAL_BATCH = 32
DEFAULT_LEGALITY_BATCH = 16
DEFAULT_GLOBAL_ATTN_EVERY_N_LAYERS = 3
DEFAULT_ALLOC_CONF = 'expandable_segments:True'
ALL_AUTOBATCH_FIELDS: tuple[str, ...] = ('micro_batch', 'val_batch', 'legality_batch')
GUIDED_LEGALITY_MODES: tuple[str, ...] = ('off', 'matched', 'stride', 'every')
DEFAULT_GUIDED_LEGALITY_MODE = 'off'


def resolve_legality_teams_cap(
    *,
    guided_legality_mode: str,
    legality_teams: int,
    unguided_legality_teams: int | None,
) -> int:
    """Return the maximum batch cap across active training legality streams."""
    if guided_legality_mode not in GUIDED_LEGALITY_MODES:
        raise ValueError(
            f'guided_legality_mode must be one of {GUIDED_LEGALITY_MODES}, got {guided_legality_mode!r}'
        )
    unguided = int(legality_teams if unguided_legality_teams is None else unguided_legality_teams)
    if guided_legality_mode == 'off':
        return max(1, unguided)
    return max(1, int(legality_teams), unguided)


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f'must be >= 1, got {n}')
    return n


def _nonneg_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f'must be >= 0, got {n}')
    return n


def _nonneg_float(value: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x < 0.0:
        raise argparse.ArgumentTypeError(f'must be finite and >= 0, got {value!r}')
    return x


def _positive_float(value: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x <= 0.0:
        raise argparse.ArgumentTypeError(f'must be finite and > 0, got {value!r}')
    return x


def _parse_mask_mix(value: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in value.split(',') if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f'--mask-mix expects 3 comma-separated floats (field,mon,token), got {value!r}'
        )
    try:
        return eobj.validate_mask_mix((float(parts[0]), float(parts[1]), float(parts[2])))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_matched_epochs(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    return tuple(sorted({int(p.strip()) for p in value.split(',') if p.strip()}))


def _resolve_min_lr(
    lr_schedule: str,
    peak_lr: float,
    min_lr: float | None,
    *,
    spec: edata.EttinScaleSpec | None = None,
) -> float:
    if min_lr is not None:
        return float(min_lr)
    if lr_schedule in ('wsd_sqrt', 'cosine'):
        return 0.0
    if lr_schedule == 'wsd_constant':
        return float(peak_lr)
    if spec is not None and float(peak_lr) == float(spec.peak_lr):
        return float(spec.min_lr)
    return float(f'{float(peak_lr) * 0.1:.12g}')


def _eye_read_preview_digest(receipt: Mapping[str, Any] | None) -> str:
    previews = (receipt or {}).get('sample_previews') or []
    blob = json.dumps(previews, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()[:12]


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, float) and not value.is_integer():
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _strict_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


class _KnobSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    field: str
    flag: str
    scopes: frozenset[str]
    kind: Literal['value', 'bool_optional', 'store_true', 'csv_ints', 'mask_mix'] = 'value'
    arg_type: Callable[[str], Any] | None = None
    choices: tuple[Any, ...] | None = None
    default: Any = None
    dest: str | None = None
    supervisor_flag: str | None = None
    supervisor_dest: str | None = None
    required_in_train: bool = False
    render_policy: Literal['always', 'if_set', 'if_non_default', 'never'] = 'if_non_default'
    receipt_key: str | None = None
    help: str = ''


_TRAIN_KNOBS: tuple[_KnobSpec, ...] = (
    _KnobSpec(
        field='scale', flag='--scale', scopes=frozenset({'train', 'supervisor', 'preflight'}),
        choices=tuple(edata.ETTIN_SCALES), default='17m', render_policy='always', receipt_key='scale',
    ),
    _KnobSpec(
        field='init_mode', flag='--init-mode', scopes=frozenset({'train', 'supervisor'}),
        choices=('pretrained', 'random'), default='pretrained', render_policy='always',
    ),
    _KnobSpec(
        field='table_path', flag='--table', scopes=frozenset({'train'}),
        dest='table', required_in_train=True, render_policy='never',
        help='Path to lossdata84_foul_play_ridge_214k.npz',
    ),
    _KnobSpec(
        field='out_dir', flag='--out-dir', scopes=frozenset({'train'}),
        required_in_train=True, render_policy='never',
        help='Directory for checkpoints and authoritative run JSON',
    ),
    _KnobSpec(
        field='run_name', flag='--run-name', scopes=frozenset({'train', 'supervisor'}),
        default='', supervisor_flag='--arm', supervisor_dest='arm', render_policy='never',
        help='Override run name (default: enc_mdlm_full_<scale> / enc_mdlm_rand_<scale>)',
    ),
    _KnobSpec(
        field='reader_name', flag='--reader-name', scopes=frozenset({'train', 'supervisor'}),
        default='', render_policy='if_non_default',
        help='Descriptive reader-facing name for JSON and W&B',
    ),
    _KnobSpec(
        field='epochs', flag='--epochs', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_int, default=DEFAULT_EPOCHS, render_policy='always',
        help='Schedule horizon in epochs (>= 1)',
    ),
    _KnobSpec(
        field='stop_after_epoch', flag='--stop-after-epoch', scopes=frozenset({'train'}),
        arg_type=_positive_int, default=None, render_policy='if_set',
        help='Stop cleanly after this epoch while keeping the --epochs schedule horizon',
    ),
    _KnobSpec(
        field='global_batch', flag='--global-batch', scopes=frozenset({'train', 'supervisor', 'preflight'}),
        arg_type=_positive_int, default=128, render_policy='always',
    ),
    _KnobSpec(
        field='micro_batch', flag='--micro-batch', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_int, default=0, render_policy='never',
        help='0 uses scale default (32/16/8) or CUDA --auto-batch. On the Colab supervisor, a positive value '
             'must divide --global-batch and replaces the preflight receipt micro batch (val/legality batches '
             'still come from the receipt)',
    ),
    _KnobSpec(
        field='micro_batch_overrides_receipt', flag='--micro-batch-overrides-receipt', scopes=frozenset({'train'}),
        kind='store_true', default=False, render_policy='never',
        help='--micro-batch is an explicit override of the --vram-receipt micro batch: validate only the '
             'val/legality batches against the receipt and record the override in vram_autotune',
    ),
    _KnobSpec(
        field='val_batch', flag='--val-batch', scopes=frozenset({'train'}),
        arg_type=_nonneg_int, default=0, render_policy='never',
        help=f'0 uses default ({DEFAULT_VAL_BATCH}) or CUDA --auto-batch',
    ),
    _KnobSpec(
        field='auto_batch', flag='--auto-batch', scopes=frozenset({'train'}),
        kind='bool_optional', default=None, render_policy='never',
        help='Auto-tune unspecified batch sizes on CUDA to target --target-vram-frac '
             '(defaults to True on CUDA for omitted batch flags when not --smoke)',
    ),
    _KnobSpec(
        field='target_vram_frac', flag='--target-vram-frac', scopes=frozenset({'train', 'supervisor', 'preflight'}),
        arg_type=_positive_float, default=vram_tune.DEFAULT_TARGET_VRAM_FRAC, render_policy='never',
        help=f'Target CUDA VRAM ceiling fraction for --auto-batch (default: {vram_tune.DEFAULT_TARGET_VRAM_FRAC})',
    ),
    _KnobSpec(
        field='vram_receipt_path', flag='--vram-receipt', scopes=frozenset({'train'}),
        dest='vram_receipt', default=None, render_policy='never',
        help='Optional cuda_preflight_<scale>.json receipt to record in run JSON vram_autotune when reusing tuned batches',
    ),
    _KnobSpec(
        field='peak_lr', flag='--peak-lr', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_float, default=0.0, render_policy='always',
        help='0 uses scale default (3e-4/2e-4/1e-4)',
    ),
    _KnobSpec(
        field='min_lr', flag='--min-lr', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_float, default=None, render_policy='always',
        help='None defaults to 10%% of peak for gidd_cosine, 0.0 for wsd_sqrt/cosine',
    ),
    _KnobSpec(
        field='lr_schedule', flag='--lr-schedule', scopes=frozenset({'train', 'supervisor'}),
        choices=lr_sched.SCHEDULES, default='gidd_cosine', render_policy='always',
    ),
    _KnobSpec(
        field='warmup_steps', flag='--warmup-steps', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_int, default=1000, render_policy='always',
    ),
    _KnobSpec(
        field='weight_decay', flag='--weight-decay', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_float, default=0.01, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='adam_beta2', flag='--adam-beta2', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_float, default=0.98, render_policy='always',
    ),
    _KnobSpec(
        field='grad_clip', flag='--grad-clip', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_float, default=1.0, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='ema_decay', flag='--ema-decay', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_float, default=0.999, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='patience', flag='--patience', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_int, default=3, render_policy='always',
        help='Early stopping patience (0 disables)',
    ),
    _KnobSpec(
        field='best_metric', flag='--best-metric', scopes=frozenset({'train', 'supervisor'}),
        choices=BEST_METRICS, default='unguided_illegal_share', render_policy='always',
    ),
    _KnobSpec(
        field='stop_metric', flag='--stop-metric', scopes=frozenset({'train', 'supervisor'}),
        choices=STOP_METRICS, default=None, render_policy='always',
        help='Validation metric for EarlyStopper (defaults to --best-metric when it is a loss metric, else val_loss)',
    ),
    _KnobSpec(
        field='global_attn_every_n_layers', flag='--global-attn-every-n-layers',
        scopes=frozenset({'train', 'supervisor', 'preflight'}),
        arg_type=_positive_int, default=None, render_policy='if_set',
        receipt_key='global_attn_every_n_layers',
    ),
    _KnobSpec(
        field='mask_mix', flag='--mask-mix', scopes=frozenset({'train', 'supervisor'}),
        kind='mask_mix', arg_type=_parse_mask_mix, default=eobj.DEFAULT_MASK_MIX,
        render_policy='if_non_default',
        help='field,mon,token probabilities summing to 1',
    ),
    _KnobSpec(
        field='loss_weighting', flag='--loss-weighting', scopes=frozenset({'train', 'supervisor'}),
        choices=eobj.LOSS_WEIGHTING_CHOICES, default='weighted_ce', render_policy='if_non_default',
    ),
    _KnobSpec(
        field='init_from_checkpoint', flag='--init-from-checkpoint', scopes=frozenset({'train', 'supervisor'}),
        default=None, render_policy='if_set',
        help='Initialize weights from an EMA checkpoint (WSD cooldown, or a branch from a trunk checkpoint); '
             'the Colab supervisor uploads a local path to the VM first',
    ),
    _KnobSpec(
        field='cooldown_epochs', flag='--cooldown-epochs', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_int, default=0, render_policy='if_non_default',
        help='If > 0 with --lr-schedule wsd_constant, auto-launch a 1-sqrt WSD cooldown from the trunk best EMA checkpoint',
    ),
    _KnobSpec(
        field='cooldown_beta2', flag='--cooldown-beta2', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_float, default=DEFAULT_COOLDOWN_BETA2, render_policy='if_non_default',
        help=f'AdamW beta2 during automatic WSD cooldown (default: {DEFAULT_COOLDOWN_BETA2})',
    ),
    _KnobSpec(
        field='cooldown_run_name', flag='--cooldown-run-name', scopes=frozenset({'train', 'supervisor'}),
        default='', render_policy='if_non_default',
        help='Override automatic WSD cooldown run name (default: <run_name>_cooldown)',
    ),
    _KnobSpec(
        field='cooldown_stop_after_epoch', flag='--cooldown-stop-after-epoch', scopes=frozenset({'train'}),
        arg_type=_positive_int, default=None, render_policy='if_set',
        help='Stop cleanly after this cooldown epoch while keeping the --cooldown-epochs 1-sqrt schedule horizon',
    ),
    _KnobSpec(
        field='constraint_probe_teams', flag='--constraint-probe-teams', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_int, default=64, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='matched_epochs', flag='--matched-epochs', scopes=frozenset({'train', 'supervisor'}),
        kind='csv_ints', arg_type=_parse_matched_epochs, default=edata.MATCHED_EPOCHS,
        render_policy='if_non_default',
    ),
    _KnobSpec(
        field='control_curve_path', flag='--control-curve-json', scopes=frozenset({'train'}),
        dest='control_curve_json', default=None, render_policy='if_set',
        help='Control run JSON for worse-than-control early stop',
    ),
    _KnobSpec(
        field='worse_than_control_after_epoch', flag='--worse-than-control-after-epoch',
        scopes=frozenset({'train'}), arg_type=_nonneg_int, default=5, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='worse_than_control_patience', flag='--worse-than-control-patience',
        scopes=frozenset({'train'}), arg_type=_positive_int, default=3, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='shuffle_moves', flag='--shuffle-moves', scopes=frozenset({'train', 'supervisor'}),
        kind='bool_optional', default=True, render_policy='always',
        help='Uniformly permute non-empty moves per Pokémon during training while keeping empty move slots at the tail',
    ),
    _KnobSpec(
        field='val_shuffle_slots', flag='--val-shuffle-slots', scopes=frozenset({'train', 'supervisor'}),
        kind='bool_optional', default=True, render_policy='always',
        help='Apply a fixed per-row deterministic permutation to validation Pokémon slots (and moves when enabled)',
    ),
    _KnobSpec(
        field='seed', flag='--seed', scopes=frozenset({'train', 'supervisor'}),
        arg_type=int, default=0, render_policy='always',
    ),
    _KnobSpec(
        field='device', flag='--device', scopes=frozenset({'train'}),
        default='auto', render_policy='never',
    ),
    _KnobSpec(
        field='amp_bf16', flag='--amp-bf16', scopes=frozenset({'train'}),
        kind='store_true', default=False, render_policy='never',
        help='Enable CUDA amp_bf16 (forbidden on MPS). With --weights-mode fp32 it covers training and evaluation; '
             'with a bf16 weights mode it covers only evaluation of the EMA model',
    ),
    _KnobSpec(
        field='weights_mode', flag='--weights-mode', scopes=frozenset({'train', 'supervisor'}),
        choices=eprec.WEIGHTS_MODES, default='fp32', render_policy='if_non_default',
        help='Weight precision for training (#629): fp32 (float32 weights, default), bf16_sr (bfloat16 weights, '
             'float32 AdamW moments, stochastic rounding), bf16_master (bfloat16 weights, float32 master weights), '
             'bf16_nearest (diagnostic control: bf16_sr with round-to-nearest), or bf16_full (bfloat16 weights, '
             'AdamW state and EMA (unsafe diagnostic)). bf16 modes train without autocast; the EMA model stays '
             'float32 except in bf16_full, and checkpoints store it as float32. CUDA or CPU only',
    ),
    _KnobSpec(
        field='tf32', flag='--tf32', scopes=frozenset({'train', 'supervisor'}),
        kind='bool_optional', default=True, render_policy='if_non_default',
        help='Enable CUDA TensorFloat-32 matmul/cuDNN precision for float32 ops (default: True; no-op on CPU/MPS)',
    ),
    _KnobSpec(
        field='pin_memory', flag='--pin-memory', scopes=frozenset({'train', 'supervisor'}),
        kind='bool_optional', default=True, render_policy='if_non_default',
        help='Pin host batch memory for non-blocking CUDA transfers (default: True; no-op on CPU/MPS)',
    ),
    _KnobSpec(
        field='prefetch_batches', flag='--prefetch-batches', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_int, default=2, render_policy='if_non_default',
        help='Background batch prefetch queue depth (0 disables background prefetching; default: 2)',
    ),
    _KnobSpec(
        field='compile_model', flag='--compile', scopes=frozenset({'train', 'supervisor', 'preflight'}),
        kind='bool_optional', default=True, dest='compile_model', render_policy='if_non_default',
        receipt_key='compile_model',
        help='Enable CUDA torch.compile for ModernBERT backbone + fixed-size LM-head CE chunks '
             '(default: True; automatic eager fallback on CPU/MPS)',
    ),
    _KnobSpec(
        field='ce_chunk_tokens', flag='--ce-chunk-tokens', scopes=frozenset({'train', 'supervisor', 'preflight'}),
        arg_type=_nonneg_int, default=eobj.DEFAULT_CE_CHUNK_TOKENS, render_policy='if_non_default',
        receipt_key='ce_chunk_tokens',
        help=f'Masked-token chunk size for zero-recomputation LM-head cross-entropy '
             f'(0 disables chunking; default: {eobj.DEFAULT_CE_CHUNK_TOKENS})',
    ),
    _KnobSpec(
        field='masked_token_selection', flag='--masked-token-selection', scopes=frozenset({'train', 'supervisor'}),
        choices=eobj.MASKED_TOKEN_SELECTIONS, default=eobj.DEFAULT_MASKED_TOKEN_SELECTION,
        render_policy='if_non_default',
        help='How a training step finds its masked tokens (#628): nonzero = GPU noise + torch.nonzero (one '
             'host-device sync per batch); all_slots = GPU noise, score all 324 slots (no sync, about 2x LM-head '
             'tokens); host_noise = CPU noise and host-built indices (no sync, but a seed draws different masks)',
    ),
    _KnobSpec(
        field='grad_checkpointing', flag='--grad-checkpointing',
        scopes=frozenset({'train', 'supervisor', 'preflight'}),
        kind='store_true', default=False, render_policy='if_non_default',
        receipt_key='grad_checkpointing',
    ),
    _KnobSpec(
        field='legality_teams', flag='--legality-teams', scopes=frozenset({'train', 'supervisor', 'preflight'}),
        arg_type=_positive_int, default=esample.DEFAULT_LEGALITY_TEAMS, render_policy='always',
        help='Fixed-seed team count for guided legality sampling and default for --unguided-legality-teams (must be >= 1)',
    ),
    _KnobSpec(
        field='legality_steps', flag='--legality-steps', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_int, default=esample.DEFAULT_STEPS, render_policy='always',
    ),
    _KnobSpec(
        field='legality_batch', flag='--legality-batch', scopes=frozenset({'train'}),
        arg_type=_nonneg_int, default=0, render_policy='never',
        help=f'0 uses default ({DEFAULT_LEGALITY_BATCH}) or CUDA --auto-batch',
    ),
    _KnobSpec(
        field='legality_ask', flag='--legality-ask', scopes=frozenset({'train', 'supervisor'}),
        arg_type=float, default=esample.DEFAULT_LEGALITY_ASK, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='legality_guidance', flag='--legality-guidance', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_nonneg_float, default=esample.DEFAULT_GUIDANCE, render_policy='if_non_default',
    ),
    _KnobSpec(
        field='unguided_legality_teams', flag='--unguided-legality-teams',
        scopes=frozenset({'train', 'supervisor', 'preflight'}),
        arg_type=_positive_int, default=None, render_policy='always',
        help='Unguided (ask=n/a, g=1.0) paired-seed teams sampled every epoch for rule logs and checkpoint selection',
    ),
    _KnobSpec(
        field='guided_legality_mode', flag='--guided-legality-mode',
        scopes=frozenset({'train', 'supervisor', 'preflight'}),
        choices=GUIDED_LEGALITY_MODES, default=DEFAULT_GUIDED_LEGALITY_MODE, render_policy='if_non_default',
        receipt_key='guided_legality_mode',
        help='When to run Classifier-Free Guidance legality decoding during training: '
             'off (default, rely on every-epoch unguided legality + Stage 2), '
             'matched (--matched-epochs + final epoch of --epochs; not run on early stop or --stop-after-epoch), '
             'stride (every --guided-legality-every epochs + final epoch of --epochs), or every (every epoch)',
    ),
    _KnobSpec(
        field='guided_legality_every', flag='--guided-legality-every',
        scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_int, default=None, render_policy='if_set',
        help='Epoch stride for guided legality (requires --guided-legality-mode stride)',
    ),
    _KnobSpec(
        field='guided_decoding_order', flag='--guided-decoding-order', scopes=frozenset({'train', 'supervisor'}),
        choices=esample.DECODING_ORDERS, default=esample.DEFAULT_GUIDED_DECODING_ORDER,
        render_policy='if_non_default',
        help='Decoding order for guided per-epoch legality sampling (default: confidence)',
    ),
    _KnobSpec(
        field='unguided_decoding_order', flag='--unguided-decoding-order', scopes=frozenset({'train', 'supervisor'}),
        choices=esample.DECODING_ORDERS, default=esample.DEFAULT_UNGUIDED_DECODING_ORDER,
        render_policy='if_non_default',
        help='Decoding order for unguided per-epoch legality sampling and checkpoint selection (default: random)',
    ),
    _KnobSpec(
        field='max_train_rows', flag='--max-train-rows', scopes=frozenset({'train', 'supervisor'}),
        arg_type=_positive_int, default=None, render_policy='if_set',
        help='Train on the first N training rows only (validation rows are unchanged)',
    ),
    _KnobSpec(
        field='max_val_rows', flag='--max-val-rows', scopes=frozenset({'train'}),
        arg_type=_positive_int, default=None, render_policy='never',
    ),
    _KnobSpec(
        field='resume', flag='--resume', scopes=frozenset({'train'}),
        kind='store_true', default=False, render_policy='never',
    ),
    _KnobSpec(
        field='smoke', flag='--smoke', scopes=frozenset({'train'}),
        kind='store_true', default=False, render_policy='never',
    ),
    _KnobSpec(
        field='showdown_dir', flag='--showdown-dir', scopes=frozenset({'train'}),
        default=None, render_policy='never',
    ),
)

_KNOB_BY_FIELD: dict[str, _KnobSpec] = {k.field: k for k in _TRAIN_KNOBS}

# Fields owned by `EttinLaunch` layout/runtime/batch-tuning rather than `_render_knob_flags`.
_LAUNCH_OWNED_CONFIG_FIELDS: frozenset[str] = frozenset({
    'run_name', 'table_path', 'out_dir', 'device', 'amp_bf16', 'resume', 'showdown_dir',
    'micro_batch', 'val_batch', 'legality_batch',
    'auto_batch', 'auto_batch_fields', 'target_vram_frac', 'vram_receipt_path',
    'micro_batch_overrides_receipt',
})


def _validate_core_bounds(cfg: TrainConfig) -> None:
    if cfg.scale not in edata.ETTIN_SCALES:
        raise ValueError(f'scale must be one of {tuple(edata.ETTIN_SCALES)}, got {cfg.scale!r}')
    if cfg.init_mode not in ('pretrained', 'random'):
        raise ValueError(f"init_mode must be 'pretrained' or 'random', got {cfg.init_mode!r}")
    if cfg.epochs < 1:
        raise ValueError(f'epochs must be >= 1, got {cfg.epochs}')
    if cfg.legality_teams < 1:
        raise ValueError(
            'legality_teams must be >= 1: every text diffusion training run must log '
            f'per-epoch rule-breaking shares (AGENTS.md), got {cfg.legality_teams}'
        )
    if int(cfg.unguided_legality_teams or 0) < 1:
        raise ValueError(
            'Every text diffusion training run must evaluate unguided legality every epoch (AGENTS.md): '
            f'unguided_legality_teams must be >= 1, got {cfg.unguided_legality_teams!r}'
        )
    if int(cfg.patience) < 0:
        raise ValueError(f'patience must be >= 0 (0 disables early stopping), got {cfg.patience}')


def _validate_batch_and_horizon(cfg: TrainConfig) -> None:
    for field_name in ('global_batch', 'micro_batch', 'val_batch', 'legality_steps', 'legality_batch'):
        val = int(getattr(cfg, field_name))
        if val < 1:
            raise ValueError(f'{field_name} must be >= 1, got {val}')
    if not cfg.val_strata_t:
        raise ValueError('val_strata_t must be non-empty')
    if cfg.stop_after_epoch is not None and not (1 <= int(cfg.stop_after_epoch) <= cfg.epochs):
        raise ValueError(f'stop_after_epoch must be in 1..{cfg.epochs}, got {cfg.stop_after_epoch}')
    if not (0.0 < float(cfg.target_vram_frac) <= vram_tune.MAX_TARGET_VRAM_FRAC):
        raise ValueError(
            f'target_vram_frac must be in (0, {vram_tune.MAX_TARGET_VRAM_FRAC}], got {cfg.target_vram_frac}'
        )
    if int(cfg.worse_than_control_patience) < 1:
        raise ValueError(f'worse_than_control_patience must be >= 1, got {cfg.worse_than_control_patience}')
    if int(cfg.worse_than_control_after_epoch) < 0:
        raise ValueError(f'worse_than_control_after_epoch must be >= 0, got {cfg.worse_than_control_after_epoch}')
    if int(cfg.prefetch_batches) < 0:
        raise ValueError(f'prefetch_batches must be >= 0, got {cfg.prefetch_batches}')
    if int(cfg.ce_chunk_tokens) < 0:
        raise ValueError(f'ce_chunk_tokens must be >= 0, got {cfg.ce_chunk_tokens}')


def _validate_lr_schedule(cfg: TrainConfig) -> None:
    if cfg.lr_schedule not in lr_sched.SCHEDULES:
        raise ValueError(f'lr_schedule must be one of {lr_sched.SCHEDULES}, got {cfg.lr_schedule!r}')
    peak = float(cfg.peak_lr) if cfg.peak_lr is not None else -1.0
    low = float(cfg.min_lr) if cfg.min_lr is not None else -1.0
    if not math.isfinite(peak) or peak <= 0.0:
        raise ValueError(f'peak_lr must be finite and > 0, got {cfg.peak_lr}')
    if not math.isfinite(low) or not (0.0 <= low <= peak):
        raise ValueError(f'min_lr must satisfy 0 <= min_lr <= peak_lr ({peak}), got {cfg.min_lr}')
    if int(cfg.warmup_steps) < 0:
        raise ValueError(f'warmup_steps must be >= 0, got {cfg.warmup_steps}')
    if cfg.lr_schedule == 'cosine' and int(cfg.warmup_steps) < 1:
        raise ValueError(f'cosine lr_schedule requires warmup_steps >= 1, got {cfg.warmup_steps}')
    if cfg.lr_schedule == 'cosine' and low != 0.0:
        raise ValueError(f'cosine lr_schedule decays to 0 (use gidd_cosine for a floor), got min_lr={low}')


def _validate_optimizer_params(cfg: TrainConfig) -> None:
    if not math.isfinite(float(cfg.weight_decay)) or float(cfg.weight_decay) < 0.0:
        raise ValueError(f'weight_decay must be finite and >= 0, got {cfg.weight_decay}')
    if not (0.0 < float(cfg.adam_beta2) < 1.0):
        raise ValueError(f'adam_beta2 must be in (0, 1), got {cfg.adam_beta2}')
    if not math.isfinite(float(cfg.grad_clip)) or float(cfg.grad_clip) <= 0.0:
        raise ValueError(f'grad_clip must be finite and > 0, got {cfg.grad_clip}')
    if not math.isfinite(float(cfg.ema_decay)) or not (0.0 <= float(cfg.ema_decay) <= 1.0):
        raise ValueError(f'ema_decay must be in [0, 1], got {cfg.ema_decay}')
    if cfg.weights_mode not in eprec.WEIGHTS_MODES:
        raise ValueError(f'weights_mode must be one of {eprec.WEIGHTS_MODES}, got {cfg.weights_mode!r}')


def _validate_guided_legality_cadence(cfg: TrainConfig) -> None:
    if cfg.guided_legality_mode not in GUIDED_LEGALITY_MODES:
        raise ValueError(
            f'guided_legality_mode must be one of {GUIDED_LEGALITY_MODES}, got {cfg.guided_legality_mode!r}'
        )
    if cfg.guided_legality_mode == 'stride':
        stride = _strict_int(cfg.guided_legality_every)
        if stride is None or stride < 1:
            raise ValueError(
                'guided_legality_mode="stride" requires guided_legality_every >= 1 '
                f'(got {cfg.guided_legality_every!r})'
            )
    elif cfg.guided_legality_every is not None:
        raise ValueError(
            'guided_legality_every is only valid with guided_legality_mode="stride" '
            f'(got guided_legality_mode={cfg.guided_legality_mode!r}, '
            f'guided_legality_every={cfg.guided_legality_every!r})'
        )
    if cfg.best_metric == 'guided_illegal_share' and cfg.guided_legality_mode != 'every':
        raise ValueError(
            'best_metric="guided_illegal_share" requires guided_legality_mode="every" '
            f'(got {cfg.guided_legality_mode!r})'
        )


def _validate_recipe_and_selection(cfg: TrainConfig) -> None:
    if cfg.best_metric not in BEST_METRICS:
        raise ValueError(f'best_metric must be one of {BEST_METRICS}, got {cfg.best_metric!r}')
    if cfg.stop_metric not in STOP_METRICS:
        raise ValueError(f'stop_metric must be one of {STOP_METRICS}, got {cfg.stop_metric!r}')
    _validate_guided_legality_cadence(cfg)
    esample.validate_decoding_order(cfg.guided_decoding_order)
    esample.validate_decoding_order(cfg.unguided_decoding_order)
    if cfg.global_attn_every_n_layers is not None and int(cfg.global_attn_every_n_layers) < 1:
        raise ValueError(f'global_attn_every_n_layers must be >= 1 or None, got {cfg.global_attn_every_n_layers}')
    eobj.validate_mask_mix(cfg.mask_mix)
    eobj.canonical_loss_weighting(cfg.loss_weighting)
    if int(cfg.constraint_probe_teams) < 0:
        raise ValueError(f'constraint_probe_teams must be >= 0, got {cfg.constraint_probe_teams}')


def _validate_cooldown(cfg: TrainConfig) -> None:
    if int(cfg.cooldown_epochs) < 0:
        raise ValueError(f'cooldown_epochs must be >= 0, got {cfg.cooldown_epochs}')
    if not (0.0 < float(cfg.cooldown_beta2) < 1.0):
        raise ValueError(f'cooldown_beta2 must be in (0, 1), got {cfg.cooldown_beta2}')
    if int(cfg.cooldown_epochs) > 0 and cfg.lr_schedule != 'wsd_constant':
        raise ValueError(f'cooldown_epochs > 0 requires lr_schedule="wsd_constant", got {cfg.lr_schedule!r}')
    if cfg.cooldown_stop_after_epoch is not None:
        if int(cfg.cooldown_epochs) < 1:
            raise ValueError('cooldown_stop_after_epoch requires cooldown_epochs >= 1')
        if not (1 <= int(cfg.cooldown_stop_after_epoch) <= int(cfg.cooldown_epochs)):
            raise ValueError(
                f'cooldown_stop_after_epoch must be in 1..{cfg.cooldown_epochs}, got {cfg.cooldown_stop_after_epoch}'
            )


def _register_knob(parser: argparse.ArgumentParser, knob: _KnobSpec, *, profile: str) -> None:
    flag = knob.supervisor_flag if (profile == 'supervisor' and knob.supervisor_flag) else knob.flag
    dest = knob.supervisor_dest if (profile == 'supervisor' and knob.supervisor_dest) else knob.dest
    kw: dict[str, Any] = {'default': knob.default}
    if dest:
        kw['dest'] = dest
    if knob.help:
        kw['help'] = knob.help
    if knob.kind == 'bool_optional':
        kw['action'] = argparse.BooleanOptionalAction
    elif knob.kind == 'store_true':
        kw['action'] = 'store_true'
    else:
        if knob.arg_type is not None:
            kw['type'] = knob.arg_type
        if knob.choices is not None:
            kw['choices'] = knob.choices
        if profile == 'train' and knob.required_in_train:
            kw.pop('default', None)
            kw['required'] = True
    parser.add_argument(flag, **kw)


def _namespace_attr(args: argparse.Namespace, knob: _KnobSpec) -> tuple[bool, Any]:
    for name in (knob.dest, knob.field, knob.supervisor_dest):
        if name and hasattr(args, name):
            return True, getattr(args, name)
    return False, None


def _extract_raw_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    for knob in _TRAIN_KNOBS:
        found, val = _namespace_attr(args, knob)
        if not found:
            continue
        if knob.kind in ('csv_ints', 'mask_mix') and val is not None:
            raw[knob.field] = tuple(val)
        else:
            raw[knob.field] = val
    return raw


def _normalize_from_args_kwargs(
    raw: dict[str, Any],
    *,
    device_type: str,
    explicit_overrides: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    scale = str(raw.get('scale', '17m'))
    spec = edata.ETTIN_SCALES[scale]
    init_mode = str(raw.get('init_mode', 'pretrained'))
    peak_raw = raw.get('peak_lr')
    if 'peak_lr' in explicit_overrides:
        raw['peak_lr'] = spec.peak_lr if peak_raw is None else float(peak_raw)
    else:
        raw['peak_lr'] = float(peak_raw) if (peak_raw is not None and float(peak_raw) > 0) else spec.peak_lr
    raw['min_lr'] = _resolve_min_lr(
        str(raw.get('lr_schedule', 'gidd_cosine')), raw['peak_lr'], raw.get('min_lr'), spec=spec,
    )
    raw['run_name'] = str(raw.get('run_name') or '') or spec.arm_code(init_mode)

    micro_arg = int(raw.get('micro_batch') or 0)
    val_arg = int(raw.get('val_batch') or 0)
    leg_arg = int(raw.get('legality_batch') or 0)
    raw['micro_batch'] = micro_arg if micro_arg > 0 else spec.default_micro_batch
    raw['val_batch'] = val_arg if val_arg > 0 else DEFAULT_VAL_BATCH
    raw['legality_batch'] = leg_arg if leg_arg > 0 else DEFAULT_LEGALITY_BATCH

    auto_batch, auto_fields = vram_tune.resolve_auto_batch(
        raw.get('auto_batch'),
        device=torch.device(device_type),
        batch_args={'micro_batch': micro_arg, 'val_batch': val_arg, 'legality_batch': leg_arg},
        smoke=bool(raw.get('smoke', False)),
    )
    if 'auto_batch' not in explicit_overrides:
        raw['auto_batch'] = auto_batch
    if 'auto_batch_fields' not in explicit_overrides:
        raw['auto_batch_fields'] = auto_fields
    return raw


class TrainConfig(BaseModel):
    """Full hyperparameter & IO specification for one Ettin MDLM training run (serialized flat in JSON/W&B)."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    scale: str = '17m'
    init_mode: str = 'pretrained'
    table_path: str = ''
    out_dir: str = ''
    run_name: str = ''
    reader_name: str = ''
    epochs: int = DEFAULT_EPOCHS
    stop_after_epoch: int | None = None
    global_batch: int = 128
    micro_batch: int | None = None
    val_batch: int = DEFAULT_VAL_BATCH
    peak_lr: float | None = None
    min_lr: float | None = None
    lr_schedule: str = 'gidd_cosine'
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    adam_beta2: float = 0.98
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    patience: int = 3
    early_stopping_threshold: float = 0.0
    best_metric: str = 'unguided_illegal_share'
    stop_metric: str | None = None
    global_attn_every_n_layers: int | None = None
    mask_mix: tuple[float, float, float] = eobj.DEFAULT_MASK_MIX
    loss_weighting: str = 'weighted_ce'
    init_from_checkpoint: str | None = None
    cooldown_epochs: int = 0
    cooldown_beta2: float = DEFAULT_COOLDOWN_BETA2
    cooldown_run_name: str = ''
    cooldown_stop_after_epoch: int | None = None
    constraint_probe_teams: int = 64
    control_curve_path: str | None = None
    worse_than_control_after_epoch: int = 5
    worse_than_control_patience: int = 3
    shuffle_slots: bool = True
    shuffle_moves: bool = True
    val_shuffle_slots: bool = True
    label_noise: float = edata.LABEL_NOISE_DEFAULT
    ask_dropout: float = edata.ASK_DROPOUT_DEFAULT
    seed: int = 0
    device: str = 'auto'
    amp_bf16: bool = False
    weights_mode: str = 'fp32'
    tf32: bool = True
    pin_memory: bool = True
    prefetch_batches: int = 2
    compile_model: bool = True
    ce_chunk_tokens: int = eobj.DEFAULT_CE_CHUNK_TOKENS
    masked_token_selection: str = eobj.DEFAULT_MASKED_TOKEN_SELECTION
    grad_checkpointing: bool = False
    legality_teams: int = esample.DEFAULT_LEGALITY_TEAMS
    legality_steps: int = esample.DEFAULT_STEPS
    legality_batch: int = DEFAULT_LEGALITY_BATCH
    legality_ask: float = esample.DEFAULT_LEGALITY_ASK
    legality_guidance: float = esample.DEFAULT_GUIDANCE
    legality_seed: int = esample.DEFAULT_LEGALITY_SEED
    unguided_legality_teams: int | None = None
    guided_legality_mode: str = DEFAULT_GUIDED_LEGALITY_MODE
    guided_legality_every: int | None = None
    guided_decoding_order: str = esample.DEFAULT_GUIDED_DECODING_ORDER
    unguided_decoding_order: str = esample.DEFAULT_UNGUIDED_DECODING_ORDER
    matched_epochs: tuple[int, ...] = edata.MATCHED_EPOCHS
    max_train_rows: int | None = None
    max_val_rows: int | None = None
    val_strata_t: tuple[float, ...] = edata.VAL_STRATA_T
    resume: bool = False
    smoke: bool = False
    showdown_dir: str | None = None
    auto_batch: bool = False
    auto_batch_fields: tuple[str, ...] = ALL_AUTOBATCH_FIELDS
    target_vram_frac: float = vram_tune.DEFAULT_TARGET_VRAM_FRAC
    vram_receipt_path: str | None = None
    micro_batch_overrides_receipt: bool = False

    def effective_end_epoch(self) -> int:
        return self.epochs if self.stop_after_epoch is None else min(self.epochs, int(self.stop_after_epoch))

    @property
    def guided_legality_enabled(self) -> bool:
        return self.guided_legality_mode != 'off'

    def effective_legality_teams_cap(self) -> int:
        return resolve_legality_teams_cap(
            guided_legality_mode=str(self.guided_legality_mode),
            legality_teams=int(self.legality_teams),
            unguided_legality_teams=self.unguided_legality_teams,
        )

    def is_matched_epoch(self, epoch: int) -> bool:
        """Return True iff `epoch` is a scheduled matched-epoch checkpoint/evaluation milestone."""
        ep = int(epoch)
        return ep in self.matched_epochs or (self.lr_schedule == 'wsd_constant' and ep > 80 and ep % 10 == 0)

    def should_evaluate_guided_legality(self, epoch: int) -> bool:
        """Return True iff Classifier-Free Guidance legality decoding runs at `epoch`."""
        ep = int(epoch)
        mode = self.guided_legality_mode
        if mode == 'off':
            return False
        if mode == 'every':
            return True
        if mode == 'matched':
            return self.is_matched_epoch(ep) or (ep > 0 and ep == int(self.epochs))
        if mode == 'stride':
            stride = int(self.guided_legality_every or 0)
            return ep > 0 and stride > 0 and (ep % stride == 0 or ep == int(self.epochs))
        raise ValueError(f'Unknown guided_legality_mode: {mode!r}')

    @model_validator(mode='after')
    def _validate_train_config(self) -> TrainConfig:
        spec = edata.ETTIN_SCALES.get(self.scale)
        if spec is not None:
            if self.micro_batch is None:
                object.__setattr__(self, 'micro_batch', int(spec.default_micro_batch))
            if self.peak_lr is None:
                object.__setattr__(self, 'peak_lr', float(spec.peak_lr))
        if self.min_lr is None and self.peak_lr is not None:
            object.__setattr__(
                self, 'min_lr', _resolve_min_lr(self.lr_schedule, float(self.peak_lr), None, spec=spec),
            )
        if self.stop_metric is None:
            resolved_stop = self.best_metric if self.best_metric in STOP_METRICS else 'val_loss'
            object.__setattr__(self, 'stop_metric', resolved_stop)
        if self.unguided_legality_teams is None:
            object.__setattr__(self, 'unguided_legality_teams', int(self.legality_teams))
        _validate_core_bounds(self)
        _validate_batch_and_horizon(self)
        _validate_lr_schedule(self)
        _validate_optimizer_params(self)
        _validate_recipe_and_selection(self)
        _validate_cooldown(self)
        return self

    def with_updates(self, **updates: Any) -> TrainConfig:
        """Return a new validated `TrainConfig` with `updates` applied."""
        return type(self).model_validate({**self.model_dump(), **updates})

    @classmethod
    def add_cli_args(
        cls,
        parser: argparse.ArgumentParser,
        *,
        profile: Literal['train', 'supervisor'] = 'train',
    ) -> argparse.ArgumentParser:
        """Register shared Ettin training flags once for either the trainer or Colab supervisor CLI."""
        if profile not in ('train', 'supervisor'):
            raise ValueError(f"profile must be 'train' or 'supervisor', got {profile!r}")
        for knob in _TRAIN_KNOBS:
            if profile in knob.scopes:
                _register_knob(parser, knob, profile=profile)
        if profile == 'train':
            wandb_track.add_cli_args(parser)
        else:
            parser.add_argument('--wandb-group', default=None)
        return parser

    @classmethod
    def from_args(
        cls,
        args: argparse.Namespace,
        *,
        device_type: str = 'cpu',
        **overrides: Any,
    ) -> TrainConfig:
        """Build a validated `TrainConfig` from a parsed trainer or supervisor `Namespace`."""
        valid_fields = set(cls.model_fields)
        unknown = sorted(set(overrides) - valid_fields)
        if unknown:
            raise KeyError(f'Unknown TrainConfig override(s): {unknown}')
        raw = _extract_raw_kwargs(args)
        raw.update(overrides)
        normalized = _normalize_from_args_kwargs(
            raw, device_type=device_type, explicit_overrides=frozenset(overrides),
        )
        return cls(**normalized)


_DEFAULT_CONFIG_BY_SCALE: dict[str, TrainConfig] = {
    scale: TrainConfig(scale=scale) for scale in edata.ETTIN_SCALES
}


def _default_config_for_scale(scale: str) -> TrainConfig:
    return _DEFAULT_CONFIG_BY_SCALE[scale]


class ReceiptStatus(BaseModel):
    """Structured CUDA preflight receipt verdict separating hard validity from GPU-matched batch reuse."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    valid: bool
    batches_reusable: bool
    reasons: tuple[str, ...]
    batches: tuple[int, int, int] | None
    batch_summary: str
    preview_digest: str

    def require_valid(self, context: str = 'CUDA preflight receipt') -> ReceiptStatus:
        """Raise `ValueError` with all failure reasons unless core preflight gates passed."""
        if not self.valid:
            joined = '; '.join(self.reasons) if self.reasons else 'invalid receipt'
            raise ValueError(f'{context} failed validation: {joined}')
        return self


def _check_core_receipt(
    receipt: Mapping[str, Any] | None,
    *,
    bundle_sha256: str | None,
) -> list[str]:
    if not isinstance(receipt, Mapping):
        return ['preflight receipt is missing or unreadable']
    reasons: list[str] = []
    if receipt.get('passed') is not True:
        reasons.append('receipt passed != True')
    ord_chk = receipt.get('ordering_bias_check')
    if not isinstance(ord_chk, Mapping) or ord_chk.get('passed') is not True:
        reasons.append('ordering_bias_check did not pass')
    if bundle_sha256 is not None and receipt.get('bundle_sha256') != bundle_sha256:
        reasons.append(f'bundle_sha256 mismatch ({receipt.get("bundle_sha256")} != {bundle_sha256})')
    return reasons


def _check_single_receipt_knob(cfg: TrainConfig, receipt: Mapping[str, Any], knob: _KnobSpec) -> str | None:
    key = knob.receipt_key
    assert key is not None
    expected = getattr(cfg, knob.field)
    actual = receipt.get(key)
    if key == 'global_attn_every_n_layers':
        if expected is not None:
            return None if actual == expected else f'{key} mismatch ({actual!r} != {expected!r})'
        if actual not in (None, DEFAULT_GLOBAL_ATTN_EVERY_N_LAYERS):
            return f'{key} mismatch ({actual!r} != stock default {DEFAULT_GLOBAL_ATTN_EVERY_N_LAYERS})'
        return None
    if key == 'grad_checkpointing':
        actual_bool = bool(actual) if isinstance(actual, bool) else False
        return None if actual_bool == bool(expected) else f'{key} mismatch ({actual!r} != {expected!r})'
    if key == 'compile_model':
        actual_bool = bool(actual) if isinstance(actual, bool) else False
        return None if actual_bool == bool(expected) else f'{key} mismatch ({actual!r} != {expected!r})'
    if key == 'ce_chunk_tokens':
        actual_int = _strict_int(actual) if actual is not None else 0
        return None if actual_int == int(expected) else f'{key} mismatch ({actual!r} != {expected!r})'
    if key == 'guided_legality_mode':
        if actual not in GUIDED_LEGALITY_MODES:
            return f'{key} missing or invalid ({actual!r})'
        return None if (actual != 'off') == (expected != 'off') else f'{key} mismatch ({actual!r} != {expected!r})'
    if actual != expected:
        return f'{key} mismatch ({actual!r} != {expected!r})'
    return None


def _check_receipt_knobs(
    cfg: TrainConfig,
    receipt: Mapping[str, Any],
    *,
    gpu_name: str | None,
) -> list[str]:
    reasons: list[str] = []
    if gpu_name is not None and receipt.get('gpu_name') != gpu_name:
        reasons.append(f'GPU changed ({receipt.get("gpu_name")!r} != {gpu_name!r})')
    for knob in _TRAIN_KNOBS:
        if knob.receipt_key is None:
            continue
        err = _check_single_receipt_knob(cfg, receipt, knob)
        if err is not None:
            reasons.append(err)
    return reasons


def _check_legality_probes(rec: Mapping[str, Any], legality_teams: int) -> str | None:
    probes = rec.get('probes')
    if probes is None:
        return None
    if not isinstance(probes, Mapping):
        return 'recommended_batches.probes is malformed'
    leg_probes = probes.get('legality_batch')
    if not leg_probes:
        return None
    if not isinstance(leg_probes, list):
        return 'recommended_batches.probes.legality_batch is malformed'
    sizes: list[int] = []
    for row in leg_probes:
        bsz = _strict_int(row.get('batch_size')) if isinstance(row, Mapping) else None
        if bsz is None or bsz < 1:
            return 'recommended_batches.probes.legality_batch has malformed entry'
        sizes.append(bsz)
    if max(sizes) > legality_teams:
        return 'legality_batch probe exceeded legality_teams'
    return None


def _extract_recommended_batch_tuple(
    cfg: TrainConfig,
    rec: Mapping[str, Any],
) -> tuple[list[str], tuple[int, int, int] | None]:
    parsed = [_strict_int(rec.get(k)) for k in ALL_AUTOBATCH_FIELDS]
    if any(v is None or v < 1 for v in parsed):
        return ['recommended_batches missing or invalid micro_batch/val_batch/legality_batch'], None
    micro_b, val_b, leg_b = int(parsed[0]), int(parsed[1]), int(parsed[2])  # type: ignore[arg-type]
    reasons: list[str] = []
    if int(cfg.global_batch) % micro_b != 0:
        reasons.append(f'micro_batch {micro_b} does not divide global_batch {cfg.global_batch}')
    leg_cap = cfg.effective_legality_teams_cap()
    if leg_b > leg_cap:
        reasons.append(f'legality_batch {leg_b} > effective legality_teams cap {leg_cap}')
    return reasons, (None if reasons else (micro_b, val_b, leg_b))


def _check_recommended_batches(
    cfg: TrainConfig,
    receipt: Mapping[str, Any],
) -> tuple[list[str], tuple[int, int, int] | None]:
    rec = receipt.get('recommended_batches')
    if not isinstance(rec, Mapping) or rec.get('passed') is not True:
        return ['recommended_batches missing or did not pass'], None
    reasons: list[str] = []
    rec_gb = _strict_int(rec.get('global_batch'))
    if rec_gb != int(cfg.global_batch):
        reasons.append(f'global_batch mismatch ({rec.get("global_batch")!r} != {cfg.global_batch})')
    rec_frac = _strict_float(rec.get('target_vram_frac'))
    if rec_frac is None or abs(rec_frac - float(cfg.target_vram_frac)) > 1e-6:
        reasons.append(f'target_vram_frac mismatch ({rec.get("target_vram_frac")!r} != {cfg.target_vram_frac})')
    probe_err = _check_legality_probes(rec, cfg.effective_legality_teams_cap())
    if probe_err is not None:
        reasons.append(probe_err)
    tuple_reasons, batches = _extract_recommended_batch_tuple(cfg, rec)
    reasons.extend(tuple_reasons)
    return reasons, (None if reasons else batches)


def _check_receipt_tuning_match(
    cfg: TrainConfig,
    receipt: Mapping[str, Any],
    *,
    gpu_name: str | None,
) -> tuple[list[str], tuple[int, int, int] | None]:
    knob_reasons = _check_receipt_knobs(cfg, receipt, gpu_name=gpu_name)
    batch_reasons, batches = _check_recommended_batches(cfg, receipt)
    all_reasons = [*knob_reasons, *batch_reasons]
    return all_reasons, (None if all_reasons else batches)


def _micro_override_note(rec: Mapping[str, Any], override: int) -> str:
    """Describe an explicit `--micro-batch` override against the receipt's micro-batch probes."""
    probes = rec.get('probes') if isinstance(rec.get('probes'), Mapping) else {}
    rows = probes.get('micro_batch') if isinstance(probes, Mapping) else None
    rows = [r for r in (rows or []) if isinstance(r, Mapping)]
    hit = next((r for r in rows if _strict_int(r.get('batch_size')) == override and r.get('fits_target')), None)
    if hit is not None:
        return f'micro={override} (explicit --micro-batch override; preflight probe fit at {hit.get("vram_pct")}%)'
    fitting = [b for r in rows if r.get('fits_target') and (b := _strict_int(r.get('batch_size'))) is not None]
    largest = max(fitting) if fitting else rec.get('micro_batch')
    return (
        f'micro={override} (explicit --micro-batch override, not covered by the preflight probe; '
        f'largest fitting probe {largest}, receipt recommended {rec.get("micro_batch")})'
    )


def _format_batch_summary(
    cfg: TrainConfig,
    receipt: Mapping[str, Any] | None,
    *,
    gpu_name: str | None,
    batches: tuple[int, int, int] | None,
    micro_batch_override: int = 0,
) -> str:
    label_gpu = gpu_name or (receipt or {}).get('gpu_name') or 'unknown GPU'
    if batches is not None and isinstance(receipt, Mapping):
        rec = receipt.get('recommended_batches') or {}
        micro_part = (
            _micro_override_note(rec, micro_batch_override) if micro_batch_override > 0
            else f'micro={batches[0]} ({rec.get("micro_batch_vram_pct")}%)'
        )
        return (
            f'Using preflight-tuned batches for {label_gpu}: '
            f'{micro_part}, '
            f'val={batches[1]} ({rec.get("val_batch_vram_pct")}%), '
            f'legality={batches[2]} ({rec.get("legality_batch_vram_pct")}%)'
        )
    if micro_batch_override > 0:
        return (
            f'Preflight batches not reusable for {label_gpu}; keeping explicit --micro-batch {micro_batch_override} '
            f'and enabling live --auto-batch for val/legality (target {cfg.target_vram_frac:.0%}).'
        )
    return (
        f'Preflight batches not reusable for {label_gpu}; '
        f'enabling live --auto-batch (target {cfg.target_vram_frac:.0%}).'
    )


def _format_knob_value(knob: _KnobSpec, value: Any) -> str:
    if knob.kind in ('csv_ints', 'mask_mix'):
        return ','.join(str(x) for x in value)
    return str(value)


def _render_knob_flags(knob: _KnobSpec, cfg: TrainConfig, *, force_emit: bool = False) -> list[str]:
    if not force_emit and knob.render_policy == 'never':
        return []
    val = getattr(cfg, knob.field)
    default_val = getattr(_default_config_for_scale(cfg.scale), knob.field)
    if not force_emit:
        if knob.render_policy == 'if_set' and val is None:
            return []
        if knob.render_policy == 'if_non_default' and val == default_val:
            return []
    if knob.kind == 'bool_optional':
        flag_stem = knob.flag[2:]
        return [knob.flag if bool(val) else f'--no-{flag_stem}']
    if knob.kind == 'store_true':
        return [knob.flag] if bool(val) else []
    if val is None:
        return []
    return [knob.flag, _format_knob_value(knob, val)]


def _assert_all_overrides_renderable(cfg: TrainConfig) -> None:
    base = _default_config_for_scale(cfg.scale)
    dropped: list[str] = []
    for fname in TrainConfig.model_fields:
        if fname in _LAUNCH_OWNED_CONFIG_FIELDS:
            continue
        knob = _KNOB_BY_FIELD.get(fname)
        if knob is not None and knob.render_policy != 'never':
            continue
        if getattr(cfg, fname) != getattr(base, fname):
            dropped.append(f'{fname}={getattr(cfg, fname)!r}')
    if dropped:
        raise ValueError(
            'EttinLaunch.train_cmd() cannot serialize non-default TrainConfig field(s) '
            f'that have no trainer launch flag: {", ".join(dropped)}'
        )


class EttinLaunch(BaseModel):
    """Three-stage Colab launch contract (`preflight`, `train`, `stage2`) wrapping one `TrainConfig`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    config: TrainConfig
    work_dir: str = '/content/ettin_work'
    out_root: str = '/content/outputs'
    python_bin: str = '/usr/bin/python3'
    wandb_group: str | None = None
    device: str = 'cuda'
    amp_bf16: bool = True
    resume: bool = True
    # >0: trainer micro batch forced to this value instead of the preflight receipt's recommendation.
    micro_batch_override: int = 0

    @model_validator(mode='after')
    def _validate_launch(self) -> EttinLaunch:
        for attr in ('work_dir', 'out_root', 'python_bin', 'device'):
            if not str(getattr(self, attr)).strip():
                raise ValueError(f'{attr} must be non-empty')
        override = int(self.micro_batch_override)
        if override < 0:
            raise ValueError(f'micro_batch_override must be >= 0 (0 = use the preflight receipt), got {override}')
        if override > 0 and int(self.config.global_batch) % override != 0:
            raise ValueError(
                f'--micro-batch {override} must exactly divide --global-batch {self.config.global_batch} '
                f'(gradient accumulation must be a whole number of steps)'
            )
        if not self.config.run_name:
            spec = edata.ETTIN_SCALES[self.config.scale]
            object.__setattr__(self, 'config', self.config.with_updates(run_name=spec.arm_code(self.config.init_mode)))
        return self

    def with_updates(self, **updates: Any) -> EttinLaunch:
        """Return a new validated `EttinLaunch` with `updates` applied."""
        data = {k: getattr(self, k) for k in type(self).model_fields}
        data.update(updates)
        return type(self).model_validate(data)

    @classmethod
    def for_colab_vm(
        cls,
        config: TrainConfig,
        *,
        wandb_group: str | None = None,
        python_bin: str = '/usr/bin/python3',
        micro_batch_override: int = 0,
    ) -> EttinLaunch:
        """Standard detached Google Colab VM layout used by `colab_ettin_supervisor.py`."""
        return cls(
            config=config, wandb_group=wandb_group, python_bin=python_bin,
            micro_batch_override=int(micro_batch_override or 0),
        )

    @classmethod
    def for_colab_notebook(
        cls,
        config: TrainConfig,
        *,
        out_root: str | Path,
        work_dir: str | Path = '/content/ettin_work',
        wandb_group: str | None = None,
        python_bin: str | None = None,
    ) -> EttinLaunch:
        """Interactive Google Colab notebook layout writing directly to Google Drive `out_root`."""
        return cls(
            config=config,
            work_dir=str(work_dir),
            out_root=str(out_root),
            python_bin=python_bin or sys.executable,
            wandb_group=wandb_group,
        )

    @property
    def arm(self) -> str:
        return self.config.run_name

    @property
    def cooldown_arm(self) -> str:
        return self.config.cooldown_run_name or f'{self.arm}_cooldown'

    @property
    def repo_code_dir(self) -> str:
        return f'{self.work_dir}/repo/code'

    @property
    def table_path(self) -> str:
        return f'{self.work_dir}/results/lossdata84_foul_play_ridge_214k.npz'

    @property
    def validator_dir(self) -> str:
        return f'{self.work_dir}/runtime/validator-913da36'

    @property
    def wandb_dir(self) -> str:
        return f'{self.out_root}/wandb'

    @property
    def preflight_receipt_path(self) -> str:
        return f'{self.out_root}/cuda_preflight_{self.config.scale}.json'

    @property
    def arm_out_dir(self) -> str:
        return f'{self.out_root}/{self.arm}'

    def remote_init_checkpoint_path(self, local_path: str | Path) -> str:
        """VM path where the Colab supervisor uploads a local `--init-from-checkpoint` file (name kept for provenance)."""
        return f'{self.out_root}/init_checkpoints/{Path(local_path).name}'

    def log_path(self, stem: str | None = None) -> str:
        return f'{self.out_root}/logs/{stem or self.arm}.log'

    def stage2_out_path(self, stem: str) -> str:
        return f'{self.out_root}/eval/stage2_{stem}.json'

    def for_arm(self, init_mode: str, *, run_name: str = '') -> EttinLaunch:
        """Derive a paired `'pretrained'` or `'random'` arm keeping the exact shared recipe and layout."""
        spec = edata.ETTIN_SCALES[self.config.scale]
        new_run_name = run_name or spec.arm_code(init_mode)
        return self.with_updates(config=self.config.with_updates(init_mode=init_mode, run_name=new_run_name))

    def check_receipt(
        self,
        receipt: Mapping[str, Any] | None,
        *,
        gpu_name: str | None = None,
        bundle_sha256: str | None = None,
    ) -> ReceiptStatus:
        """Audit a CUDA preflight receipt for core validity and GPU-matched batch reuse."""
        digest = _eye_read_preview_digest(receipt)
        override = int(self.micro_batch_override)
        core_reasons = _check_core_receipt(receipt, bundle_sha256=bundle_sha256)
        if core_reasons:
            return ReceiptStatus(
                valid=False,
                batches_reusable=False,
                reasons=tuple(core_reasons),
                batches=None,
                batch_summary=_format_batch_summary(
                    self.config, receipt, gpu_name=gpu_name, batches=None, micro_batch_override=override,
                ),
                preview_digest=digest,
            )
        assert receipt is not None
        # The receipt is audited on its own recommendation; an explicit micro-batch override is applied
        # afterwards in `train_cmd` and never makes the receipt invalid or non-reusable.
        tune_reasons, batches = _check_receipt_tuning_match(self.config, receipt, gpu_name=gpu_name)
        return ReceiptStatus(
            valid=True,
            batches_reusable=batches is not None,
            reasons=tuple(tune_reasons),
            batches=batches,
            batch_summary=_format_batch_summary(
                self.config, receipt, gpu_name=gpu_name, batches=batches, micro_batch_override=override,
            ),
            preview_digest=digest,
        )

    def cuda_env(
        self,
        *,
        wandb_mode: str | None = None,
        base_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Environment overrides required on every Colab CUDA subprocess (`AGENTS.md`)."""
        env = dict(base_env) if base_env is not None else {}
        env['PYTHONUNBUFFERED'] = '1'
        env['WANDB_DIR'] = self.wandb_dir
        if not env.get('PYTORCH_CUDA_ALLOC_CONF'):
            env['PYTORCH_CUDA_ALLOC_CONF'] = DEFAULT_ALLOC_CONF
        if wandb_mode is not None:
            env['WANDB_MODE'] = wandb_mode
        return env

    def preflight_cmd(self) -> list[str]:
        """Render the `ettin_mdlm_preflight.py --mode cuda-preflight` command for this launch spec."""
        cmd = [
            self.python_bin, '-u', f'{self.repo_code_dir}/scripts/ettin_mdlm_preflight.py',
            '--mode', 'cuda-preflight',
            '--table', self.table_path,
            '--out-dir', self.out_root,
            '--showdown-dir', self.validator_dir,
        ]
        for knob in _TRAIN_KNOBS:
            if 'preflight' not in knob.scopes:
                continue
            cmd.extend(_render_knob_flags(knob, self.config, force_emit=(knob.field == 'target_vram_frac')))
        return cmd

    def train_cmd(
        self,
        *,
        preflight_receipt: Mapping[str, Any] | None = None,
        live_gpu_name: str | None = None,
        receipt_path: str | Path | None = None,
        bundle_sha256: str | None = None,
        require_valid_receipt: bool = False,
    ) -> list[str]:
        """Render the `ettin_mdlm_train.py` command with preflight-tuned batches or live `--auto-batch`."""
        _assert_all_overrides_renderable(self.config)
        status = self.check_receipt(
            preflight_receipt,
            gpu_name=live_gpu_name,
            bundle_sha256=bundle_sha256,
        )
        if preflight_receipt is not None or require_valid_receipt:
            status.require_valid()
        cmd = [
            self.python_bin, '-u', f'{self.repo_code_dir}/scripts/ettin_mdlm_train.py',
            '--run-name', self.arm,
            '--table', self.table_path,
            '--out-dir', self.arm_out_dir,
        ]
        for knob in _TRAIN_KNOBS:
            cmd.extend(_render_knob_flags(knob, self.config))
        cmd.extend(['--device', self.device])
        if self.amp_bf16:
            cmd.append('--amp-bf16')
        cmd.extend([
            '--showdown-dir', self.validator_dir,
            '--wandb-group', self.wandb_group or f'ettin-{self.config.scale}-mdlm',
        ])
        if self.resume:
            cmd.append('--resume')
        override = int(self.micro_batch_override)
        if status.batches_reusable and status.batches is not None:
            receipt_micro, val_b, leg_b = status.batches
            micro_b = override if override > 0 else receipt_micro
            cmd.extend([
                '--micro-batch', str(micro_b),
                '--val-batch', str(val_b),
                '--legality-batch', str(leg_b),
                '--no-auto-batch',
                '--vram-receipt', str(receipt_path or self.preflight_receipt_path),
            ])
            if micro_b != receipt_micro:
                cmd.append('--micro-batch-overrides-receipt')
        else:
            if override > 0:
                # An explicit --micro-batch is excluded from live tuning; only val/legality are auto-tuned.
                cmd.extend(['--micro-batch', str(override)])
            cmd.extend(['--auto-batch', '--target-vram-frac', str(float(self.config.target_vram_frac))])
        return cmd

    def stage2_cmd(
        self,
        *,
        checkpoint_name: str | None = None,
        steps: int | None = None,
        extra_args: Sequence[str] = (),
    ) -> list[str]:
        """Render the `ettin_mdlm_eval.py stage2` command for this arm's deliverable checkpoint.

        `extra_args` are appended last, so a repeated flag such as `--n-teams 2048` overrides the default.
        """
        ckpt_file = checkpoint_name or f'{self.arm}.pt'
        eff_steps = int(self.config.legality_steps if steps is None else steps)
        if eff_steps < 1:
            raise ValueError(f'stage2 steps must be >= 1, got {eff_steps}')
        out_stem = Path(ckpt_file).stem
        cmd = [
            self.python_bin, '-u', f'{self.repo_code_dir}/scripts/ettin_mdlm_eval.py',
            'stage2',
            '--checkpoint', f'{self.arm_out_dir}/{ckpt_file}',
            '--table', self.table_path,
            '--out', self.stage2_out_path(out_stem),
            '--steps', str(eff_steps),
            '--device', self.device,
        ]
        if self.amp_bf16:
            cmd.append('--amp-bf16')
        if self.config.guided_decoding_order != esample.DEFAULT_GUIDED_DECODING_ORDER:
            cmd.extend(['--guided-decoding-order', self.config.guided_decoding_order])
        if self.config.unguided_decoding_order != esample.DEFAULT_UNGUIDED_DECODING_ORDER:
            cmd.extend(['--unguided-decoding-order', self.config.unguided_decoding_order])
        cmd.extend([
            '--auto-batch',
            '--target-vram-frac', str(float(self.config.target_vram_frac)),
            '--showdown-dir', self.validator_dir,
        ])
        cmd.extend(str(arg) for arg in extra_args)
        return cmd
