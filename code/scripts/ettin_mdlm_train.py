"""Reusable Ettin ModernBERT Masked Diffusion Language Model (MDLM) trainer (#502, #503).

Supports both pretrained (`--init-mode pretrained` via `AutoModelForMaskedLM.from_pretrained`) and
randomly initialized (`--init-mode random` via `AutoModelForMaskedLM.from_config`) modes across all
pinned Ettin scales (`17m`, `68m`, `150m`), enforcing every contract invariant from
`code/docs/ettin-encoder-diffusion.md`:
  - `attn_implementation = "sdpa"`, `reference_compile = False`, `tok_embeddings.padding_idx = None`
  - Pure `float32` on MPS (refusing `amp_bf16` on MPS due to `transformers 4.57.3` RoPE bug);
    `float32` master weights + `amp_bf16` on CUDA (with `verify_cuda_bf16_parity` `< 0.5` assertion)
  - Sparse masked-token head projection (`model.decoder(model.head(h[masked]))`, exact parity)
  - Pure token-level absorbing MDLM (`t ~ U(1e-3, 1.0)` antithetic, `1 / (t + 1e-6)` masked CE on
    the 324 slot tokens, separate value-token vs `[PAD]`-token loss logging by `t` stratum)
  - 80-epoch cap with deterministic 8-stratum fixed-`t` validation grid (`patience = 3`, `min_delta = 0.0`)
  - Per-epoch unconstrained `rule_shares` + `[PAD]` commit-rank logging into authoritative results JSON
    and Weights & Biases (`rule_shares/<rule>` via `code/src/wandb_tracking.py`)
  - Best EMA checkpoint, periodic matched-epoch EMA checkpoints `(1, 5, 10, 20, 33, 40, 60, 80)`,
    and automatic Drive/local resume (`--resume`).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import lr_schedule84 as lr_sched
import wandb_tracking as wandb_track
from early_stopping import EarlyStopper


@dataclass(frozen=True)
class EttinLossOutput:
    """Scalar MDLM loss plus separated value-token, `[PAD]`-token, and `(t_band, field_type)` diagnostics."""

    loss: torch.Tensor
    weighted_nll_sum: float
    eligible_count: int
    masked_count: int
    unweighted_ce_sum: float
    value_ce_sum: float
    value_masked_count: int
    value_weighted_nll_sum: float
    pad_ce_sum: float
    pad_masked_count: int
    pad_weighted_nll_sum: float
    stratum_sums: dict[str, tuple[float, int, float, int]] | None = None
    t_band_field_sums: dict[str, tuple[float, int]] | None = None


DEFAULT_EPOCHS = 80
MAX_EPOCHS = 80
LOSS_WEIGHTINGS: tuple[str, ...] = ('inv_t', 'uniform')
BEST_METRICS: tuple[str, ...] = ('val_loss', 'val_unweighted_ce')
EXPECTED_ETTIN_ROPE_THETA = 160000.0
DEFAULT_MASK_MIX: tuple[float, float, float] = (0.0, 0.0, 1.0)
PHASE_BUNDLE_MASK_MIX: tuple[float, float, float] = (0.5, 0.2, 0.3)
HIGH_T_THRESHOLD = 0.8125
PERMANENT_STOP_REASONS = frozenset({'early_stopping', 'non_finite_loss', 'worse_than_control'})
DEFAULT_TARGET_VRAM_FRAC = 0.85
MAX_TARGET_VRAM_FRAC = 0.95
DEFAULT_VAL_BATCH = 32
DEFAULT_LEGALITY_BATCH = 16
DEFAULT_VAL_BATCH_CAP = 256
_EVAL_BATCH_LADDER: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_ALL_AUTOBATCH_FIELDS: tuple[str, ...] = ('micro_batch', 'val_batch', 'legality_batch')


def _train_probe_t(batch_size: int, global_batch: int | None = None) -> float:
    """High-quantile upper bound on mean `t` for a micro-batch sliced from a global-step antithetic draw."""
    mb = max(1, int(batch_size))
    gb = mb if global_batch is None else max(mb, int(global_batch))
    if mb >= gb:
        return min(1.0, 0.5 + 0.5 / mb + 0.01)
    # Finite-population std of a size-mb slice drawn without replacement from Uniform(0, 1) is sqrt((1 - mb/gb) / (12 * mb)).
    return min(1.0, 0.5 + 5.0 * math.sqrt((1.0 - mb / gb) / (12.0 * mb)) + 0.01)


def load_control_val_losses(
    path: str | Path,
    *,
    expected_val_ordering: tuple[bool, bool] | None = None,
) -> dict[int, float]:
    """Load `{epoch: val_loss}` from a control run JSON (`curves` list), verifying validation ordering parity."""
    raw = json.loads(Path(path).read_text())
    if expected_val_ordering is not None:
        ctrl_cfg = raw.get('config') if isinstance(raw, dict) else None
        if not isinstance(ctrl_cfg, dict):
            raise ValueError(
                f'Control curve JSON {path} is missing config metadata; cannot verify validation ordering parity '
                f'(expected val_slots={expected_val_ordering[0]}, val_moves={expected_val_ordering[1]}).'
            )
        ctrl_ordering = edata.resolve_val_shuffle_flags(
            bool(ctrl_cfg.get('val_shuffle_slots', False)),
            bool(ctrl_cfg.get('shuffle_moves', False)),
        )
        if ctrl_ordering != expected_val_ordering:
            raise ValueError(
                f'Control curve JSON {path} validation ordering mismatch: '
                f'control=(val_slots={ctrl_ordering[0]}, val_moves={ctrl_ordering[1]}) vs '
                f'run=(val_slots={expected_val_ordering[0]}, val_moves={expected_val_ordering[1]}). '
                'Refusing to compare incompatible validation losses.'
            )
    curves = raw.get('curves') if isinstance(raw, dict) else None
    out = (
        {
            int(row['epoch']): float(row['val_loss'])
            for row in curves
            if row.get('epoch') is not None and row.get('val_loss') is not None
        }
        if isinstance(curves, list)
        else {}
    )
    if not out:
        raise ValueError(f'Control curve JSON {path} contained no epoch val_loss entries')
    return out


class ControlCurveGuard:
    """Stop an arm if validation loss stays strictly above a control curve for `patience` epochs after `after_epoch`."""

    def __init__(
        self,
        control_val_losses: dict[int, float] | None = None,
        *,
        after_epoch: int = 5,
        patience: int = 3,
    ) -> None:
        self.control_val_losses: dict[int, float] = dict(control_val_losses or {})
        self.after_epoch: int = int(after_epoch)
        self.patience: int = int(patience)
        self.consecutive_worse: int = 0

    def observe(self, epoch: int, val_loss: float) -> tuple[float | None, bool]:
        ctrl = self.control_val_losses.get(int(epoch))
        if ctrl is None:
            return None, False
        if int(epoch) > self.after_epoch:
            self.consecutive_worse = (self.consecutive_worse + 1) if float(val_loss) > ctrl else 0
        return ctrl, self.should_stop()

    def should_stop(self) -> bool:
        return bool(self.control_val_losses and self.patience > 0 and self.consecutive_worse >= self.patience)

    def state_dict(self) -> dict[str, int]:
        return {'consecutive_worse': self.consecutive_worse}

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict):
            return
        self.consecutive_worse = int(state.get('consecutive_worse', 0))


def reader_run_name(scale: str, init_mode: str, run_name: str, custom_name: str = '', *, explicit: str = '') -> str:
    """Descriptive reader-facing label with the code identifier in parentheses (`AGENTS.md`)."""
    chosen = (explicit or custom_name).strip()
    if chosen:
        return chosen
    prefix = 'Pretrained' if init_mode == 'pretrained' else 'Random-init'
    return f'{prefix} Ettin {scale.upper()} masked diffusion ({run_name})'


def _validate_mask_mix(mask_mix: tuple[float, float, float]) -> None:
    if len(mask_mix) != 3:
        raise ValueError(f'mask_mix must have 3 floats (field, mon, token), got {mask_mix!r}')
    if any(not math.isfinite(float(p)) or float(p) < 0.0 for p in mask_mix):
        raise ValueError(f'mask_mix entries must be finite and >= 0, got {mask_mix!r}')
    if abs(sum(float(p) for p in mask_mix) - 1.0) > 1e-6:
        raise ValueError(f'mask_mix must sum to 1.0, got {mask_mix!r} (sum={sum(mask_mix):.6f})')


def _validate_train_config(cfg: TrainConfig) -> None:
    if cfg.epochs < 1:
        raise ValueError(f'epochs must be >= 1, got {cfg.epochs}')
    if cfg.legality_teams < 1:
        raise ValueError(
            'legality_teams must be >= 1: every text diffusion training run must log '
            f'per-epoch rule-breaking shares (AGENTS.md), got {cfg.legality_teams}'
        )
    if int(cfg.unguided_legality_teams) < 0:
        raise ValueError(f'unguided_legality_teams must be >= 0, got {cfg.unguided_legality_teams}')
    if int(cfg.patience) < 0:
        raise ValueError(f'patience must be >= 0 (0 disables early stopping), got {cfg.patience}')
    for field_name in ('global_batch', 'micro_batch', 'val_batch', 'legality_steps', 'legality_batch'):
        val = int(getattr(cfg, field_name))
        if val < 1:
            raise ValueError(f'{field_name} must be >= 1, got {val}')
    if not cfg.val_strata_t:
        raise ValueError('val_strata_t must be non-empty')
    _validate_train_config_phase559(cfg)


def _validate_train_config_phase559(cfg: TrainConfig) -> None:
    if cfg.lr_schedule not in lr_sched.SCHEDULES:
        raise ValueError(f'lr_schedule must be one of {lr_sched.SCHEDULES}, got {cfg.lr_schedule!r}')
    if not (0.0 < float(cfg.adam_beta2) < 1.0):
        raise ValueError(f'adam_beta2 must be in (0, 1), got {cfg.adam_beta2}')
    if cfg.best_metric not in BEST_METRICS:
        raise ValueError(f'best_metric must be one of {BEST_METRICS}, got {cfg.best_metric!r}')
    if cfg.global_attn_every_n_layers is not None and int(cfg.global_attn_every_n_layers) < 1:
        raise ValueError(f'global_attn_every_n_layers must be >= 1 or None, got {cfg.global_attn_every_n_layers}')
    _validate_mask_mix(cfg.mask_mix)
    if cfg.loss_weighting not in LOSS_WEIGHTINGS:
        raise ValueError(f'loss_weighting must be one of {LOSS_WEIGHTINGS}, got {cfg.loss_weighting!r}')
    if int(cfg.constraint_probe_teams) < 0:
        raise ValueError(f'constraint_probe_teams must be >= 0, got {cfg.constraint_probe_teams}')


@dataclass(frozen=True)
class TrainConfig:
    """Full hyperparameter & IO specification for one Ettin MDLM training run."""

    scale: str = '17m'
    init_mode: str = 'pretrained'
    table_path: str = ''
    out_dir: str = ''
    run_name: str = ''
    reader_name: str = ''
    epochs: int = DEFAULT_EPOCHS
    stop_after_epoch: int | None = None
    global_batch: int = 128
    micro_batch: int = 32
    val_batch: int = 32
    peak_lr: float = 3e-4
    min_lr: float = 3e-5
    lr_schedule: str = 'gidd_cosine'
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    adam_beta2: float = 0.98
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    patience: int = 3
    early_stopping_threshold: float = 0.0
    best_metric: str = 'val_loss'
    global_attn_every_n_layers: int | None = None
    mask_mix: tuple[float, float, float] = DEFAULT_MASK_MIX
    loss_weighting: str = 'inv_t'
    init_from_checkpoint: str | None = None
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
    grad_checkpointing: bool = False
    legality_teams: int = esample.DEFAULT_LEGALITY_TEAMS
    legality_steps: int = esample.DEFAULT_STEPS
    legality_batch: int = 16
    legality_ask: float = esample.DEFAULT_LEGALITY_ASK
    legality_guidance: float = esample.DEFAULT_GUIDANCE
    legality_seed: int = esample.DEFAULT_LEGALITY_SEED
    unguided_legality_teams: int = 0
    matched_epochs: tuple[int, ...] = edata.MATCHED_EPOCHS
    max_train_rows: int | None = None
    max_val_rows: int | None = None
    val_strata_t: tuple[float, ...] = edata.VAL_STRATA_T
    resume: bool = False
    smoke: bool = False
    showdown_dir: str | None = None
    auto_batch: bool = False
    auto_batch_fields: tuple[str, ...] = _ALL_AUTOBATCH_FIELDS
    target_vram_frac: float = DEFAULT_TARGET_VRAM_FRAC
    vram_receipt_path: str | None = None

    def effective_end_epoch(self) -> int:
        return self.epochs if self.stop_after_epoch is None else min(self.epochs, int(self.stop_after_epoch))

    def __post_init__(self) -> None:
        _validate_train_config(self)
        if self.stop_after_epoch is not None and not (1 <= int(self.stop_after_epoch) <= self.epochs):
            raise ValueError(f'stop_after_epoch must be in 1..{self.epochs}, got {self.stop_after_epoch}')
        if not (0.0 < float(self.target_vram_frac) <= MAX_TARGET_VRAM_FRAC):
            raise ValueError(
                f'target_vram_frac must be in (0, {MAX_TARGET_VRAM_FRAC}], got {self.target_vram_frac}'
            )
        if int(self.worse_than_control_patience) < 1:
            raise ValueError(f'worse_than_control_patience must be >= 1, got {self.worse_than_control_patience}')
        if int(self.worse_than_control_after_epoch) < 0:
            raise ValueError(f'worse_than_control_after_epoch must be >= 0, got {self.worse_than_control_after_epoch}')


def resolve_device(requested: str = 'auto') -> torch.device:
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def resolve_amp_bf16(requested: bool, device: torch.device) -> bool:
    """Enforce pure fp32 on MPS (`transformers 4.57.3` RoPE bug) and allow amp_bf16 only on CUDA."""
    if device.type == 'mps':
        if requested:
            raise ValueError(
                'amp_bf16 is forbidden on MPS due to the transformers 4.57.3 ModernBertRotaryEmbedding RoPE bug; '
                'run MPS in pure float32'
            )
        return False
    if device.type == 'cuda':
        return bool(requested and torch.cuda.is_bf16_supported())
    return False


def _tok_embeddings(model: torch.nn.Module) -> torch.nn.Module | None:
    backbone = getattr(model, 'model', None)
    embeddings = getattr(backbone, 'embeddings', None)
    return getattr(embeddings, 'tok_embeddings', None)


def clear_embedding_padding_idx(model: torch.nn.Module) -> None:
    """Disable `padding_idx` on ModernBERT's input embeddings so attended in-slot `[PAD]` gets symmetric grads."""
    emb = _tok_embeddings(model)
    if emb is not None and getattr(emb, 'padding_idx', None) is not None:
        emb.padding_idx = None


def verify_tied_embeddings(model: torch.nn.Module) -> bool:
    """Confirm `decoder.weight` shares storage with `tok_embeddings.weight` when both exist."""
    emb = _tok_embeddings(model)
    dec = getattr(model, 'decoder', None)
    if emb is None or dec is None:
        return True
    return emb.weight.data_ptr() == dec.weight.data_ptr()


def load_ettin_tokenizer(scale: str = '17m') -> Any:
    from transformers import AutoTokenizer

    spec = edata.ETTIN_SCALES[scale]
    return AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)


def apply_attention_config(config: Any, global_attn_every_n_layers: int | None) -> list[str] | None:
    """Override `global_attn_every_n_layers` and rebuild `layer_types`, asserting RoPE parity for `n=1` (#559)."""
    if global_attn_every_n_layers is None:
        return list(getattr(config, 'layer_types', ()) or ()) or None
    n = int(global_attn_every_n_layers)
    if n < 1:
        raise ValueError(f'global_attn_every_n_layers must be >= 1, got {n}')
    if n == 1:
        local_theta = getattr(config, 'local_rope_theta', None)
        global_theta = getattr(config, 'global_rope_theta', None)
        if (
            local_theta is None
            or global_theta is None
            or float(local_theta) != float(global_theta)
            or float(global_theta) != EXPECTED_ETTIN_ROPE_THETA
        ):
            raise ValueError(
                f'All-global attention requires local_rope_theta == global_rope_theta == '
                f'{EXPECTED_ETTIN_ROPE_THETA}, got local={local_theta!r}, global={global_theta!r}'
            )
    config.global_attn_every_n_layers = n
    num_layers = int(getattr(config, 'num_hidden_layers', 0))
    layer_types = ['full_attention' if (i % n == 0) else 'sliding_attention' for i in range(num_layers)]
    config.layer_types = layer_types
    return layer_types


def verify_attention_config(model: torch.nn.Module, global_attn_every_n_layers: int | None) -> None:
    """Assert built ModernBERT layers match `global_attn_every_n_layers` and `layer_types`."""
    if global_attn_every_n_layers is None:
        return
    n = int(global_attn_every_n_layers)
    cfg = getattr(model, 'config', None)
    if cfg is not None:
        expected = ['full_attention' if (i % n == 0) else 'sliding_attention' for i in range(int(cfg.num_hidden_layers))]
        if getattr(cfg, 'global_attn_every_n_layers', None) != n or list(getattr(cfg, 'layer_types', ()) or ()) != expected:
            raise RuntimeError(
                f'Attention config mismatch after build: global_attn_every_n_layers='
                f'{getattr(cfg, "global_attn_every_n_layers", None)!r}, layer_types={getattr(cfg, "layer_types", None)!r}'
            )
    layers = getattr(getattr(model, 'model', None), 'layers', None)
    if layers is None or n != 1:
        return
    for idx, layer in enumerate(layers):
        attn = getattr(layer, 'attn', None)
        if attn is not None and hasattr(attn, 'local_attention') and attn.local_attention != (-1, -1):
            raise RuntimeError(f'Layer {idx} still has local_attention={attn.local_attention} != (-1, -1)')


def build_ettin_model(
    scale: str = '17m',
    *,
    init_mode: str = 'pretrained',
    seed: int = 0,
    grad_checkpointing: bool = False,
    global_attn_every_n_layers: int | None = None,
) -> torch.nn.Module:
    """Load pretrained Ettin (`from_pretrained`) or paired random-init Ettin (`from_config`)."""
    from transformers import AutoConfig, AutoModelForMaskedLM

    spec = edata.ETTIN_SCALES[scale]
    config = AutoConfig.from_pretrained(spec.repo, revision=spec.revision)
    config.reference_compile = False
    config._attn_implementation = 'sdpa'
    apply_attention_config(config, global_attn_every_n_layers)

    if init_mode == 'pretrained':
        model = AutoModelForMaskedLM.from_pretrained(
            spec.repo,
            revision=spec.revision,
            config=config,
            dtype=torch.float32,
        )
    elif init_mode == 'random':
        torch.manual_seed(int(seed))
        model = AutoModelForMaskedLM.from_config(config, attn_implementation='sdpa')
        model = model.to(dtype=torch.float32)
    else:
        raise ValueError(f'init_mode must be "pretrained" or "random", got {init_mode!r}')

    verify_attention_config(model, global_attn_every_n_layers)
    clear_embedding_padding_idx(model)
    if not verify_tied_embeddings(model):
        model.tie_weights()
    if grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def antithetic_t(batch_size: int, device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stratified antithetic `t ~ U(TIME_EPSILON, 1.0)` matching MDLM and `diffusion84.py`."""
    offset = torch.rand(1, device=device, generator=generator, dtype=torch.float32)
    grid = (offset + torch.arange(batch_size, device=device, dtype=torch.float32) / float(batch_size)) % 1.0
    perm = torch.randperm(batch_size, device=device, generator=generator)
    u = grid[perm]
    return edata.TIME_EPSILON + (1.0 - edata.TIME_EPSILON) * u


def _sparse_masked_logits(
    model: torch.nn.Module,
    noised_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    masked_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute logits strictly at `masked_mask` positions (`[N_masked, V]`) with exact full-head parity."""
    if attention_mask.ndim != 2:
        raise ValueError(f'attention_mask must be 2D (B, L), got shape {tuple(attention_mask.shape)}')
    if hasattr(model, 'model') and hasattr(model, 'head') and hasattr(model, 'decoder'):
        hidden = model.model(input_ids=noised_ids, attention_mask=attention_mask).last_hidden_state
        return model.decoder(model.head(hidden[masked_mask]))
    return model(input_ids=noised_ids, attention_mask=attention_mask).logits[masked_mask]


def _bucket_stratum_sums(
    t: torch.Tensor,
    masked_mask: torch.Tensor,
    token_ce: torch.Tensor,
    is_pad: torch.Tensor,
    strata_t: Sequence[float] = edata.VAL_STRATA_T,
) -> dict[str, tuple[float, int, float, int]]:
    """Bucket per-token value and `[PAD]` CE into equal-width `t` strata matching `VAL_STRATA_T`."""
    n_strata = len(strata_t)
    row_bins = torch.clamp((t * float(n_strata)).long(), 0, n_strata - 1)
    tok_bins = row_bins.unsqueeze(1).expand_as(masked_mask)[masked_mask]
    out: dict[str, tuple[float, int, float, int]] = {}
    for idx, t_mid in enumerate(strata_t):
        in_bin = tok_bins == idx
        if not bool(in_bin.any()):
            continue
        v_mask = in_bin & (~is_pad)
        p_mask = in_bin & is_pad
        out[f't_{t_mid:.4f}'] = (
            float(token_ce[v_mask].sum().item()),
            int(v_mask.sum().item()),
            float(token_ce[p_mask].sum().item()),
            int(p_mask.sum().item()),
        )
    return out


def _bucket_t_band_field_sums(
    t: torch.Tensor,
    masked_mask: torch.Tensor,
    token_ce: torch.Tensor,
    is_pad: torch.Tensor,
    field_type_ids: torch.Tensor,
) -> dict[str, tuple[float, int]]:
    """Zero-cost `(t_band, field_type)` value-token CE breakdown (low_t < 0.5, mid_t, high_t >= 0.8125)."""
    tok_t = t.unsqueeze(1).expand_as(masked_mask)[masked_mask]
    tok_ft = field_type_ids.to(device=masked_mask.device).unsqueeze(0).expand_as(masked_mask)[masked_mask]
    is_val = ~is_pad
    bands = (
        ('low_t', tok_t < 0.5),
        ('mid_t', (tok_t >= 0.5) & (tok_t < HIGH_T_THRESHOLD)),
        ('high_t', tok_t >= HIGH_T_THRESHOLD),
    )
    out: dict[str, tuple[float, int]] = {}
    for band_name, band_mask in bands:
        base = band_mask & is_val
        if not bool(base.any()):
            continue
        for ft_id, ft_name in enumerate(edata.FIELD_TYPES):
            sel = base & (tok_ft == ft_id)
            if bool(sel.any()):
                out[f'{band_name}:{ft_name}'] = (float(token_ce[sel].sum().item()), int(sel.sum().item()))
    return out


def _sample_mixed_u_mask(
    batch_size: int,
    seq_len: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
    mask_mix: tuple[float, float, float],
    semantic_group_ids: torch.Tensor | None,
    mon_group_ids: torch.Tensor | None,
) -> torch.Tensor:
    """Sample `[B, L]` masking uniforms for token-only or `(p_field, p_mon, p_token)` mixed masking (#559)."""
    if tuple(float(x) for x in mask_mix) == DEFAULT_MASK_MIX:
        return torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
    p_field, p_mon, _ = mask_mix
    mode_u = torch.rand((batch_size,), device=device, generator=generator, dtype=torch.float32)
    u = torch.rand((batch_size, seq_len), device=device, generator=generator, dtype=torch.float32)
    if p_field > 0.0:
        if semantic_group_ids is None:
            raise ValueError('semantic_group_ids is required when field-span masking probability > 0')
        g_ids = semantic_group_ids.to(device=device, dtype=torch.long)
        n_grp = int(g_ids.max().item()) + 1
        u_f = torch.rand((batch_size, n_grp), device=device, generator=generator, dtype=torch.float32)[:, g_ids.clamp(min=0)]
        u = torch.where((mode_u < p_field).unsqueeze(1), u_f, u)
    if p_mon > 0.0:
        if mon_group_ids is None:
            raise ValueError('mon_group_ids is required when whole-Pokémon masking probability > 0')
        m_ids = mon_group_ids.to(device=device, dtype=torch.long)
        n_mon = int(m_ids.max().item()) + 1
        u_m = torch.rand((batch_size, n_mon), device=device, generator=generator, dtype=torch.float32)[:, m_ids.clamp(min=0)]
        is_mon = (mode_u >= p_field) & (mode_u < p_field + p_mon)
        u = torch.where(is_mon.unsqueeze(1), u_m, u)
    return u


def _loss_weights_grid(
    t: torch.Tensor,
    batch_size: int,
    seq_len: int,
    loss_weighting: str,
) -> torch.Tensor:
    if loss_weighting == 'inv_t':
        return (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1).expand(batch_size, seq_len)
    if loss_weighting == 'uniform':
        return torch.full((batch_size, seq_len), 2.0, device=t.device, dtype=torch.float32)
    raise ValueError(f'Unknown loss_weighting {loss_weighting!r}; choose from {LOSS_WEIGHTINGS}')


def ettin_mdlm_loss(
    model: torch.nn.Module,
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    t_values: torch.Tensor | None = None,
    u_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    use_amp_bf16: bool = False,
    track_strata: bool = False,
    mask_mix: tuple[float, float, float] = DEFAULT_MASK_MIX,
    loss_weighting: str = 'inv_t',
    semantic_group_ids: torch.Tensor | None = None,
    mon_group_ids: torch.Tensor | None = None,
    field_type_ids: torch.Tensor | None = None,
) -> EttinLossOutput:
    """Absorbing MDLM loss supporting token or 54-field/6-mon/token mix, `1/t` or uniform `w(t)=2.0` weighting."""
    device = batch.input_ids.device
    batch_size, seq_len = batch.input_ids.shape
    maskable = batch.labels != -100
    t = antithetic_t(batch_size, device, generator) if t_values is None else t_values.to(device=device, dtype=torch.float32)
    if u_mask is None:
        u = _sample_mixed_u_mask(
            batch_size,
            seq_len,
            device=device,
            generator=generator,
            mask_mix=mask_mix,
            semantic_group_ids=semantic_group_ids,
            mon_group_ids=mon_group_ids,
        )
    else:
        u = u_mask.to(device=device, dtype=torch.float32)

    masked_mask = (u < t.unsqueeze(1).expand(batch_size, seq_len)) & maskable
    noised_ids = torch.where(masked_mask, torch.full_like(batch.input_ids, int(mask_id)), batch.input_ids)

    eligible_count = int(maskable.sum().item())
    masked_count = int(masked_mask.sum().item())
    if masked_count == 0:
        zero = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        return EttinLossOutput(zero, 0.0, eligible_count, 0, 0.0, 0.0, 0, 0.0, 0.0, 0, 0.0)

    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if (use_amp_bf16 and device.type == 'cuda')
        else contextlib.nullcontext()
    )
    with amp_ctx:
        logits_masked = _sparse_masked_logits(model, noised_ids, batch.attention_mask, masked_mask)

    token_ce = F.cross_entropy(logits_masked.float(), batch.labels[masked_mask], reduction='none')
    token_w = _loss_weights_grid(t, batch_size, seq_len, loss_weighting)[masked_mask]
    weighted_nll = token_ce * token_w
    loss = weighted_nll.sum() / float(max(eligible_count, 1))

    is_pad = batch.slot_pad_mask[masked_mask]
    is_val = ~is_pad
    ce_det = token_ce.detach()
    stratum_sums = _bucket_stratum_sums(t, masked_mask, ce_det, is_pad) if track_strata else None
    tb_field_sums = (
        _bucket_t_band_field_sums(t, masked_mask, ce_det, is_pad, field_type_ids)
        if field_type_ids is not None
        else None
    )
    return EttinLossOutput(
        loss=loss,
        weighted_nll_sum=float(weighted_nll.sum().item()),
        eligible_count=eligible_count,
        masked_count=masked_count,
        unweighted_ce_sum=float(token_ce.sum().item()),
        value_ce_sum=float(token_ce[is_val].sum().item()),
        value_masked_count=int(is_val.sum().item()),
        value_weighted_nll_sum=float(weighted_nll[is_val].sum().item()),
        pad_ce_sum=float(token_ce[is_pad].sum().item()),
        pad_masked_count=int(is_pad.sum().item()),
        pad_weighted_nll_sum=float(weighted_nll[is_pad].sum().item()),
        stratum_sums=stratum_sums,
        t_band_field_sums=tb_field_sums,
    )


@torch.no_grad()
def verify_cuda_bf16_parity(
    model: torch.nn.Module,
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    max_diff_limit: float = 0.5,
) -> dict[str, Any]:
    """Assert CUDA `amp_bf16` logits match pure `float32` within `max_diff_limit` (`#502`, `#503`)."""
    device = batch.input_ids.device
    if device.type != 'cuda':
        return {'skipped': True, 'reason': f'device is {device.type}, not cuda'}
    was_training = model.training
    model.eval()
    maskable = batch.labels != -100
    noised = torch.where(maskable, torch.full_like(batch.input_ids, int(mask_id)), batch.input_ids)
    logits_fp32 = _sparse_masked_logits(model, noised, batch.attention_mask, maskable).float()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits_bf16 = _sparse_masked_logits(model, noised, batch.attention_mask, maskable).float()
    if was_training:
        model.train()
    diff = (logits_fp32 - logits_bf16).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    passed = max_diff < float(max_diff_limit)
    if not passed:
        raise RuntimeError(f'CUDA amp_bf16 parity failed: max_logit_diff={max_diff:.4f} >= {max_diff_limit}')
    return {'skipped': False, 'passed': passed, 'max_logit_diff': max_diff, 'mean_logit_diff': mean_diff}


def _micro_batch_candidates(global_batch: int) -> list[int]:
    """Return sorted exact divisors of `global_batch` so gradient accumulation stays mathematically exact."""
    gb = max(1, int(global_batch))
    return [d for d in range(1, gb + 1) if gb % d == 0]


def _eval_batch_candidates(base: int, cap: int) -> list[int]:
    """Return sorted candidate batch sizes up to `cap`, including 1.5x steps (12/24/48/96/192)."""
    limit = max(1, int(cap))
    vals = {b for b in _EVAL_BATCH_LADDER if b <= limit}
    vals.add(max(1, min(int(base), limit)))
    vals.add(limit)
    return sorted(vals)


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', ())
    return bool((oom_cls and isinstance(exc, oom_cls)) or 'out of memory' in str(exc).lower())


def _normalize_probe_result(res: int | tuple[int, int] | None) -> tuple[int, int] | None:
    if res is None:
        return None
    if isinstance(res, tuple):
        return int(res[0]), int(res[1])
    val = int(res)
    return val, val


def _probe_row(
    bsz: int,
    mem_pair: tuple[int, int] | None,
    *,
    target_bytes: int,
    total_bytes: int,
) -> dict[str, Any]:
    if mem_pair is None:
        return {
            'batch_size': int(bsz),
            'peak_alloc_mib': None,
            'peak_reserved_mib': None,
            'peak_mem_mib': None,
            'vram_pct': None,
            'oom': True,
            'fits_target': False,
        }
    alloc_b, reserved_b = mem_pair
    peak_b = max(alloc_b, reserved_b)
    pct = 100.0 * peak_b / max(total_bytes, 1)
    return {
        'batch_size': int(bsz),
        'peak_alloc_mib': round(alloc_b / (1024 ** 2), 1),
        'peak_reserved_mib': round(reserved_b / (1024 ** 2), 1),
        'peak_mem_mib': round(peak_b / (1024 ** 2), 1),
        'vram_pct': round(pct, 1),
        'oom': False,
        'fits_target': peak_b <= target_bytes,
    }


def _probe_ascending(
    candidates: Sequence[int],
    probe_fn: Callable[[int], int | tuple[int, int] | None],
    *,
    target_bytes: int,
    total_bytes: int,
) -> tuple[int | None, tuple[int, int], int | None, tuple[int, int], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    best_b: int | None = None
    best_pair = (0, 0)
    fallback_b: int | None = None
    fallback_pair = (0, 0)
    for bsz in candidates:
        pair = _normalize_probe_result(probe_fn(bsz))
        rows.append(_probe_row(bsz, pair, target_bytes=target_bytes, total_bytes=total_bytes))
        if pair is None:
            break
        if fallback_b is None:
            fallback_b, fallback_pair = bsz, pair
        if max(pair) <= target_bytes:
            best_b, best_pair = bsz, pair
        else:
            break
    return best_b, best_pair, fallback_b, fallback_pair, rows


def _probe_descending(
    candidates: Sequence[int],
    probe_fn: Callable[[int], int | tuple[int, int] | None],
    *,
    target_bytes: int,
    total_bytes: int,
    fallback_b: int | None,
    fallback_pair: tuple[int, int],
) -> tuple[int | None, tuple[int, int], int | None, tuple[int, int], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    best_b: int | None = None
    best_pair = (0, 0)
    for bsz in reversed(candidates):
        pair = _normalize_probe_result(probe_fn(bsz))
        rows.append(_probe_row(bsz, pair, target_bytes=target_bytes, total_bytes=total_bytes))
        if pair is None:
            continue
        fallback_b, fallback_pair = bsz, pair
        if max(pair) <= target_bytes:
            best_b, best_pair = bsz, pair
            break
    return best_b, best_pair, fallback_b, fallback_pair, rows


def _select_batch_for_vram_target(
    candidates: Sequence[int],
    base: int,
    probe_fn: Callable[[int], int | tuple[int, int] | None],
    *,
    target_bytes: int,
    total_bytes: int,
    label: str = 'batch',
) -> tuple[int, tuple[int, int], bool, list[dict[str, Any]]]:
    """Pick the largest candidate batch whose measured peak VRAM stays within `target_bytes`."""
    ordered = sorted({max(1, int(c)) for c in candidates})
    start_idx = max((i for i, val in enumerate(ordered) if val <= int(base)), default=0)

    best_b, best_pair, fb_b, fb_pair, rows = _probe_ascending(
        ordered[start_idx:], probe_fn, target_bytes=target_bytes, total_bytes=total_bytes
    )
    if best_b is None and start_idx > 0:
        best_b, best_pair, fb_b, fb_pair, down_rows = _probe_descending(
            ordered[:start_idx], probe_fn, target_bytes=target_bytes, total_bytes=total_bytes,
            fallback_b=fb_b, fallback_pair=fb_pair,
        )
        rows.extend(down_rows)

    if best_b is not None:
        return best_b, best_pair, True, rows
    if fb_b is not None:
        return fb_b, fb_pair, False, rows
    raise RuntimeError(
        f'CUDA VRAM autotune failed for {label}: every candidate batch {ordered} ran out of memory'
    )


def _estimate_unallocated_training_overhead_bytes(
    model: torch.nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    include_ema: bool = False,
    include_optim: bool = False,
    include_grad: bool = False,
) -> int:
    """Estimate GPU bytes for EMA weights, AdamW moments, and accumulated gradients not yet allocated."""
    total_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    overhead = total_param_bytes if include_ema else 0
    if include_optim and (optimizer is None or len(optimizer.state) == 0):
        overhead += 2 * trainable_bytes
    if include_grad:
        has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
        if not has_grad:
            overhead += trainable_bytes
    return int(overhead)


def _tile_rows(rows_x: np.ndarray, rows_w: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    if len(rows_x) >= count:
        return rows_x[:count], rows_w[:count]
    reps = math.ceil(count / max(len(rows_x), 1))
    return np.tile(rows_x, (reps, 1))[:count], np.tile(rows_w, reps)[:count]


def _cuda_peak_bytes_after(device: torch.device, overhead_bytes: int) -> tuple[int, int]:
    torch.cuda.synchronize(device)
    alloc = int(torch.cuda.max_memory_allocated(device)) + int(overhead_bytes)
    reserved = int(torch.cuda.max_memory_reserved(device)) + int(overhead_bytes)
    return alloc, reserved


def _reset_cuda_probe_memory(device: torch.device, model: torch.nn.Module) -> None:
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def _make_cuda_batch_probes(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    device: torch.device,
    global_batch: int = 128,
    use_amp_bf16: bool,
    val_strata_t: Sequence[float],
    legality_ask: float,
    legality_guidance: float,
    eval_overhead_bytes: int,
    train_overhead_bytes: int,
) -> dict[str, Callable[[int], tuple[int, int] | None]]:
    """Build non-mutating CUDA peak-memory probes for training, validation, and CFG legality sampling."""
    max_val_t = float(max(val_strata_t))
    dev_idx = 0 if device.index is None else int(device.index)
    cond_row = torch.from_numpy(batcher.blank_canvas_ids(legality_ask)).to(device)
    uncond_row = (
        torch.from_numpy(batcher.blank_canvas_ids(None)).to(device)
        if float(legality_guidance) != 1.0
        else None
    )

    def probe_train(bsz: int) -> tuple[int, int] | None:
        was_training = model.training
        model.train()
        try:
            _reset_cuda_probe_memory(device, model)
            with torch.random.fork_rng(devices=[dev_idx], device_type='cuda'):
                sx, sw = _tile_rows(train_x, train_w, bsz)
                batch, _, _ = batcher.assemble(sx, sw)
                t_vec = torch.full((bsz,), _train_probe_t(bsz, global_batch), device=device, dtype=torch.float32)
                out = ettin_mdlm_loss(
                    model, batch.to(device), mask_id=batcher.mask_id, t_values=t_vec, use_amp_bf16=use_amp_bf16
                )
                out.loss.backward()
                del out, batch, t_vec
            return _cuda_peak_bytes_after(device, train_overhead_bytes)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            return None
        finally:
            model.zero_grad(set_to_none=True)
            model.train(was_training)
            gc.collect()
            torch.cuda.empty_cache()

    def probe_val(bsz: int) -> tuple[int, int] | None:
        was_training = model.training
        model.eval()
        try:
            _reset_cuda_probe_memory(device, model)
            with torch.no_grad(), torch.random.fork_rng(devices=[dev_idx], device_type='cuda'):
                sx, sw = _tile_rows(val_x, val_w, bsz)
                batch, _, _ = batcher.assemble(sx, sw)
                t_vec = torch.full((bsz,), max_val_t, device=device, dtype=torch.float32)
                out = ettin_mdlm_loss(
                    model, batch.to(device), mask_id=batcher.mask_id, t_values=t_vec, use_amp_bf16=use_amp_bf16
                )
                del out, batch, t_vec
            return _cuda_peak_bytes_after(device, eval_overhead_bytes)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            return None
        finally:
            model.train(was_training)
            gc.collect()
            torch.cuda.empty_cache()

    def probe_legality(bsz: int) -> tuple[int, int] | None:
        was_training = model.training
        model.eval()
        try:
            _reset_cuda_probe_memory(device, model)
            with torch.no_grad(), torch.random.fork_rng(devices=[dev_idx], device_type='cuda'):
                res = esample.sample_ettin_mdlm(
                    model,
                    cond_row.unsqueeze(0).expand(bsz, -1),
                    batcher.slot_indices,
                    mask_id=batcher.mask_id,
                    canvas_uncond=None if uncond_row is None else uncond_row.unsqueeze(0).expand(bsz, -1),
                    guidance=legality_guidance,
                    temperature=1.0,
                    steps=2,
                    row_seeds=list(range(2026, 2026 + bsz)),
                    use_amp_bf16=use_amp_bf16,
                )
                del res
            return _cuda_peak_bytes_after(device, eval_overhead_bytes)
        except RuntimeError as exc:
            if not _is_cuda_oom(exc):
                raise
            return None
        finally:
            model.train(was_training)
            gc.collect()
            torch.cuda.empty_cache()

    return {'micro_batch': probe_train, 'val_batch': probe_val, 'legality_batch': probe_legality}


def _tune_or_pin(
    field_name: str,
    tune_set: set[str],
    candidates: Sequence[int],
    base: int,
    probe_fn: Callable[[int], int | tuple[int, int] | None],
    *,
    target_bytes: int,
    total_bytes: int,
) -> tuple[int, tuple[int, int], bool, list[dict[str, Any]]]:
    if field_name not in tune_set:
        return int(base), (0, 0), True, []
    return _select_batch_for_vram_target(
        candidates, base, probe_fn, target_bytes=target_bytes, total_bytes=total_bytes, label=field_name
    )


def autotune_cuda_batch_sizes(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    device: torch.device,
    global_batch: int = 128,
    base_micro_batch: int = 32,
    base_val_batch: int = DEFAULT_VAL_BATCH,
    base_legality_batch: int = DEFAULT_LEGALITY_BATCH,
    legality_teams: int = esample.DEFAULT_LEGALITY_TEAMS,
    val_strata_t: Sequence[float] = edata.VAL_STRATA_T,
    legality_ask: float = esample.DEFAULT_LEGALITY_ASK,
    legality_guidance: float = esample.DEFAULT_GUIDANCE,
    use_amp_bf16: bool = True,
    target_vram_frac: float = DEFAULT_TARGET_VRAM_FRAC,
    tune_fields: Sequence[str] = _ALL_AUTOBATCH_FIELDS,
    optimizer: torch.optim.Optimizer | None = None,
    include_ema_overhead: bool = False,
    include_optim_overhead: bool = True,
    _total_bytes: int | None = None,
    _gpu_name: str | None = None,
    _probes: dict[str, Callable[[int], int | tuple[int, int] | None]] | None = None,
) -> dict[str, Any]:
    """Tune `micro_batch`, `val_batch`, and `legality_batch` to target `target_vram_frac` on CUDA without altering `global_batch`."""
    if not (0.0 < float(target_vram_frac) <= MAX_TARGET_VRAM_FRAC):
        raise ValueError(f'target_vram_frac must be in (0, {MAX_TARGET_VRAM_FRAC}], got {target_vram_frac}')
    if _probes is None and device.type != 'cuda':
        raise ValueError(f'autotune_cuda_batch_sizes requires a CUDA device, got {device}')

    total_bytes = int(
        _total_bytes if _total_bytes is not None else torch.cuda.get_device_properties(device).total_memory
    )
    gpu_name = str(_gpu_name if _gpu_name is not None else torch.cuda.get_device_name(device))
    target_bytes = int(total_bytes * float(target_vram_frac))
    tune_set = set(tune_fields)

    if _probes is None:
        eval_overhead = _estimate_unallocated_training_overhead_bytes(
            model, optimizer=optimizer, include_ema=include_ema_overhead,
            include_optim=include_optim_overhead, include_grad=False,
        )
        train_overhead = _estimate_unallocated_training_overhead_bytes(
            model, optimizer=optimizer, include_ema=include_ema_overhead,
            include_optim=include_optim_overhead, include_grad=True,
        )
        probes = _make_cuda_batch_probes(
            model, batcher, train_x, train_w, val_x, val_w,
            device=device, global_batch=global_batch, use_amp_bf16=use_amp_bf16, val_strata_t=val_strata_t,
            legality_ask=legality_ask, legality_guidance=legality_guidance,
            eval_overhead_bytes=eval_overhead, train_overhead_bytes=train_overhead,
        )
    else:
        probes = _probes

    micro_b, micro_pair, micro_ok, micro_rows = _tune_or_pin(
        'micro_batch', tune_set, _micro_batch_candidates(global_batch), base_micro_batch,
        probes['micro_batch'], target_bytes=target_bytes, total_bytes=total_bytes,
    )
    val_cap = min(DEFAULT_VAL_BATCH_CAP, max(1, len(val_x)))
    val_b, val_pair, val_ok, val_rows = _tune_or_pin(
        'val_batch', tune_set, _eval_batch_candidates(base_val_batch, val_cap), base_val_batch,
        probes['val_batch'], target_bytes=target_bytes, total_bytes=total_bytes,
    )
    leg_cap = max(1, int(legality_teams))
    leg_b, leg_pair, leg_ok, leg_rows = _tune_or_pin(
        'legality_batch', tune_set, _eval_batch_candidates(base_legality_batch, leg_cap), base_legality_batch,
        probes['legality_batch'], target_bytes=target_bytes, total_bytes=total_bytes,
    )

    if _probes is None and device.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()

    def _mib(n: int) -> float:
        return round(n / (1024 ** 2), 1)

    def _pct(n: int) -> float:
        return round(100.0 * n / max(total_bytes, 1), 1)

    micro_peak, val_peak, leg_peak = max(micro_pair), max(val_pair), max(leg_pair)
    overall_alloc = max(micro_pair[0], val_pair[0], leg_pair[0])
    overall_res = max(micro_pair[1], val_pair[1], leg_pair[1])
    overall_peak = max(overall_alloc, overall_res)
    return {
        'passed': bool(micro_ok and val_ok and leg_ok),
        'gpu_name': gpu_name,
        'total_mem_mib': _mib(total_bytes),
        'target_vram_frac': float(target_vram_frac),
        'target_mem_mib': _mib(target_bytes),
        'tuned_fields': sorted(tune_set),
        'global_batch': int(global_batch),
        'micro_batch': int(micro_b),
        'val_batch': int(val_b),
        'legality_batch': int(leg_b),
        'micro_batch_fits_target': bool(micro_ok),
        'val_batch_fits_target': bool(val_ok),
        'legality_batch_fits_target': bool(leg_ok),
        'micro_batch_peak_alloc_mib': _mib(micro_pair[0]),
        'micro_batch_peak_reserved_mib': _mib(micro_pair[1]),
        'micro_batch_peak_mib': _mib(micro_peak),
        'micro_batch_vram_pct': _pct(micro_peak),
        'val_batch_peak_alloc_mib': _mib(val_pair[0]),
        'val_batch_peak_reserved_mib': _mib(val_pair[1]),
        'val_batch_peak_mib': _mib(val_peak),
        'val_batch_vram_pct': _pct(val_peak),
        'legality_batch_peak_alloc_mib': _mib(leg_pair[0]),
        'legality_batch_peak_reserved_mib': _mib(leg_pair[1]),
        'legality_batch_peak_mib': _mib(leg_peak),
        'legality_batch_vram_pct': _pct(leg_peak),
        'peak_alloc_mib': _mib(overall_alloc),
        'peak_reserved_mib': _mib(overall_res),
        'peak_mem_mib': _mib(overall_peak),
        'peak_vram_pct': _pct(overall_peak),
        'probes': {
            'micro_batch': micro_rows,
            'val_batch': val_rows,
            'legality_batch': leg_rows,
        },
    }


class LossAccumulator:
    """Typed running accumulator for total, value-token, `[PAD]`-token, per-`t`-stratum, and `(t_band, field)` losses."""

    def __init__(self) -> None:
        self.weighted_nll_sum = 0.0
        self.eligible_count = 0.0
        self.masked_count = 0.0
        self.unweighted_ce_sum = 0.0
        self.value_ce_sum = 0.0
        self.value_masked_count = 0.0
        self.value_weighted_nll_sum = 0.0
        self.pad_ce_sum = 0.0
        self.pad_masked_count = 0.0
        self.pad_weighted_nll_sum = 0.0
        self._strata: dict[str, list[float]] = {}
        self._t_band_fields: dict[str, list[float]] = {}

    def add(self, out: EttinLossOutput) -> None:
        self.weighted_nll_sum += out.weighted_nll_sum
        self.eligible_count += float(out.eligible_count)
        self.masked_count += float(out.masked_count)
        self.unweighted_ce_sum += out.unweighted_ce_sum
        self.value_ce_sum += out.value_ce_sum
        self.value_masked_count += float(out.value_masked_count)
        self.value_weighted_nll_sum += out.value_weighted_nll_sum
        self.pad_ce_sum += out.pad_ce_sum
        self.pad_masked_count += float(out.pad_masked_count)
        self.pad_weighted_nll_sum += out.pad_weighted_nll_sum
        if out.stratum_sums:
            for key, (v_ce, v_n, p_ce, p_n) in out.stratum_sums.items():
                slot = self._strata.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                slot[0] += v_ce
                slot[1] += float(v_n)
                slot[2] += p_ce
                slot[3] += float(p_n)
        if out.t_band_field_sums:
            for key, (ce_sum, count) in out.t_band_field_sums.items():
                slot = self._t_band_fields.setdefault(key, [0.0, 0.0])
                slot[0] += ce_sum
                slot[1] += float(count)

    def _finalize_t_band_fields(self) -> dict[str, dict[str, float]]:
        nested: dict[str, dict[str, float]] = {}
        for key, (ce_sum, count) in sorted(self._t_band_fields.items()):
            if count <= 0.0:
                continue
            band, field = key.split(':', 1)
            nested.setdefault(band, {})[field] = ce_sum / count
        return nested

    def finalize(self) -> dict[str, Any]:
        elig = max(self.eligible_count, 1.0)
        masked = max(self.masked_count, 1.0)
        val_m = max(self.value_masked_count, 1.0)
        pad_m = max(self.pad_masked_count, 1.0)
        result: dict[str, Any] = {
            'loss': self.weighted_nll_sum / elig,
            'unweighted_ce': self.unweighted_ce_sum / masked,
            'value_ce': self.value_ce_sum / val_m,
            'pad_ce': self.pad_ce_sum / pad_m,
            'value_weighted_loss': self.value_weighted_nll_sum / elig,
            'pad_weighted_loss': self.pad_weighted_nll_sum / elig,
            'masked_count': int(self.masked_count),
            'value_masked_count': int(self.value_masked_count),
            'pad_masked_count': int(self.pad_masked_count),
        }
        if self._strata:
            result['by_stratum'] = {
                k: {
                    'value_ce': v[0] / max(v[1], 1.0),
                    'pad_ce': v[2] / max(v[3], 1.0),
                    'value_masked_count': int(v[1]),
                    'pad_masked_count': int(v[3]),
                }
                for k, v in sorted(self._strata.items())
            }
        if self._t_band_fields:
            by_tb = self._finalize_t_band_fields()
            result['by_t_band_field_value_ce'] = by_tb
            high = by_tb.get('high_t') or {}
            result['high_t_item_value_ce'] = high.get('item')
            result['high_t_statPoints_value_ce'] = high.get('statPoints')
        return result


@torch.no_grad()
def evaluate_deterministic_val(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 32,
    strata_t: Sequence[float] = edata.VAL_STRATA_T,
    use_amp_bf16: bool = False,
    base_seed: int = 20261130,
    shuffle_slots: bool = True,
    shuffle_moves: bool | None = None,
) -> dict[str, Any]:
    """Evaluate exact noise-free validation rows across fixed `t` strata with per-(row, stratum) masks.

    When `shuffle_slots=True` (default), each row receives a fixed per-`(base_seed, row_idx)` permutation
    of its 6 Pokémon slots (and non-empty moves when `shuffle_moves` is True, defaulting to `shuffle_slots`),
    decoupling validation from on-disk alphabetical ordering while staying strictly invariant to `batch_size`.
    """
    was_training = model.training
    model.eval()
    total_acc = LossAccumulator()
    per_stratum: dict[str, dict[str, float]] = {}
    n_rows = len(val_x)
    ft_ids_t = torch.from_numpy(batcher.slot_field_type_ids).to(device=device)
    eff_shuffle_moves = shuffle_slots if shuffle_moves is None else bool(shuffle_moves)
    eval_x = (
        edata.deterministic_shuffle_rows_84(
            val_x,
            empty_move_id=batcher.empty_move_id,
            base_seed=base_seed,
            shuffle_slots=shuffle_slots,
            shuffle_moves=eff_shuffle_moves,
        )
        if (shuffle_slots or eff_shuffle_moves)
        else val_x
    )

    for s_idx, t_val in enumerate(strata_t):
        s_acc = LossAccumulator()
        for start in range(0, n_rows, int(batch_size)):
            end = min(start + int(batch_size), n_rows)
            row_ids = list(range(start, end))
            batch, _, _ = batcher.assemble(eval_x[start:end], val_w[start:end])
            batch = batch.to(device)
            u_mask = edata.deterministic_stratum_u_mask(row_ids, s_idx, batcher.seq_len, base_seed=base_seed)
            t_vec = torch.full((end - start,), float(t_val), device=device, dtype=torch.float32)
            out = ettin_mdlm_loss(
                model,
                batch,
                mask_id=batcher.mask_id,
                t_values=t_vec,
                u_mask=u_mask,
                use_amp_bf16=use_amp_bf16,
                field_type_ids=ft_ids_t,
            )
            s_acc.add(out)
            total_acc.add(out)
        per_stratum[f't_{t_val:.4f}'] = s_acc.finalize()

    if was_training:
        model.train()
    summary = total_acc.finalize()
    summary['shuffle_slots'] = bool(shuffle_slots)
    summary['shuffle_moves'] = bool(eff_shuffle_moves)
    summary['by_stratum'] = per_stratum
    return summary


def _batched_slot_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    slot_positions: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
    use_amp_bf16: bool,
) -> torch.Tensor:
    amp_ctx = (
        torch.amp.autocast('cuda', dtype=torch.bfloat16)
        if (use_amp_bf16 and device.type == 'cuda')
        else contextlib.nullcontext()
    )
    chunks: list[torch.Tensor] = []
    n = len(input_ids)
    for start in range(0, n, int(batch_size)):
        x = input_ids[start:start + int(batch_size)].to(device)
        attn = torch.ones_like(x, dtype=torch.long)
        with amp_ctx:
            logits = esample.slot_logits(model, x, attn, slot_positions)
        chunks.append(logits.float())
    return torch.cat(chunks, dim=0)


def _stat_points_3masked_probe(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    clean_ids: torch.Tensor,
    probe_x: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    use_amp_bf16: bool,
) -> dict[str, float | int]:
    """Single-pass continuous legal probability mass on 3-masked Stat Points (`SpA, SpD, Spe`, `sum <= 66`)."""
    masked_stats = ('SpA', 'SpD', 'Spe')
    positions = [batcher._slot_lookup[f'team[{s}].statPoints.{st}'].first_token for s in range(6) for st in masked_stats]
    pos_t = torch.tensor(positions, dtype=torch.long, device=device)
    noised = clean_ids.clone()
    noised[:, positions] = batcher.mask_id
    logits = _batched_slot_logits(
        model, noised, pos_t, device=device, batch_size=batch_size, use_amp_bf16=use_amp_bf16
    )
    probs = F.softmax(logits, dim=-1).view(len(probe_x), 6, 3, -1).cpu()
    tok_tables = [torch.from_numpy(batcher._tables[f'statPoints.{st}'][1:34, 0]) for st in masked_stats]

    legal_masses: list[float] = []
    valid_masses: list[float] = []
    cond_masses: list[float] = []
    for i in range(len(probe_x)):
        for s in range(6):
            vis_sum = sum(int(probe_x[i, 48 + s * 6 + j]) - 1 for j in range(3))
            budget = 66 - vis_sum
            p0 = probs[i, s, 0, tok_tables[0]].numpy()
            p1 = probs[i, s, 1, tok_tables[1]].numpy()
            p2 = probs[i, s, 2, tok_tables[2]].numpy()
            valid = float(p0.sum() * p1.sum() * p2.sum())
            legal = 0.0 if budget < 0 else float(np.convolve(np.convolve(p0, p1), p2)[: budget + 1].sum())
            legal_masses.append(legal)
            valid_masses.append(valid)
            cond_masses.append(legal / valid if valid > 1e-12 else 0.0)
    return {
        'stat_points_legal_mass': float(np.mean(legal_masses)),
        'stat_points_valid_int_mass': float(np.mean(valid_masses)),
        'stat_points_legal_given_valid': float(np.mean(cond_masses)),
        'stat_points_n_mons': len(legal_masses),
    }


def _dup_item_3visible_probe(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    clean_ids: torch.Tensor,
    probe_x: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
    use_amp_bf16: bool,
) -> dict[str, float | int]:
    """Single-pass forbidden duplicate-item mass on `team[3..5].item` with `team[0..2]` visible (#559)."""
    noised = clean_ids.clone()
    masked_half = torch.from_numpy(batcher.mon_group_ids >= 3)
    noised[:, masked_half] = batcher.mask_id

    item_len = int(batcher.slot_lens['item'])
    item_positions = [
        p
        for s in (3, 4, 5)
        for p in range(
            batcher._slot_lookup[f'team[{s}].item'].first_token,
            batcher._slot_lookup[f'team[{s}].item'].first_token + item_len,
        )
    ]
    pos_t = torch.tensor(item_positions, dtype=torch.long, device=device)
    logits = _batched_slot_logits(
        model, noised, pos_t, device=device, batch_size=batch_size, use_amp_bf16=use_amp_bf16
    )
    log_probs = F.log_softmax(logits, dim=-1).view(len(probe_x), 3, item_len, -1)
    item_table = torch.from_numpy(batcher._tables['item'][1:]).to(device=device, dtype=torch.long)
    item_lp = torch.zeros((len(probe_x), 3, len(item_table)), device=device, dtype=torch.float32)
    for off in range(item_len):
        item_lp = item_lp + log_probs[:, :, off, item_table[:, off]]
    item_p = item_lp.exp().cpu()

    forb_masses: list[float] = []
    valid_masses: list[float] = []
    forb_shares: list[float] = []
    for i in range(len(probe_x)):
        forb_ids = sorted({int(probe_x[i, s * 8 + 2]) - 1 for s in (0, 1, 2) if int(probe_x[i, s * 8 + 2]) > 0})
        valid_vec = item_p[i].sum(dim=-1)
        forb_vec = item_p[i, :, forb_ids].sum(dim=-1) if forb_ids else torch.zeros(3)
        share_vec = forb_vec / valid_vec.clamp(min=1e-12)
        forb_masses.extend(forb_vec.tolist())
        valid_masses.extend(valid_vec.tolist())
        forb_shares.extend(share_vec.tolist())
    return {
        'dup_item_forbidden_mass': float(np.mean(forb_masses)),
        'dup_item_valid_item_mass': float(np.mean(valid_masses)),
        'dup_item_forbidden_valid_share': float(np.mean(forb_shares)),
        'dup_item_n_slots': len(forb_masses),
    }


@torch.no_grad()
def evaluate_constraint_mass_probes(
    model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    device: torch.device,
    use_amp_bf16: bool = False,
    max_teams: int = 64,
    batch_size: int = 64,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Cheap per-epoch single-pass constraint-mass probes (`<0.5 s/epoch`, #559 Guardrail 4)."""
    n_teams = min(int(max_teams), len(val_x))
    if n_teams < 1:
        return {}
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(int(seed))
    clean_batch, probe_x, _ = batcher.assemble(
        val_x[:n_teams], val_w[:n_teams], shuffle_slots=True, rng=rng
    )
    sp_res = _stat_points_3masked_probe(
        model, batcher, clean_batch.input_ids, probe_x, device=device, batch_size=batch_size, use_amp_bf16=use_amp_bf16
    )
    dup_res = _dup_item_3visible_probe(
        model, batcher, clean_batch.input_ids, probe_x, device=device, batch_size=batch_size, use_amp_bf16=use_amp_bf16
    )
    if was_training:
        model.train()
    return {
        'n_teams': int(n_teams),
        **sp_res,
        **dup_res,
        'seconds': round(time.perf_counter() - t0, 4),
    }


def build_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    beta2: float = 0.98,
) -> torch.optim.AdamW:
    """AdamW `(0.9, beta2)`, `eps=1e-6`, excluding biases & LayerNorms from weight decay (Ettin/WSD recipe)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or 'norm' in name.lower() or name.endswith('.bias'):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {'params': decay_params, 'weight_decay': float(weight_decay)},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=float(lr), betas=(0.9, float(beta2)), eps=1e-6)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, *, step: int, decay: float) -> None:
    """EMA update with warmup `min(decay, (1 + step) / (10 + step))` matching `diffusion84.py`.

    The warmup is MDLM's and UDLM's, which use decay 0.9999. Our 0.999 has no paper source; `diffusion84.py` gives the citations.
    """
    d = min(float(decay), (1.0 + float(step)) / (10.0 + float(step)))
    for ema_p, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        ema_p.data.mul_(d).add_(p.data, alpha=1.0 - d)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pt.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _ema_checkpoint_payload(
    ema_model: torch.nn.Module,
    cfg: TrainConfig,
    spec: edata.EttinScaleSpec,
    *,
    epoch: int,
    step: int,
    best_val_loss: float,
    best_metric_value: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mcfg = getattr(ema_model, 'config', None)
    global_attn_n = getattr(mcfg, 'global_attn_every_n_layers', cfg.global_attn_every_n_layers)
    layer_types = list(getattr(mcfg, 'layer_types', ()) or ()) or None
    return {
        'model_state_dict': {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        'scale': cfg.scale,
        'init_mode': cfg.init_mode,
        'repo': spec.repo,
        'revision': spec.revision,
        'null_ask': edata.NULL_ASK,
        'global_attn_every_n_layers': global_attn_n,
        'layer_types': layer_types,
        'epoch': int(epoch),
        'step': int(step),
        'best_val_loss': float(best_val_loss),
        'best_metric': cfg.best_metric,
        'best_metric_value': float(best_val_loss if best_metric_value is None else best_metric_value),
        'config': asdict(cfg),
        **(extra or {}),
    }


def _slice_ettin_batch(batch: edata.EttinBatch, start: int, end: int) -> edata.EttinBatch:
    return edata.EttinBatch(
        batch.input_ids[start:end],
        batch.labels[start:end],
        batch.attention_mask[start:end],
        batch.slot_pad_mask[start:end],
    )


def _train_one_epoch(
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    *,
    cfg: TrainConfig,
    device: torch.device,
    use_amp_bf16: bool,
    lr_at: Callable[[int], float],
    step: int,
    epoch_rng: np.random.Generator,
    mask_gen: torch.Generator,
) -> tuple[dict[str, float], int, float, float]:
    """Run one epoch with micro-batch-invariant global-step draws & gradient accumulation."""
    model.train()
    n_train = len(train_x)
    perm = epoch_rng.permutation(n_train)
    acc = LossAccumulator()
    last_lr = float(lr_at(step))
    last_grad_norm = 0.0
    sem_ids_t = torch.from_numpy(batcher.semantic_group_ids).to(device=device)
    mon_ids_t = torch.from_numpy(batcher.mon_group_ids).to(device=device)

    for step_start in range(0, n_train, cfg.global_batch):
        step_idx = perm[step_start:step_start + cfg.global_batch]
        step_n = len(step_idx)
        step_batch, _, _ = batcher.assemble(
            train_x[step_idx],
            train_w[step_idx],
            shuffle_slots=cfg.shuffle_slots,
            shuffle_moves=cfg.shuffle_moves,
            label_noise=cfg.label_noise,
            ask_dropout=cfg.ask_dropout,
            rng=epoch_rng,
        )
        step_t = antithetic_t(step_n, device, mask_gen)
        step_u = torch.rand(
            (step_n, step_batch.input_ids.shape[1]), device=device, generator=mask_gen, dtype=torch.float32
        )
        optimizer.zero_grad(set_to_none=True)
        step_rows = float(step_n)
        for micro_start in range(0, step_n, cfg.micro_batch):
            micro_end = min(micro_start + cfg.micro_batch, step_n)
            chunk_batch = _slice_ettin_batch(step_batch, micro_start, micro_end).to(device)
            out = ettin_mdlm_loss(
                model,
                chunk_batch,
                mask_id=batcher.mask_id,
                t_values=step_t[micro_start:micro_end],
                u_mask=step_u[micro_start:micro_end],
                use_amp_bf16=use_amp_bf16,
                track_strata=True,
                mask_mix=cfg.mask_mix,
                loss_weighting=cfg.loss_weighting,
                semantic_group_ids=sem_ids_t,
                mon_group_ids=mon_ids_t,
            )
            if not torch.isfinite(out.loss):
                optimizer.zero_grad(set_to_none=True)
                return {
                    'loss': float('nan'),
                    'unweighted_ce': float('nan'),
                    'value_ce': float('nan'),
                    'pad_ce': float('nan'),
                    'non_finite': True,
                }, step, last_lr, float('nan')
            (out.loss * (float(micro_end - micro_start) / step_rows)).backward()
            acc.add(out)

        last_lr = float(lr_at(step))
        for group in optimizer.param_groups:
            group['lr'] = last_lr
        last_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        update_ema(ema_model, model, step=step, decay=cfg.ema_decay)

    return acc.finalize(), step, last_lr, last_grad_norm


def _attach_probe_fields(entry: dict[str, Any], val_metrics: dict[str, Any], probe: dict[str, Any] | None) -> None:
    if 'by_t_band_field_value_ce' in val_metrics:
        entry['val_by_t_band_field_value_ce'] = val_metrics['by_t_band_field_value_ce']
        entry['high_t_item_value_ce'] = val_metrics.get('high_t_item_value_ce')
        entry['high_t_statPoints_value_ce'] = val_metrics.get('high_t_statPoints_value_ce')
    if probe:
        entry['constraint_probe'] = probe
        for key in (
            'stat_points_legal_mass',
            'stat_points_valid_int_mass',
            'stat_points_legal_given_valid',
            'dup_item_forbidden_mass',
            'dup_item_valid_item_mass',
            'dup_item_forbidden_valid_share',
        ):
            if key in probe:
                entry[f'probe_{key}'] = float(probe[key])
        if 'seconds' in probe:
            entry['probe_seconds'] = float(probe['seconds'])


def _cuda_epoch_vram_stats(device: torch.device) -> dict[str, Any]:
    if device.type != 'cuda':
        return {}
    total_mib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)
    alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    res_mib = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return {
        'gpu_name': torch.cuda.get_device_name(device),
        'cuda_total_mem_mib': round(total_mib, 1),
        'cuda_max_mem_allocated_mib': round(alloc_mib, 1),
        'cuda_max_mem_reserved_mib': round(res_mib, 1),
        'cuda_max_mem_allocated_pct': round(100.0 * alloc_mib / max(total_mib, 1e-6), 1),
        'cuda_max_mem_reserved_pct': round(100.0 * res_mib / max(total_mib, 1e-6), 1),
    }


def _flatten_epoch_entry(
    epoch: int,
    val_metrics: dict[str, Any],
    *,
    train_metrics: dict[str, Any] | None = None,
    legality: dict[str, Any] | None = None,
    probe: dict[str, Any] | None = None,
    epoch_seconds: float = 0.0,
    lr: float | None = None,
    step: int = 0,
    grad_norm: float | None = None,
    cfg: TrainConfig | None = None,
    vram_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'epoch': int(epoch),
        'step': int(step),
        'val_loss': float(val_metrics['loss']),
        'val_unweighted_ce': float(val_metrics['unweighted_ce']),
        'val_value_ce': float(val_metrics['value_ce']),
        'val_pad_ce': float(val_metrics['pad_ce']),
        'val_value_weighted_loss': float(val_metrics['value_weighted_loss']),
        'val_pad_weighted_loss': float(val_metrics['pad_weighted_loss']),
        'val_by_stratum': val_metrics['by_stratum'],
        'epoch_seconds': round(float(epoch_seconds), 3),
    }
    _attach_probe_fields(entry, val_metrics, probe)
    if cfg is not None:
        entry.update({
            'micro_batch': int(cfg.micro_batch),
            'val_batch': int(cfg.val_batch),
            'legality_batch': int(cfg.legality_batch),
        })
    if vram_stats:
        entry.update(vram_stats)
    if train_metrics is not None:
        entry.update({
            'train_loss': float(train_metrics['loss']),
            'train_unweighted_ce': float(train_metrics['unweighted_ce']),
            'train_value_ce': float(train_metrics['value_ce']),
            'train_pad_ce': float(train_metrics['pad_ce']),
            'train_by_stratum': train_metrics.get('by_stratum', {}),
        })
    if lr is not None:
        entry['learning_rate'] = float(lr)
    if grad_norm is not None:
        entry['grad_norm'] = float(grad_norm)
    if legality:
        entry.update(legality)
    return entry


def _wandb_stratum_scalars(entry: dict[str, Any]) -> dict[str, float]:
    extra: dict[str, float] = {}
    for prefix, key in (('val_stratum', 'val_by_stratum'), ('train_stratum', 'train_by_stratum')):
        for k, s_metrics in (entry.get(key) or {}).items():
            extra[f'{prefix}/{k}_value_ce'] = float(s_metrics['value_ce'])
            extra[f'{prefix}/{k}_pad_ce'] = float(s_metrics['pad_ce'])
    return extra


def _wandb_probe_scalars(entry: dict[str, Any]) -> dict[str, float]:
    extra: dict[str, float] = {}
    for band, fields in (entry.get('val_by_t_band_field_value_ce') or {}).items():
        if not isinstance(fields, dict):
            continue
        for field, val in fields.items():
            if val is not None and math.isfinite(float(val)):
                extra[f'probe/{band}_{field}_value_ce'] = float(val)
    probe = entry.get('constraint_probe')
    if isinstance(probe, dict):
        for key, val in probe.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                extra[f'probe/{key}'] = float(val)
    return extra


def _flatten_offset_ranks(pad_diag: dict[str, Any], map_key: str, prefix: str, out: dict[str, float]) -> None:
    for field, offsets in (pad_diag.get(map_key) or {}).items():
        for idx, val in enumerate(offsets):
            if val is not None and math.isfinite(float(val)):
                out[f'pad_diag/{prefix}_{field}_off{idx}'] = float(val)


def _wandb_pad_diag_scalars(entry: dict[str, Any]) -> dict[str, float]:
    pad_diag = entry.get('pad_diagnostics')
    if not isinstance(pad_diag, dict):
        return {}
    extra: dict[str, float] = {}
    for scalar_key in ('mid_slot_pad_rate_multitoken', 'leading_slot_pad_rate_multitoken'):
        val = pad_diag.get(scalar_key)
        if val is not None and math.isfinite(float(val)):
            extra[f'pad_diag/{scalar_key}'] = float(val)
    for map_key, prefix in (
        ('mean_commit_rank_by_field_offset', 'commit_rank'),
        ('mean_pad_commit_rank_by_field_offset', 'pad_commit_rank'),
        ('mean_content_commit_rank_by_field_offset', 'content_commit_rank'),
    ):
        _flatten_offset_ranks(pad_diag, map_key, prefix, extra)
    for field, stats in (pad_diag.get('generated_name_lengths') or {}).items():
        if not isinstance(stats, dict):
            continue
        for stat_name in ('mean', 'p50', 'p90', 'train_mean', 'mean_delta_vs_train'):
            val = stats.get(stat_name)
            if val is not None and math.isfinite(float(val)):
                extra[f'pad_diag/name_len_{field}_{stat_name}'] = float(val)
    return extra


def _read_bundle_manifest() -> dict[str, Any] | None:
    manifest = Path(__file__).resolve().parents[2] / 'bundle_manifest.json'
    if not manifest.exists():
        return None
    try:
        raw = json.loads(manifest.read_text())
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def _git_head_sha() -> str | None:
    import subprocess

    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', '--short=12', 'HEAD'],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    manifest = _read_bundle_manifest()
    commit = manifest.get('git_commit') if manifest else None
    return str(commit) if commit else None


def _resume_provenance(cfg: TrainConfig, spec: edata.EttinScaleSpec, table_sha256: str) -> dict[str, Any]:
    return {
        'scale': cfg.scale,
        'init_mode': cfg.init_mode,
        'repo': spec.repo,
        'revision': spec.revision,
        'table_sha256': table_sha256,
        'epochs': int(cfg.epochs),
        'global_batch': int(cfg.global_batch),
        'peak_lr': float(cfg.peak_lr),
        'min_lr': float(cfg.min_lr),
        'lr_schedule': cfg.lr_schedule,
        'warmup_steps': int(cfg.warmup_steps),
        'adam_beta2': float(cfg.adam_beta2),
        'best_metric': cfg.best_metric,
        'global_attn_every_n_layers': cfg.global_attn_every_n_layers,
        'mask_mix': [float(x) for x in cfg.mask_mix],
        'loss_weighting': cfg.loss_weighting,
        'init_from_checkpoint': Path(cfg.init_from_checkpoint).name if cfg.init_from_checkpoint else None,
        'seed': int(cfg.seed),
        'val_strata_t': [float(t) for t in cfg.val_strata_t],
        'shuffle_slots': bool(cfg.shuffle_slots),
        'shuffle_moves': bool(cfg.shuffle_moves),
        'val_shuffle_slots': bool(cfg.val_shuffle_slots),
    }


_LEGACY_PROVENANCE_DEFAULTS: dict[str, Any] = {
    'lr_schedule': 'gidd_cosine',
    'adam_beta2': 0.98,
    'best_metric': 'val_loss',
    'global_attn_every_n_layers': None,
    'mask_mix': [0.0, 0.0, 1.0],
    'loss_weighting': 'inv_t',
    'init_from_checkpoint': None,
}


def _provenance_value_matches(
    key: str,
    saved: dict[str, Any],
    current: dict[str, Any],
    *,
    is_wsd_constant: bool,
) -> bool:
    saved_val = saved[key] if key in saved else _LEGACY_PROVENANCE_DEFAULTS.get(key)
    cur_val = current.get(key)
    if key == 'epochs' and is_wsd_constant and saved_val is not None and cur_val is not None:
        return int(cur_val) >= int(saved_val)
    return saved_val == cur_val


def _verify_resume_provenance(saved: dict[str, Any] | None, current: dict[str, Any], resume_path: Path) -> None:
    if not isinstance(saved, dict):
        raise ValueError(
            f'Resume checkpoint {resume_path} is missing provenance metadata; refusing to splice '
            'unknown state into the current experiment.'
        )
    saved_sched = saved.get('lr_schedule', _LEGACY_PROVENANCE_DEFAULTS['lr_schedule'])
    is_wsd_constant = saved_sched == 'wsd_constant' and current.get('lr_schedule') == 'wsd_constant'
    mismatches = [
        f'{k}: saved={saved.get(k, _LEGACY_PROVENANCE_DEFAULTS.get(k))!r} vs current={current.get(k)!r}'
        for k in current
        if not _provenance_value_matches(k, saved, current, is_wsd_constant=is_wsd_constant)
    ]
    if mismatches:
        raise ValueError(
            f'Resume checkpoint {resume_path} provenance mismatch (refusing to splice runs): '
            + '; '.join(mismatches)
        )


def _open_validator(cfg: TrainConfig, custom_validate: Callable[[str], str | None] | None):
    if custom_validate is not None:
        return custom_validate, None
    from showdown_validator import Validator

    val = Validator(showdown=Path(cfg.showdown_dir) if cfg.showdown_dir else None)
    return val, val


def _maybe_resume_state(
    resume_path: Path,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stopper: EarlyStopper,
    *,
    device: torch.device,
    expected_provenance: dict[str, Any],
    control_guard: ControlCurveGuard | None = None,
) -> tuple[int, int, list[dict[str, Any]], str | None]:
    if not resume_path.exists():
        return 0, 0, [], None
    ck = ckpt_io.load_checkpoint(resume_path, trusted_objects=True, map_location='cpu')
    _verify_resume_provenance(ck.get('provenance'), expected_provenance, resume_path)
    model.load_state_dict(ck['model_state_dict'])
    ema_model.load_state_dict(ck['ema_state_dict'])
    model.to(device)
    ema_model.to(device)
    optimizer.load_state_dict(ck['optimizer_state_dict'])
    stopper.load_state_dict(ck['stopper_state'])
    if control_guard is not None:
        control_guard.load_state_dict(ck.get('control_guard_state'))
    term_reason = ck.get('terminal_stop_reason')
    return int(ck['epoch']), int(ck['step']), list(ck.get('curves', ())), (str(term_reason) if term_reason else None)


def _save_resume_state(
    resume_path: Path,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stopper: EarlyStopper,
    *,
    epoch: int,
    step: int,
    curves: list[dict[str, Any]],
    provenance: dict[str, Any],
    wandb_run_id: str | None = None,
    control_guard: ControlCurveGuard | None = None,
    terminal_stop_reason: str | None = None,
) -> None:
    _atomic_save_torch(
        resume_path,
        {
            'epoch': int(epoch),
            'step': int(step),
            'provenance': provenance,
            'wandb_run_id': wandb_run_id,
            'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'ema_state_dict': {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            'optimizer_state_dict': optimizer.state_dict(),
            'stopper_state': stopper.state_dict(),
            'control_guard_state': control_guard.state_dict() if control_guard is not None else None,
            'terminal_stop_reason': terminal_stop_reason,
            'curves': curves,
        },
    )


def _log_entry(
    tracker: wandb_track.WandbTracker | None,
    entry: dict[str, Any],
    *,
    lr: float | None,
    step: int,
    grad_norm: float | None,
    best_val_loss: float,
) -> None:
    if tracker is None:
        return
    merged = {
        **entry,
        **_wandb_stratum_scalars(entry),
        **_wandb_pad_diag_scalars(entry),
        **_wandb_probe_scalars(entry),
    }
    tracker.log_epoch(merged, lr=lr, step=step, grad_norm=grad_norm, best_val_loss=best_val_loss)


def _run_eval_and_legality(
    ema_model: torch.nn.Module,
    batcher: edata.EttinFastBatcher,
    val_x: np.ndarray,
    val_w: np.ndarray,
    validate_fn: Callable[[str], str | None],
    *,
    cfg: TrainConfig,
    device: torch.device,
    use_amp_bf16: bool,
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None,
    train_name_lengths: dict[str, dict[str, float]] | None,
    known_train_lineups: set[tuple[str, ...]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if validate_fn is None or cfg.legality_teams < 1:
        raise ValueError(
            'validate_fn and legality_teams >= 1 are required: every text diffusion training run '
            'must log per-epoch rule-breaking shares (AGENTS.md)'
        )
    val_slots, val_moves = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    val_metrics = evaluate_deterministic_val(
        ema_model,
        batcher,
        val_x,
        val_w,
        device=device,
        batch_size=cfg.val_batch,
        strata_t=cfg.val_strata_t,
        use_amp_bf16=use_amp_bf16,
        shuffle_slots=val_slots,
        shuffle_moves=val_moves,
    )
    legality = esample.evaluate_epoch_legality(
        ema_model,
        batcher,
        validate_fn,
        device=device,
        n_teams=cfg.legality_teams,
        ask=cfg.legality_ask,
        guidance=cfg.legality_guidance,
        steps=cfg.legality_steps,
        seed=cfg.legality_seed,
        batch_size=cfg.legality_batch,
        use_amp_bf16=use_amp_bf16,
        known_train_keys=known_train_keys,
        known_train_lineups=known_train_lineups,
        train_name_lengths=train_name_lengths,
        keep_samples=3 if cfg.smoke else 0,
    )
    if cfg.unguided_legality_teams > 0:
        # Reuses cfg.legality_seed intentionally for a paired comparison (same per-row Gumbel seeds as the guided draw).
        legality['unguided_legality'] = esample.evaluate_epoch_legality(
            ema_model,
            batcher,
            validate_fn,
            device=device,
            n_teams=cfg.unguided_legality_teams,
            ask=None,
            guidance=1.0,
            steps=cfg.legality_steps,
            seed=cfg.legality_seed,
            batch_size=min(cfg.legality_batch, cfg.unguided_legality_teams),
            use_amp_bf16=use_amp_bf16,
            known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups,
            train_name_lengths=train_name_lengths,
            keep_samples=3 if cfg.smoke else 0,
        )
    probe = (
        evaluate_constraint_mass_probes(
            ema_model,
            batcher,
            val_x,
            val_w,
            device=device,
            use_amp_bf16=use_amp_bf16,
            max_teams=cfg.constraint_probe_teams,
            batch_size=max(cfg.val_batch, 64),
        )
        if cfg.constraint_probe_teams > 0
        else {}
    )
    return val_metrics, legality, probe


def _best_val_loss_from_stopper(stopper: EarlyStopper, cfg: TrainConfig) -> float | None:
    if not math.isfinite(stopper.best):
        return None
    if cfg.best_metric == 'val_loss':
        return float(stopper.best)
    vl = stopper.best_meta.get('val_loss')
    return float(vl) if vl is not None else float(stopper.best)


def _build_run_record(
    cfg: TrainConfig,
    spec: edata.EttinScaleSpec,
    *,
    table_sha256: str,
    n_train: int,
    n_val: int,
    device: torch.device,
    use_amp_bf16: bool,
    stopper: EarlyStopper,
    stopped_epoch: int,
    stop_reason: str,
    minutes: float,
    curves: list[dict[str, Any]],
    train_name_lengths: dict[str, dict[str, float]] | None,
    tracker: wandb_track.WandbTracker | None = None,
    nats_excluded_from_val: int = 0,
    vram_autotune: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_name = cfg.run_name or spec.arm_code(cfg.init_mode)
    best_metric_val = None if not math.isfinite(stopper.best) else float(stopper.best)
    return {
        'run_name': run_name,
        'reader_name': reader_run_name(cfg.scale, cfg.init_mode, run_name, cfg.reader_name),
        'arm_code': spec.arm_code(cfg.init_mode),
        'scale': cfg.scale,
        'init_mode': cfg.init_mode,
        'repo': spec.repo,
        'revision': spec.revision,
        'git_commit': _git_head_sha(),
        'table_sha256': table_sha256,
        'n_train': int(n_train),
        'val_rows': int(n_val),
        'val_nats_1024_excluded': int(nats_excluded_from_val),
        'device': device.type,
        'amp_dtype': 'bfloat16' if use_amp_bf16 else 'float32',
        'best_epoch': stopper.best_index,
        'best_metric': cfg.best_metric,
        'best_metric_value': best_metric_val,
        'best_val_loss': _best_val_loss_from_stopper(stopper, cfg),
        'stopped_epoch': int(stopped_epoch),
        'stop_reason': stop_reason,
        'minutes': round(float(minutes), 3),
        'wandb': tracker.metadata() if tracker is not None else None,
        'vram_autotune': vram_autotune,
        'config': asdict(cfg),
        'train_name_lengths': train_name_lengths,
        'curves': curves,
    }


def _slice_dataset(data: dict[str, Any], cfg: TrainConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x, train_w = data['train_x'], data['train_w']
    val_x, val_w = data['val_x'], data['val_w']
    if cfg.max_train_rows is not None:
        train_x, train_w = train_x[:cfg.max_train_rows], train_w[:cfg.max_train_rows]
    if cfg.max_val_rows is not None:
        val_x, val_w = val_x[:cfg.max_val_rows], val_w[:cfg.max_val_rows]
    return train_x, train_w, val_x, val_w


def _save_epoch_checkpoints(
    ema_model: torch.nn.Module,
    cfg: TrainConfig,
    spec: edata.EttinScaleSpec,
    out_dir: Path,
    run_name: str,
    *,
    epoch: int,
    step: int,
    is_best: bool,
    best_val_loss: float,
    best_metric_value: float | None = None,
) -> None:
    if is_best:
        _atomic_save_torch(
            out_dir / f'{run_name}.pt',
            _ema_checkpoint_payload(
                ema_model, cfg, spec, epoch=epoch, step=step,
                best_val_loss=best_val_loss, best_metric_value=best_metric_value,
            ),
        )
    save_matched = epoch in cfg.matched_epochs or (
        cfg.lr_schedule == 'wsd_constant' and epoch > 80 and epoch % 10 == 0
    )
    if save_matched:
        ep_dir = out_dir / run_name
        _atomic_save_torch(
            ep_dir / f'{run_name}_ep{epoch:02d}.pt',
            _ema_checkpoint_payload(
                ema_model, cfg, spec, epoch=epoch, step=step,
                best_val_loss=best_val_loss, best_metric_value=best_metric_value,
            ),
        )


def _determine_resume_stop_reason(
    cfg: TrainConfig,
    stopper: EarlyStopper,
    control_guard: ControlCurveGuard,
    start_epoch: int,
    saved_term_reason: str | None,
) -> str | None:
    if start_epoch <= 0:
        return None
    if saved_term_reason in PERMANENT_STOP_REASONS:
        return saved_term_reason
    if stopper.should_stop(start_epoch):
        return 'early_stopping'
    if control_guard.should_stop():
        return 'worse_than_control'
    end_epoch = cfg.effective_end_epoch()
    if start_epoch >= end_epoch:
        return 'scheduled_stop' if end_epoch < cfg.epochs else 'epoch_cap'
    return None


def _final_ckpt_needs_update(final_ckpt_path: Path, expected_epoch: int) -> bool:
    if not final_ckpt_path.exists():
        return True
    try:
        ck = ckpt_io.load_checkpoint(final_ckpt_path, trusted_objects=True, map_location='cpu')
        return int(ck.get('epoch', -1)) < int(expected_epoch)
    except Exception:
        return True


def _apply_control_guard(entry: dict[str, Any], epoch: int, control_guard: ControlCurveGuard) -> bool:
    ctrl_val, worse_stop = control_guard.observe(epoch, entry['val_loss'])
    if ctrl_val is not None:
        entry['control_val_loss'] = float(ctrl_val)
        entry['val_loss_delta_vs_control'] = float(entry['val_loss']) - float(ctrl_val)
        entry['worse_than_control_streak'] = int(control_guard.consecutive_worse)
    return worse_stop


def _print_epoch_line(display_name: str, epoch: int, end_epoch: int, step: int, entry: dict[str, Any]) -> None:
    ctrl_note = ''
    if 'control_val_loss' in entry:
        ctrl_note = f' (ctrl {entry["control_val_loss"]:.4f}, streak {entry["worse_than_control_streak"]})'
    print(
        f'[{display_name}] ep {epoch:02d}/{end_epoch} | step {step} | '
        f'train {entry["train_loss"]:.4f} (value-token {entry["train_value_ce"]:.3f}, pad-token {entry["train_pad_ce"]:.3f}) | '
        f'validation {entry["val_loss"]:.4f}{ctrl_note} '
        f'(value-token {entry["val_value_ce"]:.3f}, pad-token {entry["val_pad_ce"]:.3f}) | '
        f'illegal {entry["illegal_share"]:.1%} | {entry["epoch_seconds"]:.1f}s',
        flush=True,
    )


def _finalize_already_stopped(
    cfg: TrainConfig,
    spec: edata.EttinScaleSpec,
    *,
    out_dir: Path,
    results_path: Path,
    run_name: str,
    ema_net: torch.nn.Module,
    table_sha256: str,
    n_train: int,
    n_val: int,
    device: torch.device,
    use_amp_bf16: bool,
    stopper: EarlyStopper,
    start_epoch: int,
    step: int,
    curves: list[dict[str, Any]],
    train_name_lengths: dict[str, dict[str, float]] | None,
    tracker: wandb_track.WandbTracker | None,
    stop_reason: str,
    nats_excluded_from_val: int = 0,
) -> dict[str, Any]:
    """Repair missing final weights or stale run JSON when resuming after a terminal epoch."""
    best_vl = _best_val_loss_from_stopper(stopper, cfg)
    best_vl_num = float(stopper.best) if best_vl is None else best_vl
    final_ckpt_path = out_dir / f'{run_name}_final.pt'
    if _final_ckpt_needs_update(final_ckpt_path, start_epoch):
        _atomic_save_torch(
            final_ckpt_path,
            _ema_checkpoint_payload(
                ema_net, cfg, spec, epoch=start_epoch, step=step,
                best_val_loss=best_vl_num, best_metric_value=stopper.best,
            ),
        )
    existing = json.loads(results_path.read_text()) if results_path.exists() else None
    stale_json = (
        existing is None
        or existing.get('stop_reason') == 'running'
        or int(existing.get('stopped_epoch', -1)) < start_epoch
        or len(existing.get('curves') or ()) < len(curves)
    )
    if not stale_json:
        return existing
    vram_autotune = (existing or {}).get('vram_autotune') or _load_vram_receipt(cfg.vram_receipt_path, strict=False)
    final_record = _build_run_record(
        cfg, spec, table_sha256=table_sha256, n_train=n_train, n_val=n_val,
        device=device, use_amp_bf16=use_amp_bf16, stopper=stopper, stopped_epoch=start_epoch,
        stop_reason=stop_reason, minutes=float((existing or {}).get('minutes', 0.0)),
        curves=curves, train_name_lengths=train_name_lengths, tracker=tracker,
        nats_excluded_from_val=nats_excluded_from_val, vram_autotune=vram_autotune,
    )
    _atomic_write_json(results_path, final_record)
    if tracker is not None:
        tracker.log_summary(final_record, stop_reason=stop_reason, checkpoint_name=f'{run_name}.pt')
    return final_record


def _verify_init_checkpoint_attention(
    net: torch.nn.Module,
    ck: dict[str, Any],
    *,
    requested_attn_n: int | None,
) -> None:
    ck_attn = ck.get('global_attn_every_n_layers')
    model_cfg = getattr(net, 'config', None)
    model_attn = getattr(model_cfg, 'global_attn_every_n_layers', None)
    if requested_attn_n is not None and ck_attn is not None and int(ck_attn) != int(requested_attn_n):
        raise ValueError(
            f'init_from_checkpoint global_attn_every_n_layers mismatch: {ck_attn!r} != {requested_attn_n!r}'
        )
    if ck_attn is not None and model_attn is not None and int(ck_attn) != int(model_attn):
        raise ValueError(
            f'init_from_checkpoint global_attn_every_n_layers mismatch against built model: '
            f'checkpoint={ck_attn!r} vs model={model_attn!r}'
        )
    ck_lt = ck.get('layer_types')
    model_lt = list(getattr(model_cfg, 'layer_types', ()) or ())
    if ck_lt and model_lt and list(ck_lt) != model_lt:
        raise ValueError(
            f'init_from_checkpoint layer_types mismatch against built model: '
            f'checkpoint={list(ck_lt)!r} vs model={model_lt!r}'
        )


def _build_or_load_model(cfg: TrainConfig, model: torch.nn.Module | None) -> tuple[torch.nn.Module, TrainConfig]:
    ck = (
        ckpt_io.load_checkpoint(Path(cfg.init_from_checkpoint), trusted_objects=True, map_location='cpu')
        if cfg.init_from_checkpoint
        else None
    )
    effective_cfg = cfg
    if ck is not None:
        if str(ck.get('scale', cfg.scale)) != cfg.scale:
            raise ValueError(f'init_from_checkpoint scale mismatch: {ck.get("scale")!r} != {cfg.scale!r}')
        ck_attn = ck.get('global_attn_every_n_layers')
        if cfg.global_attn_every_n_layers is None and ck_attn is not None and model is None:
            effective_cfg = replace(cfg, global_attn_every_n_layers=int(ck_attn))
    net = (
        build_ettin_model(
            effective_cfg.scale,
            init_mode=effective_cfg.init_mode,
            seed=effective_cfg.seed,
            grad_checkpointing=effective_cfg.grad_checkpointing,
            global_attn_every_n_layers=effective_cfg.global_attn_every_n_layers,
        )
        if model is None
        else model
    )
    if ck is not None:
        _verify_init_checkpoint_attention(net, ck, requested_attn_n=effective_cfg.global_attn_every_n_layers)
        net.load_state_dict(ck['model_state_dict'], strict=True)
    clear_embedding_padding_idx(net)
    if not verify_tied_embeddings(net):
        net.tie_weights()
    return net, effective_cfg


def _format_div_novelty_bits(stats: dict[str, Any]) -> str:
    bits: list[str] = []
    if stats.get('distinct_lineups') is not None:
        bits.append(f'lu={int(stats["distinct_lineups"])}/{int(stats.get("legality_teams", 0))}')
    if stats.get('effective_species') is not None:
        bits.append(f'eff_sp={float(stats["effective_species"]):.1f}')
    if stats.get('distinct_novel_lineups_legal') is not None:
        bits.append(f'novel_lu={int(stats["distinct_novel_lineups_legal"])}')
    elif stats.get('distinct_novel_lineups') is not None:
        bits.append(f'novel_lu={int(stats["distinct_novel_lineups"])}')
    return ' '.join(bits)


def _format_epoch_log_line(display_name: str, epoch: int, end_epoch: int, step: int, entry: dict[str, Any]) -> str:
    ctrl_note = ''
    if 'control_val_loss' in entry:
        ctrl_note = f' (ctrl {entry["control_val_loss"]:.4f}, streak {entry["worse_than_control_streak"]})'
    div_bits = _format_div_novelty_bits(entry)
    div_str = f' ({div_bits})' if div_bits else ''
    unguided_str = ''
    ung = entry.get('unguided_legality')
    if isinstance(ung, dict) and ung.get('illegal_share') is not None:
        ung_div = _format_div_novelty_bits(ung)
        unguided_str = f' | unguided illegal {ung["illegal_share"]:.1%}' + (f' ({ung_div})' if ung_div else '')
    probe_bits: list[str] = []
    if entry.get('high_t_item_value_ce') is not None:
        probe_bits.append(f'hiT_item={entry["high_t_item_value_ce"]:.3f}')
    if entry.get('high_t_statPoints_value_ce') is not None:
        probe_bits.append(f'hiT_sp={entry["high_t_statPoints_value_ce"]:.3f}')
    if entry.get('probe_stat_points_legal_mass') is not None:
        probe_bits.append(f'sp<=66={entry["probe_stat_points_legal_mass"]:.1%}')
    if entry.get('probe_dup_item_forbidden_valid_share') is not None:
        probe_bits.append(f'dupIt={entry["probe_dup_item_forbidden_valid_share"]:.1%}')
    probe_str = (' | ' + ' '.join(probe_bits)) if probe_bits else ''
    return (
        f'[{display_name}] ep {epoch:02d}/{end_epoch} | step {step} | '
        f'train {entry["train_loss"]:.4f} (value-token {entry["train_value_ce"]:.3f}, pad-token {entry["train_pad_ce"]:.3f}) | '
        f'validation {entry["val_loss"]:.4f}{ctrl_note} (unw {entry["val_unweighted_ce"]:.4f}, '
        f'value-token {entry["val_value_ce"]:.3f}, pad-token {entry["val_pad_ce"]:.3f}) | '
        f'illegal {entry["illegal_share"]:.1%}{div_str}{unguided_str}{probe_str} | {entry["epoch_seconds"]:.1f}s'
    )


@dataclass(frozen=True)
class _RunContext:
    cfg: TrainConfig
    spec: edata.EttinScaleSpec
    run_name: str
    display_name: str
    out_dir: Path
    results_path: Path
    resume_path: Path
    device: torch.device
    use_amp: bool
    batcher: edata.EttinFastBatcher
    data: dict[str, Any]
    train_x: np.ndarray
    train_w: np.ndarray
    val_x: np.ndarray
    val_w: np.ndarray
    known_train_keys: set[tuple[tuple[Any, ...], ...]]
    known_train_lineups: set[tuple[str, ...]]
    train_name_lengths: dict[str, dict[str, float]]
    net: torch.nn.Module
    ema_net: torch.nn.Module
    optimizer: torch.optim.Optimizer
    stopper: EarlyStopper
    control_guard: ControlCurveGuard
    lr_at: Callable[[int], float]
    provenance: dict[str, Any]
    nats_excluded: int
    tracker: wandb_track.WandbTracker | None
    wandb_run_id: str | None
    t_start: float
    vram_autotune: dict[str, Any] | None = None


def _run_epoch_zero(ctx: _RunContext, val_callable: Callable[[str], str | None], curves: list[dict[str, Any]]) -> None:
    t0 = time.perf_counter()
    if ctx.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(ctx.device)
    val_m, leg_m, probe_m = _run_eval_and_legality(
        ctx.ema_net, ctx.batcher, ctx.val_x, ctx.val_w, val_callable,
        cfg=ctx.cfg, device=ctx.device, use_amp_bf16=ctx.use_amp,
        known_train_keys=ctx.known_train_keys, known_train_lineups=ctx.known_train_lineups,
        train_name_lengths=ctx.train_name_lengths,
    )
    entry0 = _flatten_epoch_entry(
        0, val_m, legality=leg_m, probe=probe_m, epoch_seconds=time.perf_counter() - t0, step=0,
        cfg=ctx.cfg, vram_stats=_cuda_epoch_vram_stats(ctx.device),
    )
    ctx.stopper.observe(0, entry0[ctx.cfg.best_metric], meta={'step': 0, 'val_loss': entry0['val_loss']})
    curves.append(entry0)
    best_vl0 = _best_val_loss_from_stopper(ctx.stopper, ctx.cfg) or entry0['val_loss']
    _log_entry(ctx.tracker, entry0, lr=0.0, step=0, grad_norm=None, best_val_loss=best_vl0)
    _save_epoch_checkpoints(
        ctx.ema_net, ctx.cfg, ctx.spec, ctx.out_dir, ctx.run_name,
        epoch=0, step=0, is_best=True, best_val_loss=best_vl0, best_metric_value=ctx.stopper.best,
    )
    _atomic_write_json(
        ctx.results_path,
        _build_run_record(
            ctx.cfg, ctx.spec, table_sha256=ctx.data['sha256'], n_train=len(ctx.train_x), n_val=len(ctx.val_x),
            device=ctx.device, use_amp_bf16=ctx.use_amp, stopper=ctx.stopper, stopped_epoch=0,
            stop_reason='running', minutes=(time.perf_counter() - ctx.t_start) / 60.0,
            curves=curves, train_name_lengths=ctx.train_name_lengths,
            tracker=ctx.tracker, nats_excluded_from_val=ctx.nats_excluded,
            vram_autotune=ctx.vram_autotune,
        ),
    )


def _abort_non_finite_epoch(
    ctx: _RunContext,
    entry: dict[str, Any],
    *,
    epoch: int,
    end_epoch: int,
    step: int,
    last_lr: float,
    last_gn: float | None,
    curves: list[dict[str, Any]],
    log_to_wandb: bool,
) -> tuple[int, str]:
    entry['non_finite'] = True
    curves.append(entry)
    if log_to_wandb:
        _log_entry(ctx.tracker, entry, lr=last_lr, step=step, grad_norm=last_gn, best_val_loss=ctx.stopper.best)
    _save_resume_state(
        ctx.resume_path, ctx.net, ctx.ema_net, ctx.optimizer, ctx.stopper,
        epoch=epoch, step=step, curves=curves, provenance=ctx.provenance,
        wandb_run_id=ctx.wandb_run_id, control_guard=ctx.control_guard, terminal_stop_reason='non_finite_loss',
    )
    print(f'[{ctx.display_name}] ep {epoch:02d}/{end_epoch} | NON-FINITE LOSS — stopping cleanly.', flush=True)
    return step, 'non_finite_loss'


def _step_epoch(
    ctx: _RunContext,
    epoch: int,
    end_epoch: int,
    *,
    val_callable: Callable[[str], str | None],
    step: int,
    curves: list[dict[str, Any]],
) -> tuple[int, str | None]:
    t_ep = time.perf_counter()
    if ctx.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(ctx.device)
    ep_rng = np.random.default_rng(ctx.cfg.seed * 100_003 + epoch)
    mask_gen = torch.Generator(device=ctx.device).manual_seed(ctx.cfg.seed * 1_000_003 + epoch)
    train_m, step, last_lr, last_gn = _train_one_epoch(
        ctx.net, ctx.ema_net, ctx.optimizer, ctx.batcher, ctx.train_x, ctx.train_w,
        cfg=ctx.cfg, device=ctx.device, use_amp_bf16=ctx.use_amp, lr_at=ctx.lr_at,
        step=step, epoch_rng=ep_rng, mask_gen=mask_gen,
    )
    if train_m.get('non_finite') or not math.isfinite(float(train_m['loss'])):
        entry = {
            'epoch': int(epoch), 'step': int(step), 'train_loss': None, 'val_loss': None,
            'learning_rate': float(last_lr), 'epoch_seconds': round(time.perf_counter() - t_ep, 3),
        }
        return _abort_non_finite_epoch(
            ctx, entry, epoch=epoch, end_epoch=end_epoch, step=step,
            last_lr=last_lr, last_gn=None, curves=curves, log_to_wandb=False,
        )

    val_m, leg_m, probe_m = _run_eval_and_legality(
        ctx.ema_net, ctx.batcher, ctx.val_x, ctx.val_w, val_callable,
        cfg=ctx.cfg, device=ctx.device, use_amp_bf16=ctx.use_amp,
        known_train_keys=ctx.known_train_keys, known_train_lineups=ctx.known_train_lineups,
        train_name_lengths=ctx.train_name_lengths,
    )
    entry = _flatten_epoch_entry(
        epoch, val_m, train_metrics=train_m, legality=leg_m, probe=probe_m,
        epoch_seconds=time.perf_counter() - t_ep, lr=last_lr, step=step, grad_norm=last_gn,
        cfg=ctx.cfg, vram_stats=_cuda_epoch_vram_stats(ctx.device),
    )
    if not math.isfinite(entry['val_loss']) or not math.isfinite(entry[ctx.cfg.best_metric]):
        return _abort_non_finite_epoch(
            ctx, entry, epoch=epoch, end_epoch=end_epoch, step=step,
            last_lr=last_lr, last_gn=last_gn, curves=curves, log_to_wandb=True,
        )

    is_best, plateau_stop = ctx.stopper.observe(
        epoch, entry[ctx.cfg.best_metric], meta={'step': step, 'val_loss': entry['val_loss']}
    )
    worse_stop = _apply_control_guard(entry, epoch, ctx.control_guard)
    early_reason = 'early_stopping' if plateau_stop else ('worse_than_control' if worse_stop else None)
    curves.append(entry)
    best_vl = _best_val_loss_from_stopper(ctx.stopper, ctx.cfg) or entry['val_loss']
    _log_entry(ctx.tracker, entry, lr=last_lr, step=step, grad_norm=last_gn, best_val_loss=best_vl)
    _save_epoch_checkpoints(
        ctx.ema_net, ctx.cfg, ctx.spec, ctx.out_dir, ctx.run_name,
        epoch=epoch, step=step, is_best=is_best, best_val_loss=best_vl, best_metric_value=ctx.stopper.best,
    )
    _save_resume_state(
        ctx.resume_path, ctx.net, ctx.ema_net, ctx.optimizer, ctx.stopper,
        epoch=epoch, step=step, curves=curves, provenance=ctx.provenance,
        wandb_run_id=ctx.wandb_run_id, control_guard=ctx.control_guard, terminal_stop_reason=early_reason,
    )
    record = _build_run_record(
        ctx.cfg, ctx.spec, table_sha256=ctx.provenance['table_sha256'], n_train=len(ctx.train_x), n_val=len(ctx.val_x),
        device=ctx.device, use_amp_bf16=ctx.use_amp, stopper=ctx.stopper, stopped_epoch=epoch,
        stop_reason=early_reason or 'running', minutes=(time.perf_counter() - ctx.t_start) / 60.0,
        curves=curves, train_name_lengths=ctx.train_name_lengths, tracker=ctx.tracker,
        nats_excluded_from_val=ctx.nats_excluded, vram_autotune=ctx.vram_autotune,
    )
    _atomic_write_json(ctx.results_path, record)
    print(_format_epoch_log_line(ctx.display_name, epoch, end_epoch, step, entry), flush=True)
    return step, early_reason


def _build_run_context(
    cfg: TrainConfig,
    *,
    model: torch.nn.Module | None,
    tokenizer: Any,
    dataset: dict[str, Any] | None,
    tracker: wandb_track.WandbTracker | None,
    t_start: float,
) -> _RunContext:
    spec = edata.ETTIN_SCALES[cfg.scale]
    run_name = cfg.run_name or spec.arm_code(cfg.init_mode)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    use_amp = resolve_amp_bf16(cfg.amp_bf16, device)
    tok = load_ettin_tokenizer(cfg.scale) if tokenizer is None else tokenizer
    batcher = edata.EttinFastBatcher(tok)
    data = edata.load_214k_npz(Path(cfg.table_path)) if dataset is None else dataset
    train_x, train_w, val_x, val_w = _slice_dataset(data, cfg)
    net, cfg = _build_or_load_model(cfg, model)
    net = net.to(device)
    ema_net = copy.deepcopy(net).eval()
    optimizer = build_optimizer(net, lr=cfg.peak_lr, weight_decay=cfg.weight_decay, beta2=cfg.adam_beta2)
    stopper = EarlyStopper(patience=cfg.patience or None, threshold=cfg.early_stopping_threshold)
    expected_val_ordering = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    ctrl_losses = (
        load_control_val_losses(cfg.control_curve_path, expected_val_ordering=expected_val_ordering)
        if cfg.control_curve_path
        else None
    )
    control_guard = ControlCurveGuard(
        ctrl_losses,
        after_epoch=cfg.worse_than_control_after_epoch,
        patience=cfg.worse_than_control_patience,
    )
    steps_per_epoch = max(1, math.ceil(len(train_x) / cfg.global_batch))
    lr_at = lr_sched.make_lr_at(
        cfg.lr_schedule,
        peak_lr=cfg.peak_lr,
        total_steps=max(1, steps_per_epoch * cfg.epochs),
        warmup_steps=cfg.warmup_steps,
        min_lr=cfg.min_lr,
    )
    return _RunContext(
        cfg=cfg,
        spec=spec,
        run_name=run_name,
        display_name=reader_run_name(cfg.scale, cfg.init_mode, run_name, cfg.reader_name),
        out_dir=out_dir,
        results_path=out_dir / f'{run_name}.json',
        resume_path=out_dir / f'{run_name}_resume.pt',
        device=device,
        use_amp=use_amp,
        batcher=batcher,
        data=data,
        train_x=train_x,
        train_w=train_w,
        val_x=val_x,
        val_w=val_w,
        known_train_keys=edata.canonical_team_keys_from_npz(train_x, batcher.vocab),
        known_train_lineups=edata.canonical_lineups_from_npz(train_x, batcher.vocab),
        train_name_lengths=edata.training_name_length_reference(batcher, train_x),
        net=net,
        ema_net=ema_net,
        optimizer=optimizer,
        stopper=stopper,
        control_guard=control_guard,
        lr_at=lr_at,
        provenance=_resume_provenance(cfg, spec, data['sha256']),
        nats_excluded=int(data.get('n_val_nats_excluded', 0)),
        tracker=tracker,
        wandb_run_id=getattr(getattr(tracker, 'run', None), 'id', None) if tracker is not None else None,
        t_start=t_start,
    )


def _finalize_run(ctx: _RunContext, *, stopped_epoch: int, step: int, stop_reason: str, curves: list[dict[str, Any]]) -> dict[str, Any]:
    best_vl_final = _best_val_loss_from_stopper(ctx.stopper, ctx.cfg) or float(ctx.stopper.best)
    _atomic_save_torch(
        ctx.out_dir / f'{ctx.run_name}_final.pt',
        _ema_checkpoint_payload(
            ctx.ema_net, ctx.cfg, ctx.spec, epoch=stopped_epoch, step=step,
            best_val_loss=best_vl_final, best_metric_value=ctx.stopper.best,
        ),
    )
    final_record = _build_run_record(
        ctx.cfg, ctx.spec, table_sha256=ctx.data['sha256'], n_train=len(ctx.train_x), n_val=len(ctx.val_x),
        device=ctx.device, use_amp_bf16=ctx.use_amp, stopper=ctx.stopper, stopped_epoch=stopped_epoch,
        stop_reason=stop_reason, minutes=(time.perf_counter() - ctx.t_start) / 60.0, curves=curves,
        train_name_lengths=ctx.train_name_lengths, tracker=ctx.tracker, nats_excluded_from_val=ctx.nats_excluded,
        vram_autotune=ctx.vram_autotune,
    )
    _atomic_write_json(ctx.results_path, final_record)
    if ctx.tracker is not None:
        ctx.tracker.log_summary(final_record, stop_reason=stop_reason, checkpoint_name=f'{ctx.run_name}.pt')
    return final_record


def _load_vram_receipt(
    receipt_path: str | None,
    *,
    cfg: TrainConfig | None = None,
    strict: bool = True,
) -> dict[str, Any] | None:
    if not receipt_path:
        return None
    path = Path(receipt_path)
    if not path.exists():
        if strict:
            raise FileNotFoundError(f'VRAM receipt not found: {path}')
        return None
    raw = json.loads(path.read_text())
    rec = raw.get('recommended_batches') if isinstance(raw, dict) else None
    if not isinstance(rec, dict):
        rec = raw if (isinstance(raw, dict) and 'micro_batch' in raw) else None
    if rec is None:
        if strict:
            raise ValueError(f'VRAM receipt {path} is missing recommended_batches')
        return None
    if strict and cfg is not None:
        mismatches = [
            f'{k}: receipt={rec.get(k)!r} vs active={getattr(cfg, k)!r}'
            for k in ('micro_batch', 'val_batch', 'legality_batch')
            if k in rec and int(rec[k]) != int(getattr(cfg, k))
        ]
        if mismatches:
            raise ValueError(f'VRAM receipt {path} does not match active batch sizes: ' + '; '.join(mismatches))
    return {**rec, 'source': 'preflight_receipt', 'receipt_path': path.name}


def _sync_autotune_wandb_config(
    tracker: wandb_track.WandbTracker | None,
    cfg: TrainConfig,
    tuned: dict[str, Any] | None,
) -> None:
    if tracker is None or tuned is None:
        return
    tracker.start(
        config={
            'micro_batch': cfg.micro_batch,
            'val_batch': cfg.val_batch,
            'legality_batch': cfg.legality_batch,
            'vram_autotune_peak_pct': tuned.get('peak_vram_pct'),
            'vram_autotune_source': tuned.get('source', 'live_autotune'),
        }
    )


def _maybe_autotune_cuda_batches(
    cfg: TrainConfig,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batcher: edata.EttinFastBatcher,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    device: torch.device,
    use_amp_bf16: bool,
    display_name: str,
    tracker: wandb_track.WandbTracker | None,
) -> tuple[TrainConfig, dict[str, Any] | None]:
    if not (cfg.auto_batch and device.type == 'cuda' and cfg.auto_batch_fields):
        receipt = _load_vram_receipt(cfg.vram_receipt_path, cfg=cfg, strict=True)
        _sync_autotune_wandb_config(tracker, cfg, receipt)
        return cfg, receipt
    tuned = autotune_cuda_batch_sizes(
        model,
        batcher,
        train_x,
        train_w,
        val_x,
        val_w,
        device=device,
        global_batch=cfg.global_batch,
        base_micro_batch=cfg.micro_batch,
        base_val_batch=cfg.val_batch,
        base_legality_batch=cfg.legality_batch,
        legality_teams=cfg.legality_teams,
        val_strata_t=cfg.val_strata_t,
        legality_ask=cfg.legality_ask,
        legality_guidance=cfg.legality_guidance,
        use_amp_bf16=use_amp_bf16,
        target_vram_frac=cfg.target_vram_frac,
        tune_fields=cfg.auto_batch_fields,
        optimizer=optimizer,
        include_ema_overhead=False,
        include_optim_overhead=True,
    )
    tuned['source'] = 'live_autotune'
    updated = replace(
        cfg,
        micro_batch=int(tuned['micro_batch']),
        val_batch=int(tuned['val_batch']),
        legality_batch=int(tuned['legality_batch']),
    )
    print(
        f'[{display_name}] CUDA VRAM autotune ({tuned["gpu_name"]}, '
        f'{tuned["total_mem_mib"]:.0f} MiB, target {cfg.target_vram_frac:.0%}): '
        f'micro_batch={updated.micro_batch} (alloc {tuned["micro_batch_peak_alloc_mib"]:.0f} / res {tuned["micro_batch_peak_reserved_mib"]:.0f} MiB, {tuned["micro_batch_vram_pct"]:.1f}%), '
        f'val_batch={updated.val_batch} ({tuned["val_batch_vram_pct"]:.1f}%), '
        f'legality_batch={updated.legality_batch} ({tuned["legality_batch_vram_pct"]:.1f}%)',
        flush=True,
    )
    if not tuned.get('passed', True):
        print(
            f'[{display_name}] WARNING: smallest candidate batch exceeded target VRAM ceiling '
            f'({cfg.target_vram_frac:.0%}); peak={tuned["peak_vram_pct"]:.1f}% '
            f'(fits: micro={tuned["micro_batch_fits_target"]}, val={tuned["val_batch_fits_target"]}, '
            f'legality={tuned["legality_batch_fits_target"]})',
            file=sys.stderr,
            flush=True,
        )
    _sync_autotune_wandb_config(tracker, updated, tuned)
    return updated, tuned


def _assert_runtime_ordering_contract(ctx: _RunContext, *, min_rows: int = 256, sample_rows: int = 4096) -> None:
    """Verify assembled training and deterministic validation rows have no alphabetical bias when shuffling is on."""
    cfg = ctx.cfg
    val_slots, val_moves = edata.resolve_val_shuffle_flags(cfg.val_shuffle_slots, cfg.shuffle_moves)
    if not (cfg.shuffle_slots and cfg.shuffle_moves and val_slots and val_moves):
        print(
            f'[{ctx.display_name}] ordering notice: shuffle_slots={cfg.shuffle_slots}, '
            f'shuffle_moves={cfg.shuffle_moves}, val_shuffle_slots={val_slots}, val_shuffle_moves={val_moves}',
            flush=True,
        )
    if cfg.shuffle_slots and cfg.shuffle_moves and len(ctx.train_x) >= min_rows:
        n_tr = min(int(sample_rows), len(ctx.train_x))
        guard_rng = np.random.default_rng(cfg.seed * 7919 + 17)
        idx = guard_rng.choice(len(ctx.train_x), size=n_tr, replace=False)
        _, shuf_tr, _ = ctx.batcher.assemble(
            ctx.train_x[idx], ctx.train_w[idx],
            shuffle_slots=cfg.shuffle_slots, shuffle_moves=cfg.shuffle_moves, rng=guard_rng,
        )
        edata.assert_no_ordering_bias(shuf_tr, ctx.batcher.vocab)
    if val_slots and val_moves and len(ctx.val_x) >= min_rows:
        n_val = min(int(sample_rows), len(ctx.val_x))
        shuf_val = edata.deterministic_shuffle_rows_84(
            ctx.val_x[:n_val], empty_move_id=ctx.batcher.empty_move_id,
            shuffle_slots=val_slots, shuffle_moves=val_moves,
        )
        edata.assert_no_ordering_bias(shuf_val, ctx.batcher.vocab)


def train_ettin_mdlm(
    cfg: TrainConfig,
    *,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    dataset: dict[str, Any] | None = None,
    validate_fn: Callable[[str], str | None] | None = None,
    tracker: wandb_track.WandbTracker | None = None,
) -> dict[str, Any]:
    """Train one Ettin MDLM arm (`pretrained` or `random`) with deterministic validation & `rule_shares`."""
    ctx = _build_run_context(
        cfg, model=model, tokenizer=tokenizer, dataset=dataset, tracker=tracker, t_start=time.perf_counter(),
    )
    cfg = ctx.cfg
    _assert_runtime_ordering_contract(ctx)
    start_epoch, step, curves, saved_term_reason = (
        _maybe_resume_state(
            ctx.resume_path, ctx.net, ctx.ema_net, ctx.optimizer, ctx.stopper,
            device=ctx.device, expected_provenance=ctx.provenance, control_guard=ctx.control_guard,
        )
        if cfg.resume
        else (0, 0, [], None)
    )
    resume_stop = _determine_resume_stop_reason(cfg, ctx.stopper, ctx.control_guard, start_epoch, saved_term_reason)
    if resume_stop is not None:
        return _finalize_already_stopped(
            cfg, ctx.spec, out_dir=ctx.out_dir, results_path=ctx.results_path, run_name=ctx.run_name,
            ema_net=ctx.ema_net, table_sha256=ctx.data['sha256'], n_train=len(ctx.train_x), n_val=len(ctx.val_x),
            device=ctx.device, use_amp_bf16=ctx.use_amp, stopper=ctx.stopper, start_epoch=start_epoch,
            step=step, curves=curves, train_name_lengths=ctx.train_name_lengths, tracker=tracker,
            stop_reason=resume_stop, nats_excluded_from_val=ctx.nats_excluded,
        )

    cfg, vram_autotune = _maybe_autotune_cuda_batches(
        ctx.cfg, ctx.net, ctx.optimizer, ctx.batcher, ctx.train_x, ctx.train_w, ctx.val_x, ctx.val_w,
        device=ctx.device, use_amp_bf16=ctx.use_amp, display_name=ctx.display_name, tracker=ctx.tracker,
    )
    ctx = replace(ctx, cfg=cfg, vram_autotune=vram_autotune)
    end_epoch = cfg.effective_end_epoch()
    val_callable, owned_validator = _open_validator(cfg, validate_fn)
    stop_reason = 'scheduled_stop' if end_epoch < cfg.epochs else 'epoch_cap'
    stopped_epoch = start_epoch

    try:
        if start_epoch == 0 and not curves:
            _run_epoch_zero(ctx, val_callable, curves)

        for epoch in range(start_epoch + 1, end_epoch + 1):
            step, early_reason = _step_epoch(
                ctx, epoch, end_epoch, val_callable=val_callable, step=step, curves=curves,
            )
            stopped_epoch = epoch
            if early_reason is not None:
                stop_reason = early_reason
                break
            if ctx.device.type == 'mps':
                torch.mps.empty_cache()

        return _finalize_run(ctx, stopped_epoch=stopped_epoch, step=step, stop_reason=stop_reason, curves=curves)
    finally:
        if owned_validator is not None:
            owned_validator.close()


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


def _parse_mask_mix(value: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in value.split(',') if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f'--mask-mix expects 3 comma-separated floats (field,mon,token), got {value!r}')
    mix = (float(parts[0]), float(parts[1]), float(parts[2]))
    try:
        _validate_mask_mix(mix)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return mix


def _parse_matched_epochs(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    return tuple(sorted({int(p.strip()) for p in value.split(',') if p.strip()}))


def _resolve_min_lr(args: argparse.Namespace, peak_lr: float) -> float:
    if args.min_lr is not None:
        return float(args.min_lr)
    if args.lr_schedule in ('wsd_sqrt', 'cosine'):
        return 0.0
    if args.lr_schedule == 'wsd_constant':
        return peak_lr
    return peak_lr * 0.1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train Ettin ModernBERT MDLM (pretrained or random-init).')
    p.add_argument('--scale', choices=tuple(edata.ETTIN_SCALES), default='17m')
    p.add_argument('--init-mode', choices=('pretrained', 'random'), default='pretrained')
    p.add_argument('--table', required=True, help='Path to lossdata84_foul_play_ridge_214k.npz')
    p.add_argument('--out-dir', required=True, help='Directory for checkpoints and authoritative run JSON')
    p.add_argument('--run-name', default='', help='Override run name (default: enc_mdlm_full_<scale> / enc_mdlm_rand_<scale>)')
    p.add_argument('--reader-name', default='', help='Descriptive reader-facing name for JSON and W&B')
    p.add_argument('--epochs', type=_positive_int, default=DEFAULT_EPOCHS, help='Schedule horizon in epochs (>= 1)')
    p.add_argument(
        '--stop-after-epoch',
        type=_positive_int,
        default=None,
        help='Stop cleanly after this epoch while keeping the --epochs schedule horizon',
    )
    p.add_argument('--global-batch', type=int, default=128)
    p.add_argument('--micro-batch', type=int, default=0, help='0 uses scale default (32/16/8) or CUDA --auto-batch')
    p.add_argument('--val-batch', type=int, default=0, help=f'0 uses default ({DEFAULT_VAL_BATCH}) or CUDA --auto-batch')
    p.add_argument(
        '--auto-batch',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Auto-tune unspecified batch sizes on CUDA to target --target-vram-frac '
             '(defaults to True on CUDA for omitted batch flags when not --smoke)',
    )
    p.add_argument(
        '--target-vram-frac',
        type=float,
        default=DEFAULT_TARGET_VRAM_FRAC,
        help=f'Target CUDA VRAM ceiling fraction for --auto-batch (default: {DEFAULT_TARGET_VRAM_FRAC})',
    )
    p.add_argument(
        '--vram-receipt',
        default=None,
        help='Optional cuda_preflight_<scale>.json receipt to record in run JSON vram_autotune when reusing tuned batches',
    )
    p.add_argument('--peak-lr', type=float, default=0.0, help='0 uses scale default (3e-4/2e-4/1e-4)')
    p.add_argument('--min-lr', type=float, default=None, help='None defaults to 10%% of peak for gidd_cosine, 0.0 for wsd_sqrt/cosine')
    p.add_argument('--lr-schedule', choices=lr_sched.SCHEDULES, default='gidd_cosine')
    p.add_argument('--warmup-steps', type=_nonneg_int, default=1000)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--adam-beta2', type=float, default=0.98)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--patience', type=_nonneg_int, default=3, help='Early stopping patience (0 disables)')
    p.add_argument('--best-metric', choices=BEST_METRICS, default='val_loss')
    p.add_argument('--global-attn-every-n-layers', type=_positive_int, default=None)
    p.add_argument('--mask-mix', type=_parse_mask_mix, default=DEFAULT_MASK_MIX, help='field,mon,token probabilities summing to 1')
    p.add_argument('--loss-weighting', choices=LOSS_WEIGHTINGS, default='inv_t')
    p.add_argument('--init-from-checkpoint', default=None, help='Initialize weights from an EMA checkpoint (for WSD cooldown)')
    p.add_argument('--constraint-probe-teams', type=_nonneg_int, default=64)
    p.add_argument('--matched-epochs', type=_parse_matched_epochs, default=edata.MATCHED_EPOCHS)
    p.add_argument('--control-curve-json', default=None, help='Control run JSON for worse-than-control early stop')
    p.add_argument('--worse-than-control-after-epoch', type=int, default=5)
    p.add_argument('--worse-than-control-patience', type=int, default=3)
    p.add_argument(
        '--shuffle-moves',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Uniformly permute non-empty moves per Pokémon during training while keeping empty move slots at the tail',
    )
    p.add_argument(
        '--val-shuffle-slots',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Apply a fixed per-row deterministic permutation to validation Pokémon slots (and moves when enabled)',
    )
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-bf16', action='store_true', help='Enable CUDA amp_bf16 (forbidden on MPS)')
    p.add_argument('--grad-checkpointing', action='store_true')
    p.add_argument(
        '--legality-teams',
        type=_positive_int,
        default=esample.DEFAULT_LEGALITY_TEAMS,
        help='Fixed-seed teams sampled per epoch for rule-breaking, diversity, and novel line-up log (must be >= 1)',
    )
    p.add_argument('--legality-steps', type=int, default=esample.DEFAULT_STEPS)
    p.add_argument(
        '--legality-batch',
        type=int,
        default=0,
        help=f'0 uses default ({DEFAULT_LEGALITY_BATCH}) or CUDA --auto-batch',
    )
    p.add_argument('--legality-ask', type=float, default=esample.DEFAULT_LEGALITY_ASK)
    p.add_argument('--legality-guidance', type=float, default=esample.DEFAULT_GUIDANCE)
    p.add_argument(
        '--unguided-legality-teams',
        type=_nonneg_int,
        default=0,
        help='Optional unguided (ask=n/a, g=1.0) paired-seed teams sampled per epoch alongside guided legality to monitor CFG mode collapse (0 disables)',
    )
    p.add_argument('--max-train-rows', type=int, default=None)
    p.add_argument('--max-val-rows', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--showdown-dir', default=None)
    wandb_track.add_cli_args(p)
    return p


def _resolve_auto_batch_plan(args: argparse.Namespace) -> tuple[bool, tuple[str, ...]]:
    omitted = tuple(
        name
        for name, raw in (
            ('micro_batch', int(args.micro_batch)),
            ('val_batch', int(args.val_batch)),
            ('legality_batch', int(args.legality_batch)),
        )
        if raw == 0
    )
    if args.auto_batch is False:
        return False, ()
    if args.auto_batch is True:
        return True, (omitted if omitted else _ALL_AUTOBATCH_FIELDS)
    resolved_dev = resolve_device(str(args.device))
    if resolved_dev.type == 'cuda' and not args.smoke and omitted:
        return True, omitted
    return False, ()


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    spec = edata.ETTIN_SCALES[args.scale]
    peak_lr = float(args.peak_lr) if args.peak_lr > 0 else spec.peak_lr
    min_lr = _resolve_min_lr(args, peak_lr)
    micro_batch = int(args.micro_batch) if args.micro_batch > 0 else spec.default_micro_batch
    val_batch = int(args.val_batch) if args.val_batch > 0 else DEFAULT_VAL_BATCH
    legality_batch = int(args.legality_batch) if args.legality_batch > 0 else DEFAULT_LEGALITY_BATCH
    run_name = args.run_name or spec.arm_code(args.init_mode)
    auto_batch, auto_batch_fields = _resolve_auto_batch_plan(args)
    return TrainConfig(
        scale=args.scale,
        init_mode=args.init_mode,
        table_path=str(args.table),
        out_dir=str(args.out_dir),
        run_name=run_name,
        reader_name=str(args.reader_name),
        epochs=int(args.epochs),
        stop_after_epoch=args.stop_after_epoch,
        global_batch=int(args.global_batch),
        micro_batch=micro_batch,
        val_batch=val_batch,
        peak_lr=peak_lr,
        min_lr=min_lr,
        lr_schedule=str(args.lr_schedule),
        warmup_steps=int(args.warmup_steps),
        weight_decay=float(args.weight_decay),
        adam_beta2=float(args.adam_beta2),
        grad_clip=float(args.grad_clip),
        ema_decay=float(args.ema_decay),
        patience=int(args.patience),
        best_metric=str(args.best_metric),
        global_attn_every_n_layers=args.global_attn_every_n_layers,
        mask_mix=tuple(args.mask_mix),
        loss_weighting=str(args.loss_weighting),
        init_from_checkpoint=args.init_from_checkpoint,
        constraint_probe_teams=int(args.constraint_probe_teams),
        matched_epochs=tuple(args.matched_epochs),
        control_curve_path=args.control_curve_json,
        worse_than_control_after_epoch=int(args.worse_than_control_after_epoch),
        worse_than_control_patience=int(args.worse_than_control_patience),
        shuffle_moves=bool(args.shuffle_moves),
        val_shuffle_slots=bool(args.val_shuffle_slots),
        seed=int(args.seed),
        device=str(args.device),
        amp_bf16=bool(args.amp_bf16),
        grad_checkpointing=bool(args.grad_checkpointing),
        legality_teams=int(args.legality_teams),
        legality_steps=int(args.legality_steps),
        legality_batch=legality_batch,
        legality_ask=float(args.legality_ask),
        legality_guidance=float(args.legality_guidance),
        unguided_legality_teams=int(args.unguided_legality_teams),
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        resume=bool(args.resume),
        smoke=bool(args.smoke),
        showdown_dir=args.showdown_dir,
        auto_batch=auto_batch,
        auto_batch_fields=auto_batch_fields,
        target_vram_frac=float(args.target_vram_frac),
        vram_receipt_path=args.vram_receipt,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = config_from_args(args)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wandb_id_file = out_dir / f'{cfg.run_name}_wandb_id.txt'
    saved_run_id = wandb_id_file.read_text().strip() if (cfg.resume and wandb_id_file.exists()) else None
    wandb_dir = os.environ.get('WANDB_DIR') or str(out_dir / 'wandb')
    display_name = reader_run_name(cfg.scale, cfg.init_mode, cfg.run_name, cfg.reader_name)
    with wandb_track.from_cli_args(
        args,
        name=display_name,
        job_type='train',
        tags=['ettin', f'ettin-{cfg.scale}', cfg.init_mode, 'mdlm'],
        config=asdict(cfg),
        smoke=cfg.smoke,
        run_id=saved_run_id or None,
        resume='allow' if saved_run_id else None,
        dir=wandb_dir,
    ) as tracker:
        if tracker.run is not None and getattr(tracker.run, 'id', None):
            wandb_id_file.write_text(str(tracker.run.id) + '\n')
        train_ettin_mdlm(cfg, tracker=tracker)


if __name__ == '__main__':
    main()
