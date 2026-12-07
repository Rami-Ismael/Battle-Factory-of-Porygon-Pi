"""Unified trainer, CUDA VRAM auto-tuner, deterministic 8-stratum validator, 1-token/pass
guided + unguided legality evaluator, and preflight/smoke-decode runner for issue #566:

  "Test BPE 50,280-token language vocabulary on the Net84 backbone:
   does atomic tokenization cause the epoch-33 phase change?"

Arms:
  - Stage 1 (control):   `net84_atomic_shuffled_moves`
  - Stage 2 (primary):   `net84_bpe50k_endpad_shuffled`
  - Stage 3 (optional):  `net84_atomic_onehead_shuffled`

All arms share the exact 6-layer Net84 transformer body (`d=256, nhead=8, FFN=1024, dropout=0.1`,
explicit `t` and win-rate `w` conditioning), `lossdata84_foul_play_ridge_214k.npz` (`214,055` train /
`3,344` clean val excluding `1,024` `nats_check` rows), linear i.i.d. absorbing masking (`1 - alpha(t) = t`),
`1 / (t + 1e-6)` table-free ELBO loss, `±1/48` uniform label noise, `15%` ask dropout, GIDD cosine LR
(`5e-4 -> 5e-5`, `1,000` warmup steps), fused AdamW (`betas=(0.9, 0.98), wd=0.01, grad_clip=1.0`),
`EMA = 0.999`, `bfloat16` autocast on CUDA, matched `global_batch = 256`, early stopping (`patience=3,
threshold=0, cap=80`), seed `0`, and per-epoch 1-token/pass guided + unguided legality logging.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import inplace_prompt_grid as ipg
import lr_schedule84 as lr_sched
import net84_bpe_data as bdata
import net84_bpe_models as bmodels
import showdown_validator as sv
import wandb_tracking as wandb_track
from early_stopping import (
    BEST_METRICS,
    ILLEGAL_SHARE_METRICS,
    STOP_METRICS,
    TrainingSelection,
    selection_key_from_entry,
)

ARM_READER_NAMES: dict[str, str] = {
    'net84_atomic_shuffled_moves': 'Atomic 84-field, 6 typed heads, shuffled moves',
    'net84_bpe50k_endpad_shuffled': 'BPE 50,280-vocab, 1 tied head, end-padded [EOS]',
    'net84_atomic_onehead_shuffled': 'Atomic union-vocab, 1 tied head, shuffled moves',
}
MATCHED_EPOCHS: tuple[int, ...] = (1, 5, 10, 20, 30, 33, 35, 40, 50, 60, 70, 80)
DEFAULT_GLOBAL_BATCH = 256
DEFAULT_PEAK_LR = 5e-4
DEFAULT_MIN_LR = 5e-5
DEFAULT_WARMUP_STEPS = 1000
DEFAULT_ADAM_BETA2 = 0.98
DEFAULT_COOLDOWN_BETA2 = 0.99
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_EMA_DECAY = 0.999
DEFAULT_PATIENCE = 3
DEFAULT_LEGALITY_TEAMS = 64
DEFAULT_LEGALITY_ASK = 0.53
DEFAULT_LEGALITY_GUIDANCE = 2.0
DEFAULT_LEGALITY_SEED = 12345
DEFAULT_TARGET_VRAM_FRAC = 0.85
MAX_TARGET_VRAM_FRAC = 0.95
DECODING_ORDERS: tuple[str, ...] = ('standard_conf', 'random_order')
_EVAL_BATCH_LADDER: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
NAN = float('nan')


@dataclass(frozen=True)
class RunConfig:
    """Full configuration for one `#566` / `#572` training or preflight run."""

    arm: str = 'net84_atomic_shuffled_moves'
    table_path: str = ''
    out_dir: str = ''
    run_name: str = ''
    reader_name: str = ''
    epochs: int = 80
    stop_after_epoch: int | None = None
    global_batch: int = DEFAULT_GLOBAL_BATCH
    micro_batch: int = DEFAULT_GLOBAL_BATCH
    val_batch: int = 128
    legality_batch: int = 64
    lr_schedule: str = 'gidd_cosine'
    peak_lr: float = DEFAULT_PEAK_LR
    min_lr: float = DEFAULT_MIN_LR
    warmup_steps: int = DEFAULT_WARMUP_STEPS
    adam_beta2: float = DEFAULT_ADAM_BETA2
    cooldown_epochs: int = 0
    cooldown_min_lr: float = 0.0
    cooldown_beta2: float = DEFAULT_COOLDOWN_BETA2
    cooldown_warmup_steps: int = 0
    init_from_checkpoint: str | None = None
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    grad_clip: float = DEFAULT_GRAD_CLIP
    ema_decay: float = DEFAULT_EMA_DECAY
    patience: int = DEFAULT_PATIENCE
    early_stopping_threshold: float = 0.0
    best_metric: str = 'unguided_illegal_share'
    stop_metric: str = 'val_loss'
    label_noise: float = edata.LABEL_NOISE_DEFAULT
    ask_dropout: float = edata.ASK_DROPOUT_DEFAULT
    shuffle_slots: bool = True
    shuffle_moves: bool = True
    val_shuffle_slots: bool = True
    max_seq_len: int = bdata.MAX_SEQ_LEN
    seed: int = 0
    device: str = 'auto'
    amp_bf16: bool = True
    auto_batch: bool = False
    target_vram_frac: float = DEFAULT_TARGET_VRAM_FRAC
    vram_receipt_path: str | None = None
    legality_teams: int = DEFAULT_LEGALITY_TEAMS
    legality_ask: float = DEFAULT_LEGALITY_ASK
    legality_guidance: float = DEFAULT_LEGALITY_GUIDANCE
    legality_seed: int = DEFAULT_LEGALITY_SEED
    matched_epochs: tuple[int, ...] = MATCHED_EPOCHS
    val_strata_t: tuple[float, ...] = edata.VAL_STRATA_T
    max_train_rows: int | None = None
    max_val_rows: int | None = None
    resume: bool = False
    smoke: bool = False
    showdown_dir: str | None = None
    wandb_group: str = 'net84-bpe-50k-phase-change-566'
    wandb_tags: tuple[str, ...] = ()

    def effective_run_name(self) -> str:
        return self.run_name.strip() or self.arm

    def effective_reader_name(self) -> str:
        if self.reader_name.strip():
            return self.reader_name.strip()
        base = ARM_READER_NAMES.get(self.arm, self.arm)
        return f'{base} ({self.effective_run_name()})'

    def effective_end_epoch(self) -> int:
        return self.epochs if self.stop_after_epoch is None else min(self.epochs, int(self.stop_after_epoch))

    def effective_wandb_tags(self) -> tuple[str, ...]:
        if self.wandb_tags:
            return tuple(self.wandb_tags)
        return ('issue-566', self.arm, 'phase-change')


def _validate_wsd_config(cfg: RunConfig) -> None:
    if cfg.lr_schedule not in lr_sched.SCHEDULES:
        raise ValueError(f'lr_schedule must be one of {lr_sched.SCHEDULES}, got {cfg.lr_schedule!r}')
    if not (0.0 < float(cfg.adam_beta2) < 1.0):
        raise ValueError(f'adam_beta2 must be in (0, 1), got {cfg.adam_beta2}')
    if not (0.0 < float(cfg.cooldown_beta2) < 1.0):
        raise ValueError(f'cooldown_beta2 must be in (0, 1), got {cfg.cooldown_beta2}')
    if int(cfg.cooldown_epochs) < 0:
        raise ValueError(f'cooldown_epochs must be >= 0, got {cfg.cooldown_epochs}')
    if int(cfg.cooldown_epochs) > 0 and cfg.lr_schedule != 'wsd_constant':
        raise ValueError(
            f'cooldown_epochs > 0 requires lr_schedule="wsd_constant", got {cfg.lr_schedule!r}'
        )
    if int(cfg.cooldown_warmup_steps) < 0:
        raise ValueError(f'cooldown_warmup_steps must be >= 0, got {cfg.cooldown_warmup_steps}')
    if not (0.0 <= float(cfg.cooldown_min_lr) <= float(cfg.peak_lr)):
        raise ValueError(
            f'cooldown_min_lr must satisfy 0 <= cooldown_min_lr <= peak_lr, '
            f'got cooldown_min_lr={cfg.cooldown_min_lr}, peak_lr={cfg.peak_lr}'
        )


def validate_run_config(cfg: RunConfig) -> None:
    """Reject inconsistent learning-rate schedule, WSD cooldown, or checkpoint-selection settings."""
    if cfg.best_metric not in BEST_METRICS:
        raise ValueError(f'best_metric must be one of {BEST_METRICS}, got {cfg.best_metric!r}')
    if cfg.stop_metric not in STOP_METRICS:
        raise ValueError(f'stop_metric must be one of {STOP_METRICS}, got {cfg.stop_metric!r}')
    if int(cfg.legality_teams) < 1:
        raise ValueError(f'legality_teams must be >= 1, got {cfg.legality_teams}')
    _validate_wsd_config(cfg)


def resolve_device(requested: str = 'auto') -> torch.device:
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def resolve_amp_bf16(requested: bool, device: torch.device) -> bool:
    if device.type == 'cuda':
        return bool(requested and torch.cuda.is_bf16_supported())
    return False


def _amp_ctx(device: torch.device, use_amp_bf16: bool):
    if use_amp_bf16 and device.type == 'cuda':
        return torch.amp.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _make_adamw(
    params: Sequence[nn.Parameter],
    *,
    lr: float,
    wd: float,
    device: torch.device,
    beta2: float = DEFAULT_ADAM_BETA2,
) -> tuple[torch.optim.Optimizer, bool]:
    betas = (0.9, float(beta2))
    if device.type == 'cuda':
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas, fused=True), True
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=betas), False


def _set_optimizer_beta2(optimizer: torch.optim.Optimizer, beta2: float) -> None:
    for pg in optimizer.param_groups:
        beta1 = pg.get('betas', (0.9, DEFAULT_ADAM_BETA2))[0]
        pg['betas'] = (float(beta1), float(beta2))


def _retie_single_head_if_needed(model: nn.Module) -> None:
    if isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead)):
        model.lm_head.weight = model.tok_emb.weight


def load_ettin_tokenizer() -> Any:
    from transformers import AutoTokenizer

    spec = edata.ETTIN_SCALES['17m']
    return AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)


def antithetic_t(batch_size: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stratified antithetic `t ~ U(1e-3, 1.0)` drawn on CPU for batch-slicing invariance."""
    offset = torch.rand(1, generator=generator, dtype=torch.float32)
    grid = (offset + torch.arange(batch_size, dtype=torch.float32) / float(batch_size)) % 1.0
    perm = torch.randperm(batch_size, generator=generator)
    return edata.TIME_EPSILON + (1.0 - edata.TIME_EPSILON) * grid[perm]


def prepare_noisy_asks(
    win_rates: np.ndarray,
    *,
    label_noise: float,
    ask_dropout: float,
    rng: np.random.Generator | None,
) -> torch.Tensor:
    """Apply `±label_noise` uniform noise and `ask_dropout` (`-> NaN`) matching `diffusion84.py`."""
    w = np.asarray(win_rates, dtype=np.float32).copy()
    finite = np.isfinite(w)
    if label_noise > 0.0 and rng is not None:
        noise = rng.uniform(-label_noise, label_noise, size=len(w)).astype(np.float32)
        w = np.where(finite, np.clip(w + noise, 0.0, 1.0), np.nan)
    if ask_dropout > 0.0 and rng is not None:
        drop = rng.random(len(w)) < ask_dropout
        w = np.where(drop, np.nan, w)
    return torch.from_numpy(w.astype(np.float32))


# ---------------------------------------------------------------------------
# Unified Loss (Atomic 6-Head, BPE 50k 1-Head, Atomic Union 1-Head)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepLossOut:
    loss: torch.Tensor
    weighted_nll_sum: float
    eligible_count: int
    masked_count: int
    unweighted_ce_sum: float
    content_weighted_nll_sum: float = 0.0
    content_ce_sum: float = 0.0
    content_masked_count: int = 0
    eos_weighted_nll_sum: float = 0.0
    eos_ce_sum: float = 0.0
    eos_masked_count: int = 0


def atomic6_elbo_loss(
    model: bmodels.Net84Atomic6Head,
    x_clean: torch.Tensor,
    w: torch.Tensor,
    t: torch.Tensor,
    u_mask: torch.Tensor,
    *,
    use_amp_bf16: bool = False,
) -> StepLossOut:
    """Table-free linear absorbing ELBO loss (`1 / (t + 1e-6)`) for `Net84Atomic6Head`."""
    bsz, seq_len = x_clean.shape
    device = x_clean.device
    masked = u_mask < t.view(-1, 1)
    eligible = bsz * seq_len
    n_masked = int(masked.sum().item())
    if n_masked == 0:
        zero = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        return StepLossOut(zero, 0.0, eligible, 0, 0.0)

    x_in = x_clean.masked_fill(masked, 0)
    with _amp_ctx(device, use_amp_bf16):
        lg = model(x_in, t, w)

    ce = torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
    for k, cols in bmodels._COLS_BY_KEY.items():
        cols_t = list(cols)
        ce[:, cols_t] = F.cross_entropy(lg[k].float().transpose(1, 2), x_clean[:, cols_t], reduction='none')
    ce[:, 48:] = F.cross_entropy(lg['stat'].float().transpose(1, 2), x_clean[:, 48:] - 1, reduction='none')

    ce_masked = ce * masked.float()
    weights = (1.0 / (t + edata.WEIGHT_EPS)).view(-1, 1)
    weighted = ce_masked * weights
    loss = weighted.sum() / float(eligible)
    return StepLossOut(
        loss=loss,
        weighted_nll_sum=float(weighted.sum().item()),
        eligible_count=eligible,
        masked_count=n_masked,
        unweighted_ce_sum=float(ce_masked.sum().item()),
        content_weighted_nll_sum=float(weighted.sum().item()),
        content_ce_sum=float(ce_masked.sum().item()),
        content_masked_count=n_masked,
    )


def single_head_elbo_loss(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    x_clean: torch.Tensor,
    w: torch.Tensor,
    t: torch.Tensor,
    u_mask: torch.Tensor,
    *,
    mask_id: int,
    eos_id: int | None = None,
    use_amp_bf16: bool = False,
) -> StepLossOut:
    """Table-free linear absorbing ELBO loss (`1 / (t + 1e-6)`) with sparse masked-token logits."""
    bsz, seq_len = x_clean.shape
    device = x_clean.device
    masked = u_mask < t.view(-1, 1)
    eligible = bsz * seq_len
    n_masked = int(masked.sum().item())
    if n_masked == 0:
        zero = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        return StepLossOut(zero, 0.0, eligible, 0, 0.0)

    x_in = torch.where(masked, torch.full_like(x_clean, int(mask_id)), x_clean)
    with _amp_ctx(device, use_amp_bf16):
        logits_masked = model.sparse_logits(x_in, t, w, masked)

    targets = x_clean[masked]
    token_ce = F.cross_entropy(logits_masked.float(), targets, reduction='none')
    token_w = (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1).expand(bsz, seq_len)[masked]
    weighted = token_ce * token_w
    loss = weighted.sum() / float(eligible)

    if eos_id is not None:
        is_eos = targets == int(eos_id)
        is_content = ~is_eos
        c_wnll = float(weighted[is_content].sum().item())
        c_ce = float(token_ce[is_content].sum().item())
        c_cnt = int(is_content.sum().item())
        e_wnll = float(weighted[is_eos].sum().item())
        e_ce = float(token_ce[is_eos].sum().item())
        e_cnt = int(is_eos.sum().item())
    else:
        c_wnll = float(weighted.sum().item())
        c_ce = float(token_ce.sum().item())
        c_cnt = n_masked
        e_wnll, e_ce, e_cnt = 0.0, 0.0, 0

    return StepLossOut(
        loss=loss,
        weighted_nll_sum=float(weighted.sum().item()),
        eligible_count=eligible,
        masked_count=n_masked,
        unweighted_ce_sum=float(token_ce.sum().item()),
        content_weighted_nll_sum=c_wnll,
        content_ce_sum=c_ce,
        content_masked_count=c_cnt,
        eos_weighted_nll_sum=e_wnll,
        eos_ce_sum=e_ce,
        eos_masked_count=e_cnt,
    )


def compute_arm_loss(
    arm: str,
    model: nn.Module,
    x_clean: torch.Tensor,
    w: torch.Tensor,
    t: torch.Tensor,
    u_mask: torch.Tensor,
    *,
    mask_id: int,
    eos_id: int | None,
    use_amp_bf16: bool,
) -> StepLossOut:
    if arm == 'net84_atomic_shuffled_moves':
        assert isinstance(model, bmodels.Net84Atomic6Head)
        return atomic6_elbo_loss(model, x_clean, w, t, u_mask, use_amp_bf16=use_amp_bf16)
    assert isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead))
    return single_head_elbo_loss(
        model, x_clean, w, t, u_mask,
        mask_id=mask_id,
        eos_id=eos_id if arm == 'net84_bpe50k_endpad_shuffled' else None,
        use_amp_bf16=use_amp_bf16,
    )


# ---------------------------------------------------------------------------
# Arm Token Encoder Wrapper
# ---------------------------------------------------------------------------

class ArmDataEncoder:
    """Encodes `[B, 84]` `.npz` rows into `[B, L]` int64 token tensors for any `#566` arm."""

    def __init__(
        self,
        arm: str,
        vocab: edata.RegMBVocab,
        *,
        tokenizer: Any | None = None,
        max_seq_len: int = bdata.MAX_SEQ_LEN,
    ) -> None:
        self.arm = arm
        self.vocab = vocab
        self.empty_move_id = edata.empty_move_token_id(vocab)
        self.bpe_batcher: bdata.CompactBpeBatcher | None = None
        self.union_codec: bdata.AtomicUnionCodec | None = None

        if arm == 'net84_atomic_shuffled_moves':
            self.seq_len = bdata.ATOMIC_SEQ_LEN
            self.mask_id = 0
            self.eos_id: int | None = None
        elif arm == 'net84_bpe50k_endpad_shuffled':
            if tokenizer is None:
                tokenizer = load_ettin_tokenizer()
            self.bpe_batcher = bdata.CompactBpeBatcher(tokenizer, vocab, max_seq_len=max_seq_len)
            self.seq_len = self.bpe_batcher.max_seq_len
            self.mask_id = self.bpe_batcher.mask_id
            self.eos_id = self.bpe_batcher.eos_id
        elif arm == 'net84_atomic_onehead_shuffled':
            self.union_codec = bdata.AtomicUnionCodec(vocab)
            self.seq_len = bdata.ATOMIC_SEQ_LEN
            self.mask_id = self.union_codec.mask_id
            self.eos_id = None
        else:
            raise ValueError(f'unknown arm {arm!r}')

    def encode_rows(self, rows_x: np.ndarray) -> torch.Tensor:
        if self.arm == 'net84_atomic_shuffled_moves':
            return torch.from_numpy(np.ascontiguousarray(rows_x, dtype=np.int64))
        if self.arm == 'net84_bpe50k_endpad_shuffled':
            assert self.bpe_batcher is not None
            ids, _ = self.bpe_batcher.encode_batch(rows_x)
            return ids
        assert self.union_codec is not None
        return self.union_codec.encode_rows(rows_x)


# ---------------------------------------------------------------------------
# Deterministic 8-Stratum Validation (invariant to val_batch)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_val_loss(
    arm: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    device: torch.device,
    val_batch: int = 128,
    strata_t: Sequence[float] = edata.VAL_STRATA_T,
    val_shuffle_slots: bool = True,
    shuffle_moves: bool = True,
    use_amp_bf16: bool = False,
    base_seed: int = 20261130,
) -> dict[str, Any]:
    """Deterministic 8-stratum fixed-`t` validation loss, strictly invariant to `val_batch`."""
    was_training = model.training
    model.eval()
    n_val = len(val_x)
    eff_slots, eff_moves = edata.resolve_val_shuffle_flags(val_shuffle_slots, shuffle_moves)
    val_perm = edata.deterministic_shuffle_rows_84(
        val_x,
        row_indices=range(n_val),
        empty_move_id=encoder.empty_move_id,
        base_seed=base_seed,
        shuffle_slots=eff_slots,
        shuffle_moves=eff_moves,
    )
    all_tokens = encoder.encode_rows(val_perm)
    all_w = torch.from_numpy(np.asarray(val_w, dtype=np.float32))

    tot_wnll = 0.0
    tot_elig = 0
    tot_ce = 0.0
    tot_masked = 0
    tot_c_wnll = 0.0
    tot_c_ce = 0.0
    tot_c_cnt = 0
    tot_e_wnll = 0.0
    tot_e_ce = 0.0
    tot_e_cnt = 0
    per_stratum: dict[str, float] = {}

    for s_idx, t_val in enumerate(strata_t):
        s_wnll = 0.0
        s_elig = 0
        for start in range(0, n_val, val_batch):
            end = min(n_val, start + val_batch)
            bsz = end - start
            xb = all_tokens[start:end].to(device=device)
            wb = all_w[start:end].to(device=device)
            tb = torch.full((bsz,), float(t_val), device=device, dtype=torch.float32)
            ub = edata.deterministic_stratum_u_mask(
                range(start, end), s_idx, encoder.seq_len, base_seed=base_seed
            ).to(device=device)
            out = compute_arm_loss(
                arm, model, xb, wb, tb, ub,
                mask_id=encoder.mask_id,
                eos_id=encoder.eos_id,
                use_amp_bf16=use_amp_bf16,
            )
            s_wnll += out.weighted_nll_sum
            s_elig += out.eligible_count
            tot_wnll += out.weighted_nll_sum
            tot_elig += out.eligible_count
            tot_ce += out.unweighted_ce_sum
            tot_masked += out.masked_count
            tot_c_wnll += out.content_weighted_nll_sum
            tot_c_ce += out.content_ce_sum
            tot_c_cnt += out.content_masked_count
            tot_e_wnll += out.eos_weighted_nll_sum
            tot_e_ce += out.eos_ce_sum
            tot_e_cnt += out.eos_masked_count
        per_stratum[f't_{t_val:.4f}'] = s_wnll / float(max(s_elig, 1))

    if was_training:
        model.train()

    res: dict[str, Any] = {
        'val_loss': tot_wnll / float(max(tot_elig, 1)),
        'val_unweighted_ce': tot_ce / float(max(tot_masked, 1)),
        'val_strata': per_stratum,
    }
    if arm == 'net84_bpe50k_endpad_shuffled':
        res['val_content_ce'] = tot_c_ce / float(max(tot_c_cnt, 1))
        res['val_eos_ce'] = tot_e_ce / float(max(tot_e_cnt, 1)) if tot_e_cnt > 0 else 0.0
        res['val_content_loss'] = tot_c_wnll / float(max(tot_elig, 1))
        res['val_eos_loss'] = tot_e_wnll / float(max(tot_elig, 1))
    return res


# ---------------------------------------------------------------------------
# Fair 1-Token/Pass Confidence-Order Sampler (Guided + Unguided, Batch-Invariant)
# ---------------------------------------------------------------------------

def _gumbel_argmax_rows(
    logits: torch.Tensor,
    temperature: float,
    row_seeds: Sequence[int],
    step_idx: int,
) -> torch.Tensor:
    """Batch-size-invariant float32 Gumbel-max keyed strictly by `(row_seed, step_idx)`."""
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    tiny = torch.finfo(torch.float32).tiny
    out = torch.empty(logits.shape[:-1], dtype=torch.long, device=logits.device)
    for i, rseed in enumerate(row_seeds):
        seed_val = (int(rseed) * 1_000_003 + int(step_idx) * 9_973) & 0x7FFF_FFFF_FFFF_FFFF
        gen = torch.Generator(device=logits.device).manual_seed(seed_val)
        u = torch.rand(logits[i].shape, generator=gen, device=logits.device, dtype=torch.float32)
        u.clamp_(min=tiny).log_().neg_().log_().mul_(-temperature).add_(logits[i])
        out[i] = u.argmax(dim=-1)
    return out


def _apply_cfg(lp_cond: torch.Tensor, lp_uncond: torch.Tensor | None, guidance: float) -> torch.Tensor:
    if lp_uncond is None or float(guidance) == 1.0:
        return lp_cond
    return lp_uncond + float(guidance) * (lp_cond - lp_uncond)


@torch.no_grad()
def sample_atomic6_confidence(
    model: bmodels.Net84Atomic6Head,
    n_teams: int,
    *,
    device: torch.device,
    ask: float | None,
    guidance: float,
    temperature: float = 1.0,
    row_seeds: Sequence[int],
    use_amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-field-per-pass (84 passes) table-free confidence-order sampler for `Net84Atomic6Head`."""
    seq_len = bdata.ATOMIC_SEQ_LEN
    x = torch.zeros((n_teams, seq_len), dtype=torch.long, device=device)
    commit_rank = torch.full((n_teams, seq_len), -1, dtype=torch.long, device=device)
    use_cfg = ask is not None and float(guidance) != 1.0
    ask_w = torch.full((n_teams,), NAN if ask is None else float(ask), device=device, dtype=torch.float32)
    null_w = torch.full((n_teams,), NAN, device=device, dtype=torch.float32)
    row_arange = torch.arange(n_teams, device=device)

    for step in range(seq_len):
        t = torch.full((n_teams,), 1.0 - step / float(seq_len), device=device, dtype=torch.float32)
        with _amp_ctx(device, use_amp_bf16):
            if use_cfg:
                both_x = torch.cat([x, x], dim=0)
                both_t = torch.cat([t, t], dim=0)
                both_w = torch.cat([ask_w, null_w], dim=0)
                lg_both = model(both_x, both_t, both_w)
                lg_cond = {k: v[:n_teams] for k, v in lg_both.items()}
                lg_uncond = {k: v[n_teams:] for k, v in lg_both.items()}
            else:
                lg_cond = model(x, t, ask_w)
                lg_uncond = None

        still_masked = x == 0
        conf = torch.full((n_teams, seq_len), -math.inf, device=device, dtype=torch.float32)
        cand_tok = torch.zeros((n_teams, seq_len), dtype=torch.long, device=device)

        # Draw per field group with deterministic per-(row, step, group_idx) seeds so batch size is invariant.
        group_items: list[tuple[int, str, tuple[int, ...], bool]] = [
            (0, 'species', bmodels._COLS_BY_KEY['species'], False),
            (1, 'ability', bmodels._COLS_BY_KEY['ability'], False),
            (2, 'item', bmodels._COLS_BY_KEY['item'], False),
            (3, 'move', bmodels._COLS_BY_KEY['move'], False),
            (4, 'nature', bmodels._COLS_BY_KEY['nature'], False),
            (5, 'stat', bmodels._STAT_COLS, True),
        ]
        for g_idx, key, cols, is_stat in group_items:
            lp_c = F.log_softmax(lg_cond[key].float(), dim=-1)
            lp_u = F.log_softmax(lg_uncond[key].float(), dim=-1) if lg_uncond is not None else None
            guided = _apply_cfg(lp_c, lp_u, guidance)
            if not is_stat:
                guided = guided.clone()
                guided[..., 0] = -math.inf  # forbid [MASK] strictly AFTER CFG
            probs = torch.softmax(guided, dim=-1)
            drawn = _gumbel_argmax_rows(guided, temperature, row_seeds, step * 16 + g_idx)
            drawn_conf = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1)
            cols_t = torch.tensor(cols, dtype=torch.long, device=device)
            conf[:, cols_t] = drawn_conf
            cand_tok[:, cols_t] = drawn + 1 if is_stat else drawn

        conf = torch.where(still_masked, conf, torch.full_like(conf, -math.inf))
        chosen_col = conf.argmax(dim=1)
        picked_tok = cand_tok[row_arange, chosen_col]
        x[row_arange, chosen_col] = picked_tok
        commit_rank[row_arange, chosen_col] = step

    return x, commit_rank


@torch.no_grad()
def sample_single_head_confidence(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    n_teams: int,
    *,
    seq_len: int,
    mask_id: int,
    device: torch.device,
    ask: float | None,
    guidance: float,
    temperature: float = 1.0,
    row_seeds: Sequence[int],
    use_amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-token-per-pass (`seq_len` passes) table-free confidence-order sampler with sparse masked logits.

    Projects only currently masked positions (`rem = seq_len - step` per team) at each pass,
    cutting sampling VRAM and LM-head FLOPs by 2x with exact numerical parity to dense projection.
    """
    x = torch.full((n_teams, seq_len), int(mask_id), dtype=torch.long, device=device)
    commit_rank = torch.full((n_teams, seq_len), -1, dtype=torch.long, device=device)
    use_cfg = ask is not None and float(guidance) != 1.0
    ask_w = torch.full((n_teams,), NAN if ask is None else float(ask), device=device, dtype=torch.float32)
    null_w = torch.full((n_teams,), NAN, device=device, dtype=torch.float32)
    row_arange = torch.arange(n_teams, device=device)
    weight = model.lm_head.weight
    bias = model.lm_head.bias

    for step in range(seq_len):
        rem = seq_len - step
        t = torch.full((n_teams,), 1.0 - step / float(seq_len), device=device, dtype=torch.float32)
        still_masked = x == int(mask_id)
        # Every team has exactly `rem` masked tokens on pass `step`.
        masked_pos = still_masked.nonzero(as_tuple=False)[:, 1].view(n_teams, rem)

        with _amp_ctx(device, use_amp_bf16):
            if use_cfg:
                both_x = torch.cat([x, x], dim=0)
                both_t = torch.cat([t, t], dim=0)
                both_w = torch.cat([ask_w, null_w], dim=0)
                h_both = model.forward_hidden(both_x, both_t, both_w)
                h_cond = h_both[:n_teams].gather(1, masked_pos.unsqueeze(-1).expand(-1, -1, h_both.shape[-1]))
                h_uncond = h_both[n_teams:].gather(1, masked_pos.unsqueeze(-1).expand(-1, -1, h_both.shape[-1]))
                lg_cond = F.linear(h_cond, weight, bias)
                lg_uncond = F.linear(h_uncond, weight, bias)
            else:
                h_full = model.forward_hidden(x, t, ask_w)
                h_cond = h_full.gather(1, masked_pos.unsqueeze(-1).expand(-1, -1, h_full.shape[-1]))
                lg_cond = F.linear(h_cond, weight, bias)
                lg_uncond = None

        lp_c = F.log_softmax(lg_cond.float(), dim=-1)
        del lg_cond
        if lg_uncond is not None:
            lp_u = F.log_softmax(lg_uncond.float(), dim=-1)
            del lg_uncond
            guided = lp_u.add_(lp_c.sub_(lp_u), alpha=float(guidance))
            del lp_c
        else:
            guided = lp_c
        guided[..., int(mask_id)] = -math.inf  # forbid [MASK] strictly AFTER CFG subtraction

        drawn = _gumbel_argmax_rows(guided, temperature, row_seeds, step)
        probs = torch.softmax(guided, dim=-1)
        del guided
        drawn_conf = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1)
        del probs

        best_local = drawn_conf.argmax(dim=1)
        chosen_pos = masked_pos[row_arange, best_local]
        picked_tok = drawn[row_arange, best_local]
        x[row_arange, chosen_pos] = picked_tok
        commit_rank[row_arange, chosen_pos] = step

    return x, commit_rank


def _deterministic_row_permutations(
    seq_len: int,
    row_seeds: Sequence[int],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Batch-size-invariant uniform random unmasking orders keyed strictly by `row_seed`."""
    perms = torch.empty((len(row_seeds), seq_len), dtype=torch.long)
    for i, rseed in enumerate(row_seeds):
        seed_val = (int(rseed) * 1_000_003 + 777_777) & 0x7FFF_FFFF_FFFF_FFFF
        gen = torch.Generator().manual_seed(seed_val)
        perms[i] = torch.randperm(seq_len, generator=gen)
    return perms.to(device=device)


@torch.no_grad()
def sample_single_head_random_order(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    n_teams: int,
    *,
    seq_len: int,
    mask_id: int,
    device: torch.device,
    ask: float | None,
    guidance: float,
    temperature: float = 1.0,
    row_seeds: Sequence[int],
    use_amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-token-per-pass (`seq_len` passes) table-free uniform random-order sampler.

    Projects only the single chosen position per team at each pass (`[B, 1, d] -> [B, 1, V]`),
    matching dense projection bit-for-bit while slashing LM-head FLOPs and VRAM.
    """
    x = torch.full((n_teams, seq_len), int(mask_id), dtype=torch.long, device=device)
    commit_rank = torch.full((n_teams, seq_len), -1, dtype=torch.long, device=device)
    perms = _deterministic_row_permutations(seq_len, row_seeds, device=device)
    use_cfg = ask is not None and float(guidance) != 1.0
    ask_w = torch.full((n_teams,), NAN if ask is None else float(ask), device=device, dtype=torch.float32)
    null_w = torch.full((n_teams,), NAN, device=device, dtype=torch.float32)
    row_arange = torch.arange(n_teams, device=device)
    weight = model.lm_head.weight
    bias = model.lm_head.bias

    for step in range(seq_len):
        t = torch.full((n_teams,), 1.0 - step / float(seq_len), device=device, dtype=torch.float32)
        chosen_pos = perms[:, step]
        pos_idx = chosen_pos.view(n_teams, 1, 1)

        with _amp_ctx(device, use_amp_bf16):
            if use_cfg:
                both_x = torch.cat([x, x], dim=0)
                both_t = torch.cat([t, t], dim=0)
                both_w = torch.cat([ask_w, null_w], dim=0)
                h_both = model.forward_hidden(both_x, both_t, both_w)
                h_cond = h_both[:n_teams].gather(1, pos_idx.expand(-1, 1, h_both.shape[-1]))
                h_uncond = h_both[n_teams:].gather(1, pos_idx.expand(-1, 1, h_both.shape[-1]))
                lg_cond = F.linear(h_cond, weight, bias)
                lg_uncond = F.linear(h_uncond, weight, bias)
            else:
                h_full = model.forward_hidden(x, t, ask_w)
                h_cond = h_full.gather(1, pos_idx.expand(-1, 1, h_full.shape[-1]))
                lg_cond = F.linear(h_cond, weight, bias)
                lg_uncond = None

        lp_c = F.log_softmax(lg_cond.float(), dim=-1)
        del lg_cond
        if lg_uncond is not None:
            lp_u = F.log_softmax(lg_uncond.float(), dim=-1)
            del lg_uncond
            guided = lp_u.add_(lp_c.sub_(lp_u), alpha=float(guidance))
            del lp_c
        else:
            guided = lp_c
        guided[..., int(mask_id)] = -math.inf  # forbid [MASK] strictly AFTER CFG subtraction

        drawn = _gumbel_argmax_rows(guided, temperature, row_seeds, step)
        del guided
        x[row_arange, chosen_pos] = drawn[:, 0]
        commit_rank[row_arange, chosen_pos] = step

    return x, commit_rank


def _judge_decoded_row(
    arm: str,
    row: np.ndarray,
    encoder: ArmDataEncoder,
    validate: Callable[[str], str | None],
    *,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None,
) -> tuple[dict[str, Any], str]:
    if arm == 'net84_atomic_shuffled_moves':
        v = bdata.judge_atomic_row(
            row, encoder.vocab, validate,
            regmb_names=regmb_names, known_train_keys=known_train_keys,
        )
        return v, bdata.format_compact_team(row, encoder.vocab)
    if arm == 'net84_bpe50k_endpad_shuffled':
        assert encoder.bpe_batcher is not None
        raw_text = encoder.bpe_batcher.decode_ids(row.tolist())
        v = bdata.judge_compact_team(
            raw_text, validate,
            regmb_names=regmb_names, known_train_keys=known_train_keys,
            eos_token=encoder.bpe_batcher.eos_token,
        )
        return v, raw_text
    assert encoder.union_codec is not None
    team, err = encoder.union_codec.decode_row_to_team_or_error(row.tolist())
    v = bdata.judge_parsed_team(
        team, parse_error=err, validate=validate,
        regmb_names=regmb_names, known_train_keys=known_train_keys,
    )
    return v, str(row.tolist())


def _sample_arm_batch(
    arm: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    bsz: int,
    *,
    device: torch.device,
    ask: float | None,
    guidance: float,
    temperature: float,
    decoding_order: str,
    row_seeds: Sequence[int],
    use_amp_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if decoding_order not in DECODING_ORDERS:
        raise ValueError(f'decoding_order must be one of {DECODING_ORDERS}, got {decoding_order!r}')
    if arm == 'net84_atomic_shuffled_moves':
        if decoding_order != 'standard_conf':
            raise ValueError(f'atomic6 sampler only supports standard_conf, got {decoding_order!r}')
        assert isinstance(model, bmodels.Net84Atomic6Head)
        return sample_atomic6_confidence(
            model, bsz, device=device, ask=ask, guidance=guidance,
            temperature=temperature, row_seeds=row_seeds, use_amp_bf16=use_amp_bf16,
        )
    assert isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead))
    sampler = sample_single_head_random_order if decoding_order == 'random_order' else sample_single_head_confidence
    return sampler(
        model, bsz, seq_len=encoder.seq_len, mask_id=encoder.mask_id,
        device=device, ask=ask, guidance=guidance, temperature=temperature,
        row_seeds=row_seeds, use_amp_bf16=use_amp_bf16,
    )


@torch.no_grad()
def evaluate_legality_mode(
    arm: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    validate: Callable[[str], str | None],
    *,
    device: torch.device,
    n_teams: int,
    ask: float | None,
    guidance: float,
    seed: int,
    batch_size: int,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]] | None,
    known_train_lineups: set[tuple[str, ...]] | None = None,
    use_amp_bf16: bool = False,
    keep_samples: int = 0,
    decoding_order: str = 'standard_conf',
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Decode `n_teams` blank-canvas teams at 1 token/pass in forked RNG and judge every team."""
    t0 = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    was_training = model.training
    model.eval()
    fork_devs = [] if device.type == 'cpu' else [0]
    all_ids: list[torch.Tensor] = []
    all_ranks: list[torch.Tensor] = []

    with torch.random.fork_rng(devices=fork_devs, device_type=device.type):
        for offset in range(0, int(n_teams), int(batch_size)):
            bsz = min(int(batch_size), int(n_teams) - offset)
            row_seeds = [int(seed) + offset + i for i in range(bsz)]
            ids, ranks = _sample_arm_batch(
                arm, model, encoder, bsz,
                device=device, ask=ask, guidance=guidance,
                temperature=temperature, decoding_order=decoding_order,
                row_seeds=row_seeds, use_amp_bf16=use_amp_bf16,
            )
            all_ids.append(ids.cpu())
            all_ranks.append(ranks.cpu())

    if was_training:
        model.train()

    filled_ids = torch.cat(all_ids, dim=0)
    commit_ranks = torch.cat(all_ranks, dim=0)
    ids_np = filled_ids.numpy()

    verdicts: list[dict[str, Any]] = []
    previews: list[dict[str, Any]] = []
    for idx, row in enumerate(ids_np):
        v, raw_text = _judge_decoded_row(
            arm, row, encoder, validate,
            regmb_names=regmb_names, known_train_keys=known_train_keys,
        )
        verdicts.append(v)
        if idx < keep_samples:
            previews.append({
                'ask': ask,
                'guidance': float(guidance),
                'legal': bool(v['legal']),
                'failed': v['failed'],
                'reasons': v['reasons'],
                'eos_count': int((row == encoder.eos_id).sum()) if encoder.eos_id is not None else 0,
                'mask_count': int((row == encoder.mask_id).sum()),
                'raw_text': raw_text,
            })

    eff_lineups = (
        esample._lineups_from_team_keys(known_train_keys)
        if known_train_lineups is None
        else known_train_lineups
    )
    summary = bdata.aggregate_legality(verdicts, known_train_lineups=eff_lineups)
    if arm == 'net84_bpe50k_endpad_shuffled' and encoder.eos_id is not None:
        eos_diag = bdata.summarize_eos_diagnostics(filled_ids, commit_ranks, eos_id=encoder.eos_id)
        summary['eos_diagnostics'] = eos_diag
        for k in (
            'eos_token_share', 'has_eos_share', 'mean_first_eos_pos',
            'content_after_eos_share', 'mean_eos_commit_rank_norm', 'mean_content_commit_rank_norm',
        ):
            summary[k] = eos_diag[k]
    summary['legality_seconds'] = round(time.perf_counter() - t0, 3)
    if previews:
        summary['sample_previews'] = previews
    return summary


# ---------------------------------------------------------------------------
# CUDA VRAM Batch-Size Auto-Tuner (AGENTS.md ~80% / 85% ceiling contract)
# ---------------------------------------------------------------------------

def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', ())
    return bool((oom_cls and isinstance(exc, oom_cls)) or 'out of memory' in str(exc).lower())


def _train_probe_t(micro_batch: int, global_batch: int) -> float:
    mb = max(1, int(micro_batch))
    gb = max(mb, int(global_batch))
    if mb >= gb:
        return min(1.0, 0.5 + 0.5 / mb + 0.02)
    return min(1.0, 0.5 + 5.0 * math.sqrt((1.0 - mb / gb) / (12.0 * mb)) + 0.02)


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, max(1, int(n)) + 1) if n % d == 0]


def _measure_cuda_peak(model: nn.Module, device: torch.device, fn: Callable[[], None]) -> tuple[int, int] | None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        fn()
        torch.cuda.synchronize(device)
        return (
            int(torch.cuda.max_memory_allocated(device)),
            int(torch.cuda.max_memory_reserved(device)),
        )
    except RuntimeError as exc:
        if not _is_cuda_oom(exc):
            raise
        return None
    finally:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def _pick_largest_cuda_batch(
    cands: Sequence[int],
    probe_fn: Callable[[int], tuple[int, int] | None],
    *,
    extra_bytes: int,
    total_bytes: int,
    target_bytes: int,
) -> tuple[int, float, list[dict[str, Any]]]:
    best_b = cands[0]
    best_pct = 0.0
    rows: list[dict[str, Any]] = []
    for b in cands:
        pair = probe_fn(b)
        if pair is None:
            rows.append({'batch_size': int(b), 'oom': True, 'vram_pct': None, 'fits': False})
            break
        peak = max(pair) + extra_bytes
        pct = round(100.0 * peak / max(total_bytes, 1), 1)
        fits = peak <= target_bytes
        rows.append({
            'batch_size': int(b),
            'oom': False,
            'peak_alloc_mib': round(pair[0] / (1024 ** 2), 1),
            'peak_reserved_mib': round(pair[1] / (1024 ** 2), 1),
            'est_total_mib': round(peak / (1024 ** 2), 1),
            'vram_pct': pct,
            'fits': fits,
        })
        if fits:
            best_b, best_pct = int(b), pct
        else:
            break
    return best_b, best_pct, rows


def _run_legality_peak_step(
    arm: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    b: int,
    *,
    device: torch.device,
    use_amp_bf16: bool,
) -> None:
    model.eval()
    with torch.no_grad():
        t = torch.ones((2 * b,), device=device, dtype=torch.float32)
        w = torch.full((2 * b,), 0.53, device=device, dtype=torch.float32)
        if arm == 'net84_atomic_shuffled_moves':
            assert isinstance(model, bmodels.Net84Atomic6Head)
            x = torch.zeros((2 * b, bdata.ATOMIC_SEQ_LEN), dtype=torch.long, device=device)
            with _amp_ctx(device, use_amp_bf16):
                lg = model(x, t, w)
            _ = [F.log_softmax(v.float(), dim=-1) for v in lg.values()]
            return
        assert isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead))
        x = torch.full((2 * b, encoder.seq_len), encoder.mask_id, dtype=torch.long, device=device)
        with _amp_ctx(device, use_amp_bf16):
            h = model.forward_hidden(x, t, w)
            lg_c = F.linear(h[:b], model.lm_head.weight, model.lm_head.bias)
            lg_u = F.linear(h[b:], model.lm_head.weight, model.lm_head.bias)
        del h
        lp_c = F.log_softmax(lg_c.float(), dim=-1)
        del lg_c
        lp_u = F.log_softmax(lg_u.float(), dim=-1)
        del lg_u
        guided = lp_u.add_(lp_c.sub_(lp_u), alpha=2.0)
        del lp_c
        guided[..., int(encoder.mask_id)] = -math.inf
        drawn = _gumbel_argmax_rows(guided, 1.0, list(range(b)), 0)
        probs = torch.softmax(guided, dim=-1)
        _ = probs.gather(-1, drawn.unsqueeze(-1))


def autotune_cuda_batches(
    arm: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    sample_rows: np.ndarray,
    sample_w: np.ndarray,
    *,
    device: torch.device,
    global_batch: int,
    legality_teams: int,
    target_vram_frac: float = DEFAULT_TARGET_VRAM_FRAC,
    use_amp_bf16: bool = True,
) -> dict[str, Any]:
    """Probe exact peak CUDA VRAM on the assigned GPU to target ~80% (ceiling `target_vram_frac`)."""
    if device.type != 'cuda':
        return {'skipped': True, 'reason': f'device is {device.type}, not cuda'}

    total_bytes = int(torch.cuda.get_device_properties(device).total_memory)
    target_bytes = int(total_bytes * float(target_vram_frac))
    gpu_name = torch.cuda.get_device_name(device)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    overhead_bytes = 4 * param_bytes

    def _tile_rows(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        reps = math.ceil(n / len(sample_rows))
        rx = np.tile(sample_rows, (reps, 1))[:n]
        rw = np.tile(sample_w, reps)[:n]
        return encoder.encode_rows(rx), torch.from_numpy(rw.astype(np.float32))

    def _probe_train(b: int) -> tuple[int, int] | None:
        xb_cpu, wb_cpu = _tile_rows(b)
        t_val = _train_probe_t(b, global_batch)

        def _run() -> None:
            model.train()
            out = compute_arm_loss(
                arm, model, xb_cpu.to(device), wb_cpu.to(device),
                torch.full((b,), t_val, device=device, dtype=torch.float32),
                torch.rand((b, encoder.seq_len), device=device, dtype=torch.float32),
                mask_id=encoder.mask_id, eos_id=encoder.eos_id, use_amp_bf16=use_amp_bf16,
            )
            out.loss.backward()

        return _measure_cuda_peak(model, device, _run)

    def _probe_val(b: int) -> tuple[int, int] | None:
        xb_cpu, wb_cpu = _tile_rows(b)

        def _run() -> None:
            model.eval()
            with torch.no_grad():
                compute_arm_loss(
                    arm, model, xb_cpu.to(device), wb_cpu.to(device),
                    torch.full((b,), 0.9375, device=device, dtype=torch.float32),
                    torch.rand((b, encoder.seq_len), device=device, dtype=torch.float32),
                    mask_id=encoder.mask_id, eos_id=encoder.eos_id, use_amp_bf16=use_amp_bf16,
                )

        return _measure_cuda_peak(model, device, _run)

    def _probe_leg(b: int) -> tuple[int, int] | None:
        return _measure_cuda_peak(
            model, device,
            lambda: _run_legality_peak_step(arm, model, encoder, b, device=device, use_amp_bf16=use_amp_bf16),
        )

    micro_cands = [d for d in _divisors(global_batch) if d >= min(16, global_batch)]
    val_cands = [b for b in _EVAL_BATCH_LADDER if b <= 512]
    leg_cands = sorted({b for b in _EVAL_BATCH_LADDER if b <= legality_teams} | {legality_teams})
    pick_kw = {'extra_bytes': overhead_bytes, 'total_bytes': total_bytes, 'target_bytes': target_bytes}
    micro_b, micro_pct, micro_rows = _pick_largest_cuda_batch(micro_cands, _probe_train, **pick_kw)
    val_b, val_pct, val_rows = _pick_largest_cuda_batch(val_cands, _probe_val, **pick_kw)
    leg_b, leg_pct, leg_rows = _pick_largest_cuda_batch(leg_cands, _probe_leg, **pick_kw)

    return {
        'passed': True,
        'gpu_name': gpu_name,
        'total_vram_mib': round(total_bytes / (1024 ** 2), 1),
        'target_vram_frac': float(target_vram_frac),
        'global_batch': int(global_batch),
        'micro_batch': int(micro_b),
        'micro_batch_vram_pct': micro_pct,
        'val_batch': int(val_b),
        'val_batch_vram_pct': val_pct,
        'legality_batch': int(leg_b),
        'legality_batch_vram_pct': leg_pct,
        'probes': {
            'micro_batch': micro_rows,
            'val_batch': val_rows,
            'legality_batch': leg_rows,
        },
    }


# ---------------------------------------------------------------------------
# Preflight & Eye-Read Smoke Decode Audit (build-experiment Step 2 + AGENTS.md)
# ---------------------------------------------------------------------------

def _probe_round_trip(
    train_x: np.ndarray,
    encoder: ArmDataEncoder,
    vocab: dict[str, Any],
    tokenizer: Any,
    validator: Any,
    regmb_names: dict[str, frozenset[str]],
) -> dict[str, Any]:
    f_moves = train_x[:, :48].reshape(-1, 6, 8)[:, :, 3:7]
    empty_idx = np.flatnonzero((f_moves == encoder.empty_move_id).any((1, 2)))[:5]
    rt_idx = np.unique(np.concatenate([np.arange(15), empty_idx]))[:20]
    rt_ok = 0
    rt_errors: list[str] = []
    for idx in rt_idx:
        row = train_x[int(idx)]
        if encoder.bpe_batcher is not None:
            ids = encoder.bpe_batcher.encode_row(row)
            full_ids = tokenizer(bdata.format_compact_team(row, vocab), add_special_tokens=False)['input_ids']
            if ids != full_ids:
                rt_errors.append(f'row {idx}: fast BPE encode != full tokenizer')
                continue
            padded = ids + [encoder.bpe_batcher.eos_id] * (encoder.seq_len - len(ids))
            dec = encoder.bpe_batcher.decode_ids(padded)
            verdict = bdata.judge_compact_team(
                dec, validator, regmb_names=regmb_names, eos_token=encoder.bpe_batcher.eos_token
            )
        elif encoder.union_codec is not None:
            u = encoder.union_codec.encode_rows(row[None, :])[0].tolist()
            team, err = encoder.union_codec.decode_row_to_team_or_error(u)
            verdict = bdata.judge_parsed_team(team, parse_error=err, validate=validator, regmb_names=regmb_names)
        else:
            verdict = bdata.judge_atomic_row(row, vocab, validator, regmb_names=regmb_names)
        if verdict['legal']:
            rt_ok += 1
        else:
            rt_errors.append(f"row {idx}: {verdict['failed']} {verdict['reasons']}")
    return {
        'passed': rt_ok == len(rt_idx) and not rt_errors,
        'tested': len(rt_idx),
        'legal': rt_ok,
        'errors': rt_errors[:5],
    }


def _probe_training_smoke_and_decodes(
    cfg: RunConfig,
    model: nn.Module,
    encoder: ArmDataEncoder,
    train_x: np.ndarray,
    train_w: np.ndarray,
    validator: Any,
    regmb_names: dict[str, frozenset[str]],
    *,
    device: torch.device,
    use_amp: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    smoke_model = copy.deepcopy(model).to(device)
    smoke_opt, _ = _make_adamw(list(smoke_model.parameters()), lr=1e-3, wd=0.0, device=device)
    xb_ov = encoder.encode_rows(train_x[:8]).to(device)
    wb_ov = torch.from_numpy(train_w[:8].astype(np.float32)).to(device)
    tb_ov = torch.full((8,), 0.5, device=device)
    ub_ov = torch.zeros((8, encoder.seq_len), device=device)
    smoke_model.eval()
    with torch.no_grad():
        init_out = compute_arm_loss(
            cfg.arm, smoke_model, xb_ov, wb_ov, tb_ov, ub_ov,
            mask_id=encoder.mask_id, eos_id=encoder.eos_id, use_amp_bf16=False,
        )
        init_ce = init_out.unweighted_ce_sum / float(max(init_out.masked_count, 1))
    smoke_model.train()
    for _ in range(40):
        smoke_opt.zero_grad(set_to_none=True)
        out_ov = compute_arm_loss(
            cfg.arm, smoke_model, xb_ov, wb_ov, tb_ov, ub_ov,
            mask_id=encoder.mask_id, eos_id=encoder.eos_id, use_amp_bf16=use_amp,
        )
        out_ov.loss.backward()
        nn.utils.clip_grad_norm_(smoke_model.parameters(), 1.0)
        smoke_opt.step()
    smoke_model.eval()
    with torch.no_grad():
        final_out = compute_arm_loss(
            cfg.arm, smoke_model, xb_ov, wb_ov, tb_ov, ub_ov,
            mask_id=encoder.mask_id, eos_id=encoder.eos_id, use_amp_bf16=False,
        )
        final_ce = final_out.unweighted_ce_sum / float(max(final_out.masked_count, 1))
        x_c = encoder.encode_rows(train_x[:2]).to(device)
        t_c = torch.full((2,), 0.5, device=device)
        cond_diff = float((
            smoke_model.forward_hidden(x_c, t_c, torch.full((2,), 0.1, device=device))
            - smoke_model.forward_hidden(x_c, t_c, torch.full((2,), 0.9, device=device))
        ).abs().max().item())
    expected_ln = (
        math.log(bdata.ETTIN_VOCAB_ROWS) if cfg.arm == 'net84_bpe50k_endpad_shuffled'
        else math.log(encoder.union_codec.vocab_size) if encoder.union_codec is not None
        else None
    )
    smoke_probe = {
        'passed': bool(math.isfinite(init_ce) and math.isfinite(final_ce) and final_ce < init_ce * 0.7),
        'init_unweighted_ce': round(init_ce, 4),
        'expected_init_ln_vocab': round(expected_ln, 4) if expected_ln is not None else None,
        'after_40_steps_ce': round(final_ce, 4),
    }
    cond_probe = {'passed': cond_diff > 1e-4, 'max_hidden_diff_w01_vs_w09': round(cond_diff, 6)}
    sample_previews: list[dict[str, Any]] = []
    for idx, (ask_v, g_v) in enumerate(((0.33, 2.0), (0.53, 2.0), (None, 1.0))):
        leg = evaluate_legality_mode(
            cfg.arm, smoke_model, encoder, validator,
            device=device, n_teams=1, ask=ask_v, guidance=g_v,
            seed=cfg.legality_seed + idx, batch_size=1,
            regmb_names=regmb_names, known_train_keys=None,
            use_amp_bf16=use_amp, keep_samples=1,
        )
        sample_previews.extend(leg.get('sample_previews') or [])
    del smoke_model, smoke_opt
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return smoke_probe, cond_probe, sample_previews


def run_preflight(cfg: RunConfig) -> dict[str, Any]:
    """Run all `build-experiment` probes + eye-read smoke decodes + optional CUDA VRAM autotune."""
    device = resolve_device(cfg.device)
    use_amp = resolve_amp_bf16(cfg.amp_bf16, device)
    vocab = edata.load_regmb_vocab()
    regmb_names = ipg.vocabulary()
    data = edata.load_214k_npz(Path(cfg.table_path), exclude_nats_heldout=True)
    train_x, train_w = data['train_x'], data['train_w']
    val_x, val_w = data['val_x'], data['val_w']
    nats_rows, nats_sha = edata.load_nats_check_1024()

    tokenizer = load_ettin_tokenizer() if cfg.arm == 'net84_bpe50k_endpad_shuffled' else None
    encoder = ArmDataEncoder(cfg.arm, vocab, tokenizer=tokenizer, max_seq_len=cfg.max_seq_len)
    model, model_meta = bmodels.build_arm_model(
        cfg.arm, vocab=vocab, max_seq_len=encoder.seq_len, seed=cfg.seed
    )
    model = model.to(device)

    probes: dict[str, Any] = {}
    tr_keys = {edata.canonical_team_key_84(r) for r in train_x}
    va_keys = {edata.canonical_team_key_84(r) for r in val_x}
    nt_keys = {edata.canonical_team_key_84(r) for r in nats_rows}
    probes['separation'] = {
        'passed': len(tr_keys & va_keys) == 0 and len(va_keys & nt_keys) == 0 and len(tr_keys & nt_keys) == 0,
        'train_val_overlap': len(tr_keys & va_keys),
        'val_nats_overlap': len(va_keys & nt_keys),
        'train_nats_overlap': len(tr_keys & nt_keys),
        'n_train': len(train_x),
        'n_val_clean': len(val_x),
        'n_val_nats_excluded': int(data['n_val_nats_excluded']),
        'table_sha256': data['sha256'],
        'nats_sha256': nats_sha,
    }

    if encoder.bpe_batcher is not None:
        all_rows = np.concatenate([train_x, val_x, nats_rows], axis=0)
        la = encoder.bpe_batcher.length_audit(all_rows)
        probes['coverage'] = {
            'passed': la.exceeding_max_seq_len == 0,
            **asdict(la),
            'eos_token': encoder.bpe_batcher.eos_token,
            'eos_id': encoder.bpe_batcher.eos_id,
            'mask_id': encoder.bpe_batcher.mask_id,
            'vocab_rows': encoder.bpe_batcher.vocab_rows,
        }
    else:
        probes['coverage'] = {
            'passed': True,
            'seq_len': encoder.seq_len,
            'n_rows': len(train_x) + len(val_x),
            'dropped': 0,
        }

    validator = sv.Validator(showdown=cfg.showdown_dir)
    try:
        probes['round_trip'] = _probe_round_trip(train_x, encoder, vocab, tokenizer, validator, regmb_names)

        rng_ord = np.random.default_rng(20261204)
        tr_shuf = edata.shuffle_rows_84(
            train_x[:2048], rng_ord,
            empty_move_id=encoder.empty_move_id,
            shuffle_slots=cfg.shuffle_slots,
            shuffle_moves=cfg.shuffle_moves,
        )
        va_shuf = edata.deterministic_shuffle_rows_84(
            val_x[:2048], range(min(2048, len(val_x))),
            empty_move_id=encoder.empty_move_id,
            shuffle_slots=cfg.val_shuffle_slots,
            shuffle_moves=cfg.shuffle_moves,
        )
        probes['ordering_bias_check'] = {
            'passed': True,
            'train': edata.assert_no_ordering_bias(tr_shuf, vocab),
            'val': edata.assert_no_ordering_bias(va_shuf, vocab),
        }

        if isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead)):
            tied_ok = model.verify_tied()
            xb_s = encoder.encode_rows(train_x[:4]).to(device)
            wb_s = torch.from_numpy(train_w[:4].astype(np.float32)).to(device)
            tb_s = torch.full((4,), 0.5, device=device)
            mask_s = torch.rand((4, encoder.seq_len), device=device) < 0.5
            x_in_s = torch.where(mask_s, torch.full_like(xb_s, encoder.mask_id), xb_s)
            model.eval()
            with torch.no_grad():
                sp_lg = model.sparse_logits(x_in_s, tb_s, wb_s, mask_s).float()
                dn_lg = model(x_in_s, tb_s, wb_s)[mask_s].float()
                sp_diff = float((sp_lg - dn_lg).abs().max().item())
            probes['sparse_head_parity'] = {
                'passed': bool(tied_ok and sp_diff < 1e-4),
                'tied_weights': bool(tied_ok),
                'max_abs_diff': sp_diff,
            }
        else:
            probes['sparse_head_parity'] = {'passed': True, 'skipped': True, 'reason': '6-head atomic model'}

        v_b8 = evaluate_val_loss(
            cfg.arm, model, encoder, val_x[:32], val_w[:32],
            device=device, val_batch=8, strata_t=cfg.val_strata_t[:2], use_amp_bf16=False,
        )['val_loss']
        v_b16 = evaluate_val_loss(
            cfg.arm, model, encoder, val_x[:32], val_w[:32],
            device=device, val_batch=16, strata_t=cfg.val_strata_t[:2], use_amp_bf16=False,
        )['val_loss']
        probes['val_batch_invariance'] = {
            'passed': abs(v_b8 - v_b16) < 1e-5,
            'val_b8': v_b8,
            'val_b16': v_b16,
            'abs_diff': abs(v_b8 - v_b16),
        }

        probes['training_smoke'], probes['condition'], sample_previews = _probe_training_smoke_and_decodes(
            cfg, model, encoder, train_x, train_w, validator, regmb_names, device=device, use_amp=use_amp,
        )
        rec_batches = autotune_cuda_batches(
            cfg.arm, model, encoder, train_x[:64], train_w[:64],
            device=device, global_batch=cfg.global_batch,
            legality_teams=cfg.legality_teams,
            target_vram_frac=cfg.target_vram_frac,
            use_amp_bf16=use_amp,
        )
    finally:
        validator.close()

    all_passed = all(bool(p.get('passed')) for p in probes.values())
    receipt = {
        'arm': cfg.arm,
        'reader_name': cfg.effective_reader_name(),
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'amp_bf16': use_amp,
        'model_meta': model_meta,
        'passed': all_passed,
        'probes': probes,
        'sample_previews': sample_previews,
        'recommended_batches': rec_batches,
    }
    if cfg.out_dir:
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f'preflight_{cfg.arm}.json'
        out_file.write_text(json.dumps(receipt, indent=2) + '\n')
        print(f'[preflight] wrote {out_file} (passed={all_passed})', flush=True)
    return receipt


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, default=float) + '\n')
    tmp.replace(path)


def _save_model_checkpoint(path: Path, model: nn.Module, *, arm: str, epoch: int, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save({
        'arm': arm,
        'epoch': int(epoch),
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'meta': meta,
    }, tmp)
    tmp.replace(path)


@dataclass
class TrainState:
    """Mutable training progress state spanning single-phase or two-phase WSD cooldown runs."""

    phase: str = 'trunk'
    global_epoch: int = 0
    trunk_epoch: int = 0
    cooldown_epoch: int = 0
    step: int = 0
    cooldown_step: int = 0
    trunk_stop_reason: str | None = None
    trunk_stopped_epoch: int | None = None
    trunk_best_epoch: int | None = None
    trunk_best_val_loss: float | None = None
    overall_best_val_loss: float = math.inf
    overall_best_epoch: int | None = None
    curves: list[dict[str, Any]] = field(default_factory=list)
    prior_minutes: float = 0.0
    wandb_run_id: str | None = None


def _save_trunk_best_state(
    path: Path,
    *,
    arm: str,
    epoch: int,
    step: int,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    """Atomically snapshot raw model, EMA model, and AdamW moments at the best trunk epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save({
        'arm': arm,
        'epoch': int(epoch),
        'step': int(step),
        'model_sd': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'ema_sd': {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        'opt_sd': optimizer.state_dict(),
    }, tmp)
    tmp.replace(path)


def _save_resume_state(
    path: Path,
    *,
    arm: str,
    state: TrainState,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    selection: TrainingSelection,
    cooldown_selection: TrainingSelection,
    provenance: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save({
        'arm': arm,
        'phase': state.phase,
        'epoch': int(state.global_epoch),
        'trunk_epoch': int(state.trunk_epoch),
        'cooldown_epoch': int(state.cooldown_epoch),
        'step': int(state.step),
        'cooldown_step': int(state.cooldown_step),
        'trunk_stop_reason': state.trunk_stop_reason,
        'trunk_stopped_epoch': state.trunk_stopped_epoch,
        'trunk_best_epoch': state.trunk_best_epoch,
        'trunk_best_val_loss': state.trunk_best_val_loss,
        'model_sd': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'ema_sd': {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        'opt_sd': optimizer.state_dict(),
        'stopper': selection.stopper.state_dict(),
        'selection_state': selection.state_dict(),
        'cooldown_selection_state': cooldown_selection.state_dict(),
        'provenance': provenance,
        'curves': state.curves,
        'prior_minutes': float(state.prior_minutes),
        'wandb_run_id': state.wandb_run_id,
    }, tmp)
    tmp.replace(path)


def _wandb_epoch_payload(entry: dict[str, Any]) -> dict[str, Any]:
    """Build flat W&B metric dict mirroring guided + unguided curves and rule_shares."""
    out = wandb_track.epoch_metrics(
        entry,
        lr=entry.get('lr'),
        step=entry.get('step'),
        grad_norm=entry.get('grad_norm'),
        best_val_loss=entry.get('best_val_loss'),
    )
    if 'phase' in entry:
        out['phase_is_cooldown'] = 1.0 if entry['phase'] == 'cooldown' else 0.0
    if 'cooldown_epoch' in entry:
        out['cooldown_epoch'] = float(entry['cooldown_epoch'])
    if 'beta2' in entry:
        out['adam_beta2'] = float(entry['beta2'])
    ung = entry.get('unguided')
    if isinstance(ung, dict):
        for key, val in ung.items():
            if key == 'rule_shares' and isinstance(val, dict):
                for rule, share in val.items():
                    if isinstance(share, (int, float)) and not isinstance(share, bool) and math.isfinite(share):
                        out[f'unguided_rule_shares/{rule}'] = float(share)
            elif isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                out[f'unguided/{key}'] = float(val)
    return out


def _print_epoch_line(arm: str, entry: dict[str, Any]) -> None:
    ung = entry.get('unguided') or {}
    g_leg = 100.0 * (1.0 - float(entry.get('illegal_share', 1.0)))
    u_leg = 100.0 * (1.0 - float(ung.get('illegal_share', 1.0)))
    phase_tag = ''
    if entry.get('phase') == 'cooldown':
        phase_tag = f" [CD {entry.get('cooldown_epoch', 0):02d}]"
    novel_tag = ''
    if entry.get('distinct_novel_lineups_legal') is not None:
        g_nov = int(entry.get('distinct_novel_lineups_legal', 0))
        u_nov = int(ung.get('distinct_novel_lineups_legal', 0))
        novel_tag = f" | novLu(g2/g1)={g_nov}/{u_nov}"
    extra = ''
    if 'val_content_ce' in entry:
        extra = f" | val_cCE={entry['val_content_ce']:.4f} val_eosCE={entry['val_eos_ce']:.4f} eosPos={entry.get('mean_first_eos_pos', 0.0):.1f}"
    vram = f" | vram={entry['cuda_vram_pct']:.1f}%" if 'cuda_vram_pct' in entry else ''
    print(
        f"[{arm}]{phase_tag} ep {entry['epoch']:02d} (lr={entry.get('lr', 0.0):.2e}) | tr={entry['train_loss']:.4f} val={entry['val_loss']:.4f} "
        f"| legal(g2/g1)={g_leg:.1f}%/{u_leg:.1f}% | effSp(g2/g1)={entry.get('effective_species', 0.0):.1f}/{ung.get('effective_species', 0.0):.1f}"
        f"{novel_tag} | copy={100.0 * float(entry.get('copied_share', 0.0)):.1f}%{extra}{vram} | {entry['minutes']:.1f}m",
        flush=True,
    )


def _resolve_train_batches(
    cfg: RunConfig,
    run_name: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    train_x: np.ndarray,
    train_w: np.ndarray,
    *,
    device: torch.device,
    use_amp: bool,
) -> tuple[RunConfig, dict[str, Any] | None]:
    vram_autotune: dict[str, Any] | None = None
    micro_batch, val_batch, legality_batch = int(cfg.micro_batch), int(cfg.val_batch), int(cfg.legality_batch)
    if cfg.vram_receipt_path and Path(cfg.vram_receipt_path).exists():
        raw_rcpt = json.loads(Path(cfg.vram_receipt_path).read_text())
        vram_autotune = raw_rcpt.get('recommended_batches') or raw_rcpt
    if cfg.auto_batch and device.type == 'cuda':
        vram_autotune = autotune_cuda_batches(
            cfg.arm, model, encoder, train_x[:64], train_w[:64],
            device=device, global_batch=cfg.global_batch,
            legality_teams=cfg.legality_teams,
            target_vram_frac=cfg.target_vram_frac,
            use_amp_bf16=use_amp,
        )
        micro_batch = int(vram_autotune['micro_batch'])
        val_batch = int(vram_autotune['val_batch'])
        legality_batch = int(vram_autotune['legality_batch'])
        print(
            f'[{run_name}] CUDA auto-batch ({vram_autotune["gpu_name"]}): '
            f'micro={micro_batch} ({vram_autotune["micro_batch_vram_pct"]}%), '
            f'val={val_batch} ({vram_autotune["val_batch_vram_pct"]}%), '
            f'legality={legality_batch} ({vram_autotune["legality_batch_vram_pct"]}%)',
            flush=True,
        )
    if cfg.global_batch % micro_batch != 0:
        raise ValueError(f'micro_batch={micro_batch} must divide global_batch={cfg.global_batch}')
    return replace(cfg, micro_batch=micro_batch, val_batch=val_batch, legality_batch=legality_batch), vram_autotune


def _maybe_init_from_checkpoint(cfg: RunConfig, model: nn.Module, ema_model: nn.Module) -> None:
    if not cfg.init_from_checkpoint:
        return
    ck = ckpt_io.load_checkpoint(Path(cfg.init_from_checkpoint), map_location='cpu')
    sd = ck.get('state_dict') or ck.get('model_state_dict')
    if not isinstance(sd, dict):
        raise ValueError(f'Checkpoint {cfg.init_from_checkpoint} lacks state_dict')
    model.load_state_dict(sd, strict=True)
    ema_model.load_state_dict(sd, strict=True)
    _retie_single_head_if_needed(model)
    _retie_single_head_if_needed(ema_model)


def _resume_provenance(cfg: RunConfig) -> dict[str, Any]:
    prov: dict[str, Any] = {
        'arm': cfg.arm,
        'best_metric': cfg.best_metric,
        'stop_metric': cfg.stop_metric,
    }
    if cfg.best_metric in ILLEGAL_SHARE_METRICS:
        prov['legality_teams'] = int(cfg.legality_teams)
        prov['legality_seed'] = int(cfg.legality_seed)
    return prov


def _verify_resume_provenance(saved: Any, expected: dict[str, Any], resume_path: Path) -> None:
    if not isinstance(saved, dict):
        legacy = {'best_metric': 'val_loss', 'stop_metric': 'val_loss'}
        mismatches = [
            f'{k}: legacy={legacy[k]!r} vs current={expected[k]!r}'
            for k in legacy
            if expected.get(k) != legacy[k]
        ]
        if mismatches:
            raise ValueError(f'Legacy resume checkpoint {resume_path} metric mismatch: ' + '; '.join(mismatches))
        return
    mismatches = [
        f'{k}: saved={saved.get(k)!r} vs current={expected.get(k)!r}'
        for k in expected
        if saved.get(k) != expected.get(k)
    ]
    if mismatches:
        raise ValueError(f'Resume checkpoint {resume_path} provenance mismatch: ' + '; '.join(mismatches))


def _maybe_load_resume(
    cfg: RunConfig,
    run_name: str,
    resume_path: Path,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    selection: TrainingSelection,
    cooldown_selection: TrainingSelection,
) -> TrainState:
    if not (cfg.resume and resume_path.exists()):
        _maybe_init_from_checkpoint(cfg, model, ema_model)
        return TrainState()
    st = ckpt_io.load_checkpoint(resume_path, map_location='cpu')
    _verify_resume_provenance(st.get('provenance'), _resume_provenance(cfg), resume_path)
    model.load_state_dict(st['model_sd'])
    ema_model.load_state_dict(st['ema_sd'])
    _retie_single_head_if_needed(model)
    _retie_single_head_if_needed(ema_model)
    optimizer.load_state_dict(st['opt_sd'])
    if isinstance(st.get('selection_state'), dict):
        selection.load_state_dict(st['selection_state'])
    elif isinstance(st.get('stopper'), dict):
        selection.load_legacy_stopper_state(st['stopper'])
    if isinstance(st.get('cooldown_selection_state'), dict):
        cooldown_selection.load_state_dict(st['cooldown_selection_state'])
    phase = str(st.get('phase', 'trunk'))
    _set_optimizer_beta2(optimizer, cfg.cooldown_beta2 if phase == 'cooldown' else cfg.adam_beta2)
    sel_sum = selection.summary()
    state = TrainState(
        phase=phase,
        global_epoch=int(st['epoch']),
        trunk_epoch=int(st.get('trunk_epoch', st['epoch'])),
        cooldown_epoch=int(st.get('cooldown_epoch', 0)),
        step=int(st['step']),
        cooldown_step=int(st.get('cooldown_step', 0)),
        trunk_stop_reason=st.get('trunk_stop_reason'),
        trunk_stopped_epoch=st.get('trunk_stopped_epoch'),
        trunk_best_epoch=st.get('trunk_best_epoch', sel_sum['best_epoch']),
        trunk_best_val_loss=st.get('trunk_best_val_loss', sel_sum['best_val_loss']),
        curves=list(st.get('curves') or []),
        prior_minutes=float(st.get('prior_minutes', 0.0)),
        wandb_run_id=st.get('wandb_run_id'),
    )
    print(
        f'[{run_name}] resumed from {resume_path} at epoch {state.global_epoch} '
        f'(phase={state.phase}, cd_ep={state.cooldown_epoch}, step={state.step}, '
        f'best_ep={sel_sum["best_epoch"]}, best_val_ep={sel_sum["best_val_loss_epoch"]})',
        flush=True,
    )
    return state


def _enter_cooldown_phase(
    cfg: RunConfig,
    run_name: str,
    state: TrainState,
    trunk_best_state_path: Path,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    trunk_stop_reason: str,
) -> None:
    """Restore best trunk weights + AdamW state, raise beta2, and switch into WSD 1-sqrt cooldown."""
    if not trunk_best_state_path.exists():
        raise FileNotFoundError(f'Missing best trunk state checkpoint for cooldown: {trunk_best_state_path}')
    st = ckpt_io.load_checkpoint(trunk_best_state_path, map_location='cpu')
    model.load_state_dict(st['model_sd'])
    ema_model.load_state_dict(st['ema_sd'])
    _retie_single_head_if_needed(model)
    _retie_single_head_if_needed(ema_model)
    optimizer.load_state_dict(st['opt_sd'])
    _set_optimizer_beta2(optimizer, cfg.cooldown_beta2)

    state.trunk_stop_reason = trunk_stop_reason
    state.trunk_stopped_epoch = int(state.trunk_epoch)
    state.trunk_best_epoch = int(st['epoch'])
    state.step = int(st['step'])
    state.phase = 'cooldown'
    state.cooldown_epoch = 0
    state.cooldown_step = 0
    print(
        f'[{run_name}] trunk finished ({trunk_stop_reason} at ep {state.trunk_stopped_epoch}); '
        f'entering {cfg.cooldown_epochs}-epoch WSD 1-sqrt cooldown (beta2={cfg.cooldown_beta2}, '
        f'lr={cfg.peak_lr:.1e}->{cfg.cooldown_min_lr:.1e}) from best trunk ep {state.trunk_best_epoch}',
        flush=True,
    )


def _build_phase_schedules(
    cfg: RunConfig,
    steps_per_epoch: int,
) -> tuple[Callable[[int], float], Callable[[int], float] | None, int, int]:
    trunk_total_steps = steps_per_epoch * cfg.epochs
    trunk_warmup = min(cfg.warmup_steps, max(1, trunk_total_steps // 10)) if cfg.warmup_steps > 0 else 0
    trunk_lr_at = lr_sched.make_lr_at(
        cfg.lr_schedule,
        peak_lr=cfg.peak_lr,
        total_steps=trunk_total_steps,
        warmup_steps=trunk_warmup,
        min_lr=cfg.min_lr,
    )
    if cfg.cooldown_epochs <= 0:
        return trunk_lr_at, None, trunk_total_steps, 0
    cd_total_steps = steps_per_epoch * cfg.cooldown_epochs
    cd_warmup = min(cfg.cooldown_warmup_steps, max(1, cd_total_steps // 10)) if cfg.cooldown_warmup_steps > 0 else 0
    cd_lr_at = lr_sched.make_lr_at(
        'wsd_sqrt',
        peak_lr=cfg.peak_lr,
        total_steps=cd_total_steps,
        warmup_steps=cd_warmup,
        min_lr=cfg.cooldown_min_lr,
    )
    return trunk_lr_at, cd_lr_at, trunk_total_steps, cd_total_steps


def _train_one_epoch(
    cfg: RunConfig,
    epoch: int,
    step: int,
    model: nn.Module,
    encoder: ArmDataEncoder,
    train_x: np.ndarray,
    train_w: np.ndarray,
    optimizer: torch.optim.Optimizer,
    lr_at: Callable[[int], float],
    net_params: list[nn.Parameter],
    ema_params: list[nn.Parameter],
    *,
    device: torch.device,
    use_amp: bool,
    lr_step: int | None = None,
) -> tuple[int, int, float, float]:
    model.train()
    np_rng = np.random.default_rng(int(cfg.seed) * 100_003 + epoch * 997)
    th_gen = torch.Generator().manual_seed(int(cfg.seed) * 100_003 + epoch * 997 + 1)
    torch.manual_seed(int(cfg.seed) * 100_003 + epoch * 997 + 2)

    perm_order = np_rng.permutation(len(train_x))
    epoch_loss_sum = 0.0
    epoch_gnorm_sum = 0.0
    epoch_steps = 0
    cur_lr_step = step if lr_step is None else int(lr_step)

    for g_start in range(0, len(train_x), cfg.global_batch):
        g_idx = perm_order[g_start:g_start + cfg.global_batch]
        g_bsz = len(g_idx)
        g_rows = edata.shuffle_rows_84(
            train_x[g_idx], np_rng,
            empty_move_id=encoder.empty_move_id,
            shuffle_slots=cfg.shuffle_slots,
            shuffle_moves=cfg.shuffle_moves,
        )
        g_tokens = encoder.encode_rows(g_rows)
        g_w = prepare_noisy_asks(
            train_w[g_idx], label_noise=cfg.label_noise, ask_dropout=cfg.ask_dropout, rng=np_rng,
        )
        g_t = antithetic_t(g_bsz, generator=th_gen)
        g_u = torch.rand((g_bsz, encoder.seq_len), generator=th_gen, dtype=torch.float32)

        cur_lr = lr_at(cur_lr_step)
        for pg in optimizer.param_groups:
            pg['lr'] = cur_lr
        optimizer.zero_grad(set_to_none=True)

        step_loss_val = 0.0
        for m_start in range(0, g_bsz, cfg.micro_batch):
            m_end = min(g_bsz, m_start + cfg.micro_batch)
            mb = m_end - m_start
            out = compute_arm_loss(
                cfg.arm, model,
                g_tokens[m_start:m_end].to(device=device, non_blocking=True),
                g_w[m_start:m_end].to(device=device, non_blocking=True),
                g_t[m_start:m_end].to(device=device, non_blocking=True),
                g_u[m_start:m_end].to(device=device, non_blocking=True),
                mask_id=encoder.mask_id, eos_id=encoder.eos_id, use_amp_bf16=use_amp,
            )
            scale = float(mb) / float(g_bsz)
            (out.loss * scale).backward()
            step_loss_val += float(out.loss.detach().item()) * scale

        gnorm = float(nn.utils.clip_grad_norm_(net_params, cfg.grad_clip).detach().float().item())
        optimizer.step()
        step += 1
        cur_lr_step += 1

        with torch.no_grad():
            alpha = 1.0 - min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
            torch._foreach_lerp_(ema_params, net_params, alpha)

        epoch_loss_sum += step_loss_val
        epoch_gnorm_sum += gnorm
        epoch_steps += 1

    denom = float(max(epoch_steps, 1))
    return step, cur_lr_step, epoch_loss_sum / denom, epoch_gnorm_sum / denom


def _build_result_doc(
    cfg: RunConfig,
    run_name: str,
    reader_name: str,
    run_config_dict: dict[str, Any],
    state: TrainState,
    selection: TrainingSelection,
    cooldown_selection: TrainingSelection,
    tracker: wandb_track.WandbTracker,
    *,
    status: str,
    stop_reason: str | None,
    minutes: float,
) -> dict[str, Any]:
    sel_sum = selection.summary()
    cd_sum = cooldown_selection.summary()
    doc: dict[str, Any] = {
        'arm': cfg.arm,
        'run_name': run_name,
        'reader_name': reader_name,
        'config': run_config_dict,
        'status': status,
        'phase': state.phase,
        'stop_reason': stop_reason,
        **sel_sum,
        'stopped_epoch': state.global_epoch,
        'trunk_stop_reason': state.trunk_stop_reason,
        'trunk_stopped_epoch': state.trunk_stopped_epoch,
        'trunk_best_epoch': state.trunk_best_epoch if state.trunk_best_epoch is not None else sel_sum['best_epoch'],
        'trunk_best_val_loss': state.trunk_best_val_loss if state.trunk_best_val_loss is not None else sel_sum['best_val_loss'],
        'cooldown_epochs_completed': state.cooldown_epoch,
        'cooldown_best_epoch': cd_sum['best_epoch'],
        'cooldown_best_val_loss': cd_sum['best_val_loss'],
        'minutes': minutes,
        'curves': state.curves,
    }
    if meta := tracker.metadata():
        doc['wandb'] = meta
    return doc


def _log_epoch_to_wandb(tracker: wandb_track.WandbTracker, entry: dict[str, Any], epoch: int) -> None:
    if not tracker.active:
        return
    try:
        tracker.run.log(_wandb_epoch_payload(entry), step=epoch)
    except Exception as exc:
        print(f'[wandb] epoch log warning: {exc}', file=sys.stderr, flush=True)


def _attach_cuda_peak_stats(entry: dict[str, Any], device: torch.device) -> None:
    if device.type != 'cuda':
        return
    total_b = int(torch.cuda.get_device_properties(device).total_memory)
    alloc_b = int(torch.cuda.max_memory_allocated(device))
    resv_b = int(torch.cuda.max_memory_reserved(device))
    entry['cuda_peak_alloc_mib'] = round(alloc_b / (1024 ** 2), 1)
    entry['cuda_peak_reserved_mib'] = round(resv_b / (1024 ** 2), 1)
    entry['cuda_vram_pct'] = round(100.0 * max(alloc_b, resv_b) / max(total_b, 1), 1)


@dataclass(frozen=True)
class _RunPaths:
    out_dir: Path
    resume_path: Path
    best_path: Path
    trunk_best_path: Path
    trunk_best_state_path: Path
    cooldown_best_path: Path
    cooldown_final_path: Path
    json_path: Path
    matched_dir: Path


def _make_run_paths(out_dir: Path, run_name: str) -> _RunPaths:
    return _RunPaths(
        out_dir=out_dir,
        resume_path=out_dir / f'{run_name}_resume.pt',
        best_path=out_dir / f'{run_name}.pt',
        trunk_best_path=out_dir / f'{run_name}_trunk_best.pt',
        trunk_best_state_path=out_dir / f'{run_name}_trunk_best_state.pt',
        cooldown_best_path=out_dir / f'{run_name}_cooldown_best.pt',
        cooldown_final_path=out_dir / f'{run_name}_cooldown_final.pt',
        json_path=out_dir / f'{run_name}.json',
        matched_dir=out_dir / 'matched_epochs',
    )


def _evaluate_epoch_metrics(
    cfg: RunConfig,
    ema_model: nn.Module,
    encoder: ArmDataEncoder,
    validator: Any,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    epoch: int,
    keep_samples: int = 0,
    device: torch.device,
    use_amp: bool,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    val_metrics = evaluate_val_loss(
        cfg.arm, ema_model, encoder, val_x, val_w,
        device=device, val_batch=cfg.val_batch, strata_t=cfg.val_strata_t,
        val_shuffle_slots=cfg.val_shuffle_slots, shuffle_moves=cfg.shuffle_moves, use_amp_bf16=use_amp,
    )
    leg_guided = evaluate_legality_mode(
        cfg.arm, ema_model, encoder, validator,
        device=device, n_teams=cfg.legality_teams,
        ask=cfg.legality_ask, guidance=cfg.legality_guidance,
        seed=cfg.legality_seed, batch_size=cfg.legality_batch,
        regmb_names=regmb_names, known_train_keys=known_train_keys,
        known_train_lineups=known_train_lineups,
        use_amp_bf16=use_amp, keep_samples=keep_samples if keep_samples > 0 else (2 if epoch in (1, 20, 33, 40, 80) else 0),
    )
    leg_unguided = evaluate_legality_mode(
        cfg.arm, ema_model, encoder, validator,
        device=device, n_teams=cfg.legality_teams,
        ask=None, guidance=1.0,
        seed=cfg.legality_seed + 10_000, batch_size=cfg.legality_batch,
        regmb_names=regmb_names, known_train_keys=known_train_keys,
        known_train_lineups=known_train_lineups,
        use_amp_bf16=use_amp, keep_samples=0,
    )
    return val_metrics, leg_guided, leg_unguided


def _observe_cooldown_overall(
    selection: TrainingSelection,
    epoch: int,
    entry: dict[str, Any],
    *,
    step: int,
) -> bool:
    """Update overall best checkpoint selector & min val_loss during cooldown without triggering trunk early stopping."""
    val_loss = float(entry['val_loss'])
    if math.isfinite(val_loss) and val_loss < selection.min_val_loss:
        selection.min_val_loss = val_loss
        selection.min_val_loss_epoch = int(epoch)
    sel_key = selection_key_from_entry(entry, selection.best_metric)
    return selection.selector.observe(epoch, sel_key, meta={'val_loss': val_loss, 'step': int(step)})


def _update_best_checkpoints(
    cfg: RunConfig,
    state: TrainState,
    paths: _RunPaths,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    selection: TrainingSelection,
    cooldown_selection: TrainingSelection,
    entry: dict[str, Any],
    train_loss: float,
    run_config_dict: dict[str, Any],
) -> tuple[bool, bool]:
    """Observe metrics on decoupled checkpoint selector + early stopper, save checkpoints, return `(trunk_stop_now, non_finite)`."""
    run_name = cfg.effective_run_name()
    if state.phase == 'trunk':
        decision = selection.observe_entry(state.trunk_epoch, entry, step=state.step, train_loss=train_loss)
        is_overall_best = decision.is_best
        trunk_stop_now = decision.should_stop
        non_finite = decision.non_finite
        ckpt_meta = {**run_config_dict, **selection.summary()}
        if decision.is_best:
            state.trunk_best_epoch = state.trunk_epoch
            state.trunk_best_val_loss = float(entry['val_loss'])
            if cfg.cooldown_epochs > 0:
                _save_model_checkpoint(paths.trunk_best_path, ema_model, arm=cfg.arm, epoch=state.trunk_epoch, meta=ckpt_meta)
                _save_trunk_best_state(
                    paths.trunk_best_state_path, arm=cfg.arm, epoch=state.trunk_epoch, step=state.step,
                    model=model, ema_model=ema_model, optimizer=optimizer,
                )
        if state.trunk_epoch in set(cfg.matched_epochs):
            _save_model_checkpoint(
                paths.matched_dir / f'{run_name}_ep{state.trunk_epoch:02d}.pt',
                ema_model, arm=cfg.arm, epoch=state.trunk_epoch, meta=ckpt_meta,
            )
    else:
        cd_decision = cooldown_selection.observe_entry(state.global_epoch, entry, step=state.step, train_loss=train_loss)
        non_finite = cd_decision.non_finite
        trunk_stop_now = False
        is_overall_best = False if non_finite else _observe_cooldown_overall(selection, state.global_epoch, entry, step=state.step)
        ckpt_meta = {**run_config_dict, **selection.summary()}
        if cd_decision.is_best:
            _save_model_checkpoint(paths.cooldown_best_path, ema_model, arm=cfg.arm, epoch=state.global_epoch, meta=ckpt_meta)
        if state.cooldown_epoch >= cfg.cooldown_epochs:
            _save_model_checkpoint(paths.cooldown_final_path, ema_model, arm=cfg.arm, epoch=state.global_epoch, meta=ckpt_meta)

    if is_overall_best:
        _save_model_checkpoint(paths.best_path, ema_model, arm=cfg.arm, epoch=state.global_epoch, meta=ckpt_meta)
    return trunk_stop_now, non_finite


def _decide_post_epoch_transition(
    cfg: RunConfig,
    run_name: str,
    state: TrainState,
    paths: _RunPaths,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    non_finite: bool,
    trunk_stop_now: bool,
) -> tuple[bool, str | None]:
    """Handle trunk->cooldown transition or termination; return `(done_now, stop_reason)`."""
    if non_finite:
        return True, 'non_finite_loss'
    if state.phase == 'trunk':
        trunk_done = trunk_stop_now or state.trunk_epoch >= cfg.epochs
        if trunk_done:
            trunk_reason = 'early_stopping' if trunk_stop_now else 'epoch_cap'
            if cfg.cooldown_epochs > 0:
                _enter_cooldown_phase(
                    cfg, run_name, state, paths.trunk_best_state_path,
                    model, ema_model, optimizer, trunk_stop_reason=trunk_reason,
                )
            else:
                state.trunk_stop_reason = trunk_reason
                state.trunk_stopped_epoch = state.trunk_epoch
                return True, trunk_reason
    elif state.cooldown_epoch >= cfg.cooldown_epochs:
        return True, 'wsd_cooldown_complete'

    if cfg.stop_after_epoch is not None and state.global_epoch >= int(cfg.stop_after_epoch):
        return True, 'stop_after_epoch'
    return False, None


def _run_training_loop(
    cfg: RunConfig,
    run_name: str,
    reader_name: str,
    paths: _RunPaths,
    state: TrainState,
    model: nn.Module,
    ema_model: nn.Module,
    encoder: ArmDataEncoder,
    optimizer: torch.optim.Optimizer,
    selection: TrainingSelection,
    cooldown_selection: TrainingSelection,
    tracker: wandb_track.WandbTracker,
    validator: Any,
    train_x: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_w: np.ndarray,
    *,
    run_config_dict: dict[str, Any],
    trunk_lr_at: Callable[[int], float],
    cd_lr_at: Callable[[int], float] | None,
    cd_total_steps: int,
    device: torch.device,
    use_amp: bool,
    regmb_names: dict[str, frozenset[str]],
    known_train_keys: set[tuple[tuple[Any, ...], ...]],
    known_train_lineups: set[tuple[str, ...]],
) -> str:
    net_params = list(model.parameters())
    ema_params = list(ema_model.parameters())
    prior_minutes_base = float(state.prior_minutes)
    t_start = time.perf_counter()
    stop_reason = 'epoch_cap'

    while True:
        if state.phase == 'trunk' and state.trunk_epoch >= cfg.epochs and cfg.cooldown_epochs <= 0:
            break
        if state.phase == 'cooldown' and state.cooldown_epoch >= cfg.cooldown_epochs:
            stop_reason = 'wsd_cooldown_complete'
            break
        if cfg.stop_after_epoch is not None and state.global_epoch >= int(cfg.stop_after_epoch):
            stop_reason = 'stop_after_epoch'
            break

        phase_now = state.phase
        state.global_epoch += 1
        if phase_now == 'trunk':
            state.trunk_epoch += 1
            active_lr_at = trunk_lr_at
            lr_step_in = state.step
            active_beta2 = cfg.adam_beta2
        else:
            assert cd_lr_at is not None
            state.cooldown_epoch += 1
            active_lr_at = cd_lr_at
            lr_step_in = state.cooldown_step
            active_beta2 = cfg.cooldown_beta2

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        state.step, lr_step_out, train_loss, grad_norm = _train_one_epoch(
            cfg, state.global_epoch, state.step, model, encoder, train_x, train_w,
            optimizer, active_lr_at, net_params, ema_params,
            device=device, use_amp=use_amp, lr_step=lr_step_in,
        )
        if phase_now == 'cooldown':
            state.cooldown_step = lr_step_out

        keep_n = 2 if (phase_now == 'cooldown' and state.cooldown_epoch >= cfg.cooldown_epochs) else 0
        val_metrics, leg_guided, leg_unguided = _evaluate_epoch_metrics(
            cfg, ema_model, encoder, validator, val_x, val_w,
            epoch=state.global_epoch, keep_samples=keep_n, device=device, use_amp=use_amp,
            regmb_names=regmb_names, known_train_keys=known_train_keys,
            known_train_lineups=known_train_lineups,
        )
        elapsed_min = round(prior_minutes_base + (time.perf_counter() - t_start) / 60.0, 3)
        entry: dict[str, Any] = {
            'epoch': state.global_epoch, 'phase': phase_now,
            'phase_epoch': state.trunk_epoch if phase_now == 'trunk' else state.cooldown_epoch,
            'trunk_epoch': state.trunk_epoch if phase_now == 'trunk' else state.trunk_best_epoch,
            'cooldown_epoch': 0 if phase_now == 'trunk' else state.cooldown_epoch,
            'cooldown_progress': 0.0 if phase_now == 'trunk' else min(1.0, state.cooldown_step / float(max(cd_total_steps, 1))),
            'beta2': float(active_beta2), 'step': state.step,
            'lr': float(optimizer.param_groups[0]['lr']), 'grad_norm': grad_norm, 'train_loss': train_loss,
            **val_metrics, **leg_guided, 'unguided': leg_unguided,
            'minutes': elapsed_min,
        }
        trunk_stop_now, non_finite = _update_best_checkpoints(
            cfg, state, paths, model, ema_model, optimizer, selection, cooldown_selection,
            entry, train_loss, run_config_dict,
        )
        sel_fields = selection.summary()
        entry.update({
            'best_epoch': sel_fields['best_epoch'],
            'best_metric': sel_fields['best_metric'],
            'best_metric_value': sel_fields['best_metric_value'],
            'best_illegal_share': sel_fields['best_illegal_share'],
            'best_val_loss': sel_fields['best_val_loss'],
            'best_val_loss_epoch': sel_fields['best_val_loss_epoch'],
        })
        _attach_cuda_peak_stats(entry, device)
        state.curves.append(entry)

        done_now, reason_now = _decide_post_epoch_transition(
            cfg, run_name, state, paths, model, ema_model, optimizer,
            non_finite=non_finite, trunk_stop_now=trunk_stop_now,
        )
        state.prior_minutes = elapsed_min
        _save_resume_state(
            paths.resume_path, arm=cfg.arm, state=state,
            model=model, ema_model=ema_model, optimizer=optimizer,
            selection=selection, cooldown_selection=cooldown_selection,
            provenance=_resume_provenance(cfg),
        )
        _atomic_write_json(
            paths.json_path,
            _build_result_doc(
                cfg, run_name, reader_name, run_config_dict, state, selection, cooldown_selection, tracker,
                status='done' if done_now else 'running',
                stop_reason=reason_now if done_now else None,
                minutes=elapsed_min,
            ),
        )
        _log_epoch_to_wandb(tracker, entry, state.global_epoch)
        _print_epoch_line(run_name, entry)
        if done_now:
            stop_reason = reason_now or stop_reason
            break
    return stop_reason


def train_arm(cfg: RunConfig, *, wandb_args: argparse.Namespace | None = None) -> dict[str, Any]:
    """Run full training for one `#566` / `#572` / `#594` arm (including optional early-stopped WSD cooldown)."""
    validate_run_config(cfg)
    device = resolve_device(cfg.device)
    use_amp = resolve_amp_bf16(cfg.amp_bf16, device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg.effective_run_name()
    reader_name = cfg.effective_reader_name()
    paths = _make_run_paths(out_dir, run_name)

    vocab = edata.load_regmb_vocab()
    regmb_names = ipg.vocabulary()
    data = edata.load_214k_npz(Path(cfg.table_path), exclude_nats_heldout=True)
    train_x, train_w = data['train_x'][:cfg.max_train_rows], data['train_w'][:cfg.max_train_rows]
    val_x, val_w = data['val_x'][:cfg.max_val_rows], data['val_w'][:cfg.max_val_rows]
    known_train_keys = edata.canonical_team_keys_from_npz(train_x, vocab)
    known_train_lineups = edata.canonical_lineups_from_npz(train_x, vocab)

    tokenizer = load_ettin_tokenizer() if cfg.arm == 'net84_bpe50k_endpad_shuffled' else None
    encoder = ArmDataEncoder(cfg.arm, vocab, tokenizer=tokenizer, max_seq_len=cfg.max_seq_len)
    model, model_meta = bmodels.build_arm_model(cfg.arm, vocab=vocab, max_seq_len=encoder.seq_len, seed=cfg.seed)
    model = model.to(device)
    cfg, vram_autotune = _resolve_train_batches(cfg, run_name, model, encoder, train_x, train_w, device=device, use_amp=use_amp)

    ema_model = copy.deepcopy(model).eval()
    _retie_single_head_if_needed(ema_model)
    optimizer, fused_adamw = _make_adamw(
        list(model.parameters()), lr=cfg.peak_lr, wd=cfg.weight_decay, device=device, beta2=cfg.adam_beta2,
    )

    steps_per_epoch = math.ceil(len(train_x) / cfg.global_batch)
    trunk_lr_at, cd_lr_at, trunk_total_steps, cd_total_steps = _build_phase_schedules(cfg, steps_per_epoch)
    selection = TrainingSelection(
        best_metric=cfg.best_metric,
        stop_metric=cfg.stop_metric,
        patience=cfg.patience if cfg.patience > 0 else None,
        threshold=cfg.early_stopping_threshold,
    )
    cooldown_selection = TrainingSelection(
        best_metric=cfg.best_metric,
        stop_metric=cfg.stop_metric,
        patience=None,
        threshold=0.0,
    )
    state = _maybe_load_resume(
        cfg, run_name, paths.resume_path, model, ema_model, optimizer, selection, cooldown_selection,
    )

    run_config_dict = {
        **asdict(cfg),
        'reader_name': reader_name,
        'model_meta': model_meta,
        'table_sha256': data['sha256'],
        'n_train': len(train_x),
        'n_val_clean': len(val_x),
        'n_val_nats_excluded': int(data['n_val_nats_excluded']),
        'device': str(device),
        'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'amp_bf16_active': use_amp,
        'fused_adamw': fused_adamw,
        'vram_autotune': vram_autotune,
        'steps_per_epoch': steps_per_epoch,
        'total_steps': trunk_total_steps,
        'cooldown_total_steps': cd_total_steps,
    }
    tracker = (
        wandb_track.from_cli_args(
            wandb_args, name=reader_name, job_type='train',
            tags=cfg.effective_wandb_tags(), config=run_config_dict,
            smoke=cfg.smoke, run_id=state.wandb_run_id, resume='allow' if state.wandb_run_id else None,
        )
        if wandb_args is not None else wandb_track.WandbTracker(disabled=True)
    )

    validator = sv.Validator(showdown=cfg.showdown_dir)
    try:
        with tracker:
            state.wandb_run_id = getattr(getattr(tracker, 'run', None), 'id', None) or state.wandb_run_id
            stop_reason = _run_training_loop(
                cfg, run_name, reader_name, paths, state, model, ema_model, encoder,
                optimizer, selection, cooldown_selection, tracker, validator,
                train_x, train_w, val_x, val_w,
                run_config_dict=run_config_dict, trunk_lr_at=trunk_lr_at,
                cd_lr_at=cd_lr_at, cd_total_steps=cd_total_steps,
                device=device, use_amp=use_amp, regmb_names=regmb_names,
                known_train_keys=known_train_keys, known_train_lineups=known_train_lineups,
            )
            final_doc = _build_result_doc(
                cfg, run_name, reader_name, run_config_dict, state, selection, cooldown_selection, tracker,
                status='done', stop_reason=stop_reason,
                minutes=state.curves[-1]['minutes'] if state.curves else state.prior_minutes,
            )
            _atomic_write_json(paths.json_path, final_doc)
            tracker.log_summary(final_doc, stop_reason=stop_reason, checkpoint_name=paths.best_path.name)
            return final_doc
    finally:
        validator.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train or preflight Net84 vs. BPE 50k arms (#566 / #572).')
    p.add_argument('--mode', choices=('train', 'preflight'), default='train')
    p.add_argument('--arm', choices=tuple(ARM_READER_NAMES.keys()), required=True)
    p.add_argument('--table', required=True, help='Path to lossdata84_foul_play_ridge_214k.npz')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--run-name', default='')
    p.add_argument('--reader-name', default='')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--stop-after-epoch', type=int, default=None)
    p.add_argument('--global-batch', type=int, default=DEFAULT_GLOBAL_BATCH)
    p.add_argument('--micro-batch', type=int, default=DEFAULT_GLOBAL_BATCH)
    p.add_argument('--val-batch', type=int, default=128)
    p.add_argument('--legality-batch', type=int, default=64)
    p.add_argument('--lr-schedule', choices=lr_sched.SCHEDULES, default='gidd_cosine')
    p.add_argument('--peak-lr', type=float, default=DEFAULT_PEAK_LR)
    p.add_argument('--min-lr', type=float, default=DEFAULT_MIN_LR)
    p.add_argument('--warmup-steps', type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument('--adam-beta2', type=float, default=DEFAULT_ADAM_BETA2)
    p.add_argument('--cooldown-epochs', type=int, default=0)
    p.add_argument('--cooldown-min-lr', type=float, default=0.0)
    p.add_argument('--cooldown-beta2', type=float, default=DEFAULT_COOLDOWN_BETA2)
    p.add_argument('--cooldown-warmup-steps', type=int, default=0)
    p.add_argument('--init-from-checkpoint', default=None)
    p.add_argument('--weight-decay', type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument('--grad-clip', type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument('--ema-decay', type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument('--patience', type=int, default=DEFAULT_PATIENCE)
    p.add_argument('--early-stopping-threshold', type=float, default=0.0)
    p.add_argument('--best-metric', choices=BEST_METRICS, default='unguided_illegal_share')
    p.add_argument('--stop-metric', choices=STOP_METRICS, default=None)
    p.add_argument('--max-seq-len', type=int, default=bdata.MAX_SEQ_LEN)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp-bf16', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--auto-batch', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--target-vram-frac', type=float, default=DEFAULT_TARGET_VRAM_FRAC)
    p.add_argument('--vram-receipt', default=None)
    p.add_argument('--legality-teams', type=int, default=DEFAULT_LEGALITY_TEAMS)
    p.add_argument('--legality-ask', type=float, default=DEFAULT_LEGALITY_ASK)
    p.add_argument('--legality-guidance', type=float, default=DEFAULT_LEGALITY_GUIDANCE)
    p.add_argument('--legality-seed', type=int, default=DEFAULT_LEGALITY_SEED)
    p.add_argument('--max-train-rows', type=int, default=None)
    p.add_argument('--max-val-rows', type=int, default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--showdown-dir', default=None)
    wandb_track.add_cli_args(p)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.wandb_group is None:
        args.wandb_group = 'net84-bpe-50k-phase-change-566'
    raw_tags = args.wandb_tags or ''
    tags = tuple(t.strip() for t in str(raw_tags).split(',') if t.strip())
    cfg = RunConfig(
        arm=args.arm,
        table_path=args.table,
        out_dir=args.out_dir,
        run_name=args.run_name,
        reader_name=args.reader_name,
        epochs=args.epochs,
        stop_after_epoch=args.stop_after_epoch,
        global_batch=args.global_batch,
        micro_batch=args.micro_batch,
        val_batch=args.val_batch,
        legality_batch=args.legality_batch,
        lr_schedule=args.lr_schedule,
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        adam_beta2=args.adam_beta2,
        cooldown_epochs=args.cooldown_epochs,
        cooldown_min_lr=args.cooldown_min_lr,
        cooldown_beta2=args.cooldown_beta2,
        cooldown_warmup_steps=args.cooldown_warmup_steps,
        init_from_checkpoint=args.init_from_checkpoint,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        patience=args.patience,
        early_stopping_threshold=args.early_stopping_threshold,
        best_metric=args.best_metric,
        stop_metric=(
            args.stop_metric
            if args.stop_metric is not None
            else (args.best_metric if args.best_metric in STOP_METRICS else 'val_loss')
        ),
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        device=args.device,
        amp_bf16=args.amp_bf16,
        auto_batch=args.auto_batch,
        target_vram_frac=args.target_vram_frac,
        vram_receipt_path=args.vram_receipt,
        legality_teams=args.legality_teams,
        legality_ask=args.legality_ask,
        legality_guidance=args.legality_guidance,
        legality_seed=args.legality_seed,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        resume=args.resume,
        smoke=args.smoke,
        showdown_dir=args.showdown_dir,
        wandb_group=args.wandb_group,
        wandb_tags=tags,
    )
    if args.mode == 'preflight':
        receipt = run_preflight(cfg)
        print(json.dumps({
            'arm': receipt['arm'],
            'passed': receipt['passed'],
            'model_meta': receipt['model_meta'],
            'probes': {k: {kk: vv for kk, vv in v.items() if kk not in ('train', 'val')} for k, v in receipt['probes'].items()},
            'recommended_batches': {k: v for k, v in (receipt['recommended_batches'] or {}).items() if k != 'probes'},
        }, indent=2), flush=True)
        return 0 if receipt['passed'] else 1

    train_arm(cfg, wandb_args=args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
