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
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from pydantic import BaseModel, ConfigDict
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
import ettin_mdlm_sample as esamp
import inplace_prompt_grid as ipg
import lr_schedule84 as lr_sched
import net84_bpe_data as bdata
import net84_bpe_models as bmodels
import showdown_validator as sv
import wandb_tracking as wandb_track
from early_stopping import BEST_METRICS, ILLEGAL_SHARE_METRICS, STOP_METRICS, TrainingSelection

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
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_EMA_DECAY = 0.999
DEFAULT_PATIENCE = 3
DEFAULT_LEGALITY_TEAMS = 64
DEFAULT_LEGALITY_ASK = 0.53
DEFAULT_LEGALITY_GUIDANCE = 2.0
DEFAULT_LEGALITY_SEED = 12345
LAYOUT_AGNOSTIC_DECODING_ORDERS: tuple[str, ...] = esamp.LAYOUT_AGNOSTIC_DECODING_ORDERS
DECODING_ORDERS: tuple[str, ...] = (
    'confidence',
    'random',
    'margin',
    'entropy',
    'cond_margin',
    'cond_entropy',
    'tempered_confidence_t1',
    'random_perm',
    'left_to_right',
)
DEFAULT_GUIDED_DECODING_ORDER = 'confidence'
DEFAULT_UNGUIDED_DECODING_ORDER = 'random'
DEFAULT_TARGET_VRAM_FRAC = 0.85
MAX_TARGET_VRAM_FRAC = 0.95
_EVAL_BATCH_LADDER: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
_LEGACY_PROVENANCE_DEFAULTS: dict[str, Any] = {
    'guided_decoding_order': 'confidence',
    'unguided_decoding_order': 'confidence',
    'prepend_cls': False,
}
NAN = float('nan')


def validate_decoding_order(decoding_order: str) -> str:
    """Validate and return a layout-agnostic decoding order from `DECODING_ORDERS`."""
    if decoding_order not in DECODING_ORDERS:
        raise ValueError(f'decoding_order must be one of {DECODING_ORDERS}, got {decoding_order!r}')
    return decoding_order


def _order_seed_for_row(row_seed: int) -> int:
    """Derive a deterministic 63-bit unmasking-order seed strictly from `(row_seed, 'order')`."""
    digest = hashlib.blake2b(f'{int(row_seed)}:order'.encode(), digest_size=8).digest()
    return int.from_bytes(digest, 'little') & 0x7FFF_FFFF_FFFF_FFFF


def _deterministic_order_permutations(
    n_steps: int,
    row_seeds: Sequence[int],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Build `[B, n_steps]` uniform random unmasking permutations keyed strictly by `(row_seed, 'order')`."""
    perms = torch.empty((len(row_seeds), n_steps), dtype=torch.long)
    for i, rseed in enumerate(row_seeds):
        gen = torch.Generator().manual_seed(_order_seed_for_row(int(rseed)))
        perms[i] = torch.randperm(n_steps, generator=gen)
    return perms.to(device=device)


class RunConfig(BaseModel):
    """Full configuration for one `#566` training or preflight run."""

    model_config = ConfigDict(frozen=True, extra='forbid')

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
    peak_lr: float = DEFAULT_PEAK_LR
    min_lr: float = DEFAULT_MIN_LR
    warmup_steps: int = DEFAULT_WARMUP_STEPS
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
    prepend_cls: bool = False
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
    guided_decoding_order: str = DEFAULT_GUIDED_DECODING_ORDER
    unguided_decoding_order: str = DEFAULT_UNGUIDED_DECODING_ORDER
    matched_epochs: tuple[int, ...] = MATCHED_EPOCHS
    val_strata_t: tuple[float, ...] = edata.VAL_STRATA_T
    max_train_rows: int | None = None
    max_val_rows: int | None = None
    resume: bool = False
    smoke: bool = False
    showdown_dir: str | None = None
    wandb_group: str = 'net84-bpe-50k-phase-change-566'

    def effective_run_name(self) -> str:
        return self.run_name.strip() or self.arm

    def with_updates(self, **updates: Any) -> RunConfig:
        """Return a new validated `RunConfig` with `updates` applied."""
        return type(self).model_validate({**self.model_dump(), **updates})

    def effective_reader_name(self) -> str:
        if self.reader_name.strip():
            return self.reader_name.strip()
        base = ARM_READER_NAMES.get(self.arm, self.arm)
        return f'{base} ({self.effective_run_name()})'

    def effective_end_epoch(self) -> int:
        return self.epochs if self.stop_after_epoch is None else min(self.epochs, int(self.stop_after_epoch))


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


def _make_adamw(params: Sequence[nn.Parameter], *, lr: float, wd: float, device: torch.device) -> tuple[torch.optim.Optimizer, bool]:
    if device.type == 'cuda':
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98), fused=True), True
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98)), False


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

class StepLossOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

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
        return StepLossOut(loss=zero, weighted_nll_sum=0.0, eligible_count=eligible, masked_count=0, unweighted_ce_sum=0.0)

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
    unmasked_prefix_len: int = 0,
    use_amp_bf16: bool = False,
) -> StepLossOut:
    """Table-free linear absorbing ELBO loss (`1 / (t + 1e-6)`) with sparse masked-token logits."""
    bsz, seq_len = x_clean.shape
    device = x_clean.device
    prefix_len = int(unmasked_prefix_len)
    if prefix_len < 0 or prefix_len >= seq_len:
        raise ValueError(f'unmasked_prefix_len must be in [0, {seq_len}), got {prefix_len}')
    masked = u_mask < t.view(-1, 1)
    if prefix_len > 0:
        masked = masked.clone()
        masked[:, :prefix_len] = False
    eligible = bsz * (seq_len - prefix_len)
    n_masked = int(masked.sum().item())
    if n_masked == 0:
        zero = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        return StepLossOut(loss=zero, weighted_nll_sum=0.0, eligible_count=eligible, masked_count=0, unweighted_ce_sum=0.0)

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
    unmasked_prefix_len: int = 0,
) -> StepLossOut:
    if arm == 'net84_atomic_shuffled_moves':
        assert isinstance(model, bmodels.Net84Atomic6Head)
        return atomic6_elbo_loss(model, x_clean, w, t, u_mask, use_amp_bf16=use_amp_bf16)
    assert isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead))
    return single_head_elbo_loss(
        model, x_clean, w, t, u_mask,
        mask_id=mask_id,
        eos_id=eos_id if arm == 'net84_bpe50k_endpad_shuffled' else None,
        unmasked_prefix_len=unmasked_prefix_len if arm == 'net84_bpe50k_endpad_shuffled' else 0,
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
        prepend_cls: bool = False,
    ) -> None:
        self.arm = arm
        self.vocab = vocab
        self.empty_move_id = edata.empty_move_token_id(vocab)
        self.bpe_batcher: bdata.CompactBpeBatcher | None = None
        self.union_codec: bdata.AtomicUnionCodec | None = None
        self.prepend_cls = bool(prepend_cls)
        self.prefix_ids: tuple[int, ...] = ()
        self.unmasked_prefix_len: int = 0

        if arm == 'net84_atomic_shuffled_moves':
            self.seq_len = bdata.ATOMIC_SEQ_LEN
            self.mask_id = 0
            self.eos_id: int | None = None
        elif arm == 'net84_bpe50k_endpad_shuffled':
            if tokenizer is None:
                tokenizer = load_ettin_tokenizer()
            self.bpe_batcher = bdata.CompactBpeBatcher(
                tokenizer, vocab, max_seq_len=max_seq_len, prepend_cls=self.prepend_cls,
            )
            self.seq_len = self.bpe_batcher.max_seq_len
            self.mask_id = self.bpe_batcher.mask_id
            self.eos_id = self.bpe_batcher.eos_id
            self.prefix_ids = self.bpe_batcher.prefix_ids
            self.unmasked_prefix_len = len(self.prefix_ids)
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
                unmasked_prefix_len=encoder.unmasked_prefix_len,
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


def _init_single_head_canvas(
    n_teams: int,
    seq_len: int,
    mask_id: int,
    prefix_ids: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    prefix = tuple(int(p) for p in prefix_ids)
    prefix_len = len(prefix)
    if prefix_len >= seq_len:
        raise ValueError(f'prefix_ids length {prefix_len} must be < seq_len={seq_len}')
    x = torch.full((n_teams, seq_len), int(mask_id), dtype=torch.long, device=device)
    if prefix_len > 0:
        x[:, :prefix_len] = torch.tensor(prefix, dtype=torch.long, device=device).unsqueeze(0)
    commit_rank = torch.full((n_teams, seq_len), -1, dtype=torch.long, device=device)
    return x, commit_rank, prefix_len, seq_len - prefix_len


def _project_single_head_branch_logits(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    x: torch.Tensor,
    t: torch.Tensor,
    ask_w: torch.Tensor,
    null_w: torch.Tensor,
    pos_idx: torch.Tensor,
    *,
    mask_id: int,
    guidance: float,
    use_cfg: bool,
    need_cond_branch: bool,
    device: torch.device,
    use_amp_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project hidden states strictly at `pos_idx` (`[B, K]`), applying CFG + post-CFG `[MASK]` ban.

    When `need_cond_branch` is True (for `cond_margin` / `cond_entropy`), also returns normalized
    unguided conditional log-probabilities `lp_cond_nomask` with `mask_id` forbidden.
    """
    n_teams = x.shape[0]
    weight = model.lm_head.weight
    bias = model.lm_head.bias
    with _amp_ctx(device, use_amp_bf16):
        if use_cfg:
            both_x = torch.cat([x, x], dim=0)
            both_t = torch.cat([t, t], dim=0)
            both_w = torch.cat([ask_w, null_w], dim=0)
            h_both = model.forward_hidden(both_x, both_t, both_w)
            idx = pos_idx.unsqueeze(-1).expand(-1, -1, h_both.shape[-1])
            lg_cond = F.linear(h_both[:n_teams].gather(1, idx), weight, bias)
            lg_uncond = F.linear(h_both[n_teams:].gather(1, idx), weight, bias)
        else:
            h_full = model.forward_hidden(x, t, ask_w)
            idx = pos_idx.unsqueeze(-1).expand(-1, -1, h_full.shape[-1])
            lg_cond = F.linear(h_full.gather(1, idx), weight, bias)
            lg_uncond = None

    lp_c = F.log_softmax(lg_cond.float(), dim=-1)
    del lg_cond
    lp_cond_nomask: torch.Tensor | None = None
    if need_cond_branch:
        lp_cond_nomask = lp_c.clone()
        lp_cond_nomask[..., int(mask_id)] = -math.inf
        lp_cond_nomask = F.log_softmax(lp_cond_nomask, dim=-1)
    if lg_uncond is not None:
        lp_u = F.log_softmax(lg_uncond.float(), dim=-1)
        del lg_uncond
        guided = lp_u.add_(lp_c.sub_(lp_u), alpha=float(guidance))
        del lp_c
    else:
        guided = lp_c
    guided[..., int(mask_id)] = -math.inf  # forbid [MASK] strictly AFTER CFG subtraction
    return guided, lp_cond_nomask


def _project_single_head_guided_logits(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    x: torch.Tensor,
    t: torch.Tensor,
    ask_w: torch.Tensor,
    null_w: torch.Tensor,
    pos_idx: torch.Tensor,
    *,
    mask_id: int,
    guidance: float,
    use_cfg: bool,
    device: torch.device,
    use_amp_bf16: bool,
) -> torch.Tensor:
    """Project hidden states strictly at `pos_idx` (`[B, K]`) and apply CFG + post-CFG `[MASK]` ban."""
    guided, _ = _project_single_head_branch_logits(
        model, x, t, ask_w, null_w, pos_idx,
        mask_id=mask_id, guidance=guidance, use_cfg=use_cfg,
        need_cond_branch=False, device=device, use_amp_bf16=use_amp_bf16,
    )
    return guided


def _make_ask_tensor(ask: float | Sequence[float] | None, n_teams: int, device: torch.device) -> tuple[torch.Tensor, bool]:
    if ask is None:
        return torch.full((n_teams,), NAN, device=device, dtype=torch.float32), False
    if isinstance(ask, (int, float)):
        return torch.full((n_teams,), float(ask), device=device, dtype=torch.float32), math.isfinite(float(ask))
    vals = [NAN if v is None else float(v) for v in ask]
    if len(vals) != n_teams:
        raise ValueError(f'ask sequence length ({len(vals)}) != n_teams ({n_teams})')
    t = torch.tensor(vals, device=device, dtype=torch.float32)
    return t, bool(torch.isfinite(t).any().item())


def _sample_single_head_fixed(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    x: torch.Tensor,
    commit_rank: torch.Tensor,
    schedule: torch.Tensor,
    ask_w: torch.Tensor,
    null_w: torch.Tensor,
    row_seeds_t: torch.Tensor,
    *,
    mask_id: int,
    guidance: float,
    use_cfg: bool,
    temperature: float,
    device: torch.device,
    use_amp_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_teams = int(x.shape[0])
    n_steps = int(schedule.shape[1])
    row_arange = torch.arange(n_teams, device=device)
    for step in range(n_steps):
        t = torch.full((n_teams,), 1.0 - step / float(n_steps), device=device, dtype=torch.float32)
        chosen_pos = schedule[:, step]
        guided, _ = _project_single_head_branch_logits(
            model, x, t, ask_w, null_w, chosen_pos.unsqueeze(1),
            mask_id=mask_id, guidance=guidance, use_cfg=use_cfg,
            need_cond_branch=False, device=device, use_amp_bf16=use_amp_bf16,
        )
        drawn, _, _ = esamp._draw_tokens_and_conf(
            guided,
            temperature=temperature,
            row_seeds_t=row_seeds_t,
            slot_ids=chosen_pos.unsqueeze(1),
            generator=None,
            step_idx=step,
            need_guided_conf=False,
        )
        del guided
        x[row_arange, chosen_pos] = drawn[:, 0]
        commit_rank[row_arange, chosen_pos] = step
        if device.type == 'mps' and (step & 3) == 3:
            torch.mps.synchronize()
    return x, commit_rank


def _sample_single_head_adaptive(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    x: torch.Tensor,
    commit_rank: torch.Tensor,
    n_steps: int,
    ask_w: torch.Tensor,
    null_w: torch.Tensor,
    row_seeds_t: torch.Tensor,
    *,
    decoding_order: str,
    mask_id: int,
    guidance: float,
    use_cfg: bool,
    temperature: float,
    device: torch.device,
    use_amp_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_teams = int(x.shape[0])
    row_arange = torch.arange(n_teams, device=device)
    uses_cond_branch = decoding_order in ('cond_margin', 'cond_entropy')
    need_guided_conf = decoding_order == 'confidence'
    need_probs_for_score = decoding_order in ('margin', 'entropy', 'tempered_confidence_t1')
    pos_tag = torch.full((1, 1), esamp._POS_SAMPLE_TAG, dtype=torch.int64, device=device)

    for step in range(n_steps):
        rem = n_steps - step
        t = torch.full((n_teams,), 1.0 - step / float(n_steps), device=device, dtype=torch.float32)
        still_masked = x == int(mask_id)
        masked_pos = still_masked.nonzero(as_tuple=False)[:, 1].view(n_teams, rem)
        guided, lp_cond_nomask = _project_single_head_branch_logits(
            model, x, t, ask_w, null_w, masked_pos,
            mask_id=mask_id, guidance=guidance, use_cfg=use_cfg,
            need_cond_branch=uses_cond_branch, device=device, use_amp_bf16=use_amp_bf16,
        )
        drawn, guided_conf, probs_t1 = esamp._draw_tokens_and_conf(
            guided,
            temperature=temperature,
            row_seeds_t=row_seeds_t,
            slot_ids=masked_pos,
            generator=None,
            step_idx=step,
            need_guided_conf=need_guided_conf,
            need_drawn_probs=need_probs_for_score,
        )
        score = esamp._compute_step_scores(
            guided, drawn, guided_conf, probs_t1, lp_cond_nomask, None,
            decoding_order=decoding_order, confidence_source='guided',
        )
        del guided, lp_cond_nomask, probs_t1

        if decoding_order == 'tempered_confidence_t1':
            weights = score.clamp_min(1e-30)
            pos_probs = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            u_pos = esamp._stateless_uniform_for_slots(row_seeds_t, step, pos_tag).squeeze(1)
            best_local = esamp._sample_from_probs(pos_probs, u_pos)
        else:
            best_local = score.argmax(dim=1)
        chosen_pos = masked_pos[row_arange, best_local]
        x[row_arange, chosen_pos] = drawn[row_arange, best_local]
        commit_rank[row_arange, chosen_pos] = step
        if device.type == 'mps' and (step & 3) == 3:
            torch.mps.synchronize()
    return x, commit_rank


@torch.no_grad()
def sample_single_head(
    model: bmodels.Net84Bpe50k | bmodels.Net84AtomicOneHead,
    n_teams: int,
    *,
    seq_len: int,
    mask_id: int,
    device: torch.device,
    ask: float | Sequence[float] | None,
    guidance: float,
    decoding_order: str = 'confidence',
    temperature: float = 1.0,
    row_seeds: Sequence[int],
    prefix_ids: Sequence[int] = (),
    use_amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified 1-token-per-pass table-free sampler supporting all 8 layout-agnostic BPE decoding orders.

    Supports `confidence`, `margin`, `entropy`, `cond_margin`, `cond_entropy`, `tempered_confidence_t1`,
    `random_perm` (`random`), and `left_to_right` with strict batch-size invariance via vectorized
    stateless per-`(row_seed, step, pos)` draws (citing Kim et al. ICML 2025, Dream 7B, Pynadath & Zhang
    2026 `sddc`, and Olausson et al. COLM 2026).
    """
    validate_decoding_order(decoding_order)
    if len(row_seeds) != n_teams:
        raise ValueError(f'row_seeds length ({len(row_seeds)}) != n_teams ({n_teams})')
    x, commit_rank, prefix_len, n_steps = _init_single_head_canvas(n_teams, seq_len, mask_id, prefix_ids, device)
    ask_w, has_finite_ask = _make_ask_tensor(ask, n_teams, device)
    use_cfg = has_finite_ask and float(guidance) != 1.0
    null_w = torch.full((n_teams,), NAN, device=device, dtype=torch.float32)
    row_seeds_t = torch.tensor([int(s) for s in row_seeds], dtype=torch.int64, device=device).unsqueeze(1)

    if decoding_order in ('random', 'random_perm', 'left_to_right'):
        schedule = (
            torch.arange(prefix_len, seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(n_teams, -1)
            if decoding_order == 'left_to_right'
            else (_deterministic_order_permutations(n_steps, row_seeds, device=device) + prefix_len)
        )
        return _sample_single_head_fixed(
            model, x, commit_rank, schedule, ask_w, null_w, row_seeds_t,
            mask_id=mask_id, guidance=guidance, use_cfg=use_cfg,
            temperature=temperature, device=device, use_amp_bf16=use_amp_bf16,
        )
    return _sample_single_head_adaptive(
        model, x, commit_rank, n_steps, ask_w, null_w, row_seeds_t,
        decoding_order=decoding_order, mask_id=mask_id, guidance=guidance,
        use_cfg=use_cfg, temperature=temperature, device=device, use_amp_bf16=use_amp_bf16,
    )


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
    prefix_ids: Sequence[int] = (),
    use_amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-token-per-pass (`seq_len - len(prefix_ids)` passes) table-free confidence-order sampler."""
    return sample_single_head(
        model, n_teams, seq_len=seq_len, mask_id=mask_id, device=device,
        ask=ask, guidance=guidance, decoding_order='confidence', temperature=temperature,
        row_seeds=row_seeds, prefix_ids=prefix_ids, use_amp_bf16=use_amp_bf16,
    )


@torch.no_grad()
def sample_single_head_random(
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
    prefix_ids: Sequence[int] = (),
    use_amp_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-token-per-pass (`seq_len - len(prefix_ids)` passes) table-free random-order sampler (LLaDA Alg. 4)."""
    return sample_single_head(
        model, n_teams, seq_len=seq_len, mask_id=mask_id, device=device,
        ask=ask, guidance=guidance, decoding_order='random', temperature=temperature,
        row_seeds=row_seeds, prefix_ids=prefix_ids, use_amp_bf16=use_amp_bf16,
    )


def _sample_arm_batch(
    arm: str,
    model: nn.Module,
    encoder: ArmDataEncoder,
    bsz: int,
    *,
    device: torch.device,
    ask: float | None,
    guidance: float,
    decoding_order: str,
    row_seeds: Sequence[int],
    use_amp_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_decoding_order(decoding_order)
    if arm == 'net84_atomic_shuffled_moves':
        assert isinstance(model, bmodels.Net84Atomic6Head)
        return sample_atomic6_confidence(
            model, bsz, device=device, ask=ask, guidance=guidance,
            row_seeds=row_seeds, use_amp_bf16=use_amp_bf16,
        )
    assert isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead))
    return sample_single_head(
        model, bsz, seq_len=encoder.seq_len, mask_id=encoder.mask_id,
        device=device, ask=ask, guidance=guidance, decoding_order=decoding_order,
        row_seeds=row_seeds, prefix_ids=encoder.prefix_ids, use_amp_bf16=use_amp_bf16,
    )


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
            cls_token=encoder.bpe_batcher.cls_token,
        )
        return v, raw_text
    assert encoder.union_codec is not None
    team, err = encoder.union_codec.decode_row_to_team_or_error(row.tolist())
    v = bdata.judge_parsed_team(
        team, parse_error=err, validate=validate,
        regmb_names=regmb_names, known_train_keys=known_train_keys,
    )
    return v, str(row.tolist())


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
    decoding_order: str = DEFAULT_GUIDED_DECODING_ORDER,
    use_amp_bf16: bool = False,
    keep_samples: int = 0,
) -> dict[str, Any]:
    """Decode `n_teams` blank-canvas teams at 1 token/pass in forked RNG and judge every team."""
    decoding_order = validate_decoding_order(decoding_order)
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
                decoding_order=decoding_order, row_seeds=row_seeds, use_amp_bf16=use_amp_bf16,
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
                'decoding_order': decoding_order,
                'legal': bool(v['legal']),
                'failed': v['failed'],
                'reasons': v['reasons'],
                'eos_count': int((row == encoder.eos_id).sum()) if encoder.eos_id is not None else 0,
                'mask_count': int((row == encoder.mask_id).sum()),
                'raw_text': raw_text,
            })

    summary = bdata.aggregate_legality(verdicts)
    summary['decoding_order'] = decoding_order
    if arm == 'net84_bpe50k_endpad_shuffled' and encoder.eos_id is not None:
        eos_diag = bdata.summarize_eos_diagnostics(
            filled_ids, commit_ranks, eos_id=encoder.eos_id, prefix_len=encoder.unmasked_prefix_len,
        )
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
                mask_id=encoder.mask_id, eos_id=encoder.eos_id,
                unmasked_prefix_len=encoder.unmasked_prefix_len, use_amp_bf16=use_amp_bf16,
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
                    mask_id=encoder.mask_id, eos_id=encoder.eos_id,
                    unmasked_prefix_len=encoder.unmasked_prefix_len, use_amp_bf16=use_amp_bf16,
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
            full_ids = list(encoder.bpe_batcher.prefix_ids) + tokenizer(
                bdata.format_compact_team(row, vocab), add_special_tokens=False
            )['input_ids']
            if ids != full_ids:
                rt_errors.append(f'row {idx}: fast BPE encode != full tokenizer')
                continue
            padded = ids + [encoder.bpe_batcher.eos_id] * (encoder.seq_len - len(ids))
            dec = encoder.bpe_batcher.decode_ids(padded)
            verdict = bdata.judge_compact_team(
                dec, validator, regmb_names=regmb_names,
                eos_token=encoder.bpe_batcher.eos_token, cls_token=encoder.bpe_batcher.cls_token,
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
            mask_id=encoder.mask_id, eos_id=encoder.eos_id,
            unmasked_prefix_len=encoder.unmasked_prefix_len, use_amp_bf16=False,
        )
        init_ce = init_out.unweighted_ce_sum / float(max(init_out.masked_count, 1))
    smoke_model.train()
    for _ in range(40):
        smoke_opt.zero_grad(set_to_none=True)
        out_ov = compute_arm_loss(
            cfg.arm, smoke_model, xb_ov, wb_ov, tb_ov, ub_ov,
            mask_id=encoder.mask_id, eos_id=encoder.eos_id,
            unmasked_prefix_len=encoder.unmasked_prefix_len, use_amp_bf16=use_amp,
        )
        out_ov.loss.backward()
        nn.utils.clip_grad_norm_(smoke_model.parameters(), 1.0)
        smoke_opt.step()
    smoke_model.eval()
    with torch.no_grad():
        final_out = compute_arm_loss(
            cfg.arm, smoke_model, xb_ov, wb_ov, tb_ov, ub_ov,
            mask_id=encoder.mask_id, eos_id=encoder.eos_id,
            unmasked_prefix_len=encoder.unmasked_prefix_len, use_amp_bf16=False,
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
    preview_specs = (
        (0.33, 2.0, cfg.guided_decoding_order),
        (0.53, 2.0, cfg.guided_decoding_order),
        (None, 1.0, cfg.unguided_decoding_order),
    )
    for idx, (ask_v, g_v, order_v) in enumerate(preview_specs):
        leg = evaluate_legality_mode(
            cfg.arm, smoke_model, encoder, validator,
            device=device, n_teams=1, ask=ask_v, guidance=g_v,
            seed=cfg.legality_seed + idx, batch_size=1,
            regmb_names=regmb_names, known_train_keys=None,
            decoding_order=order_v, use_amp_bf16=use_amp, keep_samples=1,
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
    encoder = ArmDataEncoder(
        cfg.arm, vocab, tokenizer=tokenizer, max_seq_len=cfg.max_seq_len, prepend_cls=cfg.prepend_cls,
    )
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
            **la.model_dump(),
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


def _save_resume_state(
    path: Path,
    *,
    arm: str,
    epoch: int,
    step: int,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    selection: TrainingSelection,
    curves: list[dict[str, Any]],
    prior_minutes: float,
    wandb_run_id: str | None,
    provenance: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save({
        'arm': arm,
        'epoch': int(epoch),
        'step': int(step),
        'model_sd': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'ema_sd': {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        'opt_sd': optimizer.state_dict(),
        'stopper': selection.stopper.state_dict(),
        'selection_state': selection.state_dict(),
        'provenance': provenance,
        'curves': curves,
        'prior_minutes': float(prior_minutes),
        'wandb_run_id': wandb_run_id,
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
    ung = entry.get('unguided')
    if isinstance(ung, dict):
        for key in ('illegal_share', 'legal_share', 'errors_per_team', 'copied_share',
                    'effective_species', 'distinct_lineups', 'unreadable_share',
                    'eos_token_share', 'mean_first_eos_pos', 'content_after_eos_share'):
            val = ung.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                out[f'unguided/{key}'] = float(val)
        urs = ung.get('rule_shares')
        if isinstance(urs, dict):
            for rule, share in urs.items():
                if isinstance(share, (int, float)) and not isinstance(share, bool) and math.isfinite(share):
                    out[f'unguided_rule_shares/{rule}'] = float(share)
    return out


def _print_epoch_line(arm: str, entry: dict[str, Any]) -> None:
    ung = entry.get('unguided') or {}
    g_leg = 100.0 * (1.0 - float(entry.get('illegal_share', 1.0)))
    u_leg = 100.0 * (1.0 - float(ung.get('illegal_share', 1.0)))
    extra = ''
    if 'val_content_ce' in entry:
        extra = f" | val_cCE={entry['val_content_ce']:.4f} val_eosCE={entry['val_eos_ce']:.4f} eosPos={entry.get('mean_first_eos_pos', 0.0):.1f}"
    vram = f" | vram={entry['cuda_vram_pct']:.1f}%" if 'cuda_vram_pct' in entry else ''
    print(
        f"[{arm}] ep {entry['epoch']:02d} | tr={entry['train_loss']:.4f} val={entry['val_loss']:.4f} "
        f"| legal(g2/g1)={g_leg:.1f}%/{u_leg:.1f}% | effSp(g2/g1)={entry.get('effective_species', 0.0):.1f}/{ung.get('effective_species', 0.0):.1f} "
        f"| copy={100.0 * float(entry.get('copied_share', 0.0)):.1f}%{extra}{vram} | {entry['minutes']:.1f}m",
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
    return cfg.with_updates(micro_batch=micro_batch, val_batch=val_batch, legality_batch=legality_batch), vram_autotune


def _resume_provenance(cfg: RunConfig) -> dict[str, Any]:
    prov: dict[str, Any] = {
        'arm': cfg.arm,
        'prepend_cls': bool(cfg.prepend_cls),
        'best_metric': cfg.best_metric,
        'stop_metric': cfg.stop_metric,
    }
    if cfg.best_metric in ILLEGAL_SHARE_METRICS:
        prov['legality_teams'] = int(cfg.legality_teams)
        prov['legality_seed'] = int(cfg.legality_seed)
        if cfg.best_metric == 'unguided_illegal_share':
            prov['unguided_decoding_order'] = str(cfg.unguided_decoding_order)
        elif cfg.best_metric == 'guided_illegal_share':
            prov['guided_decoding_order'] = str(cfg.guided_decoding_order)
    return prov


def _saved_provenance_value(key: str, saved: dict[str, Any]) -> Any:
    if key in saved:
        return saved[key]
    return _LEGACY_PROVENANCE_DEFAULTS.get(key)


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
        f'{k}: saved={_saved_provenance_value(k, saved)!r} vs current={expected.get(k)!r}'
        for k in expected
        if _saved_provenance_value(k, saved) != expected.get(k)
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
) -> tuple[int, int, list[dict[str, Any]], float, str | None]:
    if not (cfg.resume and resume_path.exists()):
        return 0, 0, [], 0.0, None
    st = ckpt_io.load_checkpoint(resume_path, map_location='cpu')
    _verify_resume_provenance(st.get('provenance'), _resume_provenance(cfg), resume_path)
    model.load_state_dict(st['model_sd'])
    ema_model.load_state_dict(st['ema_sd'])
    if isinstance(model, (bmodels.Net84Bpe50k, bmodels.Net84AtomicOneHead)):
        model.lm_head.weight = model.tok_emb.weight
        ema_model.lm_head.weight = ema_model.tok_emb.weight
    optimizer.load_state_dict(st['opt_sd'])
    if isinstance(st.get('selection_state'), dict):
        selection.load_state_dict(st['selection_state'])
    elif isinstance(st.get('stopper'), dict):
        selection.load_legacy_stopper_state(st['stopper'])
    start_epoch = int(st['epoch'])
    step = int(st['step'])
    sel_sum = selection.summary()
    print(
        f'[{run_name}] resumed from {resume_path} at epoch {start_epoch} '
        f'(step {step}, best_ep={sel_sum["best_epoch"]}, best_val_ep={sel_sum["best_val_loss_epoch"]})',
        flush=True,
    )
    return start_epoch, step, list(st.get('curves') or []), float(st.get('prior_minutes', 0.0)), st.get('wandb_run_id')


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
) -> tuple[int, float, float]:
    model.train()
    np_rng = np.random.default_rng(int(cfg.seed) * 100_003 + epoch * 997)
    th_gen = torch.Generator().manual_seed(int(cfg.seed) * 100_003 + epoch * 997 + 1)
    torch.manual_seed(int(cfg.seed) * 100_003 + epoch * 997 + 2)

    perm_order = np_rng.permutation(len(train_x))
    epoch_loss_sum = 0.0
    epoch_gnorm_sum = 0.0
    epoch_steps = 0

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

        cur_lr = lr_at(step)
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
                mask_id=encoder.mask_id, eos_id=encoder.eos_id,
                unmasked_prefix_len=encoder.unmasked_prefix_len, use_amp_bf16=use_amp,
            )
            scale = float(mb) / float(g_bsz)
            (out.loss * scale).backward()
            step_loss_val += float(out.loss.detach().item()) * scale

        gnorm = float(nn.utils.clip_grad_norm_(net_params, cfg.grad_clip).detach().float().item())
        optimizer.step()
        step += 1

        with torch.no_grad():
            alpha = 1.0 - min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
            torch._foreach_lerp_(ema_params, net_params, alpha)

        epoch_loss_sum += step_loss_val
        epoch_gnorm_sum += gnorm
        epoch_steps += 1

    denom = float(max(epoch_steps, 1))
    return step, epoch_loss_sum / denom, epoch_gnorm_sum / denom


def _validate_run_config(cfg: RunConfig) -> None:
    if cfg.best_metric not in BEST_METRICS:
        raise ValueError(f'best_metric must be one of {BEST_METRICS}, got {cfg.best_metric!r}')
    if cfg.stop_metric not in STOP_METRICS:
        raise ValueError(f'stop_metric must be one of {STOP_METRICS}, got {cfg.stop_metric!r}')
    if int(cfg.legality_teams) < 1:
        raise ValueError(f'legality_teams must be >= 1, got {cfg.legality_teams}')
    validate_decoding_order(cfg.guided_decoding_order)
    validate_decoding_order(cfg.unguided_decoding_order)
    if cfg.prepend_cls and cfg.arm != 'net84_bpe50k_endpad_shuffled':
        raise ValueError(f'prepend_cls is only supported for arm="net84_bpe50k_endpad_shuffled", got {cfg.arm!r}')


def _build_result_doc(
    cfg: RunConfig,
    run_name: str,
    reader_name: str,
    run_config_dict: dict[str, Any],
    selection: TrainingSelection,
    curves: list[dict[str, Any]],
    tracker: wandb_track.WandbTracker,
    *,
    status: str,
    stop_reason: str | None,
    stopped_epoch: int,
    minutes: float,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'arm': cfg.arm,
        'run_name': run_name,
        'reader_name': reader_name,
        'guided_decoding_order': cfg.guided_decoding_order,
        'unguided_decoding_order': cfg.unguided_decoding_order,
        'config': run_config_dict,
        'status': status,
        'stop_reason': stop_reason,
        **selection.summary(),
        'stopped_epoch': stopped_epoch,
        'minutes': minutes,
        'curves': curves,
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


def train_arm(cfg: RunConfig, *, wandb_args: argparse.Namespace | None = None) -> dict[str, Any]:
    """Run full training for one `#566` arm up to early stopping or `effective_end_epoch()`."""
    _validate_run_config(cfg)
    device = resolve_device(cfg.device)
    use_amp = resolve_amp_bf16(cfg.amp_bf16, device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = cfg.effective_run_name()
    reader_name = cfg.effective_reader_name()

    vocab = edata.load_regmb_vocab()
    regmb_names = ipg.vocabulary()
    data = edata.load_214k_npz(Path(cfg.table_path), exclude_nats_heldout=True)
    train_x, train_w = data['train_x'][:cfg.max_train_rows], data['train_w'][:cfg.max_train_rows]
    val_x, val_w = data['val_x'][:cfg.max_val_rows], data['val_w'][:cfg.max_val_rows]
    known_train_keys = edata.canonical_team_keys_from_npz(train_x, vocab)

    tokenizer = load_ettin_tokenizer() if cfg.arm == 'net84_bpe50k_endpad_shuffled' else None
    encoder = ArmDataEncoder(
        cfg.arm, vocab, tokenizer=tokenizer, max_seq_len=cfg.max_seq_len, prepend_cls=cfg.prepend_cls,
    )
    model, model_meta = bmodels.build_arm_model(cfg.arm, vocab=vocab, max_seq_len=encoder.seq_len, seed=cfg.seed)
    model = model.to(device)
    cfg, vram_autotune = _resolve_train_batches(cfg, run_name, model, encoder, train_x, train_w, device=device, use_amp=use_amp)

    ema_model = copy.deepcopy(model).eval()
    net_params = list(model.parameters())
    ema_params = list(ema_model.parameters())
    optimizer, fused_adamw = _make_adamw(net_params, lr=cfg.peak_lr, wd=cfg.weight_decay, device=device)

    steps_per_epoch = math.ceil(len(train_x) / cfg.global_batch)
    total_steps = steps_per_epoch * cfg.epochs
    lr_at = lr_sched.make_lr_at(
        'gidd_cosine', peak_lr=cfg.peak_lr, total_steps=total_steps,
        warmup_steps=min(cfg.warmup_steps, max(1, total_steps // 10)), min_lr=cfg.min_lr,
    )
    selection = TrainingSelection(
        best_metric=cfg.best_metric,
        stop_metric=cfg.stop_metric,
        patience=cfg.patience if cfg.patience > 0 else None,
        threshold=cfg.early_stopping_threshold,
    )

    resume_path = out_dir / f'{run_name}_resume.pt'
    best_path = out_dir / f'{run_name}.pt'
    json_path = out_dir / f'{run_name}.json'
    matched_dir = out_dir / 'matched_epochs'
    start_epoch, step, curves, prior_minutes, saved_wandb_id = _maybe_load_resume(
        cfg, run_name, resume_path, model, ema_model, optimizer, selection,
    )

    run_config_dict = {
        **cfg.model_dump(),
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
        'total_steps': total_steps,
    }
    tracker = (
        wandb_track.from_cli_args(
            wandb_args, name=reader_name, job_type='train',
            tags=('issue-566', cfg.arm, 'phase-change'), config=run_config_dict,
            smoke=cfg.smoke, run_id=saved_wandb_id, resume='allow' if saved_wandb_id else None,
        )
        if wandb_args is not None else wandb_track.WandbTracker(disabled=True)
    )

    validator = sv.Validator(showdown=cfg.showdown_dir)
    t_start = time.perf_counter()
    stop_reason = 'epoch_cap'
    end_epoch = cfg.effective_end_epoch()

    try:
        with tracker:
            active_run_id = getattr(getattr(tracker, 'run', None), 'id', None) or saved_wandb_id
            for ep_idx in range(start_epoch, end_epoch):
                epoch = ep_idx + 1
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
                step, train_loss, grad_norm = _train_one_epoch(
                    cfg, epoch, step, model, encoder, train_x, train_w,
                    optimizer, lr_at, net_params, ema_params, device=device, use_amp=use_amp,
                )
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
                    decoding_order=cfg.guided_decoding_order,
                    use_amp_bf16=use_amp, keep_samples=2 if epoch in (1, 20, 33, 40, 80) else 0,
                )
                leg_unguided = evaluate_legality_mode(
                    cfg.arm, ema_model, encoder, validator,
                    device=device, n_teams=cfg.legality_teams,
                    ask=None, guidance=1.0,
                    seed=cfg.legality_seed + 10_000, batch_size=cfg.legality_batch,
                    regmb_names=regmb_names, known_train_keys=known_train_keys,
                    decoding_order=cfg.unguided_decoding_order,
                    use_amp_bf16=use_amp, keep_samples=0,
                )

                elapsed_min = round(prior_minutes + (time.perf_counter() - t_start) / 60.0, 3)
                entry: dict[str, Any] = {
                    'epoch': epoch, 'step': step, 'lr': float(optimizer.param_groups[0]['lr']),
                    'grad_norm': grad_norm, 'train_loss': train_loss,
                    **val_metrics, **leg_guided, 'unguided': leg_unguided,
                    'minutes': elapsed_min,
                }
                decision = selection.observe_entry(epoch, entry, step=step, train_loss=train_loss)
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
                curves.append(entry)

                ckpt_meta = {**run_config_dict, **sel_fields}
                if decision.is_best:
                    _save_model_checkpoint(best_path, ema_model, arm=cfg.arm, epoch=epoch, meta=ckpt_meta)
                if epoch in set(cfg.matched_epochs):
                    _save_model_checkpoint(matched_dir / f'{run_name}_ep{epoch:02d}.pt', ema_model, arm=cfg.arm, epoch=epoch, meta=ckpt_meta)
                _save_resume_state(
                    resume_path, arm=cfg.arm, epoch=epoch, step=step,
                    model=model, ema_model=ema_model, optimizer=optimizer,
                    selection=selection, curves=curves,
                    prior_minutes=elapsed_min, wandb_run_id=active_run_id,
                    provenance=_resume_provenance(cfg),
                )

                if decision.non_finite:
                    stop_reason = 'non_finite_loss'
                elif decision.should_stop:
                    stop_reason = 'early_stopping'
                elif cfg.stop_after_epoch is not None and epoch >= cfg.stop_after_epoch:
                    stop_reason = 'stop_after_epoch'
                done_now = decision.non_finite or decision.should_stop or epoch >= end_epoch
                _atomic_write_json(
                    json_path,
                    _build_result_doc(
                        cfg, run_name, reader_name, run_config_dict, selection, curves, tracker,
                        status='done' if done_now else 'running',
                        stop_reason=stop_reason if done_now else None,
                        stopped_epoch=epoch, minutes=elapsed_min,
                    ),
                )
                _log_epoch_to_wandb(tracker, entry, epoch)
                _print_epoch_line(run_name, entry)
                if decision.non_finite or decision.should_stop:
                    break

            final_doc = _build_result_doc(
                cfg, run_name, reader_name, run_config_dict, selection, curves, tracker,
                status='done', stop_reason=stop_reason,
                stopped_epoch=curves[-1]['epoch'] if curves else start_epoch,
                minutes=curves[-1]['minutes'] if curves else prior_minutes,
            )
            _atomic_write_json(json_path, final_doc)
            tracker.log_summary(final_doc, stop_reason=stop_reason, checkpoint_name=best_path.name)
            return final_doc
    finally:
        validator.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Train or preflight Net84 vs. BPE 50k arms (#566).')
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
    p.add_argument('--peak-lr', type=float, default=DEFAULT_PEAK_LR)
    p.add_argument('--min-lr', type=float, default=DEFAULT_MIN_LR)
    p.add_argument('--warmup-steps', type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument('--weight-decay', type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument('--grad-clip', type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument('--ema-decay', type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument('--patience', type=int, default=DEFAULT_PATIENCE)
    p.add_argument('--best-metric', choices=BEST_METRICS, default='unguided_illegal_share')
    p.add_argument('--stop-metric', choices=STOP_METRICS, default=None)
    p.add_argument('--max-seq-len', type=int, default=bdata.MAX_SEQ_LEN)
    p.add_argument('--prepend-cls', action='store_true', help='Prepend unmasked [CLS] anchor at position 0 (BPE arm only).')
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
    p.add_argument(
        '--guided-decoding-order',
        choices=DECODING_ORDERS,
        default=DEFAULT_GUIDED_DECODING_ORDER,
        help='Unmasking order for guided per-epoch legality sampling (default: confidence).',
    )
    p.add_argument(
        '--unguided-decoding-order',
        choices=DECODING_ORDERS,
        default=DEFAULT_UNGUIDED_DECODING_ORDER,
        help='Unmasking order for unguided per-epoch legality sampling (default: random / LLaDA Alg. 4).',
    )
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
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        patience=args.patience,
        best_metric=args.best_metric,
        stop_metric=(
            args.stop_metric
            if args.stop_metric is not None
            else (args.best_metric if args.best_metric in STOP_METRICS else 'val_loss')
        ),
        max_seq_len=args.max_seq_len,
        prepend_cls=bool(args.prepend_cls),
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
        guided_decoding_order=args.guided_decoding_order,
        unguided_decoding_order=args.unguided_decoding_order,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        resume=args.resume,
        smoke=args.smoke,
        showdown_dir=args.showdown_dir,
        wandb_group=args.wandb_group,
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
