"""Audited Ettin ModernBERT model lifecycle, sparse slot projection, and checkpoint codec.

Owns one audited path for:
  - ModernBERT construction (`sdpa`, `reference_compile=False`, `padding_idx=None`, tied
    embeddings, `global_attn_every_n_layers` with RoPE theta `160000.0` parity, and CUDA
    `amp_bf16` `< 0.5` logit parity) behind an optional `HubModelAdapter` seam.
  - Shared sparse slot projection (`sparse_slot_logits`) across 2D boolean masks and
    1D/2D integer slot indices.
  - EMA and resume checkpoint persistence through `src/checkpoints.py:load_checkpoint`
    with read-only backward compatibility for legacy Ettin checkpoints (`#504`, `#547`, `#559`).
  - NaN-safe atomic JSON writes, atomic torch saves, and git/bundle provenance lookup.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_data as edata

EXPECTED_ETTIN_ROPE_THETA = 160000.0

_LEGACY_PROVENANCE_DEFAULTS: dict[str, Any] = {
    'lr_schedule': 'gidd_cosine',
    'adam_beta2': 0.98,
    'best_metric': 'val_loss',
    'stop_metric': 'val_loss',
    'global_attn_every_n_layers': None,
    'mask_mix': [0.0, 0.0, 1.0],
    'loss_weighting': 'inv_t',
    'init_from_checkpoint': None,
    'guided_decoding_order': 'confidence',
    'unguided_decoding_order': 'confidence',
}
_SCALAR_STOP_METRICS = frozenset({'val_loss', 'val_unweighted_ce'})


class HubModelAdapter(Protocol):
    """External Hugging Face Hub seam beneath `load_tokenizer` and `build_model`."""

    def load_tokenizer(self, repo: str, *, revision: str) -> Any: ...
    def load_config(self, repo: str, *, revision: str) -> Any: ...
    def load_pretrained_model(self, repo: str, *, revision: str, config: Any, dtype: torch.dtype) -> torch.nn.Module: ...
    def build_random_model(self, config: Any, *, attn_implementation: str) -> torch.nn.Module: ...


class HuggingFaceHubAdapter:
    """Production `HubModelAdapter` backed by `transformers`."""

    def load_tokenizer(self, repo: str, *, revision: str) -> Any:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(repo, revision=revision)

    def load_config(self, repo: str, *, revision: str) -> Any:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(repo, revision=revision)

    def load_pretrained_model(self, repo: str, *, revision: str, config: Any, dtype: torch.dtype) -> torch.nn.Module:
        from transformers import AutoModelForMaskedLM

        return AutoModelForMaskedLM.from_pretrained(repo, revision=revision, config=config, dtype=dtype)

    def build_random_model(self, config: Any, *, attn_implementation: str) -> torch.nn.Module:
        from transformers import AutoModelForMaskedLM

        return AutoModelForMaskedLM.from_config(config, attn_implementation=attn_implementation)


_DEFAULT_HUB = HuggingFaceHubAdapter()


@dataclass(frozen=True)
class ResumeState:
    """Restored trainer state returned by `load_resume_state`."""

    epoch: int
    step: int
    curves: list[dict[str, Any]]
    terminal_stop_reason: str | None
    resumed: bool


def resolve_device(requested: str = 'auto') -> torch.device:
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def resolve_amp_bf16(requested: bool, device: torch.device) -> bool:
    """Enforce pure float32 on MPS (`transformers 4.57.3` RoPE bug) and allow `amp_bf16` only on CUDA."""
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


def configure_cuda_accelerator(device: torch.device, *, enable_tf32: bool = True) -> dict[str, bool]:
    """Configure CUDA TensorFloat-32 matmul/cuDNN precision and report active TF32 flags (`#621`)."""
    if device.type != 'cuda':
        return {'tf32_matmul': False, 'tf32_cudnn': False}
    flag = bool(enable_tf32)
    torch.backends.cuda.matmul.allow_tf32 = flag
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.allow_tf32 = flag
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high' if flag else 'highest')
    return {
        'tf32_matmul': bool(torch.backends.cuda.matmul.allow_tf32),
        'tf32_cudnn': bool(getattr(getattr(torch.backends, 'cudnn', None), 'allow_tf32', False)),
    }


def _tok_embeddings(model: torch.nn.Module) -> torch.nn.Module | None:
    backbone = getattr(model, 'model', None)
    embeddings = getattr(backbone, 'embeddings', None)
    return getattr(embeddings, 'tok_embeddings', None)


def _clear_embedding_padding_idx(model: torch.nn.Module) -> None:
    emb = _tok_embeddings(model)
    if emb is not None and getattr(emb, 'padding_idx', None) is not None:
        emb.padding_idx = None


def _embeddings_tied(model: torch.nn.Module) -> bool:
    emb = _tok_embeddings(model)
    dec = getattr(model, 'decoder', None)
    if emb is None or dec is None:
        return True
    return emb.weight.data_ptr() == dec.weight.data_ptr()


def _expected_layer_types(global_attn_every_n_layers: int, num_layers: int) -> list[str]:
    n = int(global_attn_every_n_layers)
    return ['full_attention' if (i % n == 0) else 'sliding_attention' for i in range(int(num_layers))]


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _verify_rope_theta_parity(config: Any) -> None:
    local_theta = getattr(config, 'local_rope_theta', None)
    global_theta = getattr(config, 'global_rope_theta', None)
    if (
        local_theta is None
        or global_theta is None
        or float(local_theta) != float(global_theta)
        or float(global_theta) != EXPECTED_ETTIN_ROPE_THETA
    ):
        raise ValueError(
            f'Custom global_attn_every_n_layers requires local_rope_theta == global_rope_theta == '
            f'{EXPECTED_ETTIN_ROPE_THETA}, got local={local_theta!r}, global={global_theta!r}'
        )


def _apply_attention_config(config: Any, global_attn_every_n_layers: int | None) -> list[str] | None:
    if global_attn_every_n_layers is None:
        return list(getattr(config, 'layer_types', ()) or ()) or None
    n = int(global_attn_every_n_layers)
    if n < 1:
        raise ValueError(f'global_attn_every_n_layers must be >= 1, got {n}')
    _verify_rope_theta_parity(config)
    config.global_attn_every_n_layers = n
    layer_types = _expected_layer_types(n, int(getattr(config, 'num_hidden_layers', 0)))
    config.layer_types = layer_types
    return layer_types


def _verify_model_config_invariants(cfg: Any, global_attn_every_n_layers: int | None) -> None:
    if cfg is None:
        return
    if getattr(cfg, 'reference_compile', False) is True:
        raise RuntimeError('ModernBERT reference_compile must be False')
    attn_impl = getattr(cfg, '_attn_implementation', None)
    if attn_impl is not None and attn_impl != 'sdpa':
        raise RuntimeError(f'ModernBERT attention implementation must be "sdpa", got {attn_impl!r}')
    if global_attn_every_n_layers is None:
        return
    n = int(global_attn_every_n_layers)
    if hasattr(cfg, 'local_rope_theta') or hasattr(cfg, 'global_rope_theta'):
        _verify_rope_theta_parity(cfg)
    if hasattr(cfg, 'num_hidden_layers'):
        expected = _expected_layer_types(n, int(cfg.num_hidden_layers))
        if getattr(cfg, 'global_attn_every_n_layers', None) != n or list(getattr(cfg, 'layer_types', ()) or ()) != expected:
            raise RuntimeError(
                f'Attention config mismatch: global_attn_every_n_layers='
                f'{getattr(cfg, "global_attn_every_n_layers", None)!r}, layer_types={getattr(cfg, "layer_types", None)!r}'
            )


def _verify_attention_layers(model: torch.nn.Module, global_attn_every_n_layers: int | None) -> None:
    _verify_model_config_invariants(getattr(model, 'config', None), global_attn_every_n_layers)
    if global_attn_every_n_layers is None:
        return
    n = int(global_attn_every_n_layers)
    layers = getattr(getattr(model, 'model', None), 'layers', None)
    if layers is None:
        return
    for idx, layer in enumerate(layers):
        attn = getattr(layer, 'attn', None)
        if attn is None or not hasattr(attn, 'local_attention'):
            continue
        is_global = (idx % n) == 0
        if is_global and attn.local_attention != (-1, -1):
            raise RuntimeError(f'Layer {idx} expected global local_attention=(-1, -1), got {attn.local_attention}')
        if not is_global and attn.local_attention == (-1, -1):
            raise RuntimeError(f'Layer {idx} expected sliding local_attention, got (-1, -1)')


def enforce_model_invariants(
    model: torch.nn.Module,
    *,
    global_attn_every_n_layers: int | None = None,
) -> None:
    """Enforce ModernBERT attention, `padding_idx=None`, and tied-weight invariants on a model."""
    _verify_attention_layers(model, global_attn_every_n_layers)
    _clear_embedding_padding_idx(model)
    if not _embeddings_tied(model):
        if hasattr(model, 'tie_weights'):
            model.tie_weights()
        if not _embeddings_tied(model):
            raise RuntimeError('ModernBERT input token embeddings and LM decoder weights are not tied')


def load_tokenizer(scale: str = '17m', *, hub: HubModelAdapter | None = None) -> Any:
    """Load the pinned Ettin BPE tokenizer for `scale`."""
    spec = edata.ETTIN_SCALES[scale]
    adapter = _DEFAULT_HUB if hub is None else hub
    return adapter.load_tokenizer(spec.repo, revision=spec.revision)


def build_model(
    scale: str = '17m',
    *,
    init_mode: str = 'pretrained',
    seed: int = 0,
    grad_checkpointing: bool = False,
    global_attn_every_n_layers: int | None = None,
    hub: HubModelAdapter | None = None,
) -> torch.nn.Module:
    """Build a pretrained or random-init ModernBERT model enforcing every Ettin invariant."""
    spec = edata.ETTIN_SCALES[scale]
    adapter = _DEFAULT_HUB if hub is None else hub
    config = adapter.load_config(spec.repo, revision=spec.revision)
    config.reference_compile = False
    config._attn_implementation = 'sdpa'
    _apply_attention_config(config, global_attn_every_n_layers)

    if init_mode == 'pretrained':
        model = adapter.load_pretrained_model(spec.repo, revision=spec.revision, config=config, dtype=torch.float32)
    elif init_mode == 'random':
        torch.manual_seed(int(seed))
        model = adapter.build_random_model(config, attn_implementation='sdpa').to(dtype=torch.float32)
    else:
        raise ValueError(f'init_mode must be "pretrained" or "random", got {init_mode!r}')

    enforce_model_invariants(model, global_attn_every_n_layers=global_attn_every_n_layers)
    if grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def _select_positions(
    tensor: torch.Tensor,
    positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    if isinstance(positions, tuple):
        if len(positions) != 2:
            raise ValueError(f'Coordinate tuple positions must have length 2 (row_idx, col_idx), got {len(positions)}')
        row_idx, col_idx = positions
        return tensor[row_idx.to(device=tensor.device, dtype=torch.long), col_idx.to(device=tensor.device, dtype=torch.long)]
    if positions.dtype == torch.bool:
        if positions.ndim != 2 or tuple(positions.shape) != tuple(tensor.shape[:2]):
            raise ValueError(
                f'Boolean positions mask must match (B, L)={tuple(tensor.shape[:2])}, got {tuple(positions.shape)}'
            )
        return tensor[positions]
    if positions.dtype not in (torch.int64, torch.int32, torch.int16, torch.uint8):
        raise ValueError(f'positions must be bool or integer tensor, got dtype={positions.dtype}')
    idx = positions.to(device=tensor.device, dtype=torch.long)
    if idx.ndim == 1:
        return tensor.index_select(1, idx)
    if idx.ndim == 2:
        if idx.shape[0] != tensor.shape[0]:
            raise ValueError(f'2D positions batch dim {idx.shape[0]} != input batch dim {tensor.shape[0]}')
        batch_idx = torch.arange(tensor.shape[0], device=tensor.device).unsqueeze(1)
        return tensor[batch_idx, idx]
    raise ValueError(f'Integer positions must be 1D (S,) or 2D (B, S), got shape {tuple(idx.shape)}')


def sparse_slot_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Project logits strictly at `positions` (2D bool mask, `(row_idx, col_idx)` tuple, or 1D/2D integer indices)."""
    if attention_mask.ndim != 2:
        raise ValueError(f'ModernBERT requires a 2D (B, L) attention_mask, got shape {tuple(attention_mask.shape)}')
    if hasattr(model, 'model') and hasattr(model, 'head') and hasattr(model, 'decoder'):
        hidden = model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return model.decoder(model.head(_select_positions(hidden, positions)))
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return _select_positions(logits, positions)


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
    logits_fp32 = sparse_slot_logits(model, noised, batch.attention_mask, maskable).float()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits_bf16 = sparse_slot_logits(model, noised, batch.attention_mask, maskable).float()
    if was_training:
        model.train()
    diff = (logits_fp32 - logits_bf16).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    passed = max_diff < float(max_diff_limit)
    if not passed:
        raise RuntimeError(f'CUDA amp_bf16 parity failed: max_logit_diff={max_diff:.4f} >= {max_diff_limit}')
    return {'skipped': False, 'passed': passed, 'max_logit_diff': max_diff, 'mean_logit_diff': mean_diff}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Write strict JSON atomically, mapping non-finite floats (`NaN`, `±Inf`) to `null`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + '\n')
    os.replace(tmp, dst)
    return dst


def atomic_save_torch(path: str | Path, payload: Any) -> Path:
    """Save a PyTorch payload atomically via a temporary file rename."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.pt.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    return dst


def collect_provenance(
    *,
    manifest_path: Path | None = None,
    repo_dir: Path | None = None,
) -> dict[str, str | None]:
    """Return `{'git_commit': ..., 'bundle_sha256': ...}` from git HEAD and optional `bundle_manifest.json`."""
    eff_manifest = Path(__file__).resolve().parents[2] / 'bundle_manifest.json' if manifest_path is None else manifest_path
    manifest: dict[str, Any] | None = None
    if eff_manifest.exists():
        try:
            raw = json.loads(eff_manifest.read_text())
            manifest = raw if isinstance(raw, dict) else None
        except Exception:
            manifest = None

    git_commit: str | None = None
    cwd = Path(__file__).resolve().parent if repo_dir is None else repo_dir
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', '--short=12', 'HEAD'],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            git_commit = out
    except Exception:
        pass
    if git_commit is None and manifest and manifest.get('git_commit'):
        git_commit = str(manifest['git_commit'])

    bundle_sha = str(manifest['bundle_sha256']) if (manifest and manifest.get('bundle_sha256')) else None
    return {'git_commit': git_commit, 'bundle_sha256': bundle_sha}


def save_ema_checkpoint(
    path: str | Path,
    ema_model: torch.nn.Module,
    *,
    scale: str,
    init_mode: str,
    epoch: int,
    step: int,
    best_val_loss: float,
    best_epoch: int | None = None,
    best_metric: str = 'val_loss',
    best_metric_value: float | None = None,
    best_selection_key: Sequence[float] | None = None,
    best_illegal_share: float | None = None,
    best_unreadable_share: float | None = None,
    best_errors_per_team: float | None = None,
    best_val_loss_at_best_epoch: float | None = None,
    guided_decoding_order: str | None = None,
    unguided_decoding_order: str | None = None,
    config: dict[str, Any] | None = None,
    global_attn_every_n_layers: int | None = None,
) -> Path:
    """Persist an audited Ettin EMA checkpoint atomically."""
    spec = edata.ETTIN_SCALES[scale]
    mcfg = getattr(ema_model, 'config', None)
    attn_n = getattr(mcfg, 'global_attn_every_n_layers', global_attn_every_n_layers)
    layer_types = list(getattr(mcfg, 'layer_types', ()) or ()) or None
    cfg_dict = dict(config) if config is not None else {}
    eff_guided_order = guided_decoding_order or cfg_dict.get('guided_decoding_order') or 'confidence'
    eff_unguided_order = unguided_decoding_order or cfg_dict.get('unguided_decoding_order') or 'confidence'
    payload: dict[str, Any] = {
        'model_state_dict': _cpu_state_dict(ema_model),
        'scale': scale,
        'init_mode': init_mode,
        'repo': spec.repo,
        'revision': spec.revision,
        'null_ask': edata.NULL_ASK,
        'global_attn_every_n_layers': attn_n,
        'layer_types': layer_types,
        'epoch': int(epoch),
        'step': int(step),
        'best_epoch': int(epoch if best_epoch is None else best_epoch),
        'best_val_loss': float(best_val_loss),
        'best_val_loss_at_best_epoch': (
            None if best_val_loss_at_best_epoch is None else float(best_val_loss_at_best_epoch)
        ),
        'best_metric': best_metric,
        'best_metric_value': float(best_val_loss if best_metric_value is None else best_metric_value),
        'best_selection_key': None if best_selection_key is None else [float(x) for x in best_selection_key],
        'best_illegal_share': None if best_illegal_share is None else float(best_illegal_share),
        'best_unreadable_share': None if best_unreadable_share is None else float(best_unreadable_share),
        'best_errors_per_team': None if best_errors_per_team is None else float(best_errors_per_team),
        'guided_decoding_order': str(eff_guided_order),
        'unguided_decoding_order': str(eff_unguided_order),
        'config': cfg_dict,
    }
    return atomic_save_torch(path, payload)


def _checkpoint_global_attn(ck: dict[str, Any]) -> int | None:
    raw = ck.get('global_attn_every_n_layers')
    if raw is None and isinstance(ck.get('config'), dict):
        raw = ck['config'].get('global_attn_every_n_layers')
    return None if raw is None else int(raw)


def _resolve_requested_attn(
    ck: dict[str, Any],
    ckpt_path: Path,
    requested_attn_n: int | None,
) -> int | None:
    ck_attn = _checkpoint_global_attn(ck)
    if requested_attn_n is None:
        return ck_attn
    req = int(requested_attn_n)
    if ck_attn is not None:
        if int(ck_attn) != req:
            raise ValueError(
                f'Checkpoint {ckpt_path} global_attn_every_n_layers mismatch: {ck_attn!r} != {req!r}'
            )
        return req
    saved_lt = ck.get('layer_types')
    if saved_lt:
        expected_lt = _expected_layer_types(req, len(saved_lt))
        if list(saved_lt) != expected_lt:
            raise ValueError(
                f'Checkpoint {ckpt_path} layer_types mismatch for global_attn_every_n_layers={req}: {list(saved_lt)!r}'
            )
        return req
    raise ValueError(
        f'Legacy checkpoint {ckpt_path} omits global_attn_every_n_layers (default alternating attention); '
        f'refusing to load with explicit global_attn_every_n_layers={req!r}'
    )


def _verify_loaded_checkpoint_attention(
    model: torch.nn.Module,
    ck: dict[str, Any],
    ckpt_path: Path,
) -> None:
    ck_attn = _checkpoint_global_attn(ck)
    model_cfg = getattr(model, 'config', None)
    model_attn = getattr(model_cfg, 'global_attn_every_n_layers', None)
    if ck_attn is not None and model_attn is not None and int(ck_attn) != int(model_attn):
        raise ValueError(
            f'Checkpoint {ckpt_path} global_attn_every_n_layers mismatch against model: '
            f'checkpoint={ck_attn!r} vs model={model_attn!r}'
        )
    saved_lt = ck.get('layer_types')
    actual_lt = list(getattr(model_cfg, 'layer_types', ()) or ())
    if saved_lt and actual_lt and actual_lt != list(saved_lt):
        raise ValueError(
            f'Checkpoint {ckpt_path} layer_types mismatch: expected {list(saved_lt)!r}, got {actual_lt!r}'
        )


def _build_checkpoint_meta(
    ckpt_path: Path,
    ck: dict[str, Any],
    model: torch.nn.Module,
    *,
    scale: str,
    null_ask: str,
    eff_attn_n: int | None,
) -> dict[str, Any]:
    mcfg = getattr(model, 'config', None)
    ck_cfg = ck.get('config') if isinstance(ck.get('config'), dict) else {}
    return {
        'checkpoint_path': str(ckpt_path),
        'checkpoint_sha256': hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        'scale': scale,
        'init_mode': str(ck.get('init_mode', 'unknown')),
        'repo': str(ck.get('repo', edata.ETTIN_SCALES[scale].repo)),
        'revision': str(ck.get('revision', edata.ETTIN_SCALES[scale].revision)),
        'global_attn_every_n_layers': getattr(mcfg, 'global_attn_every_n_layers', eff_attn_n),
        'layer_types': list(getattr(mcfg, 'layer_types', ()) or ()) or None,
        'epoch': int(ck.get('epoch', -1)),
        'step': int(ck.get('step', -1)),
        'best_epoch': int(ck.get('best_epoch', ck.get('epoch', -1))),
        'best_val_loss': ck.get('best_val_loss'),
        'best_val_loss_at_best_epoch': ck.get('best_val_loss_at_best_epoch'),
        'best_metric': ck.get('best_metric', 'val_loss'),
        'best_metric_value': ck.get('best_metric_value', ck.get('best_val_loss')),
        'best_selection_key': ck.get('best_selection_key'),
        'best_illegal_share': ck.get('best_illegal_share'),
        'best_unreadable_share': ck.get('best_unreadable_share'),
        'best_errors_per_team': ck.get('best_errors_per_team'),
        'guided_decoding_order': str(ck.get('guided_decoding_order') or ck_cfg.get('guided_decoding_order') or 'confidence'),
        'unguided_decoding_order': str(ck.get('unguided_decoding_order') or ck_cfg.get('unguided_decoding_order') or 'confidence'),
        'null_ask': null_ask,
        'shuffle_moves': bool(ck_cfg['shuffle_moves']) if 'shuffle_moves' in ck_cfg else None,
        'val_shuffle_slots': bool(ck_cfg['val_shuffle_slots']) if 'val_shuffle_slots' in ck_cfg else None,
    }


def load_ema_checkpoint(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = 'cpu',
    expected_scale: str | None = None,
    global_attn_every_n_layers: int | None = None,
    grad_checkpointing: bool = False,
    model: torch.nn.Module | None = None,
    hub: HubModelAdapter | None = None,
    eval_mode: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load an Ettin EMA checkpoint via `load_checkpoint`, enforcing every ModernBERT invariant."""
    path = Path(ckpt_path)
    ck = ckpt_io.load_checkpoint(path, trusted_objects=True, map_location='cpu')
    scale = str(ck['scale'])
    if expected_scale is not None and scale != expected_scale:
        raise ValueError(f'Checkpoint {path} scale mismatch: {scale!r} != {expected_scale!r}')
    null_ask = str(ck.get('null_ask', edata.NULL_ASK))
    if null_ask != edata.NULL_ASK:
        raise ValueError(f'Checkpoint {path} used null_ask={null_ask!r}, expected {edata.NULL_ASK!r}')

    eff_attn_n = _resolve_requested_attn(ck, path, global_attn_every_n_layers)

    net = (
        build_model(
            scale,
            init_mode='random',
            seed=0,
            grad_checkpointing=grad_checkpointing,
            global_attn_every_n_layers=eff_attn_n,
            hub=hub,
        )
        if model is None
        else model
    )
    _verify_loaded_checkpoint_attention(net, ck, path)
    net.load_state_dict(ck['model_state_dict'], strict=True)
    enforce_model_invariants(net, global_attn_every_n_layers=eff_attn_n)
    net.to(torch.device(device))
    if eval_mode:
        net.eval()
    meta = _build_checkpoint_meta(path, ck, net, scale=scale, null_ask=null_ask, eff_attn_n=eff_attn_n)
    return net, meta


def peek_checkpoint_epoch(path: str | Path) -> int | None:
    """Return the recorded `epoch` integer from a checkpoint file, or `None` if absent/unreadable."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        return None
    try:
        ck = ckpt_io.load_checkpoint(ckpt_path, trusted_objects=True, map_location='cpu')
        if isinstance(ck, dict) and ck.get('epoch') is not None:
            return int(ck['epoch'])
        return None
    except Exception:
        return None


def _saved_provenance_value(key: str, saved: dict[str, Any]) -> Any:
    if key in saved:
        return saved[key]
    if key == 'stop_metric':
        legacy_best = saved.get('best_metric')
        return legacy_best if legacy_best in _SCALAR_STOP_METRICS else 'val_loss'
    return _LEGACY_PROVENANCE_DEFAULTS.get(key)


def _provenance_value_matches(
    key: str,
    saved: dict[str, Any],
    current: dict[str, Any],
    *,
    is_wsd_constant: bool,
) -> bool:
    saved_val = _saved_provenance_value(key, saved)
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
        f'{k}: saved={_saved_provenance_value(k, saved)!r} vs current={current.get(k)!r}'
        for k in current
        if not _provenance_value_matches(k, saved, current, is_wsd_constant=is_wsd_constant)
    ]
    if mismatches:
        raise ValueError(
            f'Resume checkpoint {resume_path} provenance mismatch (refusing to splice runs): '
            + '; '.join(mismatches)
        )


def save_resume_state(
    resume_path: str | Path,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stopper: Any,
    *,
    epoch: int,
    step: int,
    curves: list[dict[str, Any]],
    provenance: dict[str, Any],
    wandb_run_id: str | None = None,
    control_guard: Any | None = None,
    terminal_stop_reason: str | None = None,
) -> Path:
    """Persist full training resume state atomically (`stopper` may be `TrainingSelection` or `EarlyStopper`)."""
    is_selection = hasattr(stopper, 'stopper') and hasattr(stopper, 'selector')
    return atomic_save_torch(
        resume_path,
        {
            'epoch': int(epoch),
            'step': int(step),
            'provenance': provenance,
            'wandb_run_id': wandb_run_id,
            'model_state_dict': _cpu_state_dict(model),
            'ema_state_dict': _cpu_state_dict(ema_model),
            'optimizer_state_dict': optimizer.state_dict(),
            'stopper_state': stopper.stopper.state_dict() if is_selection else stopper.state_dict(),
            'selection_state': stopper.state_dict() if is_selection else None,
            'control_guard_state': control_guard.state_dict() if control_guard is not None else None,
            'terminal_stop_reason': terminal_stop_reason,
            'curves': curves,
        },
    )


def _reconcile_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Preserve target optimizer's `fused`/`foreach` policy and align `step` tensor device across resume (`#621`)."""
    defaults = getattr(optimizer, 'defaults', None)
    has_fused = isinstance(defaults, dict) and 'fused' in defaults
    has_foreach = isinstance(defaults, dict) and 'foreach' in defaults
    for group in optimizer.param_groups:
        if has_fused:
            group['fused'] = defaults['fused']
        if has_foreach:
            group['foreach'] = defaults['foreach']
        want_device_step = bool(group.get('fused')) or bool(group.get('capturable'))
        for param in group.get('params', ()):
            st = optimizer.state.get(param)
            if not isinstance(st, dict):
                continue
            step_t = st.get('step')
            if isinstance(step_t, torch.Tensor):
                if want_device_step:
                    st['step'] = step_t.to(device=param.device, dtype=torch.float32)
                elif step_t.device.type != 'cpu':
                    st['step'] = step_t.to(device='cpu')


def load_resume_state(
    resume_path: str | Path,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    stopper: Any,
    *,
    device: str | torch.device,
    expected_provenance: dict[str, Any],
    control_guard: Any | None = None,
) -> ResumeState:
    """Restore training state from `resume_path` via `load_checkpoint`, checking provenance strictly."""
    path = Path(resume_path)
    if not path.exists():
        return ResumeState(epoch=0, step=0, curves=[], terminal_stop_reason=None, resumed=False)
    ck = ckpt_io.load_checkpoint(path, trusted_objects=True, map_location='cpu')
    _verify_resume_provenance(ck.get('provenance'), expected_provenance, path)
    dev = torch.device(device)
    model.load_state_dict(ck['model_state_dict'])
    ema_model.load_state_dict(ck['ema_state_dict'])
    model.to(dev)
    ema_model.to(dev)
    optimizer.load_state_dict(ck['optimizer_state_dict'])
    _reconcile_optimizer_state(optimizer)
    if hasattr(stopper, 'load_legacy_stopper_state'):
        if isinstance(ck.get('selection_state'), dict):
            stopper.load_state_dict(ck['selection_state'])
        else:
            stopper.load_legacy_stopper_state(ck['stopper_state'])
    else:
        stopper.load_state_dict(ck['stopper_state'])
    if control_guard is not None:
        control_guard.load_state_dict(ck.get('control_guard_state'))
    term_reason = ck.get('terminal_stop_reason')
    return ResumeState(
        epoch=int(ck['epoch']),
        step=int(ck['step']),
        curves=list(ck.get('curves', ())),
        terminal_stop_reason=str(term_reason) if term_reason else None,
        resumed=True,
    )
