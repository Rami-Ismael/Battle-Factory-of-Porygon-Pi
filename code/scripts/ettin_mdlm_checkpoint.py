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
import weakref
from collections.abc import Callable, Sequence
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_data as edata
import ettin_mdlm_precision as eprec

EXPECTED_ETTIN_ROPE_THETA = 160000.0

_LEGACY_PROVENANCE_DEFAULTS: dict[str, Any] = {
    'lr_schedule': 'gidd_cosine',
    'adam_beta2': 0.98,
    'best_metric': 'val_loss',
    'stop_metric': 'val_loss',
    'global_attn_every_n_layers': None,
    'mask_mix': [0.0, 0.0, 1.0],
    'loss_weighting': 'weighted_ce',
    'init_from_checkpoint': None,
    'guided_decoding_order': 'confidence',
    'unguided_decoding_order': 'confidence',
    'weights_mode': 'fp32',
    'mask_noise_source': 'device',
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
        from transformers import AutoModelForMaskedLM, PreTrainedModel

        kwargs: dict[str, Any] = {'revision': revision, 'config': config, 'dtype': dtype}
        if hasattr(PreTrainedModel, 'set_use_kernels'):
            kwargs['use_kernels'] = False
        return AutoModelForMaskedLM.from_pretrained(repo, **kwargs)

    def build_random_model(self, config: Any, *, attn_implementation: str) -> torch.nn.Module:
        from transformers import AutoModelForMaskedLM

        return AutoModelForMaskedLM.from_config(config, attn_implementation=attn_implementation)


_DEFAULT_HUB = HuggingFaceHubAdapter()


class ResumeState(BaseModel):
    """Restored trainer state returned by `load_resume_state`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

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


COMPILE_MODES: tuple[str, ...] = ('default', 'max-autotune-no-cudagraphs')


class _CompiledModelHandles(BaseModel):
    """Non-mutating sidecar holding compiled callables so `model.state_dict()` stays 100% unwrapped (`#622`, `#624`).

    Callables accept `base` as an explicit first argument so registry values hold zero strong references
    back to the `WeakKeyDictionary` key. Separate eval (`no_grad`) static-shape handles avoid mixing
    autograd and inference guards in TorchDynamo's cache across 324-pass decoding and validation.
    """

    model_config = ConfigDict(frozen=True, extra='forbid', arbitrary_types_allowed=True)

    backbone_unpadded: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]
    backbone_masked: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor | None], torch.Tensor]
    eval_backbone_unpadded: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor]
    eval_backbone_masked: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor | None], torch.Tensor]
    chunk_head_ce: (
        Callable[[torch.nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]
        | None
    )
    mode: str
    compile_lm_head_chunk: bool


_COMPILED_MODEL_HANDLES: weakref.WeakKeyDictionary[torch.nn.Module, _CompiledModelHandles] = (
    weakref.WeakKeyDictionary()
)


def unwrap_compiled_model(module: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying unwrapped `nn.Module` beneath any `torch.compile` `_orig_mod` chain."""
    cur = module
    seen: set[int] = set()
    while hasattr(cur, '_orig_mod') and isinstance(getattr(cur, '_orig_mod'), torch.nn.Module):
        if id(cur) in seen:
            break
        seen.add(id(cur))
        cur = getattr(cur, '_orig_mod')
    return cur


def resolve_torch_compile(requested: bool | None, device: torch.device) -> tuple[bool, str]:
    """Resolve CUDA `torch.compile` policy with automatic safe fallback to eager on MPS/CPU (`#622`)."""
    if requested is False:
        return False, 'disabled'
    if device.type != 'cuda':
        return False, f'eager_fallback_{device.type}'
    if not hasattr(torch, 'compile'):
        return False, 'torch_compile_unavailable'
    return True, 'cuda_inductor'


def _is_modernbert_backbone(model: torch.nn.Module) -> bool:
    base = unwrap_compiled_model(model)
    if not (hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder')):
        return False
    cfg = getattr(base, 'config', None)
    if getattr(cfg, 'model_type', None) == 'modernbert':
        return True
    backbone = unwrap_compiled_model(base.model)
    return type(backbone).__name__ == 'ModernBertModel'


def _is_all_full_attention(model: torch.nn.Module) -> bool:
    if not _is_modernbert_backbone(model):
        return False
    base = unwrap_compiled_model(model)
    layer_types = getattr(getattr(base, 'config', None), 'layer_types', None)
    if layer_types:
        return all(lt == 'full_attention' for lt in layer_types)
    backbone = unwrap_compiled_model(base.model)
    layers = getattr(backbone, 'layers', None)
    if layers:
        if all(getattr(layer, 'attention_type', None) is not None for layer in layers):
            return all(getattr(layer, 'attention_type', None) == 'full_attention' for layer in layers)
        return all(getattr(getattr(layer, 'attn', None), 'local_attention', None) == (-1, -1) for layer in layers)
    return getattr(getattr(base, 'config', None), 'global_attn_every_n_layers', None) == 1


def supports_unpadded_sdpa_fast_path(model: torch.nn.Module) -> bool:
    """Return True when `model` is a ModernBERT SDPA backbone that supports zero-mask unpadded dispatch."""
    if not _is_modernbert_backbone(model):
        return False
    base = unwrap_compiled_model(model)
    attn_impl = getattr(getattr(base, 'config', None), '_attn_implementation', None)
    return attn_impl in (None, 'sdpa')


def _unpadded_attention_mask_arg(model: torch.nn.Module) -> dict[str, None] | None:
    """Skip ModernBERT v5 4D mask creation when all tokens are unpadded (`{'full_attention': None}` or `None`)."""
    return {'full_attention': None} if _is_all_full_attention(model) else None


def _modernbert_unpadded_hidden(base: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run ModernBERT backbone for unpadded inputs with zero 4D full-attention mask materialization (`#622`).

    Supports both `transformers 4.x` (bypasses `_update_attention_mask`'s `[B, 1, L, L]` float32 mask allocations so
    SDPA receives `attn_mask=None` and dispatches FlashAttention-2) and `transformers 5.x` (`{'full_attention': None}`).
    """
    backbone = unwrap_compiled_model(base.model)
    all_full = _is_all_full_attention(base)
    if hasattr(backbone, '_update_attention_mask'):
        seq_len = int(input_ids.shape[1])
        device = input_ids.device
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        hidden_states = backbone.embeddings(input_ids=input_ids)
        sliding_window_mask: torch.Tensor | None = None
        if not all_full:
            rows = torch.arange(seq_len, device=device).unsqueeze(0)
            window = torch.abs(rows - rows.T) <= (int(backbone.config.local_attention) // 2)
            sliding_window_mask = window.unsqueeze(0).unsqueeze(0)
        for encoder_layer in backbone.layers:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask=None,
                sliding_window_mask=sliding_window_mask,
                position_ids=position_ids,
            )[0]
        return backbone.final_norm(hidden_states)
    mask_arg = {'full_attention': None} if all_full else None
    return backbone(input_ids=input_ids, attention_mask=mask_arg).last_hidden_state


def is_model_compiled(model: torch.nn.Module) -> bool:
    """Return True when `model` has active compiled backbone handles registered."""
    return unwrap_compiled_model(model) in _COMPILED_MODEL_HANDLES


def uncompile_model(model: torch.nn.Module) -> None:
    """Remove any registered compiled handles for `model` without touching its weights or state dict."""
    _COMPILED_MODEL_HANDLES.pop(unwrap_compiled_model(model), None)


def get_compiled_chunk_head_ce(
    model: torch.nn.Module,
) -> (
    Callable[[torch.nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]
    | None
):
    """Return the compiled fixed-size chunk LM-head + float32 CE callable for `model`, or `None`."""
    handle = _COMPILED_MODEL_HANDLES.get(unwrap_compiled_model(model))
    return None if handle is None else handle.chunk_head_ce


def _compiled_backbone_unpadded_impl(base: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    return _modernbert_unpadded_hidden(base, input_ids)


def _compiled_backbone_masked_impl(
    base: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    return base.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def block_mask_logit(logits: torch.Tensor, mask_id: int) -> torch.Tensor:
    """MDLM SUBS zero-masking (`kuleshov-group/mdlm` `_subs_parameterization`): the clean token is never `[MASK]`."""
    return logits.index_fill(-1, torch.tensor([int(mask_id)], device=logits.device), float('-inf'))


def _compiled_chunk_head_ce_impl(
    base: torch.nn.Module,
    h_c: torch.Tensor,
    labels_c: torch.Tensor,
    weights_c: torch.Tensor,
    denom: torch.Tensor,
    mask_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_c = base.decoder(base.head(h_c))
    ce_c = F.cross_entropy(block_mask_logit(logits_c.float(), mask_id), labels_c, reduction='none')
    loss_c = (ce_c * weights_c).sum() / denom
    return ce_c, loss_c


def _compile_ineligibility_reason(
    base: torch.nn.Module,
    *,
    device: torch.device,
    enabled: bool,
    allow_non_cuda: bool,
) -> str | None:
    if not enabled:
        return 'disabled'
    if not allow_non_cuda:
        can_compile, reason = resolve_torch_compile(True, device)
        if not can_compile:
            return reason
    elif not hasattr(torch, 'compile'):
        return 'torch_compile_unavailable'
    if not (hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder')):
        return 'unsupported_model_structure'
    return None


def compile_model(
    model: torch.nn.Module,
    *,
    device: torch.device,
    enabled: bool = True,
    mode: str = 'default',
    compile_lm_head_chunk: bool = True,
    backend: str | None = None,
    _allow_non_cuda: bool = False,
) -> dict[str, Any]:
    """Register non-mutating `torch.compile` handles for `model.model` (and optional fixed-size LM-head CE chunks).

    Leaves `model` completely unwrapped so `state_dict()`, `load_state_dict()`, `copy.deepcopy()`,
    `build_optimizer()`, EMA checkpoints, and resume checkpoints never see `_orig_mod.` keys.
    Automatically falls back to eager on Apple MPS or CPU.
    """
    base = unwrap_compiled_model(model)
    if mode not in COMPILE_MODES:
        raise ValueError(f'compile mode must be one of {COMPILE_MODES}, got {mode!r}')
    skip_reason = _compile_ineligibility_reason(
        base, device=device, enabled=enabled, allow_non_cuda=_allow_non_cuda,
    )
    if skip_reason is not None:
        uncompile_model(base)
        return {'compiled': False, 'reason': skip_reason, 'mode': mode, 'compile_lm_head_chunk': False}

    compile_kw: dict[str, Any] = {'backend': backend} if backend is not None else {'mode': mode}
    eval_compile_kw: dict[str, Any] = {**compile_kw, 'dynamic': False}
    compiled_chunk_fn = (
        torch.compile(_compiled_chunk_head_ce_impl, **compile_kw) if compile_lm_head_chunk else None
    )
    _COMPILED_MODEL_HANDLES[base] = _CompiledModelHandles(
        backbone_unpadded=torch.compile(_compiled_backbone_unpadded_impl, **compile_kw),
        backbone_masked=torch.compile(_compiled_backbone_masked_impl, **compile_kw),
        eval_backbone_unpadded=torch.compile(_compiled_backbone_unpadded_impl, **eval_compile_kw),
        eval_backbone_masked=torch.compile(_compiled_backbone_masked_impl, **eval_compile_kw),
        chunk_head_ce=compiled_chunk_fn,
        mode=mode,
        compile_lm_head_chunk=bool(compile_lm_head_chunk),
    )
    return {
        'compiled': True,
        'reason': 'cuda_inductor' if backend is None else f'backend_{backend}',
        'mode': mode,
        'compile_lm_head_chunk': bool(compile_lm_head_chunk),
    }


def _tok_embeddings(model: torch.nn.Module) -> torch.nn.Module | None:
    base = unwrap_compiled_model(model)
    backbone = unwrap_compiled_model(base.model) if hasattr(base, 'model') else None
    embeddings = getattr(backbone, 'embeddings', None)
    return getattr(embeddings, 'tok_embeddings', None)


def _clear_embedding_padding_idx(model: torch.nn.Module) -> None:
    emb = _tok_embeddings(model)
    if emb is not None and getattr(emb, 'padding_idx', None) is not None:
        emb.padding_idx = None


def _embeddings_tied(model: torch.nn.Module) -> bool:
    base = unwrap_compiled_model(model)
    emb = _tok_embeddings(base)
    dec = getattr(base, 'decoder', None)
    if emb is None or dec is None:
        return True
    return emb.weight.data_ptr() == dec.weight.data_ptr()


def _expected_layer_types(global_attn_every_n_layers: int, num_layers: int) -> list[str]:
    n = int(global_attn_every_n_layers)
    return ['full_attention' if (i % n == 0) else 'sliding_attention' for i in range(int(num_layers))]


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    base = unwrap_compiled_model(module)
    return {k.replace('._orig_mod.', '.'): v.detach().cpu() for k, v in base.state_dict().items()}


def _cpu_ema_state_dict(ema_model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """`_cpu_state_dict` with bfloat16 tensors upcast exactly to float32 (`#629`).

    Only the `bf16_full` weights mode keeps a bf16 EMA; storing it as float32 lets every EMA checkpoint load into a
    float32 model as before, and `load_state_dict` into a bf16 EMA rounds it back exactly on resume. A float32 EMA
    is saved unchanged.
    """
    return {
        k: (v.float() if v.dtype == torch.bfloat16 else v) for k, v in _cpu_state_dict(ema_model).items()
    }


def _extract_rope_thetas(config: Any) -> tuple[Any, Any]:
    """Read `(local_rope_theta, global_rope_theta)` from either `transformers` 4.x or 5.x ModernBERT configs."""
    local_theta = getattr(config, 'local_rope_theta', None)
    global_theta = getattr(config, 'global_rope_theta', None)
    rope_params = getattr(config, 'rope_parameters', None)
    if isinstance(rope_params, dict):
        sliding = rope_params.get('sliding_attention')
        full = rope_params.get('full_attention')
        if local_theta is None and isinstance(sliding, dict):
            local_theta = sliding.get('rope_theta')
        if global_theta is None and isinstance(full, dict):
            global_theta = full.get('rope_theta')
        if local_theta is None and 'rope_theta' in rope_params:
            local_theta = rope_params.get('rope_theta')
        if global_theta is None and 'rope_theta' in rope_params:
            global_theta = rope_params.get('rope_theta')
    return local_theta, global_theta


def _verify_rope_theta_parity(config: Any) -> None:
    local_theta, global_theta = _extract_rope_thetas(config)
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
    if (
        hasattr(cfg, 'local_rope_theta')
        or hasattr(cfg, 'global_rope_theta')
        or isinstance(getattr(cfg, 'rope_parameters', None), dict)
    ):
        _verify_rope_theta_parity(cfg)
    if hasattr(cfg, 'num_hidden_layers'):
        expected = _expected_layer_types(n, int(cfg.num_hidden_layers))
        if getattr(cfg, 'global_attn_every_n_layers', None) != n or list(getattr(cfg, 'layer_types', ()) or ()) != expected:
            raise RuntimeError(
                f'Attention config mismatch: global_attn_every_n_layers='
                f'{getattr(cfg, "global_attn_every_n_layers", None)!r}, layer_types={getattr(cfg, "layer_types", None)!r}'
            )


def _verify_attention_layers(model: torch.nn.Module, global_attn_every_n_layers: int | None) -> None:
    base = unwrap_compiled_model(model)
    _verify_model_config_invariants(getattr(base, 'config', None), global_attn_every_n_layers)
    if global_attn_every_n_layers is None:
        return
    n = int(global_attn_every_n_layers)
    backbone = unwrap_compiled_model(base.model) if hasattr(base, 'model') else None
    layers = getattr(backbone, 'layers', None)
    if layers is None:
        return
    for idx, layer in enumerate(layers):
        is_global = (idx % n) == 0
        layer_attn_type = getattr(layer, 'attention_type', None)
        if layer_attn_type is not None:
            expected_type = 'full_attention' if is_global else 'sliding_attention'
            if layer_attn_type != expected_type:
                raise RuntimeError(f'Layer {idx} expected attention_type={expected_type!r}, got {layer_attn_type!r}')
            continue
        attn = getattr(layer, 'attn', None)
        if attn is None or not hasattr(attn, 'local_attention'):
            continue
        if is_global and attn.local_attention != (-1, -1):
            raise RuntimeError(f'Layer {idx} expected global local_attention=(-1, -1), got {attn.local_attention}')
        if not is_global and attn.local_attention == (-1, -1):
            raise RuntimeError(f'Layer {idx} expected sliding local_attention, got (-1, -1)')


def enforce_model_invariants(
    model: torch.nn.Module,
    *,
    global_attn_every_n_layers: int | None = None,
) -> None:
    """Enforce ModernBERT attention, `padding_idx=None`, Hub-kernel opt-out, and tied-weight invariants on a model."""
    base = unwrap_compiled_model(model)
    if getattr(base, 'use_kernels', False):
        base.use_kernels = False
    _verify_attention_layers(base, global_attn_every_n_layers)
    _clear_embedding_padding_idx(base)
    if not _embeddings_tied(base):
        if hasattr(base, 'tie_weights'):
            base.tie_weights()
        if not _embeddings_tied(base):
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


def _backbone_hidden_eager(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    unpadded: bool = False,
) -> torch.Tensor:
    base = unwrap_compiled_model(model)
    if attention_mask is not None and attention_mask.ndim != 2:
        raise ValueError(f'ModernBERT requires a 2D (B, L) attention_mask, got shape {tuple(attention_mask.shape)}')
    if unpadded and supports_unpadded_sdpa_fast_path(base):
        return _modernbert_unpadded_hidden(base, input_ids)
    return base.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def backbone_hidden(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    unpadded: bool = False,
) -> torch.Tensor:
    """Run the ModernBERT backbone with unpadded SDPA fast path and optional CUDA `torch.compile` (`#622`)."""
    base = unwrap_compiled_model(model)
    if attention_mask is not None and attention_mask.ndim != 2:
        raise ValueError(f'ModernBERT requires a 2D (B, L) attention_mask, got shape {tuple(attention_mask.shape)}')
    handle = _COMPILED_MODEL_HANDLES.get(base)
    if handle is not None:
        is_eval_path = not torch.is_grad_enabled()
        if unpadded and supports_unpadded_sdpa_fast_path(base):
            fn = handle.eval_backbone_unpadded if is_eval_path else handle.backbone_unpadded
            return fn(base, input_ids)
        fn_m = handle.eval_backbone_masked if is_eval_path else handle.backbone_masked
        return fn_m(base, input_ids, attention_mask)
    return _backbone_hidden_eager(base, input_ids, attention_mask, unpadded=unpadded)


def sparse_slot_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    unpadded: bool = False,
) -> torch.Tensor:
    """Project logits strictly at `positions` (2D bool mask, `(row_idx, col_idx)` tuple, or 1D/2D integer indices)."""
    if attention_mask.ndim != 2:
        raise ValueError(f'ModernBERT requires a 2D (B, L) attention_mask, got shape {tuple(attention_mask.shape)}')
    base = unwrap_compiled_model(model)
    if hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder'):
        hidden = backbone_hidden(base, input_ids, attention_mask, unpadded=unpadded)
        return base.decoder(base.head(_select_positions(hidden, positions)))
    logits = base(input_ids=input_ids, attention_mask=attention_mask).logits
    return _select_positions(logits, positions)


@torch.no_grad()
def verify_cuda_bf16_parity(
    model: torch.nn.Module,
    batch: edata.EttinBatch,
    *,
    mask_id: int,
    max_diff_limit: float = 0.5,
) -> dict[str, Any]:
    """Assert CUDA `amp_bf16` (compiled when active) logits match eager `float32` within `max_diff_limit` (`#502`, `#622`)."""
    device = batch.input_ids.device
    if device.type != 'cuda':
        return {'skipped': True, 'reason': f'device is {device.type}, not cuda'}
    base = unwrap_compiled_model(model)
    compiled = is_model_compiled(base)
    was_training = base.training
    base.eval()
    maskable = batch.labels != -100
    noised = torch.where(maskable, torch.full_like(batch.input_ids, int(mask_id)), batch.input_ids)
    # Reference is always eager pure float32 with the explicit 2D attention mask.
    if hasattr(base, 'model') and hasattr(base, 'head') and hasattr(base, 'decoder'):
        hidden_fp32 = _backbone_hidden_eager(base, noised, batch.attention_mask, unpadded=False)
        logits_fp32 = base.decoder(base.head(_select_positions(hidden_fp32, maskable))).float()
    else:
        logits_fp32 = sparse_slot_logits(base, noised, batch.attention_mask, maskable, unpadded=False).float()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits_bf16 = sparse_slot_logits(
            base, noised, batch.attention_mask, maskable, unpadded=batch.all_unpadded,
        ).float()
    if was_training:
        base.train()
    diff = (logits_fp32 - logits_bf16).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    passed = max_diff < float(max_diff_limit)
    if not passed:
        raise RuntimeError(
            f'CUDA amp_bf16 parity failed (compiled={compiled}): max_logit_diff={max_diff:.4f} >= {max_diff_limit}'
        )
    return {
        'skipped': False,
        'passed': passed,
        'compiled': compiled,
        'max_logit_diff': max_diff,
        'mean_logit_diff': mean_diff,
    }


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
        'model_state_dict': _cpu_ema_state_dict(ema_model),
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
    if key == 'loss_weighting' and key in saved:
        return edata.LEGACY_LOSS_WEIGHTING_ALIASES.get(saved[key], saved[key])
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


def _resume_weights_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | eprec.WeightPrecision,
) -> dict[str, Any]:
    """Model weights and optimizer state for a resume file.

    A plain optimizer or an `fp32` `WeightPrecision` writes the pre-`#629` keys (`model_state_dict`,
    `optimizer_state_dict` as a plain AdamW state). bf16 modes write the float32 "true" weights and the precision
    object's own state (`precision_state`) instead, so a resume restores masters, moments and rounding RNG.
    """
    if not isinstance(optimizer, eprec.WeightPrecision):
        return {'model_state_dict': _cpu_state_dict(model), 'optimizer_state_dict': optimizer.state_dict()}
    if optimizer.mode == 'fp32':
        return {
            'weights_mode': 'fp32',
            'model_state_dict': _cpu_state_dict(model),
            'optimizer_state_dict': optimizer.adamw.state_dict(),
        }
    return {
        'weights_mode': optimizer.mode,
        'model_state_dict': optimizer.float32_state_dict(),
        'precision_state': optimizer.state_dict(),
    }


def _load_resume_weights(
    ck: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | eprec.WeightPrecision,
    resume_path: Path,
) -> None:
    saved_mode = str(ck.get('weights_mode') or 'fp32')
    current_mode = optimizer.mode if isinstance(optimizer, eprec.WeightPrecision) else 'fp32'
    if saved_mode != current_mode:
        raise ValueError(
            f'Resume checkpoint {resume_path} was written with weights_mode={saved_mode!r} but this run uses '
            f'weights_mode={current_mode!r}; resuming across weight modes is not supported'
        )
    if isinstance(optimizer, eprec.WeightPrecision) and current_mode != 'fp32':
        optimizer.load_float32_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['precision_state'])
        return
    unwrap_compiled_model(model).load_state_dict(ck['model_state_dict'])
    torch_optimizer = optimizer.adamw if isinstance(optimizer, eprec.WeightPrecision) else optimizer
    torch_optimizer.load_state_dict(ck['optimizer_state_dict'])
    _reconcile_optimizer_state(torch_optimizer)


def save_resume_state(
    resume_path: str | Path,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | eprec.WeightPrecision,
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
    """Persist full training resume state atomically (`stopper` may be `TrainingSelection` or `EarlyStopper`).

    `optimizer` is a `torch.optim.Optimizer` or the trainer's `WeightPrecision` (see `_resume_weights_payload`).
    """
    is_selection = hasattr(stopper, 'stopper') and hasattr(stopper, 'selector')
    return atomic_save_torch(
        resume_path,
        {
            'epoch': int(epoch),
            'step': int(step),
            'provenance': provenance,
            'wandb_run_id': wandb_run_id,
            **_resume_weights_payload(model, optimizer),
            'ema_state_dict': _cpu_ema_state_dict(ema_model),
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
    optimizer: torch.optim.Optimizer | eprec.WeightPrecision,
    stopper: Any,
    *,
    device: str | torch.device,
    expected_provenance: dict[str, Any],
    control_guard: Any | None = None,
) -> ResumeState:
    """Restore training state from `resume_path` via `load_checkpoint`, checking provenance and weights mode strictly."""
    path = Path(resume_path)
    if not path.exists():
        return ResumeState(epoch=0, step=0, curves=[], terminal_stop_reason=None, resumed=False)
    ck = ckpt_io.load_checkpoint(path, trusted_objects=True, map_location='cpu')
    _verify_resume_provenance(ck.get('provenance'), expected_provenance, path)
    dev = torch.device(device)
    base_model = unwrap_compiled_model(model)
    base_ema = unwrap_compiled_model(ema_model)
    base_model.to(dev)
    base_ema.to(dev)
    _load_resume_weights(ck, base_model, optimizer, path)
    base_ema.load_state_dict(ck['ema_state_dict'])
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
