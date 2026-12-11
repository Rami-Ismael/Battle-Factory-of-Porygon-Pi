"""Weight precision modes for the Pretrained Ettin masked-diffusion trainer and profiler (`#629`).

Five flag-selected modes behind one object, so call sites carry no mode branches:

- `fp32`: today's run. Float32 weights, `ettin_mdlm_train.build_optimizer` (fused AdamW on CUDA),
  `torch.nn.utils.clip_grad_norm_` and `ettin_mdlm_train.update_ema`, called exactly as `_train_one_epoch` calls them.
- `bf16_sr`: the model's parameters are bfloat16. AdamW runs in float32 on flat buffers (float32 moments) and the
  new weights are written back to bfloat16 with unbiased stochastic rounding, so updates far below one bf16 ulp
  still move the weights in expectation.
- `bf16_master`: the model's parameters are bfloat16 for forward/backward; the optimizer owns float32 master
  weights (taken from the float32 model before the cast) and runs `build_optimizer`'s AdamW on them (fused on
  CUDA). After each step the masters are rounded to nearest into the bf16 model.
- `bf16_nearest` (diagnostic): `bf16_sr` with round-to-nearest write-back instead of stochastic rounding. Updates
  below half a bf16 ulp are lost every step, so it is the positive control showing whether low learning-rate
  underflow is visible at all in a comparison.
- `bf16_full` (unsafe diagnostic): bfloat16 weights, AdamW state and EMA. The profiler's unsafe bf16 reference
  (`ettin_mdlm_profile.UnsafeBf16Reference`) trained end to end: AdamW (fused on CUDA) runs directly on the bf16
  parameters, so both moments are bf16 and every update rounds to nearest; `clip_grad_norm_` runs on the bf16
  gradients; the EMA model is bf16, starts from the bf16-rounded weights and is updated in bf16. Nothing float32
  survives, so per-step changes below half a bf16 ulp are lost in the weights, the moments and the EMA. It
  measures what full bf16 training does to quality; do not use it for real runs.

In the bf16 modes the forward/backward runs on native bf16 weights without `torch.amp.autocast`; the caller must
pass `use_amp_bf16=False` to the objective. Only parameters are cast; floating buffers (RoPE `inv_freq`) stay
float32 (the profiler's unsafe reference also casts them). The EMA model is float32 in every mode except
`bf16_full`, whose EMA is bf16 (`ema_dtype`); checkpoints still store it upcast to float32, which is exact. Apple
MPS stays float32 (`resolve_weights_mode`).

Per-step call order replacing `clip_grad_norm_ / optimizer.step() / zero_grad / update_ema`:

    precision.zero_grad(set_to_none=True)
    loss.backward()                                   # via objective.accumulate_step
    for group in precision.param_groups: group['lr'] = lr
    grad_norm = precision.clip_grad_norm(max_norm)    # float32 norm, returns a device tensor
    precision.step()
    precision.zero_grad(set_to_none=True)
    step += 1
    precision.update_ema(ema_model, step=step, decay=decay, ema_params=ema_params)

Kernel launches per optimizer step (expected on CUDA, not measured here; `fp32` baseline is about 8:
`clip_grad_norm_` foreach norm/stack/norm/clamp/mul, one fused AdamW, one `_foreach_lerp_`):

- `bf16_master` about 10: `_foreach_copy_` bf16 grads -> float32 master grads, the same `clip_grad_norm_`, fused
  AdamW on the masters, `_foreach_copy_` masters -> bf16 params (round to nearest), `_foreach_lerp_` EMA.
  Extra traffic over `fp32` is about 12 bytes per parameter (two dtype-converting copies).
- `bf16_sr` about 22, all on flat buffers or one multi-tensor `_foreach_copy_`: gather grads (1), norm and clip
  (4), gather weights upcast (1), moments (3), denominator (3), decay and update per group (4), stochastic
  rounding (randint, add, and, isfinite, where: 5), scatter to params (1); EMA one `_foreach_lerp_`. About 80
  bytes per parameter of memory traffic, roughly 4-5 ms per step at 17M parameters on an L4 (300 GB/s), against
  about 2 ms for the fused float32 step. No Python loop over parameters runs per step except building grad lists.
- `bf16_nearest` about 17: `bf16_sr` without the five stochastic-rounding kernels; the scatter to params rounds.
- `bf16_full` about 8, as `fp32`: the same kernels on bf16 tensors, so about half of `fp32`'s memory traffic.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

WEIGHTS_MODES: tuple[str, ...] = ('fp32', 'bf16_sr', 'bf16_master', 'bf16_nearest', 'bf16_full')
STATE_FORMAT_VERSION = 1

_ADAM_BETA1 = 0.9
_ADAM_EPS = 1e-6
_BF16_DROPPED_BITS_SPAN = 1 << 16
_KEEP_BF16_BITS_MASK = -(1 << 16)  # 0xFFFF0000 as int32: clears the 16 mantissa bits bf16 drops


def resolve_weights_mode(requested: str, device: torch.device) -> str:
    """Validate `requested` for `device`: bf16 modes are forbidden on MPS and need bf16 support on CUDA.

    CPU accepts bf16 modes so the unit tests run on a laptop; production runs use CUDA. Unlike
    `resolve_amp_bf16`, an unsupported request raises instead of falling back, so a comparison arm never
    silently trains in float32.
    """
    mode = str(requested)
    if mode not in WEIGHTS_MODES:
        raise ValueError(f'weights_mode must be one of {WEIGHTS_MODES}, got {mode!r}')
    if mode == 'fp32':
        return mode
    if device.type == 'mps':
        raise ValueError(
            f'weights_mode={mode} is forbidden on MPS due to the transformers 4.57.3 ModernBertRotaryEmbedding '
            'RoPE bug; run MPS with weights_mode=fp32'
        )
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError(f'weights_mode={mode} needs a CUDA device with bfloat16 support; use weights_mode=fp32')
    return mode


def stochastic_round_bf16(values: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Round float32 `values` to bfloat16 with unbiased stochastic rounding: E[result] = values, exact if representable.

    Draws come from `generator` (on the values' device), so a seeded generator reproduces the rounding.
    """
    if values.dtype != torch.float32:
        raise TypeError(f'stochastic_round_bf16 expects float32 values, got {values.dtype}')
    source = values.contiguous()
    scratch = torch.empty(source.shape, dtype=torch.int32, device=source.device)
    return _stochastic_round_into(source, scratch, generator).to(torch.bfloat16)


def _stochastic_round_into(values: torch.Tensor, scratch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Write SR(values) into `scratch` (contiguous int32, same shape) and return it viewed as float32.

    A finite float32 is sign | 31 magnitude bits M, and its value is affine in M between two consecutive bf16
    values (both lie in one binade, or the upper one is the next binade's first value). Adding r uniform in
    [0, 2^16) to M and clearing the low 16 bits moves up one bf16 step with probability f / 2^16, where f is
    the dropped part of M, so the expectation is the input. Negative numbers round their magnitude the same
    way; the carry never reaches the sign bit for finite inputs (the largest finite float32 carries into +-inf,
    the correct next value). Representable inputs have f = 0 and are unchanged. `.to(bfloat16)` of the result
    is exact. Inf and NaN inputs are copied through unchanged, since NaN bit patterns can carry into the sign
    bit or round onto inf.
    """
    torch.randint(0, _BF16_DROPPED_BITS_SPAN, values.shape, generator=generator, out=scratch)
    scratch.add_(values.view(torch.int32)).bitwise_and_(_KEEP_BF16_BITS_MASK)
    rounded = scratch.view(torch.float32)
    torch.where(torch.isfinite(values), rounded, values, out=rounded)
    return rounded


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    """`build_optimizer`'s rule: biases, norms and tensors with ndim < 2 get no weight decay."""
    return param.ndim < 2 or 'norm' in name.lower() or name.endswith('.bias')


def _strip_compiled_prefix(key: str) -> str:
    """State-dict keys without `torch.compile` wrappers, as `ettin_mdlm_checkpoint._cpu_state_dict` saves them."""
    key = key.replace('._orig_mod.', '.')
    return key.removeprefix('_orig_mod.')


def _train_module() -> Any:
    """`ettin_mdlm_train`, imported lazily because it imports this module."""
    import ettin_mdlm_train

    return ettin_mdlm_train


def _build_adamw(
    named_params: Sequence[tuple[str, torch.nn.Parameter]], *, lr: float, weight_decay: float, beta2: float
) -> torch.optim.AdamW:
    """`build_optimizer`'s AdamW (same groups by name, betas, eps, fused on CUDA) over arbitrary parameters."""
    decay = [p for name, p in named_params if not _is_no_decay(name, p)]
    no_decay = [p for name, p in named_params if _is_no_decay(name, p)]
    groups = [
        {'params': decay, 'weight_decay': float(weight_decay)},
        {'params': no_decay, 'weight_decay': 0.0},
    ]
    betas = (_ADAM_BETA1, float(beta2))
    if named_params and all(p.is_cuda for _, p in named_params):
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=_ADAM_EPS, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=_ADAM_EPS)


def _load_optimizer_state(optimizer: torch.optim.Optimizer, saved: Mapping[str, Any]) -> None:
    """Load `saved` keeping this optimizer's `fused`/`foreach` policy and its `step` tensor device (`#621`)."""
    defaults = optimizer.defaults
    optimizer.load_state_dict(dict(saved))
    for group in optimizer.param_groups:
        for flag in ('fused', 'foreach'):
            if flag in defaults:
                group[flag] = defaults[flag]
        device_step = bool(group.get('fused')) or bool(group.get('capturable'))
        for param in group['params']:
            step_value = optimizer.state.get(param, {}).get('step')
            if isinstance(step_value, torch.Tensor):
                target = param.device if device_step else torch.device('cpu')
                optimizer.state[param]['step'] = step_value.to(device=target, dtype=torch.float32)


class WeightPrecision:
    """Optimizer, gradient clipping, EMA and checkpoint I/O for one weights mode; build with `build_weight_precision`.

    Attributes: `mode` (one of `WEIGHTS_MODES`), `weights_dtype` (dtype of the model's parameters),
    `ema_dtype` (dtype of the EMA model's parameters: float32 except in `bf16_full`),
    `optimizer` (the underlying `torch.optim.AdamW`, or None in `bf16_sr` and `bf16_nearest`).
    """

    mode: str = ''
    weights_dtype: torch.dtype = torch.float32
    ema_dtype: torch.dtype = torch.float32

    def __init__(self, model: torch.nn.Module) -> None:
        self.optimizer: torch.optim.AdamW | None = None
        self._model = model
        self._named_params = list(model.named_parameters())
        self._params = tuple(p for _, p in self._named_params)
        self._index_by_id = {id(p): i for i, p in enumerate(self._params)}
        self._grads_ready = False

    @property
    def adamw(self) -> torch.optim.AdamW:
        """The underlying AdamW for modes that use a PyTorch optimizer."""
        if self.optimizer is None:
            raise RuntimeError(f'weights_mode={self.mode} uses flat-buffer updates')
        return self.optimizer

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        """Parameter groups (decay, no-decay) whose `'lr'` the trainer sets before every step."""
        raise NotImplementedError

    @property
    def uses_fused(self) -> bool:
        """True when the update runs as CUDA fused AdamW."""
        if self.optimizer is None:
            return False
        return bool(self.optimizer.defaults.get('fused', False))

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear the model's gradients (and any gathered float32 copy)."""
        self._grads_ready = False
        for param in self._params:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()

    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        """Clip the total gradient norm to `max_norm` like `clip_grad_norm_`, computed in float32; return the norm."""
        raise NotImplementedError

    def step(self) -> None:
        """Apply one AdamW update with the current `param_groups` learning rates."""
        raise NotImplementedError

    def _ema_sources(self) -> list[torch.Tensor] | tuple[torch.Tensor, ...]:
        """Tensors of dtype `ema_dtype`, in `model.parameters()` order, that the EMA averages."""
        raise NotImplementedError

    def _export_sources(self) -> Sequence[torch.Tensor]:
        """Tensors, in `model.parameters()` order, holding the trained weights (upcast exactly to float32)."""
        return self._params

    def _mode_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def _load_mode_state(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def _on_float32_weights_loaded(self, weights: Mapping[int, torch.Tensor]) -> None:
        """Hook after `load_float32_state_dict`; `weights` maps parameter index to its float32 value."""

    @torch.no_grad()
    def update_ema(
        self,
        ema_model: torch.nn.Module,
        *,
        step: int,
        decay: float,
        ema_params: Sequence[torch.Tensor] | None = None,
    ) -> None:
        """EMA with warmup `d = min(decay, (1 + step) / (10 + step))` from the most accurate `ema_dtype` weights."""
        dst: list[torch.Tensor] = list(ema_model.parameters() if ema_params is None else ema_params)
        src = self._ema_sources()
        if len(dst) != len(src):
            raise ValueError(f'EMA parameter count mismatch: {len(dst)} vs {len(src)}')
        if dst and dst[0].dtype != self.ema_dtype:
            raise TypeError(f'the EMA model must be {self.ema_dtype} in weights_mode={self.mode}, got {dst[0].dtype}')
        d = min(float(decay), (1.0 + float(step)) / (10.0 + float(step)))
        if dst:
            torch._foreach_lerp_(dst, src, 1.0 - d)

    @torch.no_grad()
    def build_ema_model(self) -> torch.nn.Module:
        """An `ema_dtype` `eval()` copy of the model holding the EMA source weights (`deepcopy(model).eval()` in `fp32`)."""
        ema_model = copy.deepcopy(self._model)
        ema_params: list[torch.Tensor] = list(ema_model.parameters())
        for param in ema_params:
            param.grad = None
            if param.dtype != self.ema_dtype:
                param.data = param.data.to(self.ema_dtype)
        if self.weights_dtype != torch.float32:
            torch._foreach_copy_(ema_params, self._ema_sources())
        return ema_model.eval()

    def state_dict(self) -> dict[str, Any]:
        """Everything needed for an exact resume besides the model weights (see `float32_state_dict`)."""
        return {'weights_mode': self.mode, 'format_version': STATE_FORMAT_VERSION, **self._mode_state()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore `state_dict()` output; raise ValueError for a state saved in another weights mode."""
        saved_mode = state.get('weights_mode') if isinstance(state, Mapping) else None
        if saved_mode != self.mode:
            raise ValueError(
                f'precision state was saved with weights_mode={saved_mode!r} but this run uses '
                f'weights_mode={self.mode!r}; resuming across weight modes is not supported'
            )
        self._load_mode_state(state)

    @torch.no_grad()
    def float32_state_dict(self) -> dict[str, torch.Tensor]:
        """CPU state dict of the trained weights with `model.state_dict()` keys; parameters are float32.

        `bf16_master` exports the masters, `bf16_sr`/`bf16_nearest`/`bf16_full` the bf16 weights upcast exactly.
        Buffers are copied as-is.
        """
        sources = self._export_sources()
        exported: dict[str, torch.Tensor] = {}
        for key, tensor in self._model.state_dict(keep_vars=True).items():
            index = self._index_by_id.get(id(tensor))
            value = tensor if index is None else sources[index].float()
            exported[_strip_compiled_prefix(key)] = value.detach().to('cpu', copy=True)
        return exported

    @torch.no_grad()
    def load_float32_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load float32 weights (resume, or a cooldown from an EMA checkpoint); bf16 params round to nearest.

        Keys must match `float32_state_dict()` exactly. Optimizer state is untouched.
        """
        current = {_strip_compiled_prefix(k): t for k, t in self._model.state_dict(keep_vars=True).items()}
        missing = [k for k in current if k not in state]
        unexpected = [k for k in state if k not in current]
        if missing or unexpected:
            raise KeyError(f'float32 state dict mismatch: missing {missing}, unexpected {unexpected}')
        loaded: dict[int, torch.Tensor] = {}
        for key, tensor in current.items():
            tensor.copy_(state[key])
            index = self._index_by_id.get(id(tensor))
            if index is not None:
                loaded[index] = state[key]
        self._on_float32_weights_loaded(loaded)


class _Float32Weights(WeightPrecision):
    """Today's float32 path, delegating to `build_optimizer` / `clip_grad_norm_` / `update_ema` unchanged."""

    mode = 'fp32'

    def __init__(self, model: torch.nn.Module, *, lr: float, weight_decay: float, beta2: float) -> None:
        super().__init__(model)
        self.optimizer = _train_module().build_optimizer(model, lr=lr, weight_decay=weight_decay, beta2=beta2)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.adamw.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)

    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        return torch.nn.utils.clip_grad_norm_(self._params, max_norm)

    def step(self) -> None:
        self.adamw.step()

    def update_ema(
        self,
        ema_model: torch.nn.Module,
        *,
        step: int,
        decay: float,
        ema_params: Sequence[torch.Tensor] | None = None,
    ) -> None:
        _train_module().update_ema(
            ema_model, self._model, step=step, decay=decay, ema_params=ema_params, model_params=self._params
        )

    def _ema_sources(self) -> list[torch.Tensor]:
        return list(self._params)

    def _mode_state(self) -> dict[str, Any]:
        return {'optimizer': self.adamw.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Also accept a plain `AdamW.state_dict()` (checkpoints written before `#629`)."""
        if isinstance(state, Mapping) and 'weights_mode' not in state and {'state', 'param_groups'} <= set(state):
            _load_optimizer_state(self.adamw, state)
            return
        super().load_state_dict(state)

    def _load_mode_state(self, state: Mapping[str, Any]) -> None:
        _load_optimizer_state(self.adamw, state['optimizer'])


class _Bfloat16Weights(WeightPrecision):
    """Shared set-up for the bf16 modes: every parameter trainable and float32 before the in-place cast."""

    weights_dtype = torch.bfloat16

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model)
        for name, param in self._named_params:
            if param.dtype != torch.float32:
                raise TypeError(f'weights_mode={self.mode} needs a float32 model to cast; {name} is {param.dtype}')
            if not param.requires_grad:
                raise ValueError(f'weights_mode={self.mode} does not support frozen parameters ({name})')
        devices = {p.device for p in self._params}
        if len(devices) > 1:
            raise ValueError(f'weights_mode={self.mode} needs all parameters on one device, got {devices}')
        self._device = next(iter(devices)) if devices else torch.device('cpu')

    def _cast_parameters_to_bf16(self) -> None:
        """Round parameters (not buffers) to nearest bf16 in place, keeping Parameter identity and weight ties."""
        for param in self._params:
            param.data = param.data.to(torch.bfloat16)


class _MasterWeights(_Bfloat16Weights):
    """bf16 model, float32 master `Parameter`s updated by `build_optimizer`'s AdamW (fused on CUDA)."""

    mode = 'bf16_master'

    def __init__(self, model: torch.nn.Module, *, lr: float, weight_decay: float, beta2: float) -> None:
        super().__init__(model)
        self._masters = tuple(torch.nn.Parameter(p.detach().clone()) for p in self._params)
        self._master_grads = [torch.zeros_like(m) for m in self._masters]
        self._cast_parameters_to_bf16()
        named_masters = [(name, m) for (name, _), m in zip(self._named_params, self._masters, strict=True)]
        self.optimizer = _build_adamw(named_masters, lr=lr, weight_decay=weight_decay, beta2=beta2)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.adamw.param_groups

    def _gather_grads(self) -> None:
        """Upcast the model's bf16 gradients into persistent float32 master gradients (one `_foreach_copy_`)."""
        if self._grads_ready:
            return
        targets: list[torch.Tensor] = []
        sources: list[torch.Tensor] = []
        for master, buffer, param in zip(self._masters, self._master_grads, self._params, strict=True):
            master.grad = None if param.grad is None else buffer
            if param.grad is not None:
                targets.append(buffer)
                sources.append(param.grad)
        if targets:
            torch._foreach_copy_(targets, sources)
        self._grads_ready = True

    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        self._gather_grads()
        return torch.nn.utils.clip_grad_norm_(self._masters, max_norm)

    @torch.no_grad()
    def step(self) -> None:
        self._gather_grads()
        self.adamw.step()
        torch._foreach_copy_(self._params, self._masters)
        self._grads_ready = False

    def _ema_sources(self) -> tuple[torch.Tensor, ...]:
        return self._masters

    def _export_sources(self) -> Sequence[torch.Tensor]:
        return self._masters

    def _mode_state(self) -> dict[str, Any]:
        masters = {name: m.detach().to('cpu', copy=True) for (name, _), m in zip(self._named_params, self._masters, strict=True)}
        return {'optimizer': self.adamw.state_dict(), 'master_weights': masters}

    @torch.no_grad()
    def _load_mode_state(self, state: Mapping[str, Any]) -> None:
        saved = state['master_weights']
        names = [name for name, _ in self._named_params]
        if list(saved) != names:
            raise ValueError(f'master weight names differ from the model: saved {list(saved)[:4]}..., model {names[:4]}...')
        torch._foreach_copy_(self._masters, [saved[name] for name in names])
        _load_optimizer_state(self.adamw, state['optimizer'])
        torch._foreach_copy_(self._params, self._masters)

    @torch.no_grad()
    def _on_float32_weights_loaded(self, weights: Mapping[int, torch.Tensor]) -> None:
        for index, value in weights.items():
            self._masters[index].copy_(value)


class _StochasticRoundingWeights(_Bfloat16Weights):
    """bf16 model updated by a float32 flat-buffer AdamW whose result is stochastically rounded to bf16.

    The EMA averages the float32 weights before rounding (`_work`), not the rounded bf16 weights: they carry this
    step's sub-ulp update without this step's rounding noise, are already float32 (`_foreach_lerp_` cannot mix
    dtypes), and the EMA would average the zero-mean rounding noise out anyway. Checkpoints export the bf16
    weights (exact upcast), because those are what the model trains from on resume.
    """

    mode = 'bf16_sr'

    def __init__(
        self, model: torch.nn.Module, *, lr: float, weight_decay: float, beta2: float, seed: int
    ) -> None:
        super().__init__(model)
        # The EMA must start from the exact float32 weights, as in `fp32` and `bf16_master`, not their bf16 rounding.
        float32_initial = [param.detach().to(torch.float32, copy=True) for param in self._params]
        self._cast_parameters_to_bf16()
        order = [i for i, (n, p) in enumerate(self._named_params) if not _is_no_decay(n, p)]
        n_decay_tensors = len(order)
        order += [i for i, (n, p) in enumerate(self._named_params) if _is_no_decay(n, p)]
        self._flat_order = order
        self._flat_params: list[torch.Tensor] = [self._params[i] for i in order]
        offsets = [0]
        for param in self._flat_params:
            offsets.append(offsets[-1] + param.numel())
        total, n_decay = offsets[-1], offsets[n_decay_tensors]
        self._segments = ((0, n_decay), (n_decay, total))

        def make_buffer() -> torch.Tensor:
            return torch.zeros(total, dtype=torch.float32, device=self._device)

        self._grad, self._work, self._exp_avg, self._exp_avg_sq, self._scratch = (make_buffer() for _ in range(5))
        self._grad_views = self._views(self._grad)
        self._work_views = self._views(self._work)
        self._scratch_views = self._views(self._scratch)
        work_by_index = dict(zip(order, self._work_views, strict=True))
        self._work_in_model_order = [work_by_index[i] for i in range(len(self._params))]
        betas = (_ADAM_BETA1, float(beta2))
        self._groups: list[dict[str, Any]] = [
            {'params': self._flat_params[:n_decay_tensors], 'lr': float(lr), 'weight_decay': float(weight_decay),
             'betas': betas, 'eps': _ADAM_EPS},
            {'params': self._flat_params[n_decay_tensors:], 'lr': float(lr), 'weight_decay': 0.0,
             'betas': betas, 'eps': _ADAM_EPS},
        ]
        self._step_count = 0
        self._generator = torch.Generator(device=self._device).manual_seed(int(seed))
        with torch.no_grad():
            torch._foreach_copy_(self._work_in_model_order, float32_initial)

    def _views(self, flat: torch.Tensor) -> list[torch.Tensor]:
        views = []
        offset = 0
        for param in self._flat_params:
            views.append(flat[offset:offset + param.numel()].view(param.shape))
            offset += param.numel()
        return views

    @torch.no_grad()
    def _refresh_work(self) -> None:
        """Set the float32 work buffer (EMA source) to the current bf16 weights, upcast exactly."""
        torch._foreach_copy_(self._work_views, self._flat_params)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self._groups

    def _gather_grads(self) -> None:
        if self._grads_ready:
            return
        grads: list[torch.Tensor] = []
        missing = []
        for i, param in zip(self._flat_order, self._flat_params, strict=True):
            if param.grad is None:
                missing.append(self._named_params[i][0])
            else:
                grads.append(param.grad)
        if missing:
            raise RuntimeError(f'weights_mode={self.mode} found parameters with no gradient: {missing}')
        torch._foreach_copy_(self._grad_views, grads)
        self._grads_ready = True

    @torch.no_grad()
    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        self._gather_grads()
        total_norm = torch.linalg.vector_norm(self._grad, 2.0)
        clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
        self._grad.mul_(clip_coef)
        return total_norm

    @torch.no_grad()
    def step(self) -> None:
        """AdamW as `torch.optim.AdamW` (decoupled decay, `lerp_` first moment), then SR into the bf16 params."""
        self._gather_grads()
        self._step_count += 1
        beta1, beta2 = self._groups[0]['betas']
        eps = self._groups[0]['eps']
        torch._foreach_copy_(self._work_views, self._flat_params)
        self._exp_avg.lerp_(self._grad, 1.0 - beta1)
        self._exp_avg_sq.mul_(beta2).addcmul_(self._grad, self._grad, value=1.0 - beta2)
        bias_correction1 = 1.0 - beta1 ** self._step_count
        bias_correction2_sqrt = math.sqrt(1.0 - beta2 ** self._step_count)
        denom = torch.sqrt(self._exp_avg_sq, out=self._scratch).div_(bias_correction2_sqrt).add_(eps)
        for group, (start, end) in zip(self._groups, self._segments, strict=True):
            if end == start:
                continue
            lr, weight_decay = float(group['lr']), float(group['weight_decay'])
            work = self._work[start:end]
            if weight_decay != 0.0:
                work.mul_(1.0 - lr * weight_decay)
            work.addcdiv_(self._exp_avg[start:end], denom[start:end], value=-lr / bias_correction1)
        self._write_back()
        self._grads_ready = False

    def _write_back(self) -> None:
        """Round the float32 work buffer into the bf16 parameters (stochastically)."""
        _stochastic_round_into(self._work, self._scratch.view(torch.int32), self._generator)
        torch._foreach_copy_(self._flat_params, self._scratch_views)

    def _ema_sources(self) -> list[torch.Tensor]:
        return self._work_in_model_order

    def _layout(self) -> list[tuple[str, int]]:
        return [(self._named_params[i][0], self._params[i].numel()) for i in self._flat_order]

    def _mode_state(self) -> dict[str, Any]:
        return {
            'step': self._step_count,
            'exp_avg': self._exp_avg.detach().to('cpu', copy=True),
            'exp_avg_sq': self._exp_avg_sq.detach().to('cpu', copy=True),
            'rng_state': self._generator.get_state(),
            'layout': self._layout(),
            'param_groups': [{k: v for k, v in g.items() if k != 'params'} for g in self._groups],
        }

    @torch.no_grad()
    def _load_mode_state(self, state: Mapping[str, Any]) -> None:
        if [tuple(entry) for entry in state['layout']] != self._layout():
            raise ValueError(f'{self.mode} state was saved for a different parameter layout')
        self._exp_avg.copy_(state['exp_avg'])
        self._exp_avg_sq.copy_(state['exp_avg_sq'])
        self._step_count = int(state['step'])
        self._generator.set_state(state['rng_state'])
        for group, saved in zip(self._groups, state['param_groups'], strict=True):
            group.update({k: v for k, v in saved.items() if k != 'params'})

    def _on_float32_weights_loaded(self, weights: Mapping[int, torch.Tensor]) -> None:  # noqa: ARG002
        self._refresh_work()


class _NearestRoundingWeights(_StochasticRoundingWeights):
    """Diagnostic control: `bf16_sr` with round-to-nearest write-back, so sub-half-ulp updates are lost."""

    mode = 'bf16_nearest'

    def _write_back(self) -> None:
        torch._foreach_copy_(self._flat_params, self._work_views)


class _FullBfloat16Weights(_Bfloat16Weights):
    """Unsafe diagnostic: bf16 weights, bf16 AdamW moments (round to nearest) and a bf16 EMA, as the profiler's
    `UnsafeBf16Reference` but with float32 buffers and `build_optimizer`'s parameter groups by name.

    `clip_grad_norm` returns `clip_grad_norm_`'s norm in the gradients' dtype (bf16), as the profiler's reference does.
    """

    mode = 'bf16_full'
    ema_dtype = torch.bfloat16

    def __init__(self, model: torch.nn.Module, *, lr: float, weight_decay: float, beta2: float) -> None:
        super().__init__(model)
        self._cast_parameters_to_bf16()
        self.optimizer = _build_adamw(self._named_params, lr=lr, weight_decay=weight_decay, beta2=beta2)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.adamw.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)

    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        return torch.nn.utils.clip_grad_norm_(self._params, max_norm)

    def step(self) -> None:
        self.adamw.step()

    def _ema_sources(self) -> list[torch.Tensor]:
        return list(self._params)

    def _mode_state(self) -> dict[str, Any]:
        return {'optimizer': self.adamw.state_dict()}

    def _load_mode_state(self, state: Mapping[str, Any]) -> None:
        _load_optimizer_state(self.adamw, state['optimizer'])


def build_weight_precision(
    model: torch.nn.Module,
    *,
    mode: str,
    lr: float,
    weight_decay: float,
    beta2: float = 0.98,
    seed: int = 0,
) -> WeightPrecision:
    """Build the precision object for `mode`; bf16 modes cast `model`'s parameters to bf16 in place.

    Pass the uncompiled float32 model after it is on its device, and build the EMA with `build_ema_model()`.
    `seed` seeds the stochastic-rounding generator (`bf16_sr` only; `bf16_nearest` keeps an unused one).
    """
    if mode == 'fp32':
        return _Float32Weights(model, lr=lr, weight_decay=weight_decay, beta2=beta2)
    if mode == 'bf16_master':
        return _MasterWeights(model, lr=lr, weight_decay=weight_decay, beta2=beta2)
    if mode == 'bf16_sr':
        return _StochasticRoundingWeights(model, lr=lr, weight_decay=weight_decay, beta2=beta2, seed=seed)
    if mode == 'bf16_nearest':
        return _NearestRoundingWeights(model, lr=lr, weight_decay=weight_decay, beta2=beta2, seed=seed)
    if mode == 'bf16_full':
        return _FullBfloat16Weights(model, lr=lr, weight_decay=weight_decay, beta2=beta2)
    raise ValueError(f'weights_mode must be one of {WEIGHTS_MODES}, got {mode!r}')
