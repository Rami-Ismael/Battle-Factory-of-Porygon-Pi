"""Per-model sampler settings for masked text diffusion (#392, map #160).

A SamplerSetting names the loop that picks which masked tokens to fill at each step and with which tokens, together
with the model-specific right shift and start token moved in from the candidate table and benchmark code.

Today's shared sampler (SHARED_SAMPLER) is the default for every candidate until #393-#395 switch each model to its
authors' evaluation sampler:
    fill_order      'confidence' (most confident masks first)
    masks_left      'exact_linear' (ours, dLLM) or 'at_most_linear' (DiffuGPT's evaluation sampler, #393)
    steps           positive int, or 'per_mask' (total steps equal to the masked token count; with block_length in
                    #394, dLLM's infill divides that total step budget across windows)
    temperature     0.0 (greedy) or positive float (1.0 in today's shared sampler)
    top_p           None (off)
    block_length    None (whole text at once) or positive int (256 in dLLM's evaluation script, #394)
    right_shift     predict position i from position i - 1 (DiffuGPT, DiffuLLaMA, Dream)
    start_token     prepend the tokenizer's start token before the text (DiffuLLaMA, #236)

Pure Python (no torch import), so count_masked_diffusion_text and CPU tests stay lightweight.
"""
import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

FILL_ORDERS = ('confidence',)
MASKS_LEFT = ('exact_linear', 'at_most_linear')
PER_MASK_STEPS = 'per_mask'

FillOrder = Literal['confidence']
MasksLeft = Literal['exact_linear', 'at_most_linear']
StepCount = int | Literal['per_mask']


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _validate_steps(steps: Any) -> None:
    if steps != PER_MASK_STEPS and not _is_positive_int(steps):
        raise ValueError(f'steps must be a positive int or {PER_MASK_STEPS!r}, got {steps!r}')


def _normalize_temperature(temperature: Any) -> float:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f'temperature must be a non-negative finite number, got {temperature!r}')
    value = float(temperature)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f'temperature must be a non-negative finite number, got {temperature!r}')
    return value


class SamplerSetting(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str = 'shared'
    fill_order: FillOrder = 'confidence'
    masks_left: MasksLeft = 'exact_linear'
    steps: StepCount = 128
    temperature: float = 1.0
    top_p: None = None
    block_length: int | None = None
    right_shift: bool = False
    start_token: bool = False

    @field_validator('name', mode='after')
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(f'name must be a non-empty string, got {value!r}')
        return value

    @field_validator('steps', mode='before')
    @classmethod
    def _validate_steps_field(cls, value: Any) -> Any:
        _validate_steps(value)
        return value

    @field_validator('temperature', mode='before')
    @classmethod
    def _validate_temperature_field(cls, value: Any) -> float:
        return _normalize_temperature(value)

    @field_validator('block_length', mode='before')
    @classmethod
    def _validate_block_length_field(cls, value: Any) -> int | None:
        if value is not None and not _is_positive_int(value):
            raise ValueError(f'block_length must be None or a positive int, got {value!r}')
        return value

    @field_validator('right_shift', 'start_token', mode='before')
    @classmethod
    def _validate_bool_flags(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError('right_shift and start_token must be bool')
        return value

    def step_count(self, mask_count: int) -> int:
        """Concrete step count for a canvas with mask_count masked positions."""
        if isinstance(mask_count, bool) or not isinstance(mask_count, int) or mask_count < 0:
            raise ValueError(f'mask_count must be a non-negative int, got {mask_count!r}')
        return mask_count if self.steps == PER_MASK_STEPS else self.steps

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'SamplerSetting':
        return cls.model_validate(data)

    def with_updates(self, **updates: Any) -> 'SamplerSetting':
        """Return a new validated `SamplerSetting` with `updates` applied."""
        return type(self).model_validate({**self.model_dump(), **updates})


SHARED_SAMPLER = SamplerSetting()
SAMPLERS: dict[str, SamplerSetting] = {'shared': SHARED_SAMPLER}


def shared_sampler(*, right_shift: bool = False, start_token: bool = False) -> SamplerSetting:
    """Today's shared sampler with a candidate's own right-shift and start-token flags."""
    return SHARED_SAMPLER.with_updates(right_shift=right_shift, start_token=start_token)


def resolve_sampler(base: SamplerSetting, name: str | None = None) -> SamplerSetting:
    """base by default, or a named sampler from SAMPLERS keeping base's right_shift and start_token."""
    if name is None:
        return base
    if name not in SAMPLERS:
        raise ValueError(f'unknown sampler {name!r}; expected one of {sorted(SAMPLERS)}')
    return SAMPLERS[name].with_updates(right_shift=base.right_shift, start_token=base.start_token)
