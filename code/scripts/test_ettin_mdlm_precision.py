"""CPU tests for the bfloat16 weight modes of the Ettin masked-diffusion trainer (`ettin_mdlm_precision.py`, `#629`)."""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import checkpoints as ckpt_io
import ettin_mdlm_precision as eprec
import ettin_mdlm_train as etrain

VOCAB = 16
WIDTH = 8
BF16_MODES = ('bf16_sr', 'bf16_master', 'bf16_nearest', 'bf16_full')
FLAT_BUFFER_MODES = ('bf16_sr', 'bf16_nearest')
# Modes that keep float32 optimizer state, gradient norm and EMA; `bf16_full` (unsafe diagnostic) keeps none of them.
FLOAT32_STATE_MODES = ('fp32', 'bf16_sr', 'bf16_master', 'bf16_nearest')


class TinyTiedModel(nn.Module):
    """Embedding tied to the decoder, a Linear with bias, a LayerNorm, and a float buffer: both decay groups exist."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.linear = nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.decoder = nn.Linear(WIDTH, VOCAB)
        self.decoder.weight = self.embed.weight
        self.register_buffer('scale', torch.tensor(0.75))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(torch.tanh(self.linear(self.embed(tokens))))
        return self.decoder(hidden * self.scale.to(hidden.dtype))


class FlatWeights(nn.Module):
    """One 1-D weight vector (no weight decay group member) for the low learning-rate underflow tests."""

    def __init__(self, size: int, value: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((size,), float(value)))


def _tiny_model(seed: int = 0) -> TinyTiedModel:
    torch.manual_seed(seed)
    return TinyTiedModel()


def _batch(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, VOCAB, (4, 6), generator=gen)
    targets = torch.randint(0, VOCAB, (4, 6), generator=gen)
    return tokens, targets


def _loss(model: nn.Module, batch_seed: int) -> torch.Tensor:
    tokens, targets = _batch(batch_seed)
    logits = model(tokens).float()
    return F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1))


def _train_steps(
    precision: eprec.WeightPrecision,
    model: nn.Module,
    ema_model: nn.Module,
    *,
    first_step: int,
    n_steps: int,
    lr: float = 2e-2,
    max_norm: float = 0.5,
    decay: float = 0.9,
) -> int:
    """The trainer's per-step call order (`_train_one_epoch`), with the precision object in place of AdamW."""
    step = first_step
    for _ in range(n_steps):
        precision.zero_grad(set_to_none=True)
        _loss(model, batch_seed=step).backward()
        for group in precision.param_groups:
            group['lr'] = lr
        precision.clip_grad_norm(max_norm)
        precision.step()
        precision.zero_grad(set_to_none=True)
        step += 1
        precision.update_ema(ema_model, step=step, decay=decay)
    return step


def _build(model: nn.Module, mode: str, *, lr: float = 2e-2, weight_decay: float = 0.1, seed: int = 0) -> eprec.WeightPrecision:
    return eprec.build_weight_precision(model, mode=mode, lr=lr, weight_decay=weight_decay, beta2=0.98, seed=seed)


def _bf16_neighbours(low: float) -> tuple[float, float]:
    """`low` (bf16-representable) and the next bf16 value away from zero (the bit pattern plus one bf16 ulp)."""
    low_t = torch.tensor([low], dtype=torch.float32)
    assert low_t.to(torch.bfloat16).float().item() == low
    high_bits = low_t.view(torch.int32) + (1 << 16)
    return low, float(high_bits.view(torch.float32).item())


class ResolveWeightsModeTest(unittest.TestCase):
    def test_fp32_allowed_everywhere(self) -> None:
        for device in ('cpu', 'mps', 'cuda'):
            self.assertEqual(eprec.resolve_weights_mode('fp32', torch.device(device)), 'fp32')

    def test_bf16_modes_forbidden_on_mps(self) -> None:
        for mode in BF16_MODES:
            with self.assertRaisesRegex(ValueError, 'MPS'):
                eprec.resolve_weights_mode(mode, torch.device('mps'))

    def test_bf16_modes_allowed_on_cpu(self) -> None:
        for mode in BF16_MODES:
            self.assertEqual(eprec.resolve_weights_mode(mode, torch.device('cpu')), mode)

    def test_cuda_requires_bf16_support(self) -> None:
        with mock.patch.object(torch.cuda, 'is_bf16_supported', lambda *a, **k: False):
            with self.assertRaisesRegex(ValueError, 'bfloat16'):
                eprec.resolve_weights_mode('bf16_master', torch.device('cuda'))
        with mock.patch.object(torch.cuda, 'is_bf16_supported', lambda *a, **k: True):
            self.assertEqual(eprec.resolve_weights_mode('bf16_sr', torch.device('cuda')), 'bf16_sr')

    def test_unknown_mode_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, 'weights_mode'):
            eprec.resolve_weights_mode('fp16', torch.device('cpu'))


class StochasticRoundingTest(unittest.TestCase):
    N_DRAWS = 200_000

    def test_representable_values_are_exact(self) -> None:
        values = torch.randn(10_000).to(torch.bfloat16).float()
        values[:4] = torch.tensor([0.0, -0.0, 1e-40, -3.0e38]).to(torch.bfloat16).float()
        gen = torch.Generator().manual_seed(1)
        for _ in range(5):
            rounded = eprec.stochastic_round_bf16(values, gen)
            self.assertEqual(rounded.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(rounded.float().view(torch.int32), values.view(torch.int32)))

    def test_unbiased_quarter_way_between_neighbours(self) -> None:
        # 1.9921875 -> 2.0 crosses a binade (mantissa carry into the exponent); 1e-38-ish values are near subnormal.
        lows = (1.0, -1.0, 1.9921875, -1.9921875, 0.0029296875, -250_880.0, 1.1754943508222875e-38)
        gen = torch.Generator().manual_seed(7)
        for low in lows:
            low, high = _bf16_neighbours(low)
            target = low + (high - low) / 4.0
            values = torch.full((self.N_DRAWS,), target, dtype=torch.float32)
            self.assertEqual(values[0].item(), target)  # a quarter bf16 ulp is 2^14 float32 ulps, so exact
            rounded = eprec.stochastic_round_bf16(values, gen).float()
            self.assertTrue(bool(((rounded == low) | (rounded == high)).all()), f'only neighbours of {low}')
            share_up = (rounded == high).double().mean().item()
            standard_error = math.sqrt(0.25 * 0.75 / self.N_DRAWS)
            self.assertLess(abs(share_up - 0.25), 5 * standard_error, f'P(round away from zero) for {low}')
            mean = rounded.double().mean().item()
            self.assertLess(abs(mean - target), 5 * standard_error * abs(high - low), f'E[SR(x)] for {low}')

    def test_non_finite_values_stay_non_finite(self) -> None:
        bit_patterns = torch.tensor(
            [0x7F800000, -0x00800000, 0x7FC00000, 0x7FFFFFFF, -1, 0x7F800001, -0x003FFFFF],
            dtype=torch.int32,
        )  # +inf, -inf, NaN, NaN with all mantissa bits, 0xFFFFFFFF NaN, low-payload NaN, negative NaN
        values = bit_patterns.view(torch.float32).repeat(1000)
        gen = torch.Generator().manual_seed(3)
        rounded = eprec.stochastic_round_bf16(values, gen).float()
        self.assertTrue(torch.equal(torch.isnan(rounded), torch.isnan(values)))
        inf_mask = torch.isinf(values)
        self.assertTrue(torch.equal(rounded[inf_mask], values[inf_mask]))

    def test_seeded_generator_is_reproducible(self) -> None:
        values = torch.randn(4096)
        first = eprec.stochastic_round_bf16(values, torch.Generator().manual_seed(11))
        second = eprec.stochastic_round_bf16(values, torch.Generator().manual_seed(11))
        self.assertTrue(torch.equal(first, second))


class ConstructionTest(unittest.TestCase):
    def test_bf16_modes_cast_parameters_and_keep_masters_exact(self) -> None:
        for mode in BF16_MODES:
            with self.subTest(mode=mode):
                model = _tiny_model()
                original = {k: v.detach().clone() for k, v in model.state_dict().items()}
                precision = _build(model, mode)
                self.assertEqual(precision.weights_dtype, torch.bfloat16)
                self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
                self.assertEqual(model.scale.dtype, torch.float32)
                self.assertIs(model.decoder.weight, model.embed.weight)
                exported = precision.float32_state_dict()
                if mode == 'bf16_master':
                    for key, value in original.items():
                        self.assertTrue(torch.equal(exported[key], value), key)
                else:
                    for key, value in original.items():
                        self.assertTrue(torch.equal(exported[key], value.to(torch.bfloat16).float()), key)

    def test_decay_grouping_matches_build_optimizer(self) -> None:
        reference = etrain.build_optimizer(_tiny_model(), lr=1e-3, weight_decay=0.1)
        ref_shapes = [sorted(tuple(p.shape) for p in g['params']) for g in reference.param_groups]
        ref_decay = [g['weight_decay'] for g in reference.param_groups]
        for mode in eprec.WEIGHTS_MODES:
            with self.subTest(mode=mode):
                precision = _build(_tiny_model(), mode, weight_decay=0.1)
                shapes = [sorted(tuple(p.shape) for p in g['params']) for g in precision.param_groups]
                self.assertEqual(shapes, ref_shapes)
                self.assertEqual([g['weight_decay'] for g in precision.param_groups], ref_decay)

    def test_rejects_non_float32_model_for_bf16_modes(self) -> None:
        model = _tiny_model().to(torch.bfloat16)
        with self.assertRaisesRegex(TypeError, 'float32'):
            _build(model, 'bf16_master')


class Fp32ModeParityTest(unittest.TestCase):
    def test_fp32_mode_is_bit_identical_to_build_optimizer_and_update_ema(self) -> None:
        model = _tiny_model()
        ref_model = copy.deepcopy(model)
        precision = _build(model, 'fp32')
        ema_model = precision.build_ema_model()
        ref_ema = copy.deepcopy(ref_model).eval()
        ref_params = tuple(ref_model.parameters())
        ref_ema_params = tuple(ref_ema.parameters())
        ref_opt = etrain.build_optimizer(ref_model, lr=2e-2, weight_decay=0.1, beta2=0.98)
        self.assertIs(type(precision.optimizer), type(ref_opt))
        _train_steps(precision, model, ema_model, first_step=0, n_steps=5)
        for step in range(5):
            ref_opt.zero_grad(set_to_none=True)
            _loss(ref_model, batch_seed=step).backward()
            for group in ref_opt.param_groups:
                group['lr'] = 2e-2
            torch.nn.utils.clip_grad_norm_(ref_params, 0.5)
            ref_opt.step()
            ref_opt.zero_grad(set_to_none=True)
            etrain.update_ema(ref_ema, ref_model, step=step + 1, decay=0.9, ema_params=ref_ema_params, model_params=ref_params)
        for (key, value), ref_value in zip(model.state_dict().items(), ref_model.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(value, ref_value), key)
        for (key, value), ref_value in zip(ema_model.state_dict().items(), ref_ema.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(value, ref_value), key)
        self.assertEqual(precision.uses_fused, etrain.optimizer_uses_fused(ref_opt))


def _random_grads(model: nn.Module, gen: torch.Generator) -> list[torch.Tensor]:
    return [torch.randn(p.shape, generator=gen).to(torch.bfloat16) for p in model.parameters()]


class AdamWEquivalenceTest(unittest.TestCase):
    LR = 1e-2
    WEIGHT_DECAY = 0.1

    def _reference(self) -> tuple[nn.Module, torch.optim.Optimizer]:
        ref_model = _tiny_model()
        return ref_model, etrain.build_optimizer(ref_model, lr=self.LR, weight_decay=self.WEIGHT_DECAY, beta2=0.98)

    def test_master_weights_follow_float32_adamw(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_master', lr=self.LR, weight_decay=self.WEIGHT_DECAY)
        ref_model, ref_opt = self._reference()
        gen = torch.Generator().manual_seed(5)
        for _ in range(6):
            grads = _random_grads(model, gen)
            for param, ref_param, grad in zip(model.parameters(), ref_model.parameters(), grads, strict=True):
                param.grad = grad.clone()
                ref_param.grad = grad.float()
            precision.step()
            ref_opt.step()
        exported = precision.float32_state_dict()
        for key, ref_value in ref_model.state_dict().items():
            torch.testing.assert_close(exported[key], ref_value, rtol=1e-6, atol=1e-7, msg=key)
        for param, ref_param in zip(model.parameters(), ref_model.parameters(), strict=True):
            self.assertTrue(torch.equal(param, ref_param.detach().to(torch.bfloat16)))

    def test_stochastic_rounding_update_before_rounding_follows_float32_adamw(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_sr', lr=self.LR, weight_decay=self.WEIGHT_DECAY)
        source_probe = precision.build_ema_model()  # decay 0 copies the EMA source (pre-rounding float32) exactly
        ref_model, ref_opt = self._reference()
        gen = torch.Generator().manual_seed(5)
        for step in range(6):
            grads = _random_grads(model, gen)
            with torch.no_grad():
                for param, ref_param in zip(model.parameters(), ref_model.parameters(), strict=True):
                    ref_param.copy_(param.float())
            for param, ref_param, grad in zip(model.parameters(), ref_model.parameters(), grads, strict=True):
                param.grad = grad.clone()
                ref_param.grad = grad.float()
            precision.step()
            ref_opt.step()
            precision.update_ema(source_probe, step=step + 1, decay=0.0)
            for (key, value), ref_value in zip(
                source_probe.named_parameters(), ref_model.parameters(), strict=True
            ):
                torch.testing.assert_close(value, ref_value, rtol=1e-6, atol=1e-7, msg=key)
                ulp = torch.finfo(torch.bfloat16).eps * ref_value.abs().clamp_min(1e-30)
                bf16_value = dict(model.named_parameters())[key].float()
                self.assertTrue(bool(((bf16_value - value).abs() <= ulp).all()), f'{key} rounds to a neighbour')


class NearestRoundingWriteBackTest(unittest.TestCase):
    def test_update_before_rounding_matches_stochastic_mode_and_params_round_to_nearest(self) -> None:
        nearest_model, sr_model = _tiny_model(), _tiny_model()
        nearest = _build(nearest_model, 'bf16_nearest', lr=1e-2, weight_decay=0.1)
        stochastic = _build(sr_model, 'bf16_sr', lr=1e-2, weight_decay=0.1)
        nearest_probe, sr_probe = nearest.build_ema_model(), stochastic.build_ema_model()
        gen = torch.Generator().manual_seed(5)
        grads = _random_grads(nearest_model, gen)
        for model in (nearest_model, sr_model):
            for param, grad in zip(model.parameters(), grads, strict=True):
                param.grad = grad.clone()
        nearest.step()
        stochastic.step()
        nearest.update_ema(nearest_probe, step=1, decay=0.0)
        stochastic.update_ema(sr_probe, step=1, decay=0.0)
        for (key, work), sr_work in zip(nearest_probe.named_parameters(), sr_probe.parameters(), strict=True):
            self.assertTrue(torch.equal(work, sr_work), key)
            self.assertTrue(torch.equal(dict(nearest_model.named_parameters())[key], work.to(torch.bfloat16)), key)


class LowLearningRateUnderflowTest(unittest.TestCase):
    """At lr 1e-7 and weights near 1.0 one AdamW step is about 3% of a bf16 ulp (2^-8 just below 1.0)."""

    SIZE = 65_536
    LR = 1e-7
    N_STEPS = 1000

    def _run(self, precision: eprec.WeightPrecision, model: FlatWeights, n_steps: int, lr: float) -> None:
        for group in precision.param_groups:
            group['lr'] = lr
        for _ in range(n_steps):
            model.weight.grad = torch.ones_like(model.weight)
            precision.step()
            precision.zero_grad(set_to_none=True)

    def _float32_reference(self) -> torch.Tensor:
        reference = FlatWeights(self.SIZE, 1.0)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=self.LR, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.0)
        for _ in range(self.N_STEPS):
            reference.weight.grad = torch.ones_like(reference.weight)
            optimizer.step()
        return reference.weight.detach()

    def test_round_to_nearest_bf16_adamw_makes_no_progress(self) -> None:
        model = FlatWeights(self.SIZE, 1.0).to(torch.bfloat16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.LR, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.0)
        for _ in range(self.N_STEPS):
            model.weight.grad = torch.ones_like(model.weight)
            optimizer.step()
        self.assertTrue(bool((model.weight == 1.0).all()))

    def test_stochastic_rounding_moves_by_the_float32_amount_in_expectation(self) -> None:
        float32_shift = (1.0 - self._float32_reference()).double().mean().item()
        self.assertAlmostEqual(float32_shift / (self.N_STEPS * self.LR), 1.0, delta=0.25)
        model = FlatWeights(self.SIZE, 1.0)
        precision = _build(model, 'bf16_sr', lr=self.LR, weight_decay=0.0, seed=21)
        self._run(precision, model, self.N_STEPS, self.LR)
        shifts = (1.0 - model.weight.detach().double())
        standard_error = shifts.std().item() / math.sqrt(self.SIZE)
        self.assertGreater(shifts.mean().item(), 10 * standard_error)
        self.assertLess(abs(shifts.mean().item() - float32_shift), 5 * standard_error)

    def test_nearest_rounding_control_makes_no_progress(self) -> None:
        model = FlatWeights(self.SIZE, 1.0)
        precision = _build(model, 'bf16_nearest', lr=self.LR, weight_decay=0.0, seed=21)
        self._run(precision, model, self.N_STEPS, self.LR)
        self.assertTrue(bool((model.weight == 1.0).all()))
        self.assertTrue(torch.equal(precision.float32_state_dict()['weight'], torch.ones(self.SIZE)))

    def test_master_weights_move_exactly_and_bf16_copy_waits_for_the_boundary(self) -> None:
        reference = self._float32_reference()
        model = FlatWeights(self.SIZE, 1.0)
        precision = _build(model, 'bf16_master', lr=self.LR, weight_decay=0.0)
        self._run(precision, model, self.N_STEPS, self.LR)
        masters = precision.float32_state_dict()['weight']
        self.assertTrue(torch.equal(masters, reference))
        self.assertTrue(bool((masters < 1.0).all()))
        self.assertTrue(bool((model.weight == 1.0).all()))
        midpoint = 1.0 - 2.0 ** -9  # halfway to 1 - 2^-8; ties go to the even mantissa, which is 1.0
        crossed = False
        for _ in range(400):
            self._run(precision, model, 1, 1e-5)
            master = precision.float32_state_dict()['weight'][0].item()
            expected = 1.0 if master >= midpoint else 1.0 - 2.0 ** -8
            self.assertEqual(model.weight[0].item(), expected)
            crossed = crossed or master < midpoint
        self.assertTrue(crossed)


class EmaTest(unittest.TestCase):
    def test_ema_stays_float32_and_follows_warmup_formula(self) -> None:
        for mode in FLOAT32_STATE_MODES:  # bf16_full's bfloat16 EMA: BfloatFullModeTest
            with self.subTest(mode=mode):
                model = _tiny_model()
                precision = _build(model, mode)
                ema_model = precision.build_ema_model()
                source_probe = precision.build_ema_model()
                expected = [p.detach().clone() for p in ema_model.parameters()]
                for step in range(1, 7):
                    _train_steps(precision, model, source_probe, first_step=step - 1, n_steps=1, decay=0.0)
                    precision.update_ema(ema_model, step=step, decay=0.9)
                    d = min(0.9, (1.0 + step) / (10.0 + step))
                    expected = [d * e + (1.0 - d) * s.detach() for e, s in zip(expected, source_probe.parameters(), strict=True)]
                for value, ref in zip(ema_model.parameters(), expected, strict=True):
                    self.assertEqual(value.dtype, torch.float32)
                    torch.testing.assert_close(value, ref, rtol=1e-6, atol=1e-7)
                if mode == 'bf16_master':
                    masters = precision.float32_state_dict()
                    for key, value in source_probe.state_dict().items():
                        self.assertTrue(torch.equal(value, masters[key]), key)

    def test_initial_ema_equals_float32_weights_in_every_mode(self) -> None:
        """Every arm must score the same epoch-0 validation loss, so the EMA starts from the unrounded weights.

        `bf16_full` is the deliberate exception: the unsafe diagnostic keeps nothing in float32, so its EMA starts
        from the bf16-rounded weights (`BfloatFullModeTest.test_ema_starts_from_bf16_rounded_weights`).
        """
        for mode in FLOAT32_STATE_MODES:
            with self.subTest(mode=mode):
                model = _tiny_model()
                float32_initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
                ema_model = _build(model, mode).build_ema_model()
                for key, value in ema_model.state_dict().items():
                    self.assertTrue(torch.equal(value, float32_initial[key]), key)

    def test_bf16_ema_model_rejected(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_sr')
        with self.assertRaisesRegex(TypeError, 'float32'):
            precision.update_ema(copy.deepcopy(model), step=1, decay=0.9)


class ClipGradNormTest(unittest.TestCase):
    def test_norm_is_float32_over_upcast_grads_and_clips(self) -> None:
        for mode in ('bf16_sr', 'bf16_master', 'bf16_nearest'):  # bf16_full clips in bf16: BfloatFullModeTest
            with self.subTest(mode=mode):
                model = _tiny_model()
                precision = _build(model, mode)
                gen = torch.Generator().manual_seed(9)
                grads = _random_grads(model, gen)
                for param, grad in zip(model.parameters(), grads, strict=True):
                    param.grad = grad
                expected = torch.linalg.vector_norm(torch.cat([g.float().reshape(-1) for g in grads]))
                total = precision.clip_grad_norm(1.0)
                self.assertEqual(total.dtype, torch.float32)
                torch.testing.assert_close(total, expected, rtol=1e-6, atol=0.0)

    def test_missing_grad_raises_in_stochastic_rounding_mode(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_sr')
        model.linear.weight.grad = torch.zeros_like(model.linear.weight)
        with self.assertRaisesRegex(RuntimeError, 'no gradient'):
            precision.step()


def _save_and_load(payload: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'state.pt'
        torch.save(payload, path)
        return ckpt_io.load_checkpoint(path, trusted_objects=True, map_location='cpu')


class StateDictRoundTripTest(unittest.TestCase):
    def test_resume_gives_identical_next_steps(self) -> None:
        for mode in eprec.WEIGHTS_MODES:
            with self.subTest(mode=mode):
                model = _tiny_model()
                precision = _build(model, mode, seed=0)
                ema_model = precision.build_ema_model()
                step = _train_steps(precision, model, ema_model, first_step=0, n_steps=3)
                saved = _save_and_load({
                    'precision': precision.state_dict(),
                    'model': precision.float32_state_dict(),
                    'ema': {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
                })
                resumed_model = _tiny_model(seed=123)
                resumed = _build(resumed_model, mode, seed=999)
                resumed.load_float32_state_dict(saved['model'])
                resumed.load_state_dict(saved['precision'])
                resumed_ema = resumed.build_ema_model()
                resumed_ema.load_state_dict(saved['ema'])
                _train_steps(precision, model, ema_model, first_step=step, n_steps=3)
                _train_steps(resumed, resumed_model, resumed_ema, first_step=step, n_steps=3)
                for (key, value), other in zip(model.state_dict().items(), resumed_model.state_dict().values(), strict=True):
                    self.assertTrue(torch.equal(value, other), key)
                for (key, value), other in zip(ema_model.state_dict().items(), resumed_ema.state_dict().values(), strict=True):
                    self.assertTrue(torch.equal(value, other), key)
                for key, value in precision.float32_state_dict().items():
                    self.assertTrue(torch.equal(value, resumed.float32_state_dict()[key]), key)

    def test_state_contents_per_mode(self) -> None:
        expected_keys = {
            'fp32': {'weights_mode', 'format_version', 'optimizer'},
            'bf16_master': {'weights_mode', 'format_version', 'optimizer', 'master_weights'},
            'bf16_sr': {
                'weights_mode', 'format_version', 'step', 'exp_avg', 'exp_avg_sq', 'rng_state', 'layout', 'param_groups',
            },
        }
        expected_keys['bf16_nearest'] = expected_keys['bf16_sr']
        expected_keys['bf16_full'] = expected_keys['fp32']
        for mode, keys in expected_keys.items():
            with self.subTest(mode=mode):
                model = _tiny_model()
                precision = _build(model, mode)
                _train_steps(precision, model, precision.build_ema_model(), first_step=0, n_steps=1)
                state = precision.state_dict()
                self.assertEqual(set(state), keys)
                self.assertEqual(state['weights_mode'], mode)

    def test_cross_mode_load_raises(self) -> None:
        for saved_mode in eprec.WEIGHTS_MODES:
            state = _build(_tiny_model(), saved_mode).state_dict()
            for target_mode in eprec.WEIGHTS_MODES:
                if target_mode == saved_mode:
                    continue
                with self.subTest(saved=saved_mode, target=target_mode):
                    with self.assertRaisesRegex(ValueError, 'weights_mode'):
                        _build(_tiny_model(), target_mode).load_state_dict(state)

    def test_fp32_mode_accepts_plain_adamw_state(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'fp32')
        _train_steps(precision, model, precision.build_ema_model(), first_step=0, n_steps=2)
        resumed = _build(_tiny_model(), 'fp32')
        assert precision.optimizer is not None and resumed.optimizer is not None
        resumed.load_state_dict(precision.optimizer.state_dict())
        self.assertEqual(resumed.optimizer.state_dict()['state'].keys(), precision.optimizer.state_dict()['state'].keys())
        with self.assertRaisesRegex(ValueError, 'weights_mode'):
            _build(_tiny_model(), 'bf16_master').load_state_dict(precision.optimizer.state_dict())


class Float32ExportTest(unittest.TestCase):
    def test_export_keys_match_model_state_dict(self) -> None:
        for mode in eprec.WEIGHTS_MODES:
            with self.subTest(mode=mode):
                model = _tiny_model()
                precision = _build(model, mode)
                _train_steps(precision, model, precision.build_ema_model(), first_step=0, n_steps=3)
                exported = precision.float32_state_dict()
                self.assertEqual(list(exported), list(model.state_dict()))
                for key, value in exported.items():
                    self.assertEqual(value.dtype, torch.float32, key)
                    self.assertEqual(value.device.type, 'cpu', key)
                if mode in (*FLAT_BUFFER_MODES, 'bf16_full'):
                    for key, value in model.state_dict().items():
                        self.assertTrue(torch.equal(exported[key], value.float()), key)
                if mode == 'bf16_master':
                    differs = any(
                        not torch.equal(exported[key], value.float()) for key, value in model.state_dict().items()
                    )
                    self.assertTrue(differs, 'masters carry bits the bf16 copy drops')

    def test_load_float32_weights_sets_masters_and_rounds_model(self) -> None:
        source = _tiny_model(seed=42).state_dict()
        for mode in eprec.WEIGHTS_MODES:
            with self.subTest(mode=mode):
                model = _tiny_model()
                precision = _build(model, mode)
                precision.load_float32_state_dict(source)
                exported = precision.float32_state_dict()
                for key, value in source.items():
                    expected = value if mode in ('fp32', 'bf16_master') else value.to(torch.bfloat16).float()
                    self.assertTrue(torch.equal(exported[key], expected), key)
                    if key != 'scale':
                        self.assertTrue(torch.equal(model.state_dict()[key].float(), value.to(precision.weights_dtype).float()))
                with self.assertRaisesRegex(KeyError, 'linear.bias'):
                    precision.load_float32_state_dict({k: v for k, v in source.items() if k != 'linear.bias'})


class BfloatFullModeTest(unittest.TestCase):
    """`bf16_full` (unsafe diagnostic): bfloat16 weights, AdamW state and EMA, every update rounded to nearest."""

    def test_params_moments_and_ema_are_bf16_after_steps(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_full')
        self.assertEqual(precision.ema_dtype, torch.bfloat16)
        assert isinstance(precision.optimizer, torch.optim.AdamW)
        optimized = [p for group in precision.param_groups for p in group['params']]
        self.assertEqual({id(p) for p in optimized}, {id(p) for p in model.parameters()})
        ema_model = precision.build_ema_model()
        self.assertFalse(ema_model.training)
        _train_steps(precision, model, ema_model, first_step=0, n_steps=4)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
        self.assertEqual(model.scale.dtype, torch.float32)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in ema_model.parameters()))
        self.assertEqual(len(precision.optimizer.state), len(optimized))
        for state in precision.optimizer.state.values():
            self.assertEqual(state['exp_avg'].dtype, torch.bfloat16)
            self.assertEqual(state['exp_avg_sq'].dtype, torch.bfloat16)

    def test_ema_starts_from_bf16_rounded_weights(self) -> None:
        model = _tiny_model()
        float32_initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
        ema_model = _build(model, 'bf16_full').build_ema_model()
        assert isinstance(ema_model, TinyTiedModel)
        self.assertIs(ema_model.decoder.weight, ema_model.embed.weight)
        for key, value in ema_model.state_dict().items():
            expected = float32_initial[key] if key == 'scale' else float32_initial[key].to(torch.bfloat16)
            self.assertEqual(value.dtype, expected.dtype, key)
            self.assertTrue(torch.equal(value, expected), key)

    def test_step_at_large_learning_rate_changes_weights(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_full', lr=5e-2)
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        _train_steps(precision, model, precision.build_ema_model(), first_step=0, n_steps=1, lr=5e-2)
        for key, value in model.named_parameters():
            self.assertFalse(torch.equal(value, before[key]), key)

    def test_clip_matches_clip_grad_norm_on_bf16_grads(self) -> None:
        model, ref_model = _tiny_model(), _tiny_model()
        precision = _build(model, 'bf16_full')
        ref_model.to(torch.bfloat16)
        grads = _random_grads(model, torch.Generator().manual_seed(9))
        for param, ref_param, grad in zip(model.parameters(), ref_model.parameters(), grads, strict=True):
            param.grad, ref_param.grad = grad.clone(), grad.clone()
        total = precision.clip_grad_norm(1.0)
        expected = torch.nn.utils.clip_grad_norm_(list(ref_model.parameters()), 1.0)
        self.assertEqual(total.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(total, expected))
        for param, ref_param in zip(model.parameters(), ref_model.parameters(), strict=True):
            assert param.grad is not None and ref_param.grad is not None
            self.assertTrue(torch.equal(param.grad, ref_param.grad))

    def test_state_round_trip_is_exact_and_resumes_like_an_uninterrupted_run(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_full')
        ema_model = precision.build_ema_model()
        step = _train_steps(precision, model, ema_model, first_step=0, n_steps=3)
        saved = _save_and_load({
            'precision': precision.state_dict(),
            'model': precision.float32_state_dict(),
            'ema': {k: v.detach().float().cpu() for k, v in ema_model.state_dict().items()},  # as checkpoints store it
        })
        resumed_model = _tiny_model(seed=123)
        resumed = _build(resumed_model, 'bf16_full')
        resumed.load_float32_state_dict(saved['model'])
        resumed.load_state_dict(saved['precision'])
        resumed_ema = resumed.build_ema_model()
        resumed_ema.load_state_dict(saved['ema'])
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in resumed_ema.parameters()))
        assert precision.optimizer is not None and resumed.optimizer is not None
        original_state = precision.optimizer.state_dict()['state']
        resumed_state = resumed.optimizer.state_dict()['state']
        self.assertEqual(original_state.keys(), resumed_state.keys())
        for index, values in original_state.items():
            for name in ('exp_avg', 'exp_avg_sq'):
                self.assertEqual(resumed_state[index][name].dtype, torch.bfloat16)
                self.assertTrue(torch.equal(values[name], resumed_state[index][name]), f'{index}.{name}')
            self.assertEqual(float(values['step']), float(resumed_state[index]['step']))
        for (key, value), other in zip(model.state_dict().items(), resumed_model.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(value, other), key)
        _train_steps(precision, model, ema_model, first_step=step, n_steps=3)
        _train_steps(resumed, resumed_model, resumed_ema, first_step=step, n_steps=3)
        for (key, value), other in zip(model.state_dict().items(), resumed_model.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(value, other), key)
        for (key, value), other in zip(ema_model.state_dict().items(), resumed_ema.state_dict().values(), strict=True):
            self.assertTrue(torch.equal(value, other), key)

    def test_float32_export_is_exact_upcast_and_load_rounds_to_nearest(self) -> None:
        model = _tiny_model()
        precision = _build(model, 'bf16_full')
        _train_steps(precision, model, precision.build_ema_model(), first_step=0, n_steps=2)
        exported = precision.float32_state_dict()
        for key, value in model.state_dict().items():
            self.assertEqual(exported[key].dtype, torch.float32, key)
            self.assertTrue(torch.equal(exported[key], value.float()), key)
        source = _tiny_model(seed=42).state_dict()
        precision.load_float32_state_dict(source)
        for key, value in model.named_parameters():
            self.assertTrue(torch.equal(value, source[key].to(torch.bfloat16)), key)

    def test_rejected_on_mps_and_rejects_a_float32_ema_model(self) -> None:
        with self.assertRaisesRegex(ValueError, 'MPS'):
            eprec.resolve_weights_mode('bf16_full', torch.device('mps'))
        model = _tiny_model()
        precision = _build(model, 'bf16_full')
        with self.assertRaisesRegex(TypeError, 'bfloat16'):
            precision.update_ema(copy.deepcopy(model).float(), step=1, decay=0.9)

    def test_bf16_ema_loses_tiny_per_step_changes_that_the_float32_ema_keeps(self) -> None:
        """Why the arm is unsafe: with decay 0.999 the EMA moves 0.1% of the gap per step. A one-ulp gap below 1.0
        (2^-8) gives steps of about 3.9e-6, far below half a bf16 ulp at 1.0, so the bf16 EMA never moves."""
        one_ulp_down = 1.0 - 2.0 ** -8  # the bf16 neighbour of 1.0 from below
        size, n_updates, decay = 64, 100, 0.999
        results: dict[str, torch.Tensor] = {}
        for mode in ('bf16_full', 'bf16_master'):
            model = FlatWeights(size, 1.0)
            precision = _build(model, mode, weight_decay=0.0)
            ema_model = precision.build_ema_model()
            assert isinstance(ema_model, FlatWeights)
            self.assertTrue(bool((ema_model.weight == 1.0).all()))
            precision.load_float32_state_dict({'weight': torch.full((size,), one_ulp_down)})
            self.assertTrue(bool((model.weight == one_ulp_down).all()))  # representable: the weights moved exactly
            for update in range(n_updates):
                precision.update_ema(ema_model, step=10_000 + update, decay=decay)
            results[mode] = ema_model.weight.detach()
        self.assertEqual(results['bf16_full'].dtype, torch.bfloat16)
        self.assertTrue(bool((results['bf16_full'] == 1.0).all()))
        self.assertEqual(results['bf16_master'].dtype, torch.float32)
        expected = 1.0 - (1.0 - decay ** n_updates) * 2.0 ** -8
        torch.testing.assert_close(results['bf16_master'], torch.full((size,), expected), rtol=0.0, atol=1e-6)
        self.assertTrue(bool((results['bf16_master'] < 1.0).all()))


if __name__ == '__main__':
    unittest.main()
