"""Interface-level CPU-only tests for `EttinMdlmObjective`, `compute_mdlm_loss`, and `#559` probes."""
from __future__ import annotations

import contextlib
import inspect
import re
import sys
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_checkpoint as eckpt
import ettin_mdlm_data as edata
import ettin_mdlm_objective as eobj

VOCAB_PATH = Path(__file__).resolve().parents[1] / 'data/regmb-vocabulary.json'


class _FakeTokenizer:
    mask_token = '[MASK]'
    pad_token = '[PAD]'
    pattern = r'\[MASK\]|\[PAD\]| n| [01]|(?<=\.)\d{2}|[A-Za-z]+|\d+|.'

    def __init__(self, max_vocab: int = 2048) -> None:
        self._max_vocab = max_vocab
        self._stoi: dict[str, int] = {self.pad_token: 0, self.mask_token: 1}
        self._itos: list[str] = [self.pad_token, self.mask_token]

    def __len__(self) -> int:
        return self._max_vocab

    @property
    def pad_token_id(self) -> int:
        return 0

    @property
    def mask_token_id(self) -> int:
        return 1

    @property
    def all_special_ids(self) -> list[int]:
        return [0, 1]

    def _id(self, piece: str) -> int:
        if piece not in self._stoi:
            self._stoi[piece] = len(self._itos)
            self._itos.append(piece)
        return self._stoi[piece]

    def __call__(self, text: str, *, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        del add_special_tokens
        matches = list(re.finditer(self.pattern, text, re.S))
        ids = [self._id(m.group(0)) for m in matches]
        out: dict[str, Any] = {'input_ids': ids}
        if return_offsets_mapping:
            out['offset_mapping'] = [m.span() for m in matches]
        return out


class _TinyModel(nn.Module):
    def __init__(self, vocab_size: int = 2048, dim: int = 16, pad_id: int = 0) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embeddings = nn.Module()
        self.model.embeddings.tok_embeddings = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.model.proj = nn.Linear(dim, dim, bias=False)
        self.model.norm = nn.LayerNorm(dim)

        def _backbone(input_ids: torch.Tensor, attention_mask: torch.Tensor):
            h = self.model.embeddings.tok_embeddings(input_ids)
            h = self.model.norm(h + self.model.proj(h)) * attention_mask.unsqueeze(-1).to(h.dtype)
            return types.SimpleNamespace(last_hidden_state=h)

        self.model.forward = _backbone  # type: ignore[method-assign]
        self.head = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.GELU(), nn.LayerNorm(dim))
        self.decoder = nn.Linear(dim, vocab_size, bias=True)
        self.decoder.weight = self.model.embeddings.tok_embeddings.weight

    def tie_weights(self) -> None:
        self.decoder.weight = self.model.embeddings.tok_embeddings.weight

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return types.SimpleNamespace(logits=self.decoder(self.head(h)))


def _synthetic_row(vocab: edata.RegMBVocab, offset: int = 0) -> np.ndarray:
    row = np.zeros(84, dtype=np.int16)
    for s in range(6):
        row[s * 8 + 0] = 1 + (s + offset) % (len(vocab.itos['species']) - 1)
        row[s * 8 + 1] = 1 + (s + offset) % (len(vocab.itos['ability']) - 1)
        row[s * 8 + 2] = 1 + (s + offset) % (len(vocab.itos['item']) - 1)
        for m in range(4):
            row[s * 8 + 3 + m] = 1 + (s * 4 + m + offset) % (len(vocab.itos['move']) - 1)
        row[s * 8 + 7] = 1 + (s + offset) % (len(vocab.itos['nature']) - 1)
        for j, sp in enumerate((10, 10, 10, 10, 10, 16)):
            row[48 + s * 6 + j] = sp + 1
    return row


class _MaskRecordingModel(nn.Module):
    """Records exact `[MASK]` boolean tensors fed into forward during `accumulate_step`."""

    def __init__(self, vocab_size: int, mask_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.bias = nn.Parameter(torch.zeros(vocab_size))
        self.seen_masks: list[torch.Tensor] = []

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        del attention_mask
        self.seen_masks.append((input_ids == self.mask_id).detach().cpu())
        b, seq_len = input_ids.shape
        return types.SimpleNamespace(logits=self.bias.view(1, 1, -1).expand(b, seq_len, -1))


class EttinMdlmObjectiveTest(unittest.TestCase):
    _last_scalar_reads: int = -1
    tok: _FakeTokenizer
    vocab: edata.RegMBVocab
    batcher: edata.EttinFastBatcher

    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = _FakeTokenizer()
        cls.vocab = edata.load_regmb_vocab(VOCAB_PATH)
        cls.batcher = edata.EttinFastBatcher(cls.tok, cls.vocab, null_ask='n/a')

    def test_compute_mdlm_loss_has_no_mask_mix_param_and_matches_zero_shift_reference(self) -> None:
        # Structural guard: no public entry point accepts raw external u_mask alongside mask_mix.
        sig = inspect.signature(eobj.compute_mdlm_loss)
        self.assertNotIn('mask_mix', sig.parameters)

        torch.manual_seed(0)
        m1 = _TinyModel(vocab_size=64, dim=16, pad_id=0)
        eckpt.enforce_model_invariants(m1)
        m2 = _TinyModel(vocab_size=64, dim=16, pad_id=0)
        eckpt.enforce_model_invariants(m2)
        m2.load_state_dict(m1.state_dict())

        ids = torch.tensor([[3, 4, 0, 5, 0, 6, 7, 8], [9, 0, 10, 0, 11, 12, 0, 13]])
        labels = torch.full_like(ids, -100)
        labels[:, 1:7] = ids[:, 1:7]
        attn = torch.ones_like(ids)
        pad_mask = (labels != -100) & (ids == 0)
        batch = edata.EttinBatch(input_ids=ids, labels=labels, attention_mask=attn, slot_pad_mask=pad_mask)
        t = torch.tensor([0.5, 0.7])
        u = torch.full_like(ids, 0.1, dtype=torch.float32)

        out = eobj.compute_mdlm_loss(m1, batch, mask_id=1, t_values=t, u_mask=u)
        out.loss.backward()

        masked = (u < t.unsqueeze(1)) & (labels != -100)
        noised = torch.where(masked, torch.full_like(ids, 1), ids)
        full_logits = m2(noised, attn).logits
        # MDLM SUBS zero-masking: the [MASK] id (1) can never be the clean token, so its logit is -inf.
        is_mask_col = F.one_hot(torch.tensor(1), 64).bool()
        subs_logits = full_logits.masked_fill(is_mask_col, float('-inf'))
        ce = F.cross_entropy(subs_logits.transpose(1, 2), ids, reduction='none')
        full_loss = (ce * (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1) * masked.float()).sum() / (labels != -100).sum()
        full_loss.backward()

        self.assertAlmostEqual(
            float(out.loss.item()), float(full_loss.item()), delta=1e-5 * max(1.0, abs(float(full_loss.item()))),
        )
        self.assertAlmostEqual(out.value_weighted_nll_sum + out.pad_weighted_nll_sum, out.weighted_nll_sum, delta=1e-4)
        self.assertEqual(out.value_masked_count + out.pad_masked_count, out.masked_count)
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-5)

        # Planted bug: shifting logits right must NOT match zero-shift loss.
        shifted = torch.cat([full_logits[:, :1], full_logits[:, :-1]], dim=1)
        buggy_ce = F.cross_entropy(shifted.transpose(1, 2), ids, reduction='none')
        buggy_loss = (buggy_ce * (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1) * masked.float()).sum() / (labels != -100).sum()
        self.assertGreater(abs(float(out.loss.item()) - float(buggy_loss.item())), 1e-2)

        # Flat weighting w(t) = 2.0 was removed (2026-12-11); only MDLM's 1/t weighting is accepted.
        self.assertEqual(eobj.LOSS_WEIGHTINGS, ('weighted_ce',))
        # `inv_t` is the pre-2026-12-12 name for the same weighting: accepted, mapped, and numerically identical.
        self.assertEqual(eobj.canonical_loss_weighting('inv_t'), 'weighted_ce')
        self.assertIn('inv_t', eobj.LOSS_WEIGHTING_CHOICES)
        self.assertEqual(
            eobj.EttinMdlmObjective(self.batcher, device='cpu', loss_weighting='inv_t').loss_weighting, 'weighted_ce',
        )
        out_alias = eobj.compute_mdlm_loss(m1, batch, mask_id=1, t_values=t, u_mask=u, loss_weighting='inv_t')
        self.assertEqual(float(out_alias.loss.item()), float(out.loss.item()))
        with self.assertRaisesRegex(ValueError, 'uniform'):
            eobj.compute_mdlm_loss(m1, batch, mask_id=1, t_values=t, u_mask=u, loss_weighting='uniform')
        with self.assertRaisesRegex(ValueError, 'uniform'):
            eobj.EttinMdlmObjective(self.batcher, device='cpu', loss_weighting='uniform')

    def test_mask_logit_never_changes_the_loss(self) -> None:
        # SUBS zero-masking: raising the [MASK] logit cannot move the loss, on the sparse and chunked head paths.
        torch.manual_seed(3)
        ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
        labels = ids.clone()
        attn = torch.ones_like(ids)
        batch = edata.EttinBatch(
            input_ids=ids, labels=labels, attention_mask=attn, slot_pad_mask=torch.zeros_like(ids, dtype=torch.bool),
        )
        t = torch.tensor([0.6])
        u = torch.linspace(0.0, 0.9, 8).unsqueeze(0)
        for chunk in (0, 3):
            m = _TinyModel(vocab_size=64, dim=16, pad_id=0)
            eckpt.enforce_model_invariants(m)
            base = eobj.compute_mdlm_loss(m, batch, mask_id=1, t_values=t, u_mask=u, ce_chunk_tokens=chunk).loss
            with torch.no_grad():
                m.decoder.bias[1] += 50.0
            bumped = eobj.compute_mdlm_loss(m, batch, mask_id=1, t_values=t, u_mask=u, ce_chunk_tokens=chunk).loss
            self.assertAlmostEqual(float(base.item()), float(bumped.item()), places=5, msg=f'chunk={chunk}')

    def test_antithetic_t_matches_mdlm_sample_t(self) -> None:
        # MDLM `_sample_t`: exactly one t per 1/B slot, each with its own draw (not one shared offset).
        gen = torch.Generator(device='cpu').manual_seed(11)
        b = 16
        t = eobj.antithetic_t(b, torch.device('cpu'), gen)
        u = (t - edata.TIME_EPSILON) / (1.0 - edata.TIME_EPSILON)
        slots = torch.floor(u * b).clamp(max=b - 1).long()
        self.assertEqual(sorted(slots.tolist()), list(range(b)))
        within = (u * b - slots.float()).sort().values
        self.assertGreater(float((within[-1] - within[0]).item()), 1e-3)

    def test_accumulate_step_applies_mixed_granularity_masking_and_never_bypasses_mask_mix(self) -> None:
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(64)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 64, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)

        def _row_group_uniform_fraction(masks: torch.Tensor, group_ids: np.ndarray, n_groups: int) -> float:
            aligned_rows = 0
            for r in range(len(masks)):
                row_ok = True
                for g in range(n_groups):
                    pos = np.flatnonzero(group_ids == g)
                    if len(pos) <= 1:
                        continue
                    vals = masks[r, pos]
                    if bool(vals.any()) and not bool(vals.all()):
                        row_ok = False
                        break
                if row_ok:
                    aligned_rows += 1
            return aligned_rows / max(len(masks), 1)

        # 1. Pure field-span (1, 0, 0): 100% of rows are strictly semantic-group aligned.
        rec_field = _MaskRecordingModel(len(self.tok), self.batcher.mask_id)
        obj_field = eobj.EttinMdlmObjective(self.batcher, device='cpu', mask_mix=(1.0, 0.0, 0.0))
        obj_field.accumulate_step(
            rec_field, step_batch, micro_batch=16, generator=torch.Generator().manual_seed(11),
            backward=False, fixed_t=0.5,
        )
        field_masks = torch.cat(rec_field.seen_masks, dim=0)
        self.assertEqual(_row_group_uniform_fraction(field_masks, self.batcher.semantic_group_ids, 54), 1.0)

        # 2. Pure whole-Pokemon (0, 1, 0): 100% of rows are strictly whole-Pokemon aligned.
        rec_mon = _MaskRecordingModel(len(self.tok), self.batcher.mask_id)
        obj_mon = eobj.EttinMdlmObjective(self.batcher, device='cpu', mask_mix=(0.0, 1.0, 0.0))
        obj_mon.accumulate_step(
            rec_mon, step_batch, micro_batch=16, generator=torch.Generator().manual_seed(12),
            backward=False, fixed_t=0.5,
        )
        mon_masks = torch.cat(rec_mon.seen_masks, dim=0)
        self.assertEqual(_row_group_uniform_fraction(mon_masks, self.batcher.mon_group_ids, 6), 1.0)

        # 3. Phase-bundle mix (0.5, 0.2, 0.3) vs token-only (0, 0, 1): proves mask_mix is active in accumulate_step!
        rec_mix = _MaskRecordingModel(len(self.tok), self.batcher.mask_id)
        obj_mix = eobj.EttinMdlmObjective(self.batcher, device='cpu', mask_mix=eobj.PHASE_BUNDLE_MASK_MIX)
        obj_mix.accumulate_step(
            rec_mix, step_batch, micro_batch=16, generator=torch.Generator().manual_seed(13),
            backward=False, fixed_t=0.5,
        )
        mix_masks = torch.cat(rec_mix.seen_masks, dim=0)

        rec_tok = _MaskRecordingModel(len(self.tok), self.batcher.mask_id)
        obj_tok = eobj.EttinMdlmObjective(self.batcher, device='cpu', mask_mix=eobj.DEFAULT_MASK_MIX)
        obj_tok.accumulate_step(
            rec_tok, step_batch, micro_batch=16, generator=torch.Generator().manual_seed(13),
            backward=False, fixed_t=0.5,
        )
        tok_masks = torch.cat(rec_tok.seen_masks, dim=0)

        mix_field_aligned = _row_group_uniform_fraction(mix_masks, self.batcher.semantic_group_ids, 54)
        tok_field_aligned = _row_group_uniform_fraction(tok_masks, self.batcher.semantic_group_ids, 54)
        self.assertGreater(mix_field_aligned, 0.5)
        self.assertLess(tok_field_aligned, 0.05)

        # Marginal per-slot masking rate at fixed_t=0.5 stays ~0.5 under 50/20/30 mix.
        emp_rate = float(mix_masks[:, self.batcher.slot_indices].float().mean().item())
        self.assertAlmostEqual(emp_rate, 0.5, delta=0.10)

    def test_accumulate_step_gradient_invariance_across_micro_batches_for_both_token_and_mixed_masking(self) -> None:
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)

        torch.manual_seed(7)
        base = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(base)
        base_state = {k: v.clone() for k, v in base.state_dict().items()}

        for mask_mix, weighting in (
            (eobj.DEFAULT_MASK_MIX, 'weighted_ce'),
            (eobj.PHASE_BUNDLE_MASK_MIX, 'weighted_ce'),
        ):
            objective = eobj.EttinMdlmObjective(
                self.batcher, device='cpu', mask_mix=mask_mix, loss_weighting=weighting
            )
            results: dict[int, tuple[float, dict[str, torch.Tensor]]] = {}
            for mb in (2, 4, 8):
                m = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
                eckpt.enforce_model_invariants(m)
                m.load_state_dict(base_state)
                m.zero_grad(set_to_none=True)
                acc = eobj.LossAccumulator()
                res = objective.accumulate_step(
                    m, step_batch, micro_batch=mb,
                    generator=torch.Generator(device='cpu').manual_seed(4242),
                    acc=acc, backward=True,
                )
                self.assertTrue(res.finite)
                grads = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
                results[mb] = (res.loss, grads)

            ref_loss, ref_grads = results[2]
            for mb in (4, 8):
                loss_val, grads = results[mb]
                self.assertAlmostEqual(loss_val, ref_loss, delta=1e-5 * max(1.0, abs(ref_loss)))
                self.assertEqual(set(grads), set(ref_grads))
                for name, ref_g in ref_grads.items():
                    self.assertTrue(
                        torch.allclose(grads[name], ref_g, atol=1e-5),
                        f'grad mismatch for {name} under mask_mix={mask_mix} micro_batch={mb}',
                    )

    def test_accumulate_step_aborts_cleanly_and_clears_grads_on_non_finite_loss(self) -> None:
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(4)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 4, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)

        class _NanOnSecondChunkModel(nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(vocab_size))
                self.calls = 0

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                self.calls += 1
                b, seq_len = input_ids.shape
                val = self.bias * float('nan') if self.calls == 2 else self.bias
                return types.SimpleNamespace(logits=val.view(1, 1, -1).expand(b, seq_len, -1))

        m = _NanOnSecondChunkModel(len(self.tok))
        objective = eobj.EttinMdlmObjective(self.batcher, device='cpu')
        caller_acc = eobj.LossAccumulator()
        res = objective.accumulate_step(
            m, step_batch, micro_batch=2, generator=torch.Generator().manual_seed(9),
            acc=caller_acc, backward=True, fixed_t=0.5,
        )
        self.assertFalse(res.finite)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertEqual(caller_acc.masked_count, 0.0)
        self.assertEqual(caller_acc.eligible_count, 0.0)

    def test_evaluate_val_is_batch_size_invariant_tracks_t_band_fields_and_shuffles_deterministically(self) -> None:
        val_x = np.stack([_synthetic_row(self.vocab, offset=i * 3) for i in range(6)], axis=0)
        val_w = np.linspace(0.2, 0.8, 6, dtype=np.float32)

        class _PositionSensitiveModel(nn.Module):
            def __init__(self, seq_len: int, vocab_size: int) -> None:
                super().__init__()
                gen = torch.Generator().manual_seed(17)
                self.pos_logits = nn.Parameter(torch.randn(seq_len, vocab_size, generator=gen) * 0.5)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                return types.SimpleNamespace(logits=self.pos_logits[:seq_len].unsqueeze(0).expand(b, -1, -1))

        model = _PositionSensitiveModel(self.batcher.seq_len, len(self.tok))
        objective = eobj.EttinMdlmObjective(self.batcher, device='cpu')

        r_b1 = objective.evaluate_val(model, val_x, val_w, batch_size=1, strata_t=(0.0625, 0.8125, 0.9375))
        r_b4 = objective.evaluate_val(model, val_x, val_w, batch_size=4, strata_t=(0.0625, 0.8125, 0.9375))
        r_unshuf = objective.evaluate_val(
            model, val_x, val_w, batch_size=4, strata_t=(0.0625, 0.8125, 0.9375), shuffle_slots=False
        )
        self.assertAlmostEqual(r_b1['loss'], r_b4['loss'], places=5)
        self.assertAlmostEqual(r_b1['value_ce'], r_b4['value_ce'], places=5)
        self.assertAlmostEqual(r_b1['pad_ce'], r_b4['pad_ce'], places=5)
        self.assertGreater(abs(r_b4['loss'] - r_unshuf['loss']), 1e-4)
        self.assertIn('by_t_band_field_value_ce', r_b4)
        self.assertIsNotNone(r_b4['high_t_item_value_ce'])
        self.assertIsNotNone(r_b4['high_t_statPoints_value_ce'])

        with torch.no_grad():
            model.pos_logits[:, 0].add_(2.0)
        r_pert = objective.evaluate_val(model, val_x, val_w, batch_size=4, strata_t=(0.0625, 0.8125, 0.9375))
        self.assertGreater(abs(r_pert['loss'] - r_b4['loss']), 1e-3)

    def test_constraint_mass_probes_exact_stat_points_convolution_and_duplicate_item_mass(self) -> None:
        objective = eobj.EttinMdlmObjective(self.batcher, device='cpu')

        # 1. Exact convolution match against 33^3 brute force for a non-point-mass distribution.
        row = _synthetic_row(self.vocab, offset=0)
        for s in range(6):
            base = 48 + s * 6
            row[base:base + 3] = [21, 11, 6]  # HP=20, Atk=10, Def=5 -> budget = 31 for (SpA, SpD, Spe)
        int_ids = self.batcher.field_token_table('statPoints', subfield='SpA')[:, 0]
        logits_row = torch.full((len(self.tok),), -30.0)
        for v, lv in {0: 0.0, 5: 0.5, 10: 1.0, 15: 0.8, 25: 0.3, 32: -0.2}.items():
            logits_row[int(int_ids[v])] = lv
        logits_row[7] = 0.2  # off-integer token mass
        probs_full = torch.softmax(logits_row, dim=-1)
        p_int = probs_full[torch.tensor(int_ids, dtype=torch.long)].numpy()
        brute_legal = sum(
            float(p_int[a] * p_int[b] * p_int[c])
            for a in range(33)
            for b in range(33)
            for c in range(33)
            if a + b + c <= 31
        )
        brute_valid = float(p_int.sum() ** 3)

        class _ConstDistModel(nn.Module):
            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                return types.SimpleNamespace(logits=logits_row.view(1, 1, -1).expand(b, seq_len, -1).clone())

        probe_conv = objective.evaluate_constraint_probes(
            _ConstDistModel(), row[None, :], np.array([0.5], dtype=np.float32), max_teams=1, batch_size=4
        )
        self.assertAlmostEqual(probe_conv['stat_points_legal_mass'], brute_legal, places=5)
        self.assertAlmostEqual(probe_conv['stat_points_valid_int_mass'], brute_valid, places=5)
        self.assertAlmostEqual(probe_conv['stat_points_legal_given_valid'], brute_legal / brute_valid, places=5)

        # 2. Planted legal vs illegal models using ONLY public EttinFastBatcher APIs.
        batcher = self.batcher
        sp_pos = batcher.slot_positions(field='statPoints', subfields=('SpA', 'SpD', 'Spe'))
        sp_tables = [batcher.field_token_table('statPoints', subfield=st)[:, 0] for st in ('SpA', 'SpD', 'Spe')]
        item_pos = batcher.slot_positions(field='item')
        item_table = batcher.field_token_table('item', include_empty=True)
        item_len = int(batcher.slot_lens['item'])

        class _PlantedModel(nn.Module):
            def __init__(self, target_sp: int, target_item_npz_id: int) -> None:
                super().__init__()
                self.target_sp = target_sp
                self.target_item_npz_id = target_item_npz_id

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                logits = torch.full((b, seq_len, len(batcher.tokenizer)), -30.0)
                for idx_p, pos in enumerate(sp_pos):
                    tid = int(sp_tables[idx_p % 3][self.target_sp])
                    logits[:, pos, tid] = 30.0
                it_toks = item_table[self.target_item_npz_id]
                for idx_p, pos in enumerate(item_pos):
                    logits[:, pos, int(it_toks[idx_p % item_len])] = 30.0
                return types.SimpleNamespace(logits=logits)

        val_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(2)], axis=0)
        val_w = np.linspace(0.3, 0.7, 2, dtype=np.float32)
        _, probe_x, _ = batcher.assemble(val_x, val_w, shuffle_slots=True, rng=np.random.default_rng(20261203))
        vis_item_row0 = int(probe_x[0, 0 * 8 + 2])
        all_vis_items = {int(probe_x[i, s * 8 + 2]) for i in range(2) for s in (0, 1, 2)}
        unused_item = next(idx for idx in range(1, len(self.vocab.itos['item'])) if idx not in all_vis_items)

        p_legal = objective.evaluate_constraint_probes(_PlantedModel(12, unused_item), val_x, val_w, max_teams=2)
        self.assertAlmostEqual(p_legal['stat_points_legal_mass'], 1.0, places=4)
        self.assertAlmostEqual(p_legal['dup_item_forbidden_mass'], 0.0, places=4)
        self.assertAlmostEqual(p_legal['dup_item_forbidden_valid_share'], 0.0, places=4)

        p_illegal = objective.evaluate_constraint_probes(
            _PlantedModel(13, vis_item_row0), val_x[:1], val_w[:1], max_teams=1
        )
        self.assertAlmostEqual(p_illegal['stat_points_legal_mass'], 0.0, places=4)
        self.assertAlmostEqual(p_illegal['stat_points_valid_int_mass'], 1.0, places=4)
        self.assertAlmostEqual(p_illegal['dup_item_forbidden_mass'], 1.0, places=4)
        self.assertAlmostEqual(p_illegal['dup_item_forbidden_valid_share'], 1.0, places=4)

    def test_train_probe_t_bounds_sliced_global_antithetic_draws(self) -> None:
        gen = torch.Generator(device='cpu').manual_seed(2026)
        gb = 128
        for mb in (8, 16, 32, 64, 128):
            probe_t = eobj.train_probe_t(mb, gb)
            max_slice_mean = 0.0
            for _ in range(1500):
                t_full = eobj.antithetic_t(gb, torch.device('cpu'), gen)
                for start in range(0, gb, mb):
                    m = float(t_full[start:start + mb].mean().item())
                    if m > max_slice_mean:
                        max_slice_mean = m
            self.assertGreaterEqual(probe_t, max_slice_mean)

    def _run_legacy_reference_chunks(
        self,
        model: nn.Module,
        step_batch: edata.EttinBatch,
        t_cpu: torch.Tensor,
        u_cpu: torch.Tensor,
        *,
        dev: torch.device,
        weighting: str,
    ) -> dict[str, Any]:
        ref_acc = eobj.LossAccumulator()
        for s0, s1 in ((0, 4), (4, 8)):
            ch = step_batch.slice(s0, s1, device=dev)
            t_c, u_c = t_cpu[s0:s1].to(dev), u_cpu[s0:s1].to(dev)
            maskable = ch.labels != -100
            masked = (u_c < t_c.unsqueeze(1).expand_as(maskable)) & maskable
            noised = torch.where(masked, torch.full_like(ch.input_ids, self.batcher.mask_id), ch.input_ids)
            logits_m = eckpt.sparse_slot_logits(model, noised, ch.attention_mask, masked)
            ce = F.cross_entropy(
                logits_m.float().index_fill(-1, torch.tensor([self.batcher.mask_id], device=logits_m.device), float('-inf')),
                ch.labels[masked], reduction='none',
            )
            w = 1.0 / (t_c + edata.WEIGHT_EPS) if weighting == 'weighted_ce' else torch.full_like(t_c, 2.0)
            wnll = ce * w.unsqueeze(1).expand_as(masked)[masked]
            elig = int(maskable.sum().item())
            loss = wnll.sum() / float(max(elig, 1))
            (loss * 0.5).backward()
            is_pad = ch.slot_pad_mask[masked]
            is_val = ~is_pad
            n_st = len(edata.VAL_STRATA_T)
            tok_bins = torch.clamp((t_c * float(n_st)).long(), 0, n_st - 1).unsqueeze(1).expand_as(masked)[masked]
            s_dict = {
                f't_{t_mid:.4f}': (
                    float(ce[ib & is_val].sum().item()), int((ib & is_val).sum().item()),
                    float(ce[ib & is_pad].sum().item()), int((ib & is_pad).sum().item()),
                )
                for idx_s, t_mid in enumerate(edata.VAL_STRATA_T)
                if bool((ib := (tok_bins == idx_s)).any())
            }
            ref_acc.add(
                eobj.EttinLossOutput(
                    loss=loss, weighted_nll_sum=float(wnll.sum().item()),
                    eligible_count=elig, masked_count=int(masked.sum().item()),
                    unweighted_ce_sum=float(ce.sum().item()),
                    value_ce_sum=float(ce[is_val].sum().item()), value_masked_count=int(is_val.sum().item()),
                    value_weighted_nll_sum=float(wnll[is_val].sum().item()),
                    pad_ce_sum=float(ce[is_pad].sum().item()), pad_masked_count=int(is_pad.sum().item()),
                    pad_weighted_nll_sum=float(wnll[is_pad].sum().item()),
                    stratum_sums=s_dict,
                )
            )
        return ref_acc.finalize()

    def _assert_loss_dict_parity(self, got: dict[str, Any], exp: dict[str, Any], *, tol: float, tag: str) -> None:
        for key in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce', 'value_weighted_loss', 'pad_weighted_loss'):
            self.assertAlmostEqual(got[key], exp[key], delta=tol * max(1.0, abs(exp[key])), msg=f'{tag}:{key}')
        for key in ('masked_count', 'value_masked_count', 'pad_masked_count'):
            self.assertEqual(got[key], exp[key])
        self.assertEqual(set(got['by_stratum']), set(exp['by_stratum']))
        for sk, sv in exp['by_stratum'].items():
            self.assertEqual(got['by_stratum'][sk]['value_masked_count'], sv['value_masked_count'])
            self.assertEqual(got['by_stratum'][sk]['pad_masked_count'], sv['pad_masked_count'])
            self.assertAlmostEqual(got['by_stratum'][sk]['value_ce'], sv['value_ce'], delta=tol * max(1.0, abs(sv['value_ce'])))
            self.assertAlmostEqual(got['by_stratum'][sk]['pad_ce'], sv['pad_ce'], delta=tol * max(1.0, abs(sv['pad_ce'])))

    def test_device_resident_loss_and_stratum_accumulation_matches_legacy_reference(self) -> None:
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)

        torch.manual_seed(19)
        base = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(base)
        base_state = {k: v.clone() for k, v in base.state_dict().items()}
        t_cpu = torch.tensor([0.05, 0.18, 0.31, 0.44, 0.56, 0.69, 0.82, 0.94], dtype=torch.float32)
        u_cpu = torch.rand(step_batch.input_ids.shape, generator=torch.Generator().manual_seed(77), dtype=torch.float32)

        devices = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else [])
        for dev_name in devices:
            dev = torch.device(dev_name)
            tol = 1e-4 if dev.type == 'mps' else 1e-6
            for weighting in eobj.LOSS_WEIGHTINGS:
                m_new = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).to(dev)
                m_ref = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).to(dev)
                eckpt.enforce_model_invariants(m_new)
                eckpt.enforce_model_invariants(m_ref)
                m_new.load_state_dict(base_state)
                m_ref.load_state_dict(base_state)

                dev_acc = eobj.LossAccumulator()
                for s0, s1 in ((0, 4), (4, 8)):
                    out_dev = eobj._compute_mdlm_loss_device(
                        m_new, step_batch.slice(s0, s1, device=dev), mask_id=self.batcher.mask_id,
                        t_values=t_cpu[s0:s1].to(dev), u_mask=u_cpu[s0:s1].to(dev),
                        track_strata=True, loss_weighting=weighting,
                        field_type_ids=torch.from_numpy(self.batcher.slot_field_type_ids).to(dev),
                    )
                    (out_dev.loss * 0.5).backward()
                    dev_acc.add_device(out_dev)
                got = dev_acc.finalize()
                exp = self._run_legacy_reference_chunks(m_ref, step_batch, t_cpu, u_cpu, dev=dev, weighting=weighting)
                self._assert_loss_dict_parity(got, exp, tol=tol, tag=f'{dev_name}:{weighting}')
                for (name, p_new), (_, p_ref) in zip(m_new.named_parameters(), m_ref.named_parameters(), strict=True):
                    self.assertTrue(torch.allclose(p_new.grad, p_ref.grad, atol=tol, rtol=tol), f'grad mismatch {dev_name}:{name}')

        # Zero-masked edge case (t=0 -> 0 masked tokens): zero loss, finite, backward succeeds with zero grads.
        m_zero = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(m_zero)
        out_zero = eobj._compute_mdlm_loss_device(
            m_zero, step_batch.slice(0, 2), mask_id=self.batcher.mask_id,
            t_values=torch.zeros(2), u_mask=torch.full((2, self.batcher.seq_len), 0.5),
            track_strata=True,
        )
        out_zero.loss.backward()
        self.assertEqual(float(out_zero.loss.item()), 0.0)
        z_acc = eobj.LossAccumulator()
        z_acc.add_device(out_zero)
        z_fin = z_acc.finalize()
        self.assertEqual(z_fin['masked_count'], 0)
        self.assertEqual(z_fin['loss'], 0.0)

    def test_accumulate_step_eliminates_per_chunk_scalar_syncs_in_torch_profiler(self) -> None:
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)

        m = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(m)
        objective = eobj.EttinMdlmObjective(self.batcher, device='cpu')
        epoch_acc = eobj.LossAccumulator()
        gen = torch.Generator(device='cpu').manual_seed(123)

        # 4 gradient-accumulation chunks in one global step:
        # - <= 1 scalar read at the step boundary (finite guard)
        # - <= 1 aten::nonzero per chunk (shared across sparse_slot_logits, labels, weights, pad, and strata)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            res = objective.accumulate_step(
                m, step_batch, micro_batch=2, generator=gen, acc=epoch_acc,
                backward=True, track_strata=True, materialize_metrics=False,
            )
        self.assertTrue(res.finite)
        # Unmaterialized scalar fields must be NaN (never silently 0.0).
        self.assertTrue(np.isnan(res.loss))
        self.assertTrue(np.isnan(res.unweighted_ce))
        item_calls = sum(
            int(ev.count) for ev in prof.key_averages()
            if ev.key in ('aten::item', 'aten::_local_scalar_dense')
        )
        nonzero_calls = sum(int(ev.count) for ev in prof.key_averages() if ev.key == 'aten::nonzero')
        self.assertLessEqual(item_calls, 2)
        self.assertLessEqual(nonzero_calls, 4)
        fin = epoch_acc.finalize()
        self.assertGreater(fin['masked_count'], 0)
        self.assertIn('by_stratum', fin)

        # Multi-chunk step with materialize_metrics=False and chunk-2 NaN clears grads and leaves acc untouched.
        class _NanSecondChunk(nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.bias = nn.Parameter(torch.zeros(vocab_size))
                self.calls = 0

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                self.calls += 1
                b, seq_len = input_ids.shape
                val = self.bias * float('nan') if self.calls == 2 else self.bias
                return types.SimpleNamespace(logits=val.view(1, 1, -1).expand(b, seq_len, -1))

        m_nan = _NanSecondChunk(len(self.tok))
        nan_acc = eobj.LossAccumulator()
        res_nan = objective.accumulate_step(
            m_nan, step_batch.slice(0, 4), micro_batch=2, generator=torch.Generator().manual_seed(9),
            acc=nan_acc, backward=True, fixed_t=0.5, materialize_metrics=False,
        )
        self.assertFalse(res_nan.finite)
        self.assertTrue(all(p.grad is None for p in m_nan.parameters()))
        self.assertEqual(nan_acc.masked_count, 0.0)
        self.assertEqual(nan_acc.eligible_count, 0.0)

    def test_chunked_lm_head_ce_matches_full_materialization_loss_strata_and_tied_gradients(self) -> None:
        rows = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(6)], axis=0)
        asks = np.linspace(0.2, 0.8, 6, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows, asks)
        self.assertTrue(step_batch.all_unpadded)

        for loss_weighting in eobj.LOSS_WEIGHTINGS:
            for micro_batch in (6, 2):
                torch.manual_seed(42)
                m_full = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
                eckpt.enforce_model_invariants(m_full)
                m_chunk = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
                eckpt.enforce_model_invariants(m_chunk)
                m_chunk.load_state_dict(m_full.state_dict())
                self.assertTrue(eckpt._embeddings_tied(m_chunk))

                obj_full = eobj.EttinMdlmObjective(
                    self.batcher, device='cpu', loss_weighting=loss_weighting, ce_chunk_tokens=0,
                )
                obj_chunk = eobj.EttinMdlmObjective(
                    self.batcher, device='cpu', loss_weighting=loss_weighting, ce_chunk_tokens=37,
                )

                acc_full = eobj.LossAccumulator()
                acc_chunk = eobj.LossAccumulator()
                res_full = obj_full.accumulate_step(
                    m_full, step_batch, micro_batch=micro_batch,
                    generator=torch.Generator(device='cpu').manual_seed(77),
                    acc=acc_full, backward=True, track_strata=True,
                )
                res_chunk = obj_chunk.accumulate_step(
                    m_chunk, step_batch, micro_batch=micro_batch,
                    generator=torch.Generator(device='cpu').manual_seed(77),
                    acc=acc_chunk, backward=True, track_strata=True,
                )
                self.assertTrue(res_full.finite and res_chunk.finite)
                for key in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce', 'value_weighted_loss', 'pad_weighted_loss'):
                    self.assertAlmostEqual(
                        float(res_full.metrics[key]), float(res_chunk.metrics[key]), delta=1e-4,
                        msg=f'{loss_weighting} mb={micro_batch} metric={key}',
                    )
                self.assertEqual(res_full.metrics['by_stratum'].keys(), res_chunk.metrics['by_stratum'].keys())
                for sk, sv in res_full.metrics['by_stratum'].items():
                    cv = res_chunk.metrics['by_stratum'][sk]
                    self.assertEqual(sv['value_masked_count'], cv['value_masked_count'])
                    self.assertEqual(sv['pad_masked_count'], cv['pad_masked_count'])
                    self.assertAlmostEqual(sv['value_ce'], cv['value_ce'], delta=1e-4)
                    self.assertAlmostEqual(sv['pad_ce'], cv['pad_ce'], delta=1e-4)

                # Tied-weight and all parameter gradients match within tight numerical tolerance.
                for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters(), strict=True):
                    self.assertEqual(n1, n2)
                    self.assertIsNotNone(p1.grad)
                    self.assertIsNotNone(p2.grad)
                    max_gdiff = float((p1.grad - p2.grad).abs().max().item())
                    self.assertLess(max_gdiff, 1e-4, f'{loss_weighting} mb={micro_batch} param={n1} diff={max_gdiff}')

        # Validation (no_grad) and differentiable compute_mdlm_loss parity + zero-masked edge case.
        val_full = obj_full.evaluate_val(m_full, rows, asks, batch_size=3, strata_t=(0.25, 0.75), shuffle_slots=False)
        val_chunk = obj_chunk.evaluate_val(m_chunk, rows, asks, batch_size=3, strata_t=(0.25, 0.75), shuffle_slots=False)
        for key in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce'):
            self.assertAlmostEqual(float(val_full[key]), float(val_chunk[key]), delta=1e-4)
        self.assertEqual(
            val_full['by_t_band_field_value_ce'].keys(), val_chunk['by_t_band_field_value_ce'].keys(),
        )

        # Differentiable compute_mdlm_loss with chunking matches unchunked gradients.
        m_full.zero_grad(set_to_none=True)
        m_chunk.zero_grad(set_to_none=True)
        t_vec = torch.linspace(0.2, 0.8, 6, dtype=torch.float32)
        u_mat = torch.rand((6, step_batch.input_ids.shape[1]), generator=torch.Generator().manual_seed(99))
        out_f = eobj.compute_mdlm_loss(m_full, step_batch, mask_id=self.batcher.mask_id, t_values=t_vec, u_mask=u_mat, ce_chunk_tokens=0)
        out_c = eobj.compute_mdlm_loss(m_chunk, step_batch, mask_id=self.batcher.mask_id, t_values=t_vec, u_mask=u_mat, ce_chunk_tokens=37)
        out_f.loss.backward()
        out_c.loss.backward()
        self.assertAlmostEqual(float(out_f.loss.item()), float(out_c.loss.item()), delta=1e-4)
        for p1, p2 in zip(m_full.parameters(), m_chunk.parameters(), strict=True):
            self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-4)

        # Zero-masked batch edge case (t=0.0): no crash, zero loss, finite, and zero grads on all params (incl. head & decoder.bias).
        m_chunk.zero_grad(set_to_none=True)
        res_zero = obj_chunk.accumulate_step(
            m_chunk, step_batch.slice(0, 2), micro_batch=2, backward=True, fixed_t=0.0,
        )
        self.assertTrue(res_zero.finite)
        self.assertEqual(res_zero.masked_count, 0)
        self.assertEqual(res_zero.loss, 0.0)
        for name, param in m_chunk.named_parameters():
            self.assertIsNotNone(param.grad, f'expected zero grad on {name} when n_masked == 0')
            self.assertEqual(float(param.grad.abs().max().item()), 0.0)

        # Zero per-chunk aten::item syncs across many chunks (37-token chunks -> ~25 chunks).
        m_chunk.zero_grad(set_to_none=True)
        sync_acc = eobj.LossAccumulator()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            res_sync = obj_chunk.accumulate_step(
                m_chunk, step_batch, micro_batch=6, generator=torch.Generator().manual_seed(77),
                acc=sync_acc, backward=True, track_strata=True, materialize_metrics=False,
            )
        self.assertTrue(res_sync.finite)
        item_calls = sum(
            int(ev.count) for ev in prof.key_averages()
            if ev.key in ('aten::item', 'aten::_local_scalar_dense')
        )
        self.assertLessEqual(item_calls, 2)

    def test_compiled_chunked_lm_head_ce_matches_full_materialization_on_cpu(self) -> None:
        rows = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(6)], axis=0)
        asks = np.linspace(0.2, 0.8, 6, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows, asks)

        torch.manual_seed(42)
        m_full = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(m_full)
        m_comp = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(m_comp)
        m_comp.load_state_dict(m_full.state_dict())

        comp_info = eckpt.compile_model(
            m_comp, device=torch.device('cpu'), backend='aot_eager', compile_lm_head_chunk=True, _allow_non_cuda=True,
        )
        self.assertTrue(comp_info['compiled'])
        self.assertIsNotNone(eckpt.get_compiled_chunk_head_ce(m_comp))
        obj_full = eobj.EttinMdlmObjective(
            self.batcher, device=torch.device('cpu'), loss_weighting='weighted_ce', ce_chunk_tokens=0,
        )
        obj_comp = eobj.EttinMdlmObjective(
            self.batcher, device=torch.device('cpu'), loss_weighting='weighted_ce', ce_chunk_tokens=32,
        )
        try:
            m_full.zero_grad(set_to_none=True)
            m_comp.zero_grad(set_to_none=True)
            res_f = obj_full.accumulate_step(
                m_full, step_batch, micro_batch=2, generator=torch.Generator().manual_seed(123),
                backward=True, track_strata=True,
            )
            res_c = obj_comp.accumulate_step(
                m_comp, step_batch, micro_batch=2, generator=torch.Generator().manual_seed(123),
                backward=True, track_strata=True,
            )
            for key in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce'):
                self.assertAlmostEqual(float(res_f.metrics[key]), float(res_c.metrics[key]), delta=1e-4)
            for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_comp.named_parameters(), strict=True):
                self.assertEqual(n1, n2)
                self.assertIsNotNone(p1.grad)
                self.assertIsNotNone(p2.grad)
                self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-4, f'compiled chunk grad diff on {n1}')
            val_full = obj_full.evaluate_val(m_full, rows, asks, batch_size=3, strata_t=(0.25, 0.75), shuffle_slots=False)
            val_comp = obj_comp.evaluate_val(m_comp, rows, asks, batch_size=3, strata_t=(0.25, 0.75), shuffle_slots=False)
            for key in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce'):
                self.assertAlmostEqual(float(val_full[key]), float(val_comp[key]), delta=1e-4)
        finally:
            eckpt.uncompile_model(m_comp)
            if hasattr(torch, '_dynamo'):
                torch._dynamo.reset()

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_chunked_lm_head_ce_matches_full_materialization_on_cuda_amp_bf16(self) -> None:
        dev = torch.device('cuda')
        rows = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(6)], axis=0)
        asks = np.linspace(0.2, 0.8, 6, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows, asks)

        torch.manual_seed(42)
        m_full = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).to(dev)
        eckpt.enforce_model_invariants(m_full)
        m_chunk = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).to(dev)
        eckpt.enforce_model_invariants(m_chunk)
        m_chunk.load_state_dict(m_full.state_dict())

        obj_full = eobj.EttinMdlmObjective(
            self.batcher, device=dev, loss_weighting='weighted_ce', use_amp_bf16=True, ce_chunk_tokens=0,
        )
        obj_chunk = eobj.EttinMdlmObjective(
            self.batcher, device=dev, loss_weighting='weighted_ce', use_amp_bf16=True, ce_chunk_tokens=37,
        )
        res_full = obj_full.accumulate_step(
            m_full, step_batch, micro_batch=6, generator=torch.Generator(device=dev).manual_seed(77),
            backward=True, track_strata=True,
        )
        res_chunk = obj_chunk.accumulate_step(
            m_chunk, step_batch, micro_batch=6, generator=torch.Generator(device=dev).manual_seed(77),
            backward=True, track_strata=True,
        )
        self.assertTrue(res_full.finite and res_chunk.finite)
        for key in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce', 'value_weighted_loss', 'pad_weighted_loss'):
            self.assertAlmostEqual(float(res_full.metrics[key]), float(res_chunk.metrics[key]), delta=1e-2)
        for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters(), strict=True):
            self.assertEqual(n1, n2)
            self.assertIsNotNone(p1.grad)
            self.assertIsNotNone(p2.grad)
            max_gdiff = float((p1.grad - p2.grad).abs().max().item())
            self.assertLess(max_gdiff, 5e-2, f'CUDA amp_bf16 param={n1} diff={max_gdiff}')

    def test_cached_evaluate_val_matches_uncached_bit_for_bit_and_is_batch_invariant(self) -> None:
        val_x = np.stack([_synthetic_row(self.vocab, offset=i * 5) for i in range(7)], axis=0)
        val_w = np.linspace(0.15, 0.85, 7, dtype=np.float32)
        strata = (0.0625, 0.3125, 0.5625, 0.8125, 0.9375)

        torch.manual_seed(91)
        model = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).eval()
        eckpt.enforce_model_invariants(model)

        for chunk_tokens in (0, 64):
            for weighting in eobj.LOSS_WEIGHTINGS:
                obj = eobj.EttinMdlmObjective(
                    self.batcher, device='cpu', loss_weighting=weighting, use_amp_bf16=False, ce_chunk_tokens=chunk_tokens,
                )
                ref = obj.evaluate_val(model, val_x, val_w, batch_size=3, strata_t=strata, use_cache=False)
                cached_b1 = obj.evaluate_val(model, val_x, val_w, batch_size=1, strata_t=strata, use_cache=True)
                cached_b3 = obj.evaluate_val(model, val_x, val_w, batch_size=3, strata_t=strata, use_cache=True)
                cached_b7 = obj.evaluate_val(model, val_x, val_w, batch_size=7, strata_t=strata, use_cache=True)

                for cand in (cached_b1, cached_b3, cached_b7):
                    for key in (
                        'loss', 'unweighted_ce', 'value_ce', 'pad_ce',
                        'value_weighted_loss', 'pad_weighted_loss',
                        'high_t_item_value_ce', 'high_t_statPoints_value_ce',
                    ):
                        self.assertAlmostEqual(
                            float(cand[key]), float(ref[key]), delta=1e-6,
                            msg=f'chunk={chunk_tokens} weighting={weighting} key={key}',
                        )
                    for key in ('masked_count', 'value_masked_count', 'pad_masked_count'):
                        self.assertEqual(cand[key], ref[key])
                    self.assertEqual(set(cand['by_stratum'].keys()), set(ref['by_stratum'].keys()))
                    for sk, sref in ref['by_stratum'].items():
                        for field in ('loss', 'unweighted_ce', 'value_ce', 'pad_ce'):
                            self.assertAlmostEqual(float(cand['by_stratum'][sk][field]), float(sref[field]), delta=1e-6)
                    self.assertEqual(
                        set(cand['by_t_band_field_value_ce'].keys()),
                        set(ref['by_t_band_field_value_ce'].keys()),
                    )
                    for band, fields in ref['by_t_band_field_value_ce'].items():
                        for fname, fval in fields.items():
                            self.assertAlmostEqual(
                                float(cand['by_t_band_field_value_ce'][band][fname]), float(fval), delta=1e-6,
                            )

    def test_cached_evaluate_val_reuses_static_tensors_avoids_nonzero_and_detects_mutations(self) -> None:
        from unittest import mock

        val_x = np.stack([_synthetic_row(self.vocab, offset=i * 2) for i in range(6)], axis=0)
        val_w = np.linspace(0.2, 0.8, 6, dtype=np.float32)
        strata = (0.25, 0.75)

        torch.manual_seed(11)
        model = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).eval()
        eckpt.enforce_model_invariants(model)
        obj = eobj.EttinMdlmObjective(self.batcher, device='cpu', ce_chunk_tokens=64)

        # Warm the validation cache explicitly once.
        obj.prepare_val_cache(val_x, val_w, strata_t=strata, shuffle_slots=True, shuffle_moves=True)

        # Second call must not re-hash, re-shuffle, re-assemble, or call torch.nonzero.
        with (
            mock.patch.object(edata, 'deterministic_shuffle_rows_84', side_effect=AssertionError('re-shuffled')),
            mock.patch.object(edata, 'deterministic_stratum_u_mask', side_effect=AssertionError('re-hashed')),
            mock.patch.object(self.batcher, 'assemble', side_effect=AssertionError('re-assembled')),
            mock.patch.object(torch, 'nonzero', side_effect=AssertionError('called torch.nonzero on cached val')),
        ):
            r_cached = obj.evaluate_val(model, val_x, val_w, batch_size=2, strata_t=strata, use_cache=True)

        r_uncached = obj.evaluate_val(model, val_x, val_w, batch_size=2, strata_t=strata, use_cache=False)
        self.assertAlmostEqual(float(r_cached['loss']), float(r_uncached['loss']), delta=1e-6)

        # Mutating val_x in place must invalidate the cache automatically (never return stale loss).
        val_x[0, 0] = (int(val_x[0, 0]) % 5) + 1
        r_mut_cached = obj.evaluate_val(model, val_x, val_w, batch_size=2, strata_t=strata, use_cache=True)
        r_mut_uncached = obj.evaluate_val(model, val_x, val_w, batch_size=2, strata_t=strata, use_cache=False)
        self.assertAlmostEqual(float(r_mut_cached['loss']), float(r_mut_uncached['loss']), delta=1e-6)

    def test_cached_evaluate_val_handles_empty_mask_batch_parity(self) -> None:
        val_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(4)], axis=0)
        val_w = np.linspace(0.2, 0.8, 4, dtype=np.float32)
        torch.manual_seed(19)
        model = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id).eval()
        eckpt.enforce_model_invariants(model)
        obj = eobj.EttinMdlmObjective(self.batcher, device='cpu', ce_chunk_tokens=32)

        # Extremely small t guarantees some single-row batches have zero masked tokens.
        ref = obj.evaluate_val(model, val_x, val_w, batch_size=1, strata_t=(0.0005, 0.5), use_cache=False)
        cand = obj.evaluate_val(model, val_x, val_w, batch_size=1, strata_t=(0.0005, 0.5), use_cache=True)
        self.assertAlmostEqual(float(cand['loss']), float(ref['loss']), delta=1e-6)
        self.assertEqual(cand['masked_count'], ref['masked_count'])

    def _step_with_selection(
        self,
        selection: str,
        step_batch: edata.EttinBatch,
        base_state: dict[str, torch.Tensor],
        *,
        ce_chunk_tokens: int,
        micro_batch: int,
        mask_mix: tuple[float, float, float] = eobj.DEFAULT_MASK_MIX,
        fixed_t: float | None = None,
        profile: bool = False,
    ) -> tuple[eobj.StepResult, dict[str, Any], nn.Module, int]:
        model = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(model)
        model.load_state_dict(base_state)
        obj = eobj.EttinMdlmObjective(
            self.batcher, device='cpu', ce_chunk_tokens=ce_chunk_tokens,
            mask_mix=mask_mix, masked_token_selection=selection,
        )
        acc = eobj.LossAccumulator()
        gen = torch.Generator(device=obj.noise_device).manual_seed(2026)
        ctx = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else None
        with ctx if ctx is not None else contextlib.nullcontext():
            res = obj.accumulate_step(
                model, step_batch, micro_batch=micro_batch, generator=gen, acc=acc,
                backward=True, track_strata=True, fixed_t=fixed_t, materialize_metrics=False,
            )
        nonzero_calls = (
            sum(int(ev.count) for ev in ctx.key_averages() if ev.key == 'aten::nonzero') if ctx is not None else -1
        )
        scalar_reads = (
            sum(int(ev.count) for ev in ctx.key_averages() if ev.key in ('aten::item', 'aten::_local_scalar_dense'))
            if ctx is not None else -1
        )
        self._last_scalar_reads = scalar_reads
        return res, acc.finalize(), model, nonzero_calls

    def test_static_masked_token_selections_match_nonzero_with_zero_nonzero_calls(self) -> None:
        """`all_slots` and `host_noise` (#628) reproduce the `nonzero` loss, strata, and gradients without `nonzero`."""
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)
        torch.manual_seed(31)
        base = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(base)
        base_state = {k: v.clone() for k, v in base.state_dict().items()}

        # On CPU every selection draws from the same CPU generator, so all three see identical masks.
        # Each case lists ce_chunk_tokens, micro_batch, mask_mix and fixed_t.
        cases: tuple[tuple[int, int, tuple[float, float, float], float | None], ...] = (
            (0, 8, eobj.DEFAULT_MASK_MIX, None),
            (64, 8, eobj.DEFAULT_MASK_MIX, None),
            (64, 3, eobj.DEFAULT_MASK_MIX, None),
            (64, 4, eobj.PHASE_BUNDLE_MASK_MIX, None),
            (64, 4, eobj.DEFAULT_MASK_MIX, 1.0),
        )
        for chunk, micro, mix, fixed_t in cases:
            kw: dict[str, Any] = {
                'ce_chunk_tokens': chunk, 'micro_batch': micro, 'mask_mix': mix, 'fixed_t': fixed_t, 'profile': True,
            }
            res_ref, fin_ref, m_ref, nz_ref = self._step_with_selection('nonzero', step_batch, base_state, **kw)
            self.assertTrue(res_ref.finite)
            self.assertGreater(nz_ref, 0, f'{kw}: baseline should still use nonzero')
            for selection in ('all_slots', 'host_noise'):
                tag = f'{selection} {kw}'
                res, fin, m_new, nz = self._step_with_selection(selection, step_batch, base_state, **kw)
                self.assertTrue(res.finite, tag)
                self.assertEqual(nz, 0, f'{tag}: aten::nonzero calls')
                # One `.item()` (and its `_local_scalar_dense`) for the step-boundary finite check, nothing else.
                self.assertLessEqual(self._last_scalar_reads, 2, f'{tag}: host-device scalar reads')
                self._assert_loss_dict_parity(fin, fin_ref, tol=1e-6, tag=tag)
                for (name, p_new), (_, p_ref) in zip(m_new.named_parameters(), m_ref.named_parameters(), strict=True):
                    g_new, g_ref = p_new.grad, p_ref.grad
                    assert g_new is not None and g_ref is not None, f'{tag}: {name}'
                    self.assertTrue(
                        torch.allclose(g_new, g_ref, atol=1e-6, rtol=1e-5),
                        f'{tag}: grad {name} max diff {float((g_new - g_ref).abs().max())}',
                    )

        # Zero masked tokens (t = 0): zero loss, zero counts, zero (not missing) gradients.
        for selection in ('all_slots', 'host_noise'):
            res0, fin0, m0, nz0 = self._step_with_selection(
                selection, step_batch, base_state, ce_chunk_tokens=64, micro_batch=4, fixed_t=0.0, profile=True,
            )
            self.assertTrue(res0.finite)
            self.assertEqual(nz0, 0)
            self.assertEqual(fin0['masked_count'], 0)
            self.assertEqual(fin0['loss'], 0.0)
            for name, param in m0.named_parameters():
                grad = param.grad
                assert grad is not None, f'{selection}: {name}'
                self.assertEqual(float(grad.abs().max()), 0.0, f'{selection}: {name}')

    def test_static_selections_keep_one_lm_head_chunk_shape_and_t_band_field_parity(self) -> None:
        rows_x = np.stack([_synthetic_row(self.vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)
        step_batch, _, _ = self.batcher.assemble(rows_x, rows_w)
        torch.manual_seed(5)
        base = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(base)
        base_state = {k: v.clone() for k, v in base.state_dict().items()}

        # Every LM-head chunk of a real `host_noise` step has exactly `ce_chunk_tokens` rows (one static shape).
        chunk_rows: list[int] = []
        real_step = eobj._chunk_lm_head_ce_step

        def _spy(base_mod: nn.Module, compiled_fn: Any, h_c: torch.Tensor, *args: Any, **kwargs: Any):
            chunk_rows.append(int(h_c.shape[0]))
            return real_step(base_mod, compiled_fn, h_c, *args, **kwargs)

        with mock.patch.object(eobj, '_chunk_lm_head_ce_step', _spy):
            self._step_with_selection('host_noise', step_batch, base_state, ce_chunk_tokens=64, micro_batch=3)
        self.assertGreater(len(chunk_rows), 3)
        self.assertEqual(set(chunk_rows), {64})

        # (t band, field) value-token sums and counts match `nonzero` for the same masks.
        field_ids = torch.from_numpy(self.batcher.slot_field_type_ids)
        t_cpu = torch.tensor([0.05, 0.3, 0.55, 0.7, 0.82, 0.9, 0.95, 1.0], dtype=torch.float32)
        u_cpu = torch.rand(step_batch.input_ids.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float32)
        obj = eobj.EttinMdlmObjective(self.batcher, device='cpu', ce_chunk_tokens=64, masked_token_selection='host_noise')
        model = _TinyModel(vocab_size=len(self.tok), dim=16, pad_id=self.tok.pad_token_id)
        eckpt.enforce_model_invariants(model)
        model.load_state_dict(base_state)
        host_step = obj._host_masked_step(
            model, step_batch, eobj._StepNoiseDraw(t=t_cpu, u=u_cpu), 0, 8, non_blocking=False,
        )
        common: dict[str, Any] = {
            'mask_id': self.batcher.mask_id, 'track_strata': True, 'field_type_ids': field_ids, 'ce_chunk_tokens': 64,
        }
        with torch.no_grad():
            ref = eobj._compute_mdlm_loss_device(model, step_batch, t_values=t_cpu, u_mask=u_cpu, **common)
            outs = {
                'all_slots': eobj._compute_mdlm_loss_device(
                    model, step_batch, t_values=t_cpu, u_mask=u_cpu, selection='all_slots',
                    slot_idx=torch.as_tensor(self.batcher.slot_indices, dtype=torch.int64), **common,
                ),
                'host_noise': eobj._compute_mdlm_loss_device(model, step_batch, host_step=host_step, **common),
            }
        assert ref.t_band_field_ce is not None and ref.t_band_field_counts is not None
        self.assertGreater(int(ref.t_band_field_counts.sum()), 0)
        for name, out in outs.items():
            assert out.t_band_field_ce is not None and out.t_band_field_counts is not None
            self.assertTrue(torch.equal(out.t_band_field_counts, ref.t_band_field_counts), name)
            self.assertTrue(torch.allclose(out.t_band_field_ce, ref.t_band_field_ce, atol=1e-6, rtol=1e-6), name)
            self.assertTrue(torch.equal(out.int_counts, ref.int_counts), name)

    def test_host_noise_tokens_pad_to_whole_lm_head_chunks(self) -> None:
        masked = torch.tensor([[True, False, True], [False, True, False]])
        labels = torch.tensor([[5, -100, 7], [-100, 9, -100]])
        slot_pad = torch.tensor([[False, False, True], [False, False, False]])
        tokens = eobj._host_masked_tokens(masked, labels, slot_pad, pad_multiple=4, device=torch.device('cpu'), pin=False)
        self.assertEqual(tokens.size, 4)
        self.assertEqual(tokens.row_idx.tolist()[:3], [0, 0, 1])
        self.assertEqual(tokens.col_idx.tolist()[:3], [0, 2, 1])
        coords = list(zip(tokens.row_idx.tolist(), tokens.col_idx.tolist(), strict=True))
        self.assertEqual(len(set(coords)), len(coords), 'padding entries must not share a position')
        self.assertEqual(tokens.labels.tolist(), [5, 7, 9, eobj.IGNORE_LABEL])
        self.assertEqual(tokens.is_pad.tolist(), [False, True, False, False])
        assert tokens.valid is not None
        self.assertEqual(tokens.valid.tolist(), [True, True, True, False])
        exact = eobj._host_masked_tokens(masked, labels, slot_pad, pad_multiple=3, device=torch.device('cpu'), pin=False)
        self.assertEqual(exact.size, 3)
        self.assertIsNone(exact.valid)

    def test_host_noise_rejects_a_generator_on_the_training_device(self) -> None:
        if not torch.backends.mps.is_available() and not torch.cuda.is_available():
            self.skipTest('needs a non-CPU device')
        dev = 'cuda' if torch.cuda.is_available() else 'mps'
        obj = eobj.EttinMdlmObjective(self.batcher, device=dev, masked_token_selection='host_noise')
        self.assertEqual(obj.noise_device.type, 'cpu')
        with self.assertRaisesRegex(ValueError, 'noise_device'):
            obj._draw_step_noise(2, self.batcher.seq_len, generator=torch.Generator(device=dev), fixed_t=None)


if __name__ == '__main__':
    unittest.main()
