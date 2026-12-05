"""CPU-only unit tests and planted-bug checks for Ettin MDLM training, sampling, Net84 matched
table-free confidence-order decoding, shared SQLite cache-hit metrics, and Colab bundling (#503).

Uses zero pretrained weights, zero network access, zero GPU, and zero vault files so it runs in CI
(`code/scripts/ci_tests.txt`).
"""
from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import math
import re
import sqlite3
import sys
import tarfile
import tempfile
import time
import types
import unittest
from dataclasses import replace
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

import build_ettin_colab_bundle as colab_bundle
import colab_ettin_supervisor as colab_sup
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import ettin_mdlm_train as etrain
import inplace_prompt_grid as ipg
import masked_diffusion_text as diffusion_text
import matchup_cache_metrics as cache_metrics
import wandb_tracking as wandb_track

VOCAB_PATH = Path(__file__).resolve().parents[1] / 'data/regmb-vocabulary.json'


class FakeEttinTokenizer:
    """Fast-tokenizer stand-in matching Ettin's exact 3-token ask span (`[' 0','.','50']` vs `[' n','/','a']`)."""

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

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        special = set(self.all_special_ids) if skip_special_tokens else set()
        return ''.join(self._itos[i] for i in ids if i not in special and i < len(self._itos))


class TinyModernBertBackbone(nn.Module):
    """Minimal ModernBERT-shaped backbone with `embeddings.tok_embeddings` for sparse-head & padding_idx tests."""

    def __init__(self, vocab_size: int, dim: int, pad_id: int) -> None:
        super().__init__()
        self.embeddings = nn.Module()
        self.embeddings.tok_embeddings = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        if attention_mask.ndim != 2:
            raise ValueError('expected 2D attention_mask')
        h = self.embeddings.tok_embeddings(input_ids)
        h = self.norm(h + self.proj(h)) * attention_mask.unsqueeze(-1).to(h.dtype)
        return types.SimpleNamespace(last_hidden_state=h)


class TinyModernBertForMaskedLM(nn.Module):
    """Minimal ModernBertForMaskedLM mirror with tied `decoder.weight` and sparse-head support."""

    def __init__(self, vocab_size: int = 2048, dim: int = 24, pad_id: int = 0) -> None:
        super().__init__()
        self.model = TinyModernBertBackbone(vocab_size, dim, pad_id=pad_id)
        self.head = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.GELU(), nn.LayerNorm(dim))
        self.decoder = nn.Linear(dim, vocab_size, bias=True)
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


class FastBatcherAndHeaderTest(unittest.TestCase):
    def test_fixed_width_na_header_matches_all_101_numeric_asks_zero_shift(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        self.assertEqual(batcher.ask_prefixes.shape, (101, batcher.prefix_end))
        self.assertEqual(len(batcher.null_prefix), batcher.prefix_end)
        self.assertGreater(batcher.num_slot_tokens, 0)
        self.assertTrue((batcher.blank_ids[batcher.slot_indices] == tok.mask_token_id).all())

    def test_fast_vs_slow_batch_assembly_equivalence_with_noise_and_dropout(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(24)], axis=0)
        rows_w = np.linspace(0.05, 0.95, 24, dtype=np.float32)

        rng = np.random.default_rng(123)
        batch, shuffled_x, effective_asks = batcher.assemble(
            rows_x,
            rows_w,
            shuffle_slots=True,
            label_noise=edata.LABEL_NOISE_DEFAULT,
            ask_dropout=0.25,
            rng=rng,
        )
        self.assertGreater(int(np.isnan(effective_asks).sum()), 0)
        for i in range(len(rows_x)):
            team = edata.decode_team_84(shuffled_x[i], vocab)
            task = edata.make_blank_all6_task(team)
            ask_val = None if not np.isfinite(effective_asks[i]) else float(effective_asks[i])
            slow_text = diffusion_text.training_target(
                task, ask_val, tok, edata.TEXT_LIMIT, tok.pad_token, null_ask='n/a'
            )
            slow_ids = tok(slow_text, add_special_tokens=False)['input_ids']
            self.assertEqual(batch.input_ids[i].tolist(), slow_ids)

    def test_ask_rounding_audit_quantifies_floor(self):
        audit = edata.ask_rounding_audit()
        self.assertAlmostEqual(audit['elite_cut_0531']['max_abs_diff'], 0.001, places=6)
        self.assertEqual(audit['foul_play_8_asks']['count'], 8)
        self.assertEqual(audit['bc_23_asks']['count'], 23)
        self.assertLess(audit['foul_play_8_asks']['mse_floor'], 1e-4)

    def test_training_batches_have_no_alphabetical_or_id_order_bias(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')

        # Build 256 canonically sorted teams (species and moves in alphabetical order, matching raw `.npz` rows).
        sp_sorted_ids = sorted(
            range(1, len(vocab.itos['species'])),
            key=lambda idx: edata.display_name(vocab, 'species', idx).lower(),
        )
        mv_sorted_ids = sorted(
            range(1, len(vocab.itos['move'])),
            key=lambda idx: edata.display_name(vocab, 'move', idx).lower(),
        )
        rows = []
        for i in range(256):
            row = _synthetic_row(vocab, offset=i)
            sp_pick = sorted(
                [sp_sorted_ids[(i + s * 7) % len(sp_sorted_ids)] for s in range(6)],
                key=lambda idx: edata.display_name(vocab, 'species', idx).lower(),
            )
            for s in range(6):
                row[s * 8 + 0] = sp_pick[s]
                mv_pick = sorted(
                    [mv_sorted_ids[(i * 3 + s * 5 + m * 11) % len(mv_sorted_ids)] for m in range(4)],
                    key=lambda idx: edata.display_name(vocab, 'move', idx).lower(),
                )
                for m in range(4):
                    row[s * 8 + 3 + m] = mv_pick[m]
            rows.append(row)
        sorted_x = np.stack(rows, axis=0)
        win_rates = np.linspace(0.1, 0.9, len(sorted_x), dtype=np.float32)

        # Unshuffled alphabetical rows must fail the ordering-bias guard.
        with self.assertRaises(AssertionError):
            edata.assert_no_ordering_bias(sorted_x, vocab)

        # Reverse-alphabetical rows must also fail (no monotonic order of either direction).
        rev_x = sorted_x.copy()
        rev_fields = rev_x[:, :48].reshape(-1, 6, 8)[:, ::-1, :].copy()
        rev_fields[:, :, 3:7] = rev_fields[:, :, 3:7][:, :, ::-1]
        rev_x[:, :48] = rev_fields.reshape(-1, 48)
        rev_x[:, 48:] = rev_x[:, 48:].reshape(-1, 6, 6)[:, ::-1, :].reshape(-1, 36)
        with self.assertRaises(AssertionError):
            edata.assert_no_ordering_bias(rev_x, vocab)

        # Training batches with shuffle_slots=True must remove alphabetical and ID order bias in both species and moves.
        batch, shuffled_x, _ = batcher.assemble(
            sorted_x, win_rates, shuffle_slots=True, rng=np.random.default_rng(20261203)
        )
        stats = edata.assert_no_ordering_bias(shuffled_x, vocab)
        self.assertLess(stats['species_all_sorted_share'], 0.03)
        self.assertLess(stats['moves_all_sorted_share'], 0.12)

        # Verify the rendered JSON text itself preserves each team/move multiset without alphabetical bias.
        self.assertEqual(
            edata.canonical_team_keys_from_npz(sorted_x, vocab),
            edata.canonical_team_keys_from_npz(shuffled_x, vocab),
        )
        decoded_moves_sorted = []
        for i in range(64):
            text = tok.decode(batch.input_ids[i].tolist(), skip_special_tokens=True)
            team = json.loads(text[text.index('['):])
            for mon in team:
                names = [m.lower() for m in mon['moves']]
                decoded_moves_sorted.append(all(names[j] <= names[j + 1] for j in range(3)))
        self.assertLess(sum(decoded_moves_sorted) / len(decoded_moves_sorted), 0.12)

    def test_shuffle_keeps_empty_move_slots_at_tail(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        empty_move_id = vocab.itos['move'].index('')
        self.assertEqual(empty_move_id, 1)

        # Real `.npz` rows encode unused move slots with empty_move_id (1, `""`), not 0 (`[MASK]`).
        for empty_code in (empty_move_id, 0):
            row = _synthetic_row(vocab, offset=2)
            row[3 + 0] = 10
            row[3 + 1] = 20
            row[3 + 2] = empty_code
            row[3 + 3] = empty_code
            rows_x = np.repeat(row[None, :], 64, axis=0)
            win_rates = np.full(64, 0.5, dtype=np.float32)
            _, shuffled, _ = batcher.assemble(rows_x, win_rates, shuffle_slots=True, rng=np.random.default_rng(7))
            fields = shuffled[:, :48].reshape(64, 6, 8)
            seen_first_moves = set()
            for team_idx in range(64):
                for s in range(6):
                    mv = fields[team_idx, s, 3:7].tolist()
                    if empty_code in mv:
                        first_empty = mv.index(empty_code)
                        self.assertTrue(
                            all(x == empty_code for x in mv[first_empty:]),
                            f'empty move ({empty_code}) not at tail: {mv}',
                        )
                        self.assertEqual(sorted(mv[:first_empty]), [10, 20])
                        seen_first_moves.add(mv[0])
            self.assertEqual(seen_first_moves, {10, 20})

        # audit_ordering_bias must treat empty_move_id as empty and flag non-tail empty moves.
        bad_row = _synthetic_row(vocab, offset=2)
        bad_row[3 + 0] = empty_move_id
        bad_row[3 + 1] = 10
        bad_row[3 + 2] = 20
        bad_row[3 + 3] = 30
        bad_rows = np.repeat(bad_row[None, :], 8, axis=0)
        stats = edata.audit_ordering_bias(bad_rows, vocab)
        self.assertGreater(stats['empty_move_not_at_tail_count'], 0)
        with self.assertRaises(AssertionError):
            edata.assert_no_ordering_bias(bad_rows, vocab)

    def test_deterministic_shuffle_rows_84_decouples_slots_and_moves_invariantly(self):
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        empty_move_id = edata.empty_move_token_id(vocab)
        nats_rows, _ = edata.load_nats_check_1024()
        sample = nats_rows[:256].copy()
        sample_before = sample.copy()

        # Raw nats_check_1024 rows are alphabetically ordered and must fail the ordering guard.
        with self.assertRaises(AssertionError):
            edata.assert_no_ordering_bias(sample, vocab)

        shuf_a = edata.deterministic_shuffle_rows_84(sample, empty_move_id=empty_move_id, base_seed=20261130)
        shuf_b = edata.deterministic_shuffle_rows_84(sample, empty_move_id=empty_move_id, base_seed=20261130)
        self.assertTrue(np.array_equal(sample, sample_before))
        self.assertTrue(np.array_equal(shuf_a, shuf_b))

        # Slicing with explicit row_indices must match full-array shuffling bit-for-bit (batch-size invariant).
        slice_shuf = edata.deterministic_shuffle_rows_84(
            sample[17:49], row_indices=range(17, 49), empty_move_id=empty_move_id, base_seed=20261130
        )
        self.assertTrue(np.array_equal(slice_shuf, shuf_a[17:49]))

        # Different base_seed produces a distinct permutation.
        shuf_other = edata.deterministic_shuffle_rows_84(sample, empty_move_id=empty_move_id, base_seed=20261114)
        self.assertFalse(np.array_equal(shuf_a, shuf_other))

        # Canonical team identities are preserved and all ordering bias (species + moves + empty-tail) is removed.
        self.assertEqual(
            edata.canonical_team_keys_from_npz(sample, vocab),
            edata.canonical_team_keys_from_npz(shuf_a, vocab),
        )
        stats = edata.assert_no_ordering_bias(shuf_a, vocab)
        self.assertEqual(stats['empty_move_not_at_tail_count'], 0.0)
        self.assertLess(stats['species_all_sorted_share'], 0.03)
        self.assertLess(stats['moves_all_sorted_share'], 0.12)

    def test_preflight_ordering_bias_audits_both_train_and_deterministic_val(self):
        import ettin_mdlm_preflight as epreflight

        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        nats_rows, _ = edata.load_nats_check_1024()
        sample_x = nats_rows[:256]
        sample_w = np.linspace(0.1, 0.9, len(sample_x), dtype=np.float32)

        rep = epreflight.check_ordering_bias(batcher, sample_x, sample_w, sample_x, n_rows=256, seed=42)
        self.assertTrue(rep['passed'])
        self.assertEqual(rep['train_shuffled']['empty_move_not_at_tail_count'], 0.0)
        self.assertEqual(rep['val_shuffled']['empty_move_not_at_tail_count'], 0.0)
        self.assertLess(rep['val_shuffled']['species_all_sorted_share'], 0.03)
        self.assertLess(rep['val_shuffled']['moves_all_sorted_share'], 0.12)

        # Independent shuffle_moves=False reproduces legacy slot-only shuffling without perturbing moves.
        _, slot_only_x, _ = batcher.assemble(
            sample_x, sample_w, shuffle_slots=True, shuffle_moves=False, rng=np.random.default_rng(11)
        )
        slot_only_audit = edata.audit_ordering_bias(slot_only_x, vocab)
        self.assertLess(slot_only_audit['species_all_sorted_share'], 0.03)
        self.assertGreater(slot_only_audit['moves_all_sorted_share'], 0.95)

        # Per-position bias (e.g. slot 1 always holding the alphabetically first species) must be caught.
        pinned = edata.deterministic_shuffle_rows_84(sample_x, empty_move_id=batcher.empty_move_id, base_seed=77)
        p_fields = pinned[:, :48].reshape(-1, 6, 8)
        p_stats = pinned[:, 48:].reshape(-1, 6, 6)
        min_pos = np.argmin(p_fields[:, :, 0], axis=1)
        for idx_r, mp in enumerate(min_pos):
            if mp != 1:
                p_fields[idx_r, [1, mp]] = p_fields[idx_r, [mp, 1]]
                p_stats[idx_r, [1, mp]] = p_stats[idx_r, [mp, 1]]
        pinned = np.concatenate([p_fields.reshape(-1, 48), p_stats.reshape(-1, 36)], axis=1)
        with self.assertRaises(AssertionError):
            edata.assert_no_ordering_bias(pinned, vocab)


class PlantedBugAndLossParityTest(unittest.TestCase):
    def test_planted_bug_right_shift_breaks_zero_shift_parity(self):
        torch.manual_seed(0)
        model = TinyModernBertForMaskedLM(vocab_size=64, dim=16, pad_id=0)
        etrain.clear_embedding_padding_idx(model)
        ids = torch.randint(2, 64, (4, 16))
        labels = torch.full_like(ids, -100)
        labels[:, 4:12] = ids[:, 4:12]
        attn = torch.ones_like(ids)
        pad_mask = (labels != -100) & (ids == 0)
        batch = edata.EttinBatch(ids, labels, attn, pad_mask)
        t = torch.tensor([0.2, 0.4, 0.6, 0.8])
        u = torch.rand(ids.shape, generator=torch.Generator().manual_seed(7))

        out = etrain.ettin_mdlm_loss(model, batch, mask_id=1, t_values=t, u_mask=u)

        # Verbatim full-sequence zero-shift reference
        masked = (u < t.unsqueeze(1)) & (labels != -100)
        noised = torch.where(masked, torch.full_like(ids, 1), ids)
        full_logits = model(noised, attn).logits
        ref_ce = F.cross_entropy(full_logits.transpose(1, 2), ids, reduction='none')
        w = (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1)
        ref_loss = (ref_ce * w * masked.float()).sum() / (labels != -100).sum()
        self.assertAlmostEqual(float(out.loss.item()), float(ref_loss.item()), places=5)

        # Planted bug: shifting logits right must NOT match zero-shift loss
        shifted = torch.cat([full_logits[:, :1], full_logits[:, :-1]], dim=1)
        buggy_ce = F.cross_entropy(shifted.transpose(1, 2), ids, reduction='none')
        buggy_loss = (buggy_ce * w * masked.float()).sum() / (labels != -100).sum()
        self.assertGreater(abs(float(out.loss.item()) - float(buggy_loss.item())), 1e-2)

    def test_planted_bug_padding_idx_kills_pad_input_grad_until_cleared(self):
        torch.manual_seed(1)
        model = TinyModernBertForMaskedLM(vocab_size=32, dim=8, pad_id=0)
        with torch.no_grad():
            model.model.embeddings.tok_embeddings.weight[0].fill_(0.25)
        # Input contains [PAD]=0; isolate input-side embedding gradient via backbone hidden states
        inp = torch.tensor([[0, 0, 1, 2]])
        attn = torch.ones_like(inp)
        weights = torch.linspace(1.0, 2.0, 8)
        h_bug = model.model(inp, attn).last_hidden_state
        (h_bug[:, 0] * weights).sum().backward()
        bug_pad_grad = float(model.model.embeddings.tok_embeddings.weight.grad[0].abs().sum().item())
        self.assertEqual(bug_pad_grad, 0.0)

        model.zero_grad()
        etrain.clear_embedding_padding_idx(model)
        h_fix = model.model(inp, attn).last_hidden_state
        (h_fix[:, 0] * weights).sum().backward()
        fix_pad_grad = float(model.model.embeddings.tok_embeddings.weight.grad[0].abs().sum().item())
        self.assertGreater(fix_pad_grad, 0.0)

    def test_planted_bug_mask_forbid_before_cfg_causes_nan_but_after_cfg_is_finite(self):
        cond = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
        uncond = torch.tensor([[[0.5, 1.5, 2.5, 3.5]]])
        # Planted bug: applying -inf before CFG subtraction produces NaN
        bug_cond = F.log_softmax(cond, dim=-1).clone()
        bug_uncond = F.log_softmax(uncond, dim=-1).clone()
        bug_cond[..., 1] = -math.inf
        bug_uncond[..., 1] = -math.inf
        bug_guided = bug_uncond + 2.0 * (bug_cond - bug_uncond)
        self.assertTrue(torch.isnan(bug_guided[..., 1]).all())

        # Fixed implementation: forbid [MASK] strictly AFTER CFG
        fixed = esample.apply_cfg_and_forbid_mask(cond, uncond, guidance=2.0, mask_id=1)
        self.assertFalse(torch.isnan(fixed).any())
        self.assertEqual(float(fixed[0, 0, 1].item()), -math.inf)

    def test_planted_bug_4d_attention_mask_rejected_and_mps_bf16_forbidden(self):
        model = TinyModernBertForMaskedLM(vocab_size=32, dim=8, pad_id=0)
        ids = torch.zeros((2, 6), dtype=torch.long)
        mask_4d = torch.zeros((2, 1, 6, 6))
        with self.assertRaises(ValueError):
            esample.slot_logits(model, ids, mask_4d, torch.tensor([1, 2]))
        with self.assertRaises(ValueError):
            etrain._sparse_masked_logits(model, ids, mask_4d, torch.ones((2, 6), dtype=torch.bool))
        with self.assertRaises(ValueError):
            etrain.resolve_amp_bf16(True, torch.device('mps'))
        self.assertFalse(etrain.resolve_amp_bf16(False, torch.device('mps')))

    def test_sparse_head_matches_full_gradients_and_splits_value_vs_pad_loss(self):
        torch.manual_seed(2)
        m1 = TinyModernBertForMaskedLM(vocab_size=48, dim=12, pad_id=0)
        etrain.clear_embedding_padding_idx(m1)
        m2 = TinyModernBertForMaskedLM(vocab_size=48, dim=12, pad_id=0)
        etrain.clear_embedding_padding_idx(m2)
        m2.load_state_dict(m1.state_dict())

        ids = torch.tensor([[3, 4, 0, 5, 0, 6, 7, 8], [9, 0, 10, 0, 11, 12, 0, 13]])
        labels = torch.full_like(ids, -100)
        labels[:, 1:7] = ids[:, 1:7]
        attn = torch.ones_like(ids)
        pad_mask = (labels != -100) & (ids == 0)
        batch = edata.EttinBatch(ids, labels, attn, pad_mask)
        t = torch.tensor([0.5, 0.7])
        u = torch.full_like(ids, 0.1, dtype=torch.float32)

        out = etrain.ettin_mdlm_loss(m1, batch, mask_id=1, t_values=t, u_mask=u)
        out.loss.backward()

        # Verify value + pad loss components sum cleanly to total
        self.assertAlmostEqual(out.value_weighted_nll_sum + out.pad_weighted_nll_sum, out.weighted_nll_sum, delta=1e-4)
        self.assertEqual(out.value_masked_count + out.pad_masked_count, out.masked_count)
        self.assertGreater(out.pad_masked_count, 0)
        self.assertGreater(out.value_masked_count, 0)

        # Full-forward gradient parity check
        masked = (u < t.unsqueeze(1)) & (labels != -100)
        noised = torch.where(masked, torch.full_like(ids, 1), ids)
        full_logits = m2(noised, attn).logits
        ce = F.cross_entropy(full_logits.transpose(1, 2), ids, reduction='none')
        full_loss = (ce * (1.0 / (t + edata.WEIGHT_EPS)).unsqueeze(1) * masked.float()).sum() / (labels != -100).sum()
        full_loss.backward()
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            self.assertLess(float((p1.grad - p2.grad).abs().max().item()), 1e-5)


class DeterministicValAndSamplerTest(unittest.TestCase):
    def test_deterministic_fixed_t_val_invariant_to_batch_size_and_sensitive_to_weights(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        val_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(5)], axis=0)
        val_w = np.linspace(0.2, 0.8, 5, dtype=np.float32)

        torch.manual_seed(3)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        etrain.clear_embedding_padding_idx(model)

        r1 = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=1, strata_t=(0.25, 0.75)
        )
        r3 = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=3, strata_t=(0.25, 0.75)
        )
        self.assertAlmostEqual(r1['loss'], r3['loss'], places=5)
        self.assertAlmostEqual(r1['value_ce'], r3['value_ce'], places=5)
        self.assertAlmostEqual(r1['pad_ce'], r3['pad_ce'], places=5)

        with torch.no_grad():
            model.decoder.bias[0].add_(2.0)
        r_perturbed = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=3, strata_t=(0.25, 0.75)
        )
        self.assertGreater(abs(r_perturbed['loss'] - r3['loss']), 1e-3)

    def test_deterministic_val_shuffles_slots_and_moves_by_default_and_guards_resume(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        val_x = np.stack([_synthetic_row(vocab, offset=i * 3) for i in range(6)], axis=0)
        val_w = np.linspace(0.2, 0.8, 6, dtype=np.float32)

        class PositionSensitiveModel(nn.Module):
            """Tiny model whose logits depend strictly on sequence position so slot/move order changes loss."""

            def __init__(self, seq_len: int, vocab_size: int) -> None:
                super().__init__()
                gen = torch.Generator().manual_seed(17)
                self.pos_logits = nn.Parameter(torch.randn(seq_len, vocab_size, generator=gen) * 0.5)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                return types.SimpleNamespace(logits=self.pos_logits[:seq_len].unsqueeze(0).expand(b, -1, -1))

        model = PositionSensitiveModel(batcher.seq_len, len(tok))
        base_seed = 20261130

        # Default (shuffle_slots=True) must match pre-shuffled rows evaluated with shuffle_slots=False,
        # stay invariant to batch_size, and differ from raw unshuffled order.
        r_default_b1 = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=1,
            strata_t=(0.25, 0.75), base_seed=base_seed,
        )
        r_default_b4 = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=4,
            strata_t=(0.25, 0.75), base_seed=base_seed,
        )
        r_unshuffled = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=4,
            strata_t=(0.25, 0.75), base_seed=base_seed, shuffle_slots=False,
        )
        pre_shuffled_x = edata.deterministic_shuffle_rows_84(
            val_x, empty_move_id=batcher.empty_move_id, base_seed=base_seed
        )
        r_explicit_preshuf = etrain.evaluate_deterministic_val(
            model, batcher, pre_shuffled_x, val_w, device=torch.device('cpu'), batch_size=4,
            strata_t=(0.25, 0.75), base_seed=base_seed, shuffle_slots=False,
        )

        self.assertAlmostEqual(r_default_b1['loss'], r_default_b4['loss'], places=6)
        self.assertAlmostEqual(r_default_b4['loss'], r_explicit_preshuf['loss'], places=6)
        self.assertAlmostEqual(r_default_b4['value_ce'], r_explicit_preshuf['value_ce'], places=6)
        self.assertGreater(abs(r_default_b4['loss'] - r_unshuffled['loss']), 1e-4)

        # Resume provenance must guard shuffle_slots / shuffle_moves / val_shuffle_slots independently.
        spec = edata.ETTIN_SCALES['17m']
        prov_on = etrain._resume_provenance(etrain.TrainConfig(), spec, 'sha-test')
        prov_legacy_547 = etrain._resume_provenance(
            etrain.TrainConfig(shuffle_slots=True, shuffle_moves=False, val_shuffle_slots=False), spec, 'sha-test'
        )
        self.assertTrue(prov_on['shuffle_slots'])
        self.assertTrue(prov_on['shuffle_moves'])
        self.assertTrue(prov_on['val_shuffle_slots'])
        self.assertTrue(prov_legacy_547['shuffle_slots'])
        self.assertFalse(prov_legacy_547['shuffle_moves'])
        self.assertFalse(prov_legacy_547['val_shuffle_slots'])
        legacy_prov = {k: v for k, v in prov_on.items() if k not in ('shuffle_slots', 'shuffle_moves', 'val_shuffle_slots')}
        with self.assertRaises(ValueError):
            etrain._verify_resume_provenance(legacy_prov, prov_on, Path('legacy_resume.pt'))

        # CLI defaults to shuffling moves and validation slots while allowing opt-out for legacy controls.
        parser = etrain.build_arg_parser()
        cfg_def = etrain.config_from_args(parser.parse_args(['--table', 't.npz', '--out-dir', 'o']))
        self.assertTrue(cfg_def.shuffle_moves)
        self.assertTrue(cfg_def.val_shuffle_slots)
        cfg_opt_out = etrain.config_from_args(
            parser.parse_args(['--table', 't.npz', '--out-dir', 'o', '--no-shuffle-moves', '--no-val-shuffle-slots'])
        )
        self.assertFalse(cfg_opt_out.shuffle_moves)
        self.assertFalse(cfg_opt_out.val_shuffle_slots)

    def test_trainer_and_eval_wiring_actually_shuffle_slots_and_moves_end_to_end(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        nats_rows, _ = edata.load_nats_check_1024()
        alpha_x = nats_rows[:256].copy()
        alpha_w = np.linspace(0.2, 0.8, 256, dtype=np.float32)

        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=8, pad_id=tok.pad_token_id)
        etrain.clear_embedding_padding_idx(model)
        ema_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=8, pad_id=tok.pad_token_id)
        ema_model.load_state_dict(model.state_dict())
        opt = etrain.build_optimizer(model, lr=1e-4, weight_decay=0.0)
        cfg = etrain.TrainConfig(
            scale='17m', init_mode='random', out_dir='/tmp', run_name='wiring_test',
            epochs=1, global_batch=128, micro_batch=128, val_batch=128, device='cpu',
            legality_teams=1, legality_steps=2, legality_batch=1, val_strata_t=(0.5,),
            constraint_probe_teams=0,
        )

        # Capture the actual rows assembled inside `_train_one_epoch` and `_run_eval_and_legality`.
        captured_train: list[np.ndarray] = []
        captured_val: list[np.ndarray] = []
        real_assemble = batcher.assemble

        def _spy_assemble(*args, **kwargs):
            batch, out_rows, asks = real_assemble(*args, **kwargs)
            if kwargs.get('shuffle_slots') or kwargs.get('shuffle_moves'):
                captured_train.append(out_rows.copy())
            else:
                captured_val.append(out_rows.copy())
            return batch, out_rows, asks

        with mock.patch.object(batcher, 'assemble', side_effect=_spy_assemble):
            etrain._train_one_epoch(
                model, ema_model, opt, batcher, alpha_x, alpha_w,
                cfg=cfg, device=torch.device('cpu'), use_amp_bf16=False,
                lr_at=lambda _s: 1e-4, step=0,
                epoch_rng=np.random.default_rng(7),
                mask_gen=torch.Generator().manual_seed(7),
            )
            with mock.patch.object(
                esample, 'evaluate_epoch_legality',
                return_value={'illegal_share': 1.0, 'legal_count': 0, 'legality_teams': 1, 'rule_shares': {}},
            ):
                etrain._run_eval_and_legality(
                    ema_model, batcher, alpha_x, alpha_w, lambda _p: None,
                    cfg=cfg, device=torch.device('cpu'), use_amp_bf16=False,
                    known_train_keys=set(), train_name_lengths={},
                )

        train_seen = np.concatenate(captured_train, axis=0)
        val_seen = np.concatenate(captured_val, axis=0)
        self.assertEqual(len(train_seen), 256)
        self.assertEqual(len(val_seen), 256)
        edata.assert_no_ordering_bias(train_seen, vocab)
        edata.assert_no_ordering_bias(val_seen, vocab)

        # Runtime ordering guard inside train_ettin_mdlm passes on real shuffled rows and catches a broken shuffle.
        fake_ctx = types.SimpleNamespace(
            cfg=cfg, display_name='test', batcher=batcher, train_x=alpha_x, train_w=alpha_w, val_x=alpha_x
        )
        etrain._assert_runtime_ordering_contract(fake_ctx)
        with mock.patch.object(edata, 'shuffle_rows_84', side_effect=lambda x, *_a, **_k: np.asarray(x).copy()):
            with self.assertRaises(AssertionError):
                etrain._assert_runtime_ordering_contract(fake_ctx)

    def test_sampler_never_emits_mask_tracks_commit_ranks_and_mid_slot_pad(self):
        self.assertTrue(esample.has_mid_slot_pad([5, 0, 7], pad_id=0))
        self.assertFalse(esample.has_mid_slot_pad([0, 7, 0], pad_id=0))
        self.assertTrue(esample.has_leading_slot_pad([0, 7, 0], pad_id=0))
        self.assertFalse(esample.has_leading_slot_pad([5, 0, 7], pad_id=0))
        self.assertFalse(esample.has_mid_slot_pad([5, 7, 0, 0], pad_id=0))
        self.assertFalse(esample.has_mid_slot_pad([0, 0, 0], pad_id=0))
        self.assertFalse(esample.has_leading_slot_pad([0, 0, 0], pad_id=0))

        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0).expand(2, -1)
        uncond = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).expand(2, -1)
        gen = torch.Generator().manual_seed(9)
        res = esample.sample_ettin_mdlm(
            model,
            cond,
            batcher.slot_indices,
            mask_id=batcher.mask_id,
            canvas_uncond=uncond,
            guidance=2.0,
            temperature=1.0,
            steps=16,
            generator=gen,
        )
        self.assertFalse((res.ids[:, batcher.slot_indices] == batcher.mask_id).any())
        self.assertEqual(sorted(res.commit_rank[0].tolist()), list(range(batcher.num_slot_tokens)))
        diag = esample.summarize_pad_diagnostics(res.ids, res.commit_rank, batcher.slots, pad_id=batcher.pad_id)
        self.assertIn('species', diag['mean_commit_rank_by_field_offset'])
        self.assertIn('species', diag['generated_name_lengths'])
        self.assertGreaterEqual(diag['mid_slot_pad_rate'], 0.0)
        self.assertGreaterEqual(diag['leading_slot_pad_rate'], 0.0)

        previews = esample.decode_eye_read_previews(
            model, batcher, lambda _p: None,
            device=torch.device('cpu'), asks=(0.33, 0.53), steps=8, guidance=2.0, temperature=1.0,
        )
        self.assertEqual(len(previews), 2)
        self.assertEqual(previews[0]['steps'], 8)
        self.assertIn('Target win rate', previews[0]['prompt_header'])
        self.assertIn('full_special_counts', previews[0]['emitted_special_tokens'])
        self.assertIn('slot_special_counts', previews[0]['emitted_special_tokens'])


class TrainerAndResumeTest(unittest.TestCase):
    def test_train_epoch0_to_2_logs_rule_shares_wandb_and_resumes(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        train_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(8)], axis=0)
        train_w = np.linspace(0.2, 0.7, 8, dtype=np.float32)
        val_x = np.stack([_synthetic_row(vocab, offset=i + 10) for i in range(4)], axis=0)
        val_w = np.linspace(0.3, 0.6, 4, dtype=np.float32)
        dataset = {'sha256': 'test-sha', 'train_x': train_x, 'train_w': train_w, 'val_x': val_x, 'val_w': val_w}

        logged_steps: list[dict[str, Any]] = []

        class FakeWandbRun:
            def __init__(self) -> None:
                self.summary: dict[str, Any] = {}

            def define_metric(self, *_args, **_kwargs):
                return None

            def log(self, data, step=None):
                logged_steps.append({'step': step, **data})

            def finish(self):
                return None

        fake_wb = types.SimpleNamespace(init=lambda **_kw: FakeWandbRun())

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m',
                init_mode='random',
                out_dir=tmp,
                run_name='unit_ettin',
                epochs=1,
                global_batch=4,
                micro_batch=4,
                val_batch=4,
                warmup_steps=2,
                patience=3,
                device='cpu',
                legality_teams=2,
                legality_steps=8,
                legality_batch=2,
                matched_epochs=(1, 2),
                val_strata_t=(0.25, 0.75),
                smoke=True,
            )
            model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            with wandb_track.WandbTracker(name='unit', mode='online', wandb_module=fake_wb) as tracker:
                rec1 = etrain.train_ettin_mdlm(
                    cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None, tracker=tracker
                )
            self.assertEqual(len(rec1['curves']), 2)
            self.assertIn('rule_shares', rec1['curves'][-1])
            self.assertEqual(set(rec1['curves'][-1]['rule_shares']), set(ipg.RULES))
            self.assertIn('val_value_ce', rec1['curves'][-1])
            self.assertIn('val_pad_ce', rec1['curves'][-1])
            self.assertIn('train_by_stratum', rec1['curves'][-1])
            self.assertTrue((Path(tmp) / 'unit_ettin.pt').exists())
            self.assertTrue((Path(tmp) / 'unit_ettin_resume.pt').exists())
            self.assertTrue((Path(tmp) / 'unit_ettin' / 'unit_ettin_ep01.pt').exists())
            self.assertTrue(any(any(k.startswith('rule_shares/') for k in row) for row in logged_steps))
            self.assertTrue(any(any(k.startswith('val_stratum/') for k in row) for row in logged_steps))
            # One W&B log call per epoch (never a duplicate second log call at the same epoch)
            self.assertEqual(len(logged_steps), 2)

            # Simulate an interrupted 2-epoch run that finished epoch 1, then resume cleanly to epoch 2
            cfg2 = etrain.TrainConfig(**{**cfg.__dict__, 'epochs': 2, 'resume': True})
            resume_ckpt = etrain.ckpt_io.load_checkpoint(
                Path(tmp) / 'unit_ettin_resume.pt', trusted_objects=True, map_location='cpu'
            )
            resume_ckpt['provenance'] = etrain._resume_provenance(cfg2, edata.ETTIN_SCALES['17m'], dataset['sha256'])
            etrain._atomic_save_torch(Path(tmp) / 'unit_ettin_resume.pt', resume_ckpt)

            # Resuming with changed init_mode or epochs must be refused (no silent splicing)
            other_init = 'pretrained' if cfg2.init_mode == 'random' else 'random'
            bad_cfg_init = etrain.TrainConfig(**{**cfg2.__dict__, 'init_mode': other_init})
            with self.assertRaises(ValueError):
                etrain.train_ettin_mdlm(
                    bad_cfg_init,
                    model=TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id),
                    tokenizer=tok,
                    dataset=dataset,
                    validate_fn=lambda _p: None,
                )
            bad_cfg_ep = etrain.TrainConfig(**{**cfg2.__dict__, 'epochs': 3})
            with self.assertRaises(ValueError):
                etrain.train_ettin_mdlm(
                    bad_cfg_ep,
                    model=TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id),
                    tokenizer=tok,
                    dataset=dataset,
                    validate_fn=lambda _p: None,
                )

            model2 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec2 = etrain.train_ettin_mdlm(
                cfg2, model=model2, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(len(rec2['curves']), 3)
            self.assertEqual([c['epoch'] for c in rec2['curves']], [0, 1, 2])
            self.assertTrue((Path(tmp) / 'unit_ettin' / 'unit_ettin_ep02.pt').exists())

            # Re-running with --resume on an already-finished run must be a no-op (no extra epoch)
            rec2_again = etrain.train_ettin_mdlm(
                cfg2, model=model2, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(len(rec2_again['curves']), 3)
            self.assertEqual(rec2_again['stopped_epoch'], 2)

    def test_refuses_zero_or_negative_legality_teams_and_missing_validator(self):
        for bad_n in (0, -4):
            with self.assertRaises(ValueError):
                etrain.TrainConfig(legality_teams=bad_n)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                etrain.build_arg_parser().parse_args(
                    ['--table', 'dummy.npz', '--out-dir', 'out', '--legality-teams', str(bad_n)]
                )

        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        val_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(2)], axis=0)
        val_w = np.array([0.4, 0.6], dtype=np.float32)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        cfg = etrain.TrainConfig(legality_teams=2, device='cpu')
        with self.assertRaises(ValueError):
            etrain._run_eval_and_legality(
                model, batcher, val_x, val_w, None,  # type: ignore[arg-type]
                cfg=cfg, device=torch.device('cpu'), use_amp_bf16=False,
                known_train_keys=None, train_name_lengths=None,
            )

    def test_epoch_cap_wandb_pad_diag_and_resume_crash_finalization(self):
        for bad_ep in (0, -5):
            with self.assertRaises(ValueError):
                etrain.TrainConfig(epochs=bad_ep)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                etrain.build_arg_parser().parse_args(
                    ['--table', 'dummy.npz', '--out-dir', 'out', '--epochs', str(bad_ep)]
                )
        # Hardcoded 80-epoch cap lifted for WSD stable trunks (#559)
        self.assertEqual(etrain.TrainConfig(epochs=120).epochs, 120)

        self.assertEqual(
            etrain.reader_run_name('17m', 'pretrained', 'enc_mdlm_full_17m'),
            'Pretrained Ettin 17M masked diffusion (enc_mdlm_full_17m)',
        )
        self.assertEqual(
            etrain.reader_run_name('17m', 'random', 'enc_mdlm_rand_17m'),
            'Random-init Ettin 17M masked diffusion (enc_mdlm_rand_17m)',
        )

        # Nested pad_diagnostics must flatten into finite scalars for W&B
        flat = etrain._wandb_pad_diag_scalars({
            'pad_diagnostics': {
                'mean_commit_rank_by_field_offset': {'species': [0.2, 0.8]},
                'generated_name_lengths': {'species': {'mean': 1.5, 'p50': 1.0, 'p90': 2.0, 'mean_delta_vs_train': -0.1}},
            },
        })
        self.assertAlmostEqual(flat['pad_diag/commit_rank_species_off0'], 0.2)
        self.assertAlmostEqual(flat['pad_diag/commit_rank_species_off1'], 0.8)
        self.assertAlmostEqual(flat['pad_diag/name_len_species_mean'], 1.5)
        self.assertAlmostEqual(flat['pad_diag/name_len_species_mean_delta_vs_train'], -0.1)

        # Simulate Drive disconnect after writing _resume.pt at epoch cap before _final.pt / finalized JSON
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        train_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        train_w = np.linspace(0.2, 0.7, 4, dtype=np.float32)
        dataset = {'sha256': 'test-sha', 'train_x': train_x, 'train_w': train_w, 'val_x': train_x[:2], 'val_w': train_w[:2]}
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=str(out_dir),
                run_name='crash_recover', epochs=1, global_batch=4, micro_batch=4, val_batch=2,
                peak_lr=1e-3, min_lr=1e-4, warmup_steps=1, patience=3, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,),
                matched_epochs=(1,), resume=True,
            )
            m1 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            etrain.train_ettin_mdlm(cfg, model=m1, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            # Corrupt state to mimic disconnect right after _save_resume_state
            (out_dir / 'crash_recover_final.pt').unlink()
            stale = json.loads((out_dir / 'crash_recover.json').read_text())
            stale['stop_reason'] = 'running'
            (out_dir / 'crash_recover.json').write_text(json.dumps(stale))

            m2 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            recovered = etrain.train_ettin_mdlm(cfg, model=m2, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertTrue((out_dir / 'crash_recover_final.pt').exists())
            self.assertEqual(recovered['stop_reason'], 'epoch_cap')
            self.assertEqual(json.loads((out_dir / 'crash_recover.json').read_text())['stop_reason'], 'epoch_cap')


class _FakeModel84:
    tables = object()

    def __init__(self) -> None:
        self.logprobs_tables_flags: list[bool] = []
        self.unmasked_calls = 0

    def _logprobs(self, x, t, cond, tables=True):
        del t, cond
        self.logprobs_tables_flags.append(bool(tables))
        b = len(x)

        def _g(n_cols: int) -> torch.Tensor:
            logits = torch.zeros((b, n_cols, 5))
            if n_cols > 0:
                logits[:, :, 3] = 5.0
            return logits

        return {
            'species': _g(1),
            'ability': _g(1),
            'item': _g(0),
            'move': _g(0),
            'nature': _g(0),
            'stat': _g(2),
        }

    def _column(self, lp, c):
        if c == 0:
            return lp['species'][:, 0]
        if c == 1:
            return lp['ability'][:, 0]
        return lp['stat'][:, c - 2]

    def _unmasked_parts(self, x, c):
        self.unmasked_calls += 1
        o = torch.ones((len(x), 5), dtype=torch.bool)
        if c < 2:
            o[:, 0] = False
        return o, o, o, torch.zeros(len(x), dtype=torch.bool)

    def _legal_parts(self, *_a, **_k):
        raise AssertionError('_legal_parts must not be called when tables=False')


class Net84TableFreeConfidenceTest(unittest.TestCase):
    def test_sample_confidence_tables_false_uses_unmasked_parts_and_rejects_lookahead(self):
        # Load sampler84 with a tiny fake diffusion84/lossdown/stat_points/encode stub if /tmp/vgc-pilot is absent
        import importlib

        fake_m = types.SimpleNamespace(
            COLS=4,
            STAT0=2,
            NAN=float('nan'),
            DEV=torch.device('cpu'),
            ORDER=[0, 1, 2, 3],
            allowed=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('allowed() must not run when tables=False')),
        )
        fake_sp = types.SimpleNamespace(NSTAT=2)
        fake_enc = types.SimpleNamespace(NF=2, NSLOT=1)
        fake_lossdown = types.SimpleNamespace(
            COLS_BY_KEY={'species': [0], 'ability': [1], 'item': [], 'move': [], 'nature': []},
            KEY_OF_COL={0: 'species', 1: 'ability'},
        )
        saved = {k: sys.modules.get(k) for k in ('diffusion84', 'lossdown', 'stat_points', 'encode', 'sampler84')}
        sys.modules['diffusion84'] = fake_m
        sys.modules['lossdown'] = fake_lossdown
        sys.modules['stat_points'] = fake_sp
        sys.modules['encode'] = fake_enc
        sys.modules.pop('sampler84', None)
        try:
            sampler84 = importlib.import_module('sampler84')
            fake_w = _FakeModel84()
            with self.assertRaises(ValueError):
                sampler84.sample_confidence(fake_w, 2, ask=0.5, guidance=2.0, lookahead=True, tables=False)

            s = sampler84.Sampler84(fake_w, 'confidence', tables=False)
            self.assertFalse(s.lookahead)
            self.assertFalse(s.tables)
            rows = s.sample(3, ask=0.5, guidance=2.0, seed=42)
            self.assertEqual(tuple(rows.shape), (3, 4))
            self.assertTrue(all(f is False for f in fake_w.logprobs_tables_flags))
            self.assertGreater(fake_w.unmasked_calls, 0)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class MatchupCacheMetricsTest(unittest.TestCase):
    def _make_db(self) -> sqlite3.Connection:
        con = sqlite3.connect(':memory:')
        con.executescript("""
            CREATE TABLE team (
                team_id INTEGER PRIMARY KEY,
                format_id TEXT NOT NULL,
                canon_hash TEXT NOT NULL,
                origin TEXT NOT NULL DEFAULT '',
                UNIQUE (format_id, canon_hash)
            );
            CREATE TABLE cell (
                policy_id INTEGER NOT NULL,
                lo INTEGER NOT NULL,
                hi INTEGER NOT NULL,
                battles INTEGER NOT NULL,
                PRIMARY KEY (policy_id, lo, hi)
            );
        """)
        return con

    def test_sqlite_cache_hit_and_repetition_metrics_exact_counts(self):
        con = self._make_db()
        fmt = cache_metrics.DEFAULT_FORMAT_ID
        # Two opponent columns: team_ids 1, 2; preexisting cross-model team 3 + same-arm prior team 4
        con.execute('INSERT INTO team VALUES (1, ?, ?, ?)', (fmt, 'opp1', 'vgcpastes'))
        con.execute('INSERT INTO team VALUES (2, ?, ?, ?)', (fmt, 'opp2', 'vgcpastes'))
        con.execute('INSERT INTO team VALUES (3, ?, ?, ?)', (fmt, 'h_cached', 'fp_ridge_eval:net84_a12'))
        con.execute('INSERT INTO team VALUES (4, ?, ?, ?)', (fmt, 'h_same_arm', 'fp_ridge_eval:ettin17m_a10'))
        # Team 3 already battled opp1 (1 battle), still needs opp2; team 4 battled both
        con.execute('INSERT INTO cell VALUES (10, 1, 3, 1)')
        con.execute('INSERT INTO cell VALUES (10, 1, 4, 1)')
        con.execute('INSERT INTO cell VALUES (10, 2, 4, 1)')
        con.commit()

        # Batch of 5 candidates: 'h_cached' twice, 'h_same_arm' once, 'h_new' twice
        stats = cache_metrics.sqlite_cache_plan_stats(
            con,
            policy_id=10,
            team_hashes=['h_cached', 'h_cached', 'h_same_arm', 'h_new', 'h_new'],
            col_team_ids=[1, 2],
            per_cell=1,
            arm_origin_prefix='fp_ridge_eval:ettin17m_',
        )
        self.assertEqual(stats['total_teams'], 5)
        self.assertEqual(stats['unique_teams'], 3)
        self.assertEqual(stats['duplicate_teams'], 2)
        self.assertAlmostEqual(stats['within_model_duplicate_rate'], 0.4)
        self.assertEqual(stats['preexisting_unique_teams'], 2)
        self.assertEqual(stats['cross_model_preexisting_teams'], 1)
        self.assertEqual(stats['same_arm_prior_teams'], 1)
        self.assertAlmostEqual(stats['cross_model_team_overlap_rate'], 1.0 / 3.0)
        # Unique battles required: 3 unique teams x 2 opps = 6; 3 recalled (1 + 2), 3 new
        self.assertEqual(stats['recalled_unique_battles'], 3)
        self.assertEqual(stats['new_battles_simulated'], 3)
        self.assertAlmostEqual(stats['db_cache_hit_rate'], 0.5)

        summary = cache_metrics.summarize_stage_repetition(
            [{
                'ask_key': '12/24',
                'tried': 10,
                'kept': 4,
                'cap_hit': False,
                'canon_hashes': ['h_cached', 'h_cached', 'h_new', 'h_new'],
                'recalled_unique_battles': 1,
                'new_battles_simulated': 3,
                'preexisting_unique_teams': 1,
                'unique_teams': 2,
            }],
            training_hashes={'h_cached'},
        )
        self.assertAlmostEqual(summary['overall']['drafts_per_legal_team'], 2.5)
        self.assertAlmostEqual(summary['overall']['exact_training_copy_rate'], 0.5)
        self.assertIn('12/24', summary['by_ask'])

    def test_resume_self_battles_do_not_inflate_cache_and_cross_grid_prefixes_match(self):
        con = self._make_db()
        fmt = cache_metrics.DEFAULT_FORMAT_ID
        con.execute('INSERT INTO team VALUES (1, ?, ?, ?)', (fmt, 'opp1', 'vgcpastes'))
        con.execute('INSERT INTO team VALUES (2, ?, ?, ?)', (fmt, 'opp2', 'vgcpastes'))
        # Team 3 inserted by an interrupted run of THIS EXACT cell
        con.execute('INSERT INTO team VALUES (3, ?, ?, ?)', (fmt, 'h_resumed', 'fp_ridge_eval:ettin17m_a12of24_s1'))
        # Team 4 inserted by the SAME model on the OTHER grid (Stage 5)
        con.execute('INSERT INTO team VALUES (4, ?, ?, ?)', (fmt, 'h_other_grid', 'statpoints84:ettin17m_a12of24_s1'))
        con.execute('INSERT INTO cell VALUES (10, 1, 3, 1)')
        con.execute('INSERT INTO cell VALUES (10, 1, 4, 1)')
        con.execute('INSERT INTO cell VALUES (10, 2, 4, 1)')
        con.commit()

        stats = cache_metrics.sqlite_cache_plan_stats(
            con,
            policy_id=10,
            team_hashes=['h_resumed', 'h_other_grid'],
            col_team_ids=[1, 2],
            per_cell=1,
            arm_origin_prefix=('fp_ridge_eval:ettin17m_', 'statpoints84:ettin17m_'),
            cell_origin='fp_ridge_eval:ettin17m_a12of24_s1',
        )
        # Resumed cell's own earlier battle must NOT count as recalled cache hit or preexisting team
        self.assertEqual(stats['resumed_self_teams'], 1)
        self.assertEqual(stats['resumed_self_battles'], 1)
        self.assertEqual(stats['preexisting_unique_teams'], 1)
        self.assertEqual(stats['same_arm_prior_teams'], 1)
        self.assertEqual(stats['cross_model_preexisting_teams'], 0)
        self.assertAlmostEqual(stats['cross_model_team_overlap_rate'], 0.0)
        # 2 battles recalled from other-grid same-arm team, 2 required for resumed team (not inflated to 3/4)
        self.assertEqual(stats['recalled_unique_battles'], 2)
        self.assertEqual(stats['new_battles_simulated'], 2)
        self.assertAlmostEqual(stats['db_cache_hit_rate'], 0.5)

        # Canonical slot hash neutralizes neutral natures (Quirky -> Serious) identically to matchup_db
        import matchup_db as mdb

        slot_q = {'species': 'Tyranitar', 'item': 'Tyranitarite', 'ability': 'Sand Stream', 'nature': 'Quirky',
                  'moves': ['Rock Slide', 'Protect'], 'evs': {'HP': 27, 'Atk': 26, 'Def': 1, 'SpA': 0, 'SpD': 0, 'Spe': 12}}
        slot_s = dict(slot_q, nature='Serious', moves=['Protect', 'Rock Slide'])
        self.assertEqual(
            cache_metrics.canonical_hash_from_slots([slot_q]),
            cache_metrics.canonical_hash_from_slots([slot_s]),
        )
        paste_q = (
            "Tyranitar @ Tyranitarite\nAbility: Sand Stream\nLevel: 50\n"
            "EVs: 27 HP / 26 Atk / 1 Def / 12 Spe\nQuirky Nature\n- Rock Slide\n- Protect\n"
        )
        if Path('/tmp/vgc-pilot/data/pokedex.json').exists():
            mdb_hash = mdb.canon_hash(mdb.canonical_paste(paste_q))
        else:
            # CI has no /tmp/vgc-pilot/data/pokedex.json; stub only corpus.parse_team_text so matchup_db's
            # neutral-nature normalization, move sorting, slot_text formatting, and SHA-256 still execute.
            fake_corpus = types.SimpleNamespace(parse_team_text=lambda _block: [dict(slot_q)])
            with mock.patch.object(mdb, '_corpus', return_value=fake_corpus):
                mdb_hash = mdb.canon_hash(mdb.canonical_paste(paste_q))
        self.assertEqual(cache_metrics.canonical_hash_from_slots([slot_q]), mdb_hash)

    def test_nested_arm_prefix_isolation_corpus_split_and_pre_battle_snapshot(self):
        con = sqlite3.connect(':memory:')
        con.executescript(
            """
            CREATE TABLE team (team_id INTEGER PRIMARY KEY, format_id TEXT, canon_hash TEXT, origin TEXT);
            CREATE TABLE cell (policy_id INTEGER, lo INTEGER, hi INTEGER, battles INTEGER);
            INSERT INTO team VALUES (1, 'regmb', 'opp1', 'top50');
            INSERT INTO team VALUES (2, 'regmb', 'opp2', 'top50');
            INSERT INTO team VALUES (10, 'regmb', 'h_nested_other', 'statpoints84:my_arm_no_table_loss_ask12_s1');
            INSERT INTO team VALUES (11, 'regmb', 'h_corpus', 'vgcpastes');
            INSERT INTO team VALUES (12, 'regmb', 'h_same_arm', 'statpoints84:my_arm_ask10_s1');
            INSERT INTO cell VALUES (1, 1, 10, 1);
            INSERT INTO cell VALUES (1, 2, 10, 1);
            INSERT INTO cell VALUES (1, 1, 11, 1);
            """
        )
        stats = cache_metrics.sqlite_cache_plan_stats(
            con, 1, ['h_nested_other', 'h_corpus', 'h_same_arm'], [1, 2],
            per_cell=1, format_id='regmb',
            arm_origin_prefix=('statpoints84:my_arm_', 'fp_ridge_eval:my_arm_'),
            cell_origin='statpoints84:my_arm_ask12_s1',
        )
        # Nested sibling `my_arm_no_table_loss_ask12_s1` must be cross-model, NOT same-arm!
        self.assertEqual(stats['same_arm_prior_teams'], 1)
        self.assertEqual(stats['cross_model_preexisting_teams'], 1)
        # Corpus team `vgcpastes` must be corpus_preexisting_teams, NOT cross-model!
        self.assertEqual(stats['corpus_preexisting_teams'], 1)

    def test_legacy_foul_play_cells_without_battle_db_stay_scored(self):
        legacy_cell = {'pastes': ['p1', 'p2'], 'y': [0.5, 0.6]}
        self.assertTrue(cache_metrics.cell_scored_for_db(legacy_cell, '/shared.sqlite', True))
        self.assertFalse(cache_metrics.cell_scored_for_db(legacy_cell, '/shared.sqlite', True, force_rebattle=True))
        unscored_cell = {'pastes': ['p1', 'p2']}
        self.assertFalse(cache_metrics.cell_scored_for_db(unscored_cell, '/shared.sqlite', True))
        partial_cell = {'pastes': ['p1', 'p2'], 'y': [0.5]}
        self.assertFalse(cache_metrics.cell_scored_for_db(partial_cell, '/shared.sqlite', True))
        tracked_cell = {'pastes': ['p1', 'p2'], 'y': [0.5, 0.6], 'battle_db': '/shared.sqlite'}
        self.assertTrue(cache_metrics.cell_scored_for_db(tracked_cell, '/shared.sqlite', True))
        self.assertFalse(cache_metrics.cell_scored_for_db(tracked_cell, '/other.sqlite', True))
        self.assertTrue(cache_metrics.cell_scored_for_db(tracked_cell, '/other.sqlite', False))

        if Path('/tmp/vgc-pilot/data/pokedex.json').exists():
            try:
                import foul_play_ridge_eval as fpre
            except ModuleNotFoundError:
                return
            self.assertIs(fpre._cell_scored_for_db, cache_metrics.cell_scored_for_db)


class RegressionSafetyTest(unittest.TestCase):
    def test_sampler_never_overwrites_visible_tokens_in_slot_indices(self):
        tok = FakeEttinTokenizer()
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id).eval()
        # Canvas of length 8: position 2 is visible (token 77), position 5 is [MASK]
        canvas = torch.tensor([[10, 11, 77, 13, 14, tok.mask_token_id, 16, 17]], dtype=torch.long)
        res = esample.sample_ettin_mdlm(
            model,
            canvas,
            slot_indices=[2, 5],
            mask_id=tok.mask_token_id,
            guidance=1.0,
            temperature=0.0,
            steps=4,
        )
        self.assertEqual(int(res.ids[0, 2].item()), 77)
        self.assertNotEqual(int(res.ids[0, 5].item()), tok.mask_token_id)
        self.assertEqual(int(res.commit_rank[0, 0].item()), -1)
        self.assertEqual(int(res.commit_rank[0, 1].item()), 0)

    def test_fast_vs_slow_ask_tie_rounding_parity(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        row = _synthetic_row(vocab, offset=0)
        team = edata.decode_team_84(row, vocab)
        task = edata.make_blank_all6_task(team)
        for tie_ask in (0.155, 0.255, 0.355, 0.505, 0.745):
            batch, _, _ = batcher.assemble(np.array([row]), np.array([tie_ask], dtype=np.float64))
            slow = diffusion_text.training_target(task, tie_ask, tok, edata.TEXT_LIMIT, batcher.pad_token, null_ask='n/a')
            slow_ids = tok(slow, add_special_tokens=False)['input_ids']
            self.assertEqual(batch.input_ids[0].tolist(), slow_ids, f'tie mismatch at {tie_ask}')

    def test_train_config_rejects_invalid_batch_patience_and_legality_steps(self):
        for bad_kw in (
            {'val_batch': -1},
            {'val_batch': 0},
            {'global_batch': 0},
            {'micro_batch': 0},
            {'patience': -1},
            {'legality_steps': 0},
            {'legality_batch': 0},
            {'val_strata_t': ()},
            {'target_vram_frac': 0.0},
            {'target_vram_frac': -0.5},
            {'target_vram_frac': 0.96},
        ):
            with self.assertRaises(ValueError):
                etrain.TrainConfig(**bad_kw)
        # patience=0 disables early stopping on WSD stable trunks (#559)
        self.assertEqual(etrain.TrainConfig(patience=0).patience, 0)

    def test_nats_check_1024_pinned_file_exists_and_matches_sha(self):
        rows, sha = edata.load_nats_check_1024()
        self.assertEqual(rows.shape, (1024, 84))
        self.assertEqual(sha, edata.NATS_CHECK_1024_SHA256)


class CudaVramAutotuneTest(unittest.TestCase):
    def _dummy_arrays(self, n_train: int = 256, n_val: int = 3344):
        return (
            np.zeros((n_train, 84), dtype=np.int16),
            np.zeros(n_train, dtype=np.float32),
            np.zeros((n_val, 84), dtype=np.int16),
            np.zeros(n_val, dtype=np.float32),
        )

    def test_autotune_scales_up_batches_on_l4_24gb_without_changing_global_batch(self):
        gib = 1024 ** 3
        total_bytes = int(22.5 * gib)
        tx, tw, vx, vw = self._dummy_arrays()
        # Simulate L4 memory scaling: base 32 uses ~10.5 GiB (47%), 64 uses ~18.0 GiB (80%), 128 OOMs.
        # Validation: 32 -> 6.0 GiB, 64 -> 11.5 GiB, 96 -> 17.5 GiB (78%), 128 -> 21.0 GiB (>85%).
        # Legality CFG: 16 -> 6.0 GiB, 32 -> 12.0 GiB, 48 -> 18.0 GiB (80%), 64 -> OOM.
        probes = {
            'micro_batch': lambda b: None if b >= 128 else int((0.28 * b + 1.2) * gib),
            'val_batch': lambda b: int((0.175 * b + 0.5) * gib),
            'legality_batch': lambda b: None if b >= 64 else int((0.375 * b + 0.2) * gib),
        }
        res = etrain.autotune_cuda_batch_sizes(
            TinyModernBertForMaskedLM(),
            None,
            tx,
            tw,
            vx,
            vw,
            device=torch.device('cpu'),
            global_batch=128,
            base_micro_batch=32,
            base_val_batch=32,
            base_legality_batch=16,
            legality_teams=64,
            target_vram_frac=0.85,
            _total_bytes=total_bytes,
            _gpu_name='NVIDIA L4',
            _probes=probes,
        )
        self.assertTrue(res['passed'])
        self.assertTrue(res['micro_batch_fits_target'])
        self.assertTrue(res['val_batch_fits_target'])
        self.assertTrue(res['legality_batch_fits_target'])
        self.assertEqual(res['global_batch'], 128)
        self.assertEqual(res['micro_batch'], 64)
        self.assertEqual(128 % res['micro_batch'], 0)
        self.assertEqual(res['val_batch'], 96)
        self.assertEqual(res['legality_batch'], 48)
        self.assertGreaterEqual(res['peak_vram_pct'], 75.0)
        self.assertLessEqual(res['peak_vram_pct'], 85.0)

    def test_autotune_caps_at_global_batch_and_legality_teams_on_a100_80gb(self):
        gib = 1024 ** 3
        total_bytes = 80 * gib
        tx, tw, vx, vw = self._dummy_arrays()
        probes = {
            'micro_batch': lambda b: (int((0.20 * b + 1.0) * gib), int((0.25 * b + 1.0) * gib)),
            'val_batch': lambda b: int((0.15 * b + 1.0) * gib),
            'legality_batch': lambda b: int((0.35 * b + 1.0) * gib),
        }
        res = etrain.autotune_cuda_batch_sizes(
            TinyModernBertForMaskedLM(),
            None,
            tx,
            tw,
            vx,
            vw,
            device=torch.device('cpu'),
            global_batch=128,
            base_micro_batch=32,
            base_val_batch=32,
            base_legality_batch=16,
            legality_teams=64,
            target_vram_frac=0.85,
            _total_bytes=total_bytes,
            _gpu_name='NVIDIA A100-SXM4-80GB',
            _probes=probes,
        )
        self.assertTrue(res['passed'])
        self.assertEqual(res['micro_batch'], 128)
        self.assertEqual(res['val_batch'], 256)
        self.assertEqual(res['legality_batch'], 64)
        self.assertLess(res['micro_batch_peak_alloc_mib'], res['micro_batch_peak_reserved_mib'])

    def test_autotune_steps_down_when_base_batch_ooms_and_flags_over_target_and_all_oom(self):
        gib = 1024 ** 3
        total_bytes = 16 * gib
        tx, tw, vx, vw = self._dummy_arrays()
        probes = {
            'micro_batch': lambda b: None if b >= 8 else int((2.5 * b + 2.0) * gib),
            'val_batch': lambda _b: int(15.0 * gib),  # even batch 1 exceeds 85% without OOM
            'legality_batch': lambda b: None if b >= 8 else int((2.0 * b + 1.0) * gib),
        }
        res = etrain.autotune_cuda_batch_sizes(
            TinyModernBertForMaskedLM(),
            None,
            tx,
            tw,
            vx,
            vw,
            device=torch.device('cpu'),
            global_batch=128,
            base_micro_batch=8,
            base_val_batch=32,
            base_legality_batch=16,
            legality_teams=64,
            target_vram_frac=0.85,
            _total_bytes=total_bytes,
            _gpu_name='Tesla T4',
            _probes=probes,
        )
        self.assertEqual(res['micro_batch'], 4)
        self.assertEqual(res['val_batch'], 1)
        self.assertEqual(res['legality_batch'], 4)
        self.assertTrue(res['micro_batch_fits_target'])
        self.assertFalse(res['val_batch_fits_target'])
        self.assertFalse(res['passed'])

        # If every candidate OOMs, autotune must fail loudly instead of returning 0%.
        all_oom = {
            'micro_batch': lambda _b: None,
            'val_batch': lambda _b: int(2.0 * gib),
            'legality_batch': lambda _b: int(2.0 * gib),
        }
        with self.assertRaises(RuntimeError):
            etrain.autotune_cuda_batch_sizes(
                TinyModernBertForMaskedLM(), None, tx, tw, vx, vw,
                device=torch.device('cpu'), global_batch=128, base_micro_batch=8,
                _total_bytes=total_bytes, _gpu_name='Tesla T4', _probes=all_oom,
            )

    def test_cli_auto_batch_defaults_and_preserves_explicit_eval_batch_sizes(self):
        parser = etrain.build_arg_parser()
        base_argv = ['--table', 'dummy.npz', '--out-dir', 'out']
        cfg_cuda_default = etrain.config_from_args(parser.parse_args([*base_argv, '--device', 'cuda']))
        self.assertTrue(cfg_cuda_default.auto_batch)
        self.assertEqual(cfg_cuda_default.auto_batch_fields, ('micro_batch', 'val_batch', 'legality_batch'))
        self.assertAlmostEqual(cfg_cuda_default.target_vram_frac, etrain.DEFAULT_TARGET_VRAM_FRAC)

        # Explicit --val-batch 8 with --micro-batch omitted preserves val_batch=8 and tunes only omitted fields.
        cfg_cuda_pin_val = etrain.config_from_args(
            parser.parse_args([*base_argv, '--device', 'cuda', '--val-batch', '8'])
        )
        self.assertTrue(cfg_cuda_pin_val.auto_batch)
        self.assertEqual(cfg_cuda_pin_val.val_batch, 8)
        self.assertEqual(cfg_cuda_pin_val.auto_batch_fields, ('micro_batch', 'legality_batch'))

        # All three explicit -> auto_batch off unless --auto-batch is requested.
        cfg_cuda_all_explicit = etrain.config_from_args(
            parser.parse_args([*base_argv, '--device', 'cuda', '--micro-batch', '64', '--val-batch', '64', '--legality-batch', '32'])
        )
        self.assertFalse(cfg_cuda_all_explicit.auto_batch)
        self.assertEqual(cfg_cuda_all_explicit.micro_batch, 64)

        cfg_cuda_force_auto = etrain.config_from_args(
            parser.parse_args([*base_argv, '--device', 'cuda', '--micro-batch', '32', '--auto-batch', '--target-vram-frac', '0.80'])
        )
        self.assertTrue(cfg_cuda_force_auto.auto_batch)
        self.assertEqual(cfg_cuda_force_auto.auto_batch_fields, ('val_batch', 'legality_batch'))
        self.assertAlmostEqual(cfg_cuda_force_auto.target_vram_frac, 0.80)

        cfg_cuda_no_auto = etrain.config_from_args(
            parser.parse_args([*base_argv, '--device', 'cuda', '--no-auto-batch'])
        )
        self.assertFalse(cfg_cuda_no_auto.auto_batch)
        self.assertEqual(cfg_cuda_no_auto.val_batch, etrain.DEFAULT_VAL_BATCH)
        self.assertEqual(cfg_cuda_no_auto.legality_batch, etrain.DEFAULT_LEGALITY_BATCH)

        cfg_cuda_smoke = etrain.config_from_args(parser.parse_args([*base_argv, '--device', 'cuda', '--smoke']))
        self.assertFalse(cfg_cuda_smoke.auto_batch)

        cfg_cpu = etrain.config_from_args(parser.parse_args([*base_argv, '--device', 'cpu']))
        self.assertFalse(cfg_cpu.auto_batch)

    def test_unallocated_training_overhead_accounts_for_ema_adamw_and_grads(self):
        model = TinyModernBertForMaskedLM(vocab_size=128, dim=16)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        opt = etrain.build_optimizer(model, lr=1e-3, weight_decay=0.01)
        self.assertEqual(
            etrain._estimate_unallocated_training_overhead_bytes(
                model, optimizer=opt, include_ema=True, include_optim=True, include_grad=True
            ),
            4 * param_bytes,
        )
        self.assertEqual(
            etrain._estimate_unallocated_training_overhead_bytes(
                model, optimizer=opt, include_ema=False, include_optim=True, include_grad=False
            ),
            2 * param_bytes,
        )
        # Once backward + step allocate grads and AdamW state, unallocated overhead drops to 0.
        loss = model(torch.ones((1, 4), dtype=torch.long), torch.ones((1, 4), dtype=torch.long)).logits.sum()
        loss.backward()
        opt.step()
        self.assertEqual(
            etrain._estimate_unallocated_training_overhead_bytes(
                model, optimizer=opt, include_ema=False, include_optim=True, include_grad=True
            ),
            0,
        )

    def test_micro_batch_size_invariance_gives_identical_losses_and_weights(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(16)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 16, dtype=np.float32)

        torch.manual_seed(7)
        base_model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        etrain.clear_embedding_padding_idx(base_model)
        base_state = {k: v.clone() for k, v in base_model.state_dict().items()}

        outputs = {}
        for mb in (2, 4, 8):
            m = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
            etrain.clear_embedding_padding_idx(m)
            m.load_state_dict(base_state)
            ema = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
            ema.load_state_dict(base_state)
            opt = etrain.build_optimizer(m, lr=1e-3, weight_decay=0.01)
            cfg = etrain.TrainConfig(
                epochs=1, global_batch=8, micro_batch=mb, val_batch=4, legality_teams=2, legality_batch=2,
            )
            metrics, step, _, grad_norm = etrain._train_one_epoch(
                m, ema, opt, batcher, rows_x, rows_w,
                cfg=cfg, device=torch.device('cpu'), use_amp_bf16=False,
                lr_at=lambda _s: 1e-3, step=0,
                epoch_rng=np.random.default_rng(100_004),
                mask_gen=torch.Generator(device='cpu').manual_seed(1_000_004),
            )
            outputs[mb] = (metrics['loss'], grad_norm, step, {k: v.clone() for k, v in m.state_dict().items()})
            # Stale gradients must be cleared after optimizer.step()
            self.assertTrue(all(p.grad is None for p in m.parameters()))

        ref_loss, ref_gn, ref_step, ref_state = outputs[2]
        for mb in (4, 8):
            loss, gn, step, st = outputs[mb]
            self.assertEqual(step, ref_step)
            self.assertAlmostEqual(loss, ref_loss, delta=1e-5 * max(1.0, abs(ref_loss)))
            self.assertAlmostEqual(gn, ref_gn, delta=1e-5 * max(1.0, abs(ref_gn)))
            for k in ref_state:
                self.assertTrue(torch.allclose(st[k], ref_state[k], atol=1e-5), f'weight mismatch at micro_batch={mb} ({k})')

    def test_legality_sampling_is_invariant_to_legality_batch_size(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        torch.manual_seed(11)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()

        previews_by_bsz = {}
        for bsz in (1, 2, 4):
            res = esample.evaluate_epoch_legality(
                model, batcher, lambda _p: None,
                device=torch.device('cpu'), n_teams=4, ask=0.53, guidance=2.0,
                temperature=1.0, steps=4, seed=4242, batch_size=bsz, keep_samples=4,
            )
            previews_by_bsz[bsz] = [p['raw_text'] for p in res['sample_previews']]

        self.assertEqual(previews_by_bsz[1], previews_by_bsz[2])
        self.assertEqual(previews_by_bsz[1], previews_by_bsz[4])

    def test_real_cuda_probes_leave_state_untouched_and_recover_from_backward_oom(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)

        torch.manual_seed(99)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        etrain.clear_embedding_padding_idx(model)
        model.train()
        before_weights = {k: v.clone() for k, v in model.state_dict().items()}
        rng_before = torch.get_rng_state()

        # Run real _make_cuda_batch_probes on CPU by mocking torch.cuda memory stats & fork_rng
        # and injecting an OOM during backward when batch_size >= 4.
        orig_loss_fn = etrain.ettin_mdlm_loss
        seen_train_bsz: list[int] = []

        def fake_loss(m, batch, **kw):
            if m.training:
                seen_train_bsz.append(int(batch.input_ids.shape[0]))
                if int(batch.input_ids.shape[0]) >= 4:
                    raise RuntimeError('CUDA out of memory while trying to allocate 2.00 GiB')
            return orig_loss_fn(m, batch, **kw)

        orig_fork_rng = torch.random.fork_rng

        with (
            mock.patch.object(etrain, 'ettin_mdlm_loss', side_effect=fake_loss),
            mock.patch.object(torch.random, 'fork_rng', side_effect=lambda **_kw: orig_fork_rng(devices=[])),
            mock.patch.object(torch.cuda, 'empty_cache', return_value=None),
            mock.patch.object(torch.cuda, 'reset_peak_memory_stats', return_value=None),
            mock.patch.object(torch.cuda, 'synchronize', return_value=None),
            mock.patch.object(torch.cuda, 'max_memory_allocated', return_value=4 * 1024 ** 3),
            mock.patch.object(torch.cuda, 'max_memory_reserved', return_value=5 * 1024 ** 3),
        ):
            probes = etrain._make_cuda_batch_probes(
                model, batcher, rows_x, rows_w, rows_x, rows_w,
                device=torch.device('cpu'), use_amp_bf16=False, val_strata_t=(0.5, 0.9375),
                legality_ask=0.53, legality_guidance=2.0,
                eval_overhead_bytes=128 * 1024 ** 2, train_overhead_bytes=256 * 1024 ** 2,
            )
            self.assertIsNone(probes['micro_batch'](4))
            pair = probes['micro_batch'](2)
            self.assertIsNotNone(pair)
            self.assertLess(pair[0], pair[1])
            self.assertIsNotNone(probes['val_batch'](2))
            self.assertIsNotNone(probes['legality_batch'](2))

        self.assertEqual(seen_train_bsz, [4, 2])
        self.assertTrue(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for k, v in before_weights.items():
            self.assertTrue(torch.equal(model.state_dict()[k], v))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_vram_receipt_populates_run_json_and_resume_changes_micro_batch_cleanly(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(12)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 12, dtype=np.float32)
        dataset = {
            'train_x': rows_x[:8], 'train_w': rows_w[:8],
            'val_x': rows_x[8:], 'val_w': rows_w[8:],
            'sha256': 'unit_sha', 'n_val_nats_excluded': 1024,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt_path = root / 'cuda_preflight_17m.json'
            receipt_path.write_text(json.dumps({
                'passed': True,
                'gpu_name': 'NVIDIA L4',
                'recommended_batches': {
                    'passed': True, 'gpu_name': 'NVIDIA L4', 'micro_batch': 4, 'val_batch': 4,
                    'legality_batch': 2, 'peak_vram_pct': 81.2,
                },
            }))
            m1 = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
            cfg1 = etrain.TrainConfig(
                out_dir=str(root / 'run'), run_name='receipt_test', epochs=2,
                global_batch=8, micro_batch=4, val_batch=4, legality_teams=2,
                legality_steps=2, legality_batch=2, val_strata_t=(0.5,),
                device='cpu', smoke=True, vram_receipt_path=str(receipt_path),
            )
            # Train epoch 1 only first via max epochs=1? Resume checks epochs in provenance, so train 2 epochs then verify resume already_stopped!
            rec1 = etrain.train_ettin_mdlm(
                cfg1, model=m1, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(rec1['vram_autotune']['source'], 'preflight_receipt')
            self.assertEqual(rec1['vram_autotune']['peak_vram_pct'], 81.2)
            self.assertEqual(rec1['curves'][0]['micro_batch'], 4)
            self.assertEqual(rec1['curves'][1]['val_batch'], 4)
            self.assertEqual(rec1['curves'][1]['legality_batch'], 2)

            # Corrupt run JSON stop_reason to running and resume with a different micro_batch=8;
            # _finalize_already_stopped must preserve vram_autotune & val_nats_1024_excluded.
            json_path = root / 'run/receipt_test.json'
            stale = json.loads(json_path.read_text())
            stale['stop_reason'] = 'running'
            json_path.write_text(json.dumps(stale))
            m2 = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
            cfg2 = etrain.TrainConfig(
                out_dir=str(root / 'run'), run_name='receipt_test', epochs=2,
                global_batch=8, micro_batch=8, val_batch=4, legality_teams=2,
                legality_steps=2, legality_batch=2, val_strata_t=(0.5,),
                device='cpu', smoke=True, resume=True, vram_receipt_path=str(receipt_path),
            )
            rec2 = etrain.train_ettin_mdlm(
                cfg2, model=m2, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(rec2['stop_reason'], 'epoch_cap')
            self.assertEqual(rec2['val_nats_1024_excluded'], 1024)
            self.assertEqual(rec2['vram_autotune']['peak_vram_pct'], 81.2)

    def test_colab_ettin_supervisor_command_builders_enforce_vram_contract(self):
        env = colab_sup.remote_cuda_env()
        self.assertEqual(env['PYTORCH_CUDA_ALLOC_CONF'], 'expandable_segments:True')

        pf_cmd = colab_sup.build_preflight_cmd(scale='68m', target_vram_frac=0.85)
        self.assertIn('--mode', pf_cmd)
        self.assertIn('cuda-preflight', pf_cmd)
        self.assertIn('--target-vram-frac', pf_cmd)

        receipt = {
            'gpu_name': 'NVIDIA L4',
            'recommended_batches': {'micro_batch': 64, 'val_batch': 96, 'legality_batch': 48},
        }
        same_gpu_cmd = colab_sup.build_train_cmd(
            scale='17m', init_mode='pretrained', arm='enc_mdlm_full_17m',
            preflight_receipt=receipt, live_gpu_name='NVIDIA L4',
            remote_receipt_path='/content/outputs/cuda_preflight_17m.json',
        )
        self.assertIn('--micro-batch', same_gpu_cmd)
        self.assertIn('64', same_gpu_cmd)
        self.assertIn('--vram-receipt', same_gpu_cmd)
        self.assertIn('--no-auto-batch', same_gpu_cmd)
        self.assertIn('--shuffle-moves', same_gpu_cmd)
        self.assertIn('--val-shuffle-slots', same_gpu_cmd)

        # If Colab recycles onto a different GPU (e.g. A100), supervisor falls back to live --auto-batch.
        diff_gpu_cmd = colab_sup.build_train_cmd(
            scale='17m', init_mode='pretrained', arm='enc_mdlm_full_17m',
            preflight_receipt=receipt, live_gpu_name='NVIDIA A100-SXM4-40GB',
            remote_receipt_path='/content/outputs/cuda_preflight_17m.json',
        )
        self.assertIn('--auto-batch', diff_gpu_cmd)
        self.assertIn('--shuffle-moves', diff_gpu_cmd)
        self.assertIn('--val-shuffle-slots', diff_gpu_cmd)
        self.assertNotIn('--micro-batch', diff_gpu_cmd)
        self.assertEqual(
            colab_sup.detect_fatal_trainer_error('ValueError: Resume checkpoint provenance mismatch'),
            'provenance mismatch',
        )
        self.assertEqual(
            colab_sup.detect_fatal_trainer_error('error: unrecognized arguments: --val-shuffle-slots'),
            'unrecognized arguments',
        )
        self.assertIsNone(colab_sup.detect_fatal_trainer_error('epoch 1 completed cleanly'))

        s2_cmd = colab_sup.build_stage2_cmd(arm='enc_mdlm_full_17m')
        self.assertIn('--auto-batch', s2_cmd)
        self.assertIn('80.0% VRAM', colab_sup.format_heartbeat_vram('98 %, 18427 MiB, 23034 MiB'))

    def test_train_probe_t_bounds_sliced_global_antithetic_draws(self):
        gen = torch.Generator(device='cpu').manual_seed(2026)
        gb = 128
        for mb in (8, 16, 32, 64, 128):
            probe_t = etrain._train_probe_t(mb, gb)
            max_slice_mean = 0.0
            for _ in range(1500):
                t_full = etrain.antithetic_t(gb, torch.device('cpu'), gen)
                for start in range(0, gb, mb):
                    m = float(t_full[start:start + mb].mean().item())
                    if m > max_slice_mean:
                        max_slice_mean = m
            self.assertGreaterEqual(
                probe_t,
                max_slice_mean,
                f'probe_t={probe_t:.4f} did not bound max_slice_mean={max_slice_mean:.4f} at mb={mb}, gb={gb}',
            )

    def test_strict_vram_receipt_rejects_missing_or_mismatched_batches(self):
        cfg = etrain.TrainConfig(micro_batch=64, val_batch=96, legality_batch=48)
        with self.assertRaises(FileNotFoundError):
            etrain._load_vram_receipt('/nonexistent/cuda_preflight_17m.json', cfg=cfg, strict=True)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.json'
            bad.write_text(json.dumps({
                'recommended_batches': {'micro_batch': 32, 'val_batch': 96, 'legality_batch': 48}
            }))
            with self.assertRaises(ValueError):
                etrain._load_vram_receipt(str(bad), cfg=cfg, strict=True)

    def test_colab_supervisor_vm_recycle_and_unknown_heartbeat_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = 'enc_mdlm_full_17m'
            arm_dir = root / arm
            arm_dir.mkdir()
            lock = root / 'colab.lock'

            (arm_dir / f'{arm}_resume.pt').write_bytes(b'resume-bytes')
            (arm_dir / f'{arm}.pt').write_bytes(b'best-bytes')
            (arm_dir / f'{arm}.json').write_text(json.dumps({'curves': [{'epoch': 12}]}))
            uploaded: list[str] = []

            def fake_recycle(args, **_kw):
                if args[0] == 'exec' and 'REMOTE_STATE' in (_kw.get('stdin_text') or ''):
                    return types.SimpleNamespace(returncode=0, stdout='REMOTE_STATE has_resume=0 ep=-1\n', stderr='')
                if args[0] == 'upload':
                    uploaded.append(args[-1])
                return types.SimpleNamespace(returncode=0, stdout='OK\n', stderr='')

            with mock.patch.object(colab_sup, 'run_colab', side_effect=fake_recycle):
                did_upload = colab_sup.ensure_remote_resume_state('s1', arm, arm_dir, lock_file=lock)
            self.assertTrue(did_upload)
            self.assertIn(f'/content/outputs/{arm}/{arm}_resume.pt', uploaded)

            with mock.patch.object(
                colab_sup, 'run_colab',
                return_value=types.SimpleNamespace(returncode=1, stdout='', stderr='timeout'),
            ):
                state, _ = colab_sup.heartbeat('s1', arm, lock_file=lock)
            self.assertEqual(state, 'unknown')

            with (
                mock.patch.object(
                    colab_sup, 'run_colab',
                    return_value=types.SimpleNamespace(returncode=1, stdout='', stderr='vm gone'),
                ),
                mock.patch.object(time, 'sleep', return_value=None),
            ):
                with self.assertRaises(RuntimeError):
                    colab_sup._wait_remote_pid('s1', 'test', '99', '/tmp/x.log', lock_file=lock, poll_sec=0, max_failures=3)

    def test_colab_supervisor_refuses_to_stop_vm_when_terminal_download_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = 'enc_mdlm_full_17m'
            arm_dir = root / arm
            arm_dir.mkdir()
            lock = root / 'colab.lock'
            stopped_sessions: list[str] = []

            def fake_fail_dl(args, **_kw):
                if args[0] == 'stop':
                    stopped_sessions.append(args[-1])
                elif args[0] == 'exec':
                    return types.SimpleNamespace(returncode=0, stdout='ALIVE STOPPED | GPU: 0 %, 0 MiB, 23034 MiB\n', stderr='')
                elif args[0] == 'download' and args[-2].endswith('.json'):
                    Path(args[-1]).write_text(json.dumps({'stopped_epoch': 5, 'best_epoch': 5, 'stop_reason': 'epoch_cap'}))
                elif args[0] == 'download' and args[-2].endswith('.pt'):
                    if _kw.get('check', True):
                        raise RuntimeError('simulated download failure')
                    return types.SimpleNamespace(returncode=1, stdout='', stderr='dl fail')
                return types.SimpleNamespace(returncode=0, stdout='', stderr='')

            fake_args = colab_sup.build_arg_parser().parse_args([
                '--session', 's1', '--bundle', str(root / 'b.tar.gz'), '--runs-root', str(root),
                '--heartbeat-sec', '0', '--skip-stage2',
            ])
            with mock.patch.object(colab_sup, 'run_colab', side_effect=fake_fail_dl):
                with self.assertRaises(RuntimeError):
                    colab_sup._finish_terminal_run('s1', fake_args, arm, arm_dir, root, 0, {1, 5}, lock_file=lock)
            self.assertEqual(stopped_sessions, [])
            self.assertFalse((arm_dir / 'SUPERVISOR_DONE').exists())

    def test_colab_supervisor_stops_vm_on_failed_preflight_and_enforces_eyeread_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lock = root / 'colab.lock'
            fake_args = colab_sup.build_arg_parser().parse_args([
                '--session', 's1', '--bundle', str(root / 'b.tar.gz'), '--runs-root', str(root),
                '--heartbeat-sec', '0', '--skip-stage2',
            ])
            stopped_pf: list[str] = []
            bad_receipt = {'passed': False, 'gpu_name': 'NVIDIA L4', 'sample_previews': []}

            def fake_bad_pf(args, **_kw):
                if args[0] == 'stop':
                    stopped_pf.append(args[-1])
                elif args[0] == 'exec' and 'LAUNCHED_PID' in (_kw.get('stdin_text') or ''):
                    return types.SimpleNamespace(returncode=0, stdout='LAUNCHED_PID 99\n', stderr='')
                elif args[0] == 'exec':
                    return types.SimpleNamespace(returncode=0, stdout='DONE ok\n', stderr='')
                elif args[0] == 'download':
                    Path(args[-1]).write_text(json.dumps(bad_receipt))
                return types.SimpleNamespace(returncode=0, stdout='', stderr='')

            with (
                mock.patch.object(colab_sup, 'run_colab', side_effect=fake_bad_pf),
                mock.patch.object(time, 'sleep', return_value=None),
            ):
                with self.assertRaises(colab_sup.FatalSupervisorError):
                    colab_sup._ensure_preflight('s1', fake_args, root, gpu_name='NVIDIA L4', lock_file=lock)
            self.assertEqual(stopped_pf, ['s1'])

            good_receipt = {
                'passed': True,
                'gpu_name': 'NVIDIA L4',
                'bundle_sha256': 'sha_bundle_ok',
                'ordering_bias_check': {'passed': True},
                'recommended_batches': {
                    'passed': True, 'global_batch': 128, 'target_vram_frac': 0.85,
                    'micro_batch': 64, 'val_batch': 96, 'legality_batch': 48,
                },
                'sample_previews': [{'ask': 0.53, 'legal': False, 'raw_text': 'preview'}],
            }
            self.assertTrue(colab_sup.preflight_receipt_matches(
                good_receipt, gpu_name='NVIDIA L4', global_batch=128, legality_teams=64,
                target_vram_frac=0.85, bundle_sha256='sha_bundle_ok',
            ))
            self.assertFalse(colab_sup.preflight_receipt_matches(
                good_receipt, gpu_name='NVIDIA L4', global_batch=128, legality_teams=64,
                target_vram_frac=0.80, bundle_sha256='sha_bundle_ok',
            ))
            self.assertFalse(colab_sup.preflight_receipt_matches(
                good_receipt, gpu_name='NVIDIA L4', global_batch=128, legality_teams=64,
                target_vram_frac=0.85, bundle_sha256='sha_bundle_stale',
            ))
            stale_no_ordering = {k: v for k, v in good_receipt.items() if k != 'ordering_bias_check'}
            self.assertFalse(colab_sup.preflight_receipt_matches(
                stale_no_ordering, gpu_name='NVIDIA L4', global_batch=128, legality_teams=64, target_vram_frac=0.85
            ))
            digest = colab_sup.eye_read_preview_digest(good_receipt)
            stopped_eye: list[str] = []
            with mock.patch.object(
                colab_sup, 'run_colab',
                side_effect=lambda a, **_kw: stopped_eye.append(a[-1]) if a[0] == 'stop' else types.SimpleNamespace(returncode=0, stdout='', stderr=''),
            ):
                with self.assertRaises(colab_sup.FatalSupervisorError):
                    colab_sup._enforce_eye_read_gate('s1', good_receipt, confirm_token=None, lock_file=lock)
                self.assertEqual(stopped_eye, ['s1'])
                colab_sup._enforce_eye_read_gate('s1', good_receipt, confirm_token=digest, lock_file=lock)


class ColabBundleBuilderTest(unittest.TestCase):
    def test_notebook_cells_parse_as_valid_python_and_include_both_17m_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = colab_bundle.build_notebook(Path(tmp) / 'test.ipynb', scale='17m')
            nb = json.loads(nb_path.read_text())
            code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
            self.assertGreaterEqual(len(code_cells), 6)
            joined = ''
            for cell in code_cells:
                src = ''.join(cell['source'])
                ast.parse(src)
                joined += src + '\n'
            self.assertIn('enc_mdlm_full_17m', joined)
            self.assertIn('enc_mdlm_rand_17m', joined)
            self.assertIn('--init-mode', joined)
            self.assertIn('cuda-preflight', joined)
            self.assertIn('--shuffle-moves', joined)
            self.assertIn('--val-shuffle-slots', joined)
            self.assertIn('ordering_bias_check', joined)
            self.assertIn('bundle_manifest.json', joined)
            self.assertIn('--resume', joined)
            self.assertIn('PYTORCH_CUDA_ALLOC_CONF', joined)
            self.assertIn('expandable_segments:True', joined)
            self.assertIn('recommended_batches', joined)
            self.assertIn('--vram-receipt', joined)
            self.assertIn('--auto-batch', joined)
            self.assertIn('--target-vram-frac', joined)

    def test_build_bundle_stamps_manifest_readable_by_supervisor(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_code = t / 'code'
            for d, names in (
                (fake_code / 'scripts', colab_bundle.REPO_SCRIPT_FILES),
                (fake_code / 'src', colab_bundle.REPO_SRC_FILES),
                (fake_code / 'data', colab_bundle.REPO_DATA_FILES),
            ):
                d.mkdir(parents=True, exist_ok=True)
                for n in names:
                    (d / n).write_text(f'# {n}\n')
            fake_val = t / 'val'
            fake_val.mkdir()
            for entry in colab_bundle.VALIDATOR_ENTRIES:
                (fake_val / entry).write_text('ok')
            fake_table = t / 'lossdata84_foul_play_ridge_214k.npz'
            fake_table.write_bytes(b'npz')
            out_tgz = t / 'bundle.tar.gz'
            colab_bundle.build_bundle(
                out_tgz, code_dir=fake_code, validator_dir=fake_val, table_path=fake_table, verify_table_sha=False
            )
            manifest = colab_sup.read_bundle_manifest(out_tgz)
            self.assertIsNotNone(manifest)
            assert manifest is not None
            self.assertEqual(len(manifest['bundle_sha256']), 64)
            self.assertIn('repo/code/scripts/ettin_mdlm_train.py', manifest['files'])

    def test_closing_summary_cell_prints_legality_curve_and_rule_shares(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nb_path = colab_bundle.build_notebook(root / 'test.ipynb', scale='17m')
            nb = json.loads(nb_path.read_text())
            summary_src = ''.join([c for c in nb['cells'] if c['cell_type'] == 'code'][-1]['source'])

            arm_dir = root / 'outputs' / 'enc_mdlm_full_17m'
            arm_dir.mkdir(parents=True)
            mock_record = {
                'stop_reason': 'early_stopping',
                'best_epoch': 2,
                'best_val_loss': 1.2345,
                'stopped_epoch': 2,
                'curves': [
                    {
                        'epoch': 0,
                        'val_loss': 4.5,
                        'val_value_ce': 4.1,
                        'val_pad_ce': 5.2,
                        'illegal_share': 1.0,
                        'copied_share': 0.0,
                        'mid_slot_pad_rate': 0.25,
                        'rule_shares': {
                            'does not parse as a team': 1.0,
                            'item used more than once': None,
                            'species used more than once': None,
                        },
                    },
                    {
                        'epoch': 1,
                        'train_loss': 2.5,
                        'val_loss': 2.0,
                        'val_value_ce': 1.9,
                        'val_pad_ce': 0.5,
                        'illegal_share': 0.5,
                        'copied_share': 0.0,
                        'mid_slot_pad_rate': 0.05,
                        'rule_shares': {
                            'does not parse as a team': 0.25,
                            'item used more than once': 0.5,
                            'species used more than once': 0.0,
                        },
                    },
                    {
                        'epoch': 2,
                        'train_loss': 1.4,
                        'val_loss': 1.2345,
                        'val_value_ce': 1.2,
                        'val_pad_ce': 0.1,
                        'illegal_share': 0.25,
                        'copied_share': 0.0,
                        'mid_slot_pad_rate': 0.0,
                        'rule_shares': {
                            'does not parse as a team': 0.0,
                            'item used more than once': 0.25,
                            'species used more than once': 0.0,
                        },
                    },
                ],
            }
            (arm_dir / 'enc_mdlm_full_17m.json').write_text(json.dumps(mock_record))

            patched_src = summary_src.replace(
                "Path('/content/drive/MyDrive/vgc_ettin_17m/outputs')",
                f'Path({str(root / "outputs")!r})',
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(patched_src, '<cell6>', 'exec'), {})
            out = buf.getvalue()
            self.assertIn('Rule-breaking curve over training (all active rules each epoch):', out)
            self.assertIn('ep 00 | train   n/a  | val 4.5000 | illegal 100.0%', out)
            self.assertIn('ep 01 | train 2.5000 | val 2.0000 | illegal 50.0%', out)
            self.assertIn('ep 02 | train 1.4000 | val 1.2345 | illegal 25.0%', out)
            self.assertIn('Rule-by-rule violation shares across all 3 rules (ep 00 -> best ep 02 -> last ep 02):', out)
            self.assertIn('does not parse as a team', out)
            self.assertIn('item used more than once', out)
            self.assertIn('n/a', out)

    def test_bundle_packages_expected_files_and_scale_paths(self):
        self.assertEqual(colab_bundle.default_bundle_out('68m').name, 'ettin_68m_colab_bundle.tar.gz')
        self.assertEqual(colab_bundle.default_notebook_out('68m').name, 'train_ettin_68m_mdlm_colab.ipynb')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val_dir = root / 'val'
            for d in ('dist', 'config', 'node_modules'):
                (val_dir / d).mkdir(parents=True)
                (val_dir / d / 'stub.js').write_text('ok')
            (val_dir / 'validate-teams-batch.js').write_text('ok')
            (val_dir / 'package.json').write_text('{}')
            table_path = root / 'lossdata84_foul_play_ridge_214k.npz'
            table_path.write_bytes(b'mock-npz')
            out_tar = root / 'bundle.tar.gz'

            colab_bundle.build_bundle(
                out_tar,
                code_dir=Path(__file__).resolve().parents[1],
                validator_dir=val_dir,
                table_path=table_path,
                verify_table_sha=False,
            )
            extract_dir = root / 'extracted'
            with tarfile.open(out_tar, 'r:gz') as tf:
                names = set(tf.getnames())
                tf.extractall(extract_dir, filter='data')
            self.assertIn('repo/code/scripts/ettin_mdlm_train.py', names)
            self.assertIn('repo/code/scripts/ettin_mdlm_sample.py', names)
            self.assertIn('repo/code/scripts/ettin_mdlm_preflight.py', names)
            self.assertIn('repo/code/data/nats_check_1024.npz', names)
            self.assertIn('repo/code/data/ettin_17m_control_curve.json', names)
            self.assertIn('repo/code/src/wandb_tracking.py', names)
            self.assertIn('runtime/validator-913da36/validate-teams-batch.js', names)
            self.assertIn('results/lossdata84_foul_play_ridge_214k.npz', names)
            # Round-trip import check from extracted bundle alone
            import subprocess

            proc = subprocess.run(
                [sys.executable, '-c', 'import sys; sys.path.insert(0, "scripts"); import ettin_mdlm_train, ettin_mdlm_preflight'],
                cwd=str(extract_dir / 'repo/code'),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f'Bundle import failed: {proc.stderr}')


class PhaseChange559GuardrailsTest(unittest.TestCase):
    """Unit tests covering all four `#559` implementation guardrails."""

    def test_guardrail1_all_global_attention_rebuilds_layer_types_and_guards_rope(self):
        cfg = types.SimpleNamespace(
            num_hidden_layers=7,
            global_attn_every_n_layers=3,
            local_rope_theta=160000.0,
            global_rope_theta=160000.0,
            layer_types=None,
        )
        lt = etrain.apply_attention_config(cfg, 1)
        self.assertEqual(cfg.global_attn_every_n_layers, 1)
        self.assertEqual(lt, ['full_attention'] * 7)
        self.assertEqual(cfg.layer_types, ['full_attention'] * 7)

        # Mismatched local/global RoPE theta must fail loudly when enabling all-global attention.
        bad_rope = types.SimpleNamespace(
            num_hidden_layers=7,
            global_attn_every_n_layers=3,
            local_rope_theta=10000.0,
            global_rope_theta=160000.0,
        )
        with self.assertRaises(ValueError):
            etrain.apply_attention_config(bad_rope, 1)

        # verify_attention_config must catch a planted sliding-window layer under n=1.
        good_model = types.SimpleNamespace(
            config=cfg,
            model=types.SimpleNamespace(
                layers=[types.SimpleNamespace(attn=types.SimpleNamespace(local_attention=(-1, -1))) for _ in range(7)]
            ),
        )
        etrain.verify_attention_config(good_model, 1)
        bad_layers = [types.SimpleNamespace(attn=types.SimpleNamespace(local_attention=(-1, -1))) for _ in range(7)]
        bad_layers[2].attn.local_attention = (64, 64)
        bad_model = types.SimpleNamespace(config=cfg, model=types.SimpleNamespace(layers=bad_layers))
        with self.assertRaises(RuntimeError):
            etrain.verify_attention_config(bad_model, 1)

    def test_guardrail2_wsd_cli_patience_zero_val_unweighted_ce_and_cooldown_branch(self):
        args = etrain.build_arg_parser().parse_args([
            '--table', 'dummy.npz',
            '--out-dir', 'out',
            '--epochs', '120',
            '--lr-schedule', 'wsd_sqrt',
            '--peak-lr', '3e-4',
            '--min-lr', '0.0',
            '--warmup-steps', '0',
            '--adam-beta2', '0.99',
            '--patience', '0',
            '--best-metric', 'val_unweighted_ce',
            '--global-attn-every-n-layers', '1',
            '--mask-mix', '0.5,0.2,0.3',
            '--loss-weighting', 'uniform',
            '--matched-epochs', '1,10,20,30',
        ])
        parsed = etrain.config_from_args(args)
        self.assertEqual(parsed.epochs, 120)
        self.assertEqual(parsed.lr_schedule, 'wsd_sqrt')
        self.assertEqual(parsed.min_lr, 0.0)
        self.assertEqual(parsed.warmup_steps, 0)
        self.assertAlmostEqual(parsed.adam_beta2, 0.99)
        self.assertEqual(parsed.patience, 0)
        self.assertEqual(parsed.best_metric, 'val_unweighted_ce')
        self.assertEqual(parsed.global_attn_every_n_layers, 1)
        self.assertEqual(parsed.mask_mix, (0.5, 0.2, 0.3))
        self.assertEqual(parsed.loss_weighting, 'uniform')
        self.assertEqual(parsed.matched_epochs, (1, 10, 20, 30))

        # Test patience=0 does not early-stop AND best_metric='val_unweighted_ce' selects best checkpoint.
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        train_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        train_w = np.linspace(0.2, 0.7, 4, dtype=np.float32)
        dataset = {'sha256': 'test-sha', 'train_x': train_x, 'train_w': train_w, 'val_x': train_x[:2], 'val_w': train_w[:2]}

        with tempfile.TemporaryDirectory() as tmp:
            trunk_dir = Path(tmp) / 'trunk'
            trunk_cfg = etrain.TrainConfig(
                scale='17m',
                init_mode='random',
                out_dir=str(trunk_dir),
                run_name='phase_trunk',
                epochs=2,
                global_batch=4,
                micro_batch=4,
                val_batch=2,
                peak_lr=3e-4,
                min_lr=3e-4,
                lr_schedule='wsd_constant',
                warmup_steps=1,
                adam_beta2=0.98,
                patience=0,
                best_metric='val_unweighted_ce',
                global_attn_every_n_layers=1,
                mask_mix=(0.5, 0.2, 0.3),
                loss_weighting='uniform',
                constraint_probe_teams=2,
                device='cpu',
                legality_teams=2,
                legality_steps=4,
                legality_batch=2,
                matched_epochs=(1, 2),
                val_strata_t=(0.0625, 0.9375),
                smoke=True,
            )
            # Diverging val_loss (ep0: 1.0, ep1: 2.0, ep2: 3.0) vs improving val_unweighted_ce (ep0: 5.0, ep1: 3.0, ep2: 4.0)
            fake_vals = iter([
                {'loss': 1.0, 'unweighted_ce': 5.0, 'value_ce': 5.0, 'pad_ce': 1.0, 'value_weighted_loss': 0.8,
                 'pad_weighted_loss': 0.2, 'by_stratum': {}, 'by_t_band_field_value_ce': {'high_t': {'item': 4.0, 'statPoints': 3.5}},
                 'high_t_item_value_ce': 4.0, 'high_t_statPoints_value_ce': 3.5},
                {'loss': 2.0, 'unweighted_ce': 3.0, 'value_ce': 3.0, 'pad_ce': 0.5, 'value_weighted_loss': 1.8,
                 'pad_weighted_loss': 0.2, 'by_stratum': {}, 'by_t_band_field_value_ce': {'high_t': {'item': 2.5, 'statPoints': 2.0}},
                 'high_t_item_value_ce': 2.5, 'high_t_statPoints_value_ce': 2.0},
                {'loss': 3.0, 'unweighted_ce': 4.0, 'value_ce': 4.0, 'pad_ce': 0.6, 'value_weighted_loss': 2.8,
                 'pad_weighted_loss': 0.2, 'by_stratum': {}, 'by_t_band_field_value_ce': {'high_t': {'item': 3.0, 'statPoints': 2.5}},
                 'high_t_item_value_ce': 3.0, 'high_t_statPoints_value_ce': 2.5},
            ])
            m_trunk = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            m_trunk.config = types.SimpleNamespace(global_attn_every_n_layers=1, layer_types=['full_attention'] * 7)
            with mock.patch.object(etrain, 'evaluate_deterministic_val', side_effect=lambda *_a, **_k: next(fake_vals)):
                rec = etrain.train_ettin_mdlm(
                    trunk_cfg, model=m_trunk, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
                )
            self.assertEqual(rec['stopped_epoch'], 2)
            self.assertEqual(rec['stop_reason'], 'epoch_cap')
            self.assertEqual(rec['best_epoch'], 1)
            self.assertEqual(rec['best_metric'], 'val_unweighted_ce')
            self.assertAlmostEqual(rec['best_metric_value'], 3.0)
            self.assertAlmostEqual(rec['best_val_loss'], 2.0)

            ckpt = etrain.ckpt_io.load_checkpoint(trunk_dir / 'phase_trunk.pt', trusted_objects=True, map_location='cpu')
            self.assertEqual(ckpt['global_attn_every_n_layers'], 1)
            self.assertEqual(ckpt['layer_types'], ['full_attention'] * 7)

            # Branch cooldown with wsd_sqrt + adam_beta2=0.99 from saved trunk checkpoint
            cd_dir = Path(tmp) / 'cooldown'
            cd_cfg = etrain.TrainConfig(
                scale='17m',
                init_mode='random',
                out_dir=str(cd_dir),
                run_name='phase_cd',
                epochs=1,
                global_batch=4,
                micro_batch=4,
                val_batch=2,
                peak_lr=3e-4,
                min_lr=0.0,
                lr_schedule='wsd_sqrt',
                warmup_steps=0,
                adam_beta2=0.99,
                patience=0,
                best_metric='val_unweighted_ce',
                global_attn_every_n_layers=1,
                mask_mix=(0.5, 0.2, 0.3),
                loss_weighting='uniform',
                init_from_checkpoint=str(trunk_dir / 'phase_trunk.pt'),
                constraint_probe_teams=2,
                device='cpu',
                legality_teams=2,
                legality_steps=4,
                legality_batch=2,
                matched_epochs=(1,),
                val_strata_t=(0.0625, 0.9375),
                smoke=True,
            )
            m_cd = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            m_cd.config = types.SimpleNamespace(global_attn_every_n_layers=1, layer_types=['full_attention'] * 7)
            # Zero out m_cd before loading so we prove init_from_checkpoint actually copied trunk weights.
            with torch.no_grad():
                for p in m_cd.parameters():
                    p.zero_()
            first_key = next(iter(ckpt['model_state_dict']))
            expected_w = ckpt['model_state_dict'][first_key].clone()
            loaded_cd, _ = etrain._build_or_load_model(cd_cfg, m_cd)
            self.assertTrue(torch.allclose(loaded_cd.state_dict()[first_key].detach().cpu(), expected_w))
            with torch.no_grad():
                for p in m_cd.parameters():
                    p.zero_()
            cd_rec = etrain.train_ettin_mdlm(
                cd_cfg, model=m_cd, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(cd_rec['stopped_epoch'], 1)
            self.assertFalse(torch.allclose(m_cd.state_dict()[first_key].detach().cpu(), torch.zeros_like(expected_w)))
            self.assertIn('high_t_item_value_ce', cd_rec['curves'][-1])
            self.assertIn('high_t_statPoints_value_ce', cd_rec['curves'][-1])
            self.assertIn('constraint_probe', cd_rec['curves'][-1])

    def test_init_from_checkpoint_inherits_and_guards_attention_mismatch(self):
        tok = FakeEttinTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / 'allglobal.pt'
            m_src = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            m_src.config = types.SimpleNamespace(global_attn_every_n_layers=1, layer_types=['full_attention'] * 7)
            payload = etrain._ema_checkpoint_payload(
                m_src,
                etrain.TrainConfig(scale='17m', global_attn_every_n_layers=1),
                edata.ETTIN_SCALES['17m'],
                epoch=5,
                step=10,
                best_val_loss=0.4,
            )
            etrain._atomic_save_torch(ckpt_path, payload)

            # 1. Omitting --global-attn-every-n-layers inherits n=1 when building from checkpoint.
            seen_attn: list[int | None] = []

            def _fake_build(_scale, *, init_mode, seed, grad_checkpointing, global_attn_every_n_layers):
                _ = (init_mode, seed, grad_checkpointing)
                seen_attn.append(global_attn_every_n_layers)
                m = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
                m.config = types.SimpleNamespace(
                    global_attn_every_n_layers=global_attn_every_n_layers,
                    layer_types=['full_attention'] * 7 if global_attn_every_n_layers == 1 else ['full_attention', 'sliding_attention'] * 3 + ['full_attention'],
                )
                return m

            cd_omit_cfg = etrain.TrainConfig(scale='17m', init_from_checkpoint=str(ckpt_path))
            with mock.patch.object(etrain, 'build_ettin_model', side_effect=_fake_build):
                _, eff_cfg = etrain._build_or_load_model(cd_omit_cfg, None)
            self.assertEqual(seen_attn, [1])
            self.assertEqual(eff_cfg.global_attn_every_n_layers, 1)

            # 2. Passing a pre-built default n=3 model against an n=1 checkpoint must fail loudly.
            m_bad = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            m_bad.config = types.SimpleNamespace(
                global_attn_every_n_layers=3,
                layer_types=['full_attention', 'sliding_attention', 'sliding_attention', 'full_attention', 'sliding_attention', 'sliding_attention', 'full_attention'],
            )
            with self.assertRaises(ValueError):
                etrain._build_or_load_model(cd_omit_cfg, m_bad)

    def test_resume_provenance_legacy_defaults_and_wsd_constant_extension(self):
        spec = edata.ETTIN_SCALES['17m']
        # Legacy pre-#559 provenance (missing the 6 new #559 keys) must resume cleanly with default config.
        default_cfg = etrain.TrainConfig(scale='17m', epochs=80)
        cur_default = etrain._resume_provenance(default_cfg, spec, 'sha-legacy')
        legacy_saved = {
            k: v for k, v in cur_default.items()
            if k not in etrain._LEGACY_PROVENANCE_DEFAULTS
        }
        etrain._verify_resume_provenance(legacy_saved, cur_default, Path('legacy_resume.pt'))

        # Non-default #559 flag against legacy checkpoint must still fail loudly.
        cur_phase = etrain._resume_provenance(
            etrain.TrainConfig(scale='17m', epochs=80, loss_weighting='uniform'), spec, 'sha-legacy'
        )
        with self.assertRaises(ValueError):
            etrain._verify_resume_provenance(legacy_saved, cur_phase, Path('legacy_resume.pt'))

        # wsd_constant permits extending epochs on resume (80 -> 100), forbids shrinking (80 -> 60).
        wsd_80 = etrain._resume_provenance(
            etrain.TrainConfig(scale='17m', epochs=80, lr_schedule='wsd_constant', min_lr=3e-4), spec, 'sha-wsd'
        )
        wsd_100 = etrain._resume_provenance(
            etrain.TrainConfig(scale='17m', epochs=100, lr_schedule='wsd_constant', min_lr=3e-4), spec, 'sha-wsd'
        )
        wsd_60 = etrain._resume_provenance(
            etrain.TrainConfig(scale='17m', epochs=60, lr_schedule='wsd_constant', min_lr=3e-4), spec, 'sha-wsd'
        )
        etrain._verify_resume_provenance(wsd_80, wsd_100, Path('wsd_resume.pt'))
        with self.assertRaises(ValueError):
            etrain._verify_resume_provenance(wsd_80, wsd_60, Path('wsd_resume.pt'))

        # gidd_cosine must still reject changing epochs (80 -> 100) because the cosine horizon changes.
        cos_100 = etrain._resume_provenance(etrain.TrainConfig(scale='17m', epochs=100), spec, 'sha-legacy')
        with self.assertRaises(ValueError):
            etrain._verify_resume_provenance(cur_default, cos_100, Path('cos_resume.pt'))

    def test_mask_mix_list_rng_parity_and_50_20_30_marginal_rate(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        g1 = torch.Generator().manual_seed(99)
        g2 = torch.Generator().manual_seed(99)
        u_tuple = etrain._sample_mixed_u_mask(
            16, batcher.seq_len, device=torch.device('cpu'), generator=g1,
            mask_mix=(0.0, 0.0, 1.0), semantic_group_ids=None, mon_group_ids=None,
        )
        u_list = etrain._sample_mixed_u_mask(
            16, batcher.seq_len, device=torch.device('cpu'), generator=g2,
            mask_mix=[0.0, 0.0, 1.0], semantic_group_ids=None, mon_group_ids=None,
        )
        self.assertTrue(torch.equal(u_tuple, u_list))

        sem = torch.from_numpy(batcher.semantic_group_ids)
        mon = torch.from_numpy(batcher.mon_group_ids)
        u_mix = etrain._sample_mixed_u_mask(
            4000, batcher.seq_len, device=torch.device('cpu'), generator=torch.Generator().manual_seed(123),
            mask_mix=(0.5, 0.2, 0.3), semantic_group_ids=sem, mon_group_ids=mon,
        )
        slot_mask = torch.from_numpy(batcher.slot_mask)
        emp_rates = (u_mix[:, slot_mask] < 0.35).float().mean(dim=0)
        self.assertAlmostEqual(float(emp_rates.mean().item()), 0.35, delta=0.015)
        self.assertLess(float((emp_rates - 0.35).abs().max().item()), 0.03)

    def test_stat_points_convolution_matches_bruteforce_non_point_mass(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        row = _synthetic_row(vocab, offset=0)
        # Set HP=20, Atk=10, Def=5 -> visible sum = 35 -> remaining budget = 31 for (SpA, SpD, Spe)
        for s in range(6):
            base = 48 + s * 6
            row[base : base + 3] = [21, 11, 6]  # 1-based tokens -> values 20, 10, 5
        batch, _, _ = batcher.assemble(row[None, :], np.array([0.5], dtype=np.float32))
        int_ids = batcher._tables['statPoints.SpA'][1:34, 0]

        # Build a non-point-mass categorical distribution over 0..32 (plus off-integer leakage mass).
        logits_row = torch.full((2048,), -30.0)
        support_vals = {0: 0.0, 5: 0.5, 10: 1.0, 15: 0.8, 25: 0.3, 32: -0.2}
        for v, lv in support_vals.items():
            logits_row[int(int_ids[v])] = lv
        logits_row[7] = 0.2  # non-integer token mass
        probs_full = torch.softmax(logits_row, dim=-1)
        p_int = probs_full[torch.as_tensor(int_ids, dtype=torch.long)].numpy()

        # Brute-force exact P(a + b + c <= 31) over 33^3 triples
        brute_legal = 0.0
        for a in range(33):
            for b in range(33):
                for c in range(33):
                    if a + b + c <= 31:
                        brute_legal += float(p_int[a] * p_int[b] * p_int[c])
        brute_valid = float(p_int.sum() ** 3)

        class _ConstDistModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None):
                _ = attention_mask
                b, seq_len = input_ids.shape
                return types.SimpleNamespace(logits=logits_row.view(1, 1, -1).expand(b, seq_len, -1).clone())

        out = etrain._stat_points_3masked_probe(
            _ConstDistModel(),
            batcher,
            batch.input_ids,
            row[None, :],
            device=torch.device('cpu'),
            batch_size=4,
            use_amp_bf16=False,
        )
        self.assertAlmostEqual(out['stat_points_legal_mass'], brute_legal, places=5)
        self.assertAlmostEqual(out['stat_points_valid_int_mass'], brute_valid, places=5)
        self.assertAlmostEqual(out['stat_points_legal_given_valid'], brute_legal / brute_valid, places=5)

    def test_guardrail3_54_semantic_groups_6_mon_groups_mask_mix_and_uniform_weight(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        self.assertEqual(batcher.num_semantic_groups, 54)
        self.assertEqual(batcher.num_mon_groups, 6)
        self.assertTrue((batcher.semantic_group_ids[~batcher.slot_mask] == -1).all())
        self.assertTrue((batcher.mon_group_ids[~batcher.slot_mask] == -1).all())

        # Verify all 6 statPoints of each Pokémon share one semantic group ID (s * 9 + 8).
        for s in range(6):
            sp_groups = {
                int(batcher.semantic_group_ids[batcher._slot_lookup[f'team[{s}].statPoints.{st}'].first_token])
                for st in ('HP', 'Atk', 'Def', 'SpA', 'SpD', 'Spe')
            }
            self.assertEqual(sp_groups, {s * 9 + 8})
            mon_slot_positions = [
                p for sl in batcher.slots if sl.path.startswith(f'team[{s}].') for p in range(sl.first_token, sl.first_token + sl.length)
            ]
            self.assertEqual(set(batcher.mon_group_ids[mon_slot_positions].tolist()), {s})

        sem_t = torch.from_numpy(batcher.semantic_group_ids)
        mon_t = torch.from_numpy(batcher.mon_group_ids)
        gen = torch.Generator().manual_seed(42)

        # 100% field-span mode: all tokens in the same semantic group share identical u values.
        u_field = etrain._sample_mixed_u_mask(
            8, batcher.seq_len, device=torch.device('cpu'), generator=gen,
            mask_mix=(1.0, 0.0, 0.0), semantic_group_ids=sem_t, mon_group_ids=mon_t,
        )
        for g in range(54):
            pos = np.flatnonzero(batcher.semantic_group_ids == g)
            self.assertTrue(torch.allclose(u_field[:, pos], u_field[:, pos[:1]].expand(-1, len(pos))))

        # 100% whole-Pokémon mode: all tokens in the same Pokémon share identical u values, and P(all 6 masked) ~ 1/7.
        u_mon = etrain._sample_mixed_u_mask(
            2000, batcher.seq_len, device=torch.device('cpu'), generator=gen,
            mask_mix=(0.0, 1.0, 0.0), semantic_group_ids=sem_t, mon_group_ids=mon_t,
        )
        for s in range(6):
            pos = np.flatnonzero(batcher.mon_group_ids == s)
            self.assertTrue(torch.allclose(u_mon[:8, pos], u_mon[:8, pos[:1]].expand(-1, len(pos))))
        t_rand = etrain.antithetic_t(2000, torch.device('cpu'), gen)
        all_blank_rate = float(((u_mon[:, batcher.slot_indices] < t_rand.unsqueeze(1)).all(dim=1)).float().mean().item())
        self.assertGreater(all_blank_rate, 0.11)
        self.assertLess(all_blank_rate, 0.18)

        # Uniform weighting w(t) = 2.0 / eligible_count matches exact formula.
        torch.manual_seed(5)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        etrain.clear_embedding_padding_idx(model)
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 4, dtype=np.float32)
        batch, _, _ = batcher.assemble(rows_x, rows_w)
        t_vec = torch.tensor([0.2, 0.4, 0.6, 0.8])
        u_fixed = torch.rand(batch.input_ids.shape, generator=torch.Generator().manual_seed(11))
        out_unif = etrain.ettin_mdlm_loss(
            model, batch, mask_id=batcher.mask_id, t_values=t_vec, u_mask=u_fixed, loss_weighting='uniform'
        )
        out_inv = etrain.ettin_mdlm_loss(
            model, batch, mask_id=batcher.mask_id, t_values=t_vec, u_mask=u_fixed, loss_weighting='inv_t'
        )
        expected_unif = 2.0 * out_unif.unweighted_ce_sum / float(out_unif.eligible_count)
        self.assertAlmostEqual(float(out_unif.loss.item()), expected_unif, places=5)
        self.assertGreater(abs(float(out_unif.loss.item()) - float(out_inv.loss.item())), 1e-2)

    def test_guardrail4_t_band_field_ce_and_constraint_mass_probes_exact(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        val_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        val_w = np.linspace(0.2, 0.8, 4, dtype=np.float32)

        torch.manual_seed(6)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        val_m = etrain.evaluate_deterministic_val(
            model, batcher, val_x, val_w, device=torch.device('cpu'), batch_size=2, strata_t=(0.0625, 0.8125, 0.9375)
        )
        self.assertIn('by_t_band_field_value_ce', val_m)
        self.assertIn('low_t', val_m['by_t_band_field_value_ce'])
        self.assertIn('high_t', val_m['by_t_band_field_value_ce'])
        self.assertIsNotNone(val_m['high_t_item_value_ce'])
        self.assertIsNotNone(val_m['high_t_statPoints_value_ce'])

        # Deterministic planted-logit model verifying exact Stat Points sum <= 66 and duplicate-item mass math.
        class PlantedProbeModel(nn.Module):
            def __init__(self, target_sp_val: int, target_item_npz_id: int) -> None:
                super().__init__()
                self.target_sp_val = target_sp_val
                self.target_item_npz_id = target_item_npz_id

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                logits = torch.full((b, seq_len, 2048), -30.0)
                for s in range(6):
                    for st in ('SpA', 'SpD', 'Spe'):
                        pos = batcher._slot_lookup[f'team[{s}].statPoints.{st}'].first_token
                        tid = int(batcher._tables[f'statPoints.{st}'][self.target_sp_val + 1, 0])
                        logits[:, pos, tid] = 30.0
                    item_span = batcher._slot_lookup[f'team[{s}].item']
                    item_toks = batcher._tables['item'][self.target_item_npz_id]
                    for off, tid in enumerate(item_toks):
                        logits[:, item_span.first_token + off, int(tid)] = 30.0
                return types.SimpleNamespace(logits=logits)

        # Every synthetic row has HP=10, Atk=10, Def=10 -> vis_sum=30 -> remaining budget = 36.
        # Case A: predict SpA=SpD=Spe=12 (sum=36 <= 36 -> legal_mass == 1.0) and a visible teammate's item.
        rng_check = np.random.default_rng(20261203)
        _, probe_x, _ = batcher.assemble(val_x[:2], val_w[:2], shuffle_slots=True, rng=rng_check)
        vis_item_row0 = int(probe_x[0, 0 * 8 + 2])
        all_vis_items = {int(probe_x[i, s * 8 + 2]) for i in range(2) for s in (0, 1, 2)}
        unused_item = next(idx for idx in range(1, len(vocab.itos['item'])) if idx not in all_vis_items)

        legal_model = PlantedProbeModel(target_sp_val=12, target_item_npz_id=unused_item)
        p_legal = etrain.evaluate_constraint_mass_probes(
            legal_model, batcher, val_x[:2], val_w[:2], device=torch.device('cpu'), max_teams=2
        )
        self.assertAlmostEqual(p_legal['stat_points_legal_mass'], 1.0, places=4)
        self.assertAlmostEqual(p_legal['stat_points_legal_given_valid'], 1.0, places=4)
        self.assertAlmostEqual(p_legal['dup_item_forbidden_mass'], 0.0, places=4)
        self.assertAlmostEqual(p_legal['dup_item_forbidden_valid_share'], 0.0, places=4)

        # Case B: predict SpA=SpD=Spe=13 (sum=39 > 36 -> legal_mass == 0.0) and row 0's visible item (dup share == 1.0 on row 0).
        illegal_model = PlantedProbeModel(target_sp_val=13, target_item_npz_id=vis_item_row0)
        p_illegal = etrain.evaluate_constraint_mass_probes(
            illegal_model, batcher, val_x[:1], val_w[:1], device=torch.device('cpu'), max_teams=1
        )
        self.assertAlmostEqual(p_illegal['stat_points_legal_mass'], 0.0, places=4)
        self.assertAlmostEqual(p_illegal['stat_points_valid_int_mass'], 1.0, places=4)
        self.assertAlmostEqual(p_illegal['dup_item_forbidden_mass'], 1.0, places=4)
        self.assertAlmostEqual(p_illegal['dup_item_forbidden_valid_share'], 1.0, places=4)

        # Verify W&B probe scalar flattening.
        flat_probe = etrain._wandb_probe_scalars({
            'val_by_t_band_field_value_ce': val_m['by_t_band_field_value_ce'],
            'constraint_probe': p_legal,
        })
        self.assertIn('probe/high_t_item_value_ce', flat_probe)
        self.assertIn('probe/high_t_statPoints_value_ce', flat_probe)
        self.assertIn('probe/stat_points_legal_mass', flat_probe)
        self.assertIn('probe/dup_item_forbidden_valid_share', flat_probe)


class LrSweepControlsTest(unittest.TestCase):
    """Tests for #547: scheduled stop on an 80-epoch cosine horizon, non-finite stop, and control-curve guard."""

    def _tiny_dataset(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        train_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        train_w = np.linspace(0.2, 0.7, 4, dtype=np.float32)
        dataset = {
            'sha256': 'test-sha',
            'train_x': train_x,
            'train_w': train_w,
            'val_x': train_x[:2],
            'val_w': train_w[:2],
        }
        return tok, dataset

    def test_stop_after_epoch_preserves_full_cosine_schedule_and_resumes_cleanly(self):
        import lr_schedule84 as lr_sched

        with self.assertRaises(ValueError):
            etrain.TrainConfig(epochs=10, stop_after_epoch=0)
        with self.assertRaises(ValueError):
            etrain.TrainConfig(epochs=10, stop_after_epoch=11)

        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_screen = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                run_name='lr5e4_screen', reader_name='Peak 5e-4, floor 5e-5 (lr5e4_screen)',
                epochs=10, stop_after_epoch=2, global_batch=2, micro_batch=2, val_batch=2,
                peak_lr=5e-4, min_lr=5e-5, warmup_steps=1, patience=10, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,),
                matched_epochs=(1, 2, 4), resume=True,
            )
            m1 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec1 = etrain.train_ettin_mdlm(cfg_screen, model=m1, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec1['stop_reason'], 'scheduled_stop')
            self.assertEqual(rec1['stopped_epoch'], 2)
            self.assertEqual(rec1['reader_name'], 'Peak 5e-4, floor 5e-5 (lr5e4_screen)')
            self.assertEqual(len(rec1['curves']), 3)  # epochs 0, 1, 2

            # LR at step 3 (last step of epoch 2, 2 steps/epoch) must follow the 10-epoch (20-step) cosine schedule, NOT 2-epoch (4-step)
            expected_10ep = lr_sched.make_lr_at('gidd_cosine', peak_lr=5e-4, total_steps=20, warmup_steps=1, min_lr=5e-5)(3)
            wrong_2ep = lr_sched.make_lr_at('gidd_cosine', peak_lr=5e-4, total_steps=4, warmup_steps=1, min_lr=5e-5)(3)
            self.assertAlmostEqual(rec1['curves'][-1]['learning_rate'], expected_10ep, places=9)
            self.assertNotAlmostEqual(rec1['curves'][-1]['learning_rate'], wrong_2ep, places=6)

            # Seamless continuation to epoch 4 with the same provenance (only stop_after_epoch changed)
            cfg_cont = etrain.TrainConfig(**{**etrain.asdict(cfg_screen), 'stop_after_epoch': 4})
            m2 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec2 = etrain.train_ettin_mdlm(cfg_cont, model=m2, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec2['stop_reason'], 'scheduled_stop')
            self.assertEqual(rec2['stopped_epoch'], 4)
            self.assertEqual(len(rec2['curves']), 5)  # epochs 0..4

    def test_control_curve_guard_ignores_epochs_up_to_5_resets_and_stops_on_3_consecutive_worse(self):
        ctrl = {e: 0.30 for e in range(1, 12)}
        guard = etrain.ControlCurveGuard(ctrl, after_epoch=5, patience=3)
        # Epochs 1..5 worse than control must NOT advance streak
        for ep in range(1, 6):
            _, should_stop = guard.observe(ep, 0.50)
            self.assertFalse(should_stop)
            self.assertEqual(guard.consecutive_worse, 0)
        # Epochs 6, 7 worse, epoch 8 beats/matches -> resets streak
        self.assertEqual(guard.observe(6, 0.31), (0.30, False))
        self.assertEqual(guard.observe(7, 0.32), (0.30, False))
        self.assertEqual(guard.consecutive_worse, 2)
        self.assertEqual(guard.observe(8, 0.30), (0.30, False))
        self.assertEqual(guard.consecutive_worse, 0)
        # Epochs 9, 10, 11 strictly worse -> triggers on 11 (and survives state_dict round-trip)
        self.assertEqual(guard.observe(9, 0.31), (0.30, False))
        state = guard.state_dict()
        guard2 = etrain.ControlCurveGuard(ctrl, after_epoch=5, patience=3)
        guard2.load_state_dict(state)
        self.assertEqual(guard2.observe(10, 0.32), (0.30, False))
        self.assertEqual(guard2.observe(11, 0.33), (0.30, True))

    def test_trainer_stops_early_on_worse_than_control_and_non_finite_loss(self):
        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            ctrl_path = Path(tmp) / 'ctrl.json'
            # Control val_loss = 0.01 everywhere -> tiny untrained model (~12.0) is worse every epoch
            ctrl_path.write_text(json.dumps({
                'config': {'val_shuffle_slots': True, 'shuffle_moves': True},
                'curves': [{'epoch': e, 'val_loss': 0.01} for e in range(1, 15)],
            }))
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=str(Path(tmp) / 'run_ctrl'),
                run_name='worse_arm', epochs=12, stop_after_epoch=10, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=5e-4, min_lr=5e-5, warmup_steps=1, patience=20, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,),
                matched_epochs=(1,), control_curve_path=str(ctrl_path),
                worse_than_control_after_epoch=2, worse_than_control_patience=3, resume=True,
            )
            m = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec = etrain.train_ettin_mdlm(cfg, model=m, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            # Epochs 1, 2 ignored (<= 2); epochs 3, 4, 5 worse -> stops at epoch 5
            self.assertEqual(rec['stop_reason'], 'worse_than_control')
            self.assertEqual(rec['stopped_epoch'], 5)
            self.assertEqual(rec['curves'][-1]['worse_than_control_streak'], 3)
            self.assertAlmostEqual(rec['curves'][-1]['control_val_loss'], 0.01)

            # Re-running with resume=True must stay stopped (not advance to epoch 6)
            m_again = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec_again = etrain.train_ettin_mdlm(cfg, model=m_again, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec_again['stop_reason'], 'worse_than_control')
            self.assertEqual(rec_again['stopped_epoch'], 5)

            # Non-finite training loss stops immediately without corrupting best checkpoint or JSON
            cfg_nan = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=str(Path(tmp) / 'run_nan'),
                run_name='nan_arm', epochs=5, stop_after_epoch=3, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=1e-3, min_lr=1e-4, warmup_steps=1, patience=5, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,), matched_epochs=(1,),
            )
            m_nan = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            nan_out = etrain.EttinLossOutput(
                loss=torch.tensor(float('nan'), requires_grad=True),
                weighted_nll_sum=float('nan'), eligible_count=4, masked_count=2,
                unweighted_ce_sum=float('nan'), value_ce_sum=float('nan'), value_masked_count=1,
                value_weighted_nll_sum=float('nan'), pad_ce_sum=float('nan'), pad_masked_count=1,
                pad_weighted_nll_sum=float('nan'),
            )
            real_loss = etrain.ettin_mdlm_loss
            calls = {'n': 0}

            def _flaky_loss(*args, **kwargs):
                calls['n'] += 1
                # Epoch 0 val uses 1 call; first training step is call 2 -> return NaN
                if calls['n'] >= 2:
                    return nan_out
                return real_loss(*args, **kwargs)

            with mock.patch.object(etrain, 'ettin_mdlm_loss', side_effect=_flaky_loss):
                rec_nan = etrain.train_ettin_mdlm(cfg_nan, model=m_nan, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec_nan['stop_reason'], 'non_finite_loss')
            self.assertEqual(rec_nan['stopped_epoch'], 1)
            self.assertEqual(rec_nan['best_epoch'], 0)
            # Authoritative JSON must contain valid strict JSON (no literal NaN)
            raw_txt = (Path(tmp) / 'run_nan' / 'nan_arm.json').read_text()
            self.assertNotIn('NaN', raw_txt)
            json.loads(raw_txt)

    def test_bundled_control_curve_matches_issue_547_thresholds(self):
        ctrl_path = Path(__file__).resolve().parents[1] / 'data/ettin_17m_control_curve.json'
        losses = etrain.load_control_val_losses(ctrl_path, expected_val_ordering=(False, False))
        self.assertAlmostEqual(losses[20], 0.306925, places=5)
        self.assertAlmostEqual(losses[30], 0.300631, places=5)
        self.assertIn(80, losses)
        # Comparing shuffled validation against the unshuffled #504 control curve must be refused.
        with self.assertRaises(ValueError):
            etrain.load_control_val_losses(ctrl_path, expected_val_ordering=(True, True))

    def test_continued_run_crash_recovery_overwrites_stale_final_checkpoint(self):
        import checkpoints as ckpt_io

        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cfg1 = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=str(out_dir),
                run_name='cont_crash', epochs=6, stop_after_epoch=1, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=5e-4, min_lr=5e-5, warmup_steps=1, patience=10, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,),
                matched_epochs=(1,), resume=True,
            )
            m1 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            etrain.train_ettin_mdlm(cfg1, model=m1, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            # Save the epoch-1 _final.pt bytes, then continue to epoch 2 and restore stale epoch-1 _final.pt
            stale_final_bytes = (out_dir / 'cont_crash_final.pt').read_bytes()
            cfg2 = etrain.TrainConfig(**{**etrain.asdict(cfg1), 'stop_after_epoch': 2})
            m2 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            etrain.train_ettin_mdlm(cfg2, model=m2, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            (out_dir / 'cont_crash_final.pt').write_bytes(stale_final_bytes)
            stale_json = json.loads((out_dir / 'cont_crash.json').read_text())
            stale_json['stop_reason'] = 'running'
            (out_dir / 'cont_crash.json').write_text(json.dumps(stale_json))

            m3 = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec = etrain.train_ettin_mdlm(cfg2, model=m3, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec['stop_reason'], 'scheduled_stop')
            repaired_ck = ckpt_io.load_checkpoint(out_dir / 'cont_crash_final.pt', trusted_objects=True, map_location='cpu')
            self.assertEqual(int(repaired_ck['epoch']), 2)

    def test_non_finite_validation_loss_still_logs_legality_to_wandb(self):
        tok, dataset = self._tiny_dataset()
        logged_entries: list[dict[str, Any]] = []
        fake_tracker = types.SimpleNamespace(
            run=None,
            metadata=lambda: None,
            log_epoch=lambda entry, **_kw: logged_entries.append(dict(entry)),
            log_summary=lambda *_a, **_kw: None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                run_name='nan_val_arm', epochs=3, stop_after_epoch=2, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=5e-4, min_lr=5e-5, warmup_steps=1, patience=5, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,), matched_epochs=(1,),
            )
            m = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            real_eval = etrain.evaluate_deterministic_val
            eval_calls = {'n': 0}

            def _nan_on_ep1(*args, **kwargs):
                eval_calls['n'] += 1
                res = real_eval(*args, **kwargs)
                if eval_calls['n'] == 2:
                    res['loss'] = float('nan')
                return res

            with mock.patch.object(etrain, 'evaluate_deterministic_val', side_effect=_nan_on_ep1):
                rec = etrain.train_ettin_mdlm(
                    cfg, model=m, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None, tracker=fake_tracker,
                )
            self.assertEqual(rec['stop_reason'], 'non_finite_loss')
            # Epoch 0 AND non-finite Epoch 1 (with rule_shares) must both be logged to W&B
            self.assertEqual([e['epoch'] for e in logged_entries], [0, 1])
            self.assertIn('rule_shares', logged_entries[1])


class TestEttinDiversityAndNovelLineupValidation(unittest.TestCase):
    def _make_verdict(self, species, *, legal, dup_species=False, bad_species=False):
        team = [{'species': sp} for sp in species] if species is not None else None
        rules = {r: False for r in esample.ipg.RULES}
        rules['does not parse as a team'] = team is None
        rules['species used more than once'] = dup_species
        rules['not a Reg M-B species'] = bad_species
        return {
            'reads_as_team': team is not None,
            'legal': legal,
            'team': team,
            'rules': rules,
            'showdown_errors': [] if legal else ['err'],
            'reasons': [] if legal else ['err'],
            'copied_train': False,
        }

    def test_canonical_lineup_helpers_ignore_slot_order_and_match_team_keys(self):
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(6)], axis=0)
        lineups_npz = edata.canonical_lineups_from_npz(rows, vocab)
        team_keys = edata.canonical_team_keys_from_npz(rows, vocab)
        derived = esample._lineups_from_team_keys(team_keys)
        self.assertEqual(lineups_npz, derived)
        row0 = rows[0]
        team0 = edata.decode_team_84(row0, vocab)
        lu0 = edata.canonical_lineup_from_team(team0)
        lu0_rev = edata.canonical_lineup_from_team(list(reversed(team0)))
        self.assertEqual(lu0, lu0_rev)
        self.assertIn(lu0, lineups_npz)
        self.assertEqual(edata.canonical_lineups_from_npz(rows[:0], vocab), set())

    def test_summarize_diversity_and_novelty_excludes_invalid_and_duplicate_species_from_novelty(self):
        train_lu = ('a', 'b', 'c', 'd', 'e', 'f')
        verdicts = [
            # 1: legal, copied training line-up
            self._make_verdict(['a', 'b', 'c', 'd', 'e', 'f'], legal=True),
            # 2: legal, novel line-up 1
            self._make_verdict(['g', 'h', 'i', 'j', 'k', 'l'], legal=True),
            # 3: legal, duplicate of novel line-up 1 (tests distinct vs count)
            self._make_verdict(['l', 'k', 'j', 'i', 'h', 'g'], legal=True),
            # 4: illegal (e.g. bad item) but 6 distinct valid species, novel line-up 2
            self._make_verdict(['m', 'n', 'o', 'p', 'q', 'r'], legal=False),
            # 5: illegal with repeated species -> MUST NOT count as novel line-up
            self._make_verdict(['a', 'a', 'c', 'd', 'e', 'f'], legal=False, dup_species=True),
            # 6: illegal with unknown species -> MUST NOT count as novel line-up
            self._make_verdict(['fake1', 'b', 'c', 'd', 'e', 'f'], legal=False, bad_species=True),
            # 7: unreadable (team=None) -> excluded from readable diversity and novelty
            self._make_verdict(None, legal=False),
        ]
        agg = esample.aggregate_legality_verdicts(verdicts, known_train_lineups={train_lu})
        self.assertEqual(agg['legality_teams'], 7)
        self.assertEqual(agg['legal_count'], 3)
        self.assertEqual(agg['distinct_lineups'], 5)
        self.assertEqual(agg['distinct_lineups_legal'], 2)
        self.assertEqual(agg['distinct_species_legal'], 12)
        self.assertGreater(agg['effective_species'], 6.0)
        self.assertGreater(agg['effective_species_legal'], 6.0)
        self.assertEqual(agg['valid_six_species_count'], 4)
        self.assertEqual(agg['novel_lineup_count'], 3)
        self.assertAlmostEqual(agg['novel_lineup_share'], 3 / 4)
        self.assertEqual(agg['distinct_novel_lineups'], 2)
        self.assertEqual(agg['novel_legal_lineup_count'], 2)
        self.assertAlmostEqual(agg['novel_legal_lineup_share'], 2 / 3)
        self.assertAlmostEqual(agg['novel_legal_team_share'], 2 / 7)
        self.assertEqual(agg['distinct_novel_lineups_legal'], 1)

        # Pure mode collapse: all 4 teams identical legal training line-up
        collapsed = [self._make_verdict(['a', 'b', 'c', 'd', 'e', 'f'], legal=True) for _ in range(4)]
        col_agg = esample.aggregate_legality_verdicts(collapsed, known_train_lineups={train_lu})
        self.assertEqual(col_agg['distinct_lineups'], 1)
        self.assertAlmostEqual(col_agg['effective_species'], 6.0, places=5)
        self.assertAlmostEqual(col_agg['effective_lineups'], 1.0, places=5)
        self.assertAlmostEqual(col_agg['top_species_share'], 1.0)
        self.assertAlmostEqual(col_agg['top_lineup_share'], 1.0)
        self.assertEqual(col_agg['novel_legal_lineup_count'], 0)
        self.assertAlmostEqual(col_agg['novel_legal_lineup_share'], 0.0)
        self.assertEqual(col_agg['distinct_novel_lineups_legal'], 0)

    def test_train_logs_diversity_novelty_and_optional_unguided_pass_end_to_end(self):
        import colab_ettin_supervisor as colab_sup
        import wandb_tracking as wandb_track

        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(8)], axis=0)
        ws = np.linspace(0.35, 0.65, 8, dtype=np.float32)
        dataset = {
            'sha256': 'div_test_sha',
            'train_x': rows[:6],
            'train_w': ws[:6],
            'val_x': rows[6:],
            'val_w': ws[6:],
            'n_val_nats_excluded': 0,
        }
        logged_metrics = []
        logged_summary = {}

        class _FakeTracker:
            run = types.SimpleNamespace(id='div_run_1')

            def metadata(self):
                return {'run_id': 'div_run_1', 'mode': 'offline'}

            def log_epoch(self, entry, **kw):
                logged_metrics.append(wandb_track.epoch_metrics(entry, **kw))

            def log_summary(self, info, **kw):
                logged_summary.update(wandb_track.summary_metrics(info, **kw))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                run_name='div_unguided_arm', epochs=1, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=3e-4, min_lr=3e-5, warmup_steps=1, patience=3, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, unguided_legality_teams=2,
                val_strata_t=(0.5,), matched_epochs=(1,),
            )
            m = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            rec = etrain.train_ettin_mdlm(
                cfg, model=m, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None, tracker=_FakeTracker(),
            )
            # Verify on-disk authoritative JSON parses cleanly (strict JSON, null for 0-denominator shares)
            on_disk = json.loads((Path(tmp) / 'div_unguided_arm.json').read_text())
            self.assertEqual(len(rec['curves']), 2)
            self.assertEqual(len(on_disk['curves']), 2)
            for ep_entry in on_disk['curves']:
                for key in (
                    'readable_teams', 'distinct_lineups', 'distinct_species', 'effective_species', 'effective_lineups',
                    'top_species_share', 'top_lineup_share', 'distinct_lineups_legal', 'effective_species_legal',
                    'valid_six_species_count', 'novel_lineup_count', 'distinct_novel_lineups',
                    'novel_legal_lineup_count', 'novel_legal_team_share', 'distinct_novel_lineups_legal',
                    'unguided_legality',
                ):
                    self.assertIn(key, ep_entry)
                self.assertEqual(ep_entry['legality_teams'], 2)
                self.assertLessEqual(ep_entry['distinct_lineups'], ep_entry['legality_teams'])
                if ep_entry['legal_count'] == 0:
                    self.assertIsNone(ep_entry['novel_legal_lineup_share'])
                    self.assertEqual(ep_entry['novel_legal_team_share'], 0.0)
                    self.assertEqual(ep_entry['distinct_novel_lineups_legal'], 0)
                ung = ep_entry['unguided_legality']
                self.assertEqual(ung['legality_teams'], 2)
                self.assertIn('effective_species', ung)
                self.assertIn('distinct_novel_lineups_legal', ung)
                if ung['legal_count'] == 0:
                    self.assertIsNone(ung['novel_legal_lineup_share'])
                    self.assertEqual(ung['novel_legal_team_share'], 0.0)

            # W&B metrics & summary must receive both guided and unguided diversity/novelty scalars
            self.assertEqual(len(logged_metrics), 2)
            for m_row in logged_metrics:
                self.assertIn('effective_species', m_row)
                self.assertIn('distinct_novel_lineups_legal', m_row)
                self.assertIn('unguided/illegal_share', m_row)
                self.assertIn('unguided/legal_share', m_row)
                self.assertIn('unguided/effective_species', m_row)
                self.assertIn('unguided/distinct_novel_lineups_legal', m_row)
            self.assertIn('final_effective_species', logged_summary)
            self.assertIn('final_unguided_effective_species', logged_summary)

        # CLI & supervisor wiring
        parser = etrain.build_arg_parser()
        parsed = etrain.config_from_args(parser.parse_args([
            '--table', 't.npz', '--out-dir', 'o',
            '--legality-ask', '0.60', '--legality-guidance', '1.5', '--unguided-legality-teams', '32',
        ]))
        self.assertAlmostEqual(parsed.legality_ask, 0.60)
        self.assertAlmostEqual(parsed.legality_guidance, 1.5)
        self.assertEqual(parsed.unguided_legality_teams, 32)
        with self.assertRaises(ValueError):
            etrain.TrainConfig(unguided_legality_teams=-1)

        cmd_with = colab_sup.build_train_cmd(scale='17m', init_mode='pretrained', arm='a', unguided_legality_teams=32)
        self.assertIn('--unguided-legality-teams', cmd_with)
        self.assertEqual(cmd_with[cmd_with.index('--unguided-legality-teams') + 1], '32')
        cmd_without = colab_sup.build_train_cmd(scale='17m', init_mode='pretrained', arm='a', unguided_legality_teams=0)
        self.assertNotIn('--unguided-legality-teams', cmd_without)
        with self.assertRaises(ValueError):
            colab_sup.build_train_cmd(scale='17m', init_mode='pretrained', arm='a', unguided_legality_teams=-4)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            colab_sup.build_arg_parser().parse_args([
                '--session', 's', '--bundle', 'b.tar.gz', '--runs-root', '/tmp/r',
                '--unguided-legality-teams', '-2',
            ])

    def test_run_eval_and_legality_passes_exact_guided_and_unguided_arguments(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        ws = np.linspace(0.3, 0.7, 4, dtype=np.float32)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()
        cfg = etrain.TrainConfig(
            scale='17m', init_mode='random', table_path='in_memory', out_dir='/tmp',
            val_batch=2, legality_teams=8, legality_steps=12, legality_batch=4,
            legality_ask=0.61, legality_guidance=2.5, legality_seed=54321,
            unguided_legality_teams=3, constraint_probe_teams=0, val_strata_t=(0.5,), device='cpu',
        )
        known_lu = {('a', 'b', 'c', 'd', 'e', 'f')}
        calls: list[dict[str, Any]] = []

        def _spy_legality(*_a, **kw):
            calls.append(dict(kw))
            return {'illegal_share': 1.0, 'legal_count': 0, 'legality_teams': kw['n_teams'], 'rule_shares': {}}

        with (
            mock.patch.object(etrain, 'evaluate_deterministic_val', return_value={'loss': 1.0, 'unweighted_ce': 1.0, 'value_ce': 1.0, 'pad_ce': 0.1, 'value_weighted_loss': 0.9, 'pad_weighted_loss': 0.1, 'by_stratum': {}}),
            mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_spy_legality),
        ):
            _, leg, _ = etrain._run_eval_and_legality(
                model, batcher, rows, ws, lambda _p: None,
                cfg=cfg, device=torch.device('cpu'), use_amp_bf16=False,
                known_train_keys=set(), known_train_lineups=known_lu, train_name_lengths={},
            )

        self.assertEqual(len(calls), 2)
        guided_kw, unguided_kw = calls
        self.assertEqual(guided_kw['n_teams'], 8)
        self.assertAlmostEqual(guided_kw['ask'], 0.61)
        self.assertAlmostEqual(guided_kw['guidance'], 2.5)
        self.assertEqual(guided_kw['steps'], 12)
        self.assertEqual(guided_kw['seed'], 54321)
        self.assertEqual(guided_kw['batch_size'], 4)
        self.assertEqual(guided_kw['known_train_lineups'], known_lu)

        self.assertEqual(unguided_kw['n_teams'], 3)
        self.assertIsNone(unguided_kw['ask'])
        self.assertAlmostEqual(unguided_kw['guidance'], 1.0)
        self.assertEqual(unguided_kw['steps'], 12)
        self.assertEqual(unguided_kw['seed'], 54321)
        self.assertEqual(unguided_kw['batch_size'], 3)
        self.assertEqual(unguided_kw['known_train_lineups'], known_lu)
        self.assertIn('unguided_legality', leg)

    def test_decode_and_judge_samples_guards_incomplete_team_without_raising(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        blank_task = edata.make_blank_all6_task()
        built = diffusion_text.in_place_text(blank_task, 0.53, tok, edata.TEXT_LIMIT, null_ask=batcher.null_ask)
        fake_verdict = {
            'reads_as_team': True,
            'legal': False,
            'team': [{'species': 'Incineroar'}, None, None, None, None, None],
            'rules': {},
            'showdown_errors': ['incomplete'],
            'reasons': ['incomplete'],
        }
        with mock.patch.object(esample.ipg, 'judge', return_value=fake_verdict):
            verdicts = esample.decode_and_judge_samples(
                [batcher.blank_canvas_ids(0.53).tolist()],
                built, blank_task, tok, lambda _p: None,
                known_train_keys=set(), known_train_lineups=set(),
            )
        self.assertEqual(len(verdicts), 1)
        self.assertNotIn('lineup', verdicts[0])
        self.assertFalse(verdicts[0]['copied_train'])

    def test_summarize_diversity_and_novelty_edge_cases(self):
        # 1. Empty verdicts
        empty = esample.summarize_diversity_and_novelty([], known_train_lineups={('a', 'b', 'c', 'd', 'e', 'f')})
        self.assertEqual(empty['distinct_lineups'], 0)
        self.assertEqual(empty['effective_species'], 0.0)
        self.assertEqual(empty['top_species_share'], 0.0)
        self.assertEqual(empty['top_lineup_share'], 0.0)
        self.assertIsNone(empty['novel_lineup_share'])
        self.assertIsNone(empty['novel_legal_lineup_share'])
        self.assertEqual(empty['novel_legal_team_share'], 0.0)
        self.assertEqual(empty['distinct_novel_lineups_legal'], 0)

        # 2. All unreadable verdicts
        unreadable = [self._make_verdict(None, legal=False) for _ in range(3)]
        unr = esample.summarize_diversity_and_novelty(unreadable, known_train_lineups=set())
        self.assertEqual(unr['distinct_lineups'], 0)
        self.assertEqual(unr['valid_six_species_count'], 0)
        self.assertIsNone(unr['novel_lineup_share'])
        self.assertIsNone(unr['novel_legal_lineup_share'])
        self.assertEqual(unr['novel_legal_team_share'], 0.0)

        # 3. Zero legal teams, some valid 6-distinct-species teams
        zero_legal = [
            self._make_verdict(['a', 'b', 'c', 'd', 'e', 'f'], legal=False),
            self._make_verdict(['g', 'h', 'i', 'j', 'k', 'l'], legal=False),
        ]
        zl = esample.summarize_diversity_and_novelty(zero_legal, known_train_lineups={('a', 'b', 'c', 'd', 'e', 'f')})
        self.assertEqual(zl['distinct_lineups'], 2)
        self.assertEqual(zl['distinct_lineups_legal'], 0)
        self.assertEqual(zl['effective_species_legal'], 0.0)
        self.assertEqual(zl['valid_six_species_count'], 2)
        self.assertAlmostEqual(zl['novel_lineup_share'], 0.5)
        self.assertIsNone(zl['novel_legal_lineup_share'])
        self.assertEqual(zl['novel_legal_team_share'], 0.0)
        self.assertEqual(zl['distinct_novel_lineups'], 1)
        self.assertEqual(zl['distinct_novel_lineups_legal'], 0)

        # 4. known_train_lineups=None omits novelty keys while keeping diversity
        no_known = esample.summarize_diversity_and_novelty(zero_legal, known_train_lineups=None)
        self.assertEqual(no_known['distinct_lineups'], 2)
        self.assertNotIn('novel_lineup_share', no_known)
        self.assertNotIn('distinct_novel_lineups_legal', no_known)

    def test_forme_normalization_and_fallback_lineup_derivation(self):
        team_raw = [
            {'species': 'Urshifu-Rapid-Strike'},
            {'species': 'Flutter Mane'},
            {'species': 'Zamazenta-Crowned'},
            {'species': 'Rillaboom'},
            {'species': 'Incineroar'},
            {'species': 'Amoonguss'},
        ]
        team_norm = [{'species': s} for s in ('amoonguss', 'fluttermane', 'incineroar', 'rillaboom', 'urshifurapidstrike', 'zamazentacrowned')]
        self.assertEqual(edata.canonical_lineup_from_team(team_raw), edata.canonical_lineup_from_team(team_norm))

        # evaluate_epoch_legality derives known_train_lineups from known_train_keys when omitted
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        team_keys = edata.canonical_team_keys_from_npz(rows, vocab)
        lineups = edata.canonical_lineups_from_npz(rows, vocab)
        torch.manual_seed(7)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()
        res_derived = esample.evaluate_epoch_legality(
            model, batcher, lambda _p: None,
            device=torch.device('cpu'), n_teams=3, steps=4, batch_size=2, seed=77,
            known_train_keys=team_keys,
        )
        res_explicit = esample.evaluate_epoch_legality(
            model, batcher, lambda _p: None,
            device=torch.device('cpu'), n_teams=3, steps=4, batch_size=2, seed=77,
            known_train_keys=team_keys, known_train_lineups=lineups,
        )
        for key in (
            'distinct_lineups', 'effective_species', 'valid_six_species_count',
            'novel_lineup_count', 'novel_lineup_share', 'distinct_novel_lineups',
            'novel_legal_lineup_count', 'novel_legal_team_share', 'distinct_novel_lineups_legal',
        ):
            self.assertEqual(res_derived[key], res_explicit[key])

    def test_unguided_validation_does_not_alter_training_weights_and_resumes_cleanly(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(6)], axis=0)
        ws = np.linspace(0.3, 0.7, 6, dtype=np.float32)
        dataset = {
            'sha256': 'rng_iso_sha',
            'train_x': rows[:4], 'train_w': ws[:4],
            'val_x': rows[4:], 'val_w': ws[4:],
            'n_val_nats_excluded': 0,
        }
        torch.manual_seed(123)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            m_off = copy.deepcopy(base_model)
            m_on = copy.deepcopy(base_model)
            cfg_off = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp1,
                run_name='iso_off', epochs=2, stop_after_epoch=1, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=3e-4, min_lr=3e-5, warmup_steps=1, patience=5, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, unguided_legality_teams=0,
                val_strata_t=(0.5,), matched_epochs=(1,),
            )
            cfg_on = replace(cfg_off, out_dir=tmp2, run_name='iso_on', unguided_legality_teams=2)
            rec_off = etrain.train_ettin_mdlm(cfg_off, model=m_off, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            rec_on = etrain.train_ettin_mdlm(cfg_on, model=m_on, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            for a, b in zip(rec_off['curves'], rec_on['curves'], strict=True):
                if 'train_loss' in a:
                    self.assertAlmostEqual(a['train_loss'], b['train_loss'], places=6)
                self.assertAlmostEqual(a['val_loss'], b['val_loss'], places=6)
            for k, v in m_off.state_dict().items():
                self.assertTrue(torch.allclose(v, m_on.state_dict()[k], atol=1e-6), k)

            # Resume tmp1 (originally unguided_legality_teams=0) with unguided_legality_teams=2 for epoch 2
            cfg_res = replace(cfg_off, stop_after_epoch=2, resume=True, unguided_legality_teams=2)
            m_res = copy.deepcopy(base_model)
            rec_res = etrain.train_ettin_mdlm(cfg_res, model=m_res, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual([c['epoch'] for c in rec_res['curves']], [0, 1, 2])
            self.assertNotIn('unguided_legality', rec_res['curves'][1])
            self.assertIn('unguided_legality', rec_res['curves'][2])

    def test_format_epoch_log_line_handles_diversity_unguided_and_legacy_entries(self):
        base = {
            'train_loss': 1.2, 'train_value_ce': 1.1, 'train_pad_ce': 0.1,
            'val_loss': 1.0, 'val_unweighted_ce': 1.05, 'val_value_ce': 0.9, 'val_pad_ce': 0.1,
            'illegal_share': 0.25, 'epoch_seconds': 3.5,
        }
        legacy_line = etrain._format_epoch_log_line('Arm', 1, 10, 100, base)
        self.assertIn('illegal 25.0%', legacy_line)
        self.assertNotIn('unguided', legacy_line)

        rich = {
            **base,
            'legality_teams': 64, 'distinct_lineups': 42, 'effective_species': 26.4,
            'distinct_novel_lineups_legal': 31,
            'unguided_legality': {
                'legality_teams': 32, 'illegal_share': 0.5,
                'distinct_lineups': 29, 'effective_species': 33.2, 'distinct_novel_lineups_legal': 15,
            },
        }
        rich_line = etrain._format_epoch_log_line('Arm', 1, 10, 100, rich)
        self.assertIn('lu=42/64 eff_sp=26.4 novel_lu=31', rich_line)
        self.assertIn('unguided illegal 50.0% (lu=29/32 eff_sp=33.2 novel_lu=15)', rich_line)


if __name__ == '__main__':
    unittest.main()
