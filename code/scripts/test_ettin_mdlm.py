"""CPU-only unit tests and planted-bug checks for Ettin MDLM training, sampling, Net84 matched
table-free confidence-order decoding, shared SQLite cache-hit metrics, and Colab bundling (#503).

Uses zero pretrained weights, zero network access, zero GPU, and zero vault files so it runs in CI
(`code/scripts/ci_tests.txt`).
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import re
import sqlite3
import sys
import tarfile
import tempfile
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

import build_ettin_colab_bundle as colab_bundle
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
        row = _synthetic_row(vocab, offset=0)
        row[3 + 2] = 0
        row[3 + 3] = 0
        rows_x = np.repeat(row[None, :], 32, axis=0)
        rng = np.random.default_rng(7)
        shuffled = batcher._shuffle_rows_84(rows_x, rng)
        fields = shuffled[:, :48].reshape(32, 6, 8)
        for team_idx in range(32):
            for s in range(6):
                mv = fields[team_idx, s, 3:7].tolist()
                if 0 in mv:
                    first_zero = mv.index(0)
                    self.assertTrue(all(x == 0 for x in mv[first_zero:]), f'empty move not at tail: {mv}')
                    self.assertEqual(sorted(mv[:first_zero]), sorted(row[3:5].tolist()))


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

        fake_wb = types.SimpleNamespace(init=lambda **kw: FakeWandbRun())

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
        ):
            with self.assertRaises(ValueError):
                etrain.TrainConfig(**bad_kw)
        # patience=0 disables early stopping on WSD stable trunks (#559)
        self.assertEqual(etrain.TrainConfig(patience=0).patience, 0)

    def test_nats_check_1024_pinned_file_exists_and_matches_sha(self):
        rows, sha = edata.load_nats_check_1024()
        self.assertEqual(rows.shape, (1024, 84))
        self.assertEqual(sha, edata.NATS_CHECK_1024_SHA256)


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
            self.assertIn('--resume', joined)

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
            cd_rec = etrain.train_ettin_mdlm(
                cd_cfg, model=m_cd, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(cd_rec['stopped_epoch'], 1)
            self.assertIn('high_t_item_value_ce', cd_rec['curves'][-1])
            self.assertIn('high_t_statPoints_value_ce', cd_rec['curves'][-1])
            self.assertIn('constraint_probe', cd_rec['curves'][-1])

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


if __name__ == '__main__':
    unittest.main()
