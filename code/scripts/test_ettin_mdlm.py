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
import bundle_archive
import checkpoints as ckpt_io
import colab_ettin_supervisor as colab_sup
import colab_transport
import cuda_vram_autotune as vram_tune
import ettin_mdlm_data as edata
import ettin_mdlm_objective as eobj
import ettin_mdlm_precision as eprec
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

    def test_public_batch_slice_slot_positions_readonly_tables_and_group_tensors(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(6)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 6, dtype=np.float32)
        batch, _, _ = batcher.assemble(rows_x, rows_w)

        sliced = batch.slice(2, 5, device='cpu')
        self.assertEqual(tuple(sliced.input_ids.shape), (3, batcher.seq_len))
        self.assertTrue(torch.equal(sliced.input_ids, batch.input_ids[2:5]))
        self.assertTrue(torch.equal(sliced.labels, batch.labels[2:5]))
        self.assertTrue(torch.equal(sliced.attention_mask, batch.attention_mask[2:5]))
        self.assertTrue(torch.equal(sliced.slot_pad_mask, batch.slot_pad_mask[2:5]))

        # slot_positions queries structured slot records without path string parsing.
        mon0_pos = batcher.slot_positions(mon_indices=(0,))
        self.assertEqual(len(mon0_pos) * 6, batcher.num_slot_tokens)
        self.assertEqual(set(batcher.mon_group_ids[mon0_pos].tolist()), {0})
        sp_pos = batcher.slot_positions(field='statPoints', subfields=('SpA', 'SpD', 'Spe'))
        self.assertEqual(len(sp_pos), 18)
        item_pos_345 = batcher.slot_positions(mon_indices=(3, 4, 5), field='item')
        self.assertEqual(len(item_pos_345), 3 * int(batcher.slot_lens['item']))
        with self.assertRaises(ValueError):
            batcher.slot_positions(field='not_a_field')
        with self.assertRaises(ValueError):
            batcher.slot_positions(mon_indices=(6,))

        # field_token_table returns read-only views (writes must fail loudly).
        item_tbl = batcher.field_token_table('item')
        self.assertFalse(item_tbl.flags.writeable)
        self.assertEqual(item_tbl.shape[0], len(vocab.itos['item']) - 1)
        with self.assertRaises(ValueError):
            item_tbl[0, 0] = 999
        sp_tbl = batcher.field_token_table('statPoints', subfield='SpA')
        self.assertEqual(sp_tbl.shape[0], 33)
        self.assertEqual(batcher.field_token_table('item', include_empty=True).shape[0], len(vocab.itos['item']))

        # slot_group_tensors returns 54 semantic groups, 6 mon groups, and 6 field types on device.
        sem_t, mon_t, ft_t = batcher.slot_group_tensors('cpu')
        self.assertEqual(sem_t.dtype, torch.long)
        self.assertEqual(len(set(sem_t[batcher.slot_indices].tolist())), 54)
        self.assertEqual(len(set(mon_t[batcher.slot_indices].tolist())), 6)
        self.assertEqual(set(ft_t[batcher.slot_indices].tolist()), set(range(len(edata.FIELD_TYPES))))


class SamplerContractTest(unittest.TestCase):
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
                epochs=2,
                stop_after_epoch=1,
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
            self.assertEqual(rec1['guided_legality_mode'], 'off')
            self.assertFalse(rec1['curves'][-1]['guided_legality_evaluated'])
            self.assertIn('unguided_legality', rec1['curves'][-1])
            self.assertEqual(set(rec1['curves'][-1]['unguided_legality']['rule_shares']), set(ipg.RULES))
            self.assertIn('val_value_ce', rec1['curves'][-1])
            self.assertIn('val_pad_ce', rec1['curves'][-1])
            self.assertIn('train_by_stratum', rec1['curves'][-1])
            self.assertTrue((Path(tmp) / 'unit_ettin.pt').exists())
            self.assertTrue((Path(tmp) / 'unit_ettin_resume.pt').exists())
            self.assertTrue((Path(tmp) / 'unit_ettin' / 'unit_ettin_ep01.pt').exists())
            self.assertTrue(any(any(k.startswith('rule_shares/') for k in row) for row in logged_steps))
            self.assertTrue(any(any(k.startswith('unguided/rule_shares/') for k in row) for row in logged_steps))
            self.assertTrue(any(any(k.startswith('val_stratum/') for k in row) for row in logged_steps))
            self.assertTrue(any(any(k.startswith('pad_diag/') for k in row) for row in logged_steps))
            # One W&B log call per epoch (never a duplicate second log call at the same epoch)
            self.assertEqual(len(logged_steps), 2)

            cfg2 = cfg.with_updates(stop_after_epoch=2, resume=True)
            # Resuming with changed init_mode or epochs must be refused (no silent splicing)
            other_init = 'pretrained' if cfg2.init_mode == 'random' else 'random'
            bad_cfg_init = cfg2.with_updates(init_mode=other_init)
            with self.assertRaises(ValueError):
                etrain.train_ettin_mdlm(
                    bad_cfg_init,
                    model=TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id),
                    tokenizer=tok,
                    dataset=dataset,
                    validate_fn=lambda _p: None,
                )
            bad_cfg_ep = cfg2.with_updates(epochs=3)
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

    def test_refuses_zero_or_negative_legality_teams_and_cli_shuffle_defaults(self):
        for bad_n in (0, -4):
            with self.assertRaises(ValueError):
                etrain.TrainConfig(legality_teams=bad_n)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                etrain.build_arg_parser().parse_args(
                    ['--table', 'dummy.npz', '--out-dir', 'out', '--legality-teams', str(bad_n)]
                )

        parser = etrain.build_arg_parser()
        cfg_def = etrain.config_from_args(parser.parse_args(['--table', 't.npz', '--out-dir', 'o']))
        self.assertTrue(cfg_def.shuffle_moves)
        self.assertTrue(cfg_def.val_shuffle_slots)
        cfg_opt_out = etrain.config_from_args(
            parser.parse_args(['--table', 't.npz', '--out-dir', 'o', '--no-shuffle-moves', '--no-val-shuffle-slots'])
        )
        self.assertFalse(cfg_opt_out.shuffle_moves)
        self.assertFalse(cfg_opt_out.val_shuffle_slots)

    def test_epoch_cap_and_resume_crash_finalization(self):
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
        invalid_configs: tuple[dict[str, Any], ...] = (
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
        )
        for bad_kw in invalid_configs:
            with self.assertRaises(ValueError):
                etrain.TrainConfig.model_validate(bad_kw)
        # patience=0 disables early stopping on WSD stable trunks (#559)
        self.assertEqual(etrain.TrainConfig(patience=0).patience, 0)

    def test_nats_check_1024_pinned_file_exists_and_matches_sha(self):
        rows, sha = edata.load_nats_check_1024()
        self.assertEqual(rows.shape, (1024, 84))
        self.assertEqual(sha, edata.NATS_CHECK_1024_SHA256)


class TrainerCliAndColabSupervisorTest(unittest.TestCase):
    def test_cli_auto_batch_defaults_and_preserves_explicit_eval_batch_sizes(self):
        parser = etrain.build_arg_parser()
        base_argv = ['--table', 'dummy.npz', '--out-dir', 'out']
        cfg_cuda_default = etrain.config_from_args(parser.parse_args([*base_argv, '--device', 'cuda']))
        self.assertTrue(cfg_cuda_default.auto_batch)
        self.assertEqual(cfg_cuda_default.auto_batch_fields, ('micro_batch', 'val_batch', 'legality_batch'))
        self.assertAlmostEqual(cfg_cuda_default.target_vram_frac, vram_tune.DEFAULT_TARGET_VRAM_FRAC)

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

    def test_make_cuda_vram_knobs_leaves_model_weights_grads_and_rng_untouched(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows_x = np.stack([_synthetic_row(vocab, offset=i) for i in range(8)], axis=0)
        rows_w = np.linspace(0.2, 0.8, 8, dtype=np.float32)

        torch.manual_seed(99)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).train()
        before_weights = {k: v.clone() for k, v in model.state_dict().items()}
        rng_before = torch.get_rng_state()
        objective = eobj.EttinMdlmObjective(batcher, device='cpu')

        knobs = etrain.make_cuda_vram_knobs(
            model, batcher, rows_x, rows_w, rows_x, rows_w,
            objective=objective, global_batch=4, base_micro_batch=2, base_val_batch=2,
            base_legality_batch=2, legality_teams=2, val_strata_t=(0.5,),
        )
        gib = 1024 ** 3

        class _InMemoryAdapter:
            def gpu_name(self) -> str:
                return 'FakeGPU'

            def total_bytes(self) -> int:
                return 24 * gib

            def measure_step(self, workload):
                workload()
                return 4 * gib, 5 * gib

            def release_cache(self) -> None:
                return None

        report = vram_tune.autotune_cuda_batches(knobs, adapter=_InMemoryAdapter())
        self.assertTrue(report.passed)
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

    def test_colab_ettin_supervisor_fatal_markers_and_heartbeat_format(self):
        self.assertEqual(
            colab_sup.detect_fatal_trainer_error('ValueError: Resume checkpoint provenance mismatch'),
            'provenance mismatch',
        )
        self.assertEqual(
            colab_sup.detect_fatal_trainer_error('error: unrecognized arguments: --val-shuffle-slots'),
            'unrecognized arguments',
        )
        self.assertIsNone(colab_sup.detect_fatal_trainer_error('epoch 1 completed cleanly'))
        self.assertIn('80.0% VRAM', colab_sup.format_heartbeat_vram('98 %, 18427 MiB, 23034 MiB'))

    def test_colab_supervisor_vm_recycle_and_unknown_heartbeat_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = 'enc_mdlm_full_17m'
            arm_dir = root / arm
            arm_dir.mkdir()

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

            vm_recycle = colab_transport.ColabSession('s1', colab_transport.FakeColabCli(fake_recycle))
            did_upload = colab_sup.ensure_remote_resume_state(vm_recycle, arm, arm_dir)
            self.assertTrue(did_upload)
            self.assertIn(f'/content/outputs/{arm}/{arm}_resume.pt', uploaded)

            vm_err = colab_transport.ColabSession(
                's1',
                colab_transport.FakeColabCli(
                    lambda _a, **_kw: types.SimpleNamespace(returncode=1, stdout='', stderr='timeout')
                ),
            )
            state, _ = colab_sup.heartbeat(vm_err, arm)
            self.assertEqual(state, 'unknown')

    def test_colab_supervisor_refuses_to_stop_vm_when_terminal_download_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = 'enc_mdlm_full_17m'
            arm_dir = root / arm
            arm_dir.mkdir()
            stopped_sessions: list[str] = []

            def fake_fail_dl(args, **_kw):
                if args[0] == 'stop':
                    stopped_sessions.append(args[-1])
                elif args[0] == 'exec':
                    return types.SimpleNamespace(returncode=0, stdout='ALIVE STOPPED | GPU: 0 %, 0 MiB, 23034 MiB\n', stderr='')
                elif args[0] == 'download' and args[-2].endswith('.json'):
                    Path(args[-1]).write_text(json.dumps({'stopped_epoch': 5, 'best_epoch': 5, 'stop_reason': 'epoch_cap'}))
                elif args[0] == 'download' and args[-2].endswith('.pt'):
                    return types.SimpleNamespace(returncode=1, stdout='', stderr='dl fail')
                return types.SimpleNamespace(returncode=0, stdout='', stderr='')

            fake_args = colab_sup.build_arg_parser().parse_args([
                '--session', 's1', '--bundle', str(root / 'b.tar.gz'), '--runs-root', str(root),
                '--heartbeat-sec', '0', '--skip-stage2',
            ])
            launch = colab_sup.EttinLaunch.for_colab_vm(colab_sup.TrainConfig.from_args(fake_args))
            vm = colab_transport.ColabSession('s1', colab_transport.FakeColabCli(fake_fail_dl))
            with self.assertRaises(RuntimeError):
                colab_sup._finish_terminal_run(vm, launch, fake_args, arm_dir, root, 0, {1, 5})
            self.assertEqual(stopped_sessions, [])
            self.assertFalse((arm_dir / 'SUPERVISOR_DONE').exists())

    def test_colab_supervisor_stops_vm_on_failed_preflight_and_enforces_eyeread_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_args = colab_sup.build_arg_parser().parse_args([
                '--session', 's1', '--bundle', str(root / 'b.tar.gz'), '--runs-root', str(root),
                '--heartbeat-sec', '0', '--skip-stage2',
            ])
            launch = colab_sup.EttinLaunch.for_colab_vm(colab_sup.TrainConfig.from_args(fake_args))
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

            vm_pf = colab_transport.ColabSession('s1', colab_transport.FakeColabCli(fake_bad_pf))
            with mock.patch.object(time, 'sleep', return_value=None):
                with self.assertRaises(colab_sup.FatalSupervisorError):
                    colab_sup._ensure_preflight(vm_pf, launch, root, gpu_name='NVIDIA L4')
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
            digest = launch.check_receipt(good_receipt).preview_digest
            stopped_eye: list[str] = []
            vm_eye = colab_transport.ColabSession(
                's1',
                colab_transport.FakeColabCli(
                    lambda a, **_kw: stopped_eye.append(a[-1]) if a[0] == 'stop' else types.SimpleNamespace(returncode=0, stdout='', stderr=''),
                ),
            )
            with self.assertRaises(colab_sup.FatalSupervisorError):
                colab_sup._enforce_eye_read_gate(vm_eye, launch, good_receipt, confirm_token=None)
            self.assertEqual(stopped_eye, ['s1'])
            colab_sup._enforce_eye_read_gate(vm_eye, launch, good_receipt, confirm_token=digest)


class ColabBundleBuilderTest(unittest.TestCase):
    def test_notebook_cells_parse_as_valid_python_and_use_shared_launch_contract(self):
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
            self.assertIn('from ettin_mdlm_launch import EttinLaunch, TrainConfig', joined)
            self.assertIn('EttinLaunch.for_colab_notebook', joined)
            self.assertIn("for_arm('pretrained')", joined)
            self.assertIn("for_arm('random')", joined)
            self.assertIn('preflight_cmd()', joined)
            self.assertIn('train_cmd(', joined)
            self.assertIn('bundle_manifest.json', joined)
            self.assertIn('CONFIRM_CUDA_EYE_READ', joined)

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
            manifest = bundle_archive.read_bundle_manifest(out_tgz)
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
                        'guided_legality_evaluated': False,
                        'unguided_legality': {
                            'illegal_share': 1.0,
                            'copied_share': 0.0,
                            'mid_slot_pad_rate': 0.25,
                            'rule_shares': {
                                'does not parse as a team': 1.0,
                                'item used more than once': None,
                                'species used more than once': None,
                            },
                        },
                    },
                    {
                        'epoch': 1,
                        'train_loss': 2.5,
                        'val_loss': 2.0,
                        'val_value_ce': 1.9,
                        'val_pad_ce': 0.5,
                        'guided_legality_evaluated': False,
                        'unguided_legality': {
                            'illegal_share': 0.5,
                            'copied_share': 0.0,
                            'mid_slot_pad_rate': 0.05,
                            'rule_shares': {
                                'does not parse as a team': 0.25,
                                'item used more than once': 0.5,
                                'species used more than once': 0.0,
                            },
                        },
                    },
                    {
                        'epoch': 2,
                        'train_loss': 1.4,
                        'val_loss': 1.2345,
                        'val_value_ce': 1.2,
                        'val_pad_ce': 0.1,
                        'guided_legality_evaluated': False,
                        'unguided_legality': {
                            'illegal_share': 0.25,
                            'copied_share': 0.0,
                            'mid_slot_pad_rate': 0.0,
                            'rule_shares': {
                                'does not parse as a team': 0.0,
                                'item used more than once': 0.25,
                                'species used more than once': 0.0,
                            },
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
            self.assertIn('Unguided rule-breaking curve over training (all active rules each epoch):', out)
            self.assertIn('ep 00 | train   n/a  | val 4.5000 | unguided illegal 100.0%', out)
            self.assertIn('ep 01 | train 2.5000 | val 2.0000 | unguided illegal 50.0%', out)
            self.assertIn('ep 02 | train 1.4000 | val 1.2345 | unguided illegal 25.0%', out)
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
            self.assertIn('repo/code/scripts/ettin_mdlm_checkpoint.py', names)
            self.assertIn('repo/code/scripts/ettin_mdlm_objective.py', names)
            self.assertIn('repo/code/scripts/ettin_mdlm_sample.py', names)
            self.assertIn('repo/code/scripts/ettin_mdlm_preflight.py', names)
            self.assertIn('repo/code/src/cuda_vram_autotune.py', names)
            self.assertIn('repo/code/src/phase_timer.py', names)
            self.assertIn('repo/code/data/nats_check_1024.npz', names)
            self.assertIn('repo/code/data/ettin_17m_control_curve.json', names)
            self.assertIn('repo/code/src/wandb_tracking.py', names)
            self.assertIn('runtime/validator-913da36/validate-teams-batch.js', names)
            self.assertIn('results/lossdata84_foul_play_ridge_214k.npz', names)
            # Round-trip import check from extracted bundle alone
            import subprocess

            proc = subprocess.run(
                [
                    sys.executable, '-c',
                    'import sys; sys.path.insert(0, "scripts"); sys.path.insert(0, "src"); '
                    'import cuda_vram_autotune, phase_timer, ettin_mdlm_checkpoint, ettin_mdlm_objective, '
                    'ettin_mdlm_sample, ettin_mdlm_train, ettin_mdlm_preflight, ettin_mdlm_eval, ettin_mdlm_profile',
                ],
                cwd=str(extract_dir / 'repo/code'),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f'Bundle import failed: {proc.stderr}')


class PhaseChange559EndToEndTest(unittest.TestCase):
    """End-to-end training-run tests for `#559` WSD trunk/cooldown and mixed-granularity masking."""

    def test_wsd_cli_patience_zero_val_unweighted_ce_and_cooldown_branch(self):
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
            '--loss-weighting', 'weighted_ce',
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
        self.assertEqual(parsed.loss_weighting, 'weighted_ce')
        self.assertEqual(parsed.matched_epochs, (1, 10, 20, 30))
        # The pre-2026-12-12 flag value still parses, and the run records the current name.
        old_name_args = etrain.build_arg_parser().parse_args(['--table', 'dummy.npz', '--out-dir', 'out', '--loss-weighting', 'inv_t'])
        old_name_cfg = etrain.config_from_args(old_name_args)
        self.assertEqual(eobj.canonical_loss_weighting(old_name_cfg.loss_weighting), 'weighted_ce')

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
                micro_batch=2,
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
                loss_weighting='weighted_ce',
                constraint_probe_teams=2,
                device='cpu',
                legality_teams=2,
                legality_steps=4,
                legality_batch=2,
                matched_epochs=(1, 2),
                val_strata_t=(0.0625, 0.9375),
                smoke=True,
            )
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
            with mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(fake_vals)):
                rec = etrain.train_ettin_mdlm(
                    trunk_cfg, model=m_trunk, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
                )
            self.assertEqual(rec['stopped_epoch'], 2)
            self.assertEqual(rec['stop_reason'], 'epoch_cap')
            self.assertEqual(rec['best_epoch'], 1)
            self.assertEqual(rec['best_metric'], 'val_unweighted_ce')
            self.assertAlmostEqual(rec['best_metric_value'], 3.0)
            self.assertAlmostEqual(rec['best_val_loss'], 1.0)
            self.assertEqual(rec['best_val_loss_epoch'], 0)
            self.assertAlmostEqual(rec['best_val_loss_at_best_epoch'], 2.0)

            ckpt = ckpt_io.load_checkpoint(trunk_dir / 'phase_trunk.pt', trusted_objects=True, map_location='cpu')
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
                micro_batch=2,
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
                loss_weighting='weighted_ce',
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
            with torch.no_grad():
                for p in m_cd.parameters():
                    p.zero_()
            first_key = next(iter(ckpt['model_state_dict']))
            expected_w = ckpt['model_state_dict'][first_key].clone()
            cd_rec = etrain.train_ettin_mdlm(
                cd_cfg, model=m_cd, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
            )
            self.assertEqual(cd_rec['stopped_epoch'], 1)
            self.assertFalse(torch.allclose(m_cd.state_dict()[first_key].detach().cpu(), torch.zeros_like(expected_w)))
            self.assertIn('high_t_item_value_ce', cd_rec['curves'][-1])
            self.assertIn('high_t_statPoints_value_ce', cd_rec['curves'][-1])
            self.assertIn('constraint_probe', cd_rec['curves'][-1])

    def test_train_ettin_mdlm_applies_mask_mix_end_to_end_under_micro_batch_accumulation(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(16)], axis=0)
        ws = np.linspace(0.2, 0.8, 16, dtype=np.float32)
        dataset = {'sha256': 'mix-sha', 'train_x': rows, 'train_w': ws, 'val_x': rows[:2], 'val_w': ws[:2]}

        class _SpyBackbone(nn.Module):
            def __init__(self, inner: nn.Module) -> None:
                super().__init__()
                self.inner = inner
                self.train_masks: list[torch.Tensor] = []

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                if self.training:
                    self.train_masks.append((input_ids == tok.mask_token_id).detach().cpu())
                return self.inner(input_ids, attention_mask)

        # Wrap backbone in an nn.Module so copy.deepcopy(model) for EMA gets its own .training flag.
        def _run_with_mix(mask_mix: tuple[float, float, float]) -> torch.Tensor:
            m = TinyModernBertForMaskedLM(vocab_size=2048, dim=8, pad_id=tok.pad_token_id)
            spy = _SpyBackbone(m.model)
            m.model = spy  # type: ignore[assignment]
            with tempfile.TemporaryDirectory() as tmp:
                cfg = etrain.TrainConfig(
                    scale='17m', init_mode='random', out_dir=tmp, run_name='mix_e2e',
                    epochs=1, global_batch=8, micro_batch=4, val_batch=2,
                    warmup_steps=1, patience=0, mask_mix=mask_mix,
                    loss_weighting='weighted_ce', constraint_probe_teams=0, device='cpu',
                    legality_teams=2, legality_steps=2, legality_batch=2, val_strata_t=(0.5,),
                    matched_epochs=(), smoke=True,
                )
                etrain.train_ettin_mdlm(cfg, model=m, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertGreater(len(spy.train_masks), 0)
            return torch.cat(spy.train_masks, dim=0)

        masks_field = _run_with_mix((1.0, 0.0, 0.0))
        # Every semantic group in every training row must be 100% masked or 100% unmasked.
        for g in range(54):
            pos = np.flatnonzero(batcher.semantic_group_ids == g)
            if len(pos) <= 1:
                continue
            grp = masks_field[:, pos]
            self.assertTrue(((grp.all(dim=1)) | (~grp.any(dim=1))).all())

    def test_val_vram_probe_knob_uses_token_masking_and_allows_no_train_data(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(8)], axis=0)
        ws = np.linspace(0.2, 0.8, 8, dtype=np.float32)

        probe_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=8, pad_id=tok.pad_token_id)
        eval_masks: list[torch.Tensor] = []
        orig_bb = probe_model.model.forward

        def _rec_eval(input_ids: torch.Tensor, attention_mask: torch.Tensor):
            eval_masks.append((input_ids == tok.mask_token_id).detach().cpu())
            return orig_bb(input_ids, attention_mask)

        probe_model.model.forward = _rec_eval  # type: ignore[method-assign]
        val_obj = eobj.EttinMdlmObjective(batcher, device='cpu', mask_mix=(1.0, 0.0, 0.0))
        knobs = etrain.make_cuda_vram_knobs(
            probe_model,
            batcher,
            None,
            None,
            rows,
            ws,
            objective=val_obj,
            base_val_batch=8,
            val_strata_t=(0.5,),
            tune_fields=('val_batch',),
        )
        val_knob = next(k for k in knobs if k.name == 'val_batch')
        assert val_knob.workload is not None
        val_knob.workload(8)
        vm = torch.cat(eval_masks, dim=0)
        partial_groups = sum(
            1
            for g in range(54)
            if len(pos := np.flatnonzero(batcher.semantic_group_ids == g)) > 1
            and not bool(((vm[:, pos].all(dim=1)) | (~vm[:, pos].any(dim=1))).all())
        )
        self.assertGreater(partial_groups, 0)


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
            cfg_cont = cfg_screen.with_updates(stop_after_epoch=4)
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

            class _NanOnTrainBackbone(nn.Module):
                def __init__(self, inner: nn.Module) -> None:
                    super().__init__()
                    self.inner = inner

                def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                    res = self.inner(input_ids, attention_mask)
                    if self.training:
                        return types.SimpleNamespace(last_hidden_state=res.last_hidden_state * float('nan'))
                    return res

            m_nan = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            m_nan.model = _NanOnTrainBackbone(m_nan.model)  # type: ignore[assignment]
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
            cfg2 = cfg1.with_updates(stop_after_epoch=2)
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
        class _EpochRecordingTracker:
            run = None

            def metadata(self) -> dict[str, Any] | None:
                return None

            def log_epoch(self, entry: Any, **_kw: Any) -> None:
                logged_entries.append(dict(entry))

            def log_summary(self, *_a: Any, **_kw: Any) -> None:
                return None

        fake_tracker = _EpochRecordingTracker()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                run_name='nan_val_arm', epochs=3, stop_after_epoch=2, global_batch=4, micro_batch=4,
                val_batch=2, peak_lr=5e-4, min_lr=5e-5, warmup_steps=1, patience=5, seed=0, device='cpu',
                legality_teams=2, legality_steps=4, legality_batch=2, val_strata_t=(0.5,), matched_epochs=(1,),
            )
            m = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
            real_eval = eobj.EttinMdlmObjective.evaluate_val
            eval_calls = {'n': 0}

            def _nan_on_ep1(self_obj, *args, **kwargs):
                eval_calls['n'] += 1
                res = real_eval(self_obj, *args, **kwargs)
                if eval_calls['n'] == 2:
                    res['loss'] = float('nan')
                return res

            with mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', autospec=True, side_effect=_nan_on_ep1):
                rec = etrain.train_ettin_mdlm(
                    cfg, model=m, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None, tracker=fake_tracker,
                )
            self.assertEqual(rec['stop_reason'], 'non_finite_loss')
            # Epoch 0 AND non-finite Epoch 1 (with unguided rule_shares mirrored to W&B) must both be logged
            self.assertEqual([e['epoch'] for e in logged_entries], [0, 1])
            self.assertIn('rule_shares', logged_entries[1]['unguided_legality'])
            wb_ep1 = wandb_track.epoch_metrics(logged_entries[1])
            self.assertTrue(any(k.startswith('rule_shares/') for k in wb_ep1))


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
                guided_legality_mode='every', val_strata_t=(0.5,), matched_epochs=(1,),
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
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            colab_sup.build_arg_parser().parse_args([
                '--session', 's', '--bundle', 'b.tar.gz', '--runs-root', '/tmp/r',
                '--unguided-legality-teams', '-2',
            ])

    def test_train_passes_exact_guided_and_unguided_legality_arguments(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(4)], axis=0)
        ws = np.linspace(0.3, 0.7, 4, dtype=np.float32)
        dataset = {'sha256': 'leg_arg_sha', 'train_x': rows, 'train_w': ws, 'val_x': rows[:2], 'val_w': ws[:2]}
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id)
        calls: list[dict[str, Any]] = []

        def _spy_legality(*_a, **kw):
            calls.append(dict(kw))
            return {
                'illegal_share': 1.0,
                'unreadable_share': 1.0,
                'errors_per_team': 1.0,
                'legal_count': 0,
                'legality_teams': kw['n_teams'],
                'rule_shares': {},
            }

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp, run_name='leg_args',
                epochs=1, global_batch=4, micro_batch=4, val_batch=2, legality_teams=8, legality_steps=12,
                legality_batch=4, legality_ask=0.61, legality_guidance=2.5, legality_seed=54321,
                unguided_legality_teams=3, guided_legality_mode='every', constraint_probe_teams=0,
                val_strata_t=(0.5,), device='cpu',
            )
            with mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_spy_legality):
                etrain.train_ettin_mdlm(cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)

        # Epoch 0 + Epoch 1 = 4 calls (guided, unguided) x 2; check the epoch-0 pair.
        self.assertEqual(len(calls), 4)
        guided_kw, unguided_kw = calls[0], calls[1]
        self.assertEqual(guided_kw['n_teams'], 8)
        self.assertAlmostEqual(guided_kw['ask'], 0.61)
        self.assertAlmostEqual(guided_kw['guidance'], 2.5)
        self.assertEqual(guided_kw['steps'], 12)
        self.assertEqual(guided_kw['seed'], 54321)
        self.assertEqual(guided_kw['batch_size'], 4)

        self.assertEqual(unguided_kw['n_teams'], 3)
        self.assertIsNone(unguided_kw['ask'])
        self.assertAlmostEqual(unguided_kw['guidance'], 1.0)
        self.assertEqual(unguided_kw['steps'], 12)
        self.assertEqual(unguided_kw['seed'], 54321)
        self.assertEqual(unguided_kw['batch_size'], 3)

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
                best_metric='val_loss', legality_teams=2, legality_steps=4, legality_batch=2,
                unguided_legality_teams=2, guided_legality_mode='off', val_strata_t=(0.5,), matched_epochs=(1,),
            )
            cfg_on = cfg_off.with_updates(
                out_dir=tmp2,
                run_name='iso_on',
                unguided_legality_teams=4,
                guided_legality_mode='every',
            )
            rec_off = etrain.train_ettin_mdlm(cfg_off, model=m_off, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            rec_on = etrain.train_ettin_mdlm(cfg_on, model=m_on, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            for a, b in zip(rec_off['curves'], rec_on['curves'], strict=True):
                if 'train_loss' in a:
                    self.assertAlmostEqual(a['train_loss'], b['train_loss'], places=6)
                self.assertAlmostEqual(a['val_loss'], b['val_loss'], places=6)
            for k, v in m_off.state_dict().items():
                self.assertTrue(torch.allclose(v, m_on.state_dict()[k], atol=1e-6), k)

            # Resume tmp1 (originally guided_legality_mode='off', unguided_legality_teams=2) with different legality cadence for epoch 2
            cfg_res = cfg_off.with_updates(
                stop_after_epoch=2,
                resume=True,
                unguided_legality_teams=4,
                guided_legality_mode='every',
            )
            m_res = copy.deepcopy(base_model)
            rec_res = etrain.train_ettin_mdlm(cfg_res, model=m_res, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual([c['epoch'] for c in rec_res['curves']], [0, 1, 2])
            self.assertFalse(rec_res['curves'][1]['guided_legality_evaluated'])
            self.assertTrue(rec_res['curves'][2]['guided_legality_evaluated'])
            self.assertIn('unguided_legality', rec_res['curves'][2])


class CheckpointSelectionIllegalShareTest(unittest.TestCase):
    """End-to-end CPU tests for decoupled unguided illegal-share checkpoint selection."""

    @staticmethod
    def _tiny_dataset() -> tuple[FakeEttinTokenizer, dict[str, Any]]:
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(6)], axis=0)
        ws = np.linspace(0.3, 0.7, 6, dtype=np.float32)
        return tok, {
            'sha256': 'sel_test_sha',
            'train_x': rows[:4], 'train_w': ws[:4],
            'val_x': rows[4:], 'val_w': ws[4:],
            'n_val_nats_excluded': 0,
        }

    @staticmethod
    def _fake_val(loss: float) -> dict[str, Any]:
        return {
            'loss': loss,
            'unweighted_ce': loss,
            'value_ce': loss,
            'pad_ce': loss,
            'value_weighted_loss': loss,
            'pad_weighted_loss': 0.0,
            'by_stratum': {},
        }

    @staticmethod
    def _fake_leg(illegal_share: float, unreadable_share: float, errors_per_team: float, n_teams: int) -> dict[str, Any]:
        return {
            'illegal_share': illegal_share,
            'unreadable_share': unreadable_share,
            'errors_per_team': errors_per_team,
            'legal_count': round((1.0 - illegal_share) * n_teams) if math.isfinite(illegal_share) else 0,
            'legality_teams': n_teams,
            'rule_shares': {},
        }

    def test_defaults_and_config_validation_require_unguided_for_default_metric(self) -> None:
        parser = etrain.build_arg_parser()
        parsed = etrain.config_from_args(parser.parse_args(['--table', 't.npz', '--out-dir', 'o']))
        self.assertEqual(parsed.best_metric, 'unguided_illegal_share')
        self.assertEqual(parsed.stop_metric, 'val_loss')
        self.assertEqual(parsed.unguided_legality_teams, esample.DEFAULT_LEGALITY_TEAMS)

        # M1 CLI parity: passing --best-metric val_unweighted_ce without --stop-metric matches stop_metric.
        parsed_559 = etrain.config_from_args(parser.parse_args([
            '--table', 't.npz', '--out-dir', 'o', '--best-metric', 'val_unweighted_ce',
        ]))
        self.assertEqual(parsed_559.stop_metric, 'val_unweighted_ce')

        with self.assertRaisesRegex(ValueError, 'unguided_legality_teams'):
            etrain.TrainConfig(best_metric='unguided_illegal_share', unguided_legality_teams=0)
        with self.assertRaisesRegex(ValueError, 'stop_metric'):
            etrain.TrainConfig(stop_metric='unguided_illegal_share')

    def test_decoupled_selection_picks_lowest_unguided_illegal_share_while_val_loss_falls(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(11)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        val_seq = iter([self._fake_val(4.0), self._fake_val(3.0), self._fake_val(2.0), self._fake_val(1.0)])
        ung_seq = iter([(1.0, 1.0, 1.0), (0.25, 0.0, 0.5), (0.25, 0.25, 0.25), (0.75, 0.0, 2.0)])
        guided_seq = iter([(1.0, 1.0, 1.0), (0.50, 0.0, 1.0), (0.25, 0.0, 0.5), (0.0, 0.0, 0.0)])

        def _leg_side_effect(*_a, **kw):
            ill, unr, err = next(ung_seq) if kw.get('ask') is None else next(guided_seq)
            return self._fake_leg(ill, unr, err, kw['n_teams'])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp, run_name='decoupled',
                epochs=3, global_batch=4, micro_batch=4, val_batch=2, patience=2, seed=0, device='cpu',
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, val_strata_t=(0.5,), matched_epochs=(1, 3), smoke=True,
            )
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(val_seq)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_leg_side_effect),
            ):
                rec = etrain.train_ettin_mdlm(cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)

            self.assertEqual(rec['stopped_epoch'], 3)
            self.assertEqual(rec['stop_reason'], 'epoch_cap')
            self.assertEqual(rec['best_epoch'], 1)
            self.assertEqual(rec['best_metric'], 'unguided_illegal_share')
            self.assertAlmostEqual(rec['best_metric_value'], 0.25)
            self.assertEqual(rec['best_selection_key'], [0.25, 0.0, 0.5, 3.0])
            self.assertAlmostEqual(rec['best_val_loss'], 1.0)
            self.assertEqual(rec['best_val_loss_epoch'], 3)
            self.assertAlmostEqual(rec['best_val_loss_at_best_epoch'], 3.0)

            best_ck = ckpt_io.load_checkpoint(Path(tmp) / 'decoupled.pt', trusted_objects=True, map_location='cpu')
            ep1_ck = ckpt_io.load_checkpoint(Path(tmp) / 'decoupled/decoupled_ep01.pt', trusted_objects=True, map_location='cpu')
            ep3_ck = ckpt_io.load_checkpoint(Path(tmp) / 'decoupled/decoupled_ep03.pt', trusted_objects=True, map_location='cpu')
            self.assertEqual(best_ck['epoch'], 1)
            self.assertEqual(best_ck['best_epoch'], 1)
            self.assertEqual(best_ck['best_selection_key'], [0.25, 0.0, 0.5, 3.0])
            self.assertAlmostEqual(ep3_ck['best_val_loss'], 1.0)
            self.assertEqual(ep3_ck['best_epoch'], 1)
            for k in best_ck['model_state_dict']:
                self.assertTrue(torch.equal(best_ck['model_state_dict'][k], ep1_ck['model_state_dict'][k]))
            self.assertTrue(any(not torch.equal(best_ck['model_state_dict'][k], ep3_ck['model_state_dict'][k]) for k in best_ck['model_state_dict']))

    def test_unreadable_epoch0_loses_to_readable_illegal_epoch1_and_flat_100_does_not_stop_early(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(13)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        val_seq = iter([self._fake_val(5.0), self._fake_val(4.0), self._fake_val(3.0), self._fake_val(2.0), self._fake_val(1.0)])
        # H1 regression: ep 0 is untrained all-unreadable (unreadable=1.0, errors=1.0); ep 1 is readable with 9 errors -> ep 1 MUST beat ep 0!
        ung_seq = iter([
            (1.0, 1.0, 1.0),
            (1.0, 0.0, 9.0),
            (1.0, 0.0, 6.0),
            (1.0, 0.0, 7.0),
            (1.0, 0.0, 6.0),
        ])

        def _leg_side_effect(*_a, **kw):
            ill, unr, err = next(ung_seq) if kw.get('ask') is None else (1.0, 0.0, 10.0)
            return self._fake_leg(ill, unr, err, kw['n_teams'])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp, run_name='flat100',
                epochs=4, global_batch=4, micro_batch=4, val_batch=2, patience=2, seed=0, device='cpu',
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, val_strata_t=(0.5,), matched_epochs=(4,), smoke=True,
            )
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(val_seq)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_leg_side_effect),
            ):
                rec = etrain.train_ettin_mdlm(cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec['stopped_epoch'], 4)
            self.assertEqual(rec['stop_reason'], 'epoch_cap')
            self.assertEqual(rec['best_epoch'], 4)
            self.assertEqual(rec['best_selection_key'], [1.0, 0.0, 6.0, 1.0])

        # Missed Bug #1 regression: illegal readable team with showdown_errors=[] counts >= 1 error.
        agg = esample.aggregate_legality_verdicts([{
            'reads_as_team': True, 'legal': False, 'copied_train': False, 'team': [],
            'rules': {}, 'showdown_errors': [], 'reasons': ['not in Reg M-B'],
        }])
        self.assertAlmostEqual(agg['errors_per_team'], 1.0)

    def test_val_loss_plateau_stops_run_while_keeping_earlier_best_legality_checkpoint(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(17)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        val_seq = iter([self._fake_val(3.0), self._fake_val(2.0), self._fake_val(2.1), self._fake_val(2.2)])
        ung_seq = iter([(1.0, 1.0, 1.0), (0.25, 0.0, 0.5), (0.50, 0.0, 1.0), (0.50, 0.0, 1.0)])

        def _leg_side_effect(*_a, **kw):
            ill, unr, err = next(ung_seq) if kw.get('ask') is None else (0.5, 0.0, 1.0)
            return self._fake_leg(ill, unr, err, kw['n_teams'])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp, run_name='plateau',
                epochs=5, global_batch=4, micro_batch=4, val_batch=2, patience=2, seed=0, device='cpu',
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, val_strata_t=(0.5,), matched_epochs=(), smoke=True,
            )
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(val_seq)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_leg_side_effect),
            ):
                rec = etrain.train_ettin_mdlm(cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec['stop_reason'], 'early_stopping')
            self.assertEqual(rec['stopped_epoch'], 3)
            self.assertEqual(rec['best_epoch'], 1)
            self.assertEqual(etrain.eckpt.peek_checkpoint_epoch(Path(tmp) / 'plateau.pt'), 1)

    def test_non_finite_selection_metric_aborts_cleanly_at_epoch0_and_epoch1(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(19)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        val_seq = iter([self._fake_val(2.0), self._fake_val(1.5)])
        ung_seq = iter([(0.5, 0.0, 1.0), (float('nan'), 0.0, 0.0)])

        def _leg_side_effect(*_a, **kw):
            ill, unr, err = next(ung_seq) if kw.get('ask') is None else (0.5, 0.0, 1.0)
            return self._fake_leg(ill, unr, err, kw['n_teams'])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp, run_name='nan_sel',
                epochs=2, global_batch=4, micro_batch=4, val_batch=2, patience=3, seed=0, device='cpu',
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, val_strata_t=(0.5,), matched_epochs=(), smoke=True,
            )
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(val_seq)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_leg_side_effect),
            ):
                rec = etrain.train_ettin_mdlm(cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None)
            self.assertEqual(rec['stop_reason'], 'non_finite_loss')
            self.assertEqual(rec['best_epoch'], 0)
            self.assertEqual(etrain.eckpt.peek_checkpoint_epoch(Path(tmp) / 'nan_sel.pt'), 0)

        # L1 regression: NaN at epoch 0 stops cleanly instead of raising RuntimeError.
        with tempfile.TemporaryDirectory() as tmp0:
            cfg0 = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp0, run_name='nan_ep0',
                epochs=2, global_batch=4, micro_batch=4, val_batch=2, patience=3, seed=0, device='cpu',
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, val_strata_t=(0.5,), matched_epochs=(), smoke=True,
            )
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', return_value=self._fake_val(float('nan'))),
                mock.patch.object(
                    esample, 'evaluate_epoch_legality',
                    side_effect=lambda *_a, **_k: self._fake_leg(1.0, 1.0, 1.0, 2),
                ),
            ):
                rec0 = etrain.train_ettin_mdlm(
                    cfg0, model=copy.deepcopy(model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None
                )
            self.assertEqual(rec0['stop_reason'], 'non_finite_loss')
            self.assertEqual(rec0['stopped_epoch'], 0)
            self.assertFalse((Path(tmp0) / 'nan_ep0.pt').exists())

    def test_resume_parity_and_provenance_guard_under_unguided_illegal_share(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(23)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        val_vals = [4.0, 3.0, 2.0, 1.0]
        ung_vals = [(1.0, 1.0, 1.0), (0.25, 0.0, 0.5), (0.50, 0.0, 1.0), (0.25, 0.0, 0.25)]

        def _make_patches(start_ep: int):
            v_it = iter([self._fake_val(v) for v in val_vals[start_ep:]])
            u_it = iter(ung_vals[start_ep:])

            def _leg(*_a, **kw):
                ill, unr, err = next(u_it) if kw.get('ask') is None else (0.5, 0.0, 1.0)
                return self._fake_leg(ill, unr, err, kw['n_teams'])

            return v_it, _leg

        with tempfile.TemporaryDirectory() as tmp_full, tempfile.TemporaryDirectory() as tmp_res:
            base_cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', run_name='res_sel',
                epochs=3, global_batch=4, micro_batch=4, val_batch=2, patience=5, seed=0, device='cpu',
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, val_strata_t=(0.5,), matched_epochs=(), smoke=True,
            )
            v_full, leg_full = _make_patches(0)
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_full)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_full),
            ):
                rec_full = etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_full),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )

            v_p1, leg_p1 = _make_patches(0)
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_p1)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_p1),
            ):
                etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_res, stop_after_epoch=1),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )

            with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
                etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_res, resume=True, best_metric='val_loss'),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )
            with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
                etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_res, resume=True, unguided_legality_teams=4),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )

            v_p2, leg_p2 = _make_patches(2)
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_p2)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_p2),
            ):
                rec_res = etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_res, resume=True),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )

            self.assertEqual(rec_full['best_epoch'], rec_res['best_epoch'])
            self.assertEqual(rec_full['best_selection_key'], rec_res['best_selection_key'])
            self.assertEqual(rec_full['best_val_loss_epoch'], rec_res['best_val_loss_epoch'])
            ck_full = ckpt_io.load_checkpoint(Path(tmp_full) / 'res_sel.pt', trusted_objects=True, map_location='cpu')
            ck_res = ckpt_io.load_checkpoint(Path(tmp_res) / 'res_sel.pt', trusted_objects=True, map_location='cpu')
            for k in ck_full['model_state_dict']:
                self.assertTrue(torch.allclose(ck_full['model_state_dict'][k], ck_res['model_state_dict'][k], atol=1e-6), k)

    def test_unguided_decoded_samples_and_metrics_invariant_to_legality_batch(self) -> None:
        tok, _ = self._tiny_dataset()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        torch.manual_seed(29)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()
        r1 = esample.evaluate_epoch_legality(
            model, batcher, lambda _p: None, device=torch.device('cpu'),
            n_teams=4, ask=None, guidance=1.0, steps=4, seed=12345, batch_size=1, keep_samples=4,
        )
        r2 = esample.evaluate_epoch_legality(
            model, batcher, lambda _p: None, device=torch.device('cpu'),
            n_teams=4, ask=None, guidance=1.0, steps=4, seed=12345, batch_size=4, keep_samples=4,
        )
        self.assertEqual(len(r1['sample_previews']), 4)
        self.assertEqual([s['raw_text'] for s in r1['sample_previews']], [s['raw_text'] for s in r2['sample_previews']])
        self.assertEqual(r1['illegal_share'], r2['illegal_share'])
        self.assertEqual(r1['unreadable_share'], r2['unreadable_share'])
        self.assertEqual(r1['errors_per_team'], r2['errors_per_team'])
        self.assertEqual(r1['rule_shares'], r2['rule_shares'])


class WsdCooldownAnd324PassTest(unittest.TestCase):
    """Tests for 324-pass 1-token/pass defaults, auto early-stopped WSD cooldown, and resume parity (#579)."""

    @staticmethod
    def _tiny_dataset() -> tuple[FakeEttinTokenizer, dict[str, Any]]:
        return CheckpointSelectionIllegalShareTest._tiny_dataset()

    @staticmethod
    def _fake_val(loss: float) -> dict[str, Any]:
        return CheckpointSelectionIllegalShareTest._fake_val(loss)

    @staticmethod
    def _fake_leg(illegal_share: float, unreadable_share: float, errors_per_team: float, n_teams: int) -> dict[str, Any]:
        return CheckpointSelectionIllegalShareTest._fake_leg(illegal_share, unreadable_share, errors_per_team, n_teams)

    def test_324_pass_defaults_and_strict_one_token_per_pass_decoding(self) -> None:
        self.assertEqual(esample.DEFAULT_STEPS, 324)
        self.assertEqual(etrain.TrainConfig().legality_steps, 324)
        parsed = etrain.config_from_args(etrain.build_arg_parser().parse_args(['--table', 't.npz', '--out-dir', 'o']))
        self.assertEqual(parsed.legality_steps, 324)

        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')

        # Tiny stub model for fast 324-step CPU decode verification (strictly 1 token committed per pass).
        class _LinearSlotModel(torch.nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.bias = torch.nn.Parameter(torch.linspace(-1.0, 1.0, vocab_size))

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                bsz, seq_len = input_ids.shape
                pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.float32).view(1, seq_len, 1) * 1e-4
                logits = self.bias.view(1, 1, -1).expand(bsz, seq_len, -1) + pos
                return types.SimpleNamespace(logits=logits)

        stub = _LinearSlotModel(len(tok)).eval()

        # 1. Exact 324-slot canvas (matching real Ettin 644-token layout): default steps=324 runs 324 1-token passes.
        slot_indices_324 = list(range(324))
        canvas_324 = torch.full((1, 324), batcher.mask_id, dtype=torch.long)
        res_324 = esample.sample_ettin_mdlm(
            stub, canvas_324, slot_indices_324, mask_id=batcher.mask_id, guidance=1.0, temperature=0.0,
        )
        self.assertEqual(res_324.steps_run, 324)
        self.assertEqual(sorted(res_324.commit_step[0].tolist()), list(range(324)))
        self.assertEqual(sorted(res_324.commit_rank[0].tolist()), list(range(324)))
        self.assertFalse((res_324.ids[0] == batcher.mask_id).any().item())

        # 2. Blank canvas from batcher commits strictly 1 token per pass across every slot.
        n_slots = len(batcher.slot_indices)
        canvas = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0)
        res = esample.sample_ettin_mdlm(
            stub, canvas, batcher.slot_indices, mask_id=batcher.mask_id, guidance=1.0, temperature=0.0,
        )
        self.assertEqual(res.steps_run, n_slots)
        self.assertEqual(sorted(res.commit_step[0].tolist()), list(range(n_slots)))
        self.assertEqual(sorted(res.commit_rank[0].tolist()), list(range(n_slots)))
        self.assertFalse((res.ids[0, batcher.slot_indices] == batcher.mask_id).any().item())

        # 3. Partial infill (12 masked slots) clamps default steps=324 cleanly to 12 passes (1 token/pass).
        partial = canvas.clone()
        partial[0, batcher.slot_indices[12:]] = tok.pad_token_id
        res_part = esample.sample_ettin_mdlm(
            stub, partial, batcher.slot_indices, mask_id=batcher.mask_id, guidance=1.0, temperature=0.0,
        )
        self.assertEqual(res_part.steps_run, 12)
        self.assertEqual(sorted(res_part.commit_step[0, :12].tolist()), list(range(12)))
        self.assertTrue((res_part.commit_step[0, 12:] == -1).all().item())

    def test_cooldown_config_validation_and_builder(self) -> None:
        with self.assertRaisesRegex(ValueError, 'wsd_constant'):
            etrain.TrainConfig(lr_schedule='gidd_cosine', cooldown_epochs=12)
        with self.assertRaisesRegex(ValueError, 'cooldown_beta2'):
            etrain.TrainConfig(lr_schedule='wsd_constant', cooldown_epochs=12, cooldown_beta2=1.0)
        with self.assertRaisesRegex(ValueError, 'cooldown_stop_after_epoch'):
            etrain.TrainConfig(lr_schedule='wsd_constant', cooldown_epochs=0, cooldown_stop_after_epoch=1)
        with self.assertRaisesRegex(ValueError, 'cooldown_stop_after_epoch'):
            etrain.TrainConfig(lr_schedule='wsd_constant', cooldown_epochs=10, cooldown_stop_after_epoch=11)

        trunk = etrain.TrainConfig(
            scale='17m', init_mode='pretrained', table_path='t.npz', out_dir='/tmp/o', run_name='arm_wsd',
            epochs=80, peak_lr=3e-4, min_lr=3e-4, lr_schedule='wsd_constant', adam_beta2=0.98,
            patience=3, global_attn_every_n_layers=1, cooldown_epochs=15, cooldown_beta2=0.99,
            best_metric='unguided_illegal_share', legality_steps=324,
        )
        cd = etrain.build_wsd_cooldown_config(trunk, '/tmp/o/arm_wsd.pt')
        self.assertEqual(cd.run_name, 'arm_wsd_cooldown')
        self.assertEqual(cd.lr_schedule, 'wsd_sqrt')
        self.assertEqual(cd.epochs, 15)
        self.assertEqual(cd.warmup_steps, 0)
        self.assertEqual(cd.peak_lr, 3e-4)
        self.assertEqual(cd.min_lr, 0.0)
        self.assertEqual(cd.adam_beta2, 0.99)
        self.assertEqual(cd.patience, 0)
        self.assertEqual(cd.best_metric, 'unguided_illegal_share')
        self.assertEqual(cd.legality_steps, 324)
        self.assertEqual(cd.global_attn_every_n_layers, 1)
        self.assertEqual(cd.init_from_checkpoint, '/tmp/o/arm_wsd.pt')
        self.assertEqual(cd.cooldown_epochs, 0)
        self.assertEqual(cd.matched_epochs, (1, 5, 10, 15))

    def test_early_stopping_auto_launches_wsd_cooldown_from_lowest_illegal_share_with_resume_parity(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(37)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        # Trunk (patience=2):
        #   ep0: val=4.0, ung=(1.0, 1.0, 1.0)
        #   ep1: val=3.0, ung=(0.25, 0.0, 0.5)   <-- LOWEST UNGUIDED ILLEGAL SHARE (trunk best_epoch=1)
        #   ep2: val=2.0, ung=(0.75, 0.0, 2.0)   <-- LOWEST VAL LOSS (trunk best_val_loss_epoch=2)
        #   ep3: val=2.1, ung=(0.75, 0.0, 2.0)   (1/2 patience)
        #   ep4: val=2.2, ung=(0.75, 0.0, 2.0)   (2/2 patience -> early_stopping!)
        # Cooldown (3 epochs from trunk ep1 EMA weights):
        #   cd_ep0: val=3.0, ung=(0.25, 0.0, 0.5)
        #   cd_ep1: val=2.5, ung=(0.125, 0.0, 0.25)  <-- BEST COOLDOWN EPOCH (best_epoch=1)
        #   cd_ep2: val=2.1, ung=(0.25, 0.0, 0.5)
        #   cd_ep3: val=1.9, ung=(0.25, 0.0, 0.5)    <-- LOWEST COOLDOWN VAL LOSS (best_val_loss_epoch=3)
        all_vals = [4.0, 3.0, 2.0, 2.1, 2.2, 3.0, 2.5, 2.1, 1.9]
        all_ungs = [
            (1.0, 1.0, 1.0),
            (0.25, 0.0, 0.5),
            (0.75, 0.0, 2.0),
            (0.75, 0.0, 2.0),
            (0.75, 0.0, 2.0),
            (0.25, 0.0, 0.5),
            (0.125, 0.0, 0.25),
            (0.25, 0.0, 0.5),
            (0.25, 0.0, 0.5),
        ]

        def _make_eval_patches(start_idx: int):
            v_it = iter([self._fake_val(v) for v in all_vals[start_idx:]])
            u_it = iter(all_ungs[start_idx:])

            def _leg(*_a, **kw):
                ill, unr, err = next(u_it) if kw.get('ask') is None else (0.5, 0.0, 1.0)
                return self._fake_leg(ill, unr, err, kw['n_teams'])

            return v_it, _leg

        with tempfile.TemporaryDirectory() as tmp_full, tempfile.TemporaryDirectory() as tmp_res:
            base_cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', run_name='wsd_auto',
                epochs=8, global_batch=4, micro_batch=4, val_batch=2,
                peak_lr=3e-4, min_lr=3e-4, lr_schedule='wsd_constant', warmup_steps=1,
                adam_beta2=0.98, patience=2, cooldown_epochs=3, cooldown_beta2=0.99,
                seed=0, device='cpu', legality_teams=2, unguided_legality_teams=2,
                legality_steps=4, legality_batch=2, constraint_probe_teams=0,
                val_strata_t=(0.5,), matched_epochs=(1, 2), smoke=True,
            )

            # 1. Uninterrupted trunk + automatic early-stopped WSD cooldown.
            v_full, leg_full = _make_eval_patches(0)
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_full)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_full),
            ):
                rec_full = etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_full),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )

            self.assertEqual(rec_full['stop_reason'], 'early_stopping')
            self.assertEqual(rec_full['stopped_epoch'], 4)
            self.assertEqual(rec_full['best_epoch'], 1)
            self.assertEqual(rec_full['best_val_loss_epoch'], 2)
            self.assertIn('cooldown', rec_full)
            cd_summary = rec_full['cooldown']
            self.assertEqual(cd_summary['run_name'], 'wsd_auto_cooldown')
            self.assertEqual(cd_summary['init_from_epoch'], 1)
            self.assertEqual(cd_summary['best_epoch'], 1)
            self.assertEqual(cd_summary['best_val_loss_epoch'], 3)
            self.assertEqual(cd_summary['stopped_epoch'], 3)
            self.assertEqual(cd_summary['stop_reason'], 'epoch_cap')

            cd_json_full = json.loads((Path(tmp_full) / 'wsd_auto_cooldown.json').read_text())
            self.assertEqual(cd_json_full['config']['lr_schedule'], 'wsd_sqrt')
            self.assertAlmostEqual(cd_json_full['config']['adam_beta2'], 0.99)
            self.assertAlmostEqual(cd_json_full['config']['min_lr'], 0.0)
            self.assertEqual(cd_json_full['cooldown_source']['trunk_best_epoch'], 1)
            self.assertEqual(cd_json_full['cooldown_source']['trunk_stop_reason'], 'early_stopping')
            self.assertLess(cd_json_full['curves'][-1]['learning_rate'], cd_json_full['curves'][1]['learning_rate'])

            # Verify trunk ep1 EMA checkpoint (not ep2 lowest-loss!) was the exact handoff checkpoint.
            trunk_best = ckpt_io.load_checkpoint(Path(tmp_full) / 'wsd_auto.pt', trusted_objects=True, map_location='cpu')
            trunk_ep1 = ckpt_io.load_checkpoint(Path(tmp_full) / 'wsd_auto/wsd_auto_ep01.pt', trusted_objects=True, map_location='cpu')
            self.assertEqual(trunk_best['epoch'], 1)
            for k in trunk_best['model_state_dict']:
                self.assertTrue(torch.equal(trunk_best['model_state_dict'][k], trunk_ep1['model_state_dict'][k]))

            # 2. Interrupted mid-cooldown (cooldown_stop_after_epoch=1) then resumed (resume=True) -> exact parity!
            v_p1, leg_p1 = _make_eval_patches(0)
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_p1)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_p1),
            ):
                rec_p1 = etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_res, cooldown_stop_after_epoch=1),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )
            self.assertEqual(rec_p1['stop_reason'], 'early_stopping')
            self.assertEqual(rec_p1['cooldown']['stop_reason'], 'scheduled_stop')
            self.assertEqual(rec_p1['cooldown']['stopped_epoch'], 1)

            # 2b. Tampering with the trunk checkpoint triggers init_from_checkpoint_sha256 provenance mismatch.
            trunk_ckpt_path = Path(tmp_res) / 'wsd_auto.pt'
            orig_bytes = trunk_ckpt_path.read_bytes()
            try:
                trunk_ckpt_path.write_bytes(orig_bytes + b'tamper')
                with self.assertRaisesRegex(ValueError, 'init_from_checkpoint_sha256'):
                    etrain.train_ettin_mdlm(
                        base_cfg.with_updates(out_dir=tmp_res, resume=True),
                        model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                    )
            finally:
                trunk_ckpt_path.write_bytes(orig_bytes)

            v_p2, leg_p2 = _make_eval_patches(7)  # 5 trunk evals (0..4) + 2 cooldown evals (0..1) already done
            with (
                mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_p2)),
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_p2),
            ):
                rec_res = etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=tmp_res, resume=True),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                )

            self.assertEqual(rec_res['cooldown']['best_epoch'], rec_full['cooldown']['best_epoch'])
            self.assertEqual(rec_res['cooldown']['best_selection_key'], rec_full['cooldown']['best_selection_key'])
            self.assertEqual(rec_res['cooldown']['best_val_loss_epoch'], rec_full['cooldown']['best_val_loss_epoch'])
            self.assertEqual(rec_res['cooldown']['stop_reason'], 'epoch_cap')

            cd_full_ck = ckpt_io.load_checkpoint(Path(tmp_full) / 'wsd_auto_cooldown.pt', trusted_objects=True, map_location='cpu')
            cd_res_ck = ckpt_io.load_checkpoint(Path(tmp_res) / 'wsd_auto_cooldown.pt', trusted_objects=True, map_location='cpu')
            for k in cd_full_ck['model_state_dict']:
                self.assertTrue(torch.allclose(cd_full_ck['model_state_dict'][k], cd_res_ck['model_state_dict'][k], atol=1e-6), k)

            # 3. Scheduled stop during trunk does NOT trigger cooldown.
            with tempfile.TemporaryDirectory() as tmp_sched:
                v_s, leg_s = _make_eval_patches(0)
                with (
                    mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=lambda *_a, **_k: next(v_s)),
                    mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=leg_s),
                ):
                    rec_sched = etrain.train_ettin_mdlm(
                        base_cfg.with_updates(out_dir=tmp_sched, stop_after_epoch=1),
                        model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None,
                    )
                self.assertEqual(rec_sched['stop_reason'], 'scheduled_stop')
                self.assertNotIn('cooldown', rec_sched)
                self.assertFalse((Path(tmp_sched) / 'wsd_auto_cooldown.json').exists())

    def test_colab_supervisor_terminal_check_waits_for_wsd_cooldown(self) -> None:
        self.assertTrue(colab_sup._is_run_terminal({'stop_reason': 'early_stopping'}, cooldown_epochs=0))
        self.assertFalse(colab_sup._is_run_terminal({'stop_reason': 'early_stopping'}, cooldown_epochs=15))
        self.assertFalse(
            colab_sup._is_run_terminal(
                {'stop_reason': 'early_stopping', 'cooldown': {'stop_reason': 'running'}}, cooldown_epochs=15
            )
        )
        self.assertTrue(
            colab_sup._is_run_terminal(
                {'stop_reason': 'early_stopping', 'cooldown': {'stop_reason': 'epoch_cap'}}, cooldown_epochs=15
            )
        )

    def test_auto_wsd_cooldown_finishes_trunk_tracker_before_opening_cooldown_tracker(self) -> None:
        events: list[str] = []

        class _SpyTracker:
            def __init__(self, label: str) -> None:
                self.label = label
                self.finished = False

            def log_epoch(self, *args, **kwargs) -> None:
                pass

            def log_summary(self, *args, **kwargs) -> None:
                pass

            def update_config(self, *args, **kwargs) -> None:
                pass

            def metadata(self) -> dict[str, str]:
                return {'run_id': f'{self.label}_id'}

            def finish(self) -> None:
                if not self.finished:
                    self.finished = True
                    events.append(f'finish:{self.label}')

        @contextlib.contextmanager
        def _cd_factory(cd_cfg):
            events.append(f'open:{cd_cfg.run_name}')
            cd_tr = _SpyTracker('cooldown')
            try:
                yield cd_tr
            finally:
                cd_tr.finish()

        tok, dataset = self._tiny_dataset()
        torch.manual_seed(41)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)
        trunk_tracker = _SpyTracker('trunk')
        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                run_name='wsd_tr', epochs=1, global_batch=4, micro_batch=4, val_batch=2,
                peak_lr=1e-3, min_lr=1e-3, lr_schedule='wsd_constant', warmup_steps=0,
                patience=3, best_metric='unguided_illegal_share', stop_metric='val_loss',
                cooldown_epochs=1, cooldown_beta2=0.99,
                legality_teams=2, unguided_legality_teams=2, legality_steps=2, legality_batch=2,
                constraint_probe_teams=0, shuffle_slots=False, shuffle_moves=False, val_shuffle_slots=False,
                val_strata_t=(0.5,), matched_epochs=(1,), seed=0, device='cpu', smoke=True,
            )
            etrain.train_ettin_mdlm(
                cfg, model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                validate_fn=lambda _p: None, tracker=trunk_tracker, cooldown_tracker_factory=_cd_factory,
            )
        self.assertTrue(trunk_tracker.finished)
        self.assertEqual(events[:2], ['finish:trunk', 'open:wsd_tr_cooldown'])

    def test_supervisor_terminal_trunk_backup_cooldown_retry_and_selective_upload(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            arm = 'ettin_wsd'
            local_arm_dir = runs_root / arm
            local_arm_dir.mkdir(parents=True)

            # 1) sync_epoch_files forces verified .pt + _resume.pt on trunk terminal transition
            # even when ep=80 (80 % 3 != 0) and best_epoch=42 != 80 and require_terminal=False.
            (local_arm_dir / f'{arm}.json').write_text(json.dumps({'stopped_epoch': 79, 'stop_reason': 'running'}))
            downloaded: list[str] = []

            def _fake_colab_trunk(args, **kwargs):
                if args[0] == 'download':
                    remote, local_dst = args[3], Path(args[4])
                    downloaded.append(remote)
                    if remote.endswith(f'/{arm}.json'):
                        local_dst.write_text(json.dumps({
                            'stopped_epoch': 80, 'stop_reason': 'epoch_cap',
                            'best_epoch': 42, 'best_illegal_share': 0.25,
                            'curves': [{'epoch': 80}],
                        }))
                    else:
                        local_dst.write_bytes(b'ckpt-bytes')
                return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

            vm_trunk = colab_transport.ColabSession('sess', colab_transport.FakeColabCli(_fake_colab_trunk))
            ep, _ = colab_sup.sync_epoch_files(
                vm_trunk, arm, local_arm_dir, runs_root, 79, {1, 80}, require_terminal=False,
            )
            self.assertEqual(ep, 80)
            self.assertIn(f'/content/outputs/{arm}/{arm}.pt', downloaded)
            self.assertIn(f'/content/outputs/{arm}/{arm}_resume.pt', downloaded)
            self.assertEqual(json.loads((local_arm_dir / f'{arm}.json').read_text())['stop_reason'], 'epoch_cap')

            # 2) _sync_cooldown_files does NOT promote json_local when .pt download fails,
            # so a subsequent poll retries and succeeds once downloads pass.
            cd_stem = f'{arm}_cooldown'
            fail_pt = {'active': True}
            cd_downloads: list[str] = []

            def _fake_colab_cd(args, **kwargs):
                if args[0] == 'download':
                    remote, local_dst = args[3], Path(args[4])
                    cd_downloads.append(remote)
                    if remote.endswith(f'/{cd_stem}.json'):
                        local_dst.write_text(json.dumps({
                            'stopped_epoch': 2, 'stop_reason': 'running',
                            'best_epoch': 2, 'best_illegal_share': 0.2,
                            'curves': [{'epoch': 1}, {'epoch': 2}],
                        }))
                        return subprocess.CompletedProcess(args, 0, stdout='', stderr='')
                    if remote.endswith(f'/{cd_stem}.pt') and fail_pt['active']:
                        return subprocess.CompletedProcess(args, 1, stdout='', stderr='transient err')
                    local_dst.write_bytes(b'ok')
                return subprocess.CompletedProcess(args, 0, stdout='', stderr='')

            cli_cd = colab_transport.FakeColabCli(_fake_colab_cd)
            vm_cd = colab_transport.ColabSession('sess', cli_cd)
            colab_sup._sync_cooldown_files(vm_cd, arm, local_arm_dir)
            self.assertFalse((local_arm_dir / f'{cd_stem}.json').exists())
            self.assertFalse(any(c.argv[0] == 'exec' and '*.wandb' in (c.stdin_text or '') for c in cli_cd.calls))

            fail_pt['active'] = False
            colab_sup._sync_cooldown_files(vm_cd, arm, local_arm_dir)
            self.assertTrue((local_arm_dir / f'{cd_stem}.json').exists())
            self.assertIn(f'/content/outputs/{arm}/{cd_stem}_wandb_id.txt', cd_downloads)
            wb_pulls = [c for c in cli_cd.calls if c.argv[0] == 'exec' and '*.wandb' in (c.stdin_text or '')]
            self.assertEqual(len(wb_pulls), 1)

            # Unchanged epoch skips redundant checkpoint downloads.
            cd_downloads.clear()
            colab_sup._sync_cooldown_files(vm_cd, arm, local_arm_dir)
            self.assertEqual(cd_downloads, [f'/content/outputs/{arm}/{cd_stem}.json'])

            # 3) ensure_remote_resume_state uploads ONLY cooldown when trunk_ok=True and cd_ok=False.
            uploaded_stems: list[str] = []
            vm_res = colab_transport.ColabSession(
                'sess',
                colab_transport.FakeColabCli(
                    lambda a, **_kw: subprocess.CompletedProcess(
                        a, 0, stdout='REMOTE_STATE has_resume=1 ep=80 has_cd=0 cd_ep=-1\n', stderr='',
                    )
                ),
            )
            with mock.patch.object(
                colab_sup, '_upload_arm_resume_files',
                side_effect=lambda _vm, _a, stem, _d: uploaded_stems.append(stem),
            ):
                changed = colab_sup.ensure_remote_resume_state(
                    vm_res, arm, local_arm_dir, cooldown_epochs=15,
                )
            self.assertTrue(changed)
            self.assertEqual(uploaded_stems, [cd_stem])


class RandomOrderUnguided619Test(unittest.TestCase):
    """CPU unit tests for #619: LLaDA Algorithm 4 random-order unguided validation sampling."""

    def _tiny_dataset(self) -> tuple[FakeEttinTokenizer, dict[str, Any]]:
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(6)], axis=0)
        ws = np.linspace(0.3, 0.7, 6, dtype=np.float32)
        dataset = {
            'sha256': 'test-sha-619',
            'train_x': rows[:4],
            'train_w': ws[:4],
            'val_x': rows[4:],
            'val_w': ws[4:],
        }
        return tok, dataset

    def test_random_order_breaks_pad_lockin_preserves_invariants_and_batch_invariance(self) -> None:
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab)
        torch.manual_seed(619)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        # Bias the head so half of the model's outputs strongly favor [PAD] (highest probability),
        # while the other half favor a non-pad token with lower probability.
        with torch.no_grad():
            model.decoder.weight.zero_()
            model.decoder.bias.fill_(-8.0)
            model.decoder.bias[tok.pad_token_id] = 6.0
            content_tok = tok('Incineroar', add_special_tokens=False)['input_ids'][0]
            model.decoder.bias[content_tok] = 5.2

        cond_row = torch.from_numpy(batcher.blank_canvas_ids(None))
        canvas = cond_row.unsqueeze(0).expand(4, -1)
        slot_set = set(batcher.slot_indices)
        visible_idx = [i for i in range(len(cond_row)) if i not in slot_set]

        with self.assertRaisesRegex(ValueError, 'decoding_order'):
            esample.sample_ettin_mdlm(
                model, canvas[:1], batcher.slot_indices, mask_id=batcher.mask_id,
                guidance=1.0, steps=4, row_seeds=[123], decoding_order='bogus',
            )
        with self.assertRaisesRegex(ValueError, 'cannot combine'):
            esample.sample_ettin_mdlm(
                model, canvas[:1], batcher.slot_indices, mask_id=batcher.mask_id,
                canvas_uncond=canvas[:1], guidance=1.0, steps=4, row_seeds=[123],
                decoding_order='random', confidence_source='uncond',
            )

        out_conf = esample.sample_ettin_mdlm(
            model, canvas, batcher.slot_indices, mask_id=batcher.mask_id,
            guidance=1.0, temperature=1.0, steps=16, row_seeds=[77, 78, 79, 80], decoding_order='confidence',
        )
        out_rand = esample.sample_ettin_mdlm(
            model, canvas, batcher.slot_indices, mask_id=batcher.mask_id,
            guidance=1.0, temperature=1.0, steps=16, row_seeds=[77, 78, 79, 80], decoding_order='random',
        )
        out_rand_src = esample.sample_ettin_mdlm(
            model, canvas, batcher.slot_indices, mask_id=batcher.mask_id,
            guidance=1.0, temperature=1.0, steps=16, row_seeds=[77, 78, 79, 80], confidence_source='random',
        )
        self.assertTrue(torch.equal(out_rand.ids, out_rand_src.ids))
        self.assertTrue(torch.equal(out_rand.commit_rank, out_rand_src.commit_rank))
        # Invariants: zero [MASK] remaining, prompt/visible tokens never overwritten, valid commit ranks.
        self.assertEqual(int((out_rand.ids == tok.mask_token_id).sum().item()), 0)
        for row_idx in range(4):
            self.assertEqual(
                out_rand.ids[row_idx, visible_idx].tolist(),
                cond_row[visible_idx].tolist(),
            )
            self.assertTrue((out_rand.commit_rank[row_idx] >= 0).all().item())
        # Under confidence order, [PAD] commits strictly earlier than content; random order removes that skew.
        conf_diag = esample.summarize_pad_diagnostics(
            out_conf.ids, out_conf.commit_rank, batcher.slots, pad_id=batcher.pad_id,
        )
        rand_diag = esample.summarize_pad_diagnostics(
            out_rand.ids, out_rand.commit_rank, batcher.slots, pad_id=batcher.pad_id,
        )
        # Under confidence order, [PAD] locks in early (high pad_token_share & huge content-minus-pad rank gap);
        # random order removes both the [PAD] over-emission and the commit-rank skew.
        conf_gap = conf_diag['mean_content_commit_rank_norm'] - conf_diag['mean_pad_commit_rank_norm']
        rand_gap = abs(rand_diag['mean_content_commit_rank_norm'] - rand_diag['mean_pad_commit_rank_norm'])
        self.assertGreater(conf_gap, 0.30)
        self.assertLess(rand_gap, 0.10)
        self.assertGreater(conf_diag['pad_token_share'], rand_diag['pad_token_share'] + 0.15)

        # Exact batch-size invariance (legality_batch = 1 vs 4) under decoding_order='random'.
        leg_b1 = esample.evaluate_epoch_legality(
            model, batcher, lambda _p: 'invalid',
            device=torch.device('cpu'), n_teams=4, ask=None, guidance=1.0,
            steps=8, seed=12345, batch_size=1, decoding_order='random', keep_samples=4,
        )
        leg_b4 = esample.evaluate_epoch_legality(
            model, batcher, lambda _p: 'invalid',
            device=torch.device('cpu'), n_teams=4, ask=None, guidance=1.0,
            steps=8, seed=12345, batch_size=4, decoding_order='random', keep_samples=4,
        )
        self.assertEqual(leg_b1['decoding_order'], 'random')
        self.assertEqual(leg_b4['decoding_order'], 'random')
        self.assertEqual(
            [p['raw_text'] for p in leg_b1['sample_previews']],
            [p['raw_text'] for p in leg_b4['sample_previews']],
        )
        for k in ('illegal_share', 'unreadable_share', 'errors_per_team',
                  'mean_pad_commit_rank_norm', 'mean_content_commit_rank_norm'):
            self.assertEqual(leg_b1[k], leg_b4[k], k)

    def test_end_to_end_defaults_random_unguided_resume_parity_and_legacy_fallback(self) -> None:
        args = etrain.build_arg_parser().parse_args(['--table', 'dummy.npz', '--out-dir', 'out'])
        parsed = etrain.config_from_args(args)
        self.assertEqual(parsed.guided_decoding_order, 'confidence')
        self.assertEqual(parsed.unguided_decoding_order, 'random')

        tok, dataset = self._tiny_dataset()
        torch.manual_seed(6190)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        real_eval = esample.evaluate_epoch_legality
        seen_calls: list[tuple[float | None, float, str]] = []

        def _spy_eval(*a, **kw):
            seen_calls.append((kw.get('ask'), float(kw.get('guidance', 1.0)), str(kw.get('decoding_order'))))
            return real_eval(*a, **kw)

        with tempfile.TemporaryDirectory() as tmp:
            base_cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory',
                run_name='rand619', epochs=2, global_batch=4, micro_batch=4, val_batch=2,
                peak_lr=1e-3, min_lr=1e-4, warmup_steps=0, patience=0,
                legality_teams=2, unguided_legality_teams=2, legality_steps=4, legality_batch=2,
                guided_legality_mode='every', constraint_probe_teams=0, shuffle_slots=False, shuffle_moves=False, val_shuffle_slots=False,
                val_strata_t=(0.5,), matched_epochs=(1, 2), seed=0, device='cpu', smoke=True,
            )
            full_dir = Path(tmp) / 'full'
            with mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_spy_eval):
                rec_full = etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=str(full_dir)),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                    validate_fn=lambda _p: None,
                )
            self.assertEqual(rec_full['guided_decoding_order'], 'confidence')
            self.assertEqual(rec_full['unguided_decoding_order'], 'random')
            self.assertTrue(any(ask is not None and order == 'confidence' for ask, _, order in seen_calls))
            self.assertTrue(any(ask is None and order == 'random' for ask, _, order in seen_calls))
            for row in rec_full['curves']:
                self.assertEqual(row['decoding_order'], 'confidence')
                self.assertEqual(row['unguided_legality']['decoding_order'], 'random')

            ckpt_full = ckpt_io.load_checkpoint(full_dir / 'rand619.pt', trusted_objects=True, map_location='cpu')
            self.assertEqual(ckpt_full['guided_decoding_order'], 'confidence')
            self.assertEqual(ckpt_full['unguided_decoding_order'], 'random')

            # Interrupt after epoch 1 and resume to epoch 2 under default random order -> exact parity.
            res_dir = Path(tmp) / 'resumed'
            etrain.train_ettin_mdlm(
                base_cfg.with_updates(out_dir=str(res_dir), stop_after_epoch=1),
                model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                validate_fn=lambda _p: None,
            )
            rec_res = etrain.train_ettin_mdlm(
                base_cfg.with_updates(out_dir=str(res_dir), resume=True),
                model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                validate_fn=lambda _p: None,
            )
            self.assertEqual(rec_full['best_epoch'], rec_res['best_epoch'])
            self.assertEqual(rec_full['best_selection_key'], rec_res['best_selection_key'])
            self.assertEqual(len(rec_full['curves']), len(rec_res['curves']))
            self.assertAlmostEqual(
                rec_full['curves'][-1]['unguided_legality']['illegal_share'],
                rec_res['curves'][-1]['unguided_legality']['illegal_share'],
            )

            # Resuming a 'random' run with --unguided-decoding-order confidence MUST raise ValueError.
            with self.assertRaisesRegex(ValueError, 'unguided_decoding_order'):
                etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=str(res_dir), resume=True, unguided_decoding_order='confidence'),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                    validate_fn=lambda _p: None,
                )

            # Legacy resume file omitting unguided_decoding_order defaults to 'confidence':
            # rejected under default 'random', allowed with explicit 'confidence'.
            res_pt = res_dir / 'rand619_resume.pt'
            raw_res = ckpt_io.load_checkpoint(res_pt, trusted_objects=True, map_location='cpu')
            raw_res['provenance'].pop('unguided_decoding_order', None)
            raw_res['epoch'] = 1
            raw_res['curves'] = raw_res['curves'][:2]
            raw_res['terminal_stop_reason'] = None
            etrain.eckpt.atomic_save_torch(res_pt, raw_res)
            with self.assertRaisesRegex(ValueError, 'unguided_decoding_order'):
                etrain.train_ettin_mdlm(
                    base_cfg.with_updates(out_dir=str(res_dir), resume=True),
                    model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                    validate_fn=lambda _p: None,
                )
            rec_leg = etrain.train_ettin_mdlm(
                base_cfg.with_updates(out_dir=str(res_dir), resume=True, unguided_decoding_order='confidence'),
                model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                validate_fn=lambda _p: None,
            )
            self.assertEqual(rec_leg['unguided_decoding_order'], 'confidence')


class _RecordingWandbTracker:
    """Minimal W&B tracker double recording flat epoch metrics and final summaries."""

    run = None

    def __init__(self, run_id: str | None = None) -> None:
        self._run_id = run_id
        self.logged_metrics: list[dict[str, Any]] = []
        self.logged_summary: dict[str, Any] = {}

    def start(self, **_kw):
        return self

    def metadata(self):
        return {'run_id': self._run_id, 'mode': 'offline'} if self._run_id else None

    def log_epoch(self, entry, **kw):
        self.logged_metrics.append(wandb_track.epoch_metrics(entry, **kw))

    def log_summary(self, info, **kw):
        self.logged_summary.update(wandb_track.summary_metrics(info, **kw))


class _ConfigRecordingTracker(_RecordingWandbTracker):
    """`_RecordingWandbTracker` that also keeps the W&B config passed to `start`."""

    def __init__(self) -> None:
        super().__init__()
        self.config: dict[str, Any] = {}

    def start(self, **kw):
        self.config.update(kw.get('config') or {})
        return self


class WeightsMode629Test(unittest.TestCase):
    """CPU trainer tests for `--weights-mode` (#629): step order, autocast split, resume and grad-norm logging."""

    BF16_MODES = ('bf16_sr', 'bf16_master', 'bf16_nearest', 'bf16_full')

    @staticmethod
    def _tiny_dataset() -> tuple[FakeEttinTokenizer, dict[str, Any]]:
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(10)], axis=0)
        ws = np.linspace(0.2, 0.7, 10, dtype=np.float32)
        return tok, {
            'sha256': 'weights_mode_629_sha',
            'train_x': rows[:8], 'train_w': ws[:8],
            'val_x': rows[8:], 'val_w': ws[8:],
            'n_val_nats_excluded': 0,
        }

    @staticmethod
    def _cfg(out_dir: str, mode: str, **overrides: Any) -> etrain.TrainConfig:
        base_cfg = etrain.TrainConfig(
            scale='17m', init_mode='random', table_path='in_memory', out_dir=out_dir, run_name='wm629',
            epochs=2, global_batch=4, micro_batch=4, val_batch=2, peak_lr=1e-3, min_lr=1e-4, warmup_steps=1,
            patience=0, seed=3, device='cpu', legality_teams=2, legality_steps=4, legality_batch=2,
            val_strata_t=(0.5,), matched_epochs=(1,), constraint_probe_teams=0, weights_mode=mode,
        )
        return base_cfg.with_updates(**overrides) if overrides else base_cfg

    @staticmethod
    def _model(tok: FakeEttinTokenizer) -> TinyModernBertForMaskedLM:
        torch.manual_seed(6290)
        return TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

    def _train(self, cfg: etrain.TrainConfig, tok: FakeEttinTokenizer, dataset: dict[str, Any], **kw: Any):
        model = self._model(tok)
        with contextlib.redirect_stdout(io.StringIO()):
            record = etrain.train_ettin_mdlm(
                cfg, model=model, tokenizer=tok, dataset=dataset, validate_fn=lambda _p: None, **kw,
            )
        return record, model

    def test_default_fp32_epoch_matches_pre_629_step_sequence_bit_for_bit(self) -> None:
        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(tmp, 'fp32')
            self.assertEqual(etrain.TrainConfig().weights_mode, 'fp32')

            def build() -> Any:
                return etrain._build_run_context(
                    cfg, model=self._model(tok), tokenizer=tok, dataset=dataset, tracker=None, t_start=0.0,
                )

            new_ctx, legacy_ctx = build(), build()
            self.assertIs(new_ctx.train_objective, new_ctx.objective)
            self.assertFalse(new_ctx.accelerator['train_amp_bf16'])
            self.assertIsInstance(new_ctx.optimizer, torch.optim.AdamW)
            metrics, step, _lr, norms = etrain._train_one_epoch(
                new_ctx, step=0, epoch_rng=np.random.default_rng(11), mask_gen=torch.Generator().manual_seed(12),
            )

            # The pre-#629 `_train_one_epoch` body, run on an identical context with its own AdamW.
            ctx = legacy_ctx
            assert cfg.peak_lr is not None
            optimizer = etrain.build_optimizer(ctx.net, lr=cfg.peak_lr, weight_decay=cfg.weight_decay, beta2=cfg.adam_beta2)
            epoch_rng, mask_gen = np.random.default_rng(11), torch.Generator().manual_seed(12)
            ctx.net.train()
            perm = epoch_rng.permutation(len(ctx.train_x))
            acc = eobj.LossAccumulator()
            legacy_step, last_norm = 0, None
            for start in range(0, len(ctx.train_x), cfg.global_batch):
                idx = perm[start:start + cfg.global_batch]
                batch, _, _ = ctx.batcher.assemble(
                    ctx.train_x[idx], ctx.train_w[idx], shuffle_slots=cfg.shuffle_slots,
                    shuffle_moves=cfg.shuffle_moves, label_noise=cfg.label_noise, ask_dropout=cfg.ask_dropout,
                    rng=epoch_rng, pin_memory=False,
                )
                optimizer.zero_grad(set_to_none=True)
                ctx.objective.accumulate_step(
                    ctx.net, batch, micro_batch=cfg.micro_batch, generator=mask_gen, acc=acc, backward=True,
                    track_strata=True, materialize_metrics=False,
                )
                for group in optimizer.param_groups:
                    group['lr'] = float(ctx.lr_at(legacy_step))
                last_norm = torch.nn.utils.clip_grad_norm_(ctx.net_params, cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                legacy_step += 1
                etrain.update_ema(
                    ctx.ema_net, ctx.net, step=legacy_step, decay=cfg.ema_decay,
                    ema_params=ctx.ema_params, model_params=ctx.net_params,
                )
            legacy_metrics = acc.finalize()

            self.assertEqual(step, legacy_step)
            self.assertEqual(metrics['loss'], legacy_metrics['loss'])
            assert last_norm is not None
            self.assertEqual(norms['grad_norm'], float(last_norm))
            for name, value in new_ctx.net.state_dict().items():
                self.assertTrue(torch.equal(value, legacy_ctx.net.state_dict()[name]), name)
            for name, value in new_ctx.ema_net.state_dict().items():
                self.assertTrue(torch.equal(value, legacy_ctx.ema_net.state_dict()[name]), name)

    def test_bf16_modes_keep_bf16_params_float32_ema_and_log_weights_mode_and_grad_norm_stats(self) -> None:
        tok, dataset = self._tiny_dataset()
        for mode in ('fp32', *self.BF16_MODES):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                tracker = _ConfigRecordingTracker()
                record, model = self._train(self._cfg(tmp, mode), tok, dataset, tracker=tracker)
                want = torch.float32 if mode == 'fp32' else torch.bfloat16
                self.assertTrue(all(p.dtype == want for p in model.parameters()))
                # Checkpoints store the EMA as float32 in every mode, including bf16_full's bfloat16 EMA (exact upcast).
                for name in ('wm629.pt', 'wm629_final.pt'):
                    ema = ckpt_io.load_checkpoint(Path(tmp) / name, trusted_objects=True, map_location='cpu')
                    self.assertTrue(all(v.dtype == torch.float32 for v in ema['model_state_dict'].values()))
                resume = ckpt_io.load_checkpoint(Path(tmp) / 'wm629_resume.pt', trusted_objects=True, map_location='cpu')
                self.assertTrue(all(v.dtype == torch.float32 for v in resume['model_state_dict'].values()))
                self.assertTrue(all(v.dtype == torch.float32 for v in resume['ema_state_dict'].values()))
                self.assertEqual(resume['provenance']['weights_mode'], mode)
                if mode == 'fp32':
                    self.assertNotIn('precision_state', resume)
                    self.assertEqual(set(resume['optimizer_state_dict']), {'state', 'param_groups'})
                else:
                    self.assertNotIn('optimizer_state_dict', resume)
                    self.assertEqual(resume['precision_state']['weights_mode'], mode)
                self.assertEqual(record['weights_mode'], mode)
                self.assertEqual(record['config']['weights_mode'], mode)
                self.assertEqual(record['accelerator']['weights_mode'], mode)
                self.assertEqual(tracker.config['accel_weights_mode'], mode)
                trained = [c for c in record['curves'] if c['epoch'] > 0]
                self.assertEqual(len(trained), 2)
                for row in trained:
                    self.assertTrue(math.isfinite(row['train_loss']))
                    self.assertTrue(0.0 < row['grad_norm_mean'] <= row['grad_norm_max'])
                    self.assertLessEqual(row['grad_norm'], row['grad_norm_max'])
                logged = [m for m in tracker.logged_metrics if m.get('optimizer_step', 0) > 0]
                self.assertTrue(logged and all('grad_norm_mean' in m and 'grad_norm_max' in m for m in logged))

    def test_grad_norm_tracker_mean_and_max_match_the_observed_norms(self) -> None:
        tracker = etrain._GradNormTracker()
        self.assertEqual(tracker.summary(), {'grad_norm': 0.0, 'grad_norm_mean': 0.0, 'grad_norm_max': 0.0})
        for value in (3.0, 7.0, 2.0):
            tracker.observe(torch.tensor(value))
        self.assertEqual(tracker.summary(), {'grad_norm': 2.0, 'grad_norm_mean': 4.0, 'grad_norm_max': 7.0})

    def test_training_forward_drops_autocast_in_bf16_modes_while_evaluation_keeps_it(self) -> None:
        tok, dataset = self._tiny_dataset()
        real_amp_context = eobj._amp_context
        real_legality = esample.evaluate_epoch_legality
        for mode in ('fp32', 'bf16_master', 'bf16_sr', 'bf16_full'):
            calls: list[tuple[bool, bool]] = []
            legality_amp: list[bool] = []

            def amp_spy(device: torch.device, use_amp_bf16: bool, _calls: list = calls) -> Any:
                _calls.append((torch.is_grad_enabled(), bool(use_amp_bf16)))
                return real_amp_context(device, use_amp_bf16)

            def legality_spy(*args: Any, _seen: list = legality_amp, **kw: Any) -> Any:
                _seen.append(bool(kw['use_amp_bf16']))
                return real_legality(*args, **kw)

            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(etrain.eckpt, 'resolve_amp_bf16', return_value=True), \
                    mock.patch.object(eobj, '_amp_context', amp_spy), \
                    mock.patch.object(esample, 'evaluate_epoch_legality', legality_spy):
                record, _ = self._train(self._cfg(tmp, mode, constraint_probe_teams=4), tok, dataset)
                train_flags = {flag for grad, flag in calls if grad}
                eval_flags = {flag for grad, flag in calls if not grad}
                self.assertEqual(train_flags, {mode == 'fp32'})
                self.assertEqual(eval_flags, {True})
                self.assertEqual(set(legality_amp), {True})
                self.assertEqual(record['amp_dtype'], 'bfloat16')
                self.assertEqual(record['accelerator']['train_amp_bf16'], mode == 'fp32')

    def test_resume_continues_exactly_like_an_uninterrupted_run_in_every_mode(self) -> None:
        tok, dataset = self._tiny_dataset()
        for mode in ('fp32', *self.BF16_MODES):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                full_dir, split_dir = Path(tmp) / 'full', Path(tmp) / 'split'
                full, full_model = self._train(self._cfg(str(full_dir), mode), tok, dataset)
                self._train(self._cfg(str(split_dir), mode, stop_after_epoch=1), tok, dataset)
                resumed, resumed_model = self._train(self._cfg(str(split_dir), mode, resume=True), tok, dataset)
                self.assertEqual([c['epoch'] for c in resumed['curves']], [0, 1, 2])
                for key in ('train_loss', 'val_loss', 'grad_norm', 'grad_norm_mean', 'grad_norm_max'):
                    self.assertEqual(resumed['curves'][-1][key], full['curves'][-1][key], key)
                for name, value in full_model.state_dict().items():
                    self.assertTrue(torch.equal(value, resumed_model.state_dict()[name]), name)
                for stem in ('wm629_final.pt', 'wm629_resume.pt'):
                    a = ckpt_io.load_checkpoint(full_dir / stem, trusted_objects=True, map_location='cpu')
                    b = ckpt_io.load_checkpoint(split_dir / stem, trusted_objects=True, map_location='cpu')
                    for name, value in a['model_state_dict'].items():
                        self.assertTrue(torch.equal(value, b['model_state_dict'][name]), f'{stem}:{name}')

    def test_cross_mode_resume_raises_and_pre_629_fp32_resume_file_still_loads(self) -> None:
        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            sr_dir, fp32_dir = Path(tmp) / 'sr', Path(tmp) / 'fp32'
            self._train(self._cfg(str(sr_dir), 'bf16_sr', stop_after_epoch=1), tok, dataset)
            for other in ('fp32', 'bf16_master', 'bf16_nearest', 'bf16_full'):
                with self.subTest(saved='bf16_sr', target=other), self.assertRaisesRegex(ValueError, 'weights_mode'):
                    self._train(self._cfg(str(sr_dir), other, resume=True), tok, dataset)

            self._train(self._cfg(str(fp32_dir), 'fp32', stop_after_epoch=1), tok, dataset)
            resume_path = fp32_dir / 'wm629_resume.pt'
            legacy = ckpt_io.load_checkpoint(resume_path, trusted_objects=True, map_location='cpu')
            legacy.pop('weights_mode')
            legacy['provenance'].pop('weights_mode')
            torch.save(legacy, resume_path)
            with self.assertRaisesRegex(ValueError, 'weights_mode'):
                self._train(self._cfg(str(fp32_dir), 'bf16_master', resume=True), tok, dataset)
            resumed, _ = self._train(self._cfg(str(fp32_dir), 'fp32', resume=True), tok, dataset)
            self.assertEqual([c['epoch'] for c in resumed['curves']], [0, 1, 2])

    def test_vram_autotune_probes_training_on_bf16_net_and_evaluation_on_float32_ema(self) -> None:
        tok, dataset = self._tiny_dataset()
        batcher = edata.EttinFastBatcher(tok)
        model = self._model(tok).train()
        precision = eprec.build_weight_precision(model, mode='bf16_master', lr=1e-3, weight_decay=0.01)
        ema = precision.build_ema_model()
        eval_objective = eobj.EttinMdlmObjective(batcher, device='cpu', use_amp_bf16=True)
        train_objective = eobj.EttinMdlmObjective(batcher, device='cpu', use_amp_bf16=False)
        knobs = etrain.make_cuda_vram_knobs(
            model, batcher, dataset['train_x'], dataset['train_w'], dataset['val_x'], dataset['val_w'],
            objective=eval_objective, global_batch=4, base_micro_batch=2, base_val_batch=2,
            base_legality_batch=2, legality_teams=2, val_strata_t=(0.5,),
            optimizer=precision.optimizer, train_objective=train_objective, eval_model=ema,
        )
        seen: list[tuple[str, torch.dtype, bool]] = []
        real_loss, real_sample = eobj._compute_mdlm_loss_device, esample.sample_ettin_mdlm

        def loss_spy(net: Any, *args: Any, **kw: Any) -> Any:
            seen.append(('loss', next(net.parameters()).dtype, bool(kw.get('use_amp_bf16'))))
            return real_loss(net, *args, **kw)

        def sample_spy(net: Any, *args: Any, **kw: Any) -> Any:
            seen.append(('sample', next(net.parameters()).dtype, bool(kw.get('use_amp_bf16'))))
            return real_sample(net, *args, **kw)

        with mock.patch.object(eobj, '_compute_mdlm_loss_device', loss_spy), \
                mock.patch.object(esample, 'sample_ettin_mdlm', sample_spy):
            for knob in knobs:
                assert knob.workload is not None
                knob.workload(knob.base)
        self.assertEqual(seen[0], ('loss', torch.bfloat16, False))  # training workload: bf16 net, no autocast
        self.assertEqual(set(seen[1:]), {('loss', torch.float32, True), ('sample', torch.float32, True)})
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_run_context_ema_is_bf16_only_in_bf16_full(self) -> None:
        tok, dataset = self._tiny_dataset()
        for mode in ('fp32', *self.BF16_MODES):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                ctx = etrain._build_run_context(
                    self._cfg(tmp, mode), model=self._model(tok), tokenizer=tok, dataset=dataset, tracker=None,
                    t_start=0.0,
                )
                want = torch.bfloat16 if mode == 'bf16_full' else torch.float32
                self.assertTrue(all(p.dtype == want for p in ctx.ema_net.parameters()))
                self.assertTrue(all(p.dtype == want for p in ctx.ema_params))

    def test_bf16_modes_refuse_mps(self) -> None:
        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            for mode in self.BF16_MODES:
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'MPS'):
                    self._train(self._cfg(tmp, mode, device='mps'), tok, dataset)

    def test_cooldown_from_bf16_trunk_inherits_mode_and_starts_from_float32_weights(self) -> None:
        tok, dataset = self._tiny_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._cfg(
                tmp, 'bf16_master', lr_schedule='wsd_constant', min_lr=1e-3, cooldown_epochs=1, epochs=1,
            )
            record, _ = self._train(cfg, tok, dataset)
            self.assertEqual(record['cooldown']['stop_reason'], 'epoch_cap')
            cooldown = json.loads((Path(tmp) / 'wm629_cooldown.json').read_text())
            self.assertEqual(cooldown['weights_mode'], 'bf16_master')
            self.assertEqual(cooldown['config']['init_from_checkpoint'], str(Path(tmp) / 'wm629.pt'))


class GuidedLegalityCadence623Test(unittest.TestCase):
    """End-to-end CPU tests for optional/strided guided legality while keeping every-epoch unguided legality (#623)."""

    @staticmethod
    def _tiny_dataset() -> tuple[FakeEttinTokenizer, dict[str, Any]]:
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        rows = np.stack([_synthetic_row(vocab, offset=i) for i in range(6)], axis=0)
        ws = np.linspace(0.3, 0.7, 6, dtype=np.float32)
        return tok, {
            'sha256': 'guided_cadence_sha',
            'train_x': rows[:4], 'train_w': ws[:4],
            'val_x': rows[4:], 'val_w': ws[4:],
            'n_val_nats_excluded': 0,
        }

    def test_default_guided_off_skips_guided_logs_full_unguided_json_wandb_and_console(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(6230)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        real_eval = esample.evaluate_epoch_legality
        calls: list[tuple[float | None, float, str]] = []

        def _spy_eval(*a, **kw):
            calls.append((kw.get('ask'), float(kw.get('guidance', 1.0)), str(kw.get('decoding_order'))))
            return real_eval(*a, **kw)

        tracker = _RecordingWandbTracker(run_id='g623_off')

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                run_name='g623_off', epochs=2, global_batch=4, micro_batch=4, val_batch=2,
                peak_lr=1e-3, min_lr=1e-4, warmup_steps=0, patience=0,
                legality_teams=2, legality_steps=4, legality_batch=2,
                constraint_probe_teams=0, shuffle_slots=False, shuffle_moves=False, val_shuffle_slots=False,
                val_strata_t=(0.5,), matched_epochs=(1, 2), seed=0, device='cpu', smoke=True,
            )
            with (
                mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_spy_eval),
                contextlib.redirect_stdout(buf),
            ):
                rec = etrain.train_ettin_mdlm(
                    cfg, model=model, tokenizer=tok, dataset=dataset,
                    validate_fn=lambda _p: None, tracker=tracker,
                )

        # Strictly unguided (ask=None, g=1.0, random) on epochs 0, 1, 2; zero guided calls.
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(ask is None and g == 1.0 and order == 'random' for ask, g, order in calls))
        self.assertEqual(rec['guided_legality_mode'], 'off')
        self.assertIsNone(rec['guided_legality_every'])
        self.assertEqual(len(rec['curves']), 3)
        for row in rec['curves']:
            self.assertFalse(row['guided_legality_evaluated'])
            self.assertEqual(row['guided_legality_seconds'], 0.0)
            self.assertNotIn('illegal_share', row)
            self.assertNotIn('rule_shares', row)
            ung = row['unguided_legality']
            self.assertEqual(set(ung['rule_shares']), set(ipg.RULES))
            self.assertIn('pad_diagnostics', ung)
            self.assertIn('distinct_lineups', ung)

        # W&B mirrors illegal_share, legal_share, all 17 rule_shares/*, and pad_diag/* from the unguided stream.
        self.assertEqual(len(tracker.logged_metrics), 3)
        for m_row in tracker.logged_metrics:
            self.assertIn('illegal_share', m_row)
            self.assertIn('legal_share', m_row)
            self.assertAlmostEqual(m_row['illegal_share'], m_row['unguided/illegal_share'])
            self.assertNotIn('guided/illegal_share', m_row)
            self.assertIn('unguided/illegal_share', m_row)
            self.assertIn('unguided/legal_share', m_row)
            self.assertIn('best_illegal_share', m_row)
            self.assertTrue(any(k.startswith('rule_shares/') for k in m_row))
            self.assertTrue(any(k.startswith('unguided/rule_shares/') for k in m_row))
            self.assertTrue(any(k.startswith('pad_diag/') for k in m_row))
            self.assertFalse(any(k.startswith('guided/rule_shares/') for k in m_row))
        self.assertEqual(tracker.logged_summary['guided_legality_mode'], 'off')
        self.assertIn('best_epoch_val_loss', tracker.logged_summary)
        self.assertNotIn('best_guided_illegal_share', tracker.logged_summary)
        self.assertNotIn('best_guided_val_loss', tracker.logged_summary)
        self.assertIn('best_unguided_illegal_share', tracker.logged_summary)
        self.assertIn('guided skipped | unguided illegal', buf.getvalue())

    def test_matched_and_strided_cadence_keep_wandb_rule_shares_unmixed(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(6231)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        def _fake_eval(*_a, **kw):
            is_unguided = kw.get('ask') is None
            val = 0.75 if is_unguided else 0.125
            return {
                'legality_teams': int(kw['n_teams']),
                'legal_count': 0,
                'illegal_share': val,
                'unreadable_share': 0.0,
                'errors_per_team': 1.0,
                'copied_share': 0.0,
                'distinct_lineups': 2 if is_unguided else 1,
                'effective_species': 10.0 if is_unguided else 6.0,
                'rule_shares': {r: (val if r == 'species used more than once' else 0.0) for r in ipg.RULES},
                'rule_counts': {r: {'broken': 1, 'of': 2} for r in ipg.RULES},
                'pad_diagnostics': {
                    'mid_slot_pad_rate_multitoken': 0.2 if is_unguided else 0.05,
                    'leading_slot_pad_rate_multitoken': 0.0,
                },
                'decoding_order': str(kw.get('decoding_order', 'confidence')),
            }

        for mode, matched_epochs, stride, expected_guided_epochs in (
            ('matched', (1, 3), None, [1, 3]),
            ('stride', (1,), 2, [2, 3]),
        ):
            tracker = _RecordingWandbTracker()

            with tempfile.TemporaryDirectory() as tmp:
                cfg = etrain.TrainConfig(
                    scale='17m', init_mode='random', table_path='in_memory', out_dir=tmp,
                    run_name=f'g623_{mode}', epochs=3, global_batch=4, micro_batch=4, val_batch=2,
                    peak_lr=1e-3, min_lr=1e-4, warmup_steps=0, patience=0,
                    legality_teams=2, legality_steps=4, legality_batch=2,
                    guided_legality_mode=mode, constraint_probe_teams=0,
                    shuffle_slots=False, shuffle_moves=False, val_shuffle_slots=False,
                    val_strata_t=(0.5,), seed=0, device='cpu', matched_epochs=matched_epochs, guided_legality_every=stride,
                )
                with (
                    mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_fake_eval),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    rec = etrain.train_ettin_mdlm(
                        cfg, model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                        validate_fn=lambda _p: None, tracker=tracker,
                    )
            guided_eps = [r['epoch'] for r in rec['curves'] if r['guided_legality_evaluated']]
            self.assertEqual(guided_eps, expected_guided_epochs, mode)
            for row, m_row in zip(rec['curves'], tracker.logged_metrics, strict=True):
                # Top-level illegal_share, rule_shares/*, and pad_diag/* stay strictly unguided on EVERY epoch (zero sawtooth).
                self.assertAlmostEqual(m_row['illegal_share'], 0.75)
                self.assertAlmostEqual(m_row['legal_share'], 0.25)
                self.assertAlmostEqual(m_row['rule_shares/species used more than once'], 0.75)
                self.assertAlmostEqual(m_row['pad_diag/mid_slot_pad_rate_multitoken'], 0.2)
                if row['guided_legality_evaluated']:
                    self.assertAlmostEqual(row['illegal_share'], 0.125)
                    self.assertAlmostEqual(m_row['guided/illegal_share'], 0.125)
                    self.assertAlmostEqual(m_row['guided/legal_share'], 0.875)
                    self.assertAlmostEqual(m_row['guided/rule_shares/species used more than once'], 0.125)
                    self.assertAlmostEqual(m_row['guided/pad_diag/mid_slot_pad_rate_multitoken'], 0.05)
                else:
                    self.assertEqual(row['guided_legality_seconds'], 0.0)
                    self.assertNotIn('illegal_share', row)
                    self.assertNotIn('guided/illegal_share', m_row)
                    self.assertNotIn('guided/rule_shares/species used more than once', m_row)

    def test_exact_selection_cooldown_and_resume_parity_across_guided_modes(self) -> None:
        tok, dataset = self._tiny_dataset()
        torch.manual_seed(6232)
        base_model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        def _run_with_mode(out_dir: str, *, mode: str, every: int | None = None, stop_after: int | None = None, resume: bool = False):
            cfg = etrain.TrainConfig(
                scale='17m', init_mode='random', table_path='in_memory', out_dir=out_dir,
                run_name='parity_arm', epochs=4, stop_after_epoch=stop_after,
                global_batch=4, micro_batch=4, val_batch=2,
                peak_lr=1e-3, min_lr=1e-3, lr_schedule='wsd_constant', warmup_steps=0,
                patience=2, best_metric='unguided_illegal_share', stop_metric='val_loss',
                cooldown_epochs=2, legality_teams=2, unguided_legality_teams=2,
                legality_steps=4, legality_batch=2,
                guided_legality_mode=mode, guided_legality_every=every,
                constraint_probe_teams=0, shuffle_slots=False, shuffle_moves=False, val_shuffle_slots=False,
                val_strata_t=(0.5,), matched_epochs=(1, 3), seed=0, device='cpu', resume=resume,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                return etrain.train_ettin_mdlm(
                    cfg, model=copy.deepcopy(base_model), tokenizer=tok, dataset=dataset,
                    validate_fn=lambda _p: None,
                )

        val_by_step = {0: 4.0, 1: 2.0, 2: 2.1, 3: 2.2, 4: 2.3}
        ung_by_step = {0: 1.0, 1: 0.25, 2: 0.5, 3: 0.75, 4: 0.75}

        with (
            tempfile.TemporaryDirectory() as d_off,
            tempfile.TemporaryDirectory() as d_matched,
            tempfile.TemporaryDirectory() as d_stride,
            tempfile.TemporaryDirectory() as d_every,
            tempfile.TemporaryDirectory() as d_res,
        ):
            def _make_patched_run(out_dir: str, *, mode: str, every: int | None = None, stop_after: int | None = None, resume: bool = False, start_val_idx: int = 0):
                val_idx = {'n': start_val_idx}

                def _fake_val(*_a, **_kw):
                    k = val_idx['n']
                    val_idx['n'] += 1
                    v = val_by_step.get(k, 1.5 - 0.1 * k)
                    return {
                        'loss': v, 'unweighted_ce': v, 'value_ce': v, 'pad_ce': v,
                        'value_weighted_loss': v, 'pad_weighted_loss': v, 'by_stratum': {},
                    }

                def _fake_leg(*_a, **kw):
                    k = max(0, val_idx['n'] - 1)
                    is_ung = kw.get('ask') is None
                    ill = ung_by_step.get(k, 0.125 if k % 2 == 1 else 0.5) if is_ung else 0.0
                    return {
                        'legality_teams': int(kw['n_teams']),
                        'legal_count': round((1.0 - ill) * int(kw['n_teams'])),
                        'illegal_share': ill,
                        'unreadable_share': 0.0,
                        'errors_per_team': ill * 2.0,
                        'copied_share': 0.0,
                        'rule_shares': {r: 0.0 for r in ipg.RULES},
                        'rule_counts': {r: {'broken': 0, 'of': int(kw['n_teams'])} for r in ipg.RULES},
                        'decoding_order': str(kw.get('decoding_order', 'confidence')),
                    }

                with (
                    mock.patch.object(eobj.EttinMdlmObjective, 'evaluate_val', side_effect=_fake_val),
                    mock.patch.object(esample, 'evaluate_epoch_legality', side_effect=_fake_leg),
                ):
                    return _run_with_mode(out_dir, mode=mode, every=every, stop_after=stop_after, resume=resume)

            rec_off = _make_patched_run(d_off, mode='off')
            rec_matched = _make_patched_run(d_matched, mode='matched')
            rec_stride = _make_patched_run(d_stride, mode='stride', every=2)
            rec_every = _make_patched_run(d_every, mode='every')

            # Interrupt after epoch 1 under 'every', then resume with 'off' -> identical weights, selection, & cooldown!
            _make_patched_run(d_res, mode='every', stop_after=1, resume=False, start_val_idx=0)
            rec_res = _make_patched_run(d_res, mode='off', stop_after=None, resume=True, start_val_idx=2)

            for label, rec in (('matched', rec_matched), ('stride', rec_stride), ('every', rec_every), ('resumed_every_to_off', rec_res)):
                self.assertEqual(rec['best_epoch'], rec_off['best_epoch'], label)
                self.assertEqual(rec['best_selection_key'], rec_off['best_selection_key'], label)
                self.assertEqual(rec['stopped_epoch'], rec_off['stopped_epoch'], label)
                self.assertEqual(rec['stop_reason'], rec_off['stop_reason'], label)
                self.assertEqual(rec['cooldown']['best_epoch'], rec_off['cooldown']['best_epoch'], label)
                self.assertEqual(rec['cooldown']['best_selection_key'], rec_off['cooldown']['best_selection_key'], label)

            for d_other in (d_matched, d_stride, d_every, d_res):
                for ckpt_name in ('parity_arm.pt', 'parity_arm_cooldown.pt'):
                    sd_ref = ckpt_io.load_checkpoint(Path(d_off) / ckpt_name, trusted_objects=True, map_location='cpu')['model_state_dict']
                    sd_oth = ckpt_io.load_checkpoint(Path(d_other) / ckpt_name, trusted_objects=True, map_location='cpu')['model_state_dict']
                    for k in sd_ref:
                        self.assertTrue(torch.allclose(sd_ref[k], sd_oth[k], atol=1e-6), f'{d_other}/{ckpt_name}:{k}')

    def test_downstream_stage1_eval_reports_and_cell6_handle_unguided_only_and_strided_runs(self) -> None:
        import ettin_lr_sweep_report as lr_rep
        import ettin_mdlm_eval as eeval
        import ettin_mdlm_report as emrep

        def _make_curve(ep: int, *, include_guided: bool) -> dict[str, Any]:
            row: dict[str, Any] = {
                'epoch': ep,
                'step': ep * 10,
                'train_loss': 2.0 - 0.3 * ep,
                'val_loss': 1.7 - 0.3 * ep,
                'val_value_ce': 1.6 - 0.3 * ep,
                'val_pad_ce': 0.5 - 0.1 * ep,
                'guided_legality_evaluated': include_guided,
                'unguided_legality': {
                    'legality_teams': 64,
                    'legal_count': 32 + 16 * ep,
                    'illegal_share': 0.5 - 0.125 * ep,
                    'unreadable_share': 0.0,
                    'copied_share': 0.0,
                    'mid_slot_pad_rate': 0.02,
                    'rule_shares': {
                        "move the species can't learn": 0.4 - 0.1 * ep,
                        "ability the species can't have": 0.2 - 0.05 * ep,
                        'Stat Points over 66': 0.1,
                        'item used more than once': 0.05,
                    },
                    'rule_counts': {
                        "move the species can't learn": {'broken': 10, 'of': 64},
                    },
                },
            }
            if include_guided:
                row.update({
                    'legality_teams': 64,
                    'legal_count': 64,
                    'illegal_share': 0.0,
                    'copied_share': 0.0,
                    'mid_slot_pad_rate': 0.0,
                    'rule_shares': {
                        "move the species can't learn": 0.0,
                        "ability the species can't have": 0.0,
                        'Stat Points over 66': 0.0,
                        'item used more than once': 0.0,
                    },
                    'rule_counts': {"move the species can't learn": {'broken': 0, 'of': 64}},
                })
            return row

        for label, curves in (
            ('unguided_only', [_make_curve(1, include_guided=False), _make_curve(2, include_guided=False)]),
            ('strided', [_make_curve(1, include_guided=False), _make_curve(2, include_guided=True)]),
        ):
            run_doc = {
                'run_name': 'enc_mdlm_full_17m',
                'reader_name': 'Pretrained Ettin 17M',
                'guided_legality_mode': 'off' if label == 'unguided_only' else 'matched',
                'best_epoch': 2,
                'best_metric': 'unguided_illegal_share',
                'best_metric_value': 0.25,
                'best_illegal_share': 0.25,
                'best_val_loss': 1.1,
                'stopped_epoch': 2,
                'stop_reason': 'epoch_cap',
                'config': {'peak_lr': 3e-4, 'min_lr': 3e-5},
                'curves': curves,
            }
            s1 = eeval.summarize_stage1({'enc_mdlm_full_17m': run_doc}, matched_epochs=(1, 2))
            arm_s1 = s1['arms']['enc_mdlm_full_17m']
            self.assertAlmostEqual(arm_s1['early_ep1_10_gen3_9_rules']["move the species can't learn"], 0.25)

            cmap = {r['epoch']: r for r in run_doc['curves']}
            pooled = lr_rep.pooled_legality(cmap, 1, 2)
            self.assertEqual(pooled['epochs'], [1, 2], label)
            self.assertEqual(pooled['total'], 128, label)
            self.assertAlmostEqual(lr_rep.mean_rule_shares(cmap, ['Stat Points over 66'], 1, 2)['Stat Points over 66'], 0.1)

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                charts = emrep.write_stage1_charts({'enc_mdlm_full_17m': run_doc}, root / 'figs')
                self.assertEqual(len(charts), 2)
                c0_text = charts[0].read_text()
                self.assertIn('unguided illegal share', c0_text)
                self.assertIn('0.375', c0_text)
                self.assertIn('0.25', c0_text)

                nb_path = colab_bundle.build_notebook(root / 'test.ipynb', scale='17m')
                nb = json.loads(nb_path.read_text())
                summary_src = ''.join([c for c in nb['cells'] if c['cell_type'] == 'code'][-1]['source'])
                arm_dir = root / 'outputs' / 'enc_mdlm_full_17m'
                arm_dir.mkdir(parents=True)
                (arm_dir / 'enc_mdlm_full_17m.json').write_text(json.dumps(run_doc))
                patched = summary_src.replace(
                    "Path('/content/drive/MyDrive/vgc_ettin_17m/outputs')",
                    f'Path({str(root / "outputs")!r})',
                )
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(patched, f'<cell6_{label}>', 'exec'), {})
                out = buf.getvalue()
                # Both unguided-only and strided runs render the continuous unguided curve (37.5% -> 25.0%, never mixing 0.0%).
                self.assertIn('Unguided rule-breaking curve over training (all active rules each epoch):', out)
                self.assertIn('ep 01 | train 1.7000 | val 1.4000 | unguided illegal 37.5%', out)
                self.assertIn('ep 02 | train 1.4000 | val 1.1000 | unguided illegal 25.0%', out)

    def test_preflight_benchmark_decode_throughput_supports_unguided_and_guided(self) -> None:
        import ettin_mdlm_preflight as epreflight

        tok, _ = self._tiny_dataset()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab)
        torch.manual_seed(6233)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id)

        ung = epreflight.benchmark_decode_throughput(
            model, batcher, device=torch.device('cpu'), batch_sizes=(2,), steps=2,
            ask=None, guidance=1.0, decoding_order='random', use_amp_bf16=False,
        )
        self.assertTrue(ung['passed'])
        self.assertEqual(len(ung['benchmarks']), 1)
        ung_row = ung['benchmarks'][0]
        self.assertIsNone(ung_row['ask'])
        self.assertEqual(ung_row['guidance'], 1.0)
        self.assertEqual(ung_row['decoding_order'], 'random')
        self.assertGreater(ung_row['teams_per_sec'], 0.0)

        gui = epreflight.benchmark_decode_throughput(
            model, batcher, device=torch.device('cpu'), batch_sizes=(2,), steps=2,
            ask=0.53, guidance=2.0, decoding_order='confidence', use_amp_bf16=False,
        )
        self.assertTrue(gui['passed'])
        gui_row = gui['benchmarks'][0]
        self.assertAlmostEqual(gui_row['ask'], 0.53)
        self.assertEqual(gui_row['guidance'], 2.0)
        self.assertEqual(gui_row['decoding_order'], 'confidence')

        with self.assertRaises(ValueError):
            epreflight.benchmark_decode_throughput(
                model, batcher, device=torch.device('cpu'), batch_sizes=(2,), steps=2,
                ask=None, guidance=1.0, decoding_order='bogus', use_amp_bf16=False,
            )

    def test_accelerated_decode_defaults_to_masked_only_projection_and_matches_dense_bit_for_bit(self) -> None:
        import ettin_mdlm_checkpoint as eckpt

        tok, _ = self._tiny_dataset()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab)
        torch.manual_seed(6241)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id).eval()

        # Use 10 slots so 10-step confidence decoding must project strictly 10, 9, ..., 1 tokens per pass.
        slots_10 = batcher.slot_indices[:10]
        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0).expand(2, -1).clone()
        uncond = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).expand(2, -1).clone()

        projected_counts: list[int] = []
        real_sparse = eckpt.sparse_slot_logits

        def _spy_sparse(m, inp, attn, positions, **kw):
            projected_counts.append(int(positions.shape[-1]))
            return real_sparse(m, inp, attn, positions, **kw)

        with (
            mock.patch.object(eckpt, 'sparse_slot_logits', side_effect=_spy_sparse),
            mock.patch.object(torch, 'nonzero', side_effect=AssertionError('unexpected torch.nonzero in decode')),
        ):
            r_default = esample.sample_ettin_mdlm(
                model, cond, slots_10, mask_id=batcher.mask_id, canvas_uncond=uncond,
                guidance=2.0, temperature=1.0, steps=10, row_seeds=[700, 701],
            )
        self.assertEqual(projected_counts, list(range(10, 0, -1)))
        self.assertFalse((r_default.ids[:, slots_10] == batcher.mask_id).any().item())

        # Default sparse_masked_only=True must match dense sparse_masked_only=False bit-for-bit at T=1.0 & T=0.0
        # on a GEMM-tiling-invariant context-sensitive model (isolates sampler logic from BLAS M-size ~1e-7 rounding).
        class _ContextDistinctModel(nn.Module):
            def __init__(self, seq_len: int, vocab_size: int) -> None:
                super().__init__()
                gen = torch.Generator().manual_seed(6249)
                self.register_buffer('base', torch.randn(seq_len, vocab_size, generator=gen))

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                ctx = (input_ids.float().sum(dim=1, keepdim=True) * 1e-4).unsqueeze(-1)
                return types.SimpleNamespace(logits=self.base[:seq_len].unsqueeze(0).expand(b, -1, -1) + ctx)

        ctx_model = _ContextDistinctModel(batcher.seq_len, len(tok)).eval()
        for temp in (1.0, 0.0):
            for csrc in ('guided', 'cond', 'uncond'):
                r_dense = esample.sample_ettin_mdlm(
                    ctx_model, cond, slots_10, mask_id=batcher.mask_id, canvas_uncond=uncond,
                    guidance=2.0, temperature=temp, steps=10, row_seeds=[700, 701],
                    confidence_source=csrc, sparse_masked_only=False,
                )
                r_sparse = esample.sample_ettin_mdlm(
                    ctx_model, cond, slots_10, mask_id=batcher.mask_id, canvas_uncond=uncond,
                    guidance=2.0, temperature=temp, steps=10, row_seeds=[700, 701],
                    confidence_source=csrc, sparse_masked_only=True,
                )
                self.assertTrue(torch.equal(r_dense.ids, r_sparse.ids), f'temp={temp} csrc={csrc}')
                self.assertTrue(torch.equal(r_dense.commit_rank, r_sparse.commit_rank), f'temp={temp} csrc={csrc}')
                self.assertTrue(torch.equal(r_dense.commit_step, r_sparse.commit_step), f'temp={temp} csrc={csrc}')

        # Ragged initial masks (row 0 has 6 masked slots, row 1 has 3 masked slots) also match dense bit-for-bit.
        ragged_cond = cond.clone()
        ragged_uncond = uncond.clone()
        ragged_cond[0, slots_10[6:]] = 7
        ragged_uncond[0, slots_10[6:]] = 7
        ragged_cond[1, slots_10[3:]] = 7
        ragged_uncond[1, slots_10[3:]] = 7
        r_rag_dense = esample.sample_ettin_mdlm(
            ctx_model, ragged_cond, slots_10, mask_id=batcher.mask_id, canvas_uncond=ragged_uncond,
            guidance=2.0, temperature=1.0, steps=6, row_seeds=[800, 801], sparse_masked_only=False,
        )
        r_rag_sparse = esample.sample_ettin_mdlm(
            ctx_model, ragged_cond, slots_10, mask_id=batcher.mask_id, canvas_uncond=ragged_uncond,
            guidance=2.0, temperature=1.0, steps=6, row_seeds=[800, 801], sparse_masked_only=True,
        )
        self.assertTrue(torch.equal(r_rag_dense.ids, r_rag_sparse.ids))
        self.assertTrue(torch.equal(r_rag_dense.commit_rank, r_rag_sparse.commit_rank))
        self.assertTrue(torch.equal(r_rag_dense.commit_step, r_rag_sparse.commit_step))

    def test_accelerated_decode_batch_invariance_and_categorical_distribution_parity(self) -> None:
        tok, _ = self._tiny_dataset()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab)
        torch.manual_seed(6242)
        model = TinyModernBertForMaskedLM(vocab_size=2048, dim=16, pad_id=tok.pad_token_id).eval()

        def _fake_validate(_paste: str) -> str | None:
            return None

        for ask, guidance, order in (
            (0.53, 2.0, 'confidence'),
            (None, 1.0, 'confidence'),
            (None, 1.0, 'random'),
        ):
            b1 = esample.evaluate_epoch_legality(
                model, batcher, _fake_validate, device=torch.device('cpu'),
                n_teams=4, ask=ask, guidance=guidance, steps=6, seed=9100,
                batch_size=1, keep_samples=4, decoding_order=order,
            )
            b3 = esample.evaluate_epoch_legality(
                model, batcher, _fake_validate, device=torch.device('cpu'),
                n_teams=4, ask=ask, guidance=guidance, steps=6, seed=9100,
                batch_size=3, keep_samples=4, decoding_order=order,
            )
            self.assertEqual(b1['illegal_share'], b3['illegal_share'])
            self.assertEqual(b1['rule_shares'], b3['rule_shares'])
            self.assertEqual(b1['pad_diagnostics'], b3['pad_diagnostics'])
            self.assertEqual(
                [p['raw_text'] for p in b1['sample_previews']],
                [p['raw_text'] for p in b3['sample_previews']],
            )

        # Distribution parity check against exact Categorical(softmax(logits / T)) with forbidden mask_id.
        class _FixedLogitModel(nn.Module):
            def __init__(self, logits_1d: torch.Tensor) -> None:
                super().__init__()
                self.register_buffer('logits_1d', logits_1d)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b, seq_len = input_ids.shape
                return types.SimpleNamespace(logits=self.logits_1d.view(1, 1, -1).expand(b, seq_len, -1))

        base_logits = torch.tensor([1.4, -0.3, 0.8, 2.1, -1.2, 0.2, 0.5, -0.7], dtype=torch.float32)
        for mask_id in (0, 3, 7):
            for temp in (1.0, 0.7):
                m_const = _FixedLogitModel(base_logits)
                canvas = torch.full((400, 6), mask_id, dtype=torch.long)
                res = esample.sample_ettin_mdlm(
                    m_const, canvas, list(range(6)), mask_id=mask_id,
                    guidance=1.0, temperature=temp, steps=1,
                    row_seeds=list(range(1000, 1400)), decoding_order='random',
                )
                draws = res.ids.reshape(-1)
                self.assertEqual(int((draws == mask_id).sum().item()), 0)
                emp = torch.bincount(draws, minlength=len(base_logits)).float() / float(draws.numel())
                masked_logits = base_logits.clone()
                masked_logits[mask_id] = -math.inf
                expected = torch.softmax(masked_logits / temp, dim=-1)
                max_err = float((emp - expected).abs().max().item())
                self.assertLess(max_err, 0.025, f'mask_id={mask_id} temp={temp} emp={emp.tolist()} exp={expected.tolist()}')

        # Multi-step confidence-order CFG distribution parity against an explicit reference Gumbel-max loop.
        class _CoupledMultiStepModel(nn.Module):
            """Context-sensitive 6-slot model where earlier committed tokens shift later slot logits."""

            def __init__(self, vocab_size: int = 8, mask_id: int = 0) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self.mask_id = mask_id
                gen = torch.Generator().manual_seed(6248)
                self.register_buffer('base', torch.randn(6, vocab_size, generator=gen) * 0.8)
                self.register_buffer('cond_shift', torch.randn(6, vocab_size, generator=gen) * 0.4)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                del attention_mask
                b = input_ids.shape[0]
                is_cond = (input_ids[:, 0] == 1).float().view(b, 1, 1)
                slots = input_ids[:, 1:]
                # Context coupling: sum of already-unmasked slot IDs biases remaining slots.
                unmasked_sum = torch.where(slots != self.mask_id, slots, torch.zeros_like(slots)).sum(dim=1)
                ctx_bias = torch.sin((unmasked_sum.float().unsqueeze(1) + torch.arange(self.vocab_size)) * 0.5) * 0.3
                slot_logits = self.base.unsqueeze(0) + is_cond * self.cond_shift.unsqueeze(0) + ctx_bias.unsqueeze(1)
                header_logits = torch.zeros((b, 1, self.vocab_size), dtype=slot_logits.dtype)
                return types.SimpleNamespace(logits=torch.cat([header_logits, slot_logits], dim=1))

        m_ms = _CoupledMultiStepModel(vocab_size=8, mask_id=0)
        n_draws = 300
        slot_pos = list(range(1, 7))
        cond_ms = torch.zeros((n_draws, 7), dtype=torch.long)
        cond_ms[:, 0] = 1
        uncond_ms = torch.zeros((n_draws, 7), dtype=torch.long)
        uncond_ms[:, 0] = 2

        # Reference dense Gumbel-max 6-step confidence-order CFG sampler.
        xc_ref, xu_ref = cond_ms.clone(), uncond_ms.clone()
        rank_ref = torch.full((n_draws, 6), -1, dtype=torch.long)
        ref_gen = torch.Generator().manual_seed(4242)
        for st in range(6):
            cur = xc_ref[:, 1:]
            sm = cur == 0
            lc = m_ms(xc_ref, torch.ones_like(xc_ref)).logits[:, 1:]
            lu = m_ms(xu_ref, torch.ones_like(xu_ref)).logits[:, 1:]
            guided = esample.apply_cfg_and_forbid_mask(lc, lu, guidance=2.0, mask_id=0)
            tiny = torch.finfo(torch.float32).tiny
            u_g = torch.rand(guided.shape, generator=ref_gen, dtype=torch.float32)
            gumbel = -torch.log(-torch.log(u_g.clamp(min=tiny)))
            x0 = (guided + gumbel).argmax(dim=-1)
            conf = torch.softmax(guided, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            conf = torch.where(sm, conf, torch.full_like(conf, -math.inf))
            chosen = conf.topk(1, dim=1).indices
            picked = x0.gather(1, chosen)
            cur = cur.scatter(1, chosen, picked)
            xc_ref[:, 1:] = cur
            xu_ref[:, 1:] = cur
            rank_ref.scatter_(1, chosen, torch.full((n_draws, 1), st, dtype=torch.long))

        res_new = esample.sample_ettin_mdlm(
            m_ms, cond_ms, slot_pos, mask_id=0, canvas_uncond=uncond_ms,
            guidance=2.0, temperature=1.0, steps=6, row_seeds=list(range(5000, 5000 + n_draws)),
            decoding_order='confidence', sparse_masked_only=True,
        )
        # Marginal token frequencies, slot-0 mean commit rank, and distinct-sequence diversity must match closely.
        ref_tok_freq = torch.bincount(xc_ref[:, 1:].reshape(-1), minlength=8).float() / float(n_draws * 6)
        new_tok_freq = torch.bincount(res_new.ids[:, 1:].reshape(-1), minlength=8).float() / float(n_draws * 6)
        self.assertEqual(float(new_tok_freq[0].item()), 0.0)
        self.assertLess(float((ref_tok_freq - new_tok_freq).abs().max().item()), 0.03)
        ref_mean_ranks = rank_ref.float().mean(dim=0)
        new_mean_ranks = res_new.commit_rank.float().mean(dim=0)
        self.assertLess(float((ref_mean_ranks - new_mean_ranks).abs().max().item()), 0.25)
        ref_distinct = len({tuple(r.tolist()) for r in xc_ref[:, 1:]})
        new_distinct = len({tuple(r.tolist()) for r in res_new.ids[:, 1:]})
        self.assertLess(abs(ref_distinct - new_distinct) / max(ref_distinct, 1), 0.15)

    def test_deterministic_order_permutations_honors_generator_device_and_empty_batch(self) -> None:
        empty = esample._deterministic_order_permutations(
            6, 0, row_seeds=None, generator=None, device=torch.device('cpu')
        )
        self.assertEqual(tuple(empty.shape), (0, 6))

        seen_devices: list[object] = []
        orig_randperm = torch.randperm

        def _spy_randperm(n: int, *, generator=None, device=None, **kwargs):
            seen_devices.append(device)
            return orig_randperm(n)

        class _FakeCudaGen:
            device = torch.device('cuda:0')

        with mock.patch.object(torch, 'randperm', side_effect=_spy_randperm):
            perms = esample._deterministic_order_permutations(
                8, 2, row_seeds=None, generator=_FakeCudaGen(), device=torch.device('cpu')
            )
        self.assertEqual(tuple(perms.shape), (2, 8))
        self.assertEqual(seen_devices, [torch.device('cuda:0'), torch.device('cuda:0')])


if __name__ == '__main__':
    unittest.main()
