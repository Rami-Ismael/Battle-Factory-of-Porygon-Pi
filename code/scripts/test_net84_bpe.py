"""CPU-only unit tests for the Net84 vs. BPE 50,280-token phase-change experiment (#566).

Covers:
  - End-padded compact BPE serialization, bit-for-bit parity with tokenizer, and round-trip parsing
  - Malformed compact text rejection (`parse_compact_team`) and `[SEP]` truncation
  - Move-slot shuffling (non-empty moves permuted uniformly, empty moves pinned to tail, zero ordering bias)
  - Exact parameter parity across Stage 1 (`Net84Atomic6Head`), Stage 2 (`Net84Bpe50k`), and Stage 3 (`Net84AtomicOneHead`)
  - Sparse tied LM head weight sharing (`tok_emb.weight.data_ptr() == lm_head.weight.data_ptr()`) and exact dense parity
  - Deterministic 8-stratum fixed-`t` validation invariance across batch sizes (`val_batch = 4` vs `12`)
  - 1-token/pass confidence-order sampling (batch-size invariance, zero `[MASK]` remaining, post-CFG `[MASK]` forbidding)
  - Unified legality & `rule_shares` + `copied_share` + `effective_species` aggregation
  - 2-epoch training loop + checkpoint resume parity
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import ettin_mdlm_data as edata
import inplace_prompt_grid as ipg
import lr_schedule84 as lr_sched
import net84_bpe_data as bdata
import net84_bpe_decode_audit as baudit
import net84_bpe_models as bmodels
import net84_bpe_report as breport
import net84_bpe_train as btrain


class FakeDelimTokenizer:
    """Fast deterministic word/delimiter tokenizer mimicking Ettin's special tokens for offline unit tests."""

    def __init__(self) -> None:
        self.eos_token = None
        self.eos_token_id = None
        self.sep_token = '[SEP]'
        self.sep_token_id = 50282
        self.pad_token = '[PAD]'
        self.pad_token_id = 50283
        self.mask_token = '[MASK]'
        self.mask_token_id = 50284
        self._stoi: dict[str, int] = {'|': 93, '\n': 187, '[SEP]': 50282, '[PAD]': 50283, '[MASK]': 50284}
        self._itos: dict[int, str] = {v: k for k, v in self._stoi.items()}
        self._next = 200

    def __len__(self) -> int:
        return 50368

    def _id(self, piece: str) -> int:
        if piece not in self._stoi:
            while self._next in self._itos:
                self._next += 1
            self._stoi[piece] = self._next
            self._itos[self._next] = piece
            self._next += 1
        return self._stoi[piece]

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        ids: list[int] = []
        buf: list[str] = []
        for ch in text:
            if ch in ('|', '\n'):
                if buf:
                    ids.extend(self._tokenize_chunk(''.join(buf)))
                    buf.clear()
                ids.append(self._stoi[ch])
            else:
                buf.append(ch)
        if buf:
            ids.extend(self._tokenize_chunk(''.join(buf)))
        return {'input_ids': ids}

    def _tokenize_chunk(self, chunk: str) -> list[int]:
        out: list[int] = []
        idx = 0
        while idx < len(chunk):
            if chunk[idx] == ' ':
                j = idx + 1
                while j < len(chunk) and chunk[j] != ' ':
                    j += 1
                out.append(self._id(chunk[idx:j]))
                idx = j
            else:
                j = idx
                while j < len(chunk) and chunk[j] != ' ':
                    j += 1
                out.append(self._id(chunk[idx:j]))
                idx = j
        return out

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in (50282, 50283, 50284):
                continue
            pieces.append(self._itos.get(int(tid), '<unk>'))
        return ''.join(pieces)


def _sample_rows(vocab: edata.RegMBVocab, n: int = 8) -> np.ndarray:
    rng = np.random.default_rng(42)
    rows = np.zeros((n, 84), dtype=np.int64)
    n_sp = len(vocab.itos['species'])
    n_ab = len(vocab.itos['ability'])
    n_it = len(vocab.itos['item'])
    n_mv = len(vocab.itos['move'])
    n_nt = len(vocab.itos['nature'])
    empty_mv = edata.empty_move_token_id(vocab)
    for i in range(n):
        sps = rng.choice(np.arange(1, n_sp), size=6, replace=False)
        for s in range(6):
            b = s * 8
            rows[i, b + 0] = int(sps[s])
            rows[i, b + 1] = int(rng.integers(1, n_ab))
            rows[i, b + 2] = int(rng.integers(1, n_it))
            mvs = rng.choice([m for m in range(1, n_mv) if m != empty_mv], size=4, replace=False)
            if i % 3 == 0 and s == 5:
                mvs[3] = empty_mv
            rows[i, b + 3:b + 7] = mvs
            rows[i, b + 7] = int(rng.integers(1, n_nt))
            rows[i, 48 + s * 6:48 + (s + 1) * 6] = np.array([1 + 32, 1 + 0, 1 + 4, 1 + 0, 1 + 30, 1 + 0])
    return rows


class TestNet84Bpe(unittest.TestCase):
    def test_compact_bpe_roundtrip_and_eos_truncation(self) -> None:
        vocab = edata.load_regmb_vocab()
        tok = FakeDelimTokenizer()
        batcher = bdata.CompactBpeBatcher(tok, vocab, max_seq_len=272, verify_boundaries=True)
        rows = _sample_rows(vocab, n=6)

        ids, lens = batcher.encode_batch(rows)
        self.assertEqual(tuple(ids.shape), (6, 272))
        for i in range(6):
            seq_len = int(lens[i].item())
            self.assertLess(seq_len, 272)
            self.assertTrue(bool((ids[i, seq_len:] == batcher.eos_id).all()))
            self.assertTrue(bool((ids[i, :seq_len] != batcher.eos_id).all()))
            full_text = bdata.format_compact_team(rows[i], vocab)
            self.assertEqual(ids[i, :seq_len].tolist(), tok(full_text, add_special_tokens=False)['input_ids'])
            dec_text = batcher.decode_ids(ids[i].tolist())
            parsed = bdata.parse_compact_team(dec_text, eos_token=batcher.eos_token)
            expected = edata.decode_team_84(rows[i], vocab)
            self.assertEqual(
                edata.canonical_team_key_from_team(parsed),
                edata.canonical_team_key_from_team(expected),
            )

    def test_parse_compact_team_rejects_malformed(self) -> None:
        with self.assertRaisesRegex(ValueError, 'expected 6 Pokémon lines'):
            bdata.parse_compact_team('Incineroar|Intimidate|Sitrus Berry|Fake Out|Protect|Knock Off|Flare Blitz|Careful|32 0 12 0 22 0')
        bad_fields = '\n'.join(['Incineroar|Intimidate|Sitrus Berry|Fake Out'] * 6)
        with self.assertRaisesRegex(ValueError, 'expected 9 pipe-delimited fields'):
            bdata.parse_compact_team(bad_fields)
        bad_sp = '\n'.join(['Incineroar|Intimidate|Sitrus Berry|Fake Out|Protect|Knock Off|Flare Blitz|Careful|32 0 NaN 0 22 0'] * 6)
        with self.assertRaisesRegex(ValueError, 'non-integer Stat Point'):
            bdata.parse_compact_team(bad_sp)

    def test_move_slot_shuffling_pins_empty_moves_to_tail_and_clears_ordering_bias(self) -> None:
        vocab = edata.load_regmb_vocab()
        empty_mv = edata.empty_move_token_id(vocab)
        rows = _sample_rows(vocab, n=512)
        for i in range(len(rows)):
            f48 = rows[i, :48].reshape(6, 8)
            sp_order = np.argsort(f48[:, 0])
            rows[i, :48] = f48[sp_order].reshape(48)
            rows[i, 48:] = rows[i, 48:].reshape(6, 6)[sp_order].reshape(36)
            f48 = rows[i, :48].reshape(6, 8)
            for s in range(6):
                mvs = list(f48[s, 3:7])
                non_empty = sorted(m for m in mvs if m != empty_mv)
                empties = [m for m in mvs if m == empty_mv]
                f48[s, 3:7] = non_empty + empties
            rows[i, :48] = f48.reshape(48)

        rng = np.random.default_rng(123)
        shuf = edata.shuffle_rows_84(rows, rng, empty_move_id=empty_mv, shuffle_slots=True, shuffle_moves=True)
        stats = edata.assert_no_ordering_bias(shuf, vocab)
        self.assertEqual(stats['empty_move_not_at_tail_count'], 0.0)
        for i in range(20):
            self.assertEqual(edata.canonical_team_key_84(rows[i]), edata.canonical_team_key_84(shuf[i]))

    def test_model_param_counts_weight_tying_and_sparse_logits_parity(self) -> None:
        vocab = edata.load_regmb_vocab()
        _, meta1 = bmodels.build_arm_model('net84_atomic_shuffled_moves', vocab=vocab, seed=0)
        m2, meta2 = bmodels.build_arm_model('net84_bpe50k_endpad_shuffled', vocab=vocab, max_seq_len=272, seed=0)
        m3, meta3 = bmodels.build_arm_model('net84_atomic_onehead_shuffled', vocab=vocab, seed=0)

        self.assertEqual(meta1['param_counts']['non_vocab'], 4_897_536)
        self.assertEqual(meta2['param_counts']['non_vocab'], 4_876_032)
        self.assertEqual(meta3['param_counts']['non_vocab'], 4_897_536)
        self.assertEqual(meta2['param_counts']['vocab'], 50368 * 256 + 50368)

        self.assertIsInstance(m2, bmodels.Net84Bpe50k)
        self.assertTrue(m2.verify_tied())
        self.assertIsInstance(m3, bmodels.Net84AtomicOneHead)
        self.assertTrue(m3.verify_tied())

        m2.eval()
        x = torch.randint(10, 500, (3, 32), dtype=torch.long)
        t = torch.tensor([0.2, 0.5, 0.8])
        w = torch.tensor([0.5, float('nan'), 0.7])
        masked = torch.rand((3, 32)) < 0.5
        masked[:, 0] = True
        with torch.no_grad():
            sp = m2.sparse_logits(x, t, w, masked)
            dn = m2(x, t, w)[masked]
        self.assertTrue(torch.allclose(sp, dn, atol=1e-5))

        x_swap = x.clone()
        x_swap[:, 0], x_swap[:, 1] = x[:, 1].clone(), x[:, 0].clone()
        with torch.no_grad():
            h_orig = m2.forward_hidden(x, t, w)
            h_swap = m2.forward_hidden(x_swap, t, w)
        self.assertFalse(torch.allclose(h_orig[:, 0], h_swap[:, 1], atol=1e-4))

    def test_deterministic_val_loss_batch_size_invariance(self) -> None:
        vocab = edata.load_regmb_vocab()
        rows = _sample_rows(vocab, n=12)
        ws = np.linspace(0.2, 0.8, 12, dtype=np.float32)

        m1, _ = bmodels.build_arm_model('net84_atomic_shuffled_moves', vocab=vocab, seed=0)
        enc1 = btrain.ArmDataEncoder('net84_atomic_shuffled_moves', vocab)
        v1_a = btrain.evaluate_val_loss(
            'net84_atomic_shuffled_moves', m1, enc1, rows, ws,
            device=torch.device('cpu'), val_batch=4, strata_t=(0.1875, 0.6875),
        )
        v1_b = btrain.evaluate_val_loss(
            'net84_atomic_shuffled_moves', m1, enc1, rows, ws,
            device=torch.device('cpu'), val_batch=12, strata_t=(0.1875, 0.6875),
        )
        self.assertLess(abs(v1_a['val_loss'] - v1_b['val_loss']), 1e-5)

        tok = FakeDelimTokenizer()
        enc2 = btrain.ArmDataEncoder('net84_bpe50k_endpad_shuffled', vocab, tokenizer=tok, max_seq_len=180)
        m2 = bmodels.Net84Bpe50k(vocab_size=50368, max_seq_len=180, d=32, nhead=4, nlayer=1)
        v2_a = btrain.evaluate_val_loss(
            'net84_bpe50k_endpad_shuffled', m2, enc2, rows, ws,
            device=torch.device('cpu'), val_batch=3, strata_t=(0.1875, 0.6875),
        )
        v2_b = btrain.evaluate_val_loss(
            'net84_bpe50k_endpad_shuffled', m2, enc2, rows, ws,
            device=torch.device('cpu'), val_batch=12, strata_t=(0.1875, 0.6875),
        )
        self.assertLess(abs(v2_a['val_loss'] - v2_b['val_loss']), 1e-5)
        self.assertGreater(v2_a['val_content_ce'], 0.0)
        self.assertGreater(v2_a['val_eos_ce'], 0.0)

    def test_confidence_order_sampling_batch_invariance_and_no_masks(self) -> None:
        vocab = edata.load_regmb_vocab()
        m1 = bmodels.Net84Atomic6Head(vocab, d=32, nhead=4, nlayer=1).eval()
        ids_a, ranks_a = btrain.sample_atomic6_confidence(
            m1, 2, device=torch.device('cpu'), ask=0.53, guidance=2.0, row_seeds=[100, 101]
        )
        ids_b0, _ = btrain.sample_atomic6_confidence(
            m1, 1, device=torch.device('cpu'), ask=0.53, guidance=2.0, row_seeds=[100]
        )
        ids_b1, _ = btrain.sample_atomic6_confidence(
            m1, 1, device=torch.device('cpu'), ask=0.53, guidance=2.0, row_seeds=[101]
        )
        self.assertTrue(bool((ids_a > 0).all()))
        self.assertTrue(bool((ranks_a >= 0).all()))
        self.assertTrue(torch.equal(ids_a[0], ids_b0[0]))
        self.assertTrue(torch.equal(ids_a[1], ids_b1[0]))

        m2 = bmodels.Net84Bpe50k(vocab_size=64, max_seq_len=16, d=32, nhead=4, nlayer=1).eval()
        s_all, r_all = btrain.sample_single_head_confidence(
            m2, 2, seq_len=16, mask_id=63, device=torch.device('cpu'),
            ask=0.53, guidance=2.0, row_seeds=[200, 201],
        )
        s0, _ = btrain.sample_single_head_confidence(
            m2, 1, seq_len=16, mask_id=63, device=torch.device('cpu'),
            ask=0.53, guidance=2.0, row_seeds=[200],
        )
        s1, _ = btrain.sample_single_head_confidence(
            m2, 1, seq_len=16, mask_id=63, device=torch.device('cpu'),
            ask=0.53, guidance=2.0, row_seeds=[201],
        )
        self.assertTrue(bool((s_all != 63).all()))
        self.assertTrue(bool((r_all >= 0).all()))
        self.assertTrue(torch.equal(s_all[0], s0[0]))
        self.assertTrue(torch.equal(s_all[1], s1[0]))

    def test_atomic_union_codec_roundtrip_and_type_violation_detection(self) -> None:
        vocab = edata.load_regmb_vocab()
        codec = bdata.AtomicUnionCodec(vocab)
        rows = _sample_rows(vocab, n=4)
        u = codec.encode_rows(rows)
        self.assertEqual(tuple(u.shape), (4, 84))
        self.assertTrue(bool((u > 0).all()))
        for i in range(4):
            team, err = codec.decode_row_to_team_or_error(u[i].tolist())
            self.assertIsNone(err)
            self.assertIsNotNone(team)
            assert team is not None
            self.assertEqual(
                edata.canonical_team_key_from_team(team),
                edata.canonical_team_key_from_team(edata.decode_team_84(rows[i], vocab)),
            )
        bad = u[0].tolist()
        bad[0] = codec.offsets['stat']
        team, err = codec.decode_row_to_team_or_error(bad)
        self.assertIsNone(team)
        self.assertIsNotNone(err)
        assert err is not None
        self.assertIn('wrong-type', err)

    def test_eos_diagnostics_and_legality_aggregation(self) -> None:
        ids = torch.tensor([[10, 11, 12, 50282, 50282], [10, 50282, 12, 50282, 50282]])
        ranks = torch.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
        diag = bdata.summarize_eos_diagnostics(ids, ranks, eos_id=50282)
        self.assertEqual(diag['has_eos_share'], 1.0)
        self.assertEqual(diag['content_after_eos_share'], 0.5)
        self.assertEqual(diag['min_first_eos_pos'], 1)
        self.assertEqual(diag['max_first_eos_pos'], 3)

        vocab = edata.load_regmb_vocab()
        rows = _sample_rows(vocab, n=3)
        regmb = ipg.vocabulary()
        known = edata.canonical_team_keys_from_npz(rows[:1], vocab)
        known_lineups = edata.canonical_lineups_from_npz(rows[:1], vocab)
        v0 = bdata.judge_atomic_row(rows[0], vocab, lambda _: None, regmb_names=regmb, known_train_keys=known)
        v1 = bdata.judge_atomic_row(rows[1], vocab, lambda _: None, regmb_names=regmb, known_train_keys=known)
        v2 = bdata.judge_compact_team('broken text', lambda _: None, regmb_names=regmb, known_train_keys=known)
        agg = bdata.aggregate_legality([v0, v1, v2], known_train_lineups=known_lineups)
        self.assertEqual(agg['legality_teams'], 3)
        self.assertEqual(agg['legal_count'], 2)
        self.assertAlmostEqual(agg['copied_share'], 1 / 3, places=6)
        self.assertAlmostEqual(agg['unreadable_share'], 1 / 3, places=6)
        self.assertGreater(agg['effective_species'], 1.0)
        self.assertGreater(agg['effective_lineups'], 1.0)
        self.assertEqual(agg['distinct_lineups_legal'], 2)
        self.assertGreater(agg['effective_species_legal'], 1.0)
        self.assertEqual(agg['distinct_novel_lineups'], 1)
        self.assertEqual(agg['distinct_novel_lineups_legal'], 1)
        self.assertAlmostEqual(agg['novel_lineup_share'], 0.5, places=6)
        self.assertAlmostEqual(agg['novel_legal_lineup_share'], 0.5, places=6)
        self.assertAlmostEqual(agg['novel_legal_team_share'], 1 / 3, places=6)
        self.assertAlmostEqual(agg['rule_shares']['does not parse as a team'], 1 / 3, places=6)

        # Verify W&B payload mirrors all #569 diversity & novelty scalars for both guided and unguided
        wb = btrain._wandb_epoch_payload({'epoch': 1, 'train_loss': 1.0, 'val_loss': 1.0, **agg, 'unguided': agg})
        for key in (
            'effective_lineups', 'top_species_share', 'top_lineup_share',
            'distinct_lineups_legal', 'effective_species_legal', 'effective_lineups_legal',
            'novel_lineup_share', 'novel_legal_lineup_share', 'novel_legal_team_share',
            'distinct_novel_lineups', 'distinct_novel_lineups_legal',
        ):
            self.assertIn(key, wb, f'missing guided W&B key {key}')
            self.assertIn(f'unguided/{key}', wb, f'missing unguided W&B key unguided/{key}')

    def test_train_and_resume_smoke_parity(self) -> None:
        vocab = edata.load_regmb_vocab()
        rows = _sample_rows(vocab, n=16)
        ws = np.linspace(0.3, 0.7, 16, dtype=np.float32)

        class _StubValidator:
            def __init__(self, showdown: Any = None) -> None:
                pass

            def __call__(self, text: str, fmt: str = '') -> str | None:
                return None

            def close(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            npz_path = tmp_path / 'tiny.npz'
            all_val = np.zeros(16, dtype=bool)
            all_val[12:] = True
            np.savez(npz_path, all_X=rows, all_W=ws, all_val=all_val)

            with (
                mock.patch.object(edata, 'load_nats_check_1024', return_value=(np.zeros((0, 84), dtype=np.int64), 'testsha')),
                mock.patch.object(btrain.sv, 'Validator', _StubValidator),
            ):
                cfg_full = btrain.RunConfig(
                    arm='net84_atomic_shuffled_moves',
                    table_path=str(npz_path),
                    out_dir=str(tmp_path / 'full'),
                    epochs=2,
                    global_batch=8,
                    micro_batch=4,
                    val_batch=4,
                    legality_teams=2,
                    legality_batch=2,
                    device='cpu',
                    amp_bf16=False,
                    smoke=True,
                    val_strata_t=(0.25, 0.75),
                )
                res_full = btrain.train_arm(cfg_full)
                self.assertEqual(len(res_full['curves']), 2)

                cfg_p1 = btrain.RunConfig(
                    arm='net84_atomic_shuffled_moves',
                    table_path=str(npz_path),
                    out_dir=str(tmp_path / 'resumed'),
                    epochs=2,
                    stop_after_epoch=1,
                    global_batch=8,
                    micro_batch=4,
                    val_batch=4,
                    legality_teams=2,
                    legality_batch=2,
                    device='cpu',
                    amp_bf16=False,
                    smoke=True,
                    val_strata_t=(0.25, 0.75),
                )
                btrain.train_arm(cfg_p1)
                cfg_p2 = btrain.RunConfig(
                    arm='net84_atomic_shuffled_moves',
                    table_path=str(npz_path),
                    out_dir=str(tmp_path / 'resumed'),
                    epochs=2,
                    global_batch=8,
                    micro_batch=4,
                    val_batch=4,
                    legality_teams=2,
                    legality_batch=2,
                    device='cpu',
                    amp_bf16=False,
                    smoke=True,
                    resume=True,
                    val_strata_t=(0.25, 0.75),
                )
                res_resumed = btrain.train_arm(cfg_p2)
                self.assertEqual(len(res_resumed['curves']), 2)
                self.assertLess(abs(res_full['curves'][1]['train_loss'] - res_resumed['curves'][1]['train_loss']), 1e-5)
                self.assertLess(abs(res_full['curves'][1]['val_loss'] - res_resumed['curves'][1]['val_loss']), 1e-5)
                self.assertEqual(res_full['best_epoch'], res_resumed['best_epoch'])
                self.assertEqual(res_full['best_selection_key'], res_resumed['best_selection_key'])

    def test_decoupled_unguided_illegal_share_checkpoint_selection_and_resume(self) -> None:
        vocab = edata.load_regmb_vocab()
        rows = _sample_rows(vocab, n=16)
        ws = np.linspace(0.3, 0.7, 16, dtype=np.float32)

        class _StubValidator:
            def __init__(self, showdown: Any = None) -> None:
                pass

            def __call__(self, text: str, fmt: str = '') -> str | None:
                return None

            def close(self) -> None:
                pass

        val_seq = [4.0, 3.0, 2.0]
        ung_seq = [(0.25, 0.0, 0.5), (0.75, 0.0, 2.0), (0.50, 0.0, 1.0)]

        def _make_leg(start_idx: int):
            it = iter(ung_seq[start_idx:])

            def _eval_leg(*_a, **kw):
                ill, unr, err = next(it) if kw.get('ask') is None else (0.0, 0.0, 0.0)
                return {
                    'illegal_share': ill,
                    'legal_share': 1.0 - ill,
                    'unreadable_share': unr,
                    'errors_per_team': err,
                    'copied_share': 0.0,
                    'effective_species': 10.0,
                    'distinct_lineups': 2,
                    'rule_shares': {},
                }

            return _eval_leg

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            npz_path = tmp_path / 'tiny.npz'
            all_val = np.zeros(16, dtype=bool)
            all_val[12:] = True
            np.savez(npz_path, all_X=rows, all_W=ws, all_val=all_val)

            val_it = iter(val_seq)
            with (
                mock.patch.object(edata, 'load_nats_check_1024', return_value=(np.zeros((0, 84), dtype=np.int64), 'testsha')),
                mock.patch.object(btrain.sv, 'Validator', _StubValidator),
                mock.patch.object(
                    btrain, 'evaluate_val_loss',
                    side_effect=lambda *_a, **_k: (lambda v: {'val_loss': v, 'val_unweighted_ce': v})(next(val_it)),
                ),
                mock.patch.object(btrain, 'evaluate_legality_mode', side_effect=_make_leg(0)),
            ):
                cfg = btrain.RunConfig(
                    arm='net84_atomic_shuffled_moves',
                    table_path=str(npz_path),
                    out_dir=str(tmp_path / 'run'),
                    epochs=3,
                    global_batch=8,
                    micro_batch=4,
                    val_batch=4,
                    legality_teams=2,
                    legality_batch=2,
                    device='cpu',
                    amp_bf16=False,
                    smoke=True,
                    matched_epochs=(1, 3),
                    val_strata_t=(0.25, 0.75),
                )
                doc = btrain.train_arm(cfg)

            self.assertEqual(doc['best_metric'], 'unguided_illegal_share')
            self.assertEqual(doc['best_epoch'], 1)
            self.assertEqual(doc['best_selection_key'], [0.25, 0.0, 0.5, 4.0])
            self.assertEqual(doc['best_val_loss_epoch'], 3)
            self.assertAlmostEqual(doc['best_val_loss'], 2.0)
            best_ck = btrain.ckpt_io.load_checkpoint(tmp_path / 'run/net84_atomic_shuffled_moves.pt', map_location='cpu')
            self.assertEqual(best_ck['epoch'], 1)

            # Missed Bug #1 regression: illegal readable team with empty showdown_errors counts >= 1 error.
            agg_regmb = bdata.aggregate_legality([{
                'reads_as_team': True, 'legal': False, 'copied_train': False, 'team': [],
                'rules': {}, 'showdown_errors': [], 'reasons': ['not in Reg M-B'],
            }])
            self.assertAlmostEqual(agg_regmb['errors_per_team'], 1.0)

            # Resuming with mismatched best_metric must raise ValueError.
            with (
                mock.patch.object(edata, 'load_nats_check_1024', return_value=(np.zeros((0, 84), dtype=np.int64), 'testsha')),
                mock.patch.object(btrain.sv, 'Validator', _StubValidator),
                self.assertRaisesRegex(ValueError, 'provenance mismatch'),
            ):
                btrain.train_arm(btrain.RunConfig(
                    arm='net84_atomic_shuffled_moves',
                    table_path=str(npz_path),
                    out_dir=str(tmp_path / 'run'),
                    epochs=3,
                    global_batch=8,
                    micro_batch=4,
                    val_batch=4,
                    legality_teams=2,
                    legality_batch=2,
                    best_metric='val_loss',
                    device='cpu',
                    amp_bf16=False,
                    smoke=True,
                    resume=True,
                    val_strata_t=(0.25, 0.75),
                ))

    def test_report_phase_transition_detection_and_echarts_pages(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1_curves = [
                {
                    'epoch': e,
                    'val_loss': 2.0 - 0.02 * e,
                    'illegal_share': 1.0 if e < 31 else (0.2 if e >= 35 else 0.6),
                    'copied_share': 0.0,
                    'effective_species': 30.0,
                    'rule_shares': {'Stat Points over 66': 0.8 if e < 32 else 0.1},
                    'unguided': {'illegal_share': 1.0 if e < 31 else 0.3},
                }
                for e in range(1, 41)
            ]
            s2_curves = [
                {
                    'epoch': e,
                    'val_loss': 3.0 - 0.01 * e,
                    'illegal_share': 0.95,
                    'copied_share': 0.0,
                    'effective_species': 20.0,
                    'rule_shares': {'does not parse as a team': 0.5},
                    'unguided': {'illegal_share': 0.98},
                }
                for e in range(1, 41)
            ]
            p1 = root / 's1.json'
            p2 = root / 's2.json'
            p1.write_text(json.dumps({'curves': s1_curves}))
            p2.write_text(json.dumps({'curves': s2_curves}))
            out_dir = root / 'out'
            rep = breport.build_report(
                {'net84_atomic_shuffled_moves': p1, 'net84_bpe50k_endpad_shuffled': p2},
                out_dir,
            )
            self.assertEqual(rep['verdict'], 'tokenization_destroys_phase_change')
            self.assertTrue(rep['arms']['net84_atomic_shuffled_moves']['guided_phase_transition']['detected'])
            self.assertFalse(rep['arms']['net84_bpe50k_endpad_shuffled']['guided_phase_transition']['detected'])
            html = (out_dir / 'phase-change-legality.html').read_text()
            self.assertIn('echarts@6.1.0', html)
            self.assertIn('dataZoom', html)
            self.assertTrue((out_dir / 'rules-net84_bpe50k_endpad_shuffled.html').exists())

    def test_validate_run_config_rejects_invalid_wsd_combinations(self) -> None:
        with self.assertRaisesRegex(ValueError, 'wsd_constant'):
            btrain.validate_run_config(btrain.RunConfig(lr_schedule='gidd_cosine', cooldown_epochs=10))
        with self.assertRaisesRegex(ValueError, 'adam_beta2'):
            btrain.validate_run_config(btrain.RunConfig(adam_beta2=1.0))
        with self.assertRaisesRegex(ValueError, 'cooldown_beta2'):
            btrain.validate_run_config(btrain.RunConfig(cooldown_beta2=0.0))
        with self.assertRaisesRegex(ValueError, 'cooldown_min_lr'):
            btrain.validate_run_config(btrain.RunConfig(lr_schedule='wsd_constant', peak_lr=5e-4, cooldown_min_lr=1e-3))
        btrain.validate_run_config(
            btrain.RunConfig(lr_schedule='wsd_constant', peak_lr=5e-4, adam_beta2=0.98, cooldown_epochs=15, cooldown_beta2=0.99, cooldown_min_lr=0.0)
        )
        # Ensure CLI parsers construct cleanly without conflicting flags
        parsed = btrain.build_arg_parser().parse_args([
            '--arm', 'net84_bpe50k_endpad_shuffled', '--table', 'x.npz', '--out-dir', 'out',
            '--run-name', 'net84_bpe50k_endpad_wsd', '--lr-schedule', 'wsd_constant',
            '--cooldown-epochs', '15', '--cooldown-beta2', '0.99', '--wandb-tags', 'issue-572,wsd',
        ])
        self.assertEqual(parsed.lr_schedule, 'wsd_constant')
        self.assertEqual(parsed.cooldown_epochs, 15)
        self.assertEqual(parsed.wandb_tags, 'issue-572,wsd')
        ap = baudit.build_arg_parser().parse_args(['--checkpoint', 'm.pt', '--table', 'x.npz', '--out', 'o.json'])
        self.assertEqual(ap.orders, 'standard_conf,random_order')

    def test_wsd_early_stop_triggers_sqrt_cooldown_from_best_trunk_and_switches_beta2(self) -> None:
        vocab = edata.load_regmb_vocab()
        rows = _sample_rows(vocab, n=16)
        ws = np.linspace(0.3, 0.7, 16, dtype=np.float32)
        val_seq = iter([4.0, 3.0, 3.1, 3.2, 3.3, 2.8, 2.6])
        recorded_betas: list[tuple[int, float]] = []

        class _StubValidator:
            def __init__(self, showdown: Any = None) -> None:
                pass

            def __call__(self, text: str, fmt: str = '') -> str | None:
                return None

            def close(self) -> None:
                pass

        def _fake_val(*args: Any, **kwargs: Any) -> dict[str, Any]:
            v = next(val_seq)
            return {'val_loss': v, 'val_unweighted_ce': v, 'val_strata': {'t_0.2500': v}}

        orig_train_ep = btrain._train_one_epoch

        def _spy_train_ep(*args: Any, **kwargs: Any):
            epoch = args[1]
            optimizer = args[7]
            recorded_betas.append((epoch, float(optimizer.param_groups[0]['betas'][1])))
            return orig_train_ep(*args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            npz_path = tmp_path / 'tiny.npz'
            all_val = np.zeros(16, dtype=bool)
            all_val[12:] = True
            np.savez(npz_path, all_X=rows, all_W=ws, all_val=all_val)

            with (
                mock.patch.object(edata, 'load_nats_check_1024', return_value=(np.zeros((0, 84), dtype=np.int64), 'testsha')),
                mock.patch.object(btrain.sv, 'Validator', _StubValidator),
                mock.patch.object(btrain, 'evaluate_val_loss', side_effect=_fake_val),
                mock.patch.object(btrain, '_train_one_epoch', side_effect=_spy_train_ep),
            ):
                cfg = btrain.RunConfig(
                    arm='net84_atomic_shuffled_moves',
                    run_name='net84_wsd_es_test',
                    table_path=str(npz_path),
                    out_dir=str(tmp_path / 'run'),
                    epochs=10,
                    global_batch=8,
                    micro_batch=4,
                    val_batch=4,
                    lr_schedule='wsd_constant',
                    peak_lr=5e-4,
                    warmup_steps=1,
                    adam_beta2=0.98,
                    patience=3,
                    early_stopping_threshold=0.0,
                    cooldown_epochs=2,
                    cooldown_min_lr=0.0,
                    cooldown_beta2=0.99,
                    cooldown_warmup_steps=0,
                    legality_teams=2,
                    legality_batch=2,
                    device='cpu',
                    amp_bf16=False,
                    smoke=True,
                    val_strata_t=(0.25,),
                )
                doc = btrain.train_arm(cfg)

            self.assertEqual(doc['stop_reason'], 'wsd_cooldown_complete')
            self.assertEqual(doc['trunk_stop_reason'], 'early_stopping')
            self.assertEqual(doc['trunk_best_epoch'], 2)
            self.assertEqual(doc['trunk_stopped_epoch'], 5)
            self.assertEqual(doc['cooldown_epochs_completed'], 2)
            self.assertEqual(doc['stopped_epoch'], 7)
            self.assertEqual(doc['best_epoch'], 7)
            self.assertAlmostEqual(doc['best_val_loss'], 2.6, places=6)

            curves = doc['curves']
            self.assertEqual([c['epoch'] for c in curves], [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual([c['phase'] for c in curves], ['trunk'] * 5 + ['cooldown'] * 2)
            self.assertEqual(recorded_betas, [(1, 0.98), (2, 0.98), (3, 0.98), (4, 0.98), (5, 0.98), (6, 0.99), (7, 0.99)])

            # Cooldown restored step from best trunk epoch 2 (2 steps/epoch -> step 4), then ran 2 steps/epoch -> 6, 8
            self.assertEqual(curves[1]['step'], 4)
            self.assertEqual(curves[4]['step'], 10)
            self.assertEqual(curves[5]['step'], 6)
            self.assertEqual(curves[6]['step'], 8)

            # Verify exact 1 - sqrt(progress) LR values on the last step of each cooldown epoch (steps 1 and 3 of 4)
            cd_sched = lr_sched.make_lr_at('wsd_sqrt', peak_lr=5e-4, total_steps=4, warmup_steps=0, min_lr=0.0)
            self.assertAlmostEqual(curves[5]['lr'], cd_sched(1), places=10)
            self.assertAlmostEqual(curves[6]['lr'], cd_sched(3), places=10)
            self.assertGreater(curves[5]['lr'], curves[6]['lr'])

            run_dir = tmp_path / 'run'
            for fname in (
                'net84_wsd_es_test.pt',
                'net84_wsd_es_test_trunk_best.pt',
                'net84_wsd_es_test_trunk_best_state.pt',
                'net84_wsd_es_test_cooldown_best.pt',
                'net84_wsd_es_test_cooldown_final.pt',
            ):
                self.assertTrue((run_dir / fname).exists(), f'missing {fname}')

    def test_wsd_epoch_cap_cooldown_and_resume_parity_across_boundary(self) -> None:
        vocab = edata.load_regmb_vocab()
        rows = _sample_rows(vocab, n=16)
        ws = np.linspace(0.3, 0.7, 16, dtype=np.float32)
        tok = FakeDelimTokenizer()

        class _StubValidator:
            def __init__(self, showdown: Any = None) -> None:
                pass

            def __call__(self, text: str, fmt: str = '') -> str | None:
                return None

            def close(self) -> None:
                pass

        def _tiny_bpe_builder(arm: str, *, vocab: Any, max_seq_len: int = 180, seed: int = 0):
            torch.manual_seed(seed)
            m = bmodels.Net84Bpe50k(vocab_size=50368, max_seq_len=max_seq_len, d=32, nhead=4, nlayer=1)
            return m, {'arm': arm, 'param_counts': {'non_vocab': 1, 'vocab': 1, 'total': 2}}

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            npz_path = tmp_path / 'tiny.npz'
            all_val = np.zeros(16, dtype=bool)
            all_val[12:] = True
            np.savez(npz_path, all_X=rows, all_W=ws, all_val=all_val)

            base_kw: dict[str, Any] = {
                'arm': 'net84_bpe50k_endpad_shuffled',
                'run_name': 'net84_bpe50k_endpad_wsd',
                'table_path': str(npz_path),
                'epochs': 2,
                'global_batch': 8,
                'micro_batch': 4,
                'val_batch': 4,
                'max_seq_len': 180,
                'lr_schedule': 'wsd_constant',
                'peak_lr': 5e-4,
                'warmup_steps': 1,
                'adam_beta2': 0.98,
                'patience': 3,
                'cooldown_epochs': 2,
                'cooldown_min_lr': 0.0,
                'cooldown_beta2': 0.99,
                'cooldown_warmup_steps': 0,
                'legality_teams': 1,
                'legality_batch': 1,
                'device': 'cpu',
                'amp_bf16': False,
                'smoke': True,
                'val_strata_t': (0.25,),
            }

            with (
                mock.patch.object(edata, 'load_nats_check_1024', return_value=(np.zeros((0, 84), dtype=np.int64), 'testsha')),
                mock.patch.object(btrain.sv, 'Validator', _StubValidator),
                mock.patch.object(btrain, 'load_ettin_tokenizer', return_value=tok),
                mock.patch.object(bmodels, 'build_arm_model', side_effect=_tiny_bpe_builder),
            ):
                res_full = btrain.train_arm(btrain.RunConfig(out_dir=str(tmp_path / 'full'), **base_kw))
                self.assertEqual(res_full['stop_reason'], 'wsd_cooldown_complete')
                self.assertEqual(res_full['trunk_stop_reason'], 'epoch_cap')
                self.assertEqual(len(res_full['curves']), 4)

                # Interrupt mid-trunk (ep 1), at exact trunk->cooldown boundary (ep 2), and mid-cooldown (ep 3)
                res_dir = str(tmp_path / 'resumed')
                for stop_ep, do_res in ((1, False), (2, True), (3, True), (None, True)):
                    res_part = btrain.train_arm(
                        btrain.RunConfig(out_dir=res_dir, stop_after_epoch=stop_ep, resume=do_res, **base_kw)
                    )

            self.assertEqual(res_part['stop_reason'], 'wsd_cooldown_complete')
            self.assertEqual(len(res_part['curves']), 4)
            for c_full, c_res in zip(res_full['curves'], res_part['curves'], strict=True):
                self.assertEqual(c_full['epoch'], c_res['epoch'])
                self.assertEqual(c_full['phase'], c_res['phase'])
                self.assertEqual(c_full['cooldown_epoch'], c_res['cooldown_epoch'])
                self.assertEqual(c_full['beta2'], c_res['beta2'])
                self.assertAlmostEqual(c_full['lr'], c_res['lr'], places=10)
                self.assertLess(abs(c_full['train_loss'] - c_res['train_loss']), 1e-5)
                self.assertLess(abs(c_full['val_loss'] - c_res['val_loss']), 1e-5)

    def test_random_order_sampling_batch_invariance_and_gate_a_audit(self) -> None:
        m = bmodels.Net84Bpe50k(vocab_size=64, max_seq_len=16, d=32, nhead=4, nlayer=1).eval()
        r_all, ranks_all = btrain.sample_single_head_random_order(
            m, 2, seq_len=16, mask_id=63, device=torch.device('cpu'),
            ask=0.53, guidance=2.0, temperature=0.8, row_seeds=[300, 301],
        )
        r0, _ = btrain.sample_single_head_random_order(
            m, 1, seq_len=16, mask_id=63, device=torch.device('cpu'),
            ask=0.53, guidance=2.0, temperature=0.8, row_seeds=[300],
        )
        r1, _ = btrain.sample_single_head_random_order(
            m, 1, seq_len=16, mask_id=63, device=torch.device('cpu'),
            ask=0.53, guidance=2.0, temperature=0.8, row_seeds=[301],
        )
        self.assertTrue(bool((r_all != 63).all()))
        self.assertEqual(sorted(ranks_all[0].tolist()), list(range(16)))
        self.assertEqual(sorted(ranks_all[1].tolist()), list(range(16)))
        self.assertTrue(torch.equal(r_all[0], r0[0]))
        self.assertTrue(torch.equal(r_all[1], r1[0]))

        # Gate A with diversity checks
        lo, hi = baudit.wilson_ci_95(32, 64)
        self.assertLess(lo, 0.50)
        self.assertGreater(hi, 0.50)
        passing = baudit.enrich_mode_summary({
            'legality_teams': 64, 'legal_count': 36, 'legal_share': 36 / 64,
            'illegal_share': 28 / 64, 'unreadable_share': 10 / 64,
            'distinct_lineups': 24, 'effective_species': 18.5, 'copied_share': 0.0,
        })
        self.assertTrue(passing['gate_a']['passed'])
        self.assertAlmostEqual(passing['legal_given_parseable'], 36 / 54, places=3)

        collapsed = baudit.check_gate_a_with_diversity({
            'legality_teams': 64, 'legal_share': 0.85,
            'distinct_lineups': 4, 'effective_species': 7.0, 'copied_share': 0.0,
        })
        self.assertFalse(collapsed['passed'])
        self.assertFalse(collapsed['checks']['distinct_lineups_ge_bar'])
        self.assertFalse(collapsed['checks']['effective_species_ge_15'])


if __name__ == '__main__':
    unittest.main()
