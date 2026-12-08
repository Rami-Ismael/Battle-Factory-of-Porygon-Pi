"""Unit tests for decoupled/random Ettin sampler modes and the #613 CFG trajectory diagnostic."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _p in (_SCRIPTS_DIR, _SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ettin_cfg_trajectory_diagnostic as diag
import ettin_mdlm_data as edata
import ettin_mdlm_sample as esample
import inplace_prompt_grid as ipg
import masked_diffusion_text as diffusion_text
import net84_bpe_models as bmodels
from test_ettin_mdlm import FakeEttinTokenizer, TinyModernBertForMaskedLM, VOCAB_PATH


class EttinSamplerModesTest(unittest.TestCase):
    def _setup_model(self):
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        torch.manual_seed(17)
        model = TinyModernBertForMaskedLM(vocab_size=len(tok), dim=16, pad_id=tok.pad_token_id).eval()
        return tok, vocab, batcher, model

    def test_sparse_masked_only_matches_dense_greedy_bit_for_bit(self) -> None:
        tok, _, batcher, _ = self._setup_model()

        class _PosDistinctModel(torch.nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.bias = torch.nn.Parameter(torch.linspace(-1.0, 1.0, vocab_size))

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
                bsz, seq_len = input_ids.shape
                scale = 1.0 + torch.arange(seq_len, device=input_ids.device, dtype=torch.float32).view(1, seq_len, 1) * 0.01
                logits = self.bias.view(1, 1, -1).expand(bsz, seq_len, -1) * scale
                return type('Out', (), {'logits': logits})()

        model = _PosDistinctModel(len(tok)).eval()
        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0).expand(2, -1)
        uncond = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).expand(2, -1)
        r_dense = esample.sample_ettin_mdlm(
            model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
            canvas_uncond=uncond, guidance=2.0, temperature=0.0, steps=12,
            sparse_masked_only=False,
        )
        r_sparse = esample.sample_ettin_mdlm(
            model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
            canvas_uncond=uncond, guidance=2.0, temperature=0.0, steps=12,
            sparse_masked_only=True,
        )
        self.assertTrue(torch.equal(r_dense.ids, r_sparse.ids))
        self.assertTrue(torch.equal(r_dense.commit_rank, r_sparse.commit_rank))
        self.assertTrue(torch.equal(r_dense.commit_step, r_sparse.commit_step))

    def test_decoupled_cond_uncond_and_random_confidence_sources_and_telemetry(self) -> None:
        _, _, batcher, model = self._setup_model()
        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0).expand(2, -1)
        uncond = torch.from_numpy(batcher.blank_canvas_ids(None)).unsqueeze(0).expand(2, -1)
        for src in ('guided', 'cond', 'uncond', 'random'):
            res = esample.sample_ettin_mdlm(
                model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
                canvas_uncond=uncond, guidance=2.0, temperature=1.0, steps=8,
                row_seeds=[100, 101], confidence_source=src, sparse_masked_only=True,
                collect_step_stats=True,
            )
            self.assertFalse((res.ids[:, batcher.slot_indices] == batcher.mask_id).any().item())
            self.assertEqual(sorted(res.commit_rank[0].tolist()), list(range(batcher.num_slot_tokens)))
            self.assertEqual(len(res.step_stats), res.steps_run)
            self.assertIsNotNone(res.step_stats[0]['mean_drawn_conf'])
            self.assertIsNotNone(res.step_stats[0]['mean_cond_conf'])
            self.assertIsNotNone(res.step_stats[0]['mean_uncond_conf'])
            self.assertIsNotNone(res.step_stats[0]['mean_kl_cond_uncond'])

    def test_random_order_batch_size_invariance(self) -> None:
        _, _, batcher, model = self._setup_model()
        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0)
        r_single = [
            esample.sample_ettin_mdlm(
                model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
                guidance=1.0, temperature=1.0, steps=6, row_seeds=[500 + i],
                confidence_source='random',
            )
            for i in range(2)
        ]
        r_batch = esample.sample_ettin_mdlm(
            model, cond.expand(2, -1), batcher.slot_indices, mask_id=batcher.mask_id,
            guidance=1.0, temperature=1.0, steps=6, row_seeds=[500, 501],
            confidence_source='random',
        )
        for i in range(2):
            self.assertTrue(torch.equal(r_single[i].ids[0], r_batch.ids[i]))
            self.assertTrue(torch.equal(r_single[i].commit_rank[0], r_batch.commit_rank[i]))

    def test_uncond_confidence_requires_canvas_uncond(self) -> None:
        _, _, batcher, model = self._setup_model()
        cond = torch.from_numpy(batcher.blank_canvas_ids(0.53)).unsqueeze(0)
        with self.assertRaisesRegex(ValueError, 'canvas_uncond'):
            esample.sample_ettin_mdlm(
                model, cond, batcher.slot_indices, mask_id=batcher.mask_id,
                canvas_uncond=None, guidance=1.0, steps=4, confidence_source='uncond',
            )


class TrajectoryForensicsTest(unittest.TestCase):
    def test_forensics_detects_before_species_duplicate_and_unlearnable_move(self) -> None:
        tok = FakeEttinTokenizer()
        vocab = edata.load_regmb_vocab(VOCAB_PATH)
        batcher = edata.EttinFastBatcher(tok, vocab, null_ask='n/a')
        built = diffusion_text.in_place_text(edata.make_blank_all6_task(), 0.53, tok, edata.TEXT_LIMIT, null_ask='n/a')
        n_toks = batcher.num_slot_tokens
        # Build synthetic filled_ids (non-pad token 7 everywhere in slots) and deterministic commit_ranks
        # where moves/statPoints commit early (ranks 0..) and species commit late (highest ranks).
        filled = np.tile(batcher.blank_canvas_ids(0.53), (2, 1))
        filled[:, batcher.slot_indices] = 7
        ranks = np.zeros((2, n_toks), dtype=np.int64)
        cursor = 0
        non_sp_indices: list[int] = []
        sp_indices: list[int] = []
        for s in built.slots:
            idxs = list(range(cursor, cursor + s.length))
            if s.field == 'species':
                sp_indices.extend(idxs)
            else:
                non_sp_indices.extend(idxs)
            cursor += s.length
        order = non_sp_indices + sp_indices
        for r, idx in enumerate(order):
            ranks[:, idx] = r

        fake_team = [
            {'species': 'Incineroar', 'moves': ['Fake Out', 'Moonblast', 'Protect', 'Flare Blitz']},
            {'species': 'Incineroar', 'moves': ['Fake Out', 'NotARealMoveXYZ', 'Protect', 'Parting Shot']},
            {'species': 'Flutter Mane', 'moves': ['Moonblast', 'Shadow Ball', 'Icy Wind', 'Protect']},
            {'species': 'Rillaboom', 'moves': ['Fake Out', 'Grassy Glide', 'Wood Hammer', 'Protect']},
            {'species': 'Urshifu', 'moves': ['Surging Strikes', 'Close Combat', 'Aqua Jet', 'Detect']},
            {'species': 'Amoonguss', 'moves': ['Moonblast', 'Rage Powder', 'Pollen Puff', 'Protect']},
        ]
        verdicts = [
            {
                'legal': False,
                'reads_as_team': True,
                'team': fake_team,
                'showdown_errors': ["Incineroar can't learn Moonblast."],
            },
            {
                'legal': True,
                'reads_as_team': True,
                'team': [
                    {'species': f'Mon{i}', 'moves': ['Protect', 'Fake Out', 'Moonblast', 'Spore']}
                    for i in range(6)
                ],
                'showdown_errors': [],
            },
        ]
        regmb = ipg.vocabulary()
        forensics, summaries = diag.compute_trajectory_forensics(
            filled, ranks, built.slots, verdicts, pad_id=batcher.pad_id, regmb_names=regmb
        )
        self.assertEqual(len(summaries), 2)
        # Since every non-species token had lower rank than species, before-own-species rate must be 1.0!
        self.assertEqual(forensics['before_own_species_rates']['moves']['pct_content_before_own_species_first'], 1.0)
        self.assertEqual(forensics['duplicate_species_forensics']['teams_with_dup_species'], 1)
        self.assertEqual(forensics['duplicate_species_forensics']['dup_species_instances'], 1)
        self.assertEqual(forensics['illegal_move_forensics']['unlearnable_valid']['count'], 1)
        self.assertGreaterEqual(forensics['illegal_move_forensics']['unknown_regmb']['count'], 1)

    def test_cls_bpe_sampler_and_parser(self) -> None:
        torch.manual_seed(3)
        model = bmodels.Net84Bpe50k(vocab_size=64, max_seq_len=12, d=16, nhead=4, nlayer=1).eval()
        ids, ranks = diag.sample_cls_bpe_confidence(
            model, 2, seq_len=12, mask_id=60, prefix_ids=(61,),
            device=torch.device('cpu'), ask=0.5, guidance=2.0, temperature=1.0, row_seeds=[10, 11],
        )
        self.assertTrue((ids[:, 0] == 61).all().item())
        self.assertFalse((ids == 60).any().item())
        self.assertTrue((ranks[:, 0] == -1).all().item())
        self.assertEqual(sorted(ranks[0, 1:].tolist()), list(range(11)))
        line = 'Incineroar|Intimidate|Sitrus Berry|Fake Out|Flare Blitz|Parting Shot|Protect|Careful|32 0 12 0 22 0\n'
        raw = '[CLS]' + (line * 6) + '[SEP][SEP]'
        team = diag._parse_compact_cls_team(raw, eos_token='[SEP]', cls_token='[CLS]')
        self.assertEqual(len(team), 6)
        self.assertEqual(team[0]['species'], 'Incineroar')


if __name__ == '__main__':
    unittest.main()
