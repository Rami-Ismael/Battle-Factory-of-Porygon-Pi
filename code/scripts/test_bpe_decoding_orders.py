"""Unit tests for all 11 BPE decoding orders in `ettin_mdlm_sample.py` and 8 orders in `net84_bpe_train.py` (#588)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import torch
import torch.nn as nn

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import bpe_infill_decoding_orders_probe as iprobe
import bpe_sampling_comparison as sampling_comparison
import ettin_mdlm_eval as eeval
import ettin_mdlm_sample as esamp
import net84_bpe_models as bmodels
import net84_bpe_train as btrain


class _ControlledEttinModel(nn.Module):
    """Deterministic tiny model emitting scripted logits per `(is_uncond, position)` for exact order tests."""

    cond_logits: torch.Tensor
    uncond_logits: torch.Tensor

    def __init__(self, vocab_size: int, cond_logits: torch.Tensor, uncond_logits: torch.Tensor, uncond_marker_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.register_buffer('cond_logits', cond_logits)      # [L, V]
        self.register_buffer('uncond_logits', uncond_logits)  # [L, V]
        self.uncond_marker_id = int(uncond_marker_id)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        is_uncond = input_ids[:, 0] == self.uncond_marker_id
        out = torch.where(
            is_uncond[:, None, None],
            self.uncond_logits.unsqueeze(0).expand(input_ids.shape[0], -1, -1),
            self.cond_logits.unsqueeze(0).expand(input_ids.shape[0], -1, -1),
        )
        # Small state-dependent perturbation so sequential masking changes logits smoothly
        filled_cnt = (input_ids != 99).float().sum(dim=1, keepdim=True).unsqueeze(-1) * 1e-4
        return type('_Out', (), {'logits': out + filled_cnt})()


class _ControlledSingleHeadModel(nn.Module):
    """Tiny `Net84Bpe50k`-compatible model with scripted `(cond, uncond)` logits via `forward_hidden` + `lm_head`."""

    cond_logits: torch.Tensor
    uncond_logits: torch.Tensor

    def __init__(self, vocab_size: int, cond_logits: torch.Tensor, uncond_logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer('cond_logits', cond_logits)      # [L, V]
        self.register_buffer('uncond_logits', uncond_logits)  # [L, V]
        self.lm_head = nn.Linear(vocab_size, vocab_size, bias=True)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.eye(vocab_size))
            self.lm_head.bias.zero_()

    def forward_hidden(self, x: torch.Tensor, t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        is_uncond = torch.isnan(w)
        out = torch.where(
            is_uncond[:, None, None],
            self.uncond_logits.unsqueeze(0).expand(x.shape[0], -1, -1),
            self.cond_logits.unsqueeze(0).expand(x.shape[0], -1, -1),
        )
        return out


class TestBpeDecodingOrders(unittest.TestCase):
    def test_score_positions_distinguishes_confidence_margin_and_entropy(self) -> None:
        # 3 positions over V=8:
        # pos 0: [0.60, 0.39, 0.01/6 ...] -> highest top-1 (0.60), SMALL margin (0.21), LOWEST entropy (0.71 nats)
        # pos 1: [0.55, 0.15, 0.05*6]     -> lower top-1 (0.55), LARGEST margin (0.40), higher entropy (1.51 nats)
        # pos 2: [0.58, 0.30, 0.02*6]     -> mid top-1 (0.58), mid margin (0.28), mid entropy (1.17 nats)
        probs = torch.tensor([[
            [0.60, 0.39, 0.002, 0.002, 0.002, 0.002, 0.001, 0.001],
            [0.55, 0.15, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            [0.58, 0.30, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
        ]], dtype=torch.float32)

        conf = esamp.score_positions_from_probs(probs, rule='confidence')
        marg = esamp.score_positions_from_probs(probs, rule='margin')
        entr = esamp.score_positions_from_probs(probs, rule='entropy')
        temp = esamp.score_positions_from_probs(probs, rule='tempered_confidence_t1')

        self.assertEqual(int(conf.argmax(dim=-1).item()), 0)
        self.assertEqual(int(marg.argmax(dim=-1).item()), 1)
        self.assertEqual(int(entr.argmax(dim=-1).item()), 0)
        self.assertTrue(torch.allclose(conf, temp))
        self.assertAlmostEqual(float(marg[0, 1].item()), 0.40, places=5)
        self.assertLess(float(entr[0, 1].item()), float(entr[0, 0].item()))

    def test_cond_margin_and_cond_entropy_decouple_order_from_cfg_hijack(self) -> None:
        vocab_size = 10
        mask_id = 9
        seq_len = 5
        slot_indices = [1, 2, 3, 4]
        # Construct logits so:
        # - On unguided p_cond: slot 0 (pos 1) is sharpest (highest margin, lowest entropy), slot 1 (pos 2) is flat.
        # - On uncond: slot 1 (pos 2) has strong anti-token-0 mass so CFG g=2.0 amplifies slot 1 above slot 0!
        cond_logits = torch.zeros((seq_len, vocab_size), dtype=torch.float32)
        uncond_logits = torch.zeros((seq_len, vocab_size), dtype=torch.float32)
        # Slot 0 (pos 1): sharp on cond AND sharp on uncond (so CFG stays similar)
        cond_logits[1] = torch.tensor([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        uncond_logits[1] = torch.tensor([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        # Slot 1 (pos 2): flatter on cond (token 2 = 2.0), NEGATIVE on uncond (token 2 = -3.0) -> CFG g=2.0 gives 7.0!
        cond_logits[2] = torch.tensor([0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        uncond_logits[2] = torch.tensor([0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        # Slots 2, 3: flat
        cond_logits[3] = torch.tensor([0.5, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        uncond_logits[3] = cond_logits[3].clone()
        cond_logits[4] = torch.tensor([0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0])
        uncond_logits[4] = cond_logits[4].clone()

        # 1) Ettin sampler
        model_e = _ControlledEttinModel(vocab_size, cond_logits, uncond_logits, uncond_marker_id=8)
        c_cond = torch.tensor([[7, mask_id, mask_id, mask_id, mask_id]], dtype=torch.long)
        c_uncond = torch.tensor([[8, mask_id, mask_id, mask_id, mask_id]], dtype=torch.long)

        r_marg = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, canvas_uncond=c_uncond,
            guidance=2.0, temperature=0.0, steps=4, row_seeds=[42], decoding_order='margin',
        )
        r_cmarg = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, canvas_uncond=c_uncond,
            guidance=2.0, temperature=0.0, steps=4, row_seeds=[42], decoding_order='cond_margin',
        )
        r_entr = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, canvas_uncond=c_uncond,
            guidance=2.0, temperature=0.0, steps=4, row_seeds=[42], decoding_order='entropy',
        )
        r_centr = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, canvas_uncond=c_uncond,
            guidance=2.0, temperature=0.0, steps=4, row_seeds=[42], decoding_order='cond_entropy',
        )
        # Guided margin/entropy get hijacked to pick slot 1 first; cond_margin/cond_entropy pick slot 0 first!
        self.assertEqual(int(r_marg.commit_rank[0, 1].item()), 0)
        self.assertEqual(int(r_cmarg.commit_rank[0, 0].item()), 0)
        self.assertEqual(int(r_entr.commit_rank[0, 1].item()), 0)
        self.assertEqual(int(r_centr.commit_rank[0, 0].item()), 0)

        # At g=1.0, cond_margin == margin and cond_entropy == entropy bit-for-bit.
        g1_m = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=4, row_seeds=[42], decoding_order='margin',
        )
        g1_cm = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=4, row_seeds=[42], decoding_order='cond_margin',
        )
        g1_e = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=4, row_seeds=[42], decoding_order='entropy',
        )
        g1_ce = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=4, row_seeds=[42], decoding_order='cond_entropy',
        )
        self.assertTrue(torch.equal(g1_m.ids, g1_cm.ids))
        self.assertTrue(torch.equal(g1_m.commit_rank, g1_cm.commit_rank))
        self.assertTrue(torch.equal(g1_e.ids, g1_ce.ids))
        self.assertTrue(torch.equal(g1_e.commit_rank, g1_ce.commit_rank))

        # 2) Net84 BPE single-head sampler: exact same CFG decoupling!
        model_b = cast(Any, _ControlledSingleHeadModel(vocab_size, cond_logits[1:], uncond_logits[1:]))
        _, rk_m = btrain.sample_single_head(
            model_b, 1, seq_len=4, mask_id=mask_id, device=torch.device('cpu'),
            ask=0.5, guidance=2.0, decoding_order='margin', temperature=0.0, row_seeds=[42],
        )
        _, rk_cm = btrain.sample_single_head(
            model_b, 1, seq_len=4, mask_id=mask_id, device=torch.device('cpu'),
            ask=0.5, guidance=2.0, decoding_order='cond_margin', temperature=0.0, row_seeds=[42],
        )
        _, rk_e = btrain.sample_single_head(
            model_b, 1, seq_len=4, mask_id=mask_id, device=torch.device('cpu'),
            ask=0.5, guidance=2.0, decoding_order='entropy', temperature=0.0, row_seeds=[42],
        )
        _, rk_ce = btrain.sample_single_head(
            model_b, 1, seq_len=4, mask_id=mask_id, device=torch.device('cpu'),
            ask=0.5, guidance=2.0, decoding_order='cond_entropy', temperature=0.0, row_seeds=[42],
        )
        self.assertEqual(int(rk_m[0, 1].item()), 0)
        self.assertEqual(int(rk_cm[0, 0].item()), 0)
        self.assertEqual(int(rk_e[0, 1].item()), 0)
        self.assertEqual(int(rk_ce[0, 0].item()), 0)

    def test_fixed_and_field_structured_orders_on_ettin(self) -> None:
        vocab_size = 12
        mask_id = 11
        seq_len = 9
        slot_indices = [1, 2, 3, 4, 5, 6, 7, 8]
        # Give set slots (local 4..7) much sharper logits than species slots (local 0, 1, 2, 3)
        cond_logits = torch.zeros((seq_len, vocab_size), dtype=torch.float32)
        for pos in range(1, 5):
            cond_logits[pos, 0] = 1.0 + 0.3 * pos
            cond_logits[pos, mask_id] = -5.0
        for pos in range(5, 9):
            cond_logits[pos, 1] = 6.0  # much higher confidence & margin than species
            cond_logits[pos, mask_id] = -5.0
        model_e = _ControlledEttinModel(vocab_size, cond_logits, cond_logits, uncond_marker_id=10)
        c_cond = torch.tensor([[9] + [mask_id] * 8], dtype=torch.long)

        # left_to_right
        r_ltr = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
            row_seeds=[100], decoding_order='left_to_right',
        )
        self.assertEqual(r_ltr.commit_rank[0].tolist(), list(range(8)))

        # species_first with custom permutation
        custom_order = [3, 1, 7, 5, 0, 2, 4, 6]
        r_sf = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
            row_seeds=[100], decoding_order='species_first', fixed_order=custom_order,
        )
        expected_ranks = [0] * 8
        for step, local_idx in enumerate(custom_order):
            expected_ranks[local_idx] = step
        self.assertEqual(r_sf.commit_rank[0].tolist(), expected_ranks)

        # species_then_confidence & species_then_margin must commit all stage1 indices (0, 2, 3) in ranks 0..2
        stage1 = [0, 2, 3]
        for order in ('species_then_confidence', 'species_then_margin'):
            r_st = esamp.sample_ettin_mdlm(
                model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
                row_seeds=[100], decoding_order=order, stage1_local_indices=stage1,
            )
            s1_ranks = sorted(int(r_st.commit_rank[0, idx].item()) for idx in stage1)
            self.assertEqual(s1_ranks, [0, 1, 2], f'{order} violated species-first stage gate')

        # random_perm matches legacy random bit-for-bit
        r_rand = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
            row_seeds=[100], decoding_order='random',
        )
        r_rperm = esamp.sample_ettin_mdlm(
            model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
            row_seeds=[100], decoding_order='random_perm',
        )
        self.assertTrue(torch.equal(r_rand.ids, r_rperm.ids))
        self.assertTrue(torch.equal(r_rand.commit_rank, r_rperm.commit_rank))

        # Validation guards
        with self.assertRaisesRegex(ValueError, 'fixed_order'):
            esamp.sample_ettin_mdlm(
                model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
                row_seeds=[100], decoding_order='species_first',
            )
        with self.assertRaisesRegex(ValueError, 'stage1_local_indices'):
            esamp.sample_ettin_mdlm(
                model_e, c_cond, slot_indices, mask_id=mask_id, guidance=1.0, steps=8,
                row_seeds=[100], decoding_order='species_then_margin',
            )

    def test_batch_size_invariance_all_11_ettin_orders(self) -> None:
        torch.manual_seed(7)
        vocab_size = 24
        mask_id = 23
        seq_len = 14
        slot_indices = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        num_slots = len(slot_indices)
        cond_logits = torch.randn((seq_len, vocab_size)) * 1.5
        uncond_logits = torch.randn((seq_len, vocab_size)) * 1.5
        model_e = _ControlledEttinModel(vocab_size, cond_logits, uncond_logits, uncond_marker_id=21)
        c_cond_1 = torch.tensor([[20, 0, *[mask_id] * num_slots, 0, 0]], dtype=torch.long)
        c_uncond_1 = torch.tensor([[21, 0, *[mask_id] * num_slots, 0, 0]], dtype=torch.long)
        seeds = [301, 302, 303, 304]
        fixed_order = [5, 0, 6, 1, 7, 2, 8, 3, 9, 4]
        stage1 = [0, 5, 9]

        all_11 = (*esamp.LAYOUT_AGNOSTIC_DECODING_ORDERS, *esamp.FIELD_STRUCTURED_DECODING_ORDERS)
        self.assertEqual(len(all_11), 11)
        for order in all_11:
            for guidance in (1.0, 2.0):
                fo = fixed_order if order == 'species_first' else None
                s1 = stage1 if order in ('species_then_confidence', 'species_then_margin') else None
                res_b4 = esamp.sample_ettin_mdlm(
                    model_e, c_cond_1.expand(4, -1), slot_indices,
                    mask_id=mask_id,
                    canvas_uncond=(c_uncond_1.expand(4, -1) if guidance != 1.0 else None),
                    guidance=guidance, temperature=1.0, steps=num_slots,
                    row_seeds=seeds, decoding_order=order, fixed_order=fo, stage1_local_indices=s1,
                )
                self.assertEqual(int((res_b4.ids[:, slot_indices] == mask_id).sum().item()), 0)
                for i, s in enumerate(seeds):
                    res_b1 = esamp.sample_ettin_mdlm(
                        model_e, c_cond_1, slot_indices,
                        mask_id=mask_id,
                        canvas_uncond=(c_uncond_1 if guidance != 1.0 else None),
                        guidance=guidance, temperature=1.0, steps=num_slots,
                        row_seeds=[s], decoding_order=order, fixed_order=fo, stage1_local_indices=s1,
                    )
                    self.assertTrue(
                        torch.equal(res_b4.ids[i], res_b1.ids[0]),
                        f'Ettin batch invariance failed on order={order} g={guidance} row={i}',
                    )
                    self.assertTrue(
                        torch.equal(res_b4.commit_rank[i], res_b1.commit_rank[0]),
                        f'Ettin commit_rank batch invariance failed on order={order} g={guidance} row={i}',
                    )
                    self.assertEqual(sorted(res_b4.commit_rank[i].tolist()), list(range(num_slots)))

        # Also verify tempered_confidence_t1 is sparse-vs-dense invariant and stochastic across seeds.
        r_sp = esamp.sample_ettin_mdlm(
            model_e, c_cond_1.expand(4, -1), slot_indices, mask_id=mask_id, guidance=1.0,
            steps=num_slots, row_seeds=seeds, decoding_order='tempered_confidence_t1', sparse_masked_only=True,
        )
        r_dn = esamp.sample_ettin_mdlm(
            model_e, c_cond_1.expand(4, -1), slot_indices, mask_id=mask_id, guidance=1.0,
            steps=num_slots, row_seeds=seeds, decoding_order='tempered_confidence_t1', sparse_masked_only=False,
        )
        self.assertTrue(torch.equal(r_sp.ids, r_dn.ids))
        self.assertTrue(torch.equal(r_sp.commit_rank, r_dn.commit_rank))
        unique_orders = {tuple(r_sp.commit_rank[i].tolist()) for i in range(4)}
        self.assertGreater(len(unique_orders), 1)

    def test_batch_size_invariance_all_8_net84_bpe_orders(self) -> None:
        torch.manual_seed(11)
        vocab_size = 32
        mask_id = 31
        seq_len = 12
        # 1) Exact batch-size invariance on a zero-BLAS-noise single-head model across all 8 orders.
        cond_logits = torch.randn((seq_len, vocab_size)) * 1.5
        uncond_logits = torch.randn((seq_len, vocab_size)) * 1.5
        ctrl_model = cast(Any, _ControlledSingleHeadModel(vocab_size, cond_logits, uncond_logits).eval())
        # 2) Also smoke-test a real Net84Bpe50k backbone end-to-end across all 8 orders.
        real_model = bmodels.Net84Bpe50k(vocab_size=vocab_size, max_seq_len=seq_len, d=32, nhead=4, nlayer=1, dropout=0.0).eval()
        seeds = [501, 502, 503, 504]

        all_8 = btrain.LAYOUT_AGNOSTIC_DECODING_ORDERS
        self.assertEqual(len(all_8), 8)
        for order in all_8:
            for guidance in (1.0, 2.0):
                for prefix_ids in ((), (30,)):
                    ask = 0.53 if guidance != 1.0 else None
                    ids_b4, rk_b4 = btrain.sample_single_head(
                        ctrl_model, 4, seq_len=seq_len, mask_id=mask_id, device=torch.device('cpu'),
                        ask=ask, guidance=guidance, decoding_order=order, row_seeds=seeds, prefix_ids=prefix_ids,
                    )
                    self.assertEqual(int((ids_b4 == mask_id).sum().item()), 0)
                    if prefix_ids:
                        self.assertTrue((ids_b4[:, 0] == 30).all().item())
                        self.assertTrue((rk_b4[:, 0] == -1).all().item())
                    if order == 'left_to_right':
                        expected = list(range(seq_len - len(prefix_ids)))
                        self.assertEqual(rk_b4[0, len(prefix_ids):].tolist(), expected)
                    for i, s in enumerate(seeds):
                        ids_b1, rk_b1 = btrain.sample_single_head(
                            ctrl_model, 1, seq_len=seq_len, mask_id=mask_id, device=torch.device('cpu'),
                            ask=ask, guidance=guidance, decoding_order=order, row_seeds=[s], prefix_ids=prefix_ids,
                        )
                        self.assertTrue(
                            torch.equal(ids_b4[i], ids_b1[0]),
                            f'Net84Bpe batch invariance failed on order={order} g={guidance} prefix={prefix_ids}',
                        )
                        self.assertTrue(
                            torch.equal(rk_b4[i], rk_b1[0]),
                            f'Net84Bpe commit_rank batch invariance failed on order={order} g={guidance} prefix={prefix_ids}',
                        )
                        self.assertEqual(
                            sorted(rk_b4[i, len(prefix_ids):].tolist()),
                            list(range(seq_len - len(prefix_ids))),
                        )
            ids_real, rk_real = btrain.sample_single_head(
                real_model, 2, seq_len=seq_len, mask_id=mask_id, device=torch.device('cpu'),
                ask=0.53, guidance=2.0, decoding_order=order, row_seeds=[701, 702],
            )
            self.assertEqual(int((ids_real == mask_id).sum().item()), 0)
            self.assertEqual(sorted(rk_real[0].tolist()), list(range(seq_len)))


def _sample_six_mon_team(items: tuple[str, ...]) -> iprobe.TeamSlots:
    species = ('Annihilape', 'Dragonite', 'Mamoswine', 'Whimsicott', 'Charizard', 'Glimmora')
    abilities = ('Defiant', 'Inner Focus', 'Oblivious', 'Prankster', 'Blaze', 'Toxic Debris')
    moves = (
        ['Close Combat', 'Phantom Force', 'Rock Tomb', 'Taunt'],
        ['Dragon Claw', 'Extreme Speed', 'Low Kick', 'Protect'],
        ['Earthquake', 'High Horsepower', 'Ice Shard', 'Protect'],
        ['Encore', 'Light Screen', 'Moonblast', 'Tailwind'],
        ['Heat Wave', 'Protect', 'Solar Beam', 'Weather Ball'],
        ['Earth Power', 'Power Gem', 'Sludge Bomb', 'Spiky Shield'],
    )
    out: iprobe.TeamSlots = []
    for i in range(6):
        out.append({
            'slot': i + 1,
            'species': species[i],
            'ability': abilities[i],
            'item': items[i],
            'moves': list(moves[i]),
            'nature': 'Adamant',
            'statPoints': {'hp': 4, 'atk': 32, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 30},
        })
    return out


class TestStage3DecodingOrderWiring(unittest.TestCase):
    def test_stage3_order_kwargs_populates_field_structured_hooks(self) -> None:
        class _FakeBatcher:
            slot_indices = torch.tensor([10, 11, 20, 21, 30, 31], dtype=torch.long)

            def slot_positions(self, *, field: str) -> list[int]:
                table = {
                    'species': [10, 11],
                    'ability': [20],
                    'item': [21],
                    'moves': [30],
                    'nature': [31],
                    'statPoints': [],
                }
                return table[field]

        batcher = cast(Any, _FakeBatcher())
        kw_conf = eeval._stage3_order_kwargs(batcher, 'confidence')
        self.assertEqual(kw_conf, {'decoding_order': 'confidence', 'fixed_order': None, 'stage1_local_indices': None})

        kw_sf = eeval._stage3_order_kwargs(batcher, 'species_first')
        self.assertEqual(kw_sf['decoding_order'], 'species_first')
        self.assertEqual(kw_sf['fixed_order'], [0, 1, 2, 3, 4, 5])
        self.assertIsNone(kw_sf['stage1_local_indices'])

        kw_stm = eeval._stage3_order_kwargs(batcher, 'species_then_margin')
        self.assertEqual(kw_stm['decoding_order'], 'species_then_margin')
        self.assertIsNone(kw_stm['fixed_order'])
        self.assertEqual(kw_stm['stage1_local_indices'], [0, 1])

        with self.assertRaises(ValueError):
            eeval._stage3_order_kwargs(batcher, 'not_a_real_order')

    def test_stage3_meta_resume_guard_is_symmetric_and_legacy_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / 'mask_lab_meta.json'
            base = {
                'checkpoint_sha256': 'abc123',
                'steps': 324,
                'temperature': 1.0,
                'seed': 2026,
                'canvas_layout': 'fixed_644_pad',
                'sort_moves': True,
            }
            # 1) Legacy meta without 'decoding_order' resumes cleanly under default 'confidence'
            meta_path.write_text(json.dumps(base))
            eeval._check_or_write_stage3_meta(
                meta_path,
                {**base, 'decoding_order': 'confidence'},
                legacy_defaults={'decoding_order': 'confidence'},
            )
            # 2) Legacy meta rejects resuming under a non-default order ('margin')
            with self.assertRaises(ValueError):
                eeval._check_or_write_stage3_meta(
                    meta_path,
                    {**base, 'decoding_order': 'margin'},
                    legacy_defaults={'decoding_order': 'confidence'},
                )
            # 3) New meta with 'margin' rejects resuming under default 'confidence' (symmetric guard!)
            meta_path.unlink()
            eeval._check_or_write_stage3_meta(
                meta_path,
                {**base, 'decoding_order': 'margin'},
                legacy_defaults={'decoding_order': 'confidence'},
            )
            self.assertEqual(json.loads(meta_path.read_text())['decoding_order'], 'margin')
            with self.assertRaises(ValueError):
                eeval._check_or_write_stage3_meta(
                    meta_path,
                    {**base, 'decoding_order': 'confidence'},
                    legacy_defaults={'decoding_order': 'confidence'},
                )
            # 4) Matching 'margin' resumes cleanly
            eeval._check_or_write_stage3_meta(
                meta_path,
                {**base, 'decoding_order': 'margin'},
                legacy_defaults={'decoding_order': 'confidence'},
            )

    def test_stage3_cli_and_return_payloads_record_decoding_order(self) -> None:
        parser = eeval.build_arg_parser()
        parsed = parser.parse_args([
            'stage3', '--checkpoint', '/tmp/ckpt.pt', '--out-dir', '/tmp/out', '--decoding-order', 'margin',
        ])
        self.assertEqual(parsed.decoding_order, 'margin')

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fake_tok = type('_Tok', (), {'mask_token_id': 99})()
            fake_model = nn.Identity()
            with (
                mock.patch.object(eeval.edata, 'EttinFastBatcher', return_value=object()),
                mock.patch.object(eeval.ipg, 'vocabulary', return_value={}),
                mock.patch.object(eeval.ipg, 'dex', return_value=({}, {})),
            ):
                ml_res = eeval.run_stage3_mask_lab(
                    fake_model, fake_tok, out_dir=out_dir, device=torch.device('cpu'),
                    use_amp_bf16=False, decoding_order='entropy', tasks=[], validate_fn=lambda _: None,
                )
                dup_res = eeval.run_stage3_duplicate_probe(
                    fake_model, fake_tok, out_dir=out_dir, device=torch.device('cpu'),
                    use_amp_bf16=False, decoding_order='entropy', base_teams={}, validate_fn=lambda _: None,
                )
            self.assertEqual(ml_res['decoding_order'], 'entropy')
            self.assertEqual(dup_res['decoding_order'], 'entropy')
            self.assertEqual(json.loads((out_dir / 'mask_lab_meta.json').read_text())['decoding_order'], 'entropy')
            self.assertEqual(json.loads((out_dir / 'duplicate_probe_meta.json').read_text())['decoding_order'], 'entropy')


class TestBpeInfillDecodingOrdersProbe(unittest.TestCase):
    def test_is_mega_stone_uses_authoritative_regmb_dex(self) -> None:
        for mega in ('Charizardite Y', 'Glimmoranite', 'Delphoxite', 'Staraptite', 'Charizardite X'):
            self.assertTrue(iprobe._is_mega_stone(mega), f'Expected Mega Stone: {mega}')
        for non_mega in ('Eviolite', 'White Herb', 'Bright Powder', 'Focus Sash', 'Choice Scarf', '', None):
            self.assertFalse(iprobe._is_mega_stone(non_mega), f'Unexpected Mega Stone: {non_mega}')

    def test_permute_mega_late_places_up_to_two_megas_at_slots_4_5(self) -> None:
        # 1 Mega Stone -> sits at slot 5
        t1 = _sample_six_mon_team(('Charizardite Y', 'Focus Sash', 'Life Orb', 'Choice Scarf', 'Leftovers', 'Sitrus Berry'))
        p1 = iprobe._permute_mega_late(t1)
        self.assertEqual([m['slot'] for m in p1], [1, 2, 3, 4, 5, 6])
        self.assertEqual(p1[5]['item'], 'Charizardite Y')
        self.assertEqual(t1[0]['item'], 'Charizardite Y')  # input not mutated

        # 2 Mega Stones -> sit at slots 4 and 5
        t2 = _sample_six_mon_team(('Charizardite Y', 'Focus Sash', 'Glimmoranite', 'Choice Scarf', 'Leftovers', 'Sitrus Berry'))
        p2 = iprobe._permute_mega_late(t2)
        self.assertEqual([p2[4]['item'], p2[5]['item']], ['Charizardite Y', 'Glimmoranite'])

        # 3 Mega Stones -> first two sit at slots 4 and 5, third stays in 0..3
        t3 = _sample_six_mon_team(('Charizardite Y', 'Delphoxite', 'Glimmoranite', 'Choice Scarf', 'Leftovers', 'Sitrus Berry'))
        p3 = iprobe._permute_mega_late(t3)
        self.assertEqual([p3[4]['item'], p3[5]['item']], ['Charizardite Y', 'Delphoxite'])
        self.assertEqual(p3[0]['item'], 'Glimmoranite')

    def test_build_sudoku_tasks_and_scoring_helpers(self) -> None:
        team = _sample_six_mon_team(('Charizardite Y', 'Focus Sash', 'Glimmoranite', 'Choice Scarf', 'Leftovers', 'Sitrus Berry'))
        tasks = iprobe.build_sudoku_tasks([iprobe.HeldoutTeamEntry(source_id='H99', team=team)])
        by_fam = {t['task']: t for t in tasks}
        self.assertEqual(set(by_fam.keys()), set(iprobe.SUDOKU_FAMILY_LABELS.keys()))

        # Late-forced trap: slots 4-5 keep Mega Stones visible while slots 0-3 mask item+species+ability
        trap = by_fam['late_forced_trap']
        self.assertEqual(trap['masked_team'][4]['item'], 'Charizardite Y')
        self.assertEqual(trap['masked_team'][5]['item'], 'Glimmoranite')
        self.assertIsNone(trap['masked_team'][4]['species'])
        self.assertIsNone(trap['masked_team'][0]['item'])
        self.assertIsNone(trap['masked_team'][0]['species'])

        # Scattered 3 whole Pokémon: 0, 2, 4 masked; 1, 3, 5 visible
        scat = by_fam['scattered_3mon']
        self.assertEqual([scat['masked_team'][i] is None for i in range(6)], [True, False, True, False, True, False])

        # Exact slot rate across species, moves, and statPoints
        fake_built = cast(Any, type('_Built', (), {
            'slots': [
                type('_S', (), {'path': 'team[0].species'})(),
                type('_S', (), {'path': 'team[0].moves[1]'})(),
                type('_S', (), {'path': 'team[0].statPoints.atk'})(),
            ],
        })())
        rate = iprobe._exact_slot_rate({'original': team}, fake_built, ['Annihilape', 'Wrong Move', '32'])
        self.assertAlmostEqual(rate, 2.0 / 3.0, places=6)

        # Split commit ranks: early positions committed at ranks [10, 12] -> passes [11, 13] (mean 12.0);
        # late positions at ranks [0, 2] -> passes [1, 3] (mean 2.0)
        early_m, late_m = iprobe._split_commit_ranks(
            spans=[[100, 101], [200, 201]],
            row_ranks=[10, 12, 0, 2],
            pos_to_local={100: 0, 101: 1, 200: 2, 201: 3},
            early_pos=frozenset({100, 101}),
            late_pos=frozenset({200, 201}),
        )
        self.assertEqual(early_m, 12.0)
        self.assertEqual(late_m, 2.0)

    def test_probe_payload_cache_guard_rejects_mismatched_config(self) -> None:
        cfg_a: iprobe.InfillProbeConfig = {
            'checkpoint': '/tmp/a.pt',
            'checkpoint_sha256': 'sha_aaa',
            'device': 'cpu',
            'batch_size': 8,
            'n_sudoku_teams': 32,
            'seed': 2026,
            'orders': ['confidence'],
            'suites': ['sudoku'],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'probe_results.json'
            path.write_text(json.dumps({'config': cfg_a, 'suites': {'sudoku': {'confidence': {'order': 'confidence'}}}}))

            # Matching config preserves cached arms and merges newly requested orders
            cfg_same: iprobe.InfillProbeConfig = {**cfg_a, 'orders': ['margin']}
            loaded = iprobe._check_or_init_probe_payload(path, cfg_same, force=False)
            self.assertIn('confidence', loaded['suites']['sudoku'])
            self.assertEqual(loaded['config']['orders'], ['confidence', 'margin'])

            # Different checkpoint hash without --force raises ValueError
            cfg_diff: iprobe.InfillProbeConfig = {**cfg_a, 'checkpoint_sha256': 'sha_bbb'}
            with self.assertRaises(ValueError):
                iprobe._check_or_init_probe_payload(path, cfg_diff, force=False)

            # With --force resets cleanly
            forced = iprobe._check_or_init_probe_payload(path, cfg_diff, force=True)
            self.assertEqual(forced['suites'], {})
            self.assertEqual(forced['config']['checkpoint_sha256'], 'sha_bbb')

    def test_ettin_autocast_enables_bfloat16_on_cuda_and_mps(self) -> None:
        cuda_ctx = esamp._autocast_ctx(torch.device('cuda'), True)
        mps_ctx = esamp._autocast_ctx(torch.device('mps'), True)
        cpu_ctx = esamp._autocast_ctx(torch.device('cpu'), True)
        disabled_ctx = esamp._autocast_ctx(torch.device('mps'), False)
        self.assertIsInstance(cuda_ctx, torch.amp.autocast)
        self.assertIsInstance(mps_ctx, torch.amp.autocast)
        self.assertEqual(mps_ctx.device, 'mps')
        self.assertEqual(mps_ctx.fast_dtype, torch.bfloat16)
        self.assertNotIsInstance(cpu_ctx, torch.amp.autocast)
        self.assertNotIsInstance(disabled_ctx, torch.amp.autocast)

    def test_stage0_advancement_selection_and_stop_rule(self) -> None:
        def _arm(code: str, role: str, l12: float, l531: float, e12: list[float], e531: list[float]) -> dict[str, Any]:
            return {
                'code': code,
                'reader_name': code,
                'role': role,
                'gate_a_pass': l12 > 0.50 and l531 > 0.50,
                'first_try_legal_pooled': (l12 + l531) / 2.0,
                'eff5_mean_across_asks': (sum(e12) / len(e12) + sum(e531) / len(e531)) / 2.0,
                'by_ask': {
                    '12/24': {'first_try_legal': l12, 'eff5_by_seed': e12},
                    '0.531': {'first_try_legal': l531, 'eff5_by_seed': e531},
                },
            }

        arms = {
            'ctrl': _arm('ctrl', 'control', 0.95, 0.95, [6.5, 6.6, 6.4], [6.2, 6.3, 6.1]),
            'ref_pass': _arm('ref_pass', 'reference', 0.85, 0.85, [7.1, 7.2, 7.0], [7.0, 7.1, 6.9]),
            'cand_high_div': _arm('cand_high_div', 'candidate', 0.80, 0.78, [11.0, 11.1, 10.9], [10.4, 10.6, 10.3]),
            'cand_high_leg': _arm('cand_high_leg', 'candidate', 0.96, 0.96, [9.5, 9.6, 9.4], [9.0, 9.1, 8.9]),
            'cand_dominated': _arm('cand_dominated', 'candidate', 0.76, 0.76, [9.0, 9.1, 8.9], [8.5, 8.6, 8.4]),
            'cand_gate_fail': _arm('cand_gate_fail', 'candidate', 0.49, 0.80, [12.0, 12.0, 12.0], [11.5, 11.5, 11.5]),
            'cand_seed_fail': _arm('cand_seed_fail', 'candidate', 0.85, 0.85, [9.0, 6.5, 9.0], [9.0, 9.0, 9.0]),
        }
        adv = sampling_comparison.evaluate_checkpoint_advancement(arms)
        self.assertFalse(adv['stop_at_stage0'])
        self.assertTrue(adv['reference_clears_gate_a'])
        self.assertEqual(adv['chosen_candidates'], ['cand_high_div', 'cand_high_leg'])
        self.assertEqual(adv['advancing'], ['ctrl', 'cand_high_div', 'cand_high_leg'])

        # Exact (x, y) tie on the Pareto frontier keeps both tied points
        tied = sampling_comparison._pareto_frontier([
            {'code': 'a', 'value': [90.0, 9.5]},
            {'code': 'b', 'value': [90.0, 9.5]},
            {'code': 'dom', 'value': [85.0, 9.0]},
        ])
        self.assertEqual({pt['code'] for pt in tied}, {'a', 'b'})

        # Stop rule when zero candidates qualify
        arms_stop = {
            'ctrl': arms['ctrl'],
            'ref_pass': arms['ref_pass'],
            'cand_gate_fail': arms['cand_gate_fail'],
            'cand_seed_fail': arms['cand_seed_fail'],
        }
        adv_stop = sampling_comparison.evaluate_checkpoint_advancement(arms_stop)
        self.assertTrue(adv_stop['stop_at_stage0'])
        self.assertEqual(adv_stop['advancing'], [])

    def test_consume_cell_verdicts_counts_exact_set_and_lineup_copies(self) -> None:
        def _build_slot(species_name: str, move_name: str, hp_ev: int = 252) -> dict[str, Any]:
            return {
                'species': species_name,
                'item': 'Leftovers',
                'ability': 'Intimidate',
                'nature': 'Adamant',
                'moves': [move_name, 'Protect', 'Fake Out', 'Parting Shot'],
                'evs': {'hp': hp_ev, 'atk': 4, 'def': 0, 'spa': 0, 'spd': 252 - hp_ev, 'spe': 0},
            }

        training_species = ('Incineroar', 'Rillaboom', 'Amoonguss', 'Flutter Mane', 'Urshifu', 'Tornadus')
        novel_species = ('Arcanine', 'Gholdengo', 'Dragonite', 'Chien-Pao', 'Dondozo', 'Tatsugiri')

        exact_copy_team = [_build_slot(name, 'Flare Blitz', hp_ev=252) for name in training_species]
        set_only_team = [_build_slot(name, 'Flare Blitz', hp_ev=128) for name in training_species]
        lineup_only_team = [_build_slot(name, 'Knock Off', hp_ev=252) for name in training_species]
        novel_team = [_build_slot(name, 'Extreme Speed') for name in novel_species]
        heldout_team = [_build_slot(name, 'Protect') for name in novel_species]

        exact_paste = sampling_comparison.mask_paste.team_paste(exact_copy_team)
        heldout_paste = sampling_comparison.mask_paste.team_paste(heldout_team)
        heldout_identities = frozenset({sampling_comparison.team_codec.canonical_set_copy_hash_from_paste(heldout_paste)})
        known_train_set_copy_keys = {sampling_comparison.team_codec.canonical_set_copy_hash_from_paste(exact_paste)}
        known_train_lineups = {sampling_comparison.team_codec.canonical_lineup_from_team(exact_copy_team)}

        team_verdicts = [
            sampling_comparison.team_codec.TeamVerdict(
                legal=True, reads_as_team=True, team=exact_copy_team, copied_train=True,
            ),
            sampling_comparison.team_codec.TeamVerdict(
                legal=True, reads_as_team=True, team=set_only_team, copied_train=False,
            ),
            sampling_comparison.team_codec.TeamVerdict(
                legal=True, reads_as_team=True, team=lineup_only_team, copied_train=False,
            ),
            sampling_comparison.team_codec.TeamVerdict(
                legal=True, reads_as_team=True, team=novel_team, copied_train=False,
            ),
            sampling_comparison.team_codec.TeamVerdict(
                legal=False, reads_as_team=True, team=novel_team, copied_train=False, reasons=['invalid move'],
            ),
            sampling_comparison.team_codec.TeamVerdict(
                legal=True, reads_as_team=True, team=heldout_team, copied_train=False,
            ),
        ]
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            sampling_comparison.team_codec.TeamVerdict.model_validate({'legal': True, 'exact_copy': True})

        aggregated = esamp.aggregate_legality_verdicts(team_verdicts, known_train_lineups=known_train_lineups)
        self.assertEqual(aggregated['legal_count'], 5)
        self.assertAlmostEqual(aggregated['copied_share'], 1 / 6)

        row_seeds = [101, 102, 103, 104, 105, 106]
        kept_records: list[dict[str, Any]] = []
        kept_lineups: list[tuple[str, ...]] = []
        draw_tallies = sampling_comparison.DrawTallies()

        sampling_comparison._consume_cell_verdicts(
            team_verdicts,
            row_seeds,
            0,
            ask_label='12/24',
            ask_val=0.5,
            seed=0,
            keep_target=10,
            heldout_ids=heldout_identities,
            known_train_set_copy_keys=known_train_set_copy_keys,
            known_train_lineups=known_train_lineups,
            kept_records=kept_records,
            kept_lineups=kept_lineups,
            draw_tallies=draw_tallies,
        )

        self.assertEqual(len(kept_records), 4)
        self.assertEqual(draw_tallies.tried, 6)
        self.assertEqual(draw_tallies.rejected, 1)
        self.assertEqual(draw_tallies.heldout_dropped, 1)
        self.assertEqual(draw_tallies.exact_copies, 1)
        self.assertEqual(draw_tallies.set_copies, 2)
        self.assertEqual(draw_tallies.lineup_copies, 3)
        # Exact 84-field copy: exact, set, and lineup copy
        self.assertTrue(kept_records[0]['exact_copy'])
        self.assertTrue(kept_records[0]['set_copy'])
        self.assertTrue(kept_records[0]['lineup_copy'])
        # Same 48-field set, different Stat Points: set and lineup copy only
        self.assertFalse(kept_records[1]['exact_copy'])
        self.assertTrue(kept_records[1]['set_copy'])
        self.assertTrue(kept_records[1]['lineup_copy'])
        # Same 6 species, different move: lineup copy only
        self.assertFalse(kept_records[2]['exact_copy'])
        self.assertFalse(kept_records[2]['set_copy'])
        self.assertTrue(kept_records[2]['lineup_copy'])
        # Novel species: none
        self.assertFalse(kept_records[3]['exact_copy'])
        self.assertFalse(kept_records[3]['set_copy'])
        self.assertFalse(kept_records[3]['lineup_copy'])

    def test_load_train_reference_detects_planted_heldout_row(self) -> None:
        import tempfile

        import numpy as np

        vocab = sampling_comparison.edata.load_regmb_vocab()
        sample_rows = np.zeros((2, 84), dtype=np.int64)
        for slot_index in range(6):
            sample_rows[0, slot_index * 8 + 0] = slot_index + 1
            sample_rows[1, slot_index * 8 + 0] = slot_index + 10
        planted_hash = sampling_comparison.team_codec.row_set_copy_key(sample_rows[0], vocab)
        fake_heldout_ids = frozenset({planted_hash} | {f'dummy_{idx:02d}' for idx in range(49)})

        with tempfile.TemporaryDirectory() as tmp_dir:
            table_path = Path(tmp_dir) / 'mini_train.npz'
            np.savez(
                table_path,
                all_X=sample_rows,
                all_val=np.array([False, False]),
                all_W=np.array([0.5, 0.5], dtype=np.float32),
            )
            _, known_set_copy_keys, _, _, separation = sampling_comparison._load_train_reference(
                table_path, vocab, fake_heldout_ids,
            )

        self.assertIn(planted_hash, known_set_copy_keys)
        self.assertEqual(separation['heldout_meta_overlap'], 1)
        self.assertFalse(separation['passed'])

    def test_hardware_profile_autodetects_a100_bf16_and_resume_guard_blocks_mix(self) -> None:
        # 80 GB A100 auto-selects bfloat16 and batch size 256 for Ettin
        a100_profile = sampling_comparison._build_hardware_profile(
            'ettin17m',
            device_type='cuda',
            hardware='NVIDIA A100-SXM4-80GB',
            vram_gb=80.0,
            bf16_supported=True,
        )
        self.assertTrue(a100_profile.use_amp_bf16)
        self.assertEqual(a100_profile.precision, 'bf16')
        self.assertEqual(a100_profile.batch_size, 256)

        # 24 GB L4 auto-selects bfloat16 and batch size 96
        l4_profile = sampling_comparison._build_hardware_profile(
            'ettin17m',
            device_type='cuda',
            hardware='NVIDIA L4',
            vram_gb=24.0,
            bf16_supported=True,
        )
        self.assertTrue(l4_profile.use_amp_bf16)
        self.assertEqual(l4_profile.batch_size, 96)

        # Apple MPS with bfloat16 support auto-selects bf16 and batch size 32 for Ettin
        mps_profile = sampling_comparison._build_hardware_profile(
            'ettin17m',
            device_type='mps',
            hardware='Apple MPS',
            vram_gb=None,
            bf16_supported=True,
        )
        self.assertTrue(mps_profile.use_amp_bf16)
        self.assertEqual(mps_profile.precision, 'bf16')
        self.assertEqual(mps_profile.batch_size, 32)

        # 16 GB T4 lacks native bf16, so auto picks fp32 and batch size 32
        t4_profile = sampling_comparison._build_hardware_profile(
            'ettin17m',
            device_type='cuda',
            hardware='Tesla T4',
            vram_gb=15.0,
            bf16_supported=False,
        )
        self.assertFalse(t4_profile.use_amp_bf16)
        self.assertEqual(t4_profile.precision, 'fp32')
        self.assertEqual(t4_profile.batch_size, 32)

        # Small from-scratch BPE stays fp32 on A100 while scaling batch size to 256
        small_bpe_a100 = sampling_comparison._build_hardware_profile(
            'net84_bpe',
            device_type='cuda',
            hardware='NVIDIA A100-SXM4-80GB',
            vram_gb=80.0,
            bf16_supported=True,
        )
        self.assertFalse(small_bpe_a100.use_amp_bf16)
        self.assertEqual(small_bpe_a100.precision, 'fp32')
        self.assertEqual(small_bpe_a100.batch_size, 256)

        # Requesting bf16 on CPU must fail fast instead of silently downgrading to fp32
        with self.assertRaises(ValueError):
            sampling_comparison.detect_hardware_runtime(
                'ettin17m', torch.device('cpu'), requested_precision='bf16',
            )
        cpu_profile = sampling_comparison.detect_hardware_runtime(
            'ettin17m', torch.device('cpu'), requested_precision='auto',
        )
        self.assertFalse(cpu_profile.use_amp_bf16)
        self.assertEqual(cpu_profile.precision, 'fp32')
        self.assertEqual(cpu_profile.hardware, 'CPU')
        self.assertEqual(cpu_profile.batch_size, 16)

        checkpoint_state: dict[str, Any] = {
            'key': 'ettin_allglobal',
            'checkpoint_sha256': 'abc123',
            'cells': {'ettin_conf_g2_t1': {'12/24__s0': {'first_batch': 96, 'keep_target': 64, 'precision': 'bf16'}}},
        }
        bf16_config = sampling_comparison.CheckpointRunConfig(
            checkpoint_sha256='abc123', first_batch=96, keep_target=64, precision='bf16',
        )
        fp32_config = sampling_comparison.CheckpointRunConfig(
            checkpoint_sha256='abc123', first_batch=96, keep_target=64, precision='fp32',
        )
        sampling_comparison._validate_or_init_checkpoint_config(checkpoint_state, bf16_config, fresh=False)
        self.assertEqual(checkpoint_state['run_config']['precision'], 'bf16')
        with self.assertRaises(ValueError):
            sampling_comparison._validate_or_init_checkpoint_config(checkpoint_state, fp32_config, fresh=False)
        sampling_comparison._validate_or_init_checkpoint_config(checkpoint_state, fp32_config, fresh=True)
        self.assertEqual(checkpoint_state['run_config']['precision'], 'fp32')

    def test_cuda_vram_autotune_picks_largest_fitting_sampling_batch(self) -> None:
        class _FakeA100Adapter:
            def __init__(self) -> None:
                self.total = 80 * (1024 ** 3)
                self.current_batch = 0
                self.probed_batches: list[int] = []

            def record_batch(self, batch_size: int) -> None:
                self.current_batch = int(batch_size)

            def gpu_name(self) -> str:
                return 'NVIDIA A100-SXM4-80GB'

            def total_bytes(self) -> int:
                return self.total

            def measure_step(self, workload: Any) -> tuple[int, int] | None:
                workload()
                batch_size = self.current_batch
                self.probed_batches.append(batch_size)
                # Simulate 0.25 GB per batch item (256 -> 64 GB = 80%, 384 -> 96 GB OOM)
                used = int(batch_size * 0.25 * (1024 ** 3))
                if used > self.total:
                    return None
                return (int(used * 0.9), used)

            def release_cache(self) -> None:
                return None

        adapter = _FakeA100Adapter()
        dummy_model = torch.nn.Linear(2, 2)
        tuned_batch, receipt = sampling_comparison._autotune_sampling_batch(
            'ettin17m',
            dummy_model,
            device=torch.device('cpu'),
            base_batch=96,
            max_batch=512,
            use_amp_bf16=True,
            target_vram_frac=0.85,
            adapter=adapter,
            probe_workload=adapter.record_batch,
        )
        self.assertEqual(tuned_batch, 256)
        self.assertEqual(receipt['gpu_name'], 'NVIDIA A100-SXM4-80GB')
        self.assertTrue(receipt['passed'])
        self.assertEqual(receipt['sample_batch'], 256)
        self.assertAlmostEqual(receipt['sample_batch_vram_pct'], 80.0, places=1)


if __name__ == '__main__':
    unittest.main()
