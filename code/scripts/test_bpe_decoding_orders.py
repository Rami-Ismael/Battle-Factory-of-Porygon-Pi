"""Unit tests for all 11 BPE decoding orders in `ettin_mdlm_sample.py` and 8 orders in `net84_bpe_train.py` (#588)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_SRC_DIR = str(Path(__file__).resolve().parents[1] / 'src')
for _d in (_SCRIPTS_DIR, _SRC_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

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


if __name__ == '__main__':
    unittest.main()
