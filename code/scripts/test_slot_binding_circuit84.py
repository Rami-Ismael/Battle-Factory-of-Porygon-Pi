"""CPU unit tests for Pokémon-to-field matching circuit scoring, layer-matched controls, exact W_O ablation, and figures."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import repo_paths  # noqa: F401
import slot_binding_circuit84 as SB


class SlotBindingCircuitTests(unittest.TestCase):
    def test_score_attention_exact_chance_and_perfect_matching(self):
        unif = np.full((6, 8, 84, 84), 1.0 / 84.0, dtype=np.float64)
        own, other, sel = SB.score_attention(unif)
        self.assertTrue(np.allclose(own, 1.0 / 84.0))
        self.assertTrue(np.allclose(other, 5.0 / 84.0))
        self.assertTrue(np.allclose(sel, 1.0 / 6.0))

        perfect = unif.copy()
        perfect[2, 4, :, :] = 0.0
        for q_col, own_sp, _ in SB.slot_species_query_pairs():
            perfect[2, 4, q_col, own_sp] = 1.0
        own_p, other_p, sel_p = SB.score_attention(perfect)
        self.assertAlmostEqual(own_p[2, 4], 1.0)
        self.assertAlmostEqual(other_p[2, 4], 0.0)
        self.assertAlmostEqual(sel_p[2, 4], 1.0)
        self.assertEqual(SB.rank_heads(own_p)[0][1:], (2, 4))

    def test_run_encoder_with_attn_matches_stock_transformer_encoder(self):
        torch.manual_seed(7)
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=True)
        encoder = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False).eval()
        x = torch.randn(4, 16, 32)
        with torch.no_grad():
            stock = encoder(x)
            manual, attns = SB.run_encoder_with_attn(encoder, x)
        self.assertLess((stock - manual).abs().max().item(), 1e-5)
        self.assertEqual(attns.shape, (3, 4, 16, 16))
        self.assertTrue(np.allclose(attns.sum(axis=-1), 1.0, atol=1e-5))

    def test_install_head_ablation_matches_pristine_deepcopy_reference_and_restores(self):
        torch.manual_seed(0)
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=True)
        encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False).eval()
        pristine = copy.deepcopy(encoder)
        x = torch.randn(3, 12, 32)

        with torch.no_grad():
            baseline = pristine(x)

        restore = SB.install_head_ablation(encoder, {1: [2]})
        with torch.no_grad():
            ablated = encoder(x)
            # Compute explicit reference purely from the UNMODIFIED pristine copy
            h0 = pristine.layers[0](x)
            l1 = pristine.layers[1]
            h_norm = l1.norm1(h0)
            sa = l1.self_attn
            q, k, v = F.linear(h_norm, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            q = q.view(3, 12, 4, 8).transpose(1, 2)
            k = k.view(3, 12, 4, 8).transpose(1, 2)
            v = v.view(3, 12, 4, 8).transpose(1, 2)
            sa_heads = F.scaled_dot_product_attention(q, k, v)
            sa_heads[:, 2, :, :] = 0.0
            sa_out = F.linear(sa_heads.transpose(1, 2).contiguous().view(3, 12, 32), sa.out_proj.weight, sa.out_proj.bias)
            ref_h1 = h0 + sa_out
            ref_h1 = ref_h1 + l1._ff_block(l1.norm2(ref_h1))
            # Verify layer 0 weights were completely untouched
            self.assertEqual((encoder.layers[0].self_attn.out_proj.weight - pristine.layers[0].self_attn.out_proj.weight).abs().max().item(), 0.0)
        restore()

        with torch.no_grad():
            restored = encoder(x)

        self.assertGreater((baseline - ablated).abs().max().item(), 1e-3)
        self.assertLess((ablated - ref_h1).abs().max().item(), 1e-5)
        self.assertEqual((baseline - restored).abs().max().item(), 0.0)

    def test_install_mean_ablation_matches_pristine_deepcopy_reference_and_restores(self):
        torch.manual_seed(3)
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=True)
        encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False).eval()
        pristine = copy.deepcopy(encoder)
        x = torch.randn(3, 12, 32)
        head_means = [torch.randn(4, 12, 8), torch.randn(4, 12, 8)]

        with torch.no_grad():
            baseline = pristine(x)

        restore = SB.install_mean_ablation(encoder, {1: [1, 3]}, head_means)
        with torch.no_grad():
            ablated = encoder(x)
            h0 = pristine.layers[0](x)
            l1 = pristine.layers[1]
            sa = l1.self_attn
            q, k, v = F.linear(l1.norm1(h0), sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            q = q.view(3, 12, 4, 8).transpose(1, 2)
            k = k.view(3, 12, 4, 8).transpose(1, 2)
            v = v.view(3, 12, 4, 8).transpose(1, 2)
            sa_heads = F.scaled_dot_product_attention(q, k, v)
            sa_heads[:, 1, :, :] = head_means[1][1].unsqueeze(0)
            sa_heads[:, 3, :, :] = head_means[1][3].unsqueeze(0)
            sa_out = F.linear(sa_heads.transpose(1, 2).contiguous().view(3, 12, 32), sa.out_proj.weight, sa.out_proj.bias)
            ref_h1 = h0 + sa_out
            ref_h1 = ref_h1 + l1._ff_block(l1.norm2(ref_h1))
        restore()

        with torch.no_grad():
            restored = encoder(x)

        self.assertGreater((baseline - ablated).abs().max().item(), 1e-3)
        self.assertLess((ablated - ref_h1).abs().max().item(), 1e-5)
        self.assertEqual((baseline - restored).abs().max().item(), 0.0)

    def test_select_layer_matched_controls_excludes_high_selectivity_and_matches_layers(self):
        sel = np.full((6, 8), 0.20, dtype=np.float64)
        # Mark Layer 2 heads 0..5 as selective (> 0.70); only heads 6, 7 are non-matching in Layer 2
        sel[2, :6] = 0.95
        sel[3, 0] = 0.90
        ablated = [(2, 0), (2, 1), (2, 2), (3, 0)]
        rng = np.random.default_rng(42)
        ctrl = SB.select_layer_matched_control_heads(ablated, sel, rng, max_selectivity=0.70)
        self.assertEqual(len(ctrl), len(ablated))
        self.assertEqual(len(set(ctrl)), len(ctrl))
        for l, h in ctrl:
            self.assertNotIn((l, h), ablated)
            self.assertLess(sel[l, h], 0.70)
        # Two Layer 2 heads must match Layer 2 (heads 6 & 7), one falls back to Layer 1 or 3, and the Layer 3 head matches Layer 3
        layers = [l for l, _ in ctrl]
        self.assertEqual(layers.count(2), 2)
        self.assertGreaterEqual(layers.count(3), 1)
        self.assertTrue(all(l in (1, 2, 3) for l in layers))

    def test_wilson_interval_bounds(self):
        lo, hi = SB.wilson_interval(32, 64)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(SB.wilson_interval(0, 64)[0], 0.0)
        self.assertEqual(SB.wilson_interval(64, 64)[1], 1.0)

    def test_figure_builders_produce_valid_echarts_pages(self):
        rows = [dict(epoch=e, train_loss=2.9 - 0.02 * e, val_loss=2.5 - 0.02 * e, illegal_share=0.5) for e in (1, 40, 80)]
        curves = dict(
            arms=dict(
                uniform_gidd=dict(legality_ask=0.531, legality_guidance=1.0, legality_passes=128, curves=rows),
                masked_no_table=dict(legality_ask=0.531, legality_guidance=2.0, legality_passes=84, curves=rows),
            )
        )
        mat = np.full((6, 8), 0.12).tolist()
        ep_entry = dict(best_head=[2, 4], best_head_selectivity=0.95, n_slot_binding_heads=8, own_matrix=mat)
        circuit = dict(
            epochs=[44, 52, 80],
            n_val_teams=64,
            arms={
                arm: dict(by_epoch={"44": ep_entry, "52": ep_entry, "80": ep_entry})
                for arm in ("masked_no_table", "uniform_gidd", "masked_full_filter")
            },
        )
        ab_entry = dict(legality=0.4, move_err=0.2, ability_err=0.1)
        ablation = dict(
            n_teams=64,
            ks=[0, 8, 12],
            arms={
                arm: dict(
                    slot_binding_ablation={"0": ab_entry, "8": ab_entry, "12": ab_entry},
                    random_control={"0": ab_entry, "8": ab_entry, "12": ab_entry},
                )
                for arm in ("masked_no_table", "uniform_gidd")
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_curves = tmp_dir / "curves.json"
            p_circuit = tmp_dir / "circuit.json"
            p_ablation = tmp_dir / "ablation.json"
            p_curves.write_text(json.dumps(curves))
            p_circuit.write_text(json.dumps(circuit))
            p_ablation.write_text(json.dumps(ablation))
            pages = SB.build_all_figures(p_curves, p_circuit, p_ablation, tmp_dir / "figs")
            self.assertEqual(len(pages), 3)
            for page in pages:
                html = page.read_text()
                self.assertIn("echarts", html)


if __name__ == "__main__":
    unittest.main()
