"""CPU unit tests for mechanistic slot-binding circuit scoring, exact W_O ablation, and figures."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import repo_paths  # noqa: F401
import slot_binding_circuit84 as SB


class SlotBindingCircuitTests(unittest.TestCase):
    def test_score_attention_exact_chance_and_perfect_slot_binding(self):
        # Uniform attention across all 84 columns -> own = 1/84, other_sum = 5/84, selectivity = 1/6
        unif = np.full((6, 8, 84, 84), 1.0 / 84.0, dtype=np.float64)
        own, other, sel = SB.score_attention(unif)
        self.assertTrue(np.allclose(own, 1.0 / 84.0))
        self.assertTrue(np.allclose(other, 5.0 / 84.0))
        self.assertTrue(np.allclose(sel, 1.0 / 6.0))

        # Perfect slot-binding on Layer 2 Head 4: every slot i query puts 1.0 on species_i
        perfect = unif.copy()
        perfect[2, 4, :, :] = 0.0
        for q_col, own_sp, _ in SB.slot_species_query_pairs():
            perfect[2, 4, q_col, own_sp] = 1.0
        own_p, other_p, sel_p = SB.score_attention(perfect)
        self.assertAlmostEqual(own_p[2, 4], 1.0)
        self.assertAlmostEqual(other_p[2, 4], 0.0)
        self.assertAlmostEqual(sel_p[2, 4], 1.0)
        ranked = SB.rank_heads(own_p)
        self.assertEqual(ranked[0][1:], (2, 4))

    def test_install_head_ablation_matches_explicit_head_zeroing_and_restores(self):
        torch.manual_seed(0)
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True, norm_first=True)
        encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False).eval()
        x = torch.randn(3, 12, 32)

        with torch.no_grad():
            baseline = encoder(x)

        restore = SB.install_head_ablation(encoder, {1: [2]})
        with torch.no_grad():
            ablated = encoder(x)
            # Compute explicit reference: run layer 0, then layer 1 with head 2 zeroed before out_proj
            h0 = encoder.layers[0](x)
            l1 = encoder.layers[1]
            h_norm = l1.norm1(h0)
            sa = l1.self_attn
            q, k, v = F.linear(h_norm, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
            q = q.view(3, 12, 4, 8).transpose(1, 2)
            k = k.view(3, 12, 4, 8).transpose(1, 2)
            v = v.view(3, 12, 4, 8).transpose(1, 2)
            sa_heads = F.scaled_dot_product_attention(q, k, v)
            sa_heads[:, 2, :, :] = 0.0
            sa_out = F.linear(sa_heads.transpose(1, 2).contiguous().view(3, 12, 32), sa.out_proj.weight, sa.out_proj.bias)
            # Note: out_proj.weight currently has head 2 zeroed, which does not change the product with zeroed sa_heads[:, 2]
            ref_h1 = h0 + sa_out
            ref_h1 = ref_h1 + l1._ff_block(l1.norm2(ref_h1))
        restore()

        with torch.no_grad():
            restored = encoder(x)

        self.assertGreater((baseline - ablated).abs().max().item(), 1e-3)
        self.assertLess((ablated - ref_h1).abs().max().item(), 1e-5)
        self.assertEqual((baseline - restored).abs().max().item(), 0.0)

    def test_figure_builders_produce_valid_echarts_pages(self):
        curves = {
            "Uniform (shared recipe)": [dict(epoch=e, train_loss=2.0 - 0.01 * e, val_loss=1.95 - 0.01 * e, illegal_share=0.5) for e in (1, 40, 80)],
            "Masked, no tables in loss (shared recipe)": [dict(epoch=e, train_loss=1.9 - 0.01 * e, val_loss=1.85 - 0.01 * e, illegal_share=0.3) for e in (1, 40, 80)],
        }
        mat = np.full((6, 8), 0.12).tolist()
        ep_entry = dict(best_head_selectivity=0.5, n_slot_binding_heads=4, own_matrix=mat)
        circuit = dict(
            epochs=[44, 52],
            arms={
                arm: dict(by_epoch={"44": ep_entry, "52": ep_entry})
                for arm in ("masked_no_table", "uniform_gidd", "masked_full_filter")
            },
        )
        ab_entry = dict(legality=0.4, move_err=0.2, ability_err=0.1)
        ablation = dict(
            ks=[0, 8],
            arms={
                arm: dict(slot_binding_ablation={"0": ab_entry, "8": ab_entry}, random_control={"0": ab_entry, "8": ab_entry})
                for arm in ("masked_no_table", "uniform_gidd")
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_curves = tmp_dir / "curves.json"
            p_circuit = tmp_dir / "circuit.json"
            p_ablation = tmp_dir / "ablation.json"
            import json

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
