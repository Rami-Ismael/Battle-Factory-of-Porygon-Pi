import json
import tempfile
import unittest
from pathlib import Path

import repo_paths  # noqa: F401
import uniform_foulplay_deep432 as FP


def _paste(species_list):
    return "\n\n".join(
        f"{sp} @ Leftovers\nAbility: Intimidate\nEVs: 4 HP / 252 Atk / 252 Spe\nAdamant Nature\n- Protect\n- Tackle\n- Quick Attack\n- Rest"
        for sp in species_list
    ) + "\n"


class UniformFoulPlayDeep432Test(unittest.TestCase):
    def test_spearman_rank_corr_exact_and_reversed(self):
        self.assertAlmostEqual(FP.spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(FP.spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6)

    def test_load_train_lineups_from_json_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "train.json"
            p.write_text(json.dumps([["b", "a"], ["d", "c"]]))
            got = FP._load_train_lineups(p)
            self.assertEqual(got, {("a", "b"), ("c", "d")})

    def test_summarize_figures_and_comment_from_synthetic_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            fig_dir = Path(tmp) / "figs"
            res_dir.mkdir()
            teams_a = [_paste([f"Mon{i}_{k}" for k in range(6)]) for i in range(20)]
            train_lu = {FP.line_up(teams_a[0]), FP.line_up(teams_a[1])}
            for gname, boost in (
                ("udlm_loglinear_gidd_lr_k84", 0.02),
                ("shuffled_linear_filtered_gidd_lr", 0.00),
            ):
                bc_rows = [{"paste": p, "fresh": 0.54 + 0.005 * i, "battles": 196} for i, p in enumerate(teams_a)]
                fp_rows = [{"paste": p, "fresh": 0.44 + 0.007 * i + boost, "battles": 196} for i, p in enumerate(teams_a)]
                (res_dir / f"line_up_yield_{gname}.json").write_text(json.dumps({"per_cell": 4, "fresh": bc_rows}))
                (res_dir / f"line_up_yield_{gname}_fp_d4.json").write_text(
                    json.dumps({"per_cell": 4, "policy": "foulplay", "verdict_cut": 0.500, "fresh": fp_rows})
                )

            summary = FP.summarize_grids(results_dir=res_dir, train_lineups=train_lu)
            self.assertIn("udlm_loglinear_gidd_lr_k84", summary["grids"])
            self.assertIn("shuffled_linear_filtered_gidd_lr", summary["grids"])
            u = summary["grids"]["udlm_loglinear_gidd_lr_k84"]
            self.assertEqual(u["elite_line_ups"], 20)
            self.assertEqual(u["battles"], 20 * 196)
            self.assertAlmostEqual(u["spearman_bc_vs_fp"]["mean"], 1.0, places=5)
            self.assertIn("g2", summary["comparisons"])
            self.assertGreater(summary["comparisons"]["g2"]["mean_fp_diff"]["mean"], 0.0)

            paths = FP.build_figures(summary, fig_dir)
            self.assertEqual(len(paths), 2)
            for p in paths:
                self.assertTrue(p.exists())
                self.assertIn("echarts", p.read_text())

            comment = FP.format_comment(summary, "https://example.test/raw")
            self.assertIn("432-fp-bc-vs-foulplay-light.png", comment)
            self.assertIn("432-fp-held-and-top16-dark.png", comment)
            self.assertIn("0.500", comment)
            self.assertNotIn("weakness pressure", comment.lower())
            self.assertNotIn("Uniform, no filter", comment)


if __name__ == "__main__":
    unittest.main()
