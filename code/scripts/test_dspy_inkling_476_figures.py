"""Offline unit tests for issue #476 DSPy recipe audit and figures."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dspy_inkling_476_figures as mod


class TestDspyInkling476Figures(unittest.TestCase):
    def test_opponent_split_invariants(self):
        split = mod.load_opponent_split()
        self.assertEqual(split["n_distinct"], 49)
        self.assertEqual(split["n_training"], 39)
        self.assertEqual(split["n_validation"], 10)
        self.assertEqual(split["n_overlap"], 0)
        self.assertEqual(split["duplicates_dropped"], {"MB494": "MB493"})
        self.assertEqual(split["n_species_families"], 41)

    def test_darkbloom_call_cost_exact(self):
        cost = mod._darkbloom_call_cost(1_000_000, 0.0, 0.0)
        self.assertAlmostEqual(cost, 0.02625, places=9)
        cost_cached = mod._darkbloom_call_cost(1_000_000, 1.0, 0.0)
        self.assertAlmostEqual(cost_cached, 0.013125, places=9)
        cost_out = mod._darkbloom_call_cost(0.0, 0.0, 1_000_000)
        self.assertAlmostEqual(cost_out, 0.105, places=9)

    def test_verified_snapshot_counts_and_cost_order(self):
        summary = mod.build_summary(inkling_jsonl=None, mercury_dir=None)
        ink = summary["inkling_baseline"]
        self.assertEqual(ink["legal"] + ink["failed"], ink["tasks"])
        self.assertEqual(ink["tasks"], 270)
        self.assertEqual(ink["legal"], 128)
        self.assertEqual(ink["failed"], 142)
        self.assertEqual(sum(ink["failure_totals"].values()), 142)
        self.assertEqual(sum(v["n"] for v in ink["by_family"].values()), 270)
        self.assertEqual(sum(v["legal"] for v in ink["by_family"].values()), 128)

        totals = [c["total_usd"] for c in summary["cost_scenarios"]]
        self.assertEqual(len(totals), 4)
        self.assertLess(totals[0], totals[1])
        self.assertLess(totals[1], totals[2])
        self.assertLess(totals[2], totals[3])
        self.assertLess(totals[3], 2.5)

    def test_write_all_renders_echarts_and_diagram(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            mod.write_all(out_dir=out, inkling_jsonl=None, mercury_dir=None)
            expected = [
                "summary.json",
                "fig1_pipeline_and_split.html",
                "fig2_failures_and_mercury_lift.html",
                "fig3_gepa_ablation_and_cost.html",
            ]
            for name in expected:
                path = out / name
                self.assertTrue(path.exists(), f"missing {name}")
                self.assertGreater(path.stat().st_size, 500)

            snap = json.loads((out / "summary.json").read_text())
            self.assertEqual(snap["issue"], 476)
            fig1 = (out / "fig1_pipeline_and_split.html").read_text()
            self.assertIn("CompleteMaskedTeam", fig1)
            self.assertIn("ShapeAwareProposer", fig1)
            self.assertIn("39 train", fig1)
            for chart_name in ("fig2_failures_and_mercury_lift.html", "fig3_gepa_ablation_and_cost.html"):
                text = (out / chart_name).read_text()
                self.assertIn("echarts@6.1.0", text)
                self.assertNotIn("matplotlib", text)


if __name__ == "__main__":
    unittest.main()
