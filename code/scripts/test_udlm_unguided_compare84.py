"""Unit tests for #278 unguided and guidance-1 arm comparison (CPU-only, no ~/vgc-data or /tmp/vgc-pilot)."""
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE / "src") not in sys.path:
    sys.path.insert(0, str(CODE / "src"))

import diversity_metrics as DM
import echarts_chart
import udlm_unguided_compare84 as UUC


def _fake_paste(tag: str) -> str:
    return f"TEAM:{tag}"


def _fake_parse(paste: str):
    tag = paste.split(":", 1)[1]
    base = int(tag.split("_")[-1])
    species = [f"sp{(base + i) % 12}" for i in range(6)]
    return [
        dict(
            species=sp,
            ability="ab0",
            item=f"it{i}",
            nature="adamant",
            moves=["m0", "m1", "m2", "m3"],
            evs={k: 11 for k in DM.STATS},
        )
        for i, sp in enumerate(species)
    ]


def _make_unguided_grid(model: str, *, legal_rate: float, win_offset: float, with_revisions: bool = False):
    cells = {}
    for seed in (1, 2, 3):
        kept = 64
        tried = round(kept / legal_rate)
        rejected = tried - kept
        pastes = [_fake_paste(f"{model}_s{seed}_{i}") for i in range(kept)]
        ys = [min(1.0, max(0.0, win_offset + 0.01 * (seed - 2) + 0.001 * (i % 5))) for i in range(kept)]
        cell = dict(
            ask=None,
            numerator=0,
            seed=seed,
            tried=tried,
            rejected=rejected,
            heldout_dropped=0,
            legal=(tried - rejected) / tried,
            reasons=[["can't learn ...", rejected]] if rejected else [],
            pastes=pastes,
            y=ys,
            battles=kept * 49,
            div=dict(effective_species=12.5, distinct_lineups=4.8, top_species_share=0.14),
        )
        if with_revisions:
            cell["revisions"] = dict(
                all_tries=dict(
                    teams=tried,
                    mean_fields_changed_per_pass=5.0,
                    duplicate_species_pass_share=0.14,
                    final_duplicate_species_share=0.35,
                    by_field={
                        k: dict(
                            vocab_size=100,
                            noise_floor=4.0,
                            value_changes_beyond_first=4.1,
                            changes_of_mind=7.5,
                            confident_changes_of_mind=3.0,
                            changes_of_mind_by_phase=dict(high_noise=3.0, mid_noise=2.5, low_noise=2.0),
                        )
                        for k in ("species", "ability", "item", "move", "nature", "stat")
                    },
                )
            )
        cells[f"{model}_unguided_a00of24_s{seed}"] = cell
    return dict(
        model=model,
        checkpoint=f"{model}.pt",
        guidance=1.0,
        unguided=True,
        passes=84,
        keep=64,
        max_tries=1280,
        cells=cells,
    )


def _make_g1_grid(model: str, *, gap: float, legal_low: float, legal_mid: float, drop_high_ask: bool = False):
    cells = {}
    for seed in (1, 2, 3):
        for ask in range(1, 24):
            if drop_high_ask and ask == 23:
                cells[f"{model}_g1_a{ask:02d}of24_s{seed}"] = dict(
                    ask=ask / 24.0,
                    numerator=ask,
                    seed=seed,
                    tried=1280,
                    rejected=1280,
                    heldout_dropped=0,
                    legal=0.0,
                    reasons=[["can't learn ...", 1280]],
                    pastes=[],
                    div=None,
                )
                continue
            rate = legal_low if ask <= 4 else legal_mid
            kept = min(64, round(1280 * rate)) if rate < 0.05 else 64
            tried = 1280 if kept < 64 else round(kept / rate)
            rejected = tried - kept
            pastes = [_fake_paste(f"{model}_a{ask}_s{seed}_{i}") for i in range(kept)]
            target = min(0.95, max(0.02, ask / 24.0 + gap + 0.005 * (seed - 2)))
            ys = [target for _ in range(kept)]
            cells[f"{model}_g1_a{ask:02d}of24_s{seed}"] = dict(
                ask=ask / 24.0,
                numerator=ask,
                seed=seed,
                tried=tried,
                rejected=rejected,
                heldout_dropped=0,
                legal=(tried - rejected) / tried,
                reasons=[["can't learn ...", rejected]] if rejected else [],
                pastes=pastes,
                y=ys,
                battles=kept * 49,
                div=dict(effective_species=13.0, distinct_lineups=4.9, top_species_share=0.12),
            )
    return dict(
        model=model,
        checkpoint=f"{model}.pt",
        guidance=1.0,
        unguided=False,
        passes=84,
        keep=64,
        max_tries=1280,
        cells=cells,
    )


class UnguidedCompareTests(unittest.TestCase):
    def test_summarize_unguided_grid_metrics_and_bootstrap(self):
        grid = _make_unguided_grid("udlm_loglinear_nofilter", legal_rate=0.10, win_offset=0.32, with_revisions=True)
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        summary = UUC.summarize_unguided_grid(
            grid,
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=200,
        )
        self.assertEqual(summary["teams"], 192)
        self.assertEqual(summary["battles"], 192 * 49)
        self.assertEqual(summary["cells_complete"], 3)
        self.assertAlmostEqual(summary["legality"]["mean"], 0.10, places=3)
        self.assertAlmostEqual(summary["win"]["mean"], 0.322, places=3)
        self.assertLess(summary["win"]["ci_low"], summary["win"]["mean"])
        self.assertGreater(summary["win"]["ci_high"], summary["win"]["mean"])
        self.assertIsNotNone(summary["revisions_all_tries"])
        self.assertAlmostEqual(summary["revisions_all_tries"]["by_field"]["species"]["changes_of_mind"]["mean"], 7.5, places=3)

    def test_summarize_conditional_grid_scored_and_high_asks_apart(self):
        grid = _make_g1_grid(
            "udlm_loglinear_nofilter",
            gap=0.08,
            legal_low=0.02,
            legal_mid=0.15,
            drop_high_ask=True,
        )
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        summary = UUC.summarize_conditional_grid(
            grid,
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=200,
        )
        self.assertEqual(summary["cells_complete_scored"], 39)
        self.assertEqual(summary["cells_expected_scored"], 51)
        # Expected MSE near gap^2 = 0.0064
        self.assertAlmostEqual(summary["error_scored"]["pooled"], 0.0064, delta=0.001)
        self.assertIsNotNone(summary["error_asks_18_to_23"]["pooled"])
        # Ask 23 had 0 legal teams -> skipped cleanly from win table while still present in legality curve
        ask23 = next(r for r in summary["per_ask"] if r["numerator"] == 23)
        self.assertEqual(ask23["teams"], 0)
        self.assertIsNone(ask23["win"])
        self.assertEqual(ask23["legal"], 0.0)

    def test_paired_error_comparison_flags_training_luck(self):
        masked_grid = _make_g1_grid("linear_masked_nofilter", gap=0.05, legal_low=0.55, legal_mid=0.65)
        uniform_grid = _make_g1_grid("udlm_loglinear_nofilter", gap=0.10, legal_low=0.02, legal_mid=0.15)
        diff = UUC.compare_g1_error(uniform_grid, masked_grid, bootstrap_draws=300)
        # 0.10^2 - 0.05^2 = 0.0075 > 0.0019 training luck bar
        self.assertAlmostEqual(diff["diff_pooled"], 0.0075, delta=0.001)
        self.assertGreater(diff["ci_low"], 0.0)
        self.assertTrue(diff["all_seeds_agree"])
        self.assertFalse(diff["within_training_luck"])

        close_grid = _make_g1_grid("udlm_loglinear_nofilter", gap=0.055, legal_low=0.02, legal_mid=0.15)
        close_diff = UUC.compare_g1_error(close_grid, masked_grid, bootstrap_draws=300)
        self.assertTrue(close_diff["within_training_luck"])

    def test_figures_and_markdown_follow_project_rules(self):
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        m_g0 = UUC.summarize_unguided_grid(
            _make_unguided_grid("linear_masked_nofilter", legal_rate=0.60, win_offset=0.28),
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=200,
        )
        u_g0 = UUC.summarize_unguided_grid(
            _make_unguided_grid("udlm_loglinear_nofilter", legal_rate=0.09, win_offset=0.33, with_revisions=True),
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=200,
        )
        m_g1_raw = _make_g1_grid("linear_masked_nofilter", gap=0.05, legal_low=0.50, legal_mid=0.65)
        u_g1_raw = _make_g1_grid("udlm_loglinear_nofilter", gap=0.12, legal_low=0.02, legal_mid=0.14)
        m_g1 = UUC.summarize_conditional_grid(m_g1_raw, parse_paste=_fake_parse, reference=ref, train_lineups=set(), bootstrap_draws=200)
        u_g1 = UUC.summarize_conditional_grid(u_g1_raw, parse_paste=_fake_parse, reference=ref, train_lineups=set(), bootstrap_draws=200)
        err_cmp = UUC.compare_g1_error(u_g1_raw, m_g1_raw, bootstrap_draws=200)

        report = UUC.assemble_report(
            val_loss=dict(
                val_rows=4368,
                reps=4,
                seed=12345,
                table="lossdata84_shuffled_only.npz",
                table_sha256="e58af768",
                masked=dict(
                    checkpoint="stat84_shuffled_noise_linear_no_table_loss_es3_cap80.pt",
                    val_loss=1.2435,
                    stored_best_val_loss=1.2435,
                    t_range="[1e-3, 1]",
                    note="Continuous-time absorbing masked loss estimate without legality tables",
                ),
                uniform=dict(
                    checkpoint="stat84_udlm_loglinear_es3_cap80.pt",
                    val_loss=1.4384,
                    stored_best_val_loss=1.4384,
                    t_range="[1e-3, 1 - 1e-3]",
                    note="Continuous-time UDLM Eq. 19 loss without legality tables",
                ),
            ),
            masked_g0=m_g0,
            uniform_g0=u_g0,
            masked_g1=m_g1,
            uniform_g1=u_g1,
            error_comparison=err_cmp,
            passes=84,
        )

        captured = []
        old_capture = echarts_chart.CAPTURE
        echarts_chart.CAPTURE = captured
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pages = UUC.build_figures(report, Path(tmp))
        finally:
            echarts_chart.CAPTURE = old_capture

        self.assertEqual(len(pages), 2)
        self.assertEqual(len(captured), 2)
        for path, opt, texts, _kw in captured:
            joined = " ".join(texts)
            self.assertNotIn("Uniform, no filter", joined)
            self.assertNotIn("Masked, full filter", joined)
            self.assertNotIn("val_loss", joined)
            self.assertNotIn("MAX_TRIES", joined)
            self.assertNotIn("CRN", joined)
            self.assertNotIn("MSE", joined)
            self.assertNotIn("slope", joined.lower())
            self.assertEqual(opt["tooltip"]["trigger"], "axis")
            for s in opt["series"]:
                if s.get("type") == "line" and not s.get("silent"):
                    self.assertEqual(s.get("emphasis"), {"focus": "series"})

        md = UUC.format_markdown_report(report)
        self.assertIn("Masked", md)
        self.assertIn("Uniform", md)
        self.assertNotIn("Uniform, no filter", md)
        self.assertNotIn("Masked, full filter", md)
        self.assertNotIn("val_loss", md)
        self.assertNotIn("MAX_TRIES", md)
        self.assertNotIn("CRN", md)
        self.assertNotIn("slope", md.lower())
        self.assertEqual(md.count("`masked_tablefree_gidd_lr_tables_off`"), 1)
        self.assertEqual(md.count("`udlm_loglinear_gidd_lr_k84`"), 1)
        self.assertIn("4,368", md)
        self.assertIn("0.0019", md)
        self.assertIn("1.2435", md)
        self.assertIn("1.4384", md)

    def test_metadata_guards_reject_mismatched_grids(self):
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        g1 = _make_g1_grid("udlm_loglinear_nofilter", gap=0.08, legal_low=0.02, legal_mid=0.15)
        with self.assertRaises(ValueError):
            UUC.summarize_unguided_grid(g1, parse_paste=_fake_parse, reference=ref, train_lineups=set())
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(g1, parse_paste=_fake_parse, reference=ref, train_lineups=set(), expected_guidance=2.0)
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(g1, parse_paste=_fake_parse, reference=ref, train_lineups=set(), expected_passes=128)


if __name__ == "__main__":
    unittest.main()
