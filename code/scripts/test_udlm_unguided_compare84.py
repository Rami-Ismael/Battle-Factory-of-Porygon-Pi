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
        checkpoint=UUC.UNIFORM_CKPT if "udlm" in model else UUC.MASKED_CKPT,
        decoder=UUC.UNIFORM_DECODER if "udlm" in model else UUC.MASKED_DECODER,
        seed0=518185290 if "udlm" in model else 446001040,
        guidance=1.0,
        unguided=True,
        passes=84,
        keep=64,
        max_tries=20000,
        cells=cells,
    )


def _make_g1_grid(
    model: str,
    *,
    gap: float,
    legal_low: float,
    legal_mid: float,
    drop_high_ask: bool = False,
    seed0: int | None = None,
    drop_seed: int | None = None,
):
    cells = {}
    for seed in (1, 2, 3):
        if drop_seed is not None and seed == drop_seed:
            continue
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
        checkpoint=UUC.UNIFORM_CKPT if "udlm" in model else UUC.MASKED_CKPT,
        decoder=UUC.UNIFORM_DECODER if "udlm" in model else UUC.MASKED_DECODER,
        seed0=seed0 if seed0 is not None else (UUC.UNIFORM_G1_FRESH_SEED0 if "udlm" in model else 450117680),
        guidance=1.0,
        unguided=False,
        passes=84,
        keep=64,
        max_tries=20000,
        cells=cells,
    )


class UnguidedCompareTests(unittest.TestCase):
    def test_summarize_unguided_grid_metrics_and_bootstrap(self):
        grid = _make_unguided_grid(UUC.UNIFORM_ID, legal_rate=0.10, win_offset=0.32, with_revisions=True)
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
        self.assertEqual(summary["seed0"], 518185290)
        self.assertAlmostEqual(summary["legality"]["mean"], 0.10, places=3)
        self.assertAlmostEqual(summary["win"]["mean"], 0.322, places=3)
        self.assertLess(summary["win"]["ci_low"], summary["win"]["mean"])
        self.assertGreater(summary["win"]["ci_high"], summary["win"]["mean"])
        self.assertIsNotNone(summary["revisions_all_tries"])
        self.assertAlmostEqual(summary["revisions_all_tries"]["by_field"]["species"]["changes_of_mind"]["mean"], 7.5, places=3)

    def test_summarize_conditional_grid_scored_and_high_asks_apart(self):
        grid = _make_g1_grid(
            UUC.UNIFORM_ID,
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

    def test_independent_error_comparison_flags_training_luck(self):
        masked_grid = _make_g1_grid(UUC.MASKED_ID, gap=0.05, legal_low=0.55, legal_mid=0.65)
        uniform_grid = _make_g1_grid(UUC.UNIFORM_ID, gap=0.10, legal_low=0.02, legal_mid=0.15)
        diff = UUC.compare_g1_error(uniform_grid, masked_grid, bootstrap_draws=300)
        # 0.10^2 - 0.05^2 = 0.0075 > 0.0019 training luck bar
        self.assertAlmostEqual(diff["diff_pooled"], 0.0075, delta=0.001)
        self.assertGreater(diff["ci_low"], 0.0)
        self.assertTrue(diff["all_seeds_agree"])
        self.assertFalse(diff["within_training_luck"])
        self.assertEqual(diff["bootstrap_mode"], "independent_arms")

        close_grid = _make_g1_grid(UUC.UNIFORM_ID, gap=0.055, legal_low=0.02, legal_mid=0.15)
        close_diff = UUC.compare_g1_error(close_grid, masked_grid, bootstrap_draws=300)
        self.assertTrue(close_diff["within_training_luck"])

    @unittest.skipUnless(
        Path("/tmp/vgc-pilot/data/pokedex.json").exists(),
        "requires staged Showdown pokedex data",
    )
    def test_default_parser_preserves_evs_and_itemless_slots(self):
        paste = (
            "Incineroar @ Sitrus Berry\n"
            "Ability: Intimidate\n"
            "EVs: 252 HP / 36 Atk / 220 Spe\n"
            "Adamant Nature\n"
            "- Fake Out\n- Flare Blitz\n- Parting Shot\n- Protect\n\n"
            "Flutter Mane\n"
            "Ability: Protosynthesis\n"
            "EVs: 4 HP / 252 SpA / 252 Spe\n"
            "Timid Nature\n"
            "- Moonblast\n- Shadow Ball\n- Dazzling Gleam\n- Protect\n"
        )
        slots = UUC._default_parser()(paste)
        self.assertEqual(len(slots), 2)
        self.assertEqual(slots[0]["evs"]["HP"], 252)
        self.assertEqual(slots[0]["evs"]["Atk"], 36)
        self.assertEqual(slots[0]["evs"]["Spe"], 220)
        self.assertEqual(slots[1]["species"], "Flutter Mane")
        self.assertEqual(slots[1]["evs"]["SpA"], 252)

    def test_figures_and_markdown_follow_project_rules(self):
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        m_g0 = UUC.summarize_unguided_grid(
            _make_unguided_grid(UUC.MASKED_ID, legal_rate=0.50, win_offset=0.35),
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=200,
        )
        u_g0 = UUC.summarize_unguided_grid(
            _make_unguided_grid(UUC.UNIFORM_ID, legal_rate=0.25, win_offset=0.38, with_revisions=True),
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=200,
        )
        m_g1_raw = _make_g1_grid(UUC.MASKED_ID, gap=0.05, legal_low=0.50, legal_mid=0.65)
        u_g1_raw = _make_g1_grid(UUC.UNIFORM_ID, gap=0.12, legal_low=0.02, legal_mid=0.14)
        m_g1 = UUC.summarize_conditional_grid(m_g1_raw, parse_paste=_fake_parse, reference=ref, train_lineups=set(), bootstrap_draws=200)
        u_g1 = UUC.summarize_conditional_grid(u_g1_raw, parse_paste=_fake_parse, reference=ref, train_lineups=set(), bootstrap_draws=200)
        err_cmp = UUC.compare_g1_error(u_g1_raw, m_g1_raw, bootstrap_draws=200)

        report = UUC.assemble_report(
            val_loss=dict(
                val_rows=4368,
                reps=4,
                seed=12345,
                crn_shared_across_all_draws=True,
                table="lossdata84_shuffled_only.npz",
                table_sha256="e58af768",
                masked=dict(
                    checkpoint=UUC.MASKED_CKPT,
                    val_loss=1.2158,
                    stored_best_val_loss=1.2159,
                    t_range="[1e-3, 1]",
                    note="Continuous-time absorbing masked loss estimate without legality tables",
                ),
                uniform=dict(
                    checkpoint=UUC.UNIFORM_CKPT,
                    val_loss=1.3153,
                    stored_best_val_loss=1.3153,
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
            labelled_train_rows=214055,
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

        # Figure 2 must include dataZoom and must NOT claim both arms stay above 5% when Uniform is 2% on asks 1-4
        _fig2_path, fig2_opt, fig2_texts, _fig2_kw = captured[1]
        self.assertIn("dataZoom", fig2_opt)
        self.assertGreaterEqual(len(fig2_opt["dataZoom"]), 2)
        fig2_joined = " ".join(fig2_texts)
        self.assertNotIn("Both arms stay above the 5% completion floor", fig2_joined)
        self.assertIn("1/24 through 4/24", fig2_joined)

        md = UUC.format_markdown_report(report)
        self.assertIn("Masked", md)
        self.assertIn("Uniform", md)
        self.assertIn("95% confidence interval (CI)", md)
        self.assertIn("exponential of Shannon entropy", md)
        self.assertIn("Independent-arm error difference", md)
        self.assertNotIn("Paired error difference", md)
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
        self.assertIn("1.2158", md)
        self.assertIn("1.3153", md)

    def test_format_markdown_handles_missing_seed_and_none_fields(self):
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        m_g0 = UUC.summarize_unguided_grid(
            _make_unguided_grid(UUC.MASKED_ID, legal_rate=0.50, win_offset=0.35),
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=100,
        )
        u_g0 = UUC.summarize_unguided_grid(
            _make_unguided_grid(UUC.UNIFORM_ID, legal_rate=0.25, win_offset=0.38),
            parse_paste=_fake_parse,
            reference=ref,
            train_lineups=set(),
            bootstrap_draws=100,
        )
        m_g1_raw = _make_g1_grid(UUC.MASKED_ID, gap=0.05, legal_low=0.50, legal_mid=0.65)
        u_g1_raw = _make_g1_grid(UUC.UNIFORM_ID, gap=0.10, legal_low=0.20, legal_mid=0.25, drop_seed=3)
        m_g1 = UUC.summarize_conditional_grid(m_g1_raw, parse_paste=_fake_parse, reference=ref, train_lineups=set(), bootstrap_draws=100)
        u_g1 = UUC.summarize_conditional_grid(u_g1_raw, parse_paste=_fake_parse, reference=ref, train_lineups=set(), bootstrap_draws=100)
        u_g1["error_asks_18_to_23"]["pooled"] = None
        err_cmp = UUC.compare_g1_error(u_g1_raw, m_g1_raw, bootstrap_draws=100)
        err_cmp["diff_pooled"] = None
        err_cmp["ci_low"] = None
        err_cmp["ci_high"] = None
        err_cmp["within_training_luck"] = None
        report = UUC.assemble_report(
            val_loss=dict(
                val_rows=4368,
                reps=4,
                seed=12345,
                table="lossdata84_shuffled_only.npz",
                table_sha256="e58af768",
                masked=dict(checkpoint=UUC.MASKED_CKPT, val_loss=1.2158, stored_best_val_loss=1.2159, t_range="[1e-3, 1]"),
                uniform=dict(checkpoint=UUC.UNIFORM_CKPT, val_loss=1.3153, stored_best_val_loss=1.3153, t_range="[1e-3, 1 - 1e-3]"),
            ),
            masked_g0=m_g0,
            uniform_g0=u_g0,
            masked_g1=m_g1,
            uniform_g1=u_g1,
            error_comparison=err_cmp,
            passes=84,
        )
        md = UUC.format_markdown_report(report)
        self.assertIn("—", md)

    def test_metadata_guards_reject_mismatched_and_legacy_seed_grids(self):
        ref = DM.Reference([_fake_parse("TEAM:ref_99")], scope="generation_training", format_id="regmb")
        g1 = _make_g1_grid(UUC.UNIFORM_ID, gap=0.08, legal_low=0.10, legal_mid=0.15)
        with self.assertRaises(ValueError):
            UUC.summarize_unguided_grid(g1, parse_paste=_fake_parse, reference=ref, train_lineups=set())
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(g1, parse_paste=_fake_parse, reference=ref, train_lineups=set(), expected_guidance=2.0)
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(g1, parse_paste=_fake_parse, reference=ref, train_lineups=set(), expected_passes=128)
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(
                g1, parse_paste=_fake_parse, reference=ref, train_lineups=set(), expected_checkpoint="other.pt"
            )
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(
                g1, parse_paste=_fake_parse, reference=ref, train_lineups=set(), expected_decoder="species_first"
            )
        legacy_g1 = _make_g1_grid(UUC.UNIFORM_ID, gap=0.08, legal_low=0.10, legal_mid=0.15, seed0=7300)
        with self.assertRaises(ValueError):
            UUC.summarize_conditional_grid(legacy_g1, parse_paste=_fake_parse, reference=ref, train_lineups=set())

    def test_shared_crn_draws_are_identical_across_all_reps(self):
        draws_a = UUC._shared_crn_draws(16, reps=4, seed=12345)
        draws_b = UUC._shared_crn_draws(16, reps=4, seed=12345)
        self.assertEqual(len(draws_a), 4)
        for (p1, t1, u1), (p2, t2, u2) in zip(draws_a, draws_b):
            self.assertTrue((p1 == p2).all())
            self.assertTrue((t1 == t2).all())
            self.assertTrue((u1 == u2).all())


if __name__ == "__main__":
    unittest.main()
