"""Unit tests for the COLM n=100 team-completion evaluation suite (#719)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CODE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colm_team_completion_eval_suite import (
    bootstrap_ci,
    build_colm_benchmark,
    build_reconciled_summary,
    build_temporal_ladder_benchmark,
    format_summary_markdown,
    judge_sample,
    normalize_paste_syntax,
    paired_mcnemar_exact,
    paired_permutation_test,
    score_raw_eval_payload,
    to_raw_prompt_tasks,
    unbiased_pass_at_k,
    wilson_ci,
)
from olmo_sweep_521_benchmark import (
    REGF_FORMAT,
    REGMB_FORMAT,
    canonical_48_hash,
    format_team_paste,
    load_dex_tables,
    parse_showdown_blocks,
)


def _make_fake_team(idx: int, *, include_tera: bool) -> str:
    natures = ["Adamant", "Jolly", "Careful", "Impish", "Bold", "Calm", "Modest", "Timid", "Brave", "Quiet", "Sassy", "Relaxed"]
    species_pool = [
        ("Incineroar", "Sitrus Berry", "Intimidate", natures[idx % len(natures)], ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"]),
        ("Rillaboom", "Assault Vest", "Grassy Surge", "Adamant", ["Fake Out", "Wood Hammer", "Grassy Glide", "U-turn"]),
        ("Flutter Mane", "Booster Energy", "Protosynthesis", "Timid", ["Moonblast", "Shadow Ball", "Dazzling Gleam", "Protect"]),
        ("Amoonguss", "Rocky Helmet", "Regenerator", "Bold", ["Spore", "Rage Powder", "Pollen Puff", "Protect"]),
        ("Kingambit", "Black Glasses", "Defiant", "Adamant", ["Kowtow Cleave", "Sucker Punch", "Iron Head", "Protect"]),
        ("Sneasler", "Focus Sash", "Poison Touch", "Jolly", ["Close Combat", "Dire Claw", "Fake Out", "Protect"]),
    ]
    ev_line = f"EVs: {4 + (idx % 10) * 4} HP / 252 Atk / 4 Spe" if include_tera else f"EVs: {1 + (idx % 30)} HP / 32 Atk / 2 Spe"
    blocks: list[str] = []
    for sp, item, abil, nat, moves in species_pool:
        lines = [f"{sp} @ {item}", f"Ability: {abil}", "Level: 50"]
        if include_tera:
            lines.append("Tera Type: Fairy")
        lines += [ev_line, f"{nat} Nature", *(f"- {m}" for m in moves)]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


class ColmEval719Tests(unittest.TestCase):
    def test_build_benchmark_counts_sha_and_zero_leakage(self) -> None:
        rf = [(f"F{i:03d}", _make_fake_team(i, include_tera=True)) for i in range(12)]
        mb = [(f"MB{i:03d}", _make_fake_team(i, include_tera=False)) for i in range(12)]
        ex_mb = {canonical_48_hash(parse_showdown_blocks(mb[0][1]))}
        ex_rf = {canonical_48_hash(parse_showdown_blocks(rf[0][1]))}
        rand_ex = [
            {
                "id": "rand_ex_1",
                "hash": "r1",
                "text": mb[1][1],
                "slots": parse_showdown_blocks(mb[1][1]),
            },
            {
                "id": "rand_ex_2",
                "hash": "r2",
                "text": mb[2][1],
                "slots": parse_showdown_blocks(mb[2][1]),
            },
        ]

        built_a = build_colm_benchmark(
            regf_pastes=rf,
            regmb_pastes=mb,
            random_exemplars=rand_ex,
            excluded_regf_hashes=ex_rf,
            excluded_regmb_hashes=ex_mb,
            n_per_arm=5,
            seed=719,
        )
        built_b = build_colm_benchmark(
            regf_pastes=rf,
            regmb_pastes=mb,
            random_exemplars=rand_ex,
            excluded_regf_hashes=ex_rf,
            excluded_regmb_hashes=ex_mb,
            n_per_arm=5,
            seed=719,
        )
        primary = built_a["primary"]
        zero_shot = built_a["zero_shot"]

        self.assertEqual(primary["n_tasks"], 15)
        self.assertEqual(zero_shot["n_tasks"], 10)
        self.assertEqual(primary["sha256"], built_b["primary"]["sha256"])
        self.assertEqual(zero_shot["sha256"], built_b["zero_shot"]["sha256"])
        for t in primary["tasks"]:
            self.assertNotIn(t["source_hash"], ex_mb if t["format"] == REGMB_FORMAT else ex_rf)

        raw_variant = to_raw_prompt_tasks(primary)
        self.assertEqual(raw_variant["tasks"][0]["user_prompt"], primary["tasks"][0]["raw_prompt"])
        self.assertIn("### Team 3 (6 Pokémon)", raw_variant["tasks"][0]["user_prompt"])

    def test_normalize_paste_syntax_and_judge(self) -> None:
        messy = (
            "Here is the 6th Pokémon:\n"
            "```text\n"
            "**Gholdengo @ Choice Specs**\n"
            "- Ability: Good as Gold\n"
            "- Level: 50\n"
            "- EVs: 4 HP / 252 SpA / 252 Spe\n"
            "- Timid Nature\n"
            "• Make It Rain\n"
            "• Shadow Ball\n"
            "• Trick\n"
            "• Protect\n"
            "```\n\n"
            "This complements the team nicely."
        )
        norm = normalize_paste_syntax(messy)
        self.assertTrue(norm.startswith("Gholdengo @ Choice Specs\nAbility: Good as Gold\n"))
        self.assertIn("- Make It Rain", norm)
        self.assertNotIn("complements", norm)

        think_style = (
            "Gardevoir@Rocky Helmet\n"
            "Ability: Telepathy\n"
            "Level: 50\n"
            "EVs: 4 HP / 252 SpA / 252 Spe\n"
            "Nature: Timid\n"
            "- Psychic\n- Moonblast\n- Dazzling Gleam\n- Protect\n"
        )
        norm_think = normalize_paste_syntax(think_style)
        self.assertTrue(norm_think.startswith("Gardevoir @ Rocky Helmet\n"))
        self.assertIn("\nTimid Nature\n", norm_think)

        dex_tables = load_dex_tables(CODE_DIR / "data")
        base_team = parse_showdown_blocks(_make_fake_team(1, include_tera=True))
        task = {
            "task_id": "regf_5v1__F001",
            "arm": "regf_5v1",
            "prompt_regime": "2shot_meta",
            "format": REGF_FORMAT,
            "visible_slots": base_team[:5],
            "exemplar_slot_hashes": [],
            "exemplar_species": ["Torkoal"],
        }
        judged = judge_sample(task, messy, lambda _p, _f: None, dex_tables)
        self.assertTrue(judged["norm_legal"])
        self.assertEqual(judged["gen_species"], "Gholdengo")
        self.assertFalse(judged["copied_exemplar_species"])

    def test_statistics_pass_at_k_ci_and_paired_tests(self) -> None:
        self.assertAlmostEqual(unbiased_pass_at_k(16, 0, 1), 0.0)
        self.assertAlmostEqual(unbiased_pass_at_k(16, 16, 16), 1.0)
        self.assertAlmostEqual(unbiased_pass_at_k(16, 1, 1), 1.0 / 16.0)
        self.assertAlmostEqual(unbiased_pass_at_k(16, 1, 8), 0.5)
        self.assertAlmostEqual(unbiased_pass_at_k(16, 1, 16), 1.0)

        lo, hi = wilson_ci(50, 100)
        self.assertGreater(lo, 0.39)
        self.assertLess(hi, 0.61)

        bci = bootstrap_ci([0.2, 0.4, 0.6, 0.8])
        assert bci is not None
        blo, bhi = bci
        self.assertLessEqual(blo, 0.5)
        self.assertGreaterEqual(bhi, 0.5)

        mc = paired_mcnemar_exact([False] * 12 + [True] * 2, [True] * 12 + [True] * 2)
        self.assertEqual(mc["b_only"], 12)
        self.assertEqual(mc["a_only"], 0)
        self.assertLess(mc["p_value"], 0.001)

        perm = paired_permutation_test([0.1] * 20, [0.5] * 20, n_perm=1000)
        self.assertAlmostEqual(perm["diff_b_minus_a"], 0.4)
        self.assertLess(perm["p_value"], 0.01)

    def test_score_and_summarize_pipeline(self) -> None:
        dex_tables = load_dex_tables(CODE_DIR / "data")
        base_team = parse_showdown_blocks(_make_fake_team(2, include_tera=True))
        tasks_payload = {
            "tasks": [
                {
                    "task_id": "regf_5v1__F002",
                    "arm": "regf_5v1",
                    "prompt_regime": "2shot_meta",
                    "format": REGF_FORMAT,
                    "visible_slots": base_team[:5],
                    "exemplar_slot_hashes": [],
                    "exemplar_species": [],
                }
            ]
        }
        good_slot = format_team_paste([base_team[5]], include_tera=True)
        raw_eval_a = {
            "hf_repo": "allenai/Olmo-3-1025-7B",
            "results": [
                {"task_id": "regf_5v1__F002", "sample_idx": i, "answer_text": "bad" if i < 15 else good_slot}
                for i in range(16)
            ],
        }
        raw_eval_b = {
            "hf_repo": "allenai/Olmo-3-7B-Instruct",
            "results": [
                {"task_id": "regf_5v1__F002", "sample_idx": i, "answer_text": good_slot}
                for i in range(16)
            ],
        }
        scored_a = score_raw_eval_payload(tasks_payload, raw_eval_a, lambda _p, _f: None, dex_tables)
        scored_b = score_raw_eval_payload(tasks_payload, raw_eval_b, lambda _p, _f: None, dex_tables)
        self.assertAlmostEqual(scored_a["arms"]["regf_5v1"]["pass_at_k"]["norm_legal"]["pass@16"]["mean"], 1.0)
        self.assertAlmostEqual(scored_a["arms"]["regf_5v1"]["pass_at_k"]["norm_legal"]["pass@8"]["mean"], 0.5)

        summary = build_reconciled_summary({"olmo3_7b_base": scored_a, "olmo3_7b_instruct": scored_b}, benchmark_sha256="abc")
        md = format_summary_markdown(summary)
        self.assertIn("OLMo 3 7B Base", md)
        self.assertIn("OLMo 3 7B Instruct", md)
        self.assertIn("Novel species legal", md)
        self.assertIn("Paired significance tests", md)
        # Unclustered Wilson CI omitted for samples_per_task > 1
        self.assertNotIn("ci95_wilson", scored_a["arms"]["regf_5v1"]["all_samples_norm_legal"])

    def test_p0_regressions_unbattled_perm_stop_marker_and_no_tera(self) -> None:
        dex_tables = load_dex_tables(CODE_DIR / "data")
        # 1. Stop marker ### Team 4 must NOT be stripped by normalize_paste_syntax
        spilled = (
            "### Team 4 (6 Pokémon)\n"
            "Armarouge @ Life Orb\nAbility: Flash Fire\nLevel: 50\nEVs: 4 HP / 252 SpA / 252 Spe\n"
            "Modest Nature\n- Armor Cannon\n- Expanding Force\n- Trick Room\n- Protect\n"
        )
        self.assertEqual(normalize_paste_syntax(spilled), "")

        # 2. Multi-Pokémon dumps must be rejected by normalize_paste_syntax
        multi = (
            "Gholdengo @ Choice Specs\nAbility: Good as Gold\nLevel: 50\nEVs: 4 HP / 252 SpA / 252 Spe\n"
            "Timid Nature\n- Make It Rain\n- Shadow Ball\n- Trick\n- Protect\n\n"
            "Urshifu @ Focus Sash\nAbility: Unseen Fist\nLevel: 50\nEVs: 4 HP / 252 Atk / 252 Spe\n"
            "Jolly Nature\n- Wicked Blow\n- Close Combat\n- Sucker Punch\n- Detect\n"
        )
        self.assertEqual(normalize_paste_syntax(multi), "")

        # 3. Forbidden Tera Type on Reg M-B must fail strict AND norm legality
        mb_team = parse_showdown_blocks(_make_fake_team(3, include_tera=False))
        task_mb = {
            "task_id": "regmb_5v1__MB003",
            "arm": "regmb_5v1",
            "prompt_regime": "2shot_meta",
            "format": REGMB_FORMAT,
            "visible_slots": mb_team[:5],
            "exemplar_slot_hashes": [],
            "exemplar_species": [],
        }
        tera_slot = (
            "Gholdengo @ Choice Specs\nAbility: Good as Gold\nLevel: 50\nTera Type: Steel\n"
            "EVs: 2 HP / 32 SpA / 32 Spe\nTimid Nature\n- Make It Rain\n- Shadow Ball\n- Trick\n- Protect\n"
        )
        j_tera = judge_sample(task_mb, tera_slot, lambda _p, _f: None, dex_tables)
        self.assertFalse(j_tera["strict_legal"])
        self.assertFalse(j_tera["norm_legal"])

        # 4. Unbattled pass16 run vs battled run must NOT run paired win-rate permutation test
        good_slot = format_team_paste([mb_team[5]], include_tera=False)
        tasks_p = {"tasks": [task_mb], "sha256": "deadbeef"}
        s_battled = score_raw_eval_payload(
            tasks_p, {"results": [{"task_id": "regmb_5v1__MB003", "sample_idx": 0, "answer_text": good_slot}]},
            lambda _p, _f: None, dex_tables,
        )
        s_battled["battle_meta"] = {REGMB_FORMAT: {"policy_id": 16, "opponent_set": "top50", "per_cell": 1}}
        s_battled["rows"][0]["battle"] = {"policy_id": 16, "win_rate": 0.55, "battles": 49}

        s_unbattled = score_raw_eval_payload(
            tasks_p, {"results": [{"task_id": "regmb_5v1__MB003", "sample_idx": 0, "answer_text": good_slot}]},
            lambda _p, _f: None, dex_tables,
        )
        summ = build_reconciled_summary({"olmo3_7b_base": s_battled, "olmo3_7b_base_pass16": s_unbattled})
        self.assertNotIn("perm_win_rate_zero_for_illegal", summ["pairwise_comparisons"][0])

        # 5. Bounds checks & singleton bootstrap CI
        self.assertIsNone(bootstrap_ci([0.5]))
        with self.assertRaises(ValueError):
            unbiased_pass_at_k(16, 17, 1)
        with self.assertRaises(ValueError):
            wilson_ci(11, 10)

        # 6. Temporal builder filters invalid source teams via validate_fn
        rf = [(f"F{i:03d}", _make_fake_team(i, include_tera=True)) for i in range(10)]
        mb = [(f"MB{i:03d}", _make_fake_team(i, include_tera=False)) for i in range(10)]
        pools = {"series12": mb, "regd": rf, "regh": rf, "regi": rf}
        primary_stub = {"tasks": []}
        built_t = build_temporal_ladder_benchmark(
            pools_by_tag=pools,
            primary_tasks_payload=primary_stub,
            validate_fn=lambda p, _f: "bad" if "Relaxed Nature" in p else None,
            n_per_arm=3,
            seed=719,
        )
        self.assertEqual(built_t["two_shot"]["n_tasks"], 12)
        for t in built_t["two_shot"]["tasks"]:
            self.assertNotEqual(t["hidden_slot"]["nature"], "Relaxed")


if __name__ == "__main__":
    unittest.main()
