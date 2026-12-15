"""Tests for the #645 experiment CLI helpers that decide what the real Foul Play battles record."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR / "src"))
sys.path.insert(0, str(CODE_DIR / "scripts"))

import nosurr_schedule_experiment as E
import uniform_legal_mutation as ULM

SHORTLIST = ("nosurr_sched_macro_micro_geom", "nosurr_sched_adapt_r20", "nosurr_sched_geom05")


class SeedAndNamingTests(unittest.TestCase):
    def test_arm_seed_differs_across_arms_seeds_and_rounds(self) -> None:
        seeds = {E.arm_seed(a, 11) for a in SHORTLIST}
        self.assertEqual(len(seeds), 3)
        self.assertNotEqual(E.arm_seed(SHORTLIST[0], 11), E.arm_seed(SHORTLIST[0], 22))
        self.assertNotEqual(E.arm_seed(SHORTLIST[0], 11, "round1"), E.arm_seed(SHORTLIST[0], 11, "round2"))
        self.assertEqual(E.arm_seed(SHORTLIST[0], 11), E.arm_seed(SHORTLIST[0], 11))
        self.assertLess(max(seeds), 2**31)

    def test_shortlisted_arm_parameters(self) -> None:
        self.assertEqual(E.ARM_BY_ID["nosurr_sched_geom05"].params, {"mean_k": 2.0})
        self.assertEqual(E.ARM_BY_ID["nosurr_sched_adapt_r20"].params, {"target_rate": 0.20})
        self.assertEqual(E.ARM_BY_ID["nosurr_sched_adapt_r20"].schedule_id, "nosurr_sched_adapt")
        self.assertEqual(E.ARM_BY_ID["nosurr_sched_macro_micro_geom"].params, {"step_mode": "geom", "mean_k": 2.0})

    def test_suffix_and_checkpoint_name_carry_sampler_axis_and_budget(self) -> None:
        self.assertEqual(E.run_suffix("sobol", "mean_speed"), "sobol_mean_speed")
        self.assertEqual(E.run_suffix("lhs", "turns"), "lhs")
        args = argparse.Namespace(stat_sampler="sobol", y_axis="mean_speed", rounds=10, children_per_round=32)
        path = E.battle_ckpt_path(Path("/x"), "nosurr_sched_geom05", 11, args)
        self.assertEqual(path.name, "battle_nosurr_sched_geom05_sobol_mean_speed_r10x32_s11.json")

    def test_write_json_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.json"
            E.write_json_atomic(path, {"k": 1})
            self.assertEqual(json.loads(path.read_text()), {"k": 1})
            self.assertEqual([p.name for p in Path(d).iterdir()], ["a.json"])


class BattleRecordTests(unittest.TestCase):
    def test_tie_scores_half_and_wins_score_by_side(self) -> None:
        rec = {"p1_team": 5, "p2_team": 9}
        self.assertEqual(E._battle_win_for({**rec, "winner": None}, 5), 0.5)
        self.assertEqual(E._battle_win_for({**rec, "winner": "p1"}, 5), 1.0)
        self.assertEqual(E._battle_win_for({**rec, "winner": "p1"}, 9), 0.0)
        self.assertEqual(E._battle_win_for({**rec, "winner": "p2"}, 9), 1.0)

    def test_error_rows_are_skipped(self) -> None:
        rows = [
            {"lo": 5, "hi": 9, "game": 0, "p1_team": 5, "p2_team": 9, "winner": "p1", "turns": 7},
            {"lo": 5, "hi": 9, "game": 1, "p1_team": 9, "p2_team": 5, "error": "worker crashed"},
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "battles.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            games: dict = {}
            from collections import defaultdict
            games = defaultdict(dict)
            E._ingest_battles_jsonl(path, {5}, {9}, games)
        self.assertEqual(dict(games), {(5, 9): {0: (1.0, 7)}})

    def test_non_finite_measure_is_rejected(self) -> None:
        edges: dict[str, list[float]] = {"ratio": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], "turns": [1, 2, 3, 4, 5, 6, 7]}
        self.assertEqual(E.team_cell(0.0, 0.0, edges), (0, 0))
        with self.assertRaises(ValueError):
            E.team_cell(float("nan"), 3.0, edges)


class ChildGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = ULM.RegMBLegalTables()

    def _parent(self) -> list[dict]:
        sys.path.insert(0, str(CODE_DIR / "scripts"))
        from test_uniform_legal_mutation import _make_sample_team
        return _make_sample_team(ULM.CorpusFreeUniformMutator(self.tables, seed=4))

    def test_noop_dup_and_pass(self) -> None:
        parent = self._parent()
        mut = ULM.CorpusFreeUniformMutator(self.tables, seed=5)
        noop_diag = {"d_edit": {"total": 0}}
        self.assertEqual(E._check_child_gates(parent, self.tables, set(), None, noop_diag), "noop_rejects")
        child, diag = mut.mutate_atomic_k(parent, 1)
        self.assertIsNone(E._check_child_gates(child, self.tables, set(), None, diag))
        h = E.MDB.canon_hash(E.MDB.canonical_paste(ULM.team_to_paste(child)))
        self.assertEqual(E._check_child_gates(child, self.tables, {h}, None, diag), "dup_rejects")

    def test_legality_rate_counts_only_children_that_reached_the_validator(self) -> None:
        stats = {"attempts": 40, "noop_rejects": 8, "wrong_stone_rejects": 2, "validator_rejects": 3,
                 "heldout_rejects": 0, "dup_rejects": 0}
        children = [{"diag": {"d_edit": {f: 1 for f in ("species", "ability", "item", "nature", "moves", "stat_points", "total")}}}]
        out = E.summarize_edit_diagnostics(children, stats)
        self.assertAlmostEqual(out["pre_gate_validator_legality"], 1.0 - 3 / 30)


class RandomStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = ULM.RegMBLegalTables()

    def test_random_start_is_deterministic_distinct_and_legal(self) -> None:
        import showdown_validator as SV
        val = SV.Validator()
        try:
            teams, pastes = E.random_start_teams(self.tables, val, 20, 447)
        finally:
            val.close()
        _, pastes2 = E.random_start_teams(self.tables, None, 20, 447)
        self.assertEqual(pastes, pastes2)
        self.assertEqual(len(set(pastes)), 20)
        self.assertTrue(all(len(t) == 6 for t in teams))
        self.assertTrue(all(len({ULM.norm(s["species"]) for s in t}) == 6 for t in teams))
        self.assertNotEqual(pastes, E.random_start_teams(self.tables, None, 20, 448)[1])

    def test_with_start_replaces_teams_and_recalibrates(self) -> None:
        teams, pastes = E.random_start_teams(self.tables, None, 30, 1)
        pilot = {"teams": [], "pastes": [], "pilot_hashes": {"x"}, "known_lineups": {("a",)}, "top50": {}}
        start = E.with_start(pilot, self.tables, teams, pastes, [0.1] * 30, [float(i) for i in range(30)])
        self.assertEqual(start["start"], "random")
        self.assertEqual(len(start["teams"]), 30)
        self.assertIn("x", start["pilot_hashes"])
        self.assertEqual(len(start["pilot_hashes"]), 31)
        self.assertEqual(len(start["edges"]["ratio"]), E.GRID_SIZE - 1)

    def test_suffix_marks_random_start_and_leaves_pilot_names_alone(self) -> None:
        self.assertEqual(E.run_suffix("sobol", "mean_speed", start="random"), "sobol_mean_speed_randomstart")
        self.assertEqual(E.run_suffix("sobol", "mean_speed", start="pilot"), "sobol_mean_speed")

    def test_shared_policy_id_includes_runner_search_options(self) -> None:
        import tempfile
        import matchup_db as MDB
        import rust_matchup_runner as R
        prov = {k: k * 32 for k in ("engine", "dex", "spreads", "agent", "runtime")}
        with tempfile.TemporaryDirectory() as td:
            con = MDB.connect(Path(td) / "t.sqlite")
            try:
                runner = R.RustMatchupRunner(play=lambda *a: None, prov=prov, evidence=Path(td) / "ev")
                self.assertIsNone(E.shared_policy_id(con, runner))
                pid = runner.register(con)
                self.assertEqual(E.shared_policy_id(con, runner), pid)
                legacy = R.RustMatchupRunner(
                    iterations=30000, preview_leads_first=False, lazy_expand=False,
                    play=lambda *a: None, prov=prov, evidence=Path(td) / "ev2",
                )
                self.assertIsNone(E.shared_policy_id(con, legacy))
            finally:
                con.close()


if __name__ == "__main__":
    unittest.main()
