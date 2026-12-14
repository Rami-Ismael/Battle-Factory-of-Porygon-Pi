"""Run: python scripts/test_foul_play_label_pilot.py   (no battles, no laptop data; CI runs it).

The issue #447 pilot (src/foul_play_label_pilot.py) on a small fake matchup database, with the Rust runner's node
processes replaced by a fake. Each test fails on one planted bug: a meta, held-out or VGCPastes pool team drawn as a
pilot team, a redraw that changes the saved teams, halves read from the wrong side of a cell, a failed game counted
as a half, an ICC that does not separate decisive pairs from coin flips, or a behaviour-cloning lookup that picks
the Rust policy because it carries the shuffled-slot tag too.

The issue #653 search flags (ticket T4): each reaches the runner in `smoke` and the battle subcommands, defaults keep
today's policy row, and --battle-seed moves only the battles' seed.

The issue #653 `compare` subcommand: its statistics against hand-computed values, and end to end on tiny label sets in
temporary databases, which it must leave byte for byte unchanged."""
import hashlib
import inspect
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import foul_play_label_pilot as P
import heldout as H
import matchup_db as M
import rust_matchup_runner as R

PROV = {k: k * 32 for k in ("engine", "dex", "spreads", "agent", "runtime")}
STATS = {"decisions": 9, "iterations": 270000, "fallbacks": 0, "failedSamples": 0}


def paste(name):
    return "\n\n".join(f"{name}{i} @ Item\nAbility: A\n- Move" for i in range(6)) + "\n"


class StrengthPlay:
    """Fake node processes: the team with the higher strength wins, except a seeded coin flip on `noise` of games."""
    def __init__(self, strength, noise=0.3, error_ids=()):
        self.strength, self.noise, self.error_ids, self.games = strength, noise, set(error_ids), []

    def __call__(self, games, spec, on_done):
        for g in games:
            self.games.append(g)
            if g["id"] in self.error_ids:
                on_done(g, None, "RustRunnerError: poke-engine-doubles exited with code 1"); continue
            u = int(hashlib.sha256(g["id"].encode()).hexdigest()[:8], 16) / 2 ** 32
            p1_strong = self.strength[g["p1_team"]] >= self.strength[g["p2_team"]]
            p1_wins = p1_strong if u >= self.noise else u < self.noise / 2
            on_done(g, {"winner": "p1" if p1_wins else "p2", "turns": 7, "ms": 250, "stats": {"p1": STATS, "p2": STATS}}, None)


class Pilot(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.con = M.connect(Path(self.d.name) / "t.sqlite")
        for i in range(1, 9):                   # policy 8 is behaviour cloning with shuffled slots, as on the laptop
            tag = "+slots-shuffled" if i == 8 else ""
            M.get_policy(self.con, f"bc_100.zip:{i}{tag}", f"bc_100.zip:{i}{tag}", "showdown:unknown")
        with self.con:
            def team(n, origin="search:test"):
                return self.con.execute("INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, "
                                        "grid_hash, legal) VALUES ('f', ?, ?, ?, ?, ?, ?, 1)",
                                        (n, paste(n), n, n, origin, f"grid-{n}")).lastrowid
            self.meta = [team(f"m{i}", "vgcpastes") for i in range(4)]
            self.teams = [team(f"t{i}") for i in range(12)]
            self.pool_team, self.held_team, self.short_team = team("pool", "vgcpastes"), team("held"), team("short")
        self.held = mock.patch.object(H, "identities", lambda: frozenset({"grid-held"}))
        self.held.start()
        rows = [*self.teams, self.pool_team, self.held_team]
        M.record(self.con, 8, [(r, c, 1, 0, 0) for r in rows for c in self.meta])
        M.record(self.con, 8, [(self.short_team, c, 0, 1, 0) for c in self.meta[:3]])     # misses one meta team
        self.strength = {t: i for i, t in enumerate(self.meta + self.teams)}

    def tearDown(self):
        self.held.stop(); self.con.close(); self.d.cleanup()

    def runner(self, play):
        return R.RustMatchupRunner(play=play, prov=PROV, evidence=Path(self.d.name) / "evidence")

    def test_eligible_leaves_out_meta_held_out_pool_and_uncovered_teams(self):
        got = P.eligible(self.con, self.meta, H.team_ids(self.con))
        self.assertEqual(got, sorted(self.teams))

    def test_draw_is_fixed_by_the_seed_and_saved_draw_is_reused(self):
        pool = P.eligible(self.con, self.meta, H.team_ids(self.con))
        self.assertEqual(P.draw(pool, 5, 1), P.draw(list(reversed(pool)), 5, 1))
        self.assertNotEqual(P.draw(pool, 5, 1), P.draw(pool, 5, 2))
        split = (self.meta[:3], self.meta[3:])
        out = Path(self.d.name) / "out"
        with mock.patch.object(P, "meta_split", lambda con: split):
            first = P.sample(self.con, out, n=5, seed=1)
            with self.con: self.con.execute("DELETE FROM cell WHERE lo=? OR hi=?", (first["team_ids"][0],) * 2)
            again = P.sample(self.con, out, n=5, seed=1)           # the pool changed; the saved teams do not
            self.assertEqual(first["team_ids"], again["team_ids"])
            with self.assertRaises(ValueError): P.sample(self.con, out, n=5, seed=2)

    def test_extended_draw_holds_only_the_teams_the_smaller_draw_lacks(self):
        split = (self.meta[:3], self.meta[3:])
        root = Path(self.d.name)
        with mock.patch.object(P, "meta_split", lambda con: split):
            small = P.sample(self.con, root / "small", n=3, seed=1)
            big = P.sample(self.con, root / "big", n=6, seed=1, extends=root / "small" / "pilot_teams.json")
            pool = P.eligible(self.con, self.meta, H.team_ids(self.con))
            self.assertEqual(sorted(small["team_ids"] + big["team_ids"]), P.draw(pool, 6, 1))
            self.assertFalse(set(small["team_ids"]) & set(big["team_ids"]))
            with self.assertRaises(ValueError):                    # another seed's draw does not contain it
                P.sample(self.con, root / "other", n=6, seed=2, extends=root / "small" / "pilot_teams.json")

    def test_first_two_reads_the_row_side_and_skips_failed_games(self):
        games = {(3, 9): {0: 1.0, 2: 0.0, 3: 0.5}}                # game 1 failed
        self.assertEqual(P.first_two(games, 3, 9), (1.0, 0.0))
        self.assertEqual(P.first_two(games, 9, 3), (0.0, 1.0))
        self.assertIsNone(P.first_two({(3, 9): {0: 1.0}}, 3, 9))

    def test_split_half_is_one_for_identical_halves_and_low_for_coin_flips(self):
        same = {t: (t / 10, t / 10) for t in range(10)}
        r = P.split_half(same, boot=50)
        self.assertAlmostEqual(r["r"], 1.0); self.assertAlmostEqual(r["spearman_brown"], 1.0)
        import random
        rng = random.Random(0)
        flips = {t: (rng.random(), rng.random()) for t in range(400)}
        self.assertLess(abs(P.split_half(flips, boot=50)["r"]), 0.15)

    def test_icc_separates_decisive_pairs_from_coin_flips(self):
        decisive = {(i, i + 100): (8, 0, 0) if i % 2 else (0, 8, 0) for i in range(40)}
        coin = {(i, i + 100): (4, 4, 0) for i in range(40)}
        self.assertGreater(P.matchup_icc(decisive)["icc"], 0.95)
        self.assertEqual(P.matchup_icc(coin)["icc"], 0.0)

    def test_battles_and_report_end_to_end(self):
        play = StrengthPlay(self.strength, error_ids={f"{min(self.teams[0], self.meta[0])}-{max(self.teams[0], self.meta[0])}-1"})
        runner = self.runner(play)
        runner.allow_errors = True
        pid = runner.register(self.con)
        self.assertNotEqual(pid, 8)
        P.battle_meta(self.con, runner, self.meta, pid)
        saved = {"team_ids": self.teams[:6], "training_opponents": self.meta[:3], "validation_opponents": self.meta[3:]}
        P.battle_pilot(self.con, runner, saved["team_ids"], self.meta, pid, chunk=4, log=lambda m: None)
        P.battle_pilot(self.con, runner, saved["team_ids"], self.meta, pid, chunk=4, log=lambda m: None)   # tops up the failed game
        self.assertTrue(all(M.battles_done(self.con, pid, t, m) == 2 for t in saved["team_ids"] for m in self.meta))
        self.assertTrue(all(M.battles_done(self.con, 8, t, m) == 1 for t in saved["team_ids"] for m in self.meta))
        M.record(self.con, 8, [(t, m, 0, 1, 0) for t in saved["team_ids"] for m in self.meta])   # the top-up's second battle
        r = P.report_pilot(self.con, pid, saved)
        self.assertEqual((r["teams_with_2_in_all_49"], r["held_out_cells"], r["cells_where_evidence_differs_from_db"]), (6, 0, 0))
        fp = r["halves"]["foul_play"]
        self.assertEqual(len(fp), 6)
        self.assertEqual(r["split_half"]["behaviour_cloning"]["teams"], 6)
        self.assertGreater(r["label"]["foul_play"]["mean"], 0.5)   # pilot teams are stronger than every meta team
        m = P.report_meta(self.con, pid, self.meta)
        self.assertEqual((m["pairs_expected"], m["pairs_short_of_8"], m["foul_play"]["battles"]), (6, 0, 48))
        self.assertIn("Matchup ICC", P.meta_markdown(m)); self.assertIn("Split-half r", P.pilot_markdown(r))

    def test_behaviour_cloning_lookups_skip_the_rust_policy(self):
        R.get_rust_policy(self.con, prov=PROV)
        ids = [p for (p,) in self.con.execute("SELECT policy_id FROM policy WHERE row_policy LIKE '%+slots-shuffled' "
                                              "AND row_policy NOT LIKE 'rust%'")]
        self.assertEqual(ids, [8])
        if not Path("/tmp/vgc-pilot/data/pokedex.json").exists():
            self.skipTest("lossdata65 needs the /tmp/vgc-pilot runtime")
        import lossdata65 as L65
        self.assertEqual(L65.shuffled_policy(self.con), 8)


LEGACY_30K_SPEC = {"policy": "rust_foulplay_det", "samples": 1, "ms": 1000, "previewMs": 1000, "iterations": 30000}
DEFAULT_SPEC = {
    "policy": "rust_foulplay_det",
    "samples": 1,
    "ms": 1000,
    "previewMs": 1000,
    "iterations": 10000,
    "previewLeadsFirst": True,
    "previewLeadIters": 2500,
    "previewBackIters": 500,
    "lazyExpand": True,
}
JOB_SCRIPT_ARMS = {                     # the #653 / #710 re-label arms, flag for flag
    "fp_det_30k": ["--iterations", "30000", "--no-preview-leads-first", "--no-lazy-expand"],
    "fp_det_10k": ["--iterations", "10000", "--preview-iterations", "30000", "--no-lazy-expand"],
    "fp_det_leadsfirst": ["--iterations", "30000", "--preview-leads-first", "--preview-lead-iters", "2500",
                          "--preview-back-iters", "500", "--no-lazy-expand"],
    "fp_det_preview10k": ["--iterations", "30000", "--preview-iterations", "10000", "--no-lazy-expand"],
    "fp_det_lazy": ["--iterations", "30000", "--no-preview-leads-first", "--lazy-expand"],
    "fp_det_10k_leadsfirst_lazy": [],
}
JOB_SCRIPT_SPECS = {
    "fp_det_30k": LEGACY_30K_SPEC,
    "fp_det_10k": {**LEGACY_30K_SPEC, "iterations": 10000, "previewIterations": 30000},
    "fp_det_leadsfirst": {**LEGACY_30K_SPEC, "previewLeadsFirst": True, "previewLeadIters": 2500, "previewBackIters": 500},
    "fp_det_preview10k": {**LEGACY_30K_SPEC, "previewIterations": 10000},
    "fp_det_lazy": {**LEGACY_30K_SPEC, "lazyExpand": True},
    "fp_det_10k_leadsfirst_lazy": DEFAULT_SPEC,
}


class SearchOptions(unittest.TestCase):
    """Issue #653 ticket T4: the search flags reach the Rust runner in `smoke` and the battle subcommands, and
    --battle-seed reaches only the ensure(seed=...) calls. Battles go to a fake: M.ensure is replaced, so no node
    process starts; every database is a temporary one."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = Path(self.d.name)
        self.db = self.root / "t.sqlite"
        con = M.connect(self.db)
        for i in range(1, 9):
            tag = "+slots-shuffled" if i == 8 else ""
            M.get_policy(con, f"bc_100.zip:{i}{tag}", f"bc_100.zip:{i}{tag}", "showdown:unknown")
        with con:
            def team(n, origin="search:test"):
                return con.execute("INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, "
                                   "grid_hash, legal) VALUES ('f', ?, ?, ?, ?, ?, ?, 1)",
                                   (n, paste(n), n, n, origin, f"grid-{n}")).lastrowid
            self.meta = [team(f"m{i}", "vgcpastes") for i in range(4)]
            self.teams = [team(f"t{i}") for i in range(8)]
        M.record(con, 8, [(r, c, 1, 0, 0) for r in self.teams for c in self.meta])
        con.close()
        self.runners, self.ensure_calls = [], []
        test = self

        class RecordingRunner(R.RustMatchupRunner):
            def __init__(self, *args, **kwargs):
                test.runners.append(self)
                super().__init__(*args, play=lambda games, spec, on_done: None, prov=PROV, **kwargs)

        def fake_ensure(con, policy_id, rows, cols, per_cell, seed=None, runner=None, note=None, evaluation=False):
            self.ensure_calls.append({"policy_id": policy_id, "seed": seed, "spec": runner and runner.spec()})
            if runner is not None: runner.last = {"errors": 0, "fallbacks": 0}
            return len(rows) * len(cols) * per_cell if rows is not cols else 6

        # an agent source that reads lazyExpand, as foul_play_doubles.cjs will once PR #660 merges
        self.agent_source = self.root / "agent_with_lazy_expand.cjs"
        self.agent_source.write_text("...(this.lazyExpand ? {lazyExpand: true} : {}),\n")
        self.patches = [mock.patch.object(R, "RustMatchupRunner", RecordingRunner),
                        mock.patch.object(R, "AGENT_SOURCE", self.agent_source),
                        mock.patch.object(M, "ensure", fake_ensure),
                        mock.patch.object(P, "meta_split", lambda con: (self.meta[:3], self.meta[3:])),
                        mock.patch.object(H, "identities", lambda: frozenset())]
        for p in self.patches: p.start()

    def tearDown(self):
        for p in reversed(self.patches): p.stop()
        self.d.cleanup()

    def run_main(self, command, *flags, out="out"):
        argv = ["--db", str(self.db), "--out", str(self.root / out), "--workers", "2", "--n", "4", *flags, command]
        with mock.patch("builtins.print"):
            P.main(argv)

    def test_default_runner_uses_verified_fast_stack(self):
        runner = P.rust_runner()
        self.assertEqual(runner.spec(), DEFAULT_SPEC)
        self.assertEqual((runner.workers, runner.samples, runner.iterations), (8, 1, 10000))
        expected_row = R.policy_strings("rust_foulplay_det", 10000, 1, PROV,
                                        preview_leads_first=True, lazy_expand=True)[0]
        self.assertEqual(R.policy_strings("rust_foulplay_det", runner.iterations, runner.samples, PROV,
                                          **runner.search)[0], expected_row)

    def test_default_flags_use_verified_fast_runner_row_and_seed(self):
        self.run_main("smoke")
        self.run_main("battle-pilot")
        self.assertEqual([r.spec() for r in self.runners], [DEFAULT_SPEC, DEFAULT_SPEC])
        self.assertEqual([r.workers for r in self.runners], [2, 2])
        self.assertEqual([call["seed"] for call in self.ensure_calls], [447, 447])
        con = sqlite3.connect(self.db)
        pid = int((self.root / "out" / "policy_id").read_text())
        row = con.execute("SELECT row_policy FROM policy WHERE policy_id=?", (pid,)).fetchone()[0]
        con.close()
        self.assertEqual(row, R.policy_strings("rust_foulplay_det", 10000, 1, PROV,
                                               preview_leads_first=True, lazy_expand=True)[0])

    def test_each_job_script_arm_reaches_the_runner_in_smoke_and_battles(self):
        rows = set()
        for name, flags in JOB_SCRIPT_ARMS.items():
            with self.subTest(arm=name):
                self.runners.clear(); self.ensure_calls.clear()
                for command in ("smoke", "battle-meta", "battle-pilot"):
                    self.run_main(command, "--battle-seed", "20261209", *flags, out=name)
                self.assertEqual([r.spec() for r in self.runners], [JOB_SCRIPT_SPECS[name]] * 3)
                self.assertEqual([call["spec"] for call in self.ensure_calls], [JOB_SCRIPT_SPECS[name]] * 3)
                self.assertEqual([call["seed"] for call in self.ensure_calls], [20261209] * 3)
                con = sqlite3.connect(self.db)
                pid = int((self.root / name / "policy_id").read_text())
                rows.add(con.execute("SELECT row_policy FROM policy WHERE policy_id=?", (pid,)).fetchone()[0])
                con.close()
        self.assertEqual(len(rows), len(JOB_SCRIPT_ARMS))       # one policy row per arm; the 30k arm's is today's
        self.assertIn(R.policy_strings("rust_foulplay_det", 30000, 1, PROV)[0], rows)

    def test_battle_seed_leaves_the_team_draw_and_bootstrap_on_447(self):
        self.run_main("battle-pilot", "--battle-seed", "20261209")
        self.assertEqual([call["seed"] for call in self.ensure_calls], [20261209])
        saved = json.loads((self.root / "out" / "pilot_teams.json").read_text())
        self.assertEqual(saved["seed"], 447)
        self.assertEqual(saved["team_ids"], P.draw(self.teams, 4, 447))
        self.assertEqual(P.SEED, 447)
        self.assertEqual(inspect.signature(P.split_half).parameters["seed"].default, 447)

    def test_bad_combination_fails_before_any_battle_or_database_write(self):
        bad = [["--preview-iterations", "10000", "--preview-leads-first"],
               ["--no-preview-leads-first", "--preview-lead-iters", "2500"],
               ["--preview-leads-first", "--preview-back-iters", "0"]]
        for flags in bad:
            for command in ("smoke", "battle-pilot"):
                with self.subTest(flags=flags, command=command):
                    with mock.patch.object(M, "connect", side_effect=AssertionError("connected before the check")):
                        with self.assertRaises(ValueError):
                            self.run_main(command, *flags)
        self.assertEqual(self.ensure_calls, [])

    def test_lazy_expand_with_an_agent_that_ignores_it_fails_before_the_database_is_opened(self):
        self.agent_source.write_text("const request = {ms, iterations: this.iterations, seed};\n")
        for command in ("smoke", "battle-meta", "battle-pilot", "policy"):
            with self.subTest(command=command):
                with mock.patch.object(M, "connect", side_effect=AssertionError("connected before the check")):
                    with self.assertRaisesRegex(ValueError, "lazyExpand"):
                        self.run_main(command, "--lazy-expand")
        self.assertEqual((self.runners, self.ensure_calls), ([], []))


class CompareStatistics(unittest.TestCase):
    """The issue #653 label comparison's statistics on hand-computed arrays: no databases, no files."""

    def test_average_ranks_share_ties_row_by_row(self):
        self.assertEqual(P.average_ranks([10, 20, 20, 30]).tolist(), [1, 2.5, 2.5, 4])
        self.assertEqual(P.average_ranks([[3, 1, 2], [5, 5, 5]]).tolist(), [[3, 1, 2], [2, 2, 2]])

    def test_correlations_by_hand(self):
        # deviations (-1.5, -0.5, 0.5, 1.5) and (-1.5, 0.5, -0.5, 1.5): 4 / sqrt(5 * 5) = 0.8
        self.assertAlmostEqual(float(P.correlation_rows([1, 2, 3, 4], [1, 3, 2, 4])), 0.8)
        self.assertAlmostEqual(float(P.spearman_rows([1, 2, 3, 40], [1, 4, 9, 16])), 1.0)   # monotone, not linear
        self.assertTrue(np.isnan(P.correlation_rows([0.5, 0.5, 0.5], [0.1, 0.2, 0.3])))    # no spread: undefined
        rows = P.correlation_rows([[1, 2, 3, 4], [1, 2, 3, 4]], [[1, 3, 2, 4], [4, 3, 2, 1]])
        self.assertEqual([round(float(r), 6) for r in rows], [0.8, -1.0])

    def test_elite_cut_crossings_count_a_label_of_exactly_one_half_as_elite(self):
        # sides at 0.500: (below, at, above, below) against (at, at, below, below): teams 0 and 2 cross
        self.assertEqual(int(P.elite_cut_crossings_rows([0.4, 0.5, 0.6, 0.49], [0.5, 0.5, 0.4, 0.3])), 2)

    def test_top_overlap_breaks_ties_by_lower_team_id(self):
        self.assertEqual(int(P.top_overlap_rows([.9, .8, .7, .1], [.1, .8, .7, .9], [1, 2, 3, 4], top=2)), 1)
        # three-way tie at 0.5: team ids 1 and 2 (positions 1 and 2) make the top 2, team 3 does not
        self.assertEqual(int(P.top_overlap_rows([.5, .5, .5, .1], [.1, .9, .8, .2], [3, 1, 2, 4], top=2)), 2)
        self.assertEqual(int(P.top_overlap_rows([.5, .5, .5, .1], [.9, .1, .8, .2], [3, 1, 2, 4], top=2)), 1)

    def test_reliability_and_noise_corrected_correlation(self):
        self.assertAlmostEqual(float(P.spearman_brown(0.6)), 0.75)
        self.assertAlmostEqual(float(P.noise_corrected(0.5, 0.75, 0.75)), 0.5 / 0.75)
        self.assertTrue(np.isnan(P.noise_corrected(0.5, -0.2, 0.75)))
        halves = np.array([[0.1, 0.2], [0.4, 0.3], [0.6, 0.7], [0.9, 0.8]])
        r = float(P.correlation_rows(halves[:, 0], halves[:, 1]))
        self.assertAlmostEqual(float(P.reliability_rows(halves)), 2 * r / (1 + r))

    def test_agreement_statistics_by_hand(self):
        reference = np.array([0.2, 0.4, 0.6, 0.8])
        floor = reference.copy()
        arm = np.array([0.2, 0.4, 0.8, 0.6])               # two upper teams swap places
        same = np.stack([reference, reference], axis=1)    # identical halves: reliability 1
        s = P.agreement_statistics(arm, floor, reference, np.stack([arm, arm], axis=1), same, same,
                                   tie_break=np.arange(4), top=2)
        self.assertAlmostEqual(float(s["pearson_arm_reference"]), 0.8)   # 0.16 / sqrt(0.2 * 0.2)
        self.assertAlmostEqual(float(s["pearson_gap"]), -0.2)
        self.assertAlmostEqual(float(s["spearman_gap"]), -0.2)           # 1 - 6 * 2 / (4 * 15) = 0.8
        self.assertAlmostEqual(float(s["mean_shift"]), 0.0)
        self.assertAlmostEqual(float(s["mean_absolute_difference_gap"]), 0.1)
        self.assertEqual(int(s["elite_cut_crossings_gap"]), 0)
        self.assertEqual(int(s["top_overlap_gap"]), 0)
        self.assertAlmostEqual(float(s["noise_corrected_correlation"]), 0.8)
        self.assertAlmostEqual(float(s["correlation_with_floor"]), 0.8)
        self.assertAlmostEqual(float(s["mean_absolute_difference_from_floor"]), 0.1)
        f = P.floor_statistics(floor + 0.02, reference, same, same)
        self.assertAlmostEqual(float(f["mean_floor_minus_reference"]), 0.02)
        self.assertAlmostEqual(float(f["noise_corrected_correlation"]), 1.0)

    def test_interval_is_the_2_5th_to_97_5th_percentile_and_skips_undefined_draws(self):
        values = np.random.default_rng(0).permutation(2000).astype(float)
        self.assertEqual(P.interval(values), [50.0, 1949.0])
        self.assertEqual(P.interval(np.append(values, [np.nan] * 7)), [50.0, 1949.0])
        self.assertIsNone(P.interval([np.nan, np.nan]))

    def test_bootstrap_is_paired_across_arms(self):
        rng = np.random.default_rng(1)
        reference = rng.random(60); floor = np.clip(reference + rng.normal(0, 0.1, 60), 0, 1)
        halves = np.stack([floor, floor], axis=1)
        draws = P.bootstrap_indices(60, 300, 7)
        self.assertTrue(np.array_equal(draws, P.bootstrap_indices(60, 300, 7)))   # the seed fixes the draws
        stats = P.bootstrap_statistics(floor.copy(), floor, reference, halves, halves, halves, np.arange(60), draws)
        self.assertEqual(stats["pearson_gap"]["ci95"], [0.0, 0.0])   # same teams for arm and floor in every draw
        self.assertEqual(stats["mean_shift"]["ci95"], [0.0, 0.0])

    def test_verdict_rule(self):
        cases = [([-0.02, 0.01], [-0.005, 0.008], "matches"),
                 ([-0.03, 0.0], [-0.010, 0.010], "matches"),                  # the bounds are inclusive
                 ([-0.06, -0.031], [-0.005, 0.005], "labels differ"),
                 ([-0.01, 0.01], [0.011, 0.02], "labels differ"),
                 ([-0.01, 0.01], [-0.03, -0.011], "labels differ"),
                 ([-0.04, 0.0], [-0.005, 0.005], "inconclusive"),
                 ([-0.01, 0.01], [0.005, 0.015], "inconclusive")]
        for gap, shift, want in cases:
            self.assertEqual(P.verdict(gap, shift), want, (gap, shift))

    def test_floor_check_rule(self):
        self.assertTrue(P.floor_is_void([0.95, 0.969], [-0.005, 0.005]))    # upper bound below 0.97
        self.assertTrue(P.floor_is_void([0.90, 0.99], [0.011, 0.02]))       # mean wholly above +0.010
        self.assertTrue(P.floor_is_void([0.90, 0.99], [-0.02, -0.0101]))    # mean wholly below -0.010
        self.assertFalse(P.floor_is_void([0.90, 0.97], [-0.02, 0.0]))
        self.assertTrue(P.elite_cut_flag([1, 4])); self.assertFalse(P.elite_cut_flag([0, 4]))


def coin(*key):
    return int(hashlib.sha256(":".join(map(str, key)).encode()).hexdigest()[:8], 16) / 2 ** 32


def relabel_score(team_index, teams, opponent, game, seed):
    """The row team's score in one game: stronger teams (higher index) win more; about 1 game in 20 ties."""
    u = coin(seed, team_index, opponent, game)
    if u > 0.95: return 0.5
    return 1.0 if u < 0.95 * (team_index + 1) / (teams + 1) else 0.0


class Compare(unittest.TestCase):
    """`compare` end to end on tiny label sets: 40 teams, 4 training and 2 validation opponents, 2 battles per
    cell, each set in its own database with its own evidence folder."""
    TEAMS, TRAINING, VALIDATION = 40, 4, 2

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = Path(self.d.name)

    def tearDown(self):
        self.d.cleanup()

    def label_set(self, name, score=None, drop_cell=False, extra_battle=False):
        """Write a database and its evidence folder; returns 'DB:POLICY'. score(team index, opponent index, game)."""
        score = score or (lambda t, o, g: relabel_score(t, self.TEAMS, o, g, 0))
        db, evidence = self.root / f"{name}.sqlite", self.root / f"{name}-evidence"
        evidence.mkdir()
        con = M.connect(db)
        M.get_policy(con, "bc_100.zip:1", "bc_100.zip:1", "showdown:unknown")     # the label set is not policy 1
        pid = M.get_policy(con, f"rust_test:{name}", f"rust_test:{name}", "rust:test")
        with con:
            def team(n):
                return con.execute("INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, "
                                   "grid_hash, legal) VALUES ('f', ?, ?, ?, ?, 'search:test', ?, 1)",
                                   (n, paste(n), n, n, f"grid-{n}")).lastrowid
            opponents = [team(f"m{i}") for i in range(self.TRAINING + self.VALIDATION)]
            teams = [team(f"t{i}") for i in range(self.TEAMS)]
        rows, lines = [], []
        for t_index, t in enumerate(teams):
            for o_index, o in enumerate(opponents):
                if drop_cell and (t_index, o_index) == (3, 1): continue
                for g in range(3 if extra_battle and (t_index, o_index) == (5, 0) else 2):
                    s = score(t_index, o_index, g)
                    rows.append((t, o, int(s == 1.0), int(s == 0.0), int(s == 0.5)))
                    lo, hi = min(t, o), max(t, o)
                    lo_score = s if t == lo else 1 - s
                    p1, p2 = (lo, hi) if g % 2 == 0 else (hi, lo)
                    winner = None if s == 0.5 else ("p1" if (lo_score == 1.0) == (p1 == lo) else "p2")
                    lines.append(json.dumps({"id": f"{lo}-{hi}-{g}", "lo": lo, "hi": hi, "game": g, "p1_team": p1,
                                             "p2_team": p2, "seed": 1, "winner": winner, "turns": 5 + g,
                                             "seconds": 0.25}))
        M.record(con, pid, rows, note=f"test; rust_test battles={len(rows)} evidence={evidence}")
        con.close()
        (evidence / "battles.jsonl").write_text("\n".join(lines) + "\n")
        self.opponents, self.teams = opponents, teams
        return f"{db}:{pid}"

    def lifted(self, t, o, g):
        """A relabel whose game 0 turns about 6 losses in 10 into wins: labels rise for every team, spread kept."""
        s = relabel_score(t, self.TEAMS, o, g, 0)
        return 1.0 if g == 0 and s == 0.0 and coin("lift", t, o) < 0.6 else s

    def teams_file(self):
        path = self.root / "pilot_teams.json"
        path.write_text(json.dumps({"team_ids": self.teams, "training_opponents": self.opponents[:self.TRAINING],
                                    "validation_opponents": self.opponents[self.TRAINING:]}))
        return str(path)

    def run_compare(self, reference, floor, *extra):
        out = self.root / "compare.json"
        argv = ["compare", "--reference", reference, "--floor", floor, *extra, "--teams", self.teams_file(),
                "--boot", "200", "--boot-seed", "20261209", "--out", str(out)]
        with mock.patch.object(M, "connect", side_effect=AssertionError("compare must not call matchup_db.connect")):
            P.main(argv)
        return json.loads(out.read_text())

    def fingerprints(self):
        return {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
                for p in sorted(self.root.glob("*.sqlite"))}

    def test_matching_and_differing_arms_get_their_verdicts_and_no_database_changes(self):
        reference = self.label_set("reference")
        floor = self.label_set("floor")                                    # a re-label that changes nothing
        same = self.label_set("same")
        better = self.label_set("better", self.lifted)
        before = self.fingerprints()
        out = self.run_compare(reference, floor, "--arm", f"fp_det_same={same}", "--arm", f"fp_det_better={better}")
        self.assertEqual(before, self.fingerprints())                      # read-only: bytes and mtimes unchanged
        for path in self.root.glob("*.sqlite"):
            con = P.open_read_only(path)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM policy").fetchone()[0], 2)
            self.assertIsNone(con.execute("SELECT name FROM sqlite_master WHERE name='rust_next_game'").fetchone())
            con.close()
        self.assertFalse(out["floor_check"]["void"])
        self.assertEqual(set(out["arms"]), {"fp_det_same", "fp_det_better"})
        same_arm, better_arm = out["arms"]["fp_det_same"], out["arms"]["fp_det_better"]
        self.assertEqual(same_arm["verdict"], "matches")
        self.assertEqual(better_arm["verdict"], "labels differ")
        training = better_arm["opponent_sets"]["training_opponents"]
        self.assertEqual(training["opponents"], self.TRAINING)
        self.assertGreater(training["mean_shift"]["ci95"][0], 0.010)       # losses turned into wins
        self.assertEqual(same_arm["opponent_sets"]["all_opponents"]["pearson_gap"]["ci95"], [0.0, 0.0])
        self.assertEqual(set(same_arm["opponent_sets"]), {"training_opponents", "all_opponents", "validation_opponents"})
        self.assertEqual(len(training["biggest_gainers_against_reference"]), 3)
        sets = out["label_sets"]
        self.assertEqual((sets["reference"]["teams"], sets["reference"]["cells"]), (self.TEAMS, self.TEAMS * 6))
        self.assertEqual(sets["reference"]["cells_where_evidence_differs_from_database"], 0)
        self.assertAlmostEqual(sets["reference"]["turns_per_battle"]["mean"], 5.5)

    def test_floor_only_writes_the_check_and_exits_1_when_void(self):
        reference = self.label_set("reference")
        fine = self.label_set("fine")
        out = self.run_compare(reference, fine, "--floor-only")            # returns: exit code 0
        self.assertFalse(out["floor_check"]["void"]); self.assertNotIn("arms", out)
        shifted = self.label_set("shifted", self.lifted)
        with self.assertRaises(SystemExit) as raised:
            self.run_compare(reference, shifted, "--floor-only")
        self.assertEqual(raised.exception.code, 1)
        out = json.loads((self.root / "compare.json").read_text())
        self.assertTrue(out["floor_check"]["void"])
        self.assertGreater(out["floor_check"]["mean_floor_minus_reference"]["ci95"][0], 0.010)

    def test_void_floor_stops_before_reading_the_arms(self):
        reference = self.label_set("reference")
        shifted = self.label_set("shifted", self.lifted)
        same = self.label_set("same")
        with self.assertRaises(SystemExit) as raised:
            self.run_compare(reference, shifted, "--arm", f"fp_det_same={same}")
        self.assertEqual(raised.exception.code, 1)
        out = json.loads((self.root / "compare.json").read_text())
        self.assertTrue(out["floor_check"]["void"]); self.assertNotIn("arms", out)

    def test_incomplete_label_sets_are_refused(self):
        reference = self.label_set("reference")
        floor = self.label_set("floor")
        for name, kwargs, found in (("missing", {"drop_cell": True}, 0), ("extra", {"extra_battle": True}, 3)):
            arm = self.label_set(name, **kwargs)
            with self.assertRaisesRegex(ValueError, rf"each cell needs exactly 2 battles; 1 of 240 cells do not "
                                                    rf"\(first: team \d+ against opponent \d+ has {found} battles\)"):
                self.run_compare(reference, floor, "--arm", f"fp_det_{name}={arm}")

    def test_comparison_only_arm_is_measured_without_an_adoption_verdict(self):
        reference, floor = self.label_set("reference"), self.label_set("floor")
        same, preview = self.label_set("same"), self.label_set("preview")
        out = self.run_compare(reference, floor, "--arm", f"fp_det_same={same}", "--arm",
                               f"fp_det_preview10k={preview}", "--comparison-only", "fp_det_preview10k")
        judged, measured = out["arms"]["fp_det_same"], out["arms"]["fp_det_preview10k"]
        self.assertEqual((judged["verdict"], judged["eligible_for_adoption_verdict"]), ("matches", True))
        self.assertNotIn("rule_outcome_for_comparison_only", judged)
        self.assertNotIn("verdict", measured)
        self.assertEqual((measured["rule_outcome_for_comparison_only"], measured["eligible_for_adoption_verdict"]),
                         ("matches", False))
        self.assertIn("pearson_gap", measured["opponent_sets"]["training_opponents"])
        # without the flag no arm is comparison-only, whatever its name
        out = self.run_compare(reference, floor, "--arm", f"fp_det_preview10k={preview}")
        self.assertEqual(out["arms"]["fp_det_preview10k"]["verdict"], "matches")

    def test_comparison_only_must_name_an_arm(self):
        reference, floor, same = self.label_set("reference"), self.label_set("floor"), self.label_set("same")
        with self.assertRaisesRegex(ValueError, "--comparison-only fp_det_typo is not an --arm"):
            self.run_compare(reference, floor, "--arm", f"fp_det_same={same}", "--comparison-only", "fp_det_typo")

    def test_open_read_only_refuses_writes_and_missing_files(self):
        db = self.label_set("reference").rsplit(":", 1)[0]
        con = P.open_read_only(db)
        with self.assertRaises(sqlite3.OperationalError):
            con.execute("INSERT INTO meta VALUES ('k', 'v')")
        con.close()
        with self.assertRaises(FileNotFoundError):
            P.open_read_only(self.root / "absent.sqlite")
        self.assertFalse((self.root / "absent.sqlite").exists())

    def test_label_source_parsing(self):
        self.assertEqual(P.parse_label_source("/a/b:c.sqlite:11"), (Path("/a/b:c.sqlite"), 11))
        self.assertEqual(P.parse_arm("fp_det_10k=/a/x.sqlite:3"), ("fp_det_10k", Path("/a/x.sqlite"), 3))
        with self.assertRaises(ValueError): P.parse_label_source("/a/x.sqlite")
        with self.assertRaises(ValueError): P.parse_arm("/a/x.sqlite:3")


if __name__ == "__main__":
    unittest.main()
