"""Run: python scripts/test_matchup_score.py   (no battles, no laptop data; CI runs it).

matchup_db's read and scoring interface is the number every result rests on: directed cell reads,
tie-aware weighted win rates (ties = 0.5), unbiased three-outcome within-cell sample standard error,
chunked batch panel scoring, held-out contamination counts, and battle-policy verification.
Each test fails on one concrete planted bug."""
import math
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import heldout as H
import matchup_db as M


class Score(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.con = M.connect(Path(self.d.name) / "t.sqlite")
        self.pid = M.get_policy(self.con, "p", "p", "sim")
        with self.con:
            self.b, self.c, self.team = [self.con.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES ('f', ?, ?, ?, ?, 'test', ?, 1)", (name, name, name, name, f"grid-{name}")).lastrowid
                for name in "bcz"]
        # The scored team has the highest id, so it is the hi side of both cells: 6-2 against b, 5-3 against c.
        M.record(self.con, self.pid, [(self.team, self.b, 6, 2, 0), (self.team, self.c, 5, 3, 0)])

    def tearDown(self):
        self.con.close(); self.d.cleanup()

    def set_weights(self, wb, wc):
        with self.con:
            self.con.executemany("INSERT INTO team_set VALUES ('top50', ?, ?)", [(self.b, wb), (self.c, wc)])

    def score(self):
        return M.score(self.con, self.pid, self.team, "top50", held=frozenset())

    def test_the_row_team_is_credited_with_its_own_wins(self):
        self.set_weights(1, 1)
        self.assertAlmostEqual(self.score()["score"], (6 / 8 + 5 / 8) / 2)     # 0.6875; its opponents' wins give 0.3125

    def test_set_weights_count(self):
        self.set_weights(3, 1)
        self.assertAlmostEqual(self.score()["score"], (3 * 6 / 8 + 1 * 5 / 8) / 4)   # 0.71875; unweighted gives 0.6875

    def test_standard_error_is_unbiased_within_cell_sample_se(self):
        self.set_weights(1, 1)
        # For zero ties, s^2 / n = (p * (1 - p)) / (n - 1); with n = 8, denominator is 7.
        var_b = (6 / 8) * (2 / 8) / 7
        var_c = (5 / 8) * (3 / 8) / 7
        se = math.sqrt(0.5 ** 2 * var_b + 0.5 ** 2 * var_c)
        self.assertAlmostEqual(self.score()["se"], se)

        # Three-outcome sample SE with ties and uneven weights: (4,0,0) wt 1 + (2,2,0) wt 2 -> sqrt(1/27).
        records = {(1, 10): (4, 0, 0), (1, 20): (2, 2, 0)}
        res = M.score_records(records, 1, {10: 1.0, 20: 2.0}, require_complete=True)
        self.assertAlmostEqual(res["score"], (1.0 * 1.0 + 2.0 * 0.5) / 3.0)
        self.assertAlmostEqual(res["se"], (1.0 / 27.0) ** 0.5)

        # Four ties have exact mean 0.5 and zero within-cell variance (unlike binomial p(1-p)/n = 0.0625).
        tied = M.score_records({(1, 10): (0, 0, 4)}, 1, {10: 1.0}, require_complete=True)
        self.assertAlmostEqual(tied["score"], 0.5)
        self.assertAlmostEqual(tied["se"], 0.0)

        # Single-battle cell falls back to p * (1 - p).
        single = M.score_records({(1, 10): (0, 0, 1)}, 1, {10: 1.0}, require_complete=True)
        self.assertAlmostEqual(single["score"], 0.5)
        self.assertAlmostEqual(single["se"], 0.5)

    def test_ties_count_as_half_win_in_score_and_matchup_view(self):
        db_path = Path(self.d.name) / "ties.sqlite"
        con = M.connect(db_path)
        try:
            pid = M.get_policy(con, "p", "p", "sim")
            with con:
                t1, t2 = [con.execute(
                    "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                    "VALUES ('f', ?, ?, ?, ?, 'test', ?, 1)", (n, n, n, n, f"grid-{n}")).lastrowid for n in ("a", "b")]
                con.execute("INSERT INTO team_set VALUES ('top50', ?, 1)", (t2,))
            M.record(con, pid, [(t1, t2, 1, 1, 2)])
            s = M.score(con, pid, t1, "top50", held=frozenset())
            self.assertAlmostEqual(s["score"], 0.5)     # (1 + 0.5 * 2) / 4; omitting ties gives 0.25
            view_wr = con.execute("SELECT win_rate FROM matchup WHERE row_team=? AND col_team=?", (t1, t2)).fetchone()[0]
            self.assertAlmostEqual(view_wr, 0.5)
        finally:
            con.close()

        # Reconnecting upgrades a legacy matchup view that lacked 0.5 * ties.
        raw = sqlite3.connect(db_path)
        raw.executescript(
            "DROP VIEW matchup;"
            "CREATE VIEW matchup AS "
            "SELECT policy_id, lo AS row_team, hi AS col_team, lo_wins AS wins, hi_wins AS losses, ties, battles, "
            "CAST(lo_wins AS REAL) / battles AS win_rate FROM cell WHERE battles > 0;"
        )
        raw.close()
        upgraded = M.connect(db_path)
        try:
            view_wr = upgraded.execute(
                "SELECT win_rate FROM matchup WHERE row_team=? AND col_team=?", (t1, t2)
            ).fetchone()[0]
            self.assertAlmostEqual(view_wr, 0.5)
        finally:
            upgraded.close()

    def test_battle_records_chunks_past_sqlite_parameter_limit(self):
        # 1,050 teams exceeds SQLite's 999 bind-parameter limit without chunking.
        with self.con:
            extra = [self.con.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES ('f', ?, ?, ?, ?, 'test', ?, 1)", (f"k{i}", f"p{i}", f"s{i}", f"b{i}", f"g{i}")).lastrowid
                for i in range(1050)]
        M.record(self.con, self.pid, [(extra[0], self.b, 3, 1, 2), (extra[-1], self.c, 1, 2, 1)])
        records = M.battle_records(self.con, self.pid, extra, [self.b, self.c])
        self.assertEqual(records[(extra[0], self.b)], (3, 1, 2))
        self.assertEqual(records[(extra[-1], self.c)], (1, 2, 1))
        rev = M.battle_records(self.con, self.pid, [self.b, self.c], extra)
        self.assertEqual(rev[(self.b, extra[0])], (1, 3, 2))
        self.assertEqual(rev[(self.c, extra[-1])], (2, 1, 1))
        counts = M.cell_battles(self.con, self.pid, extra, [self.b, self.c])
        self.assertEqual(counts[(min(extra[0], self.b), max(extra[0], self.b))], 6)
        self.assertEqual(counts[(min(extra[-1], self.c), max(extra[-1], self.c))], 4)

    def test_cell_battles_only_requires_battles_column(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                "CREATE TABLE cell (policy_id INTEGER, lo INTEGER, hi INTEGER, battles INTEGER);"
                "INSERT INTO cell VALUES (7, 1, 10, 3), (7, 2, 10, 0), (7, 10, 20, 5), (8, 1, 10, 9);"
            )
            self.assertEqual(M.cell_battles(con, 7, [10], [1, 2, 20]), {(1, 10): 3, (10, 20): 5})
        finally:
            con.close()

    def test_score_panel_enforces_heldout_and_pooled_full_coverage(self):
        with self.con:
            held_tid = self.con.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES ('f', 'h', 'h', 'h', 'h', 'test', 'grid-h', 1)"
            ).lastrowid
            partial_tid = self.con.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES ('f', 'p', 'p', 'p', 'p', 'test', 'grid-p', 1)"
            ).lastrowid
        M.record(self.con, self.pid, [(partial_tid, self.b, 2, 0, 0), (held_tid, self.b, 1, 0, 0), (self.team, self.b, 0, 0, 2)])
        with self.assertRaises(H.HeldoutLeak):
            M.score_panel(self.con, self.pid, [held_tid], {self.b: 1.0, self.c: 1.0}, held={held_tid})
        pooled = M.score_panel(
            self.con, self.pid, None, {self.b: 1.0, self.c: 1.0},
            held={held_tid}, require_complete=True, pooled=True,
        )
        self.assertNotIn(held_tid, pooled)
        self.assertNotIn(partial_tid, pooled)
        # team vs b: 6W 2L 2T (10 games, 7.0 pts); team vs c: 5W 3L 0T (8 games, 5.0 pts) -> 12 / 18
        self.assertAlmostEqual(pooled[self.team]["score"], 12.0 / 18.0)
        self.assertEqual(pooled[self.team]["battles"], 18)

    def test_held_out_cell_count_and_policy_verification(self):
        bc_listed = M.get_policy(self.con, "bc_100.zip:abc", "bc_100.zip:abc", "showdown:test")
        bc_shuf = M.get_policy(
            self.con, "bc_100.zip:abc+slots-shuffled", "bc_100.zip:abc+slots-shuffled", "showdown:test"
        )
        rust_shuf = M.get_policy(
            self.con, "rust_foulplay_det:1+slots-shuffled", "rust_foulplay_det:1+slots-shuffled", "showdown:test"
        )
        self.assertEqual(M.find_policy(self.con, kind="bc_shuffled"), bc_shuf)
        self.assertEqual(M.find_policy(self.con, kind="rust_shuffled"), rust_shuf)
        self.assertEqual(M.verify_policy(self.con, bc_shuf, kind="bc_shuffled"), bc_shuf)
        self.assertEqual(M.verify_policy(self.con, rust_shuf, kind="rust_shuffled"), rust_shuf)
        for bad in (bc_listed, rust_shuf, 999999):
            with self.assertRaises(ValueError):
                M.verify_policy(self.con, bad, kind="bc_shuffled")
        with self.assertRaises(ValueError):
            M.verify_policy(self.con, bc_shuf, kind="rust_shuffled")

        # Held-out cell count counts cells touching held-out teams on Reg M-B and returns 0 on Reg F.
        with mock.patch.object(H, "team_ids", return_value=frozenset({self.team})):
            self.assertEqual(M.held_out_cell_count(self.con, self.pid), 2)
        con_regf = M.connect(Path(self.d.name) / "regf.sqlite", format_id="gen9vgc2024regf")
        try:
            self.assertEqual(M.held_out_cell_count(con_regf, 1), 0)
        finally:
            con_regf.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
