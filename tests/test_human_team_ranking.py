"""Deterministic unit tests for human-team ranking scripts (no Foul Play required)."""
import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/scripts"))
sys.path.insert(0, str(ROOT / "code/src"))

import human_matchup_matrix as HMM
import matchup_db as M
import rank_human_teams as RHT


def _make_mini_db(path: Path, *, stamped: bool = True, seed: int | None = 424242) -> sqlite3.Connection:
    con = M.connect(path)
    with con:
        if stamped:
            con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (RHT.PRIVATE_DB_META, "1"))
        if seed is not None:
            con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (RHT.SEED_META, str(seed)))
        for tid in (1, 2, 3):
            con.execute(
                "INSERT INTO team (team_id, format_id, canon_hash, paste, species_key, base_key, legal, origin) "
                "VALUES (?, 'regmb', ?, ?, ?, ?, 1, 'vgcpastes')",
                (tid, f"hash{tid}", f"P{tid}", f"s{tid},a,b,c,d,e", f"s{tid},a,b,c,d,e"),
            )
            con.execute(
                "INSERT INTO team_source (team_id, source, source_id) VALUES (?, 'vgcpastes', ?)",
                (tid, f"MB{tid}"),
            )
    return con


class HumanTeamRankingTests(unittest.TestCase):
    def test_require_private_db_guards_and_seed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            source = tmp_path / "matchup_regmb.sqlite"
            _make_mini_db(source, stamped=True).close()

            with mock.patch.object(RHT, "SOURCE_DB", source):
                with self.assertRaisesRegex(SystemExit, "main matchup database"):
                    RHT.require_private_db(source, None)

                unstamped = tmp_path / "unstamped.sqlite"
                _make_mini_db(unstamped, stamped=False).close()
                with self.assertRaisesRegex(SystemExit, "unstamped database"):
                    RHT.require_private_db(unstamped, None)

                private = tmp_path / "private.sqlite"
                _make_mini_db(private, stamped=True, seed=98765).close()
                con, use_seed = RHT.require_private_db(private, None)
                con.close()
                self.assertEqual(use_seed, 98765)

                con, override = RHT.require_private_db(private, 111)
                con.close()
                self.assertEqual(override, 111)

    def test_set_parts_handles_itemless_pokemon(self) -> None:
        paste = "Talonflame\nAbility: Gale Wings\nLevel: 50\nEVs: 32 Atk / 32 Spe\nJolly Nature\n- Brave Bird\n- Tailwind"
        name, parts = RHT.set_parts(paste)
        self.assertEqual(name, "Talonflame")
        self.assertEqual(parts["item"], [])
        reconstructed = f"{name} @ {parts['item'][0]}" if parts["item"] else name
        self.assertEqual(reconstructed, "Talonflame")

        with_item = "Garchomp @ Life Orb\nAbility: Rough Skin\n- Earthquake"
        name2, parts2 = RHT.set_parts(with_item)
        self.assertEqual(name2, "Garchomp")
        self.assertEqual(parts2["item"], ["Life Orb"])

    def test_ties_spearman_and_top_k_deterministic(self) -> None:
        scores = np.array([10.0, 8.0, 8.0, 5.0])
        self.assertEqual(RHT.ranks(scores).tolist(), [1, 2, 2, 4])
        self.assertTrue(np.isclose(RHT.correlation(scores, scores), 1.0))
        self.assertEqual(RHT.top_k_set(scores, k=2), {0, 1})

    @unittest.skipUnless(importlib.util.find_spec("pyglicko2"), "pyglicko2 not installed")
    def test_glicko2_dominant_cycle_and_inactive_rd(self) -> None:
        # 3-team symmetric rock-paper-scissors cycle: all teams should get identical ratings
        p_cycle = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        b_cycle = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        r_cycle, rd_cycle = RHT.glicko_2([(p_cycle, b_cycle), (p_cycle, b_cycle)])
        self.assertTrue(np.allclose(r_cycle, r_cycle[0], atol=1e-9))
        self.assertTrue(np.allclose(rd_cycle, rd_cycle[0], atol=1e-9))

        # Team 0 beats everyone, Team 2 loses to everyone
        p_dom = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        r_dom, _ = RHT.glicko_2([(p_dom, b_cycle), (p_dom, b_cycle)])
        self.assertTrue(r_dom[0] > r_dom[1] > r_dom[2])

        # Inactive team in a second period refreshes RD upward
        p_one = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        b_one = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        _, rd_after_active = RHT.glicko_2([(p_dom, b_cycle)])
        _, rd_after_inactive = RHT.glicko_2([(p_dom, b_cycle), (p_one, b_one)])
        self.assertGreater(rd_after_inactive[2], rd_after_active[2])

    def test_report_rejects_mixed_policies_and_incomplete_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            db = tmp_path / "incomplete.sqlite"
            con = _make_mini_db(db)
            with con:
                con.execute("INSERT INTO policy (policy_id, format_id, row_policy, col_policy, simulator) VALUES (1, 'regmb', 'r1', 'r1', 'sim')")
                con.execute("INSERT INTO batch (batch_id, policy_id, started_at, note) VALUES (1, 1, '2026-12-19', 'pass 1; x')")
                # Only pair (1, 2) played; pairs (1, 3) and (2, 3) missing
                con.execute("INSERT INTO contribution (batch_id, lo, hi, lo_wins, hi_wins, ties, battles) VALUES (1, 1, 2, 1, 0, 0, 1)")
            con.close()

            with self.assertRaisesRegex(SystemExit, "incomplete round-robin pass"):
                RHT.report(db, tmp_path / "out.json")

            con = sqlite3.connect(db)
            with con:
                con.execute("INSERT INTO policy (policy_id, format_id, row_policy, col_policy, simulator) VALUES (2, 'regmb', 'r2', 'r2', 'sim')")
                con.execute("INSERT INTO batch (batch_id, policy_id, started_at, note) VALUES (2, 2, '2026-12-19', 'pass 1; y')")
                con.execute("INSERT INTO contribution (batch_id, lo, hi, lo_wins, hi_wins, ties, battles) VALUES (2, 1, 2, 0, 1, 0, 1)")
            con.close()

            with self.assertRaisesRegex(SystemExit, "expected exactly 1 policy"):
                RHT.report(db, tmp_path / "out.json")

    def test_matchup_matrix_handles_empty_exclusive_group(self) -> None:
        # Species 0 and 1 always appear together: exclusive group (has 0 and not 1) is empty
        has = np.array([[True, True, False], [True, True, False], [False, False, True]])
        val = np.array([[0.5, 0.5, 0.7], [0.5, 0.5, 0.6], [0.3, 0.4, 0.5]])
        grid = HMM.cells(val, has, np.ones(3))
        self.assertTrue(np.isnan(grid[0, 1]) and np.isnan(grid[1, 0]))
        self.assertTrue(np.isclose(grid[0, 2], 0.65))
        serialized = json.dumps(HMM._finite_grid(grid), allow_nan=False)
        self.assertIn("null", serialized)


if __name__ == "__main__":
    unittest.main()
