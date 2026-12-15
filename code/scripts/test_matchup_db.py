"""Run: /tmp/vgc-pilot/.venv/bin/python scripts/test_matchup_db.py  (no battles; fake runner)."""
import json, random, sqlite3, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matchup_db as M

# Each team omits a different species so the opponent-grouping tests start with distinct keys.
SPECIES = ("Garchomp", "Gyarados", "Tyranitar", "Gengar", "Dragonite", "Arcanine", "Raichu")
TEAM_PASTES = [
    "\n\n".join(f"{species}\n- Protect\n- Substitute" for species in SPECIES if species != omitted)
    for omitted in SPECIES[:6]
]

def reorder(paste):
    blocks = paste.strip().split("\n\n")[::-1]
    out = []
    for b in blocks:
        lines = b.splitlines()
        moves = [l for l in lines if l.startswith("- ")][::-1]
        rest = [l for l in lines if not l.startswith("- ")]
        head = rest[0]
        sp, _, item = head.partition(" @ ")
        rest[0] = f"Nick ({sp.strip()}) @ {item}" if item else f"Nick ({sp.strip()})"
        out.append("\n".join(rest + moves))
    return "\n\n".join(out) + "\n"

def fake_runner(con, jobs, seed=None):
    rng = random.Random(seed)
    res = [(j["row"], c, *(lambda w: (w, 1 - w, 0))(int(rng.random() < .5))) for j in jobs for c in j["schedule"]]
    return res, 0, 0.0

class MatchupFixture(unittest.TestCase):
    """A temporary database with six test teams, a policy, and the first four teams as 'top50'."""
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        # The synthetic pool has no held-out teams. Keep the real database lookup.
        heldout = mock.patch.object(M.H, "identities", return_value=frozenset())
        heldout.start()
        self.addCleanup(heldout.stop)
        M.PASTES = Path(self.d.name) / "pastes"
        self.con = M.connect(Path(self.d.name) / "t.sqlite")
        self.pid = M.get_policy(self.con, "p", "p", "sim")
        self.ids = [M.add_team(self.con, paste, "test")[0] for paste in TEAM_PASTES]
        with self.con:
            for t in self.ids[:4]: self.con.execute("INSERT INTO team_set VALUES ('top50', ?, 1)", (t,))
    def tearDown(self):
        self.con.close(); self.d.cleanup()


class MatchupDBTest(MatchupFixture):

    def test_canonical_form_ignores_order_nicknames_and_neutral_spelling(self):
        p = TEAM_PASTES[0]
        self.assertEqual(M.canonical_paste(p), M.canonical_paste(reorder(p)))
        first_move = p.split("\n- ", 1)[1].splitlines()[0]
        changed = p.replace(f"- {first_move}", "- Helping Hand", 1)
        self.assertNotEqual(changed, p)
        self.assertNotEqual(M.canon_hash(M.canonical_paste(p)), M.canon_hash(M.canonical_paste(changed)))

    def test_duplicate_paste_maps_to_the_same_team(self):
        tid, created = M.add_team(self.con, reorder(TEAM_PASTES[0]), "test")
        self.assertEqual((tid, created), (self.ids[0], False))

    def test_cells_store_one_pair_and_read_both_directions(self):
        a, b = self.ids[0], self.ids[1]
        M.record(self.con, self.pid, [(b, a, 3, 1, 0)])
        rows = dict(((r, c), (w, n)) for r, c, w, n in self.con.execute(
            "SELECT row_team, col_team, wins, battles FROM matchup"))
        self.assertEqual(rows[(b, a)], (3, 4)); self.assertEqual(rows[(a, b)], (1, 4))
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM cell").fetchone()[0], 1)
        with self.assertRaises(sqlite3.IntegrityError):
            with self.con: self.con.execute("INSERT INTO cell VALUES (?,?,?,0,0,0,0,'t')", (self.pid, b, a))

    def test_untested_pairs_have_no_row(self):
        self.assertEqual(M.battles_done(self.con, self.pid, self.ids[0], self.ids[5]), 0)
        self.assertIsNone(self.con.execute("SELECT 1 FROM cell").fetchone())

    def test_cache_never_battles_a_pair_twice_and_tops_up_only_the_deficit(self):
        rows, cols = [self.ids[4], self.ids[5]], self.ids[:4]
        n1 = M.ensure(self.con, self.pid, rows, cols, 8, seed=1, runner=fake_runner)
        self.assertEqual(n1, 2 * 4 * 8)
        self.assertEqual(M.ensure(self.con, self.pid, rows, cols, 8, seed=1, runner=fake_runner), 0)
        self.assertEqual(M.ensure(self.con, self.pid, rows, cols, 10, seed=2, runner=fake_runner), 2 * 4 * 2)
        self.assertEqual(M.battles_done(self.con, self.pid, rows[0], cols[0]), 10)

    def test_overlapping_rows_and_columns_plan_each_pair_once_and_skip_self(self):
        need = M.plan(self.con, self.pid, self.ids[:4], self.ids[:4], 8)
        self.assertEqual(len(need), 6)
        self.assertTrue(all(r != c for r, c, _ in need))

    def test_score_averages_the_row_over_set_columns_and_skips_itself(self):
        t = self.ids[0]
        M.record(self.con, self.pid, [(t, self.ids[1], 6, 2, 0), (t, self.ids[2], 2, 6, 0)])
        s = M.score(self.con, self.pid, t, "top50")
        self.assertAlmostEqual(s["score"], 0.5); self.assertEqual(s["coverage"], 2); self.assertEqual(s["columns"], 3)

    def test_an_open_connection_does_not_block_another_writer(self):
        other = sqlite3.connect(Path(self.d.name) / "t.sqlite", timeout=1)
        with other: other.execute("INSERT INTO meta VALUES ('probe', 'x')")
        other.close()

    def test_jobs_split_columns_that_share_a_species_set(self):
        clone = self.con.execute("SELECT species_key, base_key FROM team WHERE team_id=?", (self.ids[1],)).fetchone()
        self.con.execute("UPDATE team SET species_key=?, base_key=? WHERE team_id=?", (*clone, self.ids[2]))
        jobs = M.jobs_for(self.con, [(self.ids[0], self.ids[1], 2), (self.ids[0], self.ids[2], 2), (self.ids[0], self.ids[3], 2)])
        self.assertEqual(len(jobs), 2)
        for j in jobs: self.assertFalse({self.ids[1], self.ids[2]} <= set(j["schedule"]))

    def test_record_and_backfill_store_battle_turns_in_cell_turns(self):
        import json as _json

        a, b, c = self.ids[0], self.ids[1], self.ids[2]
        # 6-tuple single-battle turns and 5-tuple legacy row without turns
        M.record(self.con, self.pid, [(a, b, 1, 0, 0, 7.0), (b, a, 1, 0, 0, 11.0), (a, c, 1, 0, 0)])
        row_ab = self.con.execute(
            "SELECT battles, turns_sum, turns_battles, mean_turns FROM matchup WHERE policy_id=? AND row_team=? AND col_team=?",
            (self.pid, a, b),
        ).fetchone()
        self.assertEqual(row_ab, (2, 18.0, 2, 9.0))
        row_ac = self.con.execute(
            "SELECT battles, turns_sum, turns_battles, mean_turns FROM matchup WHERE policy_id=? AND row_team=? AND col_team=?",
            (self.pid, a, c),
        ).fetchone()
        self.assertEqual(row_ac, (1, 0.0, 0, None))

        # Backfill missing (a, c) turn from battles.jsonl (skipping error line and deduplicating game 0)
        ev = Path(self.d.name) / "ev" / "run1"
        ev.mkdir(parents=True)
        (ev / "config.json").write_text(_json.dumps({"policy_id": self.pid}))
        lo, hi = sorted((a, c))
        (ev / "battles.jsonl").write_text(
            _json.dumps({"lo": lo, "hi": hi, "game": 0, "p1_team": lo, "p2_team": hi, "error": "timeout"}) + "\n"
            + _json.dumps({"lo": lo, "hi": hi, "game": 0, "p1_team": lo, "p2_team": hi, "winner": "p1", "turns": 8}) + "\n"
            + _json.dumps({"lo": lo, "hi": hi, "game": 0, "p1_team": lo, "p2_team": hi, "winner": "p1", "turns": 8}) + "\n"
        )
        st1 = M.backfill_turns_from_evidence(self.con, [ev.parent])
        self.assertEqual(st1["cells_updated"], 1)
        self.assertEqual(st1["errors_skipped"], 1)
        self.assertEqual(
            self.con.execute(
                "SELECT turns_sum, turns_battles, mean_turns FROM matchup WHERE policy_id=? AND row_team=? AND col_team=?",
                (self.pid, a, c),
            ).fetchone(),
            (8.0, 1, 8.0),
        )
        # Re-running backfill is strictly idempotent
        st2 = M.backfill_turns_from_evidence(self.con, [ev.parent])
        self.assertEqual(st2["cells_updated"], 0)


class SubsetTest(MatchupFixture):
    """`matchup_db.py subset`: a small private database holding chosen teams plus whole team sets (#653 T1)."""
    def setUp(self):
        super().setUp()
        self.source_path = Path(self.d.name) / "t.sqlite"
        self.out_path = Path(self.d.name) / "arm" / "labels.sqlite"
        with self.con:
            self.con.execute("INSERT INTO team_set VALUES ('other_set', ?, 1)", (self.ids[4],))
            for team_id in self.ids:
                self.con.execute("INSERT INTO team_source VALUES ('test', ?, ?, NULL, NULL, NULL, NULL)",
                                 (f"source-{team_id}", team_id))
        M.record(self.con, self.pid, [(self.ids[4], self.ids[0], 3, 1, 0)])
        self.con.commit()

    def rows(self, path, sql):
        connection = sqlite3.connect(path)
        try:
            return connection.execute(sql).fetchall()
        finally:
            connection.close()

    def test_copies_chosen_teams_and_set_members_with_unchanged_ids_and_nothing_else(self):
        chosen_team = self.ids[5]
        summary = M.subset(self.source_path, [chosen_team], ["top50"], self.out_path)
        expected_ids = sorted([*self.ids[:4], chosen_team])
        self.assertEqual(summary["teams"], len(expected_ids))
        team_sql = "SELECT * FROM team ORDER BY team_id"
        self.assertEqual(self.rows(self.out_path, team_sql),
                         [r for r in self.rows(self.source_path, team_sql) if r[0] in expected_ids])
        self.assertEqual([r[0] for r in self.rows(self.out_path, "SELECT team_id FROM team_source ORDER BY team_id")],
                         expected_ids)
        self.assertEqual(self.rows(self.out_path, "SELECT set_name, team_id, weight FROM team_set ORDER BY team_id"),
                         [("top50", t, 1.0) for t in self.ids[:4]])
        for table in ("policy", "cell", "batch", "contribution"):
            self.assertEqual(self.rows(self.out_path, f"SELECT COUNT(*) FROM {table}"), [(0,)], table)
        self.assertEqual(self.rows(self.out_path, "SELECT value FROM meta WHERE key='format_id'"),
                         self.rows(self.source_path, "SELECT value FROM meta WHERE key='format_id'"))
        self.assertEqual(self.rows(self.out_path, "SELECT name, sql FROM sqlite_master ORDER BY name"),
                         self.rows(self.source_path, "SELECT name, sql FROM sqlite_master ORDER BY name"))

    def test_source_is_left_unchanged(self):
        before = self.rows(self.source_path, "SELECT COUNT(*) FROM team")
        M.subset(self.source_path, [self.ids[5]], ["top50"], self.out_path)
        self.assertEqual(self.rows(self.source_path, "SELECT COUNT(*) FROM team"), before)
        self.assertEqual(self.rows(self.source_path, "SELECT COUNT(*) FROM cell"), [(1,)])

    def test_refuses_an_existing_out_and_keeps_it(self):
        self.out_path.parent.mkdir(parents=True)
        self.out_path.write_text("keep me")
        with self.assertRaises(FileExistsError):
            M.subset(self.source_path, [self.ids[5]], ["top50"], self.out_path)
        self.assertEqual(self.out_path.read_text(), "keep me")

    def test_missing_source_is_an_error_and_is_not_created(self):
        missing = Path(self.d.name) / "missing.sqlite"
        with self.assertRaises(sqlite3.OperationalError):
            M.subset(missing, [self.ids[5]], ["top50"], self.out_path)
        self.assertFalse(missing.exists())
        self.assertFalse(self.out_path.exists())

    def test_unknown_team_or_empty_set_is_an_error_and_leaves_no_out(self):
        with self.assertRaises(ValueError):
            M.subset(self.source_path, [max(self.ids) + 1000], ["top50"], self.out_path)
        self.assertFalse(self.out_path.exists())
        with self.assertRaises(ValueError):
            M.subset(self.source_path, [self.ids[5]], ["no_such_set"], self.out_path)
        self.assertFalse(self.out_path.exists())

    def test_a_connect_that_fails_partway_leaves_no_out_or_wal_files(self):
        self.out_path.parent.mkdir(parents=True)
        partial_files = [Path(f"{self.out_path}{suffix}") for suffix in ("", "-wal", "-shm")]

        def connect_that_fails_partway(path, **keywords):
            for partial in partial_files: partial.write_bytes(b"partial")   # created, then the schema step fails
            raise sqlite3.OperationalError("disk I/O error")
        with mock.patch.object(M, "connect", connect_that_fails_partway):
            with self.assertRaises(sqlite3.OperationalError):
                M.subset(self.source_path, [self.ids[5]], ["top50"], self.out_path)
        self.assertEqual([partial for partial in partial_files if partial.exists()], [])

    def test_team_ids_read_from_pilot_teams_json_or_a_comma_list(self):
        pilot_teams = Path(self.d.name) / "pilot_teams.json"
        pilot_teams.write_text(json.dumps({"seed": 1, "n": 2, "team_ids": [self.ids[5], self.ids[4]]}))
        self.assertEqual(M.subset_team_ids(str(pilot_teams)), [self.ids[5], self.ids[4]])
        self.assertEqual(M.subset_team_ids(f"{self.ids[5]},{self.ids[4]}"), [self.ids[5], self.ids[4]])

    def test_command_line_writes_out_without_opening_the_default_database(self):
        untouched_db = Path(self.d.name) / "default.sqlite"
        pilot_teams = Path(self.d.name) / "pilot_teams.json"
        pilot_teams.write_text(json.dumps({"team_ids": [self.ids[5]]}))
        M.main(["--db", str(untouched_db), "subset", "--from", str(self.source_path), "--teams", str(pilot_teams),
                "--sets", "top50", "--out", str(self.out_path)])
        self.assertFalse(untouched_db.exists())
        self.assertEqual(self.rows(self.out_path, "SELECT COUNT(*) FROM team"), [(5,)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
