"""Run: python scripts/test_rust_matchup_runner.py   (no battles, no laptop data; CI runs it).

The Rust search labeler (src/rust_matchup_runner.py, issue #418) behind matchup_db.ensure, with
the node battle driver replaced by a fake that reports outcomes. Each test fails on one planted
bug: battles recorded under a behaviour-cloning policy, a cached cell battled again, a top-up that
replays earlier seeds, sides that never alternate, finished battles lost when a run dies, or a
failed battle that passes silently."""
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))
import heldout as H
import matchup_db as M
import rust_matchup_runner as R

PROV = {k: k * 32 for k in ("engine", "dex", "spreads", "agent", "runtime")}   # 64-character stand-in hashes
# the legacy 30k eager runner spec (pre-#712) and the verified #712 default runner spec
SPEC_LEGACY_30K = {"policy": "rust_foulplay_det", "samples": 1, "ms": 1000, "previewMs": 1000, "iterations": 30000}
SPEC_DEFAULT = {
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
STATS = {"decisions": 9, "iterations": 270000, "fallbacks": 0, "failedSamples": 0}


def paste(name):
    return "\n\n".join(f"{name}{i} @ Item\nAbility: A\n- Move" for i in range(6)) + "\n"


class FakePlay:
    """Stands in for the node processes: p1 wins every battle unless told otherwise."""
    def __init__(self, die_after=None, error_ids=(), fallbacks=0):
        self.games, self.die_after, self.error_ids, self.fallbacks = [], die_after, set(error_ids), fallbacks

    def __call__(self, games, spec, on_done):
        for g in games:
            if self.die_after is not None and len(self.games) == self.die_after:
                raise RuntimeError("runner killed")
            self.games.append(g)
            if g["id"] in self.error_ids:
                on_done(g, None, "RustRunnerError: poke-engine-doubles exited with code 1")
            else:
                stats = {"p1": dict(STATS, fallbacks=self.fallbacks), "p2": dict(STATS, rejected=["|error|[Unavailable"])}
                on_done(g, {"winner": "p1", "turns": 7, "ms": 250, "stats": stats}, None)


class RustRunner(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.con = M.connect(Path(self.d.name) / "t.sqlite")
        for i in range(8):                      # the behaviour-cloning rows that already exist on the laptop
            M.get_policy(self.con, f"bc_100.zip:{i}", f"bc_100.zip:{i}", "showdown:unknown")
        with self.con:
            self.ids = [self.con.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES ('f', ?, ?, ?, ?, 'test', ?, 1)", (n, paste(n), n, n, f"grid-{n}")).lastrowid for n in "abcdef"]
        self.rows, self.cols = self.ids[:2], self.ids[2:5]
        self.held = mock.patch.object(H, "identities", lambda: frozenset({f"grid-{'f'}"}))
        self.held.start()

    def tearDown(self):
        self.held.stop(); self.con.close(); self.d.cleanup()

    def runner(self, play, **kw):
        return R.RustMatchupRunner(play=play, prov=PROV, evidence=Path(self.d.name) / "ev", **kw)

    def test_runner_takes_shuffled_slots_and_its_own_isolated_policy(self):
        r = self.runner(FakePlay())
        self.assertEqual(r.slot_order, "shuffled")
        pid = r.register(self.con)
        self.assertNotIn(pid, range(1, 9))
        row, col, sim = self.con.execute("SELECT row_policy, col_policy, simulator FROM policy WHERE policy_id=?", (pid,)).fetchone()
        self.assertEqual(row, col)
        for part in ("rust_foulplay_det", "iterations=10000", "samples=1", "engine=" + "engine" * 2 + "engi",
                     "dex=", "spreads=", "+slots-shuffled:preview=leadsfirst:lead=2500:back=500:lazy_expand=1"):
            self.assertIn(part, row)
        self.assertEqual(sim, "showdown-runtime:" + PROV["runtime"])
        self.assertNotEqual(pid, R.get_rust_policy(self.con, "rust_uct_rollout", prov=PROV))
        self.assertEqual(pid, r.register(self.con))

    def test_listed_slot_order_is_refused(self):
        with self.assertRaises(ValueError):
            R.get_rust_policy(self.con, slot_order="listed", prov=PROV)

    def test_second_ensure_runs_no_battles(self):
        play = FakePlay(); r = self.runner(play); pid = r.register(self.con)
        self.assertEqual(M.ensure(self.con, pid, self.rows, self.cols, 2, seed=5, runner=r), 2 * 3 * 2)
        self.assertEqual(M.ensure(self.con, pid, self.rows, self.cols, 2, seed=5, runner=r), 0)
        self.assertEqual(len(play.games), 12)
        n, cells = self.con.execute("SELECT SUM(battles), COUNT(*) FROM cell WHERE policy_id=?", (pid,)).fetchone()
        self.assertEqual((n, cells), (12, 6))
        self.assertEqual(self.con.execute("SELECT SUM(battles) FROM contribution").fetchone()[0], 12)

    def test_heldout_team_still_raises(self):
        r = self.runner(FakePlay()); pid = r.register(self.con)
        with self.assertRaises(H.HeldoutLeak):
            M.ensure(self.con, pid, [self.ids[5]], self.cols, 2, runner=r)

    def test_sides_alternate_and_top_ups_play_new_seeds(self):
        play = FakePlay(); r = self.runner(play); pid = r.register(self.con)
        M.ensure(self.con, pid, self.rows[:1], self.cols[:1], 2, seed=5, runner=r)
        M.ensure(self.con, pid, self.rows[:1], self.cols[:1], 4, seed=5, runner=r)
        lo, hi = sorted((self.rows[0], self.cols[0]))
        self.assertEqual([g["game"] for g in play.games], [0, 1, 2, 3])
        self.assertEqual([g["p1_team"] for g in play.games], [lo, hi, lo, hi])
        self.assertEqual(len({g["seed"] for g in play.games}), 4)
        # p1 won every game, so each team won the two it played as p1
        self.assertEqual(self.con.execute("SELECT lo_wins, hi_wins, ties, battles FROM cell WHERE policy_id=?", (pid,)).fetchone(),
                         (2, 2, 0, 4))
        again = R.make_games([{"row": self.rows[0], "schedule": [self.cols[0]]}], dict(self.con.execute("SELECT team_id, paste FROM team")),
                             {(lo, hi): 0}, 5)[0]
        self.assertEqual((again["seed"], again["a"]), (play.games[0]["seed"], play.games[0]["a"]))

    def test_slots_are_shuffled_per_game(self):
        play = FakePlay(); r = self.runner(play); pid = r.register(self.con)
        M.ensure(self.con, pid, self.rows[:1], self.cols[:1], 6, seed=5, runner=r)
        firsts = {g["a"].split(" @")[0] for g in play.games}
        self.assertGreater(len(firsts), 1)

    def test_finished_battles_survive_a_killed_run(self):
        r = self.runner(FakePlay(die_after=5), flush_every=2); pid = r.register(self.con)
        with self.assertRaises(RuntimeError):
            M.ensure(self.con, pid, self.rows, self.cols, 2, seed=5, runner=r)
        self.assertEqual(self.con.execute("SELECT SUM(battles) FROM cell WHERE policy_id=?", (pid,)).fetchone()[0], 5)
        self.assertEqual([b for (b,) in self.con.execute("SELECT battles FROM batch WHERE policy_id=? ORDER BY batch_id", (pid,))],
                         [2, 2, 1])
        play = FakePlay(); r2 = self.runner(play)
        self.assertEqual(M.ensure(self.con, pid, self.rows, self.cols, 2, seed=5, runner=r2), 7)

    def test_a_failed_game_index_is_never_reused(self):
        lo, hi = sorted((self.rows[0], self.cols[0]))
        r = self.runner(FakePlay(error_ids={f"{lo}-{hi}-0"})); pid = r.register(self.con)
        with self.assertRaises(R.RustRunnerError):           # game 0 fails, game 1 is recorded
            M.ensure(self.con, pid, self.rows[:1], self.cols[:1], 2, seed=5, runner=r)
        play = FakePlay(); M.ensure(self.con, pid, self.rows[:1], self.cols[:1], 2, seed=5, runner=self.runner(play))
        self.assertEqual([g["game"] for g in play.games], [2])     # index 1 again would replay a recorded game

    def test_failed_battle_is_recorded_as_unattributed_and_raises(self):
        lo, hi = sorted((self.rows[0], self.cols[0]))
        r = self.runner(FakePlay(error_ids={f"{lo}-{hi}-0"}, fallbacks=1)); pid = r.register(self.con)
        with self.assertRaises(R.RustRunnerError):
            M.ensure(self.con, pid, self.rows, self.cols, 2, seed=5, runner=r, note="tracer")
        battles, unattributed, note = self.con.execute(
            "SELECT battles, unattributed, note FROM batch WHERE policy_id=?", (pid,)).fetchone()
        self.assertEqual((battles, unattributed), (11, 1))
        self.assertTrue(note.startswith("tracer; rust_foulplay_det"))
        self.assertIn("fallbacks=11", note); self.assertIn("rejected=11", note); self.assertIn("errors=1", note)

    def test_a_rust_policy_takes_no_other_runner_and_a_runner_no_other_policy(self):
        r = self.runner(FakePlay()); pid = r.register(self.con)
        bc_like = lambda con, jobs, seed=None: ([], 0, 0.0)
        bc_like.slot_order = "shuffled"
        with self.assertRaises(ValueError):
            M.ensure(self.con, pid, self.rows, self.cols, 2, runner=bc_like)
        with self.assertRaises(ValueError):
            M.ensure(self.con, 8, self.rows, self.cols, 2, runner=r)
        self.assertIsNone(self.con.execute("SELECT 1 FROM cell").fetchone())

    def test_missing_engine_fails_before_any_battle(self):
        with mock.patch.object(R, "BIN", Path(self.d.name) / "no-such-binary"):
            with self.assertRaises(FileNotFoundError):
                R.RustMatchupRunner(evidence=Path(self.d.name) / "ev").register(self.con)

    def test_score_pastes_uses_the_runner_policy(self):
        play = FakePlay(); r = self.runner(play)
        names = {paste(n): t for n, t in zip("abcdef", self.ids)}
        with mock.patch.object(M, "add_team", lambda con, p, origin, val=None: (names[p], False)), \
             mock.patch.object(M, "Validator", lambda: mock.Mock()):
            with self.con:
                for t in self.cols: self.con.execute("INSERT INTO team_set VALUES ('top50', ?, 1)", (t,))
            out = M.score_pastes(self.con, [paste("a"), paste("f")], per_cell=2, seed=5, runner=r)
        pid = r.register(self.con)
        self.assertEqual(out[0]["coverage"], 3); self.assertTrue(out[1]["heldout"])
        self.assertEqual(self.con.execute("SELECT DISTINCT policy_id FROM cell").fetchall(), [(pid,)])
        self.assertEqual(len(play.games), 6)

    def test_evidence_lists_every_battle(self):
        r = self.runner(FakePlay()); pid = r.register(self.con)
        M.ensure(self.con, pid, self.rows, self.cols, 1, seed=5, runner=r)
        rows = [json.loads(x) for x in (Path(self.d.name) / "ev" / "battles.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(json.loads((Path(self.d.name) / "ev" / "summary.json").read_text())["battles"], 6)

    def test_regf_database_is_isolated_from_regmb_and_never_mixes(self):
        regf_path = Path(self.d.name) / "matchup_regf.sqlite"
        con_f = M.connect(regf_path, format_id=R.REGF_FORMAT)
        self.addCleanup(con_f.close)
        self.assertEqual(M.db_format(con_f), R.REGF_FORMAT)
        # Re-opening a Reg F DB as Reg M-B must fail loudly
        with self.assertRaises(ValueError):
            M.connect(regf_path, format_id=R.REGMB_FORMAT)
        # Registering a Reg F runner against the Reg M-B DB must fail loudly
        rf_runner = R.RustMatchupRunner(format_id=R.REGF_FORMAT, play=FakePlay(), prov=PROV,
                                        evidence=Path(self.d.name) / "ev_rf")
        with self.assertRaises(ValueError):
            rf_runner.register(self.con)
        # Registering a Reg M-B runner against the Reg F DB must fail loudly
        mb_runner = self.runner(FakePlay())
        with self.assertRaises(ValueError):
            mb_runner.register(con_f)
        # Reg F runner registers and plays cleanly on the Reg F DB with format tagged on every game
        with con_f:
            rf_ids = [con_f.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES (?, ?, ?, ?, ?, 'vgc-bench', ?, 1)",
                (R.REGF_FORMAT, n, paste(n), n, n, f"grid-{n}")).lastrowid for n in "abcd"]
        play = FakePlay()
        rf_runner = R.RustMatchupRunner(format_id=R.REGF_FORMAT, play=play, prov=PROV,
                                        evidence=Path(self.d.name) / "ev_rf2")
        pid = rf_runner.register(con_f)
        self.assertEqual(M.ensure(con_f, pid, rf_ids[:2], rf_ids[2:], 2, seed=523, runner=rf_runner), 8)
        self.assertTrue(all(g.get("format") == R.REGF_FORMAT for g in play.games))
        self.assertEqual(con_f.execute("SELECT format_id FROM policy WHERE policy_id=?", (pid,)).fetchone()[0], R.REGF_FORMAT)
        # Reg M-B DB remained untouched
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM cell").fetchone()[0], 0)

    def test_regf_database_rejects_regmb_default_policy_runner_and_heldout_ops(self):
        regf_path = Path(self.d.name) / "matchup_regf_guards.sqlite"
        con_f = M.connect(regf_path, format_id=R.REGF_FORMAT)
        self.addCleanup(con_f.close)
        with con_f:
            rf_ids = [con_f.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES (?, ?, ?, ?, ?, 'vgc-bench', ?, 1)",
                (R.REGF_FORMAT, n, paste(n), n, n, f"grid-{n}")).lastrowid for n in "abcd"]
        # Default BC policy, BC runner, Reg M-B runner, and Reg M-B seed/heldout helpers must all refuse a Reg F DB
        with self.assertRaises(ValueError):
            M.get_policy(con_f)
        rf_runner = R.RustMatchupRunner(format_id=R.REGF_FORMAT, play=FakePlay(), prov=PROV,
                                        evidence=Path(self.d.name) / "ev_rf_guard")
        pid = rf_runner.register(con_f)
        with self.assertRaises(ValueError):
            M.ensure(con_f, pid, rf_ids[:1], rf_ids[2:3], 1, runner=None)
        mb_runner = self.runner(FakePlay())
        with self.assertRaises(ValueError):
            M.ensure(con_f, pid, rf_ids[:1], rf_ids[2:3], 1, runner=mb_runner)
        for fn in (M.seed, M.seed_heldout, M.purge_heldout):
            with self.assertRaises(ValueError):
                fn(con_f)
        with self.assertRaises(ValueError):
            M.evaluate_final(con_f, pid, rf_ids[:1], per_cell=1, runner=rf_runner)

    def test_regf_spreads_verifier_checks_meta_exclusion(self):
        scripts_dir = str(CODE / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import build_regf_matchup_db as B
        self.assertTrue(B.check_regf_spreads())
        bad_spreads = Path(self.d.name) / "bad_spreads.json"
        bad_spreads.write_text(json.dumps({"_format": R.REGF_FORMAT, "_excluded": {"meta50_sample": []}}))
        with self.assertRaises(ValueError):
            B.check_regf_spreads(bad_spreads)

    def test_every_registered_regulation_has_its_own_files_and_unknown_formats_are_refused(self):
        import regulations
        seen = set()
        for tag, entry in regulations.load().items():
            reg, defs = regulations.by_format(entry["format"]), R.format_defaults(entry["format"])
            self.assertEqual((defs["dex"], defs["spreads"]), (reg["dex"], reg["spreads"]))
            self.assertIn(tag, str(reg["db"]))
            seen |= {reg["dex"], reg["db"]}
        self.assertEqual(len(seen), 2 * len(regulations.load()))
        self.assertIsNone(regulations.by_format(R.REGMB_FORMAT))
        with self.assertRaisesRegex(ValueError, "no dex or spreads"):      # never falls back to Regulation M-B files
            R.format_defaults("gen9vgc2099regz")

    def test_evidence_root_creates_isolated_run_folders_without_mutating_global(self):
        orig_global = R.EVIDENCE
        root = Path(self.d.name) / "isolated_ev_root"
        with self.assertRaises(ValueError):
            R.RustMatchupRunner(evidence=root / "fixed", evidence_root=root, play=FakePlay(), prov=PROV)
        runner = R.RustMatchupRunner(evidence_root=root, play=FakePlay(), prov=PROV)
        pid = runner.register(self.con)
        M.ensure(self.con, pid, self.ids[:1], self.ids[2:3], 1, seed=1, runner=runner)
        first_folder = Path(runner.last["evidence"])
        M.ensure(self.con, pid, self.ids[:1], self.ids[2:3], 2, seed=2, runner=runner)
        second_folder = Path(runner.last["evidence"])
        self.assertEqual(R.EVIDENCE, orig_global)
        self.assertEqual(first_folder.parent, root)
        self.assertEqual(second_folder.parent, root)
        self.assertNotEqual(first_folder, second_folder)
        self.assertTrue((first_folder / "config.json").exists())
        self.assertTrue((second_folder / "config.json").exists())


FAKE_WORKER = r"""
import json, os, sys, time
print(json.dumps({"kind": "ready"}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if m["id"].startswith("crash"): os._exit(3)
    if m["id"].startswith("hang"): time.sleep(60); continue
    print("not json", flush=True)                      # stray stdout line
    print(json.dumps({"kind": "result", "id": m["id"], "winner": "p1", "turns": 3, "stats": {}}), flush=True)
"""


class NodeDriver(unittest.TestCase):
    """play_node against a fake worker process that answers, crashes or hangs by game id."""
    def play(self, ids, workers=2, timeout=30):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        worker = Path(d.name) / "worker.py"; worker.write_text(FAKE_WORKER)
        done = {}
        games = [{"id": i, "a": "", "b": "", "seed": 1} for i in ids]
        import asyncio
        asyncio.run(R.play_node(games, {}, lambda g, r, e: done.__setitem__(g["id"], e or r["winner"]),
                                workers=workers, timeout=timeout, command=(sys.executable, str(worker))))
        return done

    def test_a_crashing_worker_fails_only_its_own_battle(self):
        done = self.play(["crash-0"] + [f"ok-{i}" for i in range(6)])
        self.assertIn("stopped", done["crash-0"])
        self.assertEqual({k: v for k, v in done.items() if k != "crash-0"}, {f"ok-{i}": "p1" for i in range(6)})

    def test_a_timed_out_worker_is_retired_and_the_rest_play_on_live_workers(self):
        t0 = __import__("time").perf_counter()
        done = self.play(["hang-0"] + [f"ok-{i}" for i in range(6)], timeout=1)
        self.assertIn("TimeoutError", done["hang-0"])
        self.assertEqual({k: v for k, v in done.items() if k != "hang-0"}, {f"ok-{i}": "p1" for i in range(6)})
        self.assertLess(__import__("time").perf_counter() - t0, 15)     # one timeout, not one per queued game

    def test_battles_left_when_every_worker_is_gone_fail_at_once(self):
        done = self.play(["crash-0", "crash-1", "ok-0"], workers=2)
        self.assertIn("no live battle runner", done["ok-0"])


class Provenance(unittest.TestCase):
    def test_the_format_rules_are_in_the_runtime_hash(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Path(d)
            for f in ("package.json", "dist/sim/battle.js", "dist/data/moves.js", "dist/config/formats.js"):
                (rt / f).parent.mkdir(parents=True, exist_ok=True); (rt / f).write_text("x")
            before = R.runtime_hash(rt)
            (rt / "dist/config/formats.js").write_text("y")
            self.assertNotEqual(before, R.runtime_hash(rt))

    def test_two_jobs_cannot_claim_the_same_game_index(self):
        with tempfile.TemporaryDirectory() as d:
            con = M.connect(Path(d) / "t.sqlite")
            other = sqlite3.connect(Path(d) / "t.sqlite", timeout=0.1)
            def write_meanwhile(*a):
                other.execute("INSERT INTO rust_next_game VALUES (1, 1, 2, 0)")    # a second job claiming now
                return 0
            with mock.patch.object(M, "battles_done", write_meanwhile):
                with self.assertRaises(sqlite3.OperationalError):          # locked: the claim holds the write lock
                    R.claim_games(con, 1, {(1, 2): 2})
            con.close(); other.close()


class SearchOptions(unittest.TestCase):
    """Issues #653 and #712: default runner uses the verified fast stack (10,000 turns, leads-first Team
    Preview 2,500 + 500, lazy expansion, early stop), while explicit overrides reproduce legacy 30,000-
    iteration eager runs byte-for-byte."""
    ROW_LEGACY_30K = ("rust_foulplay_det:iterations=30000:samples=1:engine=engineengineengi:dex=dexdexdexdexdexd"
                      ":spreads=spreadsspreadssp:agent=agentagentagenta+slots-shuffled")
    ROW_DEFAULT = ("rust_foulplay_det:iterations=10000:samples=1:engine=engineengineengi:dex=dexdexdexdexdexd"
                   ":spreads=spreadsspreadssp:agent=agentagentagenta+slots-shuffled"
                   ":preview=leadsfirst:lead=2500:back=500:lazy_expand=1")

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.con = M.connect(Path(self.d.name) / "t.sqlite")
        self.held = mock.patch.object(H, "identities", lambda: frozenset())
        self.held.start()
        # an agent source that reads lazyExpand (merged in PR #660)
        self.agent_source = Path(self.d.name) / "agent_with_lazy_expand.cjs"
        self.agent_source.write_text("...(this.lazyExpand ? {lazyExpand: true} : {}),\n")
        self.agent = mock.patch.object(R, "AGENT_SOURCE", self.agent_source)
        self.agent.start()

    def tearDown(self):
        self.agent.stop(); self.held.stop(); self.con.close(); self.d.cleanup()

    def policy_count(self):
        return self.con.execute("SELECT COUNT(*) FROM policy").fetchone()[0]

    def legacy_runner(self, **kw):
        defaults = {"iterations": 30000, "preview_leads_first": False, "lazy_expand": False}
        defaults.update(kw)
        return self.runner(**defaults)

    def test_lazy_expand_is_refused_when_the_agent_source_does_not_read_it(self):
        self.agent_source.write_text("const request = {ms, iterations: this.iterations, seed};\n")
        before = self.policy_count()
        with self.assertRaisesRegex(ValueError, "lazyExpand"):
            self.runner(lazy_expand=True)
        with self.assertRaisesRegex(ValueError, "lazyExpand"):
            self.runner()
        with self.assertRaisesRegex(ValueError, "lazyExpand"):
            R.get_rust_policy(self.con, prov=PROV, lazy_expand=True)
        with self.assertRaisesRegex(ValueError, str(self.agent_source)):
            R.search_options("rust_foulplay_det", 30000, lazy_expand=True)
        self.assertEqual(self.policy_count(), before)                 # no row registered under the lazy name
        self.assertEqual(self.legacy_runner().spec(), SPEC_LEGACY_30K)  # without lazy expansion the source is not read

    def test_lazy_expand_is_refused_when_the_engine_binary_does_not_read_it(self):
        engine = Path(self.d.name) / "poke-engine-doubles"
        engine.write_bytes(b"\x00earlyStop\x00previewLeadsFirst\x00")
        before = self.policy_count()
        with mock.patch.object(R, "BIN", engine), mock.patch.object(R, "provenance", lambda **keywords: PROV):
            runner = R.RustMatchupRunner(play=FakePlay(), check_spreads=False, lazy_expand=True,
                                         evidence=Path(self.d.name) / "ev")
            with self.assertRaisesRegex(ValueError, "engine"):
                runner.register(self.con)
            self.assertEqual(self.policy_count(), before)
            engine.write_bytes(b"\x00earlyStop\x00lazyExpand\x00")      # a build with PR #660's request field
            self.assertTrue(self.row_and_note(runner.register(self.con))[0].endswith(":lazy_expand=1"))

    def runner(self, **kw):
        return R.RustMatchupRunner(play=FakePlay(), prov=PROV, evidence=Path(self.d.name) / "ev", **kw)

    def row_and_note(self, policy_id):
        return self.con.execute("SELECT row_policy, note FROM policy WHERE policy_id=?", (policy_id,)).fetchone()

    def test_default_spec_row_and_note_use_verified_fast_stack(self):
        r = self.runner()
        self.assertEqual(r.spec(), SPEC_DEFAULT)
        pid = r.register(self.con)
        self.assertEqual(pid, R.get_rust_policy(self.con, prov=PROV))
        row, note = self.row_and_note(pid)
        self.assertEqual(row, self.ROW_DEFAULT)
        self.assertEqual(r.policy_strings(), (self.ROW_DEFAULT, "showdown-runtime:" + PROV["runtime"]))
        self.assertEqual(json.loads(note), {
            "labeler": "rust_foulplay_det", "iterations": 10000, "samples": 1,
            "sha256": PROV, "issue": 418,
            "preview": "leadsfirst", "lead": 2500, "back": 500, "lazy_expand": 1,
        })

    # golden: values captured from main before issue #712's default switch remain reproducible via explicit overrides
    def test_legacy_override_spec_is_byte_for_byte(self):
        self.assertEqual(json.dumps(self.legacy_runner().spec()), json.dumps(SPEC_LEGACY_30K))

    def test_unset_policy_strings_are_legacy_byte_for_byte(self):
        row, sim = R.policy_strings("rust_foulplay_det", 30000, 1, PROV)
        self.assertEqual(row, self.ROW_LEGACY_30K)
        self.assertEqual(sim, "showdown-runtime:" + "runtime" * 32)
        self.assertEqual(R.policy_strings("rust_uct_rollout", 10000, 2, PROV)[0],
                         self.ROW_LEGACY_30K.replace("rust_foulplay_det:iterations=30000:samples=1",
                                                     "rust_uct_rollout:iterations=10000:samples=2"))

    def test_legacy_override_policy_row_and_note_match_historical_format(self):
        row, note = self.row_and_note(self.legacy_runner().register(self.con))
        self.assertEqual(row, self.ROW_LEGACY_30K)
        self.assertEqual(note, json.dumps({"labeler": "rust_foulplay_det", "iterations": 30000, "samples": 1,
                                           "sha256": PROV, "issue": 418}))

    def test_preview_iterations_implicitly_disables_default_leads_first(self):
        r = self.runner(iterations=30000, preview_iterations=10000, lazy_expand=False)
        self.assertEqual(r.spec(), {**SPEC_LEGACY_30K, "previewIterations": 10000})
        row, note = self.row_and_note(r.register(self.con))
        self.assertEqual(row, self.ROW_LEGACY_30K + ":preview_iterations=10000")
        self.assertEqual(json.loads(note)["preview_iterations"], 10000)

    def test_preview_iterations_equal_to_turn_iterations_share_legacy_row(self):
        r = self.runner(iterations=30000, preview_iterations=30000, lazy_expand=False)
        self.assertEqual(r.spec(), {**SPEC_LEGACY_30K, "previewIterations": 30000})
        self.assertEqual(r.register(self.con), self.legacy_runner().register(self.con))

    def test_leads_first_sends_and_records_the_engine_default_budgets(self):
        r = self.legacy_runner(preview_leads_first=True)
        self.assertEqual(r.spec(), {**SPEC_LEGACY_30K, "previewLeadsFirst": True,
                                    "previewLeadIters": 2500, "previewBackIters": 500})
        row, note = self.row_and_note(r.register(self.con))
        self.assertEqual(row, self.ROW_LEGACY_30K + ":preview=leadsfirst:lead=2500:back=500")
        note = json.loads(note)
        self.assertEqual((note["preview"], note["lead"], note["back"]), ("leadsfirst", 2500, 500))
        # unset budgets and the explicit engine defaults are one search, so one row
        self.assertEqual(self.legacy_runner(preview_leads_first=True, preview_lead_iters=2500,
                                            preview_back_iters=500).register(self.con), r.register(self.con))

    def test_leads_first_with_its_own_budgets(self):
        r = self.legacy_runner(preview_leads_first=True, preview_lead_iters=5000, preview_back_iters=1000)
        self.assertEqual(r.spec(), {**SPEC_LEGACY_30K, "previewLeadsFirst": True,
                                    "previewLeadIters": 5000, "previewBackIters": 1000})
        self.assertEqual(self.row_and_note(r.register(self.con))[0],
                         self.ROW_LEGACY_30K + ":preview=leadsfirst:lead=5000:back=1000")

    def test_lazy_expand_reaches_spec_row_and_note(self):
        r = self.legacy_runner(lazy_expand=True)
        self.assertEqual(r.spec(), {**SPEC_LEGACY_30K, "lazyExpand": True})
        row, note = self.row_and_note(r.register(self.con))
        self.assertEqual(row, self.ROW_LEGACY_30K + ":lazy_expand=1")
        self.assertEqual(json.loads(note)["lazy_expand"], 1)

    def test_lazy_expand_off_is_not_sent(self):
        self.assertNotIn("lazyExpand", self.runner(lazy_expand=False).spec())

    def test_every_arm_of_653_and_710_gets_its_own_row(self):
        arms = [
            {"iterations": 30000, "preview_leads_first": False, "lazy_expand": False},
            {"iterations": 10000, "preview_leads_first": False, "lazy_expand": False},
            {"iterations": 30000, "preview_leads_first": True, "lazy_expand": False},
            {"iterations": 30000, "preview_leads_first": False, "lazy_expand": True},
            {"iterations": 30000, "preview_iterations": 10000, "lazy_expand": False},
            {"iterations": 30000, "preview_leads_first": True, "lazy_expand": True},
            {"iterations": 30000, "preview_iterations": 10000, "lazy_expand": True},
            {},  # #712 default: 10,000 turns + leads-first 2,500+500 + lazy_expand
        ]
        ids = [self.runner(**arm).register(self.con) for arm in arms]
        self.assertEqual(len(set(ids)), len(arms))

    def test_battles_land_under_the_options_row(self):
        r = self.runner()
        own = r.register(self.con)
        with self.con:
            ids = [self.con.execute(
                "INSERT INTO team (format_id, canon_hash, paste, species_key, base_key, origin, grid_hash, legal) "
                "VALUES ('f', ?, ?, ?, ?, 'test', ?, 1)", (n, paste(n), n, n, f"grid-{n}")).lastrowid for n in "ab"]
        r(self.con, [{"row": ids[0], "schedule": [ids[1]]}], seed=1, policy_id=own)
        with self.assertRaises(ValueError):           # a legacy runner may not add to the default row
            self.legacy_runner()(self.con, [{"row": ids[0], "schedule": [ids[1]]}], seed=1, policy_id=own)

    def test_leads_first_with_preview_iterations_is_refused(self):
        with self.assertRaisesRegex(ValueError, "preview_iterations and preview_leads_first both set"):
            self.runner(preview_iterations=10000, preview_leads_first=True)
        with self.assertRaisesRegex(ValueError, "both set"):
            R.policy_strings("rust_foulplay_det", 30000, 1, PROV, preview_iterations=10000, preview_leads_first=True)

    def test_stage_budgets_need_leads_first(self):
        with self.assertRaisesRegex(ValueError, "need preview_leads_first"):
            self.runner(preview_leads_first=False, preview_lead_iters=2500)

    def test_out_of_range_budgets_are_refused(self):
        for kw in ({"preview_iterations": 0}, {"preview_leads_first": True, "preview_lead_iters": 0},
                   {"preview_leads_first": True, "preview_back_iters": 1_000_001}):
            with self.subTest(**kw), self.assertRaises(ValueError):
                self.runner(**kw)

    def test_leads_first_needs_a_policy_whose_preview_honours_it(self):
        # default rust_uct_rollout disables leads-first automatically; explicit preview_leads_first=True fails
        uct = self.runner(policy="rust_uct_rollout")
        self.assertFalse(uct.search["preview_leads_first"])
        self.assertTrue(uct.search["lazy_expand"])
        with self.assertRaisesRegex(ValueError, "leads_first"):
            self.runner(policy="rust_uct_rollout", preview_leads_first=True)

    def test_showdown_rs_referee_is_opt_in_and_isolated(self):
        with self.assertRaisesRegex(ValueError, "referee"):
            self.runner(referee="unknown")
        node_runner = self.runner()
        rs_runner = self.runner(referee="showdown-rs")
        pid_node = node_runner.register(self.con)
        pid_rs = rs_runner.register(self.con)
        self.assertNotEqual(pid_node, pid_rs)
        row_rs, sim_rs = rs_runner.policy_strings()
        self.assertIn("agent=showdown-core", row_rs)
        self.assertEqual(sim_rs, "showdown-core:" + PROV["runtime"])
        # showdown-rs skips Node runtime & JS agent checks when hashing live inputs
        bin_f = Path(self.d.name) / "rust-battle-runner"
        dex_f = Path(self.d.name) / "dex.json"
        spreads_f = Path(self.d.name) / "spreads.json"
        bin_f.write_bytes(b"\x00lazyExpand\x00")
        dex_f.write_text("{}")
        spreads_f.write_text("{}")
        with mock.patch.object(R, "REFEREE_BIN", bin_f), \
             mock.patch.object(R, "DEX", dex_f), \
             mock.patch.object(R, "SPREADS", spreads_f), \
             mock.patch.object(R, "RUNTIME", Path(self.d.name) / "missing-runtime"), \
             mock.patch.object(R, "AGENT_SOURCE", Path(self.d.name) / "missing-agent.cjs"), \
             mock.patch("shutil.which", lambda _: None):
            real_rs = R.RustMatchupRunner(referee="showdown-rs", check_spreads=False,
                                          evidence=Path(self.d.name) / "ev_rs")
            row_live, sim_live = real_rs.policy_strings()
            self.assertTrue(sim_live.startswith("showdown-core:"))
            self.assertIn("agent=showdown-core", row_live)

        # Missing binary during snapshot reports the Rust referee build command, not Node/Showdown runtime
        missing_bin = Path(self.d.name) / "missing-referee"
        with mock.patch.object(R, "REFEREE_BIN", missing_bin), \
             mock.patch.object(R, "DEX", dex_f), \
             mock.patch.object(R, "SPREADS", spreads_f):
            rs_missing = R.RustMatchupRunner(referee="showdown-rs", check_spreads=False)
            with self.assertRaisesRegex(FileNotFoundError, r"Rust referee binary.*--referee") as ctx:
                rs_missing.snapshot(Path(self.d.name) / "snap_missing")
            self.assertNotIn("Showdown runtime", str(ctx.exception))

        # showdown-rs handles one battle per worker process, so concurrency > 1 is refused
        with self.assertRaisesRegex(ValueError, "concurrency"):
            self.runner(referee="showdown-rs", concurrency=2)

    def test_build_engine_referee_input_hash_tracks_encoded_rustflags(self):
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import build_engine as BE
        with mock.patch.object(BE, "rustc_version", return_value={"rustc": "1.0.0"}):
            with mock.patch.dict(os.environ, {"CARGO_ENCODED_RUSTFLAGS": ""}, clear=False):
                h1 = BE._referee_input_hash()
            with mock.patch.dict(os.environ, {"CARGO_ENCODED_RUSTFLAGS": "-Ctarget-cpu=native"}, clear=False):
                h2 = BE._referee_input_hash()
        self.assertNotEqual(h1, h2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
