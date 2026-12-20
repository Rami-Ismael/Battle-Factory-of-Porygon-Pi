"""Foul Play for doubles (src/foul_play_doubles.cjs) on this laptop's pinned Showdown runtime.

Needs ~/vgc-data (runtime and matchup database), so it stays off scripts/ci_tests.txt.
Run: /tmp/vgc-pilot/.venv/bin/python scripts/test_foul_play_doubles.py
"""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
SRC = CODE / "src"
DB = Path.home() / "vgc-data" / "matchup_regmb.sqlite"
REGF_DB = Path.home() / "vgc-data" / "matchup_regf.sqlite"
REGF_DEX = CODE / "data" / "regf-dex.json"
REGF_SPREADS = CODE / "data" / "foul-play-doubles-regf-spreads.json"
RUNTIME = Path.home() / "vgc-data" / "battle-evaluations" / "runtime"


def meta_teams(n):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute("SELECT t.paste FROM team t JOIN team_set s ON s.team_id = t.team_id "
                       "WHERE s.set_name = 'top50' ORDER BY t.team_id LIMIT ?", (n,)).fetchall()
    con.close()
    return [r[0] for r in rows]


def regf_meta_teams(n):
    con = sqlite3.connect(f"file:{REGF_DB}?mode=ro", uri=True)
    rows = con.execute("SELECT t.paste FROM team t JOIN team_set s ON s.team_id = t.team_id "
                       "WHERE s.set_name = 'meta50_sample' ORDER BY t.team_id LIMIT ?", (n,)).fetchall()
    con.close()
    return [r[0] for r in rows]


@unittest.skipUnless(RUNTIME.exists() and DB.exists(), "needs this laptop's Showdown runtime and matchup database")
class FoulPlayDoubles(unittest.TestCase):
    def test_illusion_break_keeps_the_hp_the_disguise_showed(self):
        """Showdown's replace line (Illusion broken) carries no HP: the view must not parse one, and the revealed
        Zoroark keeps the HP, boosts and switch turn its disguise showed. 61 of 98 battles of pilot team 385255
        (#447) crashed here."""
        script = """
const {View} = require(process.argv[1]);
const v = new View('p1', process.argv[2]);
for (const l of ['|turn|1', '|switch|p2a: Wyrdeer|Wyrdeer, L50, M|100/100', '|-damage|p2a: Wyrdeer|43/100',
                 '|-boost|p2a: Wyrdeer|atk|1', '|turn|2', '|replace|p2a: Zoroark|Zoroark-Hisui, L50, M',
                 '|-end|p2a: Zoroark|Illusion']) v.line(l);
const z = v.active.p2[0];
console.log(JSON.stringify({species: z.species, frac: z.frac, atk: z.boosts.atk, switched: z.switchedTurn}));
"""
        paste = meta_teams(1)[0]
        out = subprocess.run(["node", "-e", script, str(SRC / "foul_play_doubles.cjs"), paste],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-800:])
        got = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(got["species"], "Zoroark-Hisui")
        self.assertAlmostEqual(got["frac"], 0.435, places=3)
        self.assertEqual((got["atk"], got["switched"]), (1, 1))

    def test_rebuilt_battle_matches_real_battle(self):
        """Every visible field of the searched battle equals the real one at every decision."""
        with tempfile.TemporaryDirectory() as tmp:
            teams = Path(tmp) / "teams.json"
            teams.write_text(json.dumps(meta_teams(8)))
            out = subprocess.run(["node", str(SRC / "foul_play_doubles_audit.cjs"), str(teams), "8", "3"],
                                 capture_output=True, text=True, timeout=600, check=True)
        audit = json.loads(out.stdout)
        self.assertGreater(audit["decisions"], 100)
        self.assertEqual(audit["errors"], [])
        self.assertEqual(audit["unbuilt"], 0)
        checks = sum(audit["checks"].values())
        wrong = sum(audit["mismatches"].values())
        # Mid-turn switch decisions can miss a Protect counter (documented gap); nothing else may differ.
        other = {k: v for k, v in audit["mismatches"].items() if k not in ("volatile stall", "fake out window")}
        self.assertEqual(other, {}, audit["examples"][:5])
        self.assertLess(wrong, checks * 0.001)

    def test_foul_play_battle_completes_without_fallbacks(self):
        """A short Foul Play battle against random play finishes with every choice accepted."""
        a, b = meta_teams(2)
        proc = subprocess.Popen(["node", str(SRC / "foul_play_doubles_runner.cjs")], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True)
        self.assertEqual(json.loads(proc.stdout.readline())["kind"], "ready")
        job = dict(kind="start", id="t", a=a, b=b, seed=5, p1={"policy": "foulplay", "samples": 2, "ms": 40,
                   "previewMs": 80}, p2={"policy": "random"})
        proc.stdin.write(json.dumps(job) + "\n")
        proc.stdin.flush()
        while True:
            message = json.loads(proc.stdout.readline())
            if message["kind"] in ("result", "error"):
                break
        proc.stdin.close()
        proc.wait(timeout=30)
        self.assertEqual(message["kind"], "result", message)
        self.assertIn(message["winner"], ("p1", "p2", None))
        stats = message["stats"]["p1"]
        self.assertGreater(stats["iterations"], 0)
        self.assertEqual(stats["fallbacks"], 0, stats.get("rejected"))

    def test_rust_doubles_engine_battle_and_audit(self):
        """Rust Reg M-B doubles engine completes battles with zero fallbacks and passes differential audit."""
        rust_bin = CODE / "rust" / "poke-engine-doubles" / "target" / "release" / "poke-engine-doubles"
        if not rust_bin.exists():
            self.skipTest("Rust poke-engine-doubles binary not built")
        audit_out = subprocess.run(["node", str(CODE / "scripts" / "audit_rust_vs_showdown.cjs")],
                                   cwd=CODE, capture_output=True, text=True, timeout=120, check=True)
        audit = json.loads(audit_out.stdout)
        self.assertGreaterEqual(audit["turns"], 100)
        self.assertLess(audit["mean_abs_hp_frac_error"], 0.08)
        self.assertGreater(audit["faint_agreement"], 0.93)
        a, b = meta_teams(2)
        for pol in ("rust_foulplay_doubles", "rust_foulplay_joint", "rust_uct_rollout", "rust_montecarlo"):
            proc = subprocess.Popen(["node", str(SRC / "foul_play_doubles_runner.cjs")], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, text=True)
            self.assertEqual(json.loads(proc.stdout.readline())["kind"], "ready")
            job = dict(kind="start", id="r", a=a, b=b, seed=9,
                       p1={"policy": pol, "samples": 1, "ms": 30, "previewMs": 50}, p2={"policy": "random"})
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            while True:
                message = json.loads(proc.stdout.readline())
                if message["kind"] in ("result", "error"):
                    break
            proc.stdin.close()
            proc.wait(timeout=30)
            self.assertEqual(message["kind"], "result", message)
            self.assertGreater(message["stats"]["p1"]["iterations"], 5000)
            self.assertEqual(message["stats"]["p1"]["fallbacks"], 0)


@unittest.skipUnless(
    RUNTIME.exists() and REGF_DB.exists() and REGF_DEX.exists(),
    "needs Showdown runtime, Reg F matchup DB, and regf-dex.json",
)
class FoulPlayDoublesRegF(unittest.TestCase):
    def test_regf_rebuilt_battle_tracks_unburden_volatile(self):
        """Rebuilt gen9vgc2024regf battle restores the unburden volatile on White Herb consumption and Knock Off,
        clears it on switch-out, and forwards it through serializeBattle."""
        script = r"""
const path = require('path');
const {Agent, Spreads, determinize, mulberry, RT} = require(process.argv[1]);
const {serializeBattle} = require(process.argv[2]);
const {BattleStream, getPlayerStreams, Teams} = require(path.join(RT, 'dist/sim'));

const pasteA = [
  'Sneasler @ White Herb\nAbility: Unburden\nLevel: 50\nTera Type: Fighting\n- Protect\n- Close Combat',
  'Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\nTera Type: Fire\n- Knock Off\n- Protect',
  'Blissey @ Leftovers\nAbility: Natural Cure\nLevel: 50\nTera Type: Normal\n- Protect',
  'Amoonguss @ Rocky Helmet\nAbility: Regenerator\nLevel: 50\nTera Type: Water\n- Protect',
].join('\n\n');
const pasteB = [
  'Sneasler @ Focus Sash\nAbility: Unburden\nLevel: 50\nTera Type: Fighting\n- Protect\n- Tackle',
  'Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\nTera Type: Fire\n- Protect',
  'Blissey @ Leftovers\nAbility: Natural Cure\nLevel: 50\nTera Type: Normal\n- Protect',
  'Amoonguss @ Rocky Helmet\nAbility: Regenerator\nLevel: 50\nTera Type: Water\n- Protect',
].join('\n\n');

(async () => {
  const format = 'gen9vgc2024regf';
  const stream = new BattleStream(), streams = getPlayerStreams(stream);
  const p1 = new Agent({side: 'p1', paste: pasteA, policy: 'random', seed: 1, spreads: {}, format});
  const p2 = new Agent({side: 'p2', paste: pasteB, policy: 'random', seed: 2, spreads: {}, format});
  const sp = new Spreads({}, format), rng = mulberry(7);
  // Turn 0 (preview): lead Sneasler + Incineroar (p1 Sneasler eats White Herb from p2 Intimidate; p2 Sneasler keeps Focus Sash)
  // Turn 1: p1 switches Sneasler out & Incineroar Knocks Off p2 Sneasler's Focus Sash; p2 Sneasler uses Tackle on Incineroar
  // Turn 2: p1 switches Sneasler back in (no Unburden); p2 switches Sneasler out
  // Turn 3: p2 switches Sneasler back in (no Unburden)
  const plan = [
    ['team 1234', 'team 1234'],
    ['switch 3, move 1 1', 'move 2 2, move 1'],
    ['switch 3, move 2', 'switch 3, move 1'],
    ['move 1, move 2', 'switch 3, move 1'],
  ];
  const snaps = [];
  const nextReq = async (side, agent) => {
    for await (const chunk of streams[side]) {
      agent.receive(chunk);
      if (chunk.includes('|request|') && agent.view.request && !agent.view.request.wait) return agent.view.request;
    }
    return null;
  };
  const pack = p => Teams.pack(Teams.import(p));
  await streams.omniscient.write(
    `>start ${JSON.stringify({formatid: format, seed: [1, 2, 3, 4]})}\n` +
    `>player p1 ${JSON.stringify({name: 'A', team: pack(pasteA)})}\n` +
    `>player p2 ${JSON.stringify({name: 'B', team: pack(pasteB)})}\n` +
    '>show-openteamsheets'
  );
  for (let step = 0; step <= plan.length; step++) {
    const [r1, r2] = await Promise.all([nextReq('p1', p1), nextReq('p2', p2)]);
    if (!r1 || !r2) break;
    if (!r1.teamPreview && stream.battle) {
      const built = determinize(p1.view, sp, null, rng, format);
      const wire = serializeBattle(built);
      const check = (b, sIdx) => {
        const mon = b.sides[sIdx].pokemon.find(p => p.species.id === 'sneasler');
        return {active: !!(mon && mon.isActive), unburden: !!(mon && mon.volatiles.unburden), item: mon ? mon.item : ''};
      };
      const wireHas = (sIdx) => {
        const m = wire.sides[sIdx].mons.find(x => x.species === 'sneasler');
        return !!(m && m.volatiles.includes('unburden'));
      };
      snaps.push({
        turn: p1.view.turn,
        real: [check(stream.battle, 0), check(stream.battle, 1)],
        built: [check(built, 0), check(built, 1)],
        wire: [wireHas(0), wireHas(1)],
      });
    }
    if (step < plan.length) {
      await streams.p1.write(plan[step][0]);
      await streams.p2.write(plan[step][1]);
    } else {
      await streams.omniscient.write('>forcetie');
    }
  }
  await stream.writeEnd();
  console.log(JSON.stringify(snaps));
})().catch(e => { console.error(e); process.exit(1); });
"""
        out = subprocess.run(
            ["node", "-e", script, str(SRC / "foul_play_doubles.cjs"), str(SRC / "rust_engine_client.cjs")],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(out.returncode, 0, out.stderr[-1200:])
        snaps = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(len(snaps), 4, snaps)
        # Turn 1: p1 Sneasler consumed White Herb -> unburden active; p2 Sneasler still holds Focus Sash -> inactive.
        self.assertEqual((snaps[0]["real"][0]["unburden"], snaps[0]["real"][1]["unburden"]), (True, False))
        self.assertEqual((snaps[0]["built"][0]["unburden"], snaps[0]["built"][1]["unburden"]), (True, False))
        self.assertEqual(snaps[0]["wire"], [True, False])
        # Turn 2: p1 Sneasler switched out; p2 Sneasler lost Focus Sash to Knock Off -> unburden active.
        self.assertEqual((snaps[1]["real"][0]["unburden"], snaps[1]["real"][1]["unburden"]), (False, True))
        self.assertEqual((snaps[1]["built"][0]["unburden"], snaps[1]["built"][1]["unburden"]), (False, True))
        self.assertEqual(snaps[1]["wire"], [False, True])
        # Turn 3: p1 Sneasler back in with no item -> unburden MUST be false; p2 Sneasler switched out.
        self.assertTrue(snaps[2]["real"][0]["active"] and snaps[2]["real"][0]["item"] == "")
        self.assertEqual((snaps[2]["real"][0]["unburden"], snaps[2]["built"][0]["unburden"]), (False, False))
        self.assertEqual(snaps[2]["wire"][0], False)
        # Turn 4: p2 Sneasler back in with no item -> unburden MUST be false.
        self.assertTrue(snaps[3]["real"][1]["active"] and snaps[3]["real"][1]["item"] == "")
        self.assertEqual((snaps[3]["real"][1]["unburden"], snaps[3]["built"][1]["unburden"]), (False, False))
        self.assertEqual(snaps[3]["wire"][1], False)

    def test_regf_rebuilt_battle_matches_real_battle_with_terastallization(self):
        """Showdown replay parity audit on gen9vgc2024regf matches every visible field including Terastallization."""
        with tempfile.TemporaryDirectory() as tmp:
            teams = Path(tmp) / "regf_teams.json"
            teams.write_text(json.dumps(regf_meta_teams(12)))
            env = {**os.environ, "FOUL_PLAY_SPREADS": str(REGF_SPREADS)} if REGF_SPREADS.exists() else dict(os.environ)
            out = subprocess.run(
                ["node", str(SRC / "foul_play_doubles_audit.cjs"), str(teams), "12", "11", "--format", "gen9vgc2024regf"],
                capture_output=True, text=True, timeout=600, check=True, env=env,
            )
        audit = json.loads(out.stdout)
        self.assertEqual(audit["format"], "gen9vgc2024regf")
        self.assertGreater(audit["decisions"], 150)
        self.assertEqual(audit["errors"], [])
        self.assertEqual(audit["unbuilt"], 0)
        self.assertGreater(audit["checks"].get("own terastallized", 0), 100)
        self.assertGreater(audit["checks"].get("foe terastallized", 0), 100)
        checks = sum(audit["checks"].values())
        wrong = sum(audit["mismatches"].values())
        other = {k: v for k, v in audit["mismatches"].items() if k not in ("volatile stall", "fake out window")}
        self.assertEqual(other, {}, audit["examples"][:5])
        self.assertLess(wrong, checks * 0.001)

    def test_regf_rust_doubles_engine_battle_and_differential_audit(self):
        """Rust doubles engine plays gen9vgc2024regf with Terastallization, zero fallbacks, and passes differential audit."""
        rust_bin = CODE / "rust" / "poke-engine-doubles" / "target" / "release" / "poke-engine-doubles"
        if not rust_bin.exists():
            self.skipTest("Rust poke-engine-doubles binary not built")
        with tempfile.TemporaryDirectory() as tmp:
            teams = Path(tmp) / "regf_teams.json"
            teams.write_text(json.dumps(regf_meta_teams(20)))
            audit_out = subprocess.run(
                ["node", str(CODE / "scripts" / "audit_rust_vs_showdown.cjs"),
                 "--format", "gen9vgc2024regf", "--dex", str(REGF_DEX), "--teams-json", str(teams), "--games", "20"],
                cwd=CODE, capture_output=True, text=True, timeout=120, check=True,
            )
        audit = json.loads(audit_out.stdout)
        self.assertEqual(audit["format"], "gen9vgc2024regf")
        self.assertGreaterEqual(audit["turns"], 100)
        self.assertGreater(audit["tera_actions"], 10)
        self.assertLess(audit["mean_abs_hp_frac_error"], 0.08)
        self.assertGreater(audit["faint_agreement"], 0.93)

        a, b = regf_meta_teams(2)
        env = {**os.environ, "VGC_FORMAT": "gen9vgc2024regf", "VGC_DEX": str(REGF_DEX)}
        if REGF_SPREADS.exists():
            env["FOUL_PLAY_SPREADS"] = str(REGF_SPREADS)
        for pol in ("rust_foulplay_det", "rust_foulplay_doubles", "rust_foulplay_joint", "rust_uct_rollout"):
            proc = subprocess.Popen(
                ["node", str(SRC / "foul_play_doubles_runner.cjs")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
            )
            self.assertEqual(json.loads(proc.stdout.readline())["kind"], "ready")
            job = dict(kind="start", id="rf", format="gen9vgc2024regf", a=a, b=b, seed=523,
                       p1={"policy": pol, "samples": 1, "ms": 30, "previewMs": 50}, p2={"policy": "random"})
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            while True:
                message = json.loads(proc.stdout.readline())
                if message["kind"] in ("result", "error"):
                    break
            proc.stdin.close()
            proc.wait(timeout=30)
            self.assertEqual(message["kind"], "result", message)
            self.assertGreater(message["stats"]["p1"]["iterations"], 2000)
            self.assertEqual(message["stats"]["p1"]["fallbacks"], 0, message["stats"]["p1"].get("rejected"))

    def test_regf_rust_client_rejects_mismatched_dex_format(self):
        """Passing the Reg M-B dex for a Reg F battle fails fast instead of silently disabling Terastallization."""
        a, b = regf_meta_teams(2)
        env = {**os.environ, "VGC_FORMAT": "gen9vgc2024regf", "VGC_DEX": str(CODE / "data" / "regmb-dex.json")}
        proc = subprocess.Popen(
            ["node", str(SRC / "foul_play_doubles_runner.cjs")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
        )
        self.assertEqual(json.loads(proc.stdout.readline())["kind"], "ready")
        job = dict(kind="start", id="mismatch", format="gen9vgc2024regf", a=a, b=b, seed=7,
                   p1={"policy": "rust_foulplay_det", "samples": 1, "ms": 20, "previewMs": 20},
                   p2={"policy": "random"})
        proc.stdin.write(json.dumps(job) + "\n")
        proc.stdin.flush()
        while True:
            message = json.loads(proc.stdout.readline())
            if message["kind"] in ("result", "error"):
                break
        proc.stdin.close()
        proc.wait(timeout=30)
        self.assertEqual(message["kind"], "error", message)
        self.assertIn("does not match battle format", message["error"])

    @unittest.skipUnless(REGF_SPREADS.exists(), "needs Reg F spreads dataset")
    def test_regf_rust_matchup_runner_live_end_to_end(self):
        """RustMatchupRunner plays live gen9vgc2024regf battles into an isolated Reg F SQLite database."""
        sys.path.insert(0, str(SRC))
        import matchup_db as M
        import rust_matchup_runner as R
        src = sqlite3.connect(f"file:{REGF_DB}?mode=ro", uri=True)
        rows_data = src.execute(
            "SELECT t.paste FROM team t JOIN team_set s ON s.team_id=t.team_id "
            "WHERE s.set_name='meta50_sample' ORDER BY t.team_id LIMIT 4"
        ).fetchall()
        src.close()
        with tempfile.TemporaryDirectory() as tmp:
            con = M.connect(Path(tmp) / "regf_live.sqlite", format_id=R.REGF_FORMAT)
            tids = [M.add_team(con, p, "test", format_id=R.REGF_FORMAT)[0] for (p,) in rows_data]
            with con:
                con.execute("UPDATE team SET legal=1")
                for t in tids[2:]:
                    con.execute("INSERT INTO team_set VALUES ('meta50_sample', ?, 1)", (t,))
            runner = R.RustMatchupRunner(
                "rust_foulplay_det", samples=1, iterations=2000, workers=2, concurrency=1,
                format_id=R.REGF_FORMAT, evidence=Path(tmp) / "ev",
            )
            pid = runner.register(con)
            ran = M.ensure(con, pid, tids[:2], tids[2:], 2, seed=523, runner=runner, note="regf live test")
            self.assertEqual(ran, 8)
            self.assertEqual((runner.last["errors"], runner.last["fallbacks"]), (0, 0))
            self.assertEqual(con.execute("SELECT SUM(battles) FROM cell WHERE policy_id=?", (pid,)).fetchone()[0], 8)
            con.close()


class MatchBudgetFlags(unittest.TestCase):
    """foul_play_doubles_battles.py match: per-side turn and Team Preview budgets (no runtime needed)."""

    def budgets(self, *flags):
        sys.path.insert(0, str(SRC))
        import foul_play_doubles_battles as B
        args = B.make_parser().parse_args(["match", "rust_foulplay_det", "rust_foulplay_det", "--out", "unused", *flags])
        return [B.side_budget(args, side) for side in ("x", "y")]

    def test_turn_and_preview_budgets_are_set_per_side(self):
        x, y = self.budgets("--iterations", "30000", "--x-iterations", "10000", "--x-preview-iterations", "30000")
        self.assertEqual(x["agent"], {"iterations": 10000, "previewIterations": 30000})
        self.assertEqual(y["agent"], {"iterations": 30000, "previewIterations": 30000})
        self.assertEqual((x["record"]["iterations"], x["record"]["preview_iterations"]), (10000, 30000))

    def test_lazy_expand_is_sent_and_recorded_for_its_side_only(self):
        x, y = self.budgets("--iterations", "30000", "--x-lazy-expand")
        self.assertEqual(x["agent"], {"iterations": 30000, "previewIterations": 30000, "lazyExpand": True})
        self.assertTrue(x["record"]["lazy_expand"])
        self.assertEqual(y["agent"], {"iterations": 30000, "previewIterations": 30000})
        self.assertNotIn("lazy_expand", y["record"])
        sys.path.insert(0, str(SRC))
        import foul_play_doubles_battles as B
        args = B.make_parser().parse_args(["match", "rust_foulplay_joint", "foulplay", "--out", "u", "--x-lazy-expand"])
        with self.assertRaises(SystemExit) as caught:
            B.side_budget(args, "x")
        self.assertIn("--x-lazy-expand needs one of rust_foulplay", str(caught.exception.code))

    def test_leads_first_sends_and_records_its_stage_budgets(self):
        x, y = self.budgets("--iterations", "30000", "--y-preview-leads-first", "--y-preview-back-iters", "800")
        self.assertEqual(x["agent"], {"iterations": 30000, "previewIterations": 30000})
        self.assertEqual(y["agent"], {"iterations": 30000, "previewLeadsFirst": True, "previewLeadIters": 2500,
                                      "previewBackIters": 800})
        self.assertEqual(y["record"], {"policy": "rust_foulplay_det", "iterations": 30000, "preview_leads_first": True,
                                       "early_stop": False, "preview_lead_iters": 2500, "preview_back_iters": 800})

    def test_conflicting_or_ignored_preview_flags_are_rejected(self):
        for flags, message in [
            (("--x-preview-leads-first", "--x-preview-iterations", "30000"),
             "--x-preview-iterations and --x-preview-leads-first both set"),
            (("--y-preview-lead-iters", "100"), "need --y-preview-leads-first"),
            (("--x-preview-leads-first", "--x-preview-lead-iters", "0"), "must be in 1..1000000"),
        ]:
            with self.assertRaises(SystemExit) as caught:
                self.budgets(*flags)
            self.assertIn(message, str(caught.exception.code))
        sys.path.insert(0, str(SRC))
        import foul_play_doubles_battles as B
        args = B.make_parser().parse_args(["match", "rust_montecarlo", "foulplay", "--out", "u", "--x-preview-leads-first"])
        with self.assertRaises(SystemExit) as caught:
            B.side_budget(args, "x")
        self.assertIn("needs one of rust_foulplay", str(caught.exception.code))

    def test_early_stop_is_off_by_default_and_sent_and_recorded_when_on(self):
        x, y = self.budgets("--iterations", "30000", "--samples", "1", "--y-early-stop")
        self.assertNotIn("earlyStop", x["agent"])
        self.assertEqual(x["agent"], {"iterations": 30000, "previewIterations": 30000})
        self.assertFalse(x["record"]["early_stop"])
        self.assertEqual(y["agent"], {"iterations": 30000, "earlyStop": True, "previewIterations": 30000})
        self.assertEqual(y["record"], {"policy": "rust_foulplay_det", "iterations": 30000, "preview_leads_first": False,
                                       "early_stop": True, "preview_iterations": 30000})

    def test_early_stop_is_rejected_where_the_engine_ignores_it_or_it_could_change_the_pick(self):
        for flags, message in [
            (("--samples", "1", "--x-early-stop"), "--x-early-stop needs fixed turn iterations"),
            (("--iterations", "30000", "--y-iterations", "0", "--samples", "1", "--y-early-stop"),
             "--y-early-stop needs fixed turn iterations"),
            (("--iterations", "30000", "--x-early-stop"), "--x-early-stop needs --samples 1"),
        ]:
            with self.assertRaises(SystemExit) as caught:
                self.budgets(*flags)
            self.assertIn(message, str(caught.exception.code))
        sys.path.insert(0, str(SRC))
        import foul_play_doubles_battles as B
        for policy in ("rust_foulplay", "rust_foulplay_joint", "rust_montecarlo", "foulplay_det"):
            args = B.make_parser().parse_args(["match", policy, "rust_foulplay_det", "--out", "u", "--iterations",
                                               "30000", "--samples", "1", "--x-early-stop"])
            with self.assertRaises(SystemExit) as caught:
                B.side_budget(args, "x")
            self.assertIn("--x-early-stop needs one of rust_foulplay_det", str(caught.exception.code))
            self.assertIn(f"X is {policy}", str(caught.exception.code))
        for policy in B.EARLY_STOP_POLICIES:
            args = B.make_parser().parse_args(["match", policy, "rust_foulplay_det", "--out", "u", "--iterations",
                                               "30000", "--samples", "1", "--x-early-stop"])
            self.assertTrue(B.side_budget(args, "x")["agent"]["earlyStop"])

if __name__ == "__main__":
    unittest.main()
