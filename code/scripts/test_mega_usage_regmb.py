"""Regression test for Mega Evolution usage in Pokémon Champions VGC 2026 Regulation M-B.

Plays deterministic Regulation M-B doubles battles between four real top-50 Mega-bearing teams
under the Rust search policies (`rust_foulplay_det` and `rust_uct_rollout`) and verifies that:
  1. Teams consistently bring and Mega Evolve their Mega Stone holders (`mega_ever / team_games`).
  2. Once a Mega-capable Pokémon reaches the field (`canMegaEvo`), the search engine actually
     clicks Mega Evolution (`mega_ever / ever_eligible`) and does so promptly on the first
     eligible turn (`mega_first_turn / ever_eligible`).
  3. Zero invalid choices or Showdown fallbacks occur (`fallbacks == 0`).

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_mega_usage_regmb.py
    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_mega_usage_regmb.py --audit --policy rust_foulplay_det
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "code" / "src"
sys.path.insert(0, str(SRC_DIR))
import rust_matchup_runner as RMR

FIXTURE_TEAMS = {
    "aerodactyl_charizard_y": """Aerodactyl @ Aerodactylite
Ability: Unnerve
Level: 50
EVs: 28 HP / 11 Atk / 9 Def / 1 SpD / 17 Spe
Jolly Nature
- Ice Fang
- Rock Slide
- Tailwind
- Wide Guard

Charizard @ Charizardite Y
Ability: Blaze
Level: 50
EVs: 24 HP / 16 Def / 9 SpA / 17 Spe
Modest Nature
- Heat Wave
- Protect
- Solar Beam
- Weather Ball

Garchomp @ Life Orb
Ability: Rough Skin
Level: 50
EVs: 32 Atk / 1 Def / 1 SpD / 32 Spe
Jolly Nature
- Dragon Claw
- Earthquake
- Protect
- Stomping Tantrum

Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Impish Nature
- Darkest Lariat
- Fake Out
- Flare Blitz
- Parting Shot

Kingambit @ Focus Sash
Ability: Defiant
Level: 50
EVs: 13 HP / 25 Atk / 1 Def / 1 SpD / 26 Spe
Adamant Nature
- Iron Head
- Kowtow Cleave
- Protect
- Sucker Punch

Sylveon @ Fairy Feather
Ability: Pixilate
Level: 50
EVs: 18 HP / 10 Def / 21 SpA / 17 Spe
Modest Nature
- Detect
- Hyper Beam
- Hyper Voice
- Quick Attack
""",
    "kangaskhan_sun_tr": """Basculegion @ Choice Scarf
Ability: Adaptability
Level: 50
EVs: 1 HP / 32 Atk / 1 Def / 32 Spe
Jolly Nature
- Aqua Jet
- Flip Turn
- Last Respects
- Wave Crash

Farigiraf @ Colbur Berry
Ability: Armor Tail
Level: 50
EVs: 32 HP / 1 Def / 20 SpA / 13 SpD
Quiet Nature
- Hyper Voice
- Protect
- Psychic
- Trick Room

Kangaskhan @ Kangaskhanite
Ability: Scrappy
Level: 50
EVs: 32 HP / 20 Def / 10 SpD / 4 Spe
Adamant Nature
- Double-Edge
- Fake Out
- Low Kick
- Sucker Punch

Kommo-o @ Haban Berry
Ability: Overcoat
Level: 50
EVs: 5 HP / 1 Def / 30 SpA / 1 SpD / 29 Spe
Modest Nature
- Aura Sphere
- Clanging Scales
- Clangorous Soul
- Protect

Torkoal @ Charcoal
Ability: Drought
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Quiet Nature
- Earth Power
- Eruption
- Protect
- Weather Ball

Vileplume @ Focus Sash
Ability: Chlorophyll
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- After You
- Energy Ball
- Sleep Powder
- Sludge Bomb
""",
    "floette_gengar": """Floette-Eternal @ Floettite
Ability: Flower Veil
Level: 50
EVs: 26 HP / 2 Def / 16 SpA / 22 Spe
Modest Nature
- Dazzling Gleam
- Light of Ruin
- Moonblast
- Protect

Garchomp @ Life Orb
Ability: Rough Skin
Level: 50
EVs: 4 HP / 30 Atk / 32 Spe
Jolly Nature
- Dragon Claw
- Protect
- Rock Slide
- Stomping Tantrum

Gengar @ Gengarite
Ability: Cursed Body
Level: 50
EVs: 24 HP / 11 Def / 1 SpA / 1 SpD / 29 Spe
Modest Nature
- Disable
- Protect
- Shadow Ball
- Sludge Bomb

Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 30 HP / 21 Def / 7 SpD / 8 Spe
Relaxed Nature
- Burning Jealousy
- Darkest Lariat
- Fake Out
- Parting Shot

Kingambit @ Chople Berry
Ability: Defiant
Level: 50
EVs: 32 HP / 25 Atk / 4 Def / 5 Spe
Adamant Nature
- Iron Head
- Kowtow Cleave
- Low Kick
- Sucker Punch

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Encore
- Moonblast
- Protect
- Tailwind
""",
    "floette_swampert_rain": """Archaludon @ Leftovers
Ability: Stamina
Level: 50
EVs: 22 HP / 2 Def / 15 SpA / 19 SpD / 8 Spe
Modest Nature
- Dragon Pulse
- Electro Shot
- Flash Cannon
- Protect

Floette-Eternal @ Floettite
Ability: Flower Veil
Level: 50
EVs: 2 HP / 27 Def / 5 SpA / 32 Spe
Modest Nature
- Calm Mind
- Dazzling Gleam
- Moonblast
- Protect

Grimmsnarl @ Light Clay
Ability: Prankster
Level: 50
EVs: 32 HP / 19 Def / 15 SpD
Careful Nature
- Light Screen
- Parting Shot
- Reflect
- Spirit Break

Pelipper @ Focus Sash
Ability: Drizzle
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Modest Nature
- Hurricane
- Protect
- Tailwind
- Weather Ball

Sinistcha @ Sitrus Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 19 Def / 15 SpD
Bold Nature
- Life Dew
- Matcha Gotcha
- Rage Powder
- Trick Room

Swampert @ Swampertite
Ability: Damp
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Earthquake
- Ice Punch
- Protect
- Wave Crash
""",
}

NODE_AUDIT_SCRIPT = r"""
'use strict';
const path = require('path');
const crypto = require('crypto');
const fs = require('fs');
const {Agent, RT, FORMAT} = require(process.env.FOUL_PLAY_AGENT_JS);
const {closeRustClient} = require(process.env.RUST_CLIENT_JS);
const {BattleStream, getPlayerStreams, Teams} = require(path.join(RT, 'dist/sim'));
const {TeamValidator} = require(path.join(RT, 'dist/sim/team-validator'));

const spreads = process.env.FOUL_PLAY_SPREADS ? require(path.resolve(process.env.FOUL_PLAY_SPREADS)) : {};
function seed4(n) {
  const bytes = crypto.createHash('sha256').update(String(n)).digest();
  return [0, 2, 4, 6].map(i => bytes.readUInt16BE(i));
}

async function runGame(job) {
  const format = job.format || FORMAT;
  const parsed = [Teams.import(job.a), Teams.import(job.b)];
  for (const team of parsed) {
    const errs = new TeamValidator(format).validateTeam(team);
    if (errs) throw new Error(errs.join('; '));
  }
  const stream = new BattleStream(), streams = getPlayerStreams(stream);
  const pastes = {p1: job.a, p2: job.b};
  const sideStats = {
    p1: {everEligible: false, firstEligibleMega: null, firstEligibleWasAttack: null, megaEvents: 0, preMega: false, fallbacks: 0},
    p2: {everEligible: false, firstEligibleMega: null, firstEligibleWasAttack: null, megaEvents: 0, preMega: false, fallbacks: 0},
  };
  let turns = 0, winner = null;
  const agents = {};
  const tasks = ['p1', 'p2'].map(async (side, k) => {
    const agent = new Agent({...job.spec, side, paste: pastes[side], spreads, format, seed: (job.seed * 2 + k) >>> 0});
    agents[side] = agent;
    for await (const chunk of streams[side]) {
      if (chunk.includes('|error|[')) {
        if (chunk.includes('|error|[Invalid choice]')) {
          sideStats[side].fallbacks++;
          await streams[side].write('default');
        }
        continue;
      }
      agent.receive(chunk);
      const req = agent.view.request;
      const canMega = Boolean(req && req.active && req.active.some(a => a && a.canMegaEvo));
      await new Promise(r => setImmediate(r));
      const choice = await agent.decideAsync();
      if (choice) {
        if (canMega && !sideStats[side].everEligible) {
          sideStats[side].everEligible = true;
          sideStats[side].firstEligibleMega = /\bmega\b/.test(choice);
          sideStats[side].firstEligibleWasAttack = !choice.split(',').every(part => part.trim().startsWith('switch '));
        }
        await streams[side].write(choice);
      }
    }
  });
  tasks.push((async () => {
    for await (const chunk of streams.omniscient) {
      for (const line of chunk.split('\n')) {
        if (line.startsWith('|turn|')) {
          turns = Number(line.split('|')[2]);
          if (turns > 120) await streams.omniscient.write('>forcetie');
        } else if (line.startsWith('|-mega|')) {
          const side = line.split('|')[2].slice(0, 2);
          if (sideStats[side]) sideStats[side].megaEvents++;
        } else if (line.startsWith('|switch|')) {
          const parts = line.split('|');
          const side = parts[2].slice(0, 2);
          if (sideStats[side] && /-Mega\b/.test(parts[3] || '')) sideStats[side].preMega = true;
        } else if (line.startsWith('|win|')) {
          winner = line.slice(5) === 'Candidate' ? 'p1' : 'p2';
        }
      }
    }
  })());
  await streams.omniscient.write(
    `>start ${JSON.stringify({formatid: format, seed: seed4(job.seed)})}\n` +
    `>player p1 ${JSON.stringify({name: 'Candidate', team: Teams.pack(parsed[0])})}\n` +
    `>player p2 ${JSON.stringify({name: 'Opponent', team: Teams.pack(parsed[1])})}`
  );
  await streams.omniscient.write('>show-openteamsheets');
  await Promise.all(tasks);
  await stream.writeEnd();
  return {id: job.id, turns, winner, sides: sideStats};
}

(async () => {
  const jobs = JSON.parse(fs.readFileSync(0, 'utf8'));
  const results = [];
  for (const job of jobs) {
    results.push(await runGame(job));
  }
  closeRustClient();
  process.stdout.write(JSON.stringify(results) + '\n');
})().catch(e => { closeRustClient(); console.error(e.stack || e); process.exit(1); });
"""


def _engine_env(bin_path):
    return {
        **os.environ,
        "SHOWDOWN_RUNTIME": str(RMR.RUNTIME),
        "VGC_FORMAT": RMR.REGMB_FORMAT,
        "FOUL_PLAY_SPREADS": str(RMR.SPREADS),
        "RUST_ENGINE_BIN": str(bin_path),
        "VGC_DEX": str(RMR.DEX),
        "REGMB_DEX": str(RMR.DEX),
        "FOUL_PLAY_AGENT_JS": str(SRC_DIR / "foul_play_doubles.cjs"),
        "RUST_CLIENT_JS": str(SRC_DIR / "rust_engine_client.cjs"),
    }


def _build_fixture_jobs(policy, iterations, games_per_pair=2):
    names = sorted(FIXTURE_TEAMS)
    jobs = []
    idx = 0
    spec = dict(policy=policy, samples=1, ms=1000, previewMs=1000, iterations=iterations)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for g in range(games_per_pair):
                p1, p2 = (names[i], names[j]) if g % 2 == 0 else (names[j], names[i])
                jobs.append(
                    dict(
                        id=f"{p1}-vs-{p2}-{g}",
                        a=FIXTURE_TEAMS[p1],
                        b=FIXTURE_TEAMS[p2],
                        seed=20261209 + idx * 17,
                        spec=spec,
                        format=RMR.REGMB_FORMAT,
                    )
                )
                idx += 1
    return jobs


def _run_node_batch(batch, env):
    proc = subprocess.run(
        ["node", "-e", NODE_AUDIT_SCRIPT],
        input=json.dumps(batch),
        text=True,
        capture_output=True,
        env=env,
        timeout=240,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def summarize_mega_audit(results):
    team_games = 0
    active_mega = 0
    ever_eligible = 0
    mega_when_eligible = 0
    first_turn_mega = 0
    first_attack_eligible = 0
    first_attack_mega = 0
    fallbacks = 0
    for game in results:
        for side in ("p1", "p2"):
            s = game["sides"][side]
            team_games += 1
            fallbacks += int(s["fallbacks"])
            used_mega = s["megaEvents"] > 0 or bool(s["preMega"])
            if used_mega:
                active_mega += 1
            if s["everEligible"]:
                ever_eligible += 1
                if s["megaEvents"] > 0:
                    mega_when_eligible += 1
                if s["firstEligibleMega"]:
                    first_turn_mega += 1
                if s["firstEligibleWasAttack"]:
                    first_attack_eligible += 1
                    if s["firstEligibleMega"]:
                        first_attack_mega += 1
    return dict(
        battles=len(results),
        team_games=team_games,
        active_mega=active_mega,
        active_mega_rate=active_mega / team_games if team_games else 0.0,
        ever_eligible=ever_eligible,
        mega_when_eligible=mega_when_eligible,
        eligible_conversion_rate=mega_when_eligible / ever_eligible if ever_eligible else 0.0,
        first_turn_mega=first_turn_mega,
        first_turn_mega_rate=first_turn_mega / ever_eligible if ever_eligible else 0.0,
        first_attack_eligible=first_attack_eligible,
        first_attack_mega=first_attack_mega,
        first_attack_mega_rate=first_attack_mega / first_attack_eligible if first_attack_eligible else 0.0,
        fallbacks=fallbacks,
    )


def run_mega_usage_audit(policy="rust_foulplay_det", iterations=30000, games_per_pair=2, workers=4, bin_path=None):
    bin_p = Path(bin_path) if bin_path else RMR.BIN
    jobs = _build_fixture_jobs(policy, iterations, games_per_pair=games_per_pair)
    env = _engine_env(bin_p)
    n_workers = max(1, min(workers, len(jobs)))
    batches = [jobs[k::n_workers] for k in range(n_workers)]
    all_results = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(lambda b: _run_node_batch(b, env), batches):
            all_results.extend(res)
    return summarize_mega_audit(all_results)


def _runtime_missing_reason():
    if shutil.which("node") is None:
        return "node is not installed on PATH"
    if not RMR.RUNTIME.exists():
        return f"Showdown runtime not found: {RMR.RUNTIME}"
    if not RMR.BIN.exists():
        return f"Rust engine binary not found: {RMR.BIN}"
    if not RMR.DEX.exists() or not RMR.SPREADS.exists():
        return "Regulation M-B dex or spreads file missing"
    return None


class TestRegMBMegaUsage(unittest.TestCase):
    """Fail if Regulation M-B Mega Evolution usage drops below healthy thresholds."""

    def _assert_healthy(self, summary, *, min_active_rate, min_eligible_conv, min_first_turn):
        self.assertEqual(summary["fallbacks"], 0, f"Unexpected invalid choice fallbacks: {summary}")
        self.assertGreaterEqual(
            summary["active_mega_rate"],
            min_active_rate,
            f"Mega participation dropped below {min_active_rate:.0%}: {summary}",
        )
        self.assertGreaterEqual(summary["ever_eligible"], 16, f"Too few live canMegaEvo turns observed: {summary}")
        self.assertGreaterEqual(
            summary["eligible_conversion_rate"],
            min_eligible_conv,
            f"Live canMegaEvo conversion dropped below {min_eligible_conv:.0%}: {summary}",
        )
        self.assertGreaterEqual(
            summary["first_turn_mega_rate"],
            min_first_turn,
            f"First-eligible-turn Mega rate dropped below {min_first_turn:.0%}: {summary}",
        )

    def test_foul_play_det_mega_usage(self):
        reason = _runtime_missing_reason()
        if reason:
            self.skipTest(reason)
        summary = run_mega_usage_audit(policy="rust_foulplay_det", iterations=30000, games_per_pair=2, workers=4)
        self._assert_healthy(summary, min_active_rate=0.75, min_eligible_conv=0.85, min_first_turn=0.70)

    def test_uct_rollout_mega_usage(self):
        reason = _runtime_missing_reason()
        if reason:
            self.skipTest(reason)
        summary = run_mega_usage_audit(policy="rust_uct_rollout", iterations=30000, games_per_pair=2, workers=4)
        self._assert_healthy(summary, min_active_rate=0.75, min_eligible_conv=0.85, min_first_turn=0.80)


def _run_cli(argv):
    ap = argparse.ArgumentParser(description="Audit or test Regulation M-B Mega Evolution usage.")
    ap.add_argument("--audit", action="store_true", help="Print JSON summary instead of running unittest.")
    ap.add_argument("--policy", default="rust_foulplay_det", choices=RMR.POLICIES)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--games-per-pair", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bin", default=None)
    args = ap.parse_args(argv)
    if args.audit:
        summary = run_mega_usage_audit(
            policy=args.policy,
            iterations=args.iterations,
            games_per_pair=args.games_per_pair,
            workers=args.workers,
            bin_path=args.bin,
        )
        print(json.dumps(summary, indent=2))
        return 0
    return None


if __name__ == "__main__":
    if "--audit" in sys.argv:
        raise SystemExit(_run_cli(sys.argv[1:]))
    unittest.main()
