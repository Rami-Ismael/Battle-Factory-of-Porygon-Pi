"""Regression tests for held-item simulation, sensitivity, and leak-free pairing in Regulation M-B.

Covers the failure modes uncovered in #489 and its follow-up audits:
  1. Dead-item classifier covers clean fixtures and all primary dead-item categories.
  2. Spread-table mirroring eliminates the `Spreads.candidates()` pairing leak when swapping
     a live held item to a dead item on the exact same Pokémon.
  3. Replacing a team's Mega Stone with a dead item eliminates Mega Evolution (`|-mega| == 0`)
     and drops real battle win rate against top-50 Regulation M-B opponents.
  4. Live type-resist berries trigger `|-enditem|...|[weaken]` in Showdown while dead resist
     berries trigger 0 times, with zero invalid-choice fallbacks.
  5. Everyday items (`Life Orb`, `Sitrus Berry`) trigger in battle only when equipped.

Usage:
    /tmp/vgc-pilot/.venv/bin/python code/scripts/test_held_item_regmb.py -v
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "code" / "src"
SCRIPTS_DIR = REPO_ROOT / "code" / "scripts"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import item_mismatch_audit as IMA
import paired_item_swap_foul_play_check as PIS
import rust_matchup_runner as RMR
import test_mega_usage_regmb as TMU

TEAM_19_STARAPTOR = """Garchomp @ Life Orb
Ability: Rough Skin
Level: 50
EVs: 2 HP / 30 Atk / 1 Def / 1 SpD / 32 Spe
Jolly Nature
- Dragon Claw
- Earthquake
- Protect
- Rock Slide

Glimmora @ Focus Sash
Ability: Toxic Debris
Level: 50
EVs: 1 HP / 32 SpA / 1 SpD / 32 Spe
Modest Nature
- Earth Power
- Power Gem
- Sludge Bomb
- Spiky Shield

Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 31 HP / 21 Def / 7 SpD / 7 Spe
Impish Nature
- Fake Out
- Flare Blitz
- Parting Shot
- Throat Chop

Sinistcha @ Kasib Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 14 Def / 20 SpD
Bold Nature
- Matcha Gotcha
- Protect
- Rage Powder
- Strength Sap

Staraptor @ Staraptite
Ability: Intimidate
Level: 50
EVs: 32 HP / 2 Atk / 32 Spe
Jolly Nature
- Brave Bird
- Close Combat
- Protect
- Roost

Whimsicott @ Fairy Feather
Ability: Prankster
Level: 50
EVs: 32 HP / 17 Def / 8 SpA / 6 SpD / 3 Spe
Bold Nature
- Moonblast
- Protect
- Tailwind
- Tickle
"""

TEAM_20_MAWILE = """Archaludon @ Leftovers
Ability: Stamina
Level: 50
EVs: 31 HP / 1 Def / 5 SpA / 15 SpD / 14 Spe
Modest Nature
- Dragon Pulse
- Electro Shot
- Flash Cannon
- Protect

Basculegion-F @ Life Orb
Ability: Swift Swim
Level: 50
EVs: 2 Def / 32 SpA / 32 Spe
Modest Nature
- Ice Beam
- Muddy Water
- Protect
- Shadow Ball

Incineroar @ Shuca Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 5 Atk / 2 Def / 18 SpD / 9 Spe
Adamant Nature
- Fake Out
- Flare Blitz
- Parting Shot
- Throat Chop

Mawile @ Mawilite
Ability: Intimidate
Level: 50
EVs: 32 HP / 15 Atk / 2 SpD / 17 Spe
Adamant Nature
- Play Rough
- Protect
- Rock Slide
- Sucker Punch

Pelipper @ Choice Scarf
Ability: Drizzle
Level: 50
EVs: 2 HP / 31 SpA / 1 SpD / 32 Spe
Timid Nature
- Hurricane
- Ice Beam
- Muddy Water
- Weather Ball

Sinistcha @ Sitrus Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 10 Def / 23 SpD / 1 Spe
Calm Nature
- Matcha Gotcha
- Rage Powder
- Shadow Ball
- Trick Room
"""

TEAM_9_CHOPLE_OCCA = """Dragalge @ Dragalgite
Ability: Adaptability
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Quiet Nature
- Draco Meteor
- Focus Blast
- Protect
- Sludge Bomb

Grimmsnarl @ Light Clay
Ability: Prankster
Level: 50
EVs: 32 HP / 25 Def / 9 SpD
Impish Nature
- Light Screen
- Parting Shot
- Reflect
- Scary Face

Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 3 Atk / 20 SpD / 11 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Parting Shot
- Throat Chop

Kingambit @ Chople Berry
Ability: Defiant
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Iron Head
- Kowtow Cleave
- Protect
- Sucker Punch

Sinistcha @ Occa Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 14 Def / 9 SpA / 11 SpD
Bold Nature
- Life Dew
- Matcha Gotcha
- Rage Powder
- Trick Room

Staraptor @ Staraptite
Ability: Intimidate
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Brave Bird
- Close Combat
- Protect
- Roost
"""

NODE_SPREADS_CHECK = r"""
'use strict';
const fs = require('fs');
const {Spreads, FORMAT} = require(process.env.FOUL_PLAY_AGENT_JS);
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const table = JSON.parse(fs.readFileSync(req.spreadsPath, 'utf8'));
const sp = new Spreads(table, FORMAT);
const out = req.queries.map(q => sp.candidates(q));
process.stdout.write(JSON.stringify(out) + '\n');
"""

NODE_ITEM_BATTLE_SCRIPT = r"""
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
  const ev = {
    p1: {mega: 0, resistWeaken: 0, lifeOrb: 0, sitrus: 0, fallbacks: 0, leads: []},
    p2: {mega: 0, resistWeaken: 0, lifeOrb: 0, sitrus: 0, fallbacks: 0, leads: []},
  };
  let turns = 0, winner = null;
  const tasks = ['p1', 'p2'].map(async (side, k) => {
    const agent = new Agent({...job.spec, side, paste: pastes[side], spreads, format, seed: (job.seed * 2 + k) >>> 0});
    for await (const chunk of streams[side]) {
      if (chunk.includes('|error|[')) {
        if (chunk.includes('|error|[Invalid choice]')) {
          ev[side].fallbacks++;
          await streams[side].write('default');
        }
        continue;
      }
      agent.receive(chunk);
      await new Promise(r => setImmediate(r));
      const choice = await agent.decideAsync();
      if (choice) await streams[side].write(choice);
    }
  });
  tasks.push((async () => {
    for await (const chunk of streams.omniscient) {
      for (const line of chunk.split('\n')) {
        if (line.startsWith('|turn|')) {
          turns = Number(line.split('|')[2]);
          if (turns > 120) await streams.omniscient.write('>forcetie');
        } else if (line.startsWith('|switch|') && turns === 0) {
          const parts = line.split('|');
          const side = (parts[2] || '').slice(0, 2);
          const sp = (parts[3] || '').split(',')[0].trim();
          if (ev[side] && ev[side].leads.length < 2) ev[side].leads.push(sp);
        } else if (line.startsWith('|-mega|')) {
          const side = (line.split('|')[2] || '').slice(0, 2);
          if (ev[side]) ev[side].mega++;
        } else if (line.startsWith('|-enditem|') && line.includes('[weaken]')) {
          const side = (line.split('|')[2] || '').slice(0, 2);
          if (ev[side]) ev[side].resistWeaken++;
        } else if (line.startsWith('|-damage|') && line.includes('[from] item: Life Orb')) {
          const side = (line.split('|')[2] || '').slice(0, 2);
          if (ev[side]) ev[side].lifeOrb++;
        } else if (line.startsWith('|-heal|') && line.includes('[from] item: Sitrus Berry')) {
          const side = (line.split('|')[2] || '').slice(0, 2);
          if (ev[side]) ev[side].sitrus++;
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
  return {id: job.id, turns, winner, events: ev};
}

(async () => {
  const jobs = JSON.parse(fs.readFileSync(0, 'utf8'));
  const out = [];
  for (const job of jobs) out.push(await runGame(job));
  closeRustClient();
  process.stdout.write(JSON.stringify(out) + '\n');
})().catch(e => { closeRustClient(); console.error(e.stack || e); process.exit(1); });
"""


def mirror_spreads_for_swaps(spreads_path, swaps, out_path):
    """Copy `spreads_path` and duplicate each `(species, live_item)` row under `dead_item`."""
    raw = json.loads(Path(spreads_path).read_text())
    for species, live_item, dead_item in swaps:
        sp_id = IMA.norm(species)
        rows = raw.get(sp_id, [])
        dead_norm = IMA.norm(dead_item)
        live_norm = IMA.norm(live_item)
        if any(IMA.norm(r.get("item", "")) == dead_norm for r in rows):
            continue
        for row in [r for r in rows if IMA.norm(r.get("item", "")) == live_norm]:
            rows.append({**row, "item": dead_item})
        raw[sp_id] = rows
    Path(out_path).write_text(json.dumps(raw))
    return Path(out_path)


def _node_spread_candidates(spreads_path, queries):
    env = {
        **os.environ,
        "SHOWDOWN_RUNTIME": str(RMR.RUNTIME),
        "VGC_FORMAT": RMR.REGMB_FORMAT,
        "FOUL_PLAY_AGENT_JS": str(SRC_DIR / "foul_play_doubles.cjs"),
    }
    proc = subprocess.run(
        ["node", "-e", NODE_SPREADS_CHECK],
        input=json.dumps({"spreadsPath": str(spreads_path), "queries": queries}),
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_item_battles(jobs, *, spreads_path=None, bin_path=None, workers=4):
    bin_p = Path(bin_path) if bin_path else RMR.BIN
    env = TMU._engine_env(bin_p)
    if spreads_path is not None:
        env["FOUL_PLAY_SPREADS"] = str(spreads_path)
    n_workers = max(1, min(workers, len(jobs)))
    batches = [jobs[k::n_workers] for k in range(n_workers)]
    out = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(lambda b: _run_one_batch(b, env), batches):
            out.extend(res)
    return {r["id"]: r for r in out}


def _run_one_batch(batch, env):
    proc = subprocess.run(
        ["node", "-e", NODE_ITEM_BATTLE_SCRIPT],
        input=json.dumps(batch),
        text=True,
        capture_output=True,
        env=env,
        timeout=240,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _cand_won(res, cand_side):
    if res["winner"] is None:
        return 0.5
    return 1.0 if res["winner"] == cand_side else 0.0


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


class TestHeldItemRegMB(unittest.TestCase):
    """Regression suite for held-item auditing, spread parity, and battle sensitivity."""

    def test_clean_fixtures_and_dead_swaps(self):
        all_clean = [TEAM_19_STARAPTOR, TEAM_20_MAWILE, TEAM_9_CHOPLE_OCCA, *TMU.FIXTURE_TEAMS.values()]
        for idx, paste in enumerate(all_clean):
            slots = IMA.parse_paste_slots(paste)
            self.assertEqual(len(slots), 6, f"Fixture {idx} should have 6 slots")
            dead = [s for s in slots if IMA.classify_slot_item(s)["primary_dead"]]
            self.assertEqual(dead, [], f"Clean fixture {idx} unexpectedly flagged dead: {dead}")

        star_dead = PIS.swap_paste_items(TEAM_19_STARAPTOR, {4: "Babiri Berry"})
        star_flags = [IMA.classify_slot_item(s)["primary_dead"] for s in IMA.parse_paste_slots(star_dead)]
        self.assertEqual(sum(star_flags), 1)
        self.assertTrue(star_flags[4])

        berry_dead = PIS.swap_paste_items(TEAM_9_CHOPLE_OCCA, {3: "Babiri Berry", 4: "Charti Berry"})
        berry_flags = [IMA.classify_slot_item(s)["primary_dead"] for s in IMA.parse_paste_slots(berry_dead)]
        self.assertEqual(sum(berry_flags), 2)
        self.assertTrue(berry_flags[3] and berry_flags[4])

    def test_spread_mirroring_eliminates_candidate_leak(self):
        if shutil.which("node") is None or not RMR.RUNTIME.exists() or not RMR.SPREADS.exists():
            self.skipTest("node, Showdown runtime, or spreads dataset unavailable")
        queries = [
            {"species": "Kingambit", "item": "Chople Berry"},
            {"species": "Kingambit", "item": "Babiri Berry"},
            {"species": "Sinistcha", "item": "Occa Berry"},
            {"species": "Sinistcha", "item": "Charti Berry"},
        ]
        raw_cands = _node_spread_candidates(RMR.SPREADS, queries)
        self.assertNotEqual(raw_cands[0], raw_cands[1], "Expected unmirrored Kingambit Chople vs Babiri to leak")
        self.assertNotEqual(raw_cands[2], raw_cands[3], "Expected unmirrored Sinistcha Occa vs Charti to leak")

        with tempfile.TemporaryDirectory() as td:
            mirrored = mirror_spreads_for_swaps(
                RMR.SPREADS,
                [("Kingambit", "Chople Berry", "Babiri Berry"), ("Sinistcha", "Occa Berry", "Charti Berry")],
                Path(td) / "spreads.json",
            )
            mir_cands = _node_spread_candidates(mirrored, queries)
        def _strip_item(rows):
            return [{k: v for k, v in r.items() if k != "item"} for r in rows]

        self.assertEqual(_strip_item(mir_cands[0]), _strip_item(mir_cands[1]))
        self.assertEqual(_strip_item(mir_cands[2]), _strip_item(mir_cands[3]))

    def test_mega_stone_triggers_and_outperforms_dead_item(self):
        reason = _runtime_missing_reason()
        if reason:
            self.skipTest(reason)
        spec = dict(policy="rust_foulplay_det", samples=1, ms=1000, previewMs=1000, iterations=30000)
        opps = [TMU.FIXTURE_TEAMS[k] for k in sorted(TMU.FIXTURE_TEAMS)]
        pairs = [
            ("t19", TEAM_19_STARAPTOR, PIS.swap_paste_items(TEAM_19_STARAPTOR, {4: "Babiri Berry"})),
            ("t20", TEAM_20_MAWILE, PIS.swap_paste_items(TEAM_20_MAWILE, {3: "Babiri Berry"})),
        ]
        jobs = []
        meta = []
        idx = 0
        for tag, clean_p, dead_p in pairs:
            for oi, opp_p in enumerate(opps):
                for rep in range(2):
                    seed = 20261209 + idx * 37
                    cand_side = "p1" if (idx % 2 == 0) else "p2"
                    for kind, p in (("clean", clean_p), ("dead", dead_p)):
                        a, b = (p, opp_p) if cand_side == "p1" else (opp_p, p)
                        jobs.append(dict(id=f"{tag}-{oi}-{rep}-{kind}", a=a, b=b, seed=seed, spec=spec))
                    meta.append((f"{tag}-{oi}-{rep}", cand_side))
                    idx += 1

        with tempfile.TemporaryDirectory() as td:
            mirrored = mirror_spreads_for_swaps(
                RMR.SPREADS,
                [("Staraptor", "Staraptite", "Babiri Berry"), ("Mawile", "Mawilite", "Babiri Berry")],
                Path(td) / "spreads.json",
            )
            res = _run_item_battles(jobs, spreads_path=mirrored, workers=4)

        clean_wins = dead_wins = clean_megas = dead_megas = fallbacks = 0.0
        for base_id, cside in meta:
            rc, rd = res[f"{base_id}-clean"], res[f"{base_id}-dead"]
            clean_wins += _cand_won(rc, cside)
            dead_wins += _cand_won(rd, cside)
            clean_megas += int(rc["events"][cside]["mega"] > 0)
            dead_megas += int(rd["events"][cside]["mega"] > 0)
            fallbacks += rc["events"]["p1"]["fallbacks"] + rc["events"]["p2"]["fallbacks"]
            fallbacks += rd["events"]["p1"]["fallbacks"] + rd["events"]["p2"]["fallbacks"]

        self.assertEqual(fallbacks, 0)
        self.assertGreaterEqual(clean_megas / len(meta), 0.75, f"Clean Mega rate dropped: {clean_megas}/{len(meta)}")
        self.assertEqual(dead_megas, 0, f"Dead-Mega twin unexpectedly Mega Evolved {dead_megas} times")
        self.assertGreater(
            clean_wins,
            dead_wins,
            f"Clean Mega teams failed to beat dead-Mega twins: {clean_wins} vs {dead_wins} / {len(meta)}",
        )

    def test_resist_berry_activates_only_when_live(self):
        reason = _runtime_missing_reason()
        if reason:
            self.skipTest(reason)
        spec = dict(policy="rust_foulplay_det", samples=1, ms=1000, previewMs=1000, iterations=30000)
        dead_p = PIS.swap_paste_items(TEAM_9_CHOPLE_OCCA, {3: "Babiri Berry", 4: "Charti Berry"})
        opps = [
            TMU.FIXTURE_TEAMS["kangaskhan_sun_tr"],
            TMU.FIXTURE_TEAMS["aerodactyl_charizard_y"],
            TMU.FIXTURE_TEAMS["floette_gengar"],
        ]
        jobs, meta = [], []
        idx = 0
        for oi, opp_p in enumerate(opps):
            for rep in range(4):
                seed = 30261209 + idx * 41
                cand_side = "p1" if (idx % 2 == 0) else "p2"
                for kind, p in (("live", TEAM_9_CHOPLE_OCCA), ("dead", dead_p)):
                    a, b = (p, opp_p) if cand_side == "p1" else (opp_p, p)
                    jobs.append(dict(id=f"rb-{oi}-{rep}-{kind}", a=a, b=b, seed=seed, spec=spec))
                meta.append((f"rb-{oi}-{rep}", cand_side))
                idx += 1

        with tempfile.TemporaryDirectory() as td:
            mirrored = mirror_spreads_for_swaps(
                RMR.SPREADS,
                [("Kingambit", "Chople Berry", "Babiri Berry"), ("Sinistcha", "Occa Berry", "Charti Berry")],
                Path(td) / "spreads.json",
            )
            res = _run_item_battles(jobs, spreads_path=mirrored, workers=4)

        live_weaken = dead_weaken = fallbacks = same_opp_leads = 0
        for base_id, cside in meta:
            oside = "p2" if cside == "p1" else "p1"
            rl, rd = res[f"{base_id}-live"], res[f"{base_id}-dead"]
            live_weaken += rl["events"][cside]["resistWeaken"]
            dead_weaken += rd["events"][cside]["resistWeaken"]
            if sorted(rl["events"][oside]["leads"]) == sorted(rd["events"][oside]["leads"]):
                same_opp_leads += 1
            fallbacks += rl["events"]["p1"]["fallbacks"] + rl["events"]["p2"]["fallbacks"]
            fallbacks += rd["events"]["p1"]["fallbacks"] + rd["events"]["p2"]["fallbacks"]

        self.assertEqual(fallbacks, 0)
        self.assertEqual(same_opp_leads, len(meta), f"Spread-leak regression: opp leads matched {same_opp_leads}/{len(meta)}")
        self.assertGreaterEqual(live_weaken, 1, "Live Chople/Occa Berry never triggered [weaken] in 12 matchups")
        self.assertEqual(dead_weaken, 0, f"Dead resist berries unexpectedly triggered {dead_weaken} times")

    def test_make_dead_swap_paste_preserves_mega_and_item_clause(self):
        for paste in (TEAM_19_STARAPTOR, TEAM_9_CHOPLE_OCCA):
            orig_slots = IMA.parse_paste_slots(paste)
            swapped, n_dead, _ = PIS.make_dead_swap_paste(paste)
            self.assertIsNotNone(swapped)
            self.assertGreaterEqual(n_dead, 2)
            new_slots = IMA.parse_paste_slots(swapped)
            self.assertEqual([s["species"] for s in new_slots], [s["species"] for s in orig_slots])
            items = [IMA.norm(s["item"]) for s in new_slots]
            self.assertEqual(len(items), len(set(items)), "Rotated team violated Item Clause")
            for o, n in zip(orig_slots, new_slots):
                if IMA.is_mega_stone(o["item"]):
                    self.assertEqual(n["item"], o["item"], "Mega Stone must stay intact under non-Mega rotation")
        swapped_20, n_dead_20, _ = PIS.make_dead_swap_paste(TEAM_20_MAWILE)
        self.assertIsNone(swapped_20)
        self.assertEqual(n_dead_20, 0)

    def test_everyday_items_trigger_only_when_equipped(self):
        reason = _runtime_missing_reason()
        if reason:
            self.skipTest(reason)
        spec = dict(policy="rust_foulplay_det", samples=1, ms=1000, previewMs=1000, iterations=30000)
        dead_p = PIS.swap_paste_items(TEAM_19_STARAPTOR, {0: "Babiri Berry", 2: "Charti Berry"})
        opps = [TMU.FIXTURE_TEAMS[k] for k in sorted(TMU.FIXTURE_TEAMS)]
        jobs, meta = [], []
        for oi, opp_p in enumerate(opps):
            for rep in range(2):
                seed = 40261209 + (oi * 2 + rep) * 29
                cand_side = "p1" if ((oi + rep) % 2 == 0) else "p2"
                for kind, p in (("clean", TEAM_19_STARAPTOR), ("dead", dead_p)):
                    a, b = (p, opp_p) if cand_side == "p1" else (opp_p, p)
                    jobs.append(dict(id=f"ev-{oi}-{rep}-{kind}", a=a, b=b, seed=seed, spec=spec))
                meta.append((f"ev-{oi}-{rep}", cand_side))

        with tempfile.TemporaryDirectory() as td:
            mirrored = mirror_spreads_for_swaps(
                RMR.SPREADS,
                [("Garchomp", "Life Orb", "Babiri Berry"), ("Incineroar", "Sitrus Berry", "Charti Berry")],
                Path(td) / "spreads.json",
            )
            res = _run_item_battles(jobs, spreads_path=mirrored, workers=4)

        clean_lo = dead_lo = clean_sit = dead_sit = fallbacks = 0
        for base_id, cside in meta:
            rc, rd = res[f"{base_id}-clean"], res[f"{base_id}-dead"]
            clean_lo += rc["events"][cside]["lifeOrb"]
            dead_lo += rd["events"][cside]["lifeOrb"]
            clean_sit += rc["events"][cside]["sitrus"]
            dead_sit += rd["events"][cside]["sitrus"]
            fallbacks += rc["events"]["p1"]["fallbacks"] + rc["events"]["p2"]["fallbacks"]
            fallbacks += rd["events"]["p1"]["fallbacks"] + rd["events"]["p2"]["fallbacks"]

        self.assertEqual(fallbacks, 0)
        self.assertGreaterEqual(clean_lo, 1, "Life Orb never triggered on clean Team 19")
        self.assertEqual(dead_lo, 0, "Dead-item twin unexpectedly triggered Life Orb")
        self.assertGreaterEqual(clean_sit, 1, "Sitrus Berry never triggered on clean Team 19")
        self.assertEqual(dead_sit, 0, "Dead-item twin unexpectedly triggered Sitrus Berry")


if __name__ == "__main__":
    unittest.main()
