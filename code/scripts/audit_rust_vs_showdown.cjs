// Differential audit: compare Rust poke-engine-doubles single-turn damage & faint outcomes
// against Pokémon Showdown on real doubles turns (default: Reg M-B top-50; supports --format/--dex/--teams-dir).
'use strict';
const fs = require('fs');
const path = require('path');
const {spawnSync} = require('child_process');
const {Battle, Teams} = require(path.join(process.env.HOME, 'vgc-data/battle-evaluations/runtime/dist/sim'));
const {slotOptions, compatible, mulberry, FORMAT} = require('../src/foul_play_doubles.cjs');
const {RustEngineClient, serializeBattle, BIN, DEX} = require('../src/rust_engine_client.cjs');

function parseArgs(argv) {
  const cfg = {format: FORMAT, dex: DEX, bin: BIN, teamsDir: null, teamsJson: null, games: 20};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--format' && argv[i + 1]) cfg.format = argv[++i];
    else if (argv[i] === '--dex' && argv[i + 1]) cfg.dex = path.resolve(argv[++i]);
    else if (argv[i] === '--bin' && argv[i + 1]) cfg.bin = path.resolve(argv[++i]);
    else if (argv[i] === '--teams-dir' && argv[i + 1]) cfg.teamsDir = path.resolve(argv[++i]);
    else if (argv[i] === '--teams-json' && argv[i + 1]) cfg.teamsJson = path.resolve(argv[++i]);
    else if (argv[i] === '--games' && argv[i + 1]) cfg.games = Number(argv[++i]);
  }
  return cfg;
}

function loadTeams(cfg) {
  if (cfg.teamsJson) {
    return JSON.parse(fs.readFileSync(cfg.teamsJson, 'utf8')).slice(0, 20);
  }
  if (cfg.teamsDir) {
    return fs.readdirSync(cfg.teamsDir)
      .filter(f => f.endsWith('.txt'))
      .sort()
      .slice(0, 20)
      .map(f => fs.readFileSync(path.join(cfg.teamsDir, f), 'utf8'));
  }
  const teamsJson = spawnSync('/tmp/vgc-pilot/.venv/bin/python', ['-c',
    'import sqlite3,json,os;c=sqlite3.connect(os.path.expanduser("~/vgc-data/matchup_regmb.sqlite"));' +
    'print(json.dumps([r[0] for r in c.execute("SELECT t.paste FROM team t JOIN team_set s ON s.team_id=t.team_id WHERE s.set_name=\'top50\' ORDER BY t.team_id LIMIT 20")]))'
  ], {encoding: 'utf8'}).stdout;
  return JSON.parse(teamsJson);
}

function pickRandomChoice(battle, sideIndex, rng) {
  const slots = slotOptions(battle, sideIndex);
  if (!slots) return null;
  const a = slots[0][Math.floor(rng() * slots[0].length)];
  if (slots.length === 1) return a.choice;
  const ok = slots[1].filter(b => compatible(a, b));
  const b = ok.length ? ok[Math.floor(rng() * ok.length)] : slots[1][0];
  return `${a.choice}, ${b.choice}`;
}

async function main() {
  const cfg = parseArgs(process.argv);
  const teams = loadTeams(cfg);
  const rng = mulberry(20261123);
  const client = new RustEngineClient(cfg.bin, cfg.dex);
  let turns = 0, hpChecks = 0, hpAbsErrSum = 0, faintChecks = 0, faintMatch = 0, koExact = 0, teraActions = 0;
  let rbTurns = 0, rbChecks = 0, rbHpErrSum = 0, rbFaintMatch = 0, rbFalseKo = 0;

  for (let g = 0; g < cfg.games; g++) {
    const b = new Battle({formatid: cfg.format, seed: [1 + g, 2 + g, 3 + g, 4 + g]});
    b.setPlayer('p1', {name: 'me', team: Teams.pack(Teams.import(teams[g % teams.length]))});
    b.setPlayer('p2', {name: 'foe', team: Teams.pack(Teams.import(teams[(g + 7) % teams.length]))});
    b.choose('p1', 'team 1234');
    b.choose('p2', 'team 1234');
    for (let t = 0; t < 8 && !b.ended; t++) {
      if (b.sides[0].activeRequest.forceSwitch || b.sides[1].activeRequest.forceSwitch) {
        for (let s = 0; s < 2; s++) {
          const ch = pickRandomChoice(b, s, rng);
          if (ch) b.choose(s === 0 ? 'p1' : 'p2', ch);
        }
        continue;
      }
      const wire = serializeBattle(b);
      const c1 = pickRandomChoice(b, 0, rng);
      const c2 = pickRandomChoice(b, 1, rng);
      if (!c1 || !c2) break;
      if (c1.includes('terastallize')) teraActions++;
      if (c2.includes('terastallize')) teraActions++;
      // Average 5 Rust random rolls to compare expected post-turn HP against Showdown
      const rustRuns = [];
      for (let r = 0; r < 5; r++) {
        rustRuns.push(await client.request({cmd: 'step', state: wire, p1: c1, p2: c2, seed: 100 + g * 100 + t * 10 + r}));
      }
      const logStart = b.log.length;
      b.choose('p1', c1);
      b.choose('p2', c2);
      const weakenLines = b.log.slice(logStart).filter(l => l.startsWith('|-enditem|') && l.includes('[weaken]'));
      const rbHolders = new Set(weakenLines.map(l => {
        const parts = l.split('|');
        return `${parts[2].slice(0, 2)}:${parts[2].slice(5).trim()}`;
      }));
      if (rbHolders.size > 0) rbTurns++;
      turns++;
      for (let s = 0; s < 2; s++) {
        const sideTag = s === 0 ? 'p1' : 'p2';
        const key = s === 0 ? 'p1_hp' : 'p2_hp';
        b.sides[s].pokemon.forEach((p, i) => {
          const sdFrac = p.hp / p.maxhp;
          const rustMean = rustRuns.reduce((acc, rr) => acc + rr[key][i], 0) / rustRuns.length / p.maxhp;
          const absErr = Math.abs(sdFrac - rustMean);
          hpChecks++;
          hpAbsErrSum += absErr;
          const sdFaint = p.hp <= 0;
          const rustFaint = rustRuns[0][key][i] <= 0;
          faintChecks++;
          if (sdFaint === rustFaint) faintMatch++;
          if (sdFaint && rustFaint) koExact++;
          if (rbHolders.has(`${sideTag}:${p.name}`)) {
            rbChecks++;
            rbHpErrSum += absErr;
            if (sdFaint === rustFaint) rbFaintMatch++;
            if (!sdFaint && rustFaint) rbFalseKo++;
          }
        });
      }
    }
  }
  client.close();
  console.log(JSON.stringify({
    format: cfg.format,
    turns,
    tera_actions: teraActions,
    hp_checks: hpChecks,
    mean_abs_hp_frac_error: +(hpAbsErrSum / hpChecks).toFixed(4),
    faint_agreement: +(faintMatch / faintChecks).toFixed(4),
    ko_matches: koExact,
    resist_berry_turns: {
      turns: rbTurns,
      holder_checks: rbChecks,
      mean_abs_hp_frac_error: rbChecks ? +(rbHpErrSum / rbChecks).toFixed(4) : null,
      faint_agreement: rbChecks ? +(rbFaintMatch / rbChecks).toFixed(4) : null,
      false_ko: rbFalseKo,
    },
  }, null, 2));
}

main().catch(e => { console.error(e); process.exit(1); });
