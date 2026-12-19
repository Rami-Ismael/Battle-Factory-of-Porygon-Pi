// Differential audit: compare Rust poke-engine-doubles single-turn damage & faint outcomes
// against Pokémon Showdown on real doubles turns (default: Reg M-B top-50; supports --format/--dex/--teams-dir).
'use strict';
const fs = require('fs');
const path = require('path');
const {spawnSync} = require('child_process');
const {Battle, Teams} = require(path.join(process.env.HOME, 'vgc-data/battle-evaluations/runtime/dist/sim'));
const {slotOptions, compatible, mulberry, FORMAT} = require('../src/foul_play_doubles.cjs');
// Pivot moves are compared with the first healthy bench Pokémon coming in on both sides (see
// finishMidTurnSwitches); in battles the engine picks the replacement itself.
process.env.RUST_ENGINE_PIVOT_FIRST_BENCH = '1';
const {RustEngineClient, serializeBattle, BIN, DEX} = require('../src/rust_engine_client.cjs');

function parseArgs(argv) {
  const cfg = {format: FORMAT, dex: DEX, bin: BIN, teamsDir: null, teamsJson: null, games: 20,
    teamLimit: 20, jsonl: null, samples: 200, jsonlGames: [0, Infinity]};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--format' && argv[i + 1]) cfg.format = argv[++i];
    else if (argv[i] === '--dex' && argv[i + 1]) cfg.dex = path.resolve(argv[++i]);
    else if (argv[i] === '--bin' && argv[i + 1]) cfg.bin = path.resolve(argv[++i]);
    else if (argv[i] === '--teams-dir' && argv[i + 1]) cfg.teamsDir = path.resolve(argv[++i]);
    else if (argv[i] === '--teams-json' && argv[i + 1]) cfg.teamsJson = path.resolve(argv[++i]);
    else if (argv[i] === '--games' && argv[i + 1]) cfg.games = Number(argv[++i]);
    else if (argv[i] === '--team-limit' && argv[i + 1]) cfg.teamLimit = Number(argv[++i]);
    else if (argv[i] === '--jsonl' && argv[i + 1]) cfg.jsonl = path.resolve(argv[++i]);
    else if (argv[i] === '--samples' && argv[i + 1]) cfg.samples = Number(argv[++i]);
    // Sample and write only games in [start, end); earlier games still play so choices stay the same.
    else if (argv[i] === '--jsonl-games' && argv[i + 1]) cfg.jsonlGames = argv[++i].split(':').map(Number);
  }
  return cfg;
}

function loadTeams(cfg) {
  if (cfg.teamsJson) {
    return JSON.parse(fs.readFileSync(cfg.teamsJson, 'utf8')).slice(0, cfg.teamLimit);
  }
  if (cfg.teamsDir) {
    return fs.readdirSync(cfg.teamsDir)
      .filter(f => f.endsWith('.txt'))
      .sort()
      .slice(0, cfg.teamLimit)
      .map(f => fs.readFileSync(path.join(cfg.teamsDir, f), 'utf8'));
  }
  const teamsJson = spawnSync('python3', ['-c',
    'import sqlite3,json,os;c=sqlite3.connect(os.path.expanduser("~/vgc-data/matchup_regmb.sqlite"));' +
    'print(json.dumps([r[0] for r in c.execute("SELECT t.paste FROM team t JOIN team_set s ON s.team_id=t.team_id WHERE s.set_name=\'top50\' ORDER BY t.team_id LIMIT ' + Number(cfg.teamLimit) + '")]))'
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

// ---------------------------------------------------------------- per-mechanic JSON lines (--jsonl)
// Each compared turn is replayed `--samples` times in Showdown (clones of the pre-turn battle, reseeded)
// and stepped `--samples` times in Rust, so damage rolls, crits, accuracy, secondary chances and speed
// ties are sampled on both sides. The turn's mechanics are tagged from the chosen moves, the field, and
// the Showdown logs of those replays. Without --jsonl none of this runs.
const SPREAD_TARGETS = new Set(['allAdjacentFoes', 'allAdjacent']);
const PROTECT_IDS = new Set(['protect', 'detect', 'spikyshield', 'kingsshield', 'banefulbunker', 'obstruct',
  'silktrap', 'burningbulwark', 'endure', 'wideguard', 'quickguard']);
const REDIRECT_IDS = new Set(['followme', 'ragepowder', 'spotlight']);
const WEATHER_IDS = new Set(['sunnyday', 'raindance', 'sandstorm', 'snowscape', 'hail', 'chillyreception']);
const TERRAIN_IDS = new Set(['electricterrain', 'grassyterrain', 'psychicterrain', 'mistyterrain']);
const SCREEN_IDS = new Set(['reflect', 'lightscreen', 'auroraveil']);

function choiceTags(battle, sideIndex, choice, tags, moves) {
  const side = battle.sides[sideIndex];
  choice.split(',').map(s => s.trim()).forEach((c, slot) => {
    const mon = side.active[slot];
    if (c.startsWith('switch')) { tags.add('switch'); return; }
    if (!c.startsWith('move') || !mon) return;
    if (c.includes('terastallize')) tags.add('tera');
    if (c.includes('mega')) tags.add('mega');
    const parts = c.split(' ');
    const slotMove = mon.moveSlots[Number(parts[1]) - 1];
    if (!slotMove) return;
    const mv = battle.dex.moves.get(slotMove.id);
    moves.push(mv.id);
    if (parts[2] && Number(parts[2]) < 0 && !['adjacentAllyOrSelf', 'adjacentAlly'].includes(mv.target)) tags.add('ally_target');
    if (mv.category === 'Status') tags.add('status_move'); else tags.add('damaging_move');
    if (SPREAD_TARGETS.has(mv.target) && mv.category !== 'Status') tags.add('spread_move');
    if (mv.priority > 0) tags.add('priority_move');
    if (mv.priority < 0) tags.add('negative_priority_move');
    if (PROTECT_IDS.has(mv.id)) tags.add('protect_move');
    if (mv.id === 'fakeout') tags.add('fake_out');
    if (REDIRECT_IDS.has(mv.id)) tags.add('redirection');
    if (mv.id === 'tailwind') tags.add('tailwind_move');
    if (mv.id === 'trickroom') tags.add('trick_room_move');
    if (WEATHER_IDS.has(mv.id)) tags.add('weather_move');
    if (TERRAIN_IDS.has(mv.id)) tags.add('terrain_move');
    if (SCREEN_IDS.has(mv.id)) tags.add('screen_move');
    if (mv.id === 'helpinghand') tags.add('helping_hand');
    if (mv.multihit) tags.add('multi_hit_move');
    if (mv.recoil || mv.mindBlownRecoil || mv.struggleRecoil) tags.add('recoil_move');
    if (mv.drain) tags.add('drain_move');
    if (mv.damage || mv.damageCallback) tags.add('fixed_or_hp_based_damage');
    if (mv.basePowerCallback) tags.add('variable_power_move');
    if (mv.selfSwitch) tags.add('pivot_move');
    if (mv.category !== 'Status' && mv.accuracy !== true && mv.accuracy < 100) tags.add('imperfect_accuracy');
    const secs = mv.secondaries || (mv.secondary ? [mv.secondary] : []);
    if (secs.some(x => x.chance && x.chance < 100)) tags.add('chance_secondary_effect');
    if (mv.flags && mv.flags.charge) tags.add('two_turn_move');
  });
}

function stateTags(battle, tags) {
  const f = battle.field;
  if (f.weather) tags.add('weather_active');
  if (f.terrain) tags.add('terrain_active');
  if (f.pseudoWeather.trickroom) tags.add('trick_room_active');
  if (battle.sides.some(sd => sd.sideConditions.tailwind)) tags.add('tailwind_active');
  if (battle.sides.some(sd => sd.sideConditions.reflect || sd.sideConditions.lightscreen || sd.sideConditions.auroraveil)) tags.add('screens_active');
  const act = battle.sides.flatMap(sd => sd.active.filter(p => p && !p.fainted && p.hp > 0));
  if (act.some(p => p.status)) tags.add('status_condition_active');
  if (act.some(p => Object.values(p.boosts).some(v => v))) tags.add('stat_stages_active');
  if (act.some(p => p.terastallized)) tags.add('terastallized_active');
  // A Pokémon locked into a charged or multi-turn move: Showdown's request lists only that move, so
  // the audit's 'move 1' means the locked move to Showdown but the first move slot to Rust.
  battle.sides.forEach(sd => (sd.activeRequest && sd.activeRequest.active || []).forEach((r, slot) => {
    const mon = sd.active[slot];
    if (mon && r.moves && r.moves.length === 1 && mon.moveSlots.length > 1) tags.add('locked_move_request');
  }));
  const speeds = act.map(p => p.getActionSpeed());
  if (new Set(speeds).size < speeds.length) tags.add('speed_tie_possible');
}

// Log-derived tags: what Showdown actually did while resolving the turn, counted over replays.
function logTags(lines) {
  const t = new Set();
  for (const l of lines) {
    const k = l.split('|')[1];
    if (k === '-ability') { t.add('ability_triggered'); t.add('ability:' + l.split('|')[3]); }
    else if (k === '-enditem') {
      t.add('item_consumed'); t.add('item:' + l.split('|')[3]);
      if (l.includes('[weaken]')) t.add('resist_berry');
    } else if (k === '-heal' && l.includes('[from] item:')) t.add('item_heal');
    else if (k === '-damage' && l.includes('[from]')) {
      t.add('indirect_damage');
      const src = l.split('[from]')[1].split('|')[0].trim();
      if (/^item: Life Orb/.test(src)) t.add('life_orb');
      else if (/Recoil/i.test(src)) t.add('recoil_damage');
      else if (/^item:/.test(src)) t.add('item_damage');
      else if (/^ability:/.test(src)) t.add('ability_damage');
      else if (/^(brn|psn|tox)$/.test(src)) t.add('status_damage');
      else if (/^(Sandstorm|Hail|Snow)/i.test(src)) t.add('weather_damage');
      else if (/confusion/i.test(src)) t.add('confusion_self_hit');
    } else if (k === '-hitcount') t.add('multi_hit');
    else if (k === '-boost' || k === '-unboost' || k === '-setboost' || k === '-clearallboost') t.add('stat_change');
    else if (k === '-status') t.add('status_inflicted');
    else if (k === 'cant') t.add('cant_move');
    else if (k === '-activate' && /Protect|Detect|Wide Guard|Quick Guard|Spiky Shield|King's Shield|Baneful Bunker|Obstruct|Silk Trap|Burning Bulwark/.test(l)) t.add('protect_blocked');
    else if (k === '-weather' && !l.includes('[upkeep]')) t.add('weather_change');
    else if (k === '-fieldstart' || k === '-fieldend') t.add('field_change');
    else if (k === '-sidestart' || k === '-sideend') t.add('side_condition_change');
    else if (k === '-immune') t.add('immunity');
    else if (k === '-fail') t.add('move_failed');
    else if (k === 'faint') t.add('faint');
    else if (k === '-formechange' || k === 'detailschange') t.add('forme_change');
    else if (k === '-start' && l.includes('confusion')) t.add('confusion');
    else if (k === '-supereffective') t.add('super_effective');
    else if (k === '-resisted') t.add('resisted');
    else if (k === 'switch' || k === 'drag') t.add('switch_in');
  }
  return t;
}

function meanVar(xs) {
  const m = xs.reduce((a, x) => a + x, 0) / xs.length;
  return [m, xs.reduce((a, x) => a + (x - m) * (x - m), 0) / Math.max(1, xs.length - 1)];
}

// Both engines reorder a side's Pokémon on a switch (actives sit at 0 and 1). A pivot can happen in
// some samples and not others, so outcomes are matched to Pokémon by identity, not by position:
// Showdown by name, Rust by each position's move ids (taken from a no-op step, which keeps wire order).
function rustIndex(resp, ids, s) {
  const moves = s === 0 ? resp.p1_moves : resp.p2_moves;
  return ids[s].map(id => moves.findIndex(m => m.join(',') === id));
}
function rustOutcome(resp, ids, s) {
  const hp = s === 0 ? resp.p1_hp : resp.p2_hp, st = s === 0 ? resp.p1_status : resp.p2_status;
  return rustIndex(resp, ids, s).map(j => [hp[j], st[j]]);
}
function sdOutcome(battle, names, s) {
  return names[s].map(n => {
    const p = battle.sides[s].pokemon.find(q => q.name === n);
    return [p.hp, p.status || ''];
  });
}

async function sampleTurn(b, pre, c1, c2, wire, client, g, t, n, names, ids) {
  const sd = [], rust = [], tagCount = new Map(), crit = [0], miss = [0];
  for (let k = 0; k < n; k++) {
    const c = Battle.fromJSON(JSON.parse(pre));
    c.resetRNG([7 + g, 11 + t, 13 + k, 17 + g * 8 + t]);
    const start = c.log.length;
    if (!c.choose('p1', c1) || !c.choose('p2', c2)) throw new Error(`replay rejected ${c1} | ${c2}`);
    finishMidTurnSwitches(c);
    const lines = c.log.slice(start);
    for (const tag of logTags(lines)) tagCount.set(tag, (tagCount.get(tag) || 0) + 1);
    if (lines.some(l => l.startsWith('|-crit|'))) crit[0]++;
    if (lines.some(l => l.startsWith('|-miss|'))) miss[0]++;
    sd.push([0, 1].map(s => sdOutcome(c, names, s)));
    const r = await client.request({cmd: 'step', state: wire, p1: c1, p2: c2, seed: 1e7 + g * 1e5 + t * 1e3 + k});
    rust.push([0, 1].map(s => rustOutcome(r, ids, s)));
  }
  return {sd, rust, tagCount, critShare: crit[0] / n, missShare: miss[0] / n};
}

const RUST_STATUS = ['', 'brn', 'par', 'slp', 'frz', 'psn', 'tox'];
// Per-Pokémon comparison of the sampled post-turn outcome distributions.
function compareMon(sdS, rsS, maxhp) {
  const n = sdS.length, m = rsS.length;
  const [sm, sv] = meanVar(sdS.map(x => x[0] / maxhp));
  const [rm, rv] = meanVar(rsS.map(x => x[0] / maxhp));
  const sf = sdS.filter(x => x[0] <= 0).length / n, rf = rsS.filter(x => x[0] <= 0).length / m;
  const ss = sdS.filter(x => x[0] > 0 && x[1]).length / n;
  const rs = rsS.filter(x => x[0] > 0 && RUST_STATUS[x[1]]).length / m;
  const sdSet = new Set(sdS.map(x => x[0])), rsSet = new Set(rsS.map(x => x[0]));
  return {
    sd_mean: +sm.toFixed(4), rust_mean: +rm.toFixed(4),
    hp_gap: +(sm - rm).toFixed(4), hp_se: +Math.sqrt(sv / n + rv / m).toFixed(4),
    sd_faint: +sf.toFixed(3), rust_faint: +rf.toFixed(3),
    faint_se: +Math.sqrt(sf * (1 - sf) / n + rf * (1 - rf) / m).toFixed(4),
    sd_status: +ss.toFixed(3), rust_status: +rs.toFixed(3),
    sd_min: Math.min(...sdSet), sd_max: Math.max(...sdSet), rust_min: Math.min(...rsSet), rust_max: Math.max(...rsSet),
  };
}

// A pivot move (U-turn, Flip Turn, Parting Shot) or an eject item stops Showdown mid-turn for a switch
// choice. Rust pivots to the first healthy bench Pokémon here and finishes the turn, so do the same;
// without this, the compared Showdown state is a half-resolved turn.
function finishMidTurnSwitches(battle) {
  for (let guard = 0; guard < 8 && !battle.ended && battle.queue.list.some(a => a.choice === 'residual'); guard++) {
    battle.sides.forEach((sd, s) => {
      const req = sd.activeRequest;
      if (!req || !req.forceSwitch) return;
      const bench = [];
      sd.pokemon.forEach((p, i) => { if (i >= sd.active.length && !p.fainted && p.hp > 0) bench.push(i + 1); });
      battle.choose(s === 0 ? 'p1' : 'p2', req.forceSwitch.map(must => (must && bench.length ? `switch ${bench.shift()}` : 'pass')).join(', '));
    });
  }
  return !battle.ended && battle.queue.list.some(a => a.choice === 'residual');   // true if still stuck mid-turn
}

async function main() {
  const cfg = parseArgs(process.argv);
  const teams = loadTeams(cfg);
  const rng = mulberry(20261123);
  const client = new RustEngineClient(cfg.bin, cfg.dex);
  let turns = 0, hpChecks = 0, hpAbsErrSum = 0, faintChecks = 0, faintMatch = 0, koExact = 0, teraActions = 0;
  let rbTurns = 0, rbChecks = 0, rbHpErrSum = 0, rbFaintMatch = 0, rbFalseKo = 0;
  const out = cfg.jsonl ? fs.createWriteStream(cfg.jsonl) : null;

  for (let g = 0; g < cfg.games; g++) {
    const b = new Battle({formatid: cfg.format, seed: [1 + g, 2 + g, 3 + g, 4 + g]});
    b.setPlayer('p1', {name: 'me', team: Teams.pack(Teams.import(teams[g % teams.length]))});
    b.setPlayer('p2', {name: 'foe', team: Teams.pack(Teams.import(teams[(g + 7) % teams.length]))});
    b.choose('p1', 'team 1234');
    b.choose('p2', 'team 1234');
    for (let t = 0; t < 8 && !b.ended; t++) {
      if (b.sides[0].activeRequest.forceSwitch || b.sides[1].activeRequest.forceSwitch) {
        // Only a side that must switch chooses here. Once its switch resolves, the next turn's request
        // opens, and a choice made then for the other side would be locked in ahead of the audited turn.
        for (let s = 0; s < 2; s++) {
          if (!(b.sides[s].activeRequest && b.sides[s].activeRequest.forceSwitch)) continue;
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
      const preMons = b.sides.map(sd => sd.pokemon.slice());   // wire order
      const names = preMons.map(ms => ms.map(p => p.name));
      const idResp = await client.request({cmd: 'step', state: wire, p1: 'pass, pass', p2: 'pass, pass', seed: 1});
      const ids = [idResp.p1_moves, idResp.p2_moves].map(ms => ms.map(m => m.join(',')));
      if (names.some(ns => new Set(ns).size !== ns.length) || ids.some(k => new Set(k).size !== k.length)) {
        throw new Error(`game ${g} turn ${t}: Pokémon identities are not unique`);
      }
      // Average 5 Rust random rolls to compare expected post-turn HP against Showdown
      const rustRuns = [];
      for (let r = 0; r < 5; r++) {
        rustRuns.push(await client.request({cmd: 'step', state: wire, p1: c1, p2: c2, seed: 100 + g * 100 + t * 10 + r}));
      }
      let pre = null, preTags = null, moves = null, preFainted = null;
      const sampleThis = out && g >= cfg.jsonlGames[0] && g < cfg.jsonlGames[1];
      if (sampleThis) {
        pre = JSON.stringify(b.toJSON());   // a string: fromJSON reuses the arrays it is given
        preTags = new Set();
        moves = [];
        choiceTags(b, 0, c1, preTags, moves);
        choiceTags(b, 1, c2, preTags, moves);
        stateTags(b, preTags);
        preFainted = b.sides.map(sd => sd.pokemon.map(p => p.fainted || p.hp <= 0));
      }
      const logStart = b.log.length;
      const turnBefore = b.turn;
      const ok1 = b.choose('p1', c1);
      const ok2 = b.choose('p2', c2);
      const stuckMidTurn = finishMidTurnSwitches(b);
      // The turn resolved: it advanced, or it stopped for a replacement after a faint, or the game ended.
      const accepted = ok1 && ok2 && !stuckMidTurn && (b.turn > turnBefore || b.ended ||
        b.sides.some(sd => sd.activeRequest && sd.activeRequest.forceSwitch));
      const weakenLines = b.log.slice(logStart).filter(l => l.startsWith('|-enditem|') && l.includes('[weaken]'));
      const rbHolders = new Set(weakenLines.map(l => {
        const parts = l.split('|');
        return `${parts[2].slice(0, 2)}:${parts[2].slice(5).trim()}`;
      }));
      // Showdown refused a choice (or the turn did not resolve): the other side's choice would stay
      // queued and be played next turn instead of the audited one, so this game stops here.
      if (!accepted) {
        if (sampleThis) out.write(JSON.stringify({game: g, turn: t, p1: c1, p2: c2, choices_accepted: false}) + '\n');
        break;
      }
      if (rbHolders.size > 0) rbTurns++;
      turns++;
      const rustHp = rustRuns.map(rr => [0, 1].map(s => rustOutcome(rr, ids, s).map(x => x[0])));
      for (let s = 0; s < 2; s++) {
        const sideTag = s === 0 ? 'p1' : 'p2';
        preMons[s].forEach((p, i) => {
          const sdFrac = p.hp / p.maxhp;
          const rustMean = rustHp.reduce((acc, rr) => acc + rr[s][i], 0) / rustHp.length / p.maxhp;
          const absErr = Math.abs(sdFrac - rustMean);
          hpChecks++;
          hpAbsErrSum += absErr;
          const sdFaint = p.hp <= 0;
          const rustFaint = rustHp[0][s][i] <= 0;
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
      if (sampleThis) {
        const smp = await sampleTurn(b, pre, c1, c2, wire, client, g, t, cfg.samples, names, ids);
        const mons = [];
        preMons.forEach((ms, s) => ms.forEach((p, i) => {
          if (preFainted[s][i]) return;
          mons.push({
            side: s, idx: i, species: p.species.name, item: p.item || '', ability: p.ability || '',
            maxhp: p.maxhp, sd_hp: p.hp, rust5_hp: rustHp.map(rr => rr[s][i]),
            // The script's own per-Pokémon checks: faint vs the first Rust run, |HP| vs the 5-run mean.
            script_faint_mismatch: (p.hp <= 0) !== (rustHp[0][s][i] <= 0),
            script_abs_hp_err: +Math.abs(p.hp / p.maxhp -
              rustHp.reduce((a, rr) => a + rr[s][i], 0) / rustHp.length / p.maxhp).toFixed(4),
            ...compareMon(smp.sd.map(x => x[s][i]), smp.rust.map(x => x[s][i]), p.maxhp),
          });
        }));
        out.write(JSON.stringify({
          game: g, turn: t, sd_turn: turnBefore, p1: c1, p2: c2, choices_accepted: accepted, samples: cfg.samples,
          tags: [...preTags].sort(), moves,
          log_tags: Object.fromEntries([...smp.tagCount].map(([k, v]) => [k, +(v / cfg.samples).toFixed(3)])),
          crit_share: smp.critShare, miss_share: smp.missShare,
          clone_reproduces: (() => {
            const c = Battle.fromJSON(JSON.parse(pre)); c.choose('p1', c1); c.choose('p2', c2); finishMidTurnSwitches(c);
            return [0, 1].every(s => sdOutcome(c, names, s).every((x, i) => x[0] === preMons[s][i].hp));
          })(),
          mons, sd_log: b.log.slice(logStart), wire,
        }) + '\n');
      }
    }
  }
  client.close();
  if (out) await new Promise(r => out.end(r));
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
