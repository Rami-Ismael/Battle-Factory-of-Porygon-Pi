// Random legal teams of any Showdown VGC format by hierarchical product sampling (HPS), the counterpart of
// hps_generate.py for formats other than Regulation M-B: species first, then that species' ability, item and moves, then nature,
// Tera Type (generation 9 only) and EVs. Every draw is uniform over its legal options, and Showdown's TeamValidator rejects
// illegal teams.
//   node src/hps_generate_vgc.cjs --format gen9vgc2024regf --n 20 --seed 708 -> JSON {species, tried, teams:[[paste block x6]]}
//   node src/hps_generate_vgc.cjs --normalize < [paste, ...]  -> JSON [[paste block x6] or null if illegal]
//   node src/hps_generate_vgc.cjs --judge < [paste, ...]      -> JSON ["" if legal, "unreadable", or the first rule broken]
// The first two modes write pastes with the same Showdown exporter, so groups differ in content, not in formatting.
const path = require('path'), os = require('os'), fs = require('fs');
const RUNTIME = process.env.SHOWDOWN_RUNTIME || path.join(os.homedir(), 'vgc-data/battle-evaluations/runtime');
const {Teams, TeamValidator} = require(path.join(RUNTIME, 'dist/sim'));
const args = process.argv.slice(2), arg = (k, d) => args.includes(k) ? Number(args[args.indexOf(k) + 1]) : d;
const format = args.includes('--format') ? args[args.indexOf('--format') + 1] : 'gen9vgc2024regf';
const validator = new TeamValidator(format), dex = validator.dex, champions = /champions/.test(format), tera = dex.gen === 9 && !champions;
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'], IVS = {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31};

const blocks = team => team.map(s => Teams.export([{...s, name: '', shiny: false, gender: '', happiness: undefined}])
  .trim().split('\n').map(l => l.trimEnd()).join('\n'));

let state = arg('--seed', 0) >>> 0;                          // mulberry32
const rand = () => { state = (state + 0x6D2B79F5) >>> 0; let t = state; t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const pick = xs => xs[Math.floor(rand() * xs.length)];
const sample = (xs, k) => { const a = [...xs]; for (let i = 0; i < k; i++) { const j = i + Math.floor(rand() * (a.length - i)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, k); };

function legalName(s) {                                      // can a legal set carry this species name?
  return (tera ? [...new Set([s.forceTeraType || s.types[0], ...s.types])] : ['']).some(teraType => {
    const set = {species: s.name, name: s.name, ability: s.abilities[0], moves: ['protect'], level: 50, nature: 'Serious',
      evs: {hp: 4, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: IVS, item: s.requiredItem || '', ...(tera && {teraType})};
    return !(validator.validateSet(set, {}) || []).some(p => !/learn|can't have|move/i.test(p));
  });
}
const gmax = s => s.forme.endsWith('Gmax');                  // a Gigantamax forme is written on a set in generation 8 only
// What a paste can write: also formes that differ only in looks (Gastrodon-East), Crowned formes, Gigantamax and
// Champions' Mega Evolutions (Charizard-Mega-Y @ Charizardite Y).
const names = dex.species.all().filter(s => s.num > 0 && !(gmax(s) && dex.gen !== 8) && (!s.battleOnly || gmax(s) || s.forme === 'Crowned' || (champions && s.isMega)) && legalName(s));
// What a random team draws: each once, so the looks of one species do not raise its share. Ogerpon's masks are left out.
const legalSpecies = names.filter(s => !s.battleOnly && !s.isMega && !s.isCosmeticForme && !/^Ogerpon-/.test(s.name));
const items = dex.items.all().filter(i => !i.isNonstandard && !i.isPokeball);

// Uniform over full spreads: 508 EVs in steps of 4 with 252 a stat, or Pokemon Champions' 66 Stat Points with 32 a stat.
const [UNITS, CAP, STEP] = champions ? [66, 32, 1] : [127, 63, 4];
function spread() {
  for (;;) {
    const cuts = sample([...Array(UNITS + 5).keys()], 5).sort((a, b) => a - b), p = [-1, ...cuts, UNITS + 5];
    const u = STATS.map((_, i) => p[i + 1] - p[i] - 1);
    if (Math.max(...u) <= CAP) return Object.fromEntries(STATS.map((s, i) => [s, u[i] * STEP]));
  }
}
function drawTeam() {
  const bases = new Set(), used = new Set(), team = [];
  while (team.length < 6) {
    const s = pick(legalSpecies); if (bases.has(s.baseSpecies)) continue;
    const pool = [...dex.species.getMovePool(s.id)]; if (!pool.length) continue;
    let item; do item = s.requiredItem || pick(items).name; while (used.has(item) && !s.requiredItem);
    const set = {species: s.name, name: '', item, ability: pick(Object.values(s.abilities)), level: 50,
      moves: sample(pool, Math.min(4, pool.length)).map(m => dex.moves.get(m).name), nature: pick(dex.natures.all()).name,
      ...(tera && {teraType: s.forceTeraType || pick(dex.types.names().filter(t => t !== 'Stellar'))}), evs: spread(), ivs: IVS};
    if (validator.validateSet({...set}, {})) continue;      // redraw the Pokemon, not the team
    bases.add(s.baseSpecies); used.add(item); team.push(set);
  }
  return team;
}
if (args.includes('--normalize')) {
  console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, 'utf8')).map(p => {
    const team = Teams.import(p); return !team || team.length !== 6 || validator.validateTeam(structuredClone(team)) ? null : blocks(team);
  })));
} else if (args.includes('--judge')) {
  console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, 'utf8')).map(p => {
    const team = Teams.import(p);
    if (!team || team.length !== 6 || !dex.species.get(team[5].species || team[5].name).exists || !team[5].moves.length) return 'unreadable';
    return (validator.validateTeam(structuredClone(team)) || [''])[0];
  })));
} else {
  const teams = []; let tried = 0;
  while (teams.length < arg('--n', 20)) { tried++; const t = drawTeam(); if (!validator.validateTeam(structuredClone(t))) teams.push(blocks(t)); }
  console.log(JSON.stringify({species: names.map(s => [s.name, s.baseSpecies]), tried, teams}));
}
