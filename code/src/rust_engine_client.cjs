// Persistent JSON-lines client for the Rust VGC doubles search engine
// (code/rust/poke-engine-doubles). Keeps the regulation dex JSON resident in RAM (<0.2 ms IPC per search).
'use strict';
const path = require('path');
const {spawn} = require('child_process');
const readline = require('readline');

const CODE_DIR = path.resolve(__dirname, '..');
const BIN = process.env.RUST_ENGINE_BIN ||
  path.join(CODE_DIR, 'rust/poke-engine-doubles/target/release/poke-engine-doubles');
const DEX = process.env.VGC_DEX || process.env.REGMB_DEX || path.join(CODE_DIR, 'data/regmb-dex.json');
const REGULATIONS_ROOT = process.env.REGULATIONS_ROOT || path.join(process.env.HOME, 'vgc-data/regulations');
const FORMAT_DEX_DEFAULTS = {
  gen9championsvgc2026regmb: path.join(CODE_DIR, 'data/regmb-dex.json'),
  gen9vgc2024regf: path.join(CODE_DIR, 'data/regf-dex.json'),
  // The other regulations (src/regulations.py), built by scripts/build_regf_matchup_db.py --regulation.
  ...Object.fromEntries(Object.entries(require('../data/regulations.json'))
    .map(([tag, r]) => [r.format, path.join(REGULATIONS_ROOT, tag, 'dex.json')])),
};

function defaultDexForFormat(format) {
  if (process.env.VGC_DEX) return path.resolve(process.env.VGC_DEX);
  const id = String(format || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  if (FORMAT_DEX_DEFAULTS[id]) return FORMAT_DEX_DEFAULTS[id];
  return DEX;
}

function serializeVolatiles(p) {
  const out = Object.keys(p.volatiles || {});
  if (p.volatiles && p.volatiles.protosynthesis) {
    if (p.volatiles.protosynthesis.bestStat) out.push('protosynthesis' + p.volatiles.protosynthesis.bestStat);
    if (p.volatiles.protosynthesis.fromBooster) out.push('protosynthesis_booster');
  }
  if (p.volatiles && p.volatiles.quarkdrive) {
    if (p.volatiles.quarkdrive.bestStat) out.push('quarkdrive' + p.volatiles.quarkdrive.bestStat);
    if (p.volatiles.quarkdrive.fromBooster) out.push('quarkdrive_booster');
  }
  return out;
}

// Indexes in `stats` of the stats a nature raises and lowers; the engine needs them to change forme.
const STAT_INDEX = {atk: 1, def: 2, spa: 3, spd: 4, spe: 5};
function natureStats(b, p) {
  const n = b.dex.natures.get(p.set.nature);
  return n.plus ? [STAT_INDEX[n.plus], STAT_INDEX[n.minus]] : [0, 0];
}

// Where the two-turn move being charged is aimed (1 and 2 the foe's slots, -1 and -2 our own), else 0.
function chargeTarget(p) {
  const charging = p.volatiles && p.volatiles.twoturnmove && p.volatiles[p.volatiles.twoturnmove.move];
  return (charging && charging.targetLoc) || 0;
}

function serializeBattle(b) {
  return {
    sides: b.sides.map(sd => ({
      mons: sd.pokemon.map(p => ({
        species: p.species.id,
        maxhp: p.maxhp,
        hp: p.hp,
        stats: [
          p.maxhp,
          p.storedStats.atk,
          p.storedStats.def,
          p.storedStats.spa,
          p.storedStats.spd,
          p.storedStats.spe,
        ],
        nature: natureStats(b, p),
        boosts: [
          p.boosts.atk || 0,
          p.boosts.def || 0,
          p.boosts.spa || 0,
          p.boosts.spd || 0,
          p.boosts.spe || 0,
          p.boosts.accuracy || 0,
        ],
        // Once Intrepid Sword or Dauntless Shield has fired it does nothing more this battle.
        ability: (p.swordBoost && p.ability === 'intrepidsword') || (p.shieldBoost && p.ability === 'dauntlessshield')
          ? '' : p.ability || '',
        item: p.item || '',
        status: p.status || '',
        moves: p.moveSlots.map(m => m.id),
        pp: p.moveSlots.map(m => m.pp),
        disabled: p.moveSlots.map(m => !!m.disabled),
        volatiles: serializeVolatiles(p),
        stall_counter: p.volatiles && p.volatiles.stall
          ? Math.max(0, Math.round(Math.log(p.volatiles.stall.counter || 1) / Math.log(3)))
          : 0,
        active_move_actions: p.activeMoveActions || 0,
        last_move_idx: p.lastMove ? p.moveSlots.findIndex(m => m.id === p.lastMove.id) : -1,
        perish_turns: (p.volatiles && p.volatiles.perishsong && p.volatiles.perishsong.duration) || 0,
        charge_target: chargeTarget(p),
        can_mega: !!p.canMegaEvo,
        tera_type: p.teraType || '',
        terastallized: !!p.terastallized,
        can_tera: !!p.canTerastallize,
        base_types: Array.isArray(p.baseTypes) && p.baseTypes.length ? [...p.baseTypes] : [...p.species.types],
        stellar_boosted_types: Array.isArray(p.stellarBoostedTypes) ? [...p.stellarBoostedTypes] : [],
        fainted: !!p.fainted || p.hp <= 0,
        trapped: !!p.trapped,
      })),
      active: sd.active.map(p => (p && !p.fainted && p.hp > 0 ? sd.pokemon.indexOf(p) : -1)),
      mega_used: !sd.pokemon.some(p => p.canMegaEvo) &&
        sd.pokemon.some(p => p.species.forme && p.species.forme.startsWith('Mega')),
      tera_used: sd.pokemon.some(p => !!p.terastallized),
      force_switch: sd.activeRequest && sd.activeRequest.forceSwitch
        ? sd.activeRequest.forceSwitch.map(Boolean)
        : [false, false],
      reflect: sd.sideConditions.reflect ? (sd.sideConditions.reflect.duration || 1) : 0,
      light_screen: sd.sideConditions.lightscreen ? (sd.sideConditions.lightscreen.duration || 1) : 0,
      aurora_veil: sd.sideConditions.auroraveil ? (sd.sideConditions.auroraveil.duration || 1) : 0,
      tailwind: sd.sideConditions.tailwind ? (sd.sideConditions.tailwind.duration || 1) : 0,
      safeguard: sd.sideConditions.safeguard ? (sd.sideConditions.safeguard.duration || 1) : 0,
      mist: sd.sideConditions.mist ? (sd.sideConditions.mist.duration || 1) : 0,
      stealth_rock: !!sd.sideConditions.stealthrock,
      spikes: sd.sideConditions.spikes ? (sd.sideConditions.spikes.layers || 1) : 0,
      toxic_spikes: sd.sideConditions.toxicspikes ? (sd.sideConditions.toxicspikes.layers || 1) : 0,
      sticky_web: !!sd.sideConditions.stickyweb,
    })),
    weather: b.field.weather || '',
    weather_turns: (b.field.weatherState && b.field.weatherState.duration) || 0,
    terrain: b.field.terrain || '',
    terrain_turns: (b.field.terrainState && b.field.terrainState.duration) || 0,
    trick_room: (b.field.pseudoWeather.trickroom && b.field.pseudoWeather.trickroom.duration) || 0,
    gravity: (b.field.pseudoWeather.gravity && b.field.pseudoWeather.gravity.duration) || 0,
    turn: b.turn,
  };
}

class RustEngineClient {
  constructor(bin = BIN, dex = DEX) {
    this.proc = spawn(bin, [dex], {stdio: ['pipe', 'pipe', 'pipe']});
    this.rl = readline.createInterface({input: this.proc.stdout});
    this.queue = [];
    this.ready = new Promise((resolve, reject) => {
      this._resolveReady = resolve;
      this._rejectReady = reject;
    });
    this._gotReady = false;
    this.rl.on('line', line => {
      if (!line.trim()) return;
      let msg;
      try { msg = JSON.parse(line); } catch (e) { return; }
      if (!this._gotReady && msg.kind === 'ready') {
        this._gotReady = true;
        this._resolveReady(msg);
        return;
      }
      const next = this.queue.shift();
      if (next) {
        if (msg.error) next.reject(new Error(msg.error));
        else next.resolve(msg);
      }
    });
    this.proc.on('exit', code => {
      const err = new Error(`poke-engine-doubles exited with code ${code}`);
      if (!this._gotReady) this._rejectReady(err);
      while (this.queue.length) this.queue.shift().reject(err);
    });
  }

  async request(payload) {
    await this.ready;
    return new Promise((resolve, reject) => {
      this.queue.push({resolve, reject});
      this.proc.stdin.write(JSON.stringify(payload) + '\n');
    });
  }

  close() {
    try { this.proc.stdin.end(); } catch (e) { /* ignore */ }
    try { this.proc.kill(); } catch (e) { /* ignore */ }
  }
}

const sharedClients = new Map();
function getRustClient(dex = DEX, bin = BIN) {
  const d = dex || DEX;
  const b = bin || BIN;
  const key = `${b}::${d}`;
  if (!sharedClients.has(key)) sharedClients.set(key, new RustEngineClient(b, d));
  return sharedClients.get(key);
}
function closeRustClient() {
  for (const client of sharedClients.values()) client.close();
  sharedClients.clear();
}

module.exports = {
  RustEngineClient, getRustClient, closeRustClient, serializeBattle, defaultDexForFormat, BIN, DEX,
};
