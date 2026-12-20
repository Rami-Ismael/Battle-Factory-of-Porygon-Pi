#!/usr/bin/env node
// Export a regulation-parameterized dex JSON from the pinned local Pokémon Showdown runtime
// for code/rust/poke-engine-doubles. Supports any VGC format (Gen 9 Reg F/G/H, Champions Reg M-B,
// Gen 8 VGC 2022, etc.) and embeds explicit format mechanics rules alongside species/moves/items.
//
// Usage:
//   node code/scripts/export_regulation_dex.cjs --format gen9vgc2024regf --out code/data/regf-dex.json
'use strict';

const fs = require('fs');
const path = require('path');

const RT = process.env.SHOWDOWN_RUNTIME || path.join(process.env.HOME, 'vgc-data/battle-evaluations/runtime');
const {Dex} = require(path.join(RT, 'dist/sim'));

const toID = s => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');

function parseArgs(argv) {
  const out = {format: 'gen9vgc2024regf', out: ''};
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--format' && argv[i + 1]) out.format = argv[++i];
    else if (argv[i] === '--out' && argv[i + 1]) out.out = argv[++i];
  }
  if (!out.out) {
    const codeDir = path.resolve(__dirname, '..');
    const tag = out.format === 'gen9vgc2024regf' ? 'regf' : toID(out.format);
    out.out = path.join(codeDir, 'data', `${tag}-dex.json`);
  }
  return out;
}

function cleanBoosts(b) {
  if (!b || typeof b !== 'object') return null;
  const out = {};
  for (const k of ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy']) {
    if (typeof b[k] === 'number' && b[k] !== 0) out[k] = b[k];
  }
  return Object.keys(out).length ? out : null;
}

function inferRules(formatId, fmt, dex) {
  const fid = toID(formatId);
  const isChampions = fid.includes('champions');
  const gen = dex.gen || 9;
  const ruleset = new Set((fmt.ruleset || []).map(toID));
  const banlist = new Set((fmt.banlist || []).map(toID));
  const teraBanned = ruleset.has('terastalclause') || banlist.has('terastallization');
  const allowMega = isChampions || gen === 6 || gen === 7 || fid.includes('nationaldex');
  const allowTera = !isChampions && gen === 9 && !teraBanned;
  return {
    gen,
    isChampions,
    allowMega,
    allowTera,
    maxSleepTurns: isChampions ? 2 : 3,
    freezeThawPct: isChampions ? 25 : 20,
    fullParaDenom: isChampions ? 8 : 4,
    statSystem: isChampions ? 'stat_points' : 'evs',
  };
}

function exportDex(formatId) {
  const fmt = Dex.formats.get(formatId);
  if (!fmt || !fmt.exists) {
    throw new Error(`Unknown Showdown format: ${formatId}`);
  }
  const fdex = Dex.forFormat(fmt.id);
  const rules = inferRules(fmt.id, fmt, fdex);

  const species = {};
  for (const sp of fdex.species.all()) {
    if (!sp.exists || sp.num <= 0) continue;
    const abList = Object.values(sp.abilities || {}).map(toID).filter(Boolean);
    species[sp.id] = {
      name: sp.name,
      baseSpecies: sp.baseSpecies || sp.name,
      types: [...(sp.types || ['Normal'])],
      baseStats: {
        hp: sp.baseStats.hp,
        atk: sp.baseStats.atk,
        def: sp.baseStats.def,
        spa: sp.baseStats.spa,
        spd: sp.baseStats.spd,
        spe: sp.baseStats.spe,
      },
      weightkg: sp.weightkg || 50,
      abilities: [...new Set(abList)],
      forme: sp.forme || '',
      requiredItem: sp.requiredItem ? toID(sp.requiredItem) : '',
      changesFrom: sp.changesFrom ? toID(sp.changesFrom) : '',
    };
  }

  const moves = {};
  for (const mv of fdex.moves.all()) {
    if (!mv.exists) continue;
    const flags = Object.entries(mv.flags || {})
      .filter(([, v]) => !!v)
      .map(([k]) => k)
      .sort();
    const secRaw = mv.secondary || (Array.isArray(mv.secondaries) && mv.secondaries[0]) || null;
    const secondary = secRaw ? {
      chance: typeof secRaw.chance === 'number' ? secRaw.chance : 100,
      status: secRaw.status || '',
      volatileStatus: secRaw.volatileStatus || '',
      boosts: cleanBoosts(secRaw.boosts),
      selfBoost: cleanBoosts(secRaw.self && secRaw.self.boosts),
    } : null;
    moves[mv.id] = {
      name: mv.name,
      type: mv.type || 'Normal',
      category: mv.category || 'Status',
      basePower: mv.basePower || 0,
      accuracy: mv.accuracy === true ? 0 : (typeof mv.accuracy === 'number' ? mv.accuracy : 100),
      pp: mv.pp || 5,
      priority: mv.priority || 0,
      target: mv.target || 'normal',
      flags,
      status: mv.status || '',
      volatileStatus: mv.volatileStatus || '',
      sideCondition: mv.sideCondition || '',
      pseudoWeather: mv.pseudoWeather || '',
      weather: mv.weather || '',
      terrain: mv.terrain || '',
      boosts: cleanBoosts(mv.boosts),
      selfBoost: cleanBoosts((mv.self && mv.self.boosts) || (mv.selfBoost && mv.selfBoost.boosts)),
      selfSwitch: !!mv.selfSwitch,
      secondary,
      drain: Array.isArray(mv.drain) ? mv.drain : null,
      recoil: Array.isArray(mv.recoil) ? mv.recoil : null,
      heal: Array.isArray(mv.heal) ? mv.heal : null,
      multihit: mv.multihit || null,
      critRatio: mv.critRatio || 1,
      willCrit: !!mv.willCrit,
      ignoreEvasion: !!mv.ignoreEvasion,
      ignoreDefensive: !!mv.ignoreDefensive,
      overrideOffensiveStat: mv.overrideOffensiveStat || '',
      overrideDefensiveStat: mv.overrideDefensiveStat || '',
      forceSwitch: !!mv.forceSwitch,
      breaksProtect: !!mv.breaksProtect,
    };
  }

  const items = {};
  const megaMap = {};
  for (const it of fdex.items.all()) {
    if (!it.exists) continue;
    let megaStone = null;
    if (rules.allowMega && it.megaStone) {
      if (typeof it.megaStone === 'object' && !Array.isArray(it.megaStone)) {
        megaStone = {};
        for (const [baseName, targetName] of Object.entries(it.megaStone)) {
          const bId = toID(baseName), tId = toID(targetName);
          megaStone[bId] = tId;
          megaMap[`${bId}:${it.id}`] = tId;
        }
      } else if (typeof it.megaStone === 'string' && it.megaEvolves) {
        const bId = toID(it.megaEvolves), tId = toID(it.megaStone);
        megaStone = {[bId]: tId};
        megaMap[`${bId}:${it.id}`] = tId;
      }
    }
    items[it.id] = {
      name: it.name,
      megaStone,
      isBerry: !!it.isBerry,
      isChoice: !!it.isChoice,
      onBasePowerType: it.onPlate || it.onMemory || it.onDrive || '',
    };
  }

  return {
    format: fmt.id,
    rules,
    species,
    moves,
    items,
    megaMap,
  };
}

if (require.main === module) {
  const args = parseArgs(process.argv);
  const data = exportDex(args.format);
  fs.mkdirSync(path.dirname(args.out), {recursive: true});
  fs.writeFileSync(args.out, JSON.stringify(data) + '\n');
  console.log(JSON.stringify({
    out: args.out,
    format: data.format,
    rules: data.rules,
    species: Object.keys(data.species).length,
    moves: Object.keys(data.moves).length,
    items: Object.keys(data.items).length,
    megaMap: Object.keys(data.megaMap).length,
  }));
}

module.exports = {exportDex, inferRules};
