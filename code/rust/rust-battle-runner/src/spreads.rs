//! Spreads dataset loader, Mulberry32 PRNG, and partial-information Stat Points / EV sampler.

use crate::dex_util::to_id;
use crate::paste::OtsSet;
use crate::tracker::SpeedBoundSet;
use serde::Deserialize;
use showdown_core::dex::{Dex, ModId, MoveCategory, NatureId, SpeciesId, Stat, Type};
use showdown_core::format::FormatConfig;
use showdown_core::state::stat_modify;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Exact Mulberry32 PRNG matching `foul_play_doubles.cjs:35-44`.
#[derive(Copy, Clone, Debug)]
pub struct Mulberry32(u32);

impl Mulberry32 {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }

    #[inline]
    pub fn next_u32_seed(&mut self) -> u64 {
        (self.next_f64() * 4294967296.0).floor() as u64 + 1
    }

    #[inline]
    pub fn gen_range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            ((self.next_f64() * (n as f64)).floor() as usize).min(n - 1)
        }
    }
}

pub fn weighted_pick<'a, T, F>(items: &'a [T], weight_fn: F, rng: &mut Mulberry32) -> &'a T
where
    F: Fn(&T) -> f64,
{
    let total: f64 = items.iter().map(&weight_fn).sum();
    let mut r = rng.next_f64() * total;
    for item in items {
        r -= weight_fn(item);
        if r <= 0.0 {
            return item;
        }
    }
    &items[items.len() - 1]
}

#[derive(Deserialize)]
struct RawStats6 {
    #[serde(default)]
    hp: Option<u16>,
    #[serde(default)]
    atk: Option<u16>,
    #[serde(default)]
    def: Option<u16>,
    #[serde(default)]
    spa: Option<u16>,
    #[serde(default)]
    spd: Option<u16>,
    #[serde(default)]
    spe: Option<u16>,
}

#[derive(Deserialize)]
struct RawSpreadEntry {
    #[serde(default)]
    nature: String,
    #[serde(default)]
    item: String,
    #[serde(default, rename = "teraType")]
    tera_type: String,
    evs: RawStats6,
    #[serde(default)]
    ivs: Option<RawStats6>,
    #[serde(default = "default_count")]
    count: f64,
}

fn default_count() -> f64 {
    1.0
}

#[derive(Clone, Debug)]
pub struct SpreadEntry {
    pub nature: NatureId,
    pub item_id: String,
    pub tera_type: Type,
    pub evs: [u8; 6],
    pub ivs: [u8; 6],
    pub count: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct SampledSpread {
    pub evs: [u8; 6],
    pub ivs: [u8; 6],
    pub nature: NatureId,
}

#[derive(Clone, Debug, Default)]
pub struct Spreads {
    table: HashMap<String, Vec<SpreadEntry>>,
}

fn parse_stat_array(raw: &RawStats6, default: u8) -> [u8; 6] {
    [
        raw.hp.map(|v| v as u8).unwrap_or(default),
        raw.atk.map(|v| v as u8).unwrap_or(default),
        raw.def.map(|v| v as u8).unwrap_or(default),
        raw.spa.map(|v| v as u8).unwrap_or(default),
        raw.spd.map(|v| v as u8).unwrap_or(default),
        raw.spe.map(|v| v as u8).unwrap_or(default),
    ]
}

impl Spreads {
    /// Load a Foul Play spreads JSON file (`FOUL_PLAY_SPREADS`).
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read spreads {}: {e}", path.display()))?;
        let raw_map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&text).map_err(|e| format!("parse spreads {}: {e}", path.display()))?;
        let mut table = HashMap::with_capacity(raw_map.len());
        for (key, val) in raw_map {
            if key.starts_with('_') {
                continue;
            }
            let entries: Vec<RawSpreadEntry> = serde_json::from_value(val)
                .map_err(|e| format!("parse spreads entry {key}: {e}"))?;
            let parsed: Vec<SpreadEntry> = entries
                .into_iter()
                .map(|r| SpreadEntry {
                    nature: Dex::nature_by_name(&r.nature),
                    item_id: to_id(&r.item),
                    tera_type: Type::from_name(&r.tera_type),
                    evs: parse_stat_array(&r.evs, 0),
                    ivs: r.ivs.as_ref().map(|x| parse_stat_array(x, 31)).unwrap_or([31; 6]),
                    count: r.count.max(1e-6),
                })
                .collect();
            table.insert(to_id(&key), parsed);
        }
        Ok(Self { table })
    }

    fn candidates(&self, ots: &OtsSet) -> Vec<&SpreadEntry> {
        let sp_id = Dex::species(ots.species).id;
        let Some(all) = self.table.get(sp_id) else {
            return Vec::new();
        };
        let item_id = Dex::item(ots.item).id;
        let has_nat = !Dex::nature(ots.nature).id.is_empty();
        if has_nat {
            let t1: Vec<_> = all
                .iter()
                .filter(|r| r.nature == ots.nature && r.item_id == item_id)
                .collect();
            if !t1.is_empty() {
                return t1;
            }
            let t2: Vec<_> = all.iter().filter(|r| r.nature == ots.nature).collect();
            if !t2.is_empty() {
                return t2;
            }
        } else {
            let t1: Vec<_> = all
                .iter()
                .filter(|r| {
                    r.item_id == item_id
                        && (ots.tera_type == Type::None || r.tera_type == Type::None || r.tera_type == ots.tera_type)
                })
                .collect();
            if !t1.is_empty() {
                return t1;
            }
            let t2: Vec<_> = all.iter().filter(|r| r.item_id == item_id).collect();
            if !t2.is_empty() {
                return t2;
            }
        }
        all.iter().collect()
    }

    /// Sample a consistent (EV/SP, IV, Nature) spread for `ots` constrained by per-species `speed_bounds`.
    pub fn sample_spread(
        &self,
        ots: &OtsSet,
        speed_bounds: Option<&SpeedBoundSet>,
        format: &FormatConfig,
        rng: &mut Mulberry32,
    ) -> SampledSpread {
        let all = self.candidates(ots);
        if all.is_empty() {
            return default_spread(ots, format);
        }
        let filtered: Vec<&SpreadEntry> = match speed_bounds {
            Some(bounds) if !bounds.is_empty() => all
                .iter()
                .copied()
                .filter(|r| {
                    let nat = effective_nature(ots.nature, r.nature);
                    bounds.entries.iter().flatten().all(|b| {
                        if b.min == 0 && b.max >= 9999 {
                            return true;
                        }
                        let base_spe = Dex::species(b.species).base_stats[Stat::Spe as usize];
                        let spe = stat_modify(
                            base_spe,
                            r.evs[Stat::Spe as usize],
                            r.ivs[Stat::Spe as usize],
                            ots.level,
                            nat,
                            Stat::Spe as usize,
                            format,
                        );
                        spe >= b.min && spe <= b.max
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        let pool = if filtered.is_empty() { &all } else { &filtered };
        let picked = *weighted_pick(pool, |r| r.count, rng);
        SampledSpread {
            evs: picked.evs,
            ivs: picked.ivs,
            nature: effective_nature(ots.nature, picked.nature),
        }
    }
}

fn effective_nature(ots_nat: NatureId, fallback: NatureId) -> NatureId {
    if !Dex::nature(ots_nat).id.is_empty() {
        ots_nat
    } else if !Dex::nature(fallback).id.is_empty() {
        fallback
    } else {
        Dex::nature_by_name("Serious")
    }
}

fn default_spread(ots: &OtsSet, format: &FormatConfig) -> SampledSpread {
    let nat = effective_nature(ots.nature, Dex::nature_by_name("Serious"));
    let nat_data = Dex::nature(nat);
    let physical = (0..ots.move_count as usize)
        .any(|i| Dex::move_data_for_mod(ots.moves[i], format.mod_id).category == MoveCategory::Physical);
    let use_spa = nat_data.plus == Some(Stat::Spa) || (!physical && nat_data.plus != Some(Stat::Atk));
    let evs = if format.mod_id == ModId::Champions {
        [
            2,
            if !use_spa { 32 } else { 0 },
            0,
            if use_spa { 32 } else { 0 },
            0,
            32,
        ]
    } else {
        [
            4,
            if !use_spa { 252 } else { 0 },
            0,
            if use_spa { 252 } else { 0 },
            0,
            252,
        ]
    };
    SampledSpread {
        evs,
        ivs: [31; 6],
        nature: nat,
    }
}

/// Compute all 6 Pokémon stats from a spread via `showdown_core::state::stat_modify`.
pub fn compute_stats(
    species: SpeciesId,
    evs: [u8; 6],
    ivs: [u8; 6],
    level: u8,
    nature: NatureId,
    format: &FormatConfig,
) -> [u16; 6] {
    let sp = Dex::species(species);
    let mut stats = [0u16; 6];
    for s in 0..6 {
        stats[s] = stat_modify(sp.base_stats[s], evs[s], ivs[s], level, nature, s, format);
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_bound_filters_candidates() {
        let mut spreads = Spreads::default();
        let sp = Dex::species_by_name("Incineroar");
        let slow = SpreadEntry {
            nature: Dex::nature_by_name("Careful"),
            item_id: "sitrusberry".to_owned(),
            tera_type: Type::None,
            evs: [32, 0, 10, 0, 24, 0],
            ivs: [31; 6],
            count: 100.0,
        };
        let fast = SpreadEntry {
            nature: Dex::nature_by_name("Careful"),
            item_id: "sitrusberry".to_owned(),
            tera_type: Type::None,
            evs: [20, 0, 6, 0, 8, 32],
            ivs: [31; 6],
            count: 1.0,
        };
        spreads.table.insert("incineroar".to_owned(), vec![slow, fast]);
        let ots = OtsSet {
            species: sp,
            item: Dex::item_by_name("Sitrus Berry"),
            ability: Dex::ability_by_name("Intimidate"),
            moves: [Dex::move_by_name("Fake Out"); 4],
            move_count: 1,
            nature: Dex::nature_by_name("Careful"),
            level: 50,
            tera_type: Type::None,
        };
        let fmt = FormatConfig::champions_vgc_reg_mb();
        // Incineroar base Spe=60: +0 SP -> 80, +32 SP -> 112.
        let mut bounds = SpeedBoundSet::default();
        bounds.tighten(sp, Some(105), None);
        let mut rng = Mulberry32::new(42);
        let picked = spreads.sample_spread(&ots, Some(&bounds), &fmt, &mut rng);
        assert_eq!(picked.evs[Stat::Spe as usize], 32);
    }

    #[test]
    fn mega_speed_bound_filters_using_mega_base_speed() {
        let mut spreads = Spreads::default();
        let base_sp = Dex::species_by_name("Garchomp");
        let mega_sp = Dex::species_by_name("Garchomp-Mega");
        // In Reg M-B at Level 50:
        // Base Garchomp (base Spe 102) + 0 SP Careful -> Spe 122.
        // Base Garchomp (base Spe 102) + 32 SP Careful -> Spe 154.
        // Mega Garchomp (base Spe 92) + 0 SP Careful -> Spe 112.
        // Mega Garchomp (base Spe 92) + 32 SP Careful -> Spe 144.
        // An observed Mega Speed ceiling of max_spe = 148 allows +32 SP on Mega (144 <= 148),
        // even though base Garchomp with +32 SP would have been 154 (> 148)!
        // Meanwhile, min_spe = 130 eliminates the +0 SP spread (112 < 130).
        let slow = SpreadEntry {
            nature: Dex::nature_by_name("Careful"),
            item_id: "garchompite".to_owned(),
            tera_type: Type::None,
            evs: [32, 32, 2, 0, 0, 0],
            ivs: [31; 6],
            count: 100.0,
        };
        let fast = SpreadEntry {
            nature: Dex::nature_by_name("Careful"),
            item_id: "garchompite".to_owned(),
            tera_type: Type::None,
            evs: [2, 32, 0, 0, 0, 32],
            ivs: [31; 6],
            count: 1.0,
        };
        spreads.table.insert("garchomp".to_owned(), vec![slow, fast]);
        let ots = OtsSet {
            species: base_sp,
            item: Dex::item_by_name("Garchompite"),
            ability: Dex::ability_by_name("Rough Skin"),
            moves: [Dex::move_by_name("Earthquake"); 4],
            move_count: 1,
            nature: Dex::nature_by_name("Careful"),
            level: 50,
            tera_type: Type::None,
        };
        let fmt = FormatConfig::champions_vgc_reg_mb();
        let mut bounds = SpeedBoundSet::default();
        bounds.tighten(mega_sp, Some(130), Some(148));
        let mut rng = Mulberry32::new(7);
        let picked = spreads.sample_spread(&ots, Some(&bounds), &fmt, &mut rng);
        assert_eq!(picked.evs[Stat::Spe as usize], 32);
    }
}
