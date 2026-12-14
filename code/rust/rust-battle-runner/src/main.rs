//! JSON-lines Pokémon Showdown battle runner built on `showdown-core` + `poke-engine-doubles`.
//!
//! Drop-in protocol replacement for `node code/src/foul_play_doubles_runner.cjs`.

mod battle_loop;
mod bridge;
mod dex_util;
mod options;
mod paste;
mod spreads;
mod tracker;

use battle_loop::{run_battle, BattleOutcome, BattleResources, PlayerSpec, SideStatsOut};
use dex_util::{normalize_format_id, to_id, REGF_FORMAT_ID, REGMB_FORMAT_ID};
use paste::parse_paste;
use poke_engine_doubles::dex::Dex as PeDex;
use serde::{Deserialize, Serialize};
use showdown_core::dex::Dex as ScDex;
use showdown_core::state::PokemonState;
use spreads::Spreads;
use std::collections::HashMap;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct StartRequest {
    kind: String,
    #[serde(default)]
    id: serde_json::Value,
    #[serde(default)]
    a: String,
    #[serde(default)]
    b: String,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    dex: Option<String>,
    #[serde(default)]
    spreads: Option<String>,
    p1: Option<PlayerSpec>,
    p2: Option<PlayerSpec>,
}

#[derive(Serialize)]
struct ResultOut {
    kind: &'static str,
    id: serde_json::Value,
    winner: Option<&'static str>,
    turns: u16,
    ms: f64,
    stats: SideStatsOut,
}

#[derive(Serialize)]
struct ErrorOut {
    kind: &'static str,
    id: serde_json::Value,
    error: String,
}

#[derive(Serialize)]
struct InspectedMon {
    species: String,
    ability: String,
    item: String,
    nature: String,
    moves: Vec<String>,
    stats: [u16; 6],
    maxhp: u16,
}

#[derive(Serialize)]
struct InspectOut {
    kind: &'static str,
    id: serde_json::Value,
    sets: Vec<InspectedMon>,
}

#[derive(Serialize)]
struct ReadyOut<'a> {
    kind: &'static str,
    referee: &'static str,
    format: &'a str,
    is_champions: bool,
    allow_mega: bool,
    allow_tera: bool,
    species: usize,
    moves: usize,
}

fn data_dir_fallback() -> PathBuf {
    for start in [env::current_exe().ok(), env::current_dir().ok()].into_iter().flatten() {
        for anc in start.ancestors() {
            let direct = anc.join("data");
            if direct.join("regmb-dex.json").is_file() {
                return direct;
            }
            let nested = anc.join("code/data");
            if nested.join("regmb-dex.json").is_file() {
                return nested;
            }
        }
    }
    PathBuf::from("code/data")
}

fn default_dex_path(format_id: &str) -> PathBuf {
    if let Ok(p) = env::var("VGC_DEX") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if format_id == REGF_FORMAT_ID {
        if let Ok(p) = env::var("REGF_DEX") {
            if !p.is_empty() {
                return PathBuf::from(p);
            }
        }
        return data_dir_fallback().join("regf-dex.json");
    }
    if let Ok(p) = env::var("REGMB_DEX") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    data_dir_fallback().join("regmb-dex.json")
}

fn default_spreads_path(format_id: &str) -> PathBuf {
    if let Ok(p) = env::var("FOUL_PLAY_SPREADS") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if format_id == REGF_FORMAT_ID {
        data_dir_fallback().join("foul-play-doubles-regf-spreads.json")
    } else {
        data_dir_fallback().join("foul-play-doubles-spreads.json")
    }
}

struct ResourceCache {
    dexes: HashMap<PathBuf, PeDex>,
    spreads: HashMap<PathBuf, Spreads>,
}

impl ResourceCache {
    fn new() -> Self {
        Self {
            dexes: HashMap::new(),
            spreads: HashMap::new(),
        }
    }

    fn get_dex(&mut self, path: &Path) -> Result<&PeDex, String> {
        let key = path.to_path_buf();
        if !self.dexes.contains_key(&key) {
            let loaded = PeDex::load(path)?;
            self.dexes.insert(key.clone(), loaded);
        }
        Ok(&self.dexes[&key])
    }

    fn get_spreads(&mut self, path: &Path) -> Result<&Spreads, String> {
        let key = path.to_path_buf();
        if !self.spreads.contains_key(&key) {
            if !path.is_file() {
                return Err(format!("spreads file not found: {}", path.display()));
            }
            let loaded = Spreads::load(path)?;
            self.spreads.insert(key.clone(), loaded);
        }
        Ok(&self.spreads[&key])
    }
}

fn inspect_team(paste: &str, format_str: &str) -> Result<Vec<InspectedMon>, String> {
    let (_, fmt) = normalize_format_id(format_str)?;
    let parsed = parse_paste(paste, &fmt)?;
    let out = parsed
        .iter()
        .map(|p| {
            let st = PokemonState::from_set(&p.set, &fmt);
            let moves = (0..p.set.move_count as usize)
                .map(|i| ScDex::move_data(p.set.moves[i]).id.to_owned())
                .collect();
            InspectedMon {
                species: ScDex::species(p.set.species).name.to_owned(),
                ability: ScDex::ability(p.set.ability).name.to_owned(),
                item: if p.set.item.is_none() {
                    String::new()
                } else {
                    ScDex::item(p.set.item).name.to_owned()
                },
                nature: ScDex::nature(p.set.nature).name.to_owned(),
                moves,
                stats: st.stats,
                maxhp: st.maxhp,
            }
        })
        .collect();
    Ok(out)
}

fn write_json_line<T: Serialize>(out: &mut impl Write, value: &T) -> io::Result<()> {
    let json =
        serde_json::to_string(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    writeln!(out, "{json}")?;
    out.flush()
}

fn main() {
    let default_fmt = match env::var("VGC_FORMAT") {
        Ok(raw) if !raw.trim().is_empty() => match normalize_format_id(&raw) {
            Ok((norm, _)) => norm,
            Err(e) => {
                eprintln!("rust-battle-runner invalid VGC_FORMAT {raw:?}: {e}");
                std::process::exit(1);
            }
        },
        _ => REGMB_FORMAT_ID,
    };

    let mut cache = ResourceCache::new();
    let startup_dex = default_dex_path(default_fmt);
    let startup_spreads = default_spreads_path(default_fmt);
    let loaded_dex = match cache.get_dex(&startup_dex) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("rust-battle-runner startup failed loading dex {}: {e}", startup_dex.display());
            std::process::exit(1);
        }
    };
    let species_count = loaded_dex.species.len();
    let moves_count = loaded_dex.moves.len();
    let is_champions = loaded_dex.format.is_champions;
    let allow_mega = loaded_dex.format.allow_mega;
    let allow_tera = loaded_dex.format.allow_tera;
    let dex_fmt = loaded_dex.format_id.clone();

    if let Err(e) = cache.get_spreads(&startup_spreads) {
        eprintln!("rust-battle-runner startup failed loading spreads {}: {e}", startup_spreads.display());
        std::process::exit(1);
    }

    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    if write_json_line(
        &mut stdout,
        &ReadyOut {
            kind: "ready",
            referee: "showdown-core",
            format: &dex_fmt,
            is_champions,
            allow_mega,
            allow_tera,
            species: species_count,
            moves: moves_count,
        },
    )
    .is_err()
    {
        return;
    }

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: StartRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                if write_json_line(
                    &mut stdout,
                    &ErrorOut {
                        kind: "error",
                        id: serde_json::Value::Null,
                        error: format!("invalid request JSON: {e}"),
                    },
                )
                .is_err()
                {
                    break;
                }
                continue;
            }
        };

        let fmt_raw = req.format.as_deref().unwrap_or(default_fmt);
        if req.kind == "inspect" {
            let res = match inspect_team(&req.a, fmt_raw) {
                Ok(sets) => write_json_line(
                    &mut stdout,
                    &InspectOut {
                        kind: "inspect",
                        id: req.id,
                        sets,
                    },
                ),
                Err(error) => write_json_line(
                    &mut stdout,
                    &ErrorOut {
                        kind: "error",
                        id: req.id,
                        error,
                    },
                ),
            };
            if res.is_err() {
                break;
            }
            continue;
        }

        if req.kind != "start" {
            if write_json_line(
                &mut stdout,
                &ErrorOut {
                    kind: "error",
                    id: req.id,
                    error: format!("unsupported message kind: {:?}", req.kind),
                },
            )
            .is_err()
            {
                break;
            }
            continue;
        }

        let (norm_fmt, _) = match normalize_format_id(fmt_raw) {
            Ok(v) => v,
            Err(error) => {
                if write_json_line(&mut stdout, &ErrorOut { kind: "error", id: req.id, error })
                    .is_err()
                {
                    break;
                }
                continue;
            }
        };
        let dex_path = req
            .dex
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| default_dex_path(norm_fmt));
        let spreads_path = req
            .spreads
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| default_spreads_path(norm_fmt));

        let (Some(p1), Some(p2)) = (req.p1.as_ref(), req.p2.as_ref()) else {
            if write_json_line(
                &mut stdout,
                &ErrorOut {
                    kind: "error",
                    id: req.id,
                    error: "missing p1 or p2 spec".to_owned(),
                },
            )
            .is_err()
            {
                break;
            }
            continue;
        };

        let result: Result<BattleOutcome, String> = (|| {
            cache.get_dex(&dex_path)?;
            cache.get_spreads(&spreads_path)?;
            let pe_dex = &cache.dexes[&dex_path];
            let spreads = &cache.spreads[&spreads_path];
            if to_id(&pe_dex.format_id) != to_id(norm_fmt) {
                return Err(format!(
                    "dex format '{}' does not match battle format '{}'",
                    pe_dex.format_id, norm_fmt
                ));
            }
            let res = BattleResources { spreads, pe_dex };
            run_battle(&req.a, &req.b, req.seed, norm_fmt, p1, p2, &res)
        })();

        let write_res = match result {
            Ok(out) => write_json_line(
                &mut stdout,
                &ResultOut {
                    kind: "result",
                    id: req.id,
                    winner: out.winner,
                    turns: out.turns,
                    ms: out.ms,
                    stats: out.stats,
                },
            ),
            Err(error) => write_json_line(
                &mut stdout,
                &ErrorOut {
                    kind: "error",
                    id: req.id,
                    error,
                },
            ),
        };
        if write_res.is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_spreads_fails_fast_on_missing_path() {
        let mut cache = ResourceCache::new();
        let err = cache
            .get_spreads(Path::new("/tmp/definitely_missing_spreads_123456.json"))
            .unwrap_err();
        assert!(err.contains("spreads file not found"));
    }

    #[test]
    fn ready_out_serializes_valid_json() {
        let mut buf = Vec::new();
        write_json_line(
            &mut buf,
            &ReadyOut {
                kind: "ready",
                referee: "showdown-core",
                format: "gen9championsvgc2026regmb",
                is_champions: true,
                allow_mega: true,
                allow_tera: false,
                species: 100,
                moves: 200,
            },
        )
        .unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&buf).expect("ReadyOut must be valid JSON");
        assert_eq!(v["kind"], "ready");
        assert_eq!(v["referee"], "showdown-core");
        assert_eq!(v["format"], "gen9championsvgc2026regmb");
    }
}
