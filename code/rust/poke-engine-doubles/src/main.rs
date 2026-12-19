mod dex;
mod search;
mod sim;
mod state;

use dex::*;
use search::*;
use serde::{Deserialize, Serialize};
use sim::*;
use state::*;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Deserialize)]
struct WireMon {
    species: String,
    #[serde(rename = "maxhp")]
    max_hp: u16,
    hp: u16,
    stats: [u16; 6], // hp, atk, def, spa, spd, spe
    #[serde(default)]
    nature: [u8; 2], // index in `stats` of the raised and the lowered stat
    #[serde(default)]
    boosts: [i8; 6],
    ability: String,
    item: String,
    #[serde(default)]
    status: String,
    moves: Vec<String>,
    #[serde(default)]
    pp: Vec<u8>,
    #[serde(default)]
    disabled: Vec<bool>,
    #[serde(default)]
    volatiles: Vec<String>,
    #[serde(default)]
    stall_counter: u8,
    #[serde(default)]
    active_move_actions: u8,
    #[serde(default)]
    last_move_idx: i8,
    /// Residuals left on Perish Song (3 = 'perish3'); 0 = not sent.
    #[serde(default)]
    perish_turns: u8,
    /// Target of the two-turn move being charged.
    #[serde(default)]
    charge_target: i8,
    #[serde(default)]
    can_mega: bool,
    #[serde(default)]
    tera_type: String,
    #[serde(default)]
    terastallized: bool,
    #[serde(default)]
    can_tera: bool,
    #[serde(default)]
    base_types: Vec<String>,
    #[serde(default)]
    stellar_boosted_types: Vec<String>,
    #[serde(default)]
    fainted: bool,
    #[serde(default)]
    trapped: bool,
}

#[derive(Deserialize)]
struct WireSide {
    mons: Vec<WireMon>,
    active: [i8; 2],
    #[serde(default)]
    mega_used: bool,
    #[serde(default)]
    tera_used: bool,
    #[serde(default)]
    force_switch: [bool; 2],
    #[serde(default)]
    reflect: u8,
    #[serde(default)]
    light_screen: u8,
    #[serde(default)]
    aurora_veil: u8,
    #[serde(default)]
    tailwind: u8,
    #[serde(default)]
    safeguard: u8,
    #[serde(default)]
    mist: u8,
    #[serde(default)]
    stealth_rock: bool,
    #[serde(default)]
    spikes: u8,
    #[serde(default)]
    toxic_spikes: u8,
    #[serde(default)]
    sticky_web: bool,
}

#[derive(Deserialize)]
struct WireState {
    sides: [WireSide; 2],
    #[serde(default)]
    weather: String,
    #[serde(default)]
    weather_turns: u8,
    #[serde(default)]
    terrain: String,
    #[serde(default)]
    terrain_turns: u8,
    #[serde(default)]
    trick_room: u8,
    #[serde(default)]
    gravity: u8,
    #[serde(default)]
    turn: u16,
}

#[derive(Deserialize)]
struct Request {
    cmd: String,
    #[serde(default)]
    policy: String,
    #[serde(default)]
    ms: u64,
    #[serde(default)]
    iterations: u32,
    #[serde(default = "default_seed")]
    seed: u64,
    state: Option<WireState>,
    teams: Option<[Vec<WireMon>; 2]>,
    #[serde(rename = "myOptions")]
    my_options: Option<[Vec<String>; 2]>,
    p1: Option<String>,
    p2: Option<String>,
    /// Stop a fixed-budget search once no remaining iteration can change the chosen action.
    /// Off by default: the choice stays the same, but reported visits and iterations shrink.
    #[serde(default, rename = "earlyStop")]
    early_stop: bool,
    /// Build a search node's option lists on its first revisit instead of at creation (faster).
    /// Off by default: it changes choices, because the revisit state can offer different options.
    #[serde(default, rename = "lazyExpand")]
    lazy_expand: bool,
    /// Team Preview: search lead pairs first, then back pairs (run_preview_leads_first). Applies to the
    /// modes scored by 3 greedy turns; FlatMonteCarlo and UctRollout keep run_preview_search.
    #[serde(default, rename = "previewLeadsFirst")]
    preview_leads_first: bool,
    /// Leads-first stage budgets; 0 uses PREVIEW_LEAD_ITERS / PREVIEW_BACK_ITERS, other values are clamped to
    /// at least 15 / 6 and at most PREVIEW_STAGE_ITERS_MAX. `ms` and `iterations` do not apply to leads-first.
    #[serde(default, rename = "previewLeadIters")]
    preview_lead_iters: u32,
    #[serde(default, rename = "previewBackIters")]
    preview_back_iters: u32,
}

fn default_seed() -> u64 {
    1
}

#[derive(Serialize)]
struct OptOut {
    choice: String,
    share: f32,
    n: u32,
    w: f32,
}

#[derive(Serialize)]
struct SearchOut {
    choice: String,
    iterations: u32,
    slots: [Vec<OptOut>; 2],
    joint: Vec<OptOut>,
}

#[derive(Serialize)]
struct StepOut {
    p1_hp: Vec<u16>,
    p2_hp: Vec<u16>,
    p1_status: Vec<u8>,
    p2_status: Vec<u8>,
    /// Each output position's move ids. Showdown and this engine both reorder a side's Pokémon on a
    /// switch, so a caller matching outcomes to Pokémon across a pivot needs an identity per position.
    p1_moves: Vec<[u16; 4]>,
    p2_moves: Vec<[u16; 4]>,
    turn: u16,
    terminal: Option<f32>,
}

#[derive(Serialize)]
struct PreviewOut {
    choice: String,
    iterations: u32,
    options: Vec<OptOut>,
    foe_affinities: [f32; 6],
}

fn mon_from_wire(wm: &WireMon, dex: &Dex) -> Mon {
    let sp_id = dex.species_id(&wm.species);
    let sp = &dex.species[sp_id as usize];
    let item_id = to_id(&wm.item);
    let is_mega_stone = dex.format.allow_mega && dex.mega_stones.contains_key(&item_id);
    let mega_target = if dex.format.allow_mega {
        *dex.mega_map.get(&(sp_id, item_id.clone())).unwrap_or(&0)
    } else {
        0
    };
    let base_types = if !wm.base_types.is_empty() {
        [
            wm.base_types.first().map(|s| parse_type(s)).unwrap_or(sp.types[0]),
            wm.base_types.get(1).map(|s| parse_type(s)).unwrap_or(TYPE_NONE),
        ]
    } else {
        sp.types
    };
    let tera_type = if dex.format.allow_tera {
        parse_type(&wm.tera_type)
    } else {
        TYPE_NONE
    };
    let terastallized = dex.format.allow_tera && wm.terastallized && tera_type != TYPE_NONE;
    let active_types = if terastallized && tera_type != TYPE_STELLAR {
        [tera_type, TYPE_NONE]
    } else {
        base_types
    };
    let mut stellar_boosted_mask = 0u32;
    for tname in &wm.stellar_boosted_types {
        let t = parse_type(tname);
        if t < 18 {
            stellar_boosted_mask |= 1u32 << t;
        }
    }
    let mut m = Mon {
        species_id: sp_id,
        mega_target,
        max_hp: wm.max_hp.max(1),
        hp: wm.hp,
        stats: wm.stats,
        nature: wm.nature,
        boosts: wm.boosts,
        types: active_types,
        base_types,
        tera_type,
        terastallized,
        can_tera: dex.format.allow_tera && wm.can_tera && !terastallized && tera_type != TYPE_NONE,
        stellar_boosted_mask,
        ability: Ability::from_id_for_format(&to_id(&wm.ability), dex.format.is_champions),
        item: Item::from_id_for_format(&item_id, is_mega_stone, dex.format.is_champions),
        status: parse_status(&wm.status),
        sleep_turns: if parse_status(&wm.status) == STATUS_SLP {
            dex.format.max_sleep_turns.min(2)
        } else {
            0
        },
        toxic_counter: 0,
        moves: [0; 4],
        pp: [16; 4],
        disabled: [false; 4],
        move_count: wm.moves.len().min(4) as u8,
        volatiles: 0,
        sub_hp: 0,
        stall_counter: wm.stall_counter,
        active_move_actions: wm.active_move_actions,
        last_move_idx: wm.last_move_idx,
        locked_move_idx: -1,
        charge_target: 0,
        taunt_turns: 0,
        encore_turns: 0,
        confuse_turns: 0,
        perish_turns: 0,
        yawn_turns: 0,
        fainted: wm.fainted || wm.hp == 0,
        can_mega: dex.format.allow_mega && wm.can_mega && mega_target > 0,
        is_trapped: wm.trapped,
    };
    for (k, mv) in wm.moves.iter().take(4).enumerate() {
        m.moves[k] = dex.move_id(mv);
        if let Some(&pp) = wm.pp.get(k) {
            m.pp[k] = pp;
        }
        if let Some(&dis) = wm.disabled.get(k) {
            // The engine applies this rule itself from the last move, so it lapses after a turn.
            m.disabled[k] = dis && dex.moves[m.moves[k] as usize].tag != MoveTag::CantUseTwice;
        }
    }
    for v in &wm.volatiles {
        match v.as_str() {
            "substitute" => {
                m.volatiles |= V_SUBSTITUTE;
                m.sub_hp = (m.max_hp / 4).max(1);
            }
            "confusion" => { m.volatiles |= V_CONFUSION; m.confuse_turns = 2; }
            "taunt" => { m.volatiles |= V_TAUNT; m.taunt_turns = 2; }
            "encore" => { m.volatiles |= V_ENCORE; m.encore_turns = 2; m.locked_move_idx = m.last_move_idx; }
            "yawn" => { m.volatiles |= V_YAWN; m.yawn_turns = 1; }
            "leechseed" => m.volatiles |= V_LEECHSEED,
            "perishsong" => { m.volatiles |= V_PERISH; m.perish_turns = if dex.format.is_champions || wm.perish_turns == 0 { 2 } else { wm.perish_turns }; }
            "choicelock" => { m.volatiles |= V_CHOICELOCK; m.locked_move_idx = m.last_move_idx; }
            "focusenergy" => m.volatiles |= V_FOCUS_ENERGY,
            "commanding" if !dex.format.is_champions => m.volatiles |= V_COMMANDING,
            "flashfire" if !dex.format.is_champions => m.volatiles |= V_FLASH_FIRE,
            "twoturnmove" if !dex.format.is_champions && m.last_move_idx >= 0 => {
                m.volatiles |= V_CHARGING;
                m.locked_move_idx = m.last_move_idx;
                m.charge_target = wm.charge_target;
            }
            "protosynthesisatk" | "quarkdriveatk" => m.volatiles |= V_PROTO_ATK,
            "protosynthesisdef" | "quarkdrivedef" => m.volatiles |= V_PROTO_DEF,
            "protosynthesisspa" | "quarkdrivespa" => m.volatiles |= V_PROTO_SPA,
            "protosynthesisspd" | "quarkdrivespd" => m.volatiles |= V_PROTO_SPD,
            "protosynthesisspe" | "quarkdrivespe" => m.volatiles |= V_PROTO_SPE,
            "protosynthesis_booster" | "quarkdrive_booster" => m.volatiles |= V_PROTO_BOOSTER,
            _ => {}
        }
    }
    m
}

fn from_wire(w: &WireState, dex: &Dex) -> BattleState {
    let mut st = BattleState {
        sides: [Side::default(), Side::default()],
        weather: parse_weather(&w.weather),
        weather_turns: w.weather_turns,
        terrain: parse_terrain(&w.terrain),
        terrain_turns: w.terrain_turns,
        trick_room: w.trick_room,
        gravity: w.gravity,
        turn: w.turn,
    };
    for s in 0..2 {
        let ws = &w.sides[s];
        let sd = &mut st.sides[s];
        sd.mon_count = ws.mons.len().min(4) as u8;
        sd.active = ws.active;
        sd.mega_used = ws.mega_used;
        sd.tera_used = dex.format.allow_tera
            && (ws.tera_used || ws.mons.iter().take(4).any(|m| m.terastallized));
        sd.force_switch = ws.force_switch;
        sd.reflect = ws.reflect;
        sd.light_screen = ws.light_screen;
        sd.aurora_veil = ws.aurora_veil;
        sd.tailwind = ws.tailwind;
        sd.safeguard = ws.safeguard;
        sd.mist = ws.mist;
        sd.stealth_rock = ws.stealth_rock;
        sd.spikes = ws.spikes;
        sd.toxic_spikes = ws.toxic_spikes;
        sd.sticky_web = ws.sticky_web;
        for (i, wm) in ws.mons.iter().take(4).enumerate() {
            sd.mons[i] = mon_from_wire(wm, dex);
            if sd.tera_used {
                sd.mons[i].can_tera = false;
            }
        }
    }
    st
}

fn parse_side_choice(s: &str) -> [SlotAction; 2] {
    let parts: Vec<&str> = s.split(',').map(|x| x.trim()).collect();
    let a0 = parts.first().map(|x| parse_slot_action(x)).unwrap_or(SlotAction::Pass);
    let a1 = parts.get(1).map(|x| parse_slot_action(x)).unwrap_or(SlotAction::Pass);
    [a0, a1]
}

fn main() {
    let dex_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("code/data/regmb-dex.json"));
    let mut dex = Dex::load(&dex_path).expect("failed to load dex json");
    dex.format.pivot_first_bench |= std::env::var_os("RUST_ENGINE_PIVOT_FIRST_BENCH").is_some();
    let dex = dex;

    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout());
    writeln!(
        stdout,
        "{{\"kind\":\"ready\",\"format\":{:?},\"is_champions\":{},\"allow_mega\":{},\"allow_tera\":{},\"species\":{},\"moves\":{}}}",
        dex.format_id,
        dex.format.is_champions,
        dex.format.allow_mega,
        dex.format.allow_tera,
        dex.species.len(),
        dex.moves.len()
    )
    .unwrap();
    stdout.flush().unwrap();

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break; };
        if line.trim().is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                writeln!(stdout, "{{\"error\":{:?}}}", format!("bad json: {e}")).unwrap();
                stdout.flush().unwrap();
                continue;
            }
        };
        if req.cmd == "preview" {
            let Some(raw_teams) = req.teams else {
                writeln!(stdout, "{{\"error\":\"missing teams\"}}").unwrap();
                stdout.flush().unwrap();
                continue;
            };
            let mut teams = [[Mon::default(); 6]; 2];
            for s in 0..2 {
                for (i, wm) in raw_teams[s].iter().take(6).enumerate() {
                    teams[s][i] = mon_from_wire(wm, &dex);
                }
            }
            let mode = SearchMode::from_str(&req.policy);
            let greedy_scored = !matches!(mode, SearchMode::FlatMonteCarlo | SearchMode::UctRollout);
            let res = if req.preview_leads_first && greedy_scored {
                run_preview_leads_first(&teams, &dex, mode, req.preview_lead_iters, req.preview_back_iters, req.seed)
            } else {
                run_preview_search(&teams, &dex, mode, req.ms.max(1), req.iterations, req.seed)
            };
            let out = PreviewOut {
                choice: res.choice,
                iterations: res.iterations,
                options: res
                    .options
                    .into_iter()
                    .take(20)
                    .map(|(choice, share, n, w)| OptOut { choice, share, n, w })
                    .collect(),
                foe_affinities: res.foe_affinities,
            };
            writeln!(stdout, "{}", serde_json::to_string(&out).unwrap()).unwrap();
            stdout.flush().unwrap();
            continue;
        }
        let Some(ws) = req.state else {
            writeln!(stdout, "{{\"error\":\"missing state\"}}").unwrap();
            stdout.flush().unwrap();
            continue;
        };
        let mut st = from_wire(&ws, &dex);
        match req.cmd.as_str() {
            "search" => {
                let mode = SearchMode::from_str(&req.policy);
                let ov = req.my_options.map(|[v0, v1]| {
                    [
                        v0.iter().map(|s| parse_slot_action(s)).collect(),
                        v1.iter().map(|s| parse_slot_action(s)).collect(),
                    ]
                });
                let res = run_search(&st, &dex, mode, req.ms.max(1), req.iterations, req.seed, ov, req.early_stop, req.lazy_expand);
                let map_v = |v: Vec<(String, f32, u32, f32)>| {
                    v.into_iter()
                        .map(|(choice, share, n, w)| OptOut { choice, share, n, w })
                        .collect()
                };
                let out = SearchOut {
                    choice: res.choice,
                    iterations: res.iterations,
                    slots: [map_v(res.slot_shares[0].clone()), map_v(res.slot_shares[1].clone())],
                    joint: map_v(res.joint_shares),
                };
                writeln!(stdout, "{}", serde_json::to_string(&out).unwrap()).unwrap();
                stdout.flush().unwrap();
            }
            "step" => {
                let a0 = parse_side_choice(req.p1.as_deref().unwrap_or("pass, pass"));
                let a1 = parse_side_choice(req.p2.as_deref().unwrap_or("pass, pass"));
                let mut rng = Rng::new(req.seed);
                step(&mut st, &dex, [a0, a1], &mut rng);
                let out = StepOut {
                    p1_hp: (0..st.sides[0].mon_count as usize).map(|i| st.sides[0].mons[i].hp).collect(),
                    p2_hp: (0..st.sides[1].mon_count as usize).map(|i| st.sides[1].mons[i].hp).collect(),
                    p1_status: (0..st.sides[0].mon_count as usize).map(|i| st.sides[0].mons[i].status).collect(),
                    p2_status: (0..st.sides[1].mon_count as usize).map(|i| st.sides[1].mons[i].status).collect(),
                    p1_moves: (0..st.sides[0].mon_count as usize).map(|i| st.sides[0].mons[i].moves).collect(),
                    p2_moves: (0..st.sides[1].mon_count as usize).map(|i| st.sides[1].mons[i].moves).collect(),
                    turn: st.turn,
                    terminal: st.terminal(),
                };
                writeln!(stdout, "{}", serde_json::to_string(&out).unwrap()).unwrap();
                stdout.flush().unwrap();
            }
            "bench" => {
                let ms = req.ms.max(200);
                let r_mcts = run_search(&st, &dex, SearchMode::FoulPlayDoubles, ms, 0, 1, None, false, false);
                let r_joint = run_search(&st, &dex, SearchMode::FoulPlayJoint, ms, 0, 2, None, false, false);
                let r_uct = run_search(&st, &dex, SearchMode::UctRollout, ms, 0, 3, None, false, false);
                let r_mc = run_search(&st, &dex, SearchMode::FlatMonteCarlo, ms, 0, 4, None, false, false);
                let scale = 1000.0 / (ms as f64);
                writeln!(
                    stdout,
                    "{{\"mcts_per_sec\":{:.0},\"joint_per_sec\":{:.0},\"uct_rollout_per_sec\":{:.0},\"flat_mc_per_sec\":{:.0}}}",
                    r_mcts.iterations as f64 * scale,
                    r_joint.iterations as f64 * scale,
                    r_uct.iterations as f64 * scale,
                    r_mc.iterations as f64 * scale,
                ).unwrap();
                stdout.flush().unwrap();
            }
            _ => {
                writeln!(stdout, "{{\"error\":\"unknown cmd\"}}").unwrap();
                stdout.flush().unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_regf_dex() -> Dex {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/regf-dex.json");
        Dex::load(&path).expect("load regf-dex.json")
    }

    fn load_regmb_dex() -> Dex {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/regmb-dex.json");
        Dex::load(&path).expect("load regmb-dex.json")
    }

    fn make_mon(dex: &Dex, species: &str, moves: &[&str], tera_type: &str, ability: &str, item: &str) -> Mon {
        let sp_id = dex.species_id(species);
        let sp = &dex.species[sp_id as usize];
        let mut m = Mon {
            species_id: sp_id,
            max_hp: 200,
            hp: 200,
            stats: [200, 150, 120, 150, 120, 130],
            types: sp.types,
            base_types: sp.types,
            tera_type: parse_type(tera_type),
            can_tera: dex.format.allow_tera && parse_type(tera_type) != TYPE_NONE,
            ability: Ability::from_id_for_format(ability, dex.format.is_champions),
            item: Item::from_id_for_format(item, false, dex.format.is_champions),
            move_count: moves.len().min(4) as u8,
            fainted: false,
            ..Mon::default()
        };
        for (i, mv) in moves.iter().take(4).enumerate() {
            m.moves[i] = dex.move_id(mv);
            m.pp[i] = 16;
        }
        m
    }

    fn two_mon_state(a0: Mon, a1: Mon, b0: Mon, b1: Mon) -> BattleState {
        let mut st = BattleState::default();
        st.sides[0].mon_count = 2;
        st.sides[0].active = [0, 1];
        st.sides[0].mons[0] = a0;
        st.sides[0].mons[1] = a1;
        st.sides[1].mon_count = 2;
        st.sides[1].active = [0, 1];
        st.sides[1].mons[0] = b0;
        st.sides[1].mons[1] = b1;
        st
    }

    #[test]
    fn format_config_gates_regmb_vs_regf() {
        let mb = load_regmb_dex();
        assert!(mb.format.is_champions);
        assert!(mb.format.allow_mega);
        assert!(!mb.format.allow_tera);
        assert_eq!(mb.format.max_sleep_turns, 2);
        assert_eq!(mb.format.freeze_thaw_pct, 25);
        assert_eq!(mb.format.full_para_denom, 8);

        let rf = load_regf_dex();
        assert!(!rf.format.is_champions);
        assert!(!rf.format.allow_mega);
        assert!(rf.format.allow_tera);
        assert_eq!(rf.format.max_sleep_turns, 3);
        assert_eq!(rf.format.freeze_thaw_pct, 20);
        assert_eq!(rf.format.full_para_denom, 4);
    }

    #[test]
    fn slot_action_tera_roundtrip_and_compatibility() {
        let a = parse_slot_action("move 2 1 terastallize");
        assert_eq!(
            a,
            SlotAction::Move { move_idx: 1, target: 1, mega: false, terastallize: true }
        );
        assert_eq!(a.to_showdown_string(), "move 2 1 terastallize");
        let b = parse_slot_action("move 1 2 terastallize");
        assert!(!SlotAction::compatible(a, b));
        let c = parse_slot_action("move 1 2");
        assert!(SlotAction::compatible(a, c));
    }

    #[test]
    fn slot_options_emit_tera_only_when_format_allows() {
        let rf = load_regf_dex();
        let mb = load_regmb_dex();
        let st_rf = two_mon_state(
            make_mon(&rf, "fluttermane", &["moonblast"], "Fairy", "protosynthesis", ""),
            make_mon(&rf, "incineroar", &["flareblitz"], "Water", "intimidate", ""),
            make_mon(&rf, "rillaboom", &["woodhammer"], "Fire", "grassysurge", ""),
            make_mon(&rf, "amoonguss", &["spore"], "Water", "regenerator", ""),
        );
        let opts_rf = slot_options(&st_rf, &rf, 0);
        assert!(opts_rf[0].iter().any(|o| o.is_tera()));
        assert!(opts_rf[1].iter().any(|o| o.is_tera()));

        let mut st_mb = st_rf;
        st_mb.sides[0].mons[0].can_tera = true;
        st_mb.sides[0].mons[0].tera_type = TYPE_FAIRY;
        let opts_mb = slot_options(&st_mb, &mb, 0);
        assert!(!opts_mb[0].iter().any(|o| o.is_tera()));
    }

    #[test]
    fn tera_stab_and_defensive_override() {
        let rf = load_regf_dex();
        let flutter = make_mon(&rf, "fluttermane", &["moonblast", "shadowball", "energyball"], "Fairy", "other", "");
        let dummy = make_mon(&rf, "incineroar", &["protect"], "Water", "other", "");
        let target = make_mon(&rf, "snorlax", &["protect"], "Ghost", "other", "");
        let mut st = two_mon_state(flutter, dummy, target, dummy);
        let mv_moon = &rf.moves[rf.move_id("moonblast") as usize];
        let mv_shadow = &rf.moves[rf.move_id("shadowball") as usize];

        let mut rng1 = Rng::new(42);
        let (d_base_moon, _, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_moon, false, &mut rng1);
        let mut rng2 = Rng::new(42);
        let (d_base_shadow, _, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_shadow, false, &mut rng2);

        // Terastallize Flutter Mane to Fairy: Moonblast gets 2.0x STAB (4/3 of 1.5x); Shadow Ball keeps 1.5x base STAB!
        run_tera(&mut st, &rf, 0, 0);
        assert!(st.sides[0].tera_used);
        assert!(st.sides[0].mons[0].terastallized);
        assert_eq!(st.sides[0].mons[0].types, [TYPE_FAIRY, TYPE_NONE]);
        assert!(!st.sides[0].mons[1].can_tera);

        let mut rng3 = Rng::new(42);
        let (d_tera_moon, _, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_moon, false, &mut rng3);
        let mut rng4 = Rng::new(42);
        let (d_tera_shadow, _, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_shadow, false, &mut rng4);

        let ratio = (d_tera_moon as f32) / (d_base_moon as f32);
        assert!((ratio - 4.0 / 3.0).abs() < 0.04, "expected 2.0x/1.5x=1.333 ratio, got {ratio}");
        assert_eq!(d_tera_shadow, d_base_shadow, "base Ghost STAB must be preserved after Tera Fairy");

        // Defensive type override: Snorlax Terastallizes to Ghost -> immune to Fighting (Close Combat)
        let mut st2 = two_mon_state(
            make_mon(&rf, "urshifu", &["closecombat"], "Dark", "other", ""),
            dummy,
            make_mon(&rf, "snorlax", &["protect"], "Ghost", "other", ""),
            dummy,
        );
        let mv_cc = &rf.moves[rf.move_id("closecombat") as usize];
        let (d_before, eff_before, _, _) = compute_damage(&st2, &rf, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        assert!(d_before > 0 && eff_before > 1.5);
        run_tera(&mut st2, &rf, 1, 0);
        let (d_after, eff_after, _, _) = compute_damage(&st2, &rf, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        assert_eq!((d_after, eff_after), (0, 0.0));
    }

    #[test]
    fn tera_blast_uses_tera_type_and_higher_attack_stat() {
        let rf = load_regf_dex();
        let mut phys_mon = make_mon(&rf, "dragonite", &["terablast"], "Flying", "other", "");
        phys_mon.stats = [200, 200, 120, 90, 120, 120];
        let mut def_mon = make_mon(&rf, "amoonguss", &["protect"], "Water", "other", "");
        def_mon.stats = [200, 100, 100, 100, 200, 50]; // physically weaker than specially
        let dummy = make_mon(&rf, "incineroar", &["protect"], "Water", "other", "");
        let mut st = two_mon_state(phys_mon, dummy, def_mon, dummy);
        let mv_tb = &rf.moves[rf.move_id("terablast") as usize];

        let (d_pre, eff_pre, _, t_pre) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_tb, false, &mut Rng::new(11));
        assert_eq!(t_pre, TYPE_NORMAL);
        assert_eq!(eff_pre, 1.0);

        run_tera(&mut st, &rf, 0, 0);
        let (d_post, eff_post, _, t_post) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_tb, false, &mut Rng::new(11));
        assert_eq!(t_post, TYPE_FLYING);
        assert_eq!(eff_post, 2.0);
        // Physical (200 Atk vs 100 Def) + 2.0x STAB + 2.0x super effective >> Special (90 SpA vs 200 SpD) neutral
        assert!(d_post > d_pre * 6, "expected huge physical Flying Tera Blast jump: pre={d_pre}, post={d_post}");
    }

    #[test]
    fn stellar_tera_keeps_defensive_types_and_boosts_once_per_type() {
        let rf = load_regf_dex();
        let mut st = two_mon_state(
            make_mon(&rf, "urshifu", &["wickedblow", "closecombat", "terablast"], "Stellar", "other", ""),
            make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
            make_mon(&rf, "snorlax", &["protect"], "Fairy", "other", ""),
            make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
        );
        run_tera(&mut st, &rf, 0, 0);
        assert_eq!(st.sides[0].mons[0].types, [TYPE_FIGHTING, TYPE_DARK]);
        let mv_wb = &rf.moves[rf.move_id("wickedblow") as usize];
        let (d_first, _, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_wb, false, &mut Rng::new(5));
        st.sides[0].mons[0].stellar_boosted_mask |= 1u32 << TYPE_DARK;
        let (d_second, _, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_wb, false, &mut Rng::new(5));
        let ratio = (d_first as f32) / (d_second as f32);
        assert!((ratio - 4.0 / 3.0).abs() < 0.04, "first Stellar STAB 2.0x vs second 1.5x, got {ratio}");

        // Stellar Tera Blast is 2.0x against Terastallized foes
        let mv_tb = &rf.moves[rf.move_id("terablast") as usize];
        let (_, eff_normal, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_tb, false, &mut Rng::new(5));
        assert_eq!(eff_normal, 1.0);
        run_tera(&mut st, &rf, 1, 0);
        let (_, eff_tera, _, _) = compute_damage(&st, &rf, 0, 0, 1, 0, mv_tb, false, &mut Rng::new(5));
        assert_eq!(eff_tera, 2.0);
    }

    #[test]
    fn ogerpon_mask_and_embody_aspect_work() {
        let rf = load_regf_dex();
        let oger = make_mon(&rf, "ogerponhearthflame", &["ivycudgel"], "Fire", "moldbreaker", "hearthflamemask");
        let oger_nomask = make_mon(&rf, "ogerponhearthflame", &["ivycudgel"], "Fire", "moldbreaker", "");
        let target = make_mon(&rf, "rillaboom", &["protect"], "Fire", "other", "");
        let dummy = make_mon(&rf, "incineroar", &["protect"], "Water", "other", "");
        let mut st_mask = two_mon_state(oger, dummy, target, dummy);
        let st_plain = two_mon_state(oger_nomask, dummy, target, dummy);
        let mv_ivy = &rf.moves[rf.move_id("ivycudgel") as usize];
        let (d_mask, eff, _, mtype) = compute_damage(&st_mask, &rf, 0, 0, 1, 0, mv_ivy, false, &mut Rng::new(3));
        let (d_plain, _, _, _) = compute_damage(&st_plain, &rf, 0, 0, 1, 0, mv_ivy, false, &mut Rng::new(3));
        assert_eq!(mtype, TYPE_FIRE);
        assert_eq!(eff, 2.0);
        let ratio = (d_mask as f32) / (d_plain as f32);
        assert!((ratio - 1.2).abs() < 0.04, "expected 1.2x Ogerpon mask boost, got {ratio}");

        run_tera(&mut st_mask, &rf, 0, 0);
        assert_eq!(st_mask.sides[0].mons[0].ability, Ability::EmbodyAspectHearthflame);
        assert_eq!(st_mask.sides[0].mons[0].boosts[0], 1);
    }

    #[test]
    fn evaluate_used_tera_penalty_matches_upstream_and_is_format_gated() {
        let rf = load_regf_dex();
        let mb = load_regmb_dex();
        let m = make_mon(&rf, "fluttermane", &["moonblast"], "Fairy", "other", "");
        let mut st = two_mon_state(m, m, m, m);
        assert_eq!(evaluate_singles(&st, &rf), 0.0);
        assert_eq!(evaluate_doubles(&st, &rf), 0.0);

        run_tera(&mut st, &rf, 0, 0);
        assert_eq!(evaluate_singles(&st, &rf), -75.0);
        assert_eq!(evaluate_doubles(&st, &rf), -75.0);

        // Reg M-B dex gates off USED_TERA completely
        assert_eq!(evaluate_singles(&st, &mb), 0.0);
        assert_eq!(evaluate_doubles(&st, &mb), 0.0);
    }

    #[test]
    fn gen9_sleep_skips_one_to_three_turns_never_zero() {
        let rf = load_regf_dex();
        let mut seen = [false; 5];
        for seed in 1u64..=200 {
            let mut st = two_mon_state(
                make_mon(&rf, "amoonguss", &["spore"], "Water", "other", ""),
                make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
                make_mon(&rf, "snorlax", &["tackle"], "Normal", "other", ""),
                make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
            );
            st.sides[0].mons[0].stats[5] = 200; // Amoonguss moves first
            st.sides[1].mons[0].stats[5] = 50;
            let mut rng = Rng::new(seed);
            // Turn 1: Amoonguss uses Spore on Snorlax; Snorlax tries Tackle on slot 1 (must be asleep, never wakes on turn 1!)
            let acts = [
                [parse_slot_action("move 1 1"), parse_slot_action("pass")],
                [parse_slot_action("move 1 1"), parse_slot_action("pass")],
            ];
            step(&mut st, &rf, acts, &mut rng);
            // Snorlax was put to sleep (sleep_turns in {2,3,4}), then decremented once on its own action -> remaining in {1,2,3}
            assert_eq!(st.sides[1].mons[0].status, STATUS_SLP, "Snorlax must never wake up on the turn it was Spored");
            assert_eq!(st.sides[0].mons[0].hp, 200, "Snorlax must skip its turn when Spored");
            let rem = st.sides[1].mons[0].sleep_turns as usize;
            assert!((1..=3).contains(&rem), "remaining sleep counter after 1 skipped turn must be 1..=3, got {rem}");
            seen[rem] = true;
        }
        assert!(seen[1] && seen[2] && seen[3], "expected sleep counters covering 1, 2, and 3 skipped turns: {seen:?}");
    }

    #[test]
    fn embody_aspect_retriggers_on_switch_in() {
        let rf = load_regf_dex();
        let mut st = BattleState::default();
        st.sides[0].mon_count = 3;
        st.sides[0].active = [0, 1];
        let mut oger = make_mon(&rf, "ogerponhearthflame", &["ivycudgel"], "Fire", "moldbreaker", "hearthflamemask");
        oger.stats[5] = 150;
        st.sides[0].mons[0] = oger;
        st.sides[0].mons[1] = make_mon(&rf, "incineroar", &["protect"], "Water", "other", "");
        st.sides[0].mons[2] = make_mon(&rf, "amoonguss", &["protect"], "Water", "other", "");
        st.sides[1].mon_count = 2;
        st.sides[1].active = [0, 1];
        st.sides[1].mons[0] = make_mon(&rf, "snorlax", &["protect"], "Normal", "other", "");
        st.sides[1].mons[1] = make_mon(&rf, "rillaboom", &["protect"], "Fire", "other", "");

        run_tera(&mut st, &rf, 0, 0);
        assert_eq!(st.sides[0].mons[0].ability, Ability::EmbodyAspectHearthflame);
        assert_eq!(st.sides[0].mons[0].boosts[0], 1);

        // Switch Ogerpon out then back in: boosts reset on switch-out, Embody Aspect re-applies +1 Atk on re-entry
        let mut rng = Rng::new(1);
        step(
            &mut st,
            &rf,
            [
                [parse_slot_action("switch 3"), parse_slot_action("pass")],
                [parse_slot_action("pass"), parse_slot_action("pass")],
            ],
            &mut rng,
        );
        assert_eq!(st.sides[0].mons[2].boosts[0], 0);
        step(
            &mut st,
            &rf,
            [
                [parse_slot_action("switch 3"), parse_slot_action("pass")],
                [parse_slot_action("pass"), parse_slot_action("pass")],
            ],
            &mut rng,
        );
        assert_eq!(st.sides[0].mons[0].boosts[0], 1, "Embody Aspect must re-trigger on re-switch-in");
    }

    #[test]
    fn proto_clears_on_weather_end_unless_booster_energy() {
        let rf = load_regf_dex();
        let flutter_sun = make_mon(&rf, "fluttermane", &["protect"], "Fairy", "protosynthesis", "");
        let flutter_booster = make_mon(&rf, "fluttermane", &["protect"], "Fairy", "protosynthesis", "boosterenergy");
        let dummy = make_mon(&rf, "snorlax", &["protect"], "Normal", "other", "");
        let mut st = two_mon_state(flutter_sun, flutter_booster, dummy, dummy);
        st.weather = WEATHER_SUN;
        st.weather_turns = 1;
        check_field_triggers(&mut st);
        // Sun activates both (neither consumes Booster Energy while Sun is up)
        assert_ne!(st.sides[0].mons[0].volatiles & V_PROTO_MASK, 0);
        assert_eq!(st.sides[0].mons[0].volatiles & V_PROTO_BOOSTER, 0);
        assert_eq!(st.sides[0].mons[1].item, Item::BoosterEnergy);

        // End of turn expires Sun: slot 0 loses Protosynthesis, slot 1 consumes Booster Energy and stays boosted
        let mut rng = Rng::new(9);
        step(
            &mut st,
            &rf,
            [
                [parse_slot_action("pass"), parse_slot_action("pass")],
                [parse_slot_action("pass"), parse_slot_action("pass")],
            ],
            &mut rng,
        );
        assert_eq!(st.weather, WEATHER_NONE);
        assert_eq!(st.sides[0].mons[0].volatiles & V_PROTO_MASK, 0, "sun-driven Protosynthesis must clear when Sun ends");
        assert_ne!(st.sides[0].mons[1].volatiles & V_PROTO_MASK, 0, "Booster Energy should activate once Sun ends");
        assert_ne!(st.sides[0].mons[1].volatiles & V_PROTO_BOOSTER, 0);
        assert_eq!(st.sides[0].mons[1].item, Item::Consumed);
    }

    #[test]
    fn toxic_debris_triggers_on_ally_hit_and_ignores_substitute() {
        let rf = load_regf_dex();
        let mut st = two_mon_state(
            make_mon(&rf, "snorlax", &["tackle"], "Normal", "other", ""),
            make_mon(&rf, "glimmora", &["protect"], "Grass", "toxicdebris", ""),
            make_mon(&rf, "snorlax", &["protect"], "Normal", "other", ""),
            make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
        );
        // Ally (slot 0) physically hits Glimmora (slot 1, target -2) -> sets Toxic Spikes on OPPONENT's side (side 1)
        let mut rng = Rng::new(3);
        step(
            &mut st,
            &rf,
            [
                [parse_slot_action("move 1 -2"), parse_slot_action("pass")],
                [parse_slot_action("pass"), parse_slot_action("pass")],
            ],
            &mut rng,
        );
        assert_eq!(st.sides[1].toxic_spikes, 1, "ally physical hit on Glimmora must set Toxic Spikes on opponent side");
        assert_eq!(st.sides[0].toxic_spikes, 0);

        // Hitting Glimmora behind a Substitute must NOT trigger Toxic Debris
        st.sides[1].toxic_spikes = 0;
        st.sides[0].mons[1].volatiles |= V_SUBSTITUTE;
        st.sides[0].mons[1].sub_hp = 50;
        step(
            &mut st,
            &rf,
            [
                [parse_slot_action("move 1 -2"), parse_slot_action("pass")],
                [parse_slot_action("pass"), parse_slot_action("pass")],
            ],
            &mut rng,
        );
        assert_eq!(st.sides[1].toxic_spikes, 0, "hitting Substitute must not trigger Toxic Debris");
    }

    #[test]
    fn stellar_tera_blast_drops_stats_on_substitute() {
        let rf = load_regf_dex();
        let mut st = two_mon_state(
            make_mon(&rf, "urshifu", &["terablast"], "Stellar", "other", ""),
            make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
            make_mon(&rf, "snorlax", &["protect"], "Normal", "other", ""),
            make_mon(&rf, "incineroar", &["protect"], "Water", "other", ""),
        );
        run_tera(&mut st, &rf, 0, 0);
        st.sides[1].mons[0].volatiles |= V_SUBSTITUTE;
        st.sides[1].mons[0].sub_hp = 50;
        let mut rng = Rng::new(4);
        step(
            &mut st,
            &rf,
            [
                [parse_slot_action("move 1 1"), parse_slot_action("pass")],
                [parse_slot_action("pass"), parse_slot_action("pass")],
            ],
            &mut rng,
        );
        assert_eq!(st.sides[0].mons[0].boosts[0], -1, "Stellar Tera Blast must drop Atk even when hitting Substitute");
        assert_eq!(st.sides[0].mons[0].boosts[2], -1, "Stellar Tera Blast must drop SpA even when hitting Substitute");
    }

    #[test]
    fn champions_flag_gates_new_regf_mechanics() {
        let mb = load_regmb_dex();
        let rf = load_regf_dex();
        assert_eq!(Ability::from_id_for_format("stamina", mb.format.is_champions), Ability::Other);
        assert_eq!(Ability::from_id_for_format("stamina", rf.format.is_champions), Ability::Stamina);
        assert_eq!(Ability::from_id_for_format("supremeoverlord", mb.format.is_champions), Ability::Other);
        assert_eq!(Ability::from_id_for_format("supremeoverlord", rf.format.is_champions), Ability::SupremeOverlord);
        assert_eq!(Item::from_id_for_format("powerherb", false, mb.format.is_champions), Item::Other);
        assert_eq!(Item::from_id_for_format("powerherb", false, rf.format.is_champions), Item::PowerHerb);
        assert_eq!(Item::from_id_for_format("throatspray", false, mb.format.is_champions), Item::Other);
        assert_eq!(Item::from_id_for_format("throatspray", false, rf.format.is_champions), Item::ThroatSpray);
    }

    fn act(p1: [&str; 2], p2: [&str; 2]) -> [[SlotAction; 2]; 2] {
        [p1.map(parse_slot_action), p2.map(parse_slot_action)]
    }

    #[test]
    fn mainline_only_abilities_items_and_move_tags_are_off_in_champions() {
        for id in ["asoneglastrier", "asonespectrier", "intrepidsword", "dauntlessshield", "unburden", "hospitality",
                   "commander", "zerotohero", "terashift", "terashell", "prismarmor", "soulheart", "liquidvoice", "magicbounce"] {
            assert_eq!(Ability::from_id_for_format(id, true), Ability::Other, "{id}");
            assert_ne!(Ability::from_id_for_format(id, false), Ability::Other, "{id}");
        }
        for id in ["widelens", "rustedsword", "rustedshield"] {
            assert_eq!(Item::from_id_for_format(id, false, true), Item::Other, "{id}");
            assert_ne!(Item::from_id_for_format(id, false, false), Item::Other, "{id}");
        }
        for id in ["waterspout", "suckerpunch", "heavyslam", "freezedry", "ruination", "terastarstorm", "haze", "hurricane"] {
            assert_eq!(MoveTag::from_id_for_format(id, true), MoveTag::None, "{id}");
            assert_ne!(MoveTag::from_id_for_format(id, false), MoveTag::None, "{id}");
        }
    }

    #[test]
    fn mainline_move_power_rules() {
        let rf = load_regf_dex();
        let dmg = |atk: Mon, def: Mon, mv: &str| {
            let dummy = make_mon(&rf, "whimsicott", &["protect"], "Fairy", "other", "");
            let st = two_mon_state(atk, dummy, def, dummy);
            compute_damage(&st, &rf, 0, 0, 1, 0, &rf.moves[rf.move_id(mv) as usize], false, &mut Rng::new(7))
        };
        let wall = make_mon(&rf, "blissey", &["protect"], "Normal", "other", "");
        // Water Spout scales with the user's HP.
        let full = make_mon(&rf, "torkoal", &["eruption"], "Fire", "other", "");
        let mut low = full;
        low.hp = low.max_hp / 4;
        let (a, b) = (dmg(full, wall, "eruption").0 as f32, dmg(low, wall, "eruption").0 as f32);
        assert!((b / a - 0.25).abs() < 0.03, "{a} {b}");
        // Ruination halves current HP whatever the stats.
        let mut hurt = wall;
        hurt.hp = 101;
        assert_eq!(dmg(full, hurt, "ruination").0, 50);
        // Heavy Slam: Iron Hands (380.7 kg) against Flutter Mane (4 kg) is 120 power, against itself 40.
        let hands = make_mon(&rf, "ironhands", &["heavyslam"], "Steel", "other", "");
        let mut light = wall;
        light.species_id = rf.species_id("fluttermane");
        let mut heavy = wall;
        heavy.species_id = hands.species_id;
        let r = dmg(hands, light, "heavyslam").0 as f32 / dmg(hands, heavy, "heavyslam").0 as f32;
        assert!((r - 3.0).abs() < 0.2, "{r}");
        // Freeze-Dry is super effective on Water, doubly so on Water/Ground.
        let bundle = make_mon(&rf, "ironbundle", &["freezedry"], "Ice", "other", "");
        assert_eq!(dmg(bundle, make_mon(&rf, "dondozo", &["protect"], "Water", "other", ""), "freezedry").1, 2.0);
        assert_eq!(dmg(bundle, make_mon(&rf, "gastrodon", &["protect"], "Water", "other", ""), "freezedry").1, 4.0);
    }

    #[test]
    fn sucker_punch_needs_a_pending_attack() {
        let rf = load_regf_dex();
        let king = make_mon(&rf, "kingambit", &["suckerpunch"], "Dark", "other", "");
        let dummy = make_mon(&rf, "whimsicott", &["tailwind"], "Fairy", "other", "");
        let foe = make_mon(&rf, "blissey", &["tackle", "softboiled"], "Normal", "other", "");
        let run = |foe_move: &str| {
            let mut st = two_mon_state(king, dummy, foe, dummy);
            st.sides[1].mons[0].hp = 150;
            step(&mut st, &rf, act(["move 1 1", "pass"], [foe_move, "pass"]), &mut Rng::new(3));
            st.sides[1].mons[0].hp
        };
        assert!(run("move 1 1") < 150, "hits a target that is about to attack");
        assert!(run("move 2") > 150, "fails against a status move, so Soft-Boiled only heals");
        assert_eq!(run("pass"), 150, "fails against a target with no move this turn");
    }

    #[test]
    fn mainline_switch_in_and_switch_out_abilities() {
        let rf = load_regf_dex();
        let dummy = make_mon(&rf, "whimsicott", &["tailwind"], "Fairy", "other", "");
        let bench = |mon: Mon, partner: Mon| {
            let mut st = two_mon_state(dummy, partner, dummy, dummy);
            st.sides[0].mon_count = 3;
            st.sides[0].mons[2] = mon;
            st
        };
        // Hospitality heals the partner by a quarter.
        let mut hurt = dummy;
        hurt.hp = 100;
        let mut st = bench(make_mon(&rf, "sinistcha", &["ragepowder"], "Ghost", "hospitality", ""), hurt);
        step(&mut st, &rf, act(["switch 3", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(st.sides[0].mons[1].hp, 150);
        // Dauntless Shield fires on the first entry only.
        let mut st = bench(make_mon(&rf, "zamazenta", &["protect"], "Fighting", "dauntlessshield", ""), dummy);
        for (k, want) in [1, 0, 0].into_iter().enumerate() {
            step(&mut st, &rf, act(["switch 3", "pass"], ["pass", "pass"]), &mut Rng::new(k as u64));
            assert_eq!(st.sides[0].mons[0].boosts[1], want, "switch {k}");
        }
        // Palafin leaves as Zero and is stored as Hero.
        let mut st = bench(dummy, dummy);
        st.sides[0].mons[0] = make_mon(&rf, "palafin", &["jetpunch"], "Water", "zerotohero", "");
        step(&mut st, &rf, act(["switch 3", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(rf.species[st.sides[0].mons[2].species_id as usize].id, "palafinhero");
        assert_eq!(st.sides[0].mons[2].stats[1], 150 + 90);
    }

    #[test]
    fn commander_hides_tatsugiri_and_boosts_dondozo_until_it_faints() {
        let rf = load_regf_dex();
        let dummy = make_mon(&rf, "whimsicott", &["moonblast"], "Fairy", "other", "");
        let dondozo = make_mon(&rf, "dondozo", &["wavecrash"], "Water", "unaware", "");
        let tatsu = make_mon(&rf, "tatsugiri", &["dracometeor"], "Dragon", "commander", "");
        let mut st = two_mon_state(dondozo, dummy, dummy, dummy);
        st.sides[0].mon_count = 3;
        st.sides[0].mons[2] = tatsu;
        step(&mut st, &rf, act(["pass", "switch 3"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(st.sides[0].mons[0].boosts, [2, 2, 2, 2, 2, 0]);
        assert!(st.is_commanding(0, 1) && st.sides[0].mons[0].is_trapped);
        assert_eq!(slot_options(&st, &rf, 0)[1], vec![SlotAction::Pass]);
        assert!(slot_options(&st, &rf, 1)[0].iter().all(|a| !matches!(a, SlotAction::Move { target: 2, .. })));
        st.sides[0].mons[0].hp = 1;
        step(&mut st, &rf, act(["pass", "pass"], ["move 1 1", "pass"]), &mut Rng::new(1));
        assert!(!st.sides[0].mons[0].alive());
        assert!(!st.is_commanding(0, 1) && st.sides[0].mons[1].volatiles & V_COMMANDING == 0);
    }

    #[test]
    fn ally_heals_and_wide_expanding_force() {
        let rf = load_regf_dex();
        let mb = load_regmb_dex();
        let st = |dex: &Dex, mv: &str| {
            let a = make_mon(dex, "indeedeef", &[mv], "Psychic", "other", "");
            let mut b = make_mon(dex, "garchomp", &["protect"], "Dragon", "other", "");
            b.hp = 100;
            let mut st = two_mon_state(a, b, b, b);
            st.terrain = TERRAIN_PSYCHIC;
            st.terrain_turns = 5;
            st
        };
        let mut s1 = st(&rf, "pollenpuff");
        step(&mut s1, &rf, act(["move 1 -2", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(s1.sides[0].mons[1].hp, 200);
        let mut s2 = st(&rf, "lifedew");
        step(&mut s2, &rf, act(["move 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(s2.sides[0].mons[1].hp, 150);
        for (dex, hits_second) in [(&rf, true), (&mb, false)] {
            let mut s3 = st(dex, "expandingforce");
            step(&mut s3, dex, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
            assert!(s3.sides[1].mons[0].hp < 100);
            assert_eq!(s3.sides[1].mons[1].hp < 100, hits_second);
        }
    }

    #[test]
    fn forme_change_keeps_the_nature() {
        let rf = load_regf_dex();
        // Adamant Palafin with 252 Attack EVs: Showdown gives 134 Attack, then 233 in Hero Form.
        let mut st = two_mon_state(
            make_mon(&rf, "palafin", &["protect"], "Normal", "zerotohero", ""),
            make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
            make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
            make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
        );
        st.sides[0].mon_count = 3;
        st.sides[0].mons[2] = make_mon(&rf, "amoonguss", &["protect"], "Normal", "", "");
        st.sides[0].mons[0].stats = [200, 134, 92, 65, 82, 120];
        st.sides[0].mons[0].nature = [1, 3];
        let stay = SlotAction::Move { move_idx: 0, target: 0, mega: false, terastallize: false };
        step(&mut st, &rf, [[SlotAction::Switch(2), stay], [stay, stay]], &mut Rng::new(1));
        let hero = st.sides[0].mons.iter().find(|m| rf.species[m.species_id as usize].id == "palafinhero").expect("Hero Form");
        assert_eq!(hero.stats[1], 233);
    }

    #[test]
    fn tera_shell_resists_every_hit_of_a_move() {
        let rf = load_regf_dex();
        let total = |ability: &str| -> u32 {
            (0..200).map(|seed| {
                let mut st = two_mon_state(
                    make_mon(&rf, "urshifurapidstrike", &["surgingstrikes"], "Water", "", ""),
                    make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
                    make_mon(&rf, "terapagosterastal", &["protect"], "Normal", ability, ""),
                    make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
                );
                st.sides[1].mons[0].hp = 2000;
                st.sides[1].mons[0].max_hp = 2000;
                let hit = SlotAction::Move { move_idx: 0, target: 1, mega: false, terastallize: false };
                step(&mut st, &rf, [[hit, SlotAction::Pass], [SlotAction::Pass, SlotAction::Pass]], &mut Rng::new(seed));
                (2000 - st.sides[1].mons[0].hp) as u32
            }).sum()
        };
        let ratio = total("terashell") as f32 / total("") as f32;
        assert!((ratio - 0.5).abs() < 0.03, "{ratio}");
    }

    #[test]
    fn triple_axel_rolls_accuracy_on_each_hit() {
        let rf = load_regf_dex();
        let mean = |item: &str| -> f32 {
            (0..4000).map(|seed| {
                let mut st = two_mon_state(
                    make_mon(&rf, "ironbundle", &["tripleaxel"], "Water", "", item),
                    make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
                    make_mon(&rf, "urshifu", &["protect"], "Normal", "", ""),
                    make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
                );
                st.sides[1].mons[0].hp = 2000;
                st.sides[1].mons[0].max_hp = 2000;
                let hit = SlotAction::Move { move_idx: 0, target: 1, mega: false, terastallize: false };
                step(&mut st, &rf, [[hit, SlotAction::Pass], [SlotAction::Pass, SlotAction::Pass]], &mut Rng::new(seed));
                (2000 - st.sides[1].mons[0].hp) as f32
            }).sum::<f32>() / 4000.0
        };
        // Powers 20, 40, 60 land with chance 0.9, 0.81, 0.729; Loaded Dice rolls accuracy once for all three.
        let want = (20.0 * 0.9 + 40.0 * 0.81 + 60.0 * 0.729) / (120.0 * 0.9);
        let got = mean("") / mean("loadeddice");
        assert!((got - want).abs() < 0.03, "{got} {want}");
    }

    #[test]
    fn unnerve_blocks_berries_and_soul_heart_counts_every_faint() {
        let rf = load_regf_dex();
        for (ability, item) in [("asoneglastrier", Item::SitrusBerry), ("unnerve", Item::SitrusBerry), ("", Item::Consumed)] {
            let mut st = two_mon_state(
                make_mon(&rf, "calyrexice", &["protect"], "Normal", ability, ""),
                make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
                make_mon(&rf, "incineroar", &["protect"], "Normal", "", "sitrusberry"),
                make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
            );
            st.sides[1].mons[0].hp = 60;
            step(&mut st, &rf, [[SlotAction::Pass; 2]; 2], &mut Rng::new(1));
            assert_eq!(st.sides[1].mons[0].item, item, "{ability}");
        }
        let mut st = two_mon_state(
            make_mon(&rf, "magearna", &["protect"], "Normal", "soulheart", ""),
            make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
            make_mon(&rf, "incineroar", &["protect"], "Normal", "", ""),
            make_mon(&rf, "amoonguss", &["protect"], "Normal", "", ""),
        );
        st.sides[1].mons[0].status = STATUS_BRN; // faints to burn damage, not to a move
        st.sides[1].mons[0].hp = 1;
        step(&mut st, &rf, [[SlotAction::Pass; 2]; 2], &mut Rng::new(1));
        assert!(!st.sides[1].mons[0].alive());
        assert_eq!(st.sides[0].mons[0].boosts[2], 1);
    }

    /// One turn of `a0` and a partner against `b0` and a partner, with nobody else acting by default.
    fn duel(dex: &Dex, a0: Mon, b0: Mon) -> BattleState {
        let dummy = make_mon(dex, "whimsicott", &["tailwind"], "Fairy", "other", "");
        two_mon_state(a0, dummy, b0, dummy)
    }

    #[test]
    fn contact_shields_punish_the_attacker_outside_champions() {
        for (dex, on) in [(load_regf_dex(), true), (load_regmb_dex(), false)] {
            let run = |shield: &str, mv: &str| {
                let foe = make_mon(&dex, "incineroar", &[shield], "Fire", "other", "");
                let mut st = duel(&dex, make_mon(&dex, "garchomp", &[mv], "Dragon", "other", ""), foe);
                step(&mut st, &dex, act(["move 1 1", "pass"], ["move 1", "pass"]), &mut Rng::new(1));
                assert_eq!(st.sides[1].mons[0].hp, 200, "{shield} blocks {mv}");
                st.sides[0].mons[0]
            };
            assert_eq!(run("spikyshield", "dragonclaw").hp, if on { 175 } else { 200 });
            assert_eq!(run("spikyshield", "earthpower").hp, 200, "no contact, no damage");
            if on {
                assert_eq!(run("banefulbunker", "dragonclaw").status, STATUS_PSN);
                assert_eq!(run("burningbulwark", "dragonclaw").status, STATUS_BRN);
            }
            assert_eq!(run("protect", "dragonclaw").hp, 200);
        }
        // King's Shield, Silk Trap, Obstruct and Burning Bulwark let status moves through; Spiky Shield does not.
        let rf = load_regf_dex();
        for (shield, status) in [("burningbulwark", STATUS_PAR), ("spikyshield", STATUS_NONE)] {
            let foe = make_mon(&rf, "incineroar", &[shield], "Fire", "other", "");
            let mut st = duel(&rf, make_mon(&rf, "amoonguss", &["stunspore"], "Grass", "other", ""), foe);
            for seed in 0..20 {
                let mut s = st;
                step(&mut s, &rf, act(["move 1 1", "pass"], ["move 1", "pass"]), &mut Rng::new(seed));
                if s.sides[1].mons[0].status != STATUS_NONE { st = s; break; }
            }
            assert_eq!(st.sides[1].mons[0].status, status, "{shield}");
        }
    }

    #[test]
    fn knock_off_takes_the_item_and_frees_a_choice_lock() {
        let run = |dex: &Dex, ability: &str, item: &str, sub: bool| {
            let mut foe = make_mon(dex, "blissey", &["protect"], "Normal", ability, item);
            foe.volatiles |= V_CHOICELOCK | if sub { V_SUBSTITUTE } else { 0 };
            foe.sub_hp = 1;
            let mut st = duel(dex, make_mon(dex, "incineroar", &["knockoff"], "Dark", "other", ""), foe);
            step(&mut st, dex, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
            (st.sides[1].mons[0].item, st.sides[1].mons[0].volatiles & V_CHOICELOCK != 0)
        };
        let (rf, mb) = (load_regf_dex(), load_regmb_dex());
        assert_eq!(run(&rf, "other", "choicescarf", false), (Item::Consumed, false));
        assert_eq!(run(&rf, "other", "choicescarf", true), (Item::ChoiceScarf, true), "a Substitute keeps the item");
        assert_eq!(run(&rf, "other", "wellspringmask", false).0, Item::OgerponMask);
        assert_eq!(run(&rf, "protosynthesis", "boosterenergy", false).0, Item::BoosterEnergy);
        assert_eq!(run(&rf, "other", "", false).0, Item::None);
        assert_eq!(run(&mb, "other", "choicescarf", false).0, Item::ChoiceScarf);
    }

    #[test]
    fn absorbing_abilities_gain_from_the_move() {
        let run = |dex: &Dex, ability: &str, mv: &str, user_ability: &str| {
            let mut foe = make_mon(dex, "blissey", &["protect"], "Normal", ability, "");
            foe.hp = 100;
            let mut st = duel(dex, make_mon(dex, "blastoise", &[mv], "Water", user_ability, ""), foe);
            step(&mut st, dex, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
            st.sides[1].mons[0]
        };
        let (rf, mb) = (load_regf_dex(), load_regmb_dex());
        for (ability, mv) in [("waterabsorb", "surf"), ("dryskin", "surf"), ("voltabsorb", "thunderwave"), ("eartheater", "earthquake")] {
            let m = run(&rf, ability, mv, "other");
            assert_eq!((m.hp, m.status), (150, STATUS_NONE), "{ability}");
        }
        for (ability, mv, stat, n) in [("stormdrain", "surf", 2, 1), ("lightningrod", "thunderbolt", 2, 1),
                                       ("motordrive", "thunderbolt", 4, 1), ("sapsipper", "energyball", 0, 1),
                                       ("wellbakedbody", "flamethrower", 1, 2)] {
            let m = run(&rf, ability, mv, "other");
            assert_eq!((m.hp, m.boosts[stat]), (100, n), "{ability}");
        }
        assert!(run(&rf, "flashfire", "willowisp", "other").volatiles & V_FLASH_FIRE != 0);
        assert!(run(&rf, "waterabsorb", "surf", "moldbreaker").hp < 100);
        assert_eq!(run(&mb, "waterabsorb", "surf", "other").hp, 100);
        // Flash Fire then raises the holder's own Fire moves by half.
        let dmg = |lit: bool| {
            let mut atk = make_mon(&rf, "ceruledge", &["flamethrower"], "Fire", "flashfire", "");
            atk.volatiles = if lit { V_FLASH_FIRE } else { 0 };
            let st = duel(&rf, atk, make_mon(&rf, "blissey", &["protect"], "Normal", "other", ""));
            compute_damage(&st, &rf, 0, 0, 1, 0, &rf.moves[rf.move_id("flamethrower") as usize], false, &mut Rng::new(7)).0 as f32
        };
        assert!((dmg(true) / dmg(false) - 1.5).abs() < 0.05);
    }

    #[test]
    fn pivot_replacement_is_chosen_not_the_first_in_line() {
        let rf = load_regf_dex();
        let run = |dex: &Dex, second_ability: &str, seed: u64| {
            let mut st = duel(dex, make_mon(dex, "incineroar", &["uturn"], "Fire", "other", ""),
                              make_mon(dex, "blissey", &["protect"], "Normal", "other", ""));
            st.sides[0].mon_count = 4;
            st.sides[0].mons[2] = make_mon(dex, "garchomp", &["protect"], "Dragon", "other", "");
            st.sides[0].mons[3] = make_mon(dex, "gyarados", &["protect"], "Water", second_ability, "");
            step(&mut st, dex, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(seed));
            dex.species[st.sides[0].mons[0].species_id as usize].id.clone()
        };
        assert!((0..20).all(|s| run(&rf, "intimidate", s) == "gyarados"), "Intimidate is worth bringing in");
        let picks: Vec<String> = (0..40).map(|s| run(&rf, "other", s)).collect();
        let n = picks.iter().filter(|p| *p == "gyarados").count();
        assert!((8..=32).contains(&n), "equal replacements are drawn at random: {n} of 40");
        let mb = load_regmb_dex();
        assert!((0..20).all(|s| run(&mb, "intimidate", s) == "garchomp"));
        // The other side picks for itself too.
        let mut st = duel(&rf, make_mon(&rf, "blissey", &["protect"], "Normal", "other", ""),
                          make_mon(&rf, "incineroar", &["uturn"], "Fire", "other", ""));
        st.sides[1].mon_count = 4;
        st.sides[1].mons[2] = make_mon(&rf, "garchomp", &["protect"], "Dragon", "other", "");
        st.sides[1].mons[3] = make_mon(&rf, "gyarados", &["protect"], "Water", "intimidate", "");
        step(&mut st, &rf, act(["pass", "pass"], ["move 1 1", "pass"]), &mut Rng::new(1));
        assert_eq!(rf.species[st.sides[1].mons[0].species_id as usize].id, "gyarados");
    }

    #[test]
    fn blood_moon_howl_and_perish_song() {
        let rf = load_regf_dex();
        let foe = make_mon(&rf, "blissey", &["protect"], "Normal", "other", "");
        let bear = make_mon(&rf, "ursalunabloodmoon", &["bloodmoon", "earthpower"], "Normal", "mindseye", "");
        let mut st = duel(&rf, bear, foe);
        let has_moon = |st: &BattleState| slot_options(st, &rf, 0)[0].iter().any(|a| matches!(a, SlotAction::Move { move_idx: 0, .. }));
        assert!(has_moon(&st));
        step(&mut st, &rf, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert!(!has_moon(&st));
        step(&mut st, &rf, act(["move 2 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert!(has_moon(&st));

        // Mind's Eye hits Ghosts, but Gholdengo's Steel type still resists.
        let st = duel(&rf, bear, make_mon(&rf, "gholdengo", &["protect"], "Steel", "other", ""));
        assert_eq!(compute_damage(&st, &rf, 0, 0, 1, 0, &rf.moves[rf.move_id("bloodmoon") as usize], false, &mut Rng::new(1)).1, 0.5);

        let mut st = duel(&rf, make_mon(&rf, "arcanine", &["howl"], "Fire", "other", ""), foe);
        step(&mut st, &rf, act(["move 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!([st.sides[0].mons[0].boosts[0], st.sides[0].mons[1].boosts[0]], [1, 1]);

        let mut st = duel(&rf, make_mon(&rf, "politoed", &["perishsong", "protect"], "Water", "other", ""), foe);
        step(&mut st, &rf, act(["move 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        for s in 0..2 { assert!((0..2).all(|i| st.sides[s].mons[i].perish_turns == 3)); }
        for _ in 0..2 { step(&mut st, &rf, act(["pass", "pass"], ["pass", "pass"]), &mut Rng::new(1)); }
        assert!(st.sides[1].mons[0].alive());
        step(&mut st, &rf, act(["pass", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert!((0..2).all(|s| !st.sides[s].any_alive()), "everyone faints at the end of the third turn after the song");
    }

    #[test]
    fn two_turn_moves_charge_then_fire() {
        let rf = load_regf_dex();
        let foe = make_mon(&rf, "blissey", &["protect"], "Normal", "other", "");
        for (mv, item, weather, spa, turns) in [
            ("electroshot", "", WEATHER_NONE, 1, 2),
            ("electroshot", "", WEATHER_RAIN, 1, 1),
            ("electroshot", "powerherb", WEATHER_NONE, 1, 1),
            ("solarbeam", "", WEATHER_NONE, 0, 2),
            ("solarbeam", "", WEATHER_SUN, 0, 1),
        ] {
            let mut st = duel(&rf, make_mon(&rf, "archaludon", &["flashcannon", mv], "Steel", "other", item), foe);
            st.sides[0].mon_count = 3;
            st.sides[0].mons[2] = foe;
            (st.weather, st.weather_turns) = (weather, 5);
            step(&mut st, &rf, act(["move 2 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
            assert_eq!(st.sides[1].mons[0].hp < 200, turns == 1, "{mv} {item} first turn");
            if turns == 2 {
                assert_eq!(slot_options(&st, &rf, 0)[0], vec![parse_slot_action("move 2 1")], "{mv} can only fire");
                // Showdown calls the locked move 'move 1'.
                step(&mut st, &rf, act(["move 1 2", "pass"], ["pass", "pass"]), &mut Rng::new(1));
                assert!(st.sides[1].mons[0].hp < 200, "{mv} fires at its first target");
                assert!(slot_options(&st, &rf, 0)[0].len() > 1);
            }
            assert_eq!((st.sides[0].mons[0].boosts[2], st.sides[0].mons[0].pp[1]), (spa, 15), "{mv} {item}");
        }
        // Flinching on the second turn wastes the charge.
        let mut st = duel(&rf, make_mon(&rf, "archaludon", &["electroshot"], "Steel", "other", ""), foe);
        step(&mut st, &rf, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        st.sides[0].mons[0].volatiles |= V_FLINCH;
        step(&mut st, &rf, act(["move 1 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!((st.sides[1].mons[0].hp, st.sides[0].mons[0].volatiles & V_CHARGING), (200, 0));
    }

    #[test]
    fn hydro_steam_upper_hand_scale_shot_and_commander_aim() {
        let rf = load_regf_dex();
        let blissey = make_mon(&rf, "blissey", &["extremespeed", "tackle", "protect"], "Normal", "other", "");
        let steam = |weather: u8| {
            let mut st = duel(&rf, make_mon(&rf, "volcanion", &["hydrosteam"], "Water", "other", ""), blissey);
            st.weather = weather;
            compute_damage(&st, &rf, 0, 0, 1, 0, &rf.moves[rf.move_id("hydrosteam") as usize], false, &mut Rng::new(7)).0 as f32
        };
        assert!((steam(WEATHER_SUN) / steam(WEATHER_NONE) - 1.5).abs() < 0.05);

        for (foe_move, hits) in [("move 1 1", true), ("move 2 1", false), ("pass", false)] {
            let mut st = duel(&rf, make_mon(&rf, "hitmontop", &["upperhand"], "Fighting", "other", ""), blissey);
            step(&mut st, &rf, act(["move 1 1", "pass"], [foe_move, "pass"]), &mut Rng::new(1));
            assert_eq!(st.sides[1].mons[0].hp < 200, hits, "Upper Hand into {foe_move}");
            assert_eq!(st.sides[0].mons[0].hp < 200, foe_move == "move 2 1", "a hit flinches");
        }

        let mut st = duel(&rf, make_mon(&rf, "garchomp", &["clangingscales"], "Dragon", "other", ""), blissey);
        step(&mut st, &rf, act(["move 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(st.sides[0].mons[0].boosts[1], -1);

        // A move aimed at the slot Tatsugiri vanished from misses; it does not turn to Dondozo.
        let mut st = duel(&rf, make_mon(&rf, "garchomp", &["dragonclaw"], "Dragon", "other", ""),
                          make_mon(&rf, "dondozo", &["protect"], "Water", "unaware", ""));
        st.sides[1].mon_count = 3;
        st.sides[1].mons[2] = make_mon(&rf, "tatsugiri", &["protect"], "Dragon", "commander", "");
        step(&mut st, &rf, act(["move 1 2", "pass"], ["pass", "switch 3"]), &mut Rng::new(1));
        assert!(st.is_commanding(1, 1));
        assert_eq!((st.sides[1].mons[0].hp, st.sides[1].mons[1].hp), (200, 200));
    }

    #[test]
    fn as_one_unburden_and_tera_shell() {
        let rf = load_regf_dex();
        let dummy = make_mon(&rf, "whimsicott", &["tailwind"], "Fairy", "other", "");
        let rider = make_mon(&rf, "calyrexshadow", &["astralbarrage"], "Ghost", "asonespectrier", "");
        let mut frail = make_mon(&rf, "fluttermane", &["protect"], "Ghost", "other", "");
        frail.hp = 1;
        let mut st = two_mon_state(rider, dummy, frail, frail);
        st.sides[1].mon_count = 3;
        st.sides[1].mons[2] = dummy;
        step(&mut st, &rf, act(["move 1", "pass"], ["pass", "pass"]), &mut Rng::new(1));
        assert_eq!(st.sides[0].mons[0].boosts[2], 2, "one Special Attack stage per knockout");

        let mut cat = make_mon(&rf, "sneasler", &["closecombat"], "Fighting", "unburden", "whiteherb");
        let st = two_mon_state(cat, dummy, dummy, dummy);
        let before = effective_speed(&st, 0, &cat);
        cat.item = Item::Consumed;
        assert_eq!(effective_speed(&st, 0, &cat), before * 2);

        let shell = make_mon(&rf, "terapagosterastal", &["protect"], "Normal", "terashell", "");
        let hands = make_mon(&rf, "ironhands", &["drainpunch"], "Fighting", "other", "");
        let mut st = two_mon_state(hands, dummy, shell, dummy);
        let mv = &rf.moves[rf.move_id("drainpunch") as usize];
        assert_eq!(compute_damage(&st, &rf, 0, 0, 1, 0, mv, false, &mut Rng::new(1)).1, 0.5);
        st.sides[1].mons[0].hp -= 1;
        assert_eq!(compute_damage(&st, &rf, 0, 0, 1, 0, mv, false, &mut Rng::new(1)).1, 2.0);
    }

    #[test]
    fn resist_berries_halve_supereffective_damage_and_consume_only_when_weak() {
        let mb = load_regmb_dex();
        let atk = make_mon(&mb, "sneasler", &["closecombat"], "Fighting", "other", "");
        let dummy = make_mon(&mb, "whimsicott", &["protect"], "Fairy", "other", "");
        let incin_berry = make_mon(&mb, "incineroar", &["protect"], "Fire", "other", "chopleberry");
        let incin_none = make_mon(&mb, "incineroar", &["protect"], "Fire", "other", "");
        let garchomp_berry = make_mon(&mb, "garchomp", &["protect"], "Dragon", "other", "chopleberry");
        let garchomp_none = make_mon(&mb, "garchomp", &["protect"], "Dragon", "other", "");

        let mv_cc = &mb.moves[mb.move_id("closecombat") as usize];
        let mut st_weak = two_mon_state(atk, dummy, incin_berry, dummy);
        let st_weak_none = two_mon_state(atk, dummy, incin_none, dummy);
        let (d_berry, eff_w, _, _) = compute_damage(&st_weak, &mb, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        let (d_plain, _, _, _) = compute_damage(&st_weak_none, &mb, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        assert_eq!(eff_w, 2.0);
        assert!(d_berry <= (d_plain / 2) + 1 && d_berry >= (d_plain / 2).saturating_sub(1));

        // Executing the hit consumes Chople Berry into Item::Consumed (neutral in leaf eval)
        let mut rng = Rng::new(7);
        step(
            &mut st_weak,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut rng,
        );
        assert_eq!(st_weak.sides[1].mons[0].item, Item::Consumed);
        assert!(
            item_is_functional(&st_weak.sides[1].mons[0], &mb, false),
            "consuming a resist berry by its own effect must not incur a static item-loss penalty"
        );
        // Item::Consumed acts like Item::None for Knock Off (no 1.5x boost) and Acrobatics (2x power)
        let mv_ko = &mb.moves[mb.move_id("knockoff") as usize];
        let mut st_ko_consumed = two_mon_state(atk, dummy, incin_none, dummy);
        st_ko_consumed.sides[1].mons[0].item = Item::Consumed;
        let st_ko_none = two_mon_state(atk, dummy, incin_none, dummy);
        let (d_ko_consumed, _, _, _) = compute_damage(&st_ko_consumed, &mb, 0, 0, 1, 0, mv_ko, false, &mut Rng::new(7));
        let (d_ko_none, _, _, _) = compute_damage(&st_ko_none, &mb, 0, 0, 1, 0, mv_ko, false, &mut Rng::new(7));
        assert_eq!(d_ko_consumed, d_ko_none);

        let mv_acro = &mb.moves[mb.move_id("acrobatics") as usize];
        let mut st_acro_consumed = two_mon_state(atk, dummy, incin_none, dummy);
        st_acro_consumed.sides[0].mons[0].item = Item::Consumed;
        let st_acro_none = two_mon_state(atk, dummy, incin_none, dummy);
        let (d_acro_consumed, _, _, _) = compute_damage(&st_acro_consumed, &mb, 0, 0, 1, 0, mv_acro, false, &mut Rng::new(7));
        let (d_acro_none, _, _, _) = compute_damage(&st_acro_none, &mb, 0, 0, 1, 0, mv_acro, false, &mut Rng::new(7));
        assert_eq!(d_acro_consumed, d_acro_none);

        // Non-weak Garchomp gets zero damage reduction and does NOT consume Chople Berry
        let mut st_neutral = two_mon_state(atk, dummy, garchomp_berry, dummy);
        let st_neutral_none = two_mon_state(atk, dummy, garchomp_none, dummy);
        let (dn_berry, eff_n, _, _) = compute_damage(&st_neutral, &mb, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        let (dn_plain, _, _, _) = compute_damage(&st_neutral_none, &mb, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        assert_eq!(eff_n, 1.0);
        assert_eq!(dn_berry, dn_plain);
        step(
            &mut st_neutral,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(7),
        );
        assert_eq!(st_neutral.sides[1].mons[0].item, Item::ResistBerry(TYPE_FIGHTING));
    }

    #[test]
    fn leaf_eval_does_not_reward_dead_type_boost_or_resist_berry() {
        let mb = load_regmb_dex();
        let kingambit_ok = make_mon(&mb, "kingambit", &["kowtowcleave", "protect"], "Dark", "other", "blackglasses");
        let whimsicott_dead_mw = make_mon(&mb, "whimsicott", &["moonblast", "tailwind", "protect"], "Fairy", "other", "mysticwater");
        let garchomp_dead_ch = make_mon(&mb, "garchomp", &["earthquake", "dragonclaw"], "Dragon", "other", "chopleberry");
        let incin_ok_ch = make_mon(&mb, "incineroar", &["flareblitz", "protect"], "Fire", "other", "chopleberry");
        let basc_dead_ch = make_mon(&mb, "basculegion", &["wavecrash", "protect"], "Water", "other", "chopleberry");
        let garchomp_none = make_mon(&mb, "garchomp", &["earthquake", "dragonclaw"], "Dragon", "other", "");

        assert!(item_is_functional(&kingambit_ok, &mb, false));
        assert!(item_is_functional(&incin_ok_ch, &mb, false));
        assert!(!item_is_functional(&whimsicott_dead_mw, &mb, false));
        assert!(!item_is_functional(&garchomp_dead_ch, &mb, false));
        assert!(!item_is_functional(&basc_dead_ch, &mb, false));

        // Dead Chople Berry on Garchomp scores identically to holding no item in both static evaluators
        let st = two_mon_state(garchomp_dead_ch, garchomp_none, garchomp_none, garchomp_none);
        assert_eq!(evaluate_singles(&st, &mb), 0.0);
        assert_eq!(evaluate_doubles(&st, &mb), 0.0);

        // Team-preview evaluators omit the additive item bonus so preview picks by simulated combat,
        // not by benching dead-item holders via a static constant.
        let st_prev = two_mon_state(incin_ok_ch, garchomp_none, garchomp_dead_ch, garchomp_none);
        assert!(evaluate_singles(&st_prev, &mb) > 0.0);
        assert!(evaluate_doubles(&st_prev, &mb) > 0.0);
        assert_eq!(evaluate_singles_preview(&st_prev, &mb), 0.0);
        assert_eq!(evaluate_doubles_preview(&st_prev, &mb), 0.0);
    }

    #[test]
    fn resist_berry_chilan_substitute_and_multihit_rules() {
        let mb = load_regmb_dex();
        // 1. All 17 SE resist berries + Chilan Berry must parse out of Item::Other
        let se_berries = [
            "occaberry", "passhoberry", "wacanberry", "rindoberry", "yacheberry", "chopleberry",
            "kebiaberry", "shucaberry", "cobaberry", "payapaberry", "tangaberry", "chartiberry",
            "kasibberry", "habanberry", "colburberry", "babiriberry", "roseliberry",
        ];
        for id in se_berries {
            assert!(
                matches!(Item::from_id_for_format(id, false, mb.format.is_champions), Item::ResistBerry(_)),
                "expected ResistBerry for {id}"
            );
        }
        assert_eq!(Item::from_id_for_format("chilanberry", false, mb.format.is_champions), Item::ChilanBerry);

        // 2. Chilan Berry halves neutral Normal damage on non-Ghost and consumes into Item::Consumed
        let dummy = make_mon(&mb, "whimsicott", &["protect"], "Fairy", "other", "");
        let atk_norm = make_mon(&mb, "kangaskhan", &["doubleedge"], "Normal", "other", "");
        let def_chilan = make_mon(&mb, "snorlax", &["protect"], "Normal", "other", "chilanberry");
        let def_plain = make_mon(&mb, "snorlax", &["protect"], "Normal", "other", "");
        let mv_de = &mb.moves[mb.move_id("doubleedge") as usize];
        let mut st_ch = two_mon_state(atk_norm, dummy, def_chilan, dummy);
        let st_pl = two_mon_state(atk_norm, dummy, def_plain, dummy);
        let (d_ch, eff_ch, _, _) = compute_damage(&st_ch, &mb, 0, 0, 1, 0, mv_de, false, &mut Rng::new(11));
        let (d_pl, _, _, _) = compute_damage(&st_pl, &mb, 0, 0, 1, 0, mv_de, false, &mut Rng::new(11));
        assert_eq!(eff_ch, 1.0);
        assert!(d_ch <= (d_pl / 2) + 1 && d_ch >= (d_pl / 2).saturating_sub(1));
        step(
            &mut st_ch,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(11),
        );
        assert_eq!(st_ch.sides[1].mons[0].item, Item::Consumed);

        // 3. Hitting behind a Substitute must NOT halve damage and must NOT consume the berry
        let atk_cc = make_mon(&mb, "sneasler", &["closecombat"], "Fighting", "other", "");
        let incin_chople = make_mon(&mb, "incineroar", &["protect"], "Fire", "other", "chopleberry");
        let incin_none = make_mon(&mb, "incineroar", &["protect"], "Fire", "other", "");
        let mv_cc = &mb.moves[mb.move_id("closecombat") as usize];
        let mut st_sub = two_mon_state(atk_cc, dummy, incin_chople, dummy);
        st_sub.sides[1].mons[0].volatiles |= V_SUBSTITUTE;
        st_sub.sides[1].mons[0].sub_hp = 200;
        let mut st_sub_none = two_mon_state(atk_cc, dummy, incin_none, dummy);
        st_sub_none.sides[1].mons[0].volatiles |= V_SUBSTITUTE;
        st_sub_none.sides[1].mons[0].sub_hp = 200;
        let (d_sub_b, _, _, _) = compute_damage(&st_sub, &mb, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        let (d_sub_n, _, _, _) = compute_damage(&st_sub_none, &mb, 0, 0, 1, 0, mv_cc, false, &mut Rng::new(7));
        assert_eq!(d_sub_b, d_sub_n, "Substitute must prevent resist berry damage halving");
        step(
            &mut st_sub,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(7),
        );
        assert_eq!(
            st_sub.sides[1].mons[0].item,
            Item::ResistBerry(TYPE_FIGHTING),
            "hitting Substitute must not consume the resist berry"
        );

        // 4. Multi-hit supereffective move (Dual Wingbeat, 2 hits): only hit 1 is halved, hit 2 is full
        let atk_dw = make_mon(&mb, "salamence", &["dualwingbeat"], "Flying", "other", "");
        let mut def_coba = make_mon(&mb, "snorlax", &["protect"], "Fighting", "other", "cobaberry");
        def_coba.types = [TYPE_FIGHTING, TYPE_NONE];
        def_coba.max_hp = 500;
        def_coba.hp = 500;
        let mut def_no_coba = def_coba;
        def_no_coba.item = Item::None;
        let mut st_mh_berry = two_mon_state(atk_dw, dummy, def_coba, dummy);
        let mut st_mh_plain = two_mon_state(atk_dw, dummy, def_no_coba, dummy);
        step(
            &mut st_mh_berry,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(21),
        );
        step(
            &mut st_mh_plain,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(21),
        );
        let lost_berry = 500 - st_mh_berry.sides[1].mons[0].hp;
        let lost_plain = 500 - st_mh_plain.sides[1].mons[0].hp;
        assert!(lost_plain > 40, "expected Dual Wingbeat to hit Snorlax (Fighting)");
        assert_eq!(st_mh_berry.sides[1].mons[0].item, Item::Consumed);
        // With 1 halved hit + 1 full hit, total damage is ~0.75x of two full hits (strictly > 0.6x and < 0.9x)
        assert!(
            lost_berry * 10 > lost_plain * 6 && lost_berry * 10 < lost_plain * 9,
            "expected ~75% damage on 2-hit move (got {lost_berry} vs {lost_plain})"
        );
    }

    #[test]
    fn all_self_consumed_items_stay_neutral_in_leaf_eval() {
        let mb = load_regmb_dex();
        let dummy = make_mon(&mb, "whimsicott", &["protect"], "Fairy", "other", "");

        // Focus Sash
        let atk_big = make_mon(&mb, "garchomp", &["earthquake"], "Ground", "other", "");
        let mut def_sash = make_mon(&mb, "raichu", &["protect"], "Electric", "other", "focussash");
        def_sash.max_hp = 100;
        def_sash.hp = 100;
        let mut st_sash = two_mon_state(atk_big, dummy, def_sash, dummy);
        step(
            &mut st_sash,
            &mb,
            [[parse_slot_action("move 1 0"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(3),
        );
        assert_eq!(st_sash.sides[1].mons[0].hp, 1);
        assert_eq!(st_sash.sides[1].mons[0].item, Item::Consumed);
        assert!(item_is_functional(&st_sash.sides[1].mons[0], &mb, false));

        // Sitrus Berry
        let mut def_sitrus = make_mon(&mb, "snorlax", &["protect"], "Normal", "other", "sitrusberry");
        def_sitrus.max_hp = 200;
        def_sitrus.hp = 110;
        let mut st_sit = two_mon_state(make_mon(&mb, "snorlax", &["tackle"], "Normal", "other", ""), dummy, def_sitrus, dummy);
        step(
            &mut st_sit,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(4),
        );
        assert_eq!(st_sit.sides[1].mons[0].item, Item::Consumed);
        assert!(item_is_functional(&st_sit.sides[1].mons[0], &mb, false));

        // Lum Berry (cures burn)
        let mut def_lum = make_mon(&mb, "snorlax", &["protect"], "Normal", "other", "lumberry");
        def_lum.status = STATUS_BRN;
        let mut st_lum = two_mon_state(make_mon(&mb, "snorlax", &["tackle"], "Normal", "other", ""), dummy, def_lum, dummy);
        step(
            &mut st_lum,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(5),
        );
        assert_eq!(st_lum.sides[1].mons[0].status, STATUS_NONE);
        assert_eq!(st_lum.sides[1].mons[0].item, Item::Consumed);
        assert!(item_is_functional(&st_lum.sides[1].mons[0], &mb, false));

        // Weakness Policy
        let mut def_wp = make_mon(&mb, "incineroar", &["protect"], "Fire", "other", "weaknesspolicy");
        def_wp.max_hp = 400;
        def_wp.hp = 400;
        let mut st_wp = two_mon_state(make_mon(&mb, "sneasler", &["closecombat"], "Fighting", "other", ""), dummy, def_wp, dummy);
        step(
            &mut st_wp,
            &mb,
            [[parse_slot_action("move 1 1"), parse_slot_action("pass")], [parse_slot_action("pass"), parse_slot_action("pass")]],
            &mut Rng::new(6),
        );
        assert_eq!(st_wp.sides[1].mons[0].item, Item::Consumed);
        assert_eq!(st_wp.sides[1].mons[0].boosts[0], 2);
        assert!(item_is_functional(&st_wp.sides[1].mons[0], &mb, false));

        // White Herb (clears Intimidate drop on switch-in)
        let atk_intim = make_mon(&mb, "incineroar", &["protect"], "Fire", "intimidate", "");
        let def_wh = make_mon(&mb, "garchomp", &["protect"], "Dragon", "other", "whiteherb");
        let mut st_wh = two_mon_state(atk_intim, dummy, def_wh, dummy);
        run_switch_in(&mut st_wh, &mb, 0, 0);
        assert_eq!(st_wh.sides[1].mons[0].boosts[0], 0);
        assert_eq!(st_wh.sides[1].mons[0].item, Item::Consumed);
        assert!(item_is_functional(&st_wh.sides[1].mons[0], &mb, false));
    }

    #[test]
    fn item_is_functional_handles_ate_abilities_immunities_and_categories() {
        let mb = load_regmb_dex();
        // -ate abilities turn Normal damaging moves into matching type
        let sylv = make_mon(&mb, "sylveon", &["hypervoice", "protect"], "Fairy", "pixilate", "fairyfeather");
        assert!(item_is_functional(&sylv, &mb, false));
        let galv = make_mon(&mb, "snorlax", &["doubleedge", "protect"], "Normal", "galvanize", "magnet");
        assert!(item_is_functional(&galv, &mb, false));
        let no_ate = make_mon(&mb, "snorlax", &["doubleedge", "protect"], "Normal", "other", "magnet");
        assert!(!item_is_functional(&no_ate, &mb, false));

        // Ability immunities invalidate matching resist berries (and Gravity restores Ground weakness)
        let rotom_shuca = make_mon(&mb, "rotomheat", &["overheat", "protect"], "Fire", "levitate", "shucaberry");
        assert!(!item_is_functional(&rotom_shuca, &mb, false));
        assert!(item_is_functional(&rotom_shuca, &mb, true));
        let ff_occa = make_mon(&mb, "chandelure", &["heatwave", "protect"], "Fire", "flashfire", "occaberry");
        assert!(!item_is_functional(&ff_occa, &mb, false));

        // Chilan Berry: dead on Ghost, live on non-Ghost
        let gengar_chilan = make_mon(&mb, "gengar", &["shadowball", "protect"], "Ghost", "other", "chilanberry");
        let snorlax_chilan = make_mon(&mb, "snorlax", &["tackle", "protect"], "Normal", "other", "chilanberry");
        assert!(!item_is_functional(&gengar_chilan, &mb, false));
        assert!(item_is_functional(&snorlax_chilan, &mb, false));

        // Category-gated items
        let spec_band = make_mon(&mb, "gengar", &["shadowball", "sludgebomb"], "Ghost", "other", "choiceband");
        let phys_specs = make_mon(&mb, "garchomp", &["earthquake", "dragonclaw"], "Dragon", "other", "choicespecs");
        assert!(!item_is_functional(&spec_band, &mb, false));
        assert!(!item_is_functional(&phys_specs, &mb, false));
    }

    /// Every one of the 8,100 option pairs, filled through one cache in a shuffled order so lead
    /// pairs are first built with varied benches.
    fn assert_preview_cache_matches_builder(teams: &[[Mon; 6]; 2], dex: &Dex) {
        let opts: Vec<[u8; 4]> = (0u8..6)
            .flat_map(|a| ((a + 1)..6).map(move |b| (a, b)))
            .flat_map(|(a, b)| {
                let rest: Vec<u8> = (0u8..6).filter(|&x| x != a && x != b).collect();
                (0..4).flat_map(move |c| ((c + 1)..4).map(move |d| (c, d))).map(move |(c, d)| [a, b, rest[c], rest[d]])
            })
            .collect();
        assert_eq!(opts.len(), 90);
        let mut order: Vec<(usize, usize)> = (0..90).flat_map(|i| (0..90).map(move |j| (i, j))).collect();
        let mut rng = Rng::new(7);
        for k in (1..order.len()).rev() {
            order.swap(k, rng.gen_range(k + 1));
        }
        let mut cache = PreviewBattleCache::new(teams, dex);
        for (i, j) in order {
            let want = build_preview_battle(teams, dex, opts[i], opts[j]);
            let got = cache.get(opts[i], opts[j]);
            assert_eq!(got, want, "options {:?} vs {:?}", opts[i], opts[j]);
        }
    }

    #[test]
    fn preview_battle_cache_matches_fresh_build_for_all_option_pairs() {
        // Teams that hit every lead switch-in branch: Intimidate into Defiant / Clear Amulet / White
        // Herb / Contrary, weather and terrain setters, Download, Protosynthesis and Quark Drive with
        // and without Booster Energy, and speed ties. Defense and Sp. Def differ by slot, so a
        // Download that summed the foe's bench as well as its leads would pick a different stat.
        // The Regulation F dex takes the non-Champions field-trigger path and keeps Download,
        // which the Champions dex turns off. Each dex runs once with every Pokémon healthy and once
        // with one fainted Pokémon per side.
        for dex in [load_regmb_dex(), load_regf_dex()] {
            for fainted in [false, true] {
                let spec: [[(&str, &str, &str, u16); 6]; 2] = [
                    [
                        ("incineroar", "intimidate", "sitrusberry", 60),
                        ("torkoal", "drought", "heatrock", 40),
                        ("fluttermane", "protosynthesis", "boosterenergy", 135),
                        ("ironhands", "quarkdrive", "assaultvest", 50),
                        ("kingambit", "defiant", "blackglasses", 60),
                        ("porygon2", "download", "eviolite", 60),
                    ],
                    [
                        ("gyarados", "intimidate", "whiteherb", 101),
                        ("pelipper", "drizzle", "damprock", 85),
                        ("rillaboom", "grassysurge", "terrainextender", 105),
                        ("ironbundle", "quarkdrive", "boosterenergy", 135),
                        ("malamar", "contrary", "clearamulet", 73),
                        ("pincurchin", "electricsurge", "electricseed", 15),
                    ],
                ];
                let mut teams = [[Mon::default(); 6]; 2];
                for s in 0..2 {
                    for (i, &(sp, ab, it, spe)) in spec[s].iter().enumerate() {
                        let mut m = make_mon(&dex, sp, &["protect"], "Normal", ab, it);
                        let k = i as u16;
                        m.stats = [200, 100 + 7 * k, 80 + 9 * k + s as u16, 110 - 3 * k, 125 - 9 * k, spe];
                        teams[s][i] = m;
                    }
                    if fainted {
                        let m = &mut teams[s][3 + s];
                        m.hp = 0;
                        m.fainted = true;
                    }
                }
                assert_preview_cache_matches_builder(&teams, &dex);
            }
        }
        // Real Team Preview requests: `PREVIEW_REQUESTS=<file.jsonl>` checks each request's teams,
        // read with the Regulation M-B dex or the dex file named by `PREVIEW_DEX`.
        if let Ok(path) = std::env::var("PREVIEW_REQUESTS") {
            let dex = match std::env::var("PREVIEW_DEX") {
                Ok(dex_path) => Dex::load(&PathBuf::from(dex_path)).expect("load PREVIEW_DEX"),
                Err(_) => load_regmb_dex(),
            };
            let text = std::fs::read_to_string(&path).expect("read PREVIEW_REQUESTS");
            let mut checked = 0;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let req: Request = serde_json::from_str(line).expect("parse request");
                let Some(raw) = req.teams else { continue };
                let mut teams = [[Mon::default(); 6]; 2];
                for s in 0..2 {
                    for (i, wm) in raw[s].iter().take(6).enumerate() {
                        teams[s][i] = mon_from_wire(wm, &dex);
                    }
                }
                assert_preview_cache_matches_builder(&teams, &dex);
                checked += 1;
            }
            eprintln!("preview cache matched the fresh build on {checked} request(s) x 8100 option pairs");
        }
    }

    /// Two teams whose leads trigger every kind of lead switch-in effect (Intimidate, weather, Defiant /
    /// Competitive reactions, Download), with speed ties inside and across sides.
    fn preview_switch_in_teams(dex: &Dex) -> [[Mon; 6]; 2] {
        let spec: [[(&str, &str, u16); 6]; 2] = [
            [("incineroar", "intimidate", 60), ("torkoal", "drought", 20), ("pelipper", "drizzle", 85),
             ("kingambit", "defiant", 50), ("whimsicott", "prankster", 116), ("garchomp", "roughskin", 102)],
            [("tyranitar", "sandstream", 61), ("ninetalesalola", "snowwarning", 109), ("gyarados", "intimidate", 81),
             ("milotic", "competitive", 81), ("porygon2", "download", 60), ("abomasnow", "snowwarning", 60)],
        ];
        let mut teams = [[Mon::default(); 6]; 2];
        for s in 0..2 {
            for (i, &(sp, ab, spe)) in spec[s].iter().enumerate() {
                let mut m = make_mon(dex, sp, &["protect", "tackle"], "", ab, "");
                m.stats[5] = spe;
                m.stats[2] = 100 + 10 * i as u16;
                teams[s][i] = m;
            }
        }
        teams
    }

    fn preview_90() -> Vec<[u8; 4]> {
        let mut out = Vec::new();
        for a in 0u8..6 {
            for b in (a + 1)..6 {
                let rest: Vec<u8> = (0u8..6).filter(|&x| x != a && x != b).collect();
                for c in 0..4 {
                    for d in (c + 1)..4 {
                        out.push([a, b, rest[c], rest[d]]);
                    }
                }
            }
        }
        out
    }

    /// Index into all_preview_90 order of a "team abcd" choice.
    fn preview_option_index(choice: &str) -> usize {
        let digits: Vec<u8> = choice.trim_start_matches("team ").bytes().map(|c| c - b'1').collect();
        preview_90().iter().position(|o| o[..] == digits[..]).expect("choice is one of the 90 options")
    }

    #[test]
    fn leads_first_preview_output_is_a_distribution_with_valid_affinities() {
        let mb = load_regmb_dex();
        let teams = preview_switch_in_teams(&mb);
        for mode in [SearchMode::FoulPlayDet, SearchMode::FoulPlay, SearchMode::FoulPlayDoubles] {
            let res = run_preview_leads_first(&teams, &mb, mode, 150, 30, 7);
            assert_eq!(res.iterations, 180);
            let st = leads_first_stats(
                &teams,
                &mb,
                matches!(mode, SearchMode::FoulPlay | SearchMode::FoulPlayDet),
                150,
                30,
                &mut Rng::new(7),
            );
            let top = st.top_lead[0];
            assert_eq!(res.options.len(), 6);
            let total: f32 = res.options.iter().map(|o| o.1).sum();
            let lead_share = st.lead_n[0][top] as f32 / 150.0;
            assert!((total - lead_share).abs() < 1e-5, "shares sum to {total}, lead share {lead_share}");
            // every option's n is its stage 1 draws plus its stage 2 visits
            let n_sum: u32 = res.options.iter().map(|o| o.2).sum();
            assert_eq!(n_sum, st.lead_n[0][top] + 30);
            let all_shares: f32 = (0..90).map(|k| st.share(0, k)).sum();
            assert!((all_shares - 1.0).abs() < 1e-4, "shares over all 90 options sum to {all_shares}");
            let aff_sum: f32 = res.foe_affinities.iter().sum();
            assert!((aff_sum - 4.0).abs() < 1e-4, "affinities sum to {aff_sum}");
            assert!(res.foe_affinities.iter().all(|&a| a > 0.0 && a <= 1.0 + 1e-6), "{:?}", res.foe_affinities);
            if !matches!(mode, SearchMode::FoulPlay) {
                assert_eq!(res.choice, res.options[0].0);
            }
        }
        // tiny budgets are raised so every lead pair and back pair is tried once; huge ones are capped
        assert_eq!(run_preview_leads_first(&teams, &mb, SearchMode::FoulPlayDet, 1, 1, 3).iterations, 21);
        assert_eq!(run_preview_leads_first(&teams, &mb, SearchMode::FoulPlayDet, 0, 0, 3).iterations, 3000);
        let big = leads_first_stats(&teams, &mb, true, 15, 6, &mut Rng::new(3));
        assert_eq!(big.lead_n[0].iter().sum::<u32>(), 15);
        assert_eq!(PREVIEW_STAGE_ITERS_MAX.saturating_add(PREVIEW_STAGE_ITERS_MAX), 2 * PREVIEW_STAGE_ITERS_MAX);
    }

    /// Stage 2 searched only the top lead pair's 6 back pairs, so no pick may name another lead pair:
    /// the FoulPlay draw among options within 75% of the top share once chose a non-top lead pair's
    /// back pair, whose share was only a 1/6 split of its lead share.
    #[test]
    fn leads_first_preview_picks_only_back_pairs_that_stage_2_searched() {
        let mb = load_regmb_dex();
        let teams = preview_switch_in_teams(&mb);
        for mode in [SearchMode::FoulPlay, SearchMode::FoulPlayDet, SearchMode::FoulPlayDoubles] {
            for seed in 1..=24u64 {
                let res = run_preview_leads_first(&teams, &mb, mode, 300, 60, seed);
                let use_singles = matches!(mode, SearchMode::FoulPlay | SearchMode::FoulPlayDet);
                let st = leads_first_stats(&teams, &mb, use_singles, 300, 60, &mut Rng::new(seed));
                for choice in std::iter::once(&res.choice).chain(res.options.iter().map(|o| &o.0)) {
                    let k = preview_option_index(choice);
                    assert_eq!(k / 6, st.top_lead[0], "{mode:?} seed {seed}: {choice} is not of the top lead pair");
                    assert!(st.back_n[0][k % 6] > 0, "{mode:?} seed {seed}: {choice} was not searched in stage 2");
                }
            }
        }
    }

    #[test]
    fn leads_first_stage_1_draws_back_pairs_uniformly() {
        let mb = load_regmb_dex();
        let teams = preview_switch_in_teams(&mb);
        let st = leads_first_stats(&teams, &mb, true, 2400, 6, &mut Rng::new(11));
        for s in 0..2 {
            // 400 expected per back pair; the binomial sd is about 18
            assert!(st.stage1_back_n[s].iter().all(|&n| (320..=480).contains(&n)), "side {s}: {:?}", st.stage1_back_n[s]);
            assert_eq!(st.stage1_back_n[s].iter().sum::<u32>(), 2400);
            // every lead pair UCB tried more than a few times was simulated with more than one back pair
            for l in 0..15 {
                let tried = (0..6).filter(|&b| st.opt_n[s][l * 6 + b] > 0).count();
                if st.lead_n[s][l] >= 20 {
                    assert!(tried >= 3, "side {s} lead pair {l}: {} visits, {tried} back pairs", st.lead_n[s][l]);
                }
            }
        }
    }

    /// Five ordinary Pokémon and one that faints to any hit: index 5 on our side, index 2 on the foe's.
    /// The foe also has one Pokémon (index 4) far stronger than the rest.
    fn preview_weak_and_strong_teams(dex: &Dex) -> [[Mon; 6]; 2] {
        let mut teams = [[Mon::default(); 6]; 2];
        for s in 0..2 {
            for i in 0..6 {
                teams[s][i] = make_mon(dex, "snorlax", &["tackle", "protect"], "", "", "");
            }
        }
        for (s, i) in [(0, 5), (1, 2)] {
            let m = &mut teams[s][i];
            m.hp = 1;
            m.stats = [m.max_hp, 1, 1, 1, 1, 1];
        }
        let strong = &mut teams[1][4];
        strong.stats = [strong.max_hp, 600, 600, 600, 600, 200];
        teams
    }

    /// Each side scores from its own perspective, and foe affinities come from the foe's own shares.
    #[test]
    fn leads_first_foe_affinities_follow_the_foe_s_own_interest() {
        let mb = load_regmb_dex();
        let teams = preview_weak_and_strong_teams(&mb);
        for mode in [SearchMode::FoulPlayDet, SearchMode::FoulPlayDoubles] {
            for seed in [1u64, 2, 3] {
                let res = run_preview_leads_first(&teams, &mb, mode, 0, 0, seed);
                let aff = res.foe_affinities;
                // Back pairs of lead pairs other than the top one count as uniform, so even a Pokémon the
                // foe never leads with keeps about 0.5; the four ordinary ones sit near 0.65.
                let (lo, hi) = (aff.iter().cloned().fold(f32::MAX, f32::min), aff.iter().cloned().fold(0.0, f32::max));
                assert!(aff[2] == lo && aff[2] < 0.6, "{mode:?} seed {seed}: foe brings its fainting Pokémon, affinity {aff:?}");
                assert!(aff[4] == hi && aff[4] > 0.8, "{mode:?} seed {seed}: foe leaves its strongest Pokémon, affinity {aff:?}");
                assert!(!res.choice.contains('6'), "{mode:?} seed {seed}: we bring our fainting Pokémon: {}", res.choice);
            }
        }
    }

    /// Request 89 of the 117 recorded `foulplay_det` turn searches (2026-12-10 simulator-speed hand-off,
    /// `req.jsonl`): 30,000 iterations, our options fixed by `myOptions`. Lazy expansion changes its choice.
    fn recorded_search() -> (BattleState, Dex, Request) {
        let req: Request = serde_json::from_str(include_str!("testdata/search_request_89.json")).expect("fixture parses");
        let mb = load_regmb_dex();
        let st = from_wire(req.state.as_ref().expect("fixture has a state"), &mb);
        (st, mb, req)
    }

    fn recorded_options(req: &Request) -> [Vec<SlotAction>; 2] {
        let o = req.my_options.as_ref().expect("fixture has myOptions");
        [o[0].iter().map(|s| parse_slot_action(s)).collect(), o[1].iter().map(|s| parse_slot_action(s)).collect()]
    }

    fn visit_counts(res: &SearchResult) -> [Vec<u32>; 2] {
        [0, 1].map(|sl| res.slot_shares[sl].iter().map(|o| o.2).collect())
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn lazy_expand_off_matches_recorded_search_pin() {
        // Pins the default (lazyExpand = false) path on request 89 inside `cargo test` on
        // macOS arm64 (platform libm `f32::ln` can round a few UCB ties differently on Linux x86_64).
        // Updated after fixing the one-sided force-switch waiting-side bug in `slot_options_emit`,
        // which removes ignored waiting-side moves at post-KO plies inside the lookahead tree.
        let (st, mb, req) = recorded_search();
        assert!(!req.lazy_expand, "a request without lazyExpand must leave it off");
        let res = run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 30_000, req.seed, Some(recorded_options(&req)), false, false);
        assert_eq!(res.choice, "move 1, move 3 1");
        assert_eq!(res.iterations, 30_000);
        assert_eq!(
            visit_counts(&res),
            [vec![15292, 1048, 939, 2136, 7699, 2090, 796], vec![4602, 2462, 2970, 3552, 7520, 4046, 1975, 2873]]
        );
    }

    #[test]
    fn lazy_expand_on_finishes_legal_and_deterministic() {
        let (st, mb, req) = recorded_search();
        let opts = recorded_options(&req);
        let off = run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 30_000, req.seed, Some(opts.clone()), false, false);
        for early_stop in [false, true] {
            let run = || run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 30_000, req.seed, Some(opts.clone()), early_stop, true);
            let (a, b) = (run(), run());
            assert_eq!(a.choice, b.choice, "early stop {early_stop}: same seed, same choice");
            assert_eq!(a.iterations, b.iterations);
            assert_eq!(visit_counts(&a), visit_counts(&b), "early stop {early_stop}: same seed, same visits");
            assert!(a.iterations == 30_000 || (early_stop && a.iterations < 30_000 && a.iterations % 256 == 0));
            let picked: Vec<SlotAction> = a.choice.split(", ").map(parse_slot_action).collect();
            assert_eq!(picked.len(), 2);
            assert!(opts[0].contains(&picked[0]) && opts[1].contains(&picked[1]), "illegal choice {}", a.choice);
            assert!(SlotAction::compatible(picked[1], picked[0]), "incompatible pair {}", a.choice);
            if !early_stop {
                // The flag reaches the search: this request's visits, and here its choice, move.
                assert_ne!(visit_counts(&a), visit_counts(&off));
                assert_eq!(a.choice, "move 1, move 3 1");
            }
        }
    }

    #[test]
    fn one_sided_force_switch_emits_only_pass_for_waiting_side() {
        let mb = load_regmb_dex();
        let make_side_4 = |dex: &Dex| {
            let mut sd = Side::default();
            sd.mon_count = 4;
            sd.active = [0, 1];
            sd.mons[0] = make_mon(dex, "incineroar", &["flareblitz", "protect"], "", "intimidate", "");
            sd.mons[1] = make_mon(dex, "whimsicott", &["moonblast", "tailwind"], "", "prankster", "");
            sd.mons[2] = make_mon(dex, "garchomp", &["earthquake", "protect"], "", "roughskin", "");
            sd.mons[3] = make_mon(dex, "gholdengo", &["makeitrain", "shadowball"], "", "goodasgold", "");
            sd
        };

        // Side 0 fainted in slot 0 and must force-switch; side 1 is healthy and waiting.
        let mut st = BattleState::default();
        st.sides[0] = make_side_4(&mb);
        st.sides[1] = make_side_4(&mb);
        st.sides[0].mons[0].hp = 0;
        st.sides[0].mons[0].fainted = true;
        st.sides[0].active[0] = -1;
        st.sides[0].force_switch = [true, false];

        let opts_0 = slot_options(&st, &mb, 0);
        assert_eq!(opts_0[0], vec![SlotAction::Switch(2), SlotAction::Switch(3)]);
        assert_eq!(opts_0[1], vec![SlotAction::Pass]);

        let opts_1 = slot_options(&st, &mb, 1);
        assert_eq!(opts_1[0], vec![SlotAction::Pass], "waiting side slot 0 must only Pass during opponent force-switch");
        assert_eq!(opts_1[1], vec![SlotAction::Pass], "waiting side slot 1 must only Pass during opponent force-switch");

        // Symmetric check: only side 1 has a pending force-switch; side 0 must wait with [Pass, Pass].
        let mut st2 = BattleState::default();
        st2.sides[0] = make_side_4(&mb);
        st2.sides[1] = make_side_4(&mb);
        st2.sides[1].mons[1].hp = 0;
        st2.sides[1].mons[1].fainted = true;
        st2.sides[1].active[1] = -1;
        st2.sides[1].force_switch = [false, true];

        let opts2_0 = slot_options(&st2, &mb, 0);
        assert_eq!(opts2_0[0], vec![SlotAction::Pass]);
        assert_eq!(opts2_0[1], vec![SlotAction::Pass]);
        let opts2_1 = slot_options(&st2, &mb, 1);
        assert_eq!(opts2_1[0], vec![SlotAction::Pass]);
        assert_eq!(opts2_1[1], vec![SlotAction::Switch(2), SlotAction::Switch(3)]);

        // Both sides force-switching: each gets its own bench switches (fresh state).
        let mut st_both = BattleState::default();
        st_both.sides[0] = make_side_4(&mb);
        st_both.sides[1] = make_side_4(&mb);
        st_both.sides[0].mons[0].hp = 0;
        st_both.sides[0].mons[0].fainted = true;
        st_both.sides[0].active[0] = -1;
        st_both.sides[0].force_switch = [true, false];
        st_both.sides[1].mons[1].hp = 0;
        st_both.sides[1].mons[1].fainted = true;
        st_both.sides[1].active[1] = -1;
        st_both.sides[1].force_switch = [false, true];
        let both_0 = slot_options(&st_both, &mb, 0);
        let both_1 = slot_options(&st_both, &mb, 1);
        assert_eq!(both_0[0], vec![SlotAction::Switch(2), SlotAction::Switch(3)]);
        assert_eq!(both_0[1], vec![SlotAction::Pass]);
        assert_eq!(both_1[0], vec![SlotAction::Pass]);
        assert_eq!(both_1[1], vec![SlotAction::Switch(2), SlotAction::Switch(3)]);

        // Search-level check: run_search on a one-sided force-switch state (both lazy_expand modes,
        // with and without early_stop) must return legal waiting-side [Pass, Pass] when side 1 is
        // switching, and legal bench switch when side 0 is switching.
        for lazy in [false, true] {
            for early in [false, true] {
                let r_wait = run_search(&st2, &mb, SearchMode::FoulPlayDet, 1000, 512, 7, None, early, lazy);
                assert_eq!(r_wait.choice, "pass, pass", "lazy={lazy} early={early}: waiting side must choose pass, pass");
                assert_eq!(r_wait.slot_shares[0].len(), 1, "lazy={lazy} early={early}: waiting slot 0 has only Pass");
                assert_eq!(r_wait.slot_shares[1].len(), 1, "lazy={lazy} early={early}: waiting slot 1 has only Pass");
                assert_eq!(r_wait.slot_shares[0][0].0, "pass");
                assert_eq!(r_wait.slot_shares[1][0].0, "pass");

                let r_sw = run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 512, 7, None, early, lazy);
                assert!(
                    r_sw.choice == "switch 3, pass" || r_sw.choice == "switch 4, pass",
                    "lazy={lazy} early={early}: unexpected switch choice {}",
                    r_sw.choice
                );
                assert_eq!(r_sw.slot_shares[0].len(), 2);
                assert_eq!(r_sw.slot_shares[1].len(), 1);
            }
        }
    }

    #[test]
    fn lazy_expand_runs_in_every_slot_mcts_mode() {
        let (st, mb, req) = recorded_search();
        let opts = recorded_options(&req);
        for mode in [SearchMode::FoulPlay, SearchMode::FoulPlayDoubles, SearchMode::FoulPlayHybrid, SearchMode::UctRollout] {
            let run = || run_search(&st, &mb, mode, 1000, 2_000, 9, Some(opts.clone()), false, true);
            let (a, b) = (run(), run());
            assert_eq!(a.iterations, 2_000, "{mode:?}");
            assert_eq!((&a.choice, visit_counts(&a)), (&b.choice, visit_counts(&b)), "{mode:?}: deterministic");
            let total: u32 = visit_counts(&a)[0].iter().sum();
            assert_eq!(total, 2_000, "{mode:?}: every iteration visits root slot 0 once");
        }
    }

    #[test]
    fn scratch_reuse_is_deterministic_across_slot_and_joint_searches() {
        let (st, mb, req) = recorded_search();
        let opts = recorded_options(&req);
        // Run a large search first, then repeat a smaller search to verify scratch reset leaves no stale state.
        let _warm = run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 10_000, req.seed + 1, Some(opts.clone()), false, false);
        let s1 = run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 3_000, req.seed, Some(opts.clone()), false, false);
        let s2 = run_search(&st, &mb, SearchMode::FoulPlayDet, 1000, 3_000, req.seed, Some(opts.clone()), false, false);
        assert_eq!((&s1.choice, visit_counts(&s1)), (&s2.choice, visit_counts(&s2)));

        let _jwarm = run_search(&st, &mb, SearchMode::FoulPlayJoint, 1000, 2_000, req.seed + 1, Some(opts.clone()), false, false);
        let j1 = run_search(&st, &mb, SearchMode::FoulPlayJoint, 1000, 1_000, req.seed, Some(opts.clone()), false, false);
        let j2 = run_search(&st, &mb, SearchMode::FoulPlayJoint, 1000, 1_000, req.seed, Some(opts.clone()), false, false);
        assert_eq!(j1.choice, j2.choice);
        assert_eq!(j1.iterations, 1_000);
        assert_eq!(j1.joint_shares.len(), j2.joint_shares.len());
        for (a, b) in j1.joint_shares.iter().zip(j2.joint_shares.iter()) {
            assert_eq!((&a.0, a.2, a.3.to_bits()), (&b.0, b.2, b.3.to_bits()));
        }
    }

    #[test]
    fn end_of_turn_orders_yawn_orbs_and_perish_song_consistently() {
        let rf = load_regf_dex();

        // Slot (0, 0): Yawn expiring + Flame Orb -> Yawn must put it to sleep before Flame Orb triggers.
        let mut yawn_orb = make_mon(&rf, "snorlax", &["protect"], "Normal", "other", "flameorb");
        yawn_orb.volatiles = V_YAWN;
        yawn_orb.yawn_turns = 1;

        // Slot (0, 1): Perish Song expiring + Flame Orb + Speed Boost -> Flame Orb must trigger before
        // Perish Song faints the Pokémon, and Perish Song must skip Speed Boost.
        let mut perish_orb = make_mon(&rf, "snorlax", &["protect"], "Normal", "speedboost", "flameorb");
        perish_orb.volatiles = V_PERISH;
        perish_orb.perish_turns = 1;

        // Slot (1, 0): Surviving Pokémon with Taunt expiring and Encore ticking down.
        let mut taunt_encore = make_mon(&rf, "snorlax", &["protect"], "Normal", "other", "");
        taunt_encore.volatiles = V_TAUNT | V_ENCORE;
        taunt_encore.taunt_turns = 1;
        taunt_encore.encore_turns = 2;

        // Slot (1, 1): Surviving Speed Boost Pokémon with Perish Song ticking down.
        let mut perish_survive = make_mon(&rf, "snorlax", &["protect"], "Normal", "speedboost", "");
        perish_survive.volatiles = V_PERISH;
        perish_survive.perish_turns = 2;

        let mut st = two_mon_state(yawn_orb, perish_orb, taunt_encore, perish_survive);
        let mut rng = Rng::new(7);
        step(&mut st, &rf, [[SlotAction::Pass; 2]; 2], &mut rng);

        let m00 = &st.sides[0].mons[0];
        assert_eq!(m00.status, STATUS_SLP, "Yawn must resolve before Flame Orb");
        assert_eq!(m00.volatiles & V_YAWN, 0);

        let m01 = &st.sides[0].mons[1];
        assert!(m01.fainted && m01.hp == 0, "Perish Song at 1 turn left must faint the Pokémon");
        assert_eq!(m01.status, STATUS_BRN, "Flame Orb must activate before Perish Song faints the Pokémon");
        assert_eq!(m01.boosts[4], 0, "Perish Song faint must skip Speed Boost");

        let m10 = &st.sides[1].mons[0];
        assert_eq!(m10.volatiles & V_TAUNT, 0, "Taunt at 1 turn left must clear");
        assert_ne!(m10.volatiles & V_ENCORE, 0, "Encore at 2 turns left must remain active");
        assert_eq!(m10.encore_turns, 1);

        let m11 = &st.sides[1].mons[1];
        assert!(m11.alive());
        assert_eq!(m11.perish_turns, 1);
        assert_eq!(m11.boosts[4], 1, "surviving Speed Boost Pokémon must still gain +1 Speed");
    }
}
