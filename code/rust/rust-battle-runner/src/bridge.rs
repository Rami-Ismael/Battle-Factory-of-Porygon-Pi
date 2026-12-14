//! Direct in-memory state conversion from `showdown_core` to `poke_engine_doubles`.
//!
//! Eliminates `Battle.fromJSON`, `Battle.toJSON`, text protocol logs, and JS determinization
//! while strictly enforcing partial-information boundaries (never leaking foe's hidden stats,
//! unrevealed bench Pokémon, exact HP percentages, or Gen 9 hidden Natures).

use crate::dex_util::{remap_stellar_mask, sc_type_to_pe, to_id};
use crate::paste::OtsSet;
use crate::spreads::{compute_stats, weighted_pick, Mulberry32, SampledSpread, Spreads};
use crate::tracker::PublicTracker;
use poke_engine_doubles::dex::{
    parse_status, parse_terrain, parse_weather, Ability, Dex as PeDex, Item, STATUS_NONE,
    STATUS_SLP, TYPE_NONE, TYPE_STELLAR,
};
use poke_engine_doubles::state::{
    BattleState as PeBattleState, Mon as PeMon, Side as PeSide, V_CHOICELOCK, V_CONFUSION,
    V_DISABLE, V_ENCORE, V_FOCUS_ENERGY, V_LEECHSEED, V_PERISH, V_PROTO_ATK, V_PROTO_BOOSTER,
    V_PROTO_DEF, V_PROTO_SPA, V_PROTO_SPD, V_PROTO_SPE, V_SUBSTITUTE, V_TAUNT, V_YAWN,
};
use showdown_core::battle::BattleCore;
use showdown_core::dex::{ConditionId, Dex as ScDex, StatusId as ScStatusId, Type as ScType};
use showdown_core::format::FormatConfig;
use showdown_core::rng::RngSource;
use showdown_core::state::{calculate_pp, PokemonState, RequestState, NO_SLOT};
use showdown_core::{EventHook, MonRef};

/// Quantize true HP `(hp, maxhp)` through Showdown's public 0..100 percentage representation
/// (`foul_play_doubles.cjs::parseHP`) so the foe's exact private HP value is never leaked.
#[inline]
fn public_hp_frac(hp: u16, maxhp: u16, is_champions: bool) -> f32 {
    if hp == 0 || maxhp == 0 {
        return 0.0;
    }
    if hp >= maxhp {
        return 1.0;
    }
    let ratio = (hp as f64) / (maxhp as f64);
    if is_champions {
        let cur = (100.0 * ratio).floor().clamp(1.0, 99.0);
        if cur as i32 == 50 {
            if ratio >= 0.50 { 0.505 } else { 0.495 }
        } else if cur as i32 == 20 {
            if ratio >= 0.20 { 0.205 } else { 0.195 }
        } else {
            ((cur + 0.5) / 100.0) as f32
        }
    } else {
        let cur = (100.0 * ratio).ceil().clamp(1.0, 99.0) as i32;
        if cur == 99 {
            0.99
        } else {
            ((cur as f32) - 0.5) / 100.0
        }
    }
}

fn copy_volatiles_from_sc<L: showdown_core::BattleLog, R: RngSource, H: EventHook + Default>(
    core: &BattleCore<L, R, H>,
    r: MonRef,
    sc_mon: &PokemonState,
    pe_mon: &mut PeMon,
) {
    let vols = core.state.vols(r);
    if vols.contains(ConditionId::Substitute) {
        pe_mon.volatiles |= V_SUBSTITUTE;
        pe_mon.sub_hp = (pe_mon.max_hp / 4).max(1);
    }
    if vols.contains(ConditionId::Confusion) {
        pe_mon.volatiles |= V_CONFUSION;
        pe_mon.confuse_turns = 2;
    }
    if vols.contains(ConditionId::Taunt) {
        pe_mon.volatiles |= V_TAUNT;
        pe_mon.taunt_turns = 2;
    }
    if let Some(es) = vols.get(ConditionId::Encore) {
        pe_mon.volatiles |= V_ENCORE;
        pe_mon.encore_turns = 2;
        pe_mon.locked_move_idx = find_move_idx(sc_mon, es.move_id).unwrap_or(pe_mon.last_move_idx);
    }
    if vols.contains(ConditionId::Yawn) {
        pe_mon.volatiles |= V_YAWN;
        pe_mon.yawn_turns = 1;
    }
    if vols.contains(ConditionId::LeechSeed) {
        pe_mon.volatiles |= V_LEECHSEED;
    }
    if vols.contains(ConditionId::PerishSong) {
        pe_mon.volatiles |= V_PERISH;
        pe_mon.perish_turns = 2;
    }
    if vols.contains(ConditionId::Disable) {
        pe_mon.volatiles |= V_DISABLE;
    }
    if let Some(es) = vols.get(ConditionId::ChoiceLock) {
        pe_mon.volatiles |= V_CHOICELOCK;
        pe_mon.locked_move_idx = find_move_idx(sc_mon, es.move_id).unwrap_or(pe_mon.last_move_idx);
    }
    if vols.contains(ConditionId::FocusEnergy) {
        pe_mon.volatiles |= V_FOCUS_ENERGY;
    }
    for cond in [ConditionId::Protosynthesis, ConditionId::QuarkDrive] {
        if let Some(es) = vols.get(cond) {
            let bit = match es.stat {
                1 => V_PROTO_ATK,
                2 => V_PROTO_DEF,
                3 => V_PROTO_SPA,
                4 => V_PROTO_SPD,
                5 => V_PROTO_SPE,
                _ => 0,
            };
            pe_mon.volatiles |= bit;
            if (es.flags & showdown_core::state::EffectState::FLAG_FROM_BOOSTER) != 0 {
                pe_mon.volatiles |= V_PROTO_BOOSTER;
            }
        }
    }
    if let Some(es) = vols.get(ConditionId::Stall) {
        let mut stall = 0u8;
        let mut c = es.counter;
        while c >= 3 {
            c /= 3;
            stall = stall.saturating_add(1);
        }
        pe_mon.stall_counter = stall;
    }
}

#[inline]
fn find_move_idx(sc_mon: &PokemonState, mid: showdown_core::dex::MoveId) -> Option<i8> {
    if mid.is_none() {
        return None;
    }
    (0..sc_mon.move_count as usize)
        .find(|&i| sc_mon.moves[i].id == mid)
        .map(|i| i as i8)
}

fn pe_types_and_tera(
    base_sc_types: [ScType; 2],
    sp_id: u16,
    sc_tera_type: ScType,
    is_terastallized: bool,
    sc_can_tera: bool,
    side_tera_used: bool,
    pe_dex: &PeDex,
) -> ([u8; 2], [u8; 2], u8, bool, bool) {
    let sp = &pe_dex.species[sp_id as usize];
    let mut base_types = [
        sc_type_to_pe(base_sc_types[0]),
        sc_type_to_pe(base_sc_types[1]),
    ];
    if base_types[0] == TYPE_NONE {
        base_types = sp.types;
    }
    let tera_type = if pe_dex.format.allow_tera {
        sc_type_to_pe(sc_tera_type)
    } else {
        TYPE_NONE
    };
    let terastallized = pe_dex.format.allow_tera && is_terastallized && tera_type != TYPE_NONE;
    let active_types = if terastallized && tera_type != TYPE_STELLAR {
        [tera_type, TYPE_NONE]
    } else {
        base_types
    };
    let can_tera = pe_dex.format.allow_tera
        && !side_tera_used
        && sc_can_tera
        && !terastallized
        && tera_type != TYPE_NONE;
    (active_types, base_types, tera_type, terastallized, can_tera)
}

fn pe_mega_info(species_sc: showdown_core::dex::SpeciesId, item_str: &str, pe_dex: &PeDex) -> (u16, u16, bool) {
    let sp_id = pe_dex.species_id(ScDex::species(species_sc).id);
    let item_id = to_id(item_str);
    let is_mega_stone = pe_dex.format.allow_mega && pe_dex.mega_stones.contains_key(&item_id);
    let mega_target = if pe_dex.format.allow_mega {
        *pe_dex.mega_map.get(&(sp_id, item_id)).unwrap_or(&0)
    } else {
        0
    };
    (sp_id, mega_target, is_mega_stone)
}

fn mon_from_sc_own<R: RngSource, H: EventHook + Default>(
    core: &BattleCore<PublicTracker, R, H>,
    r: MonRef,
    pe_dex: &PeDex,
) -> PeMon {
    let m = core.state.mon(r);
    let sd = &core.state.sides[r.side as usize];
    let item_str = if m.item.is_none() { "" } else { ScDex::item(m.item).id };
    let ability_str = if m.ability.is_none() { "" } else { ScDex::ability(m.ability).id };
    let (sp_id, mega_target, is_mega_stone) = pe_mega_info(m.species, item_str, pe_dex);
    let (types, base_types, tera_type, terastallized, can_tera) = pe_types_and_tera(
        m.types,
        sp_id,
        m.tera_type,
        m.terastallized != ScType::None,
        m.can_tera(),
        sd.tera_used,
        pe_dex,
    );
    let status = parse_status(m.status.as_str());
    let fainted = m.fainted || m.hp == 0 || m.status == ScStatusId::Fnt;

    let mut out = PeMon {
        species_id: sp_id,
        mega_target,
        max_hp: m.maxhp.max(1),
        hp: if fainted { 0 } else { m.hp.min(m.maxhp) },
        stats: m.stats,
        boosts: [
            m.boosts[0],
            m.boosts[1],
            m.boosts[2],
            m.boosts[3],
            m.boosts[4],
            m.boosts[5],
        ],
        types,
        base_types,
        tera_type,
        terastallized,
        can_tera,
        stellar_boosted_mask: remap_stellar_mask(m.stellar_boosted_mask),
        ability: Ability::from_id_for_format(ability_str, pe_dex.format.is_champions),
        item: Item::from_id_for_format(item_str, is_mega_stone, pe_dex.format.is_champions),
        status: if fainted { STATUS_NONE } else { status },
        sleep_turns: if !fainted && status == STATUS_SLP {
            pe_dex.format.max_sleep_turns.min(2)
        } else {
            0
        },
        toxic_counter: 0,
        moves: [0; 4],
        pp: [16; 4],
        disabled: [false; 4],
        move_count: m.move_count.min(4),
        volatiles: 0,
        sub_hp: 0,
        stall_counter: 0,
        active_move_actions: m.active_move_actions,
        last_move_idx: find_move_idx(m, m.last_move).unwrap_or(-1),
        locked_move_idx: -1,
        taunt_turns: 0,
        encore_turns: 0,
        confuse_turns: 0,
        perish_turns: 0,
        yawn_turns: 0,
        fainted,
        can_mega: pe_dex.format.allow_mega && core.can_mega_evo(r).is_some() && mega_target > 0,
        is_trapped: core.is_trapped(r),
    };
    for k in 0..m.move_count.min(4) as usize {
        out.moves[k] = pe_dex.move_id(ScDex::move_data(m.moves[k].id).id);
        out.pp[k] = m.moves[k].pp;
        out.disabled[k] = m.moves[k].disabled || core.move_disabled_reason(r, m.moves[k].id).is_some();
    }
    if m.is_active && !fainted {
        copy_volatiles_from_sc(core, r, m, &mut out);
    }
    out
}

fn mon_from_sc_foe_revealed<R: RngSource, H: EventHook + Default>(
    core: &BattleCore<PublicTracker, R, H>,
    r: MonRef,
    ots: &OtsSet,
    spread: SampledSpread,
    format: &FormatConfig,
    pe_dex: &PeDex,
) -> PeMon {
    let m = core.state.mon(r);
    let sd = &core.state.sides[r.side as usize];
    let item_str = if m.item.is_none() { "" } else { ScDex::item(m.item).id };
    let ability_str = if m.ability.is_none() { "" } else { ScDex::ability(m.ability).id };
    let (sp_id, mega_target, is_mega_stone) = pe_mega_info(m.species, item_str, pe_dex);
    // Stats recomputed strictly from visible species + OTS level + sampled EVs/IVs/Nature.
    let sampled_stats = compute_stats(m.species, spread.evs, spread.ivs, ots.level, spread.nature, format);
    let max_hp = sampled_stats[0].max(1);
    let status = parse_status(m.status.as_str());
    let fainted = m.fainted || m.hp == 0 || m.status == ScStatusId::Fnt;
    let hp = if fainted {
        0
    } else {
        let frac = public_hp_frac(m.hp, m.maxhp, format.mod_id == showdown_core::dex::ModId::Champions);
        ((frac * (max_hp as f32)).round() as u16).clamp(1, max_hp)
    };
    let tera_hint = if ots.tera_type == ScType::None {
        ScDex::species(ots.species).types[0]
    } else {
        ots.tera_type
    };
    let (types, base_types, tera_type, terastallized, can_tera) = pe_types_and_tera(
        m.types,
        sp_id,
        tera_hint,
        m.terastallized != ScType::None,
        !sd.tera_used && m.terastallized == ScType::None,
        sd.tera_used,
        pe_dex,
    );

    let mut out = PeMon {
        species_id: sp_id,
        mega_target,
        max_hp,
        hp,
        stats: sampled_stats,
        boosts: [
            m.boosts[0],
            m.boosts[1],
            m.boosts[2],
            m.boosts[3],
            m.boosts[4],
            m.boosts[5],
        ],
        types,
        base_types,
        tera_type,
        terastallized,
        can_tera,
        stellar_boosted_mask: remap_stellar_mask(m.stellar_boosted_mask),
        ability: Ability::from_id_for_format(ability_str, pe_dex.format.is_champions),
        item: Item::from_id_for_format(item_str, is_mega_stone, pe_dex.format.is_champions),
        status: if fainted { STATUS_NONE } else { status },
        sleep_turns: if !fainted && status == STATUS_SLP {
            pe_dex.format.max_sleep_turns.min(2)
        } else {
            0
        },
        toxic_counter: 0,
        moves: [0; 4],
        pp: [16; 4],
        disabled: [false; 4],
        move_count: ots.move_count.min(4),
        volatiles: 0,
        sub_hp: 0,
        stall_counter: 0,
        active_move_actions: if m.is_active { m.active_move_actions } else { 0 },
        last_move_idx: if m.is_active { find_move_idx(m, m.last_move).unwrap_or(-1) } else { -1 },
        locked_move_idx: -1,
        taunt_turns: 0,
        encore_turns: 0,
        confuse_turns: 0,
        perish_turns: 0,
        yawn_turns: 0,
        fainted,
        can_mega: pe_dex.format.allow_mega && core.can_mega_evo(r).is_some() && mega_target > 0,
        is_trapped: if m.is_active { core.is_trapped(r) } else { false },
    };
    for k in 0..ots.move_count.min(4) as usize {
        let mid = ots.moves[k];
        let md = ScDex::move_data_for_mod(mid, format.mod_id);
        out.moves[k] = pe_dex.move_id(md.id);
        out.pp[k] = calculate_pp(md.pp, md.no_pp_boosts, format.mod_id);
        out.disabled[k] = false;
    }
    if m.is_active && !fainted {
        if let Some(es) = core.state.vols(r).get(ConditionId::Disable) {
            if !es.move_id.is_none() {
                for k in 0..ots.move_count.min(4) as usize {
                    if ots.moves[k] == es.move_id {
                        out.disabled[k] = true;
                    }
                }
            }
        }
        copy_volatiles_from_sc(core, r, m, &mut out);
    }
    out
}

fn mon_from_ots_sample(
    ots: &OtsSet,
    spread: SampledSpread,
    format: &FormatConfig,
    pe_dex: &PeDex,
    side_mega_used: bool,
    side_tera_used: bool,
) -> PeMon {
    let item_str = if ots.item.is_none() { "" } else { ScDex::item(ots.item).id };
    let ability_str = if ots.ability.is_none() { "" } else { ScDex::ability(ots.ability).id };
    let (sp_id, mega_target, is_mega_stone) = pe_mega_info(ots.species, item_str, pe_dex);
    let stats = compute_stats(ots.species, spread.evs, spread.ivs, ots.level, spread.nature, format);
    let sc_sp = ScDex::species(ots.species);
    let tera_type = if ots.tera_type == ScType::None {
        sc_sp.types[0]
    } else {
        ots.tera_type
    };
    let (types, base_types, pe_tera, terastallized, can_tera) = pe_types_and_tera(
        sc_sp.types,
        sp_id,
        tera_type,
        false,
        format.mod_id != showdown_core::dex::ModId::Champions,
        side_tera_used,
        pe_dex,
    );
    let mut out = PeMon {
        species_id: sp_id,
        mega_target,
        max_hp: stats[0].max(1),
        hp: stats[0].max(1),
        stats,
        boosts: [0; 6],
        types,
        base_types,
        tera_type: pe_tera,
        terastallized,
        can_tera,
        stellar_boosted_mask: 0,
        ability: Ability::from_id_for_format(ability_str, pe_dex.format.is_champions),
        item: Item::from_id_for_format(item_str, is_mega_stone, pe_dex.format.is_champions),
        status: STATUS_NONE,
        sleep_turns: 0,
        toxic_counter: 0,
        moves: [0; 4],
        pp: [16; 4],
        disabled: [false; 4],
        move_count: ots.move_count.min(4),
        volatiles: 0,
        sub_hp: 0,
        stall_counter: 0,
        active_move_actions: 0,
        last_move_idx: -1,
        locked_move_idx: -1,
        taunt_turns: 0,
        encore_turns: 0,
        confuse_turns: 0,
        perish_turns: 0,
        yawn_turns: 0,
        fainted: false,
        can_mega: pe_dex.format.allow_mega && !side_mega_used && mega_target > 0,
        is_trapped: false,
    };
    for k in 0..ots.move_count.min(4) as usize {
        let mid = ots.moves[k];
        let md = ScDex::move_data_for_mod(mid, format.mod_id);
        out.moves[k] = pe_dex.move_id(md.id);
        out.pp[k] = calculate_pp(md.pp, md.no_pp_boosts, format.mod_id);
    }
    out
}

/// Build full 6v6 preview teams for `me` (side 0 in search) and sampled `foe` (side 1 in search).
pub fn build_preview_teams<R: RngSource, H: EventHook + Default>(
    core: &BattleCore<PublicTracker, R, H>,
    me: usize,
    foe_ots: &[OtsSet],
    spreads: &Spreads,
    rng: &mut Mulberry32,
    pe_dex: &PeDex,
) -> [[PeMon; 6]; 2] {
    let dummy = PeMon {
        hp: 0,
        fainted: true,
        ..Default::default()
    };
    let mut teams = [[dummy; 6]; 2];
    let my_sd = &core.state.sides[me];
    let n_own = (my_sd.team_len as usize).min(6);
    for (i, dst) in teams[0].iter_mut().enumerate().take(n_own) {
        *dst = mon_from_sc_own(core, MonRef { side: me as u8, slot: i as u8 }, pe_dex);
    }
    let fmt = &core.state.format;
    for (i, ots) in foe_ots.iter().take(6).enumerate() {
        let spread = spreads.sample_spread(ots, None, fmt, rng);
        teams[1][i] = mon_from_ots_sample(ots, spread, fmt, pe_dex, false, false);
    }
    teams
}

fn fill_side_conditions<R: RngSource, H: EventHook + Default>(
    core: &BattleCore<PublicTracker, R, H>,
    sc_side: usize,
    pe_side: &mut PeSide,
) {
    let sc = core.state.side_conds(sc_side);
    let dur = |id: ConditionId| -> u8 {
        sc.get(id).map(|e| if e.duration == 0 { 1 } else { e.duration }).unwrap_or(0)
    };
    let layers = |id: ConditionId| -> u8 {
        sc.get(id).map(|e| e.layers.max(1)).unwrap_or(0)
    };
    pe_side.reflect = dur(ConditionId::Reflect);
    pe_side.light_screen = dur(ConditionId::LightScreen);
    pe_side.aurora_veil = dur(ConditionId::AuroraVeil);
    pe_side.tailwind = dur(ConditionId::Tailwind);
    pe_side.safeguard = dur(ConditionId::Safeguard);
    pe_side.mist = dur(ConditionId::Mist);
    pe_side.stealth_rock = sc.contains(ConditionId::StealthRock);
    pe_side.spikes = layers(ConditionId::Spikes);
    pe_side.toxic_spikes = layers(ConditionId::ToxicSpikes);
    pe_side.sticky_web = sc.contains(ConditionId::StickyWeb);
}

/// Build a determinized in-memory `poke_engine_doubles::BattleState` with `me` mapped to side 0.
pub fn build_search_state<R: RngSource, H: EventHook + Default>(
    core: &BattleCore<PublicTracker, R, H>,
    me: usize,
    foe_ots: &[OtsSet],
    foe_affinities: Option<&[f32; 6]>,
    spreads: &Spreads,
    rng: &mut Mulberry32,
    pe_dex: &PeDex,
) -> PeBattleState {
    let foe = 1 - me;
    let st = &core.state;
    let fmt = &st.format;
    let weather_str = to_id(st.field.weather.as_str());
    let terrain_str = to_id(st.field.terrain.as_str());
    let mut out = PeBattleState {
        sides: [PeSide::default(), PeSide::default()],
        weather: parse_weather(&weather_str),
        weather_turns: if st.field.weather != showdown_core::dex::WeatherId::None {
            st.field.weather_state.duration.max(1)
        } else {
            0
        },
        terrain: parse_terrain(&terrain_str),
        terrain_turns: if st.field.terrain != showdown_core::dex::TerrainId::None {
            st.field.terrain_state.duration.max(1)
        } else {
            0
        },
        trick_room: st
            .field
            .pseudo_weather
            .get(ConditionId::TrickRoom)
            .map(|e| e.duration.max(1))
            .unwrap_or(0),
        gravity: st
            .field
            .pseudo_weather
            .get(ConditionId::Gravity)
            .map(|e| e.duration.max(1))
            .unwrap_or(0),
        turn: st.turn,
    };

    // Side 0: searching player (exact state, ordered by Showdown's position `order[0..4]`).
    {
        let sc_sd = &st.sides[me];
        let pe_sd = &mut out.sides[0];
        let n = (sc_sd.team_len as usize).min(4);
        pe_sd.mon_count = n as u8;
        pe_sd.mega_used = sc_sd.mega_used;
        pe_sd.tera_used = pe_dex.format.allow_tera && sc_sd.tera_used;
        fill_side_conditions(core, me, pe_sd);

        for pos in 0..n {
            let slot = sc_sd.order[pos];
            pe_sd.mons[pos] = mon_from_sc_own(core, MonRef { side: me as u8, slot }, pe_dex);
        }
        pe_sd.active = [-1, -1];
        for ap in 0..2usize {
            let slot = sc_sd.active[ap];
            if slot != NO_SLOT {
                let m = &sc_sd.pokemon[slot as usize];
                if !m.fainted && m.hp > 0 {
                    if let Some(pos) = (0..n).find(|&p| sc_sd.order[p] == slot) {
                        pe_sd.active[ap] = pos as i8;
                    }
                }
            }
            if st.request_state == RequestState::Switch {
                pe_sd.force_switch[ap] =
                    slot == NO_SLOT || sc_sd.pokemon[slot as usize].switch_flag;
            }
        }
    }

    // Side 1: opponent (strict partial information).
    {
        let sc_sd = &st.sides[foe];
        let pe_sd = &mut out.sides[1];
        let n = (sc_sd.team_len as usize).min(4).min(foe_ots.len());
        pe_sd.mon_count = n as u8;
        pe_sd.mega_used = sc_sd.mega_used;
        pe_sd.tera_used = pe_dex.format.allow_tera && sc_sd.tera_used;
        fill_side_conditions(core, foe, pe_sd);

        let mut used_orig = [false; 6];
        let mut filled = 0usize;

        // Positions 0 and 1 are always the opponent's active slots.
        pe_sd.active = [-1, -1];
        for ap in 0..2usize.min(n) {
            let slot = sc_sd.order[ap];
            let orig = core.log.brought_orig_for(foe, slot as usize);
            used_orig[orig] = true;
            let bounds = &core.log.speed_bounds[me][orig];
            let spread = spreads.sample_spread(
                &foe_ots[orig],
                (!bounds.is_empty()).then_some(bounds),
                fmt,
                rng,
            );
            let mon = mon_from_sc_foe_revealed(
                core,
                MonRef { side: foe as u8, slot },
                &foe_ots[orig],
                spread,
                fmt,
                pe_dex,
            );
            let alive = !mon.fainted && mon.hp > 0;
            pe_sd.mons[ap] = mon;
            if alive {
                pe_sd.active[ap] = ap as i8;
            }
            filled += 1;
        }

        // Revealed benched foe mons keep their observed state (at indices 2..).
        for sc_pos in 2..(sc_sd.team_len as usize) {
            if filled >= n {
                break;
            }
            let slot = sc_sd.order[sc_pos];
            let orig = core.log.brought_orig_for(foe, slot as usize);
            if orig < 6 && core.log.revealed[foe][orig] && !used_orig[orig] {
                used_orig[orig] = true;
                let bounds = &core.log.speed_bounds[me][orig];
                let spread = spreads.sample_spread(
                    &foe_ots[orig],
                    (!bounds.is_empty()).then_some(bounds),
                    fmt,
                    rng,
                );
                pe_sd.mons[filled] = mon_from_sc_foe_revealed(
                    core,
                    MonRef { side: foe as u8, slot },
                    &foe_ots[orig],
                    spread,
                    fmt,
                    pe_dex,
                );
                filled += 1;
            }
        }

        // Unrevealed bench slots are sampled from all remaining OTS members weighted by affinities.
        let mut pool: Vec<usize> = (0..foe_ots.len()).filter(|&o| !used_orig[o]).collect();
        while filled < n && !pool.is_empty() {
            let chosen_orig = *weighted_pick(
                &pool,
                |&o| foe_affinities.map(|a| a[o].max(1e-3) as f64).unwrap_or(1.0),
                rng,
            );
            pool.retain(|&o| o != chosen_orig);
            let spread = spreads.sample_spread(&foe_ots[chosen_orig], None, fmt, rng);
            pe_sd.mons[filled] = mon_from_ots_sample(
                &foe_ots[chosen_orig],
                spread,
                fmt,
                pe_dex,
                sc_sd.mega_used,
                sc_sd.tera_used,
            );
            filled += 1;
        }

        if st.request_state == RequestState::Switch {
            let bench_alive = (2..n).any(|i| !pe_sd.mons[i].fainted && pe_sd.mons[i].hp > 0);
            for ap in 0..2usize.min(n) {
                let slot = sc_sd.active[ap];
                let must_switch = slot == NO_SLOT
                    || sc_sd.pokemon[slot as usize].switch_flag
                    || pe_sd.mons[ap].fainted
                    || pe_sd.mons[ap].hp == 0;
                pe_sd.force_switch[ap] = bench_alive && must_switch;
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paste::parse_paste;
    use showdown_core::format::SetConfig;
    use showdown_core::rng::Gen5Lcg;
    use showdown_core::NoHook;
    use std::path::PathBuf;

    #[test]
    fn bridge_sets_foe_force_switch_for_alive_pivot() {
        let dex_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/regmb-dex.json");
        if !dex_path.is_file() {
            return;
        }
        let pe_dex = PeDex::load(&dex_path).expect("load regmb dex");
        let spreads = Spreads::default();
        let fmt = FormatConfig::champions_vgc_reg_mb();
        let paste = "\
Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Fake Out
- U-turn

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Tailwind

Garchomp @ Life Orb
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake

Farigiraf @ Safety Goggles
Ability: Armor Tail
Level: 50
EVs: 32 HP / 32 Def / 2 SpD
Bold Nature
- Trick Room
";
        let p1_parsed = parse_paste(paste, &fmt).unwrap();
        let p2_parsed = parse_paste(paste, &fmt).unwrap();
        let p1_sets: Vec<SetConfig> = p1_parsed.iter().map(|s| s.set).collect();
        let p2_sets: Vec<SetConfig> = p2_parsed.iter().map(|s| s.set).collect();
        let ots_p1: Vec<OtsSet> = p1_parsed.iter().map(|s| s.ots_set(&fmt)).collect();
        let ots_p2: Vec<OtsSet> = p2_parsed.iter().map(|s| s.ots_set(&fmt)).collect();
        let tracker = PublicTracker::new(fmt, ots_p1.clone(), ots_p2.clone(), &p1_sets, &p2_sets);
        let mut core: BattleCore<PublicTracker, Gen5Lcg, NoHook> =
            BattleCore::new(fmt, &p1_sets, &p2_sets, Gen5Lcg::from_u16s([1, 2, 3, 4]), tracker);
        core.start();
        core.choose(0, "team 1234").unwrap();
        core.log.record_team_order(0, &core.state.pending_choices[0].team_order[..4]);
        core.choose(1, "team 1234").unwrap();
        core.log.record_team_order(1, &core.state.pending_choices[1].team_order[..4]);
        core.commit_choices();

        // Simulate simultaneous RequestState::Switch where foe slot 0 (Incineroar) is an alive pivot.
        core.state.request_state = RequestState::Switch;
        let foe_slot0 = core.state.sides[1].active[0] as usize;
        core.state.sides[1].pokemon[foe_slot0].switch_flag = true;
        assert!(core.state.sides[1].pokemon[foe_slot0].hp > 0);
        let own_slot0 = core.state.sides[0].active[0] as usize;
        core.state.sides[0].pokemon[own_slot0].fainted = true;
        core.state.sides[0].pokemon[own_slot0].hp = 0;

        let mut rng = Mulberry32::new(9);
        let st = build_search_state(&core, 0, &ots_p2, None, &spreads, &mut rng, &pe_dex);
        assert_eq!(st.sides[1].force_switch, [true, false]);
    }
}
