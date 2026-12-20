use crate::dex::*;
use crate::state::*;

/// One slot's action in a doubles turn or force-switch.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SlotAction {
    Pass,
    /// move_idx (0..3), target (+1/+2 = foe slot 0/1, -1/-2 = my slot 0/1, 0 = untargeted), mega, terastallize
    Move {
        move_idx: u8,
        target: i8,
        mega: bool,
        terastallize: bool,
    },
    /// bench mon index in side.mons (0..3)
    Switch(u8),
}

impl SlotAction {
    pub fn to_showdown_string(self) -> String {
        match self {
            SlotAction::Pass => "pass".to_string(),
            SlotAction::Switch(idx) => format!("switch {}", idx + 1),
            SlotAction::Move {
                move_idx,
                target,
                mega,
                terastallize,
            } => {
                let mut s = if target != 0 {
                    format!("move {} {}", move_idx + 1, target)
                } else {
                    format!("move {}", move_idx + 1)
                };
                if mega {
                    s.push_str(" mega");
                }
                if terastallize {
                    s.push_str(" terastallize");
                }
                s
            }
        }
    }

    pub fn switch_target(self) -> Option<u8> {
        match self {
            SlotAction::Switch(i) => Some(i),
            _ => None,
        }
    }

    pub fn is_mega(self) -> bool {
        matches!(self, SlotAction::Move { mega: true, .. })
    }

    pub fn is_tera(self) -> bool {
        matches!(self, SlotAction::Move { terastallize: true, .. })
    }

    pub fn compatible(a: Self, b: Self) -> bool {
        if let (Some(sa), Some(sb)) = (a.switch_target(), b.switch_target()) {
            if sa == sb {
                return false;
            }
        }
        if a.is_mega() && b.is_mega() {
            return false;
        }
        if a.is_tera() && b.is_tera() {
            return false;
        }
        true
    }
}

pub fn parse_slot_action(s: &str) -> SlotAction {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.is_empty() || parts[0] == "pass" {
        return SlotAction::Pass;
    }
    if parts[0] == "switch" {
        let idx = parts.get(1).and_then(|x| x.parse::<u8>().ok()).unwrap_or(1);
        return SlotAction::Switch(idx.saturating_sub(1));
    }
    if parts[0] == "move" {
        let m_idx = parts
            .get(1)
            .and_then(|x| x.parse::<u8>().ok())
            .unwrap_or(1)
            .saturating_sub(1);
        let mut target = 0i8;
        let mut mega = false;
        let mut terastallize = false;
        for &p in parts.iter().skip(2) {
            if p == "mega" {
                mega = true;
            } else if p == "terastallize" || p == "tera" {
                terastallize = true;
            } else if let Ok(t) = p.parse::<i8>() {
                target = t;
            }
        }
        return SlotAction::Move {
            move_idx: m_idx,
            target,
            mega,
            terastallize,
        };
    }
    SlotAction::Pass
}

const BOOST_MULT: [f32; 13] = [
    2.0 / 8.0,
    2.0 / 7.0,
    2.0 / 6.0,
    2.0 / 5.0,
    2.0 / 4.0,
    2.0 / 3.0,
    1.0,
    3.0 / 2.0,
    4.0 / 2.0,
    5.0 / 2.0,
    6.0 / 2.0,
    7.0 / 2.0,
    8.0 / 2.0,
];

#[inline]
pub fn boost_mult(b: i8) -> f32 {
    if (-6..=6).contains(&b) {
        BOOST_MULT[(b + 6) as usize]
    } else if b >= 0 {
        (2 + b as i32) as f32 / 2.0
    } else {
        2.0 / (2 - b as i32) as f32
    }
}

#[inline]
pub fn effective_speed(state: &BattleState, side_idx: usize, mon: &Mon) -> u32 {
    if mon.boosts[4] == 0
        && state.sides[side_idx].tailwind == 0
        && mon.status == STATUS_NONE
        && !matches!(mon.item, Item::ChoiceScarf | Item::IronBall)
        && (mon.volatiles & V_PROTO_SPE) == 0
        && state.weather == WEATHER_NONE
        && state.terrain != TERRAIN_ELECTRIC
        && (mon.volatiles & V_UNBURDEN) == 0
    {
        return (mon.stats[5] as u32).max(1);
    }
    let mut spe = mon.stats[5] as f32;
    if mon.boosts[4] != 0 {
        spe *= boost_mult(mon.boosts[4]);
    }
    if state.sides[side_idx].tailwind > 0 {
        spe *= 2.0;
    }
    if mon.status == STATUS_PAR {
        spe *= 0.5;
    }
    if mon.item == Item::ChoiceScarf {
        spe *= 1.5;
    } else if mon.item == Item::IronBall {
        spe *= 0.5;
    }
    if (mon.volatiles & V_PROTO_SPE) != 0 {
        spe *= 1.5;
    }
    if (mon.volatiles & V_UNBURDEN) != 0
        && mon.ability == Ability::Unburden
        && matches!(mon.item, Item::None | Item::Consumed)
    {
        spe *= 2.0;
    }
    if state.weather != WEATHER_NONE || state.terrain == TERRAIN_ELECTRIC || mon.status != STATUS_NONE {
        match mon.ability {
            Ability::SwiftSwim if state.weather == WEATHER_RAIN => spe *= 2.0,
            Ability::Chlorophyll if state.weather == WEATHER_SUN => spe *= 2.0,
            Ability::SandRush if state.weather == WEATHER_SAND => spe *= 2.0,
            Ability::SlushRush if state.weather == WEATHER_SNOW => spe *= 2.0,
            Ability::SurgeSurfer if state.terrain == TERRAIN_ELECTRIC => spe *= 2.0,
            Ability::QuickFeet if mon.status != STATUS_NONE => spe *= 1.5,
            _ => {}
        }
    }
    spe.max(1.0) as u32
}

/// Capacity of one slot's option list. A side holds at most 4 Pokémon, so the most a slot can have
/// is 4 moves x 3 targets (two foes and the ally) x 3 variants (plain, Mega, Tera) plus 2 bench
/// switches = 38; a force-switch list holds at most 4. The search's fixed scratch arrays use the same
/// bound.
pub const MAX_SLOT_OPTIONS: usize = 48;
const _: () = assert!(4 * 3 * 3 + 4 <= MAX_SLOT_OPTIONS);

/// Fixed-capacity option list, so building a search node's options does not allocate.
#[derive(Copy, Clone)]
pub struct ActList {
    n: u8,
    a: [SlotAction; MAX_SLOT_OPTIONS],
}

impl ActList {
    #[inline]
    pub fn new() -> Self {
        Self { n: 0, a: [SlotAction::Pass; MAX_SLOT_OPTIONS] }
    }
    #[inline]
    pub fn push(&mut self, x: SlotAction) {
        assert!((self.n as usize) < MAX_SLOT_OPTIONS, "slot option list overflow");
        self.a[self.n as usize] = x;
        self.n += 1;
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
    #[inline]
    pub fn as_slice(&self) -> &[SlotAction] {
        &self.a[..self.n as usize]
    }
}

pub fn slot_options(state: &BattleState, dex: &Dex, side_idx: usize) -> [Vec<SlotAction>; 2] {
    let f = slot_options_fixed(state, dex, side_idx);
    [f[0].as_slice().to_vec(), f[1].as_slice().to_vec()]
}

/// Receives one side's options as `slot_options_emit` produces them: all of slot 0's, then all of
/// slot 1's.
pub trait OptSink {
    fn push(&mut self, slot: usize, a: SlotAction);
    fn is_empty(&self, slot: usize) -> bool;
}

impl OptSink for [ActList; 2] {
    #[inline]
    fn push(&mut self, slot: usize, a: SlotAction) {
        self[slot].push(a);
    }
    #[inline]
    fn is_empty(&self, slot: usize) -> bool {
        self[slot].is_empty()
    }
}

pub fn slot_options_fixed(state: &BattleState, dex: &Dex, side_idx: usize) -> [ActList; 2] {
    let mut out = [ActList::new(), ActList::new()];
    slot_options_emit(state, dex, side_idx, &mut out);
    out
}

/// Generate one side's options straight into `out`, so the search can write them into its option
/// arena without building (and copying) two fixed 48-entry lists first.
#[inline]
pub fn slot_options_emit<S: OptSink>(state: &BattleState, dex: &Dex, side_idx: usize, out: &mut S) {
    let side = &state.sides[side_idx];
    let foe = &state.sides[1 - side_idx];

    let my_fs = state.needs_force_switch(side_idx);
    if my_fs || state.needs_force_switch(1 - side_idx) {
        // When only the opposing side has a pending force-switch, `step()` resolves that switch
        // without executing any action for this side, so this side must wait with [Pass, Pass]
        // instead of emitting ~25 ignored move/switch options that fragment the search tree.
        if !my_fs {
            out.push(0, SlotAction::Pass);
            out.push(1, SlotAction::Pass);
            return;
        }
        let (bench, bench_len) = side.bench_alive();
        let need_count = (side.force_switch[0] as usize) + (side.force_switch[1] as usize);
        let short = bench_len < need_count;
        for slot in 0..2 {
            if !side.force_switch[slot] {
                out.push(slot, SlotAction::Pass);
            } else if bench_len == 0 {
                out.push(slot, SlotAction::Pass);
            } else {
                for b in 0..bench_len {
                    out.push(slot, SlotAction::Switch(bench[b]));
                }
                if short {
                    out.push(slot, SlotAction::Pass);
                }
            }
        }
        return;
    }

    let (bench, bench_len) = side.bench_alive();

    let mut foes = [0i8; 2];
    let mut foe_n = 0usize;
    for fslot in 0..2 {
        let fi = foe.active[fslot];
        if fi >= 0 && foe.mons[fi as usize].alive() && !state.is_commanding(1 - side_idx, fslot) {
            foes[foe_n] = (fslot + 1) as i8;
            foe_n += 1;
        }
    }

    for slot in 0..2 {
        let mi = side.active[slot];
        if mi < 0 || !side.mons[mi as usize].alive() || state.is_commanding(side_idx, slot) {
            out.push(slot, SlotAction::Pass);
            continue;
        }
        let me = &side.mons[mi as usize];
        let ally_idx = side.active[1 - slot];
        let ally_alive = ally_idx >= 0 && side.mons[ally_idx as usize].alive();
        let ally_loc = -((2 - slot) as i8);
        let self_loc = -((slot + 1) as i8);
        let can_mega = dex.format.allow_mega && me.can_mega && !side.mega_used && me.mega_target > 0;
        let can_tera = dex.format.allow_tera
            && me.can_tera
            && !side.tera_used
            && !me.terastallized
            && me.tera_type != TYPE_NONE;
        if (me.volatiles & V_CHARGING) != 0 {
            // Showdown's log hides the target of a charging move, so a rebuilt battle may not know it (0).
            let aims = if me.charge_target == 0 && foe_n > 0 { foes } else { [me.charge_target, 0] };
            for &target in &aims[..if me.charge_target == 0 { foe_n.max(1) } else { 1 }] {
                out.push(slot, SlotAction::Move {
                    move_idx: me.locked_move_idx as u8,
                    target,
                    mega: false,
                    terastallize: false,
                });
            }
            continue;
        }
        let has_locked = (me.volatiles & (V_CHOICELOCK | V_ENCORE)) != 0 && me.locked_move_idx >= 0;

        for i in 0..(me.move_count as usize).min(4) {
            if me.disabled[i] || me.pp[i] == 0 {
                continue;
            }
            if has_locked && me.locked_move_idx as usize != i {
                continue;
            }
            let mv = &dex.moves[me.moves[i] as usize];
            if (me.volatiles & V_TAUNT) != 0 && mv.category == Category::Status {
                continue;
            }
            if me.item == Item::AssaultVest && mv.category == Category::Status {
                continue;
            }
            if mv.tag == MoveTag::CantUseTwice && me.last_move_idx == i as i8 {
                continue;
            }
            let mut targets = [0i8; 3];
            let mut tn = 0usize;
            match mv.target {
                TargetKind::Normal | TargetKind::AdjacentFoe | TargetKind::Any => {
                    if foe_n > 0 {
                        for k in 0..foe_n {
                            targets[tn] = foes[k];
                            tn += 1;
                        }
                    } else {
                        targets[0] = 1;
                        tn = 1;
                    }
                    if ally_alive && mv.is_ally_target_allowed {
                        targets[tn] = ally_loc;
                        tn += 1;
                    }
                }
                TargetKind::AdjacentAlly => {
                    if !ally_alive {
                        continue;
                    }
                    targets[0] = ally_loc;
                    tn = 1;
                }
                TargetKind::AdjacentAllyOrSelf => {
                    targets[0] = self_loc;
                    tn = 1;
                    if ally_alive {
                        targets[1] = ally_loc;
                        tn = 2;
                    }
                }
                _ => {
                    targets[0] = 0;
                    tn = 1;
                }
            }
            if !can_mega && !can_tera {
                for k in 0..tn {
                    out.push(slot, SlotAction::Move {
                        move_idx: i as u8,
                        target: targets[k],
                        mega: false,
                        terastallize: false,
                    });
                }
            } else {
                for k in 0..tn {
                    out.push(slot, SlotAction::Move {
                        move_idx: i as u8,
                        target: targets[k],
                        mega: false,
                        terastallize: false,
                    });
                    if can_mega {
                        out.push(slot, SlotAction::Move {
                            move_idx: i as u8,
                            target: targets[k],
                            mega: true,
                            terastallize: false,
                        });
                    }
                    if can_tera {
                        out.push(slot, SlotAction::Move {
                            move_idx: i as u8,
                            target: targets[k],
                            mega: false,
                            terastallize: true,
                        });
                    }
                }
            }
        }
        if !me.is_trapped {
            for b in 0..bench_len {
                out.push(slot, SlotAction::Switch(bench[b]));
            }
        }
        if out.is_empty(slot) {
            out.push(slot, SlotAction::Move {
                move_idx: 0,
                target: if foe_n > 0 { foes[0] } else { 1 },
                mega: false,
                terastallize: false,
            });
        }
    }
}

fn apply_boost(mon: &mut Mon, stat: usize, mut delta: i8, is_self: bool) {
    if delta == 0 || !mon.alive() {
        return;
    }
    if mon.ability == Ability::Contrary {
        delta = -delta;
    }
    if delta < 0 && !is_self {
        if mon.item == Item::ClearAmulet
            || matches!(
                mon.ability,
                Ability::ClearBody
                    | Ability::WhiteSmoke
                    | Ability::FullMetalBody
                    | Ability::MirrorArmor
            )
        {
            return;
        }
    }
    let old = mon.boosts[stat];
    mon.boosts[stat] = (old + delta).clamp(-6, 6);
    if !is_self && mon.boosts[stat] < old {
        if mon.ability == Ability::Defiant {
            mon.boosts[0] = (mon.boosts[0] + 2).min(6);
        } else if mon.ability == Ability::Competitive {
            mon.boosts[2] = (mon.boosts[2] + 2).min(6);
        }
        if mon.item == Item::WhiteHerb {
            for s in 0..6 {
                if mon.boosts[s] < 0 {
                    mon.boosts[s] = 0;
                }
            }
            mon.consume_item();
        }
    }
}

fn check_proto_quark(state: &mut BattleState, side_idx: usize, mon_idx: usize) {
    let mon = &mut state.sides[side_idx].mons[mon_idx];
    if !mon.alive() {
        return;
    }
    let active = match mon.ability {
        Ability::Protosynthesis => state.weather == WEATHER_SUN || mon.item == Item::BoosterEnergy,
        Ability::QuarkDrive => {
            state.terrain == TERRAIN_ELECTRIC || mon.item == Item::BoosterEnergy
        }
        _ => return,
    };
    if !active {
        return;
    }
    if (mon.volatiles & (V_PROTO_ATK | V_PROTO_DEF | V_PROTO_SPA | V_PROTO_SPD | V_PROTO_SPE)) != 0
    {
        return;
    }
    let weather_or_terrain = (mon.ability == Ability::Protosynthesis
        && state.weather == WEATHER_SUN)
        || (mon.ability == Ability::QuarkDrive && state.terrain == TERRAIN_ELECTRIC);
    let mut from_booster = false;
    if !weather_or_terrain && mon.item == Item::BoosterEnergy {
        mon.consume_item();
        from_booster = true;
    }
    // Highest stat among atk(1), def(2), spa(3), spd(4), spe(5)
    let mut best_i = 1usize;
    let mut best_v = mon.stats[1];
    for i in 2..=5 {
        if mon.stats[i] > best_v {
            best_v = mon.stats[i];
            best_i = i;
        }
    }
    mon.volatiles |= match best_i {
        1 => V_PROTO_ATK,
        2 => V_PROTO_DEF,
        3 => V_PROTO_SPA,
        4 => V_PROTO_SPD,
        _ => V_PROTO_SPE,
    };
    if from_booster {
        mon.volatiles |= V_PROTO_BOOSTER;
    }
}

pub fn check_field_triggers(state: &mut BattleState) {
    let weather = state.weather;
    let terrain = state.terrain;
    for s in 0..2 {
        for sl in 0..2 {
            let ai = state.sides[s].active[sl];
            if ai < 0 {
                continue;
            }
            let idx = ai as usize;
            if !state.sides[s].mons[idx].alive() {
                continue;
            }
            // Clear non-Booster Protosynthesis / Quark Drive when Sun / Electric Terrain ends or changes
            {
                let mon = &mut state.sides[s].mons[idx];
                if (mon.volatiles & V_PROTO_MASK) != 0 && (mon.volatiles & V_PROTO_BOOSTER) == 0 {
                    let keep = (mon.ability == Ability::Protosynthesis && weather == WEATHER_SUN)
                        || (mon.ability == Ability::QuarkDrive && terrain == TERRAIN_ELECTRIC);
                    if !keep {
                        mon.volatiles &= !V_PROTO_MASK;
                    }
                }
            }
            let seed_boost = match state.sides[s].mons[idx].item {
                Item::TerrainSeed(t) if t == terrain && terrain != TERRAIN_NONE => {
                    Some(if matches!(t, TERRAIN_ELECTRIC | TERRAIN_GRASSY) { 1usize } else { 3usize })
                }
                _ => None,
            };
            if let Some(stat) = seed_boost {
                state.sides[s].mons[idx].consume_item();
                apply_boost(&mut state.sides[s].mons[idx], stat, 1, true);
            }
            check_proto_quark(state, s, idx);
        }
    }
}

pub fn run_switch_in(state: &mut BattleState, dex: &Dex, side_idx: usize, mon_idx: usize) {
    // Entry hazards
    let sr = state.sides[side_idx].stealth_rock;
    let spikes = state.sides[side_idx].spikes;
    let tspikes = state.sides[side_idx].toxic_spikes;
    let web = state.sides[side_idx].sticky_web;
    if !state.sides[side_idx].mons[mon_idx].alive() {
        return;
    }
    if sr || spikes != 0 || tspikes != 0 || web {
        let gravity = state.gravity > 0;
        let mon = &mut state.sides[side_idx].mons[mon_idx];
        if mon.item != Item::HeavyDutyBoots && mon.ability != Ability::MagicGuard {
            if sr {
                let eff = TYPE_CHART[TYPE_ROCK as usize][mon.types[0] as usize]
                    * TYPE_CHART[TYPE_ROCK as usize][mon.types[1] as usize];
                let dmg = ((mon.max_hp as f32) * eff / 8.0).floor().max(1.0) as u16;
                mon.hp = mon.hp.saturating_sub(dmg);
                if mon.hp == 0 {
                    mon.fainted = true;
                    return;
                }
            }
            if mon.is_grounded(gravity) {
                if spikes > 0 {
                    let frac = match spikes {
                        1 => 1.0 / 8.0,
                        2 => 1.0 / 6.0,
                        _ => 1.0 / 4.0,
                    };
                    let dmg = ((mon.max_hp as f32) * frac).floor().max(1.0) as u16;
                    mon.hp = mon.hp.saturating_sub(dmg);
                    if mon.hp == 0 {
                        mon.fainted = true;
                        return;
                    }
                }
                if tspikes > 0 && mon.status == STATUS_NONE && !mon.has_type(TYPE_STEEL) {
                    if mon.has_type(TYPE_POISON) {
                        state.sides[side_idx].toxic_spikes = 0;
                    } else {
                        mon.status = if tspikes >= 2 { STATUS_TOX } else { STATUS_PSN };
                    }
                }
                if web {
                    apply_boost(mon, 4, -1, false);
                }
            }
        }
    }
    let ab = state.sides[side_idx].mons[mon_idx].ability;
    let item = state.sides[side_idx].mons[mon_idx].item;
    if !dex.format.is_champions {
        run_mainline_switch_in(state, dex, side_idx, mon_idx);
    }
    match ab {
        Ability::Intimidate => {
            let foe = 1 - side_idx;
            for fslot in 0..2 {
                let fi = state.sides[foe].active[fslot];
                if fi >= 0 {
                    let fm = &mut state.sides[foe].mons[fi as usize];
                    if fm.alive()
                        && !matches!(
                            fm.ability,
                            Ability::InnerFocus | Ability::Oblivious | Ability::OwnTempo | Ability::Scrappy
                        )
                    {
                        apply_boost(fm, 0, -1, false);
                    }
                }
            }
        }
        Ability::Drought | Ability::OrichalcumPulse => {
            state.weather = WEATHER_SUN;
            state.weather_turns = if item == Item::HeatRock { 8 } else { 5 };
        }
        Ability::Drizzle => {
            state.weather = WEATHER_RAIN;
            state.weather_turns = if item == Item::DampRock { 8 } else { 5 };
        }
        Ability::SandStream => {
            state.weather = WEATHER_SAND;
            state.weather_turns = if item == Item::SmoothRock { 8 } else { 5 };
        }
        Ability::SnowWarning => {
            state.weather = WEATHER_SNOW;
            state.weather_turns = if item == Item::IcyRock { 8 } else { 5 };
        }
        Ability::ElectricSurge | Ability::HadronEngine => {
            state.terrain = TERRAIN_ELECTRIC;
            state.terrain_turns = if item == Item::TerrainExtender { 8 } else { 5 };
        }
        Ability::GrassySurge => {
            state.terrain = TERRAIN_GRASSY;
            state.terrain_turns = if item == Item::TerrainExtender { 8 } else { 5 };
        }
        Ability::PsychicSurge => {
            state.terrain = TERRAIN_PSYCHIC;
            state.terrain_turns = if item == Item::TerrainExtender { 8 } else { 5 };
        }
        Ability::MistySurge => {
            state.terrain = TERRAIN_MISTY;
            state.terrain_turns = if item == Item::TerrainExtender { 8 } else { 5 };
        }
        Ability::Download => {
            let foe = 1 - side_idx;
            let mut def_sum = 0u32;
            let mut spd_sum = 0u32;
            let mut count = 0u32;
            for fslot in 0..2 {
                let fi = state.sides[foe].active[fslot];
                if fi >= 0 && state.sides[foe].mons[fi as usize].alive() {
                    let fm = &state.sides[foe].mons[fi as usize];
                    def_sum += fm.stats[2] as u32;
                    spd_sum += fm.stats[4] as u32;
                    count += 1;
                }
            }
            if count > 0 {
                let stat = if def_sum >= spd_sum { 2 } else { 0 };
                apply_boost(&mut state.sides[side_idx].mons[mon_idx], stat, 1, true);
            }
        }
        Ability::EmbodyAspectHearthflame => apply_boost(&mut state.sides[side_idx].mons[mon_idx], 0, 1, true),
        Ability::EmbodyAspectCornerstone => apply_boost(&mut state.sides[side_idx].mons[mon_idx], 1, 1, true),
        Ability::EmbodyAspectWellspring => apply_boost(&mut state.sides[side_idx].mons[mon_idx], 3, 1, true),
        Ability::EmbodyAspectTeal => apply_boost(&mut state.sides[side_idx].mons[mon_idx], 4, 1, true),
        _ => {}
    }
    if dex.format.is_champions {
        if matches!(ab, Ability::Protosynthesis | Ability::QuarkDrive) {
            check_proto_quark(state, side_idx, mon_idx);
        }
    } else {
        check_field_triggers(state);
    }
}

/// Change forme in battle. At level 50 a stat before its nature moves by exactly the difference in base
/// stats, so undo the nature, move the stat and apply the nature again.
fn change_forme(mon: &mut Mon, dex: &Dex, forme: &str) {
    let Some(&to) = dex.species_by_id.get(forme) else { return; };
    let (old, new) = (&dex.species[mon.species_id as usize], &dex.species[to as usize]);
    for i in 1..6 {
        let diff = new.base_stats[i] as i32 - old.base_stats[i] as i32;
        let pct = if mon.nature[0] == mon.nature[1] { 100 }
            else if mon.nature[0] as usize == i { 110 }
            else if mon.nature[1] as usize == i { 90 }
            else { 100 };
        let before_nature = (mon.stats[i] as i32 * 100 + pct - 1) / pct;
        mon.stats[i] = ((before_nature + diff) * pct / 100).max(5) as u16;
    }
    let hp_gain = new.base_stats[0].saturating_sub(old.base_stats[0]);
    mon.max_hp += hp_gain;
    mon.hp += hp_gain;
    mon.species_id = to;
}

/// Switch-in abilities modelled in mainline Gen 9 formats only.
fn run_mainline_switch_in(state: &mut BattleState, dex: &Dex, side_idx: usize, mon_idx: usize) {
    let mon = &mut state.sides[side_idx].mons[mon_idx];
    match mon.ability {
        // Once per battle: the ability is spent, and the caller sends it as spent if it fired earlier.
        Ability::IntrepidSword => {
            mon.ability = Ability::Other;
            apply_boost(mon, 0, 1, true);
        }
        Ability::DauntlessShield => {
            mon.ability = Ability::Other;
            apply_boost(mon, 1, 1, true);
        }
        Ability::TeraShift => {
            change_forme(mon, dex, "terapagosterastal");
            mon.ability = Ability::TeraShell;
        }
        Ability::Hospitality => {
            for slot in 0..2 {
                let i = state.sides[side_idx].active[slot];
                if i >= 0 && i as usize != mon_idx && state.sides[side_idx].mons[i as usize].alive() {
                    let ally = &mut state.sides[side_idx].mons[i as usize];
                    ally.hp = (ally.hp + (ally.max_hp / 4).max(1)).min(ally.max_hp);
                }
            }
        }
        _ => {}
    }
    start_commander(state, dex, side_idx);
}

/// Commander: Tatsugiri beside Dondozo climbs into its mouth and raises all its stats by 2.
fn start_commander(state: &mut BattleState, dex: &Dex, side_idx: usize) {
    let side = &mut state.sides[side_idx];
    for slot in 0..2 {
        let (t, d) = (side.active[slot], side.active[1 - slot]);
        if t < 0 || d < 0 || side.mons[t as usize].ability != Ability::Commander {
            continue;
        }
        let (t, d) = (t as usize, d as usize);
        if !side.mons[t].alive()
            || !side.mons[d].alive()
            || (side.mons[t].volatiles & V_COMMANDING) != 0
            || dex.species[side.mons[d].species_id as usize].id != "dondozo"
        {
            continue;
        }
        side.mons[t].volatiles |= V_COMMANDING;
        side.mons[d].is_trapped = true;
        for stat in 0..5 {
            apply_boost(&mut side.mons[d], stat, 2, true);
        }
    }
}

/// Whether a foe's Unnerve keeps this side from eating berries.
fn unnerved(state: &BattleState, side_idx: usize) -> bool {
    let foe = &state.sides[1 - side_idx];
    foe.active.iter().any(|&i| {
        i >= 0
            && foe.mons[i as usize].alive()
            && matches!(foe.mons[i as usize].ability, Ability::Unnerve | Ability::AsOneGlastrier | Ability::AsOneSpectrier)
    })
}

fn fallen_count(state: &BattleState) -> u8 {
    state.sides.iter().map(|sd| sd.mons[..sd.mon_count as usize].iter().filter(|m| !m.alive()).count() as u8).sum()
}

/// Soul-Heart: +1 Special Attack for every Pokémon that fainted, from any cause, since `fallen` was counted.
fn award_soul_heart(state: &mut BattleState, dex: &Dex, fallen: &mut u8) {
    if dex.format.is_champions {
        return;
    }
    let now = fallen_count(state);
    if now > *fallen {
        for sd in state.sides.iter_mut() {
            for slot in 0..2 {
                let i = sd.active[slot];
                if i >= 0 && sd.mons[i as usize].alive() && sd.mons[i as usize].ability == Ability::SoulHeart {
                    apply_boost(&mut sd.mons[i as usize], 2, (now - *fallen) as i8, true);
                }
            }
        }
        *fallen = now;
    }
}

/// The target a move has for this user. Two moves can widen to both foes in mainline formats: Tera
/// Starstorm from Terapagos' Stellar Form, and Expanding Force from a grounded user in Psychic Terrain.
#[inline]
fn move_target(state: &BattleState, dex: &Dex, atk: &Mon, mv: &MoveData) -> TargetKind {
    let wide = match mv.tag {
        MoveTag::TeraStarstorm => is_stellar_terapagos(dex, atk),
        MoveTag::ExpandingForce => {
            !dex.format.is_champions && state.terrain == TERRAIN_PSYCHIC && atk.is_grounded(state.gravity > 0)
        }
        _ => false,
    };
    if wide { TargetKind::AllAdjacentFoes } else { mv.target }
}

fn is_stellar_terapagos(dex: &Dex, mon: &Mon) -> bool {
    mon.terastallized && mon.tera_type == TYPE_STELLAR && dex.species[mon.species_id as usize].id == "terapagosstellar"
}

fn run_mega(state: &mut BattleState, dex: &Dex, side_idx: usize, slot: usize) {
    if !dex.format.allow_mega {
        return;
    }
    let mi = state.sides[side_idx].active[slot];
    if mi < 0 || state.sides[side_idx].mega_used {
        return;
    }
    let mon = &mut state.sides[side_idx].mons[mi as usize];
    if !mon.alive() || !mon.can_mega || mon.mega_target == 0 {
        return;
    }
    let old_sp = &dex.species[mon.species_id as usize];
    let new_sp = &dex.species[mon.mega_target as usize];
    // Rescale non-HP stats proportionally to base stat change (accurate to ~1 point without storing EVs/nature).
    for i in 1..6 {
        let old_b = old_sp.base_stats[i].max(1) as f32;
        let new_b = new_sp.base_stats[i].max(1) as f32;
        let diff = (new_b - old_b) as i32;
        mon.stats[i] = (mon.stats[i] as i32 + diff).max(5) as u16;
    }
    mon.species_id = mon.mega_target;
    mon.types = new_sp.types;
    mon.base_types = new_sp.types;
    mon.ability = new_sp.primary_ability;
    mon.can_mega = false;
    state.sides[side_idx].mega_used = true;
    run_switch_in(state, dex, side_idx, mi as usize);
}

pub fn run_tera(state: &mut BattleState, dex: &Dex, side_idx: usize, slot: usize) {
    if !dex.format.allow_tera || state.sides[side_idx].tera_used {
        return;
    }
    let mi = state.sides[side_idx].active[slot];
    if mi < 0 {
        return;
    }
    let idx = mi as usize;
    let mon = &mut state.sides[side_idx].mons[idx];
    if !mon.alive() || !mon.can_tera || mon.terastallized || mon.tera_type == TYPE_NONE {
        return;
    }
    mon.terastallized = true;
    mon.can_tera = false;
    // Defensive type override: non-Stellar Tera replaces defensive types; Stellar keeps base_types.
    if mon.tera_type != TYPE_STELLAR {
        mon.types = [mon.tera_type, TYPE_NONE];
    }
    // Ogerpon Embody Aspect boosts on Terastallization
    let sp_id = dex.species[mon.species_id as usize].id.as_str();
    match sp_id {
        "ogerponhearthflame" => {
            mon.ability = Ability::EmbodyAspectHearthflame;
            apply_boost(mon, 0, 1, true);
        }
        "ogerponwellspring" => {
            mon.ability = Ability::EmbodyAspectWellspring;
            apply_boost(mon, 3, 1, true);
        }
        "ogerponcornerstone" => {
            mon.ability = Ability::EmbodyAspectCornerstone;
            apply_boost(mon, 1, 1, true);
        }
        "ogerpon" => {
            mon.ability = Ability::EmbodyAspectTeal;
            apply_boost(mon, 4, 1, true);
        }
        "terapagosterastal" if mon.tera_type == TYPE_STELLAR => {
            // Teraform Zero clears weather and terrain.
            change_forme(mon, dex, "terapagosstellar");
            mon.ability = Ability::Other;
            state.weather = WEATHER_NONE;
            state.weather_turns = 0;
            state.terrain = TERRAIN_NONE;
            state.terrain_turns = 0;
            check_field_triggers(state);
        }
        _ => {}
    }
    state.sides[side_idx].tera_used = true;
    for i in 0..state.sides[side_idx].mon_count as usize {
        state.sides[side_idx].mons[i].can_tera = false;
    }
}

fn do_switch(state: &mut BattleState, dex: &Dex, side_idx: usize, slot: usize, target_idx: u8) {
    let t = target_idx as usize;
    if t >= state.sides[side_idx].mon_count as usize
        || !state.sides[side_idx].mons[t].alive()
        || state.sides[side_idx].is_active_idx(t)
    {
        return;
    }
    let old = state.sides[side_idx].active[slot];
    if old >= 0 {
        let om = &mut state.sides[side_idx].mons[old as usize];
        om.clear_on_switch_out();
        if om.ability == Ability::ZeroToHero && om.alive() && dex.species[om.species_id as usize].id == "palafin" {
            change_forme(om, dex, "palafinhero");
        }
    }
    // Mirror Showdown's in-place pokemon array swap so active Pokémon stay at indices 0 and 1,
    // and bench Pokémon are always at indices 2 and 3 (matching Showdown's 'switch 3' / 'switch 4').
    if t != slot && slot < state.sides[side_idx].mon_count as usize {
        state.sides[side_idx].mons.swap(slot, t);
        if state.sides[side_idx].active[1 - slot] == slot as i8 {
            state.sides[side_idx].active[1 - slot] = t as i8;
        }
        state.sides[side_idx].active[slot] = slot as i8;
        state.sides[side_idx].force_switch[slot] = false;
        run_switch_in(state, dex, side_idx, slot);
    } else {
        state.sides[side_idx].active[slot] = t as i8;
        state.sides[side_idx].force_switch[slot] = false;
        run_switch_in(state, dex, side_idx, t);
    }
}

/// Switch out after U-turn, Parting Shot and the like. The replacement is the bench Pokémon with the best
/// position score once it is in (Intimidate, hazards, weather); equal scores are drawn at random, so the
/// search does not value a pivot by whoever happens to stand first on the bench.
fn pivot(state: &mut BattleState, dex: &Dex, side_idx: usize, slot: usize, rng: &mut Rng) {
    let (bench, bn) = state.sides[side_idx].bench_alive();
    if bn == 0 {
        return;
    }
    if bn == 1 || dex.format.pivot_first_bench {
        do_switch(state, dex, side_idx, slot, bench[0]);
        return;
    }
    let sign = if side_idx == 0 { 1.0 } else { -1.0 };
    let mut best = *state;
    let mut best_score = f32::NEG_INFINITY;
    let mut ties = 0usize;
    for &b in &bench[..bn] {
        let mut st = *state;
        do_switch(&mut st, dex, side_idx, slot, b);
        let score = sign * crate::search::evaluate_singles(&st, dex);
        if score > best_score {
            (best, best_score, ties) = (st, score, 1);
        } else if score == best_score {
            ties += 1;
            if rng.gen_range(ties) == 0 {
                best = st;
            }
        }
    }
    *state = best;
}

/// Can Knock Off take this Pokémon's item?
#[inline]
fn item_removable(format: &FormatConfig, m: &Mon) -> bool {
    match m.item {
        Item::None | Item::Consumed | Item::MegaStone | Item::OgerponMask | Item::Unremovable => false,
        Item::BoosterEnergy if !format.is_champions => !matches!(m.ability, Ability::Protosynthesis | Ability::QuarkDrive),
        _ => true,
    }
}

/// The gain an absorbing ability gives from a move of its type. False if the ability does not absorb it.
fn absorb_move(m: &mut Mon, mtype: u8) -> bool {
    match (m.ability, mtype) {
        (Ability::WaterAbsorb | Ability::DrySkin, TYPE_WATER)
        | (Ability::VoltAbsorb, TYPE_ELECTRIC)
        | (Ability::EarthEater, TYPE_GROUND) => m.hp = (m.hp + (m.max_hp / 4).max(1)).min(m.max_hp),
        (Ability::StormDrain, TYPE_WATER) | (Ability::LightningRod, TYPE_ELECTRIC) => apply_boost(m, 2, 1, true),
        (Ability::MotorDrive, TYPE_ELECTRIC) => apply_boost(m, 4, 1, true),
        (Ability::SapSipper, TYPE_GRASS) => apply_boost(m, 0, 1, true),
        (Ability::WellBakedBody, TYPE_FIRE) => apply_boost(m, 1, 2, true),
        (Ability::FlashFire, TYPE_FIRE) => m.volatiles |= V_FLASH_FIRE,
        _ => return false,
    }
    true
}

/// What touching a shielded Pokémon costs the attacker.
fn contact_shield(state: &mut BattleState, dex: &Dex, side_idx: usize, a_idx: usize, shield: MoveTag, rng: &mut Rng) {
    let (ter, grav) = (state.terrain, state.gravity > 0);
    let no_berries = unnerved(state, side_idx);
    let am = &mut state.sides[side_idx].mons[a_idx];
    match shield {
        MoveTag::SpikyShield if am.ability != Ability::MagicGuard => {
            am.hp = am.hp.saturating_sub((am.max_hp / 8).max(1));
            if am.hp == 0 {
                am.fainted = true;
            } else {
                check_berries(am, no_berries);
            }
        }
        MoveTag::BanefulBunker => { try_inflict_status(ter, grav, &dex.format, am, no_berries, STATUS_PSN, rng); }
        MoveTag::BurningBulwark => { try_inflict_status(ter, grav, &dex.format, am, no_berries, STATUS_BRN, rng); }
        MoveTag::KingsShield => apply_boost(am, 0, -1, false),
        MoveTag::SilkTrap => apply_boost(am, 4, -1, false),
        MoveTag::Obstruct => apply_boost(am, 1, -2, false),
        _ => {}
    }
}

const RUIN_TABLETS: u8 = 1;
const RUIN_SWORD: u8 = 2;
const RUIN_VESSEL: u8 = 4;
const RUIN_BEADS: u8 = 8;

/// Which Ruin abilities are on the field, as a bit set, from one pass over the four active slots
/// (the damage formula asks about two of them per hit).
#[inline]
fn ruin_mask(state: &BattleState) -> u8 {
    let mut mask = 0u8;
    for s in 0..2 {
        for slot in 0..2 {
            let idx = state.sides[s].active[slot];
            if idx < 0 {
                continue;
            }
            let m = &state.sides[s].mons[idx as usize];
            let bit = match m.ability {
                Ability::TabletsOfRuin => RUIN_TABLETS,
                Ability::SwordOfRuin => RUIN_SWORD,
                Ability::VesselOfRuin => RUIN_VESSEL,
                Ability::BeadsOfRuin => RUIN_BEADS,
                _ => continue,
            };
            if m.alive() {
                mask |= bit;
            }
        }
    }
    mask
}

#[inline]
fn ally_has_ability(state: &BattleState, side_idx: usize, slot: usize, ab: Ability) -> bool {
    let idx = state.sides[side_idx].active[1 - slot];
    idx >= 0 && state.sides[side_idx].mons[idx as usize].alive() && state.sides[side_idx].mons[idx as usize].ability == ab
}

#[inline]
fn check_berries(mon: &mut Mon, unnerved: bool) {
    if unnerved || !mon.alive() {
        return;
    }
    match mon.item {
        Item::SitrusBerry if mon.hp * 2 <= mon.max_hp => {
            mon.hp = (mon.hp + (mon.max_hp / 4).max(1)).min(mon.max_hp);
            mon.consume_item();
        }
        Item::PinchBerry if mon.hp * 4 <= mon.max_hp => {
            mon.hp = (mon.hp + (mon.max_hp / 3).max(1)).min(mon.max_hp);
            mon.consume_item();
        }
        Item::LumBerry if mon.status != STATUS_NONE || (mon.volatiles & V_CONFUSION) != 0 => {
            mon.status = STATUS_NONE;
            mon.volatiles &= !V_CONFUSION;
            mon.consume_item();
        }
        _ => {}
    }
}

fn try_inflict_status(
    terrain: u8,
    gravity: bool,
    format: &FormatConfig,
    target: &mut Mon,
    unnerved: bool,
    status: u8,
    rng: &mut Rng,
) -> bool {
    if !target.alive() || status == STATUS_NONE || target.status != STATUS_NONE {
        return false;
    }
    if terrain == TERRAIN_MISTY && target.is_grounded(gravity) {
        return false;
    }
    if target.ability == Ability::PurifyingSalt
        || (format.is_champions && target.ability == Ability::GoodAsGold)
    {
        return false;
    }
    match status {
        STATUS_BRN
            if target.has_type(TYPE_FIRE)
                || matches!(target.ability, Ability::ThermalExchange | Ability::WaterBubble) =>
        {
            return false
        }
        STATUS_PAR if target.has_type(TYPE_ELECTRIC) => return false,
        STATUS_PSN | STATUS_TOX if target.has_type(TYPE_POISON) || target.has_type(TYPE_STEEL) => return false,
        STATUS_FRZ if target.has_type(TYPE_ICE) => return false,
        STATUS_SLP => {
            if terrain == TERRAIN_ELECTRIC && target.is_grounded(gravity) {
                return false;
            }
            if matches!(target.ability, Ability::VitalSpirit | Ability::Insomnia | Ability::SweetVeil) {
                return false;
            }
            // Champions: max sleep = 2 (skip 1 turn, wake on 2nd).
            // Gen 9 (Showdown data/conditions.js: random(2, 5) = 2..=4): skips 1..=3 turns because execute_move decrements before checking > 0.
            target.sleep_turns = if format.max_sleep_turns <= 2 {
                format.max_sleep_turns
            } else {
                2 + rng.gen_range(format.max_sleep_turns as usize) as u8
            };
        }
        _ => {}
    }
    target.status = status;
    check_berries(target, unnerved);
    true
}

#[inline]
fn effective_move_type(dex: &Dex, state: &BattleState, atk: &Mon, mv: &MoveData) -> u8 {
    if !mv.has_dynamic_type {
        return mv.move_type;
    }
    if mv.is_tera_blast && atk.terastallized && atk.tera_type != TYPE_NONE {
        return atk.tera_type;
    }
    if mv.is_ivy_cudgel {
        let sp = dex.species[atk.species_id as usize].id.as_str();
        if sp.starts_with("ogerponhearthflame") {
            return TYPE_FIRE;
        }
        if sp.starts_with("ogerponwellspring") {
            return TYPE_WATER;
        }
        if sp.starts_with("ogerponcornerstone") {
            return TYPE_ROCK;
        }
    }
    if atk.ability == Ability::LiquidVoice && (mv.flags & FLAG_SOUND) != 0 {
        return TYPE_WATER;
    }
    if mv.tag == MoveTag::TeraStarstorm && is_stellar_terapagos(dex, atk) {
        return TYPE_STELLAR;
    }
    if mv.tag == MoveTag::Judgment {
        return atk.base_types[0]; // Arceus takes its Plate's type
    }
    if mv.tag == MoveTag::WeatherBall && state.weather != WEATHER_NONE {
        return match state.weather {
            WEATHER_SUN => TYPE_FIRE,
            WEATHER_RAIN => TYPE_WATER,
            WEATHER_SAND => TYPE_ROCK,
            WEATHER_SNOW => TYPE_ICE,
            _ => TYPE_NORMAL,
        };
    }
    if mv.move_type == TYPE_NORMAL {
        return match atk.ability {
            Ability::Pixilate => TYPE_FAIRY,
            Ability::Aerilate => TYPE_FLYING,
            Ability::Refrigerate => TYPE_ICE,
            Ability::Galvanize => TYPE_ELECTRIC,
            _ => TYPE_NORMAL,
        };
    }
    mv.move_type
}

const DAMAGE_ROLLS: [f32; 16] = [
    85.0 / 100.0,
    86.0 / 100.0,
    87.0 / 100.0,
    88.0 / 100.0,
    89.0 / 100.0,
    90.0 / 100.0,
    91.0 / 100.0,
    92.0 / 100.0,
    93.0 / 100.0,
    94.0 / 100.0,
    95.0 / 100.0,
    96.0 / 100.0,
    97.0 / 100.0,
    98.0 / 100.0,
    99.0 / 100.0,
    1.0,
];

#[cfg(test)]
pub fn compute_damage(
    state: &BattleState,
    dex: &Dex,
    atk_side: usize,
    atk_slot: usize,
    def_side: usize,
    def_slot: usize,
    mv: &MoveData,
    spread: bool,
    rng: &mut Rng,
) -> (u16, f32, bool, u8) {
    let di = state.sides[def_side].active[def_slot] as usize;
    let full = state.sides[def_side].mons[di].hp == state.sides[def_side].mons[di].max_hp;
    compute_hit_damage(state, dex, atk_side, atk_slot, def_side, def_slot, mv, spread, 0, full, rng)
}

/// Damage of hit number `hit` (from 0) of a move; `target_was_full` is the target's health before its first hit.
#[allow(clippy::too_many_arguments)]
fn compute_hit_damage(
    state: &BattleState,
    dex: &Dex,
    atk_side: usize,
    atk_slot: usize,
    def_side: usize,
    def_slot: usize,
    mv: &MoveData,
    spread: bool,
    hit: u8,
    target_was_full: bool,
    rng: &mut Rng,
) -> (u16, f32, bool, u8) {
    let ai = state.sides[atk_side].active[atk_slot] as usize;
    let di = state.sides[def_side].active[def_slot] as usize;
    let atk = &state.sides[atk_side].mons[ai];
    let def = &state.sides[def_side].mons[di];
    let ignore_ab = matches!(atk.ability, Ability::MoldBreaker | Ability::Teravolt | Ability::Turboblaze);

    let mut bp = mv.base_power as f32;
    let mut is_phys = mv.category == Category::Physical;
    let mtype = effective_move_type(dex, state, atk, mv);

    if mv.is_tera_blast && atk.terastallized && atk.tera_type != TYPE_NONE {
        let eff_atk = (atk.stats[1] as f32) * boost_mult(atk.boosts[0]);
        let eff_spa = (atk.stats[3] as f32) * boost_mult(atk.boosts[2]);
        is_phys = eff_atk > eff_spa;
        if atk.tera_type == TYPE_STELLAR {
            bp = 100.0;
        }
    }

    match mv.tag {
        MoveTag::WeatherBall if state.weather != WEATHER_NONE => {
            bp = 100.0;
        }
        MoveTag::LastRespects => {
            let fainted = (0..state.sides[atk_side].mon_count as usize)
                .filter(|&i| !state.sides[atk_side].mons[i].alive())
                .count();
            bp = 50.0 + 50.0 * (fainted as f32);
        }
        MoveTag::Facade if atk.status != STATUS_NONE => bp *= 2.0,
        MoveTag::Acrobatics if matches!(atk.item, Item::None | Item::Consumed) => bp *= 2.0,
        MoveTag::KnockOff if item_removable(&dex.format, def) => bp *= 1.5,
        MoveTag::SolarBeam | MoveTag::SolarBlade
            if !dex.format.is_champions && !matches!(state.weather, WEATHER_NONE | WEATHER_SUN) => bp *= 0.5,
        MoveTag::ExpandingForce if state.terrain == TERRAIN_PSYCHIC && atk.is_grounded(state.gravity > 0) => bp *= 1.5,
        MoveTag::LowKick | MoveTag::GrassKnot => {
            let w = dex.species[def.species_id as usize].weight_hg;
            bp = if w < 100 { 20.0 }
                else if w < 250 { 40.0 }
                else if w < 500 { 60.0 }
                else if w < 1000 { 80.0 }
                else if w < 2000 { 100.0 }
                else { 120.0 };
        }
        MoveTag::HpScaled => bp = (bp * (atk.hp as f32) / (atk.max_hp as f32)).floor().max(1.0),
        MoveTag::WeightRatio => {
            let r = dex.species[atk.species_id as usize].weight_hg / dex.species[def.species_id as usize].weight_hg.max(1);
            bp = match r {
                0 | 1 => 40.0,
                2 => 60.0,
                3 => 80.0,
                4 => 100.0,
                _ => 120.0,
            };
        }
        MoveTag::TripleAxel => bp *= (hit + 1) as f32,
        MoveTag::TeraStarstorm if mtype == TYPE_STELLAR => {
            is_phys = (atk.stats[1] as f32) * boost_mult(atk.boosts[0]) > (atk.stats[3] as f32) * boost_mult(atk.boosts[2]);
        }
        _ => {}
    }
    if mv.move_type == TYPE_NORMAL
        && !(mv.is_tera_blast && atk.terastallized)
        && !(mv.tag == MoveTag::WeatherBall && state.weather != WEATHER_NONE)
        && matches!(
            atk.ability,
            Ability::Pixilate | Ability::Aerilate | Ability::Refrigerate | Ability::Galvanize
        )
    {
        bp *= 1.2;
    }
    if bp <= 0.0 {
        bp = 80.0;
    }

    // Type immunity and abilities
    let mut eff = if mtype == TYPE_STELLAR {
        if def.terastallized { 2.0 } else { 1.0 }
    } else {
        TYPE_CHART[mtype as usize][def.types[0] as usize]
            * TYPE_CHART[mtype as usize][def.types[1] as usize]
    };
    if eff == 0.0 && matches!(atk.ability, Ability::Scrappy | Ability::MindsEye)
        && (mtype == TYPE_NORMAL || mtype == TYPE_FIGHTING)
        && def.has_type(TYPE_GHOST)
    {
        eff = 1.0;
        if !dex.format.is_champions {
            // Only the Ghost immunity goes; the other type still counts (Steel Gholdengo resists Blood Moon).
            for t in def.types {
                if t != TYPE_GHOST {
                    eff *= TYPE_CHART[mtype as usize][t as usize];
                }
            }
        }
    }
    if !ignore_ab {
        match def.ability {
            Ability::Levitate if mtype == TYPE_GROUND && state.gravity == 0 && def.item != Item::IronBall => return (0, 0.0, false, mtype),
            Ability::FlashFire | Ability::WellBakedBody if mtype == TYPE_FIRE => return (0, 0.0, false, mtype),
            Ability::WaterAbsorb | Ability::StormDrain | Ability::DrySkin if mtype == TYPE_WATER => return (0, 0.0, false, mtype),
            Ability::VoltAbsorb | Ability::LightningRod | Ability::MotorDrive if mtype == TYPE_ELECTRIC => return (0, 0.0, false, mtype),
            Ability::SapSipper if mtype == TYPE_GRASS => return (0, 0.0, false, mtype),
            Ability::EarthEater if mtype == TYPE_GROUND => return (0, 0.0, false, mtype),
            _ => {}
        }
    }
    if mv.tag == MoveTag::FreezeDry {
        // Super effective on Water: turn each Water type's 0.5 into 2.
        for k in 0..2 {
            if def.types[k] == TYPE_WATER && (k == 0 || def.types[0] != TYPE_WATER) {
                eff *= 4.0;
            }
        }
    }
    if eff == 0.0 {
        return (0, 0.0, false, mtype);
    }
    match mv.tag {
        MoveTag::HalveHp => return ((def.hp / 2).max(1), 1.0, false, mtype),
        MoveTag::LevelDamage => return (50, 1.0, false, mtype),
        _ => {}
    }
    if def.ability == Ability::TeraShell && !ignore_ab && target_was_full && eff >= 1.0 {
        eff = 0.5;
    }

    // Crit check (Gen 9 / Champions: 1/24 base, 1/8 +1, 1/2 +2, 100% +3)
    let crit_stage = mv.crit_ratio + if (atk.volatiles & V_FOCUS_ENERGY) != 0 { 2 } else { 0 };
    let crit = mv.will_crit
        || match crit_stage {
            0 | 1 => rng.gen_range(24) == 0,
            2 => rng.gen_range(8) == 0,
            3 => rng.gen_range(2) == 0,
            _ => true,
        };

    // Base power modifiers
    match atk.ability {
        Ability::Technician if bp <= 60.0 => bp *= 1.5,
        Ability::ToughClaws if (mv.flags & FLAG_CONTACT) != 0 => bp *= 1.3,
        Ability::StrongJaw if (mv.flags & FLAG_BITE) != 0 => bp *= 1.5,
        Ability::MegaLauncher if (mv.flags & FLAG_PULSE) != 0 => bp *= 1.5,
        Ability::Sharpness if (mv.flags & FLAG_SLICING) != 0 => bp *= 1.5,
        Ability::SheerForce if mv.secondary.is_some() => bp *= 1.3,
        Ability::Overgrow if dex.format.is_champions && mtype == TYPE_GRASS && atk.hp * 3 <= atk.max_hp => bp *= 1.5,
        Ability::Blaze if dex.format.is_champions && mtype == TYPE_FIRE && atk.hp * 3 <= atk.max_hp => bp *= 1.5,
        Ability::Torrent if dex.format.is_champions && mtype == TYPE_WATER && atk.hp * 3 <= atk.max_hp => bp *= 1.5,
        Ability::Swarm if dex.format.is_champions && mtype == TYPE_BUG && atk.hp * 3 <= atk.max_hp => bp *= 1.5,
        Ability::SupremeOverlord => {
            let fainted = (0..state.sides[atk_side].mon_count as usize)
                .filter(|&i| !state.sides[atk_side].mons[i].alive())
                .count()
                .min(5);
            bp *= 1.0 + 0.1 * (fainted as f32);
        }
        _ => {}
    }
    if (atk.volatiles & V_HELPING_HAND) != 0 { bp *= 1.5; }
    match atk.item {
        Item::OgerponMask => bp *= 1.2,
        Item::TypeBoost(t) if t == mtype => bp *= 1.2,
        Item::MuscleBand if is_phys => bp *= 1.1,
        Item::WiseGlasses if !is_phys => bp *= 1.1,
        _ => {}
    }

    // Terrain BP boost
    if state.terrain != TERRAIN_NONE {
        let gravity = state.gravity > 0;
        if atk.is_grounded(gravity) {
            match state.terrain {
                TERRAIN_ELECTRIC if mtype == TYPE_ELECTRIC => bp *= 1.3,
                TERRAIN_GRASSY if mtype == TYPE_GRASS => bp *= 1.3,
                TERRAIN_PSYCHIC if mtype == TYPE_PSYCHIC => bp *= 1.3,
                _ => {}
            }
        }
        if def.is_grounded(gravity) {
            if state.terrain == TERRAIN_MISTY && mtype == TYPE_DRAGON { bp *= 0.5; }
            if state.terrain == TERRAIN_GRASSY && matches!(mv.tag, MoveTag::Earthquake | MoveTag::Bulldoze) { bp *= 0.5; }
        }
    }

    // Gen 9 Terastallization 60 BP floor for matching Tera-type single-hit non-priority moves
    if atk.terastallized
        && bp < 60.0
        && mv.priority <= 0
        && mv.max_hits <= 1
        && mv.base_power > 0
    {
        let gets_floor = if atk.tera_type == TYPE_STELLAR {
            mtype < 18 && (atk.stellar_boosted_mask & (1u32 << mtype)) == 0
        } else {
            mtype == atk.tera_type
        };
        if gets_floor {
            bp = 60.0;
        }
    }

    // Attack & Defense stats
    let off_idx = if mv.override_off_stat == 1 { 2 } else if is_phys { 1 } else { 3 };
    let def_idx = if mv.override_def_stat == 1 { 2 } else if is_phys { 2 } else { 4 };
    let mut a_stat = atk.stats[off_idx] as f32;
    let mut d_stat = def.stats[def_idx] as f32;

    let a_boost = atk.boosts[off_idx - 1];
    let d_boost = def.boosts[def_idx - 1];
    if a_boost != 0 && (def.ability != Ability::Unaware || ignore_ab) {
        let ab = if crit && a_boost < 0 { 0 } else { a_boost };
        if ab != 0 {
            a_stat *= boost_mult(ab);
        }
    }
    if d_boost != 0 && atk.ability != Ability::Unaware && !mv.ignore_defensive {
        let db = if crit && d_boost > 0 { 0 } else { d_boost };
        if db != 0 {
            d_stat *= boost_mult(db);
        }
    }

    let ruin = ruin_mask(state);
    if is_phys {
        match atk.ability {
            Ability::HugePower | Ability::PurePower => a_stat *= 2.0,
            Ability::Hustle => a_stat *= 1.5,
            Ability::Guts if atk.status != STATUS_NONE => a_stat *= 1.5,
            Ability::ToxicBoost if matches!(atk.status, STATUS_PSN | STATUS_TOX) => a_stat *= 1.5,
            Ability::OrichalcumPulse if state.weather == WEATHER_SUN => a_stat *= 1.3333,
            _ => {}
        }
        if atk.item == Item::ChoiceBand { a_stat *= 1.5; }
        if (atk.volatiles & V_PROTO_ATK) != 0 { a_stat *= 1.3; }
        if ruin != 0 {
            if (ruin & RUIN_TABLETS) != 0 && atk.ability != Ability::TabletsOfRuin { a_stat *= 0.75; }
            if (ruin & RUIN_SWORD) != 0 && def.ability != Ability::SwordOfRuin { d_stat *= 0.75; }
        }
        if def.ability == Ability::MarvelScale && def.status != STATUS_NONE && !ignore_ab { d_stat *= 1.5; }
        if state.weather == WEATHER_SNOW && def.has_type(TYPE_ICE) { d_stat *= 1.5; }
        if (def.volatiles & V_PROTO_DEF) != 0 { d_stat *= 1.3; }
    } else {
        if atk.ability == Ability::HadronEngine && state.terrain == TERRAIN_ELECTRIC { a_stat *= 1.3333; }
        if atk.item == Item::ChoiceSpecs { a_stat *= 1.5; }
        if (atk.volatiles & V_PROTO_SPA) != 0 { a_stat *= 1.3; }
        if ruin != 0 {
            if (ruin & RUIN_VESSEL) != 0 && atk.ability != Ability::VesselOfRuin { a_stat *= 0.75; }
            if (ruin & RUIN_BEADS) != 0 && def.ability != Ability::BeadsOfRuin { d_stat *= 0.75; }
        }
        if def.item == Item::AssaultVest { d_stat *= 1.5; }
        if state.weather == WEATHER_SAND && def.has_type(TYPE_ROCK) { d_stat *= 1.5; }
        if (def.volatiles & V_PROTO_SPD) != 0 { d_stat *= 1.3; }
    }
    if !dex.format.is_champions {
        // Showdown onModifyAtk / onModifySpA abilities (applied to attacking stat after Tera 60 BP floor)
        match atk.ability {
            Ability::Overgrow if mtype == TYPE_GRASS && atk.hp * 3 <= atk.max_hp => a_stat *= 1.5,
            Ability::Blaze if mtype == TYPE_FIRE && atk.hp * 3 <= atk.max_hp => a_stat *= 1.5,
            Ability::Torrent if mtype == TYPE_WATER && atk.hp * 3 <= atk.max_hp => a_stat *= 1.5,
            Ability::Swarm if mtype == TYPE_BUG && atk.hp * 3 <= atk.max_hp => a_stat *= 1.5,
            Ability::DragonsMaw if mtype == TYPE_DRAGON => a_stat *= 1.5,
            Ability::Transistor if mtype == TYPE_ELECTRIC => a_stat *= 1.3,
            Ability::RockyPayload if mtype == TYPE_ROCK => a_stat *= 1.5,
            Ability::Steelworker if mtype == TYPE_STEEL => a_stat *= 1.5,
            Ability::WaterBubble if mtype == TYPE_WATER => a_stat *= 2.0,
            Ability::FlashFire if mtype == TYPE_FIRE && (atk.volatiles & V_FLASH_FIRE) != 0 => a_stat *= 1.5,
            _ => {}
        }
    }
    if def.item == Item::Eviolite { d_stat *= 1.5; }
    if !ignore_ab {
        match def.ability {
            Ability::ThickFat if mtype == TYPE_FIRE || mtype == TYPE_ICE => a_stat *= 0.5,
            Ability::WaterBubble if mtype == TYPE_FIRE => a_stat *= 0.5,
            Ability::PurifyingSalt if mtype == TYPE_GHOST => a_stat *= 0.5,
            _ => {}
        }
    }

    let mut dmg = ((22.0 * bp * a_stat / d_stat.max(1.0)) / 50.0).floor() + 2.0;
    if spread { dmg *= 0.75; }
    // Weather
    if state.weather != WEATHER_NONE {
        match state.weather {
            WEATHER_SUN => {
                if mtype == TYPE_FIRE || mv.tag == MoveTag::HydroSteam { dmg *= 1.5; }
                else if mtype == TYPE_WATER { dmg *= 0.5; }
            }
            WEATHER_RAIN => {
                if mtype == TYPE_WATER { dmg *= 1.5; }
                else if mtype == TYPE_FIRE { dmg *= 0.5; }
            }
            _ => {}
        }
    }
    if crit { dmg *= 1.5; }
    let roll = DAMAGE_ROLLS[rng.gen_range(16)];
    dmg *= roll;
    // STAB (including Gen 9 Terastallization 2.0x / 1.5x and Stellar 2.0x / 1.2x once per type)
    if !atk.terastallized {
        if atk.has_type(mtype) {
            dmg *= if atk.ability == Ability::Adaptability { 2.0 } else { 1.5 };
        }
    } else if atk.tera_type == TYPE_STELLAR {
        let orig = atk.has_base_type(mtype);
        if mtype == TYPE_STELLAR {
            dmg *= 1.2;
        } else if mtype < 18 && (atk.stellar_boosted_mask & (1u32 << mtype)) == 0 {
            dmg *= if orig { 2.0 } else { 4915.0 / 4096.0 };
        } else if orig {
            dmg *= 1.5;
        }
    } else {
        let orig = atk.has_base_type(mtype);
        let is_tera = atk.tera_type == mtype;
        if is_tera && orig {
            dmg *= if atk.ability == Ability::Adaptability { 2.25 } else { 2.0 };
        } else if is_tera {
            dmg *= if atk.ability == Ability::Adaptability { 2.0 } else { 1.5 };
        } else if orig {
            dmg *= 1.5;
        }
    }
    dmg *= eff;
    if is_phys && atk.status == STATUS_BRN && atk.ability != Ability::Guts && mv.tag != MoveTag::Facade {
        dmg *= 0.5;
    }
    // Doubles screens (2/3)
    if !crit {
        let ds = &state.sides[def_side];
        if (is_phys && (ds.reflect > 0 || ds.aurora_veil > 0))
            || (!is_phys && (ds.light_screen > 0 || ds.aurora_veil > 0))
        {
            dmg *= 2.0 / 3.0;
        }
    }
    match atk.item {
        Item::LifeOrb => dmg *= 1.3,
        Item::ExpertBelt if eff > 1.0 => dmg *= 1.2,
        _ => {}
    }
    if mv.tag == MoveTag::SuperEffectiveBoost && eff > 1.0 {
        dmg *= 5461.0 / 4096.0;
    }
    if def.ability == Ability::PrismArmor && eff > 1.0 {
        dmg *= 0.75; // not ignored by Mold Breaker
    }
    if !ignore_ab {
        match def.ability {
            Ability::Multiscale | Ability::ShadowShield if def.hp == def.max_hp => dmg *= 0.5,
            Ability::Filter | Ability::SolidRock if eff > 1.0 => dmg *= 0.75,
            _ => {}
        }
    }
    if ally_has_ability(state, def_side, def_slot, Ability::FriendGuard) {
        dmg *= 0.75;
    }
    let hits_sub = (def.volatiles & V_SUBSTITUTE) != 0 && (mv.flags & (FLAG_SOUND | FLAG_BYPASS_SUB)) == 0;
    if !hits_sub {
        let resist_proc = match def.item {
            Item::ResistBerry(t) => t == mtype && eff > 1.0 && !unnerved(state, def_side),
            Item::ChilanBerry => mtype == TYPE_NORMAL && !unnerved(state, def_side),
            _ => false,
        };
        if resist_proc {
            dmg *= 0.5;
        }
    }
    (dmg.floor().max(1.0) as u16, eff, crit, mtype)
}

fn resolve_targets(
    state: &BattleState,
    dex: &Dex,
    atk_side: usize,
    atk_slot: usize,
    mv: &MoveData,
    raw_target: i8,
    rng: &mut Rng,
) -> ([(usize, usize); 4], usize) {
    let foe = 1 - atk_side;
    let mut out = [(0usize, 0usize); 4];
    let mut n = 0usize;
    let push_alive = |s: usize, sl: usize, include_commanding: bool, out: &mut [(usize, usize); 4], n: &mut usize| {
        let idx = state.sides[s].active[sl];
        if idx >= 0
            && state.sides[s].mons[idx as usize].alive()
            && (include_commanding || !state.is_commanding(s, sl))
        {
            out[*n] = (s, sl);
            *n += 1;
        }
    };
    let spread_counts_commanding = !dex.format.is_champions;
    match move_target(state, dex, &state.sides[atk_side].mons[state.sides[atk_side].active[atk_slot] as usize], mv) {
        TargetKind::AllAdjacentFoes => {
            push_alive(foe, 0, spread_counts_commanding, &mut out, &mut n);
            push_alive(foe, 1, spread_counts_commanding, &mut out, &mut n);
        }
        TargetKind::AllAdjacent => {
            push_alive(atk_side, 1 - atk_slot, spread_counts_commanding, &mut out, &mut n);
            push_alive(foe, 0, spread_counts_commanding, &mut out, &mut n);
            push_alive(foe, 1, spread_counts_commanding, &mut out, &mut n);
        }
        TargetKind::SelfTarget | TargetKind::AllySide | TargetKind::All => {
            out[0] = (atk_side, atk_slot);
            n = 1;
        }
        TargetKind::FoeSide => {
            out[0] = (foe, 0);
            n = 1;
        }
        TargetKind::AdjacentAlly => {
            push_alive(atk_side, 1 - atk_slot, false, &mut out, &mut n);
        }
        TargetKind::AdjacentAllyOrSelf => {
            let sl = if raw_target < 0 {
                ((-raw_target) as usize).saturating_sub(1).min(1)
            } else {
                atk_slot
            };
            push_alive(atk_side, sl, false, &mut out, &mut n);
        }
        TargetKind::RandomNormal => {
            let mut cands = [(0usize, 0usize); 2];
            let mut cn = 0;
            for sl in 0..2 {
                let idx = state.sides[foe].active[sl];
                if idx >= 0 && state.sides[foe].mons[idx as usize].alive() {
                    cands[cn] = (foe, sl);
                    cn += 1;
                }
            }
            if cn > 0 {
                out[0] = cands[rng.gen_range(cn)];
                n = 1;
            }
        }
        _ => {
            // Single target (foe or ally)
            if raw_target < 0 {
                let sl = ((-raw_target) as usize).saturating_sub(1).min(1);
                push_alive(atk_side, sl, false, &mut out, &mut n);
            } else {
                // Check Follow Me / Rage Powder / Lightning Rod / Storm Drain redirection on foe side
                let mut redirected = None;
                let atk_mon = &state.sides[atk_side].mons[state.sides[atk_side].active[atk_slot] as usize];
                for fsl in 0..2 {
                    let fi = state.sides[foe].active[fsl];
                    if fi < 0 || !state.sides[foe].mons[fi as usize].alive() {
                        continue;
                    }
                    let fm = &state.sides[foe].mons[fi as usize];
                    let hit_redir = (fm.volatiles & V_FOLLOW_ME) != 0
                        || ((fm.volatiles & V_RAGE_POWDER) != 0
                            && !atk_mon.has_type(TYPE_GRASS)
                            && atk_mon.item != Item::SafetyGoggles)
                        || (fm.ability == Ability::LightningRod
                            && effective_move_type(dex, state, atk_mon, mv) == TYPE_ELECTRIC)
                        || (fm.ability == Ability::StormDrain
                            && effective_move_type(dex, state, atk_mon, mv) == TYPE_WATER);
                    if hit_redir {
                        redirected = Some(fsl);
                        break;
                    }
                }
                let want_slot = redirected.unwrap_or_else(|| {
                    if raw_target >= 1 {
                        (raw_target as usize - 1).min(1)
                    } else {
                        0
                    }
                });
                if state.is_commanding(foe, want_slot) {
                    return (out, 0); // aimed at Tatsugiri inside Dondozo: the move misses
                }
                push_alive(foe, want_slot, false, &mut out, &mut n);
                if n == 0 {
                    // Retarget to the other living foe if chosen target fainted earlier this turn
                    push_alive(foe, 1 - want_slot, false, &mut out, &mut n);
                }
            }
        }
    }
    (out, n)
}

#[allow(clippy::too_many_arguments)]
fn execute_move(
    state: &mut BattleState,
    dex: &Dex,
    side_idx: usize,
    slot: usize,
    move_idx: u8,
    raw_target: i8,
    fallen: &mut u8,
    rng: &mut Rng,
) {
    let ai = state.sides[side_idx].active[slot];
    if ai < 0 {
        return;
    }
    let a_idx = ai as usize;
    if !state.sides[side_idx].mons[a_idx].alive() {
        return;
    }
    let releasing = (state.sides[side_idx].mons[a_idx].volatiles & V_CHARGING) != 0;
    if (state.sides[side_idx].mons[a_idx].volatiles & (V_WILL_ATTACK | V_WILL_PRIORITY | V_COMMANDING | V_CHARGING)) != 0 {
        // Charging ends here even if sleep, flinching or confusion then stops the release.
        state.sides[side_idx].mons[a_idx].volatiles &= !(V_WILL_ATTACK | V_WILL_PRIORITY | V_CHARGING);
        if state.is_commanding(side_idx, slot) {
            return; // a pivot mid-turn put Tatsugiri beside Dondozo: its queued move is cancelled
        }
    }

    // Status / flinch / confusion checks before moving
    {
        let m = &mut state.sides[side_idx].mons[a_idx];
        if (m.volatiles & (V_FLINCH | V_CONFUSION)) != 0 || m.status != STATUS_NONE {
            if (m.volatiles & V_FLINCH) != 0 {
                m.volatiles &= !V_FLINCH;
                m.active_move_actions = m.active_move_actions.saturating_add(1);
                return;
            }
            if m.status == STATUS_SLP {
                if m.sleep_turns > 0 {
                    m.sleep_turns -= 1;
                }
                if m.sleep_turns > 0 {
                    m.active_move_actions = m.active_move_actions.saturating_add(1);
                    return;
                } else {
                    m.status = STATUS_NONE;
                }
            } else if m.status == STATUS_FRZ {
                if rng.roll_100(dex.format.freeze_thaw_pct) {
                    m.status = STATUS_NONE;
                } else {
                    m.active_move_actions = m.active_move_actions.saturating_add(1);
                    return;
                }
            } else if m.status == STATUS_PAR {
                if rng.gen_range(dex.format.full_para_denom) == 0 {
                    m.active_move_actions = m.active_move_actions.saturating_add(1);
                    return;
                }
            }
            if (m.volatiles & V_CONFUSION) != 0 {
                if m.confuse_turns <= 1 {
                    m.volatiles &= !V_CONFUSION;
                    m.confuse_turns = 0;
                } else {
                    m.confuse_turns -= 1;
                    if rng.gen_range(3) == 0 {
                        // Self-hit
                        let dmg = ((22.0 * 40.0 * (m.stats[1] as f32) / (m.stats[2].max(1) as f32)) / 50.0 + 2.0) as u16;
                        m.hp = m.hp.saturating_sub(dmg);
                        if m.hp == 0 {
                            m.fainted = true;
                        }
                        m.active_move_actions = m.active_move_actions.saturating_add(1);
                        return;
                    }
                }
            }
        }
    }

    let m_idx = (move_idx as usize).min(3);
    let mv_id = state.sides[side_idx].mons[a_idx].moves[m_idx];
    let mv = &dex.moves[mv_id as usize];

    // Update PP, lastMove, choice lock, active_move_actions
    {
        let m = &mut state.sides[side_idx].mons[a_idx];
        if m.pp[m_idx] > 0 && !releasing {
            m.pp[m_idx] -= 1;
        }
        let first_turn = m.active_move_actions == 0;
        m.active_move_actions = m.active_move_actions.saturating_add(1);
        m.last_move_idx = m_idx as i8;
        if m.item.is_choice() {
            m.volatiles |= V_CHOICELOCK;
            m.locked_move_idx = m_idx as i8;
        }
        // Fake Out only works on first turn active
        if mv.is_fake_out && !first_turn {
            m.stall_counter = 0;
            return;
        }
        // Protect / Endure / Wide Guard / Quick Guard stall check
        if mv.is_stall_move {
            let denom = 3u32.pow(m.stall_counter.min(4) as u32) as usize;
            if m.stall_counter > 0 && rng.gen_range(denom) != 0 {
                m.stall_counter = 0;
                return;
            }
            m.stall_counter = m.stall_counter.saturating_add(1).min(4);
            if mv.is_protect {
                m.volatiles |= V_PROTECT;
            } else if mv.volatile == VOL_ENDURE {
                m.volatiles |= V_ENDURE;
            } else if mv.is_wide_guard {
                state.sides[side_idx].wide_guard = true;
            } else if mv.is_quick_guard {
                state.sides[side_idx].quick_guard = true;
            }
            return;
        } else {
            m.stall_counter = 0;
        }
    }

    // Everything from here to target resolution needs a move with a pre-target effect; a plain
    // move skips the lot (see `MoveData::has_pre_effect`).
    let atk_ab = state.sides[side_idx].mons[a_idx].ability;
    let ignore_ab = matches!(atk_ab, Ability::MoldBreaker | Ability::Teravolt | Ability::Turboblaze);
    if mv.has_pre_effect {
        // Special tactical doubles status moves
        if mv.is_follow_me {
            state.sides[side_idx].mons[a_idx].volatiles |= V_FOLLOW_ME;
            return;
        }
        if mv.is_rage_powder {
            state.sides[side_idx].mons[a_idx].volatiles |= V_RAGE_POWDER;
            return;
        }
        if mv.is_helping_hand {
            let ally = state.sides[side_idx].active[1 - slot];
            if ally >= 0 && state.sides[side_idx].mons[ally as usize].alive() {
                let m = &mut state.sides[side_idx].mons[ally as usize];
                if dex.format.is_champions || ignore_ab || m.ability != Ability::GoodAsGold {
                    m.volatiles |= V_HELPING_HAND;
                }
            }
            return;
        }

        if mv.tag == MoveTag::Haze {
            for s in 0..2 {
                for sl in 0..2 {
                    let i = state.sides[s].active[sl];
                    if i >= 0 {
                        state.sides[s].mons[i as usize].boosts = [0; 6];
                    }
                }
            }
            return;
        }

        if mv.tag == MoveTag::Howl {
            for sl in 0..2 {
                let i = state.sides[side_idx].active[sl];
                if i < 0 || state.is_commanding(side_idx, sl) {
                    continue;
                }
                let m = &mut state.sides[side_idx].mons[i as usize];
                if !dex.format.is_champions && sl != slot && !ignore_ab && m.ability == Ability::GoodAsGold {
                    continue;
                }
                apply_boost(m, 0, 1, true);
            }
            return;
        }
        if mv.tag == MoveTag::PerishSong {
            for s in 0..2 {
                for sl in 0..2 {
                    let i = state.sides[s].active[sl];
                    if i < 0 || state.is_commanding(s, sl) {
                        continue;
                    }
                    let m = &mut state.sides[s].mons[i as usize];
                    if !dex.format.is_champions
                        && (s != side_idx || sl != slot)
                        && !ignore_ab
                        && m.ability == Ability::GoodAsGold
                    {
                        continue;
                    }
                    if m.alive() && (m.volatiles & V_PERISH) == 0 {
                        m.volatiles |= V_PERISH;
                        m.perish_turns = 4; // this turn's end counts down to 3
                    }
                }
            }
            return;
        }

        // Life Dew, Lunar Blessing, Jungle Healing: a quarter of max HP for the user and its partner
        if mv.tag == MoveTag::TeamHeal {
            for sl in 0..2 {
                let i = state.sides[side_idx].active[sl];
                if i >= 0 && state.sides[side_idx].mons[i as usize].alive() && !state.is_commanding(side_idx, sl) {
                    let m = &mut state.sides[side_idx].mons[i as usize];
                    if !dex.format.is_champions && sl != slot && !ignore_ab && m.ability == Ability::GoodAsGold {
                        continue;
                    }
                    m.hp = (m.hp + (m.max_hp / 4).max(1)).min(m.max_hp);
                    if mv.id != "lifedew" {
                        m.status = STATUS_NONE;
                    }
                }
            }
            return;
        }

        // Field / side condition setters
        if mv.pseudo_weather == PW_TRICKROOM {
            state.trick_room = if state.trick_room > 0 { 0 } else { 5 };
            return;
        }
        if mv.pseudo_weather == PW_GRAVITY {
            state.gravity = 5;
            return;
        }
        if mv.weather != WEATHER_NONE {
            let item = state.sides[side_idx].mons[a_idx].item;
            state.weather = mv.weather;
            state.weather_turns = match (mv.weather, item) {
                (WEATHER_SUN, Item::HeatRock)
                | (WEATHER_RAIN, Item::DampRock)
                | (WEATHER_SAND, Item::SmoothRock)
                | (WEATHER_SNOW, Item::IcyRock) => 8,
                _ => 5,
            };
            if !dex.format.is_champions {
                check_field_triggers(state);
                if mv.self_switch {
                    award_soul_heart(state, dex, fallen);
                    pivot(state, dex, side_idx, slot, rng); // Chilly Reception
                }
            }
            return;
        }
        if mv.terrain != TERRAIN_NONE {
            let item = state.sides[side_idx].mons[a_idx].item;
            state.terrain = mv.terrain;
            state.terrain_turns = if item == Item::TerrainExtender { 8 } else { 5 };
            if !dex.format.is_champions {
                check_field_triggers(state);
            }
            return;
        }
        if mv.side_condition != SC_NONE {
            let item = state.sides[side_idx].mons[a_idx].item;
            let foe = 1 - side_idx;
            if !dex.format.is_champions
                && mv.target == TargetKind::FoeSide
                && (mv.flags & FLAG_REFLECTABLE) != 0
                && !ignore_ab
                && (0..2).any(|fsl| {
                    let fi = state.sides[foe].active[fsl];
                    fi >= 0
                        && state.sides[foe].mons[fi as usize].alive()
                        && !state.is_commanding(foe, fsl)
                        && state.sides[foe].mons[fi as usize].ability == Ability::MagicBounce
                })
            {
                return; // blocked; the bounced copy is not modelled
            }
            let clay = if item == Item::LightClay { 8 } else { 5 };
            match mv.side_condition {
                SC_REFLECT => state.sides[side_idx].reflect = clay,
                SC_LIGHTSCREEN => state.sides[side_idx].light_screen = clay,
                SC_AURORAVEIL if state.weather == WEATHER_SNOW => state.sides[side_idx].aurora_veil = clay,
                SC_TAILWIND => state.sides[side_idx].tailwind = 4,
                SC_SAFEGUARD => state.sides[side_idx].safeguard = 5,
                SC_MIST => state.sides[side_idx].mist = 5,
                SC_STEALTHROCK => state.sides[foe].stealth_rock = true,
                SC_SPIKES => state.sides[foe].spikes = (state.sides[foe].spikes + 1).min(3),
                SC_TOXICSPIKES => state.sides[foe].toxic_spikes = (state.sides[foe].toxic_spikes + 1).min(2),
                SC_STICKYWEB => state.sides[foe].sticky_web = true,
                _ => {}
            }
            return;
        }

        // Substitute
        if mv.volatile == VOL_SUBSTITUTE && mv.category == Category::Status {
            let m = &mut state.sides[side_idx].mons[a_idx];
            let cost = (m.max_hp / 4).max(1);
            if (m.volatiles & V_SUBSTITUTE) == 0 && m.hp > cost {
                m.hp -= cost;
                m.sub_hp = cost;
                m.volatiles |= V_SUBSTITUTE;
            }
            return;
        }

        // Self-heal moves (Recover, Roost, Synthesis, Moonlight, Protect-like heals)
        if mv.heal_num > 0 && mv.target == TargetKind::SelfTarget {
            let m = &mut state.sides[side_idx].mons[a_idx];
            let heal = ((m.max_hp as u32) * (mv.heal_num as u32) / (mv.heal_den as u32)).max(1) as u16;
            m.hp = (m.hp + heal).min(m.max_hp);
            return;
        }

        // Two-turn moves, unless the weather or a Power Herb makes them instant. Champions formats keep the
        // older approximation, in which a charged move never fires, so their recorded searches cannot move.
        let consume_power_herb = |m: &mut Mon| -> bool {
            let has = m.item == Item::PowerHerb;
            if has {
                m.consume_item();
            }
            has
        };
        if !dex.format.is_champions {
            let instant = match mv.tag {
                MoveTag::SolarBeam | MoveTag::SolarBlade => Some(state.weather == WEATHER_SUN),
                MoveTag::ElectroShot => Some(state.weather == WEATHER_RAIN),
                MoveTag::MeteorBeam => Some(false),
                _ => None,
            };
            if let (Some(instant), false) = (instant, releasing) {
                let m = &mut state.sides[side_idx].mons[a_idx];
                if matches!(mv.tag, MoveTag::ElectroShot | MoveTag::MeteorBeam) {
                    apply_boost(m, 2, 1, true);
                }
                if !instant && !consume_power_herb(m) {
                    m.volatiles |= V_CHARGING;
                    m.locked_move_idx = m_idx as i8;
                    m.charge_target = raw_target;
                    return;
                }
            }
        } else if matches!(mv.tag, MoveTag::SolarBeam | MoveTag::SolarBlade)
            && state.weather != WEATHER_SUN
            && state.sides[side_idx].mons[a_idx].ability != Ability::MegaSol
        {
            return;
        } else if mv.tag == MoveTag::ElectroShot && state.weather != WEATHER_RAIN {
            apply_boost(&mut state.sides[side_idx].mons[a_idx], 2, 1, true);
            return;
        }
    }

    let (targets, t_count) = resolve_targets(state, dex, side_idx, slot, mv, raw_target, rng);
    if t_count == 0 {
        return;
    }
    let tkind = move_target(state, dex, &state.sides[side_idx].mons[a_idx], mv);
    let spread = matches!(tkind, TargetKind::AllAdjacentFoes | TargetKind::AllAdjacent) && t_count > 1;
    let eff_priority = if mv.priority > 0
        || matches!(atk_ab, Ability::Prankster | Ability::Triage)
        || (!dex.format.is_champions && mv.is_grassy_glide)
    {
        mv.priority
            + if atk_ab == Ability::Prankster && mv.category == Category::Status { 1 } else { 0 }
            + if atk_ab == Ability::Triage && (mv.flags & FLAG_HEAL) != 0 { 3 } else { 0 }
            + if !dex.format.is_champions
                && mv.is_grassy_glide
                && state.terrain == TERRAIN_GRASSY
                && state.sides[side_idx].mons[a_idx].is_grounded(state.gravity > 0)
            {
                1
            } else {
                0
            }
    } else {
        mv.priority
    };

    let mut did_hit_any = false;
    let mut total_dealt = 0u32;
    let mut used_mtype = mv.move_type;

    for ti in 0..t_count {
        let (ts, tsl) = targets[ti];
        let t_idx_i8 = state.sides[ts].active[tsl];
        if t_idx_i8 < 0 {
            continue;
        }
        let t_idx = t_idx_i8 as usize;
        if !state.sides[ts].mons[t_idx].alive() {
            continue;
        }
        if !dex.format.is_champions {
            // Hidden Tatsugiri still counted toward `spread`, then dodges in the invulnerability step.
            if state.is_commanding(ts, tsl) {
                continue;
            }
            // Showdown runs Try (Sucker Punch / Thunderclap / Upper Hand) before hit steps (Protect/contact shields).
            if mv.tag == MoveTag::SuckerPunch && (state.sides[ts].mons[t_idx].volatiles & V_WILL_ATTACK) == 0 {
                continue;
            }
            if mv.tag == MoveTag::UpperHand && (state.sides[ts].mons[t_idx].volatiles & V_WILL_PRIORITY) == 0 {
                continue;
            }
        }
        let targeting_foe = ts != side_idx;

        // Priority blockers (Psychic Terrain, Quick Guard, Armor Tail / Dazzling / Queenly Majesty)
        if targeting_foe && eff_priority > 0 {
            let tm = &state.sides[ts].mons[t_idx];
            if state.sides[ts].quick_guard
                || (state.terrain == TERRAIN_PSYCHIC && tm.is_grounded(state.gravity > 0))
                || matches!(tm.ability, Ability::ArmorTail | Ability::Dazzling | Ability::QueenlyMajesty)
                || ally_has_ability(state, ts, tsl, Ability::ArmorTail)
                || ally_has_ability(state, ts, tsl, Ability::Dazzling)
                || ally_has_ability(state, ts, tsl, Ability::QueenlyMajesty)
            {
                continue;
            }
        }
        // Wide Guard blocks spread moves
        if targeting_foe
            && matches!(tkind, TargetKind::AllAdjacentFoes | TargetKind::AllAdjacent)
            && state.sides[ts].wide_guard
        {
            continue;
        }
        // Protect blocks protectable moves unless Unseen Fist + contact or breaks_protect
        let bypass_protect = mv.breaks_protect
            || (atk_ab == Ability::UnseenFist && (mv.flags & FLAG_CONTACT) != 0);
        if (mv.flags & FLAG_PROTECT) != 0
            && (state.sides[ts].mons[t_idx].volatiles & V_PROTECT) != 0
            && !bypass_protect
        {
            let tm = &state.sides[ts].mons[t_idx];
            let shield = match tm.last_move_idx {
                k if k >= 0 => dex.moves[tm.moves[k as usize] as usize].tag,
                _ => MoveTag::None,
            };
            let lets_status_through = matches!(
                shield,
                MoveTag::BurningBulwark | MoveTag::KingsShield | MoveTag::SilkTrap | MoveTag::Obstruct
            );
            if !(lets_status_through && mv.category == Category::Status) {
                if (mv.flags & FLAG_CONTACT) != 0 {
                    contact_shield(state, dex, side_idx, a_idx, shield, rng);
                }
                continue;
            }
        }
        if mv.breaks_protect {
            state.sides[ts].mons[t_idx].volatiles &= !V_PROTECT;
        }
        if !dex.format.is_champions {
            // Showdown hit-step order: TryHit (Magic Bounce, Good as Gold, absorbing abilities)
            // runs before TryImmunity (Powder, Prankster vs Dark).
            let other_target = !(ts == side_idx && t_idx == a_idx);
            if other_target && !ignore_ab {
                let t_ab = state.sides[ts].mons[t_idx].ability;
                if t_ab == Ability::MagicBounce && (mv.flags & FLAG_REFLECTABLE) != 0 {
                    continue; // blocked; the bounced copy is not modelled
                }
                if t_ab == Ability::GoodAsGold && mv.category == Category::Status {
                    continue;
                }
                let mtype = effective_move_type(dex, state, &state.sides[side_idx].mons[a_idx], mv);
                if absorb_move(&mut state.sides[ts].mons[t_idx], mtype) {
                    continue;
                }
            }
            if (mv.flags & FLAG_POWDER) != 0 {
                let tm = &state.sides[ts].mons[t_idx];
                if tm.has_type(TYPE_GRASS) || tm.item == Item::SafetyGoggles {
                    continue;
                }
            }
            if targeting_foe
                && atk_ab == Ability::Prankster
                && mv.category == Category::Status
                && state.sides[ts].mons[t_idx].has_type(TYPE_DARK)
            {
                continue;
            }
        } else {
            // Prankster vs Dark-type immunity
            if targeting_foe
                && atk_ab == Ability::Prankster
                && mv.category == Category::Status
                && state.sides[ts].mons[t_idx].has_type(TYPE_DARK)
            {
                continue;
            }
            // Powder immunity (Grass / Safety Goggles)
            if (mv.flags & FLAG_POWDER) != 0 {
                let tm = &state.sides[ts].mons[t_idx];
                if tm.has_type(TYPE_GRASS) || tm.item == Item::SafetyGoggles {
                    continue;
                }
            }
            // Good as Gold immunity to status moves
            if targeting_foe && mv.category == Category::Status && state.sides[ts].mons[t_idx].ability == Ability::GoodAsGold {
                continue;
            }
            if targeting_foe
                && mv.category == Category::Status
                && state.sides[ts].mons[t_idx].ability == Ability::MagicBounce
            {
                continue; // blocked; the bounced copy is not modelled
            }
        }
        // Accuracy check
        let sure_hit = match mv.tag {
            MoveTag::RainAccurateSunInaccurate | MoveTag::RainAccurate => state.weather == WEATHER_RAIN,
            MoveTag::SnowAccurate => state.weather == WEATHER_SNOW,
            _ => false,
        };
        let mut later_hit_accuracy = None;
        if mv.accuracy > 0 && mv.accuracy < 100 && !sure_hit {
            let mut acc = mv.accuracy as f32;
            if mv.tag == MoveTag::RainAccurateSunInaccurate && state.weather == WEATHER_SUN { acc = 50.0; }
            if state.sides[side_idx].mons[a_idx].item == Item::WideLens { acc *= 1.1; }
            if state.gravity > 0 { acc *= 5.0 / 3.0; }
            if atk_ab == Ability::Hustle && mv.category == Category::Physical { acc *= 0.8; }
            let acc = acc.min(100.0) as u8;
            if !rng.roll_100(acc) {
                continue;
            }
            if matches!(mv.tag, MoveTag::TripleAxel | MoveTag::PopulationBomb)
                && atk_ab != Ability::SkillLink
                && state.sides[side_idx].mons[a_idx].item != Item::LoadedDice
            {
                later_hit_accuracy = Some(acc);
            }
        }

        if mv.tag == MoveTag::PollenPuff && !targeting_foe {
            let m = &mut state.sides[ts].mons[t_idx];
            m.hp = (m.hp + (m.max_hp / 2).max(1)).min(m.max_hp);
            continue;
        }

        did_hit_any = true;

        if mv.category == Category::Status {
            // Status move effects
            if mv.status != STATUS_NONE {
                let (ter, grav) = (state.terrain, state.gravity > 0);
                let no_berries = unnerved(state, ts);
                try_inflict_status(ter, grav, &dex.format, &mut state.sides[ts].mons[t_idx], no_berries, mv.status, rng);
            }
            if mv.has_boosts {
                let tm = &mut state.sides[ts].mons[t_idx];
                let is_self_t = ts == side_idx && t_idx == a_idx;
                for s in 0..6 {
                    if mv.boosts.vals[s] != 0 {
                        apply_boost(tm, s, mv.boosts.vals[s], is_self_t);
                    }
                }
            }
            match mv.volatile {
                VOL_TAUNT => {
                    let tm = &mut state.sides[ts].mons[t_idx];
                    if !matches!(tm.ability, Ability::Oblivious | Ability::AromaVeil) {
                        tm.volatiles |= V_TAUNT;
                        tm.taunt_turns = 3;
                    }
                }
                VOL_ENCORE => {
                    let tm = &mut state.sides[ts].mons[t_idx];
                    if tm.last_move_idx >= 0 && tm.ability != Ability::AromaVeil {
                        tm.volatiles |= V_ENCORE;
                        tm.locked_move_idx = tm.last_move_idx;
                        tm.encore_turns = 3;
                    }
                }
                VOL_YAWN => {
                    let tm = &mut state.sides[ts].mons[t_idx];
                    if tm.status == STATUS_NONE && (tm.volatiles & V_YAWN) == 0 {
                        tm.volatiles |= V_YAWN;
                        tm.yawn_turns = 2;
                    }
                }
                VOL_LEECHSEED => {
                    let tm = &mut state.sides[ts].mons[t_idx];
                    if !tm.has_type(TYPE_GRASS) {
                        tm.volatiles |= V_LEECHSEED;
                    }
                }
                VOL_CONFUSION => {
                    let tm = &mut state.sides[ts].mons[t_idx];
                    if tm.ability != Ability::OwnTempo {
                        tm.volatiles |= V_CONFUSION;
                        tm.confuse_turns = 2 + rng.gen_range(3) as u8;
                    }
                }
                _ => {}
            }
        } else {
            // Damaging move (single or multi-hit)
            let hits = if mv.max_hits > mv.min_hits {
                if atk_ab == Ability::SkillLink {
                    mv.max_hits
                } else if state.sides[side_idx].mons[a_idx].item == Item::LoadedDice {
                    4 + rng.gen_range(2) as u8
                } else {
                    match rng.gen_range(20) {
                        0..=6 => 2,
                        7..=13 => 3,
                        14..=16 => 4,
                        _ => 5,
                    }
                }
            } else if mv.tag == MoveTag::PopulationBomb && state.sides[side_idx].mons[a_idx].item == Item::LoadedDice {
                10 - rng.gen_range(7) as u8
            } else if atk_ab == Ability::ParentalBond && !spread && mv.max_hits == 1 {
                2
            } else {
                mv.min_hits.max(1)
            };

            let mut eff_last = 1.0f32;
            let dealt_before = total_dealt;
            let mut hit_mon = false;
            let target_was_full = state.sides[ts].mons[t_idx].hp == state.sides[ts].mons[t_idx].max_hp;
            let no_berries = unnerved(state, ts);
            for h in 0..hits {
                if !state.sides[ts].mons[t_idx].alive() {
                    break;
                }
                if h > 0 && later_hit_accuracy.is_some_and(|acc| !rng.roll_100(acc)) {
                    break;
                }
                let (mut dmg, eff, _crit, mtype_used) = compute_hit_damage(state, dex, side_idx, slot, ts, tsl, mv, spread, h, target_was_full, rng);
                used_mtype = mtype_used;
                eff_last = eff;
                if dmg == 0 {
                    break;
                }
                if atk_ab == Ability::ParentalBond && h == 1 {
                    dmg = (dmg / 4).max(1);
                }
                let mut trigger_toxic_debris = false;
                let tm = &mut state.sides[ts].mons[t_idx];
                if (tm.volatiles & V_SUBSTITUTE) != 0 && (mv.flags & (FLAG_SOUND | FLAG_BYPASS_SUB)) == 0 {
                    if dmg >= tm.sub_hp {
                        tm.sub_hp = 0;
                        tm.volatiles &= !V_SUBSTITUTE;
                    } else {
                        tm.sub_hp -= dmg;
                    }
                } else {
                    hit_mon = true;
                    let resist_proc = match tm.item {
                        Item::ResistBerry(t) => t == mtype_used && eff > 1.0 && !no_berries,
                        Item::ChilanBerry => mtype_used == TYPE_NORMAL && !no_berries,
                        _ => false,
                    };
                    if resist_proc {
                        tm.consume_item();
                    }
                    let was_full = tm.hp == tm.max_hp;
                    if dmg >= tm.hp {
                        if (tm.volatiles & V_ENDURE) != 0 {
                            dmg = tm.hp - 1;
                        } else if was_full && (tm.item == Item::FocusSash || tm.ability == Ability::Sturdy) {
                            dmg = tm.hp - 1;
                            if tm.item == Item::FocusSash {
                                tm.consume_item();
                            }
                        } else {
                            dmg = tm.hp;
                        }
                    }
                    tm.hp -= dmg;
                    total_dealt += dmg as u32;
                    if mv.category == Category::Physical && tm.ability == Ability::ToxicDebris {
                        trigger_toxic_debris = true;
                    }
                    if tm.hp == 0 {
                        tm.fainted = true;
                        tm.volatiles = 0;
                    } else {
                        if tm.ability == Ability::Stamina {
                            apply_boost(tm, 1, 1, true);
                        }
                        check_berries(tm, no_berries);
                        if eff > 1.0 && tm.item == Item::WeaknessPolicy {
                            tm.consume_item();
                            apply_boost(tm, 0, 2, true);
                            apply_boost(tm, 2, 2, true);
                        }
                    }
                }
                if trigger_toxic_debris {
                    state.sides[1 - ts].toxic_spikes = (state.sides[1 - ts].toxic_spikes + 1).min(2);
                }
            }

            // Contact effects (Rocky Helmet, Rough Skin / Iron Barbs, Flame Body, Static)
            if eff_last > 0.0 && (mv.flags & FLAG_CONTACT) != 0 {
                let (t_item, t_ab) = (state.sides[ts].mons[t_idx].item, state.sides[ts].mons[t_idx].ability);
                let am = &mut state.sides[side_idx].mons[a_idx];
                if am.alive() && am.ability != Ability::MagicGuard {
                    if t_item == Item::RockyHelmet {
                        let d = (am.max_hp / 6).max(1);
                        am.hp = am.hp.saturating_sub(d);
                    }
                    if matches!(t_ab, Ability::RoughSkin | Ability::IronBarbs) {
                        let d = (am.max_hp / 8).max(1);
                        am.hp = am.hp.saturating_sub(d);
                    }
                    if am.hp == 0 { am.fainted = true; }
                }
                let (ter, grav) = (state.terrain, state.gravity > 0);
                let attacker_no_berries = unnerved(state, side_idx);
                if state.sides[side_idx].mons[a_idx].alive() && t_ab == Ability::FlameBody && rng.roll_100(30) {
                    try_inflict_status(ter, grav, &dex.format, &mut state.sides[side_idx].mons[a_idx], attacker_no_berries, STATUS_BRN, rng);
                } else if state.sides[side_idx].mons[a_idx].alive() && t_ab == Ability::Static && rng.roll_100(30) {
                    try_inflict_status(ter, grav, &dex.format, &mut state.sides[side_idx].mons[a_idx], attacker_no_berries, STATUS_PAR, rng);
                }
            }

            // Moxie on KO
            if !state.sides[ts].mons[t_idx].alive() && atk_ab == Ability::Moxie {
                apply_boost(&mut state.sides[side_idx].mons[a_idx], 0, 1, true);
            }
            if !dex.format.is_champions {
                if !state.sides[ts].mons[t_idx].alive() {
                    match atk_ab {
                        Ability::AsOneGlastrier | Ability::ChillingNeigh => apply_boost(&mut state.sides[side_idx].mons[a_idx], 0, 1, true),
                        Ability::AsOneSpectrier | Ability::GrimNeigh => apply_boost(&mut state.sides[side_idx].mons[a_idx], 2, 1, true),
                        _ => {}
                    }
                }
                if eff_last > 0.0 {
                    let attacker_alive = state.sides[side_idx].mons[a_idx].alive();
                    match mv.tag {
                        MoveTag::KnockOff if attacker_alive && total_dealt > dealt_before => {
                            let tm = &mut state.sides[ts].mons[t_idx];
                            if item_removable(&dex.format, tm) {
                                tm.consume_item();
                                tm.volatiles &= !V_CHOICELOCK;
                            }
                        }
                        MoveTag::ClearSmog if total_dealt > dealt_before => {
                            state.sides[ts].mons[t_idx].boosts = [0; 6];
                        }
                        MoveTag::IceSpinner if attacker_alive && state.terrain != TERRAIN_NONE => {
                            state.terrain = TERRAIN_NONE;
                            state.terrain_turns = 0;
                            check_field_triggers(state);
                        }
                        MoveTag::OrderUp if state.is_commanding(side_idx, 1 - slot) => {
                            let ally = state.sides[side_idx].active[1 - slot] as usize;
                            let stat = match dex.species[state.sides[side_idx].mons[ally].species_id as usize].id.as_str() {
                                "tatsugiridroopy" => 1,
                                "tatsugiristretchy" => 4,
                                _ => 0,
                            };
                            apply_boost(&mut state.sides[side_idx].mons[a_idx], stat, 1, true);
                        }
                        _ => {}
                    }
                }
            }

            // Secondary effects (suppressed by Sheer Force on user or Covert Cloak / Shield Dust on target)
            if eff_last > 0.0 && atk_ab != Ability::SheerForce {
                if let Some(sec) = mv.secondary {
                    let chance = if atk_ab == Ability::SereneGrace {
                        (sec.chance.saturating_mul(2)).min(100)
                    } else {
                        sec.chance
                    };
                    if rng.roll_100(chance) {
                        let blocked = {
                            let tm = &state.sides[ts].mons[t_idx];
                            let sub_blocked = if dex.format.is_champions {
                                (tm.volatiles & V_SUBSTITUTE) != 0
                            } else {
                                !hit_mon
                            };
                            !tm.alive()
                                || sub_blocked
                                || tm.item == Item::CovertCloak
                                || tm.ability == Ability::ShieldDust
                        };
                        if !blocked {
                            if sec.status != STATUS_NONE {
                                let (ter, grav) = (state.terrain, state.gravity > 0);
                                try_inflict_status(ter, grav, &dex.format, &mut state.sides[ts].mons[t_idx], no_berries, sec.status, rng);
                            }
                            if sec.volatile == VOL_FLINCH
                                && state.sides[ts].mons[t_idx].ability != Ability::InnerFocus
                            {
                                state.sides[ts].mons[t_idx].volatiles |= V_FLINCH;
                            } else if sec.volatile == VOL_CONFUSION
                                && state.sides[ts].mons[t_idx].ability != Ability::OwnTempo
                            {
                                state.sides[ts].mons[t_idx].volatiles |= V_CONFUSION;
                                state.sides[ts].mons[t_idx].confuse_turns = 2 + rng.gen_range(3) as u8;
                            }
                            if sec.has_boosts {
                                let tm = &mut state.sides[ts].mons[t_idx];
                                for s in 0..6 {
                                    if sec.boosts.vals[s] != 0 {
                                        apply_boost(tm, s, sec.boosts.vals[s], false);
                                    }
                                }
                            }
                        }
                        if sec.has_self_boost {
                            let am = &mut state.sides[side_idx].mons[a_idx];
                            for s in 0..6 {
                                if sec.self_boost.vals[s] != 0 {
                                    apply_boost(am, s, sec.self_boost.vals[s], true);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Drain, recoil, Life Orb, Stellar tracking, Throat Spray, self boosts, self switch
    if did_hit_any && state.sides[side_idx].mons[a_idx].alive() {
        let am = &mut state.sides[side_idx].mons[a_idx];
        if am.terastallized
            && am.tera_type == TYPE_STELLAR
            && mv.category != Category::Status
            && total_dealt > 0
            && used_mtype < 18
            && !is_stellar_terapagos(dex, am)
        {
            am.stellar_boosted_mask |= 1u32 << used_mtype;
        }
        if am.item == Item::ThroatSpray && (mv.flags & FLAG_SOUND) != 0 {
            am.consume_item();
            apply_boost(am, 2, 1, true);
        }
        if mv.has_post_effect {
            if mv.is_tera_blast && am.terastallized && am.tera_type == TYPE_STELLAR {
                apply_boost(am, 0, -1, true);
                apply_boost(am, 2, -1, true);
            }
            if mv.drain_num > 0 && total_dealt > 0 {
                let heal = ((total_dealt * mv.drain_num as u32) / mv.drain_den as u32).max(1) as u16;
                am.hp = (am.hp + heal).min(am.max_hp);
            }
            if mv.recoil_num > 0 && total_dealt > 0 && am.ability != Ability::MagicGuard {
                let rec = ((total_dealt * mv.recoil_num as u32) / mv.recoil_den as u32).max(1) as u16;
                am.hp = am.hp.saturating_sub(rec);
                if am.hp == 0 { am.fainted = true; }
            }
        }
        if am.item == Item::LifeOrb
            && am.alive()
            && mv.category != Category::Status
            && total_dealt > 0
            && am.ability != Ability::MagicGuard
            && !(am.ability == Ability::SheerForce && mv.secondary.is_some())
        {
            let lo = (am.max_hp / 10).max(1);
            am.hp = am.hp.saturating_sub(lo);
            if am.hp == 0 { am.fainted = true; }
        }
        if mv.has_post_effect && am.alive() {
            if mv.has_self_boost {
                for s in 0..6 {
                    if mv.self_boost.vals[s] != 0 {
                        apply_boost(am, s, mv.self_boost.vals[s], true);
                    }
                }
            }
            // Self-switch (U-turn, Volt Switch, Flip Turn, Parting Shot): award Soul-Heart for any KO
            // from this move before the pivot replacement enters.
            if mv.self_switch {
                award_soul_heart(state, dex, fallen);
                pivot(state, dex, side_idx, slot, rng);
            }
        }
    }
}

fn end_of_turn(state: &mut BattleState, dex: &Dex, rng: &mut Rng) {
    // Clear single-turn volatiles
    for s in 0..2 {
        state.sides[s].wide_guard = false;
        state.sides[s].quick_guard = false;
        for slot in 0..2 {
            let idx = state.sides[s].active[slot];
            if idx >= 0 {
                let m = &mut state.sides[s].mons[idx as usize];
                m.volatiles &= !(V_PROTECT | V_ENDURE | V_HELPING_HAND | V_FOLLOW_ME | V_RAGE_POWDER | V_FLINCH | V_WILL_ATTACK | V_WILL_PRIORITY);
            }
        }
    }

    // Weather countdown & Sand damage
    let gravity = state.gravity > 0;
    if state.weather == WEATHER_SAND {
        for s in 0..2 {
            for slot in 0..2 {
                let idx = state.sides[s].active[slot];
                if idx >= 0 {
                    let m = &mut state.sides[s].mons[idx as usize];
                    if m.alive()
                        && !m.has_type(TYPE_ROCK)
                        && !m.has_type(TYPE_GROUND)
                        && !m.has_type(TYPE_STEEL)
                        && m.ability != Ability::MagicGuard
                        && m.ability != Ability::SandRush
                        && m.item != Item::SafetyGoggles
                    {
                        let d = (m.max_hp / 16).max(1);
                        m.hp = m.hp.saturating_sub(d);
                        if m.hp == 0 { m.fainted = true; }
                    }
                }
            }
        }
    }
    let mut field_changed = false;
    if state.weather_turns > 0 {
        state.weather_turns -= 1;
        if state.weather_turns == 0 {
            state.weather = WEATHER_NONE;
            field_changed = true;
        }
    }
    // Grassy terrain heal & terrain countdown
    if state.terrain == TERRAIN_GRASSY {
        for s in 0..2 {
            for slot in 0..2 {
                let idx = state.sides[s].active[slot];
                if idx >= 0 {
                    let m = &mut state.sides[s].mons[idx as usize];
                    if m.alive() && m.is_grounded(gravity) {
                        m.hp = (m.hp + (m.max_hp / 16).max(1)).min(m.max_hp);
                    }
                }
            }
        }
    }
    if state.terrain_turns > 0 {
        state.terrain_turns -= 1;
        if state.terrain_turns == 0 {
            state.terrain = TERRAIN_NONE;
            field_changed = true;
        }
    }
    if field_changed && !dex.format.is_champions {
        check_field_triggers(state);
    }
    if state.trick_room > 0 { state.trick_room -= 1; }
    if state.gravity > 0 { state.gravity -= 1; }

    // Side conditions countdown
    for s in 0..2 {
        let sd = &mut state.sides[s];
        sd.reflect = sd.reflect.saturating_sub(1);
        sd.light_screen = sd.light_screen.saturating_sub(1);
        sd.aurora_veil = sd.aurora_veil.saturating_sub(1);
        sd.tailwind = sd.tailwind.saturating_sub(1);
        sd.safeguard = sd.safeguard.saturating_sub(1);
        sd.mist = sd.mist.saturating_sub(1);
    }

    // Per-active residual: Leftovers, status damage, Leech Seed, Yawn, Perish, Taunt/Encore, Speed Boost
    for s in 0..2 {
        for slot in 0..2 {
            let idx = state.sides[s].active[slot];
            if idx < 0 { continue; }
            let i = idx as usize;
            if !state.sides[s].mons[i].alive() { continue; }
            let no_berries = unnerved(state, s);
            let m = &mut state.sides[s].mons[i];
            if m.item == Item::Leftovers || (m.item == Item::BlackSludge && m.has_type(TYPE_POISON)) {
                m.hp = (m.hp + (m.max_hp / 16).max(1)).min(m.max_hp);
            }
            if m.status != STATUS_NONE && m.ability != Ability::MagicGuard {
                match m.status {
                    STATUS_BRN => {
                        let d = (m.max_hp / 16).max(1);
                        m.hp = m.hp.saturating_sub(d);
                    }
                    STATUS_PSN => {
                        if m.ability == Ability::PoisonHeal {
                            m.hp = (m.hp + (m.max_hp / 8).max(1)).min(m.max_hp);
                        } else {
                            let d = (m.max_hp / 8).max(1);
                            m.hp = m.hp.saturating_sub(d);
                        }
                    }
                    STATUS_TOX => {
                        if m.ability == Ability::PoisonHeal {
                            m.hp = (m.hp + (m.max_hp / 8).max(1)).min(m.max_hp);
                        } else {
                            m.toxic_counter = m.toxic_counter.saturating_add(1).min(15);
                            let d = ((m.max_hp as u32 * m.toxic_counter as u32) / 16).max(1) as u16;
                            m.hp = m.hp.saturating_sub(d);
                        }
                    }
                    _ => {}
                }
            }
            if m.hp == 0 {
                m.fainted = true;
                continue;
            }
            if (m.volatiles & V_YAWN) != 0 {
                if m.yawn_turns <= 1 {
                    m.volatiles &= !V_YAWN;
                    m.yawn_turns = 0;
                    if m.status == STATUS_NONE {
                        if dex.format.is_champions {
                            m.status = STATUS_SLP;
                            m.sleep_turns = 2;
                        } else {
                            try_inflict_status(state.terrain, gravity, &dex.format, m, no_berries, STATUS_SLP, rng);
                        }
                    }
                } else {
                    m.yawn_turns -= 1;
                }
            }
            if m.status == STATUS_NONE {
                if m.item == Item::FlameOrb {
                    try_inflict_status(state.terrain, gravity, &dex.format, m, no_berries, STATUS_BRN, rng);
                } else if m.item == Item::ToxicOrb {
                    try_inflict_status(state.terrain, gravity, &dex.format, m, no_berries, STATUS_TOX, rng);
                }
            }
            if (m.volatiles & (V_TAUNT | V_ENCORE | V_PERISH)) != 0 {
                if (m.volatiles & V_TAUNT) != 0 {
                    if m.taunt_turns <= 1 { m.volatiles &= !V_TAUNT; m.taunt_turns = 0; }
                    else { m.taunt_turns -= 1; }
                }
                if (m.volatiles & V_ENCORE) != 0 {
                    if m.encore_turns <= 1 { m.volatiles &= !V_ENCORE; m.encore_turns = 0; }
                    else { m.encore_turns -= 1; }
                }
                if (m.volatiles & V_PERISH) != 0 {
                    if m.perish_turns <= 1 {
                        m.hp = 0;
                        m.fainted = true;
                        continue;
                    } else {
                        m.perish_turns -= 1;
                    }
                }
            }
            if m.ability == Ability::SpeedBoost {
                apply_boost(m, 4, 1, true);
            }
            check_berries(m, no_berries);
        }
    }

    // Check which active slots need force switches
    for s in 0..2 {
        // Dondozo fainted: Tatsugiri comes back out.
        for slot in 0..2 {
            let i = state.sides[s].active[slot];
            if i >= 0 && (state.sides[s].mons[i as usize].volatiles & V_COMMANDING) != 0 && !state.is_commanding(s, slot) {
                state.sides[s].mons[i as usize].volatiles &= !V_COMMANDING;
            }
        }
        let idx0 = state.sides[s].active[0];
        let idx1 = state.sides[s].active[1];
        let dead0 = idx0 < 0 || !state.sides[s].mons[idx0 as usize].alive();
        let dead1 = idx1 < 0 || !state.sides[s].mons[idx1 as usize].alive();
        if dead0 || dead1 {
            let has_bench = state.sides[s].has_bench_alive();
            if dead0 {
                state.sides[s].active[0] = -1;
                state.sides[s].force_switch[0] = has_bench;
            } else {
                state.sides[s].force_switch[0] = false;
            }
            if dead1 {
                state.sides[s].active[1] = -1;
                state.sides[s].force_switch[1] = has_bench;
            } else {
                state.sides[s].force_switch[1] = false;
            }
        } else {
            state.sides[s].force_switch = [false, false];
        }
    }
    state.turn += 1;
}

/// Advance the battle by one decision step (either force-switch resolution or a full doubles turn).
pub fn step(state: &mut BattleState, dex: &Dex, actions: [[SlotAction; 2]; 2], rng: &mut Rng) {
    if state.terminal().is_some() {
        return;
    }
    let mut fallen = fallen_count(state);

    // Force-switch phase: execute pending switches and return cleanly to the next move turn.
    if state.needs_force_switch(0) || state.needs_force_switch(1) {
        for s in 0..2 {
            if !state.needs_force_switch(s) {
                continue;
            }
            for slot in 0..2 {
                if !state.sides[s].force_switch[slot] {
                    continue;
                }
                if let SlotAction::Switch(t) = actions[s][slot] {
                    do_switch(state, dex, s, slot, t);
                } else {
                    // Fallback: auto-fill if bench available
                    let (bench, bn) = state.sides[s].bench_alive();
                    if bn > 0 {
                        do_switch(state, dex, s, slot, bench[0]);
                    } else {
                        state.sides[s].force_switch[slot] = false;
                    }
                }
            }
        }
        award_soul_heart(state, dex, &mut fallen);
        return;
    }

    // 1. Switches execute before moves (ordered by speed, irrelevant except for weather/terrain ties)
    // 2. Mega Evolutions & Terastallizations execute before moves
    // 3. Collect all move actions and resolve in dynamic (priority, speed) order
    const DYN_GALE_WINGS: u8 = 1;
    const DYN_GRASSY_GLIDE: u8 = 2;
    let mut pending = [(0usize, 0usize, 0u8, 0i8, 0i8, 0u8); 4];
    let mut p_len = 0usize;
    let mut has_form_change = false;
    for s in 0..2 {
        for slot in 0..2 {
            match actions[s][slot] {
                SlotAction::Switch(t) => do_switch(state, dex, s, slot, t),
                SlotAction::Move { move_idx, target, mega, terastallize } => {
                    if mega || terastallize {
                        has_form_change = true;
                    }
                    pending[p_len] = (s, slot, move_idx, target, 0, 0);
                    p_len += 1;
                }
                SlotAction::Pass => {}
            }
        }
    }

    award_soul_heart(state, dex, &mut fallen);
    if has_form_change {
        for s in 0..2 {
            for slot in 0..2 {
                if let SlotAction::Move { mega, terastallize, .. } = actions[s][slot] {
                    if mega {
                        run_mega(state, dex, s, slot);
                    }
                    if terastallize {
                        run_tera(state, dex, s, slot);
                    }
                }
            }
        }
    }

    for k in 0..p_len {
        let (s, slot, mut m_idx, _, _, _) = pending[k];
        let idx = state.sides[s].active[slot] as usize;
        if idx < 4 {
            let mon = &state.sides[s].mons[idx];
            if (mon.volatiles & V_CHARGING) != 0 {
                // Showdown offers only the charged move, as 'move 1', and keeps its first target.
                m_idx = mon.locked_move_idx as u8;
                pending[k].2 = m_idx;
                if mon.charge_target != 0 {
                    pending[k].3 = mon.charge_target;
                }
            }
            let mv = &dex.moves[mon.moves[(m_idx as usize).min(3)] as usize];
            let mut base_prio = mv.priority;
            let mut dyn_flags = 0u8;
            match mon.ability {
                Ability::Prankster if mv.category == Category::Status => base_prio += 1,
                Ability::Triage if (mv.flags & FLAG_HEAL) != 0 => base_prio += 3,
                Ability::GaleWings if mv.move_type == TYPE_FLYING => dyn_flags |= DYN_GALE_WINGS,
                _ => {}
            }
            if !dex.format.is_champions && mv.is_grassy_glide {
                dyn_flags |= DYN_GRASSY_GLIDE;
            }
            pending[k].4 = base_prio;
            pending[k].5 = dyn_flags;
            if !dex.format.is_champions && mv.category != Category::Status {
                let mon = &state.sides[s].mons[idx];
                let lifted = ((dyn_flags & DYN_GALE_WINGS) != 0 && mon.hp == mon.max_hp)
                    || ((dyn_flags & DYN_GRASSY_GLIDE) != 0
                        && state.terrain == TERRAIN_GRASSY
                        && mon.is_grounded(state.gravity > 0));
                let prio = base_prio + lifted as i8;
                state.sides[s].mons[idx].volatiles |= if prio > 0 { V_WILL_ATTACK | V_WILL_PRIORITY } else { V_WILL_ATTACK };
            }
        }
    }

    let mut used = [false; 4];
    let mut remaining = p_len;
    for _ in 0..p_len {
        if remaining == 1 {
            // Only one pending move left: keep the exact RNG draw for the alive mover, skip speed/priority math.
            for k in 0..p_len {
                if used[k] {
                    continue;
                }
                let (s, slot, m_idx, target, _, _) = pending[k];
                let idx = state.sides[s].active[slot] as usize;
                if idx < 4 && state.sides[s].mons[idx].alive() {
                    let _ = rng.next_u64();
                    execute_move(state, dex, s, slot, m_idx, target, &mut fallen, rng);
                    award_soul_heart(state, dex, &mut fallen);
                    if state.terminal().is_some() {
                        return;
                    }
                }
                break;
            }
            break;
        }
        let mut best_k = None;
        let mut best_key = (i8::MIN, 0i64, 0u64);
        let tr = state.trick_room > 0;
        for k in 0..p_len {
            if used[k] {
                continue;
            }
            let (s, slot, _, _, base_prio, dyn_flags) = pending[k];
            let idx = state.sides[s].active[slot] as usize;
            if idx >= 4 || !state.sides[s].mons[idx].alive() {
                used[k] = true;
                remaining -= 1;
                continue;
            }
            let mon = &state.sides[s].mons[idx];
            let mut prio = base_prio;
            if dyn_flags != 0 {
                if (dyn_flags & DYN_GALE_WINGS) != 0 && mon.hp == mon.max_hp {
                    prio += 1;
                }
                if (dyn_flags & DYN_GRASSY_GLIDE) != 0
                    && state.terrain == TERRAIN_GRASSY
                    && mon.is_grounded(state.gravity > 0)
                {
                    prio += 1;
                }
            }
            let spe = effective_speed(state, s, mon) as i64;
            let spe_ord = if tr { -spe } else { spe };
            let tie = rng.next_u64();
            let key = (prio, spe_ord, tie);
            if best_k.is_none() || key > best_key {
                best_k = Some(k);
                best_key = key;
            }
        }
        let Some(k) = best_k else { break; };
        used[k] = true;
        remaining -= 1;
        let (s, slot, m_idx, target, _, _) = pending[k];
        execute_move(state, dex, s, slot, m_idx, target, &mut fallen, rng);
        award_soul_heart(state, dex, &mut fallen);
        if state.terminal().is_some() {
            return;
        }
    }

    // 4. End of turn residuals and force-switch flags
    end_of_turn(state, dex, rng);
    award_soul_heart(state, dex, &mut fallen);
}
