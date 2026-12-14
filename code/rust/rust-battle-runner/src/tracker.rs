//! Public battle observer implementing `showdown_core::BattleLog`.
//!
//! Tracks revealed opponent Pokémon and narrows public Speed bounds from turn move order
//! (`foul_play_doubles.cjs::View.boundSpeeds`) without retaining protocol strings in memory.

use crate::dex_util::to_id;
use crate::paste::OtsSet;
use showdown_core::dex::{
    AbilityId, BoostStat, Dex, ItemId, MoveCategory, MoveFlags, NatureId, SpeciesId, Stat,
    StatusId,
};
use showdown_core::format::{FormatConfig, SetConfig};
use showdown_core::state::{stat_modify, BattleState, NO_SLOT};
use showdown_core::BattleLog;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SpeciesSpeedBound {
    pub species: SpeciesId,
    pub min: u16,
    pub max: u16,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SpeedBoundSet {
    pub entries: [Option<SpeciesSpeedBound>; 2],
}

impl SpeedBoundSet {
    pub fn is_empty(&self) -> bool {
        self.entries
            .iter()
            .flatten()
            .all(|b| b.min == 0 && b.max >= 9999)
    }

    pub fn tighten(&mut self, species: SpeciesId, low: Option<u16>, high: Option<u16>) {
        if species.is_none() {
            return;
        }
        if let Some(existing) = self
            .entries
            .iter_mut()
            .flatten()
            .find(|b| b.species == species)
        {
            if let Some(lo) = low {
                existing.min = existing.min.max(lo);
            }
            if let Some(hi) = high {
                existing.max = existing.max.min(hi);
            }
            return;
        }
        let mut entry = SpeciesSpeedBound {
            species,
            min: 0,
            max: 9999,
        };
        if let Some(lo) = low {
            entry.min = lo;
        }
        if let Some(hi) = high {
            entry.max = hi;
        }
        if let Some(slot) = self.entries.iter_mut().find(|e| e.is_none()) {
            *slot = Some(entry);
        } else {
            self.entries[1] = Some(entry);
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct MoveOrderRec {
    side: usize,
    orig_idx: usize,
    species: SpeciesId,
    epoch: u32,
    priority: Option<i8>,
    speed_mod: Option<f64>,
    trick_room: bool,
    viewer_spe: [u16; 2],
}

#[derive(Clone, Debug)]
pub struct PublicTracker {
    format: FormatConfig,
    ots: [Vec<OtsSet>; 2],
    /// Exact original-team index in `[0..6)` for each brought slot `[0..4)` after Team Preview.
    brought_orig: [[usize; 6]; 2],
    /// Active `(side, pos)` -> original-team index in `[0..6)`.
    active_orig: [[Option<usize>; 2]; 2],
    /// Per-side active slot public Speed boost stage.
    active_boost_spe: [[i8; 2]; 2],
    /// Public per-`orig_idx` species, ability, item, and paralysis tracking (persists across switches).
    public_species: [[SpeciesId; 6]; 2],
    public_ability: [[AbilityId; 6]; 2],
    public_item: [[ItemId; 6]; 2],
    public_par: [[bool; 6]; 2],
    /// Private `(spe_ev, spe_iv, nature, level)` per side/orig for recomputing own Speed after Mega/forme change.
    own_spe_params: [[(u8, u8, NatureId, u8); 6]; 2],
    /// Original-team index -> Speed stat from owning side's perspective (exact private stat).
    own_spe: [[u16; 6]; 2],
    /// Side -> whether that original-team mon has ever been seen on the field.
    pub revealed: [[bool; 6]; 2],
    /// `speed_bounds[viewer][foe_orig_idx]` = per-species observed Speed stat bounds.
    pub speed_bounds: [[SpeedBoundSet; 6]; 2],

    weather: String,
    terrain: String,
    trick_room: bool,
    tailwind: [bool; 2],
    epoch: u32,
    spoiled: bool,
    next_move_is_bounced: bool,
    move_order: Vec<MoveOrderRec>,
}

impl PublicTracker {
    pub fn new(
        format: FormatConfig,
        ots_p1: Vec<OtsSet>,
        ots_p2: Vec<OtsSet>,
        p1_sets: &[SetConfig],
        p2_sets: &[SetConfig],
    ) -> Self {
        let brought_orig = [core::array::from_fn(|i| i); 2];
        let mut public_species = [[SpeciesId::NONE; 6]; 2];
        let mut public_ability = [[AbilityId::NONE; 6]; 2];
        let mut public_item = [[ItemId::NONE; 6]; 2];
        let mut own_spe_params = [[(0u8, 31u8, NatureId(0), 50u8); 6]; 2];
        let mut own_spe = [[0u16; 6]; 2];

        for (s, (ots_list, sets)) in [(&ots_p1, p1_sets), (&ots_p2, p2_sets)].into_iter().enumerate()
        {
            for (orig, ots) in ots_list.iter().take(6).enumerate() {
                public_species[s][orig] = ots.species;
                public_ability[s][orig] = ots.ability;
                public_item[s][orig] = ots.item;
            }
            for (orig, set) in sets.iter().take(6).enumerate() {
                let level = if format.adjust_level > 0 {
                    format.adjust_level
                } else {
                    set.level
                };
                let spe_idx = Stat::Spe as usize;
                own_spe_params[s][orig] = (set.evs[spe_idx], set.ivs[spe_idx], set.nature, level);
                if !set.species.is_none() {
                    own_spe[s][orig] = stat_modify(
                        Dex::species(set.species).base_stats[spe_idx],
                        set.evs[spe_idx],
                        set.ivs[spe_idx],
                        level,
                        set.nature,
                        spe_idx,
                        &format,
                    );
                }
            }
        }

        Self {
            format,
            ots: [ots_p1, ots_p2],
            brought_orig,
            active_orig: [[None; 2]; 2],
            active_boost_spe: [[0; 2]; 2],
            public_species,
            public_ability,
            public_item,
            public_par: [[false; 6]; 2],
            own_spe_params,
            own_spe,
            revealed: [[false; 6]; 2],
            speed_bounds: [[SpeedBoundSet::default(); 6]; 2],
            weather: String::new(),
            terrain: String::new(),
            trick_room: false,
            tailwind: [false; 2],
            epoch: 0,
            spoiled: false,
            next_move_is_bounced: false,
            move_order: Vec::with_capacity(8),
        }
    }

    fn recompute_own_spe(&mut self, side: usize, orig: usize, species: SpeciesId) {
        if side >= 2 || orig >= 6 || species.is_none() {
            return;
        }
        let (ev, iv, nat, level) = self.own_spe_params[side][orig];
        if level == 0 {
            return;
        }
        let spe_idx = Stat::Spe as usize;
        self.own_spe[side][orig] = stat_modify(
            Dex::species(species).base_stats[spe_idx],
            ev,
            iv,
            level,
            nat,
            spe_idx,
            &self.format,
        );
    }

    /// Record Team Preview order (`team_order[pos]` in original `0..6` space) before `commit_team_preview`.
    pub fn record_team_order(&mut self, side: usize, team_order: &[u8]) {
        for (new_slot, &orig) in team_order.iter().enumerate().take(6) {
            self.brought_orig[side][new_slot] = orig as usize;
        }
    }

    pub fn brought_orig_for(&self, side: usize, slot: usize) -> usize {
        self.brought_orig[side][slot.min(5)]
    }

    /// Sync exact public slots, owning side's Speed stats, and revealed bits from `BattleState`.
    /// Also initializes public field/active snapshots prior to move execution.
    pub fn sync_from_state(&mut self, st: &BattleState) {
        self.weather = to_id(st.field.weather.as_str());
        self.terrain = to_id(st.field.terrain.as_str());
        self.trick_room = st.field.is_trick_room(&self.format);
        for s in 0..2 {
            self.tailwind[s] = st
                .side_conds(s)
                .contains(showdown_core::dex::ConditionId::Tailwind);
            let sd = &st.sides[s];
            for slot in 0..sd.team_len as usize {
                let orig = self.brought_orig[s][slot.min(5)];
                if orig < 6 {
                    let mon = &sd.pokemon[slot];
                    self.own_spe[s][orig] = mon.stats[Stat::Spe as usize];
                    if self.revealed[s][orig] {
                        self.public_species[s][orig] = mon.species;
                        self.public_item[s][orig] = mon.item;
                        self.public_par[s][orig] = mon.status == StatusId::Par;
                    }
                }
            }
            for (pos, &slot) in sd.active.iter().take(2).enumerate() {
                if slot != NO_SLOT && (slot as usize) < sd.team_len as usize {
                    let orig = self.brought_orig[s][slot as usize];
                    let mon = &sd.pokemon[slot as usize];
                    self.active_orig[s][pos] = Some(orig);
                    if mon.is_active && !mon.fainted && orig < 6 {
                        self.revealed[s][orig] = true;
                        self.public_species[s][orig] = mon.species;
                        self.public_ability[s][orig] = mon.ability;
                        self.public_item[s][orig] = mon.item;
                        self.public_par[s][orig] = mon.status == StatusId::Par;
                        self.active_boost_spe[s][pos] = mon.boosts[BoostStat::Spe as usize];
                    }
                } else {
                    self.active_orig[s][pos] = None;
                }
            }
        }
    }

    fn resolve_orig_from_ident(&self, side: usize, pos: usize, species_name: &str) -> Option<usize> {
        let sp_id = Dex::species_by_name(species_name);
        if sp_id.is_none() {
            return self.active_orig[side][pos];
        }
        let sp_base = Dex::species(sp_id).base_species;
        if let Some(orig) = self.active_orig[side][pos] {
            if let Some(ots) = self.ots[side].get(orig) {
                if ots.species == sp_id
                    || (!sp_base.is_none() && Dex::species(ots.species).base_species == sp_base)
                {
                    return Some(orig);
                }
            }
        }
        // Scan all team slots for matching base species (VGC Species Clause makes this unique).
        for (orig, ots) in self.ots[side].iter().enumerate() {
            if ots.species == sp_id
                || (!sp_base.is_none() && Dex::species(ots.species).base_species == sp_base)
            {
                return Some(orig);
            }
        }
        self.active_orig[side][pos]
    }

    fn parse_ident(ident: &str) -> Option<(usize, usize, &str)> {
        let (prefix, name) = ident.split_once(": ")?;
        let bytes = prefix.as_bytes();
        if bytes.len() < 2 || bytes[0] != b'p' {
            return None;
        }
        let side = match bytes[1] {
            b'1' => 0,
            b'2' => 1,
            _ => return None,
        };
        let pos = match bytes.get(2) {
            Some(b'a') => 0,
            Some(b'b') => 1,
            _ => 0,
        };
        Some((side, pos, name.trim()))
    }

    fn parse_side(side_token: &str) -> Option<usize> {
        let b = side_token.as_bytes();
        if b.len() >= 2 && b[0] == b'p' {
            match b[1] {
                b'1' => Some(0),
                b'2' => Some(1),
                _ => None,
            }
        } else {
            None
        }
    }

    fn speed_modifier(&self, side: usize, pos: usize, orig: usize) -> Option<f64> {
        let mut m = 1.0f64;
        let b = self.active_boost_spe[side][pos];
        m *= if b >= 0 {
            (2.0 + b as f64) / 2.0
        } else {
            2.0 / (2.0 - b as f64)
        };
        if self.tailwind[side] {
            m *= 2.0;
        }
        if orig < 6 && self.public_par[side][orig] {
            m *= 0.5;
        }
        let item_id = if orig < 6 {
            self.public_item[side][orig]
        } else {
            ItemId::NONE
        };
        let item = if !item_id.is_none() {
            Dex::item(item_id).id
        } else {
            ""
        };
        if item == "choicescarf" {
            m *= 1.5;
        } else if item == "ironball" {
            m *= 0.5;
        }
        let ab_id = if orig < 6 {
            self.public_ability[side][orig]
        } else {
            AbilityId::NONE
        };
        let ab = if !ab_id.is_none() {
            Dex::ability(ab_id).id
        } else {
            ""
        };
        let w = self.weather.as_str();
        let weather_boost = match ab {
            "swiftswim" => w == "raindance",
            "chlorophyll" => w == "sunnyday",
            "sandrush" => w == "sandstorm",
            "slushrush" => w == "snowscape" || w == "snow",
            _ => false,
        };
        if weather_boost {
            m *= 2.0;
        }
        if matches!(
            ab,
            "unburden" | "quickfeet" | "surgesurfer" | "protosynthesis" | "quarkdrive" | "slowstart"
        ) {
            return None;
        }
        Some(m)
    }

    fn priority_of(&self, move_id_str: &str, side: usize, orig: usize) -> Option<i8> {
        let mid = Dex::move_by_name(move_id_str);
        if mid.is_none() {
            return None;
        }
        let mv = Dex::move_data_for_mod(mid, self.format.mod_id);
        let mut p = mv.priority;
        let ab_id = if orig < 6 {
            self.public_ability[side][orig]
        } else {
            AbilityId::NONE
        };
        let ab = if !ab_id.is_none() {
            Dex::ability(ab_id).id
        } else {
            ""
        };
        if ab == "prankster" && mv.category == MoveCategory::Status {
            p += 1;
        }
        if ab == "triage" && mv.flags.contains(MoveFlags::HEAL) {
            p += 3;
        }
        if matches!(ab, "galewings" | "stall" | "myceliummight") {
            return None;
        }
        if mv.id == "grassyglide" && self.terrain == "grassyterrain" {
            return None;
        }
        Some(p)
    }

    pub fn bound_speeds(&mut self) {
        if self.spoiled || self.move_order.len() < 2 {
            return;
        }
        for i in 0..self.move_order.len() {
            for j in (i + 1)..self.move_order.len() {
                let x = self.move_order[i];
                let y = self.move_order[j];
                if x.epoch != y.epoch
                    || x.priority.is_none()
                    || x.priority != y.priority
                    || x.side == y.side
                    || x.trick_room != y.trick_room
                {
                    continue;
                }
                let (Some(xm), Some(ym)) = (x.speed_mod, y.speed_mod) else {
                    continue;
                };
                // Compute bounds for both viewer sides cleanly.
                self.update_bound(
                    (x.side, x.viewer_spe[x.side], xm),
                    (y.orig_idx, y.species, ym),
                    x.trick_room,
                );
                self.update_bound(
                    (y.side, y.viewer_spe[y.side], ym),
                    (x.orig_idx, x.species, xm),
                    !x.trick_room,
                );
            }
        }
    }

    fn update_bound(
        &mut self,
        mine: (usize, u16, f64),
        foe: (usize, SpeciesId, f64),
        foe_faster: bool,
    ) {
        let (viewer, mine_stat, mine_mod) = mine;
        let (foe_orig, foe_species, foe_mod) = foe;
        if mine_stat == 0 || foe_orig >= 6 || foe_species.is_none() || foe_mod <= 0.0 {
            return;
        }
        let mine_speed = ((mine_stat as f64) * mine_mod).floor();
        let bound = &mut self.speed_bounds[viewer][foe_orig];
        if foe_faster {
            let low = ((mine_speed / foe_mod).floor() as i64 - 1).clamp(0, 9999) as u16;
            bound.tighten(foe_species, Some(low), None);
        } else {
            let high = ((mine_speed / foe_mod).ceil() as i64 + 1).clamp(0, 9999) as u16;
            bound.tighten(foe_species, None, Some(high));
        }
    }

    fn handle_line(&mut self, line: &str) {
        let Some(rest) = line.strip_prefix('|') else {
            return;
        };
        let mut parts = rest.split('|');
        let Some(kind) = parts.next() else {
            return;
        };

        // Match event kind before parsing remaining tokens so ignored hot-path lines
        // (such as -damage, -heal, -supereffective, upkeep) perform zero heap allocations.
        match kind {
            "turn" => {
                self.bound_speeds();
                self.move_order.clear();
                self.epoch = 0;
                self.spoiled = false;
                self.next_move_is_bounced = false;
            }
            "-activate" => {
                if line.contains("Quick Claw")
                    || line.contains("After You")
                    || line.contains("Quash")
                    || line.contains("Custap")
                    || line.contains("Quick Draw")
                    || line.contains("Instruct")
                {
                    self.spoiled = true;
                }
                if line.contains("ability: Magic Bounce") {
                    self.next_move_is_bounced = true;
                }
            }
            "switch" | "drag" | "replace" => {
                let Some(ident) = parts.next() else { return };
                let Some((side, pos, species)) = Self::parse_ident(ident) else {
                    return;
                };
                let details = parts.next();
                let hp_status = parts.next();
                let det_sp = details
                    .and_then(|d| d.split(',').next())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(species);
                if kind != "replace" {
                    self.active_boost_spe[side][pos] = 0;
                    self.epoch += 1;
                }
                if let Some(orig) = self.resolve_orig_from_ident(side, pos, det_sp) {
                    self.active_orig[side][pos] = Some(orig);
                    if orig < 6 {
                        self.revealed[side][orig] = true;
                        let sp_id = Dex::species_by_name(det_sp);
                        if !sp_id.is_none() {
                            self.public_species[side][orig] = sp_id;
                        }
                        if let Some(hp_str) = hp_status {
                            self.public_par[side][orig] =
                                hp_str.split_whitespace().nth(1) == Some("par");
                        }
                        if kind != "replace" {
                            // Reset transient ability swaps (e.g. Entrainment/Worry Seed), while keeping
                            // permanent forme abilities (such as Mega Evolution) and keeping any consumed/lost items.
                            if let Some(ots) = self.ots[side].get(orig) {
                                let cur_sp = self.public_species[side][orig];
                                if cur_sp != ots.species && !cur_sp.is_none() {
                                    let forme_ab = Dex::species(cur_sp).abilities[0];
                                    if !forme_ab.is_none() {
                                        self.public_ability[side][orig] = forme_ab;
                                    }
                                } else {
                                    self.public_ability[side][orig] = ots.ability;
                                }
                            }
                        }
                    }
                }
            }
            "swap" => {
                if let Some((side, _, _)) = parts.next().and_then(Self::parse_ident) {
                    self.active_orig[side].swap(0, 1);
                    self.active_boost_spe[side].swap(0, 1);
                }
            }
            "-boost" | "-unboost" | "-setboost" => {
                let ident = parts.next();
                let stat = parts.next();
                let val_str = parts.next();
                if stat == Some("spe") {
                    self.epoch += 1;
                    if let Some((side, pos, _)) = ident.and_then(Self::parse_ident) {
                        let val: i8 = val_str.and_then(|x| x.parse().ok()).unwrap_or(0);
                        let cur = &mut self.active_boost_spe[side][pos];
                        *cur = match kind {
                            "-boost" => (*cur + val).clamp(-6, 6),
                            "-unboost" => (*cur - val).clamp(-6, 6),
                            _ => val.clamp(-6, 6),
                        };
                    }
                }
            }
            "-clearboost" => {
                self.epoch += 1;
                if let Some((side, pos, _)) = parts.next().and_then(Self::parse_ident) {
                    self.active_boost_spe[side][pos] = 0;
                }
            }
            "-clearallboost" => {
                self.epoch += 1;
                self.active_boost_spe = [[0; 2]; 2];
            }
            "-clearnegativeboost" => {
                self.epoch += 1;
                if let Some((side, pos, _)) = parts.next().and_then(Self::parse_ident) {
                    if self.active_boost_spe[side][pos] < 0 {
                        self.active_boost_spe[side][pos] = 0;
                    }
                }
            }
            "-copyboost" => {
                self.epoch += 1;
                let a0 = parts.next();
                let a1 = parts.next();
                if let (Some((s1, p1, _)), Some((s2, p2, _))) =
                    (a0.and_then(Self::parse_ident), a1.and_then(Self::parse_ident))
                {
                    self.active_boost_spe[s1][p1] = self.active_boost_spe[s2][p2];
                }
            }
            "-invertboost" => {
                self.epoch += 1;
                if let Some((side, pos, _)) = parts.next().and_then(Self::parse_ident) {
                    self.active_boost_spe[side][pos] = -self.active_boost_spe[side][pos];
                }
            }
            "-status" => {
                let a0 = parts.next();
                let a1 = parts.next();
                if a1 == Some("par") {
                    self.epoch += 1;
                    if let Some((side, pos, sp)) = a0.and_then(Self::parse_ident) {
                        if let Some(orig) = self.resolve_orig_from_ident(side, pos, sp) {
                            if orig < 6 {
                                self.public_par[side][orig] = true;
                            }
                        }
                    }
                }
            }
            "-curestatus" => {
                let a0 = parts.next();
                let a1 = parts.next();
                if a1 == Some("par") {
                    self.epoch += 1;
                    if let Some((side, pos, sp)) = a0.and_then(Self::parse_ident) {
                        if let Some(orig) = self.resolve_orig_from_ident(side, pos, sp) {
                            if orig < 6 {
                                self.public_par[side][orig] = false;
                            }
                        }
                    }
                }
            }
            "-cureteam" => {
                self.epoch += 1;
                if let Some(side) = parts.next().and_then(Self::parse_side) {
                    self.public_par[side] = [false; 6];
                }
            }
            "-weather" => {
                let w = parts.next().unwrap_or("none");
                if parts.next() != Some("[upkeep]") {
                    self.epoch += 1;
                    self.weather = if w == "none" { String::new() } else { to_id(w) };
                }
            }
            "-fieldstart" => {
                self.epoch += 1;
                let id = to_id(parts.next().unwrap_or("").trim_start_matches("move: "));
                if id.ends_with("terrain") {
                    self.terrain = id;
                } else if id == "trickroom" {
                    self.trick_room = true;
                }
            }
            "-fieldend" => {
                self.epoch += 1;
                let id = to_id(parts.next().unwrap_or("").trim_start_matches("move: "));
                if id.ends_with("terrain") {
                    self.terrain.clear();
                } else if id == "trickroom" {
                    self.trick_room = false;
                }
            }
            "-sidestart" | "-sideend" => {
                self.epoch += 1;
                if let Some(side) = parts.next().and_then(Self::parse_side) {
                    let id = to_id(parts.next().unwrap_or("").trim_start_matches("move: "));
                    if id == "tailwind" {
                        self.tailwind[side] = kind == "-sidestart";
                    }
                }
            }
            "-enditem" => {
                self.epoch += 1;
                if !line.contains("ability: Frisk") && !line.contains("ability: Harvest") {
                    if let Some((side, pos, sp)) = parts.next().and_then(Self::parse_ident) {
                        if let Some(orig) = self.resolve_orig_from_ident(side, pos, sp) {
                            if orig < 6 {
                                self.public_item[side][orig] = ItemId::NONE;
                            }
                        }
                    }
                }
            }
            "-item" => {
                self.epoch += 1;
                if let Some((side, pos, sp)) = parts.next().and_then(Self::parse_ident) {
                    let item_name = parts.next().unwrap_or("");
                    if let Some(orig) = self.resolve_orig_from_ident(side, pos, sp) {
                        if orig < 6 {
                            self.public_item[side][orig] = Dex::item_by_name(item_name);
                        }
                    }
                }
            }
            "-ability" => {
                let Some(ident) = parts.next() else { return };
                let ab_name = parts.next().unwrap_or("");
                let Some((side, pos, sp)) = Self::parse_ident(ident) else {
                    return;
                };
                let ab = Dex::ability_by_name(ab_name);
                if !ab.is_none() {
                    if let Some(orig) = self.resolve_orig_from_ident(side, pos, sp) {
                        if orig < 6 {
                            self.public_ability[side][orig] = ab;
                            self.epoch += 1;
                        }
                    }
                }
            }
            "-mega" => {
                self.epoch += 1;
                let Some(ident) = parts.next() else { return };
                let sp_arg = parts.next().unwrap_or("");
                let stone_arg = parts.next().unwrap_or("");
                let Some((side, pos, ident_sp)) = Self::parse_ident(ident) else {
                    return;
                };
                let lookup_sp = if !sp_arg.is_empty() { sp_arg } else { ident_sp };
                let Some(orig) = self.resolve_orig_from_ident(side, pos, lookup_sp) else {
                    return;
                };
                let stone_id = Dex::item_by_name(stone_arg);
                let mut mega_sp = if !stone_id.is_none() {
                    Dex::item(stone_id).mega_evolves_to
                } else {
                    SpeciesId::NONE
                };
                if mega_sp.is_none() {
                    let arg_sp = Dex::species_by_name(sp_arg);
                    if !arg_sp.is_none() && Dex::species(arg_sp).is_mega {
                        mega_sp = arg_sp;
                    } else if !sp_arg.is_empty() {
                        mega_sp = Dex::species_by_name(&format!("{sp_arg}-Mega"));
                    }
                }
                if !mega_sp.is_none() && orig < 6 {
                    self.public_species[side][orig] = mega_sp;
                    let ab = Dex::species(mega_sp).abilities[0];
                    if !ab.is_none() {
                        self.public_ability[side][orig] = ab;
                    }
                    self.recompute_own_spe(side, orig, mega_sp);
                }
            }
            "detailschange" | "-formechange" => {
                self.epoch += 1;
                let Some(ident) = parts.next() else { return };
                let Some(details) = parts.next() else { return };
                let Some((side, pos, ident_sp)) = Self::parse_ident(ident) else {
                    return;
                };
                let det_sp = details.split(',').next().unwrap_or(ident_sp).trim();
                let new_sp = Dex::species_by_name(det_sp);
                if !new_sp.is_none() {
                    if let Some(orig) = self.resolve_orig_from_ident(side, pos, det_sp) {
                        if orig < 6 {
                            self.public_species[side][orig] = new_sp;
                            if kind == "detailschange" {
                                let ab = Dex::species(new_sp).abilities[0];
                                if !ab.is_none() {
                                    self.public_ability[side][orig] = ab;
                                }
                            }
                            self.recompute_own_spe(side, orig, new_sp);
                        }
                    }
                }
            }
            "-terastallize" => {
                self.epoch += 1;
            }
            "move" => {
                if self.next_move_is_bounced {
                    self.next_move_is_bounced = false;
                    return;
                }
                let Some(ident) = parts.next() else { return };
                let move_name = parts.next().unwrap_or("");
                if parts.any(|x| x.starts_with("[from]")) {
                    return;
                }
                if let Some((side, pos, species)) = Self::parse_ident(ident) {
                    if let Some(orig) = self.resolve_orig_from_ident(side, pos, species) {
                        let public_sp = if orig < 6 && !self.public_species[side][orig].is_none() {
                            self.public_species[side][orig]
                        } else {
                            Dex::species_by_name(species)
                        };
                        let rec = MoveOrderRec {
                            side,
                            orig_idx: orig,
                            species: public_sp,
                            epoch: self.epoch,
                            priority: self.priority_of(move_name, side, orig),
                            speed_mod: self.speed_modifier(side, pos, orig),
                            trick_room: self.trick_room,
                            viewer_spe: [
                                if side == 0 { self.own_spe[0][orig] } else { 0 },
                                if side == 1 { self.own_spe[1][orig] } else { 0 },
                            ],
                        };
                        self.move_order.push(rec);
                    }
                }
            }
            _ => {}
        }
    }
}

impl BattleLog for PublicTracker {
    const ENABLED: bool = true;

    #[inline]
    fn push_line(&mut self, line: &str) {
        self.handle_line(line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paste::parse_paste;

    fn make_tracker(paste_p1: &str, paste_p2: &str, fmt: FormatConfig) -> PublicTracker {
        let p1_parsed = parse_paste(paste_p1, &fmt).expect("parse p1");
        let p2_parsed = parse_paste(paste_p2, &fmt).expect("parse p2");
        let p1_sets: Vec<SetConfig> = p1_parsed.iter().map(|s| s.set).collect();
        let p2_sets: Vec<SetConfig> = p2_parsed.iter().map(|s| s.set).collect();
        let ots_p1: Vec<OtsSet> = p1_parsed.iter().map(|s| s.ots_set(&fmt)).collect();
        let ots_p2: Vec<OtsSet> = p2_parsed.iter().map(|s| s.ots_set(&fmt)).collect();
        PublicTracker::new(fmt, ots_p1, ots_p2, &p1_sets, &p2_sets)
    }

    #[test]
    fn mega_evolution_updates_mega_speed_bounds_own_speed_and_ability() {
        let fmt = FormatConfig::champions_vgc_reg_mb();
        // Garchomp-Mega slows down (102 -> 92); Swampert-Mega gains Swift Swim in Rain.
        let p1 = "\
Garchomp-Mega @ Garchompite
Ability: Rough Skin
Level: 50
EVs: 4 HP / 30 Atk / 32 Spe
Jolly Nature
- Earthquake
";
        let p2 = "\
Floette-Mega @ Floettite
Ability: Flower Veil
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Moonblast

Swampert-Mega @ Swampertite
Ability: Torrent
Level: 50
EVs: 4 HP / 32 Atk / 30 Spe
Adamant Nature
- Waterfall
";
        let mut tr = make_tracker(p1, p2, fmt);
        // Switch in Garchomp (base Spe 102 -> 169 with 32 SP Jolly) and Floette-Eternal (base Spe 92).
        tr.push_line("|switch|p1a: Garchomp|Garchomp, L50|100/100");
        tr.push_line("|switch|p2a: Floette-Eternal|Floette-Eternal, L50|100/100");
        tr.push_line("|switch|p2b: Swampert|Swampert, L50|100/100");
        let garchomp_pre_spe = tr.own_spe[0][0];
        assert_eq!(garchomp_pre_spe, 169);

        // Both Mega Evolve before moves execute; weather becomes Rain Dance.
        tr.push_line("|-mega|p1a: Garchomp-Mega|Garchomp-Mega|Garchompite");
        tr.push_line("|-mega|p2a: Floette-Mega|Floette-Mega|Floettite");
        tr.push_line("|-mega|p2b: Swampert-Mega|Swampert-Mega|Swampertite");
        tr.push_line("|-weather|RainDance");

        // Own Speed updates immediately on the Mega turn (92 base Jolly 32 SP -> 158).
        assert_eq!(tr.own_spe[0][0], 158);
        assert_eq!(tr.public_ability[1][1], Dex::ability_by_name("Swift Swim"));

        // Swampert-Mega has Swift Swim 2.0x modifier in Rain Dance.
        tr.push_line("|move|p2a: Floette-Mega|Moonblast|p1a: Garchomp-Mega");
        tr.push_line("|move|p1a: Garchomp-Mega|Earthquake|p2a: Floette-Mega");
        tr.push_line("|move|p2b: Swampert-Mega|Waterfall|p1a: Garchomp-Mega");
        let sw_rec = tr.move_order.last().expect("swampert move record");
        assert_eq!(sw_rec.speed_mod, Some(2.0));

        tr.push_line("|turn|2");
        // p1 observed foe Floette-Mega move faster than p1's Garchomp-Mega (spe 158).
        let bound_floette = tr.speed_bounds[0][0]
            .entries
            .iter()
            .flatten()
            .find(|b| b.species == Dex::species_by_name("Floette-Mega"))
            .expect("Mega Floette speed bound recorded under Floette-Mega");
        assert!(bound_floette.min >= 157);
    }

    #[test]
    fn mid_turn_switch_preserves_knocked_off_item_and_paralysis() {
        let fmt = FormatConfig::champions_vgc_reg_mb();
        let p1 = "\
Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Knock Off
";
        let p2 = "\
Gholdengo @ Choice Scarf
Ability: Good as Gold
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Shadow Ball

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Tailwind
";
        let mut tr = make_tracker(p1, p2, fmt);
        tr.push_line("|switch|p1a: Incineroar|Incineroar, L50|100/100");
        tr.push_line("|switch|p2a: Gholdengo|Gholdengo, L50|100/100");
        assert_eq!(tr.speed_modifier(1, 0, 0), Some(1.5));

        // Gholdengo loses Choice Scarf via Knock Off and gets paralyzed, then switches out and back in mid-turn.
        tr.push_line("|-enditem|p2a: Gholdengo|Choice Scarf|[from] move: Knock Off|[of] p1a: Incineroar");
        tr.push_line("|-status|p2a: Gholdengo|par");
        tr.push_line("|switch|p2a: Whimsicott|Whimsicott, L50|100/100");
        tr.push_line("|switch|p2a: Gholdengo|Gholdengo, L50|50/100 par");

        // Scarf stays gone and paralysis stays active (0.5x instead of 1.5x).
        assert!(tr.public_item[1][0].is_none());
        assert!(tr.public_par[1][0]);
        assert_eq!(tr.speed_modifier(1, 0, 0), Some(0.5));
    }

    #[test]
    fn speed_changing_events_bump_epoch() {
        let fmt = FormatConfig::champions_vgc_reg_mb();
        let p1 = "\
Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 32 HP / 32 Atk / 2 Def
Adamant Nature
- Fake Out
";
        let p2 = "\
Gholdengo @ Choice Specs
Ability: Good as Gold
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Shadow Ball
";
        let mut tr = make_tracker(p1, p2, fmt);
        tr.push_line("|switch|p1a: Incineroar|Incineroar, L50|100/100");
        tr.push_line("|switch|p2a: Gholdengo|Gholdengo, L50|100/100");

        let e0 = tr.epoch;
        tr.push_line("|-clearnegativeboost|p1a: Incineroar");
        assert!(tr.epoch > e0);

        let e1 = tr.epoch;
        tr.push_line("|-copyboost|p1a: Incineroar|p2a: Gholdengo");
        assert!(tr.epoch > e1);

        let e2 = tr.epoch;
        tr.push_line("|-invertboost|p1a: Incineroar");
        assert!(tr.epoch > e2);

        let e3 = tr.epoch;
        tr.push_line("|-curestatus|p1a: Incineroar|par|[msg]");
        assert!(tr.epoch > e3);

        let e4 = tr.epoch;
        tr.push_line("|-cureteam|p1a: Incineroar");
        assert!(tr.epoch > e4);
    }
}
