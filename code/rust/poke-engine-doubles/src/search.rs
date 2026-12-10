use crate::dex::*;
use crate::sim::*;
use crate::state::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

const BOOST_TABLE: [f32; 13] = [
    -3.3, -3.15, -3.0, -2.5, -2.0, -1.0, 0.0, 1.0, 2.0, 2.5, 3.0, 3.15, 3.3,
];
const USED_TERA: f32 = -75.0;

#[inline]
fn boost_w(b: i8) -> f32 {
    BOOST_TABLE[(b.clamp(-6, 6) + 6) as usize]
}

fn ability_immune_to(ab: Ability, atk_type: u8, gravity: bool, item: Item) -> bool {
    match ab {
        Ability::Levitate => atk_type == TYPE_GROUND && !gravity && item != Item::IronBall,
        Ability::FlashFire | Ability::WellBakedBody => atk_type == TYPE_FIRE,
        Ability::WaterAbsorb | Ability::StormDrain | Ability::DrySkin => atk_type == TYPE_WATER,
        Ability::VoltAbsorb | Ability::LightningRod | Ability::MotorDrive => atk_type == TYPE_ELECTRIC,
        Ability::SapSipper => atk_type == TYPE_GRASS,
        Ability::EarthEater => atk_type == TYPE_GROUND,
        _ => false,
    }
}

/// Whether `p`'s currently held item is functionally usable (prevents leaf evals from awarding
/// static item bonuses to dead type-boost items or resist berries that cannot activate).
pub fn item_is_functional(p: &Mon, dex: &Dex, gravity: bool) -> bool {
    match p.item {
        Item::None => false,
        Item::TypeBoost(t) => {
            for k in 0..p.move_count as usize {
                let mv = &dex.moves[p.moves[k] as usize];
                if mv.category == Category::Status {
                    continue;
                }
                let mut mtype = mv.move_type;
                if mtype == TYPE_NORMAL {
                    mtype = match p.ability {
                        Ability::Pixilate => TYPE_FAIRY,
                        Ability::Aerilate => TYPE_FLYING,
                        Ability::Refrigerate => TYPE_ICE,
                        Ability::Galvanize => TYPE_ELECTRIC,
                        _ => mtype,
                    };
                }
                if mtype == t {
                    return true;
                }
            }
            false
        }
        Item::ResistBerry(t) => {
            if ability_immune_to(p.ability, t, gravity, p.item) {
                return false;
            }
            let eff = TYPE_CHART[t as usize][p.types[0] as usize] * TYPE_CHART[t as usize][p.types[1] as usize];
            eff > 1.0
        }
        Item::ChilanBerry => !p.has_type(TYPE_GHOST),
        // Activating any consumable item by its own effect stays neutral in leaf eval so tree
        // search does not penalize a Pokémon for using its berry, Focus Sash, or Booster Energy.
        Item::Consumed => true,
        Item::MuscleBand | Item::ChoiceBand => (0..p.move_count as usize)
            .any(|k| dex.moves[p.moves[k] as usize].category == Category::Physical),
        Item::WiseGlasses | Item::ChoiceSpecs => (0..p.move_count as usize)
            .any(|k| dex.moves[p.moves[k] as usize].category == Category::Special),
        _ => true,
    }
}

/// Exact poke-engine genx/evaluate.rs static evaluation extended to both active slots.
pub fn evaluate_singles(state: &BattleState, dex: &Dex) -> f32 {
    eval_side_singles(state, dex, 0, true) - eval_side_singles(state, dex, 1, true)
}

/// Team-preview singles evaluation without the static item bonus, so preview picks lineups by
/// simulated 3-turn combat outcomes rather than benching dead-item holders via an additive constant.
pub fn evaluate_singles_preview(state: &BattleState, dex: &Dex) -> f32 {
    eval_side_singles(state, dex, 0, false) - eval_side_singles(state, dex, 1, false)
}

fn eval_side_singles(state: &BattleState, dex: &Dex, s: usize, include_item_bonus: bool) -> f32 {
    let side = &state.sides[s];
    let gravity = state.gravity > 0;
    let mut score = 0.0f32;
    let mut used_tera = side.tera_used;
    for i in 0..side.mon_count as usize {
        let p = &side.mons[i];
        if p.terastallized {
            used_tera = true;
        }
        if !p.alive() {
            continue;
        }
        let mut ps = 100.0 * (p.hp as f32) / (p.max_hp.max(1) as f32);
        match p.status {
            STATUS_BRN => {
                if matches!(p.ability, Ability::Guts | Ability::MarvelScale | Ability::QuickFeet) {
                    ps += 50.0;
                } else {
                    let mut phys = 0.0f32;
                    for k in 0..p.move_count as usize {
                        if dex.moves[p.moves[k] as usize].category == Category::Physical {
                            phys += 1.0;
                        }
                    }
                    if p.stats[3] > p.stats[1] {
                        phys *= 0.5;
                    }
                    ps -= 25.0 * phys;
                }
            }
            STATUS_PSN | STATUS_TOX => {
                if p.ability == Ability::PoisonHeal {
                    ps += 15.0;
                } else if matches!(
                    p.ability,
                    Ability::Guts
                        | Ability::MarvelScale
                        | Ability::QuickFeet
                        | Ability::ToxicBoost
                        | Ability::MagicGuard
                ) {
                    ps += 10.0;
                } else {
                    ps -= if p.status == STATUS_TOX { 30.0 } else { 10.0 };
                }
            }
            STATUS_FRZ => ps -= 40.0,
            STATUS_SLP | STATUS_PAR => ps -= 25.0,
            _ => {}
        }
        if include_item_bonus && item_is_functional(p, dex, gravity) {
            ps += 10.0;
        }
        score += ps.max(0.0) + 30.0;
        if p.is_grounded(gravity) && p.item != Item::HeavyDutyBoots && p.ability != Ability::MagicGuard {
            score -= 7.0 * (side.spikes as f32);
            score -= 7.0 * (side.toxic_spikes as f32);
            if side.sticky_web {
                score -= 25.0;
            }
        }
        if side.stealth_rock && p.item != Item::HeavyDutyBoots {
            score -= 10.0;
        }
        if side.is_active_idx(i) {
            if (p.volatiles & V_LEECHSEED) != 0 { score -= 30.0; }
            if (p.volatiles & V_SUBSTITUTE) != 0 { score += 75.0; }
            if (p.volatiles & V_CONFUSION) != 0 { score -= 20.0; }
            score += boost_w(p.boosts[0]) * 30.0;
            score += boost_w(p.boosts[1]) * 15.0;
            score += boost_w(p.boosts[2]) * 30.0;
            score += boost_w(p.boosts[3]) * 15.0;
            score += boost_w(p.boosts[4]) * 30.0;
        }
    }
    if dex.format.allow_tera && used_tera {
        score += USED_TERA;
    }
    score += 20.0 * (side.reflect as f32);
    score += 20.0 * (side.light_screen as f32);
    score += 40.0 * (side.aurora_veil as f32);
    score += 5.0 * (side.safeguard as f32);
    score += 7.0 * (side.tailwind as f32);
    score
}

/// VGC 4v4 doubles static evaluator: higher KO value, Trick Room / Tailwind speed-tier awareness,
/// Fake Out pressure, doubles volatiles, down-weighted entry hazards.
pub fn evaluate_doubles(state: &BattleState, dex: &Dex) -> f32 {
    eval_side_doubles(state, dex, 0, true) - eval_side_doubles(state, dex, 1, true)
}

/// Team-preview doubles evaluation without the static item bonus.
pub fn evaluate_doubles_preview(state: &BattleState, dex: &Dex) -> f32 {
    eval_side_doubles(state, dex, 0, false) - eval_side_doubles(state, dex, 1, false)
}

fn eval_side_doubles(state: &BattleState, dex: &Dex, s: usize, include_item_bonus: bool) -> f32 {
    let side = &state.sides[s];
    let foe = &state.sides[1 - s];
    let gravity = state.gravity > 0;
    let psy_t = state.terrain == TERRAIN_PSYCHIC;
    let mut score = 0.0f32;
    let mut used_tera = side.tera_used;
    for i in 0..side.mon_count as usize {
        let p = &side.mons[i];
        if p.terastallized {
            used_tera = true;
        }
        if !p.alive() {
            continue;
        }
        let mut ps = 100.0 * (p.hp as f32) / (p.max_hp.max(1) as f32);
        match p.status {
            STATUS_BRN => {
                if matches!(p.ability, Ability::Guts | Ability::MarvelScale | Ability::QuickFeet) {
                    ps += 56.0;
                } else {
                    let mut phys = 0.0f32;
                    for k in 0..p.move_count as usize {
                        if dex.moves[p.moves[k] as usize].category == Category::Physical {
                            phys += 1.0;
                        }
                    }
                    if p.stats[3] > p.stats[1] {
                        phys *= 0.5;
                    }
                    ps -= 28.0 * phys;
                }
            }
            STATUS_PSN | STATUS_TOX => {
                if p.ability == Ability::PoisonHeal {
                    ps += 15.0;
                } else if matches!(
                    p.ability,
                    Ability::Guts
                        | Ability::MarvelScale
                        | Ability::QuickFeet
                        | Ability::ToxicBoost
                        | Ability::MagicGuard
                ) {
                    ps += 10.0;
                } else {
                    ps -= if p.status == STATUS_TOX { 25.0 } else { 10.0 };
                }
            }
            STATUS_FRZ => ps -= 45.0,
            STATUS_SLP => ps -= 35.0,
            STATUS_PAR => ps -= 28.0,
            _ => {}
        }
        if include_item_bonus && item_is_functional(p, dex, gravity) {
            ps += 8.0;
        }
        score += ps.max(0.0) + 65.0;
        if p.is_grounded(gravity) && p.item != Item::HeavyDutyBoots && p.ability != Ability::MagicGuard {
            score -= 2.0 * (side.spikes as f32 + side.toxic_spikes as f32);
            if side.sticky_web {
                score -= 12.0;
            }
        }
        if side.stealth_rock && p.item != Item::HeavyDutyBoots {
            score -= 3.0;
        }
        if side.is_active_idx(i) {
            if (p.volatiles & V_LEECHSEED) != 0 { score -= 25.0; }
            if (p.volatiles & V_SUBSTITUTE) != 0 { score += 65.0; }
            if (p.volatiles & V_CONFUSION) != 0 { score -= 18.0; }
            if (p.volatiles & V_ENCORE) != 0 { score -= 35.0; }
            if (p.volatiles & V_TAUNT) != 0 { score -= 18.0; }
            if (p.volatiles & V_YAWN) != 0 { score -= 22.0; }
            if (p.volatiles & V_PERISH) != 0 { score -= 25.0; }
            if (p.volatiles & V_DISABLE) != 0 { score -= 15.0; }
            score += boost_w(p.boosts[0]) * 28.0;
            score += boost_w(p.boosts[1]) * 14.0;
            score += boost_w(p.boosts[2]) * 28.0;
            score += boost_w(p.boosts[3]) * 14.0;
            score += boost_w(p.boosts[4]) * 28.0;
            if !psy_t && p.active_move_actions == 0 {
                for k in 0..p.move_count as usize {
                    if dex.moves[p.moves[k] as usize].is_fake_out {
                        score += 16.0;
                        break;
                    }
                }
            }
        }
    }
    if dex.format.allow_tera && used_tera {
        score += USED_TERA;
    }
    score += 18.0 * (side.reflect as f32);
    score += 18.0 * (side.light_screen as f32);
    score += 36.0 * (side.aurora_veil as f32);
    score += 6.0 * (side.safeguard as f32);
    score += 24.0 * (side.tailwind as f32);

    // Speed-tier advantage between active slots (flips under Trick Room)
    let tr = state.trick_room > 0;
    for sl in 0..2 {
        let ai = side.active[sl];
        if ai < 0 || !side.mons[ai as usize].alive() { continue; }
        let sa = effective_speed(state, s, &side.mons[ai as usize]);
        for fsl in 0..2 {
            let fi = foe.active[fsl];
            if fi < 0 || !foe.mons[fi as usize].alive() { continue; }
            let sf = effective_speed(state, 1 - s, &foe.mons[fi as usize]);
            if sa != sf {
                let faster = (sa > sf) != tr;
                score += if faster { 10.0 } else { -10.0 };
            }
        }
    }
    score
}

#[inline]
fn sigmoid(x: f32, k: f32) -> f32 {
    1.0 / (1.0 + (-k * x).exp())
}

// ---------------------------------------------------------------- decoupled slot-UCB MCTS
#[derive(Clone)]
pub struct OptStat {
    pub action: SlotAction,
    pub n: u32,
    pub w: f32,
}

struct SlotNode {
    visits: u32,
    slots: [[Vec<OptStat>; 2]; 2],
}

impl SlotNode {
    fn new(state: &BattleState, dex: &Dex, root_p1_override: Option<[Vec<SlotAction>; 2]>) -> Self {
        let s0 = root_p1_override.unwrap_or_else(|| slot_options(state, dex, 0));
        let s1 = slot_options(state, dex, 1);
        let to_stats = |v: Vec<SlotAction>| {
            v.into_iter()
                .map(|a| OptStat { action: a, n: 0, w: 0.0 })
                .collect()
        };
        Self {
            visits: 0,
            slots: [
                [to_stats(s0[0].clone()), to_stats(s0[1].clone())],
                [to_stats(s1[0].clone()), to_stats(s1[1].clone())],
            ],
        }
    }
}

/// `ln` of a node's visit count, shared by the four slot picks made at that node.
#[inline]
fn ucb_ln(parent_visits: u32) -> f32 {
    (parent_visits.max(1) as f32).ln()
}

/// True when `taken` can rule out a partner option (see `SlotAction::compatible`): only a switch,
/// a Mega Evolution or a Terastallization can clash with the partner's pick.
#[inline]
fn can_clash(taken: Option<SlotAction>) -> bool {
    matches!(taken, Some(t) if t.switch_target().is_some() || t.is_mega() || t.is_tera())
}

fn ucb_pick_slot(list: &[OptStat], ln_n: f32, taken: Option<SlotAction>, rng: &mut Rng) -> usize {
    let mut best = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    let mut unvisited = [0usize; MAX_SLOT_OPTIONS];
    let mut u_len = 0usize;
    let taken = if can_clash(taken) { taken } else { None };
    let two_ln = 2.0 * ln_n;
    for (i, o) in list.iter().enumerate() {
        if let Some(t) = taken {
            if !SlotAction::compatible(o.action, t) {
                continue;
            }
        }
        if o.n == 0 {
            if u_len < MAX_SLOT_OPTIONS {
                unvisited[u_len] = i;
                u_len += 1;
            }
            continue;
        }
        let s = (o.w / o.n as f32) + (two_ln / o.n as f32).sqrt();
        // Selects instead of a branch: which option leads is close to random, so a branch here
        // mispredicts often.
        let better = s > best_s;
        best_s = if better { s } else { best_s };
        best = if better { i } else { best };
    }
    if u_len > 0 {
        unvisited[rng.gen_range(u_len)]
    } else {
        best
    }
}

fn random_pick_slot(list: &[OptStat], taken: Option<SlotAction>, rng: &mut Rng) -> usize {
    let mut ok = [0usize; MAX_SLOT_OPTIONS];
    let mut n = 0usize;
    for (i, o) in list.iter().enumerate() {
        if let Some(t) = taken {
            if !SlotAction::compatible(o.action, t) {
                continue;
            }
        }
        if n < MAX_SLOT_OPTIONS {
            ok[n] = i;
            n += 1;
        }
    }
    if n > 0 { ok[rng.gen_range(n)] } else { 0 }
}

fn random_playout(state: &mut BattleState, dex: &Dex, rng: &mut Rng, max_turns: u16) {
    let start_turn = state.turn;
    while state.terminal().is_none() && state.turn.saturating_sub(start_turn) < max_turns {
        let mut acts = [[SlotAction::Pass; 2]; 2];
        for s in 0..2 {
            let fixed = slot_options_fixed(state, dex, s);
            let opts = [fixed[0].as_slice(), fixed[1].as_slice()];
            let a0 = opts[0][rng.gen_range(opts[0].len())];
            let mut cands = [SlotAction::Pass; MAX_SLOT_OPTIONS];
            let mut cn = 0;
            for &o in opts[1] {
                if SlotAction::compatible(a0, o) && cn < MAX_SLOT_OPTIONS {
                    cands[cn] = o;
                    cn += 1;
                }
            }
            let a1 = if cn > 0 { cands[rng.gen_range(cn)] } else { opts[1][0] };
            acts[s] = [a0, a1];
        }
        step(state, dex, acts, rng);
    }
}

#[derive(Copy, Clone, Debug)]
pub enum SearchMode {
    FoulPlay,
    FoulPlayDet,
    FoulPlayDoubles,
    FoulPlayJoint,
    FoulPlayHybrid,
    UctRollout,
    FlatMonteCarlo,
}

impl SearchMode {
    pub fn from_str(s: &str) -> Self {
        match s {
            "foulplay" => Self::FoulPlay,
            "foulplay_det" => Self::FoulPlayDet,
            "foulplay_doubles" => Self::FoulPlayDoubles,
            "foulplay_joint" => Self::FoulPlayJoint,
            "foulplay_hybrid" => Self::FoulPlayHybrid,
            "uct_rollout" => Self::UctRollout,
            "montecarlo" => Self::FlatMonteCarlo,
            _ => Self::FoulPlayDoubles,
        }
    }
}

pub struct SearchResult {
    pub choice: String,
    pub iterations: u32,
    pub slot_shares: [Vec<(String, f32, u32, f32)>; 2],
    pub joint_shares: Vec<(String, f32, u32, f32)>,
}

pub fn run_search(
    root_state: &BattleState,
    dex: &Dex,
    mode: SearchMode,
    ms: u64,
    max_iters: u32,
    seed: u64,
    p1_override: Option<[Vec<SlotAction>; 2]>,
    early_stop: bool,
    lazy_expand: bool,
) -> SearchResult {
    let mut rng = Rng::new(seed);
    match mode {
        SearchMode::FlatMonteCarlo => run_flat_mc(root_state, dex, ms, max_iters, &mut rng, p1_override),
        SearchMode::FoulPlayJoint => run_joint_mcts(root_state, dex, ms, max_iters, &mut rng, p1_override),
        _ => run_slot_mcts(root_state, dex, mode, ms, max_iters, &mut rng, p1_override, early_stop, lazy_expand),
    }
}

/// The option one of our root slots will be given, once no remaining iteration can change it.
///
/// Mirrors the final pick in `run_slot_mcts` (most visits among options compatible with the
/// partner's pick, else among all options). Each iteration adds exactly one visit to one option of
/// each root slot, so a leader whose visits exceed the runner-up's by more than `remaining` stays
/// the leader. A single eligible option is decided at once. Returns `None` while undecided.
fn root_slot_decided(list: &[OptStat], taken: Option<SlotAction>, remaining: u32) -> Option<SlotAction> {
    let eligible = |o: &OptStat| taken.map_or(true, |t| SlotAction::compatible(o.action, t));
    let any_eligible = list.iter().any(eligible);
    let mut best: Option<&OptStat> = None;
    let mut second = 0u32;
    let mut count = 0usize;
    for o in list.iter().filter(|o| !any_eligible || eligible(o)) {
        count += 1;
        match best {
            Some(b) if o.n <= b.n => second = second.max(o.n),
            _ => {
                if let Some(b) = best {
                    second = second.max(b.n);
                }
                best = Some(o);
            }
        }
    }
    let best = best?;
    // The Foul Play agent also refuses two optional passes, which this engine cannot see in its
    // options, so a Pass leader beside a Pass partner stays undecided unless it is the only option.
    if count > 1 && best.action == SlotAction::Pass && taken == Some(SlotAction::Pass) {
        return None;
    }
    (count == 1 || best.n > second + remaining).then_some(best.action)
}

/// A slot-MCTS tree node. Each `(start, len)` pair indexes one option list in the shared
/// `OptStat` arena of `run_slot_mcts`: `slots[side][slot]`.
#[derive(Copy, Clone)]
struct FlatNode {
    visits: u32,
    slots: [[(u32, u32); 2]; 2],
}

/// `slots` of a node whose option lists are not built yet (lazy expansion). A real list would
/// start at `u32::MAX` only in an arena of 4.3 billion options (~50 GB), which a search never reaches.
const UNEXPANDED: [[(u32, u32); 2]; 2] = [[(u32::MAX, 0); 2]; 2];

#[inline]
fn push_opts(arena: &mut Vec<OptStat>, v: &[SlotAction]) -> (u32, u32) {
    // A u32 offset would wrap only after ~4.3 billion options (~50 GB); fail loudly, never alias.
    let start = u32::try_from(arena.len()).expect("search tree option arena overflow");
    arena.extend(v.iter().map(|&a| OptStat { action: a, n: 0, w: 0.0 }));
    (start, v.len() as u32)
}

/// Writes one side's options for `state` into the arena as they are generated (slot 0's, then
/// slot 1's: the same arena order as two `push_opts` calls) and returns the two `(start, len)` pairs.
struct ArenaSink<'a> {
    arena: &'a mut Vec<OptStat>,
    spans: [(u32, u32); 2],
}

impl OptSink for ArenaSink<'_> {
    #[inline]
    fn push(&mut self, slot: usize, a: SlotAction) {
        if self.spans[slot].1 == 0 {
            // A u32 offset would wrap only after ~4.3 billion options; fail loudly, never alias.
            self.spans[slot].0 = u32::try_from(self.arena.len()).expect("search tree option arena overflow");
        }
        assert!((self.spans[slot].1 as usize) < MAX_SLOT_OPTIONS, "slot option list overflow");
        self.arena.push(OptStat { action: a, n: 0, w: 0.0 });
        self.spans[slot].1 += 1;
    }
    #[inline]
    fn is_empty(&self, slot: usize) -> bool {
        self.spans[slot].1 == 0
    }
}

#[inline]
fn emit_opts(arena: &mut Vec<OptStat>, state: &BattleState, dex: &Dex, side_idx: usize) -> [(u32, u32); 2] {
    arena.reserve(2 * MAX_SLOT_OPTIONS);
    let end = arena.len() as u32;
    let mut sink = ArenaSink { arena, spans: [(end, 0); 2] };
    slot_options_emit(state, dex, side_idx, &mut sink);
    sink.spans
}

#[inline]
fn opt_list(arena: &[OptStat], (start, len): (u32, u32)) -> &[OptStat] {
    &arena[start as usize..(start + len) as usize]
}

/// FxHash-style hasher for the child table. Keys are already well-mixed integers
/// (node index, packed picks, state signature), so SipHash's DoS resistance buys nothing here.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // The multiply leaves the low bits (which pick the bucket) weakly mixed; rustc-hash 2 rotates.
        self.0.rotate_left(26)
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
}

/// Child table of the whole tree: (parent node, packed picks, child state signature) -> node.
type ChildTable = HashMap<(u32, u64, u64), u32, BuildHasherDefault<FxHasher>>;

/// Slot MCTS. `lazy_expand` (request field `lazyExpand`, off by default) builds a new node's option
/// lists on its first revisit, from that visit's state, instead of at creation; most nodes are
/// scored once and never revisited. The child key (`signature()`) does not cover PP, Choice lock,
/// Encore, Disable or which bench Pokemon are alive, so the revisit state can list different
/// options than the creation state would have: `lazy_expand` changes choices.
fn run_slot_mcts(
    root_state: &BattleState,
    dex: &Dex,
    mode: SearchMode,
    ms: u64,
    max_iters: u32,
    rng: &mut Rng,
    p1_override: Option<[Vec<SlotAction>; 2]>,
    early_stop: bool,
    lazy_expand: bool,
) -> SearchResult {
    let use_singles = matches!(mode, SearchMode::FoulPlay | SearchMode::FoulPlayDet);
    // Early stop needs a fixed iteration budget and a deterministic final pick: `foulplay` draws
    // among near-best options in proportion to visits, so stopping early would change its draw.
    let early_stop = early_stop && max_iters > 0 && !matches!(mode, SearchMode::FoulPlay);
    let root_eval = if use_singles {
        evaluate_singles(root_state, dex)
    } else {
        evaluate_doubles(root_state, dex)
    };
    // All option lists live in one arena and all child links in one table, instead of
    // per-node Vecs and a per-node SipHash HashMap.
    let mut arena: Vec<OptStat> = Vec::with_capacity(1 << 20);
    let mut nodes: Vec<FlatNode> = Vec::with_capacity(32768);
    let mut children: ChildTable = HashMap::with_capacity_and_hasher(65536, Default::default());
    {
        let s0 = p1_override.unwrap_or_else(|| slot_options(root_state, dex, 0));
        let s1 = slot_options_fixed(root_state, dex, 1);
        let slots = [
            [push_opts(&mut arena, &s0[0]), push_opts(&mut arena, &s0[1])],
            [push_opts(&mut arena, s1[0].as_slice()), push_opts(&mut arena, s1[1].as_slice())],
        ];
        nodes.push(FlatNode { visits: 0, slots });
    }

    let t0 = Instant::now();
    let mut iterations = 0u32;
    let mut path: Vec<(usize, [[usize; 2]; 2])> = Vec::with_capacity(16);

    loop {
        if max_iters > 0 {
            if iterations >= max_iters {
                break;
            }
        } else if iterations & 63 == 0 && t0.elapsed().as_millis() as u64 >= ms {
            break;
        }
        if early_stop && iterations & 255 == 0 && iterations > 0 {
            let remaining = max_iters - iterations;
            let root = nodes[0];
            if let Some(a0) = root_slot_decided(opt_list(&arena, root.slots[0][0]), None, remaining) {
                if root_slot_decided(opt_list(&arena, root.slots[0][1]), Some(a0), remaining).is_some() {
                    break;
                }
            }
        }
        let mut st = *root_state;
        let mut node_idx = 0usize;
        let mut score = None;
        path.clear();

        for _depth in 0..12 {
            let mut picks = [[0usize; 2]; 2];
            let mut acts = [[SlotAction::Pass; 2]; 2];
            {
                if lazy_expand && nodes[node_idx].slots[0][0].0 == u32::MAX {
                    nodes[node_idx].slots = [emit_opts(&mut arena, &st, dex, 0), emit_opts(&mut arena, &st, dex, 1)];
                }
                let nd = nodes[node_idx];
                let ln_n = ucb_ln(nd.visits);
                for s in 0..2 {
                    let l0 = opt_list(&arena, nd.slots[s][0]);
                    let l1 = opt_list(&arena, nd.slots[s][1]);
                    let p0 = ucb_pick_slot(l0, ln_n, None, rng);
                    let a0 = l0[p0].action;
                    let p1 = ucb_pick_slot(l1, ln_n, Some(a0), rng);
                    let a1 = l1[p1].action;
                    picks[s] = [p0, p1];
                    acts[s] = [a0, a1];
                }
            }
            path.push((node_idx, picks));
            step(&mut st, dex, acts, rng);
            if let Some(term) = st.terminal() {
                score = Some(term);
                break;
            }
            let pk_key = ((picks[0][0] as u64) << 24)
                | ((picks[0][1] as u64) << 16)
                | ((picks[1][0] as u64) << 8)
                | (picks[1][1] as u64);
            let child_key = (node_idx as u32, pk_key, st.signature());
            if let Some(&ch) = children.get(&child_key) {
                node_idx = ch as usize;
            } else {
                let new_idx = nodes.len();
                let slots = if lazy_expand {
                    UNEXPANDED
                } else {
                    [emit_opts(&mut arena, &st, dex, 0), emit_opts(&mut arena, &st, dex, 1)]
                };
                nodes.push(FlatNode { visits: 0, slots });
                children.insert(child_key, u32::try_from(new_idx).expect("search tree node overflow"));
                score = Some(match mode {
                    SearchMode::UctRollout => {
                        random_playout(&mut st, dex, rng, 50);
                        st.terminal().unwrap_or_else(|| sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009))
                    }
                    SearchMode::FoulPlayHybrid => {
                        random_playout(&mut st, dex, rng, 2);
                        st.terminal().unwrap_or_else(|| sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009))
                    }
                    SearchMode::FoulPlay | SearchMode::FoulPlayDet => {
                        sigmoid(evaluate_singles(&st, dex) - root_eval, 0.0125)
                    }
                    _ => sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009),
                });
                break;
            }
        }
        let sc = score.unwrap_or_else(|| match mode {
            SearchMode::UctRollout => {
                random_playout(&mut st, dex, rng, 50);
                st.terminal().unwrap_or_else(|| sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009))
            }
            SearchMode::FoulPlay | SearchMode::FoulPlayDet => {
                sigmoid(evaluate_singles(&st, dex) - root_eval, 0.0125)
            }
            _ => sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009),
        });

        for &(ni, picks) in &path {
            let nd = &mut nodes[ni];
            nd.visits += 1;
            for s in 0..2 {
                let val = if s == 0 { sc } else { 1.0 - sc };
                for sl in 0..2 {
                    let o = &mut arena[nd.slots[s][sl].0 as usize + picks[s][sl]];
                    o.n += 1;
                    o.w += val;
                }
            }
        }
        iterations += 1;
    }

    let root = nodes[0];
    let rl = |sl: usize| opt_list(&arena, root.slots[0][sl]);
    let mut slot_shares: [Vec<(String, f32, u32, f32)>; 2] = [Vec::new(), Vec::new()];
    let mut chosen = [SlotAction::Pass; 2];
    let mut taken = None;
    for sl in 0..2 {
        let total = rl(sl).iter().map(|o| o.n).sum::<u32>().max(1) as f32;
        let entries: Vec<&OptStat> = rl(sl).iter().collect();
        for o in &entries {
            slot_shares[sl].push((o.action.to_showdown_string(), o.n as f32 / total, o.n, o.w));
        }
        let mut compat: Vec<&OptStat> = entries
            .iter()
            .copied()
            .filter(|o| taken.map_or(true, |t| SlotAction::compatible(o.action, t)))
            .collect();
        if compat.is_empty() {
            compat = entries;
        }
        compat.sort_by(|a, b| {
            b.n.cmp(&a.n).then_with(|| {
                let ma = if a.n > 0 { a.w / a.n as f32 } else { 0.0 };
                let mb = if b.n > 0 { b.w / b.n as f32 } else { 0.0 };
                mb.total_cmp(&ma)
            })
        });
        let pick = if matches!(mode, SearchMode::FoulPlay) {
            let top = compat[0].n as f32;
            let near: Vec<&OptStat> = compat
                .iter()
                .copied()
                .filter(|o| (o.n as f32) >= top * 0.75)
                .collect();
            let sum: f32 = near.iter().map(|o| o.n as f32).sum();
            let mut r = rng.next_f32() * sum;
            let mut sel = near[0];
            for &o in &near {
                r -= o.n as f32;
                if r <= 0.0 {
                    sel = o;
                    break;
                }
            }
            sel
        } else {
            compat[0]
        };
        chosen[sl] = pick.action;
        taken = Some(pick.action);
    }

    SearchResult {
        choice: format!("{}, {}", chosen[0].to_showdown_string(), chosen[1].to_showdown_string()),
        iterations,
        slot_shares,
        joint_shares: Vec::new(),
    }
}

fn run_flat_mc(
    root_state: &BattleState,
    dex: &Dex,
    ms: u64,
    max_iters: u32,
    rng: &mut Rng,
    p1_override: Option<[Vec<SlotAction>; 2]>,
) -> SearchResult {
    let mut root = SlotNode::new(root_state, dex, p1_override);
    let t0 = Instant::now();
    let mut iterations = 0u32;
    loop {
        if max_iters > 0 {
            if iterations >= max_iters {
                break;
            }
        } else if iterations & 15 == 0 && t0.elapsed().as_millis() as u64 >= ms {
            break;
        }
        let mut st = *root_state;
        let mut picks = [[0usize; 2]; 2];
        let mut acts = [[SlotAction::Pass; 2]; 2];
        for s in 0..2 {
            let p0 = random_pick_slot(&root.slots[s][0], None, rng);
            let a0 = root.slots[s][0][p0].action;
            let p1 = random_pick_slot(&root.slots[s][1], Some(a0), rng);
            let a1 = root.slots[s][1][p1].action;
            picks[s] = [p0, p1];
            acts[s] = [a0, a1];
        }
        step(&mut st, dex, acts, rng);
        random_playout(&mut st, dex, rng, 50);
        let sc = st.terminal().unwrap_or_else(|| sigmoid(evaluate_doubles(&st, dex), 0.009));
        root.visits += 1;
        for s in 0..2 {
            let val = if s == 0 { sc } else { 1.0 - sc };
            for sl in 0..2 {
                let o = &mut root.slots[s][sl][picks[s][sl]];
                o.n += 1;
                o.w += val;
            }
        }
        iterations += 1;
    }

    let mut slot_shares: [Vec<(String, f32, u32, f32)>; 2] = [Vec::new(), Vec::new()];
    let mut chosen = [SlotAction::Pass; 2];
    let mut taken = None;
    for sl in 0..2 {
        let total = root.slots[0][sl].iter().map(|o| o.n).sum::<u32>().max(1) as f32;
        for o in &root.slots[0][sl] {
            slot_shares[sl].push((o.action.to_showdown_string(), o.n as f32 / total, o.n, o.w));
        }
        let mut compat: Vec<&OptStat> = root.slots[0][sl]
            .iter()
            .filter(|o| taken.map_or(true, |t| SlotAction::compatible(o.action, t)))
            .collect();
        if compat.is_empty() {
            compat = root.slots[0][sl].iter().collect();
        }
        compat.sort_by(|a, b| {
            let ma = if a.n > 0 { a.w / a.n as f32 } else { -1.0 };
            let mb = if b.n > 0 { b.w / b.n as f32 } else { -1.0 };
            mb.total_cmp(&ma)
        });
        chosen[sl] = compat[0].action;
        taken = Some(compat[0].action);
    }
    SearchResult {
        choice: format!("{}, {}", chosen[0].to_showdown_string(), chosen[1].to_showdown_string()),
        iterations,
        slot_shares,
        joint_shares: Vec::new(),
    }
}

// ---------------------------------------------------------------- joint-action progressive-widening PUCT
struct JointOpt {
    pair: [SlotAction; 2],
    prior: f32,
    n: u32,
    w: f32,
}

struct JointNode {
    visits: u32,
    sides: [Vec<JointOpt>; 2],
    children: HashMap<(u32, u64), usize>,
}

fn single_prior(state: &BattleState, dex: &Dex, s: usize, slot: usize, act: SlotAction) -> f32 {
    match act {
        SlotAction::Pass => 0.1,
        SlotAction::Switch(_) => 0.6,
        SlotAction::Move { move_idx, target, mega, terastallize } => {
            let ai = state.sides[s].active[slot];
            if ai < 0 { return 0.1; }
            let me = &state.sides[s].mons[ai as usize];
            let mv = &dex.moves[me.moves[(move_idx as usize).min(3)] as usize];
            let mut sc = 1.0f32;
            if mega { sc += 0.65; }
            if terastallize { sc += 0.25; }
            if mv.is_fake_out { sc += if me.active_move_actions == 0 { 1.4 } else { -0.9 }; }
            else if mv.is_protect { sc += if me.stall_counter > 0 { -0.8 } else { 0.7 }; }
            else if mv.is_tactical { sc += 0.75; }
            if mv.category != Category::Status {
                let mtype = if mv.is_tera_blast && (me.terastallized || terastallize) && me.tera_type != TYPE_NONE {
                    me.tera_type
                } else {
                    mv.move_type
                };
                sc += ((mv.base_power.max(60) as f32) / 100.0).min(1.2);
                if me.has_type(mtype)
                    || me.has_base_type(mtype)
                    || ((me.terastallized || terastallize) && me.tera_type == mtype)
                {
                    sc += 0.25;
                }
                if target > 0 {
                    let fsl = (target as usize - 1).min(1);
                    let fi = state.sides[1 - s].active[fsl];
                    if fi >= 0 && state.sides[1 - s].mons[fi as usize].alive() {
                        let foe = &state.sides[1 - s].mons[fi as usize];
                        let eff = if mtype == TYPE_STELLAR {
                            if foe.terastallized { 2.0 } else { 1.0 }
                        } else {
                            TYPE_CHART[mtype as usize][foe.types[0] as usize]
                                * TYPE_CHART[mtype as usize][foe.types[1] as usize]
                        };
                        if eff == 0.0 { sc -= 1.6; }
                        else if eff > 1.0 { sc += 0.5 * eff.log2(); }
                        else if eff < 1.0 { sc += 0.25 * eff.log2(); }
                    }
                }
            }
            sc.max(0.05)
        }
    }
}

fn build_joint_opts(
    state: &BattleState,
    dex: &Dex,
    s: usize,
    override_slots: Option<[Vec<SlotAction>; 2]>,
) -> Vec<JointOpt> {
    let slots = override_slots.unwrap_or_else(|| slot_options(state, dex, s));
    let p0s: Vec<f32> = slots[0].iter().map(|&a| single_prior(state, dex, s, 0, a)).collect();
    let p1s: Vec<f32> = slots[1].iter().map(|&a| single_prior(state, dex, s, 1, a)).collect();
    let mut raw: Vec<([SlotAction; 2], f32)> = Vec::with_capacity(slots[0].len() * slots[1].len());
    for (i, &a) in slots[0].iter().enumerate() {
        for (j, &b) in slots[1].iter().enumerate() {
            if !SlotAction::compatible(a, b) { continue; }
            let mut sc = p0s[i] + p1s[j];
            if a.switch_target().is_some() && b.switch_target().is_some() { sc -= 0.5; }
            raw.push(([a, b], sc));
        }
    }
    if raw.is_empty() {
        raw.push(([SlotAction::Pass, SlotAction::Pass], 1.0));
    }
    raw.sort_by(|x, y| y.1.total_cmp(&x.1));
    let max_s = raw[0].1;
    let exps: Vec<f32> = raw.iter().map(|r| ((r.1 - max_s) * 0.7).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-6);
    raw.into_iter()
        .zip(exps)
        .map(|((pair, _), e)| JointOpt { pair, prior: e / sum, n: 0, w: 0.0 })
        .collect()
}

fn pick_joint(list: &[JointOpt], visits: u32) -> usize {
    let limit = list.len().min((4.0 * (visits.max(1) as f32).sqrt()) as usize).max(10).min(list.len());
    let sqrt_n = (visits.max(1) as f32).sqrt();
    let ln_n = (visits.max(2) as f32).ln();
    let mut best = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for k in 0..limit {
        let o = &list[k];
        if o.n == 0 {
            return k;
        }
        let s = (o.w / o.n as f32) + 1.6 * o.prior * sqrt_n / (1.0 + o.n as f32) + 0.5 * (ln_n / o.n as f32).sqrt();
        if s > best_s {
            best_s = s;
            best = k;
        }
    }
    best
}

fn run_joint_mcts(
    root_state: &BattleState,
    dex: &Dex,
    ms: u64,
    max_iters: u32,
    rng: &mut Rng,
    p1_override: Option<[Vec<SlotAction>; 2]>,
) -> SearchResult {
    let root_eval = evaluate_doubles(root_state, dex);
    let mut nodes = Vec::with_capacity(4096);
    nodes.push(JointNode {
        visits: 0,
        sides: [
            build_joint_opts(root_state, dex, 0, p1_override),
            build_joint_opts(root_state, dex, 1, None),
        ],
        children: HashMap::new(),
    });
    let t0 = Instant::now();
    let mut iterations = 0u32;
    let mut path: Vec<(usize, [usize; 2])> = Vec::with_capacity(16);

    loop {
        if max_iters > 0 {
            if iterations >= max_iters {
                break;
            }
        } else if iterations & 63 == 0 && t0.elapsed().as_millis() as u64 >= ms {
            break;
        }
        let mut st = *root_state;
        let mut node_idx = 0usize;
        let mut score = None;
        path.clear();

        for _depth in 0..12 {
            let (p0, p1, acts) = {
                let nd = &nodes[node_idx];
                let p0 = pick_joint(&nd.sides[0], nd.visits);
                let p1 = pick_joint(&nd.sides[1], nd.visits);
                (p0, p1, [nd.sides[0][p0].pair, nd.sides[1][p1].pair])
            };
            path.push((node_idx, [p0, p1]));
            step(&mut st, dex, acts, rng);
            if let Some(term) = st.terminal() {
                score = Some(term);
                break;
            }
            let pk = ((p0 as u32) << 16) | (p1 as u32);
            let child_key = (pk, st.signature());
            if let Some(&ch) = nodes[node_idx].children.get(&child_key) {
                node_idx = ch;
            } else {
                let new_idx = nodes.len();
                nodes.push(JointNode {
                    visits: 0,
                    sides: [
                        build_joint_opts(&st, dex, 0, None),
                        build_joint_opts(&st, dex, 1, None),
                    ],
                    children: HashMap::new(),
                });
                nodes[node_idx].children.insert(child_key, new_idx);
                score = Some(sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009));
                break;
            }
        }
        let sc = score.unwrap_or_else(|| sigmoid(evaluate_doubles(&st, dex) - root_eval, 0.009));
        for &(ni, [p0, p1]) in &path {
            let nd = &mut nodes[ni];
            nd.visits += 1;
            nd.sides[0][p0].n += 1;
            nd.sides[0][p0].w += sc;
            nd.sides[1][p1].n += 1;
            nd.sides[1][p1].w += 1.0 - sc;
        }
        iterations += 1;
    }

    let root = &nodes[0];
    let total = root.sides[0].iter().map(|o| o.n).sum::<u32>().max(1) as f32;
    let mut joint_shares: Vec<(String, f32, u32, f32)> = root.sides[0]
        .iter()
        .filter(|o| o.n > 0)
        .map(|o| {
            (
                format!("{}, {}", o.pair[0].to_showdown_string(), o.pair[1].to_showdown_string()),
                o.n as f32 / total,
                o.n,
                o.w,
            )
        })
        .collect();
    joint_shares.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| (b.3 / b.2.max(1) as f32).total_cmp(&(a.3 / a.2.max(1) as f32))));
    let best = joint_shares
        .first()
        .map(|x| x.0.clone())
        .unwrap_or_else(|| "pass, pass".to_string());
    SearchResult {
        choice: best,
        iterations,
        slot_shares: [Vec::new(), Vec::new()],
        joint_shares,
    }
}

// ---------------------------------------------------------------- native Rust Team Preview (90 bring-4 options)
pub struct PreviewResult {
    pub choice: String,
    pub iterations: u32,
    pub options: Vec<(String, f32, u32, f32)>,
    pub foe_affinities: [f32; 6],
}

fn all_preview_90() -> Vec<[u8; 4]> {
    let mut out = Vec::with_capacity(90);
    for a in 0u8..6 {
        for b in (a + 1)..6 {
            let mut rest = [0u8; 4];
            let mut rn = 0;
            for x in 0u8..6 {
                if x != a && x != b {
                    rest[rn] = x;
                    rn += 1;
                }
            }
            for c in 0..4 {
                for d in (c + 1)..4 {
                    out.push([a, b, rest[c], rest[d]]);
                }
            }
        }
    }
    out
}

pub(crate) fn build_preview_battle(teams: &[[Mon; 6]; 2], dex: &Dex, p1: [u8; 4], p2: [u8; 4]) -> BattleState {
    let mut st = BattleState::default();
    let picks = [p1, p2];
    for s in 0..2 {
        st.sides[s].mon_count = 4;
        st.sides[s].active = [0, 1];
        for i in 0..4 {
            st.sides[s].mons[i] = teams[s][picks[s][i] as usize];
        }
    }
    // Trigger lead switch-in abilities (Intimidate, weather, terrain, Protosynthesis/Quark Drive) in Speed order
    let mut leads = [(0usize, 0usize, 0u16); 4];
    let mut ln = 0;
    for s in 0..2 {
        for sl in 0..2 {
            leads[ln] = (s, sl, st.sides[s].mons[sl].stats[5]);
            ln += 1;
        }
    }
    leads.sort_by(|a, b| b.2.cmp(&a.2));
    for &(s, sl, _) in &leads {
        run_switch_in(&mut st, dex, s, sl);
    }
    st
}

/// Post-switch-in Team Preview states for one pair of teams, one per (our lead pair, foe lead
/// pair), built on first use. Lead switch-in effects read and write only the four active Pokémon
/// and the field, never the bench (slots 2 and 3), so `get` copies the cached state and writes
/// each side's bench from `teams`; debug builds check the result against `build_preview_battle`.
/// Make one per search call.
pub(crate) struct PreviewBattleCache<'a> {
    teams: &'a [[Mon; 6]; 2],
    dex: &'a Dex,
    /// Index into `states` for each (p1 lead pair, p2 lead pair); a lead pair is `a * 6 + b`.
    slot: [u16; 36 * 36],
    states: Vec<BattleState>,
}

impl<'a> PreviewBattleCache<'a> {
    pub(crate) fn new(teams: &'a [[Mon; 6]; 2], dex: &'a Dex) -> Self {
        Self { teams, dex, slot: [u16::MAX; 36 * 36], states: Vec::new() }
    }

    pub(crate) fn get(&mut self, p1: [u8; 4], p2: [u8; 4]) -> BattleState {
        debug_assert!(p1[0] < 6 && p1[1] < 6 && p1[0] != p1[1], "bad p1 leads {p1:?}");
        debug_assert!(p2[0] < 6 && p2[1] < 6 && p2[0] != p2[1], "bad p2 leads {p2:?}");
        let key = (p1[0] as usize * 6 + p1[1] as usize) * 36 + p2[0] as usize * 6 + p2[1] as usize;
        if self.slot[key] == u16::MAX {
            self.slot[key] = self.states.len() as u16;
            self.states.push(build_preview_battle(self.teams, self.dex, p1, p2));
        }
        let mut st = self.states[self.slot[key] as usize];
        let picks = [p1, p2];
        for s in 0..2 {
            for i in 2..4 {
                st.sides[s].mons[i] = self.teams[s][picks[s][i] as usize];
            }
        }
        debug_assert_eq!(st, build_preview_battle(self.teams, self.dex, p1, p2), "options {p1:?} vs {p2:?}");
        st
    }
}

fn greedy_turn(state: &mut BattleState, dex: &Dex, rng: &mut Rng) {
    let mut acts = [[SlotAction::Pass; 2]; 2];
    for s in 0..2 {
        let fixed = slot_options_fixed(state, dex, s);
        let slots = [fixed[0].as_slice(), fixed[1].as_slice()];
        let mut best_a = slots[0][0];
        let mut best_sa = f32::NEG_INFINITY;
        for &a in slots[0] {
            let sc = single_prior(state, dex, s, 0, a) + rng.next_f32() * 0.4;
            if sc > best_sa { best_sa = sc; best_a = a; }
        }
        let mut best_b = slots[1][0];
        let mut best_sb = f32::NEG_INFINITY;
        for &b in slots[1] {
            if !SlotAction::compatible(best_a, b) { continue; }
            let sc = single_prior(state, dex, s, 1, b) + rng.next_f32() * 0.4;
            if sc > best_sb { best_sb = sc; best_b = b; }
        }
        acts[s] = [best_a, best_b];
    }
    step(state, dex, acts, rng);
}

pub fn run_preview_search(
    teams: &[[Mon; 6]; 2],
    dex: &Dex,
    mode: SearchMode,
    ms: u64,
    max_iters: u32,
    seed: u64,
) -> PreviewResult {
    let opts = all_preview_90();
    let n_opts = opts.len();
    let mut n = [[0u32; 90]; 2];
    let mut w = [[0.0f32; 90]; 2];
    let mut visits = 0u32;
    let mut rng = Rng::new(seed);
    let t0 = Instant::now();
    let is_flat = matches!(mode, SearchMode::FlatMonteCarlo);
    let is_rollout = matches!(mode, SearchMode::FlatMonteCarlo | SearchMode::UctRollout);
    let use_singles = matches!(mode, SearchMode::FoulPlay | SearchMode::FoulPlayDet);
    let mut battles = PreviewBattleCache::new(teams, dex);

    loop {
        if max_iters > 0 {
            if visits >= max_iters {
                break;
            }
        } else if visits & 31 == 0 && t0.elapsed().as_millis() as u64 >= ms {
            break;
        }
        let mut p = [0usize; 2];
        for s in 0..2 {
            if is_flat {
                p[s] = rng.gen_range(n_opts);
            } else {
                let ln_n = (visits.max(1) as f32).ln();
                let mut best = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                let mut unv = None;
                for k in 0..n_opts {
                    if n[s][k] == 0 {
                        unv = Some(k);
                        break;
                    }
                    let sc = (w[s][k] / n[s][k] as f32) + (1.414 * (ln_n / n[s][k] as f32).sqrt());
                    if sc > best_s { best_s = sc; best = k; }
                }
                p[s] = unv.unwrap_or(best);
            }
        }
        let mut st = battles.get(opts[p[0]], opts[p[1]]);
        let sc = if is_rollout {
            random_playout(&mut st, dex, &mut rng, 45);
            st.terminal().unwrap_or_else(|| sigmoid(evaluate_doubles_preview(&st, dex), 0.009))
        } else {
            // 3 tactical turns to capture lead interactions (Fake Out, Tailwind, Trick Room, KOs) + static eval
            for _ in 0..3 {
                if st.terminal().is_some() { break; }
                greedy_turn(&mut st, dex, &mut rng);
            }
            st.terminal().unwrap_or_else(|| {
                if use_singles {
                    sigmoid(evaluate_singles_preview(&st, dex), 0.0125)
                } else {
                    sigmoid(evaluate_doubles_preview(&st, dex), 0.009)
                }
            })
        };
        visits += 1;
        n[0][p[0]] += 1;
        w[0][p[0]] += sc;
        n[1][p[1]] += 1;
        w[1][p[1]] += 1.0 - sc;
    }

    let total0 = visits.max(1) as f32;
    let mut foe_aff = [0.0f32; 6];
    for k in 0..n_opts {
        let sh = n[1][k] as f32 / total0;
        for &idx in &opts[k] {
            foe_aff[idx as usize] += sh;
        }
    }
    let mut options: Vec<(String, f32, u32, f32)> = (0..n_opts)
        .map(|k| {
            let o = opts[k];
            let ch = format!("team {}{}{}{}", o[0] + 1, o[1] + 1, o[2] + 1, o[3] + 1);
            (ch, n[0][k] as f32 / total0, n[0][k], w[0][k])
        })
        .collect();
    if is_flat {
        options.sort_by(|a, b| {
            let ma = if a.2 > 0 { a.3 / a.2 as f32 } else { -1.0 };
            let mb = if b.2 > 0 { b.3 / b.2 as f32 } else { -1.0 };
            mb.total_cmp(&ma)
        });
    } else {
        options.sort_by(|a, b| {
            b.2.cmp(&a.2).then_with(|| {
                let ma = if a.2 > 0 { a.3 / a.2 as f32 } else { 0.0 };
                let mb = if b.2 > 0 { b.3 / b.2 as f32 } else { 0.0 };
                mb.total_cmp(&ma)
            })
        });
    }
    let choice = if matches!(mode, SearchMode::FoulPlay) {
        let top = options[0].2 as f32;
        let near: Vec<&(String, f32, u32, f32)> = options.iter().filter(|o| o.2 as f32 >= top * 0.75).collect();
        let sum: f32 = near.iter().map(|o| o.2 as f32).sum();
        let mut r = rng.next_f32() * sum;
        let mut sel = &near[0].0;
        for o in &near {
            r -= o.2 as f32;
            if r <= 0.0 { sel = &o.0; break; }
        }
        sel.clone()
    } else {
        options[0].0.clone()
    };

    PreviewResult {
        choice,
        iterations: visits,
        options,
        foe_affinities: foe_aff,
    }
}

// ---------------------------------------------------------------- leads-first Team Preview search
// Two stages instead of one UCB over 90 bring-4 options per side:
//   1. each side runs UCB over its 15 lead pairs; each iteration draws each side's back pair uniformly;
//   2. each side's most-visited lead pair is fixed and each side runs UCB over its 6 back pairs.
// The two lead pairs explain most of the preview score, so 15 options reach a stable pick at far fewer
// iterations than 90 do. Uses the same 3-greedy-turn scorer as run_preview_search.

/// Stage 1 budget of the leads-first preview search (iterations over lead pairs).
pub const PREVIEW_LEAD_ITERS: u32 = 2_500;
/// Stage 2 budget of the leads-first preview search (iterations over back pairs of the top lead pair).
pub const PREVIEW_BACK_ITERS: u32 = 500;
/// Largest accepted budget per stage (about 2 s of search on this laptop).
pub const PREVIEW_STAGE_ITERS_MAX: u32 = 1_000_000;

/// UCB pick with the same rule as run_preview_search: first unvisited option, else highest
/// mean + 1.414 * sqrt(ln(visits) / n), first index on ties.
fn ucb_pick(n: &[u32], w: &[f32], visits: u32) -> usize {
    let ln_n = (visits.max(1) as f32).ln();
    let mut best = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for k in 0..n.len() {
        if n[k] == 0 {
            return k;
        }
        let sc = (w[k] / n[k] as f32) + (1.414 * (ln_n / n[k] as f32).sqrt());
        if sc > best_s { best_s = sc; best = k; }
    }
    best
}

/// Most-visited index; ties go to the higher mean score, then the lower index.
fn most_visited(n: &[u32], w: &[f32]) -> usize {
    let mean = |k: usize| if n[k] > 0 { w[k] / n[k] as f32 } else { 0.0 };
    let mut best = 0usize;
    for k in 1..n.len() {
        if n[k] > n[best] || (n[k] == n[best] && mean(k) > mean(best)) {
            best = k;
        }
    }
    best
}

/// Visit counts and summed scores of one leads-first search, per side (0 = us, 1 = foe; each side's
/// scores are from its own perspective). Option k of all_preview_90 has lead pair k / 6, back pair k % 6.
pub(crate) struct LeadsFirstStats {
    pub lead_iters: u32,
    pub back_iters: u32,
    pub lead_n: [[u32; 15]; 2],
    pub lead_w: [[f32; 15]; 2],
    /// stage 2: back pairs of the top lead pair
    pub back_n: [[u32; 6]; 2],
    pub back_w: [[f32; 6]; 2],
    /// stage 1: how often each back pair index was drawn, over all lead pairs
    pub stage1_back_n: [[u32; 6]; 2],
    /// every simulation of each bring-4 option, both stages
    pub opt_n: [[u32; 90]; 2],
    pub opt_w: [[f32; 90]; 2],
    pub top_lead: [usize; 2],
}

impl LeadsFirstStats {
    /// Estimated probability that side `s` brings option k: lead pair's stage 1 visit share times the
    /// back pair's share given that lead (stage 2 visit share for the top lead pair; 1/6 for other lead
    /// pairs, whose back pairs were only drawn at random). Sums to 1 over the 90 options.
    pub fn share(&self, s: usize, k: usize) -> f32 {
        let (l, b) = (k / 6, k % 6);
        let back_share =
            if l == self.top_lead[s] { self.back_n[s][b] as f32 / self.back_iters as f32 } else { 1.0 / 6.0 };
        self.lead_n[s][l] as f32 / self.lead_iters as f32 * back_share
    }
}

/// The two-stage search itself. `lead_iters` must be at least 15 and `back_iters` at least 6.
pub(crate) fn leads_first_stats(
    teams: &[[Mon; 6]; 2],
    dex: &Dex,
    use_singles: bool,
    lead_iters: u32,
    back_iters: u32,
    rng: &mut Rng,
) -> LeadsFirstStats {
    let opts = all_preview_90();
    let mut cache = PreviewBattleCache::new(teams, dex);
    let mut st = LeadsFirstStats {
        lead_iters,
        back_iters,
        lead_n: [[0; 15]; 2],
        lead_w: [[0.0; 15]; 2],
        back_n: [[0; 6]; 2],
        back_w: [[0.0; 6]; 2],
        stage1_back_n: [[0; 6]; 2],
        opt_n: [[0; 90]; 2],
        opt_w: [[0.0; 90]; 2],
        top_lead: [0; 2],
    };
    for it in 0..lead_iters.saturating_add(back_iters) {
        let stage1 = it < lead_iters;
        if it == lead_iters {
            for s in 0..2 {
                st.top_lead[s] = most_visited(&st.lead_n[s], &st.lead_w[s]);
            }
        }
        let mut lead = [0usize; 2];
        let mut back = [0usize; 2];
        for s in 0..2 {
            if stage1 {
                lead[s] = ucb_pick(&st.lead_n[s], &st.lead_w[s], it);
                back[s] = rng.gen_range(6);
            } else {
                lead[s] = st.top_lead[s];
                back[s] = ucb_pick(&st.back_n[s], &st.back_w[s], it - lead_iters);
            }
        }
        let p = [lead[0] * 6 + back[0], lead[1] * 6 + back[1]];
        let mut battle = cache.get(opts[p[0]], opts[p[1]]);
        for _ in 0..3 {
            if battle.terminal().is_some() { break; }
            greedy_turn(&mut battle, dex, rng);
        }
        let sc = battle.terminal().unwrap_or_else(|| {
            if use_singles {
                sigmoid(evaluate_singles_preview(&battle, dex), 0.0125)
            } else {
                sigmoid(evaluate_doubles_preview(&battle, dex), 0.009)
            }
        });
        for s in 0..2 {
            let v = if s == 0 { sc } else { 1.0 - sc };
            if stage1 {
                st.lead_n[s][lead[s]] += 1;
                st.lead_w[s][lead[s]] += v;
                st.stage1_back_n[s][back[s]] += 1;
            } else {
                st.back_n[s][back[s]] += 1;
                st.back_w[s][back[s]] += v;
            }
            st.opt_n[s][p[s]] += 1;
            st.opt_w[s][p[s]] += v;
        }
    }
    st
}

/// Leads-first Team Preview search for the modes that score with 3 greedy turns (every mode except
/// FlatMonteCarlo and UctRollout). `lead_iters` / `back_iters` of 0 use PREVIEW_LEAD_ITERS /
/// PREVIEW_BACK_ITERS; other values are clamped to 15..=PREVIEW_STAGE_ITERS_MAX / 6..=that cap so every
/// option is tried once.
///
/// Output, in the same shape as run_preview_search:
/// - options: only the 6 options of our top lead pair, the only back pairs stage 2 searched, so no pick
///   (engine or JS, with any number of samples) can name a back pair no search looked at. share =
///   LeadsFirstStats::share (lead share x back share), so the 6 shares sum to the top lead pair's share
///   and compare across samples. n / w count every simulation of that bring-4 in either stage. Sorted by
///   share, then mean score.
/// - foe_affinities: per foe Pokémon, the sum of the foe side's shares over all 90 options that bring
///   it. Sums to 4; each value is in (0, 1].
/// - choice: options[0]; for FoulPlay, a share-weighted draw among options with at least 75% of the
///   top share, as run_preview_search does with visit counts.
pub fn run_preview_leads_first(
    teams: &[[Mon; 6]; 2],
    dex: &Dex,
    mode: SearchMode,
    lead_iters: u32,
    back_iters: u32,
    seed: u64,
) -> PreviewResult {
    let budget = |v: u32, default: u32, min: u32| if v == 0 { default } else { v.clamp(min, PREVIEW_STAGE_ITERS_MAX) };
    let lead_iters = budget(lead_iters, PREVIEW_LEAD_ITERS, 15);
    let back_iters = budget(back_iters, PREVIEW_BACK_ITERS, 6);
    let opts = all_preview_90();
    let use_singles = matches!(mode, SearchMode::FoulPlay | SearchMode::FoulPlayDet);
    let mut rng = Rng::new(seed);
    let st = leads_first_stats(teams, dex, use_singles, lead_iters, back_iters, &mut rng);

    let mut foe_aff = [0.0f32; 6];
    for k in 0..90 {
        let sh = st.share(1, k);
        for &idx in &opts[k] {
            foe_aff[idx as usize] += sh;
        }
    }
    let mut options: Vec<(String, f32, u32, f32)> = (st.top_lead[0] * 6..st.top_lead[0] * 6 + 6)
        .map(|k| {
            let o = opts[k];
            let ch = format!("team {}{}{}{}", o[0] + 1, o[1] + 1, o[2] + 1, o[3] + 1);
            (ch, st.share(0, k), st.opt_n[0][k], st.opt_w[0][k])
        })
        .collect();
    options.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| {
            let ma = if a.2 > 0 { a.3 / a.2 as f32 } else { 0.0 };
            let mb = if b.2 > 0 { b.3 / b.2 as f32 } else { 0.0 };
            mb.total_cmp(&ma)
        })
    });
    let choice = if matches!(mode, SearchMode::FoulPlay) {
        let top = options[0].1;
        let near: Vec<&(String, f32, u32, f32)> = options.iter().filter(|o| o.1 >= top * 0.75).collect();
        let sum: f32 = near.iter().map(|o| o.1).sum();
        let mut r = rng.next_f32() * sum;
        let mut sel = &near[0].0;
        for o in &near {
            r -= o.1;
            if r <= 0.0 { sel = &o.0; break; }
        }
        sel.clone()
    } else {
        options[0].0.clone()
    };

    PreviewResult {
        choice,
        iterations: lead_iters.saturating_add(back_iters),
        options,
        foe_affinities: foe_aff,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opt(action: SlotAction, n: u32) -> OptStat {
        OptStat { action, n, w: 0.0 }
    }
    fn mv(i: u8) -> SlotAction {
        SlotAction::Move { move_idx: i, target: 1, mega: false, terastallize: false }
    }

    #[test]
    fn early_stop_needs_a_lead_larger_than_the_iterations_left() {
        let list = [opt(mv(0), 600), opt(mv(1), 300), opt(mv(2), 100)];
        assert_eq!(root_slot_decided(&list, None, 300), None, "a tie at the end must stay open");
        assert_eq!(root_slot_decided(&list, None, 299), Some(mv(0)));
    }

    #[test]
    fn early_stop_decides_a_single_option_at_once() {
        assert_eq!(root_slot_decided(&[opt(SlotAction::Switch(2), 0)], None, 30_000), Some(SlotAction::Switch(2)));
    }

    #[test]
    fn early_stop_ignores_options_incompatible_with_the_partner() {
        // Switching to the partner's switch-in is excluded, so the runner-up decides alone.
        let list = [opt(SlotAction::Switch(2), 900), opt(mv(0), 10), opt(mv(1), 5)];
        assert_eq!(root_slot_decided(&list, Some(SlotAction::Switch(2)), 4), Some(mv(0)));
        assert_eq!(root_slot_decided(&list, Some(SlotAction::Switch(2)), 5), None);
    }

    #[test]
    fn early_stop_leaves_a_pass_beside_a_pass_open() {
        let list = [opt(SlotAction::Pass, 900), opt(SlotAction::Switch(2), 10)];
        assert_eq!(root_slot_decided(&list, Some(SlotAction::Pass), 0), None);
        assert_eq!(root_slot_decided(&[opt(SlotAction::Pass, 0)], Some(SlotAction::Pass), 9), Some(SlotAction::Pass));
    }
}
