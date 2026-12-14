//! Legal per-slot options derived directly from `showdown_core::BattleCore`.
//!
//! Ported from `showdown-rs/crates/showdown-foulplay/src/options.rs` and matches
//! `foul_play_doubles.cjs::slotOptions`.

use poke_engine_doubles::sim::{parse_slot_action, SlotAction};
use showdown_core::battle::BattleCore;
use showdown_core::dex::{ConditionId, Dex, MoveId, MoveTarget, Type};
use showdown_core::dex_gen::move_id;
use showdown_core::rng::RngSource;
use showdown_core::state::{ChoiceKind, ChosenSlot, RequestState, NO_SLOT};
use showdown_core::{BattleLog, EventHook};

/// Ally-targetable spread-or-single moves (`foul_play_doubles.cjs:196`).
const ALLY_TARGET_MOVES: [&str; 11] = [
    "pollenpuff",
    "healpulse",
    "floralhealing",
    "skillswap",
    "decorate",
    "afteryou",
    "instruct",
    "beatup",
    "acupressure",
    "coaching",
    "quash",
];

const STRUGGLE_SLOT: u8 = 0xFE;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotOpt {
    pub slot: ChosenSlot,
    pub pe_action: SlotAction,
    pub choice: String,
    pub optional_pass: bool,
}

impl SlotOpt {
    fn new(slot: ChosenSlot, choice: String) -> Self {
        let pe_action = parse_slot_action(&choice);
        Self {
            slot,
            pe_action,
            choice,
            optional_pass: false,
        }
    }

    fn pass() -> Self {
        Self::new(
            ChosenSlot {
                kind: ChoiceKind::Pass,
                ..ChosenSlot::default()
            },
            "pass".to_owned(),
        )
    }

    #[inline]
    pub fn compatible(&self, other: &SlotOpt) -> bool {
        let a = &self.slot;
        let b = &other.slot;
        !(a.kind == ChoiceKind::Switch && b.kind == ChoiceKind::Switch && a.index == b.index)
            && !(a.mega && b.mega)
            && !(a.terastallize && b.terastallize)
            && !(self.optional_pass && other.optional_pass)
    }
}

fn living<L: BattleLog, R: RngSource, H: EventHook + Default>(
    core: &BattleCore<L, R, H>,
    side: u8,
    pos: u8,
) -> bool {
    core.state.active_mon(side, pos).is_some()
}

fn bench_positions<L: BattleLog, R: RngSource, H: EventHook + Default>(
    core: &BattleCore<L, R, H>,
    side: u8,
) -> Vec<(u8, u8)> {
    let sd = &core.state.sides[side as usize];
    let per_half = core.state.format.active_per_half as usize;
    (per_half..sd.team_len as usize)
        .filter_map(|pos| {
            let slot = sd.order[pos];
            let m = &sd.pokemon[slot as usize];
            (!m.fainted && m.hp > 0 && !m.is_active).then_some((pos as u8 + 1, slot))
        })
        .collect()
}

/// Legal slot options for `side`'s active request, or `None` when `side` has nothing to choose (`wait`).
pub fn slot_options<L: BattleLog, R: RngSource, H: EventHook + Default>(
    core: &BattleCore<L, R, H>,
    side: u8,
) -> Option<[Vec<SlotOpt>; 2]> {
    match core.state.request_state {
        RequestState::Switch => switch_options(core, side),
        RequestState::Move => Some([move_options(core, side, 0), move_options(core, side, 1)]),
        _ => None,
    }
}

fn switch_options<L: BattleLog, R: RngSource, H: EventHook + Default>(
    core: &BattleCore<L, R, H>,
    side: u8,
) -> Option<[Vec<SlotOpt>; 2]> {
    let sd = &core.state.sides[side as usize];
    let must: [bool; 2] = [0, 1].map(|pos| {
        let slot = sd.active[pos];
        slot == NO_SLOT || sd.pokemon[slot as usize].switch_flag
    });
    if !must.iter().any(|&m| m) {
        return None;
    }
    let bench = bench_positions(core, side);
    if bench.is_empty() {
        return None;
    }
    let short = bench.len() < must.iter().filter(|&&m| m).count();
    Some([0, 1].map(|pos| {
        if !must[pos] {
            return vec![SlotOpt::pass()];
        }
        let mut out: Vec<SlotOpt> = bench
            .iter()
            .map(|&(n, slot)| {
                SlotOpt::new(
                    ChosenSlot {
                        kind: ChoiceKind::Switch,
                        index: slot,
                        ..ChosenSlot::default()
                    },
                    format!("switch {n}"),
                )
            })
            .collect();
        if out.is_empty() {
            out.push(SlotOpt::pass());
        } else if short {
            let mut p = SlotOpt::pass();
            p.optional_pass = true;
            out.push(p);
        }
        out
    }))
}

fn move_options<L: BattleLog, R: RngSource, H: EventHook + Default>(
    core: &BattleCore<L, R, H>,
    side: u8,
    pos: u8,
) -> Vec<SlotOpt> {
    let st = &core.state;
    let Some(r) = st.active_mon(side, pos) else {
        return vec![SlotOpt::pass()];
    };
    let m = st.mon(r);
    if st.vols(r).contains(ConditionId::Commanding) {
        return vec![SlotOpt::pass()];
    }
    let sd = &st.sides[side as usize];
    let lock = core.locked_move(r);
    let mut moves: Vec<(usize, MoveId, u8)> = Vec::with_capacity(4);
    let mut locked_or_struggle = lock.is_some();
    if let Some((lm, _)) = lock {
        let idx = (0..m.move_count as usize)
            .find(|&i| m.moves[i].id == lm)
            .map(|i| i as u8)
            .unwrap_or(STRUGGLE_SLOT);
        moves.push((1, lm, idx));
    } else {
        for i in 0..m.move_count as usize {
            let ms = m.moves[i];
            if ms.pp == 0 || ms.disabled || core.move_disabled_reason(r, ms.id).is_some() {
                continue;
            }
            moves.push((i + 1, ms.id, i as u8));
        }
        if moves.is_empty() {
            moves.push((1, move_id::STRUGGLE, STRUGGLE_SLOT));
            locked_or_struggle = true;
        }
    }

    let can_mega = !locked_or_struggle && core.can_mega_evo(r).is_some();
    let can_tera =
        !locked_or_struggle && m.can_tera() && !sd.tera_used && m.terastallized == Type::None;
    let foes: Vec<i8> = (0..2u8)
        .filter(|&f| living(core, 1 - side, f))
        .map(|f| f as i8 + 1)
        .collect();
    let ally_pos = 1 - pos;
    let ally_alive = living(core, side, ally_pos);
    let ally_loc = -(ally_pos as i8 + 1);
    let self_loc = -(pos as i8 + 1);
    let mut out = Vec::new();

    for &(n, mid, index) in &moves {
        let target = if mid.is_none() {
            MoveTarget::SelfTarget
        } else {
            core.request_move_target(r, mid)
        };
        let targets: Vec<i8> = match target {
            MoveTarget::Normal | MoveTarget::Any | MoveTarget::AdjacentFoe => {
                let mut t = if foes.is_empty() { vec![1] } else { foes.clone() };
                if ally_alive && ALLY_TARGET_MOVES.contains(&Dex::move_data(mid).id) {
                    t.push(ally_loc);
                }
                t
            }
            MoveTarget::AdjacentAlly => {
                if !ally_alive {
                    continue;
                }
                vec![ally_loc]
            }
            MoveTarget::AdjacentAllyOrSelf => {
                if ally_alive {
                    vec![self_loc, ally_loc]
                } else {
                    vec![self_loc]
                }
            }
            _ => vec![0],
        };
        for t in targets {
            let base = if t != 0 {
                format!("move {n} {t}")
            } else {
                format!("move {n}")
            };
            let slot = ChosenSlot {
                kind: ChoiceKind::Move,
                index,
                target_loc: t,
                mega: false,
                terastallize: false,
            };
            out.push(SlotOpt::new(slot, base.clone()));
            if can_mega {
                out.push(SlotOpt::new(ChosenSlot { mega: true, ..slot }, format!("{base} mega")));
            }
            if can_tera {
                out.push(SlotOpt::new(
                    ChosenSlot {
                        terastallize: true,
                        ..slot
                    },
                    format!("{base} terastallize"),
                ));
            }
        }
    }

    let trapped = lock.is_some() || core.is_trapped(r);
    if !trapped {
        for (n, slot) in bench_positions(core, side) {
            out.push(SlotOpt::new(
                ChosenSlot {
                    kind: ChoiceKind::Switch,
                    index: slot,
                    ..ChosenSlot::default()
                },
                format!("switch {n}"),
            ));
        }
    }

    if out.is_empty() {
        out.push(SlotOpt::new(
            ChosenSlot {
                kind: ChoiceKind::Move,
                index: 0,
                ..ChosenSlot::default()
            },
            "move 1".to_owned(),
        ));
    }
    out
}
