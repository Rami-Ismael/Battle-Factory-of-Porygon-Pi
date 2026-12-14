//! Pure-Rust battle loop running `showdown_core::BattleCore` as referee and
//! `poke_engine_doubles` in-memory search for each player's partial-information view.

use crate::bridge::{build_preview_teams, build_search_state};
use crate::dex_util::normalize_format_id;
use crate::options::{slot_options, SlotOpt};
use crate::paste::{parse_paste, validate_battle_team, OtsSet};
use crate::spreads::{weighted_pick, Mulberry32, Spreads};
use crate::tracker::PublicTracker;
use poke_engine_doubles::dex::Dex as PeDex;
use poke_engine_doubles::search::{
    run_preview_leads_first, run_preview_search, run_search, PreviewResult, SearchMode,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use showdown_core::battle::BattleCore;
use showdown_core::format::SetConfig;
use showdown_core::rng::Gen5Lcg;
use showdown_core::state::RequestState;
use showdown_core::NoHook;
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Copy, Clone)]
pub struct BattleResources<'a> {
    pub spreads: &'a Spreads,
    pub pe_dex: &'a PeDex,
}

struct DecisionCtx<'a> {
    foe_ots: &'a [OtsSet],
    res: &'a BattleResources<'a>,
}

const MAX_TURNS: u16 = 150;
const MAX_STEPS: u32 = 2500;

fn default_policy() -> String {
    "rust_foulplay_det".to_owned()
}
fn default_samples() -> usize {
    1
}
fn default_ms() -> u64 {
    1000
}

#[derive(Clone, Debug, Deserialize)]
pub struct PlayerSpec {
    #[serde(default = "default_policy")]
    pub policy: String,
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default = "default_ms")]
    pub ms: u64,
    #[serde(default = "default_ms", rename = "previewMs")]
    pub preview_ms: u64,
    #[serde(default)]
    pub iterations: u32,
    #[serde(default, rename = "previewIterations")]
    pub preview_iterations: Option<u32>,
    #[serde(default, rename = "previewLeadsFirst")]
    pub preview_leads_first: bool,
    #[serde(default, rename = "previewLeadIters")]
    pub preview_lead_iters: u32,
    #[serde(default, rename = "previewBackIters")]
    pub preview_back_iters: u32,
    #[serde(default, rename = "lazyExpand")]
    pub lazy_expand: bool,
    #[serde(default, rename = "earlyStop")]
    pub early_stop: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AgentStats {
    pub decisions: u32,
    pub iterations: u32,
    pub fallbacks: u32,
    #[serde(rename = "failedSamples")]
    pub failed_samples: u32,
    pub rejected: Vec<String>,
    pub ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SideStatsOut {
    pub p1: AgentStats,
    pub p2: AgentStats,
}

#[derive(Clone, Debug, Serialize)]
pub struct BattleOutcome {
    pub winner: Option<&'static str>,
    pub turns: u16,
    pub ms: f64,
    pub stats: SideStatsOut,
}

/// Exact match to `foul_play_doubles_runner.cjs:23-26` SHA-256 seed expansion.
pub fn sha256_seed4(n: u64) -> [u16; 4] {
    let digest = Sha256::digest(n.to_string().as_bytes());
    [
        u16::from_be_bytes([digest[0], digest[1]]),
        u16::from_be_bytes([digest[2], digest[3]]),
        u16::from_be_bytes([digest[4], digest[5]]),
        u16::from_be_bytes([digest[6], digest[7]]),
    ]
}

fn sub_policy(policy: &str) -> &str {
    policy.strip_prefix("rust_").unwrap_or(policy)
}

#[derive(Clone)]
struct AggChoice {
    choice: String,
    opt: Option<SlotOpt>,
    share: f64,
    n: u32,
    w: f64,
}

fn pick_from_agg(entries: Vec<AggChoice>, sub_pol: &str, rng: &mut Mulberry32) -> String {
    if entries.is_empty() {
        return "default".to_owned();
    }
    if sub_pol == "montecarlo" {
        return entries
            .into_iter()
            .min_by(|a, b| {
                let ma = if a.n > 0 { a.w / a.n as f64 } else { -1.0 };
                let mb = if b.n > 0 { b.w / b.n as f64 } else { -1.0 };
                mb.total_cmp(&ma).then_with(|| a.choice.cmp(&b.choice))
            })
            .map(|e| e.choice)
            .unwrap_or_else(|| "default".to_owned());
    }
    let mut sorted = entries;
    sorted.sort_by(|a, b| {
        b.share
            .total_cmp(&a.share)
            .then_with(|| {
                let ma = if a.n > 0 { a.w / a.n as f64 } else { 0.0 };
                let mb = if b.n > 0 { b.w / b.n as f64 } else { 0.0 };
                mb.total_cmp(&ma)
            })
            .then_with(|| a.choice.cmp(&b.choice))
    });
    if sub_pol == "foulplay" {
        let cutoff = sorted[0].share * 0.75;
        let near: Vec<AggChoice> = sorted.into_iter().filter(|e| e.share >= cutoff).collect();
        return weighted_pick(&near, |e| e.share.max(1e-9), rng).choice.clone();
    }
    sorted.into_iter().next().map(|e| e.choice).unwrap_or_else(|| "default".to_owned())
}

fn pick_random_preview(team_len: usize, pick_len: usize, rng: &mut Mulberry32) -> String {
    let mut pool: Vec<usize> = (1..=team_len).collect();
    let mut chosen = Vec::with_capacity(pick_len);
    for _ in 0..pick_len.min(team_len) {
        let idx = rng.gen_range(pool.len());
        chosen.push(pool.remove(idx));
    }
    let digits: String = chosen.iter().map(|i| i.to_string()).collect();
    format!("team {digits}")
}

fn decide_preview<H: showdown_core::EventHook + Default>(
    core: &BattleCore<PublicTracker, Gen5Lcg, H>,
    side: usize,
    spec: &PlayerSpec,
    ctx: &DecisionCtx<'_>,
    rng: &mut Mulberry32,
    stats: &mut AgentStats,
) -> (String, Option<[f32; 6]>) {
    let t0 = Instant::now();
    stats.decisions += 1;
    let sub_pol = sub_policy(&spec.policy);
    if spec.policy == "random" {
        let len = core.state.sides[side].team_len as usize;
        let pick = if core.state.format.picked_team_size > 0 {
            core.state.format.picked_team_size as usize
        } else {
            len
        };
        let choice = pick_random_preview(len, pick, rng);
        stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
        return (choice, None);
    }

    let samples = spec.samples.max(1);
    let mode = SearchMode::from_str(sub_pol);
    let greedy_scored = !matches!(mode, SearchMode::FlatMonteCarlo | SearchMode::UctRollout);
    let preview_iters = spec.preview_iterations.unwrap_or(spec.iterations);
    let mut results: Vec<PreviewResult> = Vec::with_capacity(samples);

    for _ in 0..samples {
        let teams = build_preview_teams(core, side, ctx.foe_ots, ctx.res.spreads, rng, ctx.res.pe_dex);
        let seed = rng.next_u32_seed();
        let res = if spec.preview_leads_first && greedy_scored {
            run_preview_leads_first(
                &teams,
                ctx.res.pe_dex,
                mode,
                spec.preview_lead_iters,
                spec.preview_back_iters,
                seed,
            )
        } else {
            run_preview_search(
                &teams,
                ctx.res.pe_dex,
                mode,
                spec.preview_ms.max(1),
                preview_iters,
                seed,
            )
        };
        stats.iterations += res.iterations;
        results.push(res);
    }

    if results.is_empty() {
        stats.fallbacks += 1;
        stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
        return ("team 1234".to_owned(), None);
    }

    let mut aff = [0.0f32; 6];
    let inv = 1.0 / (results.len() as f32);
    for r in &results {
        for (dst, &v) in aff.iter_mut().zip(r.foe_affinities.iter()) {
            *dst += v * inv;
        }
    }

    let my_team_len = core.state.sides[side].team_len as usize;
    let preview_choice_valid = |choice: &str| -> bool {
        let Some(digits) = choice.strip_prefix("team ") else {
            return false;
        };
        if digits.is_empty() || digits.len() > my_team_len {
            return false;
        }
        let mut seen = 0u16;
        for b in digits.bytes() {
            if !b.is_ascii_digit() {
                return false;
            }
            let d = (b - b'0') as usize;
            if d == 0 || d > my_team_len {
                return false;
            }
            let bit = 1u16 << d;
            if (seen & bit) != 0 {
                return false;
            }
            seen |= bit;
        }
        true
    };

    let mut agg: BTreeMap<String, AggChoice> = BTreeMap::new();
    for r in &results {
        for (choice, share, n, w) in r.options.iter().take(20) {
            if !preview_choice_valid(choice) {
                continue;
            }
            let entry = agg.entry(choice.clone()).or_insert_with(|| AggChoice {
                choice: choice.clone(),
                opt: None,
                share: 0.0,
                n: 0,
                w: 0.0,
            });
            entry.share += (*share as f64) / (results.len() as f64);
            entry.n += *n;
            entry.w += *w as f64;
        }
    }
    let choice = if agg.is_empty() {
        if preview_choice_valid(&results[0].choice) {
            results[0].choice.clone()
        } else {
            let pick_len = core.state.format.picked_team_size.max(1).min(my_team_len as u8);
            let digits: String = (1..=pick_len).map(|i| i.to_string()).collect();
            format!("team {digits}")
        }
    } else {
        pick_from_agg(agg.into_values().collect(), sub_pol, rng)
    };
    stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
    (choice, Some(aff))
}

fn decide_turn<H: showdown_core::EventHook + Default>(
    core: &BattleCore<PublicTracker, Gen5Lcg, H>,
    side: usize,
    spec: &PlayerSpec,
    foe_affinities: Option<&[f32; 6]>,
    ctx: &DecisionCtx<'_>,
    rng: &mut Mulberry32,
    stats: &mut AgentStats,
) -> Option<String> {
    let my_opts = slot_options(core, side as u8)?;
    let t0 = Instant::now();
    stats.decisions += 1;
    let sub_pol = sub_policy(&spec.policy);

    if my_opts[0].len() == 1 && my_opts[1].len() == 1 {
        let choice = format!("{}, {}", my_opts[0][0].choice, my_opts[1][0].choice);
        stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
        return Some(choice);
    }

    if spec.policy == "random" {
        let i0 = rng.gen_range(my_opts[0].len());
        let o0 = &my_opts[0][i0];
        let compat: Vec<&SlotOpt> = my_opts[1].iter().filter(|o1| o1.compatible(o0)).collect();
        let o1 = if compat.is_empty() {
            &my_opts[1][rng.gen_range(my_opts[1].len())]
        } else {
            compat[rng.gen_range(compat.len())]
        };
        let choice = format!("{}, {}", o0.choice, o1.choice);
        stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
        return Some(choice);
    }

    let samples = spec.samples.max(1);
    let mode = SearchMode::from_str(sub_pol);
    let is_joint = sub_pol == "foulplay_joint";
    let early_stop = (spec.iterations > 0 && samples == 1) || spec.early_stop;
    let base_override = [
        my_opts[0].iter().map(|o| o.pe_action).collect::<Vec<_>>(),
        my_opts[1].iter().map(|o| o.pe_action).collect::<Vec<_>>(),
    ];

    let mut search_results = Vec::with_capacity(samples);
    for _ in 0..samples {
        let st = build_search_state(
            core,
            side,
            ctx.foe_ots,
            foe_affinities,
            ctx.res.spreads,
            rng,
            ctx.res.pe_dex,
        );
        let seed = rng.next_u32_seed();
        let res = run_search(
            &st,
            ctx.res.pe_dex,
            mode,
            spec.ms.max(1),
            spec.iterations,
            seed,
            Some(base_override.clone()),
            early_stop,
            spec.lazy_expand,
        );
        stats.iterations += res.iterations;
        search_results.push(res);
    }

    if search_results.is_empty() {
        stats.fallbacks += 1;
        stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
        return Some("default".to_owned());
    }

    if is_joint {
        let mut agg: BTreeMap<String, AggChoice> = BTreeMap::new();
        for res in &search_results {
            for (choice, share, n, w) in &res.joint_shares {
                let entry = agg.entry(choice.clone()).or_insert_with(|| AggChoice {
                    choice: choice.clone(),
                    opt: None,
                    share: 0.0,
                    n: 0,
                    w: 0.0,
                });
                entry.share += (*share as f64) / (search_results.len() as f64);
                entry.n += *n;
                entry.w += *w as f64;
            }
        }
        let choice = if agg.is_empty() {
            search_results[0].choice.clone()
        } else {
            pick_from_agg(agg.into_values().collect(), sub_pol, rng)
        };
        stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
        return Some(choice);
    }

    let mut slot_maps: [BTreeMap<String, AggChoice>; 2] = [BTreeMap::new(), BTreeMap::new()];
    for res in &search_results {
        for s in 0..2usize {
            for (choice, share, n, w) in &res.slot_shares[s] {
                let meta = my_opts[s].iter().find(|o| &o.choice == choice).cloned();
                let entry = slot_maps[s].entry(choice.clone()).or_insert_with(|| AggChoice {
                    choice: choice.clone(),
                    opt: meta,
                    share: 0.0,
                    n: 0,
                    w: 0.0,
                });
                entry.share += (*share as f64) / (search_results.len() as f64);
                entry.n += *n;
                entry.w += *w as f64;
            }
        }
    }

    let mut chosen = Vec::with_capacity(2);
    let mut taken: Option<SlotOpt> = None;
    for slot_map in &mut slot_maps {
        let all_entries: Vec<AggChoice> = core::mem::take(slot_map).into_values().collect();
        let compat: Vec<AggChoice> = match &taken {
            Some(t) => all_entries
                .iter()
                .filter(|e| e.opt.as_ref().is_none_or(|o| o.compatible(t)))
                .cloned()
                .collect(),
            None => Vec::new(),
        };
        let pool = if compat.is_empty() { all_entries } else { compat };
        let pick_choice = if pool.is_empty() {
            my_opts[chosen.len()][0].choice.clone()
        } else {
            pick_from_agg(pool, sub_pol, rng)
        };
        taken = my_opts[chosen.len()]
            .iter()
            .find(|o| o.choice == pick_choice)
            .cloned();
        chosen.push(pick_choice);
    }

    stats.ms += t0.elapsed().as_secs_f64() * 1000.0;
    Some(chosen.join(", "))
}

fn submit_choice<H: showdown_core::EventHook + Default>(
    core: &mut BattleCore<PublicTracker, Gen5Lcg, H>,
    side: u8,
    choice: &str,
    stats: &mut AgentStats,
) -> Result<(), String> {
    if let Err(err) = core.choose(side, choice) {
        let msg: String = err.message.chars().take(160).collect();
        stats.rejected.push(msg);
        stats.fallbacks += 1;
        let _ = core.undo_choice(side);
        core.choose(side, "default")
            .map_err(|e2| format!("default fallback failed on p{}: {}", side + 1, e2.message))?;
    }
    Ok(())
}

/// Play one complete Pokémon Showdown battle on `showdown_core` and return the outcome and stats.
pub fn run_battle(
    paste_p1: &str,
    paste_p2: &str,
    battle_seed: u64,
    format_str: &str,
    p1_spec: &PlayerSpec,
    p2_spec: &PlayerSpec,
    res: &BattleResources<'_>,
) -> Result<BattleOutcome, String> {
    let t0 = Instant::now();
    let (_, format) = normalize_format_id(format_str)?;
    let p1_parsed = parse_paste(paste_p1, &format)?;
    let p2_parsed = parse_paste(paste_p2, &format)?;
    validate_battle_team(&p1_parsed, &format)?;
    validate_battle_team(&p2_parsed, &format)?;
    let p1_sets: Vec<SetConfig> = p1_parsed.iter().map(|s| s.set).collect();
    let p2_sets: Vec<SetConfig> = p2_parsed.iter().map(|s| s.set).collect();
    let ots_p1: Vec<OtsSet> = p1_parsed.iter().map(|s| s.ots_set(&format)).collect();
    let ots_p2: Vec<OtsSet> = p2_parsed.iter().map(|s| s.ots_set(&format)).collect();

    let tracker = PublicTracker::new(format, ots_p1.clone(), ots_p2.clone(), &p1_sets, &p2_sets);
    let lcg = Gen5Lcg::from_u16s(sha256_seed4(battle_seed));
    let mut core: BattleCore<PublicTracker, Gen5Lcg, NoHook> =
        BattleCore::new(format, &p1_sets, &p2_sets, lcg, tracker);
    core.start();
    core.log.sync_from_state(&core.state);

    let mut agent_rngs = [
        Mulberry32::new((battle_seed.wrapping_mul(2)) as u32),
        Mulberry32::new((battle_seed.wrapping_mul(2).wrapping_add(1)) as u32),
    ];
    let mut stats = [AgentStats::default(), AgentStats::default()];
    let mut affinities: [Option<[f32; 6]>; 2] = [None, None];
    let specs = [p1_spec, p2_spec];

    let mut steps = 0u32;
    let mut forced_tie = false;

    while !core.state.ended {
        if core.state.turn > MAX_TURNS {
            forced_tie = true;
            break;
        }
        steps += 1;
        if steps > MAX_STEPS {
            return Err(format!(
                "battle exceeded {MAX_STEPS} decision steps at turn {}",
                core.state.turn
            ));
        }

        core.log.sync_from_state(&core.state);
        match core.state.request_state {
            RequestState::TeamPreview => {
                for s in 0..2usize {
                    let foe_ots = if s == 0 { &ots_p2 } else { &ots_p1 };
                    let ctx = DecisionCtx { foe_ots, res };
                    let (choice, aff) = decide_preview(
                        &core,
                        s,
                        specs[s],
                        &ctx,
                        &mut agent_rngs[s],
                        &mut stats[s],
                    );
                    affinities[s] = aff;
                    submit_choice(&mut core, s as u8, &choice, &mut stats[s])?;
                    let sc = core.state.pending_choices[s];
                    let len = sc.team_order_len as usize;
                    core.log.record_team_order(s, &sc.team_order[..len]);
                }
                core.commit_choices();
            }
            RequestState::Move | RequestState::Switch => {
                for s in 0..2usize {
                    let foe_ots = if s == 0 { &ots_p2 } else { &ots_p1 };
                    let ctx = DecisionCtx { foe_ots, res };
                    let maybe_choice = decide_turn(
                        &core,
                        s,
                        specs[s],
                        affinities[s].as_ref(),
                        &ctx,
                        &mut agent_rngs[s],
                        &mut stats[s],
                    );
                    match maybe_choice {
                        Some(choice) => submit_choice(&mut core, s as u8, &choice, &mut stats[s])?,
                        None => core.choose(s as u8, "").map_err(|e| e.message)?,
                    }
                }
                core.commit_choices();
            }
            RequestState::None => {
                return Err(format!(
                    "battle stalled in RequestState::None before ending at turn {}",
                    core.state.turn
                ));
            }
        }
    }

    let winner = if forced_tie {
        None
    } else {
        match core.state.winner {
            1 => Some("p1"),
            2 => Some("p2"),
            _ => None,
        }
    };
    let [p1, p2] = stats;
    Ok(BattleOutcome {
        winner,
        turns: core.state.turn,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        stats: SideStatsOut { p1, p2 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_team_a() -> &'static str {
        "\
Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 28 HP / 4 Atk / 12 Def / 12 SpD / 10 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Timid Nature
- Moonblast
- Tailwind
- Encore
- Protect

Garchomp @ Life Orb
Ability: Rough Skin
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Jolly Nature
- Earthquake
- Dragon Claw
- Stomping Tantrum
- Protect

Blastoise-Mega @ Blastoisinite
Ability: Mega Launcher
Level: 50
EVs: 4 HP / 32 SpA / 30 Spe
Modest Nature
- Water Spout
- Dark Pulse
- Ice Beam
- Protect

Farigiraf @ Safety Goggles
Ability: Armor Tail
Level: 50
EVs: 32 HP / 16 Def / 18 SpD
Bold Nature
- Psychic Noise
- Hyper Voice
- Trick Room
- Helping Hand

Gholdengo @ Choice Specs
Ability: Good as Gold
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Make It Rain
- Shadow Ball
- Thunderbolt
- Trick
"
    }

    fn sample_team_b() -> &'static str {
        "\
Floette-Mega @ Floettite
Ability: Fairy Aura
Level: 50
EVs: 4 HP / 30 SpA / 32 Spe
Timid Nature
- Moonblast
- Light of Ruin
- Protect
- Tailwind

Staraptor-Mega @ Staraptite
Ability: Contrary
Level: 50
EVs: 32 Atk / 2 Def / 32 Spe
Jolly Nature
- Brave Bird
- Close Combat
- U-turn
- Quick Attack

Archaludon @ Leftovers
Ability: Sturdy
Level: 50
EVs: 32 HP / 18 Def / 16 SpD
Bold Nature
- Flash Cannon
- Draco Meteor
- Body Press
- Protect

Pelipper @ Focus Sash
Ability: Drizzle
Level: 50
EVs: 2 HP / 32 SpA / 32 Spe
Modest Nature
- Hurricane
- Weather Ball
- Wide Guard
- Tailwind

Basculegion @ Choice Scarf
Ability: Swift Swim
Level: 50
EVs: 2 HP / 32 Atk / 32 Spe
Adamant Nature
- Last Respects
- Wave Crash
- Aqua Jet
- Flip Turn

Sinistcha @ Sitrus Berry
Ability: Hospitality
Level: 50
EVs: 32 HP / 20 Def / 14 SpD
Calm Nature
- Matcha Gotcha
- Shadow Ball
- Rage Powder
- Trick Room
"
    }

    #[test]
    fn plays_full_regmb_battle_with_zero_fallbacks() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let dex_path = data_dir.join("regmb-dex.json");
        let spreads_path = data_dir.join("foul-play-doubles-spreads.json");
        if !dex_path.is_file() || !spreads_path.is_file() {
            return;
        }
        let pe_dex = PeDex::load(&dex_path).expect("load regmb dex");
        let spreads = Spreads::load(&spreads_path).expect("load regmb spreads");
        let spec = PlayerSpec {
            policy: "rust_foulplay_det".to_owned(),
            samples: 1,
            ms: 1000,
            preview_ms: 1000,
            iterations: 400,
            preview_iterations: None,
            preview_leads_first: true,
            preview_lead_iters: 200,
            preview_back_iters: 100,
            lazy_expand: true,
            early_stop: true,
        };
        let res = BattleResources {
            spreads: &spreads,
            pe_dex: &pe_dex,
        };
        let out = run_battle(
            sample_team_a(),
            sample_team_b(),
            42,
            REGMB_FORMAT_ID_TEST,
            &spec,
            &spec,
            &res,
        )
        .expect("run battle");
        assert!(out.turns >= 1 && out.turns <= MAX_TURNS);
        assert!(out.stats.p1.rejected.is_empty(), "p1 rejected: {:?}", out.stats.p1.rejected);
        assert!(out.stats.p2.rejected.is_empty(), "p2 rejected: {:?}", out.stats.p2.rejected);
        assert_eq!(out.stats.p1.fallbacks, 0);
        assert_eq!(out.stats.p2.fallbacks, 0);
        assert!(out.stats.p1.decisions >= 2);
    }

    #[test]
    fn bridge_preserves_alive_teams_and_non_terminal_search_root() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let dex_path = data_dir.join("regmb-dex.json");
        let spreads_path = data_dir.join("foul-play-doubles-spreads.json");
        if !dex_path.is_file() || !spreads_path.is_file() {
            return;
        }
        let pe_dex = PeDex::load(&dex_path).expect("load regmb dex");
        let spreads = Spreads::load(&spreads_path).expect("load regmb spreads");
        let (_, format) = normalize_format_id(REGMB_FORMAT_ID_TEST).unwrap();
        let p1_parsed = parse_paste(sample_team_a(), &format).unwrap();
        let p2_parsed = parse_paste(sample_team_b(), &format).unwrap();
        let p1_sets: Vec<SetConfig> = p1_parsed.iter().map(|s| s.set).collect();
        let p2_sets: Vec<SetConfig> = p2_parsed.iter().map(|s| s.set).collect();
        let ots_p1: Vec<OtsSet> = p1_parsed.iter().map(|s| s.ots_set(&format)).collect();
        let ots_p2: Vec<OtsSet> = p2_parsed.iter().map(|s| s.ots_set(&format)).collect();
        let tracker = PublicTracker::new(format, ots_p1.clone(), ots_p2.clone(), &p1_sets, &p2_sets);
        let mut core: BattleCore<PublicTracker, Gen5Lcg, NoHook> =
            BattleCore::new(format, &p1_sets, &p2_sets, Gen5Lcg::from_u16s(sha256_seed4(42)), tracker);
        core.start();
        core.log.sync_from_state(&core.state);

        let mut rng = Mulberry32::new(84);
        let preview = build_preview_teams(&core, 0, &ots_p2, &spreads, &mut rng, &pe_dex);
        for side_team in &preview {
            assert_eq!(side_team.iter().filter(|m| m.alive() && m.species_id > 0 && m.moves[0] > 0).count(), 6);
        }

        core.choose(0, "team 1234").unwrap();
        core.log.record_team_order(0, &core.state.pending_choices[0].team_order[..4]);
        core.choose(1, "team 1234").unwrap();
        core.log.record_team_order(1, &core.state.pending_choices[1].team_order[..4]);
        core.commit_choices();
        core.log.sync_from_state(&core.state);

        let st = build_search_state(&core, 0, &ots_p2, None, &spreads, &mut rng, &pe_dex);
        assert!(st.terminal().is_none(), "search root must not be terminal");
        assert_eq!(st.sides[0].active, [0, 1]);
        assert_eq!(st.sides[1].active, [0, 1]);
        assert_eq!(st.sides[0].alive_count(), 4);
        assert_eq!(st.sides[1].alive_count(), 4);
        let my_opts = slot_options(&core, 0).expect("turn 1 options");
        let ov = [
            my_opts[0].iter().map(|o| o.pe_action).collect(),
            my_opts[1].iter().map(|o| o.pe_action).collect(),
        ];
        let res = run_search(&st, &pe_dex, SearchMode::FoulPlayDet, 1000, 10000, 123, Some(ov), true, true);
        assert!(res.iterations > 0 && res.iterations < 10000, "expected early stop, got {}", res.iterations);
        assert!(res.slot_shares[0].iter().map(|x| x.2).max().unwrap_or(0) > 100);
    }

    #[test]
    fn plays_full_regf_battle_with_zero_fallbacks() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let dex_path = data_dir.join("regf-dex.json");
        let spreads_path = data_dir.join("foul-play-doubles-regf-spreads.json");
        if !dex_path.is_file() || !spreads_path.is_file() {
            return;
        }
        let pe_dex = PeDex::load(&dex_path).expect("load regf dex");
        let spreads = Spreads::load(&spreads_path).expect("load regf spreads");
        let team_a = "\
Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
Tera Type: Ghost
EVs: 252 HP / 4 Atk / 100 Def / 140 SpD / 12 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot

Flutter Mane @ Booster Energy
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 116 HP / 204 Def / 60 SpA / 4 SpD / 124 Spe
Timid Nature
- Moonblast
- Shadow Ball
- Icy Wind
- Protect

Urshifu-Rapid-Strike @ Focus Sash
Ability: Unseen Fist
Level: 50
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Adamant Nature
- Surging Strikes
- Close Combat
- Aqua Jet
- Detect

Amoonguss @ Rocky Helmet
Ability: Regenerator
Level: 50
Tera Type: Water
EVs: 236 HP / 156 Def / 116 SpD
Bold Nature
- Spore
- Rage Powder
- Pollen Puff
- Protect

Tornadus @ Covert Cloak
Ability: Prankster
Level: 50
Tera Type: Ghost
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
- Bleakwind Storm
- Tailwind
- Taunt
- Protect

Landorus @ Life Orb
Ability: Sheer Force
Level: 50
Tera Type: Poison
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
- Earth Power
- Sludge Bomb
- Substitute
- Protect
";
        let team_b = "\
Rillaboom @ Assault Vest
Ability: Grassy Surge
Level: 50
Tera Type: Fire
EVs: 252 HP / 116 Atk / 4 Def / 76 SpD / 60 Spe
Adamant Nature
- Fake Out
- Grassy Glide
- Wood Hammer
- U-turn

Raging Bolt @ Leftovers
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 188 HP / 100 Def / 116 SpA / 4 SpD / 100 Spe
Modest Nature
- Thunderclap
- Thunderbolt
- Draco Meteor
- Protect

Landorus @ Life Orb
Ability: Sheer Force
Level: 50
Tera Type: Poison
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
- Earth Power
- Sludge Bomb
- Substitute
- Protect

Chien-Pao @ Focus Sash
Ability: Sword of Ruin
Level: 50
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Icicle Crash
- Sucker Punch
- Sacred Sword
- Protect

Entei @ Choice Band
Ability: Inner Focus
Level: 50
Tera Type: Normal
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Extreme Speed
- Sacred Fire
- Stomping Tantrum
- Flare Blitz

Whimsicott @ Covert Cloak
Ability: Prankster
Level: 50
Tera Type: Dark
EVs: 252 HP / 4 SpD / 252 Spe
Timid Nature
- Moonblast
- Tailwind
- Encore
- Protect
";
        let spec = PlayerSpec {
            policy: "rust_foulplay_det".to_owned(),
            samples: 1,
            ms: 1000,
            preview_ms: 1000,
            iterations: 400,
            preview_iterations: None,
            preview_leads_first: true,
            preview_lead_iters: 200,
            preview_back_iters: 100,
            lazy_expand: true,
            early_stop: true,
        };
        let res = BattleResources {
            spreads: &spreads,
            pe_dex: &pe_dex,
        };
        let out = run_battle(
            team_a,
            team_b,
            99,
            "gen9vgc2024regf",
            &spec,
            &spec,
            &res,
        )
        .expect("run regf battle");
        assert!(out.turns >= 1 && out.turns <= MAX_TURNS);
        assert!(out.stats.p1.rejected.is_empty(), "p1 rejected: {:?}", out.stats.p1.rejected);
        assert!(out.stats.p2.rejected.is_empty(), "p2 rejected: {:?}", out.stats.p2.rejected);
        assert_eq!(out.stats.p1.fallbacks, 0);
        assert_eq!(out.stats.p2.fallbacks, 0);
    }

    #[test]
    fn pick_from_agg_breaks_ties_deterministically() {
        let tied = vec![
            AggChoice {
                choice: "move 2 1".to_owned(),
                opt: None,
                share: 0.5,
                n: 100,
                w: 50.0,
            },
            AggChoice {
                choice: "move 1 1".to_owned(),
                opt: None,
                share: 0.5,
                n: 100,
                w: 50.0,
            },
        ];
        let mut rev = tied.clone();
        rev.reverse();

        let mut rng_a = Mulberry32::new(1);
        let mut rng_b = Mulberry32::new(1);
        assert_eq!(
            pick_from_agg(tied.clone(), "foulplay_det", &mut rng_a),
            "move 1 1"
        );
        assert_eq!(
            pick_from_agg(rev.clone(), "foulplay_det", &mut rng_b),
            "move 1 1"
        );
        assert_eq!(
            pick_from_agg(tied, "montecarlo", &mut rng_a),
            "move 1 1"
        );
        assert_eq!(
            pick_from_agg(rev, "montecarlo", &mut rng_b),
            "move 1 1"
        );
    }

    #[test]
    fn run_battle_is_deterministic_for_same_seed() {
        let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let dex_path = data_dir.join("regmb-dex.json");
        let spreads_path = data_dir.join("foul-play-doubles-spreads.json");
        if !dex_path.is_file() || !spreads_path.is_file() {
            return;
        }
        let pe_dex = PeDex::load(&dex_path).expect("load regmb dex");
        let spreads = Spreads::load(&spreads_path).expect("load regmb spreads");
        let spec = PlayerSpec {
            policy: "rust_foulplay_det".to_owned(),
            samples: 1,
            ms: 1000,
            preview_ms: 1000,
            iterations: 300,
            preview_iterations: None,
            preview_leads_first: true,
            preview_lead_iters: 150,
            preview_back_iters: 75,
            lazy_expand: true,
            early_stop: true,
        };
        let res = BattleResources {
            spreads: &spreads,
            pe_dex: &pe_dex,
        };
        let a = run_battle(sample_team_a(), sample_team_b(), 777, REGMB_FORMAT_ID_TEST, &spec, &spec, &res)
            .expect("first battle");
        let b = run_battle(sample_team_a(), sample_team_b(), 777, REGMB_FORMAT_ID_TEST, &spec, &spec, &res)
            .expect("second battle");
        assert_eq!(a.winner, b.winner);
        assert_eq!(a.turns, b.turns);
        assert_eq!(a.stats.p1.decisions, b.stats.p1.decisions);
        assert_eq!(a.stats.p2.decisions, b.stats.p2.decisions);
        assert_eq!(a.stats.p1.iterations, b.stats.p1.iterations);
        assert_eq!(a.stats.p2.iterations, b.stats.p2.iterations);
    }

    const REGMB_FORMAT_ID_TEST: &str = "gen9championsvgc2026regmb";
}
