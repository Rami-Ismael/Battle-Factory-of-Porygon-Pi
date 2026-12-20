# Foul Play for doubles

Foul Play ([pmariglia/foul-play](https://github.com/pmariglia/foul-play), first in Gen 9 OU at the PokeAgent Challenge) plays singles only: its search engine, [poke-engine](https://github.com/pmariglia/poke-engine), models one active Pokémon per side. This is its decision loop rebuilt on Pokémon Showdown's own simulator so it plays VGC 2026 Reg M-B doubles: open team sheets, bring 4 of 6, Mega Evolution. The source reading behind it is in [foul-play-source-reading.md](foul-play-source-reading.md) (foul-play `8f541f8`, poke-engine `f7b147f`).

## One decision

| Step | Foul Play (singles) | This port (doubles) |
|---|---|---|
| What it knows | its request plus its side's protocol | the same: `View` reads only its own player stream, never the omniscient log |
| Speed | narrows a foe's Speed from move order | the same: two moves in one epoch with equal priority bound the foe's raw Speed stat |
| Sampled battles | N copies with the foe's sets drawn from team datasets and usage stats | N copies; with open team sheets only Stat Points are hidden, drawn from VGCPastes spreads filtered by the Speed bound; unrevealed brought Pokémon drawn by team-preview affinity (BSS mode's rule) |
| Search on each | poke-engine MCTS: decoupled UCB1 per side, one node per iteration, leaf `sigmoid(0.0125 * (eval - root eval))` | the same, on a Showdown `Battle` rebuilt from the view, with UCB statistics kept per active slot |
| Choice | add root visit shares over samples, keep options within 75% of the best, draw one in proportion | the same, slot by slot |
| Team preview | BSS mode searches lead and back | searches the 90 doubles options (2 leads, 2 back) for both sides |

## What changed for doubles, and why

1. **UCB statistics per slot.** A side's joint action in doubles has about 100 options (4 moves × targets × Mega, plus switches, for each of two slots). poke-engine runs on the order of 100,000 iterations a second in Rust; Showdown's simulator in JavaScript manages about 1,000. Keeping statistics per slot lets each slot's ~12 options be visited enough. A slot's pick excludes what its partner took: the same switch-in, a second Mega, two passes when a switch is required.
2. **Open-loop tree.** poke-engine branches on every chance outcome. Here each iteration replays the simulator from the root with fresh randomness, and a child is keyed by the joint choice plus which Pokémon are in and who must switch, so a faint opens a new branch while damage rolls share one.
3. **Showdown is the engine.** No second implementation of doubles mechanics: the sampled battle is a real `Battle` (pinned runtime in `~/vgc-data/battle-evaluations/runtime`) with HP, status, boosts, volatiles, items, Mega forme, field and side conditions written in from the view, and durations from Showdown's own `durationCallback`.
4. **Evaluation.** poke-engine's `genx/evaluate.rs`, summed over all four brought Pokémon per side, with boosts and volatiles for both actives and side conditions weighted by turns left. Terastallization terms (`USED_TERA = -75.0`) are enabled when the regulation allows Terastallization (e.g., Gen 9 Regulation F) and gated off for Champions Regulation M-B (which has no Terastallization).

## Baselines

- **Behaviour cloning** (`bc`): the project's battle policy, `/tmp/bc_100.zip`, played through poke-env as the fast evaluator plays it (stochastic, actor only).
- **Flat Monte Carlo** (`montecarlo`): on the same sampled battles and time budget, draw both sides' first choices at random, play both sides at random to the end, credit the result to every slot option drawn, and pick the best mean per slot.
- **Random** (`random`): a uniformly random legal choice per slot.

## Checks

`src/foul_play_doubles_audit.cjs` plays random battles and, at every decision, compares the rebuilt battle with the real one field by field. On 98 battles of top-50 meta teams (2,586 decisions, about 100,000 checks), everything a player can see matched except 6 Protect counters in mid-turn switch decisions (Parting Shot or U-turn after a Protect). `scripts/test_foul_play_doubles.py` runs a short audit and a short Foul Play battle.

## Run

```sh
cd code
/tmp/vgc-pilot/.venv/bin/python src/foul_play_doubles_battles.py spreads          # data/foul-play-doubles-spreads.json
/tmp/vgc-pilot/.venv/bin/python src/foul_play_doubles_battles.py match foulplay bc --pairs 100 --out DIR
```

A matchup X vs Y plays each ordered pair of distinct top-50 meta teams (A, B) twice, X with A against Y with B and then Y with A against X with B, with the same slot shuffle in both games. Team strength and side cancel, so X's share of points (win 1, tie 0.5) above 0.5 measures the policy. `summary.json` gives the share, a Wilson interval over battles, and a paired interval over team pairs.

## Results, 2026-11-23

Chart: [reports/foul-play-doubles/index.html](../reports/foul-play-doubles/index.html). Raw battles: `~/vgc-data/foul-play-doubles/2026-11-23/`. Each row is 100 pairs of top-50 meta teams, 200 battles; the interval is 95% over team pairs.

| Search budget per decision | Opponent | Foul Play's points of 200 | Share (95% interval) | Search iterations per decision |
|---|---|---:|---|---:|
| 4 samples × 1 s | behaviour cloning | 135 | 0.675 (0.61–0.74) | 1,520 |
| 1 sample × 1 s | behaviour cloning | 125 | 0.625 (0.56–0.69) | 340 |
| 4 samples × 0.25 s | behaviour cloning | 99 | 0.495 (0.42–0.57) | 563 |
| 4 samples × 1 s | flat Monte Carlo at the same budget | 104 | 0.52 (0.45–0.59) | 1,446 |
| 4 samples × 0.25 s | flat Monte Carlo at the same budget | 110 | 0.55 (0.48–0.62) | 382 |
| 4 samples × 0.25 s | random play | 173 | 0.865 (0.82–0.91) | 379 |

Flat Monte Carlo at 4 samples × 0.25 s against behaviour cloning: 102 of 200 (0.51, 0.44–0.58).

- Foul Play beats behaviour cloning once it searches about 1 s per decision; at 1 s split four ways it does not.
- At equal time, one deep tree beats four shallow samples. Open team sheets leave only Stat Points hidden, so depth is worth more than averaging over samples here.
- Foul Play and flat Monte Carlo were not told apart at either budget.
- 2 of about 30,000 Foul Play choices were rejected ("Fake Out needs a target", a request without a move target); fixed after the runs. 8 switches into a trapped slot were refused and re-chosen, as Showdown hides trapping until tried.

## Known gaps

- A switch request in the middle of a turn (U-turn, Parting Shot, Eject Button) is searched as if the turn ended there; the rest of that turn's queue is not rebuilt.
- Sleep and Toxic counters are not tracked; the rebuilt battle starts them fresh.
- The Speed bound skips turns with Quick Claw, After You, Quash or Instruct, and movers with Speed abilities it does not model (Unburden, Quick Feet, Protosynthesis, Quark Drive).
- The Stat Points dataset holds out the 49 meta teams that are the opponents here, so a foe's exact spread is never looked up; species seen only on those teams fall back to a default spread. Since 2026-11-25 (#418) it also holds out the held-out evaluation teams (ranks 51-100): 504 pool teams, down from 573, and its `_excluded` record lists both sets. The PR #415 benchmarks ran on the 573-team file. `check_spreads()` rebuilds the table from the pool and refuses a file that differs.

## Rust Regulation M-B doubles search engine (`code/rust/poke-engine-doubles`)

Upstream `poke-engine` (`f7b147f`) already supports Pokémon Champions singles (`feature = "champions"`, Stat Points `8*sp - 4`, sleep max 2 turns, freeze thaw 25%, paralysis 12.5%, Champions Mega Evolutions), but hardcodes one active Pokémon per side across ~25k lines in `src/genx/`. To get native search throughput for VGC 2026 Reg M-B doubles while keeping Pokémon Showdown as the ground-truth live battle simulator, `code/rust/poke-engine-doubles` implements a compact stack-copyable 2-vs-2 doubles simulator and search daemon fed by exact Reg M-B dex tables exported from the pinned Showdown runtime (`code/data/regmb-dex.json`: 1,517 species, 938 moves, 583 items, 91 Champions Mega Evolutions), including native 90-option bring-4 Team Preview search.

**Build.** Battles run `rust/poke-engine-doubles/target/release/poke-engine-doubles` (`RUST_ENGINE_BIN` overrides). Build it with `python3 scripts/build_engine.py`: with the rustup `llvm-tools` component (`rustup component add llvm-tools`) it makes a profile-guided build trained on the 117 recorded turn searches in `rust/poke-engine-doubles/testdata/` (about 1.2x fewer CPU cycles on those requests, byte-identical output); without it, it prints one warning and runs a plain `cargo build --release`. It rebuilds only when an input changed. Every rebuilt binary has a new sha256, which `src/rust_matchup_runner.py` puts in the policy row (#652). `scripts/test_engine_replay.py` (CI job `engine-replay`) fails if any byte of the engine's answers to those 117 requests changes, with early stop off or on.

- **Throughput vs. Showdown JS:** Decoupled-UCT MCTS **605,184 iterations/s** vs. 594/s (**1,019× faster**); joint-action progressive-widening PUCT **243,072/s**; UCT with random playouts **143,616/s**; Flat Monte Carlo **158,816/s** vs. 84/s (**1,891× faster**).
- **Differential audit against Showdown** (`code/scripts/audit_rust_vs_showdown.cjs`): 120 real top-50 Reg M-B doubles turns (960 Pokémon HP checks) give **96.35% faint agreement** and **0.0456 mean absolute HP fraction error** (including Showdown damage rolls, crits, and misses).

## Battle noise comparison (2026-11-23)

Chart: [reports/foul-play-doubles/noise.html](../reports/foul-play-doubles/noise.html). Raw runs: `~/vgc-data/foul-play-doubles/2026-11-23-noise/`. Self-play on 24 fixed top-50 × top-50 meta team pairs, 8 games per pair (192 battles per policy), slots shuffled per game (except the fixed-slot control). For reference, all 1,176 top-50 × top-50 cells stored in `~/vgc-data/matchup_regmb.sqlite` for the current stochastic behaviour-cloning policy (`policy_id = 8`, 8 games/cell = 9,408 battles) have within-pair variance **0.2336** (1-game SD 0.4833), true matchup SD 0.1257, Matchup ICC **0.063**, and 49-game label SE 0.0690.

| Policy | Within-pair var | 1-game SD | True matchup SD | Matchup ICC | 49-game label SE | Split-half $r$ |
|---|---:|---:|---:|---:|---:|---:|
| Behaviour cloning, deterministic, fixed slot order (control) | 0.1726 | 0.4155 | 0.2850 | 0.320 | 0.0594 | 0.524 |
| Rust Reg M-B Flat Monte Carlo (30k iters) | 0.1823 | 0.4270 | 0.2676 | 0.282 | 0.0610 | 0.635 |
| Rust Reg M-B UCT with random playouts (30k iters) | 0.1868 | 0.4322 | 0.2562 | 0.260 | 0.0617 | 0.526 |
| Rust Reg M-B Foul Play, deterministic argmax (30k iters) | 0.1935 | 0.4398 | 0.2392 | 0.228 | 0.0628 | 0.626 |
| Rust Reg M-B UCT with random playouts (100k iters, 1 sample) | 0.1987 | 0.4457 | 0.2332 | 0.215 | 0.0637 | 0.490 |
| Rust Reg M-B UCT with random playouts (4 × 25k iters) | 0.2009 | 0.4482 | 0.2197 | 0.194 | 0.0640 | 0.375 |
| Rust Reg M-B Foul Play, 75% stochastic vote (30k iters) | 0.2068 | 0.4548 | 0.2148 | 0.182 | 0.0650 | 0.460 |
| Behaviour cloning, deterministic argmax (shuffled) | 0.2068 | 0.4548 | 0.2106 | 0.177 | 0.0650 | 0.507 |
| Rust Reg M-B Foul Play, 2-turn rollout + doubles eval (30k iters) | 0.2091 | 0.4572 | 0.2093 | 0.173 | 0.0653 | 0.401 |
| Showdown JS Foul Play, deterministic argmax (400 ms) | 0.2113 | 0.4597 | 0.2035 | 0.164 | 0.0657 | 0.592 |
| Showdown JS Flat Monte Carlo (400 ms) | 0.2083 | 0.4564 | 0.1883 | 0.145 | 0.0652 | 0.389 |
| Rust Reg M-B Foul Play, doubles evaluator (30k iters) | 0.2083 | 0.4564 | 0.1825 | 0.138 | 0.0652 | 0.483 |
| Showdown JS Foul Play, 2-turn rollout + doubles eval (400 ms) | 0.2165 | 0.4653 | 0.1808 | 0.131 | 0.0665 | 0.448 |
| Behaviour cloning, stochastic (current baseline, shuffled) | 0.2225 | 0.4717 | 0.1710 | 0.116 | 0.0674 | 0.196 |
| Showdown JS Foul Play, doubles evaluator (400 ms) | 0.2180 | 0.4669 | 0.1679 | 0.115 | 0.0667 | 0.325 |
| Showdown JS UCT with random playouts (400 ms) | 0.2292 | 0.4787 | 0.1516 | 0.091 | 0.0684 | 0.597 |
| Showdown JS Foul Play, 75% stochastic vote (400 ms) | 0.2277 | 0.4772 | 0.1473 | 0.087 | 0.0682 | 0.158 |
| Rust Reg M-B Foul Play, joint-action PUCT (30k iters) | 0.2232 | 0.4725 | 0.1414 | 0.082 | 0.0675 | 0.183 |
| Showdown JS Foul Play, joint-action PUCT (400 ms) | 0.2366 | 0.4864 | 0.1235 | 0.061 | 0.0695 | -0.039 |

## Head-to-head policy trade-offs in Rust (2026-11-23)

Chart: [reports/foul-play-doubles/tradeoffs.html](../reports/foul-play-doubles/tradeoffs.html). Raw runs: `~/vgc-data/foul-play-doubles/2026-11-23-h2h/`. Each row is 100 mirrored pairs (200 battles) on top-50 meta teams with sides swapped on identical slot shuffles.

| Budget | First policy | Opponent | First policy share (95% paired CI) |
|---|---|---|---:|
| 30k iters | Rust Foul Play, deterministic argmax | Behaviour cloning, stochastic (`bc`) | **0.900** (0.86–0.94) |
| 30k iters | Rust Foul Play, joint-action PUCT | Behaviour cloning, stochastic (`bc`) | **0.875** (0.83–0.92) |
| 30k iters | Rust Foul Play, 2-turn rollout + doubles eval | Behaviour cloning, stochastic (`bc`) | **0.870** (0.82–0.92) |
| 30k iters | Rust UCT with random playouts | Behaviour cloning, stochastic (`bc`) | **0.860** (0.82–0.90) |
| 30k iters | Rust Foul Play, doubles evaluator | Behaviour cloning, stochastic (`bc`) | **0.845** (0.80–0.89) |
| 30k iters | Rust Flat Monte Carlo | Behaviour cloning, stochastic (`bc`) | **0.845** (0.80–0.89) |
| 30k iters | Rust Foul Play, deterministic argmax | Behaviour cloning, deterministic (`bc_det`) | **0.810** (0.75–0.87) |
| 30k iters | Rust UCT with random playouts | Behaviour cloning, deterministic (`bc_det`) | **0.810** (0.76–0.86) |
| 30k iters | Rust Flat Monte Carlo | Behaviour cloning, deterministic (`bc_det`) | **0.785** (0.73–0.84) |
| 30k iters | Rust UCT with random playouts | Rust Flat Monte Carlo | **0.730** (0.67–0.79) |
| 30k iters | Rust Foul Play, deterministic argmax | Rust Flat Monte Carlo | **0.605** (0.55–0.66) |
| 30k iters | Rust Foul Play, deterministic argmax | Rust UCT with random playouts | 0.430 (0.36–0.50) |
| 30k iters | Rust Foul Play, deterministic argmax | Rust Foul Play, doubles evaluator | 0.450 (0.39–0.51) |
| 200 ms wall | Rust UCT with random playouts | Rust Foul Play, deterministic argmax | 0.515 (0.44–0.59) |
| 200 ms wall | Rust UCT with random playouts | Rust Foul Play, doubles evaluator | 0.535 (0.48–0.59) |
| 200 ms wall | Rust UCT with random playouts | Rust Foul Play, joint-action PUCT | 0.440 (0.37–0.51) |

- **Best offline labeler overall:** **Rust UCT with random playouts (30k iters)** and **Rust Foul Play deterministic argmax (30k iters)** dominate both criteria simultaneously. Both crush stochastic behaviour cloning (`0.860` and `0.900`) and deterministic behaviour cloning (`0.810` each), beat Flat Monte Carlo strictly above 0.5 (`0.730` and `0.605`), and double to quadruple matchup signal-to-noise (ICC `0.260` and `0.228` vs. `bc`'s `0.116` on the same 24 pairs and `0.063` in SQLite).
- **Per-iteration vs. wall-clock trade-off:** Per iteration, UCT with full random playouts beats `poke-engine`'s static heuristic (`0.570` vs. `0.430`), because 4v4 doubles games are short (~6–8 turns) and full playouts avoid singles-heuristic bias. At equal wall-clock time (200 ms), static-heuristic Foul Play runs ~3–4× more iterations and ties UCT rollout (`0.515` [0.44–0.59]), while joint-action PUCT reaches ~50k iterations and edges ahead head-to-head (`0.560` vs. UCT rollout) at the cost of much higher self-play variance (`ICC = 0.082`).
- **Noise floor:** Scaling Rust UCT rollout from 30k to 100k iterations (or 4 × 25k determinizations) keeps within-pair variance near `0.19–0.20` (1-game SD `~0.43–0.45`), showing that 30k iterations already saturates search noise; the residual variance is inherent Pokémon RNG and open-team-sheet lead/spread uncertainty.

## Every Scarlet and Violet regulation, plus Regulation M-A (2026-12-19)

Rust Foul Play runs on Regulations A to J and Champions Regulations M-A and M-B. Each one uses the speed-ups built for Regulation M-B by default. Together they are called the **fast setting** here:

- **10,000 search iterations a turn**, down from 30,000.
- **Leads first at Team Preview.** The search spends 2,500 iterations choosing the two leads, then 500 on the two Pokémon behind them, instead of searching all 90 four-Pokémon choices at once.
- **Lazy node expansion.** The search scores a new position once and stores its possible moves only if it visits that position again.
- **Early stop.** A search ends once no other move can overtake the leading one in the iterations left. It never changes the chosen move.
- **One sample.** Each decision draws one guess of the opponent's hidden Stat Points (EVs before Pokémon Champions) and searches it fully, instead of splitting the search over several guesses.
- **Profile-guided engine build.** The compiler optimizes the engine using recorded M-B searches (see Build above).

**Which setting to use.** Score teams with the fast setting. When you want the strongest play, use 30,000 iterations with early stop: it beats the fast setting on every regulation except E, where the result is too close to call, and takes about 3 times as long.

### Regulations since 2020

| Ruleset | Dates | Foul Play |
|---|---|---|
| Sword and Shield Series 2 to 14 | Jan 2020 – end of 2022 | Not supported |
| Scarlet and Violet Regulation A | Jan 2 – 31, 2023 | Runs |
| Regulation B | Feb 1 – Mar 31, 2023 | Runs |
| Regulation C | Apr 1 – Jun 30, 2023 | Runs |
| Regulation D | Jul 1 – Sep 30, 2023 | Runs |
| Regulation E | Oct 1, 2023 – Jan 3, 2024 | Runs |
| Regulation F | Jan 4 – Apr 30, 2024; Dec 1, 2025 – Mar 31, 2026 | Runs |
| Regulation G | May 1 – Aug 31, 2024; Jan 6 – Apr 30, 2025 | Runs |
| Regulation H | Sep 1, 2024 – Jan 5, 2025; Sep 1 – Nov 30, 2025 | Runs |
| Regulation I | May 1 – Aug 31, 2025; Apr 1 – May 2026 | Runs |
| Regulation J | Sep 1, 2025 – Jan 4, 2026 | Runs |
| Champions Regulation M-A | Apr 8 – Jun 17, 2026 | Runs |
| Champions Regulation M-B | Jun 17 – Sep 9, 2026 | Runs |
| Champions Regulation M-C | Sep 9 – Dec 2, 2026 | Not supported |
| Champions Regulation M-D | Dec 2, 2026 – Mar 3, 2027 | Not supported |

Dates: [Victory Road, Sword and Shield](https://victoryroad.pro/2020-season/), [Nimbasa City Post, Scarlet and Violet](https://www.nimbasacitypost.com/2023/01/scarlet-violet-vgc-rules-regulations.html), [Victory Road, Champions](https://victoryroad.pro/champions-regulations/).

- **Sword and Shield.** The pinned Showdown has these rules only as three year-long formats, VGC 2020, 2021 and 2022. The engine lacks Dynamax, and the team pool below has no teams for them.
- **M-C and M-D.** Both are missing from the pinned Showdown and from the team pool.

### Files and commands

- **Registry.** `code/data/regulations.json` has a row for each of the ten regulations built this way: A to E, G to J and M-A. A row holds the Showdown format id, name, team pool folder and year, and `code/src/regulations.py` turns it into file paths. Regulations F and M-B are not in it, because they keep their older committed files. `RustMatchupRunner` refuses any other format; it used to fall back to the M-B files.
- **Build a regulation.** From `code/`, `python3 scripts/build_regf_matchup_db.py --regulation regg --pool-root <vgc-bench teams folder>` (or `--regulation all`) writes the Pokédex data, the table of known Stat Points and the opponent sample to `~/vgc-data/regulations/<tag>/`, and the database to `~/vgc-data/matchup_<tag>.sqlite`. The team pool is `cameronangliss/vgc-bench@72057ce1`.
- **Battle on it.** `python3 src/matchup_db.py --db ~/vgc-data/matchup_regg.sqlite --format gen9vgc2024regg --labeler rust_foulplay_det ensure --rows meta50_sample --cols meta50_sample`. For two settings against each other, `python3 src/foul_play_doubles_battles.py match --format gen9vgc2024regg ...`.
- **Opponent samples.** 50 teams each, 32 for Regulation E, whose pool is that small. The table of known Stat Points leaves these teams out, so a species seen only on them gets a default allocation: 30 of 66 species in Regulation E, 22 of 73 in J, 15 of 70 in B, 13 of 84 in F, 8 or fewer in each of the others.

### Game mechanics

- **First group of mechanics.** Both As One abilities and Unnerve, Intrepid Sword, Dauntless Shield, Unburden, Hospitality, Commander, Zero to Hero, Terapagos's three abilities, Prism Armor, Soul-Heart, Liquid Voice, the blocking half of Magic Bounce, Wide Lens, moves whose power or damage depends on HP or weight, Sucker Punch and Thunderclap failing, Tera Starstorm, Freeze-Dry, weather accuracy, Haze, Clear Smog, Ice Spinner, Order Up, the accuracy roll on each hit of Triple Axel, Triple Kick and Population Bomb, Pollen Puff on an ally, ally healing moves and Expanding Force hitting both foes.
- **Second group of mechanics.** A code review of the Regulation F battles found these missing. Counts are of the 455 public Regulation F teams that carry each one.
  - Spiky Shield, Baneful Bunker, Burning Bulwark, King's Shield, Silk Trap and Obstruct punish contact (242 teams).
  - U-turn, Volt Switch, Parting Shot and Chilly Reception bring in the bench Pokémon that gives the best position, or a random one when they tie. They used to bring in whichever stood first (U-turn 193 teams, Parting Shot 133).
  - Knock Off removes the item (160).
  - Water Absorb, Storm Drain, Flash Fire and the like heal or raise a stat as well as blocking (Water Absorb 150).
  - Blood Moon and Gigaton Hammer cannot be used twice in a row (41), and a Steel-type Ghost such as Gholdengo resists Blood Moon.
  - Howl (39), Perish Song (31), Hydro Steam in sun (15) and Upper Hand (11) work.
  - Electro Shot (23), Meteor Beam, Solar Beam and Solar Blade charge for a turn, then fire. They used to charge and never fire.
  - Scale Shot and Clanging Scales change the user's stats. The Pokédex export had dropped those changes.
  - A move aimed at a Tatsugiri that has just entered Dondozo's mouth misses instead of hitting Dondozo.
- **Fixes to both groups.** A code review of those mechanics found mistakes, fixed the same day. Counts are of the 603 teams in the Regulation F database.
  - Sucker Punch, Thunderclap and Upper Hand fail before a contact shield can punish them (262 teams carry Sucker Punch).
  - Knock Off and Ice Spinner do nothing more once Rocky Helmet or Rough Skin has knocked out the user (196 and 109).
  - A move that breaks a Substitute no longer applies its secondary effects to the Pokémon behind it, and Clear Smog no longer resets that Pokémon's stat stages (104 teams carry Substitute).
  - Good as Gold blocks Howl, Perish Song, Life Dew and Helping Hand from other Pokémon, and no longer blocks a burn, paralysis or poison from a damaging move (78 teams carry Gholdengo).
  - A Pokémon that fires a charged move can switch again on later turns (59).
  - Spread moves keep their damage reduction against Dondozo with Tatsugiri inside (24).
  - Magic Bounce blocks only the moves it would reflect, entry hazards included, and Mold Breaker ignores it (10).
  - Unburden's Speed boost ends when the Pokémon switches out (2).
  - Lightning Rod, Storm Drain and similar abilities react to a Prankster move before a Dark type's immunity stops it.
  - Soul-Heart ignores a knockout that happened before Magearna pivoted in.
- **Champions formats are unchanged.** These mechanics are off there, and the 117 recorded M-B searches still replay byte for byte. The engine file itself changed, and the database stores battles separately for each engine file, so new M-B battles are not pooled with older ones.
- **Known M-B inaccuracy, left as is.** Mega Evolution moves each stat by the difference in base stats and ignores the nature, so a stat the nature raises or lowers ends up off by about a tenth of that difference. Fixing it would change M-B results.
- **Main gaps.** Phantom Force charging for a turn (the engine makes it hit on the turn it is chosen), Soundproof, Outrage and Uproar locking the user in, a foe's Shadow Tag, Arena Trap or Magnet Pull starting or ending partway through a search, Encore changing a move already chosen that turn, the binding damage of Sand Tomb and Whirlpool, Ally Switch, Eject Button, Shed Tail's Substitute, Disguise, Belly Drum, Rage Fist's hit counter, Stomping Tantrum's doubled power after a failed move, Throat Chop, Imprison, Trick, Salt Cure, Final Gambit, Dragon Darts, Magic Bounce's reflected move, Moody, Neutralizing Gas, Imposter and Transform, Air Lock, the box legendaries' signature items, Ability Shield and Mirror Herb. This list covers what was found in the team pools and may miss rarer ones. Regulation I's sample has one Ditto team, which causes most of that regulation's rebuilt-state mismatches.

### One-turn agreement with Showdown

Both simulators play the same turn many times from the same position. The table gives the mean gap in each Pokémon's remaining health, as a share of its full health, before any of the mechanics above were added, after the first group, and after the second.

| Regulation | A | B | C | D | E | F | G | H | I | J | M-A | M-B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before any | 1.15% | 1.12% | 1.27% | 1.27% | 0.91% | 1.37% | 1.12% | 1.65% | 1.10% | 1.64% | 1.17% | 1.09% |
| After the first group | 1.00% | 0.83% | 0.94% | 0.65% | 0.48% | 0.65% | 0.64% | 1.15% | 0.71% | 0.84% | 1.17% | not rerun |
| After both groups | 0.94% | 0.81% | 0.82% | 0.64% | 0.46% | 0.50% | 0.59% | 0.79% | 0.71% | 0.80% | 1.17% | not rerun |

The fixes to both groups were measured separately, on 200 Regulation F teams picked mostly because they carry the affected moves or abilities. Over the same 1,196 turns the mean gap fell from 0.362% to 0.349%, a change of -0.013 points (-0.033 to -0.001), and no turn got worse by more than 3 points.

On 149 Regulation F teams that carry the second group's moves, the mean gap fell from 0.79% to 0.45%. Gaps too large to be chance fell from 1.7% to 0.6% of Pokémon-turns. M-A was measured again and did not move, because the mechanics are off in Champions formats. M-B was not measured again; its recorded searches replay byte for byte.

### Fast setting against 30,000 iterations

Chart: [reports/foul-play-doubles/regulations.html](../reports/foul-play-doubles/regulations.html). Numbers: [regulations_summary.json](../reports/foul-play-doubles/regulations_summary.json). Raw runs: `~/vgc-data/foulplay_regulations_rerun_2026_12_19/`. Rebuild both from `code/` with `python3 src/foul_play_doubles_regulations_report.py <raw runs folder>`.

The **30,000-iteration setting** searches all 90 Team Preview choices at once, and has no lazy node expansion and no early stop. **30,000 iterations with early stop** adds only early stop. The win shares are the fast setting against 30,000 iterations with early stop. These battles used the engine after the first group of mechanics, before the second. The times come from one run in which the three settings took turns on the same 100 team pairs, 200 battles each.

| Regulation | Fast setting wins (95% range) | Seconds a battle: fast setting | Seconds a battle: 30,000 iterations with early stop | Seconds a battle: 30,000 iterations | 30,000 with early stop ÷ fast, in time (95% range) | 30,000 ÷ fast, in time (95% range) |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.446 (0.407–0.485) | 0.21 | 0.65 | 0.62 | 3.0 (2.7–3.4) | 2.9 (2.6–3.2) |
| B | 0.416 (0.379–0.453) | 0.20 | 0.65 | 0.67 | 3.2 (3.1–3.4) | 3.3 (3.2–3.5) |
| C | 0.456 (0.418–0.494) | 0.18 | 0.63 | 0.59 | 3.5 (3.3–3.7) | 3.3 (3.1–3.5) |
| D | 0.438 (0.398–0.478) | 0.15 | 0.50 | 0.50 | 3.4 (3.3–3.6) | 3.4 (3.3–3.6) |
| E | 0.492 (0.451–0.533) | 0.15 | 0.55 | 0.54 | 3.6 (3.4–3.8) | 3.5 (3.3–3.6) |
| F | 0.430 (0.391–0.469) | 0.17 | 0.57 | 0.58 | 3.4 (3.2–3.6) | 3.4 (3.2–3.6) |
| G | 0.422 (0.379–0.465) | 0.17 | 0.61 | 0.59 | 3.5 (3.4–3.8) | 3.5 (3.3–3.7) |
| H | 0.436 (0.396–0.476) | 0.17 | 0.58 | 0.58 | 3.4 (3.3–3.6) | 3.5 (3.3–3.6) |
| I | 0.424 (0.387–0.461) | 0.16 | 0.58 | 0.56 | 3.6 (3.3–4.0) | 3.5 (3.2–3.8) |
| J | 0.388 (0.348–0.428) | 0.16 | 0.56 | 0.56 | 3.5 (3.3–3.7) | 3.5 (3.3–3.6) |
| M-A | 0.426 (0.389–0.463) | 0.16 | 0.52 | 0.51 | 3.3 (3.1–3.5) | 3.3 (3.1–3.5) |
| M-B | 0.419 (0.390–0.448) | 0.15 | 0.48 | 0.48 | 3.3 (3.1–3.4) | 3.3 (3.1–3.4) |

- **The fast setting plays worse.** It wins 0.434 (0.422–0.446) of 5,500 battles on the eleven regulations other than M-B, and 0.419 (0.390–0.448) of 1,000 on M-B. Regulation E is the only one whose range includes 0.5. An earlier M-B test, 0.450 (0.382–0.518), was too small to show this.
- **It is about 3 times faster.** Early stop saves the 30,000-iteration setting no measurable time. All three settings ran on the same profile-guided engine build, so the speedup leaves out what that build saves. The times move with whatever else the laptop is doing; the ranges cover only the choice of teams.
- **No loss found in team scores.** 532 teams each played 10 opponents twice under each setting. Team win rates from one game per opponent correlate 0.43 across the two settings and 0.42 within one setting, a difference of +0.013 (-0.036 to 0.063). Ten battles a team is a noisy score, so this shows that the settings agree, not that either ranking is precise.
- **Reliability.** No battle failed. Showdown refused 232 of about 150,000 choices in the head-to-head battles. 219 were switches by a Pokémon whose trapping Showdown reveals only when it tries to switch, and the policy chose again. 13 were invalid and took Showdown's default choice. 11 of those came from one Regulation J team pair, where Annihilape is locked into Coaching after its ally fainted; the default is the same move.
- **Replaced run.** An earlier run the same day, `~/vgc-data/foulplay_regulations_2026_12_19/`, used the engine before the fixes to forme-change stats, Tera Shell, per-hit accuracy, Unnerve and Soul-Heart. Its result was the same: 0.432 (0.420–0.444) on the same eleven regulations.

### The Regulation F standard since 2026-12-19

Score Regulation F teams with the fast setting on the engine that has both groups of mechanics and the code review's fixes to them. Its battles are policy 8 in `~/vgc-data/matchup_regf.sqlite`: 142 teams, each playing the same 50 opponents four times, 28,400 battles.

| Setting and engine | Battles in the database | Engine hash | Use |
|---|---|---|---|
| Fast, both groups of mechanics with the fixes | Policy 8, 28,400 battles | `812d2ed1ff63807b` | The standard |
| Fast, both groups of mechanics before the fixes | Policy 7, 28,400 battles | `93b82d5fc06d2946` | Replaced on 2026-12-19 |
| Fast, neither group of mechanics | Policy 2, 28,400 battles | `d7ec59ba4bc7b5eb` | Replaced on 2026-12-19 |
| 30,000 iterations, neither group of mechanics | Policy 1, 7,400 battles | `7c11532aaaa06d12` | Replaced on 2026-12-19 |
| Fast and 30,000 iterations, two engines from the middle of this work | Policies 3 to 6, 890 battles each | Two engines | Test runs only |

- **Neither change to the engine measurably moved the mean win rate.** Over the same 142 teams, the mechanics moved it from 0.514 to 0.515, a change of +0.1 points (-0.7 to 0.9). The fixes then moved it from 0.515 to 0.511, a change of -0.3 points (-0.8 to 0.1).
- **The fixes left most scores alone.** Policies 7 and 8 use the same battle seeds, and 63% of the 7,100 pairings of a team and an opponent ended with the same score. Team win rates correlate 0.91, and 14 of the 20 highest-scoring teams are in both top 20s. The two largest drops were 10 points each, for teams 529 and 566.
- **200 battles do not settle a top 20.** Only 8 of the 20 highest-scoring teams stayed there when the mechanics were added, with a typical change of 5.0 points a team, against 4.9 expected from chance.
- **The fast setting still plays worse than 30,000 iterations.** On the standard engine it wins 0.412 (0.373–0.451) of 500 battles against 30,000 iterations with early stop.
- **Reliability.** No battle failed. Showdown refused 304 of 645,212 choices, against 255 of 650,070 under policy 7 and 1,270 under policy 2. All 304 came from 19 battles, and replaying them showed four causes: Helping Hand chosen with no partner left (115), Dazzling Gleam chosen while disabled on Farigiraf (125) and Indeedee (32), and Tatsugiri told to pass when it had to move (32).
- **Reproducing it.** A rebuilt engine can have a different hash, and then its battles get a new policy number. To add battles to policy 8, set `RUST_ENGINE_BIN` to the kept copy, `~/vgc-data/regf_review_fixes_replay_2026_12_19/engine`. The comparison is `compare.json` in the same folder, and the turns checked against Showdown are in `audit/`.
- **Do not mix policies.** Compare two teams only when both were battled under the same policy.

## Multi-regulation generalization and Gen 9 VGC 2024 Regulation F (2026-12-06, #523)

`code/rust/poke-engine-doubles` and the JavaScript/Python battle stack now support any Pokémon Showdown VGC regulation via format-parameterized dex tables (`code/scripts/export_regulation_dex.cjs`), starting with **Gen 9 VGC 2024 Regulation F** (`gen9vgc2024regf`):

- **Regulation-parameterized dex and rules (`code/data/regf-dex.json`):** Exported from the pinned Showdown runtime (`1,417` species, `938` moves, `583` items) with explicit `rules` (`isChampions: false`, `allowMega: false`, `allowTera: true`, `maxSleepTurns: 3`, `freezeThawPct: 20`, `fullParaDenom: 4`, `statSystem: "evs"`), including Paradox species/abilities (`Protosynthesis`, `Quark Drive`), `Booster Energy`, `Clear Amulet`, `Covert Cloak`, and Ogerpon Masks (`Hearthflame`, `Wellspring`, `Cornerstone`). When loading `code/data/regmb-dex.json` (unchanged), `FormatConfig` sets `is_champions: true` (`allowMega: true`, `allowTera: false`) and gates off the newly added Regulation F mechanics so Champions Regulation M-B keeps exact parity. `Agent.rustClient()` fails fast if the Rust daemon's loaded dex format does not match the battle format.
- **Terastallization in Rust and JavaScript:** Restored `tera_type`, `base_types`, `terastallized`, `can_tera`, `stellar_boosted_mask`, `side.tera_used`, `SlotAction::Move { ..., terastallize }`, Tera STAB (`2.0×` matching base+Tera, `1.5×` new Tera or retained base, `2.25×` Adaptability, `60` base-power floor, and Stellar `2.0×`/`1.2×` once per type), defensive type override, `Tera Blast` (physical/special category override and Stellar `100` BP `2.0×` vs Terastallized foes with `-1 Atk / -1 SpA` self-drop even through Substitute), Ogerpon Masks (`1.2×`) + `Embody Aspect` (on Tera and re-switch-in) + `Ivy Cudgel` typing, and upstream `poke-engine`'s `USED_TERA = -75.0` evaluation term (gated by `format.allow_tera`). `foul_play_doubles.cjs` tracks `-terastallize`, `stellarBoostedTypes`, `swap` (Ally Switch), `Shed Tail`, `Protosynthesis`/`Quark Drive` stat boosts (distinguishing Booster Energy vs weather/terrain activation), Grassy Glide terrain priority, Gen 9 ceiling-rounded foe HP percentages, and hidden-nature / non-31 IV EV spread sampling (`Spreads.sampleSpread`).
- **Isolated Regulation F database and 50-team meta opponent sample (`code/scripts/build_regf_matchup_db.py`):** Seeded `~/vgc-data/matchup_regf.sqlite` (`format_id = 'gen9vgc2024regf'`) from `cameronangliss/vgc-bench@72057ce1` (`466` verified EV pastes -> `455` distinct canonical teams, `455/455` Showdown-legal with `Tera Type:` and non-31 `IVs:` preserved). Pinned a deterministic 50-team Regulation F meta opponent sample (`meta50_sample`, `code/data/regf-meta50-sample.json`: uniform without replacement over unique 6-species compositions, disjoint from the `42` source teams and exemplars in OLMo 2 / OLMo 3 Probe 2A, the 2-shot Showdown paste completion benchmark from #521) and a leak-free EV/IV/nature/Tera spreads dataset (`code/data/foul-play-doubles-regf-spreads.json`, `148` species, `2,009` spread rows with non-31 IVs preserved, excluding all `50` opponent compositions and verified before battles via `check_regf_spreads`). `matchup_db` and `RustMatchupRunner` strictly enforce `format_id` isolation and refuse Champions Regulation M-B default policies, runners, or held-out helpers on Regulation F databases.
- **Verification (2026-12-06):**
  - Showdown replay parity audit (`foul_play_doubles_audit.cjs --format gen9vgc2024regf`, `50` battles, `1,378` decisions): **`94,096 / 94,104` (`99.991%`)** exact field-by-field parity, **`4,792 / 4,792` (`100%`)** Terastallization checks and **`4,792 / 4,792` (`100%`)** `stellarBoostedTypes` checks matched, `0` errors, `0` unbuilt states.
  - Rust-vs-Showdown differential audit (`audit_rust_vs_showdown.cjs`, `50` Reg F games, `290` turns, `101` Terastallize actions, `2,320` HP checks): **`96.47%` faint agreement** and **`0.0509` mean absolute HP fraction error** (vs. **`96.45%`** and **`0.0512`** on `50` Reg M-B games; **`96.35%`** faint agreement on the standard `20`-game Reg M-B audit).
  - Native Rust search throughput: **`824,320` MCTS iterations/s** on Regulation F (`742,912/s` on Regulation M-B).
