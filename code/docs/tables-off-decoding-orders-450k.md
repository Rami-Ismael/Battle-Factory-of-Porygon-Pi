# Tables-off decoding orders on the 450k ridge Foul Play 84-field model: does any decoding order beat species-first?

Pre-registered 2026-12-02, before any Stage-1 Foul Play deterministic argmax battle runs on the shortlisted tables-off arms. Run type: **confirmatory** two-stage decoding-order comparison on a fixed epoch-80 checkpoint.

- **Wayfinder map:** [Decoding orders on the 450k ridge Foul Play 84-field model: does any tables-off decoding order beat species-first?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/509)
- **Pre-registration ticket:** [Pre-register the tables-off decoding-order shortlist, Stage-1 guidance-2 battle contract, and Stage-2 escalation bar](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/512)
- **Prior stages:** Literature and codebase survey ([Survey masked discrete diffusion decoding orders (codebase and 2025–2026 literature) for tables-off 84-field sampling](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/510)) and 5-minute battle-free tables-off sampling probe ([Implement tables-off decoding orders and run the 5-minute battle-free legality and diversity probe on the 450k model](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/511), `code/src/tables_off_orders_probe84.py`, `~/vgc-data/decoding_orders_probe_511/probe_results.json`, `artifacts/decoding-orders-probe-511/`).
- **Next execution ticket:** [Run Stage-1 guidance-2 Foul Play deterministic argmax battles for all shortlisted tables-off decoding orders on the 450k model](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/513).

## Arms

Named following `.claude/skills/name-experiments/SKILL.md` (difference first; shared settings in the caption; exact `code/src/sampler84.py` code IDs).

**Shared by all six Stage-1 arms:** Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model (`foul_play_ridge_gidd_lr_no_table_loss`, checkpoint `stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt`, epoch 80, `sha256: 75fece37618947cbdeaf9a59a3ff8b7023bedcf6c9a8a26f4821ad85620d7f5c`), 84 passes at 1 field per pass, plain masking with carry-over, legal Pokémon construction filter off (`tables = False`, `lookahead = False`), Stat Alignment repair off (`repair = False`), classifier-free guidance `2.0` (Stage 1), value temperature `1.0`, nucleus share `1.0`, Showdown validator redraw (`MAX_TRIES = 1,280` per cell).

| Reader name | Code ID | Pass-by-pass field selection rule | #511 probe legality (576 / 256) | #511 probe line-ups (288 / 16-ask) | #511 eff. species | Role |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Species-first order** | `species_first` | Fixed `diffusion84.ORDER`: 6 species → 6 abilities/items → 24 moves → 6 Stat Alignments → 36 Stat Points | 68.6% / 86.7% | 176 / 24 | 13.04 | Primary tables-off control |
| **Confidence set after species** | `species_then_confidence` | Passes 1–6 fixed species, then `argmax_i max_v p_i(v)` over remaining 78 set fields | **71.7% / 90.2%** | 192 / 24 | **13.17** | Domain + adaptive hybrid (#1 probe legality) |
| **Vocabulary-normalized entropy** | `norm_entropy` | `argmax_i (1 − H(p_i) / log |V_i|)` over all 84 masked fields | 67.0% / 79.3% | 188 / 22 | 12.83 | Unsupervised adaptive order placing species before Stat Points |
| **Top-2 probability margin** | `margin` | `argmax_i (p_i^(1) − p_i^(2))` over all 84 masked fields (Kim et al., ICML 2025) | 69.4% / 85.9% | 191 / 24 | 13.11 | Unnormalized adaptive cluster representative (`ρ = +0.93` with `confidence`) |
| **Position-tempered confidence, temperature 1** | `tempered_confidence_t1` | Sample masked column `i* ∝ max_v p_i(v)` (position temperature `T_pos = 1.0`, value temperature `1.0`) | 65.5% / 78.1% | **199 / 34** | 12.99 | Stochastic adaptive order (diversity upper bound) |
| **Random permutation** | `random_perm` | Independent uniform permutation `π ~ Uniform(S_84)` per team | 63.7% / 80.1% | 191 / 29 | 12.82 | Order-free 1-field/pass baseline |

### Candidates excluded after the #511 probe

- **Reverse, species last** (`reverse_species_last`): Failed the `> 50%` first-try Showdown legality bar (`46.0%` across 576 tries, `7.8%` at ask `4/24`, `150.2` redraw tries/cell).
- **Binomial random, independent unmasking** (`rand_plain`): Violates exact 1-field-per-pass scope (`~37%` idle passes, simultaneous multi-field fills) and trailed **Random permutation** by `−13.5 pp` legality (`50.2%` vs. `63.7%`).
- **Surest-draw** (`surest_draw`): Collapsed diversity to `1/96` distinct line-ups at peak ask `16/24` (`38/288` overall, `2.8%` non-top draws) and stamped identical `32 HP / 32 Atk / 2 Def` spreads onto special attackers before picking species.
- **Top-probability confidence** (`confidence`), **Lowest entropy** (`entropy`), and **Entropy-first confidence, temperature 1** (`entropy_init_t1`): Redundant with **Top-2 probability margin** in the unnormalized adaptive cluster (column-pass Spearman `ρ = +0.93`, `+0.68`, `+0.84`; all finish the 6th species at pass `63.2–64.1` and Stat Points at pass `35.2–39.6`).
- **Random set after species** (`species_then_random_perm`): Dominated by **Confidence set after species** on legality (`69.1%` vs. `71.7%`), overall line-ups (`174` vs. `192`), and peak-ask line-ups (`16` vs. `24`).
- **Pokémon-by-Pokémon order** (`pokemon_by_pokemon`): Deferred to keep Stage 1 to 6 arms (~9.6 h); **Random permutation** holds the non-adaptive baseline slot so the study directly tests whether *any* decoding order beats pure order-free sampling.

## Contract

Every row below is populated from opened project files (`code/src/sampler84.py`, `code/src/diffusion84.py`, `code/src/foul_play_ridge_eval.py`, `code/src/lossdata84_foul_play_ridge.py`, `code/src/line_up_yield.py`, `code/src/alignment.py`, `code/docs/foul-play-ridge-84-fields.md`, and `~/vgc-data/decoding_orders_probe_511/probe_results.json`).

| Row | Locked specification |
| --- | --- |
| **Claim** | On the Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model (`foul_play_ridge_gidd_lr_no_table_loss`, epoch 80) sampled strictly without legal Pokémon construction tables (`tables = False`, `lookahead = False`) and without Stat Alignment repair (`repair = False`), at least one non-default 1-field-per-pass decoding order moves outside **Species-first order**'s Pareto frontier on Foul Play deterministic argmax strength/calibration versus diversity/legality. **Refutation:** every alternative either fails to clear the Stage-1 Option-A escalation bar at guidance `2` or fails to move its 3-seed interval outside **Species-first order**'s Stage-2 guidance `2`/`4`/`8` frontier. **Action if it holds:** confirm the winning order on the Matched-214k ridge Foul Play model (`foul_play_ridge_214k_gidd_lr_no_table_loss`, ep 80) and replace **Species-first order** as the default tables-off sampler for 84-field discrete diffusion. **Claim reach:** stops at **Foul Play deterministic argmax win rate against the 49 distinct top-50 meta teams** (not behaviour-cloning win rate or live Showdown ladder strength). |
| **Fields** | All **84 fields** generated by `Net84` (6 Pokémon × 14 fields: 1 species, 1 ability, 1 item, 4 moves, 1 Stat Alignment, 6 Stat Point bins). **0 fields copied** from any corpus set; **0 fields repaired** (`repair = False` in Stage 1 and Stage 2). |
| **Vocabulary** | Exact Regulation M-B vocabulary (`team84.regulation_vocab()`), 100% match to checkpoint `model.V.itos`: `347` species, `200` abilities, `149` items, `497` moves, `26` Stat Alignments (each plus 1 `[MASK]` token → `348, 201, 150, 498, 27` total tokens), plus `33` Stat Point bins (`0..32`) on each of the 36 Stat Point fields. |
| **Training teams** | **Primary model:** `results/lossdata84_foul_play_ridge.npz` (`sha256: 65cafcbae2ea5189c5b630e9d17308f31bf0dca63d84e95713862f35214808c1`), `449,831` training / `9,180` validation rows labelled by `foul_play_det_ridge_team_bc_v1` (`predictor_id = 1`, `pred_win_rate` mean `0.2667`, SD `0.1298`, max `0.6333`). Excludes all 50 held-out meta teams (ranks 51–100, 48-field match), 500 test teams, and 662 wrong-Mega-Stone teams; `0` overlap with `nats_check.py`'s 1,024 held-out teams. **Confirmation model (Stage 2 only):** `results/lossdata84_foul_play_ridge_214k.npz` (`sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`), `214,055` train / `4,368` val rows. |
| **Scorer** | **Foul Play deterministic argmax** (`rust_foulplay_det`, 30,000 iterations, 1 sample, `VGC_SLOT_ORDER = shuffled`) on both sides against the 49 distinct top-50 meta teams (duplicated meta team weighted twice so weights sum to 50). **Stage 1 & Stage-2 guidance sweeps:** 1 battle per meta team (`49` battles/team, `37,632` battles/arm) in a dedicated private SQLite DB (`~/vgc-data/decoding_orders_513/fp_stage1.sqlite`; separate private DB for Stage 2), paired by shared opponent schedule and fresh cell seeds (`seed0 + seed`). **Stage-2 deep evaluation (elite line-up yield):** 4 fresh battles per meta team (`196` battles/candidate, `LY_POLICY = foulplay`, `FP_CUT = 0.500`, separate private DB). |
| **Search region** | Blank candidates (`84` masked fields), 8 asks (`2/24, 4/24, 6/24, 8/24, 10/24, 12/24, 14/24, 16/24`) × 3 sampling seeds (`1, 2, 3`) × 32 Showdown-legal non-held-out teams (`768` legal teams/arm; `BATCH = 64`, `MAX_TRIES = 1,280` per cell). Filter: Showdown validator redraw (`hps_generate.Validator`) + held-out exclusion (`heldout.is_heldout_text`). Legal Pokémon construction filter OFF (`tables = False`, `lookahead = False`), Stat Alignment repair OFF (`repair = False`). |
| **Settings** | **Scientific (varied to measure effect):** decoding order (`species_first`, `species_then_confidence`, `norm_entropy`, `margin`, `tempered_confidence_t1`, `random_perm`). **Nuisance (varied across stages to trace fair Pareto curves):** classifier-free guidance weight (`2.0` in Stage 1; `4.0` and `8.0` in Stage 2). **Fixed:** checkpoint (epoch 80), 84 passes, 1 field/pass, plain masking with carry-over, value temperature `1.0`, `top_p = 1.0`, `tables = False`, `lookahead = False`, `repair = False`, 8 asks, 3 seeds, 32 teams/cell, Foul Play scorer (`30,000` iterations, shuffled slots). |
| **Plan** | **Question type:** Pareto question on two axis pairs: **(a) Foul Play strength & calibration** (high-ask `12/24–16/24` win rate, peak-ask `16/24` win rate, support `2/24–14/24` ask-versus-got MSE) vs. **(b) diversity & unconstrained legality** (overall distinct line-ups of 768, peak-ask `16/24` distinct line-ups of 96, effective species, novelty vs. 450k and 214k training tables, and first-try Showdown legality). **Previous frontier:** Stage-1 and Stage-2 tables-off **Species-first order** (`tables = False`, `repair = False`) across guidance `2`/`4`/`8` (with historical stored `fp_ridge_450k_ep80` tables-on `g = 2` numbers—peak `0.5210`, high-ask `0.5118`, support MSE `0.0013`, `442/768` line-ups, `24/96` at `16/24`—noted for background context only; no new `tables = True` arm is run). **Comparisons planned:** every shortlisted arm paired against **Species-first order** (`tables = False`, `repair = False`) using 10,000-resample bootstrap 95% CIs resampling whole teams within each arm and shared opponents across arms, plus per-seed signs (`3/3`, `2/3`, etc.). **Baselines:** **Species-first order** (domain control) and **Random permutation** (order-free baseline). **Battle budget:** Stage 1 = `6 × 37,632 = 225,792` Foul Play battles (~9.6 h on laptop, detached, queued behind running jobs). Stage 2 (conditional on Option-A escalation) = `2 × (1 + k)` guidance `4`/`8` grids (`150,528–225,792` battles, ~6.4–9.6 h for `k = 1–2` contenders) + 4-battle Foul Play elite line-up yield re-battles (~3–6 h) + conditional Matched-214k confirmation (`37,632` battles per confirmed winner, ~1.6 h each). **Stopping rule:** stop at the end of Stage 1 if zero contenders clear the Option-A escalation bar below; otherwise complete Stage 2 to its locked guidance `4`/`8`, 4-battle elite yield, and conditional Matched-214k confirmation endpoints. |

## Stage-2 escalation bar (Option A — owner decision 2026-12-02)

A decoding order must **earn its way into Stage 2** at guidance `2` rather than advancing automatically on a tie:

1. **Advancing from Stage 1 (guidance `2`) to Stage 2 (guidance `4`/`8` Pareto sweep + 4-battle Foul Play elite line-up yield):**
   Advance at most **2 contenders** alongside **Species-first order** (`tables = False`, `repair = False`). An order qualifies only if it clears at least one of two paths against **Species-first order** (`tables = False`, `repair = False`):
   - **Path A — Strength or calibration win:**
     - High-ask (`12/24–16/24`, 288 teams) Foul Play win rate **`≥ +0.015`**, **OR**
     - Peak-ask (`16/24`, 96 teams) Foul Play win rate **`≥ +0.020`**, **OR**
     - Support (`2/24–14/24`, 672 teams) ask-versus-got MSE **`≤ −0.0005`**
     - *Confidence / collapse guard:* either the paired 95% CI excludes zero, or the point estimate clears the threshold without dropping overall distinct line-ups by more than `15%` (preventing mode-collapse winners).
   - **Path B — Diversity or legality Pareto extension at non-inferior strength:**
     - Overall distinct line-ups (of 768) **`≥ +10%`**, **OR**
     - Peak-ask (`16/24`) distinct line-ups (of 96) **`≥ +25%`**, **OR**
     - First-try Showdown legality **`≥ +3.0 pp`**
     - *Non-inferiority guard:* paired 95% CI lower bound on high-ask (`12/24–16/24`) Foul Play win rate **`≥ −0.015`** **and** paired 95% CI upper bound on support (`2/24–14/24`) ask-versus-got MSE **`≤ +0.0005`**.
   - **Tie-breaker if > 2 orders qualify:** prioritize (1) any Path-A strength/calibration winner, then (2) the Path-B contender with the largest diversity/legality gain per unit of high-ask win-rate trade-off.
2. **Stage-1 stop rule:** If **zero** contenders clear Path A or Path B at guidance `2`, **stop after Stage 1**, keep **Species-first order** (`tables = False`, `repair = False`) as the winner, and skip Stage-2 guidance `4`/`8`, 4-battle elite yield, and Matched-214k confirmation (~15–20 h saved).
3. **Matched-214k confirmation gate:** Run confirmation on the **Matched-214k ridge Foul Play labels, table-free 5e-4 model** (`foul_play_ridge_214k_gidd_lr_no_table_loss`, epoch 80, `tables = False`, `repair = False`) **only** for a Stage-2 contender whose guidance `2`/`4`/`8` curve moves **outside** **Species-first order**'s Pareto frontier with its 3-seed interval clearing the frontier (per `GLOSSARY.md` *Good enough* and `run-experiment` §3.3).

## Stat Alignment repair OFF (`repair = False`) and pre-registered `repair = True` prediction

Per owner decision (2026-12-02), Stage 1 runs with **Stat Alignment repair OFF (`repair = False`)** first so all 84 model-generated fields reach Foul Play untouched, and logs on every battled team how often `alignment.repair_nature` *would* overwrite the model's nature and how often the raw nature actively fights the Pokémon's move split (dropping Attack on a physical attacker or Special Attack on a special attacker).

### Pre-battle diagnostic measured on the 450k epoch-80 checkpoint (2026-12-02)

Measured across `96` raw sampled teams (`576` Pokémon per arm; `32` teams each at asks `4/24`, `10/24`, `16/24`, `guidance = 2.0`, `tables = False`, `seeds = 20261202 + ask_num`, zero battles run):

| Reader name | Code ID | `repair_nature` would change (asks `4, 10, 16`) | Raw Stat Alignment fights moves (asks `4, 10, 16`) | At peak ask `16/24`: would change / fights moves |
| --- | --- | ---: | ---: | ---: |
| **Species-first order** | `species_first` | 20.5% (`118/576`) | 16.7% (`96/576`) | 1.0% / 1.0% |
| **Confidence set after species** | `species_then_confidence` | 15.5% (`89/576`) | 11.6% (`67/576`) | 3.1% / 3.1% |
| **Vocabulary-normalized entropy** | `norm_entropy` | 12.3% (`71/576`) | 8.3% (`48/576`) | **0.0% / 0.0%** |
| **Top-2 probability margin** | `margin` | 16.3% (`94/576`) | 11.3% (`65/576`) | 2.6% / 1.0% |
| **Position-tempered confidence, temperature 1** | `tempered_confidence_t1` | 13.0% (`75/576`) | **7.5%** (`43/576`) | **0.0% / 0.0%** |
| **Random permutation** | `random_perm` | 14.6% (`84/576`) | 10.8% (`62/576`) | 0.5% / **0.0%** |

### Pre-registered prediction for turning `repair = True` ON (for post-Stage-1 owner judgment)

1. **At high and peak asks (`12/24–16/24`), `repair = True` will fail to clear the actionable bar:** Because raw Stat Alignment conflicts already sit at **`0.0%–3.1%`** at peak ask `16/24`, turning `repair = True` on will change fewer than ~1 Pokémon per 6 teams at peak ask and shift peak-ask (`16/24`) and high-ask (`12/24–16/24`) Foul Play win rate by **`< +0.005`**—well inside the `±0.0125`–`±0.021` noise floor and far below the `+0.015` / `+0.020` actionable bar.
2. **At low and mid asks (`2/24–10/24`), `repair = True` will slightly hurt calibration while slightly raising pooled win rate:** At low asks, the model intentionally generates suboptimal natures (`7.5%–16.7%` fighting moves, highest on **Species-first order**). Turning `repair = True` on would overwrite `12%–21%` of Pokémon with corpus-mode optimal natures, nudging low-ask `got` upward by ~`+0.005` to `+0.015` (raising pooled win rate slightly while slightly **worsening** support `2/24–14/24` ask-versus-got MSE by ~`+0.0001` to `+0.0004`).
3. **Trade-off to judge after Stage 1:** Turning `repair = True` on breaks pure 84-field model autonomy (overwriting a model-generated field using corpus frequency tables) and hides genuine Stat-Alignment coherence advantages of adaptive orders (`7.5%–11.6%` vs. `16.7%` conflicts on **Species-first order**) in exchange for virtually zero high-ask strength gain (`< +0.005`) and worse low-ask calibration. After Stage 1 reports every arm's actual `repair = False` win rate alongside its measured `would_repair_rate` and `fights_moves_rate` per ask, the owner decides whether a `repair = True` check is worth running.

## Noise floor and battle budget

- **Analytical single-team battle SE:** `sqrt(p(1 − p) / 49) = 0.0714` at `p = 0.5` (`49` battles/team). At 5% false positives and 80% power, separating two arms by `δ` from battle luck alone requires `~3.9 / δ²` battles/arm (`~17,333` battles for `δ = 0.015`; `~9,750` battles for `δ = 0.020`).
- **Empirical 450k epoch-80 bootstrap noise floor (including team-draw + opponent variance, from `code/docs/foul-play-ridge-84-fields.md`):**
  - **High-ask band (`12/24–16/24`, `288` teams / `14,112` battles per arm):** paired difference 95% CI half-width is **`±0.0125`** (`450k − 214k` was `−0.0072 [−0.0197, +0.0054]`). **Detectable:** clears the `±0.015` smallest actionable effect cleanly.
  - **Peak ask (`16/24`, `96` teams / `4,704` battles per arm):** difference 95% CI half-width is **`±0.021`** (`−0.0075 [−0.0287, +0.0140]`). **At the detection edge:** `±0.020` sits right at the single-ask noise floor, which is why the high-ask band (`12/24–16/24`, 3× teams) is paired alongside peak ask in the escalation bar.
  - **Pooled across all 8 asks (`768` teams / `37,632` battles per arm):** difference 95% CI half-width is **`±0.0178`** (`−0.0017 [−0.0193, +0.0162]`).
  - **Support ask-versus-got MSE (`2/24–14/24`, `672` teams per arm):** difference 95% CI half-width is **`±0.00065`** (`+0.0000 [−0.0007, +0.0006]`). **Detectable** near `0.0005`–`0.0007`.
- **Stage-1 wall-clock budget:** `6` arms × `37,632` battles = `225,792` Foul Play battles ≈ **`9.6` hours** on the laptop (at the measured ~`1.6` h per 37,632-battle arm on 8 workers).

## Predictions written before Stage-1 battles

1. **Confidence set after species (`species_then_confidence`) is the strongest Stage-2 candidate (via Path B legality/diversity, possibly Path A):** Because it leads all non-collapsed orders on first-try legality (`71.7%` vs. `68.6%`, **`+3.1 pp`**, and `90.2%` vs. `86.7%` at `ask = 0.531`), adds `+9.1%` distinct line-ups (`192/288` vs. `176/288`), cuts raw Stat Alignment conflicts (`11.6%` vs. `16.7%`), and keeps `Move can't learn` lowest (`8.7%`), it will match or modestly beat **Species-first order** on high-ask Foul Play win rate (`−0.005` to `+0.015`) while clearing Path B's `+3 pp` legality bar.
2. **Position-tempered confidence, temperature 1 (`tempered_confidence_t1`) will be the strongest diversity Pareto contender:** It produced `+41.7%` more peak-ask (`16/24`) distinct line-ups (`34/96` vs. `24/96`) and `+13.1%` more overall line-ups (`199/288` vs. `176/288`) with the lowest raw Stat Alignment conflict rate (`7.5%`, `0.0%` at `16/24`). Its key test is whether its extra peak-ask diversity costs `> 0.015` high-ask Foul Play win rate or stays non-inferior and clears Path B.
3. **Top-2 probability margin (`margin`) and Vocabulary-normalized entropy (`norm_entropy`) will match Species-first on high-ask win rate within noise (`±0.015`), with `norm_entropy` showing slightly better set coherence:** Because `norm_entropy` chooses species (`pass 8.1–53.0`) ahead of Stat Points (`pass 52.2`) without domain rules and achieves `0.0%` Stat Alignment conflicts at `16/24`, it will slightly edge `margin` on high-ask team quality despite `−2.4 pp` lower first-try legality, though neither will surpass `species_first` by `> +0.020` on peak win rate.
4. **Random permutation (`random_perm`) will trail on legality and low-ask calibration, confirming decoding order matters when tables are off:** Drawing species late (`mean pass 42.9`, 6th species at `73.2`) already costs `−4.9 pp` legality (`63.7%` vs. `68.6%`, and `28.6%` at `4/24`) and higher `Move can't learn` (`18.4%` vs. `9.9%`); even after validator redraw, it will trail **Species-first order** or **Confidence set after species** on high-ask Foul Play win rate (`−0.010` to `−0.025`) or support MSE.
5. **Tables-off `species_first` (`repair = False`) will stay close to the historical tables-on `fp_ridge_450k_ep80` reference at high asks:** Because unconstrained legality at `16/24` is already `86.5%` and raw Stat Alignment conflicts at `16/24` are `1.0%`, tables-off **Species-first order** will land within `±0.020` of historical tables-on peak win rate (`0.5210`) after Showdown validator redraw.

## Preflight probes (`build-experiment` checklist)

| Probe | Status | Evidence / Action before Stage-1 launch in `#513` |
| --- | --- | --- |
| **Ceiling** | **Pass (prior)** | Stored 450k epoch-80 `species_first` (tables on) reaches `0.5210` peak Foul Play win rate (`65.6%` of teams `≥ 0.50`, `24/96` peak-ask line-ups), while individual sampled teams clear `0.65+` and `#511` probe shows up to `+42%` peak-ask line-up headroom (`34/96` on `tempered_confidence_t1`) and `+3.1 pp` legality headroom (`species_then_confidence`). |
| **Round trip** | **Pass (`#511`, re-check in `#513`)** | `#511` verified `20/20` legal teams decode → paste → Showdown validate → re-encode with identical 84-field canonical team keys (`probe_results.json:preflight.round_trip`). `#513` re-verifies `repair = False` round trip across all 6 shortlisted arms before launching battles. |
| **Coverage** | **Pass (verified 2026-12-02)** | Checkpoint `model.V.itos` matches `team84.regulation_vocab()` 100% (`348 / 201 / 150 / 498 / 27` tokens + `33` Stat Point bins); zero unknown tokens. |
| **Read teams** | **Pass (`#511`, re-check in `#513`)** | `#511` eye-read decoded teams across arms (catching `surest_draw`'s `32 HP / 32 Atk / 2 Def` bug and excluding it). `#513` saves and eye-reads 20 raw `repair = False` teams from the Stage-1 runner before full battle launch. |
| **Training smoke** | **Skipped (no training)** | Experiment evaluates existing frozen epoch-80 checkpoint (`stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt`); no training run occurs. |
| **Controls** | **Mandatory in `#513` pre-launch** | Before full Stage-1 battles, verify `rust_foulplay_det` (`30,000` iters, shuffled slots) in the private Stage-1 DB on top-50 meta controls (~`0.50`) and uniform-legal HPS controls (~`0.01–0.05`), or cite verified policy-10 control run from the same Rust binary commit. |
| **Invariance** | **Enforced in code** | `VGC_SLOT_ORDER = shuffled` hard guard (abort if not `shuffled`, matching `foul_play_ridge_eval.py:309`). |
| **Repeat** | **Mandatory in `#513` smoke** | Run `--smoke` twice on one arm/seed in `#513` confirming deterministic sampled pastes (fixed PyTorch seed) and matched opponent schedule / shuffled-slot seeding through `RustMatchupRunner`. |
| **Separation** | **Pass (verified in PR #488 & `#511`)** | `lossdata84_foul_play_ridge.npz` has `0` overlap with held-out ranks 51–100 and `0` overlap with `nats_check`'s 1,024 held-out teams; sampling loop rejects any `heldout.is_heldout_text(p)` team. |
| **Condition** | **Pass (`#511`)** | `#511` verified ask sensitivity on `species_first` (`tables = False`): first-try legality climbs monotonically `4/24: 47.9% → 10/24: 71.4% → 16/24: 86.5%`, and `nats_check` reproduction hit `222/256 = 86.7%` exactly. |
| **Copies** | **Pass (`#511`, logged in `#513`)** | `#511` measured `0.0%` exact 84-field copies of the 450k training table across all 14 orders. `#513` continues logging exact training copies, within-arm duplicate rates, and novelty vs. both 450k and 214k training tables. |

## Out of scope

- **Legal Pokémon construction filter (`tables = True`, with or without lookahead):** Permanently out of scope for this map (owner decision 2026-12-02: *"No table at all"*). No `tables = True` arm is pre-registered now or planned as a follow-up.
- **Remasking / iterative refinement, parallel multi-field decoding, draw-reshaping sweeps (`temperature ≠ 1.0`, `top_p < 1.0`), behaviour-cloning battle grids, and model retraining:** All out of scope per parent map `#509` (owner decisions 2026-11-30).
- **Stat Alignment repair (`repair = True`):** Excluded from Stage-1 and Stage-2 runs; only revisited if the owner explicitly opts in after reviewing Stage-1's `repair = False` results and logged conflict/trade-off diagnostics.

## Deviations from pre-registration

*(None yet — written before any Stage-1 battle runs.)*

## Results

*(Pending Stage-1 execution in issue `#513`.)*
