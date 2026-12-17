# Pre-registration: Tables-off high-win sampling fixes and staged Foul Play battle contract for standard Byte-Pair Encoding (BPE) text diffusion

Pre-registered 2026-12-07 before any BPE field-decoupled or pass-scheduled sampling runs and before any Foul Play deterministic argmax battles. Run type: **confirmatory** staged inference-time evaluation (zero new model training) on two already-trained standard BPE text diffusion checkpoints.

- **Wayfinder map:** [Legality versus effective species in the competitive high-win band: is the collapse a constant property of training or breakable without tables?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/548)
- **Pre-registration grilling ticket:** [Tables-off high-win fixes: which shortlist and Foul Play battle contract get pre-registered?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/552)
- **Historical causal baseline (retired atomic 84-field checkpoints):** [Battle-free 3-seed causal ablation matrix on the competitive high-win band (`tables=False`)](causal-ablation-high-win-band-551.md) — proved that global Classifier-Free Guidance (`γ = 2.0`) drives `≥ 50%` of the supported-band excess diversity drop and that committing species first with weaker species guidance and sharpened sets (`γ_species = 1.0, γ_sets = 2.0, T_sets = 0.75`) improves both legality and diversity simultaneously.
- **Scope pivot (owner decisions 2026-12-05 and 2026-12-07):** Per `AGENTS.md` (*Standard text diffusion stack*) and owner decisions in this grilling session (*"Choose Option A to make this work where people are interested in using tool people already used"*; *"yes, permanently rule out atomic 84-field retraining"*), all new Foul Play battle runs and retraining on bespoke atomic-tokenizer 84-field checkpoints (`Net84`) are permanently out of scope. This contract evaluates the transferable sampling fixes strictly on our already-trained **standard BPE text diffusion** checkpoints.

---

## 1. Prior-work & codebase check (`build-experiment` Step 1)

- **Project docs (`code/docs/`):**
  - `code/docs/causal-ablation-high-win-band-551.md` established the mechanism on stored atomic 84-field checkpoints (`tables=False, repair=False`): global CFG (`γ = 2.0`) caused `54–86%` of the supported-band (`12/24`, `0.531`) excess drop in 5-team effective species (`eff5`); field-decoupled `(γ, T)` under unconstrained confidence order backfired (`0/8` arms passed, crashing `eff5` to `6.85–7.64` because cooling sets delayed species draws past pass `16`); pairing species-first-then-confidence with `(γ_species = 1.0, T_species ∈ {1.0, 1.25})` and `(γ_sets = 2.0, T_sets = 0.75)` raised both legality (`84.0–95.5%`) and diversity (`+57–198%` gap closure).
  - `code/docs/ettin-17m-phase-change.md` measured the exact same CFG collapse on **Pretrained Ettin 17M, cooled ep50 Warmup–Stable–Decay** (`enc_mdlm_full_17m_phase_bundle_cd50`, `644`-token fixed-width JSON canvas, `324` passes = `1` token/pass): guided CFG (`ask = 0.53, g = 2.0`) reached `93.8%–98.4%` legality (`0.0%` exact copies, `0.0%` Stat Points `> 66`, `1.6%` unknown move) by collapsing to `2/32` distinct line-ups (`effective_species = 6.70`), whereas unguided (`g = 1.0`) restored `15/32` line-ups (`effective_species = 8.53`) with `0.0%` unknown species/items and failed almost solely on `not a Reg M-B move = 75.0%` (move subword splicing).
  - `code/docs/net84-bpe-50k-phase-change.md` and [the Warmup–Stable–Decay cooldown run on the small from-scratch BPE diffusion model](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/572) observed the same guided CFG diversity collapse on the `272`-token standard end-padded `[EOS]` layout (`78.1%` first-try legal in `fp32` with narrow line-up diversity under confidence order vs. `34/64` distinct line-ups under uniform random order).
  - `code/docs/tables-off-decoding-orders-450k.md` established the empirical Foul Play deterministic argmax bootstrap noise floor (`±0.0125` at `288` teams, `±0.015` at `192` teams, `±0.011` at `384` teams) and the `≥ −0.015` paired non-inferiority guard.
- **External literature (from [the map's literature review](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/549)):** Early-pass / schedule-decoupled Classifier-Free Guidance (limiting guidance intervals to late/mid denoising passes, e.g., Kynkäänniemi et al. 2024; MDLM / LLaDA masked diffusion sampling) and structured two-stage unmasking directly motivate testing both **field-decoupled guidance** (on fixed-span canvases) and **pass-scheduled guidance** (on variable-length `[EOS]`-padded text).

---

## 2. Experiment contract

Every row below is verified from opened repo files (`code/scripts/ettin_mdlm_data.py`, `code/scripts/ettin_mdlm_sample.py`, `code/scripts/ettin_mdlm_eval.py`, `code/scripts/net84_bpe_models.py`, `code/scripts/net84_bpe_train.py`, `code/docs/ettin-17m-phase-change.md`, `code/docs/net84-bpe-50k-phase-change.md`, `code/docs/tables-off-decoding-orders-450k.md`) and local checkpoints on disk.

| Row | Locked specification |
| --- | --- |
| **Claim** | On already-trained **standard BPE text diffusion** checkpoints sampled strictly without legal Pokémon construction tables (`tables = False`, `lookahead = False`) and without Stat Alignment repair (`repair = False`) at `1` token per pass, inference-time sampling fixes — **species-first field-decoupled guidance and set sharpening** on Pretrained Ettin 17M's fixed-width JSON canvas and **layout-agnostic pass-scheduled guidance or decoding-order fixes** on both Pretrained Ettin 17M and the cooled small from-scratch `[EOS]`-padded BPE checkpoint — break the high-win legality-versus-diversity collapse on the competitive high-win band (`12/24`, `0.531`, and conditionally `14/24–16/24`), moving outside the confidence-order `g = 2.0` control's Pareto frontier (`> 50%` first-try Showdown legality, higher 5-team effective species across all 3 seeds, and non-inferior or higher **Foul Play deterministic argmax win rate**). **Refutation:** either zero candidate arms clear Stage 0 (`> 50%` legality + `3/3`-seed diversity lift over control), or every advancing arm drops Foul Play win rate below the `−0.015` paired 95% confidence interval non-inferiority guard in Battle Stage 1 or Stage 2. **Action if it holds:** adopt the winning table-free BPE sampler as the default high-win inference configuration for our standard BPE text diffusion stack (and test it on the extrapolated `14/24–16/24` tail in Battle Stage 3). **Action if refuted:** keep the finding recorded and evaluate graduating the parked BPE-only ridge-label variance-restoration / species-weighting training track from the parent map's `Not yet specified` section. **Claim reach:** stops at **Foul Play deterministic argmax win rate against the 49 distinct top-50 meta teams** (not behaviour-cloning win rate or live Showdown ladder strength). |
| **Fields** | All **84 team fields** (6 Pokémon × species, ability, item, 4 moves, Stat Alignment, 6 Stat Points `0..32`) generated from a `100%` masked blank canvas as BPE text tokens. **0 fields copied** from any corpus set; **0 fields repaired** (`repair = False`). `IVs = 31` and `Level = 50` are fixed by Regulation M-B rules. |
| **Vocabulary** | Native Ettin BPE tokenizer (`jhu-clsp/ettin-encoder-17m@987607455c61e7a5bbc85f7758e0512ea6d0ae4c`: `50,280` BPE tokens, `50,368` padded embedding rows; `[CLS] = 50281`, `[SEP] = 50282`, `[PAD] = 50283`, `[MASK] = 50284`; no chat template, no `<think>` tokens). Checked against Regulation M-B Showdown validator (`validator-913da36`, format `gen9championsvgc2026regmb`, `code/data/regmb-vocabulary.json`: `347` species, `200` abilities, `149` items, `497` moves, `26` natures, `33` Stat Point values). |
| **Training teams** | **Zero new training** (read-only evaluation of already-trained checkpoints trained on `lossdata84_foul_play_ridge_214k.npz`, `sha256: 91908441ab0d4f524a15369a62a9649b880f7e9434a1fea382d3382dbe8a7e4c`: `214,055` train / `3,344` clean val rows excluding all `1,024` `nats_check_1024.npz` held-out rows and all 50 held-out meta teams ranks 51–100). **Checkpoint 1 (ready now):** Pretrained Ettin 17M cooled ep50 WSD (`~/vgc-data/ettin_17m_phase_change/enc_mdlm_full_17m_phase_bundle_cd50/enc_mdlm_full_17m_phase_bundle_cd50.pt`, `sha256: 70e44cec6f1a2e361f106784b93868f4d653e8a76761b8a63441282940eda9f8`). **Checkpoint 2 (evaluated once its running WSD cooldown finishes):** Small from-scratch `[EOS]`-padded BPE checkpoint (`~/vgc-data/net84_bpe_572/net84_bpe50k_endpad_wsd/net84_bpe50k_endpad_wsd_cooldown_best.pt`, SHA-256 recorded in preflight receipt at launch; stored cosine baseline `net84_bpe50k_endpad_shuffled.pt`, `sha256: 1da0f8b2e84fb9cbe650c496fece4796a02d3ac9991877802aa873dcce3d5d8b`, noted as reference if needed). |
| **Scorer** | **Stage 0 (battle-free screen):** Pinned Showdown TeamValidator (`validator-913da36`, `repair = False`) + 17-rule `inplace_prompt_grid.RULES` violation breakdown, 5-team effective species (`eff5`, 200 random 5-team draws per cell), pooled effective species `exp(H)`, pool-wide distinct line-ups, top-6 species share, exact 84-field training copy rate, 6-species line-up copy rate, and pre-validator vs. post-validator redraw delta. **Battle Stages 1–3:** **Foul Play deterministic argmax** (`rust_foulplay_det`, `30,000` iterations, `1` sample, `VGC_SLOT_ORDER = shuffled`) on both sides against the 49 distinct top-50 meta teams (duplicated meta team weighted twice so weights sum to 50), `49` battles per team, in a **dedicated private SQLite database** per stage/checkpoint so paired arms share an identical opponent schedule with zero cross-arm cache asymmetry. |
| **Search region** | Blank candidates (`100%` of team tokens masked; `324` maskable JSON slot tokens on Pretrained Ettin 17M; `272` tokens on `[EOS]`-padded BPE), `1` token per pass (`324` passes on Pretrained Ettin 17M; `272` passes in `fp32` on `[EOS]`-padded BPE), `tables = False`, `lookahead = False`, `repair = False`, `top_p = 1.0`, Showdown validator redraw with `8×` redraw cap (`MAX_TRIES = 8 × keep`), held-out exclusion (`heldout` 48-field / paste match). **Stage 0 asks:** `12/24`, `0.531` × `3` paired seeds (`s1, s2, s3`) × `64` legal teams/cell (`192` legal teams/ask/arm; uncensored first batch of `96` drafts per cell for exact first-try legality). **Battle Stage 1 (Fast Screen):** `12/24`, `0.531` × `3` seeds × `32` teams/cell (`192` teams / `9,408` battles/arm). **Battle Stage 2 (Option B deepening):** top up `12/24`, `0.531` from `32` → `64` teams/cell (`+192` fresh teams → `384` teams / `18,816` battles/arm cumulative). **Battle Stage 3 (Option A tail):** add `14/24`, `16/24` × `3` seeds × `32` teams/cell (`+192` teams / `+9,408` battles/arm). |
| **Settings** | **Scientific (varied to measure effect):** Classifier-Free Guidance weight (`γ ∈ {1.0, 1.5, 2.0}`), field-decoupled `(γ_species, T_species)` vs. `(γ_sets, T_sets)` paired with species-spans-first-then-confidence decoding (Pretrained Ettin 17M fixed spans), pass-scheduled CFG/temperature (first 25% of passes vs. remaining 75%, both checkpoints), and decoding order (confidence order vs. uniform random order at `T ∈ {1.0, 0.75}`). **Fixed:** frozen checkpoints (zero retraining), `1` token/pass, `tables = False`, `lookahead = False`, `repair = False`, `top_p = 1.0`, `3` paired cell seeds, Foul Play scorer (`30,000` iterations, shuffled slots). **Nuisance:** model layout/checkpoint (Pretrained Ettin 17M fixed-width JSON vs. small from-scratch `[EOS]`-padded BPE — analyzed per checkpoint, never pooled). |
| **Plan** | **Question type:** Pareto question on two axis pairs: **(a) Foul Play deterministic argmax win rate** (supported high-win band `12/24` + `0.531`, and conditionally extrapolated tail `14/24` + `16/24`) vs. **(b) diversity & unconstrained legality** (`eff5` vs. ask-matched 214k ridge corpus floor `11.69` at `12/24` and `11.07` at `0.531`, pooled effective species, distinct line-ups, 6-species line-up copy rate, and first-try Showdown legality `> 50%`). **Previous frontier:** each checkpoint's own `g = 2.0, T = 1.0` confidence-order control (`tables = False`, `repair = False`), with the stored historical atomic 84-field `214k` baseline (`0.5190` high-ask Foul Play win rate, `eff5 = 9.65 / 8.71` tables-off) cited strictly as historical domain reference. **Comparisons planned:** every advancing arm paired against its checkpoint's `g = 2.0` control using 10,000-resample paired bootstrap 95% confidence intervals (resampling whole teams within each arm and shared opponents across arms) plus per-seed signs (`3/3`, `2/3`, etc.). **Smallest effect worth acting on:** `±0.015` Foul Play win rate (non-inferiority guard `CI_low ≥ −0.015`), `+50%` gap closure on `eff5` (or `≥ +1.0` `eff5` on `3/3` seeds), and `> 50%` first-try Showdown legality. **Stopping rule:** stop after Stage 0 if zero candidates pass Gate A + `3/3`-seed diversity lift; stop after Battle Stage 1 if zero candidates clear the `≥ −0.015` non-inferiority guard; stop after Battle Stage 2 if zero candidates confirm a Pareto win at `±0.011` CI. |

---

## 3. Screening arms (`name-experiments`)

Named difference-first following `.claude/skills/name-experiments/SKILL.md`.

### A. Pretrained Ettin 17M (`enc_mdlm_full_17m_phase_bundle_cd50`, `644`-token fixed-width JSON canvas)

*Shared by all 8 Ettin 17M arms: frozen checkpoint `enc_mdlm_full_17m_phase_bundle_cd50.pt` (`sha256: 70e44cec...`), `324` passes (`1` token/pass), `tables = False`, `lookahead = False`, `repair = False`, `top_p = 1.0`, Stage 0 asks `12/24` and `0.531`, `3` paired seeds × `64` legal teams/cell (`96`-draft first batch, `8×` redraw cap).*

| Role | Reader name | Code ID | Decoding order | Guidance `(early/sp → late/sets)` | Temperature `(early/sp → late/sets)` | Transfer mechanism |
| --- | --- | --- | --- | --- | --- | --- |
| Control | **Confidence order, guidance 2.0, T 1.0 (control)** | `ettin_conf_g2_t1` | `confidence` | `2.0` (all tokens) | `1.0` (all tokens) | Baseline (`93.8–98.4%` legal, `2/32` line-ups) |
| Reference | **Guidance 1.0 (no CFG), confidence order** | `ettin_conf_g1_t1` | `confidence` | `1.0` (all tokens) | `1.0` (all tokens) | Global CFG removal check |
| Candidate | **Guidance 1.5, confidence order** | `ettin_conf_g15_t1` | `confidence` | `1.5` (all tokens) | `1.0` (all tokens) | Intermediate global CFG check |
| Candidate | **Species-first then confidence, species γ 1.0 / T 1.0, sets γ 2.0 / T 0.75** | `ettin_stc_gsp10_tsp100_tset075` | Species spans first, then `confidence` | `γ_sp = 1.0`, `γ_sets = 2.0` | `T_sp = 1.0`, `T_sets = 0.75` | Direct transfer of high-legality Pareto winner |
| Candidate | **Species-first then confidence, species γ 1.0 / T 1.125, sets γ 2.0 / T 0.75** | `ettin_stc_gsp10_tsp1125_tset075` | Species spans first, then `confidence` | `γ_sp = 1.0`, `γ_sets = 2.0` | `T_sp = 1.125`, `T_sets = 0.75` | Midpoint diversity–strength sweep |
| Candidate | **Species-first then confidence, species γ 1.0 / T 1.25, sets γ 2.0 / T 0.75** | `ettin_stc_gsp10_tsp125_tset075` | Species spans first, then `confidence` | `γ_sp = 1.0`, `γ_sets = 2.0` | `T_sp = 1.25`, `T_sets = 0.75` | Direct transfer of high-diversity Pareto winner |
| Candidate | **Pass-scheduled CFG (first 25% γ 1.0 / T 1.0, last 75% γ 2.0 / T 0.75), confidence order** | `ettin_sched_g1_to_g2_t075` | `confidence` | `1.0` (passes `1–81`) → `2.0` (passes `82–324`) | `1.0` → `0.75` | Layout-agnostic schedule check |
| Candidate | **Uniform random order, guidance 2.0, T 1.0** | `ettin_rand_g2_t1` | `uniform_random` | `2.0` (all tokens) | `1.0` (all tokens) | Layout-agnostic decoding-order check |

*(Implementation note for `species_then_confidence` on Ettin 17M: `batcher.slot_positions(field='species')` selects the exact token positions of all 6 species spans; during Phase 1, confidence-order unmasking restricts candidate positions strictly to masked species-span tokens until all species-span tokens are filled, then Phase 2 runs standard confidence-order unmasking over the remaining set tokens with `(γ_sets = 2.0, T_sets = 0.75)`.)*

### B. Small from-scratch `[EOS]`-padded BPE model (`net84_bpe50k_endpad_wsd`, `272`-token variable-length text)

*Shared by all 7 `[EOS]`-padded BPE arms: frozen cooled checkpoint `net84_bpe50k_endpad_wsd_cooldown_best.pt` (evaluated once its running WSD cooldown finishes), `272` passes (`1` token/pass) in `float32` (preventing `bf16` early `[EOS]` tail clipping), `tables = False`, `lookahead = False`, `repair = False`, `top_p = 1.0`, Stage 0 asks `12/24` and `0.531`, `3` paired seeds × `64` legal teams/cell (`96`-draft first batch, `8×` redraw cap).*

| Role | Reader name | Code ID | Decoding order | Guidance `(early → late)` | Temperature `(early → late)` | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| Control | **Confidence order, guidance 2.0, T 1.0 (control)** | `bpe_conf_g2_t1` | `confidence` | `2.0` (all passes) | `1.0` (all passes) | Baseline (high legality, collapsed diversity) |
| Reference | **Guidance 1.0 (no CFG), confidence order** | `bpe_conf_g1_t1` | `confidence` | `1.0` (all passes) | `1.0` (all passes) | Global CFG removal check |
| Candidate | **Guidance 1.5, confidence order** | `bpe_conf_g15_t1` | `confidence` | `1.5` (all passes) | `1.0` (all passes) | Intermediate global CFG check |
| Candidate | **Pass-scheduled CFG (first 25% γ 1.0 / T 1.0, last 75% γ 2.0 / T 0.75), confidence order** | `bpe_sched_g1_to_g2_t075` | `confidence` | `1.0` (passes `1–68`) → `2.0` (passes `69–272`) | `1.0` → `0.75` | Layout-agnostic late-sharpened CFG |
| Candidate | **Pass-scheduled CFG (first 25% γ 1.0 / T 1.25, last 75% γ 2.0 / T 0.75), confidence order** | `bpe_sched_g1_t125_to_g2_t075` | `confidence` | `1.0` (passes `1–68`) → `2.0` (passes `69–272`) | `1.25` → `0.75` | Layout-agnostic warmer-early diversity push |
| Candidate | **Uniform random order, guidance 2.0, T 1.0** | `bpe_rand_g2_t1` | `uniform_random` | `2.0` (all passes) | `1.0` (all passes) | Order-based diversity recovery |
| Candidate | **Uniform random order, guidance 2.0, T 0.75** | `bpe_rand_g2_t075` | `uniform_random` | `2.0` (all passes) | `0.75` (all passes) | Cooled random order to push legality `> 50%` |

---

## 4. Four-stage earn-your-way escalation & stopping contract

Locked with owner on 2026-12-07 (Staged order: **Stage 0 Battle-free screen → Battle Stage 1 Fast Screen [Option C] → Battle Stage 2 Supported Deepening [Option B] → Battle Stage 3 Extrapolated Tail [Option A]**):

1. **Stage 0 (Battle-free 3-seed BPE screen) → Battle Stage 1 (Fast Screen):**
   - Run all 8 Ettin 17M arms and all 7 `[EOS]`-padded BPE arms on `12/24` and `0.531` (`3` seeds × `64` legal teams/cell, `96`-draft first batch).
   - Per checkpoint, advance to Battle Stage 1:
     - The **control** (`*_conf_g2_t1`),
     - The **no-CFG reference** (`*_conf_g1_t1`) **only if** its first-try Showdown legality is `> 50%` (otherwise report it strictly as a battle-free diagnostic so it does not stall on redraws), AND
     - Up to **2 top candidate arms** that clear BOTH:
       1. First-try Showdown legality **`> 50%` (Gate A)** on both `12/24` and `0.531`, AND
       2. Higher 5-team effective species (`eff5`) than control on **all 3 individual seeds (`s1, s2, s3`)**, prioritizing arms that close **`≥ 50%`** of the control-to-training-floor excess gap (`11.69` at `12/24`, `11.07` at `0.531` on the 214k ridge table) — or, if none reaches `50%`, the single best Gate-A-passing arm beating control on `3/3` seeds by `≥ +1.0` `eff5`.
   - **Stage 0 stop rule:** If zero candidate arms pass Gate A + `3/3`-seed diversity lift on a checkpoint, stop that checkpoint after Stage 0 and spend zero Foul Play battles on it.

2. **Battle Stage 1 (Fast Screen — Option C) → Battle Stage 2 (Supported Deepening — Option B):**
   - **Budget:** `12/24` and `0.531` × `3` seeds × `32` legal teams/cell = `192` teams / **`9,408` Foul Play battles per arm** (~`24 min`/arm on laptop; `~1.6 h` for 4 arms; empirical 95% CI half-width `±0.015`).
   - **Escalation bar:** Advance the control plus only candidate arm(s) whose paired 95% confidence interval lower bound on supported-band (`12/24` + `0.531`) Foul Play deterministic argmax win rate is **`≥ −0.015`** vs. control (non-inferiority guard), while maintaining `> 50%` first-try legality and wider `eff5`.
   - **Stage 1 stop rule:** If zero candidates clear the `≥ −0.015` non-inferiority guard, **stop after Battle Stage 1**.

3. **Battle Stage 2 (Supported Deepening — Option B) → Battle Stage 3 (Extrapolated Tail — Option A):**
   - **Budget:** Top up `12/24` and `0.531` from `32` → `64` legal teams/cell (`+192` fresh teams / **`+9,408` incremental battles per arm**, reusing Stage 1's `192` teams → `384` teams / `18,816` battles cumulative; ~`+24 min`/arm incremental; tightens paired 95% CI half-width from `±0.015` to **`±0.011`**).
   - **Escalation bar:** Advance the control plus only confirmed Stage 2 Pareto winner(s) whose tighter `±0.011` paired 95% CI confirms non-inferior or higher Foul Play win rate (`CI_low ≥ −0.015`, point estimate not meaningfully trailing) alongside wider `eff5` and `> 50%` legality.
   - **Stage 2 stop rule:** If zero candidates confirm a Pareto gain at `±0.011` CI, **stop after Battle Stage 2**.

4. **Battle Stage 3 (Extrapolated High-Win Tail — Option A):**
   - **Budget:** Add asks `14/24` (`n = 86` training rows) and `16/24` (`n = 0` training rows) × `3` seeds × `32` legal teams/cell (`+192` teams / **`+9,408` incremental battles per arm**, ~`+24 min`/arm incremental).
   - **Purpose:** Verify whether the confirmed supported-band BPE sampling fix maintains its Foul Play win rate, `> 50%` legality, and reduced line-up copying when extrapolating past ridge support — and supply direct empirical evidence on whether the parent map's parked BPE ridge-label calibration training track needs to graduate.

---

## 5. Noise floor & battle budget (`build-experiment` Step 3)

- **Stage 0 legality & diversity noise:** `288` first-try draws per `(arm, ask)` (`3` seeds × `96` first-batch drafts) gives binomial SE `≤ 2.9 pp` at `50%` and `≤ 2.1 pp` at `85%`. Requiring `3/3` paired seeds to beat control on `eff5` blocks single-seed noise.
- **Analytical single-team battle SE:** `sqrt(p(1 − p) / 49) = 0.0714` at `p = 0.5`.
- **Empirical paired bootstrap 95% CI half-widths** (anchored to `code/docs/tables-off-decoding-orders-450k.md`, where `288` teams gave `±0.0125`):
  - **Battle Stage 1 (`192` teams / `9,408` battles per arm):** `±0.015` (matches the `±0.015` smallest actionable win-rate gap; screens out obvious regressions fast at ~`24 min`/arm).
  - **Battle Stage 2 (`384` teams / `18,816` battles per arm cumulative):** **`±0.011`** (cleanly separates `±0.015` effects with margin, at `+24 min`/arm incremental).
  - **Battle Stage 3 (`+192` tail teams / `+9,408` battles per arm):** `±0.015` on the `14/24–16/24` tail and `±0.010` pooled across all `576` teams/arm (`12/24`, `0.531`, `14/24`, `16/24`).
- **Worst-case laptop wall-clock budget (at ~`400` Foul Play battles/min on 8 workers):**
  - Per checkpoint (assuming 3–4 arms in Stage 1, 2–3 in Stage 2, 2 in Stage 3): Stage 1 `~1.2–1.6 h`, Stage 2 `~0.8–1.2 h`, Stage 3 `~0.8 h` → **`~2.8–3.6 h` per checkpoint** (`~5.5–7.2 h` if both checkpoints clear every stage; `0 h` if a checkpoint fails Stage 0).

---

## 6. Predictions written before Stage 0 and Foul Play battles

1. **Direct field-decoupled transfer breaks Pretrained Ettin 17M's `2/32` line-up collapse without losing legality:** On `enc_mdlm_full_17m_phase_bundle_cd50`, unguided `g = 1.0` already achieved `0.0%` unknown species and `15/32` line-ups while failing almost purely on `not a Reg M-B move = 75.0%`. Unmasking species spans first at `(γ_sp = 1.0, T_sp ∈ {1.0, 1.125, 1.25})` and sharpening the remaining set spans at `(γ_sets = 2.0, T_sets = 0.75)` will eliminate most move subword splicing (clearing `> 50%` legality, targeting `70–90%`) while lifting `eff5` from `~6.7` into the `9.5–13.0` range.
2. **Pass-scheduled CFG on Pretrained Ettin 17M will underperform explicit species-first decoupling on legality or diversity:** Because `[PAD]` tokens commit early under confidence order, the first 25% of passes on the 644-token JSON canvas spend many passes on `[PAD]` rather than species; comparing `ettin_sched_g1_to_g2_t075` directly against `ettin_stc_gsp10_tsp100_tset075` cleanly tests whether a layout-agnostic schedule can match explicit field spans.
3. **On the `[EOS]`-padded BPE checkpoint, cooled uniform random order (`bpe_rand_g2_t075`) and intermediate/pass-scheduled CFG (`bpe_conf_g15_t1`, `bpe_sched_g1_to_g2_t075`) will be the strongest Gate-A contenders:** Earlier `fp32` diagnostics showed `bpe_rand_g2_t1` restores real diversity (`34/64` line-ups) while `bpe_conf_g2_t1` collapses diversity at `78.1%` legality; cooling random order to `T = 0.75` or relaxing early CFG should find the interior Pareto sweet spot above `50%` legality.
4. **Foul Play win rate will hold within `±0.015` at moderate species warming (`T_sp = 1.0` / `1.125`) and face its sharpest strength test at `T_sp = 1.25`:** Warming species to `1.25` cuts line-up copying substantially, so Battle Stages 1–2 will determine whether those non-copied BPE line-ups preserve Foul Play win rate or trade away `> 0.015` win rate.
5. **Extrapolated `16/24` (`n = 0` ridge support) will remain harder than `12/24` / `0.531`:** Even if a sampling fix wins Battle Stages 1–2, `16/24` will show higher line-up copying than the supported band, clarifying whether BPE ridge-label calibration needs to graduate later.

---

## 7. Preflight probes (`build-experiment` Step 2)

Every probe below must be saved under `preflight` in the Stage 0 and Battle Stage 1 results JSON before launching full runs:

| Probe | Status / Action before launch |
| --- | --- |
| **Ceiling** | **Pass (prior):** Stored `enc_mdlm_full_17m_phase_bundle_cd50` hits `93.8–98.4%` legality at `g = 2.0` (`2/32` line-ups) and `15/32` line-ups unguided; `net84_bpe50k_endpad_shuffled` hits `78.1%` guided legality (`fp32`) and `34/64` line-ups under random order; 214k ridge corpus floor is `eff5 = 11.69` (`12/24`) and `11.07` (`0.531`). |
| **Round trip** | **Mandatory in Stage 0 preflight:** Verify `20/20` real teams encode → decode → Showdown validate (`repair = False`) identically on both checkpoints (already verified in `code/docs/ettin-17m-phase-change.md` and `code/docs/net84-bpe-50k-phase-change.md`; re-verify under the new sampler entry points). |
| **Coverage** | **Pass (verified):** Both checkpoints use pinned Ettin BPE (`50,280` tokens / `50,368` rows) covering `100%` of `lossdata84_foul_play_ridge_214k.npz` (`0` dropped teams). |
| **Read teams** | **Mandatory in Stage 0 smoke:** Eye-read `3` raw decoded teams per new sampler mode (`species_then_confidence`, `pass_scheduled`, `uniform_random`) checking for zero leftover `[MASK]`, intact formatting, no mid-slot `[PAD]` corruption, no `[EOS]` truncation, and sensible Pokémon sets before launching the full 3-seed Stage 0 sweep. |
| **Training smoke** | **Skipped (evaluation only):** Zero model training occurs; both checkpoints are frozen. |
| **Controls** | **Mandatory before Battle Stage 1:** Verify `rust_foulplay_det` (`30,000` iters, shuffled slots) in the dedicated private SQLite DB on top-50 meta controls (~`0.50`) and uniform-legal HPS controls (~`0.01–0.05`), or cite verified policy-10 control receipt from the same Rust binary commit. |
| **Invariance** | **Enforced in code:** Hard guard aborting if `VGC_SLOT_ORDER != shuffled`. |
| **Repeat** | **Mandatory before Battle Stage 1:** Run `--smoke` twice on one arm/seed confirming deterministic sampled pastes (fixed per-team seed) and matched opponent schedule / shuffled-slot seeding through `RustMatchupRunner`. |
| **Separation** | **Pass (verified):** `lossdata84_foul_play_ridge_214k.npz` has `0` overlap with held-out ranks 51–100 and `0` overlap with `nats_check_1024.npz`; sampling loop rejects any `heldout` match. |
| **Condition** | **Mandatory in Stage 0 preflight:** Confirm output distribution shifts monotonically across `g = 1.0 → 1.5 → 2.0` on fixed seeds for both checkpoints. |
| **Copies** | **Logged in every stage:** Report both exact 84-field canonical training copies (`team_key`) and 6-species line-up training copy rate alongside `eff5` and distinct line-ups. |

---

## 8. Out of scope

- **All new Foul Play battle runs and retraining on bespoke atomic-tokenizer 84-field checkpoints (`Net84`):** Permanently ruled out (owner decisions 2026-12-05 and 2026-12-07). Stored atomic 84-field causal ablation and battle numbers remain strictly historical reference baselines.
- **Legal Pokémon construction filter (`tables = True`, with or without lookahead):** Permanently out of scope (owner decision 2026-12-03: *"table should be false"*).
- **Stat Alignment repair (`repair = True`):** Excluded; raw model fields reach Showdown and Foul Play untouched.
- **Low-win-rate asks (`1/24–11/24`) and extreme out-of-distribution asks (`18/24–23/24`):** Out of scope per parent map.
- **Behaviour-cloning battle grids:** Foul Play deterministic argmax is the sole battle scorer.
- **Larger Ettin scales (`68M`, `150M`, `400M`):** Permanently dropped (owner decision 2026-12-07).

---

## 9. Deviations from pre-registration

- 2026-12-14: Adopted Foul Play deterministic argmax `policy_id = 15` with `10,000` turn iterations, leads-first Team Preview `2,500 + 500`, lazy node expansion, and early stop in place of `30,000` turn iterations for Battle Stages 1 to 3. Stage 0 is battle-free and unaffected.
- 2026-12-15: Per owner decision to test all relevant text diffusion models, Stage 0 evaluates all three cooled standard BPE checkpoints on disk separately: `enc_mdlm_full_17m_allglobal_wsd_cooldown.pt` (`84d68f02de28`), `enc_mdlm_full_17m_phase_bundle_cd50.pt` (`70e44cec6f1a`), and `net84_bpe50k_cls_endpad_wsd_cooldown_best.pt` (`c1567610e149`). The `[CLS]`-anchored cooldown checkpoint replaces the un-anchored `net84_bpe50k_endpad_wsd_cooldown_best.pt` checkpoint, which scored `0.0%` confidence-order legality in issue `#572` due to the pure-RoPE all-mask `[SEP]` singularity.
- 2026-12-16: Per owner decision, removed Stage 0 tiering (`>= 50%` per-seed closure versus `+1.0` fallback) because `policy_id = 15` runs 10,000 battles in about 3.1 minutes on this Mac. Battle Stage 1 now advances each checkpoint's control plus the top two non-dominated Pareto-frontier candidates clearing 50% legality on both asks and beating control on all 3 seeds, which selects both Pareto endpoints (`ettin_rand_g2_t1` and `ettin_stc_gsp10_tsp125_tset075`) on both Ettin 17M checkpoints. Also adopted the three-level copy vocabulary (Line-up copy on 6 species, Set copy on 48 build fields, Exact copy on 84 fields), recorded unconstrained no-table sampling as the repo default, and verified that Stage 0 cells ran on CUDA in uniform precision (`bf16` for Ettin 17M and `fp32` for small BPE across 54 early Modal L4 cells and 84 Hugging Face A100 cells; zero screen cells ran on local Mac MPS).
- 2026-12-17: Per owner decision (*"Yes, agree there is no need to have stages"*), dropped all field-staged decoding (`species_first`, `species_then_confidence`, `species_then_margin`), two-stage guidance and temperature schedules, and pass-scheduled guidance from active BPE battle plans (`#548`, `#586`, `#509`, `#589`) because field stages depend on fixed token positions rather than generalizing across standard BPE text layouts. Removed `stage1_guidance`, `stage1_temperature`, and `early_pass_frac` schedule code from `ettin_mdlm_sample.py`, `net84_bpe_train.py`, and `bpe_sampling_comparison.py`. Archived Stage 0 `#585` results remain read-only historical records.

---

## 10. Results

### Stage 0 battle-free 3-seed BPE sampling comparison (completed 2026-12-16)

All 138 cells completed across all three cooled standard BPE checkpoints at `1` token per pass, `top_p = 1.0`, `96`-draft uncensored first batch, target `64` kept Showdown-legal non-held-out teams per cell (`8x` redraw cap), and default unconstrained sampling (`tables = False`, `lookahead = False`, `repair = False`). Every Ettin arm reached 64 kept teams per cell; four low-legality small-BPE pairs hit the 512-draw cap short of 192 kept teams per ask (`bpe_sched_g1_to_g2_t075` kept 163 and 97; `bpe_conf_g1_t1` kept 188 and 148). Across all 8,660 kept teams, direct verification confirmed `0` exact 84-field copies (`0.0%`) and `24` set copies on 48 build fields (`0.0%` to `1.6%` per arm). Full JSON: `~/vgc-data/bpe_tables_off_screen_585/stage0_results.json`. Summary and ECharts figures: `artifacts/bpe-tables-off-screen-585/`.

1. **Pretrained Ettin 17M, all-global clean `1/t` ELBO Warmup-Stable-Decay cooldown** (`enc_mdlm_full_17m_allglobal_wsd_cooldown.pt`, `84d68f02de28`):
   - Confidence-order `g = 2.0` control hit `100.0%` / `100.0%` legality while collapsing to `eff5 = 6.46` / `6.53` and `3 / 3` distinct line-ups (`100.0%` line-up copy, `0.5%` set copy, `0.0%` exact copy).
   - Uniform random order, guidance 2.0 (`ettin_rand_g2_t1`) cleared `89.6%` / `88.9%` legality and widened `eff5` to `10.67` / `9.17` (`+4.21` / `+2.64` `eff5`, `69.4%` mean gap closure, `116 / 82` distinct line-ups, `91.7%` line-up copy, `0.8%` set copy, `0.0%` exact copy).
   - Species-first temperature 1.25, sets guidance 2.0 and temperature 0.75 (`ettin_stc_gsp10_tsp125_tset075`) hit `99.3%` / `99.3%` legality and widened `eff5` to `9.18` / `8.35` (`+2.72` / `+1.82`, `46.0%` mean gap closure, `38 / 42` line-ups, `99.2%` line-up copy, `0.0%` set copy, `0.0%` exact copy).
   - Pass-scheduled CFG (`ettin_sched_g1_to_g2_t075`) stayed collapsed at `eff5 = 6.46` / `6.63` (`4 / 4` line-ups) because `[PAD]` tokens consume the first 25% of passes on the fixed-width JSON canvas.
   - Advancing Pareto shortlist: `ettin_conf_g2_t1`, `ettin_rand_g2_t1`, and `ettin_stc_gsp10_tsp125_tset075`.
2. **Pretrained Ettin 17M, epoch-50 Warmup-Stable-Decay cooldown** (`enc_mdlm_full_17m_phase_bundle_cd50.pt`, `70e44cec6f1a`):
   - Confidence-order `g = 2.0` control hit `95.1%` / `96.2%` legality at `eff5 = 6.02` / `6.35` (`2 / 2` distinct line-ups, `100.0%` line-up copy, `0.0%` set copy, `0.0%` exact copy).
   - Uniform random order, guidance 2.0 (`ettin_rand_g2_t1`) cleared `75.0%` / `75.3%` legality and widened `eff5` to `10.12` / `9.04` (`64.6%` mean closure, `90 / 73` line-ups, `93.8%` line-up copy, `1.6%` set copy, `0.0%` exact copy).
   - Species-first temperature 1.25, sets guidance 2.0 and temperature 0.75 (`ettin_stc_gsp10_tsp125_tset075`) hit `86.5%` / `85.8%` legality and widened `eff5` to `9.36` / `9.42` (`62.0%` mean closure, `53 / 53` line-ups, `97.9%` line-up copy, `0.5%` set copy, `0.0%` exact copy).
   - Advancing Pareto shortlist: `ettin_conf_g2_t1`, `ettin_rand_g2_t1`, and `ettin_stc_gsp10_tsp125_tset075` (`ettin_conf_g1_t1` failed Gate A at `21.9%` / `16.3%`).
3. **Small from-scratch `[CLS]`-anchored `[SEP]`-padded BPE, Warmup-Stable-Decay cooldown** (`net84_bpe50k_cls_endpad_wsd_cooldown_best.pt`, `c1567610e149`):
   - **Stopped at Stage 0**: zero candidates cleared Gate A (`> 50%` on both asks). Confidence-order `g = 1.0`, `g = 1.5`, and both pass-scheduled arms suffered `80.0%` to `86.5%` pooled unreadable output (`77.8%` to `89.6%` per ask) from early `[SEP]` truncation. Cooled random order (`bpe_rand_g2_t075`) reached `50.0%` (`144/288`) at `12/24` and `60.8%` (`175/288`) at `0.531`, missing strict `> 50%` by one team at `12/24` with a `-0.92` validator redraw penalty.

*(Battle Stages 1 to 3 pending issue #586.)*
