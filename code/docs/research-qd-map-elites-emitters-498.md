# Quality-Diversity and MAP-Elites Emitter Survey for Deep Surrogate-Assisted Counter-Team Search

Primary-source research synthesis for [Survey Quality-Diversity and MAP-Elites emitter and variation methods to shortlist 1–2 extra arms alongside random mutation and BPE diffusion refill](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/498) on the parent map [Deep Surrogate-Assisted MAP-Elites on standard BPE text diffusion: faithful DSA-ME reimplementation and emitter comparison](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/497).

---

## Verdict

Shortlist **two extra emitter arms** alongside **Random mutation, online surrogate** (`me_onsurr_rand`) and **BPE diffusion refill, online surrogate** (`me_onsurr_bpe`) on our `8 × 8` Foul Play archive (`10` rounds × `32` real-battled teams/round = `320` teams/run, `3` seeds, seeded strictly from the `500` Foul Play pilot teams):

1. **LLM mutation, online surrogate** (`me_onsurr_llm`) — **primary extra arm:** single-parent semantic mutation using `inception/mercury-2.5` (`high` reasoning effort, DSPy `--constraints legal-choices` schema, `93.3%` measured first-try Showdown legality on held-out Mask Lab tasks) prompted with the cached top-50 meta prefix, the parent elite, and that parent's top-5 worst Foul Play matchups on the locked edit mask. Runs `128` valid children/round (`4×` surrogate oversampling; `$3.0–$3.4` total across all `3` seeds, `~1.9 min/round` at `8` concurrent workers) or `256` valid children/round (`8×` oversampling; `$6.0–$6.8` total across `3` seeds). Pair with a cheap diagnostic control, **LLM mutation, no surrogate** (`me_nosurr_llm`, `32` direct valid children/round, `<$0.85` total across `3` seeds), to verify that our Foul Play surrogate helps rather than biases LLM edits.
2. **Team crossover + mutation, online surrogate** (`me_onsurr_xover`) — **zero-cost structural extra arm:** two-parent inter-elite whole-Pokémon block crossover ($k \in \{2, 3, 4\}$ intact builds from parent $P_1$, $6 - k$ from parent $P_2$) with deterministic Species Clause and Item Clause repair plus a `50%` chance of one light atomic mutation, running at the exact same `8,000`-valid-child inner loop and `$0` compute cost as `me_onsurr_rand`. Directly tests the Quality-Diversity elite-hypervolume hypothesis (recombining discovered multi-Pokémon cores across niches) against single-parent mutation and learned generative refill.

**Do NOT shortlist** two other candidate families as standalone 320-team real-battle arms:
- **Corpus-grounded domain variation** (`me_onsurr_corpus`): already tested in this project's historical MAP-Elites comparison (`code/docs/diffusion-mutation-arm.md`, legacy behaviour-cloning scorer), where hand-written corpus operators trailed uniform legal refill by `−3.84 pp` top-50 (`52.4%` vs. `56.3%`, 95% CI `[−7.56, +0.10]`), tied on held-out ranks 51–100 (`58.2%` vs. `58.0%`), and risked copying frozen corpus sets rather than discovering novel builds.
- **Step-level surrogate-guided discrete diffusion** (`AFGG`, `BReaD`, Tweedie $\hat{x}_0$ steering): primary-source inspection confirms that **BReaD** (`arXiv:2611.22965`) requires continuous Gaussian diffusion gradients (`ForwardUniversalGuidance`) and **AFGG** (`arXiv:2610.22763`) requires a continuous Gaussian diffusion bridge (`CDCD` or `SeqFlow`), neither of which matches absorbing-state Byte-Pair Encoding (BPE) masked text diffusion. Meanwhile, **Chen et al.** (`arXiv:2607.02834`, NeurIPS 2026, Appendix D.2) show that in discrete diffusion, intermediate Tweedie $\hat{x}_0$ steering consistently *underperforms* full-rollout completion, while surrogate pre-screening of full completions dominates unscreened search — which is **already what `me_onsurr_bpe` implements**. Instead, transfer **uncertainty-aware archive infill** (Thompson sampling $\hat{r}_i = \mu_i + \varepsilon_i \sigma_i$ from Chen et al. §2.1, or SAIL Upper Confidence Bound $\mu_i + \kappa \sigma_i$ from Gaier et al., 2018) as a shared surrogate-layer option across all online-surrogate arms whenever the winning surrogate from [Benchmark Foul Play surrogate models](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/507) exposes prediction uncertainty $\sigma_i$.

---

## 1. Candidate Family Decision Matrix

All five candidate families requested in [Survey Quality-Diversity and MAP-Elites emitter and variation methods](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/498) were evaluated against primary papers and our repository's existing measurements on the `8 × 8` Foul Play MAP-Elites protocol.

| Candidate family | Primary literature verified | Compatibility with BPE masked diffusion + `8 × 8` Foul Play archive | Distinctiveness vs. `me_onsurr_rand` & `me_onsurr_bpe` | Extra cost (3 seeds) | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. LLM mutation** (`me_onsurr_llm`, plus optional control `me_nosurr_llm`) | ELM (Lehman et al., 2022); LMX (Meyerson et al., 2024); QDAIF (Bradley et al., ICLR 2024); LLMatic (Nasir et al., GECCO 2024); LLAMBO (Liu et al., ICLR 2024); AlphaEvolve (Novikov et al., 2025) | **High.** Reuses repo's DSPy `legal-choices` stack (`93.3%` first-try legality on `inception/mercury-2.5` `high`) + Showdown validator gate. | **High.** Only semantic, matchup-aware emitter that reads a parent elite's actual Foul Play losses to propose targeted counters. | `$3.0–$6.8` (`me_onsurr_llm`); `<$0.85` (`me_nosurr_llm`) | **Shortlist #1** |
| **2. Faithful DSA-ME & SAIL baselines** | DSA-ME (Zhang et al., GECCO 2022, `arXiv:2112.03534`); SAIL (Gaier et al., EC 2018, `arXiv:1806.05865`) | **Exact foundation.** Confirms our `500`-pilot seeding, geometric-vs-atomic mutation sweep, and surrogate-infill design. | Governs the shared outer/inner loop and infill acquisition rather than adding a new emitter. | `$0` | **Fold into shared protocol** |
| **3. Two-parent team crossover + mutation** (`me_onsurr_xover`) | Iso+LineDD (Vassiliades & Mouret, GECCO 2018, `arXiv:1804.03906`); Hearthstone MAP-Elites (Fontaine et al., GECCO 2019, `arXiv:1904.10656`); Modular QD (Cully & Demiris, IEEE TEVC 2018, `arXiv:1708.09251`) | **Exact.** Operates directly on canonical 6-Pokémon teams with Species/Item Clause repair; `8,000` valid children/round in milliseconds. | **High.** Only two-parent operator; combines intact multi-Pokémon synergistic cores across archive niches. | `$0` (CPU ms) | **Shortlist #2** |
| **4. Corpus-grounded domain variation** (`me_onsurr_corpus`) | Historical repo operators A–F (`code/docs/diffusion-mutation-arm.md`) | Compatible, but already empirically tested in `diffusion_mutation_arm.json`. | **Low.** Trailed uniform legal refill (`−3.84 pp` top-50) and copies frozen corpus builds; largely subsumed by `me_onsurr_bpe` (learned prior) and `me_onsurr_xover` (archive recombination). | `$0` | **Drop** |
| **5. Surrogate-guided discrete diffusion** (`Chen et al.`, `AFGG`, `BReaD`, `SVDD`/`FK-Steering`) | Chen et al. (NeurIPS 2026, `arXiv:2607.02834`); AFGG (Ancilli et al., 2026, `arXiv:2610.22763`); BReaD (Hu et al., 2026, `arXiv:2611.22965`); SVDD (Li et al., 2024, `arXiv:2408.08252`); FK-Steering (Singhal et al., ICML 2025, `arXiv:2501.06848`) | **Mismatch for gradient guidance.** `BReaD` requires continuous GP gradients; `AFGG` requires continuous Gaussian bridge (`CDCD`/`SeqFlow`); Chen et al. D.2 shows Tweedie $\hat{x}_0$ hurts discrete diffusion. | **Low over `me_onsurr_bpe`.** Full-rollout surrogate screening in `me_onsurr_bpe` already captures Chen et al.'s dominant inference-time gain; UCB/Thompson infill transfers to the shared surrogate layer. | `K×` GPU if SMC/FK used | **Drop as separate arm; transfer UCB/Thompson infill** |

---

## 2. Final 4-Arm Emitter Comparison Matrix (Shared Online Foul Play Surrogate, `8 × 8` Archive)

Every arm below shares the exact same `500`-team Foul Play pilot starting archive, `8 × 8` descriptor grid (static offense/bulk ratio × mean battle length in turns), winning online Foul Play surrogate from [Benchmark Foul Play surrogate models](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/507), Showdown validator gate, `10` rounds × `32` real-battled teams/round (`320` teams/run, `3` seeds), `4`-battle finalist verification (`196` battles/finalist), held-out ranks 51–100 evaluation, and single-elite edit logging (`k_masked`, realized `d_edit`, no-op rate, pre-gate legality, novel legal line-ups, archive drift). Names follow `.claude/skills/name-experiments/SKILL.md` (difference first, shared base second).

| Reader name | Code ID | Parent selection & variation operator | Surrogate-screened children / round | Extra compute / API cost (3 seeds) | Scientific role |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Random mutation, online surrogate** | `me_onsurr_rand` | 1 elite → uniform legal refill on locked edit mask ([mutation-level sweep](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/598)) | `8,000` valid | `$0` (CPU ms) | Core generator-free baseline (faithful DSA-ME) |
| **BPE diffusion refill, online surrogate** | `me_onsurr_bpe` | 1 elite → frozen winning standard BPE masked diffusion refill on locked edit mask | `8,000` valid | `$0` (local GPU/MPS) | Core learned text-diffusion emitter |
| **LLM mutation, online surrogate** | `me_onsurr_llm` | 1 elite → `inception/mercury-2.5` (`high`, DSPy `legal-choices` + parent's top-5 worst meta matchups) on locked edit mask | `128` (default) or `256` valid | `~$3.0–$3.4` (`128`) or `~$6.0–$6.8` (`256`) | **Shortlisted Arm #1:** semantic, matchup-aware mutation |
| **Team crossover + mutation, online surrogate** | `me_onsurr_xover` | 2 elites → whole-Pokémon block crossover ($k \in \{2,3,4\}$) + Species/Item Clause repair + `50%` light atomic mutation | `8,000` valid | `$0` (CPU ms) | **Shortlisted Arm #2:** inter-elite core recombination |
| *(Optional control)* **LLM mutation, no surrogate** | `me_nosurr_llm` | 1 elite from ground-truth archive → same `inception/mercury-2.5` operator, all `32` valid children battled directly | `32` valid (no surrogate) | `<$0.85` | Cheap diagnostic checking whether surrogate screening helps or biases LLM edits |

---

## 3. Detailed Design Spec: LLM Mutation (`me_onsurr_llm` vs. `me_nosurr_llm`)

### 3.1 Literature Basis

- **ELM** (Lehman et al., 2022, `arXiv:2206.08896`) demonstrated that replacing blind random edits inside MAP-Elites with an LLM diff/mutation operator produces coherent, domain-valid structural variations even in unseen domains.
- **LMX** (Meyerson et al., 2024, `arXiv:2302.12170`) showed that few-shot prompting with archive parents acts as a domain-general semantic variation operator inside MAP-Elites.
- **QDAIF** (Bradley et al., ICLR 2024, `arXiv:2310.13032`), **LLMatic** (Nasir et al., GECCO 2024, `arXiv:2306.01102`), **LLAMBO** (Liu et al., ICLR 2024, `arXiv:2402.03921`), and **AlphaEvolve** (Novikov et al., 2025, `arXiv:2506.13131`) establish two practical rules for low-budget evolutionary LLM search (`100–500` true evaluations):
  1. **Diagnostic feedback beats blind mutation:** Showing the LLM the parent's concrete failure modes (here, its worst matchups among the 49 top-50 meta teams) turns open-ended paraphrasing into targeted counter-search.
  2. **Surrogate pre-screening compounds LLM quality:** Oversampling LLM proposals by `4×–8×` and filtering through an online surrogate concentrates expensive ground-truth evaluations on promising, archive-expanding children.

### 3.2 Measured Model Choice, Legality, Diversity, and Pricing (Verified in Repo)

Auditing our completed held-out Mask Lab runs (`~/vgc-data/mercury-dspy/heldout/`, `270` masks × `4` reasoning levels using `code/scripts/mercury_dspy_grid.py` with `dspy_structure.py --constraints legal-choices` and the GPT-6 Luna `ShapeAwareProposer` GEPA instructions) and our OpenRouter cost audit (`code/docs/dspy-inkling-2-mini-476.md`) gives exact empirical numbers:

| Model & route | Legality (`270` masks) | Effective / distinct species (whole-Pokémon fills) | Mean prompt tokens (prefix cache %) | Mean output tokens | Mean latency | Verified OpenRouter pricing | Cost / call | Cost / legal edit |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `inception/mercury-2.5` DSPy (`high`) | **252/270 (93.3%)** | `12.28` / `20` | `21,091` (`80.5%`) | `3,273` | `7.35 s` | `$0.04/M` in, `$0.004/M` cached, `$0.15/M` out | `$0.00072` | **`$0.00077`** |
| `inception/mercury-2.5` DSPy (`medium`) | 219/270 (81.1%) | `13.97` / `23` | `21,089` (`79.5%`) | `2,752` | `6.32 s` | Same | `$0.00065` | `$0.00080` |
| `inception/mercury-2.5` DSPy (`low`) | 183/270 (67.8%) | `12.03` / `14` | `21,069` (`76.9%`) | `421` | `2.00 s` | Same | `$0.00032` | `$0.00048` |
| `inception/mercury-2.5` DSPy (`off`) | 180/270 (66.7%) | `11.57` / `13` | `21,067` (`5.9%`) | `157` | `1.73 s` | Same | `$0.00082` | `$0.00123` |
| `thinkingmachines/inkling-2-mini` (`darkbloom/nvfp4`, base raw) | 128/270 (47.4%) | — | `51,282` (`73.8%`) | `10,499` | — | `$0.02625/M` in, `$0.013125/M` cached, `$0.105/M` out | `$0.00194` (`~$0.0008–$0.0012` projected w/ DSPy) | `$0.00410` (pending [Inkling 2 Mini DSPy run](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/478)) |

**Key empirical takeaway:** `inception/mercury-2.5` at **`high` reasoning with DSPy `--constraints legal-choices`** strictly dominates `medium` on **both** first-try legality (`93.3%` vs. `81.1%`) **and** cost per legal edit (`$0.00077` vs. `$0.00080`), while preserving stronger species diversity (`12.28` effective species) than plain Mercury (`8.16`) or Jev (`6.00`). Note that `inception/mercury-2.5` is also the **cheapest high-legality route** because Inception's `90%` prefix cache discount (`$0.004/M` cached input) makes including all 49 compact top-50 meta pastes nearly free (`~$0.00014` prompt cost per call at `80.5%` cache hit). If Inkling 2 Mini clears `≥ 85%` legality in [Run DSPy prompt optimization for Inkling 2 Mini](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/478), it becomes a drop-in secondary route at comparable cost.

### 3.3 Exact Operator, Prompt Context, Retry Handling, and Call Budget

1. **Isolation from crossover (no confound):** Use **single-parent ELM mutation** on the **exact same locked edit mask** as `me_onsurr_rand` and `me_onsurr_bpe` (decided in [the battle-free mutation-level sweep](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/598)). Keeping `me_onsurr_llm` single-parent isolates LLM semantic refill cleanly from two-parent recombination (`me_onsurr_xover`). Two-parent LMX prompting remains an easy follow-up ablation once the core 4-arm comparison finishes.
2. **Prompt structure (prefix-cached + worst-matchup diagnostic):**
   - **Static prefix (cached across all calls in a run):** Frozen `ShapeAwareProposer` system instructions + compact Showdown pastes of all `49` top-50 meta teams (zero held-out ranks 51–100 exposure, zero leakage!).
   - **Dynamic per-call suffix (~1.5k–2.5k tokens):**
     - Parent elite's Showdown paste, current real Foul Play win rate, and its **`5` worst-matchup opponent IDs** from its real Foul Play battle record (strictly top-50 training opponents; e.g., `"Lost to MB012, MB044, MB103, MB218, MB391"`). Include a `--no-matchup-feedback` flag so a parent-only information-matched ablation can be toggled without editing code.
     - Masked paths + per-task `legal_completion_type` Pydantic enum schema (`code/scripts/legal_options.py`) + patch-only `[[ ## fills ## ]]` output format.
3. **Validator and retry policy:**
   - Validate every parsed patch with `showdown_validator.Validator` and check `heldout.is_heldout_text` (drop held-out copies).
   - On Showdown rejection (`~6.7%` of calls at `high`), allow **at most `1` corrective retry** appending the exact Showdown error message (matching `LenientChatAdapter` feedback). If still invalid, discard and log in `pre_gate_legality` — **never** silently fall back to random edits.
   - Reject no-ops (`d_edit == 0`, identical canonical paste to parent) and log `noop_rate`.
4. **Inner-loop call budget (`me_onsurr_llm` vs. `me_nosurr_llm`):**
   - **Why `128–256` valid children/round (not `8,000`):** At `8,000` calls/round × `10` rounds × `3` seeds = `240,000` API calls (`~$185` and `>18 hours`), matching the raw surrogate-evaluation count of CPU random mutation is wasteful. Instead, matching the **real Foul Play battle budget (`320` teams/run)** while running a practical `4×` (`128` valid/round) or `8×` (`256` valid/round) LLM batch screened by the online surrogate directly tests whether fewer, semantically targeted LLM children beat `8,000` random or BPE-diffusion children.
   - **Concrete budget table (all `3` seeds, `10` rounds × `32` battled/round, `inception/mercury-2.5` `high`, `8` concurrent workers):**

| Variant | Valid LLM children / round | Total valid / seed (`3` seeds) | Est. raw API calls (incl. `~6.7%` 1-retry) | Est. API cost / seed (`3` seeds) | Wall clock / round (`8` workers) | Role |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`me_nosurr_llm`** (direct, no surrogate) | `32` | `320` (`960`) | `~345` (`~1,035`) | `$0.25` (**`$0.75–$0.85`**) | `~0.5 min` | Cheap diagnostic control (tests surrogate bias on LLM edits) |
| **`me_onsurr_llm`** (`4×` batch, **recommended default**) | `128` | `1,280` (`3,840`) | `~1,375` (`~4,125`) | `$1.00` (**`$3.00–$3.40`**) | `~1.9 min` | Primary LLM MAP-Elites arm (faster than real Foul Play round) |
| **`me_onsurr_llm`** (`8×` batch, upper budget) | `256` | `2,560` (`7,680`) | `~2,750` (`~8,250`) | `$2.00` (**`$6.00–$6.80`**) | `~3.8 min` | High-screening option if `4×` under-fills `8 × 8` archive cells |

5. **Mandatory smoke decode before full launch (per `AGENTS.md` "Running external models"):** Before any paid `3`-seed run, run a `16`-call battle-free smoke test on pilot elites (`~$0.012`) to verify prefix cache hit rate (`≥ 75%`), first-try legality (`≥ 85%`), non-zero realized edit distance (`d_edit > 0`), and non-collapsed species diversity.
6. **Parent-selection detail for `me_onsurr_llm`:** Because `me_onsurr_llm` generates `128` (not `8,000`) children/round in parallel, draw parents **strictly from the ground-truth archive** (every parent has real Foul Play worst-matchup records!), optionally stratifying across occupied cells (`2`–`4` children per sampled elite) so the `128` proposals span the whole `8 × 8` grid rather than clumping in one cell, then insert all `128` valid children into the surrogate archive and select the `32` best distinct unbattled cells for real Foul Play battles.

---

## 4. Detailed Design Spec: Two-Parent Team Crossover + Mutation (`me_onsurr_xover`)

### 4.1 Literature and Domain Basis

- **Vassiliades & Mouret (GECCO 2018, `arXiv:1804.03906`)** proved that elites occupying different cells of a MAP-Elites archive share a low-dimensional **elite hypervolume** of high-performing genotypic structure; two-parent directional recombination (`Iso+LineDD`) dramatically outperforms isotropic single-parent mutation in both QD-score and coverage.
- **Fontaine et al. (GECCO 2019, `arXiv:1904.10656`)** highlighted multi-card building-block synergy in Hearthstone deckbuilding MAP-Elites, and **Cully & Demiris (IEEE TEVC 2018, `arXiv:1708.09251`)** formalized modular parent selection (uniform vs. curiosity score) and variation inside QD archives.
- In our own VGC Regulation M-B data (`notes/Pairs of teammates carry a team, triples barely matter.md`; `code/docs/mask-lab-foul-play-474.md`), **synergistic Pokémon pairs and cores** (weather, Trick Room, redirection + setup, Fake Out + pivot) drive the largest real Foul Play win-rate jumps (`+12` to `+24 pp` on whole-Pokémon substitutions vs. `<1 pp` on isolated single-field tweaks). Single-parent random mutation (`me_onsurr_rand`) must wait multiple generations to assemble a strong 2- or 3-Pokémon core, whereas two-parent whole-Pokémon crossover assembles intact, already-functional builds from two elites in one step.

### 4.2 Exact Operator Specification

Within each `8,000`-valid-child inner-loop generation on the surrogate archive $M_s$:
1. **Parent selection:** Sample two distinct elites $P_1 \neq P_2$ uniformly at random from occupied cells of $M_s$ (matching Vassiliades & Mouret's global inter-niche pairing; avoids trapping crossover inside one archetype).
2. **Whole-Pokémon block crossover:**
   - Draw split size $k \sim \text{Uniform}\{2, 3, 4\}$.
   - Select $k$ intact Pokémon builds (species, ability, item, 4 moves, nature, and 6 Stat Points kept together as one coherent unit) without replacement from $P_1$.
   - Fill the remaining $6 - k$ slots with intact Pokémon builds drawn without replacement from $P_2$ whose **species family** (`Species Clause`) is not already present in the child.
3. **Deterministic legality repair (before Showdown gate):**
   - **Species Clause overflow** (if $P_1$ and $P_2$ overlap heavily so fewer than $6 - k$ non-colliding builds remain in $P_2$): draw the remaining needed slot(s) from the unused builds of $P_1$ first; if $P_1 \cup P_2$ still has fewer than `6` distinct species families (rare, since each valid parent already has `6` distinct families, so $|P_1 \cup P_2| \ge 6$ **always** holds!), there are always at least `6` distinct species families available across $P_1 \cup P_2$ — so Species Clause repair is guaranteed to complete using only parent builds!
   - **Item Clause collision** (if two inherited builds hold the same non-empty item, e.g., both hold `Focus Sash` or `Leftovers`): keep the item on one randomly chosen colliding slot; for the other colliding slot, replace its item with a uniform legal unused Regulation M-B item compatible with its species/ability (respecting Mega Stone rules via `legal_options.py`).
4. **Light atomic mutation (`p_mut = 0.5`):** With probability `0.5`, apply one unit of the locked random-mutation operator from `me_onsurr_rand` to the recombined child so crossover can still introduce unseen alleles and never stalls once the archive converges.
5. **Gate and metrics:** Pass through `showdown_validator.Validator` + `heldout.is_heldout_text`. Log `d_edit` relative to the closer parent $\min(d(c, P_1), d(c, P_2))$, `noop_rate` (`c` equal to either parent), `item_repairs`, and `pre_gate_legality`.
6. **Bonus zero-cost pre-check:** Because `me_onsurr_xover` is generator-free and runs in milliseconds, it can be included directly in Part 1 of [the battle-free surrogate-archive sweep](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/598) alongside `me_onsurr_rand` at `$0` extra cost to verify inner-loop surrogate QD-score, cell coverage, and diversity before any real Foul Play battles!

---

## 5. Faithful DSA-ME & SAIL Audit (Primary-Source Verification)

Inspecting **Zhang et al. (GECCO 2022, `arXiv:2112.03534`, Algorithm 1, Table 1 & Appendix A.1)** and **Gaier, Asteroth & Mouret (Evolutionary Computation 2018, `arXiv:1806.05865`)** directly surfaces four concrete engineering checks for our map:

1. **Exact DSA-ME Hearthstone results (`arXiv:2112.03534`, Table 1, 5 trials, `N = 10,000` real evaluations × `200` SabberStone games):**
   - Plain MAP-Elites (no surrogate): QD-score **`136.89 ± 1.95`** (`14.36%` cells filled, `90.6%` max win)
   - Offline DSA-ME (fixed MLP on `10,000` random decks): QD-score **`194.94 ± 1.65`** (`21.64%` cells, `97.1%` max win)
   - LSA-ME (online linear surrogate): QD-score **`276.23 ± 6.10`** (`27.89%` cells, `96.2%` max win)
   - **DSA-ME (online MLP `[128, 32, 16]` ELU, NO ancillary data):** QD-score **`338.52 ± 5.86`** (`31.86%` cells, `98.4%` max win)
   - DSA-ME (ad) (with ancillary gameplay heads): QD-score **`312.66 ± 11.72`** (`30.78%` cells, `97.4%` max win) — **ancillary heads slightly *hurt* both online and offline DSA-ME**, so [Benchmark Foul Play surrogate models](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/507) should not assume ancillary targets help without measuring them.
2. **Exact DSA-ME inner/outer loop vs. our `8 × 8` adaptation:**
   - Zhang et al. initialize with $G = 100$ random decks → our `500` Foul Play pilot teams strictly satisfy this with zero generator leakage.
   - Zhang et al. rebuild a fresh surrogate archive $M_s$ each outer round (`n = 10^6` inner iterations, batch size `10`), perturb elites via **geometric $k$-card uniform replacement** (following Fontaine et al., 2019; **no crossover**), and evaluate **all** elites in $M_s$.
   - Because our archive has `64` cells (`8 × 8`) and our round budget is `32` real-battled teams/round (`50%` of the grid per round), we need an explicit **infill selection rule** from $M_s$.
3. **SAIL (`arXiv:1806.05865`) & Chen et al. (`arXiv:2607.02834` §2.1) infill insight:**
   - Pure greedy top-`32` by predicted mean $\hat{\mu}(x)$ (used in our legacy `dsame_experiment.py`) concentrates evaluations in the surrogate's current favorite corner and can miss high-uncertainty niches.
   - SAIL illuminates an **acquisition map** using $\text{UCB}(x) = \mu(x) + \kappa \sigma(x)$ and selects batch infill cells via a low-discrepancy Sobol sequence over archive coordinates, outputting a pure-$\mu$ **prediction map** at the end.
   - Chen et al. (§2.1) similarly use ensemble **Thompson sampling** ($\hat{r}_i = \mu_i + \varepsilon_i \sigma_i$, $\varepsilon_i \sim \mathcal{N}(0, 1)$) over surrogate ensembles (`3`–`5` members).
   - **Recommendation:** Keep greedy top-`32` unbattled cells of $M_s$ as the faithful DSA-ME default, and expose `--infill {greedy,thompson,ucb}` cleanly in our shared MAP-Elites runner so uncertainty-aware infill can be tested battle-free in [the battle-free surrogate-archive sweep](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/598) if the winning surrogate from [Benchmark Foul Play surrogate models](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/507) provides calibrated ensemble or leverage uncertainty $\sigma_i$.

---

## 6. Why Corpus Variation and Step-Level Guided Discrete Diffusion Are Not Shortlisted

### 6.1 Corpus-Grounded Domain Variation (`me_onsurr_corpus`)

In our own completed historical MAP-Elites comparison (`code/docs/diffusion-mutation-arm.md`, `~/vgc-data/results/diffusion_mutation_arm.json`, 3 seeds × 6 generations × 128 teams under the legacy behaviour-cloning scorer):
- **Hand-written corpus operators (A–F, including whole-Pokémon and spread copies from real corpus sets):** `52.4%` verified top-50 (`95%` CI `[49.5, 55.3]`), `58.2%` held-out ranks 51–100 (`[56.2, 60.1]`), `140.0` distinct compositions/seed.
- **Uniform legal refill:** `56.3%` verified top-50 (`[53.6, 58.6]`; `uniform − hand = +3.84 pp [−0.10, +7.56]`), `58.0%` held-out (`[56.1, 59.9]`), `103.3` distinct compositions/seed.
- **Legacy v3 diffusion refill:** `62.9%` verified top-50 (`[61.6, 64.1]`; `+10.47 pp [+7.34, +13.59]` over hand-written, `+6.63 pp [+3.93, +9.54]` over uniform), `59.1%` held-out (`[57.3, 60.9]`), `145.3` distinct compositions/seed.

Re-running a frozen corpus-copy emitter under Foul Play adds neither a new scientific hypothesis nor novelty over `me_onsurr_bpe` (which learns the corpus set distribution smoothly) and `me_onsurr_xover` (which recombines newly discovered Foul Play elites rather than static corpus pastes).

### 6.2 Surrogate-Guided / Acquisition-Guided Discrete Diffusion (`Chen et al.`, `AFGG`, `BReaD`)

Direct verification of the three 2026 papers shows why none warrants a separate step-level guided BPE diffusion emitter arm right now:

1. **BReaD** (Hu et al., Nov 2026, `arXiv:2611.22965`, Algorithm 2): Uses a continuous-space pretrained diffusion model steered by `ForwardUniversalGuidance(f_k, η)` with differentiable Gaussian Process posterior gradients $\nabla_{z_t} [\mu_k(\hat{x}_0) + \lambda \sigma_k(\hat{x}_0)]$ (tested on images, 3D DiffSBDD ligand coordinates, and continuous tokamak plasma trajectories). **Incompatible** with discrete absorbing-state BPE masked text diffusion (`Ettin 17M`), where discrete token transitions admit no $\nabla_{z_t}$ gradient path through a JSON parser and team-level Foul Play surrogate.
2. **AFGG** (Ancilli, Wedenig, Moss & Peharz, Oct 2026, `arXiv:2610.22763`, §§3.2–3.4): Cleverly eliminates requiring gradients of the acquisition function $\ell(\tau(x))$ by estimating the tilted posterior mean $\hat{z}_{\text{tilt}}$ via self-normalized importance sampling (`Eq. 23`). However, its score update $\nabla_{z_t} \log p_t^\star(z_t) = (\alpha_t \hat{z}_{\text{tilt}} - z_t)/\sigma_t^2$ (`Eq. 22`) **still requires a continuous Gaussian-noise diffusion bridge** $q_t(z_t \mid x) = \mathcal{N}(\alpha_t x, \sigma_t^2 I)$ instantiated on **CDCD** (continuous token-embedding diffusion) or **SeqFlow** (invertible autoregressive flow) — not an absorbing-state discrete masked text diffusion model.
3. **Chen et al.** (NeurIPS 2026, `arXiv:2607.02834`, §2.1 & Appendix D.2, Figs. 38–40): Directly evaluates **frozen-generator discrete diffusion search** (`Beam`, `MCTS`, `DFKC`) and reaches two findings that **validate `me_onsurr_bpe` as-is**:
   - **Surrogate pre-screening of complete rollouts dominates unscreened search** on both oracle calls and GPU hours (Fig. 38) — exactly what `me_onsurr_bpe` already does when populating the `8 × 8` surrogate archive with full BPE refills.
   - **Intermediate Tweedie $\hat{x}_0$ shortcuts fail in discrete diffusion** (Fig. 39): every Tweedie variant loses to full-completion rollouts because per-step discrete $\hat{x}_0$ predictions are too noisy to steer search — and on 644-token BPE JSON teams, partially denoised $\hat{x}_0$ strings routinely fail JSON parsing and Showdown validation, leaving the team surrogate undefined mid-trajectory.
4. **Derivative-free particle steering (`SVDD`, Li et al., 2024, `arXiv:2408.08252`; `FK-Steering`, Singhal et al., ICML 2025, `arXiv:2501.06848`):** While these *can* steer discrete BPE diffusion without gradients by resampling $K$ parallel trajectories using complete-rollout lookaheads, doing so multiplies diffusion compute by $K\times$ per generated team. Inside an `8,000`-child DSA-ME inner loop where the exact same online surrogate already screens every completed child, spending that GPU budget on more independent full-rollout BPE refills across diverse archive parents (`me_onsurr_bpe`) is simpler, strictly compatible with the Showdown validator, and avoids premature particle collapse.

---

## 7. Primary References (Verified via arXiv API & Repo Artifacts)

- **MAP-Elites:** Jean-Baptiste Mouret & Jeff Clune (2015), *Illuminating search spaces by mapping elites*, [arXiv:1504.04909](https://arxiv.org/abs/1504.04909).
- **Modular QD & Curiosity Selection:** Antoine Cully & Yiannis Demiris (2018), *Quality and Diversity Optimization: A Unifying Modular Framework*, IEEE Transactions on Evolutionary Computation, [arXiv:1708.09251](https://arxiv.org/abs/1708.09251).
- **Elite Hypervolume & Directional Crossover (`Iso+LineDD`):** Vassilis Vassiliades & Jean-Baptiste Mouret (2018), *Discovering the Elite Hypervolume by Leveraging Interspecies Correlation*, GECCO 2018, [arXiv:1804.03906](https://arxiv.org/abs/1804.03906).
- **SAIL:** Adam Gaier, Alexander Asteroth & Jean-Baptiste Mouret (2018), *Data-Efficient Design Exploration through Surrogate-Assisted Illumination*, Evolutionary Computation, [arXiv:1806.05865](https://arxiv.org/abs/1806.05865).
- **Hearthstone MAP-Elites:** Matthew C. Fontaine, Scott Lee, L. B. Soros, Fernando de Mesentier Silva, Julian Togelius & Amy K. Hoover (2019), *Mapping Hearthstone Deck Spaces through MAP-Elites with Sliding Boundaries*, GECCO 2019, [arXiv:1904.10656](https://arxiv.org/abs/1904.10656).
- **DSA-ME:** Yulun Zhang, Matthew C. Fontaine, Amy K. Hoover & Stefanos Nikolaidis (2022), *Deep Surrogate Assisted MAP-Elites for Automated Hearthstone Deckbuilding*, GECCO 2022, [arXiv:2112.03534](https://arxiv.org/abs/2112.03534).
- **ELM:** Joel Lehman, Jonathan Gordon, Shawn Jain, Kamal Ndousse, Cathy Yeh & Kenneth O. Stanley (2022), *Evolution through Large Models*, [arXiv:2206.08896](https://arxiv.org/abs/2206.08896).
- **LMX:** Elliot Meyerson, Mark J. Nelson, Herbie Bradley, Adam Gaier, Arash Moradi, Amy K. Hoover & Joel Lehman (2024), *Language Model Crossover: Variation through Few-Shot Prompting*, ACM TELO, [arXiv:2302.12170](https://arxiv.org/abs/2302.12170).
- **LLMatic:** Muhammad U. Nasir, Sam Earle, Christopher Cleghorn, Julian Togelius & Shyam Sudhakaran (2024), *LLMatic: Neural Architecture Search via Large Language Models and Quality Diversity Optimization*, GECCO 2024, [arXiv:2306.01102](https://arxiv.org/abs/2306.01102).
- **QDAIF:** Herbie Bradley, Andrew Dai, Hannah Teufel, Jenny Zhang, Koen Oosterveld, Marco Bellagente, Jeff Clune, Kenneth Stanley, Grégory Schott & Joel Lehman (2024), *Quality-Diversity through AI Feedback*, ICLR 2024, [arXiv:2310.13032](https://arxiv.org/abs/2310.13032).
- **LLAMBO:** Tennison Liu, Nicolás Astorga, Nabeel Seedat & Mihaela van der Schaar (2024), *Large Language Models to Enhance Bayesian Optimization*, ICLR 2024, [arXiv:2402.03921](https://arxiv.org/abs/2402.03921).
- **SVDD:** Xiner Li, Yulai Zhao, Chenyu Wang, Gabriele Scalia, Gökcen Eraslan, Surag Nair, Tommaso Biancalani, Shuiwang Ji, Aviv Regev, Sergey Levine & Ehsan Hajiramezanali (2024), *Derivative-Free Guidance in Continuous and Discrete Diffusion Models with Soft Value-Based Decoding*, [arXiv:2408.08252](https://arxiv.org/abs/2408.08252).
- **FK-Steering:** Raghav Singhal, Zachary Horvitz, Ryan Teehan, Mengye Ren, Zhou Yu, Kathleen McKeown & Rajesh Ranganath (2025), *A General Framework for Inference-time Scaling and Steering of Diffusion Models*, ICML 2025, [arXiv:2501.06848](https://arxiv.org/abs/2501.06848).
- **AlphaEvolve:** Alexander Novikov, Ngân Vũ, Marvin Eisenberger et al. (2025), *AlphaEvolve: A coding agent for scientific and algorithmic discovery*, [arXiv:2506.13131](https://arxiv.org/abs/2506.13131).
- **Discrete Diffusion Online Adaptation:** Trevor Chen, Ariel Dai, Jason Yang et al. (2026), *On the Design Space of Discrete Diffusion Online Adaptation for Molecular Optimization*, NeurIPS 2026, [arXiv:2607.02834](https://arxiv.org/abs/2607.02834).
- **AFGG:** Tommaso Ancilli, Thomas Wedenig, Henry Moss & Robert Peharz (2026), *Acquisition Function-Guided Generation for Bayesian Optimization over Discrete Spaces*, [arXiv:2610.22763](https://arxiv.org/abs/2610.22763).
- **BReaD:** Xiaoyan Hu, Rohit Sonker, Jalal Butt, Jiayu Chen, Egemen Kolemen & Jeff Schneider (2026), *High-Dimensional Black-Box Optimization via Guidance Sampling of Diffusion Models*, [arXiv:2611.22965](https://arxiv.org/abs/2611.22965).
- **Repo empirical evidence:** `code/docs/dsame-experiment.md`, `code/docs/diffusion-mutation-arm.md`, `code/docs/mask-lab-foul-play-474.md`, `code/docs/dspy-inkling-2-mini-476.md`, `code/scripts/mercury_dspy_grid.py`, `~/vgc-data/results/diffusion_mutation_arm.json`, and `~/vgc-data/mercury-dspy/heldout/`.
