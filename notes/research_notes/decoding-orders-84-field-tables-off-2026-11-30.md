# Masked Discrete Diffusion Decoding Orders for Tables-Off 84-Field Sampling (2026-11-30)

Research note for [Wayfinder research ticket #510](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/510) on parent map [#509](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/509) (*Decoding orders on the 450k ridge Foul Play 84-field model: does any tables-off decoding order beat species-first?*).

**Fixed experimental scope (owner, 2026-11-30):** Decoding order **only** — strictly **1 field per pass**, **84 passes**, **plain masking / carry-over** (no remasking), **value temperature `1.0`**, **`top_p = 1.0`**, **legal Pokémon construction filter OFF (`tables=False`, `lookahead=False`)**, with Showdown **validator redraw** enforcing complete-team legality (target `> 50%` first-try legality per `notes/GLOSSARY.md`). Primary checkpoint: **Full-corpus 450k ridge Foul Play labels, table-free 5e-4 model** (`foul_play_ridge_gidd_lr_no_table_loss`, `stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt`, epoch 80; `86.7%` unconstrained tables-off legality under species-first, `+2.99` 16-order nats gap).

---

## Executive Summary & Recommended Candidate Set for Ticket #511

### Three Headline Findings

1. **Raw adaptive confidence and raw entropy are mathematically biased against species on our heterogeneous 84-field vocabulary — vocabulary-normalized entropy reverses that bias without hand-coded domain rules.**
   The six Regulation M-B field types span a **19× vocabulary-size range** (and **1.9× log-vocabulary range**): Stat Alignment (`|V| = 26`, `log |V| = 3.26` nats) and Stat Points (`|V| = 33`, `log |V| = 3.50` nats, heavily spiked at `0` and `32`) versus species (`|V| = 347`, `log |V| = 5.85` nats) and moves (`|V| = 497`, `log |V| = 6.21` nats). That scale gap explains why raw top-probability **confidence order** filled Stat Points first and deferred the last species to pass `65.3 / 84` in [#332](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/332), and why raw **lowest-entropy order** (`argmin_i H(p_i)`) amplifies that bias even further. Dividing entropy by `log |V_i|` (**vocabulary-normalized entropy order**, `argmin_i H(p_i) / log |V_i|`) puts all six field types on `[0, 1]` and flips pass-1 priority from Stat Points/Stat Alignments toward high-vocabulary structural fields (species and signature moves). Meanwhile, **margin order** (`argmax_i (p_i^(1) - p_i^(2))`, Kim et al., ICML 2025) defers bimodal ties (such as `0` vs. `32` Stat Points) without full vocabulary normalization, and **surest-draw order** (LLaDA Algorithm 5, Nie et al. 2025) implicitly sharpens draws at value temperature `1.0`, trading diversity for higher unconstrained legality.

2. **`code/src/sampler84.py` currently has four critical gaps for `tables=False` decoding-order comparisons — including a silent bug that ignores `tables=False`.**
   Only `sample_species_first` actually honours `tables=False`. `Sampler84.sample` **silently drops `self.tables`** on every other branch (`random`, `species_then_random`, `confidence`, `entropy_init`, `sample_remask`); `fill_pass`, `_score_confidence_pass`, and `sample_confidence` hardcode `tables=True` inside both `w._logprobs(...)` and `w._legal_parts(...)`; `Sampler84.__init__` defaults `lookahead=True` for `confidence` and `entropy_init` even when `tables=False`; and `sample_random` uses binomial independent unmasking (`~37%` idle passes and `~26%` simultaneous multi-field fills from stale logits) rather than an exact 1-field-per-pass random permutation.

3. **A tight 12-arm candidate set covers every genuinely distinct equal-compute (84-pass) 1-field-per-pass decoding order from our codebase and 2025–2026 literature.**
   Other notable 2025–2026 papers either collapse to an existing arm when remasking is off (**Path Planning self-planner (`P2-Self`)**, Peng et al. 2025), multiply network evaluations per pass (**Info-Gain Sampler (`IGS`)**, Yang et al., ICML 2026, `(1 + N)×` network evaluations per pass), couple samples across a batch (**Orthogonal Diverse Diffusion (`ODD`)**, arXiv:2603.04893), or require remasking, parallel multi-field unmasking, or retraining (**Remasking Discrete Diffusion (`ReMDM`)**, **Global Tempering**, **Entropy-Bounded Sampler (`EB-Sampler`)**, **Learnable-Order Masked Diffusion (`LoMDM`)**).

### Recommended Candidate List for Ticket #511's 5-Minute Tables-Off Probe

*Shared by every arm below: 1 field per pass, 84 passes, plain masking / carry-over, value temperature `1.0`, `top_p = 1.0`, guidance weight `2.0`, legal Pokémon construction filter OFF (`tables=False`, `lookahead=False`), validator redraw.* Arm names follow `.claude/skills/name-experiments/SKILL.md` (difference first).

| # | Reader name | Code ID | Family | Probe role |
| ---: | --- | --- | --- | --- |
| 1 | **Species-first order (control)** | `species_first` | Fixed domain | Control (`86.7%` tables-off legality in `nats_check`) |
| 2 | **Pokémon-by-Pokémon order** | `pokemon_by_pokemon` | Fixed domain | Contender (`#374`, species before own set, teammates see full earlier builds) |
| 3 | **Random permutation order** | `random_perm` | Random | Contender (exact 1-field/pass random order; zero idle passes) |
| 4 | **Species-first then random permutation** | `species_then_random_perm` | Domain + random | Contender (exact 1-field/pass `#322` hybrid; tests set-order freedom after species) |
| 5 | **Top-probability confidence order** | `confidence` | Adaptive (pick-then-draw) | Contender (`#332`, Kim et al. 2025 / Jeon et al. 2026 top-probability position selection) |
| 6 | **Top-2 margin order** | `margin` | Adaptive (pick-then-draw) | Contender (Kim et al., ICML 2025 §4.1; Dream `topk_margin`) |
| 7 | **Lowest-entropy order** | `entropy` | Adaptive (pick-then-draw) | Contender / unnormalized control (Dream `entropy`, Ye et al. 2025) |
| 8 | **Vocabulary-normalized entropy order** | `norm_entropy` | Adaptive (pick-then-draw) | **Key new contender** (cancels 19× heterogeneous vocab-size bias) |
| 9 | **Position-tempered confidence order (`T_pos = 1.0`)** | `tempered_confidence_t1` | Adaptive (stochastic order) | Contender (Olausson et al., COLM 2026 Tempered Low-Confidence, pick-then-draw per `#334`) |
| 10 | **Surest-draw order** | `surest_draw` | Adaptive (draw-first) | Contender (LLaDA Algorithm 5 / Dream `maskgit_plus`, implicit sharpening at `T = 1.0`) |
| 11 | **Species-first then confidence order** | `species_then_confidence` | Domain + adaptive | Contender (fixes species-late bias while keeping adaptive set ordering) |
| 12 | **Reverse order, species last** *(diagnostic)* | `reverse_species_last` | Fixed domain (negative control) | Diagnostic lower bound on tables-off legality when species land at passes 79–84 |

**Two optional probe-only diagnostics (add only if wall-clock stays under ~5 minutes):**
- **Entropy-initialized confidence order, temperature 1** (`entropy_init_t1`): scope-compliant `first_temperature = 1.0` variant of Jeon et al. (2026) §6.2 (testing pass-1 max-entropy without violating value temperature `1.0`). Expected to track close to `confidence` on legality and species timing (in `#333`, last species moved only from pass `65.3` to `63.9`).
- **Binomial random order (LLaDA Algorithm 4)** (`rand_plain`): legacy `sample_random` arm audited solely to quantify how much tables-off legality binomial multi-field unmasking loses relative to exact `random_perm`.

---

## Master Comparison Table of Candidate Decoding Orders

For every pass `s = 0, ..., 83`, let `M_s ⊆ {0, ..., 83}` be the set of masked fields (`|M_s| = 84 - s` for every exact 1-field-per-pass order), let `t_s = 1 - s / 84`, and for each masked field `i ∈ M_s` let the guided log-probabilities with `tables=False` be:

$$z_i(v) = \log p_\theta(v \mid x_s, t_s, \varnothing) + g \cdot \bigl(\log p_\theta(v \mid x_s, t_s, a) - \log p_\theta(v \mid x_s, t_s, \varnothing)\bigr)$$

masked only at `[MASK]` (`v = 0` for the 48 categorical fields; no mask logit on the 36 Stat Point heads), and normalized to $p_i(v) = \mathrm{softmax}_{v \in V_i}(z_i(v))$ at value temperature `1.0` and `top_p = 1.0`. Here $p_i^{(1)} \ge p_i^{(2)} \ge \dots$ are the sorted probabilities of $p_i$, $H(p_i) = -\sum_{v \in V_i} p_i(v)\log p_i(v)$ is Shannon entropy in nats, and $|V_i|$ is the non-mask vocabulary size of field $i$.

| Reader name | Code ID | Exact field-selection & draw rule (1 field/pass, `T = 1.0`) | Primary source | Heterogeneous-vocabulary behavior (`tables=False`) | `tables=False` status in `sampler84.py` | Effort for #511 |
| --- | --- | --- | --- | --- | --- | --- |
| **Species-first order (control)** | `species_first` | Fixed `i* = ORDER[s]`: 6 species → 6 abilities & 6 items (slot-interleaved) → 24 moves → 6 Stat Alignments → 36 Stat Points; draw `v ~ p_{i*}`. | Project control (`code/src/diffusion84.py` L44, `diffusion.py` L309–312) | Immune to vocab bias; species always at passes 1–6 (`86.7%` tables-off legality on 450k ep 80). | **Ready** (`sample_species_first` L199–232) | Zero |
| **Pokémon-by-Pokémon order** | `pokemon_by_pokemon` | Fixed `i* = POKEMON_ORDER_84[s]`: for slot `0..5`, fill `[species, ability, item, m0..m3, Stat Alignment, Stat Points 0..5]`; draw `v ~ p_{i*}`. | Project `#374`, 48-field `discrete_diffusion_model.py` L48 | Immune to vocab bias; each species precedes its own 13 set fields (passes `1, 15, 29, 43, 57, 71`), so per-Pokémon compatibility stays intact while later species condition on complete earlier builds. | **Almost ready** (`sample_species_first(..., order=...)` works; add constant + mode in `_MODE_RESOLVER`) | Trivial (~5 lines) |
| **Reverse order, species last** | `reverse_species_last` | Fixed `i* = ORDER[83 - s]`: 36 Stat Points → 6 Stat Alignments → 24 moves → 6 items & abilities → 6 species; draw `v ~ p_{i*}`. | Negative-control diagnostic (contrast with `nats_check.py` moves-first gap) | Worst-case species timing (passes 79–84); stress-tests whether the `table_loss=False` 450k model can infer a legal species from completed moves/abilities/items without lookahead. | **Almost ready** (`order=list(reversed(M.ORDER))`) | Trivial (~3 lines) |
| **Random permutation order** | `random_perm` | Draw `π ~ Uniform(S_84)` once per team; pass `s` fills `i* = π[s]`; draw `v ~ p_{i*}`. | Exact 1-field/pass random order (`discrete_diffusion_model.py` L195; `nats_check.py` L137; exact-count analogue of LLaDA Alg. 4 / MD4 Alg. 2) | Unbiased across vocab sizes (expected last species ≈ pass `72.9/84`, first ≈ `12.1/84`). Eliminates binomial idle passes and simultaneous same-Pokémon conflicts, but still draws most set fields before species → severe legality risk under `tables=False`. | **Missing** (`sample_random` only implements binomial unmasking and lacks `tables=False`) | Low (~20 lines) |
| **Binomial random order** *(optional audit)* | `rand_plain` | Each pass `s`, independently unmask each `i ∈ M_s` with prob `1/(84 - s)` (last pass `1.0`), drawing revealed fields from one forward pass in `ORDER`. | LLaDA Alg. 4 (Nie et al., NeurIPS 2025, `arXiv:2502.09992`); MD4 Alg. 2 (Shi et al., NeurIPS 2024, `arXiv:2406.04329`) | Violates strict 1-field/pass: `~37%` idle passes, `~26%` passes fill `≥ 2` fields from stale logits, worsening duplicate-move and `Stat Points > 66` breaks when `tables=False`. | **Broken for `tables=False`** (`fill_pass` & `Sampler84.sample` ignore `tables`) | Low (~15 lines) |
| **Species-first then random permutation** | `species_then_random_perm` | Passes `0..5`: fixed 6 species (`ORDER[:6]`). Passes `6..83`: uniform random permutation of the 78 set fields; 1 field/pass; draw `v ~ p_{i*}`. | Project `#322` (exact 1-field/pass version of `sampler84.py` `_species_then_random` L326–330) | Fixes species at passes 1–6 (neutralizing species-late legality collapse); randomizes all 78 set fields with zero multi-field staleness. Tests whether Stat-Points-last matters for `Stat Points > 66`. | **Missing** (existing `species_then_random` uses binomial fill + lacks `tables=False`) | Low (~15 lines) |
| **Top-probability confidence order** | `confidence` | `i* = argmax_{i ∈ M_s} p_i^(1)`, then draw `v ~ p_{i*}` (pick field first, then draw). | Top-K probability (Kim et al., ICML 2025, `arXiv:2502.06768`, §4.1); Top-Probability Position Selection (Jeon et al. 2026, `arXiv:2609.34509`, §3); `#332` | Strong small-vocab + zero-spike bias: Stat Points (`|V| = 33`, mass spiked on `0`/`32`) and Stat Alignments (`|V| = 26`) dominate early passes; last species landed at pass `65.3/84` in `#332`. High tables-off illegality risk unless `table_loss=False` learned cross-field consistency. | **Broken for `tables=False`** (`sample_confidence` L393–427 & `Sampler84` L463, 488 ignore `tables`, default `lookahead=True`) | Low (~25 lines, shared adaptive loop) |
| **Top-2 margin order** | `margin` | `i* = argmax_{i ∈ M_s} (p_i^(1) - p_i^(2))`, then draw `v ~ p_{i*}`. | Top probability margin (Kim et al., ICML 2025, `arXiv:2502.06768`, §4.1 & Table 2: `89.5%` vs `18.5%` Sudoku); Dream `topk_margin` (Ye et al. 2025, `arXiv:2508.15487`, `generation_utils.py` L77–82) | Defers 2-way ambiguities (e.g., bimodal `0` vs `32` Stat Points, two-way item/move splits) that fool raw `max p`, while still favoring skewed single-mode low-vocab fields. Unnormalized across vocab sizes, so likely shifts species somewhat earlier than `confidence` without fully reversing Stat-Point preference. | **Not implemented** (1-line scorer inside adaptive loop) | Trivial (~5 lines once adaptive loop supports `tables=False`) |
| **Lowest-entropy order** | `entropy` | `i* = argmin_{i ∈ M_s} H(p_i)` (equivalently `argmax_{i ∈ M_s} (-H(p_i))`), then draw `v ~ p_{i*}`. | Dream `entropy` (Ye et al. 2025, `arXiv:2508.15487`, `generation_utils.py` L84–87; DiffuCoder App. B.2) | **Strongest small-vocab bias**: even uniform Stat Alignment (`3.26` nats) or uniform Stat Points (`3.50` nats) beat species narrowed to 35 options (`3.56` nats). Expected to fill Stat Alignments & Stat Points before species even more aggressively than `confidence`. Essential unnormalized control for `norm_entropy`. | **Not implemented** (1-line scorer inside adaptive loop) | Trivial (~3 lines) |
| **Vocabulary-normalized entropy order** | `norm_entropy` | `i* = argmin_{i ∈ M_s} H(p_i) / log |V_i|` (equivalently `argmax_{i ∈ M_s} (1 - H(p_i)/log|V_i|)`), using non-mask `|V_i|`; draw `v ~ p_{i*}`. | Information-theoretic normalized entropy (`H / H_max`, standard scale-free uncertainty across heterogeneous discrete vocabularies) | **Directly neutralizes the 1.9× `log |V_i|` disparity** across the 6 field types. Reverses pass-1 ordering from Stat Points/Alignments toward species and high-information moves purely from normalized uncertainty, with zero hardcoded Pokémon hierarchy. | **Not implemented** (2-line scorer dividing `entr(p).sum(-1)` by `math.log(|V_i|)`) | Trivial (~5 lines) |
| **Position-tempered confidence order (`T_pos = 1.0`)** | `tempered_confidence_t1` | Sample `i* ~ Categorical(q)` over `M_s` with `q_i ∝ (p_i^(1))^(1 / T_pos)` (`T_pos = 1.0`); draw `v ~ p_{i*}` at value temperature `1.0`. Equivalent to Gumbel-perturbed log-confidence `argmax_i (log p_i^(1) + T_pos · g_i)`. | Tempered Low-Confidence (TLC), Olausson et al., COLM 2026 (`arXiv:2604.09921`, §3.2, Alg. 2; `2-temps-dLLM` `generation.py` L231–295), adapted to pick-then-draw per `#334` | Stochastically relaxes deterministic confidence order without changing value temperature `1.0`, breaking anchor-fork degeneracy (allowing species to unmask before all Stat Points are locked). Interpolates continuously between `confidence` (`T_pos → 0`) and `random_perm` (`T_pos → ∞`). | **Not implemented** (planned in `#334`; 4-line sampler over masked scores) | Low (~10 lines) |
| **Surest-draw order** | `surest_draw` | Independently draw `v_i ~ p_i` (`T = 1.0`) for all `i ∈ M_s`; select `i* = argmax_{i ∈ M_s} p_i(v_i)` and commit `v_{i*}`, discarding all other draws. | MaskGIT (Chang et al., CVPR 2022); LLaDA Alg. 5 (Nie et al., NeurIPS 2025, `generate.py` L176–191); Dream `maskgit_plus` (`generation_utils.py` L69–71); analyzed in Jeon et al. (2026, §4–§5) | Still favors high-probability Stat Points early, **and** exponentially suppresses low-probability draws via 84-way competition (`0.7%` vs `37.6%` non-top draws in Jeon et al. Fig. 1). Expected to raise tables-off legality and individual team strength while sharply compressing line-up diversity. | **Not implemented** (draw candidate per masked field, gather `p[v_i]`, commit winning `v_{i*}`) | Low (~15 lines) |
| **Species-first then confidence order** | `species_then_confidence` | Passes `0..5`: fill the 6 species by `confidence` (or fixed `ORDER[:6]`). Passes `6..83`: fill the 78 set fields by `confidence` (`argmax_{i ∈ M_s} p_i^(1)`), draw `v ~ p_{i*}`. | Domain-prioritized adaptive hybrid (combining `#322`'s species-first finding with `#332`'s adaptive set ordering) | Eliminates species-late illegality completely (all 6 species known by pass 6), then lets the model order abilities, items, moves, Stat Alignments, and Stat Points adaptively (e.g., locking Mega Stones and signature moves before Stat Points or vice versa). | **Not implemented** (2-line candidate-column restriction `SPECIES` for `step < 6` inside adaptive loop) | Trivial (~5 lines) |
| **Entropy-initialized confidence order, temperature 1** *(optional diagnostic)* | `entropy_init_t1` | Pass `0`: `i* = argmax_{i ∈ M_0} H(p_i)`, draw `v ~ p_{i*}` at **`T = 1.0`** (NOT `1.5`). Passes `1..83`: `confidence` order at `T = 1.0`. | Scope-compliant variant of Entropy-Guided Initialization (EGI, Jeon et al. 2026, `arXiv:2609.34509`, §6.2 & App. C.5); `#333` | Strictly preserves fixed value temperature `1.0`. On pass 1, raw `argmax H` lands on a move (~52%), Stat Point (~30%), or species (~17%) depending on ask (`#333` probe); passes 2–84 revert to `confidence`'s Stat-Point-first trajectory (last species ~pass 64). | **Broken for `tables=False`** (`entropy_init` in `sampler84.py` L456–458 defaults `first_temperature=1.5` and ignores `tables=False`) | Trivial (~2 lines once `sample_confidence` supports `tables=False`) |

---

## Deep Dive: Heterogeneous Vocabularies & Tables-Off Mechanics on 84 Fields

### 1. Exact Regulation M-B Vocabulary Sizes (Verified from 450k Checkpoint)

Inspected directly from `stat84_foul_play_ridge_linear_lr5e4_min5e5_no_table_loss_es3_cap80.pt` (`regulation["values"]` and `code/src/stat_points.py`):

| Field type | Columns / team | Non-mask values `\|V_i\|` | Output head size (incl. `[MASK]`) | Empty string `""` in `V_i`? | Uniform `1 / \|V_i\|` | Max entropy `log \|V_i\|` (nats) | Structural role |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **Stat Alignment** (`nature`) | 6 | **26** | 27 | Yes (25 natures + `""`) | `0.0385` | **3.2581** | Low-vocab modifier; repaired post-sampling anyway (`to_paste(repair=True)`) |
| **Stat Points** (`stat`) | 36 | **33** | 33 (`0..32`, no mask logit) | No | `0.0303` | **3.4965** | Low-vocab, **heavily spiked at `0` and `32`**; 6-stat sum `≤ 66` constraint |
| **Item** (`item`) | 6 | **149** | 150 | Yes | `0.0067` | **5.0039** | Subject to Item Clause & Mega Stone species binding |
| **Ability** (`ability`) | 6 | **200** | 201 | No | `0.0050` | **5.2983** | Strictly bound to species (1–3 legal values once species is known) |
| **Species** (`species`) | 6 | **347** | 348 | No | `0.0029` | **5.8493** | **Primary fork token**; determines legal abilities, moves, Mega Stone, viable stats; Species Clause |
| **Move** (`move`) | 24 | **497** | 498 | Yes | `0.0020` | **6.2086** | Largest vocab; strictly bound to species learnset; no duplicate moves per Pokémon |

*Implementation detail for `norm_entropy`:* Always normalize by `log(|V_i|)` using the **non-mask** vocabulary size (`347, 200, 149, 497, 26, 33`) because `Model84._unmasked_parts` (`diffusion84.py` L632–637) zeroes out token `0` (`[MASK]`) on the 48 categorical columns before `softmax`.

### 2. Why Raw Confidence (`max p`) and Raw Entropy (`-H`) Collapsed into Stat-Points-First in `#332`

In [#332](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/332), top-probability **confidence order** filled all twelve of a team's first fields with Stat Points and deferred the team's 6th species to pass **65.3 of 84** (`0%` of teams filled all six species in passes 1–6). Three mechanisms combine to produce this **anchor-fork degeneracy** (Olausson et al., COLM 2026, §3.1):

1. **Zero-spiked marginal on Stat Points:** Even on a completely blank candidate (pass 1), most competitive Pokémon leave unused offensive/defensive stats at `0` (`Atk = 0` on special attackers, `SpA = 0` on physical attackers) or max them at `32`. Thus the unconditional marginal $p_i(0)$ on an `Atk`/`SpA` Stat Point column is routinely `0.40–0.65` over just `33` outcomes, far higher than any single species' pass-1 marginal over `347` species.
2. **1.9× log-vocabulary compression under raw entropy:** Because $0 \le H(p_i) \le \log |V_i|$, a *completely uninformed uniform* Stat Alignment (`3.26` nats) or Stat Point (`3.50` nats) has strictly lower raw entropy than a species distribution already narrowed to 35 competitive Pokémon (`log 35 = 3.56` nats).
3. **Numerical reversal under vocabulary-normalized entropy (`H(p_i) / log |V_i|`):** Using the actual measured pass-1 entropies from `#333`'s probe (`code/src/entropy_init84.py` at ask `14/24`, guidance `2`, linear checkpoint):

| Field type | Measured pass-1 `H(p_i)` (nats) | Raw entropy rank (lowest first) | `log \|V_i\|` (nats) | Normalized entropy `H(p_i) / log \|V_i\|` | Normalized entropy rank (lowest first) |
| --- | ---: | :---: | ---: | ---: | :---: |
| Stat Alignment *(illustrative ~2.00 nats)* | ~2.00 | **1st** | 3.258 | 0.614 | 3rd |
| Stat Points (`#333` ask `14/24`) | 2.60 | **2nd** | 3.497 | 0.744 | **4th (last)** |
| Move (`#333` ask `14/24`) | 2.62 | 3rd | 6.209 | **0.422** | **1st** |
| Species (`#333` ask `14/24`) | 2.68 | **4th (last)** | 5.849 | **0.458** | **2nd** |

Dividing by `log |V_i|` completely inverts the priority between Stat Points (`0.744`, most uncertain relative to its alphabet) and species/moves (`0.42–0.46`, most concentrated relative to their alphabets) without encoding a single domain rule.

### 3. Why Top-2 Margin (`p^(1) - p^(2)`) Is Distinct from Both Raw `max p` and `norm_entropy`

Kim et al. (ICML 2025, `arXiv:2502.06768`, §4.1 & Table 2) proved that raw `max p` fails catastrophically on constraint-satisfaction tasks whenever a position is split evenly between two plausible values (`p = [0.49, 0.48, ...]`), boosting Sudoku accuracy from `18.51%` (Top-K probability) to **`89.49%`** (Top probability margin). On our 84-field grid:
- Many Stat Point columns on a blank candidate are **bimodal between `0` and `32`** (e.g., `p(0) = 0.45, p(32) = 0.42` → raw `max p = 0.45` selects it early, whereas **margin `= 0.03` defers it**!).
- Conversely, a strongly skewed `0`-dominated Stat Point (`p(0) = 0.70, p(32) = 0.10` → margin `0.60`) still outranks a species spread over 5 meta staples (`p = [0.30, 0.15, ...]` → margin `0.15`).
- Hence `margin` tests **bimodal-tie deferral without vocabulary normalization**, cleanly complementing `norm_entropy`.

### 4. Exact Mathematical Difference: Top-Probability Confidence Order vs. Surest-Draw Order

Verified directly against `ML-GSAI/LLaDA/generate.py` (lines 170–191), `Dream-org/Dream-v0-Base-7B/generation_utils.py` (lines 65–88), and Jeon et al. (2026, `arXiv:2609.34509`, §3–§5):

- **Top-probability confidence order (`confidence`):**
  1. Score each masked field deterministically from its distribution: $s_i = \max_v p_i(v)$.
  2. Pick $i^* = \arg\max_{i \in M_s} s_i$.
  3. Draw $v_{i^*} \sim p_{i^*}$ at value temperature `1.0`.
  *Result:* Once position $i^*$ is chosen, $v_{i^*}$ is an **unbiased draw** from $p_{i^*}$ (non-top draw share `0.370` vs. species-first `0.386` in `#332`).
- **Surest-draw order (`surest_draw` — LLaDA Algorithm 5 and Dream `maskgit_plus` at `T > 0`):**
  1. Draw a candidate value $v_i \sim p_i$ at value temperature `1.0` for **every** masked field $i \in M_s$.
  2. Score each field by its **drawn** probability: $s_i = p_i(v_i)$.
  3. Pick $i^* = \arg\max_{i \in M_s} p_i(v_i)$, commit $v_{i^*}$, and discard the other $|M_s| - 1$ draws.
  *Result:* Competition among $|M_s|$ simultaneous draws induces **selection bias toward mode values** — an unlikely draw $v_i$ with $p_i(v_i) = 0.05$ is almost never committed because another masked field almost certainly drew a value with $p_j(v_j) > 0.50$. In Jeon et al. (2026, §5, Fig. 1), this cut non-top draws on LLaDA-8B (`T = 1.2`) from `37.6%` to `0.7%`. Under `tables=False`, this implicit sharpening may dramatically raise first-try legality and Foul Play win rate at `T = 1.0`, while shrinking line-up diversity — a genuinely distinct point on the quality–exploration frontier.
- *Primary-source subtlety caught in Dream `generation_utils.py` (lines 65–88):* Dream's `alg='maskgit_plus'` uses `confidence = probs.gather(-1, x0)` (so at `T > 0` it is **surest-draw order**, not top-probability position selection!), whereas Dream's `alg='topk_margin'` (`top1 - top2`) and `alg='entropy'` (`-H(p)`) overwrite `confidence` using only `probs`, making them **pick-field-then-draw** orders!

### 5. Exact 1-Field-Per-Pass Random Permutation vs. Binomial Unmasking (LLaDA Alg. 4 / MD4 Alg. 2)

In `code/src/sampler84.py` (lines 345–362), `sample_random` (`rand_plain` and the 78-field tail of `species_then_random`) uses independent Bernoulli unmasking per masked field with probability $p_s = (a_{s+1} - a_s)/(1 - a_s) = 1 / (84 - s)$ (exact match to LLaDA Algorithm 4 and MD4 Algorithm 2 on a uniform 84-pass grid).
- At $N = 84$ passes, the count of fields filled on pass $s$ for a given team is $\mathrm{Binomial}(|M_s|, 1/(84-s))$, which converges to $\mathrm{Poisson}(1)$ early in sampling:
  - $P(0 \text{ fields}) \approx e^{-1} \approx 36.8\%$ **idle passes**;
  - $P(\ge 2 \text{ fields}) \approx 1 - 2e^{-1} \approx 26.4\%$ **parallel multi-field fills from one stale forward pass**.
- With `tables=True`, `fill_pass` sequentially updated the legal Pokémon construction tables inside the pass (`sampler84.py` L253–268), hiding intra-pass collisions. With **`tables=False`**, two moves or two Stat Points of the same Pokémon drawn from the same forward pass cannot see each other at all, causing avoidable `Same move twice` and `Stat Points > 66` violations!
- **Exact 1-field-per-pass random permutation (`random_perm`)** (`perm = torch.rand(n, 84).argsort(1)`, filling `perm[:, step]` on pass `step`) obeys map #509's strict 1-field-per-pass contract with zero idle passes and zero stale multi-field draws — matching how `nats_check.py` (L137) evaluates random-order likelihoods. The same applies to **`species_then_random_perm`** (`ORDER[:6]` for passes `0..5`, then a 78-field random permutation for passes `6..83`).

### 6. Entropy-Guided Initialization (`entropy_init`) and Position Temperature (`T_pos`) Scope Check

- **Entropy-guided initialization (`entropy_init`, Jeon et al. 2026, §6.2):** `sampler84.py` (L35, L458) hardcodes `FIRST_TEMPERATURE = 1.5` (scaling Jeon et al.'s `0.9 / 0.6` ratio to base `1.0`). That **violates map #509's fixed `temperature = 1.0` scope**. However, Jeon et al. (App. C.5) explicitly show that entropy-guided initialization's diversity mechanism comes from **starting at the highest-entropy position** rather than first-pass temperature inflation alone. Setting `first_temperature = 1.0` (`entropy_init_t1`) gives a strictly scope-compliant variant (optional diagnostic in #511).
- **Position temperature (`T_pos`, Olausson et al., COLM 2026, §3.2, Algorithm 2 — Tempered Low-Confidence):** Verified from `metodj/2-temps-dLLM/common/generation/generation.py` (lines 231–295). `T_pos` leaves value temperature strictly at `1.0` and only tempers the **position-selection distribution**: $P(i^* = i) \propto c_i^{1/T_{\text{pos}}} = \exp(\log c_i / T_{\text{pos}})$. Notice two key identities:
  1. Per owner decision on `#334` (2026-11-14), we score positions with top probability $c_i = \max_v p_i(v)$ (pick-then-draw) rather than Olausson et al.'s drawn-token probability $p_i(v_i)$, avoiding surest-draw's draw-discard suppression while keeping `T_pos → 0` equal to `confidence` and `T_pos → ∞` equal to `random_perm`.
  2. By the Gumbel-max trick, sampling $i^* \propto \exp(\log c_i / T_{\text{pos}})$ is mathematically identical to **Gumbel-perturbed log-confidence ordering**, $i^* = \arg\max_{i \in M_s}(\log c_i + T_{\text{pos}} \cdot g_i)$ with $g_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0, 1)$ (and mirrors Dream's `alg_temp` softmax sampling over scores, `generation_utils.py` L442–445). Thus `tempered_confidence_t1` (`T_pos = 1.0`, Olausson et al.'s fixed-count default) cleanly covers both Tempered Low-Confidence and noisy/Gumbel confidence ordering in one arm.

---

## Primary 2025–2026 Literature Audited and Excluded (Out of Scope or Non-Distinct)

| Method / Paper | Primary source | Exact reason excluded from #511's tables-off decoding-order probe |
| --- | --- | --- |
| **Path Planning (`P2-Self` / `P2-BERT` / `P2-Train`)** | Peng et al. (2025), *Path Planning for Masked Diffusion Model Sampling*, `arXiv:2502.03540` | Core contribution is a dual planner `(G^M, G^U)` that **remasks** flawed unmasked tokens (`G^U`), which is out of scope. With remasking disabled and no external/trained planner (`P2-Self`), masked-position scoring reduces to denoiser confidence (`confidence` / `surest_draw`), adding no distinct plain-masking order. |
| **Info-Gain Sampler (`IGS`)** | Yang et al. (ICML 2026), *Improving Sampling for Masked Diffusion Models via Information Gain*, `arXiv:2602.18176` (`yks23/Information-Gain-Sampler/docs/method.md`) | Genuinely distinct non-myopic objective $J_{\text{IG}}(a_s \mid z_s) = [\bar{\mathcal{H}}(z_s) - \bar{\mathcal{H}}(z_{s-1})] - H(i)$ that would naturally discover species as high-information-gain fork tokens. **Excluded from equal-compute 84-pass probe** because evaluating $N$ candidate actions requires a batched lookahead forward pass at every pass (`1 + N` model evaluations per pass → `9×` to `85×` number of function evaluations, NFE). Worth noting as a future multi-NFE follow-up if single-pass adaptive orders cannot discover species-first. |
| **Orthogonal Diverse Diffusion (`ODD`)** | *Free Lunch for Pass@k? Low Cost Diverse Sampling for Diffusion Language Models* (2026), `arXiv:2603.04893` | Couples samples sequentially across a batch via Gram-Schmidt feature-projection repulsion (`L_div`) that modifies logits during inference — not an i.i.d. decoding order and alters draw distributions. |
| **Global Tempering / Power Sampling** | Fang et al. (COLM 2026), `arXiv:2604.00375`, Alg. 1 | Reshapes the whole-sample target distribution $q(x)^\alpha$ using multi-proposal Independent Metropolis-Hastings lookahead per pass — neither equal-NFE nor pure decoding order. |
| **Remasking samplers (`ReMDM`, `WINO`, `Saber`, `COVER`)** | Wang et al. (NeurIPS 2025), `arXiv:2503.00307`; Frković et al. (2026), `arXiv:2606.12232` | Remasking / iterative refinement (breaks carry-over) — explicitly out of scope on map #509. (Frković et al. also confirm confidence-based remasking exacerbates diversity collapse under stochastic sampling.) |
| **Learned / Policy-Aware Decoding Orders (`LoMDM`, RL MDP policies)** | Garg et al. (2025), `arXiv:2511.19152`; Apple *Learning Unmasking Policies* (2026) | Require training an auxiliary decoding-order policy or retraining the denoiser — explicitly out of scope (fixed epoch-80 checkpoints). |
| **Parallel / Threshold Unmasking (`Fast-dLLM`, Tempered Confidence Thresholding `TCT`, `EB-Sampler`)** | Olausson et al. (COLM 2026), `arXiv:2604.09921`; Ben-Hamu et al. (2025) | Multi-field (`k > 1`) or variable-pass unmasking — explicitly out of scope (fixed 1 field per pass, 84 passes). |

---

## Exact Code-Audit Checklist for Ticket #511 (`code/src/sampler84.py` & `code/src/diffusion84.py`)

Every item below was verified line by line against `code/src/sampler84.py` and `code/src/diffusion84.py`:

### 1. Classifier-Free Guidance Weight & `[MASK]` Exclusion Verification (Already Correct in `sample_species_first` & `diffusion84.py`)
- **`Model84._logprobs(..., tables=False)` (`diffusion84.py` L590–604):** When `tables=False`, `al` stays `None` (L596), so `F.log_softmax(v.float(), -1)` runs over raw logits with **zero** legal Pokémon construction filter masking.
- **Guidance weight applied before field selection AND drawing (`sampler84.py` L218–219, L259, L379–385):** Guided logits are formed as `lc = guidance * lp_ask + (1 - guidance) * lp_null` *before* masking `[MASK]` and *before* computing `p = softmax(logits / temp)` — so every adaptive scorer (`max`, `margin`, `entropy`, `norm_entropy`, `surest_draw`, `tempered_confidence`) scores the **exact guided drawing distribution**.
- **Mathematical check on `[MASK]` in `log_softmax` under classifier-free guidance:** On the 48 categorical fields, `Model84._logprobs(..., tables=False)` includes index `0` (`[MASK]`) in `log_softmax`'s partition function `Z_ask`, `Z_null`, and `_unmasked_parts` (`diffusion84.py` L632–637) later masks index `0` to `-inf` before re-running `softmax`. Because `log Z_ask` and `log Z_null` are constants independent of token `v`, `g * (-log Z_ask) + (1 - g) * (-log Z_null)` cancels identically inside `softmax` over `v ∈ {1, ..., |V|-1}`. On the 36 Stat Point heads (`c >= 48`), `stat_head` outputs 33 values (`0..32`) with no `[MASK]` logit at all. **No bug in `_logprobs` or `_unmasked_parts`.**

### 2. Concrete Bugs & Gaps Ticket #511 Must Patch

1. **`Sampler84.__init__` (`sampler84.py` L448–475) — Silent `lookahead=True` trap when `tables=False`:**
   - L463 currently sets `self.lookahead = (resolved_decoder in ("confidence", "entropy_init")) if lookahead is None else bool(lookahead)`.
   - Calling `Sampler84(w, "confidence", tables=False)` silently leaves `self.lookahead = True`, which is illegal with `tables=False`.
   - **Fix:** Default `lookahead` to `False` whenever `not tables`, and immediately raise `ValueError("the lookahead works on the legal Pokémon construction tables; draw with tables=True")` if `not tables and self.lookahead` (matching `sample_species_first` L205).

2. **`Sampler84.sample` (`sampler84.py` L477–500) — Silently ignores `self.tables` on every non-`species_first` decoder:**
   - L484 (`sample_random`), L488 (`sample_confidence`), and L493 (`sample_remask`) **do not pass `tables=self.tables` at all**; only L498 (`sample_species_first`) forwards `tables=self.tables`.
   - **Fix:** Forward `tables=self.tables` to every supported decoder branch, and raise `ValueError` (never silently fall back to `tables=True`) if any unsupported legacy branch is called with `tables=False`.

3. **`sample_confidence` & `_score_confidence_pass` (`sampler84.py` L373–427) — Hardcodes `tables=True` in three places:**
   - L393: `sample_confidence` has no `tables` parameter and defaults `lookahead=True`.
   - L410: `lp = w._logprobs(x, t, ask_w); lpn = w._logprobs(x, t, null_w) if guided else None` — missing `tables=tables`! (Without passing `tables=False`, `_logprobs` still masks forbidden values to `-1e4` inside `log_softmax`!)
   - L411: `al, masked = M.allowed(w.tables, x), x == 0` — unconditionally runs `M.allowed` even when `tables=False`. Must be `al = M.allowed(w.tables, x) if tables else None`.
   - L381 (`_score_confidence_pass`): calls `w._legal_parts(x, c, lookahead, al=al)` directly instead of `_legal_parts_of(w, x, c, lookahead=lookahead, tables=tables, al=al)`.
   - **Fix & generalization:** Add `tables=True`, `score_rule="confidence"` (supporting `"confidence"`, `"margin"`, `"entropy"`, `"norm_entropy"`, `"surest_draw"`), `position_temperature=0.0` (for `tempered_confidence_t1`), and `stage_columns=None` (for `species_then_confidence`: restrict candidate columns to `SPECIES` for `step < 6`).
   - **Performance optimization for #511's 5-minute probe:** When `tables=False`, `lp` and `lpn` are dicts of just **6 batched tensors** (`species [B, 6, 348]`, `ability [B, 6, 201]`, `item [B, 6, 150]`, `move [B, 24, 498]`, `nature [B, 6, 27]`, `stat [B, 36, 33]`). Scoring all masked columns per pass in 6 vectorized field-group ops instead of an 84-column Python loop cuts Python overhead by ~14× and keeps all 12 probe arms fast on MPS.

4. **`fill_pass` & `sample_random` (`sampler84.py` L244–268, L333–370) — Missing `tables=False` AND missing exact 1-field-per-pass random permutation:**
   - `fill_pass` (L244): no `tables` parameter; L251 hardcodes `w._logprobs(x, t, ask_w)` without `tables=tables`; L260 hardcodes `w._legal_parts(x, c, lookahead)` instead of `_legal_parts_of(..., tables=tables)`. (Also L251 always calls `w._logprobs(x, t, null_w)` even when unguided `ask is None or guidance == 1.0`.)
   - `sample_random` (L334): no `tables` parameter; only implements binomial unmasking (`rand_plain` and binomial tail in `species_then_random`).
   - **Fix:** Add `tables=True` through `sample_random` → `fill_pass` (if keeping binomial `rand_plain` as an optional diagnostic), AND add an exact 1-field-per-pass permutation path (`sample_per_team_order` or `perm` argument) for `random_perm` (`torch.rand(n, 84).argsort(1)`) and `species_then_random_perm` (fixed `SPECIES` for passes `0..5` + `torch.rand(n, 78).argsort(1)` mapped to the 78 set columns for passes `6..83`). Note: `t` at pass `step` is exact `1.0 - step / M.COLS`.

5. **Fixed domain orders & `_MODE_RESOLVER` (`sampler84.py` L41, L430–441):**
   - Define `POKEMON_ORDER = [c for s in range(NSLOT) for c in (*range(s * NF, (s + 1) * NF), M.STAT0 + s * SP.NSTAT, M.STAT0 + s * SP.NSTAT + 1, M.STAT0 + s * SP.NSTAT + 2, M.STAT0 + s * SP.NSTAT + 3, M.STAT0 + s * SP.NSTAT + 4, M.STAT0 + s * SP.NSTAT + 5)]` (14 fields per Pokémon × 6 = 84) and `REVERSE_ORDER = list(reversed(M.ORDER))`.
   - Register all probe code IDs in `_MODE_RESOLVER` / `DECODERS`: `pokemon_by_pokemon`, `reverse_species_last`, `random_perm`, `species_then_random_perm`, `margin`, `entropy`, `norm_entropy`, `tempered_confidence_t1`, `surest_draw`, `species_then_confidence`, and (if included) `entropy_init_t1`.

6. **Required Unit Tests for Ticket #511 (extending `code/scripts/test_confidence_order84.py` & `test_entropy_init84.py`):**
   - **Zero table calls when `tables=False`:** Monkeypatch `w.tables.allowed` and `SP.allowed_stat_points` to raise `AssertionError`, and verify every candidate mode completes 84 passes without touching any legal Pokémon construction table.
   - **Strict 1-field-per-pass & carry-over invariant:** Every pass unmasks exactly 1 previously masked column per team, never overwrites a filled column, and leaves zero `[MASK]` tokens at pass 84 (`fill_order` is a permutation of `0..83`).
   - **Lookahead guard:** Verify `Sampler84(w, mode, tables=False, lookahead=True)` raises `ValueError` for every mode, and `Sampler84(w, "confidence", tables=False)` defaults `lookahead=False`.
   - **Exact score-rule verification on synthetic logits:**
     - `margin` defers a bimodal `[0.49, 0.48, ...]` column behind a unimodal `[0.45, 0.05, ...]` column (opposite of `confidence`).
     - `norm_entropy` selects a species column (`|V|=347`, `H=2.68`, `H/log|V|=0.458`) ahead of a Stat Point column (`|V|=33`, `H=2.60`, `H/log|V|=0.744`) (opposite of raw `entropy`).
     - `surest_draw` commits the exact pre-drawn value `v_{i*}` whose probability `p_{i*}(v_{i*})` won the `argmax` across masked columns (and at `temperature → 0` matches `confidence`).
     - `tempered_confidence_t1` approaches `confidence` as `T_pos → 0` and uniform `random_perm` as `T_pos → ∞`, while drawing values at value temperature `1.0`.
   - **Determinism:** Fixed `seed` reproduces identical `[n, 84]` rows and `fill_order` across calls.

---

## Primary Sources

### Codebase & Project History
- `code/src/sampler84.py` (all existing 84-field decoders, `Refusals`, `Sampler84`)
- `code/src/diffusion84.py` (`Model84._logprobs`, `_legal_parts`, `_unmasked_parts`, `ORDER`, `Net84`)
- `code/src/diffusion.py` (`ORDER` lines 309–312)
- `code/src/stat_points.py` (`NVALUES = 33`, `MAX_STAT = 32`, `MAX_TOTAL = 66`)
- `code/src/encode.py` (`FIELDS`, `Vocab.from_regulation`)
- `code/src/discrete_diffusion_model.py` (`POKEMON_ORDER` L48, `perm` L195)
- `code/src/confidence_order84.py` & GitHub issue [#332](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/332) (top-probability confidence order; pass `65.3/84` last species; `0.370` vs `0.386` non-top share)
- `code/src/entropy_init84.py`, `code/docs/entropy-first-then-confidence.md` & GitHub issue [#333](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/333) (pass-1 entropy probe across asks `1/24..23/24`)
- `code/docs/masking-rate-rows.md` & GitHub issues [#322](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/322), [#334](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/334), [#358](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/358), [#363](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/363), [#374](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/374), [#376](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/376), [#379](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/379)
- `code/docs/foul-play-ridge-84-fields.md` (450k & Matched-214k ridge Foul Play checkpoints, `86.7%` / `88.3%` unconstrained tables-off legality)
- `notes/GLOSSARY.md` & `notes/research_notes/masked-text-diffusion-samplers-by-model-2026-11-18.md`

### Primary 2024–2026 Literature & Official Implementations
- **MD4:** Shi, Han, Wang, Doucet, Titsias (NeurIPS 2024), *Simplified and Generalized Masked Diffusion for Discrete Data*, [arXiv:2406.04329](https://arxiv.org/abs/2406.04329) (Algorithm 2).
- **LLaDA:** Nie, Zhu, You, Zhang, Ou, Hu, Zhou, Lin, Wen (NeurIPS 2025), *Large Language Diffusion Models*, [arXiv:2502.09992](https://arxiv.org/abs/2502.09992) (Algorithms 4 & 5, App. A.2 Eq. 16); official [`generate.py`](https://raw.githubusercontent.com/ML-GSAI/LLaDA/main/generate.py) (lines 141–195).
- **Top-K Probability & Top Probability Margin:** Kim, Shah, Kontonis, Kakade, Chen (ICML 2025), *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions*, [arXiv:2502.06768](https://arxiv.org/abs/2502.06768) (§4.1, Table 2).
- **Dream 7B:** Ye, Xie, Zheng, Gao, Wu, Jiang, Li, Kong (2025), *Dream 7B: Diffusion Large Language Models*, [arXiv:2508.15487](https://arxiv.org/abs/2508.15487); official [`generation_utils.py`](https://huggingface.co/Dream-org/Dream-v0-Base-7B/raw/6572adb5535263e4d1a337b56942ba48b6dee2a9/generation_utils.py) (lines 65–88, 419–450).
- **Path Planning (P2):** Peng, Bezemek, Patel, Rector-Brooks, Yao, Bose, Tong, Chatterjee (2025), *Path Planning for Masked Diffusion Model Sampling*, [arXiv:2502.03540](https://arxiv.org/abs/2502.03540).
- **Top-Probability Position Selection (TPP) & Entropy-Guided Initialization (EGI):** Jeon, Jeon, Kim, Kim, No (2026), *Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs*, [arXiv:2609.34509](https://arxiv.org/abs/2609.34509) (§3–§6, App. C.5).
- **Position Temperature (TLC) & Anchor-Fork Degeneracy:** Olausson, Jazbec, Wang, Solar-Lezama, Naesseth, Mandt, Nalisnick (COLM 2026), *A Tale of Two Temperatures: Simple, Efficient, and Diverse Sampling from Diffusion Language Models*, [arXiv:2604.09921](https://arxiv.org/abs/2604.09921) (§3.1–§3.2, Alg. 2); official [`2-temps-dLLM/common/generation/generation.py`](https://raw.githubusercontent.com/metodj/2-temps-dLLM/main/common/generation/generation.py) (lines 231–295).
- **Info-Gain Sampler (IGS):** Yang, Teoh, Yang, Zhang, Lamb (ICML 2026), *Improving Sampling for Masked Diffusion Models via Information Gain*, [arXiv:2602.18176](https://arxiv.org/abs/2602.18176); official [`Information-Gain-Sampler/docs/method.md`](https://raw.githubusercontent.com/yks23/Information-Gain-Sampler/main/docs/method.md).
- **Quality–Exploration Trade-off & Global Tempering:** Fang et al. (COLM 2026), [arXiv:2604.00375](https://arxiv.org/abs/2604.00375).
- **Re-evaluating Confidence Remasking:** Frković, Jazbec, Zhang, Naesseth, Bogunovic, Nalisnick (2026), *Re-evaluating Confidence Remasking in Masked Diffusion Language Models*, [arXiv:2606.12232](https://arxiv.org/abs/2606.12232).
- **Orthogonal Diverse Diffusion (ODD):** *Free Lunch for Pass@k? Low Cost Diverse Sampling for Diffusion Language Models* (2026), [arXiv:2603.04893](https://arxiv.org/abs/2603.04893).
- **Learned-Order MDMs:** Garg et al. (2025), *Masked Diffusion Models are Secretly Learned-Order Autoregressive Models*, [arXiv:2511.19152](https://arxiv.org/abs/2511.19152).
