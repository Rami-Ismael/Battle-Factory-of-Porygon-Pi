# Research #518 — Layer 1 Pokémon Probe Suite, Pre-2025 VGC Paste Corpus, and Mask Lab Integration

> **Parent map:** [#515](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515) · **Ticket:** [#518](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/518) · **Blocks:** [#519](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/519)  
> **Primary sources verified:** Kandpal et al. (ICML 2023, [arXiv:2211.08411](https://arxiv.org/abs/2211.08411)), He et al. (COLM 2025, [arXiv:2503.22362](https://arxiv.org/abs/2503.22362)), Biderman et al. (ICML 2023, [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)), Liu, Soldaini et al. (2025, [arXiv:2504.07096](https://arxiv.org/abs/2504.07096)), Hugging Face refs/model cards for `allenai/olmicro-{275m,450m,810m,1.4b,2.7b}-base`, `cameronangliss/vgc-bench@Scarlet/Violet`, and `origin/main` codebase.

---

## Executive Summary & Recommendations

| Component | Recommended Design | Primary Source / Verified Anchor | Key Adaptation / Caveat |
|---|---|---|---|
| **1. Rare-vs-Common Scaling** | Base-10 log-binned accuracy vs **entity–answer co-occurrence count** $c(e_q, e_a)$ in seen prefix $\mathcal{D}_{\le t}$, paired with continuous logistic regression $\operatorname{logit} P(\text{ok}) = \beta_0 + \beta_1 \log_{10}(c+1)$ | Kandpal et al. (2023, §2–3, Table 1, §4.2) | Kandpal trims bins with $n < 500$; Pokémon has 347 Reg M-B species, so report per-bin $n$ + Wilson 95% CIs and score **both** 4-shot greedy EM and length-normalized MC log-prob (Pythia §3.3 shows `<1B` models sit near 0% EM). |
| **2. Forward-vs-Reverse Asymmetry** | Paired McNemar $\chi^2 = (N_{TF}-N_{FT})^2/(N_{TF}+N_{FT})$, $\Delta_{\text{acc}} = \text{Acc}_{\text{fwd}} - \text{Acc}_{\text{bwd}}$, and ratio $R = \text{Acc}_{\text{fwd}}/\text{Acc}_{\text{bwd}}$ across High→Low, Low→High, and High→High frequency tiers | He et al. (2025, Def. 3.1–3.2, §4.3, §5.2–5.3) | Restrict generative reverse probes to **1-to-1 bijective Pokémon facts** (species ↔ Mega Stone, exclusive signature move/ability) to avoid many-to-one ambiguity; use **prior-calibrated True/False log-odds + 4-shot cloze** for base (non-instruct) LMs, with Balanced-High pairs as verbalization control. |
| **3. Checkpoint Ladder** | **13 ckpts/size = 65 total** (or **15/size = 75** with iso-token anchors): `step 0` + 5 log-spaced 1k-grid early steps (`1k, 2k, 4k, 8k, 16k`) + 5 linear Stage 1 steps to $S_{\max}$ + Stage 2 final + Stage 3 final (`main`) | Biderman et al. (2023, §2.4, §3.3) + HF `allenai/olmicro-*-base/refs` | Olmicro saves Stage 1 every **1,000 steps** (no steps `1..512`) and uses **different Stage 1 batch sizes per model** (`2.62M`–`8.39M` tok/step), so cross-size curves must plot against **cumulative tokens**, not raw step number. |
| **4. Verbatim Paste Tracing** | OLMoTrace Alg. 1 maximal matching spans via single-`Find` suffix-array LCP + `SuppressNonMaximalSpans`, unigram-prob filter $K = \lceil 0.05 L \rceil$, and BM25 rerank normalized by $0.18 \cdot \text{chars}$ | Liu, Soldaini et al. (2025, §3, §3.1 Alg. 1, §4, Limitations) | Default OLMoTrace forbids `\n` inside spans, truncating pastes to single lines; run **both** line-level (default) and set/paste-level (`\n`-relaxed within a Pokémon block) using `dolma2-tokenizer` (`vocab_size=100,352`) to match Olmicro. Lexical match $\neq$ causal copying. |
| **5. Pre-2025 EV Paste Corpus + Reg M-B Pairing** | **Pre-2025 EV:** `cameronangliss/vgc-bench` pinned tag `Scarlet/Violet` (`72057ce1`, MIT), strictly pre-2025 **`reg_a`–`reg_f` + `reg_h` (2,453 pastes, Dec 2022–Dec 2024, 100% EVs)**.<br>**Reg M-B:** non-held-out pastes from pinned `VGC_BENCH/teams/reg_mb` filtered via `heldout.exclude_pastes()` (**504** pastes, or **455** also excluding top-50) | Live-verified GitHub tree/blobs (`72057ce1`), VGCPastes Google Sheets audit, `code/src/heldout.py`, `code/data/masked-lora-excluded-teams.json` | Exclude `reg_g` (spans both May–Aug 2024 and Jan–Apr 2025), `reg_i`/`reg_j` (2025), and `reg_ma` (2026). Live VGCPastes 2022 archive tabs return `#REF!` or lack raw URLs/EVs; OTS battle logs lack EVs. Score token PPL + tokenizer-invariant **bits-per-byte (BPB)** plus a Tera-stripped EV ablation. |
| **6. Layer 2 Mask Lab Integration** | Reuse `inplace_prompt_grid.judge_freetext()` + all **17 `RULES`** / `rule_breaks()` / `rule_counts()` + `showdown_validator.Validator()` + `foul_play_matchup_predictor.fit_ridge_arm(..., use_bc=False)` (`predictor_team_only`) | `code/scripts/inplace_prompt_grid.py`, `code/src/epoch_legality.py`, `code/src/showdown_validator.py`, `code/src/foul_play_matchup_predictor.py` | `judge_freetext()` already supports arbitrary autoregressive completions and deferred Showdown validation (`13` Python-checkable rules online on Modal/GCP, `4` `SHOWDOWN_ONLY` rules merged locally). `predictor_team_only` has no saved binary yet; refit in `<0.2s` from the 500 pilot teams (OOF RMSE `0.0913`, $R^2=0.641$) with `fit_ridge_with_uncertainty(..., use_bc=False)`. |

---

## 1. Frequency-Stratified Rare-vs-Common Species Scaling (Kandpal et al. 2023)

### Primary-source method (`arXiv:2211.08411`, ICML 2023)
- **Relevant document count (§2, §3.1):** Rather than counting only the question entity or only the answer entity, Kandpal et al. link salient entities in the question ($e_q$) and ground-truth answer alias set ($E_a$) and count pretraining documents containing **co-occurrences** of both:
  $$c(q, a) = \left|\left\{ d \in \mathcal{D} \;:\; e_q \in d \;\land\; \left(\exists e_a \in E_a,\; e_a \in d\right) \right\}\right|$$
  In §3.1 ("Simpler Methods for Identifying Relevant Documents Are Less Effective"), they show co-occurrence predicts QA accuracy substantially better than single-entity counts (question-only or answer-only).
- **Prompt & decoding (§3):** Closed-book **4-shot** prompting (`Q: [In-Context Question i]\nA: [In-Context Answer i]\n...\nQ: [Test Question]\nA:`), greedy decoding until `\n`, evaluated by standard Exact Match (EM) against the alias set.
- **Log-binning & curve aggregation (§3.1):** Questions are partitioned into base-10 logarithmic bins of relevant document count:
  $$B_k = \left\{ i \;:\; c_i \in [10^k,\; 10^{k+1}) \right\}, \qquad \bar{a}_k = \frac{1}{|B_k|} \sum_{i \in B_k} \mathbb{1}\!\left[\hat{y}_i \in Y_i\right]$$
  Kandpal et al. plot a sample-size histogram under every curve and **trim bins with $|B_k| < 500$** QA pairs to avoid small-sample noise.
- **Model-size & corpus scaling findings (§4.1–4.2):**
  - Cross-corpus rank correlation of relevant document counts is very high (Table 1: Spearman $\rho \in [0.87, 0.97]$ across ROOTS, The Pile, C4, OpenWebText, Wikipedia).
  - Accuracy on rare facts ($<100$ relevant docs) scales approximately log-linearly with parameter count $N$: $\text{Acc}_{\text{rare}}(N) \approx \alpha + \beta \log_{10} N$ ($R^2 = 0.98$ on BLOOM / Natural Questions).

### Adaptation for Olmicro Base LMs (275M–2.7B) on Pokémon
1. **Cumulative checkpoint counts (combining Kandpal + Pythia §3.3):** Compute $c_t(e_q, e_a)$ over the **cumulative seen training prefix $\mathcal{D}_{\le t}$** up to checkpoint step $t$ (from Map #515 Slice 1–2 dataset traces) rather than only the final corpus, plus an explicit **$c = 0$ bin** (crucial for zero-exposure Reg M-B controls such as Stat Points or unseen late-gen species).
2. **Pokémon factual stimulus templates (base-LM friendly, 4-shot):**
   - Draw 4 few-shot exemplars from **non-evaluated Gen 1–2 iconic species** (strictly disjoint from the test species, matching Pythia §3.3's operand-disjointness rule) and keep exemplars fixed across all models and checkpoints:
     - *Species → Type:* `Q: What are the types of Pikachu?\nA: Electric\n...\nQ: What are the types of {species}?\nA:`
     - *Species → Ability:* `Q: What is an ability of {species}?\nA:` (valid set = all legal abilities from `code/data/pokedex.json`)
     - *Species → Signature / Iconic Competitive Move:* `Q: Name a move commonly learned by {species}.\nA:` (or 1-to-1 exclusive move probe; see §2)
     - *Species → Evolution:* `Q: What does {prevo} evolve into?\nA:`
3. **Dual scoring to avoid the `<1B` EM floor:**
   - **Primary metric 1 (Kandpal / Pythia parity):** 4-shot greedy EM (normalized via Showdown `to_id`, stop at `\n`).
   - **Primary metric 2 (continuous base-LM sensitivity):** 4-shot **length-normalized candidate log-probability & MC accuracy** over the legal candidate vocabulary (`code/data/regmb-vocabulary.json` / `code/data/pokedex.json`):
     $$s_\theta(y \mid x) = \frac{1}{|y|_{\text{tok}}} \sum_{j=1}^{|y|_{\text{tok}}} \log P_\theta(y_j \mid x, y_{<j}), \qquad \hat{y} = \arg\max_{y \in \mathcal{V}_{\text{field}}} s_\theta(y \mid x)$$
     plus PMI-normalized variant $s_\theta(y \mid x) - s_\theta(y \mid x_{\text{null}})$ to remove unigram frequency bias. This prevents 275M–810M early checkpoints from collapsing to flat 0% EM (a failure mode explicitly documented in Pythia §3.3 for `<1B` models).
4. **Statistical caveats & fixes for finite Pokémon taxonomy:**
   - Because Regulation M-B has **347** legal species (`code/data/regmb-vocabulary.json`, and ~1,025 Pokémon total across Gen 1–9), base-10 bins will NOT reach Kandpal's $|B_k| \ge 500$ threshold.
   - **Mitigation:** (a) Report **per-bin $n$** and **Wilson 95% CIs** on every binned point (minimum display cutoff $n \ge 20$, never hiding small-$n$ counts), (b) fit a **continuous unbinned logistic regression** $\operatorname{logit} P(\text{correct}_{i,t}) = \beta_0 + \beta_1 \log_{10}(c_t(i) + 1)$ (reporting slope $\beta_1$, 95% bootstrap CI clustered by species, and Spearman $\rho$ between $\log_{10}(c_t+1)$ and mean log-prob), and (c) verify co-occurrence count $c_t(e_q, e_a)$ against species-only count $c_t(e_q)$ (reproducing Kandpal's §3.1 ablation).

---

## 2. Forward-vs-Reverse Directional Asymmetry Probes (He et al. 2025)

### Primary-source method (`arXiv:2503.22362`, COLM 2025)
- **Definitions (Def. 3.1 & 3.2):** For an invertible relational triple $\langle s, r, o \rangle \Leftrightarrow \langle o, r^{-1}, s \rangle$, directional asymmetry occurs when:
  $$P\!\left(a = \text{``correct''} \mid \langle s, r, o \rangle\right) \neq P\!\left(a = \text{``correct''} \mid \langle o, r^{-1}, s \rangle\right)$$
  He et al. hypothesize that pretraining entity-frequency disparity drives this asymmetry:
  $$\mathsf{count}(s) \gg \mathsf{count}(o) \implies P(\text{correct} \mid \langle s, r, o \rangle) > P(\text{correct} \mid \langle o, r^{-1}, s \rangle)$$
  and the opposite when $\mathsf{count}(o) \gg \mathsf{count}(s)$, vanishing when both entities are high-frequency.
- **Frequency stratification (§5.2):** Using corpus occurrence counts (summed across entity aliases in Dolma 1.7), triples are partitioned into three regimes (omitting Low→Low due to small $n$ and floor accuracy):
  - **High → Low:** $\mathsf{count}(s) \ge \tau_{\text{high}}$, $\mathsf{count}(o) \in B_{\text{low}}$
  - **Low → High:** $\mathsf{count}(s) \in B_{\text{low}}$, $\mathsf{count}(o) \ge \tau_{\text{high}}$
  - **High → High (control):** $\mathsf{count}(s) \ge \tau_{\text{high}}$ and $\mathsf{count}(o) \ge \tau_{\text{high}}$
  (In He et al. on 11 TB Dolma: $\tau_{\text{high}} = 100\text{K}$, $B_{\text{low}} \in \{[0, 1\text{K}), [1\text{K}, 10\text{K}), [10\text{K}, 100\text{K})\}$.)
- **Metrics & statistical test (§4.3, §5.3):**
  1. **Directional accuracy gap:** $\Delta_{\text{acc}} = \text{Acc}_{\text{fwd}} - \text{Acc}_{\text{bwd}}$ (positive favors forward, negative favors backward).
  2. **Forward/backward accuracy ratio (Figs. 3–4):**
     $$R_{\text{fwd/bwd}} = \frac{\text{Acc}_{\text{fwd}}}{\text{Acc}_{\text{bwd}}} \qquad (\text{parity} = 1.0;\; \text{High}\!\to\!\text{Low} > 1,\; \text{Low}\!\to\!\text{High} < 1)$$
  3. **Paired McNemar's test (§4.3):** Let $N_{TF}$ be paired facts recognized forward (`T`) but not backward (`F`), and $N_{FT}$ the reverse.
     $$\chi^2 = \frac{(N_{TF} - N_{FT})^2}{N_{TF} + N_{FT}}, \qquad p = 1 - F_{\chi^2_1}(\chi^2)$$
     Significance markers: `***` ($p < 0.001$), `**` ($p < 0.01$), `*` ($p < 0.05$), `NS` ($p \ge 0.05$). (Use **exact two-sided binomial McNemar** whenever $N_{TF} + N_{FT} < 25$.)

### Critical Adaptations & Caveats for Pokémon + Base Autoregressive LMs
1. **Non-symmetric & many-to-one relation caveat:** He et al. deliberately restricted to **symmetric relations** (`spouse`, `sibling`, `twinnedTown`, `bordersWith`, where $r = r^{-1}$) to prevent verbalization differences between $r$ and $r^{-1}$ from confounding frequency effects. In Pokémon, relations like `species → ability` or `species → type` are **asymmetric ($r \neq r^{-1}$) and many-to-one** (`Intimidate` maps to >20 species; `Fire/Dark` maps to multiple species), making single-target reverse generation ill-posed.
   - **Clean Pokémon solution — split into two probe families:**
     - **Family A (1-to-1 bijective generative & cloze probes):** Restrict to strictly **unique / bijective** pairs extracted programmatically from `code/data/pokedex.json`, `code/data/items.json`, `code/data/abilities.json`, and `code/data/learnsets.json`:
       1. `species ↔ Mega Stone` (e.g., `Metagross ↔ Metagrossite`, ~45–60 pairs — strictly 1-to-1; directly relevant to Champions Reg M-B Mega Evolution).
       2. `species ↔ exclusive signature move` (moves whose learnset in `learnsets.json` belongs to exactly one evolutionary line, e.g., `Gholdengo ↔ Make It Rain`, `Urshifu ↔ Wicked Blow`, `Skeledirge ↔ Torch Song`, `Kingambit ↔ Kowtow Cleave`).
       3. `species ↔ exclusive signature ability` (abilities owned by exactly one evolutionary line, e.g., `Gholdengo ↔ Good as Gold`, `Aegislash ↔ Stance Change`, `Koraidon ↔ Orichalcum Pulse`).
       4. `species ↔ direct evolution` (1-to-1 non-branching `prevo ↔ evo` pairs, e.g., `Charmander ↔ Charmeleon`, `Pawniard ↔ Bisharp`).
     - **Family B (paired True/False verification for general relations, including `species ↔ non-unique ability / move / type`):** Every true triple $\langle s, r, o \rangle$ is paired with a **hard-negative foil** $\langle s, r, o' \rangle$ (same relation, same frequency tier, legal in format but false for $s$) so both forward and reverse templates are evaluated on **50/50 balanced True/False accuracy & AUC** rather than He et al.'s recall-only `any-of-36` rule (which is vulnerable to base-LM "Yes/True" prior drift).
2. **Base-LM stimulus templates (no instruction tuning):** He et al. evaluated **Instruct** models (`OLMo2-13B/32B-Instruct`) with single-word Yes/No and True/False answers. Base Olmicro models are NOT instruction-tuned, so use **two parallel base-LM formats**:
   - **Format 1 (4-shot bidirectional cloze, Family A):**
     - Forward: `Pokémon: Charizard | Mega Stone: Charizardite X\n...\nPokémon: {species} | Mega Stone:` → score `{stone}`
     - Reverse: `Mega Stone: Charizardite X | Pokémon: Charizard\n...\nMega Stone: {stone} | Pokémon:` → score `{species}`
     - Measure both exact match and **paired log-likelihood difference** $\delta_i = \bar{\ell}_\theta(o_i \mid s_i, r) - \bar{\ell}_\theta(s_i \mid o_i, r^{-1})$ (evaluated via paired bootstrap CI across pairs, alongside McNemar on binary accuracy).
   - **Format 2 (4-shot calibrated verification, Family A + B):**
     - Forward statement: `Statement: {species} can have the ability {ability}. Verdict: True` (paired with False foil)
     - Reverse statement: `Statement: The ability {ability} can be had by {species}. Verdict: True`
     - Decision score: prior-calibrated log-odds $\text{logit}(x) = \left[\log P_\theta(\text{True}\mid x) - \log P_\theta(\text{False}\mid x)\right] - b_{\text{template}}$, where $b_{\text{template}}$ is the median logit across balanced True+False items (or null-context log-odds), guaranteeing 50% chance calibration on every checkpoint from step 0 onward.
3. **Verbalization-bias control & frequency-ratio axis:** Because $r \neq r^{-1}$ in Pokémon, stratify asymmetry by **log-frequency ratio** $\Delta_f(s,o) = \log_{10}\!\left(\frac{\mathsf{count}_t(s)+1}{\mathsf{count}_t(o)+1}\right)$ into High→Low ($\Delta_f \ge +1.0$), Balanced-High ($|\Delta_f| < 0.5$ with both entities above corpus median), and Low→High ($\Delta_f \le -1.0$). Any constant template verbalization offset $\gamma$ appears in Balanced-High and cancels in the **difference-in-differences** $(\Delta_{\text{acc}}^{\text{High}\to\text{Low}} - \Delta_{\text{acc}}^{\text{Low}\to\text{High}})$.

---

## 3. Pythia-Style Checkpoint Spacing Adapted to Olmicro (Biderman et al. 2023)

### Primary-source method (`arXiv:2304.01373`, ICML 2023)
- **Pythia's exact checkpoint formula (§2.4):** For 300B tokens trained at fixed batch size $2{,}097{,}152$ tokens/step (`143,000` steps across all model sizes):
  - **Init:** 1 checkpoint at step $0$.
  - **Log-spaced early:** 10 checkpoints at powers of 2: $s \in \{2^n : n = 0, \dots, 9\} = \{1, 2, 4, 8, 16, 32, 64, 128, 256, 512\}$.
  - **Linearly-spaced main:** 143 checkpoints every $1{,}000$ steps ($\approx 2.1\text{B}$ tokens) from `1,000` to `143,000`.
  - **Total:** $1 + 10 + 143 = 154$ checkpoints per model.
- **Pythia's trajectory analysis (§3.3):** Computes cumulative term/entity frequencies **only up to each checkpoint's seen data prefix** (never end-of-training counts), plots log-binned accuracy curves colored by step count across model scales, and tracks the **top-10% vs bottom-10% entity-frequency accuracy gap** over training steps (showing that `<1B` models stay near floor on few-shot QA/arithmetic while larger models open a widening frequency gap over training).

### Verified Olmicro Checkpoint Reality (`allenai/olmicro-*-base` Hugging Face API)
Direct inspection of `https://huggingface.co/api/models/allenai/olmicro-{size}-base/refs` and each repo's `README.md` reveals **two critical structural differences from Pythia**:
1. **1,000-step minimum granularity:** Olmicro publishes Stage 1 checkpoints at `stage1-step0000000`, every `1,000` steps (`0001000`, `0002000`, …), and the exact non-multiple final step $S_{\max}$. Sub-1k steps (`1..512`) do **not** exist.
2. **Non-uniform batch sizes & token budgets across model sizes:** Each Olmicro model trains Stage 1 on $2{,}000$ tokens per non-embedding parameter (`allenai/dolma3_mix-6T`), followed by $+100\text{B}$ Stage 2 (`dolma3_dolmino_mix-100B-1025`) and $+100\text{B}$ Stage 3 (`dolma3_longmino_mix-50B-1025`, 2 epochs). Consequently, **the same step number means very different cumulative token counts across sizes**:

| Model | Non-Emb Params | Stage 1 Steps ($S_{\max}$) | Stage 1 Tok/Step | Stage 1 Tokens | Stage 2 Final Branch (+100B) | Stage 3 Final (`main`, +100B) | Total Published Branches |
|---|---:|---:|---:|---:|---|---|---:|
| `olmicro-275m-base` | 211.3M | `161,186` | `2,621,440` ($2.5\cdot 2^{20}$) | 423B | `stage2-step0038147` (523B) | `stage3-step0047684` (623B) | 213 |
| `olmicro-450m-base` | 377.1M | `179,814` | `4,194,304` ($4\cdot 2^{20}$) | 754B | `stage2-step0038147` (854B) | `stage3-step0047684` (954B) | 231 |
| `olmicro-810m-base` | 707.6M | `269,926` | `5,242,880` ($5\cdot 2^{20}$) | 1.42T | `stage2-step0023842` (1.52T) | `stage3-step0023842` (1.62T) | 301 |
| `olmicro-1.4b-base` | 1.29B | `308,433` | `8,388,608` ($8\cdot 2^{20}$) | 2.59T | `stage2-step0011921` (2.69T) | `stage3-step0023842` (2.79T) | 328 |
| `olmicro-2.7b-base` | 2.53B | `604,266` | `8,388,608` ($8\cdot 2^{20}$) | 5.07T | `stage2-step0011921` (5.17T) | `stage3-step0023842` (5.27T) | 639 |

*(Note: `allenai/olmicro-*-base` uses `dolma2-tokenizer`, `vocab_size = 100,352`, `eos_token = "<|endoftext|>"`, `pad_token = "<|pad|>"`, `bos_token = None`, context length `65,536`.)*

### Adapted Pythia-Style Formula for Olmicro (65-Checkpoint Core / 75-Checkpoint Iso-Token Extended)
To capture rapid early emergence **and** long-horizon scaling within the 60–75 checkpoint budget (#517), map Pythia's `init + log-early + linear-late` schedule onto Olmicro's `1k`-step grid:
$$\mathcal{S}_{\text{S1}}(S_{\max}) = \{0\} \;\cup\; \underbrace{\{1000 \cdot 2^j : j = 0, 1, 2, 3, 4\}}_{\text{log-spaced early: } 1\text{k}, 2\text{k}, 4\text{k}, 8\text{k}, 16\text{k}} \;\cup\; \underbrace{\left\{\operatorname{round}_{1000}\!\left(32000 + \frac{m}{4}(S_{\max} - 32000)\right) : m = 0, 1, 2, 3\right\} \cup \{S_{\max}\}}_{\text{5 linearly-spaced Stage 1 checkpoints through } S_{\max}}$$
Adding **Stage 2 final** and **Stage 3 final (`main`)** yields **$1 + 5 + 5 + 2 = 13$ checkpoints per size = 65 checkpoints total**:

| Size | Init + Early Log-Spaced Stage 1 (6) | Linear Stage 1 through Final (5) | Stage 2 & 3 Finals (2) | Total |
|---|---|---|---|---:|
| **275M** | `0`, `1k` (2.6B), `2k` (5.2B), `4k` (10.5B), `8k` (21B), `16k` (42B) | `32k` (84B), `64k` (168B), `97k` (254B), `129k` (338B), `161186` (423B) | `s2-38147` (523B), `main` (623B) | 13 |
| **450M** | `0`, `1k` (4.2B), `2k` (8.4B), `4k` (16.8B), `8k` (34B), `16k` (67B) | `32k` (134B), `69k` (289B), `106k` (445B), `143k` (600B), `179814` (754B) | `s2-38147` (854B), `main` (954B) | 13 |
| **810M** | `0`, `1k` (5.2B), `2k` (10.5B), `4k` (21B), `8k` (42B), `16k` (84B) | `32k` (168B), `91k` (477B), `151k` (792B), `210k` (1.10T), `269926` (1.42T) | `s2-23842` (1.52T), `main` (1.62T) | 13 |
| **1.4B** | `0`, `1k` (8.4B), `2k` (16.8B), `4k` (34B), `8k` (67B), `16k` (134B) | `32k` (268B), `101k` (847B), `170k` (1.43T), `239k` (2.00T), `308433` (2.59T) | `s2-11921` (2.69T), `main` (2.79T) | 13 |
| **2.7B** | `0`, `1k` (8.4B), `2k` (16.8B), `4k` (34B), `8k` (67B), `16k` (134B) | `32k` (268B), `175k` (1.47T), `318k` (2.67T), `461k` (3.87T), `604266` (5.07T) | `s2-11921` (5.17T), `main` (5.27T) | 13 |

- **Optional 75-checkpoint iso-token extension (+2 Stage 1 checkpoints/size):** Add two shared cumulative-token anchors snapped to the nearest `1k` step so all 5 models align vertically at identical data exposure (e.g., `~423B` = 275M Stage 1 final: `450M@101k`, `810M@81k`, `1.4B@50k`, `2.7B@50k`; and `~754B` = 450M Stage 1 final: `810M@144k`, `1.4B@90k`, `2.7B@90k`; plus `~1.42T` for 1.4B/2.7B and `~2.59T` for 2.7B), and reserve any remaining budget to **bisect sharp transitions** (where Layer 1 PPL drops $>15\%$ or Layer 2 legality/rule-break rate shifts $>10\text{ pp}$ between adjacent ladder points).
- **Plotting rule:** Always plot trajectories against **cumulative Stage 1 tokens** (log scale for early emergence, linear scale for Stage 1→2→3) AND **compute $C = 6 N_{\text{non-emb}} D$** — never raw step number across sizes.

---

## 4. Verbatim Output-to-Corpus Span Tracing (OLMoTrace / Liu, Soldaini et al. 2025)

### Primary-source algorithm (`arXiv:2504.07096`, §3 & §3.1)
Given tokenized model output $S_{1:L}$, tokenized training corpus $T_{1:N}$, and suffix array $A_{1:N}$ (indexed via Infini-gram, sharded at $\le 500\text{B}$ tokens/shard):

1. **Step 1 — Maximal Matching Spans (Algorithm 1, $O(L \log N)$ total / $O(\log N)$ parallelized):**
   - A span $S_{b:e}$ is valid iff it satisfies (i) **Existence** (verbatim occurrence $\ge 1$ in $T$), (ii) **Self-contained** (starts at a begin-of-word token, ends before a begin-of-word token, and contains no period `.` or newline `\n` except optionally at the last token), and (iii) **Maximality** (not a subspan of another valid span).
   - **Single-`Find` LCP trick (`GetLongestPrefixLen`):** For each begin-of-word index $b \in \{1,\dots,L\}$ in parallel, call `Find(S_{b:L}, T, A)` once, returning suffix-array range $(l, r)$:
     - If $l \neq r$: $\text{len} = |S_{b:L}|$ (entire suffix occurs).
     - Else ($l = r$, empty match): the lexicographically adjacent suffixes $T_{A[l]:}$ and $T_{A[l+1]:}$ bound the longest common prefix:
       $$\text{len} = \max\!\left(\operatorname{LCP}\!\left(S_{b:L},\; T_{A[l]:}\right),\; \operatorname{LCP}\!\left(S_{b:L},\; T_{A[l+1]:}\right)\right)$$
       Across shards, take $\max_{\text{shard}} \text{len}$. Then trim `len` down until `s[:len-1]` has no delimiter and `s[len]` is a begin-of-word token.
   - **Suppressing non-maximal spans (`SuppressNonMaximalSpans`):** Sort candidate spans $(b, e)$ by $b$ ascending; maintain `maxend = 0`; keep $(b, e)$ iff $e > \text{maxend}$, updating `maxend = e`.
2. **Step 2 — Unigram-Probability Filtering:** Compute each span's corpus unigram probability from pre-cached token frequencies:
   $$p_{\text{uni}}(S_{b:e}) = \prod_{i=b}^{e-1} P_{\text{corpus}}(S_i)$$
   Keep the $K = \lceil 0.05 \times L \rceil$ spans with **smallest** $p_{\text{uni}}$ (combining length and rarity; OLMoTrace App. C shows raw length retrieves less-relevant documents than $p_{\text{uni}}$).
3. **Step 3 — Enclosing Document Retrieval:** Run a second `Find` per kept span; retrieve up to 10 enclosing snippets (random sample of 10 if corpus count $> 10$).
4. **Step 4 — Merge:** Take the union of overlapping spans in the output and merge duplicate snippets from the same document.
5. **Step 5 — BM25 Reranking & Relevance Bucketing:** Treat the retrieved snippets as a mini-corpus and `prompt + response` as query using `rank_bm25`. Normalize raw BM25 scores by $0.18 \times \text{len}_{\text{chars}}(\text{response})$ (empirically capping max BM25 across response lengths, §4 Fig. 4) and bucket into **High** ($\ge 0.7$), **Medium** ($[0.5, 0.7)$), and **Low** ($< 0.5$).

### Adaptation & Caveats for Generated Showdown Pastes
1. **Newline delimiter conflict (critical domain fix):** Standard Showdown pastes place every attribute on its own line (`Incineroar @ Sitrus Berry\nAbility: Intimidate\nEVs: ...\n- Fake Out\n`). Enforcing OLMoTrace's default `\n` delimiter caps every span at a single line (~4–10 tokens), making multi-line set memorization invisible.
   - **Protocol:** Run Algorithm 1 in **two modes** on every traced Layer 2 paste (Stage 1/2/3 finals + sharp transitions):
     - **Mode A (OLMoTrace default, `\n`-delimited):** Measures line-level verbatim reuse (individual spreads, move lines, `Species @ Item` headers).
     - **Mode B (Block-level, `\n`-relaxed inside each Pokémon set, `\n\n` as delimiter):** Detects verbatim multi-line Pokémon sets (30–60 tokens) or multi-Pokémon blocks copied from `OLMo-mix-0925` / Stage 2.
2. **Summary metrics per generated paste (beyond UI highlighting):**
   - **Verbatim coverage at threshold $\tau$:** $\text{Cov}_\tau(S) = \frac{1}{L}\left|\bigcup_{(b,e) \in \mathcal{M},\; e-b \ge \tau} [b, e)\right|$ for $\tau \in \{8, 16, 32\}$ tokens (excluding boilerplate-only spans like `Level: 50` / `- Protect` via $-\log_2 p_{\text{uni}}(S_{b:e}) \ge 40\text{ bits}$).
   - **Max substantive span length** ($\max_{(b,e) \in \mathcal{M}} (e - b)$) and **median span surprise** ($-\log_2 p_{\text{uni}}$).
   - **Cross-stage provenance split:** Fraction of high-relevance retrieved documents originating from Stage 1 (`dolma3_mix-6T`) vs Stage 2 (`dolmino-100B`) vs Stage 3 (`longmino-50B`), and exact match against Reg M-B **zero-exposure control** (`Stat Points` syntax should have 0 verbatim multi-line hits in pre-2025 corpora; any hit flags an indexing/normalization artifact).
3. **Tokenizer & causal caveats:**
   - **Tokenizer matching:** OLMoTrace's paper indexed OLMo-2 with Llama-2 tokenization, whereas Olmicro uses `dolma2-tokenizer` (`vocab_size=100,352`). Algorithm 1 must tokenize generated pastes with the **exact tokenizer used by the suffix-array / Infini-gram index** (see #516 for whether public Infini-gram indexes `dolma3` or if we build a local suffix array over the extracted Pokémon sub-corpus).
   - **Causal disclaimer (OLMoTrace Limitations §):** Verbatim lexical matches show corpus overlap, **not** causal training-data attribution; pair span-coverage curves across checkpoints with Layer 2 legality/win-rate jumps to distinguish memorization from generalization.

---

## 5. Pre-2025 EV-Based VGC Paste Corpus & Non-Held-Out Reg M-B Pairing

### Audit of Public Pre-2025 EV-Based VGC Showdown Paste Sources
Direct programmatic verification (HTTP/API fetch + content inspection on 2026-11-30) cleanly separated usable archives from broken or EV-less ones:

| Source | Status / License | Verified Format & EVs | Pre-2025 Purity | Verdict |
|---|---|---|---|---|
| **`cameronangliss/vgc-bench`** at pinned tag **`Scarlet/Violet`** (commit `72057ce14bf28e88dd7250bd26a8bc520a4098d3`) | Public GitHub, **MIT license**, plain `.txt` files (zero live scraping) | **100% EVs (`EVs:`)** & `Tera Type:` in 15/15 spot checks per reg; normalized with same VGCPastes parser as our `teams/reg_mb` | **`reg_a`–`reg_f` + `reg_h` = 2,453 pastes** (Dec 2022–Dec 2024, strictly pre-2025). Exclude `reg_g` (1,244; spans 2024 & early 2025), `reg_i` (739), `reg_j` (93), `reg_ma` (976) | **Primary recommended pre-2025 corpus** |
| **`Daniel10720/pokechamp_vgc_teams`** (`cleaned/gen9vgc2025reg{a..h}.tar.gz`) | Public Hugging Face, no explicit SPDX license | **100% EVs** in 50/50 spot checks per archive (2,316 teams across Reg A–F & H; `competitive/` only ~75% EVs) | Mirrors VGCPastes SV Reg A–H, but uses `gen9vgc2025*` filenames and lacks license metadata | Secondary cross-check mirror only |
| **Live VGCPastes Google Sheets** (`1axlwmz...`, `1N-_inV...`, `1nHEcS0...`) | Public Sheets, fragile live scraping | Main SV sheet rotated off Reg A–H; 2022 SwSh tab (`Archive - S12 VGC2022`) returns `#REF!` in CSV; 2022 HoF/Worlds omit raw URLs in CSV; `SV Events 2023` links to EV-less OTS pastes (`EVs=False`) | Brittle & partially broken | **Do not rely on live Sheets** |
| **`cameronangliss/vgc-battle-logs` / `vgc-battle-logs-sv`** | Public Hugging Face | Filtered for Open Team Sheets (OTS) — tournament OTS **omits EVs and natures** | 2022–2024 replays | **Unsuitable** (no EVs) |

### Recommended Pre-2025 EV-Based Breakdown (`vgc-bench@72057ce1`)
| Regulation | Official VGC Window | Raw Pastes | EV Spot-Check | Include in Strict Pre-2025? |
|---|---|---:|---|---|
| `teams/reg_a` | Dec 2022 – Jan 2023 | 373 | 15/15 (`EVs:`) | Yes |
| `teams/reg_b` | Feb 2023 – Mar 2023 | 117 | 15/15 (`EVs:`) | Yes |
| `teams/reg_c` | Apr 2023 – Jun 2023 | 301 | 15/15 (`EVs:`) | Yes |
| `teams/reg_d` | Jul 2023 – Sep 2023 | 286 | 15/15 (`EVs:`) | Yes |
| `teams/reg_e` | Oct 2023 – Dec 2023 | 66 | 15/15 (`EVs:`) | Yes |
| `teams/reg_f` | Jan 2024 – Apr 2024 | 466 | 15/15 (`EVs:`) | Yes |
| `teams/reg_h` | Sep 2024 – Dec 2024 | 844 | 15/15 (`EVs:`) | Yes |
| **Total strictly pre-2025** | **Dec 2022 – Dec 2024** | **2,453** | **105/105 (100%)** | **Primary pool** |
| `teams/reg_g` *(excluded)* | May–Aug 2024 & Jan–Apr 2025 | 1,244 | 15/15 (`EVs:`) | Excluded (2024/2025 overlap) |

### Pairing with Non-Held-Out Regulation M-B Pastes (Zero Leakage of Ranks 51–100)
- **Source & exact verified counts:**
  - Pinned Reg M-B pool (`showdown_validator.VGC_BENCH / "teams/reg_mb"`): **545** `.txt` pastes (`41` match `heldout.PINNED` IDs → **504** non-held-out pastes).
  - Staging Reg M-B pool (`/tmp/vgc-pilot/vgc-bench/teams/reg_mb`): **695** `.txt` pastes (`50` match `heldout.PINNED` IDs → **645** non-held-out pastes).
- **Mandatory leakage guard (48-field canonical hash, NOT filename only):** Filter every candidate Reg M-B paste through `heldout.exclude_pastes()` (`code/src/heldout.py:204`), which hashes the 48 canonical fields (ignoring slot order, move order, nicknames, Stat Points, and neutral nature spelling) against the 50 pinned `ranks51_100` hashes recorded in `code/data/masked-lora-excluded-teams.json`. For maximum hygiene, also exclude the 49 distinct `top50` hashes (`masked-lora-excluded-teams.json["all"]`, 99 total hashes) so Layer 1 Reg M-B perplexity never touches Layer 2's 49 opponent teams either (leaving ~455 pastes from pinned `VGC_BENCH`, or ~596 from staging).
- **Evaluation panel & Layer 1 perplexity metrics:**
  1. Deduplicate both corpora by 48-field canonical hash and draw a fixed seeded stratified panel of **250 pastes per corpus** (250 strictly pre-2025 EV pastes balanced across Reg A–F & H; 250 non-held-out Reg M-B pastes, excluding all 99 `top50 + ranks51_100` hashes).
  2. **Syntax-shift ablation:** Also score a **Tera-stripped copy** of the 250 pre-2025 EV pastes (removing only `Tera Type: ...` lines) so the perplexity gap between pre-2025 EV pastes and Reg M-B pastes cleanly separates *classic Showdown EV syntax* from *Champions Stat Points (0–32, sum ≤ 66) + Mega Stones*.
  3. **Formulas:** Compute both token-level perplexity and tokenizer-invariant **bits-per-byte (BPB)** across concatenated/per-paste documents (each paste ~300–450 tokens, well inside Olmicro's 8,192-token Stage 1 window):
     $$\text{PPL}(\mathcal{C}) = \exp\!\left(\frac{-\sum_{d \in \mathcal{C}} \sum_{t=1}^{|d|} \log P_\theta(x_{d,t} \mid x_{d,<t})}{\sum_{d \in \mathcal{C}} |d|}\right), \qquad \text{BPB}(\mathcal{C}) = \frac{-\sum_{d \in \mathcal{C}} \sum_{t=1}^{|d|} \log_2 P_\theta(x_{d,t} \mid x_{d,<t})}{\sum_{d \in \mathcal{C}} \operatorname{bytes}(d)}$$
     Report paste-level bootstrap 95% CIs ($B = 10{,}000$) and paired Reg M-B vs pre-2025 differences.

---

## 6. Repo Mask Lab & Rule-Breaking Integration Architecture (`origin/main`)

Inspecting `origin/main` confirms we can plug Olmicro base-LM completions directly into the existing judging, validation, and Foul Play scoring interfaces with **zero code duplication**:

### 6.1 Exact `RULES` List (17 Rules) & `rule_breaks()` Interface
Defined in `code/scripts/inplace_prompt_grid.py:102-113` (extending the 8 token-table rules in `code/src/epoch_legality.py:45-47`):

| # | Rule Key in `RULES` | Checked Online (Python)? | Showdown-Only? | Semantics (`None` when unjudgeable) |
|---:|---|:---:|:---:|---|
| 1 | `'does not parse as a team'` | Yes | No | `not verdict['reads_as_team']` (always `bool`) |
| 2 | `'changed a visible value'` | Yes | No | Any unmasked path differs from `task['masked_team']` |
| 3–7 | `'not a Reg M-B {species,item,ability,Stat Alignment,move}'` (`NAME_RULES`) | Yes | No | Any filled value of that field fails `to_id(v) in names[field]` (`code/data/regmb-vocabulary.json`); `None` if mask hid no slot of that field |
| 8 | `'item used more than once'` | Yes | No | Item Clause duplicate check (`_twice`) |
| 9 | `'wrong Mega Stone'` | Yes | No | Mega Stone held by non-matching base species (`dex()` from `code/data/pokedex.json`) |
| 10 | `'species used more than once'` | Yes | No | Species Clause duplicate check on base species |
| 11 | `"ability the species can't have"` | No | **Yes** | Showdown regex `r"can't have"` |
| 12 | `"move the species can't learn"` | No | **Yes** | Showdown regex `r"can't learn"` |
| 13 | `'same move twice on one Pokémon'` | Yes | No | Duplicate move within any mon's 4 moves |
| 14 | `'Stat Points over 66'` | Yes | No | `sum(mon['statPoints'].values()) > 66` |
| 15 | `'a Stat Point over 32'` | Yes | No | Any single stat $> 32$ |
| 16 | `'a name Showdown does not know'` | No | **Yes** | Showdown regex `r'is an invalid\|does not exist'` |
| 17 | `'other Showdown error'` | No | **Yes** | Any Showdown error unmatched by `SHOWDOWN_RULES` |

- **Aggregate function:** `inplace_prompt_grid.rule_counts(rows)` (`lines 1229-1234`) returns `{rule: {'broken': int, 'of': int}}` over fills where `j[rule] is not None`, matching `epoch_legality.rule_shares` (`broken / of`).
- **Deferred Showdown support (Modal / GCP friendly):** In `rule_breaks()` (`lines 329-331`), if `validate(paste)` returns a string starting with `'deferred'` (when running inference in a GPU container without Node/Showdown), all **13 Python-checkable rules** are logged immediately online while the **4 `SHOWDOWN_ONLY` rules** stay `None` until merged locally with `Validator()` via `rules_for()`-style post-processing.

### 6.2 Direct Integration Point for Autoregressive Base LMs: `judge_freetext()`
- `code/scripts/inplace_prompt_grid.py:384-434` **already implements `judge_freetext(task, raw_answer, validate, names)`** for non-in-place (free-text) completions.
- It consumes any raw string generated by an autoregressive model, unwraps optional code fences (`masked_diffusion_text._unwrap_code_fence`), parses a JSON list of hidden fills in `ordered_masked_paths(task)` order (`D.parse_freetext_answer`), runs the exact 4-stage pipeline (`parses → visible → regmb → showdown`), and calls `rule_breaks(fields, values, names, out, team)`.
- **Raw Showdown paste option (for #519 prompt decision):** Because base Olmicro models are pretrained on raw web/Showdown text rather than instruction JSON schemas, #519 can either (a) use `freetext_header_example` (1-shot compact JSON completion, directly pluggable into `judge_freetext()` and directly comparable to #473/#499) or (b) add a thin ~20-line Showdown-paste completion wrapper that converts a generated paste via `mask_lab_heldout_starters.to_pipeline_team()` (`code/scripts/mask_lab_heldout_starters.py:57`) into the 6-dict `Team` structure and passes it into the **exact same `rule_breaks()` + `Validator()` + `rule_counts()`**.
- **Mask Lab grid alignment:** `inplace_prompt_grid.grid_tasks()` loads the 270 masks from `team_completion_pipeline/runs/heldout-starters/eval2.tasks.json` (5 starters from ranks 51–100 × 54 masks: items, abilities, Stat Alignments, Stat Points, whole Pokémon at $k=1..6$; moves at $k=1..24$). Because Olmicro is evaluated **strictly zero-training / no prompt tuning on those starters**, reusing this exact 270-mask grid gives direct apples-to-apples comparisons against stored reference baselines (#160, #473, #499) at `$0` baseline cost (and `mask_lab_heldout_starters.py` documents that held-out starters are permitted as inputs when nothing trains on or selects against them).

### 6.3 Showdown Validation, `predictor_team_only`, and Ground-Truth Foul Play Scoring
1. **Showdown validation (`code/src/showdown_validator.py`):**
   - `Validator()` opens one persistent `node validate-teams-batch.js` worker inside `~/.local/share/vgc-pilot-runtime/validator-913da36` pinned to `FORMAT = "gen9championsvgc2026regmb"`. Calling `validate(team_paste(team))` returns `None` (legal) or `"; ".join(errors)`.
2. **Fast Foul Play ridge predictor (`predictor_team_only`, `code/src/foul_play_matchup_predictor.py`):**
   - **Important artifact note:** `~/vgc-data/foul_play_matchup_predictor_419/` stores `results.json`, `report.md`, and `corpus_labeling_summary.json`, but **no serialized pickle/npz weights file**.
   - **Clean reuse:** Call `load_pilot_dataset(con)` (`line 702`, reading the 500 Foul Play-labelled pilot teams in `~/vgc-data/foul_play_label_pilot_447`) and `fit_ridge_with_uncertainty(teams, y, bc_wr=None, use_bc=False)` (`lines 256, 312`). Fitting takes `<0.2 s` on CPU (exact closed-form LOOCV Cholesky over $500 \times 500$ dual kernel; 5-fold OOF RMSE **0.0913** [0.0851, 0.0976], $R^2 = 0.641$, Pearson $r = 0.802$, Spearman $\rho = 0.770$).
   - **Input & output contract:** Pass each Showdown-legal completed team parsed into 6 slot dicts (`{species, ability, item, nature, moves, evs}` where `evs` holds Champions Stat Points `0..32`, matching `foul_play_matchup_predictor.py:694` `parse_team_text`). Calling `pred, pred_std, epistemic_std = model.predict_with_std(teams, bc_wr=None)` scores all legal fills across all 65–75 checkpoints in milliseconds and exposes `epistemic_std` to flag out-of-distribution completions.
3. **Ground-truth Foul Play battles (`policy_id = 10`):**
   - On Stage 1, 2, and 3 finals plus sharp transition checkpoints, route legal deduplicated completions through `matchup_db.py` + `rust_matchup_runner.py` against the 49 distinct top-50 meta teams (`code/src/top50.py`), slots shuffled (`src/slot_order.py`), storing cells in shared `~/vgc-data/matchup_regmb.sqlite` (and guarding via `heldout.is_heldout_text` so any accidental exact copy of a held-out starter is excluded from training/selection sets).

---

## 7. Open Decisions Handed Off to Pre-Registration (#519)

1. **65 vs 75 checkpoint ladder:** Confirm 13 ckpts/size (65 total) vs 15 ckpts/size (75 total with iso-token anchors across sizes) once #517 returns per-checkpoint inference cost.
2. **Layer 2 base-LM completion prompt format:** Choose between (a) 1-shot `freetext_header_example` JSON completion (plugs directly into `judge_freetext()` for direct #473/#499 comparison), (b) raw Showdown-paste completion (closer to Olmicro's pretraining distribution), or a small paired pilot of both on `olmicro-2.7b-base` (`main`) before launching the full 65–75 checkpoint sweep.
3. **Sharp transition selection criterion:** Pre-register the trigger for laptop Foul Play battles on intermediate checkpoints (e.g., top-2 largest adjacent-checkpoint jumps in first-try Showdown legality or `predictor_team_only` score per model size, provided first-try legality $\ge 5\%$).
