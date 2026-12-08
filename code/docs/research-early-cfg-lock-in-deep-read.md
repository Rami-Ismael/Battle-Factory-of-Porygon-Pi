# Why Early Static Classifier-Free Guidance Causes Irreversible Lock-In in Absorbing Masked Diffusion

**Scope:** Primary-source literature deep-read anchored directly in our `Pretrained Ettin 17M` fixed-width masked text diffusion sampler ([ettin_mdlm_sample.py](../scripts/ettin_mdlm_sample.py), `644`-token JSON canvas, `324` maskable value tokens, `1` token per pass, `324` passes; active `17M` Warmup–Stable–Decay (WSD) run uses all-global attention across all 7 layers).

**Bottom line first:** Our sampler's `apply_cfg_and_forbid_mask` plus fixed `1`-token-per-pass budget **already satisfies** Rojas et al.'s (ICLR 2026) column-normalization fix — so our `1–3 / 64` line-up collapse under static `guidance = 2.0` is **not** a missing-softmax bug. Instead, five converging primary sources show it is caused by three interacting mechanisms that fire during the first `~150` passes of a blank canvas:
1. **Early mode extinction** (He, Rojas & Tao, ICLR 2026; Jin, Shi & Gu, ICLR 2026): tilting $p_0(v \mid \text{ask})^g\,q_0(v)^{1-g}$ on a nearly blank canvas extinguishes overlapping staple Pokémon/items shared between average (`n/a`) and high-win-rate (`0.53`) teams, shoving all `64` seeds toward one dominant high-likelihood-ratio ridge.
2. **Confidence-order hijacking** (`conf = softmax(guided)[x0]` in `ettin_mdlm_sample.py:210`): scoring commit priority on the Classifier-Free Guidance (CFG)-sharpened logits guarantees that the exact win-rate-extreme tokens CFG amplified most get picked **first** across almost every seed.
3. **Irreversible absorbing lock-in** (Schiff et al., ICLR 2025; Rojas et al., ICLR 2026): absorbing Masked Diffusion Language Models (MDLMs) never edit an unmasked token (`valid_pick` monotonic carry-over), so early `[PAD]` length locks and anchor species/item commits permanently eliminate weaker valid archetypes — producing `100%` Showdown legality on `1–3 / 64` memorized/narrow line-ups while crushing global diversity.

**Actionable sampler prescription:** Keep CFG **off (`g = 1.0`)** during early blank-canvas passes (`u < u_start`, e.g. `u_start ∈ {0.25, 0.40, 0.50}`, covering early `[PAD]` length commits and initial archetype selection), turn CFG **on or ramp it smoothly** during middle-to-late content realization (`u ∈ [u_start, u_end]`), **shut CFG off** past the commitment horizon (`u_end ∈ {0.80, 0.90, 1.00}`, Zhou, Wang & Van de Cruys, Aug 2026), and **decouple confidence-order ranking** from the CFG-sharpened distribution (`conf` scored on unguided or un-tilted conditional logits).

---

## 1. Plain-English Intuition: Pass `0 → 50 → 150 → 324` on Our `644`-Token Pokémon JSON Canvas

Our fixed-width team template has **`644` tokens** total: `320` fixed JSON scaffold tokens (including the 15-token win-rate header `Target win rate vs top meta teams: 0.53.` vs. `Target win rate vs top meta teams: n/a.`) and **`324` maskable value slots** (`54` per Pokémon across 6 Pokémon: `species = 10`, `item = 6`, `ability = 5`, `nature = 3`, four `moves = 6` each, six `statPoints = 1` each). Across the training set, **`46.1%` (`~149`)** of those `324` maskable slots are trailing `[PAD]` tokens that mark where each variable-length name ends. Under our Stage 2 diagnostics on `Pretrained Ettin 17M`, tail `[PAD]` tokens commit much earlier than content tokens (mean normalized commit rank **`0.289`** for `[PAD]` vs. **`0.660`** for content tokens, with `0.0%` mid-slot `[PAD]`).

Watch what happens physically across `324` passes (`1` token committed per pass, monotonic carry-over) under **static `g = 2.0`** versus **band-pass / late-stage gated CFG (`g = 1.0` early, `g = 2.0` mid-to-late, `g = 1.0` post-commitment)**:

| Pass window (progress $u$, masked fraction $m$) | What the `644`-token canvas looks like | Under **Static `g = 2.0` CFG** (current sampler) | Under **Band-Pass / Late-Stage Gated CFG + Decoupled Confidence** |
| :--- | :--- | :--- | :--- |
| **Pass `0 → 50`**<br>($u: 0.00 \to 0.15$,<br>$m: 1.00 \to 0.85$) | Almost completely blank (`274–324` `[MASK]` tokens). The *only* difference between conditional (`0.53`) and unconditional (`n/a`) inputs is the 3-token ask span. | **Direction Shift + `[PAD]`/anchor hijack:** Every slot's marginal distribution is a wide mixture over dozens of `53%`-win-rate archetypes. Static `g = 2.0` divides `p_cond^2` by `p_uncond`, wiping out shared staple Pokémon/items (`p_cond ≈ p_uncond`) and spiking the handful of tokens and tail `[PAD]` lengths most skewed toward high win rate. Because `conf = softmax(guided)[x0]` ranks slots using those spiked logits, nearly all `64` seeds immediately lock in the **same** narrow token-length pattern and first anchor tokens. | **Free archetype exploration (`g = 1.0`):** Unguided/conditional sampling runs at `g = 1.0` (halving forward-pass compute). Tail `[PAD]` tokens still commit smoothly by natural certainty without win-rate-skewed length locking, and different random Gumbel seeds scatter freely across distinct valid archetypes. |
| **Pass `50 → 150`**<br>($u: 0.15 \to 0.46$,<br>$m: 0.85 \to 0.54$) | Remaining tail `[PAD]` slots finish committing (~149 total `[PAD]` tokens) alongside the first `~20–50` core content tokens (anchor species, key items, abilities). | **Mode Separation under inherited bias → irreversible lock-in:** Once passes `0 → 50` froze the first anchor species/item tokens and slot lengths, absorbing masked diffusion **cannot edit them back**. Every subsequent pass sees those locked anchors via all-global attention across all 7 layers, so weaker valid `53%` archetypes vanish completely. All `64` seeds funnel into **`1–3` hyper-safe line-ups** whose exact move/item/stat co-occurrences the model knows cold — driving Showdown legality toward **`100%`** at the cost of catastrophic line-up collapse. | **Mode separation first, then CFG engages (`u_start ∈ [0.25, 0.50]`):** By the time CFG turns on (or ramps up), each of the `64` seeds has already branched into its own species core and slot-length skeleton. Now the canvas has rich partial context, so conditional vs. unconditional logits disagree on **legal high-win-rate synergy** (matching items, complementary teammates, strong moves) rather than collapsing everyone onto one global favorite. Decoupled `conf` prevents CFG spikes from hijacking unmask order. |
| **Pass `150 → 260`**<br>($u: 0.46 \to 0.80$,<br>$m: 0.54 \to 0.20$) | Core species and slot lengths are mostly visible; remaining `~64–174` masked tokens are teammates, items, abilities, moves, and Stat Alignments. | **Over-sharpened completion:** Inside the already-collapsed `1–3` archetypes, continued `g = 2.0` contracts every remaining move and item choice toward a single modal build, killing even within-archetype variety. | **Active high-leverage steering window:** Guidance tilts each seed's *already-chosen archetype* toward higher win-rate realizations (cutting **ask-versus-got error** and lifting Foul Play win rate) while the visible teammates enforce Species Clause, Item Clause, and archetype coherence. |
| **Pass `260 → 324`**<br>($u: 0.80 \to 1.00$,<br>$m: 0.20 \to 0.00$) | Only `0–64` masked tokens remain (tail moves, final Stat Points, minor cleanup). The team's competitive identity and constraint satisfaction are already committed. | **Post-commitment concentration waste:** Running `g = 2.0` through pass `324` burns `2×` forward-pass compute (floating-point operations (FLOPs)) after structural commitment is already done, squeezing out legitimate move/EV micro-variations (Jin et al.'s Stage 3 Concentration) with negligible constraint gain. | **Post-commitment handoff (`u ≥ u_end`, `g = 1.0`):** Turning CFG off once the commitment horizon is crossed lets the base model finish the remaining moves and Stat Points cleanly — preserving fine-grained move/stat variety and cutting inference compute on the tail passes. |

**Why `100%` legality and `1–3 / 64` collapse happen together:** A single narrow archetype whose species, abilities, items, moves, and 66-point Stat Points budget appear densely together in the `214k` dataset is far easier for a `17M` model to complete without breaking a Regulation M-B rule than `64` diverse archetypes. Early static CFG acts like a funnel that throws away `61–63` out of `64` valid modes on passes `0 → 50`, leaving only the densest high-win-rate basin — which naturally scores near `100%` legality while looking "good" on guided legality alone (the exact reason our project selects checkpoints by **lowest unguided `illegal_share`**).

---

## 2. Paper-by-Paper Primary-Source Breakdown

| Paper | Exact Title & Venue | Core Mechanism Identified | Exact Formula / Theorem Highlight | Primary Actionable Implication for `Pretrained Ettin 17M` |
| :--- | :--- | :--- | :--- | :--- |
| **Rojas et al.** (`arXiv:2507.08965`) | *Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact* (**ICLR 2026 Poster**; Sony AI & Georgia Tech) | Unnormalized CTMC masked CFG inflates total jump rate by $\mathcal{Z}_w > 1$, causing premature early unmasking; even when normalized, high early CFG degrades quality while late/ramped CFG improves it. | Column-normalized rate $\overline{R}_{\mathrm{nor},t}^{(w)} \propto \operatorname{softmax}(w\log p_0 + (1-w)\log q_0)$; Table 2 schedules: `Right Interval` & `Ramp-Up` beat `Left Interval` & `Ramp-Down`. | Our sampler already column-normalizes (`softmax(guided)` + fixed `k = 1`/pass), ruling out the jump-rate bug; adopt late/ramped `u_start > 0`. |
| **He, Rojas & Tao** (`arXiv:2506.10971`) | *What Exactly Does Guidance Do in Masked Discrete Diffusion Models* (**ICLR 2026 Poster**; Georgia Tech) | Exact analytical guided CTMC dynamics in 1D & 2D: CFG suppresses overlapping/shared modes first, distorts 2D+ joint marginals/covariances, and drives TV decay **double-exponentially** in $w$. | $\mathcal{Z}^{z,w} = \sum_{x=1}^{N-1} p(x)^{-w} p(x\mid z)^{1+w}$; TV error scales with $\left(\frac{1-e^{-(T-t)}}{1-e^{-T}}\right)^{\mathcal{Z}^{z,w}} \sim e^{-c\,e^{\alpha w}}$. | Explains why `g = 2.0` (`w = 1.0`) aggressively kills staple Pokémon shared across win-rate bands and breaks multi-token joint distributions when applied to blank canvases. |
| **Schiff et al.** (`arXiv:2412.10193`) | *Simple Guidance Mechanisms for Discrete Diffusion Models* (**ICLR 2025**; Cornell & InstaDeep) | Derives Discrete Classifier-Free Guidance (D-CFG) via Bayes' rule; contrasts absorbing `MDLM` (permanent lock-in of early CFG errors) vs. Uniform Diffusion (`UDLM`, continuous token editing). | $\log p^\gamma(\mathbf{z}_s\mid y,\mathbf{z}_t) = \gamma\log p(\mathbf{z}_s\mid y,\mathbf{z}_t) + (1-\gamma)\log p(\mathbf{z}_s\mid \mathbf{z}_t) + c$; CIFAR-10 MDLM FID `33.75 → 15.56` ($\gamma=4$); genomic UDLM `0.94` F1 vs. AR `0.74`. | Absorbing `MDLM` cannot self-correct an early CFG commit; therefore preventing early over-commitment (`g = 1.0` early) is mandatory unless remasking is added. |
| **Jin, Shi & Gu** (`arXiv:2509.22007`) | *Stage-wise Dynamics of Classifier-Free Guidance in Diffusion Models* (**ICLR 2026 Poster**; Tsinghua Univ.) | Proves multimodal CFG unfolds in three stages: **Direction Shift** (early bias) → **Mode Separation** (inherited bias kills weak modes) → **Concentration** (late within-mode shrinkage). | Multimodal Gaussian-mixture trajectory analysis (`Section 3`, `Appendix C`); motivates time-varying schedule $w(t)$ (`github.com/sqt24/tvcfg`). | Directly maps onto our team-collapse timeline: early CFG bias destroys global line-up diversity during Mode Separation; late CFG shrinks local move/stat diversity. |
| **Zhou, Wang & Van de Cruys** (`arXiv:2608.08082`) | *Commitment Before Realization: When Classifier-Free Guidance Becomes Unnecessary in Masked Diffusion Language Models* (**arXiv Aug 2026**; KU Leuven & Ruhr Univ. Bochum) | Frames eventual constraint success as a base-model **committor martingale** $q_t(x)$; CFG stops helping once a prompt crosses its **commitment horizon** $a^*_\epsilon$, well before all tokens unmask. | $\left.\frac{\partial}{\partial w}\mathbb{E}^{K_{g,w}}[q^0_{t+1}\mid X_t]\right|_{w=0} = \operatorname{Cov}_{K^0_t}(\delta_t, q^0_{t+1})$. Non-inferior across 13 subtasks on LLaDA & Dream when shutting CFG off at $a^*_\epsilon$. | Supplies the **upper cutoff `u_end < 1.0`**: shut CFG off after species/archetype commitment to save `2×` FLOPs and avoid tail over-concentration. |

---

### 2.1 Rojas et al. (ICLR 2026, `arXiv:2507.08965`)

- **Exact citation:** Kevin Rojas, Ye He, Chieh-Hsin Lai, Yuhta Takida, Yuki Mitsufuji, and Molei Tao, *"Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact"* (also circulated in earlier drafts as *Theory-Informed Improvements to Classifier-Free Guidance for Discrete Diffusion Models*), **ICLR 2026 Poster** ([arXiv:2507.08965](https://arxiv.org/abs/2507.08965)). *(Note: the ticket shorthand "On the Role of Guidance in Masked Diffusion Models" refers to this exact paper.)*
- **Problem identified (Section 3.1 — Unintended Premature Unmasking):** In continuous-time Markov chain (CTMC) formulations of masked discrete diffusion (contrasting Nisonoff et al., 2024's rate-matrix interpolation against Schiff et al., 2025's transition-probability interpolation), standard unnormalized discrete CFG combines conditional and unconditional unmasking rates as $p_0(\hat{x}^i \mid x^{\text{UM}})^w q_0(\hat{x}^i \mid x^{\text{UM}})^{1-w}$ without dividing by the per-column partition function $\mathcal{Z}_w = \sum_{v \neq \text{[MASK]}} p_0(v)^w q_0(v)^{1-w}$. Because $\mathcal{Z}_w = \exp\big((w-1)D_w(p_0 \| q_0)\big) \ge 1$ whenever $w > 1$ (and grows large whenever conditional and unconditional predictions disagree), the **total exit rate out of `[MASK]`** gets inflated unpredictably, forcing tokens to **unmask far too rapidly early in generation** when inputs are heavily masked.
- **Proposed fix (Section 3.2 — Column Normalization, one-line change):** Normalize the rate matrix columns across the non-mask vocabulary via softmax so that guidance tilts *which* token is chosen without altering *how fast* tokens unmask:
  $$\overline{R}_{\mathrm{nor},t}^{(w)}(\hat{\mathbb{x}}, \mathbb{x}) = \frac{R_{t}(\mathbb{x}, \hat{\mathbb{x}})\,e^{-\overline{\sigma}_{t}}}{1-e^{-\overline{\sigma}_{t}}}\operatorname{softmax}\!\left(w\log p_{0}(\hat{\mathbb{x}}^{i}\mid\mathbb{x}^{\text{UM}}) + (1-w)\log q_{0}(\hat{\mathbb{x}}^{i}\mid\mathbb{x}^{\text{UM}})\right)$$
  *Plain English:* Keep the exact unguided clock $\frac{R_t e^{-\overline{\sigma}_t}}{1 - e^{-\overline{\sigma}_t}}$ controlling unmasking speed, and apply `softmax` over the CFG-tilted log-probabilities so the jump probabilities sum to `1`.
- **Guidance schedule analysis & empirical ablations (Sections 3.4 & 4.2, Table 2, Figures 8–9, Table 4):**
  - Rojas et al. evaluate four canonical time-dependent schedules $w(t)$ in Table 2 (with reverse-time diffusion running from heavily masked to clean data):
    - **Left Interval:** $w \cdot \mathbf{1}_{[0, l]}(t)$
    - **Right Interval:** $w \cdot \mathbf{1}_{[r, 1]}(t)$
    - **Ramp-Up:** $\min\!\left(w,\, w \cdot \frac{1 - t}{1 - r}\right)$ (gradually increasing guidance toward later, less-masked steps)
    - **Ramp-Down:** $\min\!\left(w,\, w \cdot \frac{t}{l}\right)$ (front-loading strong guidance on heavily masked steps and decaying later)
  - *Note on time-axis convention:* In Table 2 / Figure 8, **increasing schedules** (`Ramp-Up` and `Right Interval` — low/zero guidance when inputs are heavily masked, high guidance later as tokens unmask) are explicitly contrasted against **decreasing schedules** (`Left Interval` and `Ramp-Down` — heavy guidance early on heavily masked canvases). To prevent any $t=0$ vs. $t=1$ sign inversion in code, Section 3 below parameterizes every schedule strictly in terms of **decoding progress $u \in [0, 1]$** ($u = 0$ at pass `0` blank canvas, $u = 1$ at pass `324` completed canvas; equivalently remaining masked fraction $m = 1 - u$).
  - **Empirical findings:** On ImageNet-256 (50K FID, MaskGIT-style masked diffusion, Figure 8) and modern masked multimodal models **Meissonic** and **Show-o** evaluated on **GenEval** (Figure 9, Table 4):
    1. Column normalization stabilizes generation across higher guidance weights $w$, preventing structural collapse and lowering FID / raising GenEval prompt alignment.
    2. **Increasing / late-stage schedules** (`Ramp-Up`, late-window interval) consistently **improve sample quality (lower FID)**, whereas **front-loaded / decreasing schedules** (heavy guidance when heavily masked) **consistently degrade sample quality** — even after fixing the column-normalization bug.

---

### 2.2 He, Rojas & Tao (ICLR 2026, `arXiv:2506.10971`)

- **Exact citation:** Ye He, Kevin Rojas, and Molei Tao, *"What Exactly Does Guidance Do in Masked Discrete Diffusion Models"*, **ICLR 2026 Poster** ([arXiv:2506.10971](https://arxiv.org/abs/2506.10971)).
- **Setting:** Companion pure-theory paper to Rojas et al. (`2507.08965`). Assuming exact scores (zero score error) and continuous-time dynamics (zero discretization error), the authors derive **closed-form explicit solutions** for guided reverse dynamics in single-token ($D = 1$, Section 4.1, Theorem 4.1) and two-token ($D = 2$, Section 4.2, Theorem 4.2 & Proposition 4.4) masked discrete diffusion.
  - *Notation bridge:* He et al. parameterize excess guidance strength by $w \ge 0$, combining conditional probability $p(x \mid z)$ and unconditional probability $p(x)$ as $p(x \mid z)^{1+w} p(x)^{-w}$. In our `ettin_mdlm_sample.py`, `guidance` $g$ equals $1 + w$ (so our `g = 2.0` corresponds to $w = 1.0$).
- **Key Mechanism 1 — Double-Exponential Total Variation Sharpening (Theorem 4.1 & Proposition 4.4):**
  - Define the tilted partition constant
    $$\mathcal{Z}^{z,w} = \sum_{x=1}^{N-1} p(x)^{-w}\, p(x \mid z)^{1+w} = \sum_{x=1}^{N-1} p(x \mid z)\left(\frac{p(x \mid z)}{p(x)}\right)^{w}$$
  - Along the guided reverse trajectory from time $0$ to $T$, the Total Variation (TV) distance between the intermediate distribution $q_t^{z,w}$ and the terminal guided distribution $p^{z,w}$ decays with a factor governed by
    $$\left(\frac{1 - e^{-(T - t)}}{1 - e^{-T}}\right)^{\mathcal{Z}^{z,w}}$$
  - *Plain English:* As $w$ grows, $\mathcal{Z}^{z,w}$ is dominated by the single largest likelihood ratio $R_{\max} = \max_x \frac{p(x \mid z)}{p(x)} > 1$, so $\mathcal{Z}^{z,w}$ grows **exponentially** in $w$: $\mathcal{Z}^{z,w} \sim \exp(w \log R_{\max})$. Raising a number strictly less than $1$ to an exponentially growing power produces a **double-exponential** collapse rate ($\sim \exp(-c \cdot e^{\alpha w})$) in both 1D and 2D! That explains why raising `guidance` even modestly (`1.0 → 2.0 → 3.0`) causes an abrupt, cliff-like trajectory sharpening and severe stiffness/instability rather than a gentle linear dial.
- **Key Mechanism 2 — Why Overlapping Modes Are Extinguished First:**
  - Suppose the data distribution is a mixture over classes (in our project: teams across all win-rate bands). Every token or archetype $x$ that appears frequently in *both* the target win-rate band (`ask = 0.53`) and the broader dataset (`ask = n/a`) sits in an **overlapping region** where $p(x \mid z) / p(x) \approx 1$. By contrast, a token concentrated exclusively in the narrow `0.53` band has $p(x \mid z) / p(x) \gg 1$.
  - Because CFG multiplies each token's mass by $(p(x \mid z) / p(x))^w$, it **selectively amplifies class-exclusive extremes and suppresses overlapping valid modes first**. On our VGC teams, versatile staple Pokémon/items (e.g., universally good support staples that appear on both `45%` and `55%` win-rate teams) are treated as "overlap" and suppressed relative to narrow win-rate-specific outliers — hollowing out the valid archetype space before a team is even formed.
- **Key Mechanism 3 — Failure of Exact Tilting in Multi-Token (`D ≥ 2`) Spaces (Theorem 4.2):**
  - In **1D ($D = 1$)**, CFG matches the exact tilted distribution $p^{z,w}(x) \propto p(x \mid z)^{1+w} p(x)^{-w}$.
  - In **2D ($D = 2$) and higher dimensions** (like our `324`-slot Pokémon team), **exact tilted distribution matching breaks down**: coordinate-wise guided transition rates introduce marginal-probability distortion factors (boundary/marginal ratios across coordinates) and alter the **joint covariance structure** of generated samples. Applying strong guidance while `300+` interdependent slots are still masked forces each slot to tilt its *marginal* independently without conditioning on correlated teammates, compounding multi-token mismatch.

---

### 2.3 Schiff et al. (ICLR 2025, `arXiv:2412.10193`)

- **Exact citation:** Yair Schiff, Subham Sekhar Sahoo, Hao Phung, Guanghan Wang, Sam Boshar, Hugo Dalla-Torre, Bernardo P. de Almeida, Alexander M. Rush, Thomas Pierrot, and Volodymyr Kuleshov, *"Simple Guidance Mechanisms for Discrete Diffusion Models"*, **ICLR 2025** ([arXiv:2412.10193](https://arxiv.org/abs/2412.10193)).
- **Discrete Classifier-Free Guidance (D-CFG) Derivation:** Applying Bayes' rule directly to discrete categorical reverse transitions $\mathbf{z}_s$ given conditioning $y$ and noisy sequence $\mathbf{z}_t$ yields
  $$\log p^{\gamma}(\mathbf{z}_s \mid y, \mathbf{z}_t) = \gamma \log p(\mathbf{z}_s \mid y, \mathbf{z}_t) + (1 - \gamma)\log p(\mathbf{z}_s \mid \mathbf{z}_t) + c$$
  where $\gamma$ is the guidance weight (our `guidance = g`) and $c$ is the log-normalizer. *(This is the exact log-space tilting formula implemented in our `apply_cfg_and_forbid_mask`.)*
- **Core Architectural Contrast — Absorbing (`MDLM`) Lock-In vs. Uniform (`UDLM`) Self-Correction:**
  - In **absorbing masked diffusion (`MDLM`)**, the forward process only transitions tokens into `[MASK]`, so the reverse process strictly enforces **monotonic carry-over**: once a `[MASK]` slot commits to a token, **that token can never be edited again** in later passes. If strong early D-CFG commits a bad, conflicting, or mode-collapsed token (or commits multiple conflicting slots in parallel under fewer steps $T$), the error is **permanently locked in**.
  - In **Uniform Noise Diffusion (`UDLM`)** (equipped with Schiff et al.'s tighter continuous-time Evidence Lower Bound (ELBO)), every non-masked token remains editable at every step, allowing iterative revision as global context clarifies.
- **Empirical D-CFG Ablation Takeaways:**
  - **Discretized CIFAR-10:** D-CFG ($\gamma = 4$) substantially improves both models, with MDLM moving from FID `33.75` / IS `6.74` (unguided) to **FID `15.56` / IS `9.02`**, and UDLM moving from FID `33.65` / IS `6.86` to FID `23.21` / IS `8.66` (vs. D3PM-Absorb `41.28` / `6.26`).
  - **Genomic sequences:** At high guidance ($\gamma = 3$), UDLM + D-CFG achieves **`0.94` F1**, whereas autoregressive baselines collapse to `0.74` F1.
  - **Small molecules (QM9 SMILES — QED & ring count) and few-step sampling:** Under aggressive guidance $\gamma$ or fast/few-step sampling, UDLM preserves chemical validity and steers property maximization far better than absorbing MDLM, because MDLM permanently freezes early CFG mistakes into syntactically or structurally broken molecules.
- **Direct Takeaway for Our Stack:** Per owner decision, our research stays on the **standard BPE absorbing masked diffusion stack** (`Pretrained Ettin 17M` / `68M` / `150M`, `50,280`-token vocabulary — where uniform noise historically struggles with large vocabularies). Schiff et al.'s lock-in mechanism therefore tells us directly: because our absorbing sampler **cannot undo passes `0 → 50`**, we must **prevent CFG from misfiring during passes `0 → 50`** via delayed/ramped CFG scheduling (and only consider inference-time remasking like ReMDM later if scheduling + decoupled confidence still leaves unrecovered conflicts).

---

### 2.4 Jin, Shi & Gu (ICLR 2026, `arXiv:2509.22007`)

- **Exact citation:** Cheng Jin, Qitan Shi, and Yuantao Gu, *"Stage-wise Dynamics of Classifier-Free Guidance in Diffusion Models"*, **ICLR 2026 Poster** ([arXiv:2509.22007](https://arxiv.org/abs/2509.22007); official code: `github.com/sqt24/tvcfg`).
- **Theoretical Setup:** Prior CFG theory mostly analyzed unimodal (single-Gaussian) class conditionals, which cannot even represent **mode collapse**. Jin et al. analyze **multimodal conditional distributions** (Gaussian mixtures, Section 3 & Appendix C) — the exact structure of our VGC problem, where a single win-rate ask (`0.53`) contains *many* distinct competitive Pokémon archetypes!
- **The Three-Stage CFG Collapse Timeline:**
  1. **Stage 1 — Direction Shift (Early / High-Noise Regime):** Guidance accelerates drift toward the global class-weighted mean, inducing **initialization bias** and premature norm growth before individual modes have separated.
  2. **Stage 2 — Mode Separation (Intermediate Regime):** Local CFG dynamics across competing modes become largely neutral — *crucially, Stage 2 itself is not what kills diversity!* Instead, the **initialization bias inherited from Stage 1** pushes almost all trajectories onto the dominant side of the separating boundaries, **permanently suppressing weaker valid modes** and collapsing **global diversity** (Recall / distinct archetypes).
  3. **Stage 3 — Concentration (Late / Low-Noise Regime):** Once trajectories sit inside individual modes, guidance amplifies **within-mode contraction**, tightening samples toward each mode's center and reducing **fine-grained local variability**.
- **Empirical & Schedule Takeaway:** Constant strong CFG conflates three conflicting regimes — using high guidance during Stage 1 destroys global diversity while high guidance at the very end of Stage 3 crushes local variation. Replacing constant CFG with a **time-varying guidance schedule $w(t)$** (suppressing guidance during early Direction Shift, focusing guidance after mode separation, and moderating late concentration) improves the quality–diversity frontier (FID, Precision, and Recall jointly).
- **Why this hits absorbing masked diffusion even harder:** In continuous diffusion, a trajectory biased in Stage 1 can at least partially curve back if guidance drops in Stage 2. In our absorbing BPE MDLM, Stage 1 commits discrete tokens permanently — turning continuous initialization bias into **hard, irreversible discrete lock-in**.

---

### 2.5 Zhou, Wang & Van de Cruys (Aug 2026, `arXiv:2608.08082`)

- **Exact citation:** Fan Zhou, Weitian Wang, and Tim Van de Cruys, *"Commitment Before Realization: When Classifier-Free Guidance Becomes Unnecessary in Masked Diffusion Language Models"*, **arXiv preprint, August 8, 2026** ([arXiv:2608.08082](https://arxiv.org/abs/2608.08082); KU Leuven & Ruhr University Bochum).
- **Theoretical Framework (Transition-Path Theory for Masked Diffusion):**
  - **Committor Martingale:** For a target constraint $S(Y) \in \{0, 1\}$, define the **committor** $q_t(x) = \mathbb{P}(S(Y) = 1 \mid X_t = x)$ as the probability that continuing from partial canvas $X_t = x$ under the **unguided base model** $K^0$ eventually satisfies $S$. Under base-only decoding, $q_t^0(X_t)$ is a **martingale** (zero expected drift per step).
  - **First-Order Linear-Response Covariance Law:** Expanding the guided transition kernel $K_{g,w}$ around $w = 0$ (unguided), the per-step marginal gain in eventual constraint satisfaction from applying CFG equals the **covariance** between the guidance logit direction $\delta_t$ and the successor committor $q^0_{t+1}$:
    $$\frac{\partial}{\partial w}\,\mathbb{E}^{K_{g,w}}\!\left[q^0_{t+1}(X_{t+1}) \mid X_t = x\right]\Big|_{w=0} = \operatorname{Cov}_{K^0_t(\cdot \mid x)}\!\left(\delta_t,\; q^0_{t+1}\right)$$
  - *Plain English:* CFG only moves the needle on passes where (a) the base model's next-step outcomes still have meaningful spread in eventual success ($\operatorname{Var}(q^0_{t+1}) > 0$) **and** (b) the guidance vector $\delta_t$ points toward the higher-success continuations. Once the partial canvas has already committed to a constraint-satisfying path ($q^0_{t+1} \approx 1$ across plausible next tokens), that covariance vanishes — so keeping CFG turned on gives **zero** additional constraint benefit while doubling compute and over-contracting local token choices.
  - **Commitment Horizon ($a^*_\epsilon$):** Defined as the earliest decoding step from which switching all remaining passes to **base-only continuation (`g = 1.0`)** reduces final constraint satisfaction by at most a tolerance $\epsilon$.
  - **Instance Taxonomy & Failure Modes:** Separates prompts into **born-in** (succeed without CFG), **needs-CFG** (require CFG to cross commitment), and **hopeless** (never satisfy constraints), and distinguishes two failure modes: **hopelessness** (trajectory never commits) vs. **collapse** (trajectory commits early, then loses constraint satisfaction later).
- **Empirical Findings:** Evaluated across **13 constrained-generation subtasks** (CommonGen, IFEval, COLLIE, and a Constraint-Controlled Generation suite) on **LLaDA-Instruct** and **Dream-7B**:
  - Structural constraint **commitment happens well before token-level realization completes** (while a large fraction of tokens remain masked).
  - Switching off CFG at each prompt's cross-fitted commitment horizon $a^*_\epsilon$ is **non-inferior** to running full CFG to the final token, cutting guidance FLOPs and unlocking wider parallel decoding after handoff.
- **How Paper 5 Completes Papers 1–4:** Rojas et al. (`2507.08965`) and Jin et al. (`2509.22007`) establish the **lower cutoff (`u_start > 0`)** — do *not* run CFG on a blank canvas. Zhou et al. (`2608.08082`) and Jin et al. Stage 3 establish the **upper cutoff (`u_end < 1`)** — do *not* keep CFG running after structural commitment has already locked in. Together, they define a **band-pass guidance window `[u_start, u_end]`** (matching Kynkäänniemi et al., NeurIPS 2024's continuous guidance-interval insight, now grounded specifically for absorbing masked text diffusion).

---

## 3. Implementation-Ready Recipes for `code/scripts/ettin_mdlm_sample.py`

### 3.1 Column/Softmax Normalization Audit of `apply_cfg_and_forbid_mask`

Let's audit lines `66–82` and `191–226` of [ettin_mdlm_sample.py](../scripts/ettin_mdlm_sample.py) against Rojas et al.'s (ICLR 2026) Section 3.2 column-normalization equation:

```python
# code/scripts/ettin_mdlm_sample.py:74-82
log_p_cond = F.log_softmax(logits_cond.float(), dim=-1)
if logits_uncond is not None and guidance != 1.0:
    log_p_uncond = F.log_softmax(logits_uncond.float(), dim=-1)
    guided = log_p_uncond + float(guidance) * (log_p_cond - log_p_uncond)
else:
    guided = log_p_cond
guided = guided.clone()
guided[..., mask_id] = -math.inf
return guided
```

**Algebraic check:** Let $\ell_c, \ell_u$ be raw float32 logits with full-vocabulary log-partition functions $\log Z_c, \log Z_u$. For every non-mask token $v \neq \text{[MASK]}$:
$$\text{guided}[v] = g\,\ell_c[v] + (1 - g)\,\ell_u[v] - \underbrace{\big(g\log Z_c + (1 - g)\log Z_u\big)}_{\text{constant in } v}$$
When `sample_ettin_mdlm` subsequently calls:
1. `x0 = _gumbel_argmax_per_row(guided, temperature, row_seeds, step_idx)` — Gumbel-max is exact-shift-invariant over $v \neq \text{[MASK]}$, so at `temperature = 1.0` it draws strictly from $\operatorname{softmax}_{v \neq \text{[MASK]}}(\text{guided})[v] = \frac{p_0(v)^g q_0(v)^{1-g}}{\sum_{v' \neq \text{[MASK]}} p_0(v')^g q_0(v')^{1-g}}$.
2. `conf = torch.softmax(guided, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)` — likewise strictly normalized over $v \neq \text{[MASK]}$.
3. `plan = memory_bench.schedule(max_masked, n_steps)` — commits a fixed `k = 1` token per pass (`n_steps = 324`), so the total unmasking rate per pass is hard-clamped to `1/324` independent of $\mathcal{Z}_g = \sum_v p_0(v)^g q_0(v)^{1-g}$.

**Verdict:** `apply_cfg_and_forbid_mask` + fixed-`k` unmasking is **already algebraically equivalent to Rojas et al.'s column-normalized jump distribution** (with zero NaN risk from forbidding `mask_id` after subtraction). **No normalization bug exists in `apply_cfg_and_forbid_mask`.** The remaining lock-in fixes live in (1) **the per-step guidance schedule $g(u)$** and (2) **decoupling `conf` from `guided`**.

---

### 3.2 Exact Schedule Equations & Cutoffs for `324` Passes (`644`-Token Padded JSON Canvas)

Define unambiguous, orientation-proof progress coordinates at pass `step_idx` $\in \{0, \dots, S-1\}$ ($S = \text{n\_steps} = 324$):
- **Decoding progress fraction:** $u = \frac{\text{step\_idx}}{\max(1, S - 1)} \in [0, 1]$ ($u = 0$ on blank canvas at pass `0`; $u = 1$ on final pass `323`).
- **Remaining masked fraction:** $m = 1 - u \approx \frac{\text{rem\_masked}}{324} \in [0, 1]$ ($m = 1.0$ at pass `0`; $m \to 0$ at pass `323`).

*(Note on `46.1%` `[PAD]` padding: because tail `[PAD]` tokens commit early at mean rank `0.289` vs. `0.660` for content tokens, `u = 0.25` skips the first `~81` `[PAD]`/extreme-anchor passes, while `u = 0.45–0.50` lets both the `[PAD]` length skeleton and initial archetype-selecting content tokens commit unguided before CFG engages.)*

Let $g_{\max}$ be the peak guidance weight (e.g., `2.0`, or `1.5` as a milder control). Three clean schedule families cover all five papers:

1. **Step Band-Pass Interval (Rojas et al. late-stage + Zhou et al. post-commitment shutoff):**
   $$g_{\text{interval}}(u) = \begin{cases} g_{\max} & \text{if } u_{\text{start}} \le u \le u_{\text{end}} \\ 1.0 & \text{otherwise} \end{cases}$$
   - Setting $u_{\text{end}} = 1.0$ recovers Rojas et al.'s pure **late-stage interval**.
   - Setting $u_{\text{end}} \in [0.80, 0.90]$ adds Zhou et al.'s **post-commitment shutoff** (passes `260–292` onward run unguided).

2. **Linear Ramp-Up + Optional Post-Commitment Shutoff (Rojas et al. Table 2 `Ramp-Up` + Jin et al. smooth Stage 1→2 transition):**
   $$g_{\text{ramp}}(u) = \begin{cases} 1.0 & \text{if } u < u_{\text{start}} \text{ or } u > u_{\text{end}} \\ 1.0 + (g_{\max} - 1.0)\,\min\!\left(1,\; \frac{u - u_{\text{start}}}{u_{\text{peak}} - u_{\text{start}}}\right) & \text{if } u_{\text{start}} \le u \le u_{\text{end}} \end{cases}$$
   with $0 \le u_{\text{start}} < u_{\text{peak}} \le u_{\text{end}} \le 1.0$ (e.g., $u_{\text{start}} = 0.20$, $u_{\text{peak}} = 0.55$, $u_{\text{end}} = 0.85$ — zero CFG during early Direction Shift, smooth linear ramp through Mode Separation, full $g_{\max}$ across content realization, and base-only handoff for the final 15% of tokens).

3. **Cosine Bell / Tapered Band-Pass (Jin et al. Stage 1→2→3 smooth profile):**
   $$g_{\text{bell}}(u) = \begin{cases} 1.0 + (g_{\max} - 1.0)\,\sin^2\!\left(\pi\,\frac{u - u_{\text{start}}}{u_{\text{end}} - u_{\text{start}}}\right) & \text{if } u_{\text{start}} \le u \le u_{\text{end}} \\ 1.0 & \text{otherwise} \end{cases}$$
   Smoothly ramps up out of Direction Shift, peaks in the middle-to-late synergy window, and tapers back to `1.0` approaching the commitment horizon with no step discontinuity.

**Recommended concrete cutoffs on our `324`-pass canvas (`1` token/pass):**

| Cutoff regime | Progress window $[u_{\text{start}}, u_{\text{end}}]$ | Remaining masked window $[m_{\text{start}}, m_{\text{end}}]$ | Exact pass indices (`324` passes) | Forward-pass compute vs. static `g = 2.0` |
| :--- | :---: | :---: | :---: | :---: |
| **Skip early Direction Shift** (Rojas conservative) | `[0.25, 1.00]` | `[0.75, 0.00]` | `81 → 323` | `87.5%` (saves `81` uncond passes) |
| **Post-`[PAD]`-skeleton late window** (canvas-matched) | `[0.45, 1.00]` | `[0.55, 0.00]` | `146 → 323` | `77.5%` (saves `146` uncond passes) |
| **Band-pass middle-to-late window** (Rojas + Jin + Zhou) | `[0.30, 0.85]` | `[0.70, 0.15]` | `97 → 275` | **`77.5%`** (saves `146` uncond passes) |
| **Late-core band-pass** (post-`[PAD]` + post-commitment shutoff) | `[0.45, 0.85]` | `[0.55, 0.15]` | `146 → 275` | **`70.0%`** (saves `195` uncond passes) |

**Exact compute optimization in `_step_guided_logits` (`ettin_mdlm_sample.py:91-113`):** Whenever the active pass's scheduled `g_step == 1.0`, pass `x_uncond = None` to `_step_guided_logits` (taking the `else` branch at line `109`). This runs **only the conditional forward pass** (half the batch size, half the FLOPs and activation memory) while keeping `x_uncond[:, slot_idx] = updated` synchronized in memory for when `g_step > 1.0` activates! *(Tiny bug-prevention check: always update `x_uncond[:, slot_idx] = updated` on every step whenever `x_uncond is not None`, even on passes where `g_step == 1.0`, so the unconditional canvas never goes stale before `u_start`!)*

---

### 3.3 Confidence-Order Decoupling Interaction (`ettin_mdlm_sample.py:206-214`)

Look closely at lines `206–214` of [ettin_mdlm_sample.py](../scripts/ettin_mdlm_sample.py):
```python
x0 = _gumbel_argmax_per_row(guided, float(temperature), row_seeds, step_idx)
conf = torch.softmax(guided, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
conf = torch.where(still_masked, conf, torch.full_like(conf, -math.inf))
chosen = conf.topk(k_eff, dim=1).indices
```
Even with a late-stage schedule, scoring `conf` on `guided` lets CFG **hijack commit order**: any slot where `log_p_cond - log_p_uncond` spikes gets pushed toward `conf → 1.0`, causing CFG-skewed tokens (or low-`p_uncond` CFG artifacts) to jump the queue ahead of naturally certain structural slots.

**Two clean, zero-extra-forward-pass decoupling modes** (since `logits_cond` and `logits_uncond` are already computed inside `_step_guided_logits`):

1. **Conditional-un-tilted confidence (`conf_source = "cond"` — recommended primary):**
   Compute `log_p_cond_nomask` (mask token forbidden) and score
   $$\text{conf}[b, s] = \operatorname{softmax}(\text{log\_p\_cond\_nomask})[b, s, x_0[b, s]]$$
   *Why this works so well:*
   - It uses the exact `x0` proposed by the guided distribution, **evaluated under the un-tilted conditional model**.
   - If CFG steers a slot toward a genuinely plausible high-win-rate token, `p_cond(x0)` is high and the slot commits normally.
   - If CFG creates an **off-manifold ratio artifact** (a token with tiny `p_cond` that only won because `p_uncond` was even tinier!), `p_cond(x0)` is **low** — automatically **deferring CFG hallucinations** instead of locking them in first!
   - Outside the CFG window (`g_step == 1.0`), `guided == log_p_cond_nomask`, so behavior is 100% continuous with zero discontinuity at `u_start` and `u_end`.
2. **Unguided confidence (`conf_source = "uncond"` — stricter order control):**
   Score $\text{conf}[b, s] = \operatorname{softmax}(\text{log\_p\_uncond\_nomask})[b, s, x_0[b, s]]$ (or $\max_v \operatorname{softmax}(\text{log\_p\_uncond\_nomask})[b, s, v]$) so unmask order is strictly invariant to the win-rate ask. *(Requires running the unconditional branch whenever `conf_source == "uncond"`, so it does not save FLOPs at `g == 1.0`; `conf_source = "cond"` gives almost all of the anti-hijacking protection for free and preserves the `g == 1.0` 2× speedup.)*

---

### 3.4 Ready-to-Grill Candidate Arm Matrix (Inference-Only Sweep on Fixed `Pretrained Ettin 17M` WSD Checkpoint)

Named following `.claude/skills/name-experiments/SKILL.md` (difference first; shared settings in caption).

**Shared by all arms:** Fixed `Pretrained Ettin 17M` all-global-attention WSD checkpoint; `644`-token JSON canvas (`324` maskable slots); `324` passes (`1` token/pass); `temperature = 1.0`; `[MASK]` forbidden post-CFG; table-free confidence-order decoding with Showdown validator rejection only; paired common random numbers (`row_seeds`); evaluated on **distinct line-ups (`n = 64`)**, **effective species**, **first-try legality**, **ask-versus-got error** across the 8 Foul Play asks, and **high-ask Foul Play win rate**.

| Reader name | Code ID | Schedule $g(u)$ | Peak $g_{\max}$ | Confidence source | Mechanism tested |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **No guidance** (control) | `cfg_none` | Constant `1.0` | `1.0` | Conditional (`g = 1.0`) | Maximum diversity / unguided legality floor |
| **Guided-confidence static 2.0** (current baseline) | `cfg_static_2p0_coupled` | Constant `2.0` (`[0.00, 1.00]`) | `2.0` | Guided (`softmax(guided)`) | Reproduces `1–3 / 64` lock-in collapse |
| **Conditional-confidence static 2.0** | `cfg_static_2p0_conf_cond` | Constant `2.0` (`[0.00, 1.00]`) | `2.0` | Conditional (`softmax(log_p_cond)`) | Isolates confidence-order hijacking alone |
| **Mild static 1.4, conditional confidence** | `cfg_static_1p4_conf_cond` | Constant `1.4` (`[0.00, 1.00]`) | `1.4` | Conditional | Tests He et al.'s double-exponential sensitivity ($w = 0.4$ vs. $1.0$) |
| **Late-window `[0.30, 1.00]`, conditional confidence** | `cfg_late_30_100_conf_cond` | Step `[0.30, 1.00]` (`passes 97–323`) | `2.0` | Conditional | Rojas et al. late-stage guidance (skip early Direction Shift) |
| **Post-pad `[0.45, 1.00]`, conditional confidence** | `cfg_late_45_100_conf_cond` | Step `[0.45, 1.00]` (`passes 146–323`) | `2.0` | Conditional | Lets `[PAD]` lengths + initial species core settle unguided |
| **Band-pass `[0.30, 0.85]`, conditional confidence** | `cfg_band_30_85_conf_cond` | Step `[0.30, 0.85]` (`passes 97–275`) | `2.0` | Conditional | Rojas/Jin early skip + Zhou post-commitment shutoff |
| **Ramp-up `[0.20→0.55, 0.85]`, conditional confidence** | `cfg_ramp_20_55_85_conf_cond` | Linear ramp `0.20→0.55`, off `>0.85` | `2.0` | Conditional | Rojas Table 2 `Ramp-Up` + Jin smooth transition + Zhou shutoff |

**Recommended pre-registration falsification check:** Log per-pass entropy, `[PAD]` vs. content commit rank, and pairwise Jaccard overlap across the `64` seeds at passes `50`, `100`, `150`, `250`, and `324`. If early lock-in is the true mechanism, static `g = 2.0` will show sharp seed-to-seed convergence by **pass `50–100`**, whereas `[0.30, 0.85]` / `[0.45, 1.00]` + conditional confidence will keep seed divergence high through pass `150` while still lowering **ask-versus-got error** below `No guidance`.

---

## 4. Mandatory 4-Point Currency Check (as of December 2026)

| Paper | (1) Superseded? | (2) Cited by whom (independent groups)? | (3) Reception: positive or negative? | (4) Continued or pivoted? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Rojas et al.** (`arXiv:2507.08965`, ICLR 2026) | **No.** Current state-of-the-art reference on masked diffusion CFG rate normalization and late-stage scheduling. | Cited independently by Zhou, Wang & Van de Cruys (`arXiv:2608.08082`, KU Leuven / Ruhr Univ. Bochum), *Adaptive Guidance for Retrieval-Augmented Masked Diffusion Models* (ACL Anthology), and *MDNS: Masked Diffusion Neural Sampler via Stochastic Optimal Control* (NeurIPS). | **Positive.** Widely credited for diagnosing premature unmasking and grounding late-stage discrete CFG schedules; Zhou et al. (`2608.08082`) add the complementary upper cutoff rather than refuting it. | **Continued.** Same Sony AI / Georgia Tech authors paired it with `2506.10971` (ICLR 2026) and extended into RL/reasoning for diffusion LMs (*Group Diffusion Policy Optimization*, Rojas et al., ICLR). |
| **2. He, Rojas & Tao** (`arXiv:2506.10971`, ICLR 2026) | **No.** Remains the primary exact analytical derivation of guided CTMC dynamics in masked discrete diffusion (1D & 2D). | Paired directly with `2507.08965` and cited across 2026 discrete diffusion guidance theory & sampler papers referencing the Rojas/He/Tao framework. | **Positive.** Accepted at ICLR 2026; valued for proving double-exponential TV scaling and multi-dimensional tilted-distribution breakdown cleanly without heuristic approximations. | **Continued.** Directly operationalized by the same group into `2507.08965`'s one-line column normalization and schedule ablations. |
| **3. Schiff et al.** (`arXiv:2412.10193`, ICLR 2025) | **Partially complemented, not invalidated.** D-CFG remains the standard discrete CFG baseline; on token revisability, inference-time remasking (**ReMDM**, Wang et al., NeurIPS 2025) offers revisability *within* absorbing MDLM without retraining a uniform-noise model, and Rojas et al. (`2507.08965`) refined CTMC normalization. | **188 Google Scholar citations** across independent groups: Sony AI / Georgia Tech (`2507.08965`), protein/genomic diffusion groups, and discrete diffusion LLM teams. | **Strongly positive** on D-CFG and the absorbing-vs-uniform lock-in diagnosis; **nuanced** on UDLM (UDLM excels on small-vocab scientific sequences like DNA/SMILES, while large-vocab BPE text diffusion stays on absorbing MDLM + scheduling/remasking). | **Continued.** The same Cornell/Kuleshov group continued directly into inference-time remasking (**ReMDM**, NeurIPS 2025) and scalable discrete diffusion language models. |
| **4. Jin, Shi & Gu** (`arXiv:2509.22007`, ICLR 2026) | **No.** Newly accepted ICLR 2026 theory of multimodal CFG diversity collapse (extends Kynkäänniemi et al., NeurIPS 2024 with rigorous three-stage proofs). | Recently published (ICLR 2026); cited by 2026 follow-up preprints on dynamic, magnitude-aware, and training-free guidance schedules; public reference code at `github.com/sqt24/tvcfg`. | **Positive.** Cleanly resolves why early CFG destroys global diversity (Recall) while late CFG shrinks fine-grained diversity, replacing unimodal toy models with multimodal mixtures. *(Caveat: proved in continuous diffusion; our discrete absorbing lock-in makes Stage 1 bias strictly harsher.)* | **Continued.** Active Tsinghua University research line (`sqt24/tvcfg`) translating stage-wise dynamics into practical time-varying CFG schedules. |
| **5. Zhou, Wang & Van de Cruys** (`arXiv:2608.08082`, Aug 2026) | **No.** Brand-new August 2026 preprint; directly extends the masked-diffusion CFG scheduling literature to prompt-adaptive post-commitment shutoff. | Too recent (~4 months old as of December 2026) for broad downstream peer-reviewed citations; itself independently cites and corroborates Rojas et al. (`2507.08965`) from an NLP/dLM angle on LLaDA and Dream. | **Constructive / untested in peer review.** Compelling transition-path-theory mechanism (committor martingale + linear-response covariance law) backed by 13 subtasks; still a preprint, so treat its exact horizon cutoff as an empirical arm rather than a settled theorem for Pokémon JSON. | **Active preprint.** No pivot observed; natural empirical companion to test alongside the peer-reviewed ICLR 2025/2026 early-cutoff recipes. |
