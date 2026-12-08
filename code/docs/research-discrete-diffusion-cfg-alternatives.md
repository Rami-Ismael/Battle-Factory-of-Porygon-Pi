# Classifier-Free Guidance in Discrete Masked Diffusion Models and Mode-Collapse-Free Alternatives

**Scope:** Primary-source theoretical and empirical literature review (2024–2026) addressing how Classifier-Free Guidance (CFG) behaves in absorbing discrete masked diffusion language models (MDLMs), why standard token-wise log-probability CFG coupled with confidence-order unmasking causes guided mode collapse and structural legality failures in our 17M Byte-Pair Encoding (BPE) Pretrained Ettin masked diffusion model, and which verified, unsuperseded zero-training and training-time alternatives should replace or modify it without legal construction tables.

**Local baseline audited:** `code/scripts/ettin_mdlm_sample.py` (`apply_cfg_and_forbid_mask`, lines 66–82; `sample_ettin_mdlm`, lines 139–241) and `code/scripts/ettin_mdlm_train.py` / `code/scripts/ettin_mdlm_data.py` (fixed-width 644-token JSON infill canvas, 324 maskable slot tokens, 15% `ask_dropout` to fixed-width `n/a`, `±1/48` uniform label noise, monotonic confidence-order decoding over 324 passes).

---

## Executive Verdict

1. **Standard token-wise log-probability CFG fed into monotonic confidence-order unmasking has four mathematically established failure modes in discrete masked diffusion:**
   - **It does not sample the intended tilted joint distribution $p_0(x_0 \mid c)^g p_0(x_0)^{1-g}$:** Applying per-position log-probability extrapolation $\log p_u + g(\log p_c - \log p_u)$ at every intermediate masked state drops the state-dependent partition function ratio $Z_t(x_t)$ across reverse Continuous-Time Markov Chain (CTMC) transitions (Nisonoff et al., ICLR 2025, `arXiv:2406.01572`; Lee et al., 2025, `arXiv:2502.06079`; Hasan et al., 2026, `arXiv:2601.10403`).
   - **Constant early guidance drives double-exponential mode suppression:** Analytical solutions for masked discrete diffusion prove that large constant guidance $g$ induces **double-exponential Total Variation decay** toward class-specific extremes while actively suppressing shared/overlapping modes (He, Rojas & Tao, 2025, `arXiv:2506.10971`; Jin et al., ICLR 2026, `arXiv:2509.22007`), and early guidance when most slots are `[MASK]` causes imbalanced transition rates and premature unmasking (Rojas et al., 2025/2026, `arXiv:2507.08965`).
   - **Coupling `softmax(guided)` into `conf.topk` (`ettin_mdlm_sample.py:210`) weaponizes unmasking order into mode collapse:** Because $g > 1$ sharpens the softmax non-linearly wherever $\log p_c > \log p_u$, tokens strongly correlated with high win-rate asks (a handful of dominant meta species/items and their matched `[PAD]` tail lengths) jump to the front of the unmasking queue at $t \approx 1$ and lock in irreversibly before teammate/budget structure exists.
   - **Absorbing masked diffusion lacks continuous CFG's implicit corrector:** Unlike continuous SDE CFG—which acts as a conditional predictor plus a Langevin corrector (Bradley & Nakkiran, TMLR 2024, `arXiv:2408.09000`)—monotonic MDLM carry-over can never undo an early guidance-induced collision (duplicate item, >66 Stat Points, broken multi-token BPE splice) once unmasked (Schiff et al., ICLR 2025, `arXiv:2412.10193`; Wang et al., NeurIPS 2025, `arXiv:2503.00307`).

2. **Top zero-training replacements to test immediately on the frozen 17M Warmup–Stable–Decay (WSD) cooled Pretrained Ettin checkpoint** (all strictly non-overlapping with basic global CFG scale sweeps, field-decoupled CFG, and simple linear pass-scheduled CFG already queued in the sampling-only exploration plan):
   - **Tier 1 (Immediate, 1–20 lines, zero extra forward passes beyond current sampler):**
     1. **Confidence-Order Decoupling + Top-2 Probability Margin Unmasking** — score unmasking priority from unguided or conditional margin $P(v_1) - P(v_2)$ (Kim et al., ICML 2025, `arXiv:2502.06768`; Ye et al., 2025, `arXiv:2508.15487`), never from `softmax(guided)`, while optionally retaining gentle guidance only for token draws.
     2. **Remasking Discrete Diffusion Sampling (ReMDM)** (Wang et al., NeurIPS 2025, `arXiv:2503.00307`) — add a principled non-monotonic remasking loop (restoring the missing discrete corrector!) with **unguided (`g = 1.0`) or late-interval conditional** draws.
     3. **Discrete Condition-Annealed Sampling (Discrete Ask-CADS)** (adapted from Sadat et al., ICLR 2024, `arXiv:2310.17347`) — inject decaying Gaussian/uniform jitter into the numeric ask header `ask_t = clip(ask + σ(t) ε)` early in sampling (directly exploiting our model's existing `±1/48` ask-noise training) so early commitments diversify across adjacent win-rate bands before annealing to the exact target ask.
     4. **Adaptive Low-Confidence Masking CFG (A-CFG)** (Li et al., NeurIPS 2025, `arXiv:2505.20199`) — replace the static `ask = n/a` unconditional branch with a dynamic unconditional canvas that temporarily re-masks low-confidence visible tokens (requires **no** `ask = None` branch).
   - **Tier 2 (Higher inference compute, theoretically exact target distribution & no mode collapse):**
     5. **Discrete Sequential Monte Carlo CFG Debiasing / Discrete Feynman-Kac Correctors (SMC-Debiased CFG / DFKC)** (Lee et al., 2025, `arXiv:2502.06079`; Hasan, Bengio & Neklyudov et al., 2026, `arXiv:2601.10403`; upgraded with Nested SMC estimator-bias fixes from `arXiv:2608.20123`) — maintain $K \in \{4, 8, 16\}$ parallel team particles with partial resampling using exact discrete transition-rate importance weights (or Showdown/rule-potential weights) so tempered conditional sampling does not collapse or drift off-manifold.
   - **Tier 1B (Theoretical prerequisite / ablation check):**
     6. **Column-Normalized Late-Stage Masked-Diffusion CFG** (Rojas et al., 2025/2026, `arXiv:2507.08965`) — applies `Softmax`-normalized guided rates strictly in the late unmasking interval (high-mask early steps left unguided/conditional at `g = 1.0`). *Note:* Our current `sample_ettin_mdlm` already normalizes per-position guided logits via `softmax` before categorical draws, so Rojas et al.'s rate-normalization benefit manifests primarily when switching from monotonic top-k unmasking to CTMC rate/tau-leaping sampling, whereas their **late-only interval theorem** (zeroing CFG during early high-mask passes) applies directly and reinforces Kynkäänniemi et al. (`arXiv:2404.07724`).

3. **Top training-time alternatives (for a future 17M Colab run if zero-training fixes plateau):**
   - **Guidance-Free Masked Cross-Entropy Training (Masked GFT)** (Chen et al., ICML 2025, `arXiv:2501.15420`, Section 3.3) — train a single conditional model conditioned on pseudo-temperature $\beta = 1/(1+s)$ alongside the ask header, cutting inference cost by 2× (single forward pass) and removing runtime CFG extrapolation. *Still uses `ask = None` dropout during training, not at inference.*
   - **Pure Conditional Training Without Runtime CFG (`ask_dropout = 0`, `g = 1.0`) + Stronger Ask Conditioning & ReMDM/SMC Inference** — eliminates the `15%` unconditional-branch capacity tax on a 3.97M non-vocab backbone so 100% of training steps optimize conditional legality and win-rate calibration, relying on unguided conditional sampling (`g = 1.0`), ReMDM self-correction, or SMC/particle scaling for high-ask fidelity. *Eliminates the `ask = None` branch entirely (unless unconditional infill is explicitly retained via a separate mode).*
   - **Drop / Do Not Port:** **CFG-Zero\*** (`arXiv:2503.18886`), **APG** (`arXiv:2410.02416`), **CFG++** (`arXiv:2406.08070`), **Rectified-CFG++** (`arXiv:2510.07631`), **Model-Guidance (MG)** (`arXiv:2502.12154`), and **UDLM** (`arXiv:2412.10193` — uniform noise degrades sharply at 50k BPE vocabulary sizes).

---

## Part 1: Why Standard Token-Wise CFG Fails in Discrete Masked Text Diffusion

### 1.1 Exact Audit of Our Current Sampler (`code/scripts/ettin_mdlm_sample.py`)

In `code/scripts/ettin_mdlm_sample.py`, each decoding pass computes:
```python
# apply_cfg_and_forbid_mask (lines 74–82)
log_p_cond   = F.log_softmax(logits_cond.float(), dim=-1)
log_p_uncond = F.log_softmax(logits_uncond.float(), dim=-1)
guided       = log_p_uncond + guidance * (log_p_cond - log_p_uncond)
guided[..., mask_id] = -math.inf

# sample_ettin_mdlm (lines 206–215)
x0   = _gumbel_argmax_per_row(guided, temperature, row_seeds, step_idx)
conf = torch.softmax(guided, dim=-1).gather(-1, x0.unsqueeze(-1)).squeeze(-1)
chosen = conf.topk(k_eff, dim=1).indices
```
This mirrors the official LLaDA sampler (`ML-GSAI/LLaDA/generate.py`, Nie et al., 2025, `arXiv:2502.09992`), which similarly overwrites `logits = un_logits + (cfg_scale + 1) * (logits - un_logits)` before calling `p = F.softmax(logits, dim=-1)` and ranking masked slots by `p.gather(-1, x0)`. Both implementations share **four coupled mathematical failure mechanisms**.

### 1.2 Failure Mode 1 — Per-Step Marginal Tilting Violates the Joint Tilted Distribution

Practitioners apply token-wise log-linear CFG under the informal assumption that it samples from the exponentially tilted joint distribution:
$$\pi_g(x_0 \mid c) \propto p_0(x_0 \mid c)^g \, p_0(x_0)^{1-g} = p_0(x_0) \left(\frac{p_0(x_0 \mid c)}{p_0(x_0)}\right)^g.$$
Primary-source theory from 2024–2026 disproves this in both continuous and discrete diffusion:

- **Continuous diffusion proof:** Bradley & Nakkiran (TMLR 2024, `arXiv:2408.09000`) and Chidambaram et al. (NeurIPS 2024) proved that standard CFG does **not** sample from $\pi_g(x_0 \mid c)$. Under any non-zero denoiser approximation error, increasing $g$ pushes trajectories to the outer boundaries of support or completely **off-support** (Chidambaram et al., NeurIPS 2024).
- **Discrete CTMC proof:** Nisonoff et al. (ICLR 2025, `arXiv:2406.01572`), Schiff et al. (ICLR 2025, `arXiv:2412.10193`), Lee et al. (2025, `arXiv:2502.06079`), and Hasan et al. (2026, `arXiv:2601.10403`) prove that in a discrete CTMC over $x \in \mathcal{V}^L$, tilting the terminal distribution requires adjusting transition rates by the ratio of *future-averaged marginal predictors*—and even then, factorizing across positions $i = 1, \dots, L$ omits the joint normalizing constant $Z_t(x_t) = \sum_{y} p_\theta(y \mid x_t, c)^g p_\theta(y \mid x_t, \varnothing)^{1-g}$. Because $Z_t(x_t)$ varies across states $x_t$, dropping it biases the reverse Markov chain away from $\pi_g(x_0 \mid c)$ and causes severe distribution distortion and perplexity collapse at large $g$ (Lee et al., `arXiv:2502.06079`).
- **BPE text consequence:** When $p_\theta(\cdot \mid x_t, c)$ and $p_\theta(\cdot \mid x_t, \varnothing)$ disagree on a multi-token species/item name (e.g., 6-token item slot), per-token ratio amplification boosts individual high-ratio BPE subwords independently across offsets—creating off-manifold subword splices (e.g., `"O Glass Berry"`) and invalid Stat Point sums (`> 66`) even when both individual branches place high mass on legal combinations.

### 1.3 Failure Mode 2 — Early-Step Double-Exponential Mode Suppression

Three independent 2025–2026 theoretical papers pinpoint *when* mode collapse occurs:

1. **Double-exponential TV decay in masked discrete diffusion (He, Rojas & Tao, June 2025, `arXiv:2506.10971`):** Solving the guided masked reverse dynamics explicitly in 1D and 2D, the authors prove that for large guidance $w \gg 1$, Total Variation convergence scales **double-exponentially in $w$**, strongly amplifying class-exclusive modes while aggressively extinguishing overlapping/shared modes between conditional and unconditional distributions.
2. **Early high guidance harms masked diffusion (Rojas et al., July 2025 / 2026, `arXiv:2507.08965`):** Applying high guidance early (when the sequence is heavily masked) causes **imbalanced transition rates** and forces tokens to unmask too rapidly before global context forms; conversely, late-stage guidance sharpens conditional alignment cleanly without collapsing distribution support.
3. **Three-stage collapse dynamics (Jin et al., ICLR 2026, `arXiv:2509.22007`):** Decomposing CFG under multimodal conditionals into **(i) Direction Shift**, **(ii) Mode Separation**, and **(iii) Concentration**, Jin et al. prove that early initialization bias during Direction Shift is inherited into Mode Separation, where it permanently suppresses weaker valid modes (destroying global diversity—in our task, collapsing `effective_species` and `distinct_lineups` onto a handful of high-win-rate teams).

In our Pokémon team problem, the ask header `0.53` (or `0.67`) shares enormous distributional overlap with the unconditional `n/a` distribution across all 6 Pokémon slots. Applying `guidance = 2.0` from step 0 (324/324 slots masked) operates directly inside the destructive early-stage regime identified by He et al. (`2506.10971`), Rojas et al. (`2507.08965`), and Jin et al. (`2509.22007`).

### 1.4 Failure Mode 3 — Feeding `softmax(guided)` into Confidence-Order Unmasking (`ettin_mdlm_sample.py:210`)

This is a discrete-masked-diffusion failure mode that does **not** exist in continuous image diffusion or random-order MDLM:

Write the guided log-probabilities at masked slot $i$ as:
$$\tilde{\ell}_i(v) = \log p_c(v \mid x_t) + (g - 1)\bigl(\log p_c(v \mid x_t) - \log p_u(v \mid x_t)\bigr).$$
When `sample_ettin_mdlm` computes `conf_i = softmax(guided_i)[x0_i]` and selects `conf.topk(k_eff)`:
1. **Unmasking order is hijacked by conditional-vs-unconditional lift, not structural certainty:** A token $v^*$ whose conditional probability is only moderate (say $p_c = 0.25$) but whose unconditional probability is small ($p_u = 0.04$) gets a massive lift $(g - 1) \log(0.25 / 0.04) = +1.83$ nats at $g = 2.0$, vaulting its `softmax(guided)` probability above genuinely certain structural tokens.
2. **Feedback loop with monotonic carry-over:** At step 0, whichever few species/items have the sharpest win-rate lift at `ask = 0.53` win `conf.topk` first across almost every random seed. Once committed permanently to `x_cond` and copied to `x_uncond` (line 225: `x_uncond[:, slot_idx] = updated`), every subsequent pass conditions *both* branches on those same committed anchor tokens, collapsing the remaining 5 teammates onto the same narrow line-up clusters.
3. **`[PAD]` commitment bias compounds with CFG:** Our Stage 2 diagnostics already showed tail `[PAD]` tokens committing far earlier than content tokens (normalized commit rank `0.289` vs `0.660`). Under `softmax(guided)`, whenever a narrow high-win species has a shorter name than the unconditional average, its tail `[PAD]` tokens also get positive lift and commit even earlier—pre-locking slot string lengths before the species/move tokens themselves are chosen.
4. **Raw top-1 probability ignores ambiguity (Kim et al., ICML 2025, `arXiv:2502.06768`):** Even without CFG, raw top-1 probability fails to distinguish a decisive position ($0.52$ vs $0.05$) from a near-tie ($0.50$ vs $0.49$); Kim et al. proved on constraint-satisfaction puzzles (Sudoku/Zebra) that replacing raw top-1 confidence with **top-2 probability margin** $P(v_1) - P(v_2)$ raised masked-diffusion solving accuracy from `<7%` to `~90%`.

### 1.5 Failure Mode 4 — No Implicit Corrector in Monotonic Absorbing MDLM

Bradley & Nakkiran (TMLR 2024, `arXiv:2408.09000`) proved that continuous CFG-DDPM is equivalent in the SDE limit to a conditional DDIM predictor paired with a **Langevin dynamics corrector** on the sharpened target. Because continuous pixels can be continuously perturbed at every step, later corrector steps can repair early inconsistencies.

By contrast, in absorbing MDLM (`sample_ettin_mdlm`), once a `[MASK]` token is replaced by a concrete BPE token, it is **immutable forever** (Schiff et al., ICLR 2025, `arXiv:2412.10193`; Wang et al., NeurIPS 2025, `arXiv:2503.00307`). Therefore:
- Token-wise CFG in monotonic MDLM gives **all of the early mode-suppression and off-manifold sharpening of CFG with none of the self-correcting Langevin/Gibbs dynamics**.
- If two Pokémon commit to `"Focus Sash"` on passes 40 and 41 (or three Stat Points overshoot a 66-point budget), the model cannot erase and rewrite either slot.

---

## Part 2: Candidate Alternatives & Mandatory 4-Point Currency Checks

Every paper and mechanism below was evaluated against the mandatory **4-point currency check**:
1. **Superseded?** (Is there a newer paper beating it on shared benchmarks?)
2. **Cited by whom?** (Independent research groups with no shared authors?)
3. **Positive or negative?** (Supports / supports with limit / contradicts / only mentions / no citing test found)
4. **Continued or pivoted?** (Did the original authors and broader field keep building on it through 2025–2026 or pivot away?)

### 2.1 Zero-Training Sampling Replacements (Testable Directly on Frozen 17M WSD-Cooled Pretrained Ettin)

> **Non-overlap note:** The earlier sampling-only exploration plan already queues basic global CFG scale sweeps (`g ∈ {1.0, 1.25, 1.5, 2.0}`), field-decoupled CFG (applying CFG only to selected field families), and simple pass-scheduled CFG. Every zero-training candidate recommended below is **mechanistically distinct** from those three baselines (where overlap exists—as with Limited-Interval Guidance and Rojas late-stage scheduling—it is flagged explicitly).

#### A. Decoupled Confidence Order + Top-2 Probability Margin / Entropy Unmasking
- **Primary sources:** Kim, Shah, Kontonis, Kakade & Chen (ICML 2025, `arXiv:2502.06768`, *"Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions"*); Ye et al. (2025, `arXiv:2508.15487`, *Dream 7B*, entropy/margin unmasking).
- **Mechanism:** Strictly separate **unmasking order** from **token drawing**:
  1. Compute unmasking priority strictly from the **unguided conditional** (`p_c = softmax(logits_cond)`) or **unconditional** (`p_u = softmax(logits_uncond)`) distribution—never from `softmax(guided)`.
  2. Replace raw sampled-token probability `p[x0]` with **top-2 probability margin** $\text{margin}_i = p_{(1),i} - p_{(2),i}$ (Kim et al., `2502.06768`) or negative entropy $-H(p_i)$ (Dream 7B, `2508.15487`), optionally with a `[PAD]` tie-break penalty so content tokens resolve before length-locking `[PAD]` tails.
  3. Draw token `x0` either unguided (`g = 1.0`, single forward pass) or from gently guided / late-interval logits while keeping unmasking order immune to CFG distortion.
- **4-Point Currency Check:**
  1. *Superseded?* Not superseded as an unmasking priority rule; extended into remasking/planning loops (ReMDM `2503.00307`, Path Planning P2 `2502.03540`) and logic-aware unmasking (LogicDiff, 2025–2026).
  2. *Cited by whom?* Widely cited and adopted across independent groups building discrete diffusion LLMs (Dream 7B / HKU & Huawei `2508.15487`, Fast-dLLM, LogicDiff, and discrete constraint-solving benchmarks).
  3. *Positive or negative?* **Supports** — independent evaluations confirm margin/entropy ordering dramatically outperforms random and raw top-1 confidence on constraint-satisfaction problems (Kim et al.: Sudoku `<7% → ~90%`, outperforming 7× larger autoregressive models). *Limit:* Pure monotonic unmasking still cannot fix early mistakes if all remaining positions are ambiguous.
  4. *Continued or pivoted?* **Continued** — margin/entropy unmasking is now a standard default in 2025–2026 MDLM inference suites.
- **Classification:** **Zero-training sampling replacement** (2–5 line edit in `sample_ettin_mdlm`; strictly non-overlapping with global/field-decoupled/pass-scheduled CFG).
- **Requires `ask = None` branch?** **No** when run at `g = 1.0` (single forward pass, 2× faster); **Yes** only if paired with guided token draws.

#### B. Remasking Discrete Diffusion Sampler (ReMDM) & Path Planning (P2)
- **Primary sources:** Wang, Schiff, Sahoo & Kuleshov (NeurIPS 2025, `arXiv:2503.00307`, *"Remasking Discrete Diffusion Models with Inference-Time Scaling"*); Peng et al. (2025, `arXiv:2502.03540`, *"Path Planning for Masked Diffusion Model Sampling"*).
- **Mechanism:** Restores the **missing discrete predictor-corrector** (the discrete counterpart to Bradley & Nakkiran's continuous PCG `2408.09000`) as a zero-training plug-in for any pretrained absorbing MDLM. At each step $t \to s$, already-unmasked tokens can transition back to `[MASK]` with schedule $\sigma_t$ (either uniform remasking or low-confidence/posterior-guided remasking as in ReMDM-loop / P2's planning-then-denoising split). Because our Ettin 17M checkpoint already achieves **`92.6%` Stage 3 Mask Lab legality** (`100%` on Items, Abilities, Stat Alignments, and Stat Points when 4–5 teammates are visible) versus only `26.2%` blank-canvas Stage 2 legality, remasking allows the model to **draft a diverse blank team at `g = 1.0` (zero mode collapse) and iteratively re-mask and repair low-confidence / constraint-conflicting fields** using its own strong infill capability—with zero legal construction tables!
- **4-Point Currency Check:**
  1. *Superseded?* Not superseded; generalizes earlier Forward-Backward and Discrete Flow Matching correctors as special cases. Complemented (not replaced) by Feynman-Kac SMC correctors (`2601.10403`) when external reward tilting is required.
  2. *Cited by whom?* Independent groups across text dLMs, protein/molecule design, and discrete image generation (e.g., discrete SMC/FK papers `2601.10403`, `2608.20123`, and 2025–2026 dLLM inference-scaling suites).
  3. *Positive or negative?* **Supports** — NeurIPS 2025 acceptance; independent evaluations confirm inference-time compute scaling improves text perplexity, ImageNet FID, and QM9 molecular validity/controllability Pareto frontier without retraining. *Limit:* Increases inference NFE (number of function evaluations) linearly with loop steps; poorly tuned $\sigma_t$ can over-erase coherent structure.
  4. *Continued or pivoted?* **Continued** — remasking / iterative self-correction is a core pillar of 2025–2026 discrete diffusion research (including Cornell/Kuleshov group's follow-up *d2* at ICML 2026 and independent dLLM samplers).
- **Classification:** **Zero-training sampling replacement** (strictly non-overlapping with all CFG-weight/schedule variants).
- **Requires `ask = None` branch?** **No** (works directly with single-branch conditional `ask = 0.53, g = 1.0` or unguided `ask = None`, eliminating CFG's 2× branch cost per pass so those saved FLOPs can fund remasking steps!).

#### C. Adaptive Classifier-Free Guidance via Dynamic Low-Confidence Masking (A-CFG)
- **Primary source:** Li, Yan, Tsai, Zhang, An, Guo & Gao (NeurIPS 2025, `arXiv:2505.20199`, *"Adaptive Classifier-Free Guidance via Dynamic Low-Confidence Masking"*).
- **Mechanism:** Built specifically for Masked Diffusion Language Models (tested on LLaDA and Dream). Instead of contrasting against a static `ask = n/a` unconditional canvas, A-CFG inspects instantaneous token confidences on the current partially unmasked sequence, **temporarily re-masks a fraction of low-confidence visible tokens** to construct a dynamic localized unconditional baseline $x_t^{\text{dyn}}$, and computes CFG between $f_\theta(x_t, c)$ and $f_\theta(x_t^{\text{dyn}}, c)$ (or $f_\theta(x_t^{\text{dyn}}, \varnothing)$). This focuses corrective sharpening specifically on uncertain regions rather than globally amplifying ask-correlated anchor tokens at $t \approx 1$.
- **4-Point Currency Check:**
  1. *Superseded?* Not superseded for token-level MDLM adaptive CFG as of 2026.
  2. *Cited by whom?* Accepted at NeurIPS 2025 with open-source implementation (`pixeli99/A-CFG`); referenced in 2025–2026 dLLM inference surveys. Independent third-party benchmark replications outside the original authors' LLaDA/Dream suite remain limited (`+3.9` pts on GPQA reported by authors).
  3. *Positive or negative?* **Supports with limit** — strong reported gains on reasoning MDLMs (LLaDA/Dream), but **no independent controlled diversity/mode-collapse test on short structured JSON teams yet**; still doubles forward passes per step (`2×` NFE) and requires tuning the re-masking confidence threshold.
  4. *Continued or pivoted?* **Continued** — part of the active 2025–2026 confidence-adaptive dLLM decoding wave.
- **Classification:** **Zero-training sampling replacement** (non-overlapping with static `n/a`-branch CFG).
- **Requires `ask = None` branch?** **No** (when contrasting full context vs. dynamically re-masked context under the same ask header, removing dependence on `ask_dropout`; can optionally combine with `ask = None` on the dynamic baseline).

#### D. Discrete Condition-Annealed Diffusion Sampling (Discrete Ask-CADS)
- **Primary source:** Sadat, Buhmann, Bradley, Hilliges & Weber (ICLR 2024, `arXiv:2310.17347`, *"CADS: Unleashing the Diversity of Diffusion Models through Condition-Annealed Sampling"*).
- **Mechanism:** Originally perturbs a continuous conditioning embedding with monotonically decreasing Gaussian noise during early sampling steps so high-CFG draws explore multiple modes before locking onto the exact condition late in sampling. For Ettin MDLM, our conditioning is a **1D scalar win-rate ask** (`0.00..1.00`) that was *already trained with `±1/48` uniform label noise* (`ettin_mdlm_data.py:56`)! Thus **Discrete Ask-CADS** requires zero architecture changes: draw a per-team jittered ask $\tilde{a}_t = \text{clip}(a + \sigma(t)\,\epsilon_t, 0, 1)$ (annealing $\sigma(t)$ from e.g. `0.10` or `0.15` at $t \approx 1$ down to `0.0` for $t < 0.5$) during early passes while using `g = 1.0` or mild late CFG. Early species commitments naturally diversify across neighboring win-rate bands without collapsing onto a single `0.53` peak mode, while late passes tighten synergy/moves/items toward exact `ask = 0.53`.
- **4-Point Currency Check:**
  1. *Superseded?* Partially superseded in *continuous text-to-image* generation by APG (`2410.02416`) and CFG++ (`2406.08070`) for fixing visual oversaturation, **but** neither APG nor CFG++ translates cleanly to discrete token simplices, whereas CADS's condition-space annealing maps *trivially* to our numeric ask header.
  2. *Cited by whom?* Widely cited across independent vision and audio diffusion groups (ICLR 2024, cited by Kynkäänniemi et al. `2404.07724`, Sadat et al. `2410.02416`, Chung et al. `2406.08070`, and diversity benchmarks).
  3. *Positive or negative?* **Supports with limit** — independent papers confirm CADS reliably raises diversity (recall / effective modes), with the known limit that excessive noise late in sampling degrades conditional calibration (ask-vs-got MSE).
  4. *Continued or pivoted?* **Pivoted in vision** (toward Limited-Interval Guidance, APG, and guidance-free training), but remains directly applicable as a lightweight diversity regularizer for scalar-conditioned discrete models.
- **Classification:** **Zero-training sampling replacement** (non-overlapping with CFG-weight/field/pass-schedule variants; perturbs the *condition input* rather than the CFG weight).
- **Requires `ask = None` branch?** **No** when used at `g = 1.0` (single forward pass); **Yes** if combined with CFG at `g > 1.0`.

#### E. Sequential Monte Carlo (SMC) CFG Debiasing & Discrete Feynman-Kac Correctors (DFKC / Nested SMC)
- **Primary sources:**
  - Lee, Jeha, Frellsen, Liò, Albergo & Vargas (2025, `arXiv:2502.06079`, *"Debiasing Guidance for Discrete Diffusion with Sequential Monte Carlo"*);
  - Singhal, Horvitz, Teehan, Ren, Yu, McKeown & Ranganath (ICML 2025, `arXiv:2501.06848`, *"A General Framework for Inference-time Scaling and Steering of Diffusion Models"* — FK Steering);
  - Hasan, Ohanesian, Gazizov, Bengio, Aspuru-Guzik, Bondesan, Skreta & Neklyudov (Jan 2026, `arXiv:2601.10403`, *"Discrete Feynman-Kac Correctors"* — DFKC);
  - University of Amsterdam (Aug 2026, `arXiv:2608.20123`, *"Discrete Diffusion Inference-Time Control with Nested Sequential Monte Carlo"* — NSMC / FA-NSMC).
- **Mechanism:** Rather than greedily extrapolating per-token log-probabilities on a single trajectory, SMC/FK methods run $K$ interacting particles (`K = 4–16` parallel partially-masked team drafts) and reweight/partially resample them along the trajectory using exact **Feynman-Kac path-measure importance weights** (the exact Radon-Nikodym ratio between the target tilted CTMC rate and the proposal rate, restoring the missing partition function $Z_t(x_t)$!).
  - **Two distinct operational modes for our 17M model (both strictly table-free):**
    1. **Pure CFG-Debiased SMC (Lee et al. `2502.06079` + DFKC `2601.10403`):** Uses ONLY the model's own conditional and unconditional branches (`ask` vs. `n/a`) to sample asymptotically *unbiased* draws from $p_0(x_0 \mid c)^g p_0(x_0)^{1-g}$ with **partial resampling** (preserving effective sample size / particle diversity and avoiding mode collapse while keeping perplexity low).
    2. **Potential-Guided FK Steering / Nested SMC (Singhal et al. `2501.06848` + `2608.20123`):** Uses $g = 1.0$ conditional particles (no `ask = None` branch needed!) weighted by an intermediate look-ahead potential (e.g., denoised-$\hat{x}_0$ estimated rule-consistency score or learned win-rate predictor—no legal construction tables!).
- **4-Point Currency Check:**
  1. *Superseded?* Early bootstrap SMC / vanilla FK Steering (`2501.06848`) suffered from weight degeneracy and estimator bias in discrete diffusion; **Lee et al. (`2502.06079`, partial resampling)**, **DFKC (`2601.10403`, exact CTMC correctors)**, and **Nested SMC / FA-NSMC (`2608.20123`, Aug 2026)** directly fix those flaws and represent the 2026 state of the art.
  2. *Cited by whom?* Rapidly expanding multi-institution consensus across independent groups: Cambridge/DTU/NYU (`2502.06079`), NYU/Columbia (`2501.06848`), Mila/Imperial/Harvard/NVIDIA (`2601.10403`), and University of Amsterdam (`2608.20123`), plus independent text/biology alignment papers.
  3. *Positive or negative?* **Supports with limit** — independent evaluations confirm SMC-debiased discrete guidance eliminates the perplexity blow-up and mode collapse of naive D-CFG at high control strengths, and beats Best-of-$N$ on text fluency/toxicity and protein/code steering. *Limits:* (a) `K×` inference compute per final team (mitigated by small 17M model size and batching); (b) naive bootstrap resampling causes particle degeneracy unless ESS-triggered partial resampling (`2502.06079`) or FA-NSMC (`2608.20123`) is used; (c) in absorbing MDLM without remasking, early particle splits are irreversible (pairing DFKC/SMC with ReMDM remasking removes this bottleneck).
  4. *Continued or pivoted?* **Strongly continued** — Discrete SMC / Feynman-Kac steering is the dominant, fastest-growing zero-training discrete-diffusion guidance paradigm of 2025–2026.
- **Classification:** **Zero-training sampling replacement** (Tier 2 — higher compute `K×`, highest theoretical rigor; strictly non-overlapping with single-trajectory CFG schedules).
- **Requires `ask = None` branch?** **Yes** for CFG-debiasing mode (`2502.06079` / `2601.10403` product-of-experts); **No** for single-branch conditional potential/reward FK steering (`2501.06848` / `2608.20123`).

#### F. Limited-Interval Guidance & Column-Normalized Late-Stage Masked CFG *(Overlap Flagged)*
- **Primary sources:** Kynkäänniemi, Aittala, Karras, Laine, Aila & Lehtinen (NeurIPS 2024, `arXiv:2404.07724`, *"Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models"*); Rojas, He, Lai, Takida, Mitsufuji & Tao (2025/2026, `arXiv:2507.08965`, *"Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact"*).
- **Mechanism:**
  - **Limited-Interval Guidance (`2404.07724`):** Disables CFG ($g = 1.0$) at high noise (early steps, where guidance causes mode collapse) and optionally at very low noise (final steps), restricting $g > 1$ to an intermediate window $t \in [t_{\text{lo}}, t_{\text{hi}}]$.
  - **Rojas et al. (`2507.08965`):** Proves theoretically for *masked* discrete diffusion that high early guidance causes imbalanced transition rates and rapid premature unmasking, and introduces **column-normalized (softmax-normalized) guided transition rates**:
    $$\overline{R}_{\text{nor}, t}^{(w)}(\hat{x}, x) = \frac{R_t(x, \hat{x})\, e^{-\bar{\sigma}_t}}{1 - e^{-\bar{\sigma}_t}} \operatorname{Softmax}\!\Bigl(w \log p_0(\hat{x}^i \mid x^{\text{UM}}) + (1 - w)\log q_0(\hat{x}^i \mid x^{\text{UM}})\Bigr)$$
    paired with **late-stage guidance schedules** (tested on ImageNet-256 FID, Meissonic/Show-o GenEval, and QM9).
- **Important architectural nuance for Ettin MDLM:** Our `ettin_mdlm_sample.py` already applies `softmax(guided)` over vocabulary tokens inside each masked slot, so Rojas et al.'s column-normalization fix is only newly active if we switch from fixed-`k` confidence-order unmasking to CTMC rate/tau-leaping sampling. However, their **late-stage masked-diffusion interval theorem** (keeping `g = 1.0` for the first ~30–60% of masked tokens so species/archetypes diversify freely, then turning guidance on only once core structure is visible) is directly actionable—and **explicitly overlaps with / theoretically sharpens** the pass-scheduled CFG arm already queued in the sampling-only exploration plan (which should therefore prioritize **late-only / mid-to-late intervals** rather than early-heavy or cosine-decay schedules!).
- **4-Point Currency Check:**
  1. *Superseded?* Not superseded; Limited-Interval Guidance (`2404.07724`) was directly theoretically justified and adapted to masked discrete diffusion by Rojas et al. (`2507.08965`) and Jin et al. (`2509.22007`, ICLR 2026).
  2. *Cited by whom?* Extensively cited by independent groups across vision, audio, and masked discrete diffusion (Sony AI / Georgia Tech `2507.08965`, ICLR 2026 `2509.22007`, masked image generation models).
  3. *Positive or negative?* **Supports** — both independent theoretical proofs (`2506.10971`, `2507.08965`, `2509.22007`) and high-dimensional masked-diffusion benchmarks (Meissonic, Show-o, ImageNet-256, QM9) confirm turning off early guidance improves both diversity and fidelity.
  4. *Continued or pivoted?* **Continued** — interval/late-stage guidance is the consensus baseline refinement for any remaining CFG pipeline in 2025–2026.
- **Classification:** **Zero-training sampling refinement** *(overlaps with pass-scheduled CFG in the sampling-only plan; informs exact schedule shape: `g = 1.0` early → `g > 1.0` mid/late, never front-loaded)*.
- **Requires `ask = None` branch?** **Yes** (during the guided interval; saves 50% compute during unguided steps).

#### G. Autoguidance (Weak-Checkpoint Guidance)
- **Primary sources:** Karras, Aittala, Kynkäänniemi, Lehtinen, Aila & Laine (NeurIPS 2024 Best Paper Runner-Up, `arXiv:2406.02507`, *"Guiding a Diffusion Model with a Bad Version of Itself"*); follow-ups: *In-situ Autoguidance* (2025/2026) and Dilip et al. (Apple MLR, Sep 2026, *"How Guide Your Language Flow"*, probe guidance on a 1.7B diffusion LM).
- **Mechanism:** Replaces the unconditional model $p_\theta(x \mid \varnothing)$ in CFG with a **degraded conditional version of the same model** $p_{\text{bad}}(x \mid c)$ (e.g., an earlier saved matched-epoch checkpoint such as epoch 5 or epoch 10 from the exact same training run, or a smaller-capacity model, both conditioned on the *same* `ask = 0.53`!):
  $$\tilde{\ell}_i = \log p_{\text{bad}}(x_0^i \mid x_t, c) + g\bigl(\log p_{\text{strong}}(x_0^i \mid x_t, c) - \log p_{\text{bad}}(x_0^i \mid x_t, c)\bigr).$$
  Because both models share the exact same condition $c$, Autoguidance amplifies **general model competence (legality, coherence, arithmetic)** rather than amplifying condition-exclusive modes—directly disentangling **quality/legality** from **diversity collapse**!
- **Unique advantage for our project:** `ettin_mdlm_train.py` **already saves periodic matched-epoch EMA checkpoints** (`epochs 1, 5, 10, 20, 33, 40, 60, 80`)! Thus testing **Same-Run Early-Epoch Autoguidance** (guiding our best WSD-cooled 17M checkpoint with its own epoch-5 or epoch-10 checkpoint at the same `ask`, or even at `ask = None` to raise *unguided* legality!) requires **zero new training**.
- **4-Point Currency Check:**
  1. *Superseded?* Standard two-checkpoint Autoguidance (`2406.02507`) is being improved on compute efficiency by *In-situ Autoguidance* (2025/2026) and *Probe Guidance* (Dilip et al., Sep 2026, single forward pass via internal probes on 1.7B dLM), though two-checkpoint Autoguidance remains the cleanest zero-training test when early checkpoints are already on disk.
  2. *Cited by whom?* Widely cited by independent groups across vision and language diffusion (Apple MLR 2026, Rajabi/Gu et al. 2025, contrastive-decoding literature in LLMs).
  3. *Positive or negative?* **Supports with limit** — independent evaluations confirm strong quality gains without CFG's prompt-collapse bias, *with three verified limits*: (a) requires selecting the right degradation gap (Dilip et al. 2026 find the weak checkpoint must come from a low-entropy / compatible-error regime, not an untrained epoch-1 checkpoint); (b) pure Autoguidance improves *legality/quality* more than *ask sharpness* (may need mild hybridization if extreme high-ask calibration is desired); (c) `2×` model VRAM/FLOPs during inference (minor at 17M parameters: ~68 MB per fp32 checkpoint).
  4. *Continued or pivoted?* **Continued** — actively extended into diffusion language models in 2025–2026 (internal probes / in-situ self-correction).
- **Classification:** **Zero-training sampling replacement** (uses already-saved earlier matched-epoch checkpoint from the same 17M run; strictly non-overlapping with all `ask = n/a` CFG variants, and uniquely capable of boosting **unguided `ask = None` legality** too!).
- **Requires `ask = None` branch?** **No!** Both strong and weak checkpoints receive the exact same ask (either `ask = 0.53` or `ask = None`).

---

### 2.2 Training-Time Conditioning / Guidance Changes (Requiring a New 17M Colab Run)

#### H. Guidance-Free Training for Masked Diffusion (Masked GFT)
- **Primary source:** Chen, Jiang, Zheng, Chen, Su & Zhu (ICML 2025, `arXiv:2501.15420`, *"Visual Generation Without Guidance"*, Section 3.3 *"GFT for AR and Masked Models"*).
- **Mechanism:** Eliminates runtime two-branch CFG by conditioning the model on a **pseudo-temperature scalar** $\beta = \frac{1}{1+s} \in (0, 1]$ alongside the task condition $c$ (in our fixed-width header, e.g., an extra 2-decimal temperature token or conditioning embedding). During training, the network blends conditional logits at $\beta$ with its own unconditional branch inside a unified maximum-likelihood cross-entropy objective so that at inference time a **single forward pass** at chosen $\beta$ produces the guided distribution directly—cutting sampling FLOPs in half and keeping logits calibrated on-manifold.
- **4-Point Currency Check:**
  1. *Superseded?* Concurrent with Model-Guidance (`2502.12154`), but GFT (`2501.15420`) is explicitly derived for **discrete cross-entropy masked/AR models** (Section 3.3) whereas MG targets continuous score/flow models.
  2. *Cited by whom?* ICML 2025; cited by independent efficiency and guidance-free diffusion papers in 2025–2026.
  3. *Positive or negative?* **Supports with limit** — cuts inference compute by 2× and matches CFG Pareto curves in authors' benchmarks, *but* independent reviews note two limits: (a) altered joint training objective can be more optimization-sensitive than standard MLE; (b) **no verified public benchmark on BPE masked text diffusion language models yet** (tested on continuous image diffusion and MaskGIT-style visual tokens).
  4. *Continued or pivoted?* **Continued** — guidance-free amortized training is an active 2025–2026 thread, though mostly validated in visual generation so far.
- **Classification:** **Training-time conditioning/guidance change** (new 17M Colab run).
- **Requires `ask = None` branch?** **Training only (Yes during training, No at inference)**.

#### I. Pure Conditional Training Without CFG (`ask_dropout = 0`, `g = 1.0`) + Stronger Ask Conditioning
- **Primary sources:** Synthesized from discrete CFG failure analyses (Schiff et al. `2412.10193`, He et al. `2506.10971`, Lee et al. `2502.06079`, Hasan et al. `2601.10403`) + our own 17M architecture audit (`code/docs/ettin-encoder-diffusion.md`: `3.97M` non-vocab parameters, 3-token ask header out of 644 tokens = `0.47%` of sequence length, `15%` `ask_dropout`).
- **Mechanism:** Drop runtime CFG entirely (`g = 1.0` always) and train purely conditionally (`ask_dropout = 0.0`, or keep only a small `5%` dropout if unconditional Stage 3 Mask Lab infill is still desired). Pair with architectural conditioning that cannot be ignored by a 7-layer, `±64` local-window encoder (note: layers `[1, 2, 4, 5]` have `±64`-token sliding windows, so tokens past position 64—i.e., **Pokémon 1 through Pokémon 5**—cannot even attend directly to the 3-token ask header except on global layers `[0, 3, 6]`!). Injecting the continuous ask into **every layer** (e.g., adaptive LayerNorm / AdaLN-Zero or a dedicated broadcast ask token / cross-attention conditioning) removes the structural reason the 17M model under-attends to the ask header at `g = 1.0`, eliminating the need for destructive `g = 2.0` extrapolation while improving unguided legality and diversity.
- **4-Point Currency Check:**
  1. *Superseded?* Not a single paper; AdaLN-Zero conditioning (DiT, Peebles & Xie 2023) is standard across diffusion transformers, while the decision to abandon heuristic discrete CFG in favor of pure conditional models + inference-time ReMDM/SMC reflects the 2025–2026 field pivot (`2502.06079`, `2503.00307`, `2601.10403`).
  2. *Cited by whom?* Confirmed across both discrete diffusion theory and practical dLLM deployments (LLaDA/Dream routinely evaluate at `cfg_scale = 0`, i.e., unguided conditional `g = 1.0`, because heuristic CFG often hurts structured generation).
  3. *Positive or negative?* **Supports** — directly addresses the root cause (`±64` local-window ask dilution + `15%` null-branch tax) rather than patching weak conditioning with off-manifold logit extrapolation.
  4. *Continued or pivoted?* **Continued** — standard best practice when paired with inference-time compute scaling (ReMDM / SMC).
- **Classification:** **Training-time conditioning/guidance change** (new 17M Colab run; note that Stage 3 Mask Lab uses `ask = n/a`, so retaining either a tiny `5%` null-ask rate or a dedicated learnable null embedding preserves Mask Lab compatibility without relying on `g = 2.0` CFG).
- **Requires `ask = None` branch?** **No** (for generation; optional `5%` null-ask only if Mask Lab `ask = n/a` compatibility is required).

#### J. Discrete Predictor Guidance (Nisonoff et al.) & Uniform Discrete Diffusion (UDLM, Schiff et al.)
- **Nisonoff et al. (ICLR 2025, `arXiv:2406.01572`, *"Unlocking Guidance for Discrete State-Space Diffusion and Flow Models"*):**
  - *Mechanism:* Adjusts CTMC transition rates by predictor likelihood ratios $p_\phi(y \mid \tilde{x}, t) / p_\phi(y \mid x, t)$, using a first-order Taylor approximation in embedding space to reduce per-step cost from $\mathcal{O}(D \times S)$ to $\mathcal{O}(1)$ forward+backward pass of a **noisy-state predictor $p_\phi(y \mid x_t, t)$** (e.g., a separate noisy-state Foul Play win-rate regressor + Showdown legality classifier).
  - *4-Point Currency Check:* (1) **Partially superseded for unbiased sampling** by SMC/DFKC (`2502.06079`, `2601.10403`) because Taylor-approximated rate ratios still suffer approximation error and discrete-simplex bias at high guidance scales; (2) Widely cited by independent groups (Schiff et al. `2412.10193`, Lee et al. `2502.06079`, Hasan et al. `2601.10403`, molecular/protein labs); (3) **Supports with limit** — strong on small-vocab DNA/molecules, but Taylor linearization over a **50,280-token BPE vocabulary** introduces large quantization error and requires training a separate time-conditioned noisy-state predictor $p_\phi(\text{win\_rate} \mid x_t, t)$; (4) **Continued** as a building block inside discrete SMC/FK proposals rather than standalone Taylor guidance.
  - *Classification:* **Training-time auxiliary predictor required** (training a noisy-state predictor $p_\phi(y \mid x_t, t)$) + CTMC sampler rewrite. **Does NOT require `ask = None` branch** (replaces CFG with external predictor guidance, though better used as a potential inside FK Steering / DFKC than standalone Taylor approximation).
- **Schiff et al. (ICLR 2025, `arXiv:2412.10193`, *"Simple Guidance Mechanisms for Discrete Diffusion Models"* — D-CFG & UDLM):**
  - *Mechanism:* Formalized D-CFG $p_\gamma(z_s \mid z_t, y) \propto p_\theta(z_s \mid z_t, y)^\gamma p_\theta(z_s \mid z_t, \varnothing)^{1-\gamma}$ (already mathematically equivalent to our current `apply_cfg_and_forbid_mask`!) and proposed Uniform Diffusion Language Models (UDLM) so tokens can be edited throughout reverse diffusion.
  - *4-Point Currency Check:* (1) **UDLM effectively superseded for large-vocab text editing by ReMDM (`2503.00307`)** from the *exact same Cornell lab*, because ReMDM gives absorbing MDLMs iterative token editing without uniform noise's vocabulary-size degradation; (2) Widely cited by independent groups (`2502.06079`, `2507.08965`, `2601.10403`); (3) **Supports with major limit** — ICLR 2025 reviews and subsequent evaluations confirm UDLM degrades on large NLP vocabularies (50k BPE) relative to absorbing masking, and naive D-CFG suffers bias/collapse at high $\gamma$; (4) **Pivoted** — even the authors pivoted from UDLM to **ReMDM** (`2503.00307`) for large-vocabulary discrete diffusion.
  - *Classification:* **Do NOT adopt UDLM** for our 50,280-token BPE stack; adopt its successor **ReMDM** (`2503.00307`) instead.

---

### 2.3 Evaluated and Dropped / Not Recommended for 17M BPE Masked Text Diffusion

| Method & Primary Source | 4-Point Currency Check Summary | Why Dropped / Not Recommended Here |
| :--- | :--- | :--- |
| **CFG-Zero\*** (Fan et al., 2025, `arXiv:2503.18886`) | (1) Complemented by Rectified-CFG++ (`2510.07631`); (2) Cited in flow-matching image/video work (SD3.5/Flux/Wan-2.1); (3) **Supports with limit** (continuous ODE velocity only; zero-init step count architecture-sensitive); (4) **Continued in continuous flow matching**, zero discrete text adaptation. | Its core optimized scalar $s^*$ solves a least-squares inner product on continuous ODE velocity vectors $v_c, v_u \in \mathbb{R}^d$; it has no valid probabilistic meaning on 50,280-way categorical log-probabilities. Its second half (*Zero-Init* = skipping CFG on initial steps) is already strictly generalized for masked diffusion by **Limited-Interval / Rojas late-stage guidance**. |
| **APG (Adaptive Projected Guidance)** (Sadat et al., ICLR 2025, `arXiv:2410.02416`) | (1) Competes with CFG++/GFT; (2) Widely cited in continuous vision diffusion; (3) **Supports with limit** (parallel/orthogonal split fixes RGB color oversaturation; can dampen multi-object prompt adherence); (4) **Continued in vision**, zero discrete text verification. | Parallel vs. orthogonal vector projection relies on Euclidean geometry of continuous score/pixel spaces (`log p` logits are shift-invariant by any constant vector $\mathbf{1}$, so dot-product projection onto `logits_cond` is arbitrary and unverified on categorical simplices). |
| **CFG++** (Chung et al., ICLR 2025, `arXiv:2406.08070`) & **Rectified-CFG++** (Saini et al., NeurIPS 2025, `arXiv:2510.07631`) | (1) Rectified-CFG++ updates CFG++ for rectified flows; (2) Widely cited in vision/DDIM inversion; (3) **Supports with limit** (relies on continuous score-matching manifold & Tweedie DDIM/RF update); (4) **Continued in continuous image/video**, no discrete MDLM transfer. | Reformulates DDIM/rectified-flow noise re-injection using unconditional noise + guided denoised mean; has no direct analogue in absorbing masked-token replacement. |
| **Model-Guidance (MG)** (Tang et al., 2025, `arXiv:2502.12154`) | (1) Concurrent with GFT (`2501.15420`); (2) Cited in continuous image diffusion (ImageNet-256 FID 1.34); (3) **Supports with limit** (training-objective sensitivity; continuous score/flow formulation only); (4) **Continued in vision**, unverified in discrete BPE text MDLM. | Strictly dominated for our discrete masked stack by **Masked GFT** (`2501.15420` Section 3.3), which explicitly derives the discrete cross-entropy masked-model objective. |
| **UDLM (Uniform Discrete Diffusion)** (Schiff et al., ICLR 2025, `arXiv:2412.10193`) | (1) **Superseded for large-vocab editing by ReMDM (`2503.00307`)** from the same lab; (2) Widely cited; (3) **Supports with limit** (strong on small vocabularies, degrades at 50k NLP vocab); (4) **Pivoted** toward ReMDM. | Uniform token corruption over a 50,280-token BPE vocabulary degrades perplexity and requires full retraining; ReMDM achieves token self-correction zero-shot on our absorbing MDLM. |

---

## Part 3: Master Comparison Table & Recommended Experimental Ladder

| Candidate Method | Category | Non-Overlapping w/ Sampling-Only CFG Plan? | Still Needs `ask = None` Branch? | 4-Point Currency Check | Expected Impact on Guided Diversity & Legality (17M BPE MDLM) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Decoupled Confidence + Top-2 Margin Unmasking** (`2502.06768`, `2508.15487`) | **Zero-training** (2–5 lines) | **Yes** | **No** at `g = 1.0` (Yes if paired w/ guided draws) | **Pass** — unsuperseded, independently validated (`<7% → ~90%` Sudoku), active 2026 standard | **High diversity gain, medium-high legality gain:** immediately breaks `softmax(guided)` unmasking-order hijack and resolves easy structural constraints before ambiguous slots. |
| **Remasking Discrete Diffusion (ReMDM / P2)** (`2503.00307`, `2502.03540`) | **Zero-training** (plug-in sampler) | **Yes** | **No** (single conditional branch `g = 1.0`) | **Pass** — NeurIPS 2025, supersedes UDLM for 50k-vocab editing, actively continued through 2026 | **Very high legality gain + zero CFG mode collapse:** leverages our checkpoint's `92.6%` infill strength to erase and repair duplicate items, >66 Stat Points, and BPE splices without tables. |
| **Same-Run Early-Epoch Autoguidance** (`2406.02507`, Apple 2026) | **Zero-training** (uses saved ep. 5/10 ckpt) | **Yes** | **No** (both branches use same ask, or both `ask = None`) | **Pass w/ limit** — NeurIPS 2024 Runner-Up, extended to 1.7B dLM (2026); needs good weak-ckpt gap | **Raises BOTH unguided & conditional legality without ask-mode collapse:** pushes away from early-epoch illegal errors while preserving full species diversity. |
| **Discrete Ask-CADS (Condition-Annealed Ask)** (`2310.17347`) | **Zero-training** (header jitter schedule) | **Yes** | **No** at `g = 1.0` (Yes if `g > 1`) | **Pass w/ limit** — ICLR 2024, independently verified for diversity; calibrate noise decay carefully | **High diversity gain, neutral-to-positive legality:** exploits existing `±1/48` ask-noise training so early species diversify across win-rate neighbors before annealing to exact target ask. |
| **Adaptive Low-Confidence Masking CFG (A-CFG)** (`2505.20199`) | **Zero-training** (dynamic re-mask baseline) | **Yes** | **No** (dynamic re-masked canvas replaces static `n/a`) | **Pass w/ limit** — NeurIPS 2025 (`+3.9` GPQA on LLaDA), limited independent diversity tests so far | **Moderate legality gain, less early collapse than static CFG:** targets guidance strictly onto uncertain tokens; still `2×` NFE and needs threshold tuning. |
| **SMC-Debiased Discrete CFG / DFKC / Nested SMC** (`2502.06079`, `2601.10403`, `2608.20123`) | **Zero-training** (Tier 2: `K = 4–16` particles) | **Yes** | **Yes** (CFG-debiasing); **No** (potential/reward FK steering) | **Pass (2026 SOTA)** — multi-group consensus; `2502.06079` + `2601.10403` + `2608.20123` fix bootstrap SMC bias | **Highest ceiling on both legality & calibrated diversity:** removes D-CFG partition-function bias and prevents mode collapse via partial resampling (`K×` inference compute). |
| **Late-Stage / Limited-Interval Masked CFG** (`2404.07724`, `2507.08965`, `2509.22007`) | **Zero-training** (interval schedule) | **Overlaps** pass-scheduled CFG (specifies *late-only* shape) | **Yes** (during guided interval only) | **Pass** — NeurIPS 2024 + ICLR 2026 + masked-diffusion proofs (`2506.10971`, `2507.08965`) | **Restores global diversity vs. constant CFG:** keeping `g = 1.0` for the first 30–60% of unmasking prevents early double-exponential mode suppression. |
| **Pure Conditional Training (`ask_dropout = 0`) + Per-Layer Ask Conditioning (AdaLN)** | **Training-time** (new 17M Colab run) | **Yes** | **No** (optional 5% null only for Mask Lab) | **Pass** — addresses root architectural cause (`±64` local-window ask dilution + 15% null tax) | **Raises base `g = 1.0` legality & calibration:** removes need for `g = 2.0` extrapolation; pairs cleanly with ReMDM or SMC at inference. |
| **Masked Guidance-Free Training (Masked GFT)** (`2501.15420` §3.3) | **Training-time** (new 17M Colab run) | **Yes** | **Training only** (No at inference) | **Pass w/ limit** — ICML 2025, explicitly derived for masked CE; unverified on BPE text MDLMs | **2× faster inference & calibrated single-pass control**, but higher training-recipe risk than pure conditional + ReMDM. |

### Recommended Concrete Execution Order on the Frozen 17M WSD-Cooled Pretrained Ettin Checkpoint

1. **Zero-training Phase A (cheap, single-trajectory, apples-to-apples against our current Stage 2 baseline):**
   - **Arm 1 — Decoupled Conditional Top-2 Margin Unmasking (`g = 1.0` and late-interval `g = 1.5`):** Replace `conf = softmax(guided)[x0]` with `margin = p_cond_top1 - p_cond_top2` (plus optional non-`[PAD]` priority check) so unmasking order is completely decoupled from CFG.
   - **Arm 2 — ReMDM Remasking Loop at `g = 1.0` (zero CFG):** Run 17M conditional (`ask = 0.53, g = 1.0`) with a ReMDM confidence-remasking schedule (e.g. `steps = 324` draft + `128–324` remask-refine passes) to test whether our checkpoint's `92.6%` infill legality transfers to blank-canvas generation with full species diversity.
   - **Arm 3 — Same-Run Early-Epoch Autoguidance (`ask = 0.53` and `ask = None`):** Guide the best WSD-cooled checkpoint using its own saved epoch-5 or epoch-10 EMA checkpoint (`g ∈ {1.25, 1.5, 2.0}`) with decoupled margin ordering, checking whether unguided and conditional legality jump without collapsing `effective_species`.
   - **Arm 4 — Discrete Ask-CADS + Late-Interval Guided Draws (optional cheap check):** Jitter the ask header early (`σ_0 = 0.10 → 0`) while keeping `g = 1.0` early and testing gentle late-interval guidance (`t < 0.5`).
2. **Zero-training Phase B (if Phase A raises diversity cleanly but high-ask win-rate sharpness still lags):**
   - **Arm 5 — Partial-Resampling Discrete SMC / DFKC (`K = 8` particles):** Debias `ask = 0.53` vs. `n/a` guidance via exact discrete importance weights (`2502.06079` / `2601.10403` / `2608.20123`) paired with ReMDM remasking so particles can recover from early discrete commitments.
3. **Training-time Phase C (only for the next 17M Colab training run, after Phase A/B measurements):**
   - Prioritize **per-layer ask conditioning (broadcast / AdaLN across all 7 ModernBERT layers) + pure conditional training (`g = 1.0`, small `5%` null-ask only for Mask Lab)** over Masked GFT (`2501.15420`), because fixing the `±64` sliding-window ask-visibility bottleneck and evaluating with decoupled margin + ReMDM/SMC directly attacks both unguided legality and guided mode collapse with lower optimization risk.

---

## Primary References (Verified arXiv / Conference Sources)

- **Bradley & Nakkiran (2024, TMLR):** *Classifier-Free Guidance is a Predictor-Corrector* — `arXiv:2408.09000`.
- **Chen, Jiang, Zheng, Chen, Su & Zhu (ICML 2025):** *Visual Generation Without Guidance* (GFT; Section 3.3 masked/AR cross-entropy) — `arXiv:2501.15420`.
- **Chidambaram, Gatmiry, Chen, Lee & Lu (NeurIPS 2024):** *What does guidance do? A fine-grained analysis in a simple setting* — NeurIPS 2024.
- **Chung, Kim, Park, Nam & Ye (ICLR 2025):** *CFG++: Manifold-constrained Classifier Free Guidance for Diffusion Models* — `arXiv:2406.08070`.
- **Dilip et al. (Apple MLR, Sep 2026):** *How Guide Your Language Flow* (Probe guidance & autoguidance analysis on 1.7B dLM).
- **Fan, Zheng, Yeh & Liu (2025):** *CFG-Zero\*: Improved Classifier-Free Guidance for Flow Matching Models* — `arXiv:2503.18886`.
- **Hasan, Ohanesian, Gazizov, Bengio, Aspuru-Guzik, Bondesan, Skreta & Neklyudov (Jan 2026):** *Discrete Feynman-Kac Correctors* (DFKC) — `arXiv:2601.10403`.
- **He, Rojas & Tao (June 2025):** *What Exactly Does Guidance Do in Masked Discrete Diffusion Models* — `arXiv:2506.10971`.
- **Jin et al. (ICLR 2026):** *Stage-wise Dynamics of Classifier-Free Guidance in Diffusion Models* — `arXiv:2509.22007`.
- **Karras, Aittala, Kynkäänniemi, Lehtinen, Aila & Laine (NeurIPS 2024):** *Guiding a Diffusion Model with a Bad Version of Itself* (Autoguidance) — `arXiv:2406.02507`.
- **Kim, Shah, Kontonis, Kakade & Chen (ICML 2025):** *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions* (Top-k probability margin) — `arXiv:2502.06768`.
- **Kynkäänniemi, Aittala, Karras, Laine, Aila & Lehtinen (NeurIPS 2024):** *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models* — `arXiv:2404.07724`.
- **Lee, Jeha, Frellsen, Liò, Albergo & Vargas (2025):** *Debiasing Guidance for Discrete Diffusion with Sequential Monte Carlo* — `arXiv:2502.06079`.
- **Li, Yan, Tsai, Zhang, An, Guo & Gao (NeurIPS 2025):** *Adaptive Classifier-Free Guidance via Dynamic Low-Confidence Masking* (A-CFG) — `arXiv:2505.20199`.
- **Nie et al. (2025):** *Large Language Diffusion Models* (LLaDA) — `arXiv:2502.09992`.
- **Nisonoff, Xiong, Allenspach & Listgarten (ICLR 2025):** *Unlocking Guidance for Discrete State-Space Diffusion and Flow Models* — `arXiv:2406.01572`.
- **Peng, Bezemek, Patel, Rector-Brooks, Yao, Bose, Tong & Chatterjee (2025):** *Path Planning for Masked Diffusion Model Sampling* (P2) — `arXiv:2502.03540`.
- **Rojas, He, Lai, Takida, Mitsufuji & Tao (2025/2026):** *Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact* — `arXiv:2507.08965`.
- **Sadat, Buhmann, Bradley, Hilliges & Weber (ICLR 2024):** *CADS: Unleashing the Diversity of Diffusion Models through Condition-Annealed Sampling* — `arXiv:2310.17347`.
- **Sadat, Hilliges & Weber (ICLR 2025):** *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models* (APG) — `arXiv:2410.02416`.
- **Saini et al. (NeurIPS 2025):** *Rectified-CFG++ for Flow Based Models* — `arXiv:2510.07631`.
- **Schiff, Sahoo, Phung, Wang, Boshar, Dalla-Torre, de Almeida, Rush, Pierrot & Kuleshov (ICLR 2025):** *Simple Guidance Mechanisms for Discrete Diffusion Models* (D-CFG & UDLM) — `arXiv:2412.10193`.
- **Singhal, Horvitz, Teehan, Ren, Yu, McKeown & Ranganath (ICML 2025):** *A General Framework for Inference-time Scaling and Steering of Diffusion Models* (FK Steering) — `arXiv:2501.06848`.
- **Tang, Bao, Chen & Guo (2025):** *Diffusion Models without Classifier-free Guidance* (Model-Guidance) — `arXiv:2502.12154`.
- **University of Amsterdam (Aug 2026):** *Discrete Diffusion Inference-Time Control with Nested Sequential Monte Carlo* (NSMC / FA-NSMC) — `arXiv:2608.20123`.
- **Wang, Schiff, Sahoo & Kuleshov (NeurIPS 2025):** *Remasking Discrete Diffusion Models with Inference-Time Scaling* (ReMDM) — `arXiv:2503.00307`.
- **Ye, Xie, Zheng, Gao, Wu, Jiang, Li & Kong (2025):** *Dream 7B: Diffusion Large Language Models* — `arXiv:2508.15487`.
