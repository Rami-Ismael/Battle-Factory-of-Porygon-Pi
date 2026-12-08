# Why Modern Discrete Text Diffusion Models Dropped Classifier-Free Guidance (and Which Reasons Transfer to Scalar Win-Rate Conditioning)

**Date:** 2026-12-08  
**Scope:** Primary-source literature and codebase audit (2024–2026) supporting the roadmap for preventing guided mode collapse and raising unguided legality in our pretrained Ettin 17M Byte-Pair Encoding (BPE) masked text diffusion generator (`jhu-clsp/ettin-encoder-17m`, `644`-token fixed-width JSON canvas).

---

## Executive Verdict

**Every 2025–2026 frontier discrete text diffusion model has dropped inference-time Classifier-Free Guidance (CFG) for text (`cfg_scale = 0.0`, single-pass conditional sampling `g = 1.0`), even when the exact same transformer weights keep CFG turned ON (`2.0–4.0`) for image tokens.** Across **LLaDA 8B** (main evaluations and Instruct), **LLaDA 1.5**, **Dream 7B**, **MMaDA 8B** (text branch), **LaViDa**, **Fast-dLLM**, **SDAR-1.7B**, **LLaDA 2.0 / LLaDA-2.1-mini**, **FLARE-4B**, **DiffusionGemma-26B**, **Uno-0.9B / Uno-7B**, and **Basil 1B**, the field converged on **pure conditional training + post-training alignment (Supervised Fine-Tuning (SFT), Variance-Reduced Preference Optimization (VRPO), Reinforcement Learning with Verifiable Rewards (RLVR), or Guided Denoiser Self-Distillation (GDSD)) + confidence/entropy/editing or speculative single-pass decoding**.

**Crucial distinction for our pretrained Ettin 17M Pokémon team generator:** Only **half** of the reasons behind this industry shift transfer directly to our setup:

- **What transfers directly (arguing strongly against constant static `g = 2.0` CFG):**
  1. **Early-step absorbing-diffusion corruption (proved mathematically by Rojas et al., ICLR 2026):** Applying high static CFG when most of the `324` value slots are `[MASK]` triggers premature, irreversible over-confident commits and imbalanced transitions—driving mode collapse, off-manifold BPE subword splices, and global constraint violations (mirroring vanilla CFG *degrading* Sudoku by `-1.0` pt and Countdown by `-1.1` pts in Adaptive CFG, NeurIPS 2025).
  2. **Discrete `50,368`-token simplex distortion on hard syntax/arithmetic constraints:** Unlike `512×512` Vector-Quantized (VQ) image tokens, a single distorted BPE subword or Stat Point digit invalidates an entire Showdown team.
  3. **`2×` sampling compute and activation memory** per denoising step.
- **What does NOT automatically transfer (the low-bandwidth scalar warning):**
  1. **Prompt bandwidth asymmetry:** Chat and code Diffusion Large Language Models (dLLMs) condition on `20–500+` semantic prompt tokens that naturally dominate self-attention at `g = 1.0`. Our target win-rate ask is only **3 tokens out of 644 (`0.47%` of sequence length)** (`[' 0', '.', '53']` inside `Target win rate vs top meta teams: 0.53.`), mathematically much closer to **class- or property-conditioned discrete diffusion** (ImageNet, QM9 molecules, DNA classes) where Schiff et al. (ICLR 2025) and unified multimodal models (`MMaDA 8B`, `LLaDA2.0-Uni`) still rely on guidance or stronger conditioning.
  2. **Local sliding-window attention blind spot:** In `ettin-encoder-17m` (`L = 7`), four of seven layers (`[1, 2, 4, 5]`) use `±64`-token local sliding-window attention; Pokémon slots `2–6` can attend to the 3-token ask header only in global layers `[0, 3, 6]`.
  3. **No OOD prompt-masking bug in our repo, and a Stage 3 infill tradeoff:** Unlike LLaDA's unsupervised `un_x[prompt] = [MASK]` mismatch, our trainer already trains an in-distribution fixed-width 3-token null header (`n/a`, `15%` dropout). Setting `ask_dropout = 0.0` would also remove `n/a` from training, affecting Mask Lab `ask = n/a` infill evaluation unless handled explicitly.

**Bottom-line recommendation:** Stop treating constant full-trajectory `g = 2.0` CFG as the default steering mechanism. Test unguided / pure conditional sampling (`g = 1.0`) and late-stage annealed or mild CFG first, track **ask-versus-got error alongside unguided legality** when ablating `ask_dropout` (comparing `0%` vs. a small infill-preserving `5%` vs. `15%`), and if a 3-token text prefix proves too weak at `g = 1.0`, strengthen conditioning via **per-layer Adaptive Layer Normalization (AdaLN-Zero)**, **single-pass verifier Reinforcement Learning / Guided Denoiser Self-Distillation (GDSD)**, or **test-time verifier/particle steering** rather than cranking static absorbing-MDLM CFG back up.

---

## 1. Empirical Benchmark Evidence When Authors Ablated Text CFG (2024–2026)

Early masked text diffusion papers (late 2024 – early 2025) borrowed Classifier-Free Guidance from image diffusion via **unsupervised prompt masking** (`un_x[prompt] = [MASK]`). When evaluated closely across both base likelihood-scoring tasks and instruction-tuned generative reasoning/constraint tasks, a stark pattern emerged: static text CFG yielded small gains on base multiple-choice log-likelihood scoring, but **stalled or actively hurt multi-step generative reasoning, global constraint satisfaction, and code**, while doubling inference latency.

### 1.1 Scaling up Masked Diffusion Models on Text — SMDM (Nie et al., ICLR 2025, `arXiv:2410.18514`)

SMDM introduced *unsupervised Classifier-Free Guidance* for Masked Diffusion Language Models (MDLMs), obtaining unconditional logits by replacing prompt tokens with `[MASK]` rather than training with explicit null-condition dropout. Its Table 1 ablation on a `220M`-parameter base MDM evaluated eight **zero-shot multiple-choice / completion likelihood tasks**:

| Benchmark (SMDM 220M Base, Table 1) | Without CFG (`w = 0`) | With Unsupervised CFG | Delta |
| --- | :---: | :---: | :---: |
| ARC-Easy | `37.42` | `39.02` | `+1.60` |
| BoolQ | `61.50` | `62.17` | `+0.67` |
| HellaSwag | `33.46` | `34.10` | `+0.64` |
| OpenBookQA | `27.00` | `34.20` | `+7.20` |
| PIQA | `60.34` | `60.39` | `+0.05` |
| RACE | `29.28` | `30.81` | `+1.53` |
| SIQA | `36.95` | `37.41` | `+0.46` |
| LAMBADA | `36.00` | `40.99` | `+4.99` |

**Key scope limitation:** Every benchmark in SMDM Table 1 scores short zero-shot likelihoods on an unaligned `220M` base model. For multi-step mathematical generation (`GSM8K`), SMDM relied on **Supervised Fine-Tuning (SFT)** on augmented reasoning data rather than high inference-time CFG.

### 1.2 Large Language Diffusion Models — LLaDA 8B (Nie et al., 2025, `arXiv:2502.09992`)

LLaDA 8B carried SMDM's unsupervised prompt-masking CFG into its sampler (`logits = un_logits + (cfg_scale + 1) * (logits - un_logits)`) and reported a dedicated ablation in **Appendix B.3, Table 6** on **LLaDA 8B Base**, grid-searching `cfg_scale ∈ {0, 0.5, 1, 1.5, 2}` per task:

| Benchmark (LLaDA 8B Base, Appendix B.3 Table 6) | Without CFG (`cfg_scale = 0.0`) | Best Grid-Searched CFG | Delta |
| --- | :---: | :---: | :---: |
| ARC-Challenge | `45.9` | `47.9` | `+2.0` |
| HellaSwag | `70.5` | `72.5` | `+2.0` |
| TruthfulQA | `46.1` | `46.4` | `+0.3` |
| WinoGrande | `74.8` | `74.8` | `0.0` |
| GPQA | `25.2` | `26.1` | `+0.9` |
| PIQA | `73.6` | `74.4` | `+0.8` |

**What LLaDA actually shipped in practice:** Despite those `+0.0` to `+2.0` gains on per-task tuned base likelihood scoring, LLaDA **omitted CFG from all main benchmark tables** (citing fair comparison against autoregressive baselines) and set **`cfg_scale = 0.0` as the default** in `ML-GSAI/LLaDA`'s `generate.py` and benchmark evaluation harnesses (`GSM8K`, `HumanEval`, `MBPP`, and chat/Instruct scripts). Static CFG distorted token probability trajectories on syntax-sensitive code and multi-step math generation while doubling forward-pass cost.

### 1.3 Adaptive Classifier-Free Guidance — A-CFG (Li et al., NeurIPS 2025, `arXiv:2505.20199`)

A-CFG directly audited **vanilla static CFG** on instruction-tuned **LLaDA-8B-Instruct** across math, graduate science, and **global constraint-satisfaction planning** benchmarks (Table 1):

| Benchmark (LLaDA-8B-Instruct, A-CFG Table 1) | No CFG (`0.0`) | Vanilla Static CFG | Delta (Static vs. None) | Adaptive CFG (A-CFG) |
| --- | :---: | :---: | :---: | :---: |
| GSM8K (multi-step math) | `70.7` | `70.8` | `+0.1` (flat at `2×` cost) | `73.5` |
| GPQA (science reasoning) | `26.1` | `29.4` | `+3.3` | `33.3` |
| **Sudoku (global slot constraints)** | **`35.0`** | **`34.0`** | **`-1.0` (hurts)** | **`42.0`** |
| **Countdown (exact arithmetic constraint)** | **`15.3`** | **`14.2`** | **`-1.1` (hurts)** | **`15.8`** |

**Why this table is directly diagnostic for Pokémon team generation:** Sudoku (non-duplicating global slot constraints across a fixed grid) and Countdown (exact integer arithmetic constraint) are the closest public benchmarks to Pokémon Champions Regulation M-B legality (`item used more than once`, `species used more than once`, and `Stat Points over 66`). On both tasks, **vanilla static CFG actively degraded accuracy relative to unguided `cfg_scale = 0.0`**. Li et al. diagnosed the cause: static prompt-masking CFG applies a blunt, uniform unconditional contrast across every step regardless of instantaneous per-token uncertainty, over-correcting already-constrained or ambiguous slots. A-CFG improved performance by dynamically re-masking *only* low-confidence tokens in the unconditional branch at each step—yet still paid `2×` inference compute per guided step, preventing adoption in throughput-focused production dLLMs.

### 1.4 Theory-Informed Discrete CFG Analysis (Rojas et al., Sony AI & Georgia Tech, ICLR 2026, `arXiv:2507.08965`)

*"Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact"* provided the first exact mathematical explanation of why naive static CFG breaks masked discrete diffusion:

1. **Early-stage guidance actively harms sample quality:** Analyzing exact sampling dynamics in masked discrete diffusion, Rojas et al. proved that applying strong CFG **early in the trajectory** (when most positions are `[MASK]`) produces **imbalanced transition rates** that force overly rapid, premature unmasking before sufficient context exists, locking in structural errors and collapsing sample fidelity.
2. **Late-stage guidance is beneficial:** Guidance applied *late* in denoising (once global context is partially established) sharpens conditional alignment without triggering premature commitment.
3. **Simplex transport distortion:** Naive logit extrapolation distorts categorical transition matrices; enforcing smooth transport (e.g., column normalization) stabilizes discrete CFG across ImageNet and QM9 molecular benchmarks.

### 1.5 Simple Guidance Mechanisms for Discrete Diffusion — D-CFG and UDLM (Schiff et al., ICLR 2025, `arXiv:2412.10193`)

Schiff et al. derived **Discrete Classifier-Free Guidance (D-CFG)** cleanly on discrete categorical transitions for both **absorbing Masked Diffusion Language Models (MDLMs)** and **Uniform-state Discrete Diffusion Language Models (UDLMs)**, testing on low-bandwidth class/property domains (**QM9** molecular properties, **Species** genomic classes, discretized **CIFAR-10**, and **Amazon** review sentiment). Two findings matter directly for our project:

1. **D-CFG works cleanly on low-bandwidth class/property conditioning** (where conditioning is a single class or scalar property rather than a long natural-language instruction).
2. **Uniform noise (UDLM) handles guidance far better than absorbing masking (MDLM):** Because UDLM perturbs tokens across the vocabulary rather than irreversibly unmasking from `[MASK]`, later denoising steps can **edit and revise** over-committed early tokens. Absorbing MDLM with monotonic carry-over (our current Ettin sampler) cannot undo an early CFG mistake.

### 1.6 Post-Training Alignment and KV-Cache Economics Replacing Text CFG (2025)

- **LLaDA 1.5 (Zhu et al., ACL 2025, `arXiv:2505.19223`):** Introduced **Variance-Reduced Preference Optimization (VRPO)** using antithetic sampling and optimal Monte Carlo timestep allocation to align LLaDA's *single-pass conditional policy* (`cfg_scale = 0.0`), improving GSM8K, HumanEval, MBPP, IFEval, and Arena-Hard with zero inference-time CFG overhead.
- **Dream 7B (Ye et al., 2025, `arXiv:2508.15487`, `DreamLM/Dream`):** Initialized from Qwen2.5-7B with context-adaptive token-level noise rescheduling; **does not expose a `cfg_scale` parameter at all** in its official `diffusion_generate()` API, relying entirely on pure conditional denoising (`g = 1.0`) plus entropy/margin remasking strategies.
- **MMaDA 8B (Yang et al., 2025, `arXiv:2505.15809`) & LLaDA2.0-Uni (InclusionAI, 2026, `arXiv:2604.20796`):** Inside a **single unified discrete diffusion transformer**, both models keep **text CFG OFF (`cfg_scale = 0.0`)** while turning **image CFG ON (`cfg_scale = 3.5` in MMaDA; `2.0–4.0` plus dual `cfg_text_scale` / `cfg_image_scale` in LLaDA2.0-Uni)**. Furthermore, MMaDA's follow-up unified RL (**UniGRPO**, `arXiv:2603.23500`) explicitly avoids CFG branching during RL rollouts to keep multi-round trajectories linear and tractable.
- **LaViDa (Li et al., ICLR 2026, `arXiv:2505.16839`) & Fast-dLLM (Wu et al., 2025, `arXiv:2505.22618`):** LaViDa introduced **prefix Key-Value (KV) caching** for multimodal-input text diffusion; Fast-dLLM introduced block-wise approximate KV caching (**DualCache**) and confidence-threshold parallel decoding for LLaDA and Dream. Both run at **`cfg_scale = 0.0`**: adding unsupervised prompt-masking CFG invalidates shared prompt KV prefixes, doubles KV memory, and doubles per-step FLOPs, erasing the parallel-decoding throughput advantage of discrete text diffusion.

---

## 2. 2026 Frontier Text Diffusion Audit: Basil 1B and Every Compared Peer Model

To check whether any 2026 frontier text diffusion architecture resurrected text CFG, we audited **Basil 1B** (`https://basil.rhinelab.ai/`, Miele et al., Rhine AI Lab, University of Basel, 2026) and every modern discrete/hybrid text diffusion model and scaling study in its benchmark comparisons. **Result: 100% of 2026 frontier text diffusion models operate without inference-time text CFG (`g = 1.0`, zero null-prompt dropout).**

| Model / Study (2025–2026) | Architecture & Diffusion Family | Uses Text CFG? | What Replaced CFG for Quality, Alignment & Control |
| --- | --- | :---: | --- |
| **Basil 1B** (Miele et al., Rhine AI Lab, 2026, `basil.rhinelab.ai`) | `1B` looped **uniform block diffusion** LM trained from scratch (`89B` tokens) | **No** (`g = 1.0`) | **Loopholing** (`arXiv:2510.19304`, ICLR 2026, latent bypass solving discrete sampling wall, `-61%` gen-PPL) + SFT & verified distillation soup + domain RL via **GDSD** (`arXiv:2605.29398`) + **Temporal Self-Distillation (TSD)** (`arXiv:2609.15177`) + entropy-bounded / Gated-OF decoding |
| **Sahoo et al. 2026** (ICML 2026, `arXiv:2602.15014`) | Scaling-law study up to `1.7B` comparing masked, uniform-state, and interpolating dLLMs | **No** (`g = 1.0`) | Pure conditional cross-entropy training (`+12%` FLOP efficiency); proves uniform-state diffusion beats AR and MDLM on GSM8K despite lagging in val perplexity |
| **Uno-0.9B / Uno-7B** (Sahoo et al., Sep 2026, `arXiv:2609.04010`) | Diffusion-augmented LLM decoupling base AR weights + distilled lightweight diffusion weights | **No** (`g = 1.0`) | **Diffusion distillation** + lossless **`Ψ-Spec` sampler** (`3×` speedup with zero AR quality loss; CFG would break lossless base-AR distribution matching) |
| **FLARE-4B** (Zhu et al., Adobe & Georgia Tech, Jun 2026, `arXiv:2606.01774`) | Hybrid-attention AR-to-diffusion conversion with token-equal AR+diffusion objective | **No** (`g = 1.0`) | High-quality transfer data + unified checkpoint supporting both AR speculative verify-and-draft and parallel diffusion denoising with hybrid-attention KV efficiency |
| **SDAR-1.7B** (JetAstra, `arXiv:2510.06303`) | Block-wise diffusion adapted from pretrained AR (outer AR blocks + inner parallel diffusion) | **No** (`g = 1.0`) | Block-wise bidirectional local attention + `low_confidence_dynamic` / static confidence-threshold remasking via `JetEngine` |
| **LLaDA-2.1-mini (16B MoE)** (InclusionAI / Ant Group, Feb 2026, `arXiv:2602.08676`; on LLaDA 2.0 `2512.15745`) | AR-converted Mixture-of-Experts (MoE) block diffusion via 3-phase block WSD | **No** in core text modes (visual CFG only in `LLaDA2.0-Uni`) | **Token-to-Token (T2T) self-editing** alongside Mask-to-Token (M2T) + configurable threshold decoding (Speedy vs. Quality Mode) + large-scale dLLM RL |
| **DiffusionGemma-26B** (Google DeepMind, Aug 2026, `arXiv:2608.00146`) | `25.2B` MoE (`3.8B` active) adapted from Gemma 4 (`256`-token parallel canvases, ~12 passes/block) | **No** (`g = 1.0`) | Two-stage supervised bidirectional denoising + **RL with sampler distillation** (`<10%` base token budget) + block-AR KV caching + entropy/confidence acceptance (`~1,500 tok/s` on H100) |
| **Dream 7B** (Ye et al., 2025, `arXiv:2508.15487`) | `7B` Qwen2.5-initialized absorbing masked diffusion LM | **No** (no `cfg_scale` arg in official repo) | Context-adaptive token-level noise rescheduling + entropy/margin remasking |
| **LLaDA 8B / LLaDA 1.5** (`2502.09992`, `2505.19223`) | `8B` from-scratch masked diffusion LM + VRPO post-training | **Dropped in main evals & Instruct (`0.0`)** | Base Table 6 had `+0.0` to `+2.0` on MC likelihood; dropped in Instruct/code/math and superseded by **VRPO** preference optimization |

### Clarification on "Guided" in Basil 1B's GDSD (`arXiv:2605.29398`)

The word **"Guided"** in **GDSD (*Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models*, Tang et al., 2026)** does **not** mean inference-time Classifier-Free Guidance. Instead, GDSD solves the intractable-likelihood and ELBO training-inference mismatch problem of dLLM Reinforcement Learning by constructing a closed-form, **reward-advantage-guided self-teacher** (from reverse-KL-regularized RL) and **distilling its logits directly into the single-pass conditional denoiser weights** via a normalization-free objective. Evaluated on LLaDA-8B and Dream-7B across math, coding, and planning, GDSD improved accuracy by up to **`+19.6%`** over ELBO-surrogate RL baselines while requiring **zero CFG and a single forward pass at inference time**.

### Three Structural Shifts That Made Text CFG Obsolete Across the 2026 Frontier

1. **Reversible editing / non-absorbing transitions replaced brute-force extrapolation:** Basil 1B (uniform block diffusion + Loopholing) and LLaDA-2.1 (M2T + T2T token editing) allow the denoiser to **fix its own early mistakes** instead of relying on CFG to force high-confidence early commits.
2. **Alignment moved from inference-time logit subtraction to weight-space post-training:** VRPO (LLaDA 1.5), GDSD (Basil 1B), RL with sampler distillation (DiffusionGemma-26B), and dLLM RL (LLaDA-2.1) bake verifiable correctness and instruction following directly into `p_θ(x_0 | x_t, c)` at `g = 1.0`.
3. **Throughput parity with autoregressive LLMs forbids `2×` passes and cache-breaking dual branches:** Block-AR KV caching (SDAR, DiffusionGemma, FLARE, LLaDA 2.0/2.1), prefix/DualCache (LaViDa, Fast-dLLM), and lossless speculative drafting (Uno `Ψ-Spec`) all require a single conditional forward pass.

---

## 3. The Text-vs-Image and Prompt-vs-Scalar Asymmetry

Why do unified discrete diffusion transformers (`MMaDA 8B`, `LLaDA2.0-Uni`) keep **`cfg_scale = 2.0–4.0` ON for image generation** while turning **`cfg_scale = 0.0` OFF for text** inside the exact same model weights? Four fundamental asymmetries explain the split—and reveal exactly where our scalar win-rate Pokémon generator sits between text and images:

1. **Conditioning Bandwidth (High-Bandwidth Prompt vs. Low-Bandwidth Class/Scalar):**
   - In chat, math, and code dLLMs, the prompt provides `20–500+` rich semantic tokens with tight lexical, syntactic, and logical constraints. Self-attention already locks tightly onto the prompt at `g = 1.0`; amplifying `(log p_cond - log p_uncond)` adds little new information while over-sharpening syntax.
   - In class- or short-caption-conditioned image generation (and property-conditioned molecules/DNA in Schiff et al.), a short label severely **under-constrains** `1,024` spatial visual tokens. Without guidance (or explicit reward distillation), unguided sampling drifts toward blurry, average-mode unconditional priors.
2. **Error Tolerance (Smooth Visual/VQ Manifolds vs. Exact Discrete Syntax & Rules):**
   - Visual VQ codebooks have smooth perceptual neighborhoods: pushing logits harder away from the unconditional average boosts contrast and object fidelity, and minor token perturbations remain visually plausible.
   - In a `50,280`-token BPE text vocabulary under exact formal rules (code syntax, Sudoku grids, Showdown team JSON), extrapolating logits outside the calibrated probability simplex easily triggers **repetition loops**, **mode collapse**, or **off-manifold BPE subword splices** where a single wrong token ruins parseability or legality.
3. **Unconditional Branch Validity (OOD Prompt Masking vs. Trained Null Conditioning):**
   - Image diffusion models (including MMaDA's T2I stage and LLaDA2.0-Uni's visual stage) explicitly train with caption/class dropout (`p_uncond ~ 10%`) so the unconditional distribution `p_θ(x | ∅)` is in-distribution.
   - Text dLLMs like SMDM and LLaDA 8B used *unsupervised* prompt masking (`un_x[prompt] = [MASK]`), feeding long blocks of masked prompt tokens that create an out-of-distribution unconditional branch during multi-turn or structured instruction decoding.
4. **Post-Training Alignment Coverage:**
   - Frontier text dLLMs undergo heavy SFT + preference/verifier RL (`VRPO`, `RLVR`, `GDSD`, sampler distillation) that aligns the `g = 1.0` conditional policy directly to target rewards, making inference-time CFG redundant.

---

## 4. Direct Transfer Matrix to Our Pretrained Ettin 17M Scalar Win-Rate Generator

Our **Pretrained Ettin 17M masked diffusion generator** (`jhu-clsp/ettin-encoder-17m`, `3.97M` non-vocab / `16.91M` total parameters, `L = 7`, `d = 256`, global attention on layers `[0, 3, 6]` and `±64` local sliding window on `[1, 2, 4, 5]`) generates a fixed-width **`644`-token JSON canvas** (`320` fixed scaffold tokens + `324` maskable value/padding slots on a `50,280`-token BPE vocabulary) conditioned on the 15-token header `Target win rate vs top meta teams: <ask>.` (`3`-token ask span `[' 0', '.', '53']` vs. fixed-width null `[' n', '/', 'a']`, trained with `15%` ask dropout and currently sampled with table-free confidence-order absorbing MDLM, monotonic carry-over, `guidance = 2.0`).

### Classification Matrix: What Transfers vs. What Does NOT

| Reason Frontier Text dLLMs Dropped CFG | Primary Evidence | Bucket for Our Ettin 17M Scalar-Ask Model | Concrete Consequence for Our Roadmap |
| --- | --- | :---: | --- |
| **1. Early-step static CFG causes premature over-confident unmasking & irreversible absorbing-MDLM lock-in** | Rojas et al. (ICLR 2026, `2507.08965`); A-CFG (`2505.20199`); Schiff et al. (`2412.10193`) | **(A) Applies directly** | Constant `g = 2.0` from step 1 (when all `324` slots are `[MASK]`) with zero token revision drives mode collapse (`effective_species` drop) and locks in early conflicting species/items/stats. |
| **2. Discrete `50k+`-vocab logit extrapolation breaks exact syntax, spelling & global arithmetic/uniqueness rules** | A-CFG (`Sudoku -1.0`, `Countdown -1.1`); LLaDA `cfg=0.0` on code/math; our own Stage 2 BPE splices | **(A) Applies directly** | Extrapolating `50,368`-way BPE logits produces invalid multi-token item/move splices (e.g., `"O Glass Berry"`) and breaks `Stat Points ≤ 66` and unique-item rules. |
| **3. `2×` inference FLOPs and activation memory per step** | Fast-dLLM (`2505.22618`); DiffusionGemma (`2608.00146`); `ettin_mdlm_sample.py` (`2B` concat) | **(A) Applies directly** | Dropping `g = 2.0` to single-pass `g = 1.0` immediately cuts sampling time and peak activation memory in half across Stage 1 legality epochs and Stages 4–5 battle grids. |
| **4. Post-training RL (`VRPO` / `GDSD` / sampler distillation) bakes alignment into `g = 1.0`** | LLaDA 1.5 (`2505.19223`); Basil 1B GDSD (`2605.29398`); DiffusionGemma (`2608.00146`) | **(A) Applies as target replacement (not yet present)** | We currently train with pure masked cross-entropy (no Showdown legality or Foul Play win-rate RL yet). Single-pass **GDSD** using our deterministic Showdown validator + Foul Play / ridge reward is the clean 2026 replacement for inference CFG. |
| **5. Unsupervised prompt-masking (`un_x[prompt] = [MASK]`) creates an OOD unconditional branch** | SMDM (`2410.18514`); LLaDA (`2502.09992`); A-CFG (`2505.20199`) | **(B) Does NOT apply** | Already eliminated by design in `ettin_mdlm_data.py` via fixed-width `n/a` header and `15%` `ask_dropout`. Our mode collapse is *not* an OOD-branch artifact. |
| **6. Prefix/block-AR KV-cache incompatibility** | LaViDa (`2505.16839`); Fast-dLLM (`2505.22618`); Uno (`2609.04010`); FLARE (`2606.01774`) | **(B) Mostly does NOT apply** | Our `644`-token canvas uses full bidirectional ModernBERT attention without AR block KV caching (though `2×` raw FLOPs still hurts directly under Reason 3). |
| **7. High-bandwidth prompt tokens already constrain generation tightly at `g = 1.0`** | MMaDA (`0.0` text vs. `3.5` image); LLaDA2.0-Uni; Dream 7B; Schiff et al. D-CFG (`2412.10193`) | **(B) Does NOT apply — CRITICAL RISK!** | **Our ask is only `3` tokens out of `644` (`0.47%`)**, and `4` of `7` layers in `ettin-encoder-17m` use `±64`-token local sliding windows that cannot directly attend to positions `9..11` from Pokémon slots `2–6`! |

### The Low-Bandwidth Scalar Trap (Why Pure `ask_dropout = 0.0` + `g = 1.0` Is Necessary to Test, Not Guaranteed Sufficient)

Because a `3`-token win-rate prefix in a `644`-token sequence is **low-bandwidth scalar conditioning** (analogous to class-conditioned ImageNet or property-conditioned QM9, not a `100`-token chat prompt), simply setting `ask_dropout = 0.0` and sampling at `g = 1.0` creates two concrete engineering risks that must be measured explicitly:

1. **Attention dilution / ask-ignoring (flat ask-versus-got error):** Without CFG amplifying `log p(x | ask) - log p(x | n/a)`, a `3.97M`-non-vocab transformer with local sliding windows in `4/7` layers may achieve high unguided legality and high diversity while barely moving actual Foul Play win rate across asks (`2/24` through `16/24`).
2. **Stage 3 Mask Lab `ask = n/a` compatibility:** Our pre-registered Stage 3 Mask Lab held-out infill benchmark (`code/docs/ettin-encoder-diffusion.md`) evaluates with **`ask = n/a`, `guidance = 1.0`**. Training strictly with `ask_dropout = 0.0` leaves `n/a` unseen at training time; testing `ask_dropout = 0.0` therefore requires either keeping a small infill-preserving dropout (e.g., `5%`) or evaluating Stage 3 with a fixed neutral ask if `0%` is chosen.

### Actionable Implications for Our Experiment Ladder

1. **Test decoding-time CFG fixes immediately on existing checkpoints (zero retraining cost):** Compare `g = 1.0` (single-pass conditional), mild `g = 1.25–1.5`, and **late-stage annealed CFG** (`g = 1.0` for the first `50%` of steps, ramping to `1.5–2.0` only after species/items stabilize, directly applying Rojas et al., ICLR 2026) on Stage 2 legality, `effective_species` diversity, and Stage 4 Foul Play ask-versus-got error.
2. **Evaluate `ask_dropout = 0.0` (pure conditional training) with mandatory calibration + Stage 3 guardrails:** Compare `ask_dropout = 0.0` vs. `0.05` vs. `0.15` on **both** unguided legality (lowest unguided `illegal_share` checkpoint selection) **and** Foul Play ask-versus-got error/peak win rate at `g = 1.0`.
3. **If `g = 1.0` with a 3-token text prefix shows weak ask calibration, upgrade conditioning or post-training—do NOT revert to static `g = 2.0` absorbing-MDLM CFG:**
   - **Architectural conditioning:** Inject the scalar win-rate ask into every layer via **Adaptive Layer Normalization (AdaLN-Zero)** (bypassing the `±64` local-window blind spot so every Pokémon slot sees the scalar ask at all 7 layers).
   - **Weight-space alignment (the 2026 frontier pattern):** Apply **Guided Denoiser Self-Distillation (GDSD, `arXiv:2605.29398`)** or single-pass verifier RL using our exact Showdown legality validator + Foul Play / ridge reward, baking both rule compliance and high-win-rate steering directly into the `g = 1.0` denoiser.
   - **Inference-time alternative without simplex distortion:** Verifier-guided best-of-`N` / particle steering or **Token-to-Token (T2T) / uniform remasking** so late steps can repair rule violations rather than locking in early absorbing-mask errors.

---

## 5. Mandatory 4-Point Currency Check on Relied-Upon Primary Sources

| Primary Source | (1) Superseded? | (2) Cited By Whom (Independent Groups)? | (3) Positive or Negative Reception? | (4) Continued or Pivoted? |
| --- | --- | --- | --- | --- |
| **SMDM** — Nie et al. (ICLR 2025, `arXiv:2410.18514`) | **Yes** in scale (by LLaDA 8B/2.0/2.1, Dream 7B, Basil 1B) and in CFG mechanics (by A-CFG & Rojas et al.) | HKU/Huawei (Dream 7B), NVIDIA/MIT (Fast-dLLM), UCLA/Panasonic (LaViDa), Sony AI (Rojas et al.), Cornell/EPFL/NVIDIA (Sahoo et al. 2026) | Positive on MDM scaling laws; **mixed-to-negative** on static unsupervised CFG for generative text | **Pivoted away for text** — authors dropped static CFG in LLaDA main evals, LLaDA 1.5 VRPO, and LLaDA 2.0/2.1 |
| **LLaDA 8B** — Nie et al. (2025, `arXiv:2502.09992`) | **Yes** as a model (by LLaDA 1.5, LLaDA 2.0/2.1, Dream 7B, DiffusionGemma-26B, Uno, FLARE, Basil 1B) | Broadly cited across the entire 2025–2026 dLLM ecosystem (HKU, NVIDIA, MIT, Google DeepMind, Adobe, Rhine AI Lab, NeurIPS/ICLR follow-ups) | Strongly positive as the open 8B dLLM baseline; **negative on static CFG** for reasoning/planning once audited by A-CFG (`Sudoku -1.0`, `Countdown -1.1`) | **Pivoted** to VRPO (`LLaDA 1.5`) and block WSD + T2T token editing + threshold decoding + RL (`LLaDA 2.0 / 2.1`) |
| **UDLM / D-CFG** — Schiff et al. (ICLR 2025, `arXiv:2412.10193`) | **Extended** in scaling by Sahoo et al. (ICML 2026, `2602.15014`) and in discrete CFG transport theory by Rojas et al. (ICLR 2026, `2507.08965`) | Sony AI / Georgia Tech (Rojas et al.), Rhine AI Lab / Basel (uniform diffusion line), Cornell/EPFL/NVIDIA (`2602.15014`) | Positive on D-CFG for low-bandwidth class/property domains and on uniform diffusion's editability advantage over absorbing MDLM | **Split:** **Pivoted away** from CFG on general text LLMs (`Uno` `2609.04010`); **continued** for uniform diffusion and low-bandwidth conditional discrete domains |
| **MMaDA 8B** — Yang et al. (2025, `arXiv:2505.15809`) | **Scaled** by `LLaDA2.0-Uni` (`arXiv:2604.20796`, 16B MoE) and `UniGRPO` (`arXiv:2603.23500`) | InclusionAI (`LLaDA2.0-Uni`), multimodal diffusion RL groups (`UniGRPO`), multimodal dLLM surveys | Positive; its asymmetric **`cfg_scale = 0.0` (text) vs. `3.5` (image)** became the standard unified-model template | **Continued** — `LLaDA2.0-Uni` preserves `cfg_scale = 2.0–4.0` for images and `0.0` for text; `UniGRPO` removes CFG branching in RL rollouts |
| **A-CFG** — Li et al. (NeurIPS 2025, `arXiv:2505.20199`) | Not superseded as a training-free adaptive CFG method, though bypassed by 2026 single-pass RL/distilled serving stacks | Discrete diffusion decoding & guidance surveys and LLaDA/Dream inference evaluations | Positive for proving vanilla static CFG degrades Sudoku/Countdown and fixing it via dynamic low-confidence re-masking; penalized by `2×` inference cost | **Niche inference booster**; frontier production dLLMs pivoted to single-pass RL/distillation + KV-cached decoding |
| **Rojas et al.** (Sony AI / Georgia Tech, ICLR 2026, `arXiv:2507.08965`) | **No** — current ICLR 2026 theoretical reference on discrete CFG dynamics | 2026 discrete diffusion guidance and schedule-design follow-ups | Strongly positive for proving *why* early-stage masked CFG degrades quality (premature unmasking / transport imbalance) | **Active** theoretical foundation for late-stage/annealed and normalized discrete CFG on class/scalar-conditioned tasks |
| **Basil 1B + GDSD + Loopholing + TSD** — Rhine AI Lab / Basel & collaborators (2026, `basil.rhinelab.ai`, `2605.29398`, `2510.19304`, `2609.15177`) | **No** — current 2026 frontier `1B` from-scratch uniform block diffusion stack | GDSD independently benchmarks LLaDA-8B and Dream-7B (`+19.6%` peak accuracy over ELBO-RL); Loopholing (ICLR 2026) and Sahoo et al. (ICML 2026) mutually reinforce the non-absorbing discrete diffusion shift | Strongly positive — proves single-pass (`g = 1.0`, zero CFG) uniform diffusion + latent loopholing + advantage-guided self-distillation matches/beats larger masked dLLMs | **Active frontier consensus** shared with DiffusionGemma-26B (`2608.00146`), Uno (`2609.04010`), FLARE (`2606.01774`), SDAR (`2510.06303`), and LLaDA-2.1 (`2602.08676`) |

---

## 6. Primary Sources & References

1. **SMDM:** Nie et al., *Scaling up Masked Diffusion Models on Text*, ICLR 2025 (`arXiv:2410.18514`, `github.com/ML-GSAI/SMDM`).
2. **UDLM / D-CFG:** Schiff, Sahoo, Kuleshov et al., *Simple Guidance Mechanisms for Discrete Diffusion Models*, ICLR 2025 (`arXiv:2412.10193`).
3. **LLaDA 8B:** Nie et al., *Large Language Diffusion Models*, 2025 (`arXiv:2502.09992`, `github.com/ML-GSAI/LLaDA`).
4. **MMaDA 8B:** Yang et al., *MMaDA: Multimodal Large Diffusion Language Models*, 2025 (`arXiv:2505.15809`, `github.com/Gen-Verse/MMaDA`).
5. **LaViDa:** Li et al., *LaViDa: A Large Diffusion Language Model for Multimodal Understanding*, ICLR 2026 (`arXiv:2505.16839`).
6. **LLaDA 1.5 (VRPO):** Zhu et al., *LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models*, ACL 2025 (`arXiv:2505.19223`).
7. **A-CFG:** Li, Yan, Tsai et al., *Adaptive Classifier-Free Guidance via Dynamic Low-Confidence Masking*, NeurIPS 2025 (`arXiv:2505.20199`).
8. **Fast-dLLM:** Wu et al., *Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding*, 2025 (`arXiv:2505.22618`).
9. **Theory-Informed Discrete CFG:** Rojas, He, Lai, Takida, Mitsufuji, Tao (Sony AI / Georgia Tech), *Improving Classifier-Free Guidance in Masked Diffusion: Low-Dim Theoretical Insights with High-Dim Impact*, ICLR 2026 (`arXiv:2507.08965`).
10. **Dream 7B:** Ye et al., *Dream 7B: Diffusion Large Language Models*, 2025 (`arXiv:2508.15487`, `github.com/DreamLM/Dream`).
11. **SDAR:** JetAstra, *SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation*, 2025 (`arXiv:2510.06303`, `github.com/JetAstra/SDAR`).
12. **Loopholing:** Jo, Yoon, Deschenaux, Gulcehre, Ahn, *Loopholing Discrete Diffusion: Deterministic Bypass of the Sampling Wall*, ICLR 2026 (`arXiv:2510.19304`).
13. **LLaDA 2.0:** InclusionAI / Ant Group, *LLaDA2.0: Scaling Up Diffusion Language Models to 100B*, 2025 (`arXiv:2512.15745`).
14. **LLaDA 2.1:** InclusionAI / Ant Group, *LLaDA2.1: Speeding Up Text Diffusion via Token Editing*, 2026 (`arXiv:2602.08676`).
15. **Scaling Beyond MDLM:** Sahoo, Lemercier, Yang, Deschenaux, Liu, Thickstun, Jukić, *Scaling Beyond Masked Diffusion Language Models*, ICML 2026 (`arXiv:2602.15014`).
16. **UniGRPO:** *UniGRPO: Unified Policy Optimization for Reasoning-Driven Visual Generation*, 2026 (`arXiv:2603.23500`).
17. **LLaDA2.0-Uni:** InclusionAI / Ant Group, unified 16B MoE multimodal diffusion model, 2026 (`arXiv:2604.20796`).
18. **GDSD:** Tang, Jiang, Liu, Zhao, Xu, Yoon, Bogunovic, *GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models*, 2026 (`arXiv:2605.29398`).
19. **FLARE:** Zhu, Shi, Ge, Gu et al. (Adobe Research & Georgia Tech), *FLARE: Diffusion for Hybrid Language Model*, 2026 (`arXiv:2606.01774`).
20. **DiffusionGemma:** Google DeepMind, *DiffusionGemma Technical Report*, 2026 (`arXiv:2608.00146`).
21. **Uno:** Sahoo, Chen, Pham et al., *Unlocking Lossless Speedups in LLMs via Discrete Diffusion*, 2026 (`arXiv:2609.04010`).
22. **Temporal Self-Distillation (TSD):** Xu, Miele, Jazbec, Roth, Nalisnick, Bogunovic, *Temporal Self-Distillation: Faster Inference in Discrete Diffusion Language Models*, 2026 (`arXiv:2609.15177`).
23. **Basil 1B:** Miele et al. (Rhine AI Lab, University of Basel), *Basil 1B* looped uniform block diffusion language model, 2026 (`https://basil.rhinelab.ai/`).
24. **Local project contracts audited:** `code/docs/ettin-encoder-diffusion.md`, `code/docs/checkpoint-selection-illegal-share-spec.md`, `code/scripts/ettin_mdlm_data.py`, `code/scripts/ettin_mdlm_sample.py`.
