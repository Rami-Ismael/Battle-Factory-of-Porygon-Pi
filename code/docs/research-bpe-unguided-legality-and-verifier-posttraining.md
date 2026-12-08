# Training-Time and Black-Box Verifier Post-Training Methods to Raise Unguided Constraint Legality in 17M Byte-Pair Encoding Masked Diffusion

**Date:** 2026-12-08  
**Scope:** Primary-source literature audit and engineering roadmap for raising unguided (`ask = n/a`, guidance `g = 1.0`, zero legal construction tables) Pokémon Champions VGC 2026 Regulation M-B team legality in **Pretrained Ettin 17M masked diffusion** (`jhu-clsp/ettin-encoder-17m`) without collapsing team diversity.  
**Context:** Grounded directly in the current repository training, data, and sampling contracts (`code/scripts/ettin_mdlm_train.py`, `code/scripts/ettin_mdlm_objective.py`, `code/scripts/ettin_mdlm_data.py`, `code/scripts/ettin_mdlm_sample.py`, `code/scripts/ettin_mdlm_launch.py`, and `code/docs/ettin-encoder-diffusion.md`).

---

## Bottom-Line Verdict

**No single pure-MLE tweak solves blank-canvas global mutual-exclusion constraints alone, and no online black-box Reinforcement Learning (RL) method can bootstrap cleanly from `0–1.6%` unguided legality without collapsing diversity.** The strongest evidence-backed path for a 17M-parameter Byte-Pair Encoding (BPE) masked diffusion model on a single Google Colab L4 GPU is a **two-stage pipeline** that fixes the root causes in order:

1. **Stage A — Pure masked-diffusion training foundation (zero tables, cheap L4 ablations):** Fix **high-`t` unconditional branch starvation** (`ask_dropout = 0.15` combined with `1/t` weighting currently devotes only **`0.63%`** of effective gradient mass to `ask = n/a` at `t > 0.75`) by switching to **uniform loss weighting** (`--loss-weighting uniform`, already in the CLI), raising **unconditional ask dropout** (`0.15 -> 0.35–0.50`), and adding **hierarchical noise schedules** (HMDLM-style species-first masking schedules across `species -> item/ability/nature -> moves/statPoints`, zero construction tables) or **loose progressive unmasking** (PUMA with random-mask mixing to avoid PUMBA's local-overfitting failure mode). This directly targets the `70–100%` duplicate-species and `37.5%` illegal species–move failures and lifts unguided legality out of the cold-start desert (`0–1.6%`) while preserving full 214k diversity.
2. **Stage B — Diversity-preserving black-box verifier post-training (Showdown validator strictly during training, zero tables at inference):**
   - **Cold-start / offline bridge:** **Variance-Reduced Preference Optimization with Diverse Pair Selection** (VRPO, `arXiv:2505.19223`, paired with DivPO-style pair construction, `arXiv:2501.18101`), pairing rare/diverse legal teams against self-generated illegal rollouts using shared antithetic `(t, mask)` draws.
   - **Primary online RLVR method:** **Sandwiched Policy Gradient** (SPG, `arXiv:2510.09541`, ICLR 2026) — maximizing the Evidence Lower Bound (ELBO) on Showdown-legal draws and minimizing the **Evidence Upper Bound (EUBO)** on Showdown-illegal draws, stabilized with **StableDRL** unconditional clipping (`arXiv:2603.06743`), **KL regularization + 214k MDLM replay**, **covariance-targeted entropy preservation** (`Clip-Cov`/`KL-Cov`, `arXiv:2505.22617`), and a batch-level species/line-up diversity bonus. SPG beats prior diffusion RL methods by **`+27.0%` on Sudoku** (the closest published structural twin to Species Clause, Item Clause, and learnset satisfaction) and is critic-free, fitting comfortably on one 24 GB Colab L4 at 17M scale.
   - **Optional learned self-correction (if residual conflicts remain):** **Plug-in Remasking for Inference-time Self-correction** (PRISM, `arXiv:2510.01384`) — fine-tunes a calibrated per-token quality head in the same forward pass to detect and remask colliding slots without heuristic confidence collapse.

**Explicitly dropped after the 4-point currency check:**
- **Diffusion-based Group Relative Policy Optimization (`d1 / diffu-GRPO`, `arXiv:2504.12216`):** Superseded by `wd1` (`+59%` relative accuracy), `SPG` (`+27.0%` Sudoku, `+18.4%` Countdown), `ESPO` (`+20–60` pts on planning), and `StableDRL`.
- **Heuristic confidence-based remasking (`ReMDM-conf`, `arXiv:2503.00307`):** Contradicted on diversity by both independent 2025–2026 entropy analyses and this project's own 2026-10-30 remasking ablations (least-likely remasking collapsed diversity while random remasking matched no remasking), and outperformed on Sudoku by PRISM.
- **Bell-shaped time sampling (`arXiv:2605.13026`):** Downweights high-`t` (`t -> 1.0`) noise regimes to speed up natural-language local-context NLL — mechanistically counterproductive for blank-canvas (`t = 1.0`) global line-up constraints.
- **Standalone iterative rejection fine-tuning (`STaR`/`ReST`) and naive full-sequence negative unlikelihood:** Severe diversity collapse from `0–1.6%` legal rollouts (for RFT) and format/syntax destruction from penalizing valid tokens on illegal teams (for full-sequence unlikelihood).

---

## 1. Mechanistic Diagnosis of Our Exact 17M Unguided Failure Mode

Before ranking literature interventions, every lever must be checked against the exact geometry of our setup:

| Property | Current 17M Ettin setup (from repo source) |
| --- | --- |
| **Backbone** | Pretrained Ettin 17M (`jhu-clsp/ettin-encoder-17m`, `16.91M` total / `3.97M` non-vocab, `L = 7`, `d = 256`, `4` heads, all-global attention `--global-attn-every-n-layers 1`, Warmup–Stable–Decay cooldown) |
| **Canvas** | Fixed-width `644`-token JSON (`320` fixed scaffold + `324` maskable value+`[PAD]` slot tokens; `46.1%` in-slot `[PAD]`; `50,280`-token BPE vocab) |
| **Conditioning** | Fixed-width header `Target win rate vs top meta teams: <ask>.` (`ask_dropout = 0.15` -> `n/a`, `±1/48` uniform label noise) |
| **Objective** | Time-independent absorbing MDLM, antithetic `t ~ U(1e-3, 1.0)`, token-level `1/(t + 1e-6)` ELBO, `shuffle_slots = True`, `shuffle_moves = True` |
| **Sampler** | Table-free confidence-order decoding (`steps = 324` default = `1` token/pass; Stage 2 used `128` passes = `~2.5` tokens/pass), `temperature = 1.0`, monotonic carry-over, no remasking |
| **Unguided (`ask = n/a`, `g = 1.0`) failure profile** | **`0%` parse failures**, yet **`98.4–100%` illegal**: **`70–100%` duplicate species**, **`37.5%` illegal species–move pairs**, **`12.5%` duplicate moves**, **`9.4%` duplicate items** |
| **Critical contrast (Stage 3 infill, `ask = n/a`, `g = 1.0`)** | With 5 teammates visible (`k = 1` whole Pokémon masked), duplicate species is **`≤ 1.7%`** and duplicate items **`0.0%`**. With species visible, move/item/ability/stat legality is **`97.5–100%`**. Failure explodes strictly when **5–6 Pokémon are masked simultaneously (`t -> 1.0`)**. |

Three distinct failure mechanisms explain why a model that already achieves `97.5–100%` conditional infill legality collapses to `0–1.6%` legality on a blank unguided canvas:

### Root Cause 1: Severe High-`t` Unconditional Branch Starvation (`0.63%` Effective Gradient Mass)
Under `t ~ U(1e-3, 1.0)` with `1/(t + 1e-6)` ELBO weighting, the share of total loss weight allocated to `t ∈ [0.75, 1.0]` is:
$$\frac{\int_{0.75}^{1.0} \frac{1}{t}\,dt}{\int_{10^{-3}}^{1.0} \frac{1}{t}\,dt} = \frac{\ln(1/0.75)}{\ln(1000)} = \frac{0.2877}{6.9078} \approx 4.16\%$$
Multiplying by `ask_dropout = 0.15` yields:
$$0.15 \times 4.16\% \approx \mathbf{0.63\%}$$
**Less than 1% of effective gradient mass trains the unconditional (`n/a`) branch in the high-masking regime (`t > 0.75`) where blank-canvas team composition actually happens**, while `~69%` of gradient mass trains `t < 0.25` (near-complete spelling/infill repair). Classifier-Free Guidance (`guidance = 2.0`) only appears to improve legality because conditioning on `ask = 0.53` narrows the support to a small cluster of recurring high-win line-ups (mode collapse).

### Root Cause 2: Confidence-Order Trajectory Mismatch & Self-Marginalization Defect
Stage 2 diagnostics in `code/docs/ettin-encoder-diffusion.md` proved that tail `[PAD]` tokens commit far earlier than content tokens (`mean_pad_commit_rank = 0.289` vs. `content = 0.660`), followed by high-frequency boilerplate moves (`"Protect"`, `"Fake Out"`) and common subwords **before all six species are chosen**.
- Under uniform random training masks (`u < t`), species, moves, items, and `[PAD]` are revealed at equal rates. The denoiser is almost never trained on the skewed partial masks produced by confidence-order decoding (where `[PAD]` lengths and common moves are already frozen across slots while `species` remain `[MASK]`).
- Because the six Pokémon slots are uniformly shuffled (`shuffle_slots = True`), at high `t` under `ask = n/a` every slot has the **identical marginal species distribution** peaked on top meta staples. Even at `steps = 324` (`1` token committed per pass, where within-step parallel factorization error is zero), committing `[PAD]` lengths and generic moves across slots prematurely locks each slot into narrow local basins that independently converge onto the same top species (**`70–100%` duplicate species**) or lock moves incompatible with the species eventually filled (**`37.5%` illegal species–move pairs**). At `128` passes (`~2.5` tokens/pass), simultaneous multi-token commits add direct **parallel factorization / total-correlation error** on top.
- Because standard MDLM uses **monotonic carry-over**, once a colliding species or incompatible move commits, the model can never revise it.

### Root Cause 3: Absence of Negative Credit Assignment for Global Constraint Violations
Token cross-entropy minimizes forward KL ($\mathrm{KL}(p_{\text{data}} \| p_\theta)$), which is mode-covering and supervises only the ground-truth token at masked positions conditioned on *legal* partial training teams. The model is never shown its own *illegal* trajectories (duplicate species, illegal learnsets) and receives zero gradient penalty for violating global set-exclusion rules across slots.

---

## 2. Track 1 — Pure Masked-Diffusion Training and Unconstrained Sampler Levers

### 2.1 Conditioning Dropout (`ask_dropout`) & High-`t` Loss Weighting (`uniform` vs. `1/t`)
- **Primary sources:**
  - **Ho & Salimans (2022)**, *Classifier-Free Diffusion Guidance* (`arXiv:2207.12598`): Ablated conditioning dropout $p_{\text{uncond}} \in \{0.1, 0.2, 0.5\}$, showing `0.1–0.2` maximizes *guided* FID/IS while higher dropout (`0.5`) shifts capacity from the conditional branch to the unconditional prior.
  - **Schiff et al. (ICLR 2025)**, *Simple Guidance Mechanisms for Discrete Diffusion Models* (`arXiv:2412.10193`): Established Discrete CFG (D-CFG) for MDLM using `10%` condition dropout, and showed that standard absorbing MDLM struggles under guidance/control because early token commitments cannot be edited (motivating Uniform Discrete Diffusion, UDLM).
  - **Uniform vs. `1/t` weighting:** Standard MDLM (`arXiv:2406.07524`, Sahoo et al., NeurIPS 2024) derives `1/t` weighting strictly to make the objective a tight negative log-likelihood ELBO. However, subsequent masked diffusion training analyses (including 2026 weighting studies such as *Whisfusion*, 2026) show `1/t` concentrates gradient variance at `t -> 0`, whereas **uniform weighting across `t`** stabilizes optimization and allocates `25%` of gradient weight to `t ∈ [0.75, 1.0]` instead of `4.16%`.
- **Effect on our setup:** Combining `ask_dropout = 0.35–0.50` with `--loss-weighting uniform` raises high-`t` unconditional gradient share from **`0.63%` to `8.75–12.5%` (a `14×–20×` increase)** with **zero extra VRAM or wall-clock cost**. Paired with our existing mixed semantic-field/whole-Pokémon masking (`--mask-mix 0.5,0.2,0.3`, already implemented in `ettin_mdlm_objective.py`), the denoiser finally sees whole-species and whole-Pokémon high-`t` unconditional masks every batch.
- **Caveat:** Raising `ask_dropout` past `0.50` can degrade fine-grained numeric-ask calibration (`ask = 0.00..1.00`), so `0.30–0.40` (or an explicit `ask_dropout = 1.0` unconditional ceiling diagnostic) is the right sweep range. Note also that uniform weighting changes the validation loss scale (so compare arms strictly via unguided `illegal_share`, `errors_per_team`, and `val_unweighted_ce`, which is already our repo rule).

### 2.2 Hierarchical Noise Schedules (HMDLM — Species-First Masking Without Construction Tables)
- **Primary source:** **Gupta, Satwik, Aggarwal, Gurnani, Mondal, Khandelwal, Garg, & Singla (Oct 2026)**, *Hierarchical Masked Diffusion Language Models* (`arXiv:2610.29255`).
- **Core mechanism:** Replaces the uniform shared masking schedule $\alpha(t)$ with **hierarchy-level-dependent schedules** $\alpha_\ell(t)$ in both forward training noise and reverse denoising. High-priority structural tokens (e.g., headings in WikiHow, foundational clues in **Sudoku**) unmask strictly earlier than dependent body/fill tokens. Evaluated on LM1B, WikiHow, and **Sudoku constraint satisfaction**.
- **Mapping to Pokémon teams (strictly zero tables):** Every team on our fixed 644-token canvas has a natural 3-tier causal hierarchy already tagged by `slot_field_type_ids` in `ettin_mdlm_data.py`:
  - **Level 0 (unmasks first, `t ∈ [0.65, 1.0]`):** the 6 `species` slots (`60` tokens) — forces the model to settle all 6 species cleanly under full bidirectional attention before any moves or items commit, eliminating move-before-species conflicts!
  - **Level 1 (`t ∈ [0.35, 0.70]`):** `item`, `ability`, `nature` (`84` tokens) — conditioned on all 6 finalized species, where Stage 3 already proved Ettin 17M achieves `100%` legality!
  - **Level 2 (`t ∈ [0.0, 0.40]`):** `moves` and `statPoints` (`180` tokens) — conditioned on finalized species + items + abilities, where Stage 3 already proved `97.5–100%` legality!
  - **Important nuance:** Unlike legacy atomic `Net84`'s `species_first` decoding with legal construction tables, HMDLM uses **zero tables, zero hard masking of illegal tokens, and zero domain rules** — it only schedules *when* each field type is masked/unmasked in pure BPE text diffusion!
- **4-point currency check:** (1) Not superseded (Oct 2026); (2) **No independent citing test found yet** (brand new preprint — treat as a high-upside hypothesis requiring our own controlled 17M ablation); (3) Authors report gains on LM1B, WikiHow, and Sudoku (`supports`, no independent test yet); (4) Active 2026 research direction generalizing Block Diffusion (`BD3-LMs`, Arriola et al., ICLR 2025 Oral, `arXiv:2503.09573`).

### 2.3 Trajectory-Aware & Progressive Unmasking: PUMA, PAPL, and PUMBA
- **Primary sources:**
  - **Kim, Geuter, Alvarez-Melis, Kakade, & Chen (Feb 2026)**, *Stop Training for the Worst: Progressive Unmasking Accelerates Masked Diffusion Training* (**PUMA**, `arXiv:2602.10314`), following their ICML 2025 theory (*Train for the Worst, Plan for the Best*). Replaces uniform random forward masks with teacher-forced chains drawn from the model's inference unmasking policy, yielding **`2.3×–2.5×` pretraining speedup** at 125M scale.
  - **Peng et al. (Sep 2025)**, *Planner Aware Path Learning in Diffusion Language Models Training* (**PAPL**, `arXiv:2509.23405`): Derives a Planned ELBO (P-ELBO) aligning training trajectories with non-uniform confidence planners across proteins, text, and code.
  - **Anonymous / ArXiv (Sep 2026)**, *On Trajectory-Aware Training for Masked Diffusion Language Models* (**PUMBA**, `arXiv:2609.37974`): Controlled study of the trajectory-aware design space on LLaDA-8B. **Crucial negative/nuance finding:** *strict/exact train–inference alignment fails due to local overfitting*; **looser trajectory alignment** (retaining mask diversity rather than fitting only deterministic policy paths) + passing continuous hidden states across steps via BPTT succeeds (`22–26%` fewer NFEs at matched quality).
- **4-point currency check & verdict:** PUMA (`2602.10314`) is **supported with a critical limit** by PUMBA (`2609.37974`): do **not** replace 100% of random masks with strict confidence-order teacher-forced trajectories, or the 17M model will locally overfit its own early `[PAD]`-first habits! Instead, a **loose progressive-unmasking mix** (e.g., 50% policy-guided progressive masks + 50% hierarchical/field/random masks, or applying PUMA *after* preventing `[PAD]`-first commits) captures train–test alignment without overfitting. Full PUMBA BPTT requires architectural changes (continuous inter-step state) and is deferred.

### 2.4 Bell-Shaped Time Sampling (Demoted for Blank-Canvas Legality)
- **Primary source:** **Hong et al. (KAIST / Sony AI, May 2026)**, *Understanding and Accelerating the Training of Masked Diffusion Language Models* (`arXiv:2605.13026`). Identifies *locality bias* in natural language and concentrates `t` into a bell-shaped curve around middle noise levels (`3.18×–4×` faster validation NLL on LM1B).
- **4-point currency check & verdict:** May 2026 preprint, no independent replication on global constraint-satisfaction tasks. **Mechanistically mismatched to our failure mode:** downweighting `t -> 1.0` hurts the exact blank-canvas regime where our `70–100%` duplicate species occur. **Do not adopt.**

### 2.5 Factorization Error, Self-Marginalization Defect, and Self-Conditioning
- **Primary sources:**
  - **Anonymous ICLR 2027 submission (Sep 2026, OpenReview)**, *The Parallel-Decoding Score of Masked Diffusion Language Models Is Not a Mutual Information*: Proves across 110M–8B MDLMs (LLaDA, Dream) that multi-mask predictions do not come from a consistent joint distribution; the gap is a strictly positive **self-marginalization defect ($\Delta$)** ("how much the model changes its mind when given a token it already leaned toward"). A joint-prediction objective tying multi-position and single-position predictions halves $\Delta$.
  - **Li, Shao, Wang, Yu, Van den Broeck, & Liu (Mar 2026)**, *Breaking the Factorization Barrier in Diffusion Language Models* (**CoDD**, `arXiv:2603.00045`): Replaces factorized output logits with a Probabilistic Circuit inference layer (tested on LLaDA/Dream across GSM8K, MATH500, GPQA, MBPP).
  - **Gushchin, Baranchuk, & Korotin (Sep 2026)**, *Alpha Diffusion Language Models: Factorization Alone Is Not the Problem* (`arXiv:2609.38066`): Shows standard cross-entropy fits marginal modes rather than joint modes, motivating sequence-level training objectives.
  - **Cardei, Ta, & Fioretto (Apr 2026, rev. Jun 2026)**, *Simple Self-Conditioning Adaptation for Masked Diffusion Models* (**SCMDM**, `arXiv:2604.26985`): Lightweight post-training adaptation conditioning each denoising step on the model's previous clean-state token distribution/embeddings for still-masked positions, cutting OpenWebText GenPPL by nearly **50%** (`42.89 -> 23.72`) and improving molecular validity.
- **Crucial insight for our sampler (`steps = 324` vs. `128`):**
  - At `steps = 128` (`~2.5` tokens committed per pass, as in Stage 2), simultaneous commits directly trigger parallel factorization error (e.g., two slots committing `"Incineroar"` on the same pass). Simply running **`--legality-steps 324` (`1` token/pass, already the default in `ettin_mdlm_sample.py`)** zeroes out within-step parallel factorization error for free!
  - However, even at `324` steps, cross-step **self-marginalization defect ($\Delta$)** and irreversible early commits persist. **SCMDM** (`arXiv:2604.26985`) is the most practical 17M L4 training adaptation here (moderate cost: 1 extra forward pass on 50% of training batches, no exotic Probabilistic Circuit head over a `50,280`-token vocab like CoDD). Note that both SCMDM and CoDD are 2026 preprints without independent replications yet, so rank SCMDM behind Stage A schedule fixes and Stage B SPG/VRPO.

### 2.6 Remasking and Self-Correction: Why Heuristic `ReMDM-conf` Fails and `PRISM` Wins
- **Primary sources:**
  - **Wang, Schiff, Sahoo, & Kuleshov (NeurIPS 2025)**, *Remasking Discrete Diffusion Models with Inference-Time Scaling* (**ReMDM**, `arXiv:2503.00307`): Adds a remasking backward process (`ReMDM-cap`, `ReMDM-conf`, `ReMDM-loop`) to pretrained MDLM.
  - **Peng et al. (Feb 2025)**, *Path Planning for Masked Diffusion Model Sampling* (**P2**, `arXiv:2502.03540`): Splits each step into a planner (selecting masked or already-unmasked tokens to revise) and denoiser.
  - **Zhao, Shi, Chen, Druckmann, Mackey, & Linderman (NeurIPS 2025)**, *Informed Correctors for Discrete Diffusion Models* (`arXiv:2407.21243`): Predictor–corrector sampling using the model itself (plus Hollow Transformers) to identify and remask untrustworthy tokens.
  - **Kim, Kim, Lee, Pan, Kim, Kakade, & Chen (Oct 2025)**, *Fine-Tuning Masked Diffusion for Provable Self-Correction* (**PRISM**, `arXiv:2510.01384`): Lightweight fine-tuning that equips any pretrained MDM to output calibrated **per-token quality scores** in the same forward pass using a provable self-correction loss (no RL or external verifier needed). Explicitly outperforms `ReMDM-conf` on **Sudoku** success rate, OpenWebText, and LLaDA-8B MBPP coding.
  - **Zhai, Mollah, Wang, & Shah (ICML 2026)**, *CORE: Context-Robust Remasking for Diffusion Language Models* (`arXiv:2602.04096`): Training-free stress-test remasking via temporary context masking (higher inference cost).
  - **von Rütte et al. (ICML 2025)**, *Generalized Interpolating Discrete Diffusion* (**GIDD**, `arXiv:2503.04482`): Hybrid masking + uniform noise schedule enabling native token self-correction during generation.
- **4-point currency check & verdict:**
  - **DROP heuristic `ReMDM-conf` / least-likely remasking:** Independent 2025–2026 entropy analyses show confidence-threshold remasking exponentially suppresses lower-probability tokens and collapses sequence diversity — directly corroborated by this repository's own 2026-10-30 remasking ablations (`.claude/skills/name-experiments/SKILL.md`: *"least-likely selection collapsed diversity, random selection matched no remasking"*). Moreover, a duplicated `"Incineroar"` in slot 4 often has *high* local token confidence, so confidence heuristics miss global constraint violations.
  - **KEEP `PRISM` (`arXiv:2510.01384`) as the top learned self-correction candidate:** Unlike heuristic confidence, PRISM trains a dedicated token-quality head to spot tokens that contradict the surrounding canvas (like duplicate digits in Sudoku -> duplicate species or mismatched moves in a Pokémon team) in a single forward pass. Lightweight on 17M L4; still requires strict diversity monitoring (`effective_species`, `distinct_lineups`).

---

## 3. Track 2 — Black-Box Pass/Fail Verifier Post-Training (Showdown Validator Strictly During Training)

Because our Showdown validator (`code/src/showdown_validator.py`) is fast, deterministic, and exact — and strictly forbidden at inference time as a construction table — post-training a masked diffusion model against validator verdicts is a textbook **Reinforcement Learning with Verifiable Rewards (RLVR) / Preference Optimization** problem.

The central technical obstacle in masked diffusion is **intractable exact sequence likelihood** $\log p_\theta(x_0)$, which breaks autoregressive PPO/GRPO/DPO. Between 2024 and late 2026, four distinct families emerged to solve this.

### 3.1 Evolution & Pruning of Likelihood Approximations

| Family | Key Papers | How $\log p_\theta(x_0)$ is Approximated | 2025–2026 Independent Verdict |
| --- | --- | --- | --- |
| **1. Naive 1-step / mean-field token proxy** | `d1 / diffu-GRPO` (Zhao et al., Apr 2025, `arXiv:2504.12216`) | Random prompt/token single-step masking proxy inside token-level GRPO | **SUPERSEDED -> DROP.** High variance & biased importance ratios; outperformed by `wd1` (`+59%` rel.), `SPG` (`+27.0%` Sudoku, `+18.4%` Countdown), `ESPO` (`+20–60` pts), and `StableDRL`. |
| **2. Variance-reduced ELBO preference optimization** | `VRPO` / LLaDA 1.5 (Zhu et al., May 2025, `arXiv:2505.19223`); supersedes `Diffusion-DPO` (`2311.12908`, continuous image only) & `D3PO` (`2503.08295`, toy binary only) | Shared antithetic `(t, mask)` Monte Carlo ELBO differences between $\pi_\theta$ and $\pi_{\text{ref}}$ on `(chosen, rejected)` pairs | **SUPPORTS WITH LIMIT -> BEST OFFLINE / COLD-START BRIDGE.** Proven at 8B scale (`+4.7` GSM8K, `+3.0` HumanEval, `+4.0` IFEval, `+4.3` Arena-Hard). Independent critiques (`SPG`, `ESPO`) note one-sided ELBO bias on rejected samples; pair with **DivPO** (`2501.18101`) to prevent mode collapse. |
| **3. Sandwiched / sequence-level policy gradients (critic-free online RLVR)** | **`SPG`** (Wang et al., Meta/MIT, ICLR 2026, `arXiv:2510.09541`); **`ESPO`** (Ou et al., ICLR 2026, `arXiv:2512.03759`); **`StableDRL`** (Zhong et al., Mar 2026, `arXiv:2603.06743`); **`wd1/wd1++`** (Tang et al., UCL, ICLR 2026, `arXiv:2507.08838`) | **SPG:** maximizes **ELBO** on positive-reward samples and minimizes **EUBO** (Evidence Upper Bound) on negative-reward samples with block-wise masking. **ESPO:** sequence-level ELBO macro-action with per-token normalized ratios. **StableDRL:** unconditional clipping + self-normalization. **wd1:** ratio-free weighted log-likelihood. | **CURRENT SOTA -> PRIMARY TRACK 2 RECOMMENDATION.** SPG eliminates one-sided negative-reward bias and wins decisively on hard constraint satisfaction (`+27.0%` Sudoku, `+18.4%` Countdown, `+3.6%` GSM8K, `+2.6%` MATH500). Critic-free -> ultra-clean on 17M Colab L4. |
| **4. Trajectory-level RL** | **`TraceRL`** (Wang et al., Princeton, ICLR 2026, `arXiv:2509.06949`); **`MDPO`** (He et al., Aug 2025, `arXiv:2508.13148`); **`CJ-GRPO`** (Yang et al., Sep 2025, `arXiv:2509.23924`); **`DiFFPO`** (Zhao et al., Oct 2025) | Likelihood / policy optimization along actual inference denoising steps (TraceRL adds a diffusion value model) | **STRONG BUT HEAVIER -> SECONDARY / FOLLOW-UP.** Directly fixes rollout-vs-optimization path mismatch (TraDo-4B/8B beats Qwen2.5-7B on math), but TraceRL's value network + multi-step trajectory backprop adds VRAM and code complexity vs. critic-free SPG. |

### 3.2 Deep Dive on Our Top Track 2 Methods at 17M Colab L4 Scale

#### Method 1 (Primary Online RLVR): Sandwiched Policy Gradient (`SPG`, `arXiv:2510.09541`) + StableDRL Clipping (`arXiv:2603.06743`)
- **Why SPG beats one-sided ELBO RL on Showdown rejections:** In standard ELBO-based RL (`ESPO`, `VRPO`), the objective maximizes $\widehat{\text{ELBO}}_\theta(x)$ when reward $A(x) > 0$ and minimizes $\widehat{\text{ELBO}}_\theta(x)$ when $A(x) < 0$. Because $\text{ELBO}_\theta(x) \le \log p_\theta(x)$, minimizing a *lower* bound on an illegal team does not validly upper-bound its likelihood — the optimizer can reduce the ELBO merely by loosening the variational gap rather than suppressing the illegal team! **SPG** resolves this mathematically by bounding $\log p_\theta(x)$ from *below* (ELBO) for legal teams ($A > 0$) and from *above* (EUBO, via Jensen's inequality / log-sum-exp over Monte Carlo mask draws or block-wise factorization) for illegal teams ($A < 0$).
- **Exact L4 compute & memory budget at 17M scale:**
  - `Pretrained Ettin 17M` has only `3.97M` non-vocab parameters (`~68 MB` weights in fp32, `~34 MB` in bf16; reference policy $\pi_{\text{ref}}$ adds only `34 MB` in bf16!).
  - Rollout cost: On Colab L4 (`amp_bf16`), `ettin-encoder-diffusion.md` measured `128`-pass CFG decode (`2` forward passes/step!) at `1.44 s/team` (`B = 16`). Unguided (`1` forward pass/step!) with `--auto-batch` (`B = 64–128`) runs in **`~0.35–0.50 s/team`** at 128 steps (`~0.9–1.2 s/team` at 324 steps). Generating a rollout batch of `64` unguided teams takes `~25–75 seconds`, Showdown batch validation takes `< 1 second`, and 4–8 Monte Carlo ELBO/EUBO gradient steps over those 64 teams take `< 2 seconds`! A full 500-step SPG post-training run takes **~3–6 hours on a single Colab L4** — dramatically shorter than one 22-hour 80-epoch SFT run!
- **Cold-start requirement (`0–1.6%` current unguided legality):** Pure binary `{0, 1}` rewards fail when all `G` rollouts in a group are illegal (zero advantage variance). Two clean fixes, both strictly table-free:
  1. **Run Stage A first** (or warm-start with offline VRPO+DivPO) so unguided legality starts at `≥ 15–30%`.
  2. **Use continuous Showdown rule-count shaping** during early RL steps: e.g., $r(x) = \mathbb{I}[\text{legal}(x)] - 0.15 \cdot \text{n\_showdown\_errors}(x)$ (already returned by `aggregate_legality_verdicts` in `ettin_mdlm_sample.py`, using zero legal construction tables), annealing toward pure binary pass/fail once legality exceeds `50%`.

#### Method 2 (Cold-Start / Offline Bridge): Variance-Reduced Preference Optimization (`VRPO`, `arXiv:2505.19223`) + Diverse Preference Selection (`DivPO`, `arXiv:2501.18101`)
- **Why it is ideal when unguided legality is still `< 15%`:** Unlike online GRPO/SPG, offline/iterative VRPO does **not** need positive rollouts in every minibatch! We already have `214,055` guaranteed-legal, maximally diverse training teams!
  - **Pair construction (DivPO-inspired):**
    - `chosen` ($x^+$): A rare/diverse legal team — either sampled inversely proportional to species/line-up frequency from the `214k` training set (round 1 cold-start) or rare Showdown-legal model rollouts (rounds 2+, following **DivPO**, Lanchantin et al., `arXiv:2501.18101`, which increased diversity by `+45.6%` to `+81%` by choosing rare high-quality responses and rejecting common low-quality ones).
    - `rejected` ($x^-$): Self-generated unguided (`ask = n/a`, `g = 1.0`) illegal rollouts from the current checkpoint — especially the dominant failure modes (`duplicate species` and `illegal species-move pairs`).
  - **Variance reduction (VRPO):** Share the exact same antithetic timestep `t` and mask `u` across $(\pi_\theta(x^+), \pi_{\text{ref}}(x^+))$ and across $(\pi_\theta(x^-), \pi_{\text{ref}}(x^-))$ with $K = 4\text{–}8$ Monte Carlo draws per pair (per Zhu et al.'s optimal budget allocation).
  - **Cost on Colab L4:** Generating `4,096` unguided rollouts takes `~30–60 minutes` once per round; 2–3 epochs of VRPO over `4,096` pairs takes `< 5 minutes` on L4!

#### Method 3 (Minimal-Code Baseline): Weighted Policy Optimization (`wd1`, `arXiv:2507.08838`, ICLR 2026)
- Ratio-free weighted log-likelihood (requires only current policy $\pi_\theta$, no importance ratios, interpretable as energy-guided diffusion + negative sample unlearning). Beat `diffu-GRPO` by `+59%` relative accuracy in 20 steps on LLaDA-8B, though superseded by `SPG` on Sudoku/Countdown. Worth keeping as a fast sanity baseline if SPG's EUBO estimator needs debugging.

#### Method 4 (Conditional / Targeted Unlikelihood): `Pivot-SD` (`arXiv:2610.03665`, Oct 2026) vs. Naive Unlikelihood & `STaR`/`ReST`
- **Naive full-sequence negative unlikelihood** (applying $-\log(1 - p_\theta(x_i^-))$ to all 324 slot tokens of a rejected team) is **harmful**: `90%+` of tokens in an illegal team are valid JSON/items/moves/stats, so pushing them all down destroys syntax and diversity.
- **`Pivot-SD` (`arXiv:2610.03665`, Kim et al., Oct 2026)** solves credit assignment in masked diffusion by applying unlikelihood *strictly to critical error-causing pivot tokens* while keeping cross-entropy on valid tokens. In our domain, if Showdown validator feedback is allowed to pinpoint the offending Pokémon slot (still zero construction tables, strictly training-time diagnostics), slot-targeted unlikelihood avoids collateral damage — though **SPG (EUBO)** and **VRPO+DivPO** achieve similar suppression using *pure scalar/binary verifier verdicts* without parsing Showdown error text.
- **Iterative Rejection Fine-Tuning (`STaR`, `arXiv:2203.14465` / `ReST`, `arXiv:2308.08998`):** Dangerous at `0–1.6%` base legality (yields tiny, severely mode-collapsed legal subsets) and lacks negative signal against duplicate species. Only safe as a minor replay component with strict per-species frequency caps.

### 3.3 Mandatory Anti-Collapse Diversity Safeguards for Any Track 2 Run
Post-training RLVR is notorious for **entropy collapse** (Cui et al., May 2025, *The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models*, `arXiv:2505.22617`). Because our entire motivation for raising unguided legality is to *avoid* CFG's diversity collapse, every Track 2 run must combine four safeguards:

1. **KL-to-reference penalty (`β_KL > 0`) + 214k MDLM replay loss (`λ_replay > 0`):** Every RL/VRPO update mixes standard MDLM loss on random 214k training teams (at `ask = n/a` and numeric asks) with the KL-regularized verifier objective, physically anchoring full-support species/line-up coverage.
2. **Covariance-targeted entropy preservation (`Clip-Cov` / `KL-Cov`, Cui et al., `arXiv:2505.22617`):** Track the covariance between token probabilities and logit updates; clip or apply stronger KL penalties specifically to high-covariance tokens that cause rapid entropy collapse (like over-concentrating on 6 staple species).
3. **Diversity-weighted rewards / DivPO pair selection (`arXiv:2501.18101`):** For online SPG, weight each legal rollout's positive advantage by inverse batch species/line-up frequency (or penalize duplicate line-ups within the rollout batch) so the policy gets *higher* reward for discovering *diverse* legal teams than for repeating the same safe team.
4. **Hard diversity floor alongside our `unguided_illegal_share` checkpoint rule:** Already logged automatically by `ettin_mdlm_sample.py` (`effective_species`, `distinct_lineups`, `novel_legal_team_share`, `top_species_share`, `copied_share`). Reject any post-trained checkpoint whose `effective_species` or `distinct_lineups` collapses relative to the base unguided distribution or 214k training distribution.

---

## 4. Ranked Comparison Table & Mandatory 4-Point Currency Check

### 4.1 Ranked Lever Comparison (Track 1 + Track 2)

| Rank | Lever (Plain-English Name & Source) | Track | Primary Failure Mode Targeted | 4-Point Currency Status | Diversity-Preservation Risk | 17M Colab L4 Feasibility |
| --- | --- | --- | --- | --- | --- | --- |
| **1** | **High unconditional dropout + uniform weighting + mixed field/mon masking** (`ask_dropout = 0.35–0.50`, `--loss-weighting uniform`, `--mask-mix`; Ho & Salimans `2207.12598`; Schiff et al. `2412.10193`) | Track 1 (Pure MDLM) | Unconditional branch starvation at high `t` (`0.63% -> ~10%` grad share); whole-species/mon context | **PASS** — Foundational & active through 2026; zero contradicting tests | **Very Low** (pure MLE on full 214k dataset; preserves full support) | **Immediate** — `--loss-weighting uniform`, `--mask-mix`, and `--legality-steps 324` already exist; only wire `--ask-dropout` CLI flag (~0% overhead) |
| **2** | **Hierarchical field-priority noise schedules** (**HMDLM**, Gupta et al., Oct 2026, `arXiv:2610.29255`; `species -> item/ability/nature -> moves/statPoints`, zero tables) | Track 1 (Pure MDLM) | Illegal species–move pairs (`37.5%`), duplicate species (`70–100%`), premature `[PAD]`/move commitment | **PASS (PROVISIONAL)** — Oct 2026, not superseded; *no independent citing test yet* (authors report Sudoku/WikiHow/LM1B gains) | **Very Low** (pure MLE; changes masking order, not target distribution) | **High** — ~0% extra VRAM or step time; uses existing `slot_field_type_ids` in `ettin_mdlm_data.py` |
| **3** | **Sandwiched Policy Gradient with StableDRL clipping & diversity regularization** (**SPG**, Wang et al., ICLR 2026, `2510.09541` + **StableDRL** `2603.06743` + **Clip-Cov** `2505.22617`) | Track 2 (Online Verifier RLVR) | All global Showdown constraints directly (duplicate species, species–move, duplicate moves/items) | **PASS (SOTA)** — ICLR 2026; outperforms `d1`, `wd1`, `UniGRPO` (`+27.0%` Sudoku, `+18.4%` Countdown); extended by 2026 work (`StableDRL`) | **Medium -> Low with guards** (requires KL penalty + 214k replay + batch diversity bonus / `Clip-Cov`; needs `≥ 15%` warm-start or error-count reward shaping) | **High** — Critic-free; 17M model + ref policy < 150 MB; ~3–6 h for 500 RL steps on one L4 |
| **4** | **Variance-Reduced Preference Optimization with Diverse Pair Selection** (**VRPO**, Zhu et al. / LLaDA 1.5, `2505.19223` + **DivPO**, Lanchantin et al., `2501.18101`) | Track 2 (Offline/Iterative Verifier) | Cold-start bridge from `0–1.6%` unguided legality; suppresses dominant duplicate-species & learnset failures | **PASS WITH LIMIT** — Independent groups (`SPG`, `ESPO`) confirm VRPO tames variance (`+4.7` GSM8K, `+4.0` IFEval) but note one-sided ELBO bias on negatives; DivPO independently boosts diversity `+45.6–81%` | **Low** (DivPO explicitly pairs rare legal teams vs. common illegal rollouts + KL anchor) | **Very High** — Offline rollout generation (`~45 min` for 4k teams) + `< 5 min` VRPO epochs on L4 |
| **5** | **Loose progressive-unmasking trajectory mix** (**PUMA**, Kim et al., Feb 2026, `2602.10314` tempered by **PUMBA**, Sep 2026, `2609.37974`; **PAPL**, `2509.23405`) | Track 1 (Pure MDLM) | Confidence-order train–test mask mismatch (`[PAD]`-first skewed states) | **PASS WITH LIMIT** — PUMBA (`2609.37974`) showed strict train–inference alignment locally overfits; looser alignment succeeds (`22–26%` fewer NFEs on LLaDA-8B) | **Low** if mixed 50/50 with random/hierarchical masks (high local-overfit risk if 100% strict) | **Moderate** — `~1.5–2×` training step time for periodic teacher-forced trajectory rolls; fits easily in L4 VRAM |
| **6** | **Plug-in learned self-correction remasking** (**PRISM**, Kim et al., Oct 2025, `2510.01384`) | Track 1 (Self-Correction Fine-Tuning) | Residual irreversible collisions (duplicate species / bad species–move pair locked in early) | **PASS** — Outperforms heuristic `ReMDM-conf` on Sudoku, OWT, and MBPP; builds on ReMDM/P2 lineage; *few independent replications yet* | **Low–Medium** (calibrated quality head avoids blanket confidence collapse, but must monitor `effective_species`) | **High** — Single forward pass quality head; lightweight fine-tune on 17M L4 |
| **7** | **ELBO Sequence-Level Policy Optimization / Ratio-Free Weighted Policy Optimization** (**ESPO**, `2512.03759` / **wd1**, `2507.08838`) | Track 2 (Online Verifier RLVR) | Global Showdown constraints (runner-up / simpler alternative to SPG) | **PASS (RUNNER-UP)** — Both ICLR 2026; `wd1` beats `d1` by `+59%` rel. & `ESPO` gains `+20–60` pts on planning, but SPG adds valid EUBO negative bound | **Medium** (same KL/replay/diversity guards needed as SPG) | **High** — `wd1` is the simplest 1-policy baseline on L4 |
| **8** | **Self-Conditioning Adaptation** (**SCMDM**, Cardei et al., Apr 2026, `2604.26985`) | Track 1 (Pure MDLM) | Cross-step discarded predictions & parallel factorization error | **PASS (PROVISIONAL)** — Apr 2026 (`42.89 -> 23.72` OWT GenPPL, molecular validity gains); *no independent citing test yet* | **Low** (pure MLE adaptation; mixes with unconditioned steps) | **Moderate** — `~1.5–2×` training compute (1 extra forward pass on 50% of steps); minor inference pass change |
| **9** | **Trajectory-Aware RL with Diffusion Value Model** (**TraceRL**, Wang et al., ICLR 2026, `2509.06949`; **MDPO**, `2508.13148`; **CJ-GRPO**, `2509.23924`) | Track 2 (Trajectory RLVR) | Rollout-vs-optimization path mismatch during RL | **PASS (HIGH COMPLEXITY)** — ICLR 2026 (TraDo-4B/8B beats Qwen2.5-7B on math); active 2026 direction | **Medium** (requires KL + diversity rewards) | **Moderate–Low** — Separate diffusion value model + trajectory-step backprop is heavier than critic-free SPG |
| **DROP** | **Diffusion GRPO (`d1 / diffu-GRPO`, `2504.12216`)** | Track 2 | — | **DROPPED (SUPERSEDED)** — Beaten by `wd1` (`+59%`), `SPG` (`+27.0%` Sudoku), `ESPO` (`+20–60` pts), `StableDRL` | High (entropy collapse + ratio spikes) | Superseded by SPG/wd1 |
| **DROP** | **Heuristic confidence remasking (`ReMDM-conf`, `2503.00307`)** | Track 1 (Sampler) | — | **DROPPED (CONTRADICTED ON DIVERSITY)** — Independent entropy critiques + project's own 2026-10-30 runs show diversity collapse; outperformed on Sudoku by PRISM | **Severe** (proven diversity collapse) | N/A (dropped) |
| **DROP** | **Bell-shaped time sampling (`2605.13026`)** | Track 1 (Schedule) | — | **DROPPED (MECHANISM MISMATCH)** — Downweights `t -> 1.0`, worsening blank-canvas global constraint starvation | Low | N/A (counterproductive) |
| **DROP** | **Standalone `STaR`/`ReST` RFT & naive full-sequence unlikelihood** | Track 2 | — | **DROPPED (COLLAPSE / DAMAGE)** — Cold-start `0–1.6%` legal rollouts collapse diversity; full-sequence unlikelihood damages valid JSON/slots (superseded by SPG/VRPO+DivPO/Pivot-SD) | **Severe** | N/A (dropped) |

### 4.2 Detailed 4-Point Currency Audit Ledger

Every recommended and pruned method is audited explicitly against the four mandatory questions:

1. **SPG — Sandwiched Policy Gradient (`arXiv:2510.09541`, Wang et al., Meta/MIT/USC/UCLA, ICLR 2026):**
   - *(1) Superseded?* No — current SOTA for critic-free RLVR in masked diffusion on constraint puzzles (`+27.0%` Sudoku, `+18.4%` Countdown, `+3.6%` GSM8K, `+2.6%` MATH500 over `d1`, `wd1`, `UniGRPO`). Complementary 2026 stabilizer: `StableDRL` (`arXiv:2603.06743`, unconditional clipping + self-normalization).
   - *(2) Cited by whom?* Independent groups including Renmin/Stanford (`ESPO`, `arXiv:2512.03759`), Huawei/CUHK/HKUST (`StableDRL`, `arXiv:2603.06743`), and late-2026 diffusion RL surveys.
   - *(3) Positive or negative?* **Supports** — independent comparisons confirm SPG's two-sided ELBO/EUBO bound fixes one-sided negative-reward bias and outperforms token-level baselines.
   - *(4) Continued or pivoted?* Continued — active ICLR 2026 foundation for dLLM RLVR.

2. **VRPO — Variance-Reduced Preference Optimization (`arXiv:2505.19223`, Zhu et al. / LLaDA 1.5, Renmin/Tsinghua/Ant, May 2025) + DivPO (`arXiv:2501.18101`, Lanchantin et al., Meta/NYU/ETH, Jan 2025):**
   - *(1) Superseded?* VRPO supersedes continuous `Diffusion-DPO` (`2311.12908`) and toy `D3PO` (`2503.08295`) for masked text diffusion; for *online* RLVR on hard puzzles, SPG (`2510.09541`) and ESPO (`2512.03759`) supersede one-sided ELBO optimization, but VRPO remains the cleanest *offline pairwise* bridge. DivPO is not superseded for diversity-aware pair construction (`+45.6–81%` diversity).
   - *(2) Cited by whom?* Independent groups: Meta/MIT (`SPG`), Huawei/CUHK (`StableDRL`), Princeton (`TraceRL`), and broad LLM preference-tuning literature (for DivPO).
   - *(3) Positive or negative?* **Supports with limit** — VRPO's antithetic variance reduction is validated (`+4.7` GSM8K, `+3.0` HumanEval, `+4.0` IFEval, `+4.3` Arena-Hard on LLaDA-8B), with the limit that one-sided ELBO on negatives is looser than SPG's EUBO.
   - *(4) Continued or pivoted?* Continued — antithetic shared `(t, mask)` draws became standard across subsequent dLLM post-training.

3. **ESPO (`arXiv:2512.03759`, Ou et al., ICLR 2026), StableDRL (`arXiv:2603.06743`, Zhong et al., Mar 2026), and wd1 (`arXiv:2507.08838`, Tang et al., UCL, ICLR 2026):**
   - *(1) Superseded?* `wd1` (`+59%` rel. over `d1`) was outperformed on Sudoku/Countdown by `SPG` (`2510.09541`); `ESPO` (`+20–60` pts on planning) and `StableDRL` (Mar 2026) are concurrent/complementary 2026 sequence-level stabilizers.
   - *(2) Cited by whom?* Independent groups: Meta/MIT (`SPG` benchmarks `wd1`), Huawei/CUHK (`StableDRL` benchmarks `d1`/`ESPO`), late-2026 diffusion RL surveys.
   - *(3) Positive or negative?* **Supports** (all outperform `diffu-GRPO`; `wd1` supported with limit relative to SPG on hard constraints).
   - *(4) Continued or pivoted?* Continued — the field pivoted decisively away from `d1/diffu-GRPO` toward sequence-level/sandwiched/ratio-free methods.

4. **PUMA (`arXiv:2602.10314`, Kim et al., Harvard/MIT, Feb 2026), PAPL (`arXiv:2509.23405`, Peng et al., Sep 2025), and PUMBA (`arXiv:2609.37974`, Sep 2026):**
   - *(1) Superseded?* PUMBA (`2609.37974`) extends and refines strict trajectory-alignment ideas like PUMA by showing loose alignment + continuous inter-step state beats strict alignment.
   - *(2) Cited by whom?* PUMBA (`2609.37974`, independent design-space analysis) and OpenReview 2026 trajectory-aware studies.
   - *(3) Positive or negative?* **Supports with limit** — PUMA's `2.3–2.5×` speedup is real, *but* PUMBA's controlled ablation warns that strict exact train–inference alignment fails via local overfitting; looser mixing is required.
   - *(4) Continued or pivoted?* Continued — trajectory-aware training is one of the hottest 2026 MDLM directions.

5. **HMDLM — Hierarchical Masked Diffusion (`arXiv:2610.29255`, Gupta et al., Oct 2026):**
   - *(1) Superseded?* No (Oct 2026; generalizes `BD3-LMs`, `arXiv:2503.09573`, ICLR 2025 Oral).
   - *(2) Cited by whom?* **No independent citing test found yet** (published Oct 2026).
   - *(3) Positive or negative?* Authors report gains on LM1B, WikiHow, and Sudoku (`no citing test found`).
   - *(4) Continued or pivoted?* Continued lineage from Block Diffusion and structured-schedule diffusion.

6. **PRISM (`arXiv:2510.01384`, Kim et al., Harvard/MIT, Oct 2025) vs. ReMDM (`arXiv:2503.00307`, Wang et al., Cornell, NeurIPS 2025) & P2 (`arXiv:2502.03540`, Peng et al.):**
   - *(1) Superseded?* PRISM supersedes heuristic `ReMDM-conf` on Sudoku, OWT, and MBPP; `CoRe` (`arXiv:2602.04096`, ICML 2026) offers a training-free instability alternative.
   - *(2) Cited by whom?* ReMDM and P2 are widely cited independently across 2025–2026 (including PRISM, CoRe, and independent entropy evaluations). PRISM itself has limited independent citations so far (late 2025).
   - *(3) Positive or negative?* `ReMDM-conf`: **Contradicted on diversity** (entropy suppression in independent 2025–2026 tests + our own 2026-10-30 experiment). `PRISM`: **Supports** (direct Sudoku gains over `ReMDM-conf`, no independent contradiction found).
   - *(4) Continued or pivoted?* Field pivoted from naive heuristic confidence remasking toward **learned quality/instability remasking** (PRISM, CoRe) or hybrid-noise training (GIDD, `arXiv:2503.04482`).

7. **SCMDM (`arXiv:2604.26985`, Cardei, Ta, & Fioretto, Apr 2026) & CoDD (`arXiv:2603.00045`, Li et al., Mar 2026):**
   - *(1) Superseded?* No (spring 2026 preprints).
   - *(2) Cited by whom?* **No independent citing test found yet.**
   - *(3) Positive or negative?* Authors report strong gains (`SCMDM`: `42.89 -> 23.72` OWT GenPPL + molecular validity; `CoDD`: gains on GSM8K/MATH500/GPQA/MBPP; `no citing test found`).
   - *(4) Continued or pivoted?* Active 2026 frontier on breaking MDLM factorization/self-conditioning limits.

8. **Clip-Cov / KL-Cov (`arXiv:2505.22617`, Cui et al., Tsinghua/Shanghai AI Lab, May 2025):**
   - *(1) Superseded?* No — foundational empirical law and mitigation for RLVR entropy collapse.
   - *(2) Cited by whom?* Widely cited across 2025–2026 RLVR and diffusion-RL studies (`SPG`, `StableDRL`, and reasoning-RL papers).
   - *(3) Positive or negative?* **Supports** — independently replicated as standard diagnosis and mitigation for policy entropy collapse in verifiable-reward RL.
   - *(4) Continued or pivoted?* Continued — standard practice in 2026 RLVR pipelines.

---

## 5. Concrete Phased Experiment Plan for Pretrained Ettin 17M (Colab L4)

Following `.claude/skills/name-experiments/SKILL.md` (difference first; shared settings in caption) and `AGENTS.md` (reuse existing CLI flags first before adding minimal flag-driven code; select checkpoints by lowest `unguided_illegal_share` with diversity tracking):

**Shared across all 17M arms:** Pretrained Ettin 17M (`jhu-clsp/ettin-encoder-17m`, all-global attention `--global-attn-every-n-layers 1`), `214,055` train / `3,344` clean val teams, `644`-token fixed-width JSON canvas, `shuffle_slots = True`, `shuffle_moves = True`, `val_shuffle_slots = True`, `global_batch = 128`, `--auto-batch --target-vram-frac 0.85` on Colab L4 (`amp_bf16`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), checkpoint selection by lowest `unguided_illegal_share` (`ask = n/a`, `guidance = 1.0`, `64` fixed-seed draws, **`324` passes = 1 token/pass** to zero out within-step parallel factorization error), and mandatory diversity audit (`effective_species`, `distinct_lineups`, `novel_legal_team_share`, `top_species_share`, `copied_share`).

1. **Stage A1 — Immediate CLI-only high-`t` + unconditional starvation screen (1 minimal flag `--ask-dropout` wired into `TrainConfig`):**
   - **Uniform loss weighting, 35% ask dropout, mixed field/mon masking (`0.5,0.2,0.3`)** (`ettin17m_unif_drop35_mix`) — directly tests fixing the `0.63%` high-`t` unconditional gradient bottleneck using flags that almost entirely already exist (`--loss-weighting uniform --mask-mix 0.5,0.2,0.3 --legality-steps 324`).
   - **Control:** Current **1/t loss weighting, 15% ask dropout, token-only masking** (`ettin17m_invt_drop15_tok`) re-evaluated at `324` passes to isolate the sampler-step effect (`128` vs. `324` passes) before retraining.
2. **Stage A2 — Hierarchical field-priority masking schedule (HMDLM, zero tables):**
   - **Species-first hierarchical schedule, uniform weighting, 35% ask dropout** (`ettin17m_hmdlm_species_first`) — small, clean, flag-driven schedule option in `ettin_mdlm_objective.py` and `ettin_mdlm_sample.py` (`species` level 0 -> `item/ability/nature` level 1 -> `moves/statPoints` level 2) using `slot_field_type_ids`. Directly tests eliminating the `37.5%` species–move mismatch and `70–100%` duplicate-species collision at the root.
3. **Stage B1 — Cold-start offline bridge (if Stage A unguided legality < 25%) or direct post-training:**
   - **Variance-reduced preference optimization with diverse pair selection** (`ettin17m_vrpo_divpo`) — starting from the best Stage A checkpoint, generate `4,096` unguided rollouts, pair rare 214k/legal teams (`chosen`) against self-generated illegal rollouts (`rejected`), and train 2–3 epochs with shared antithetic `(t, mask)` draws (`K = 4`) + 214k MDLM replay.
4. **Stage B2 — Primary online black-box verifier RLVR:**
   - **Sandwiched policy gradient with unconditional clipping, KL anchor, and diversity bonus** (`ettin17m_spg_div`) — critic-free SPG (`ELBO` on Showdown-legal + `EUBO` on Showdown-illegal, StableDRL clipping, `β_KL` to Stage A reference, 214k replay, `Clip-Cov`, and inverse-batch-frequency species/line-up diversity bonus).
   - **Success gate:** Raise unguided (`ask = n/a`, `g = 1.0`) first-try legality past **`50%+`** (Gate A) while keeping `effective_species` and `distinct_lineups` close to the 214k training distribution (zero diversity collapse).
5. **Stage C (Contingency only if Stage B leaves residual consistency conflicts):**
   - **Plug-in learned self-correction remasking** (`ettin17m_prism`) — fine-tune a PRISM per-token quality head on top of the Stage A/B checkpoint and verify both legality and `effective_species` on 256 held-out draws.

---

## 6. Primary-Source Reference List

- **Ho & Salimans (2022):** *Classifier-Free Diffusion Guidance*, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598).
- **Wallace et al. (CVPR 2024):** *Diffusion Model Alignment Using Direct Preference Optimization* (Diffusion-DPO), [arXiv:2311.12908](https://arxiv.org/abs/2311.12908).
- **Sahoo et al. (NeurIPS 2024):** *Simple and Effective Masked Diffusion Language Models* (MDLM), [arXiv:2406.07524](https://arxiv.org/abs/2406.07524).
- **Zhao, Shi, Chen, Druckmann, Mackey, & Linderman (NeurIPS 2025):** *Informed Correctors for Discrete Diffusion Models*, [arXiv:2407.21243](https://arxiv.org/abs/2407.21243).
- **Schiff et al. (ICLR 2025):** *Simple Guidance Mechanisms for Discrete Diffusion Models*, [arXiv:2412.10193](https://arxiv.org/abs/2412.10193).
- **Lanchantin et al. (Meta/NYU/ETH, Jan 2025):** *Diverse Preference Optimization* (DivPO), [arXiv:2501.18101](https://arxiv.org/abs/2501.18101).
- **Peng et al. (Feb 2025):** *Path Planning for Masked Diffusion Model Sampling* (P2), [arXiv:2502.03540](https://arxiv.org/abs/2502.03540).
- **Wang, Schiff, Sahoo, & Kuleshov (NeurIPS 2025):** *Remasking Discrete Diffusion Models with Inference-Time Scaling* (ReMDM), [arXiv:2503.00307](https://arxiv.org/abs/2503.00307).
- **von Rütte et al. (ICML 2025):** *Generalized Interpolating Discrete Diffusion* (GIDD), [arXiv:2503.04482](https://arxiv.org/abs/2503.04482).
- **Borso, Paglieri, Wells, & Rocktäschel (Mar 2025):** *D3PO: Preference-Based Alignment of Discrete Diffusion Models*, [arXiv:2503.08295](https://arxiv.org/abs/2503.08295).
- **Arriola et al. (ICLR 2025 Oral):** *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* (BD3-LMs), [arXiv:2503.09573](https://arxiv.org/abs/2503.09573).
- **Zhao, Gupta, Zheng, & Grover (Apr 2025):** *d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning* (diffu-GRPO), [arXiv:2504.12216](https://arxiv.org/abs/2504.12216).
- **Zhu et al. (May 2025):** *LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models* (VRPO), [arXiv:2505.19223](https://arxiv.org/abs/2505.19223).
- **Cui et al. (May 2025):** *The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models* (Clip-Cov / KL-Cov), [arXiv:2505.22617](https://arxiv.org/abs/2505.22617).
- **Tang, Dolga, Yoon, & Bogunovic (ICLR 2026):** *wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models*, [arXiv:2507.08838](https://arxiv.org/abs/2507.08838).
- **He, Renz, Cao, & Geiger (Aug 2025):** *MDPO: Overcoming the Training-Inference Divide of Masked Diffusion Language Models*, [arXiv:2508.13148](https://arxiv.org/abs/2508.13148).
- **Wang, Yang, Wang et al. (ICLR 2026):** *Revolutionizing Reinforcement Learning Framework for Diffusion Large Language Models* (TraceRL), [arXiv:2509.06949](https://arxiv.org/abs/2509.06949).
- **Peng et al. (Sep 2025):** *Planner Aware Path Learning in Diffusion Language Models Training* (PAPL), [arXiv:2509.23405](https://arxiv.org/abs/2509.23405).
- **Yang, Chen, Hu, & Shao (Sep 2025):** *Taming Masked Diffusion Language Models via Consistency Trajectory Reinforcement Learning with Fewer Decoding Steps* (CJ-GRPO), [arXiv:2509.23924](https://arxiv.org/abs/2509.23924).
- **Kim, Kim, Lee, Pan, Kim, Kakade, & Chen (Oct 2025):** *Fine-Tuning Masked Diffusion for Provable Self-Correction* (PRISM), [arXiv:2510.01384](https://arxiv.org/abs/2510.01384).
- **Wang, Rashidinejad, Su, ..., Jaakkola, Tian, & Liu (ICLR 2026):** *SPG: Sandwiched Policy Gradient for Masked Diffusion Language Models*, [arXiv:2510.09541](https://arxiv.org/abs/2510.09541).
- **Ou et al. (ICLR 2026):** *Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective* (ESPO), [arXiv:2512.03759](https://arxiv.org/abs/2512.03759).
- **Zhai, Mollah, Wang, & Shah (ICML 2026):** *CORE: Context-Robust Remasking for Diffusion Language Models*, [arXiv:2602.04096](https://arxiv.org/abs/2602.04096).
- **Kim, Geuter, Alvarez-Melis, Kakade, & Chen (Feb 2026):** *Stop Training for the Worst: Progressive Unmasking Accelerates Masked Diffusion Training* (PUMA), [arXiv:2602.10314](https://arxiv.org/abs/2602.10314).
- **Li, Shao, Wang, Yu, Van den Broeck, & Liu (Mar 2026):** *Breaking the Factorization Barrier in Diffusion Language Models* (CoDD), [arXiv:2603.00045](https://arxiv.org/abs/2603.00045).
- **Zhong et al. (Mar 2026):** *Stabilizing Reinforcement Learning for Diffusion Language Models* (StableDRL), [arXiv:2603.06743](https://arxiv.org/abs/2603.06743).
- **Cardei, Ta, & Fioretto (Apr/Jun 2026):** *Simple Self-Conditioning Adaptation for Masked Diffusion Models* (SCMDM), [arXiv:2604.26985](https://arxiv.org/abs/2604.26985).
- **Hong et al. (May 2026):** *Understanding and Accelerating the Training of Masked Diffusion Language Models* (Bell-shaped time sampling), [arXiv:2605.13026](https://arxiv.org/abs/2605.13026).
- **Anonymous / ArXiv (Sep 2026):** *On Trajectory-Aware Training for Masked Diffusion Language Models* (PUMBA), [arXiv:2609.37974](https://arxiv.org/abs/2609.37974).
- **Gushchin, Baranchuk, & Korotin (Sep 2026):** *Alpha Diffusion Language Models: Factorization Alone Is Not the Problem*, [arXiv:2609.38066](https://arxiv.org/abs/2609.38066).
- **Anonymous ICLR 2027 submission (Sep 2026, OpenReview):** *The Parallel-Decoding Score of Masked Diffusion Language Models Is Not a Mutual Information*.
- **Kim, Hong, Choi, Chao, Yun, & Krishnan (Oct 2026):** *Pivot-SD: Efficient Self-Distillation for Masked Diffusion Language Models*, [arXiv:2610.03665](https://arxiv.org/abs/2610.03665).
- **Gupta, Satwik, Aggarwal, Gurnani, Mondal, Khandelwal, Garg, & Singla (Oct 2026):** *Hierarchical Masked Diffusion Language Models* (HMDLM), [arXiv:2610.29255](https://arxiv.org/abs/2610.29255).
