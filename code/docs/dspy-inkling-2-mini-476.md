# DSPy Prompt Optimization Recipe and OpenRouter Cost Audit for Inkling 2 Mini (#476)

Source-verified research artifact for [DSPy prompt optimization recipe for Inkling 2 Mini masked completion: how did mercury-dspy structure its signature, metric, and opponent split, and what will OpenRouter compilation cost?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/476), on the parent map [Inkling 2 Mini masked completion: does DSPy prompting or Unsloth fine-tuning beat base prompting and the 84-field diffusion model under the Foul Play ridge predictor?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/473). Reconciled against the completed [Mask Lab Foul Play evaluation (#474)](mask-lab-foul-play-474.md) and unblocks [pre-registration (#477)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/477) and [DSPy execution (#478)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/478).

## Verdict

The repository already ships a complete, non-contaminated **DSPy 3.4.1** request, constraint, and compilation stack (`code/scripts/dspy_structure.py`, `code/scripts/dspy_optimize.py`, `code/scripts/mercury_dspy_grid.py`, `code/scripts/legal_options.py`). Adapting this stack from `inception/mercury-2.5` to **Thinking Machines: Inkling 2 Mini** (`thinkingmachines/inkling-2-mini`) on OpenRouter (`darkbloom/nvfp4`) with the **Team-only ridge predictor** (`predictor_team_only`, fitted on 500 pilot teams over the **39 training opponents** only):

1. **Targets 140 of 142 base Inkling 2 Mini failures (98.6% target; Inkling has not yet run with the recipe):** **96** closed-book Regulation M-B rule misses (`74` illegal moves + `20` illegal abilities + `2` illegal/duplicate items) map directly to per-slot `--constraints legal-choices` enums; **4** unmasked-field edits are eliminated by patch-only `[[ ## fills ## ]]` output; and **40** reasoning-loop truncations (`finish_reason = "length"` at 16,384 tokens, `16,294` mean reasoning tokens) are targeted by replacing verbose JSON (`51,282` mean prompt tokens on Inkling 2 Mini) with compact Showdown pastes plus explicit legal-choice schemas (`21,089` mean prompt tokens measured on Mercury 2.5 DSPy).
2. **Stays strictly uncontaminated across both starters and opponents:** GEPA compiles on **12 fresh training starters (84 tasks)** and **8 fresh dev starters (56 tasks)** disjoint from all 5 Mask Lab evaluation starters (270 tasks), while prompts and the ridge metric see only the **39 training opponents** from `code/docs/opponent-split.json` — leaving the **10 unseen validation opponents** and **50 held-out tournament teams (ranks 51–100)** completely untouched.
3. **Costs $1.10–$1.55 in realistic regimes ($1.98 even under a 0%-cache stress test) — under 8% of the $25.00 map budget cap:** Exact `darkbloom/nvfp4` pricing (`$0.02625/M` uncached input, `$0.013125/M` cached input, `$0.105/M` output) fits all 268 priced baseline calls to `$0.000000000` maximum residual, leaving **$23.02–$23.89** of the `$25.00` cap for Unsloth supervised fine-tuning and reinforcement learning.

## Visual Artifacts

All three figures are generated reproducibly by [`code/scripts/dspy_inkling_476_figures.py`](../scripts/dspy_inkling_476_figures.py) (with verified machine-readable snapshot [`artifacts/dspy-inkling-2-mini-476/summary.json`](../../artifacts/dspy-inkling-2-mini-476/summary.json)):

1. **Architecture and zero-contamination split:** [`fig1_pipeline_and_split.html`](../../artifacts/dspy-inkling-2-mini-476/fig1_pipeline_and_split.html) — five-stage `mercury-dspy` pipeline (`CompleteMaskedTeam` → `legal_completion_type` → `LenientChatAdapter` → Showdown validator + `predictor_team_only` → `dspy.GEPA` + `ShapeAwareProposer`) and disjoint starter/opponent partitions.
2. **Inkling 2 Mini failure anatomy vs. Mercury 2.5 DSPy lift:** [`fig2_failures_and_mercury_lift.html`](../../artifacts/dspy-inkling-2-mini-476/fig2_failures_and_mercury_lift.html) — base Inkling 2 Mini's 142 failures by family (5 random HPS starters, 270 masks) alongside Mercury 2.5's measured plain-vs-DSPy legality lift on a parallel 270-mask held-out tournament grid (`heldout-starters`, same 6-family mix, 0/270 task-ID overlap).
3. **GEPA reflection ablation and OpenRouter budget audit:** [`fig3_gepa_ablation_and_cost.html`](../../artifacts/dspy-inkling-2-mini-476/fig3_gepa_ablation_and_cost.html) — why `ShapeAwareProposer` is mandatory (preventing the −14.5 pp high-reasoning crash) plus itemized `darkbloom/nvfp4` dollar cost across three reasoning/cache sensitivity regimes.

---

## 1. How `mercury-dspy` Structured Its Signature, Constraints, and Optimizer

Inspected primary files:
- `code/scripts/dspy_structure.py` (DSPy 3.4.1 signature, strict Pydantic types, `legal_completion_type`, `ChatAdapter`)
- `code/scripts/dspy_optimize.py` (`prepare`, `LenientChatAdapter`, `Completion`, `Metric`, `ShapeAwareProposer`, `optimize`)
- `code/scripts/mercury_dspy_grid.py` (270-task held-out Mask Lab harness)
- `code/docs/dspy-structure-experiment.md` (Phase 1 & Phase 2 measured Mercury 2.5 ablations)
- `~/vgc-data/mercury-dspy/heldout/program.json`, `collect.log`, and 1,080 per-task completion logs (`off`, `low`, `medium`, `high`)

### 1.1 Signature and Compact Prompt Packaging (`dspy_structure.py`)

`dspy_structure.signature` constructs a `CompleteMaskedTeam` DSPy signature whose typed inputs preserve the baseline's exact information (checked per task by `check_information`):

- **Input fields:** `format: str`, `opponents: list[str]` (compact Showdown pastes rather than verbose per-field JSON), `masked_team: list`, `requested_paths: list[list[int | str]]` (plus `legal_species` / `regulation_reference` when declared by the prompt version).
- **Output field:** `fills`, formatted through `dspy.ChatAdapter(use_json_adapter_fallback=False)` as `[[ ## fills ## ]] … [[ ## completed ## ]]`. Rather than regenerating all six Pokémon, the model outputs only patches for the masked paths, which `as_fills` maps back into `{"fills": [{"path": ..., "value": ...}]}` before running `llm_completion.apply_completion` and the Showdown validator (`showdown_validator`).
- **Prompt size comparison across the two formats:** Inkling 2 Mini's raw JSON `regmb@16384` prompt averaged **51,282 tokens** across its 270 HPS tasks, whereas Mercury 2.5's compact Showdown-paste + typed-schema DSPy prompt averaged **21,089 tokens** across its 270 `heldout-starters` tasks (ranging from `19,336` on Abilities to `25,447` on Whole Pokémon; exact Inkling 2 Mini DSPy token counts will be measured in #478 because the two models use different tokenizers).

### 1.2 Per-Task Legal-Choice Answer Schemas (`--constraints legal-choices`)

When `--constraints legal-choices` is active, `legal_completion_type(masked_team, paths)` builds a task-specific Pydantic `Completion` model (`extra="forbid"`) backed by `code/scripts/legal_options.py` (shared with the Jev baseline, stricter since 2026-10-27):

| Masked path | Dynamic Pydantic field | Allowed values enforced by schema |
| :--- | :--- | :--- |
| `move` | `slot{i}_move{m}` (`Slot{i}Move`) | Species' legal Regulation M-B learnset minus moves already fixed in that slot |
| `ability` | `slot{i}_ability` (`Slot{i}Ability`) | Species' legal abilities compatible with its fixed item (dropping abilities whose every legal item a teammate holds) |
| `item` | `slot{i}_item` (`Slot{i}Item`) | Legal Regulation M-B items compatible with the slot's fixed ability, minus items held by teammates and Mega Stones reserved by another hidden-item slot |
| `nature` | `slot{i}_nature` (`Nature`) | Exact 25 Pokémon natures |
| `evs` (Stat Points) | `slot{i}_evs` (`StatPoints`) | `StrictInt` `0..32` for `HP, Atk, Def, SpA, SpD, Spe` plus a required `total` (`maximum: 66`) self-check field stripped before validator scoring |
| Whole Pokémon | `slot{i}` (`PokemonSet`) | Unheld species families (`Species Clause`), unheld items (`Item Clause`), regulation-wide ability/nature/4-move enums, and `StatPoints` |

During GEPA compilation (`dspy_optimize.py`), two adapter and proposer mechanics make per-task schemas work cleanly:

1. **`LenientChatAdapter` (`lenient()`):** Wraps `ChatAdapter` with `_prepare_response_format = None` (matching inference byte-for-byte) and converts `dspy.AdapterParseError` into `Refused(S.refusal_message(exc))` so GEPA sees the exact rejected field and value (`Rejected: ...`) rather than an opaque parse failure.
2. **`ShapeAwareProposer` + `compact_schema` + `ANSWER_CONTRACT`:** Because GEPA's default reflection prompt never shows the per-task Pydantic schema, an unshaped reflection model (**Unshaped external GEPA (GPT-6 Luna, no answer shape)**) generalized `"evs keys are HP..Spe"` into *"do not add a `total` field"*, crashing high-reasoning legality by **−14.5 pp** (`56.5%` pooled vs. `59.1%` unoptimized). Injecting each task's compacted answer schema (`compact_schema`, summarizing long enums by size) alongside `ANSWER_CONTRACT` turned **Shape-aware external GEPA (GPT-6 Luna, `ShapeAwareProposer`)** into the top arm at every reasoning level (**+3.6 to +7.6 pp**, **64.6%** pooled legality; `$0.706` Mercury task + `$0.196` Luna reflection).

---

## 2. Empirical Proof: Inkling 2 Mini Failure Anatomy vs. Mercury 2.5 DSPy Lift

Auditing `/Users/ramiismael/vgc-data/mask_lab_runs/inkling-2-mini/eval-masklab-darkbloom.jsonl` (270 tasks cut from 5 random HPS starters + 18 retried transport errors; `$0.525107` total; `73.84%` prefix cache hit rate) beside `/Users/ramiismael/vgc-data/mercury-dspy/heldout/` (270 masks of the same 6-family mix cut from 5 held-out tournament starters, `heldout-starters`, 0/270 task-ID overlap) shows why this exact recipe fits Inkling 2 Mini's bottleneck:

| Mask Lab family | Base Inkling 2 Mini legal | Base Inkling 2 Mini failures (`142` total) | Mercury 2.5 plain → DSPy (`medium`) | Mercury 2.5 plain → DSPy (`high`) |
| :--- | ---: | :--- | ---: | ---: |
| **Moves (120)** | 22 (18.3%) | **74** illegal move + **24** length truncation | 77 → **86** (71.7%) | 91 → **115** (95.8%) |
| **Abilities (30)** | 5 (16.7%) | **20** illegal ability + **5** length truncation | 13 → **29** (96.7%) | 19 → **30** (100.0%) |
| **Whole Pokémon (30)** | 22 (73.3%) | **4** truncation + **3** unmasked edit + **1** empty error | 8 → **19** (63.3%) | 11 → **23** (76.7%) |
| **Natures (30)** | 24 (80.0%) | **6** length truncation | 18 → **30** (100.0%) | 21 → **30** (100.0%) |
| **Items (30)** | 27 (90.0%) | **2** illegal/duplicate item + **1** empty stop | 17 → **25** (83.3%) | 20 → **24** (80.0%) |
| **Stat Points (30)** | 28 (93.3%) | **1** truncation + **1** unmasked edit | 16 → **30** (100.0%) | 21 → **30** (100.0%) |
| **All 270 tasks** | **128 (47.4%)** | **96** closed-book rules + **40** truncations + **4** unmasked edits + **2** empty | **149 → 219 (81.1%, +25.9 pp)** | **183 → 252 (93.3%, +25.6 pp)** |

- **Exact coverage:** `96` closed-book rule misses (`74` moves, `20` abilities, `2` items) + `4` unmasked-field edits = **100/142 (70.4%)** structural/learnset errors directly bounded by `legal-choices` + patch-only `fills`. Adding the **40/142 (28.2%)** reasoning-loop truncations (`16,294` mean reasoning tokens, costing `$0.1042` alone on wasted outputs) brings total directly targeted failures to **140/142 (98.6%)**.

---

## 3. Metric Adaptation and Zero-Contamination Split

### 3.1 Replacing Live Battles with `predictor_team_only` (and the #474 Caveat)

In `code/scripts/dspy_optimize.py`, `Metric.__call__` enforces a strict legality gate:
- **Illegal completion:** returns `score = 0.0` with the exact `Refused` or Showdown validator rejection message as written feedback for GEPA reflection.
- **Legal completion:** returns `score = alpha + (1 - alpha) * win_rate` (default `alpha = 0.5`), where `battle_panel` previously ran 50 live behaviour-cloning Showdown battles per candidate.

For Inkling 2 Mini (#478), replacing `battle_panel` with the **Team-only ridge predictor** (`predictor_team_only`, 5-fold pilot RMSE `0.0913` from #419) gives **<5 ms, zero-battle-noise win-rate feedback** inside GEPA without invoking Showdown.

**Reconciled calibration caveat from [#474](mask-lab-foul-play-474.md):** On the 776 battle-legal Mask Lab teams, `predictor_team_only` correlates at *r* = **0.695** overall (*r* = **0.600** on the 10 unseen validation opponents) and preserves 4/4 arm net-Δ ordering, **but** outside Whole Pokémon its correlation drops to *r* = **0.270**, **45.8%** of Mask Lab teams clip to `0%`, and it over-credits Diffusion v3 Moves relative to LLM Whole Pokémon picks. Keeping `alpha = 0.5` (or higher legality weight / unclipped ridge score, to be finalized in #477) ensures legality (`0.0 → 0.5`) remains GEPA's dominant signal while ridge breaks ties among legal candidates.

### 3.2 Zero-Contamination Partition (Starters and Opponents)

| Partition axis | Compile / training set | Held-out evaluation / validation set | Enforcement |
| :--- | :--- | :--- | :--- |
| **Starting teams** | **12 fresh train starters (84 tasks)** + **8 fresh dev starters (56 tasks)** (`seed = 20261015`) | **5 Mask Lab evaluation starters (270 tasks, `seed = 22`)** (`HPS003641`, `HPS005944`, `HPS006846`, `HPS007623`, `HPS007850`) | `run_reasoning_pilot.fresh_starters` excludes all evaluation starters and every meta-pool team |
| **Top-50 meta opponents** (`code/docs/opponent-split.json`) | **39 training opponents** (passed in compile prompt and used to fit `predictor_team_only`) | **10 unseen validation opponents** (`MB129`, `MB383`, `MB517`, `MB573`, `MB581`, `MB583`, `MB689`, `MB712`, `MB715`, `MB756`) | `49` distinct teams (`MB494` deduplicated into `MB493`) clustered into `41` species-distance ≤ 1 families before splitting; `0` overlap |
| **Held-out tournament pool** | *Never visible* | **50 held-out tournament teams (ranks 51–100)** | Checked via `heldout.is_heldout_text` / `heldout.team_ids` |

---

## 4. Verified OpenRouter (`darkbloom/nvfp4`) Token and Dollar Cost Audit

Verifying `usage.cost` across all **268 priced baseline calls** in `eval-masklab-darkbloom.jsonl` confirms the exact `darkbloom/nvfp4` pricing schedule to **`$0.000000000` max absolute error**:

- **Uncached input:** `$0.02625 / 1M tokens`
- **Cached input:** `$0.013125 / 1M tokens` (50% cache discount; baseline achieved **73.84%** prefix cache hit rate)
- **Output (including reasoning tokens):** `$0.105 / 1M tokens`
- **GPT-6 Luna reflection (`~15` calls, `high` effort):** `$0.1964` (measured directly from `~/vgc-data/mercury-dspy/heldout/program.json`)

To make the budget audit conservative against two real risks — (1) GEPA instruction mutations partially invalidating prompt prefix caches during compilation (**50%** compile cache vs. **73.84%** fixed-prompt eval cache), and (2) Inkling 2 Mini retaining its longer base-prompt reasoning length (`8,369` mean legal output tokens, or `10,499` all-call mean including truncations) instead of compressing to `4,500` tokens — we audit three DSPy regimes at a conservative `22,000` prompt tokens/call (measured Mercury DSPy mean is `21,089` for 48 opponents, and smaller for 39 training opponents):

| Cost scenario (1,060 Inkling task calls + ~15 Luna reflection calls) | Arm 2A: Frozen GEPA transfer (270 eval) | Arm 2B: GEPA `light` compile (~520 task + ~15 reflect) | Arm 2B: Compiled prompt eval (270 eval) | Total cost (USD) | Share of $25 cap | Left for Unsloth SFT/RL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base Inkling 2 Mini, Regulation M-B prompt** *(spent baseline, 270 calls)* | — | — | — | **$0.525** | 2.1% | $24.47 |
| **Target compact reasoning** (`4.5k` out, `73.8%` eval / `50%` compile cache) | $0.226 | $0.667 (`$0.471` + `$0.196`) | $0.212 | **$1.105** | **4.4%** | **$23.89** |
| **Base legal reasoning length** (`8.4k` out, `73.8%` eval / `50%` compile cache) | $0.336 | $0.879 (`$0.682` + `$0.196`) | $0.336 | **$1.550** | **6.2%** | **$23.45** |
| **Zero-cache + high-output stress test** (`10.5k` out, `0%` cache) | $0.454 | $1.070 (`$0.874` + `$0.196`) | $0.454 | **$1.977** | **7.9%** | **$23.02** |

Even under the zero-cache, base-truncation-length stress test (**$1.98**), the entire two-arm DSPy phase uses **under 8%** of the `$25.00` cap.

---

## 5. Implementation Checklist for Downstream Execution (#478)

1. **Pin `darkbloom/nvfp4` and retry budget:** Configure `lm_for` with `model = "thinkingmachines/inkling-2-mini"`, `provider = {"order": ["darkbloom/nvfp4"], "allow_fallbacks": False}`, `temperature = 1.0`, `top_p = 1.0`, `max_tokens = 16384`, `reasoning = {"effort": "medium"}`, and `--num-retries 8` (base baseline saw 15 transient HTTP 429s + 3 connection/timeout errors across 288 attempts).
2. **Restrict compile opponents to the 39 training teams:** Pass only the 39 `training` IDs from `code/docs/opponent-split.json` into the compile manifest and `predictor_team_only` metric callback; keep the 10 `validation` opponents exclusively for post-compile evaluation and Foul Play verification (`policy_id = 10` in `~/vgc-data/matchup_regmb.sqlite`).
3. **Run Arm 2A before Arm 2B:** Evaluate the frozen `~/vgc-data/mercury-dspy/heldout/program.json` + `--constraints legal-choices` on the 270-task Mask Lab grid first (`~$0.23–$0.34`, zero compile calls) to isolate the schema-plus-transfer gain before spending `~$0.67–$0.88` on Inkling-specific GEPA compilation.
4. **Verify static prefix ordering:** Keep static opponent pastes and task framing ahead of mutable fields so OpenRouter prefix caching stays near the measured `73.8%` baseline rate during evaluation.
