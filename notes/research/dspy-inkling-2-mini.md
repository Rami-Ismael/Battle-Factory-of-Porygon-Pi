# DSPy Prompt Optimization Recipe and Cost Audit for Inkling 2 Mini (#476)

## Verdict

**The repository already contains a complete, non-contaminated DSPy 3.4.1 optimization and evaluation stack (`code/scripts/dspy_structure.py`, `dspy_optimize.py`, `mercury_dspy_grid.py`) that combines per-slot Regulation M-B legal-choice schemas (`--constraints legal-choices`, from `scripts/legal_options.py`) with `dspy.GEPA` (`budget="light"`, `ShapeAwareProposer`, `LenientChatAdapter`).** Running this pipeline on `thinkingmachines/inkling-2-mini` via OpenRouter (`darkbloom/nvfp4`) directly eliminates the root cause of **94/142 (66.2%)** of base Inkling 2 Mini's failures (74 illegal moves + 20 illegal abilities) and shrinks prompt size from **51.3k → ~22k tokens**, costing **~$0.23** for a zero-shot transfer evaluation of the existing GEPA program and **~$0.95–$1.17** for a fresh Inkling-specific GEPA + Foul Play ridge compilation + 270-task evaluation (well inside our **$25.00** budget cap).

## 1. How `mercury-dspy` Structured Its Pipeline

Inspected files:
- `/Users/ramiismael/vgc-data/mercury-dspy/heldout/program.json`
- `/Users/ramiismael/vgc-data/mercury-dspy/heldout/collect.log`
- `.claude/worktrees/dspy-mercury-prompt-optimization-0234e2/code/docs/dspy-structure-experiment.md`
- `.claude/worktrees/dspy-mercury-prompt-optimization-0234e2/code/scripts/dspy_optimize.py`
- `.claude/worktrees/dspy-mercury-prompt-optimization-0234e2/code/scripts/mercury_dspy_grid.py`

### Core Components
1. **Compact patch output (`fills: list[Fill]` via `ChatAdapter`):**
   - Instead of re-emitting all 6 Pokémon (`notes/team_completion_pipeline/pipeline.py`), the model outputs only `[[ ## fills ## ]]` containing `{path, value}` patches for the masked paths, validated by `llm_completion.apply_completion` + `showdown_validator`.
   - Opponents are passed as Showdown pastes (~19k–21k tokens) rather than verbose JSON (51.3k tokens), cutting input tokens by **~58%**.
2. **Per-task legal-choice Pydantic types (`--constraints legal-choices`):**
   - Built from `data/regmb-vocabulary.json` and `scripts/legal_options.py`:
     - `move`: enumerates only that species' legal Reg M-B learnset minus moves already in the slot.
     - `ability`: enumerates only abilities legal for that species and compatible with its held item.
     - `item`: enumerates only legal Reg M-B items compatible with the slot's ability, minus items held by fixed teammates and reserved Mega Stones.
     - `nature`: enumerates the 25 natures.
     - `evs` (Stat Points): enforces `HP, Atk, Def, SpA, SpD, Spe` in `0..32` plus a required `total <= 66` self-check field.
   - On `inception/mercury-2.5` (270-task held-out Mask Lab grid, `collect.log`), this DSPy program raised legality at `medium` from **149/270 (55.2%) → 219/270 (81.1%)** and at `high` from **183/270 (67.8%) → 252/270 (93.3%)** at a total 4-arm cost of **$0.680** (`off` $0.222, `low` $0.087, `medium` $0.176, `high` $0.195).
3. **GEPA compilation with `ShapeAwareProposer` (`dspy_optimize.py`):**
   - **Disjoint train/dev starters:** Samples **12 fresh training starters (84 tasks)** and **8 fresh dev starters (56 tasks)** (`seed = 20261015`), excluding every evaluation starter and meta-pool team.
   - **`LenientChatAdapter`:** Catches Pydantic schema refusals and returns `Refused(reason)` to the metric so GEPA sees the exact field/value violation (`Rejected: ...`) rather than a generic parse failure.
   - **`ShapeAwareProposer`:** Injects a compacted schema (`compact_schema`) and `ANSWER_CONTRACT` into every reflection example so the reflection LM never writes instructions that contradict the required schema (such as dropping `total` from `evs`).

## 2. Adapting the Metric to the Foul Play Ridge Predictor (`predictor_team_only`)

- In `dspy_optimize.py`, `Metric` currently scores `0.0` for illegal completions and either `1.0` (legality-only) or `alpha + (1 - alpha) * bc_win_rate` (`--battles`, which required 50 live Showdown battles per candidate).
- Replacing `battle_panel` in `Metric` with the **Foul Play ridge matchup predictor (`predictor_team_only`, 5-fold RMSE `0.0913` from #419)** evaluated over the **39 training opponents only** (keeping the 10 validation opponents and 50 held-out teams untouched) gives **instant (<5 ms), zero-battle-noise feedback** during GEPA compilation.

## 3. OpenRouter (`darkbloom/nvfp4`) Token & Dollar Cost Audit

Using `darkbloom/nvfp4` rates ($0.02625/M uncached input, $0.013125/M cached input, $0.105/M output) with the compact ~22k-token DSPy paste+schema prompt (~74% prefix cache hit rate → ~$0.00037 input/call) and ~3.5k–6k output tokens/call (~$0.00037–$0.00063 output/call ≈ **$0.0008–$0.0010/call**):

| DSPy Arm / Stage | Calls | Est. Input Tokens / Call | Est. Output Tokens / Call | Est. Cost (`darkbloom/nvfp4`) | Purpose |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Arm 2A: Frozen `mercury-dspy` GEPA program + `legal-choices` (0 compile calls)** | 270 | ~22,000 (74% cached) | ~4,500 (`medium`) | **~$0.23** | Measures how much `legal-choices` + existing GEPA instructions fix Inkling 2 Mini's 94 move/ability errors immediately |
| **Arm 2B: Fresh Inkling 2 Mini GEPA `light` compile (84 train + 56 dev tasks, ridge metric)** | ~520 task + ~15 reflect | ~22,000 | ~4,500 | **~$0.52 task + ~$0.20 reflect = ~$0.72** | Tailors instructions specifically to Inkling 2 Mini's failure modes & Foul Play ridge win rate on the 39 training opponents |
| **Arm 2B Eval: 270-task Mask Lab grid on compiled Inkling GEPA program** | 270 | ~22,000 (74% cached) | ~4,000 | **~$0.22** | Apples-to-apples 270-task evaluation against Base Prompting ($0.525) and Unsloth SFT/RL |
| **Total DSPy Phase (2A + 2B compile + 2B eval)** | **~1,075** | — | — | **~$1.17 total** | Uses **< 5%** of the $25.00 map budget cap |
