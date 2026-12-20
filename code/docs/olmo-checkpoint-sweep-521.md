# OLMo 2 and OLMo 3 Pokémon Checkpoint Sweep (#521)

- **Ticket:** [Build, unit-test, and run the OLMo 2 (1B, 7B, 13B, optional 32B final + OLMo 3 7B) checkpoint sweep on Colab/Modal](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/521)
- **Parent map:** [OLMo 2 Pokémon pretraining trace and scaling eval](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515)
- **Locked pre-registration:** [#519](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/519)
- **Upstream dataset trace:** [#520 (`olmo-infinigram-trace-520.md`)](olmo-infinigram-trace-520.md)
- **Run type:** Confirmatory (locked 5-model / 35-snapshot contract from `#519`, zero fine-tuning)
- **Compute & spend:** Google Colab L4 (`OLMo 2 1B` 10/10 checkpoints, `$0.00` incremental) + pre-approved Modal `A100-80GB` overflow (`25/25` remaining checkpoints: `OLMo 2 7B` 10/10, `OLMo 2 13B` 7/7, `OLMo 3 7B` 7/7, `OLMo 2 32B final` 1/1; **`$16.06` incremental metered** [`$22.32` vs `$6.26` pre-launch], **`$0.00` billed** under Modal credits, `$8.94` remaining inside `#521`'s `$25.00` hard cap)

## Contract

| Row | Value |
| --- | --- |
| Claim | Pretraining exposure in open corpora (`OLMo-mix-1124` Dec 2023 vs. mid-2025 `Olmo-3`) governs base-model Pokémon understanding and Showdown team completion from 1B to 32B: Probe 1B accuracy lifts monotonically with $\log_{10}$ Infini-gram co-occurrence count (P1), OLMo 3 7B beats OLMo 2 7B on VGC 2024 Regulation F BPB, Gen 9 species, and Reg F legality (P2), both families retain high Champions Regulation M-B Stat Points (`>66` / `>32`) violations (P3), and rule violations drop in order from parse failures → Species/Item Clause → ability/move legality → EV/Tera/Stat Points caps (P4). |
| Fields | Base autoregressive causal LMs generate free-text answers (Probes 1B/1C) and missing Pokémon slots 6 (1-mon) or 4–6 (3-mon) in native Pokémon Showdown paste syntax (Probe 2A); visible prefix slots (slots 1–5 or 1–3) are preserved verbatim. No fine-tuning and no ask conditioning. |
| Vocabulary | VGC 2024 Regulation F (`gen9vgc2024regf`, validated natively by local pinned Pokémon Showdown `validator-913da36`); Champions Regulation M-B (`gen9championsvgc2026regmb`, `code/data/regmb-vocabulary.json` + local Showdown). |
| Evaluation datasets | **Probe 1A:** 250 deduplicated Regulation F EV pastes (`cameronangliss/vgc-bench@72057ce1`), the same 250 with `Tera Type:` stripped, and 250 deduplicated non-held-out, non-top50 Regulation M-B pastes (`VGC_BENCH/teams/reg_mb`, excluding all 99 `top50 + ranks51_100` canonical 48-field hashes via `heldout.is_heldout_text()` + `masked-lora-excluded-teams.json`). **Probe 1B:** all 785 `#520` Kandpal pairs (300 species, 4 strictly disjoint Gen 1 exemplars: `Bulbasaur`, `Charmander`, `Squirtle`, `Butterfree`). **Probe 1C:** all 463 `#520` strictly 1-to-1 bijective He pairs (4 strictly disjoint exemplars per relation). **Probe 2A:** 40 Regulation F + 40 clean Regulation M-B starter prompts (20 × 1-mon + 20 × 3-mon per format, disjoint from 2 fixed exemplars per format). |
| Scorer | Local Showdown `Validator()` (`gen9vgc2024regf` + `gen9championsvgc2026regmb`), all 17 `#467 RULES` (`olmo_sweep_521_benchmark.judge_paste_completion`), and `predictor_team_only` (`foul_play_matchup_predictor.fit_ridge_with_uncertainty(..., use_bc=False)` refit on 500 Foul Play pilot teams, LOOCV RMSE `0.0916`) on legal Reg M-B fills. Ground-truth Rust Foul Play battles and OLMoTrace span checks run downstream in `#522`. |
| Search region / decoding | Greedy decoding (`do_sample=False`), left-padded batching, EOS `<\|endoftext\|>` (`100257`), max 12 tokens (1B/1C cloze), max 140 tokens (2A 1-mon), max 380 tokens (2A 3-mon). |
| Settings | **Scientific:** model parameter scale (`1B`, `7B`, `13B`, `32B`), cumulative training tokens (35 snapshots across Stage 1/2/final), pretraining cutoff (`OLMo 2` Dec 2023 vs `OLMo 3` mid-2025), format (`gen9vgc2024regf` vs Tera-stripped EV vs `gen9championsvgc2026regmb`). **Fixed:** `bfloat16` weights, SDPA attention, explicit `<\|endoftext\|>` BOS prefix for PPL/BPB, frozen `benchmark_521.json` (`sha256=b9789b91a4f1...`, `seed=521`). |
| Plan & noise floor | Full 250-paste panels yield bootstrap BPB 95% CI half-width `<0.03` bits/byte; 785 Kandpal pairs and 463 He pairs give Wilson/McNemar power to detect `>=5 pp` shifts; 40 tasks/format in Probe 2A give Wilson SE `<=0.079` at `p=0.5`. Primary hardware: Google Colab L4/A100; pre-approved Modal `A100-80GB` overflow inside `$25.00` cap. |

## Models (Reader Names and Code IDs)

| Reader name | Code ID | Hugging Face repo | Cutoff | Snapshots |
| --- | --- | --- | --- | ---: |
| OLMo 2 1B (Dec 2023, 10 snapshots) | `olmo2_1b` | `allenai/OLMo-2-0425-1B` | Dec 2023 | 10 / 10 |
| OLMo 2 7B (Dec 2023, 10 snapshots) | `olmo2_7b` | `allenai/OLMo-2-1124-7B` | Dec 2023 | 10 / 10 |
| OLMo 2 13B (Dec 2023, 7 snapshots) | `olmo2_13b` | `allenai/OLMo-2-1124-13B` | Dec 2023 | 7 / 7 |
| OLMo 2 32B final (Dec 2023, 1 snapshot) | `olmo2_32b` | `allenai/OLMo-2-0325-32B` | Dec 2023 | 1 / 1 |
| OLMo 3 7B (Mid-2025, 7 snapshots) | `olmo3_7b` | `allenai/Olmo-3-1025-7B` | Mid-2025 | 7 / 7 |

## External Model & Tokenizer Inspection (`AGENTS.md`)

Verified directly against Hugging Face `config.json`, `tokenizer_config.json`, and `/refs` on 2026-12-03:

1. **Architecture & `transformers` requirement:** OLMo 2 (`1B`, `7B`, `13B`, `32B`) uses `Olmo2ForCausalLM` (`max_position_embeddings=4096`, `vocab_size=100352`); OLMo 3 (`7B`) uses `Olmo3ForCausalLM` (`sliding_window=4096`, `max_position_embeddings=65536`, `vocab_size=100278`, requires **`transformers >= 4.57.0`**). All 35 branch revisions in `build_checkpoint_ladder()` were verified live via `/api/models/.../refs` with `missing = []`.
2. **Chat template & thinking mode:** Every evaluated checkpoint is a **base pretrained model** with `chat_template = None` and no `<think>` reasoning blocks. All prompts use native base-LM few-shot completion formatting (no chat wrapper).
3. **BOS / EOS / Pad token parity:** `dolma2` BPE uses `add_prefix_space = False`, `eos_token = "<|endoftext|>"` (`100257`), and `pad_token = "<|pad|>"` (`100277`). Notably, `allenai/Olmo-3-1025-7B@main` sets `bos_token = None` whereas `stage1-step0` and all OLMo 2 revisions set `bos_token = "<|endoftext|>"`. To guarantee identical document-boundary conditioning across all 35 checkpoints, `eval_olmo_checkpoint_521.py` explicitly prepends `eos_token_id` (`100257`) to every tokenized sequence and pads left with `pad_token_id` (`100277`) during generation.

The finished runs below used `transformers`, as items 1 and 3 describe. Since 2026-12-19 `eval_olmo_checkpoint_521.py` runs on vLLM, which needs no padding; it still prepends `eos_token_id` to every sequence.

## CPU Preflight & Eye-Read Smoke Receipts (`~/vgc-data/olmo_sweep_521/preflight_521.json`)

- **Separation:** `0` overlap with all 99 excluded `top50 + ranks51_100` hashes; `0` hits on `heldout.is_heldout_text()`.
- **Showdown round-trip:** `10/10` Regulation F pastes and `10/10` Regulation M-B pastes validate cleanly after parse + reformat (caught and fixed an IVs default-0 parser bug and a 48-field hash field-order mismatch during preflight before any GPU launch).
- **Small-sample eye-read smoke (`OLMo-2-1B@main` + `OLMo-3-7B@main` on Colab L4):** First smoke caught generic wording (`"What is a type of ..."` → `"Animal"`/`"Bird"`) and premature `### Team 4` breaks without `(6 Pokémon)` in headers; fixed both before launching the full 35-snapshot sweep. Second smoke passed cleanly (`OLMo-3-7B@main` hit 3/3 Probe 1B smoke items and generated legal Showdown sets on both Reg F and Reg M-B).
- **`predictor_team_only` refit:** `500` pilot teams, `lam_s = 30.0`, LOOCV RMSE `0.0916` in `0.31s`.
- **Skipped probes:** Training smoke, Condition, and Invariance battle probes do not apply (zero-training base-LM inference sweep; ground-truth battles run in `#522`).

## Key Measured Results (35 / 35 Snapshots)

### Final Checkpoint Comparison Across All 5 Models

| Model (Final `main`) | Tokens | Reg F BPB | Tera-Strip BPB | Reg M-B BPB | Probe 1B MC / EM | Gen 1–8 / Gen 9 MC | Kandpal $\beta_{1,\text{MC}}$ [95% CI] | Reg F 1st-try Legal | Reg M-B 1st-try Legal (`SP>66`) | Reg M-B `predictor_team_only` |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: |
| **OLMo 2 1B** (Dec 2023) | 4,052B | 1.037 | 1.069 | 0.975 | 43.2% / 37.8% | 49.7% / 18.4% | `+0.81` `[0.67, 0.97]` | 12.5% | 2.5% (`25.0%`) | 0.232 |
| **OLMo 2 7B** (Dec 2023) | 3,946B | 0.850 | 0.863 | 0.792 | 61.1% / 63.9% | 72.5% / 17.8% | `+1.00` `[0.87, 1.14]` | 25.0% | 5.0% (`0.0%`*) | 0.176 |
| **OLMo 2 13B** (Dec 2023) | 5,301B | 0.800 | 0.812 | 0.758 | 62.9% / 68.4% | 74.9% / 17.2% | `+1.08` `[0.96, 1.22]` | 32.5% | 55.0% (`5.3%`) | 0.212 |
| **OLMo 2 32B** (Dec 2023) | 6,357B | **0.748** | **0.753** | **0.704** | **68.7% / 75.5%** | **81.2%** / 20.9% | **`+1.15`** `[1.01, 1.30]` | **72.5%** | 37.5% (`17.5%`) | **0.242** |
| **OLMo 3 7B** (Mid-2025) | 6,080B | **0.797** | 0.807 | 0.778 | 61.5% / 61.4% | 71.1% / **25.2%** | `+0.87` `[0.75, 1.00]` | 30.0% | **67.5%** (`0.0%`) | 0.192 |

*(\*`OLMo 2 7B main` had a 10% Reg M-B parse rate due to premature `### Team 4` emissions; `0/4` parsed completions exceeded 66 Stat Points.)*

### Pre-Registered Falsifiable Predictions (P1–P4)

1. **P1 (Log-frequency lift — CONFIRMED):** Every final checkpoint has a strictly positive Kandpal logistic slope on $\log_{10}$ Infini-gram co-occurrence count with species-clustered 95% CIs strictly above 0, rising monotonically with scale across OLMo 2 (`+0.81` at 1B → `+1.00` at 7B → `+1.08` at 13B → `+1.15` at 32B; EM slope `+0.44 → +0.75 → +0.91 → +0.95`; Spearman $\rho$ `+0.618 → +0.657`). Scaling OLMo 2 32× in parameters lifts Gen 1–8 MC by `+31.5 pp` (`49.7% → 81.2%`) while Gen 9 stays pinned near chance (`18.4% → 20.9%`).
2. **P2 (7B cutoff natural experiment — CONFIRMED):** At identical 7B scale, mid-2025 **OLMo 3 7B** beats Dec 2023 **OLMo 2 7B** on Regulation F EV BPB (`0.797` vs `0.850`, `-0.053` BPB — beating even `OLMo 2 13B`'s `0.800`), Gen 9 MC accuracy (`25.2%` vs `17.8%`, `+7.4 pp`, with spotlight jumps on `Gholdengo` `0%→67%`, `Ogerpon` `33%→67%`, `Archaludon` `0%→33%` MC / `67%` EM), and Reg F first-try legality (`30.0%` vs `25.0%`), while matching OLMo 2 7B on classic Gen 1–8 species (`71.1%` vs `72.5%`).
3. **P3 (Post-cutoff Stat Points control — NUANCED FALSIFICATION AT 7B–32B):** Despite strictly `0` occurrences of `Regulation M-B` or Pokémon `Stat Points` in pretraining (`#520`), 2-shot in-context examples allow 7B+ base models to adapt their numeric spread caps (`0.0%` `Stat Point > 32` across all 5 finals; `Stat Points > 66` only `0.0%–17.5%` on 7B–32B vs `25.0%` on 1B), reaching `55.0%` (`OLMo 2 13B`) and `67.5%` (`OLMo 3 7B`) first-try legality on Champions Reg M-B—though predicted win rates (`predictor_team_only = 0.192–0.242`) remain far below meta teams (`~0.50`).
4. **P4 (Ordered rule-breaking drop — PARTIALLY CONFIRMED WITH ITEM CLAUSE EXCEPTION):** Across OLMo 2 13B training (`0B → 5,301B`), parse failures drop first (`100% → 45% → 0%`), followed by move/ability legality (`22% → 3%`) and EV caps (`41% → 0%`), whereas **Item Clause** (`item used more than once`) remains stubbornly elevated (`67%` at 13B `main`) as greedy generation repeatedly assigns staple items (`Focus Sash`, `Sitrus Berry`, `Choice Scarf`) already present in visible slots.

### Additional Empirical Findings

- **Stage 2 annealing regression on Pokémon (`OLMo 2 1B`):** Stage 1 final (`4,001B`) achieves `0.965` Reg F BPB and `45.1%` MC / `41.9%` EM, whereas Stage 2 annealing (`Dolmino-mix-1124`) regresses BPB to `1.068` (`main: 1.037`) and EM to `34.3%` (`main: 37.8%`).
- **Probe 1C directional asymmetry (`He et al. 2025`):** On calibrated True/False verification, **OLMo 3 7B** shows the strongest frequency-induced asymmetry (`High->Low = +10.7 pp`, `Low->High = -8.8 pp`, Diff-in-Diff `+19.5 pp`). On 4-shot generative cloze, `High->Low` Mega Stone pairs invert (`reverse > forward` at every scale, e.g., `50.8%` vs `44.6%` at 32B) because Mega Stone names morphologically contain the Pokémon stem (`Aerodactylite → Aerodactyl`).

## Deviations

1. **Colab capacity overflow to pre-approved Modal `A100-80GB`:** After completing all 10 `OLMo 2 1B` checkpoints on Colab L4 (`$0.00`), both Colab `A100` and `L4` returned `Service Unavailable`. With explicit owner approval, the remaining 25 checkpoints (`7B ×17`, `13B ×7`, `32B ×1`) ran on Modal `A100-80GB` (`$16.06` incremental metered, `$0.00` billed under credits, within the `$25.00` cap).
2. **Pre-sweep prompt refinement from eye-read smoke:** Added explicit `"Pokémon"` domain anchoring to Probe 1B questions and `(6 Pokémon)` team-size cues to Probe 2A headers after the initial Colab L4 smoke decode revealed `"Animal"`/`"Bird"` answers and premature `### Team 4` breaks.
3. **Trace join fix on `#520` nested schema:** Fixed `_load_trace_lookup()` to read `indexes[index_id]` from `infinigram_5slice_trace.json` and enriched raw Probe 1B/1C rows cleanly at scoring time without re-running completed checkpoints.

## Outputs & Downstream Handoff

- Authoritative full results: `~/vgc-data/olmo_sweep_521/sweep_results.json`
- Per-checkpoint raw outputs (`35` checkpoints): `~/vgc-data/olmo_sweep_521/checkpoints/<key>/raw_eval.json`
- Judged Showdown completions JSONL (for `#522` OLMoTrace + Rust Foul Play battles): `~/vgc-data/olmo_sweep_521/judged_completions.jsonl`
- Committed summary & ECharts overview figures: `artifacts/olmo-checkpoint-sweep-521/`
