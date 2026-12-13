# Live OLMoTrace Verbatim Span Checks and Ground-Truth Regulation F & Regulation M-B Rust Foul Play Battles (#522)

- **Ticket:** [Run live OLMoTrace verbatim span checks and ground-truth Reg F and Reg M-B Rust Foul Play battles](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/522)
- **Parent map:** [OLMo 2 Pokémon pretraining trace and scaling eval](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515)
- **Upstream inputs:** [Pre-registration (#519)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/519), [5-slice Infini-gram trace (#520)](olmo-infinigram-trace-520.md), [35-snapshot OLMo sweep (#521)](olmo-checkpoint-sweep-521.md), [Multi-regulation Rust Foul Play with Terastallization (#523)](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/523)
- **Downstream consumers:** Probe 2A visualization (`#527`), Probe 2B visualization (`#528`), final reconciled scaling verdict (`#529`)
- **Paid compute spend:** `$0.00` (100% live free OLMoTrace `/attribution` APIs + local M4 Pro Rust Foul Play battles)

## Contract & Provenance

| Row | Value |
| --- | --- |
| Live OLMoTrace corpora (`#528` Probe 2B) | **OLMo 2 32B full corpus** (`olmo-2-0325-32b`, Dec 2023 cutoff, Llama-2 SentencePiece) and **OLMo 3 32B Instruct corpus** (`olmo-3-0625-32b-instruct`, Mid-2025 cutoff, `dolma2` BPE) — both HTTP 200 live at `$0.00`. |
| OLMoTrace protocol | All **1,321** parsed Showdown completions across all **28** parsed checkpoints (`943` unique `trimmed_completion` strings, generated Pokémon slots only, never the visible starter prefix), traced in **Mode A (line-level, `delimiters=["\n"]`)** and **Mode B (block-level, `delimiters=[]`, newline-relaxed)** = **3,772 / 3,772** requests (`0` errors), cached in `~/vgc-data/olmo_522/olmotrace_cache.sqlite`. Substantive coverage $\text{Cov}_\tau$ ($\tau \in \{8, 16, 32\}$) filters out boilerplate-only spans via $-\log_2 p_{\text{uni}} \ge 40$ bits (Liu, Soldaini et al., 2025 §3.1). |
| Ground-truth battle policy (`#527` Probe 2A) | Latest `origin/main` (`94d77d3b`) profile-guided Rust Foul Play deterministic argmax (`rust_foulplay_det`, 30,000 iterations, 1 sample, shuffled slots, byte-identical early stop enabled, lazy expansion off; verified 2/2 byte-identical on all 117 recorded turn searches via `code/scripts/test_engine_replay.py`): **Champions Regulation M-B `policy_id = 14`** (`engine=7c11532aaaa06d12`, `dex=9447bc8f0918c29e`, `spreads=5233dfdf3edc7ed5`, `agent=282c4029588966ee`) in shared `~/vgc-data/matchup_regmb.sqlite` against the 49-team `top50` meta (held-out ranks 51–100 untouched), and **VGC 2024 Regulation F `policy_id = 1`** (`engine=7c11532aaaa06d12`, `dex=732e63c4c8bb1db2`, `spreads=51e5bd0ee9e9fdd3`, `agent=282c4029588966ee`) in isolated `~/vgc-data/matchup_regf.sqlite` against the 50-team unranked `meta50_sample`. |
| Battle coverage | **100% of legal completions across all 35 checkpoints** (not only finals): **131** unique legal Regulation M-B teams × 49 `top50` opponents = **6,419 / 6,419** battles (`0` errors, `0` fallbacks across `149,318` decisions, `45` rejected choices [`0.030%`], mean `8.91` turns) and **142** unique legal Regulation F teams × 50 `meta50_sample` opponents = **7,100 / 7,100** battles (`0` errors, `0` failed samples, `255` fallbacks [`0.150%` across `24/7,100` battles] and `318` rejected choices [`0.187%`] across `169,776` decisions, mean `9.02` turns). |

## Headline Findings

1. **Zero-exposure control cleanly verified in live OLMoTrace (`Cov_32 = 0.000`, line `Cov_16 = 0.000`):** Across all 5 final checkpoints on Champions Regulation M-B, **0%** of generated tokens belong to any substantive 32-token block span (`Cov_32_sub = 0.000`) or 16-token single-line span (`line Cov_16_sub = 0.000`) in either `olmo-2-0325-32b` or `olmo-3-0625-32b-instruct`. Every matched Regulation M-B span terminates immediately at `EVs: ` (max 22–25 tokens, coming only from classic `Species @ Item / Ability / Level: 50` headers). By contrast, VGC 2024 Regulation F completions reach **`0.367 → 0.553`** block-level $\text{Cov}_{16,\text{sub}}$ in OLMo 2 and **`0.591 → 0.744`** in OLMo 3 (max 41 tokens), with OLMo 3 matching `Tera Type:` + full EV spread + Nature + IV blocks verbatim while OLMo 2 stops right after `Tera Type:`.
2. **In-context exemplar copying explains `#521`'s P3 Champions legality jump (`95.5%` copied on Reg M-B vs `62.3%` on Reg F):** Separating in-context prompt copying (`copied_exemplar_block`) from corpus overlap resolves the nuanced P3 result from `#521`: across all 5 final checkpoints, **64 of 67 (`95.5%`)** legal Champions Regulation M-B completions copied Pokémon blocks directly from the 2-shot exemplars (only **3/67 = `4.5%`** novel sets), whereas **26 of 69 (`37.7%`)** legal Regulation F completions were novel non-exemplar sets.
3. **Ground-truth Rust Foul Play battles show legal completions are far stronger than `#521`'s ridge predictor estimated (`44.2%` actual vs `21.5%` predicted on Reg M-B):** Across all 131 unique legal Regulation M-B fills, ground-truth `policy_id = 14` Foul Play win rate averages **`0.442`** (`0.468` at OLMo 2 32B final, `7/15` teams $\ge 50\%$ vs `top50`), compared with `predictor_team_only`'s **`0.215`** (`-22.7 pp` systematic downward shift, `MAE = 0.228`, `RMSE = 0.250`), though rank ordering remains positively correlated (**Pearson $r = 0.441$**, **Spearman $\rho = 0.434$**). Because the 500-team ridge pilot (`#447`) was trained on lower-win-rate generated teams, it preserves relative ranking while under-predicting the absolute strength of real-team completions (which preserve 3–5 human competitive starter slots). On Regulation F against the unranked `meta50_sample`, all 142 unique legal fills average **`0.496`** (`0.495–0.518` across the 5 finals; `18/29` teams $\ge 50\%$ at OLMo 2 32B final).
4. **Corpus domain provenance shifts from general Pokémon archives (OLMo 2) to competitive VGC tournament sites (OLMo 3):** Top substantive Reg F domains in `olmo-2-0325-32b` are `smogon.com` (`3,140`), `pokemondb.net` (`1,057`), `pokemonforever.com` (`398`), and `pokemonperfect.com` (`218`), whereas `olmo-3-0625-32b-instruct` (via `WARC-Target-URI`) adds VGC-specific competitive sources including `victoryroadvgc.com` (`75` Reg F / `233` Reg M-B), `trainertower.com` (`67`), and `articles.vgcstats.com` (`56`) alongside `smogon.com` (`976`) and `pokemondb.net` (`520`).

## Final Checkpoint Summary (All 5 Models)

### VGC 2024 Regulation F (Primary EV Format, `policy_id = 1`, vs 50-team `meta50_sample`)

| Model (Final `main`) | Legal / 40 | Ground-Truth WR [95% CI] | Teams $\ge 50\%$ | Novel / Copied WR | OLMo 2 Block $\text{Cov}_{16}$ / $\text{Cov}_{32}$ | OLMo 3 Block $\text{Cov}_{16}$ / $\text{Cov}_{32}$ | Max Span (O2 / O3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OLMo 2 1B** (Dec 2023) | 5 / 40 | `0.500` `[0.448, 0.552]` | 3 / 5 | `0.480` / `0.580` | `0.367` / `0.000` | `0.591` / `0.019` | `30` / `37` |
| **OLMo 2 7B** (Dec 2023) | 10 / 40 | `0.518` `[0.472, 0.564]` | 7 / 10 | `0.573` / `0.494` | `0.511` / `0.007` | `0.637` / `0.009` | `41` / `40` |
| **OLMo 2 13B** (Dec 2023) | 13 / 40 | `0.512` `[0.472, 0.546]` | 9 / 13 | `0.535` / `0.502` | `0.551` / `0.015` | `0.655` / `0.014` | `41` / `40` |
| **OLMo 2 32B** (Dec 2023) | **29 / 40** | `0.495` `[0.455, 0.533]` | **18 / 29** | `0.503` / `0.488` | `0.553` / **`0.047`** | `0.641` / **`0.059`** | `41` / `40` |
| **OLMo 3 7B** (Mid-2025) | 12 / 40 | `0.508` `[0.468, 0.543]` | 9 / 12 | `0.540` / `0.506` | **`0.647`** / `0.000` | **`0.744`** / `0.000` | `29` / `31` |

### Champions Regulation M-B (Post-Cutoff Zero-Exposure Control, `policy_id = 14`, vs 49-team `top50`)

| Model (Final `main`) | Legal / 40 | Ground-Truth WR [95% CI] | Teams $\ge 50\%$ | `predictor_team_only` | OLMo 2 Line / Block $\text{Cov}_{16}$ ($\text{Cov}_{32}$) | OLMo 3 Line / Block $\text{Cov}_{16}$ ($\text{Cov}_{32}$) | Max Span (O2 / O3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OLMo 2 1B** (Dec 2023) | 1 / 40 | `0.327` `[0.327, 0.327]` | 0 / 1 | `0.232` | `0.000` / `0.187` (`0.000`) | `0.000` / `0.116` (`0.000`) | `23` / `22` |
| **OLMo 2 7B** (Dec 2023) | 2 / 40 | `0.398` `[0.265, 0.531]` | 1 / 2 | `0.176` | `0.000` / `0.231` (`0.000`) | `0.000` / `0.167` (`0.000`) | `22` / `22` |
| **OLMo 2 13B** (Dec 2023) | 22 / 40 | `0.414` `[0.360, 0.469]` | 7 / 22 | `0.212` | `0.000` / `0.152` (`0.000`) | `0.000` / `0.122` (`0.000`) | `25` / `22` |
| **OLMo 2 32B** (Dec 2023) | 15 / 40 | **`0.468`** `[0.411, 0.520]` | 7 / 15 | **`0.242`** | `0.000` / `0.254` (`0.000`) | `0.000` / `0.083` (`0.000`) | `25` / `22` |
| **OLMo 3 7B** (Mid-2025) | **27 / 40** | `0.442` `[0.399, 0.487]` | **9 / 27** | `0.192` | `0.000` / `0.231` (`0.000`) | `0.000` / `0.201` (`0.000`) | `22` / `22` |

## Caveats & Method Notes

- **Lexical overlap $\neq$ causal copying (OLMoTrace Limitations):** Verbatim corpus spans show training-corpus overlap, not causal attribution; pairing OLMoTrace coverage with `copied_exemplar_block` and `exemplar_line_overlap_frac` separates in-context prompt copying from corpus memorization and novel synthesis.
- **Opponent-set asymmetry between formats:** Champions Regulation M-B battles evaluate against the top-ranked `top50` meta (`49` teams), whereas Regulation F battles evaluate against the unranked 50-team `meta50_sample` (`code/data/regf-meta50-sample.json`), so raw absolute win rates (`~0.44` vs `~0.50`) reflect both format familiarity and opponent-pool strength.
- **Single battle per cell (`per_cell = 1`, 49–50 opponents/team):** Each unique legal team played 49 (Reg M-B) or 50 (Reg F) distinct shuffled-slot opponents (one battle per cell, matching `#474`'s `PER_CELL_CAND = 1`), giving per-team binomial standard error $\le 0.071$ and tight checkpoint-mean 95% bootstrap CIs (`±0.03–0.05` where $n \ge 12$).
- **Policy equivalence:** `policy_id = 14` (`origin/main` `94d77d3b` profile-guided engine `7c11532aaaa06d12`) produces byte-identical turn choices to historical `policy_id = 11` and `policy_id = 13` (verified by `code/scripts/test_engine_replay.py` on all 117 recorded turn searches).

## Outputs & Downstream Handoff (`#527`, `#528`, `#529`)

- **Committed result tables (`artifacts/olmo-trace-battles-522/`):**
  - `summary_522.json` — reconciled OLMoTrace & Rust Foul Play summaries, top pretraining domains, source groups, `predictor_team_only` calibration, and 24 spotlight examples (12 Reg F + 12 Reg M-B) with exact token-level verbatim spans for `#528`.
  - `olmotrace_by_checkpoint.csv` — per-checkpoint × format OLMoTrace line/block $\text{Cov}_8$, $\text{Cov}_{16}$, $\text{Cov}_{32}$ (unfiltered & substantive $\ge 40$ bits), novel vs exemplar-copied breakdown, and max span lengths across all 28 parsed checkpoints.
  - `battles_by_checkpoint.csv` — per-checkpoint × format ground-truth Rust Foul Play win rates, 95% bootstrap CIs, 1-mon vs 3-mon splits, novel vs exemplar-copied splits, and `predictor_team_only` means across all checkpoints with legal fills.
  - `battles_per_team.csv` — per-completion × team ground-truth battle record (428 completion rows / 273 unique teams) for `#527` scatter/trajectory plots.
- **Full local caches & raw tables (`~/vgc-data/olmo_522/`):**
  - `olmotrace_cache.sqlite` (all 3,772 raw `/attribution` responses)
  - `olmotrace_completions.jsonl` (all 1,321 per-completion span traces)
  - `battle_teams_522.json`, `battle_receipt.json`, `battle_smoke_receipt.json`, `evidence/`
- **SQLite databases updated:**
  - `~/vgc-data/matchup_regmb.sqlite` (`policy_id = 14`, `+6,419` battles; held-out ranks 51–100 untouched)
  - `~/vgc-data/matchup_regf.sqlite` (`policy_id = 1`, `+7,100` battles)
