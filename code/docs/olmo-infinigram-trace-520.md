# OLMo 2 and OLMo 3 Pokémon Pretraining Trace via Free Infini-gram APIs (#520)

- **Ticket:** [Trace Pokémon exposure in OLMo 2 and OLMo 3 pretraining data via free Infini-gram APIs](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/520)
- **Parent map:** [OLMo 2 Pokémon pretraining trace and scaling eval: how does open-dataset exposure shape Pokémon understanding and team completion from 1B to 32B?](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515)
- **Locked pre-registration:** [Pre-register the OLMo 2 Pokémon Infini-gram trace, checkpoint ladder, two-layer 2024 VGC + Reg M-B contract, and Colab/Modal budget](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/519)
- **Paid compute spend:** `$0.00` (100% live free Infini-gram APIs + local M4 Pro SQLite cache)
- **Run type:** Confirmatory (pre-registered five-slice catalog, plus two documented methodological deviations below)

## Contract

| Row | Value |
| --- | --- |
| Claim | Exact pretraining occurrence and co-occurrence counts across OLMo 2 (December 2023 cutoff) and a mid-2025+ `dolma2` corpus separate classic Generation 1-8 Pokémon knowledge and Effort Values (`EVs:`) syntax from near-zero Generation 9 / `Tera Type:` exposure in OLMo 2, while validating Champions Regulation M-B (`Regulation M-B`, Pokémon `Stat Points`) as a strictly zero-exposure post-cutoff control. |
| Corpora queried | **OLMo 2 32B full corpus** (`olmo-2-0325-32b`, 4.61T tokens, Dec 2023, full 5-slice coverage: 2,555 queries); **OLMo 2 Stage 1 pretraining mix** (`v4_olmo-mix-1124_llama`, 4.58T tokens, Dec 2023, core cross-check: 675 queries); **OLMo 3 32B Instruct corpus** (`olmo-3-0625-32b-instruct`, Mid-2025, unavailable: HTTP 503 `server-overloaded` on all health probes); **OLMo 3.5 Dolma 3.5 corpus** (`olmo-3p5`, 2.38T tokens, Mid-2025+, secondary `dolma2` reference: 1,119 queries). |
| Species & format scope | Union of all 148 base species in the 466 pinned VGC 2024 Regulation F pastes (`cameronangliss/vgc-bench@72057ce1`, saved in `code/data/regf-vgc-summary.json`), all 208 base species legal in Champions Regulation M-B (`code/data/regmb-vocabulary.json`), and all species in one-to-one bijective fact pairs (545 species full / 300 species core). |
| Tokenizer handling | Llama-2 SentencePiece (`v4_olmo-mix-1124_llama`, `olmo-2-0325-32b`) automatically prepends `▁`. `dolma2` BPE (`olmo-3-0625-32b-instruct`, `olmo-3p5`) uses `ByteLevel(add_prefix_space=False)`; every single term queries both leading-space (`" Pikachu"`) and bare (`"Pikachu"`) variants exactly, and every 2-clause Conjunctive Normal Form (CNF) query preserves both forms via double-space `OR` (`"A OR  A AND B OR  B"`). |
| Outputs | Authoritative full JSON (`~/vgc-data/olmo_trace_520/infinigram_5slice_trace.json`), resumable SQLite cache (`~/vgc-data/olmo_trace_520/infinigram_cache.sqlite`), CSV lookup tables (`slice1_species_olmo2_primary.csv`, `slice2_kandpal_pairs_olmo2_primary.csv`, `slice2_he_pairs_olmo2_primary.csv`), committed summary snapshot (`artifacts/olmo-infinigram-trace-520/trace_summary.json`), and four light/dark ECharts figures (`artifacts/olmo-infinigram-trace-520/*.html`). |

## Deviations & Methodological Audits

1. **OLMo 3 32B Instruct endpoint outage (`HTTP 503`):** AI2's hosted `olmo-3-0625-32b-instruct` endpoint returned `HTTP 503 server-overloaded` on every health probe across multiple sessions (matching the outage observed in `#516`). We recorded its explicit `unavailable_503` status and collected **OLMo 3.5 Dolma 3.5** (`olmo-3p5`, 2.38T tokens, same `dolma2` tokenizer, mid-2025+) as an explicitly labeled secondary mid-2025+ reference. Because all responses are cached in SQLite, re-running `code/scripts/run_infinigram_trace_520.py --indexes olmo-3-0625-32b-instruct` fills OLMo 3 in place whenever AI2 restores that PVC.
2. **Infini-gram CNF `max_clause_freq` subsampling fix:** Initial live audit caught that high-frequency English words (`"Fire"` = 85.0M hits, `"Pokemon"` ~ 50M hits) get subsampled under Infini-gram's `max_clause_freq` cap, producing false `0` co-occurrences (`Incineroar AND Fire = 0`, `Species Clause AND Pokemon = 0`). Switching `species_to_type` queries to `"{Type}-type" OR "{Type} type"` raised non-zero type co-occurrence coverage to 87.7% (263/300, e.g. `Incineroar` -> `1,562` in OLMo 2, `2,346` in OLMo 3.5), and switching Slice 4 contextual controls to competitive anchors (`VGC`, `Smogon`, `EVs:`, each 158k-257k hits) recovered strong positive controls (`Species Clause + VGC/Smogon` = 179/87/84; `Item Clause + VGC/Smogon` = 744/659/664) while confirming `Stat Points + VGC/Smogon` = 0 and `Stat Points + EVs:` = 0 across all corpora.
3. **Classic API WAF pacing & full coverage assignment:** `api.infini-gram.io` enforces a ~300-request/5-minute AWS WAF burst limit (`HTTP 403`). We assigned full 5-slice coverage (2,555 queries) to AI2's Skiff endpoint `olmo-2-0325-32b` and ran the complete 300-species core cross-check (675 queries) on `v4_olmo-mix-1124_llama` sequentially at `1.25s` spacing. Across all 300 shared species, `v4_olmo-mix-1124_llama` (4.58T) and `olmo-2-0325-32b` (4.61T) correlate at **Pearson r = 0.9977** on $\log_{10}(\text{count} + 1)$ (largest single shift: `Terapagos` from 1 to 80 in Stage 2).

## Key Measured Results

### Slice 1: Generation 1-9 Species Cliff

| Generation | OLMo 2 32B (Full, Dec 2023) | OLMo 2 Stage 1 (Core, Dec 2023) | OLMo 3.5 Dolma 3.5 (Core, Mid-2025+) |
| --- | ---: | ---: | ---: |
| Generation 1 | median $\log_{10} = 5.19$ ($n=66$) | $5.22$ ($n=40$) | $5.26$ ($n=40$) |
| Generation 5 | $4.61$ ($n=74$) | $4.71$ ($n=37$) | $4.65$ ($n=37$) |
| Generation 7 | $4.03$ ($n=49$) | $4.01$ ($n=19$) | $4.43$ ($n=19$) |
| Generation 8 | $3.30$ ($n=58$) | $3.28$ ($n=32$) | $4.10$ ($n=32$) |
| **Generation 9** | **$1.58$** ($n=83$) | **$1.58$** ($n=55$) | **$3.85$** ($n=55$) |

### Slice 2: Kandpal Co-occurrences & He Directional Regimes

- **Homonym proof (`Iron Hands`):** Raw count in OLMo 2 is `116,929` (Warhammer 40,000 Space Marine chapter), yet all three Pokémon co-occurrences (`Fighting-type`, `Quark Drive`, `Drain Punch`) are **0** in OLMo 2 and jump to **796 / 1,288 / 2,010** in OLMo 3.5. Downstream Probe 1B (`#521`, `#525`) must stratify by species-fact co-occurrence count $c(e_q, e_a)$, never raw species count alone.
- **He et al. bijective regimes (`olmo-2-0325-32b`, 463 strictly 1-to-1 pairs):**
  - `High->Low` ($\Delta_f \ge +1.0$, predicts forward advantage): **177** pairs (including **79/79 = 100%** of Mega Stones, 59 exclusive moves, 29 exclusive abilities, 10 direct evolutions).
  - `Balanced-High` ($|\Delta_f| < 0.5$, verbalization control): **87** pairs (78 direct evolutions, 5 exclusive moves, 4 exclusive abilities).
  - `Low->High` ($\Delta_f \le -1.0$, predicts reverse advantage): **57** pairs (28 exclusive moves, 23 exclusive abilities, 6 direct evolutions).
  - `Other`: **142** pairs.

### Slices 3 & 4: Showdown Syntax, VGC Rules & Zero-Exposure Controls

| Term / Control Query | OLMo 2 Stage 1 (`4.58T`) | OLMo 2 32B (`4.61T`) | OLMo 3.5 (`2.38T`) |
| --- | ---: | ---: | ---: |
| `EVs:` | 161,286 | 161,392 | 157,721 |
| `EVs: AND Ability:` | 147,593 | 118,011 | 107,512 |
| `Tera Type:` | 1 | 1 | **8,726** |
| `Tera Type: AND EVs:` | 0 | 0 | **14,092** |
| `pokepast.es` | 9 | 9 | **9,738** |
| `Flutter Mane` / `Gholdengo` / `Ogerpon` / `Archaludon` | 31 / 45 / 1 / 0 | 49 / 45 / 3 / 0 | **10,285 / 20,083 / 19,313 / 4,785** |
| Positive control: `Species Clause AND (VGC OR Smogon)` | 179 | 87 | 84 |
| Positive control: `Item Clause AND (VGC OR Smogon)` | 744 | 659 | 664 |
| Zero-exposure control: `Regulation M-B` | **0** | **0** | **0** |
| Zero-exposure control: `gen9championsvgc2026regmb` | **0** | **0** | **0** |
| Zero-exposure control: `Stat Points AND (VGC OR Smogon)` | **0** | **0** | **0** |
| Zero-exposure control: `Stat Points AND EVs:` | **0** | **0** | **0** |
| Zero-exposure control: `Stat Alignment AND (VGC OR Smogon)` | **0** | **0** | **0** |

### Slice 5: Stage 1 Cumulative Exposure Ladder

All 35 verified Hugging Face revisions across OLMo 2 (`1B` x10, `7B` x10, `13B` x7, `32B` x1) and OLMo 3 (`7B` x7) are mapped to exact token fractions $p = D_{\text{stage1}} / D_{\text{corpus}}$ and expected cumulative occurrences $p \cdot C(e)$ in `trace_summary.json` and `infinigram_5slice_trace.json`.
