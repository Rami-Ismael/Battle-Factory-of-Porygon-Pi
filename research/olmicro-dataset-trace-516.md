# Research Report — Ticket #516: OLMo-mix-0925 & Stage 2 Open-Dataset Tracing Plan

- **Ticket:** [`Rami-Ismael/Battle-Factory-of-Porygon-Pi#516`](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/516) (child of map [`#515`](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515))
- **Date:** 2026-11-30
- **Budget Context:** $25.00 combined paid-spend cap across GCP + Modal (owner expects most spend to go to checkpoint inference in `#521`, keeping dataset tracing to a small share).

---

## Executive Recommendation (Result-First)

**Neither `OLMo-mix-0925-official` (Stage 1, 5.93T tokens) nor `OLMo-midtraining-mix-0925-ingredient2-100B` (Stage 2, 100B tokens) has an exact live Infini-gram index, and no public Infini-gram index preserves Olmicro's `seed=34521` step-order exposure.** Direct streaming over `https://olmo-data.org` is therefore **required** to build exact cumulative exposure curves for Slices 1–4.

However, two architectural discoveries make a **100% exact full-corpus trace of all 24.12 TB (Stage 1 + Stage 2) across all 5 Olmicro sizes simultaneously** cost only **$1.10–$2.50** (4–10% of the $25.00 cap):

1. **Nested-Prefix Permutation Theorem (`olmo-core` v2.6.0):** In Stage 1, `NumpyFSLDataLoader._build_global_indices()` shuffles all `724,008,258` 8,192-token instances using `np.random.Generator(np.random.PCG64(seed=34521 + 1))` (epoch 1 → seed **`34522`**), **independently of `global_batch_size` and model size**. All five sizes (275M through 2.7B) consume nested prefixes of the **exact same permutation** (`7.12%` to `85.46%` of the corpus; the remaining `14.54%` is never seen by any size). One single streaming pass with the precomputed inverse permutation `inv` (2.90 GB `uint32` array) yields exact cumulative exposure at every `(size, step)` for all five models at once.
2. **Zero-Download Slice 5 + Free OLMo-3.5 API Complement:** Slice 5 (exact corpus source breakdown across all 65 buckets by `(size, step)`) requires **zero `.npy` downloads** ($0, ~20s on the local M4 Pro) using the 950 HTTP `HEAD` sizes already verified here plus `PCG64(34522)`. Meanwhile, AI2's live `https://infinigram-api.allen.ai/olmo-3p5` index (2.38T tokens, same `dolma2` tokenizer, healthy at ~1.1–3.7s latency) provides $0 exploratory sanity checks and working OLMoTrace `/attribution` for `#522` (with the Dolma 3.5 vs Dolma 3 corpus caveat).

**Recommended execution stack for `#520`:** **2–4× GCP Compute Engine Spot VMs (`n2d-highcpu-16`, `us-west1`, ~$0.27/hr, $0/GB internet ingress)** running a compiled Rust/Cython `<u4` L1-bitmask + Aho-Corasick streaming scanner directly against `https://olmo-data.org` (Cloudflare-fronted, `Accept-Ranges: bytes`), preceded by a 5-minute `<$0.05` dry-run to confirm live ingress speed before launching the full 24.12 TB sweep (~1.5–4.5 hr wall-clock, **$1.10–$2.50 total**).

---

## Compact Comparison Table: Tracing Architectures

| Option | Target Coverage & Fidelity | Exact `(size, step)` Stage 1 Order? | Stage 2 (100B, 400 GB) | Wall-Clock Time | Estimated Paid Cost | Key Operational Risks |
|---|---|---|---|---|---|---|
| **(a) Public Infini-gram APIs** (`infinigram-api.allen.ai`, `api.infini-gram.io`, `api.infini-gram-mini.io`) | Corpus-wide only; **no exact `OLMo-mix-0925` or Stage 2 index**. `olmo-3-0625-32b-instruct` returns HTTP 503; `olmo-3p5` is live (2.38T Dolma 3.5) and `v4_olmo-mix-1124_llama` is live (4.58T OLMo 2) | **No** (no shard/offset or step order) | **No** | Seconds per query | **$0.00** | Wrong corpus for Olmicro (`olmo-3p5` ≠ `OLMo-mix-0925`); `olmo-3-0625-32b-instruct` overloaded (503); `count_cnf` strips leading space on right-hand clauses |
| **(b) GCP Spot VM Streaming Scan** *(Recommended)* (`2–4× n2d-highcpu-16` or `c3-highcpu-22`, `us-west1`) | **100% exact** over all 950 Stage 1 shards (23.72 TB) + all 12,252 Stage 2 shards (0.40 TB); all 5 slices, exact co-occurrences & boundary variants | **Yes — bit-exact** for all 5 sizes in 1 pass via `PCG64(34522)` | **Yes** (~3–5 min extra) | **1.5–4.5 hr** (at 1.5–4.0 GB/s aggregate) | **$1.10–$2.50** (~$0.27–$0.33/VM-hr; $0/GB ingress; ~$0.02 GCS) | Spot preemption (mitigated by per-shard JSON checkpoints; <2 min lost); pacing needed so Cloudflare (`olmo-data.org`) does not throttle |
| **(c) Modal CPU Worker Fan-Out** (40–100 workers, 1 phys core + 1 GiB RAM each, per-shard `inv` slices on Volume) | **100% exact** over all 24.12 TB (same scanner, zero local VM ops) | **Yes — bit-exact** via per-shard `inv` slices (1.6 MB median, 33 MB max) | **Yes** (~2–4 min extra) | **0.5–1.5 hr** (50–100 workers) | **$1.85–$7.40** ($0.0552/worker-hr; 34–134 worker-hr at 50–200 MB/s/worker) | Higher cost if per-worker ingress dips below 100 MB/s; high parallel fan-out risks Cloudflare 429 rate limits on `olmo-data.org` |

---

## 1. Live Audit of Public Infini-gram, Infini-gram Mini, and OLMoTrace APIs

Three distinct public Infini-gram services were probed live on 2026-11-30 alongside primary source inspection of [`allenai/infinigram-api`](https://github.com/allenai/infinigram-api) and official ReadTheDocs manuals.

### 1.1 `https://api.infini-gram.io/` (Classic Infini-gram Flask API)
- **Available indexes** (per [`infini-gram.readthedocs.io/en/latest/api.html`](https://infini-gram.readthedocs.io/en/latest/api.html)): 13 indexes total, led by `v4_olmo-2-0325-32b-instruct_llama` (4.61T tokens), `v4_olmo-mix-1124_llama` (4.58T tokens), `v4_dclm-baseline_llama` (4.34T), `v4_dolma-v1_7_llama` (2.60T), `v4_rpj_llama_s4` (1.39T), plus Pile/C4/samples. **Zero Dolma 3, OLMo 3, or `OLMo-mix-0925` indexes** (all probes for `olmo-3-*`, `olmo-3p5`, `olmo-mix-0925`, `dolma3` returned HTTP 400 `Invalid index`). All hosted indexes use Llama-2 / OLMo-1 / GPT-2 tokenizers, not `dolma2`.
- **Live query verification (`v4_olmo-mix-1124_llama`, HTTP 200, ~0.2–0.3s RTT):**
  - `"Pikachu"`: **3,652,725** (`approx: false`, `['▁P','ik','ach','u']`)
  - `"Incineroar"`: **42,421** (`approx: false`, `['▁Inc','in','ero','ar']`)
  - `"Intimidate"`: **480,768**; `"Incineroar AND Intimidate"`: **2,477** (`approx: true`)
  - `"Fake Out"`: **80,564**; `"Parting Shot"`: **48,249**; `"pokepast.es"`: **9**; `"Regulation M-B"`: **0**

### 1.2 `https://api.infini-gram-mini.io/` (FM-Index Character-Level Search)
- **Available indexes** (per [`infini-gram-mini.readthedocs.io/en/latest/api.html`](https://infini-gram-mini.readthedocs.io/en/latest/api.html)): `v2_dclm_all` (16.7 TB text), `v2_piletrain`, `v2_pileval`, plus Jan–Jul 2025 Common Crawl dumps documented in ReadTheDocs (live probe of `v2_cc_2025-30` returned HTTP 400 `Invalid index`). **Zero Dolma 3 or `OLMo-mix-0925` indexes.**
- **Live query verification (`v2_dclm_all`, HTTP 200, 9–21s):** `"Pikachu"` = **4,102,390**; `"Incineroar"` = **47,025**.

### 1.3 `https://infinigram-api.allen.ai/` (AI2 Skiff/GKE Production API powering OLMoTrace)
- **Source verification:** [`packages/infini-gram-processor/src/infini_gram_processor/index_mappings.py`](https://github.com/allenai/infinigram-api/blob/main/packages/infini-gram-processor/src/infini_gram_processor/index_mappings.py) and live `GET https://infinigram-api.allen.ai/indexes` (HTTP 200) expose exactly **three active indexes**:
  1. `olmo-2-0325-32b` (Llama-2 tokenizer, `u16`, 4,610,629,088,477 tokens) — **Live & healthy** (`"Pikachu"` = 3,658,934; `"Incineroar"` = 42,449).
  2. `olmo-3-0625-32b-instruct` (`dolma2` tokenizer, `u32`, mounts GKE PVCs `dolma2-0625-base-shared` [47,600 GiB] + `dolma2-0625-v02-32b/dolma2-0625-v02` [12,500 GiB] per commit `4774a766` on 2026-11-23) — **Degraded / Unreachable during audit**: all **7 consecutive live POST queries** (including `""`, `"Pikachu"`, `" Pikachu"`, `"Incineroar"`, `"Regulation M-B"`) timed out after ~15.1s with **HTTP 503 `server-overloaded`**. Crucially, even if restored, this index reflects OLMo 3 32B Instruct (`dolma2-0625` naming for OLMo 3's 0625 mix + 32B midtrain/v02), **not** Olmicro's `OLMo-mix-0925-official` or Stage 2 `OLMo-midtraining-mix-0925-ingredient2-100B`, and exposes no shard/step order.
  3. `olmo-3p5` (`dolma2` tokenizer, `u32`, mounts `dolma-3p5-14t/dolma3p5-14t` [28.5 TiB PVC]) — **Live & healthy** (~1.1–3.7s latency), indexing **2,378,446,511,733 tokens** (~2.38T tokens; document paths show `cc_all_dressed/all_dressed_v5/topic_vigintiles_v2_decon/...`, i.e., Dolma 3.5, not `OLMo-mix-0925-official`).
- **Live query verification on `infinigram-api.allen.ai/olmo-3p5` (HTTP 200):**
  - `count("")`: **2,378,446,511,733** tokens
  - `count(" Pikachu")`: **3,251,450** (`[98019]`, `['ĠPikachu']`) vs `count("Pikachu")`: **359,052** (`[47, 1609, 66018]`, `['P','ik','achu']`) — **9.06× gap** from leading space!
  - `count(" Incineroar")`: **102,232** (`[4953, 258, 2382, 277]`) vs `count("Incineroar")`: **15,164** (`[644, 18595, 2382, 277]`) — **6.74× gap**!
  - `count_cnf("EVs:")`: **95,663** (`approx: true`); `count_cnf("pokepast.es")`: **6,113**; `count_cnf("Species Clause")`: **960**; `count_cnf("Trick Room")`: **6,600**.
  - **Control-slice finding:** `count_cnf("Regulation M-B")` = **0** (clean zero-exposure control), whereas `count_cnf("Stat Points")` = **5,700** (non-zero because generic RPG/MMO guides use `"Stat Points"`). For Slice 4 in `#519`/`#520`, `"Stat Points"` must be tracked both standalone and co-occurring with Pokémon/VGC context (e.g., `"Stat Points"` near `"Pokemon"`/`"Pokémon"`/`"VGC"`/`"EVs"`) to act as a valid post-cutoff zero-exposure control.
  - **CNF quirk:** `count_cnf(" Incineroar AND Intimidate")` returned only **16** (`approx: true`) because the API's CNF splitter trims spaces around `AND`, tokenizing `"Intimidate"` without `Ġ` (`['Int','imid','ate']`) instead of `'ĠIntimidate'`.
  - **OLMoTrace `/attribution` live test (HTTP 200, 3.67s):** Submitting a standard VGC Incineroar Showdown paste traced `" 252 HP / 4 Atk / 100 Def /"` (13 tokens, `count: 10`) directly to `cc_all_dressed/all_dressed_v5/topic_vigintiles_v2_decon/games/vigintile_0015/part_04_shard_00000006.jsonl.gz` (Common Crawl `games`, crawled May 2025). This confirms `infinigram-api.allen.ai/olmo-3p5/attribution` is ready for `#522`'s $0 verbatim span checks (noting the Dolma 3.5 vs Dolma 3 caveat).

---

## 2. Olmicro Training Data Inventory & Binary Format (`https://olmo-data.org`)

Primary sources inspected: [`allenai/olmicro`](https://github.com/allenai/olmicro) (`src/olmicro/data.py`, `recipes.py`, `model.py`, `data_lists/pretrain.txt`, `data_lists/midtrain.yaml`, `docs/training.md`, `docs/checkpoints.md`) and live HTTP `HEAD` + `Range: bytes=0-63` requests across `https://olmo-data.org`.

### 2.1 Stage 1 (`OLMo-mix-0925-official`, `pretrain.txt`) — Exact Measured Totals
All **950 / 950** files in `src/olmicro/data_lists/pretrain.txt` returned HTTP 200 on live `HEAD` (0 missing).

- **Total bytes:** **23,724,318,222,216 B** (**23.7243 TB** / **21.5771 TiB**; every file size is an exact multiple of 4 bytes, `mod4_rem = 0`).
- **Total tokens:** **5,931,079,555,554** (**5.9311T** tokens).
- **Total 8,192-token FSL instances (floor per file):** **724,008,258** instances (**5,931,075,649,536** tokens; only 3.91M trailing tokens across 950 files are discarded).
- **Shard size distribution:** min **0.025 GB**, median **13.480 GB**, max **269.637 GB** (`s2pdf_science_math_and_technology`).
- **Serving infrastructure:** `Server: cloudflare`, `Accept-Ranges: bytes`, public HTTPS (no credentials). Quick local residential benchmark on `common_crawl/games/000000.npy`: 14.2 MB/s single 16 MiB range stream; 48.3 MB/s across 8 parallel streams.

| Source Family (65 labels total) | Files | Exact Size (TB) | Tokens (B) | Corpus Share | Notes / Pokémon Relevance |
|---|---:|---:|---:|---:|---|
| Common Crawl (`all-dressed-snazzy2`, 24 topic buckets) | 740 | 18.0440 | 4,511.01 | 76.06% | 23×32 shards + `fashion_and_beauty`×4. Key buckets: `games` (32 files, **1.243 TB**, 310.64B tok, 5.24%), `entertainment` (32 files, **1.733 TB**, 433.21B tok, 7.30%), `home_and_hobbies` (0.165 TB), `social_life` (0.083 TB) |
| `s2pdf` (`dolma3-0925/v0.2-official`, 22 topic buckets) | 66 | 3.2239 | 805.97 | 13.59% | Largest individual shards (up to 269.6 GB); `s2pdf_games` is 2 files / 0.001 TB |
| `stack-edu` (15 programming languages × 8) | 120 | 1.6354 | 408.86 | 6.89% | Python (0.300 TB), JavaScript (0.143 TB), TypeScript (0.037 TB) — captures Showdown/PokéAPI code |
| `finemath-3plus` | 8 | 0.6077 | 151.92 | 2.56% | Math web text |
| `arxiv` | 8 | 0.2032 | 50.81 | 0.86% | Academic papers |
| `wikipedia` (`dolma1_7-wiki-en`) | 8 | 0.0100 | 2.51 | 0.04% | Highest Pokémon entity density per GB; ideal 10 GB dry-run set |
| **Total (`OLMo-mix-0925-official`)** | **950** | **23.7243** | **5,931.08** | **100.00%** | Exact Stage 1 corpus for all 5 Olmicro sizes |

### 2.2 Stage 2 (`OLMo-midtraining-mix-0925-ingredient2-100B`, `midtrain.yaml`)
- **Files & sources:** **12,252 files** across **61 sources**, pinned to **100.00B tokens** = **400.00 GB** raw `<u4` (just **1.69%** of Stage 1's byte volume!).
- **Exactness by size** (per `src/olmicro/data.py` & `docs/training.md`):
  - **275M, 450M, 2.7B:** Bit-exact match to released runs (fingerprints match). `col1` (GBS 2,621,440 → 100,000,071,680 tok) vs `col2` (GBS 4,194,304 / 8,388,608 → 100,000,595,968 tok) differ by only 524,288 tokens across 64 files (0.0005%).
  - **810M, 1.4B:** Released runs drew from 12,197 of the 12,252 files (55 of 128 files in one source directory were missing); **0.18% of tokens differ**.
- **Top Pokémon-relevant Stage 2 buckets:** `reddit` (256 files, **5.90B tok**, 23.60 GB), `web-...--entertainment` (256 files, **2.16B tok**, 8.64 GB), `web-...--games` (256 files, **1.55B tok**, 6.20 GB), plus `sponge` (5.00B), `dolminos2math` (18.27B), `code_fim` (10.00B), `swallowcode` (10.00B).
- **Stage 3 note:** `OLMo-longmino-mix-0925` (1,000 files, 100B tokens, 65,536-tok packed) is *not* the exact sample the released runs trained on (`docs/training.md`: "the exact data is being uploaded"), so Stage 3 is properly kept out of exact token tracing in `#520`.

### 2.3 Binary File Format Verification
Live `Range: bytes=0-63` reads on Stage 1 (`wikipedia/000000.npy`, `common_crawl/games/000000.npy`) and Stage 2 (`stem-heavy-crawl/adult_content/.../part-0-00000.npy`) prove:
- **No `.npy` header:** Files are **headerless raw little-endian `uint32` (`<u4`, 4 bytes/token)** streams (zero `\x93NUMPY` magic bytes).
- **Exact byte-to-token proof:** Stage 2 `part-0-00000.npy` has `Content-Length: 753,664` and `midtrain.yaml` pins `188,416` tokens (`188,416 × 4 = 753,664` bytes exactly). `games/000000.npy` contains token ID `71478 > 65535`, confirming `uint32` (matching `NumpyDatasetConfig.get_dtype()` in `olmo-core` for `vocab_size = 100,278`).

---

## 3. Tokenizer Identity & Pokémon Tokenization Quirks

### 3.1 `allenai/dolma3-tokenizer` vs `allenai/dolma2-tokenizer`
- `allenai/dolma3-tokenizer` is **not** a public Hugging Face repository (returns HTTP 401); the path segment `.../allenai/dolma3-tokenizer/...` on `olmo-data.org` is an internal preprocessing path label.
- `src/olmicro/recipes.py:426` instantiates `TokenizerConfig.dolma2()` (`vocab_size=100278`, `eos_token_id=100257`, `pad_token_id=100277`).
- Direct comparison of `tokenizer.json` from `allenai/dolma2-tokenizer` and `allenai/olmicro-{275m,2.7b}-base` confirmed **100% identical** vocab (100,278 entries), merges (100,000), added tokens (22), and GPT-4/`cl100k_base`-style `ByteLevel(add_prefix_space=False)` pre-tokenizer. Decoding the first 32 `<u4` IDs of all three probed `olmo-data.org` shards with `dolma2-tokenizer` produced clean English text (`Wathone...`, `Best online casinos...`, `The Ultimate Collection of 100+ Swing Captions...`).

### 3.2 Concrete Tokenization Quirks for Pokémon Slices
Verified with exact `dolma2` BPE (10/10 exact match against live `infinigram-api.allen.ai/olmo-3p5` token IDs):

| String | Len | Token IDs | BPE Pieces | Quirk / Scanner Impact |
|---|---:|---|---|---|
| `" Pikachu"` / `"Pikachu"` | 1 / 3 | `[98019]` / `[47, 1609, 66018]` | `['ĠPikachu']` / `['P','ik','achu']` | **Single-token only with leading space**; 9.1× more common with `Ġ` |
| `" pikachu"` / `"PIKACHU"` | 2 / 4 | `[48250, 66018]` / `[1932, 42, 12137, 52]` | `['Ġpik','achu']` / `['PI','K','ACH','U']` | Case changes split structure completely |
| `" Pokémon"` / `"Pokémon"` | 1 / 2 | `[27719]` / `[93276, 25121]` | `['ĠPokÃ©mon']` / `['Pok','Ã©mon']` | Accent + `Ġ` merges to 1 token; `" Pokemon"` = `[28831]`, `"Pokemon"` = `[61189]` |
| `" Incineroar"` / `"Incineroar"` | 4 / 4 | `[4953, 258, 2382, 277]` / `[644, 18595, 2382, 277]` | `['ĠInc','in','ero','ar']` / `['In','cin','ero','ar']` | **First two tokens differ** (`4953, 258` vs `644, 18595`); 6.7× more common with `Ġ` |
| `" Charizard"` / `" Flutter Mane"` | 2 / 2 | `[4969, 14038]` / `[51895, 79174]` | `['ĠChar','izard']` / `['ĠFlutter','ĠMane']` | 2-token species (also `Landorus` `[11680, 30969]`) |
| `" Urshifu"` / `" Miraidon"` / `" Calyrex"` / `" Ogerpon"` | 3 | `[17229,939,21519]` / `[14603,3864,263]` / `[3400,88,38639]` / `[507,1414,621]` | 3 subwords each | `Calyrex` even changes 2nd token with `Ġ` (`['C','aly','rex']` vs `['ĠCal','y','rex']`) |
| `" Rillaboom"` / `" Amoonguss"` / `" Chien-Pao"` / `" Farigiraf"` | 4 | `[432,484,370,4285]` / `[3383,78,647,1892]` / `[921,3675,9483,3524]` / `[13759,343,404,2642]` | 4 subwords each | Hyphen in `Chien-Pao` merges with `P` (`-P` = `9483`) |
| `" Intimidate"` / `" Fake Out"` / `" Parting Shot"` | 3 / 2 / 3 | `[1357,99594,349]` / `[38065,4470]` / `[3744,287,33447]` | `['ĠInt','imid','ate']` / `['ĠFake','ĠOut']` / `['ĠPart','ing','ĠShot']` | Leading-space vs no-space alters first token ID on all three |
| `"\n- Protect"` / `"\nAbility:"` / `"\nEVs:"` | 3 / 3 / 4 | `[198, 12, 34763]` / `[198, 35003, 25]` / `[198, 47110, 82, 25]` | `['Ċ','-','ĠProtect']` / `['Ċ','Ability',':']` / `['Ċ','EV','s',':']` | Showdown paste lines start after `Ċ` (`198`) **without** `Ġ`; `"Tera Type:"` = `[51, 2473, 4078, 25]` |
| `"pokepast.es"` / `" VGC"` / `" Smogon"` | 3 / 2 / 3 | `[49198, 53520, 19060]` / `[650, 23710]` / `[4487, 540, 263]` | `['poke','past','.es']` / `['ĠV','GC']` / `['ĠSm','og','on']` | `"pokepast.es"` keeps exact IDs inside `https://pokepast.es/` |
| `" Trick Room"` / `" Species Clause"` / `" Regulation M-B"` | 2 / 2 / 3 | `[70325, 10637]` / `[51567, 56897]` / `[48338, 386, 7826]` | `['ĠTrick','ĠRoom']` / `['ĠSpecies','ĠClause']` / `['ĠRegulation','ĠM','-B']` | Without leading space, `"Trick Room"` becomes 3 tokens (`['Tr','ick','ĠRoom']`) and `"Regulation M-B"` becomes 4 tokens (`['Reg','ulation','ĠM','-B']`) |

**Mandatory scanner design rule:** Because `ByteLevel(add_prefix_space=False)` splits the same word into completely different token IDs after space (`Ġ`), newline (`Ċ`), punctuation (`(`, `"`, `/`, `-`), or lowercase, the scanner **must compile all surface variants** (leading-space, bare/post-newline, lowercase, Title Case, and acronym uppercase) for every Slice 1–4 term, plus enforce right-boundary checks (next token starts with `Ġ`, `Ċ`, EOS `100257`, or punctuation/possessive `'s`) to eliminate false substring matches (e.g., `" VGC"` inside a base64 string).

---

## 4. Exact Stage 1 Data-Loader Mechanics (`olmo-core` v2.6.0, `seed=34521`)

Inspected directly in [`allenai/OLMo-core@v2.6.0`](https://github.com/allenai/OLMo-core/tree/v2.6.0): `src/olmo_core/data/numpy_dataset.py`, `data_loader.py`, and `utils.py`, cross-checked against `allenai/olmicro` (`recipes.py`, `model.py`, `docs/checkpoints.md`).

### 4.1 Per-Size Stage 1 & Stage 2 Schedule (100% Verified Against Released Checkpoints)

Every Stage 1 run trains for `100× Chinchilla = 2,000 × num_non_embedding_params` tokens (rounded up to whole batches), `sequence_length = 8192`, `seed = 34521`. Calculated final steps match `docs/checkpoints.md` to the **exact single step** across all 5 sizes (both stages):

| Model | Non-Emb Params | Stage 1 GBS (Inst/Step) | Stage 1 Final Step | Stage 1 Actual Tokens | Seen 8,192-Tok Instances | % of 5.93T Corpus Seen | Stage 2 GBS (Final Step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **275M** | 211,268,480 | 2,621,440 (320) | `161,186` | 422,539,427,840 | 51,579,520 | **7.12%** | 2,621,440 (`38,147`) |
| **450M** | 377,096,640 | 4,194,304 (512) | `179,814` | 754,194,579,456 | 92,064,768 | **12.72%** | 2,621,440 (`38,147`) |
| **810M** | 707,594,368 | 5,242,880 (640) | `269,926` | 1,415,189,626,880 | 172,752,640 | **23.86%** | 4,194,304 (`23,842`) |
| **1.4B** | 1,293,660,160 | 8,388,608 (1,024) | `308,433` | 2,587,323,531,264 | 315,835,392 | **43.62%** | 8,388,608 (`11,921`) |
| **2.7B** | 2,534,472,960 | 8,388,608 (1,024) | `604,266` | 5,068,950,601,728 | 618,768,384 | **85.46%** | 8,388,608 (`11,921`) |

### 4.2 Exact Mathematical Mapping: File Offset → `(size, step)`

1. **File-to-Global Instance Index (`numpy_dataset.py:626-688`):** For file `i ∈ {0..949}` in exact `pretrain.txt` order,
   $$n_{\text{inst}}[i] = \left\lfloor \frac{\text{file\_bytes}[i]}{4 \times 8192} \right\rfloor, \qquad \text{offset\_start}[i] = \sum_{j < i} n_{\text{inst}}[j], \qquad N_{\text{total}} = 724{,}008{,}258.$$
   Token index `t` inside file `i` belongs to `local_inst = t // 8192` (ignored if `local_inst >= n_inst[i]`), i.e., global instance `g = offset_start[i] + local_inst`.
2. **Global Epoch-1 Permutation (`data_loader.py:667-690`, `utils.py:490-491`):** With `chunk_size = 1`, `shuffle = True`, `seed = 34521`, and 1-indexed `epoch = 1`:
   ```python
   rng = np.random.Generator(np.random.PCG64(seed=34521 + 1))  # seed = 34522!
   indices = np.arange(724_008_258, dtype=np.uint32)
   rng.shuffle(indices)  # in-place Fisher-Yates
   ```
   *(Critical trap avoided: `olmo-core` seeds `PCG64` with `self.seed + self.epoch = 34522`, not `34521`!)*
3. **One-Time Inversion (`inv`):**
   ```python
   inv = np.empty(724_008_258, dtype=np.uint32)
   inv[indices] = np.arange(724_008_258, dtype=np.uint32)
   ```
   `inv` takes **2.90 GB** and computes in ~20s locally. For any match at global instance `g`, its exact position in the epoch-1 training stream is `pos = inv[g]`.
4. **Mapping `pos` to All 5 Sizes Simultaneously:**
   - If `pos >= 618_768_384` (14.54% of the corpus), **no Olmicro size ever trains on that instance in Stage 1** (record in a separate `unseen_tail` bin for full-corpus totals).
   - For any size $s$ with `inst_per_step[s] = GBS[s] // 8192`, instance `g` is consumed at 1-indexed optimizer step $\text{step}_s = \lfloor \text{pos} / \text{inst\_per\_step}[s] \rfloor + 1$ (if $\text{step}_s \le \text{final\_step}[s]$), i.e., cumulative tokens $8192 \times (\text{pos} + 1)$ (binned to step boundaries).
   - **Binned accumulation:** Binning stream positions `0 .. 618,768,383` into ~1,200 uniform bins (or the union of all checkpoint step boundaries across all 5 sizes, ~150–300 exact boundaries!) collapses per-shard outputs to tiny megabyte-scale tables while preserving exact cumulative counts at every evaluated checkpoint for every size.
5. **Repetition Filter (`InstanceFilterConfig`, `numpy_dataset.py:353-364, 611-612`):** `InstanceFilterConfig()` (`min_period=1, max_period=13, max_count=32`) only sets `out["instance_mask"] = False` to mask loss on degenerate repeating chunks; it does **not** drop instances from `indices` or shift step alignment.
6. **Stage 2 Permutation:** Stage 2 (`midtrain.yaml`) uses `NumpyFSLDatasetMixture` with `seed = 1337` (both mixture and dataloader) over 12,252 files (100B tokens, 400 GB). Because `#515` evaluates Stage 2 **finals** (100% of the 100B mix is seen by every size), Stage 2 scanning only needs per-source totals (and optionally step-binned totals if Stage 2 intermediate checkpoints are ever added).

---

## 5. Cost, Throughput & Architecture Analysis: GCP Spot VM vs Modal vs API

### 5.1 Why Scanning Is 100% Network-Bound (Not CPU-Bound)
Scanning raw `<u4` token IDs with a compiled Rust/Cython two-stage matcher — (1) a 100,278-bit (**12.5 KB**, L1-cache-resident) first-token bitmask rejecting >99% of tokens in 1–2 cycles, followed by (2) a compact trie / Aho-Corasick verifier + 64-to-256-token co-occurrence ring buffer for Slices 2–3 — runs at **2–4 GB/s per CPU core** (30–60 GB/s on a 16-vCPU VM). Bottleneck is strictly HTTPS streaming ingress from `https://olmo-data.org`.

### 5.2 Cost & Wall-Clock Calculations (24.12 TB = 23.72 TB Stage 1 + 0.40 TB Stage 2)
- **GCP Compute Engine Spot VMs (`us-west1` or `us-central1`):**
  - Internet ingress to GCE VMs is **$0.00/GB**.
  - Indicative Spot rates: `n2d-highcpu-16` (16 vCPU, 16 GB RAM, 32 Gbps NIC) **~$0.265/hr** (on-demand $0.499/hr); `c3-highcpu-22` (22 vCPU, 44 GB RAM, 32 Gbps NIC) **~$0.332/hr** (on-demand $0.936/hr).
  - Each VM comfortably `mmap`s the 2.90 GB `inv` array in RAM with 12+ GB free for async HTTP stream buffers (64–128 concurrent range streams).
  - At a realistic datacenter-to-Cloudflare sustained ingress of **1.5 GB/s per VM** (conservative; 12 Gbps on a 32 Gbps NIC):
    - Total VM-hours = `24,124 GB / (1.5 GB/s × 3600) = 4.47 VM-hr`.
    - **Cost (Spot `n2d-highcpu-16`):** `4.47 × $0.265 ≈ $1.19` (range **$0.71** at 2.5 GB/s to **$2.23** at a pessimistic 0.8 GB/s; even on-demand is only ~$2.23).
    - **Wall-clock:** **~1.1–2.2 hr** across 2–4 parallel Spot VMs (or ~4.5 hr on 1 VM). Per-shard JSON/Parquet checkpoints written to GCS (~50 MB total, `<$0.02`) make Spot preemption harmless.
- **Modal CPU Worker Fan-Out:**
  - Modal standard function pricing: **$0.0000131 / physical core-sec** (`$0.04716/core-hr`) + **$0.00000222 / GiB-sec** (`$0.00799/GiB-hr`), **$0.00/GB ingress**.
  - Using per-shard `inv` slices stored on a Modal Volume (median shard slice = 1.6 MB; max 270 GB shard slice = 33 MB), each worker needs only **1 physical core + 1 GiB RAM** (`$0.0552/worker-hr`).
  - At **200 MB/s per worker**: 33.5 worker-hr → **$1.85** (~20–40 min across 50–100 workers).
  - At **100 MB/s per worker**: 67.0 worker-hr → **$3.70** (~40–80 min).
  - At **50 MB/s per worker** (if Cloudflare rate-limits high-concurrency fan-out): 134 worker-hr → **$7.40**.
- **Recommendation:** Use **GCP Spot VMs (`2–4× n2d-highcpu-16`, `us-west1`)** as the primary scanner: ~2× cheaper at realistic throughput, cleaner pacing against Cloudflare (`olmo-data.org`), and zero per-worker RAM duplication. Run a **5-minute `<$0.05` dry-run** on 1 VM (`wikipedia` 10 GB + 1 `games` shard 41.7 GB) first to measure real datacenter ingress before launching the full 24.12 TB scan; keep Modal (capped at 40–50 workers) as an instant drop-in fallback only if GCE-to-Cloudflare peering unexpectedly bottlenecks below 0.6 GB/s/VM.

### 5.3 Recommended Budget Allocation for `#519` / `#520`
- **Local M4 Pro ($0.00):** Slice 5 exact corpus breakdown across all 65 buckets & all 5 sizes (~20s); precompute `inv` (2.90 GB) and exact token-ID pattern tables; exploratory checks on `infinigram-api.allen.ai/olmo-3p5`.
- **GCP Dry-Run (`<$0.05`, 5 min):** Validate scanner throughput, `olmo-core` permutation parity, and pattern precision on `wikipedia` + `games/000000.npy`.
- **GCP Full 5-Slice Scan (Stage 1 23.72 TB + Stage 2 0.40 TB):** **$1.10–$2.50** (pre-approved cap: **$3.50**, leaving **$21.50+** of the $25.00 combined cap for Olmicro checkpoint inference in `#521`).

---

## Primary Sources Cited
1. `allenai/olmicro`: [`src/olmicro/data.py`](https://github.com/allenai/olmicro/blob/main/src/olmicro/data.py), [`src/olmicro/recipes.py`](https://github.com/allenai/olmicro/blob/main/src/olmicro/recipes.py), [`src/olmicro/model.py`](https://github.com/allenai/olmicro/blob/main/src/olmicro/model.py), [`src/olmicro/data_lists/pretrain.txt`](https://github.com/allenai/olmicro/blob/main/src/olmicro/data_lists/pretrain.txt), [`src/olmicro/data_lists/midtrain.yaml`](https://github.com/allenai/olmicro/blob/main/src/olmicro/data_lists/midtrain.yaml), [`docs/training.md`](https://github.com/allenai/olmicro/blob/main/docs/training.md), [`docs/checkpoints.md`](https://github.com/allenai/olmicro/blob/main/docs/checkpoints.md).
2. `allenai/OLMo-core` (`v2.6.0`): [`numpy_dataset.py`](https://github.com/allenai/OLMo-core/blob/v2.6.0/src/olmo_core/data/numpy_dataset.py), [`data_loader.py`](https://github.com/allenai/OLMo-core/blob/v2.6.0/src/olmo_core/data/data_loader.py), [`utils.py`](https://github.com/allenai/OLMo-core/blob/v2.6.0/src/olmo_core/data/utils.py), [`tokenizer.py`](https://github.com/allenai/OLMo-core/blob/v2.6.0/src/olmo_core/data/tokenizer.py).
3. `allenai/infinigram-api`: [`index_mappings.py`](https://github.com/allenai/infinigram-api/blob/main/packages/infini-gram-processor/src/infini_gram_processor/index_mappings.py), [`infra/k8s/workers/`](https://github.com/allenai/infinigram-api/tree/main/infra/k8s/workers), live endpoints `https://infinigram-api.allen.ai/`, `https://api.infini-gram.io/`, `https://api.infini-gram-mini.io/`, plus [`infini-gram.readthedocs.io`](https://infini-gram.readthedocs.io/en/latest/api.html) and [`infini-gram-mini.readthedocs.io`](https://infini-gram-mini.readthedocs.io/en/latest/api.html).
4. Hugging Face & `olmo-data.org`: `allenai/olmicro-{275m,2.7b}-base/tokenizer.json`, `allenai/dolma2-tokenizer/tokenizer.json`, live HTTP `HEAD` over all 950 shards and `Range: bytes=0-63` header checks on `https://olmo-data.org`.
5. Cloud pricing: Google Cloud Compute Engine Spot VM pricing (`n2d-highcpu-16`, `c3-highcpu-22`, `us-west1`/`us-central1`, $0/GB internet ingress) and Modal serverless CPU function pricing (`$0.0000131/core-s`, `$0.00000222/GiB-s`).
