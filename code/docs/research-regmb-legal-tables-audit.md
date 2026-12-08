# Regulation M-B Legal Tables Audit: Reconciling `regmb-dex.json`, Mega Stone and Form Rules, and Showdown `TeamValidator` Edge Cases

**Ticket:** [#602](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/602) · **Parent map:** [#600](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/600)  
**Target format:** `gen9championsvgc2026regmb` (`[Gen 9 Champions] VGC 2026 Reg M-B`, pinned Pokémon Showdown runtime `~/.local/share/vgc-pilot-runtime/validator-913da36`)  
**Audit date:** 2026-12-08

---

## Executive Summary

1. **`code/data/regmb-dex.json` is an unfiltered battle-simulator Pokédex, not a Regulation M-B legality table.** It was exported for the Rust battle engine (`code/rust/poke-engine-doubles`) with **zero** `TeamValidator` filtering and **no learnsets**. Sampling 200 teams directly from `code/data/regmb-dex.json` produces a **0.0% (`0 / 200`)** first-try Showdown pass rate (`5,201` total validator errors).
2. **`code/data/regmb-vocabulary.json` (exported by `code/scripts/export_regmb_vocab.js` directly against pinned Showdown `validator-913da36`) matches live Showdown `TeamValidator` 100% identically** on every legal species (`347`), ability (`200`), non-empty held item (`148`, plus blank `""` = `149`), learnable move (`496`, plus blank `""` = `497`), and Stat Alignment (`25` natures, plus blank `""` = `26`).
3. **Even `code/data/regmb-vocabulary.json` cannot be sampled naively from per-species marginals.** Marginal sampling without joint `(ability, item)` conditioning and wrong-Mega-Stone filtering achieves only **73.5% (`147 / 200`)** Showdown pass rate (`56` Mega-ability-without-stone rejections) and **2.5% (`5 / 200`)** strict Regulation M-B compliance (`192 / 200` teams carry a wrong Mega Stone, which Showdown permits but project rules forbid).
4. **Enforcing 8 concrete upfront constraints on `code/data/regmb-vocabulary.json` + exact Mega Stone ownership yields 100.0% first-try legality:** **`200 / 200` (`100.0%`)** random teams and **`1,041 / 1,041` (`100.0%`)** exhaustive-species stress teams (`3 × 347`, testing every Showdown-accepted species at least three times) pass Showdown `TeamValidator` with `0` wrong Mega Stones and `0` `code/src/team_codec.py` paste round-trip failures.

---

## 1. Reconciliation of Repository Legality Sources vs. Live Showdown

| Source | Role in Repo | Species | Abilities | Non-Empty Items | Moves | Mega Stones / Pairs | Learnsets? | Reconciled Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Live Showdown `TeamValidator` (`validator-913da36`, `gen9championsvgc2026regmb`) | Ground-truth Validator (`code/src/showdown_validator.py`) | **347** (`208` families) | **200** | **148** (`+ ""` = 149) | **496** learnable (`500` pass `checkMove`) | **75** stones / **76** Mega forms | Yes (all flat `9M` sources) | **Authoritative oracle** |
| `code/data/regmb-vocabulary.json` (`export_regmb_vocab.js`) | Format legality snapshot used by `team_codec.py`, `legal_options.py`, `lossdown.py` | **347** (exact match) | **200** (exact match) | **148** (`+ ""` = 149; exact match) | **496** (`+ ""` = 497; exact match) | **75** stones (but permits wrong stones!) | Yes (`slots[sp].moves`) | **Recommended primary sampler table** after applying wrong-stone filter + species canonicalization |
| `code/data/regmb-dex.json` (`export_regulation_dex.cjs`) | Battle-engine dex for `code/rust/poke-engine-doubles` | **1,517** (`1,170` illegal!) | All mod abilities | **583** (`435` illegal!) | **938** (`442` illegal/unlearnable) | **93** stones (`18` illegal); `megaMap` has `91` keys (stale, missing `Meowsticite`!) | **None** | **Do not sample from directly**; use only for battle stats/types/weights and exact `item.megaStone` owner maps |
| `/tmp/vgc-pilot/learnset_true.json` (`code/src/hps_generate.py`) | Legacy corpus-derived learnset table | **189** (missing `158` legal species) | Corpus-only (`Legality`) | Corpus-only | Missing moves on **188 / 189** species | Flat `MEGA_STONE_OF` (broken on `Meowsticite`, `Raichu-Alola`, `Slowbro-Galar`) | Incomplete | **Legacy only; do not reuse** |

### Specific Drift & Bugs Identified in Existing Files

1. **`code/data/regmb-dex.json` vs. `code/scripts/export_regulation_dex.cjs`:**
   - `code/data/regmb-dex.json` lacks the top-level `rules` object that `export_regulation_dex.cjs` now emits (`format`, `species`, `moves`, `items`, `megaMap` only).
   - `code/data/regmb-dex.json` contains **100 non-positive Pokédex-number entries** (`82` Create-A-Pokémon (CAP) species + `18` Custom entries such as `missingno`) that `export_regulation_dex.cjs` now excludes via `sp.num <= 0` (live `Dex.forFormat('gen9championsvgc2026regmb')` returns `1,417` species with `num > 0`, `954` moves, `583` items — verified identical across both `~/.local/share/vgc-pilot-runtime/validator-913da36` and `~/vgc-data/battle-evaluations/runtime`).
   - **`megaMap` in `code/data/regmb-dex.json` is stale and drops multi-form Mega Stones:** `regmb-dex.json` has `93` items with a non-null `megaStone` dictionary totaling `97` `(from_species, stone) -> mega_forme` pairs, yet `megaMap` only has `91` keys — omitting **`meowstic:meowsticite -> meowsticmmega`** and **`meowsticf:meowsticite -> meowsticfmega`** (along with excluded stones `magearnaoriginal`, `tatsugiri*`, and `zygardecomplete`). The per-item `items[id].megaStone` dict inside `regmb-dex.json` **does** contain both Meowstic mappings (`{"meowstic": "meowsticmmega", "meowsticf": "meowsticfmega"}`).
2. **Base-species Mega Stone bugs in `code/src/corpus.py`, `code/src/hps_generate.py`, and `code/scripts/inplace_prompt_grid.py`:**
   - `MEGA_STONE_OF` maps each Mega Stone to a single `baseSpecies` string (`stone -> base`). That fails in two Regulation M-B cases:
     - **Regional formes sharing a base species with a Mega-capable Pokémon:** `Raichu-Alola` (`base = raichu`) cannot Mega Evolve with `Raichunite X` or `Raichunite Y`, and `Slowbro-Galar` (`base = slowbro`) cannot Mega Evolve with `Slowbronite`. Comparing against `baseSpecies` misclassifies those as valid Mega Stone holders; matching against the exact `from_species` keys of `item.megaStone` (`changesFrom` / `battleOnly`) correctly rejects them as wrong Mega Stones.
     - **One Mega Stone evolving two formes (`Meowsticite`):** A flat `stone -> single species` dictionary overwrites `meowstic` with `meowsticf` (or vice versa). Ownership must be stored as a **set** of allowed species IDs per Mega Stone (`meowsticite -> {meowstic, meowsticf, meowsticmmega, meowsticfmega}`).
3. **Ditto exclusion in `code/src/hps_generate.py`:**
   - Line 60 (`len(TRUE[sp]) >= 4`) silently drops `Ditto` (the only legal Regulation M-B species with fewer than 4 moves), and `rng.choice(len(legal_mv), 4, replace=False)` would crash if Ditto were included without clamping to `min(4, len(moves))`.
4. **Showdown `TeamValidator` format ruleset (`gen9championsvgc2026regmb`):**
   - `mod: 'champions'`, `ruleset: ['Flat Rules', 'VGC Timer', 'Open Team Sheets']`.
   - Compiled `ruleTable` enforces: `Obtainable` (`Obtainable Moves`, `Obtainable Abilities`, `Obtainable Formes`, `EV Limit = Auto` [66 Stat Points in Champions], `Obtainable Misc`, `-Unreleased`, `-pokemontag:unobtainable`, `-Nonexistent`), `Team Preview`, `Species Clause`, `Nickname Clause`, `Item Clause = 1`, `Adjust Level = 50`, `Picked Team Size = Auto`, `Min Team Size = 6`, `Max Team Size = 6`, `-Mythical`, `-Restricted Legendary`, `Open Team Sheets`.

---

## 2. Exact Regulation M-B Legal Species Audit

### `regmb-dex.json` (1,517 entries) vs. Showdown `TeamValidator` (347 legal)

Of the `1,517` species in `code/data/regmb-dex.json` (`1,120` base species, `92` Mega formes, `2` Primal formes, `34` Gigantamax formes, `269` other non-Mega formes), Showdown rejects **`1,170`**:
- `950`: does not exist in Gen 9 / Champions
- `80`: Create-A-Pokémon (CAP) non-existent
- `61`: tagged `Mythical` (banned by Flat Rules)
- `51`: tagged `Restricted Legendary` (banned by Flat Rules)
- `18`: does not exist in this game (Custom entries)
- `8`: passed `checkSpecies` on battle-only/forme lookup but rejected in `validateSet` (`Cramorant` ×2, `Minior`, `Eiscue`, `Ogerpon` ×4)
- `2`: Let's Go Pikachu/Eevee starter-only formes

The remaining **`347` Showdown-accepted species** partition cleanly as follows:

| Category | Count | Details & Sampling Implications |
| --- | ---: | --- |
| **Base species (no forme suffix)** | **207** | Out-of-battle base species. Only **1** Not Fully Evolved (NFE) species is legal in Regulation M-B: **`Pikachu`** (`evos: Raichu, Raichu-Alola`). |
| **Mechanically distinct non-Mega formes** | **28** | `15` regional formes (`Raichu-Alola`, `Ninetales-Alola`, `Arcanine-Hisui`, `Slowbro-Galar`, `Tauros-Paldea-{Combat,Blaze,Aqua}`, `Typhlosion-Hisui`, `Slowking-Galar`, `Samurott-Hisui`, `Zoroark-Hisui`, `Stunfisk-Galar`, `Goodra-Hisui`, `Avalugg-Hisui`, `Decidueye-Hisui`); `5` Rotom appliances (`Heat`, `Wash`, `Frost`, `Fan`, `Mow`); `3` Gourgeist sizes (`Small`, `Large`, `Super`); `2` Lycanroc formes (`Midnight`, `Dusk`); `2` gender-distinct formes (`Meowstic-F`, `Basculegion-F`); `1` **`Floette-Eternal`** (the **only** family whose base forme `Floette` is illegal while its non-base forme is legal -> `207 + 1 = 208` Species Clause families). |
| **Weight-only non-Mega variant** | **1** | **`Maushold-Four`**: identical stats, types, abilities, and moves to `Maushold`, differing only in weight (`2.8 kg` vs. `2.3 kg`, relevant only to exact-ratio moves like `Heavy Slam` / `Heat Crash`). |
| **Purely cosmetic / mechanically identical formes** | **28** | `19` `Vivillon-*` patterns (`17` `isCosmeticForme: true` + `Vivillon-Fancy` + `Vivillon-Pokeball`); `7` `Alcremie-*` creams (note `Alcremie-Salted-Cream`, `Florges-*`, and `Furfrou-*` are omitted from Showdown's `dex.species.all()`); `2` identical variants (`Polteageist-Antique`, `Sinistcha-Masterpiece`). |
| **Battle-only non-Mega formes** | **7** | `Castform-Sunny`, `Castform-Rainy`, `Castform-Snowy` (`Forecast`), `Aegislash-Blade` (`Stance Change`), `Mimikyu-Busted` (`Disguise`), `Morpeko-Hangry` (`Hunger Switch`), `Palafin-Hero` (`Zero to Hero`). Showdown accepts them only with their `requiredAbility` and silently rewrites `set.species` to their base forme. |
| **Battle-only Mega formes** | **76** | All `isMega: true` and `battleOnly: <out-of-battle forme>`. Showdown requires their exact Mega Stone (`requiredItem`) and silently rewrites `set.species` to their out-of-battle forme. |
| **Total Showdown-accepted species strings** | **347** | Spanning **`208` unique base-species families** (Species Clause buckets) and **`235` (or `236` with `Maushold-Four`) mechanically distinct out-of-battle Pokémon**. |

### Critical Sampling-Uniformity Insight for #603

Sampling uniformly over all `347` Showdown-accepted strings induces severe unintended multiplicity bias:
- `Vivillon` appears **20×** (base + 19 identical patterns), `Alcremie` appears **8×**, `Castform` appears **4×**, and every Mega-capable Pokémon appears **2×–3×** (base + Mega forme(s), even though `Charizard @ Charizardite X` and `Charizard-Mega-X @ Charizardite X` are **battle-identical** after `validateForme` rewrites `set.species`).
- **Recommendation for #603:** Define the default sampler's species universe cleanly over the **out-of-battle mechanically distinct species (`235` or `236`, with Mega Evolutions represented canonically as `out-of-battle species + matching Mega Stone`, OR explicitly stratify by the `208` Species Clause families)** — and document the exact relationship to the `347`-string Showdown vocabulary (e.g., via an optional flag if backward compatibility with 347-string benchmarks is ever needed). Note that **zero** battle-only formes (Mega or non-Mega) unlock any move or ability unavailable to their out-of-battle forme.

---

## 3. Exact Regulation M-B Held Items & Mega Stone Rules

### `regmb-dex.json` (583 items) vs. Showdown `TeamValidator` (148 non-empty items)

Of the `583` items in `code/data/regmb-dex.json`, Showdown rejects **`435`** (`432` do not exist in Gen 9 / Champions, `2` do not exist in this game, `1` unobtainable `Cherish Ball`). The **`148` legal non-empty items** (plus `""` no-item = `149` in `regmb-vocabulary.json`) break down as:

- **`75` Mega Stones** (covering **`76` Mega Evolutions**):
  - **1-to-2 stone (`Meowsticite`):** evolves both `Meowstic -> Meowstic-M-Mega` and `Meowstic-F -> Meowstic-F-Mega`.
  - **2-to-1 base species (`Charizard`, `Raichu`):** `Charizard` holds `Charizardite X` or `Charizardite Y`; `Raichu` (Kantonian only, **not** `Raichu-Alola`) holds `Raichunite X` or `Raichunite Y`.
  - **Non-base pre-Mega (`Floettite`):** evolves `Floette-Eternal -> Floette-Mega` (`Floette` is illegal).
  - **`18` Mega Stones in `regmb-dex.json` are ILLEGAL in Reg M-B:** `Absolite Z`, `Baxcalibrite`, `Crucibellite`, `Darkranite`, `Diancite`, `Garchompite Z`, `Golisopite`, `Heatranite`, `Latiasite`, `Latiosite`, `Lucarionite Z`, `Magearnite`, `Mewtwonite X`, `Mewtwonite Y`, `Salamencite`, `Tatsugirinite`, `Zeraorite`, `Zygardite`.
- **`1` species-specific non-Mega item (`itemUser` set):** **`Light Ball`** (only affects `Pikachu`, though Showdown's `TeamValidator` permits any species to hold it as a no-op).
- **`72` general held items:**
  - `28` Berries (`Aspear`, `Babiri`, `Charti`, `Cheri`, `Chesto`, `Chilan`, `Chople`, `Coba`, `Colbur`, `Haban`, `Kasib`, `Kebia`, `Leppa`, `Lum`, `Occa`, `Oran`, `Passho`, `Payapa`, `Pecha`, `Persim`, `Rawst`, `Rindo`, `Roseli`, `Shuca`, `Sitrus`, `Tanga`, `Wacan`, `Yache`)
  - **`1` Choice item:** **`Choice Scarf` only** (`Choice Band` and `Choice Specs` do **not** exist in Champions Reg M-B!)
  - `18` Type-boosting items (`Black Belt`, `Black Glasses`, `Charcoal`, `Dragon Fang`, `Fairy Feather`, `Hard Stone`, `Magnet`, `Metal Coat`, `Miracle Seed`, `Mystic Water`, `Never-Melt Ice`, `Poison Barb`, `Sharp Beak`, `Silk Scarf`, `Silver Powder`, `Soft Sand`, `Spell Tag`, `Twisted Spoon`)
  - `4` Weather rocks (`Damp Rock`, `Heat Rock`, `Icy Rock`, `Smooth Rock`)
  - `21` other items (`Big Root`, `Bright Powder`, `Expert Belt`, `Focus Band`, `Focus Sash`, `Iron Ball`, `King's Rock`, `Leftovers`, `Light Clay`, `Life Orb`, `Mental Herb`, `Metronome`, `Muscle Band`, `Quick Claw`, `Scope Lens`, `Shed Shell`, `Shell Bell`, `White Herb`, `Wide Lens`, `Wise Glasses`, `Zoom Lens`).
  - **Notable absences vs. Gen 9 VGC Reg F–H:** `Assault Vest`, `Booster Energy`, `Choice Band`, `Choice Specs`, `Clear Amulet`, `Covert Cloak`, `Eject Button`, `Eject Pack`, `Eviolite`, `Flame Orb`, `Heavy-Duty Boots`, `Red Card`, `Rocky Helmet`, `Room Service`, `Safety Goggles`, `Terrain Extender`, `Throat Spray`, `Toxic Orb`, `Weakness Policy` are all **illegal**.

### How Showdown Validates Mega Evolutions & Abilities

Verified directly in `sim/team-validator.ts` (`validateForme`, `getValidationSpecies`, lines 742–750) and confirmed with live probes:

1. **Both `Base @ OwnMegaStone` and `MegaForme @ OwnMegaStone` pass** Showdown; `validateForme` checks `species.requiredItems.includes(item.name)` for Mega formes and then rewrites `set.species = species.battleOnly`.
2. **Mega ability coupling (`57` of `74` Mega-capable out-of-battle species):**
   - When `tierSpecies` is a Mega forme (because the Pokémon holds its own Mega Stone), Showdown accepts `tierSpecies.abilities[0]` in addition to the base forme's abilities (and silently rewrites `set.ability = species.abilities[0]`).
   - **`57` Mega-capable out-of-battle species** have a Mega ability distinct from their base abilities (e.g., `Charizard` -> `Tough Claws` / `Drought`, `Raichu` -> `Electric Surge` / `No Guard`, `Floette-Eternal` -> `Fairy Aura`, `Meowstic`/`Meowstic-F` -> `Trace`). Giving a base species its Mega ability **without** holding that exact Mega Stone — or with the **other** stone on a dual-Mega species (`Charizard @ Charizardite Y + Tough Claws`, `Raichu @ Raichunite X + No Guard`) — is **rejected** (`<Species> can't have <Ability>.`).
   - The remaining **`17` Mega-capable species** share their Mega ability with a base ability (`Abomasnow`, `Audino`, `Barbaracle`, `Blaziken`, `Chandelure`, `Chesnaught`, `Chimecho`, `Crabominable`, `Dragonite`, `Drampa`, `Falinks`, `Greninja`, `Malamar`, `Medicham`, `Scizor`, `Scrafty`, `Tyranitar`).
   - **Rule for canonical out-of-battle builds:** If the sampler emits canonical out-of-battle species (`Base @ OwnMegaStone`), sampling only the base forme's true pre-Mega abilities is both cleaner and avoids Showdown silently overwriting the ability to slot `0`. If the sampler uses `regmb-vocabulary.json`'s full `abilityItems`, it **must** sample `(ability, item)` jointly from `abilityItems`!
3. **Wrong Mega Stones (Showdown permissive vs. Repo strict):**
   - Showdown **accepts** wrong Mega Stones (`Pikachu @ Venusaurite`, `Raichu-Alola @ Raichunite X`, `Slowbro-Galar @ Slowbronite` all return `valid: true`).
   - Because `export_regmb_vocab.js` queries `validateSet`, `code/data/regmb-vocabulary.json` lists **all 75 Mega Stones** in `abilityItems` for every non-Mega species!
   - Project policy (`code/src/wrong_stone_check.py`, `code/scripts/inplace_prompt_grid.py` `RULES['wrong Mega Stone']`, owner decision #368) **forbids** wrong Mega Stones. The standalone sampler MUST filter every species' allowed item set so a Mega Stone `m` is permitted **only** when `species_id in MEGA_STONE_OWNERS[m]` (derived from `item.megaStone` exact keys + values, **not** `baseSpecies`).
4. **No per-team Mega Stone cap & Itemless (`""`) slots:**
   - Verified empirically: a team with **6 distinct Mega Stones** passes `TeamValidator`.
   - Verified empirically: **2+ slots holding no item (`""`)** pass `Item Clause = 1`. (For the Phase 1 sampler, decide in #603 whether to sample strictly non-empty held items — `73` non-Mega + own Mega Stone(s) — or include `""`, and whether `Light Ball` is restricted to `Pikachu` or kept general.)

---

## 4. Learnsets, Abilities, Stat Points, IVs, and Paste Edge Cases

1. **Species with `< 4` legal moves:** **`Ditto` is the ONLY legal Regulation M-B species with fewer than 4 moves** (`1` move: `Transform`). Every other legal species (`346 / 347`) learns between `31` (`Pidgeot`) and `105` (`Gallade`) moves. Neither `Unown` nor `Smeargle` is legal. Showdown accepts `1..4` distinct moves (`0` moves or duplicate moves fail). The sampler must draw `k = min(4, len(legal_moves))` distinct moves without replacement.
2. **Learnset source uniformity (`0` move-pair / event / hidden-ability incompatibilities):**
   - Inspecting `data/mods/champions/learnsets.ts` confirms `eventData: false`, `eventOnly: false`, `0` unreleased hidden abilities across all `347` legal species, and every single learnset entry uses flat `9M` sources.
   - Exhaustive check of **all `347` species × all legal abilities × all legal moves (chunked in 4-move sets)** produced **`0` incompatibilities**.
   - `4` moves pass `tv.checkMove` globally yet are unlearnable by any legal Reg M-B species (`Power Shift`, `Soft-Boiled`, `Spore`, `Struggle`), giving `496` learnable moves vs. `500` format-legal moves.
3. **Stat Points, Individual Values (IVs), Level, Tera Type, and Stat Alignment (Nature):**
   - **Stat Points:** Per-stat integer `0..32`, total `sum <= 66` (`sum == 66` for the sampler; `10,008,272` legal spreads).
   - **Zero-Stat-Point trap:** `sum == 0` with `Serious` Nature (or omitted/blank Nature, which defaults to `Serious`) is **rejected** (`did you forget to invest it?`), whereas `sum == 0` with any other nature (e.g., `Hardy`, `Adamant`) passes. Automatically avoided when `sum == 66`.
   - **IVs MUST all be 31:** Unlike Gen 9 VGC Reg F–H, `useStatPoints && !maxedIVs` rejects any non-31 IV (`0 Atk` and `0 Spe` IVs both **FAIL**: `IVs are not maxed out, but this format requires all IVs to be 31.`). Never emit `IVs:` lines with non-31 values!
   - **Level:** `Adjust Level = 50`; emitting `Level: 50` (as `team_codec.team_paste` does) is canonical and passes regardless of `totalEV % 4` (verified with `sum = 64` and `sum = 66`).
   - **Tera Type:** Silently stripped by Champions; omit `Tera Type:` lines (matches `team_codec.team_paste`).
   - **Stat Alignment (Nature):** `25` valid natures (`5` neutral: `Bashful`, `Docile`, `Hardy`, `Quirky`, `Serious`, plus `20` stat-modifying). Note a Showdown paste parser quirk: `Teams.import()` silently ignores an unparseable nature line such as `00 Nature`, leaving `set.nature = ""` which defaults to `Serious` and passes Showdown unless checked against the `25`-nature allowlist.
   - **Paste round-trip:** All `347` legal species names (including spaces/hyphens/punctuation like `Vivillon-Icy Snow`, `Vivillon-High Plains`, `Mr. Rime`, `Porygon-Z`, `Meowstic-F`, `Floette-Eternal`) round-trip cleanly through both Showdown `Teams.import()` and `code/src/team_codec.parse_showdown_paste` (`0` failures across all `347` species).

---

## 5. Live Empirical Probe Results (`showdown_validator.Validator`)

Executed with `/tmp/vgc-pilot/.venv/bin/python` against pinned `code/src/showdown_validator.py`'s `Validator` (`gen9championsvgc2026regmb`, seed `602`):

| Probe | Sampling Strategy | Teams Tested | Showdown First-Try Pass | Teams with Wrong Mega Stone | Strict Pass (Showdown + No Wrong Stone) | Observed Rejection Causes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Probe A** | Naive draw directly from `code/data/regmb-dex.json` (distinct `baseSpecies`, distinct items, `requiredItem` honored, 4 random moves from `regmb-dex.json`, 66 Stat Points) | `200` | **`0 / 200` (`0.0%`)** | `124 / 200` (`62.0%`) | **`0 / 200` (`0.0%`)** | `5,201` total errors: `2,210` illegal move not in format, `1,154` unlearnable move, `902` illegal species, `866` illegal item, `41` transfer-move error, `15` forme/Mega requirement (e.g. `Zygarde-Mega`), `8` illegal ability (e.g. `Ogerpon-Teal-Tera`), `4` CAP `Necturine` Sketch errors, `1` unobtainable item (`Cherish Ball`) |
| **Probe B** | Naive marginal draw from `code/data/regmb-vocabulary.json` (`items` and `abilities` sampled independently, no wrong-stone filter; `Ditto` clamped to 1 move) | `200` | **`147 / 200` (`73.5%`)** | `192 / 200` (`96.0%`) | **`5 / 200` (`2.5%`)** | `56` `illegal_ability` slot errors across `53` rejected teams (all Mega-exclusive abilities drawn on base species without holding the matching Mega Stone, e.g., `Staraptor can't have Contrary.`) |
| **Probe C1** | Reconciled strict tables (`regmb-vocabulary.json` + exact `item.megaStone` owner filter + joint `abilityItems` + `min(4, len(moves))` + Species/Item Clause + 66 Stat Points capped at 32 + 31 IVs) | `200` | **`200 / 200` (`100.0%`)** | **`0 / 200` (`0.0%`)** | **`200 / 200` (`100.0%`)** | None (`0` errors) |
| **Probe C2** | Exhaustive stress test (`3 × 347` teams, forcing every Showdown-legal species at least 3×) + `team_codec.parse_showdown_paste` round-trip check | `1,041` | **`1,041 / 1,041` (`100.0%`)** | **`0 / 1,041` (`0.0%`)** | **`1,041 / 1,041` (`100.0%`)** | None (`0` Showdown errors, `0` wrong Mega Stones, `0` `team_codec` round-trip failures) |

---

## 6. Upfront Invariant Checklist for the Standalone Sampler (#603 / #605)

To guarantee **100% first-try Showdown validity** and **strict Regulation M-B compliance** without rejection-loop retries:

1. **Source of truth:** Load legal species, abilities, items, learnsets, display names, and Species Clause `base` IDs from **`code/data/regmb-vocabulary.json`** (not `code/data/regmb-dex.json` and not `/tmp/vgc-pilot/learnset_true.json`). Read `code/data/regmb-dex.json` only for auxiliary battle metadata (`baseStats`, `types`, `weightkg`) and exact `items[id].megaStone` owner maps (never `regmb-dex.json`'s stale `megaMap`).
2. **Exact Mega Stone ownership filter:** Build `MEGA_STONE_OWNERS[stone_id] = set(from_ids) | set(to_ids)` from `items[stone_id].megaStone` (covering `75` legal Mega Stones and `76` Mega Evolutions, including `meowsticite -> {meowstic, meowsticf, meowsticmmega, meowsticfmega}` and `floettite -> {floetteeternal, floettemega}` while excluding `Raichu-Alola` from `Raichunite X/Y` and `Slowbro-Galar` from `Slowbronite`). Drop every Mega Stone `m` from any species `s` where `s not in MEGA_STONE_OWNERS[m]`.
3. **Joint `(ability, item)` sampling:** Sample `(ability, item)` from the strict filtered `abilityItems[species]` relation (never independently from marginals!), guaranteeing Mega-exclusive abilities only pair with their exact matching Mega Stone and Mega formes only pair with their `requiredItem`.
4. **Species Clause on `base` + Item Clause on non-empty items:** Enforce 6 distinct `slots[sp]["base"]` families (`208` buckets) and 6 distinct non-empty held items per team. If sampling species-first with Mega formes included in the pool, reserve any required Mega Stone (or check item availability before committing a Mega forme, matching `code/scripts/legal_options.py`'s `_reserved_items`).
5. **Canonical species pool choice (#603 decision):** Decide explicitly between the **`235` (or `236`) mechanically distinct out-of-battle species** (recommended default — eliminates 20× `Vivillon`, 8× `Alcremie`, 4× `Castform`, and 2×–3× Mega duplicate weight) vs. the full `347` Showdown-accepted strings, and whether `Light Ball` is restricted to `Pikachu` and whether `""` (no item) is excluded.
6. **Variable move count for `Ditto`:** Sample `k = min(4, len(legal_moves))` distinct moves without replacement (`1` move `["Transform"]` for `Ditto`; `4` moves for all other `346` species).
7. **Champions Stat Points & IV invariants:** Every slot must have 6 integer Stat Points in `0..32` summing to `66` (never `0` with `Serious`/blank Nature), all 6 IVs implicitly `31` (never emit non-31 `IVs:`), `Level: 50`, no `Tera Type:`, and a Stat Alignment drawn from the exact `25` canonical natures.
8. **Final Showdown gate:** Format via `code/src/team_codec.team_paste` (which pins `Level: 50` and omits `Tera Type:` and `IVs:`) and verify every emitted batch through `code/src/showdown_validator.Validator` as a zero-failure regression gate.
