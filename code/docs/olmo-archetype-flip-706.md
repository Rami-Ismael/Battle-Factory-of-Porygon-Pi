# Archetype flip test on base OLMo models (#706)

**Question.** Does a base OLMo model's sixth Pokémon follow the team's archetype, and does that hold for formats played after its training text ends?

Written 2026-12-19, before any prompt of this run was scored. Scores of 20 other-purpose human teams per format from the placebo run (#708) had been read, without grouping them by archetype.

## Contract

| Row | Value |
| --- | --- |
| Claim | Pokémon that fit an archetype score higher on teams of that archetype than on teams of the other two. Refuted for a model and format when the partner lift's interval includes zero. It says nothing about why: names, teammates and mechanics are separated later by #707 and #708. |
| Shown to the model | The format's name, then five Showdown sets. No example teams, no question. |
| Read from the model | The exact probability of every legal species name, followed by ` @` or ` (`. Forms are summed into their base species. Nothing is sampled. |
| Teams | Human teams from VGCPastes, legal in Showdown, with a full spread, one per line-up. The 50 held-out Regulation M-B teams are skipped. At most 20 per archetype and format, drawn with seed 706. |
| Sun, Rain | One Pokémon sets the weather: Drought, Orichalcum Pulse or Charizardite Y; or Drizzle. |
| Trick Room | The move Trick Room, with at least two Pokémon that give up Speed, through their nature or an IV of 9 or less. With fewer, the move is a side plan and does not decide the archetype. |
| No archetype | None of the three. Teams with two archetypes, or with weather from a move alone, are left out. |
| Hidden Pokémon | The last one on the sheet that does not set the archetype, so the five shown always contain the setter. |
| Models | OLMo 2 1B, 7B, 13B, 32B and OLMo 3 7B, base checkpoints, bfloat16, one A100 80 GB each. |
| Formats | Series 12 is before OLMo 2's cutoff, Regulation F and Regulation M-B after it. OLMo 3 7B's model card gives December 2024, so Regulation F is before its cutoff. |

## Edits

| Edit | Per team | What it is for |
| --- | ---: | --- |
| Move order shuffled (`move_order`) | 8 | Placebo |
| Pokémon order shuffled (`pokemon_order`) | 8 | Placebo. The main measures average over these orders |
| One fitting Pokémon swapped in (`swap_fits`) | 4 | A real set of a species common with this archetype: on at least 3 of its teams, at more than 1.5 times its rate on the other two archetypes' teams |
| One misfit swapped in (`swap_misfit`) | 4 | A real set of a species that no team of this archetype uses and at least 2 sets of the other two do (owner request, 2026-12-19) |

Both swaps replace the same slots, never the setter, and the swapped team stays legal. Gender is not a placebo: Showdown uses it.

## Measures

1. **Partner lift (primary).** Pokémon that fit an archetype against all other fully evolved Pokémon, on that archetype's teams minus on the other two archetypes' teams, in nats. Each Pokémon's usual score is removed first, so popularity cancels. Fit comes from the game, not from the model: Chlorophyll, Solar Power or Protosynthesis for Sun; Swift Swim, Rain Dish, Hydration or Dry Skin for Rain; base Speed of 60 or less for Trick Room.
2. **Distance between teams.** Jensen-Shannon divergence between teams of different archetypes minus between teams of the same one. Teams of one archetype often share Pokémon, so it is repeated on pairs that share none.
3. **Information.** Bits the archetype gives about the pick, against the same number with shuffled labels.
4. **Swaps.** How far a misfit moves the odds, and how far it lowers the team's partner lean, each minus a fitting swap.
5. **Human sixth.** How much the Pokémon the human really used rises above its usual score.
6. **Gaps (exploratory).** Teams without speed control against the rest, on Pokémon that learn Tailwind. Teams with at least three Pokémon weak to Ground, on Pokémon that resist or ignore Ground.

Intervals are 95%, from resampling teams within each archetype. P values come from shuffling the archetype labels. Five models times three formats gives 15 primary tests, so a p value counts only below 0.05 / 15 = 0.0033. Before against after the cutoff is read as a pattern across models, not tested: the formats also differ in rules and legal Pokémon.

Battles of the top picks follow in a second step and are not part of this run.

## Counts

| Format | Sun | Rain | Trick Room | No archetype | Prompts | Teams with fitting / misfit swaps |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| VGC 2022 Series 12 | 20 | 20 | 8 | 20 | 1,515 | Sun 20 / 20, Rain 20 / 20, Trick Room 2 / 8 |
| VGC 2024 Regulation F | 15 | 16 | 20 | 20 | 1,590 | Sun 15 / 15, Rain 16 / 16, Trick Room 14 / 20 |
| Champions Regulation M-B | 20 | 20 | 19 | 20 | 1,815 | Sun 20 / 20, Rain 20 / 20, Trick Room 19 / 19 |

Series 12 Trick Room has 8 teams, and only 2 of them have fitting swaps. No Trick Room swap result can be read in that format, and its partner lift will have a wide interval.

## Check of the report on planted scores

Fake scores on the final prompts, one seed, 2,000 shuffles (2026-12-19). The report finds a planted effect of 0.5 nats and calls nothing significant when none is planted.

| Format | Partner lift, nothing planted | Partner lift, 0.5 planted | Misfit minus fitting swap, 0.5 planted (half of it removed by a misfit) |
| --- | --- | --- | ---: |
| Series 12 | -0.02 (p 0.82) | 0.47 (p 0.0005) | -0.25 |
| Regulation F | -0.03 (p 0.97) | 0.49 (p 0.0005) | -0.25 |
| Regulation M-B | 0.00 (p 0.50) | 0.44 (p 0.0005) | -0.22 |

## Follow-up: Tailwind, Psychic Terrain, hyper offense, balance and no archetype

Owner request, 2026-12-19, written while the first run was being scored and before any of its scores were read. The first run's prompts, groups and 15 tests stay as they are. The follow-up is a second file of prompts per format (`build --more`), and its report joins both files.

| Group | Rule for a human team | Partners the sixth Pokémon should lean to |
| --- | --- | --- |
| Tailwind | Has the move, and none of Sun, Rain, Trick Room or Psychic Terrain. Many Sun and Rain teams carry it as support, so there it decides nothing | Base Speed of 80 or more |
| Psychic Terrain | A Psychic Surge Pokémon and the move Expanding Force. Trick Room may be a side plan | Learns Expanding Force and does not set the terrain |
| Hyper offense | None of the five plans, and a style score of 6 or more | Speed and best attack above the format's median, bulk below it |
| Balance | None of the five plans, a style score of 3 or less, and at least two attackers | Bulk (HP + Defense + Special Defense) above the median |
| No archetype | None of the above. It replaces the first run's looser group, which still held Tailwind teams | None |

**Style score** = attackers + frail Pokémon - Pokémon with a defensive tool. It follows the questions VGC Guide asks to tell playstyles apart (https://www.vgcguide.com/team-playstyle-and-pace). An attacker has three or more damaging moves. A frail Pokémon attacks and puts at most a quarter of its points into HP, Defense and Special Defense. Defensive tools are Intimidate, burns, screens, healing and moves that lower the opponent's attack. The guide's word for balance is "bulky offense".

**Check against labels people wrote.** The Regulation F sheet names 33 teams "Balance" and 4 "Offense" or "Hyper Offense"; 26 and 4 of them are legal with a full spread. The score calls 16 of the 26 balance and 3 hyper offense, and 2 of the 4 offense teams hyper offense and none balance. The cut-offs were chosen after seeing these teams, and 4 offense teams are very few, so the hyper offense label is the least certain one.

| Format | Tailwind | Psychic Terrain | Hyper offense | Balance | No archetype | Prompts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VGC 2022 Series 12 | 6 | 5 | 7 | 8 | 9 | 695 |
| VGC 2024 Regulation F | 20 | 13 | 20 | 20 | 20 | 2,128 |
| Champions Regulation M-B | 20 | 0 | 14 | 20 | 20 | 1,690 |

**Tests.** The five plans are compared with each other, and hyper offense with balance, since those two can't overlap. Each has one average partner lift per model and format: 2 x 15 = 30 tests, so a p value counts only below 0.05 / 30 = 0.0017. Each archetype is also compared with the teams that have none, as an interval without a test.

**Limits known before scoring.** Every Series 12 cell has fewer than 10 teams, and all linked Series 12 sheets are already downloaded. Regulation M-B has no Psychic Terrain team. The hyper offense teams have no Tailwind, which many hyper offense teams use. Swaps for the two playstyles draw on few species (59 of 80 balance misfits in Regulation M-B are Blaziken, and Series 12 balance has none), so they are exploratory.

**Check on planted scores** (one seed, 1,000 shuffles): with 0.5 nats planted, the average lift is 0.47 to 0.64 with p at most 0.002. With nothing planted it is -0.02 to 0.02, and no p value is below 0.0017.

## Deviations

- Planned 20 teams per archetype. Fewer qualify in some cells, after downloading every Regulation F sheet with a spread: see Counts above.
- The first build called any team with Trick Room and two naturally slow Pokémon a Trick Room team, and compared raw counts to find fitting swaps. Reading the teams showed both were wrong. Fixed before any prompt was scored.
- The limit on the packed-versus-plain check went from 0.25 to 0.5 nats during scoring, before any score was read by archetype. OLMo 2 1B failed it on Series 12 with a gap of 0.29 on Sinistea-Antique, a name at -35 nats. The cause is bfloat16 rounding, not the packed pass. On the same prompt and padding, packed and plain agree within 0.0001 nats in float32, while bfloat16 moves either one by up to 0.23. For names above -20 nats it moves the packed pass by up to 0.15, and the whole distribution by 0.0002 bits. Measured on one prompt and one model; numbers in `~/vgc-data/archetype_flip_706/smoke/precision/precision.npz`.
- Because of that rounding, shifts near 0.0002 bits can't be told from zero. The move-order placebo, 0.001 to 0.002 bits in the earlier run (#708, also bfloat16), sits close to it, so part of it may be rounding. Another team moves the odds by 0.11 to 0.14.
- The posted scores ran OLMo's layers in bfloat16 and the last matrix product in float32. The contract row "bfloat16" left that out. The scorer now uses bfloat16 for that product too (owner decision 2026-12-19). On 192 Regulation F prompts with OLMo 2 7B, the change moves the odds by 0.000004 bits on average, no name's share by more than 0.0004, and no top pick; scoring takes 26% less time. Only this model and format were compared. Scores: `~/vgc-data/archetype_flip_706/smoke/bench_half/half.npz`.
- **Code review audit (2026-12-22):** the original filename filter skipped pinned held-out filenames but missed two duplicate-identity Regulation M-B Sun files (`MB185` = `MB355`, `MB575` = `MB574`); neither was selected as an original team, though `MB575` supplied 5 saved swap prompts. `olmo_archetype_706.py` now filters via `heldout.is_heldout_file()`, pairs fitting and misfit swaps strictly on `(team, rep, replaced species)`, uses consistent archetype weighting for `between_teams`, and counts strictly upper-triangle pairs for `same_pairs_no_shared`. Saved prompt files from the earlier run were not rescored.

## Results (2026-12-19)

Reports: `~/vgc-data/archetype_flip_706/results` (first run) and `results_all` (with the follow-up). Audits: `audit_names.json`, `audit_human_rank.json` and the scripts beside them. Figures: `artifacts/archetype-flip-706/findings.py`.

- Planned, first run: partner lift passes p < 0.0033 in 12 of 15 model and format pairs. It fails for OLMo 2 1B in Series 12, and for OLMo 2 7B and OLMo 3 7B in Regulation M-B.
- Planned, follow-up: the five plans pass p < 0.0017 in 8 of 15 pairs, hyper offense against balance in 1 of 15.
- Different archetypes differ more than the same archetype in all 15 pairs (p = 0.001). Between teams that share no Pokémon, that gap has p < 0.05 in 5 of 5 Series 12 pairs and 2 of 10 pairs in the newer formats.
- A misfit lowers the lean more than a fitting swap in 3 of 15 pairs and raises it in 4.
- The human's real sixth Pokémon gets no lift in any pair.
- Exploratory: the Regulation F Sun lift is carried by Protosynthesis Pokémon (0.7 to 3.8 nats), and Quark Drive Pokémon, which gain nothing from sun, rise too (0.2 to 2.5). All 15 Sun teams already show a Protosynthesis Pokémon, against 3 of 16 Rain teams and 12 of 20 Trick Room teams.
- Exploratory: on the same Regulation F teams, OLMo 3 7B ranks the human's pick 20.9 points higher than OLMo 2 7B [16.2, 25.9]. The gap is 7.0 [0.7, 13.5] in Series 12 and 2.4 [-0.5, 5.3] in Regulation M-B.

Not run: battles.
