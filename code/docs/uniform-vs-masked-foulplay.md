# Uniform against Masked without tables: more elite line-ups, or stronger ones? (pre-registration, 2026-12-03)

Written before the Masked teams below were drawn or battled. Ticket: [#432](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/432), item 7. The two ask grids also count towards [#279](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/279).

**Question.** Uniform and Masked are the same network trained on the same teams with two kinds of noise. Uniform replaces a field with a random real value. Masked replaces it with `[MASK]`. Given the same number of legal teams, does Uniform find more line-ups that win at least half their Foul Play battles, and are its line-ups stronger?

**Why again.** The re-battle posted on #432 on 2026-12-01 and 2026-12-02 used **Masked, full filter**, which was trained and sampled with the legal Pokémon construction tables. The owner had dropped that control on 2026-11-30, because a model trained with the tables never learns the rules, and #432 was missed when the other tickets changed. Its counts (117 against 47 at guidance 2, 154 against 69 at guidance 8) compare Uniform with the retired control.

## Arms

Both: 84-field network, 214,055 labelled training teams, 80 epochs, the shared `5e-4 → 5e-5` learning-rate recipe, 84 sampling passes, training seed 0. No legal Pokémon construction tables in training or sampling; Showdown's validator checks finished teams. Stat Alignment is repaired to match the moves, in both.

| Reader name | Grid ID | State |
| --- | --- | --- |
| **Masked** (control), guidance 2 and 8 | `masked_tablefree_gidd_lr_tables_off`, `…_g8` | To sample and battle |
| **Uniform**, guidance 2 and 8 | `udlm_loglinear_gidd_lr_k84`, `…_g8` | Stored; its Foul Play battles are reused |

## Contract

| Row | Value |
| --- | --- |
| Fields | All 84 are generated. The repair then replaces Stat Alignment in both arms |
| Checkpoint | `stat84_shuffled_noise_linear_filtered_lr5e4_min5e5_no_table_loss_es3_cap80.pt`, SHA-256 `bb59981f…`, epoch 80 |
| Teams | 23 asks × 3 sampling seeds × 64 legal teams = 4,416 per grid, at most 20,000 tries per cell, the cap Uniform had. A cell that hits the cap keeps what it has |
| Sampling seeds | Masked gets fresh seed bases from its grid names. Uniform's stored grids used base 7300, which replays some training teams, so novelty is reported and not judged |
| First scorer | One battle against each of the 49 distinct top-50 meta teams, behaviour cloning on both sides, slots shuffled |
| Candidates | For each line-up with a team at or above 0.531 there, its best-scoring team |
| Final scorer | Foul Play deterministic argmax on both sides (policy 10, 30,000 iterations), 4 fresh battles against each of the same 49 teams, slots shuffled, in a private database. A line-up **holds** at 0.500 or more |
| Code | `ask_grid84.py`, `line_up_yield.py`, and `uniform_foulplay_deep432.py` with `FP432_CONTROL=tablefree` |
| Compute | Laptop only, no paid compute. About 6 hours of sampling and behaviour-cloning battles, then about 45 seconds per re-battled line-up: roughly 15 hours in all |

## Rules, fixed before the run

Each guidance is judged alone, and both are reported.

- **More:** Uniform's count of held line-ups divided by Masked's has a 95% interval above 1, and Uniform is ahead in all three sampling seeds. The interval is on the log scale with standard error √(1/a + 1/b).
- **Stronger:** Uniform's mean Foul Play win rate over its re-battled line-ups minus Masked's has a 95% interval above 0 (bootstrap over line-ups), and the gap is at least 0.026. That is the largest pooled win-rate gap measured between two trainings of one recipe (`masking-rate-rows.md`, behaviour cloning, 21 epochs). A smaller gap with its interval above 0 is "ahead, within training luck".
- Anything else is "not shown", and a Masked lead under the same rules is reported as one.

## Predictions

1. **Guidance 2: more, yes.** At guidance 1 under behaviour cloning, Uniform had 427 line-ups at 0.531 and Masked 295, a ratio of 1.4. I expect 1.2 to 1.9 for held line-ups.
2. **Guidance 2: stronger, not shown.** The two models' mean win rates at guidance 1 were 0.411 and 0.409. I expect a gap between −0.015 and +0.015.
3. **Guidance 8: closer than at guidance 2.** Masked without tables is legal on about 5% of tries there, and its legal teams held as many distinct line-ups as Uniform's in the battle-free draw of 2026-11-28 (2,207 each, at their own pool sizes). I expect a count ratio between 0.8 and 1.5.
4. **Guidance 8 cells at ask 1/24 hit the cap.** They kept 5 or 6 of 64 teams on 2026-11-28. They hold no elite teams, so this should not move the result.

## What this cannot show

There is one training seed per model, so a gap can belong to the checkpoint and not to the noise. Behaviour cloning picks the candidates, and its ranking barely agrees with Foul Play's among elite line-ups (correlation 0.19 to 0.25), so both models may hold strong line-ups that were never re-battled. Foul Play and these 49 teams are not human opponents.

## Preflight

| Probe | Result |
| --- | --- |
| Old result reproduces | `FP432_CONTROL=full_filter` gives the stored 2026-12-02 summary exactly |
| Figures and comment | Dry run on the retired grids under the new names, in a scratch folder |
| Round trip, read teams, separation, copies, condition | Run by the queue before each grid (`ask_grid84.py preflight`) |
| Foul Play engine | Same binary as the stored Uniform battles; `line_up_yield.py` refuses any policy other than #447's policy 10. Its controls passed on 2026-11-30 |
| Smoke | 4 teams sampled, battled and re-battled in private folders by the queue's first step |

## Deviations

None yet.

## Results

Pending.
