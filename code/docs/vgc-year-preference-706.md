# Does naming a VGC year change the Pokémon a base model picks? (#706 follow-up)

**Question.** Does a base model know which Pokémon belong to which VGC year, and is that knowledge stronger for years its training text talks about more?

Owner request, 2026-12-19: "We need to measure the model desire to choice pokemon base on the regulation within the model datasets, I was wondering why don't test olmo 3 as well . And Qwen model". Written before any prompt of this run was scored.

**Why by year.** The first test treated Series 12 as "before the cutoff" because of its date. Exact counts in OLMo 2's training text show the year is barely there: "VGC 2022" appears 6 times, against 1,701 for "VGC 2017". A format can be older than the cutoff and still be almost absent from the text.

## Contract

| Row | Value |
| --- | --- |
| Claim | Naming a year in the title raises the Pokémon players used most that year over those of other years, on the same five Pokémon. Refuted for a model when the match score's permutation p is above 0.05 / 7 = 0.007. The second claim, that the lift grows with the count of the year in the training text, is exploratory: 13 years, two corpora. |
| Shown to the model | One title line, then five Showdown sets from a human team. Only the title changes. |
| Titles | "VGC 2014" to "VGC 2026", one with no year, "VGC 2020 Series 6", and the three full titles of the first test. 18 in all. |
| Teams | 24 human teams from the first test, 8 each from Series 12, Regulation F and Regulation M-B, drawn with seed 706. Held-out Regulation M-B teams were already excluded. |
| Read from the model | Exact probability of 1,045 names covering 965 Pokémon, followed by ` @` or ` (`. Formes are summed into their species. Nothing is sampled. |
| Year's Pokémon | The 30 most used in that year's Smogon table, players rated 1760 or more. One month and format per year, listed in `YEARS` in the script. |
| Models | Base checkpoints, bfloat16, vLLM: OLMo 2 1B, 7B, 13B, 32B; OLMo 3 7B, 32B; Qwen3.5 9B. |
| Training text | Exact counts from `olmo-2-0325-32b` and `olmo-3-0625-32b-instruct` (Infini-gram, free). The OLMo 3 index also holds the instruct data. Qwen's training text is not public, so it gets no counts. |

OLMo 3 32B and Qwen3.5 9B were not in the first test, so they also score its human teams under their own titles.

## Measures

1. **Match score (primary, one test per model).** For each title year and usage year, the rise in log odds of that usage year's top 30 over the other years' top 30, against the average title. The score is the mean where the two years agree minus the mean where they differ, in nats. P from shuffling which title goes with which year; 95% interval from resampling teams.
2. **Lift per year**, and its rank correlation with how often "VGC <year>" appears in the training text.
3. **Which year the model's taste resembles.** Rank correlation between its odds with no year in the title and each year's usage.

## Model card checks

- `Qwen/Qwen3.5-9B-Base`: a base model for "in-context learning experiments", no begin token, no sampling settings, no chat template needed. The main run adds no begin token. Its card states no training cutoff; the repository dates from 2026-02-26, before Pokémon Champions Regulation M-B.
- Qwen3.5 27B, the other size on the map, has no base checkpoint, so it can't be compared fairly here.
- `allenai/Olmo-3-1125-32B`: cutoff December 2024 on its card. Prompts start with `<|endoftext|>`, as in the first test.

## Limits known before scoring

- The teams come from 2022, 2024 and 2026, so the sets themselves hint at a year that the title contradicts.
- Neighboring years share many Pokémon, which lowers the score.
- "VGC 2026" also covers a Scarlet and Violet format; the table used is Regulation M-B.

## Check on planted scores

Same prompts, one seed: with 0.5 nats planted the match score is 0.455 (p 0.0001), with nothing planted 0.000 (p 0.44).

## Smoke tests and changes before the full run

- First smoke test, 23 prompts, read by eye: OLMo 2 1B and Qwen3.5 9B both write Showdown sets after the prompt, and ` @` and ` (` are single tokens for both. One team's title-year scores were seen for each.
- The full run was started and stopped within minutes, with no score saved (owner: "just stop until when we can get the latest code"). It now uses the shared vLLM file with sha256 `d2f38e78`, which reuses Qwen3.5's shared text and leaves the memory share to vLLM.
- "VGC 2020 Series 6" was added then, because the owner picked it as the format OLMo 2 saw. It is read as a full title, not as part of the match score.
- The full run moved from Modal to Google Colab on 2026-12-19 (owner: "no need to waste money on modal ... use google colab instead to wait patiently"). Only OLMo 2 1B had finished, and its scores are kept. The other six models' partial scores could not be copied off Modal, so they start again from the first prompt with the same prompts and the same vLLM file. No scores from those six had been read. `code/scripts/run_on_colab.py` runs them one after another and copies each result to the laptop every five minutes. The two 32B models have their own queue, which asks for a card with 80 GB.
- Qwen3.5 9B was slow on Colab's 40 GB card: 13 to 18 s per prompt, against 3.6 on the 80 GB card. vLLM ran up to 225 requests at once, they filled the memory for stored prompts, and the shared prompt was pushed out and read again. From prompt 154 on it runs with at most 100 requests at once, 85% of GPU memory, 4,096 tokens per step, stored prompts cleared between batches, and the newer vLLM file (sha256 `cdd65da2`, which turns on ReplaySSM for Qwen). Speed is now 4.6 s per prompt. The newer file was checked by rescoring the first 17 prompts: same top Pokémon on 17 of 17, median gap 0.006 nats, largest 0.37, in line with the earlier check (largest 0.42).
- Colab allows this account one GPU session at a time, so the 32B models start after Qwen ends. They use the newest vLLM file (sha256 `da72425c`, PR 778); its changes since `cdd65da2` do not touch the scoring call used here.
- After 12 hours of `Service Unavailable` on Colab 80 GB GPUs, OLMo 2 32B and OLMo 3 32B moved back to Modal A100-80GB on 2026-12-20 with PR #782's Triton trie scorer in `code/src/vllm_inference.py`. OLMo 2 32B finished all 432 prompts in 9 min 46 sec (~$0.41) and OLMo 3 32B finished all 814 prompts in 12 min 56 sec (~$0.54).

## Results (2026-12-21, all 7 models complete)

Reports: `~/vgc-data/regulation_preference_706/report_7models.json`, `legality_2014_2019_7models.json`, `legal_2014_2026.json`, `idea2_full_ladder.json`, and `regmb_variety_7models.json`.

- **Primary year-match test (p < 0.007 cutoff for 7 models, 100,000 shared permutations):** 6 of 7 models pass. OLMo 3 32B leads at **+0.273** `[0.179, 0.358]` (p < 0.0001; +0.79 in 2023, +0.71 in 2024, 0.00 on unseen 2026), followed by Qwen3.5 9B base at **+0.139** `[0.089, 0.184]` (p < 0.0001), OLMo 3 7B at **+0.076** `[0.047, 0.105]` (p = 0.0003), OLMo 2 7B at **+0.067** `[0.048, 0.083]` (p = 0.0003), OLMo 2 13B at **+0.054** `[0.041, 0.068]` (p = 0.0036), and OLMo 2 1B at **+0.023** `[0.019, 0.026]` (p = 0.0036). OLMo 2 32B reaches **+0.078** `[0.052, 0.105]` with strong 2014 to 2022 lift, but drops negative on unseen 2023 (-0.13), 2024 (-0.06), and 2026 (-0.09), landing just above the permutation cutoff at **p = 0.0074**.
- **Total Variation Distance (TVD) scales within both OLMo families:** mean TVD across all 78 year pairs climbs from 2.87% (OLMo 2 1B) to 5.03% (7B), 7.04% (13B), and 8.58% (32B; max 15.60%), and from 5.74% (OLMo 3 7B) to 12.59% (OLMo 3 32B; max 24.16%). Qwen3.5 9B sits at 7.41% mean (max 12.35%).
- **Gen 9 visibility requires both data and scale:** across 23 Gen 9 VGC staples (>=10% usage in 2023 to 2026, 0% before), all four OLMo 2 models leave 23 of 23 below 0.01% (0.00% combined). On the same OLMo 3 corpus, 7B leaves 10 of 23 below 0.01% (1.02% combined), while 32B drops that to 2 of 23 (10.62% combined under VGC 2024). Qwen3.5 9B leaves 0 of 23 invisible (9.76% combined).
- **Exploratory legality check (Showdown `TeamValidator`, 2014 to 2026):** models track monotonic generation release dates (+0.801 nats for Gen 8 on OLMo 2 32B; +0.921 for Gen 9 on OLMo 3 32B; +0.604 on Qwen3.5 9B) but fail alternating ruleset bans across all 7 models (restricted switch across 2016/2019/2022/2025 sits between -0.031 and +0.020; Regional-Dex bans in 2014/2017 are negative in 7 of 7; under VGC 2017 every model leaks 55% to 68% of sixth-slot mass onto banned species).
- **Exploratory keyword ladder (125 prominent species, OLMo 2 and OLMo 3):** raw mention correlation falls with scale (all 959: 0.810 to 0.534 in OLMo 2, 0.521 to 0.170 in OLMo 3) while `EVs:` rises and overtakes raw mentions at 32B. Controlling for both raw mentions and species token count on OLMo 3 32B, partial correlation climbs cleanly from `Nature` (+0.022) and `Pokemon/Pokémon` (+0.191) to `VGC` (+0.304), `Ability:` (+0.477), `EVs:` (+0.545), and exact `"{species} @"` (+0.681).
- **Regulation M-B #1-pick variety (146 human teams):** effective number of #1 species (exponential of Shannon entropy, where 1.0 means one Pokémon wins every team and $K$ means an even split across $K$ Pokémon) scales 5.4x inside OLMo 2 (1.81 at 1B, 3.87 at 7B, 6.19 at 13B, 9.75 at 32B; Berger-Parker dominance, the share won by the single most frequent pick, drops from 0.849 to 0.274), whereas OLMo 3 drops from 5.29 (7B) to 1.62 at 32B (Berger-Parker 0.897, Dragapult on 131 of 146 teams). Qwen3.5 9B reaches 8.05 (Berger-Parker 0.295).
