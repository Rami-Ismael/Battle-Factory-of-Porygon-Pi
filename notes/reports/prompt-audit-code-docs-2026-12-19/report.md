# Prompt audit of `code/docs`, 2026-12-19

**Assumptions**

- **Scope:** `code/docs`, 148 Markdown files. A signal scan covered all of them. The files that give an agent instructions, specs or run commands were read more closely, some only in part. The 46 HTML figures, 5 JSON files and 2 images were not audited, because agents are not told to read them as instructions.
- **Target model:** Claude Opus 5.5, the model that ran the audit. Coding agents read these files.
- **Other providers:** some documents quote prompts for Ling, Qwen, Inkling and GPT-6. They are records of runs, so no change is proposed.
- **History:** git dates most files to one import commit (2026-11-27), so the age of a line comes from the dates written in the file.
- **Applied 2026-12-19**, after the owner approved it. `proposed.patch`, beside this report, holds the edits as proposed.

**Main findings.** The old-model habits this audit looks for, such as shouted rules and "think step by step", are almost absent. The problem is documents that still present finished or dropped work as current. The most misleading are the DiBO guide, which names the wrong current search code, and the Jev spec, which still tells an agent to build it.

| Group | Findings | In the patch |
| --- | ---: | ---: |
| 1. Dated prompt text | 0 | 0 |
| 2. Brittle instruction files | 16 | 12 |
| 3. Tool descriptions | not applicable | |
| 4. Request settings | not applicable | |

This audit did not run your code or prompts, so it has not measured what any change does on your project. Test each change before you rely on it.

## High confidence: the repository contradicts the text

| Location | Evidence | Pattern | Why it is out of date | Action |
| --- | --- | --- | --- | --- |
| `jev-baseline-spec.md:3` | `labels: [ready-for-agent]` | Stale fact | `jev-measurements.md` holds the results | rewrite: `status: done` |
| `dibo-v3.md:3` | "The current implementation is `src/dibo_v3.py`" | Stale fact | `code/src/search.py` imports `dibo_v4` | add a superseded header |
| `checkpoint-selection-illegal-share-spec.md:22`, `:78` | "`#572` will add the WSD schedule" | Stale fact | #572 closed on 2026-12-07, and `net84_bpe_train.py` has no such schedule | rewrite both lines |
| `checkpoint-selection-illegal-share-spec.md:138-147` | "tie-broken by `errors_per_team`, then `val_loss`"; "ready for the `#572` … run" | Conflict; history | The spec's own rule breaks ties by `unreadable_share` first. The rest is a change log | remove both sections |
| `full-grid-recovery.md:3`, `:14` | "Run this … after a restart" | Stale fact | The `code/results` folders it resumes are in no worktree and not in `~/vgc-data` | add a superseded header |
| `workflow-verifier-header.md:41`, `:75`, `:79` | "6 slots x 8 categorical fields"; "~48 categorical columns" | Stale fact | `AGENTS.md` moved the project to a 50,280-token text tokenizer on 2026-12-05 | rewrite |
| `cem-v3-loop.md:1`, `cem-dbbo.md:1` | Loop instructions with no retired mark | Conflict | `notes/GLOSSARY-retired.md` records that the Cross-Entropy Method was dropped on 2026-11-30 | add a superseded header to each |
| `looped-84-fields.md:3` | Plan for new 84-field trainings | Conflict | `AGENTS.md` closed new runs on that model on 2026-12-05 | add a superseded header |

## Medium confidence

| Location | Evidence | Pattern | Why it is out of date | Action |
| --- | --- | --- | --- | --- |
| `diffusion-baseline-protocol.md:3` | "Selected baseline: ask … 0.5" for the F1 and G2 mixture | Conflict | Those models use the closed bespoke tokenizer | add a superseded header |
| `meta-v3-upgrade.md:14` | "Wait for the existing v2 generation lock to release" | History narrative | A handoff between two October runs | add a superseded header |
| `generation-memory-spec.md:68` | "Changes this makes to the issues" | History narrative | A change log for closed tickets | remove the section |
| `colab-gpu-memory.md:5`, `:9` | "never leaving half the GPU idle at conservative defaults like ~54%" | History narrative | The rule is the 80% target; the old figure adds nothing | rewrite |

## Flagged, not in the patch

| Location | What to decide or check |
| --- | --- |
| `code/README.md:10` and `code/src/search.py:1`, outside this scope | Both called DiBO the current team search. The owner said on 2026-12-19 that it is not, so both now say so, and all four DiBO documents carry a superseded header. |
| `sparrow-port.md:3` | "nothing below has been run", and its results section is empty. Is the plan dropped? |
| 26 documents whose commands use `/tmp/vgc-pilot` | A restart clears `/tmp`. The same runtime is kept in `~/.local/share/vgc-pilot-runtime`. Absolute paths were not checked one by one. |
| `diversity-metrics.md`, `llm-baseline-pilot-results.md`, `reverse-score-diversity-results.md`, `smoothness-experiment.md` | 19 links point into `../results`, which the repository does not keep. Some of the files are in `~/vgc-data/results`; the two smoothness reports checked are not. |

## Checked and left alone

- Win rates measured with the behaviour-cloning policy, because they are dated results.
- Prohibitions that carry a reason, and the refusal rule in `workflow-verifier-header.md`. No file in the repository refers to that header.
- `mdlm-objective-agent-errors.md:43` ("Not yet fixed") is still true. `net84_bpe_train.py` still shares one random offset per batch and still lets the loss predict `[MASK]`. That is an open code bug, not stale text.
