# Keeping a project's written knowledge from rotting: what people do, and what the evidence supports

Read 2026-12-19 from primary sources. The chat window filling up is a separate problem, covered in [the context rot note](claude-code-context-rot-research.md).

**Knowledge rot** means saved files going stale, contradictory, duplicated or bloated. An **instruction file** is one an agent loads at the start, such as AGENTS.md or CLAUDE.md. A **decision record** is a short file stating one decision and why.

## Answer

- Fix or delete the old text in the same change that reverses the decision. In controlled tests, agents followed stale instructions most of the time, and no agent repaired the file.
- Let scripts catch what scripts can: missing paths, broken links, retired names. Use an AI audit as a second pass, since one pass found about half the stale statements in the one study that measured it.
- Stale text is a better-supported problem than long text. Two studies found no significant effect from file length.
- An unopened file is worth reviewing, but that alone doesn't make it wrong.

```mermaid
flowchart LR
  A[Decision reverses] --> B[Search for the old name]
  B --> C[Rewrite or delete every hit]
  C --> D[Script checks paths, links, names]
  D --> E[Monthly AI audit, you approve]
  E --> C
```

## Practices

**Measured** means a study tested it. **Vendor** means the tool's maker recommends it without numbers. **Anecdote** means one person or team reports it.

| Practice | Who, first-hand | What it fixes | Strength |
| --- | --- | --- | --- |
| Correct or delete the stale line | [NC State study](https://arxiv.org/abs/2611.09802) (Nov 2026) | Agents repeating a dead procedure | Measured, small |
| Scripts check that docs are current and cross-linked; a recurring agent opens fix-up pull requests | [OpenAI, Ryan Lopopolo](https://openai.com/index/harness-engineering/) (Feb 2026) | Stale docs nobody notices | Anecdote |
| Short instruction file that points to detail | [OpenAI](https://openai.com/index/harness-engineering/), about 100 lines; [vLLM](https://docs.vllm.ai/en/latest/contributing/editing-agent-instructions/), under 200 | Bloat | Vendor, anecdote |
| Delete a replaced decision record; the new one names the old approach | [Matt Pocock](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/ADR-FORMAT.md) (Nov 2026) | Agents reasoning from old decisions | Anecdote |
| Delete shipped design docs | [Meridian Labs](https://github.com/meridianlabs-ai/ts-mono/pull/775) (Oct 2026), about 9,400 lines | Old plans read as current instructions | Anecdote |
| Read-only memory check, then move old files to a dated folder | [Richard Baxter](https://houtini.com/articles/claude-code-memory/) (Sep 2026) | Broken links, dead paths, old notes | Anecdote |
| Record why each rule was added | [Instruction growth study](https://arxiv.org/abs/2608.11095) (Aug 2026) | Rules nobody dares remove | Measured, mostly simulated |

## What the official tools do

| Tool | What it does | Gap |
| --- | --- | --- |
| [`/doctor prompt-audit`](https://code.claude.com/docs/en/memory#audit-your-instruction-files) | Finds missing files and commands, contradictions, and advice for older models. Changes nothing until you approve | Its default list omits memory, glossaries, `docs/` and `.agents/`; pass it a path |
| [`/skill-doctor`](https://code.claude.com/docs/en/skills#find-unused-skills) | Shows each skill's cost and flags unused ones | Use, not accuracy |
| [Auto memory](https://code.claude.com/docs/en/memory), opened with `/memory` | Loads the first 200 lines or 25 KB of MEMORY.md and records when a memory file was last written | Files stay until you or Claude deletes them |
| [Dreams](https://platform.claude.com/docs/en/managed-agents/dreams) | Merges duplicates and replaces stale entries in a new copy of a memory store | Research preview for Claude Managed Agents, not Claude Code |
| [AGENTS.md format](https://agents.md) | Calls the file "living documentation"; the closest file wins a conflict. Codex advises keeping it [short and accurate](https://learn.chatgpt.com/guides/best-practices) | No way to mark a rule as expired |

## Evidence

**Agents follow stale text.** In [732 Claude Code runs](https://arxiv.org/abs/2611.09802) with Haiku 5.5 and Sonnet 5.5, agents took the stale route in 78 of 80 runs with an old test command, 55 of 80 with an old procedure, and 0 of 84 with an old file location. They still fixed nearly every bug, so the waste was easy to miss. Limits: three stale lines, small tasks.

**Noticing is not enough.** In [320 runs on small synthetic projects](https://arxiv.org/abs/2610.30571), 90.1% of choices followed a stale file over the code. Claude Code named the conflict in 79 of 80 runs and followed the file anyway. One added sentence, telling the agent to follow existing code and report each mismatch, raised code-following from 4.2% to 91.4%.

**Old beside new is risky.** With [two small open models](https://arxiv.org/abs/2610.36308), putting an outdated fact beside the current one cut accuracy from 100% to 44.6% and 87.8%, even though the prompt said the newer fact wins. The vault's `Personal Project/CLAUDE.md` has this shape: it explains the dropped species-subset plan, then says it was superseded on 2026-08-18.

**Scripts and AI audits catch different things.** In [one developer's six-week log](https://arxiv.org/abs/2610.32578), stale docs were the largest failure class, 48 of 118. One AI audit pass found about half of 47 known stale statements, and at least 93% of its findings were correct. The author studied one system, their own.

**Length matters less than expected.** [1,650 Claude Code sessions](https://arxiv.org/abs/2605.10039) found no detectable effect from 25 to 500 lines, or from a contradicting second file, on following one trivial rule. [An ETH Zurich study](https://arxiv.org/abs/2602.11988) found context files raised cost by over 20% on average without significantly improving success.

## Where they disagree

| Question | One side | Other side | For this project |
| --- | --- | --- | --- |
| Delete or archive? | Pocock: [delete, "Git keeps it"](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/ADR-FORMAT.md) | [Michael Nygard](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions) (2011): keep it, marked superseded. Baxter: ["Retire, don't delete"](https://houtini.com/articles/claude-code-memory/) | Delete what git tracks. Move memory files, which git doesn't track, to a dated folder |
| One file or many? | [Cline's memory bank](https://docs.cline.bot/features/memory-bank) reads every file at each task | OpenAI: a short index into `docs/` | Short index |
| Glossary always loaded? | I found no test of either | Pocock's docs relay the objection that it [helps people align more than it helps the agent](https://github.com/mattpocock/skills/blob/main/docs/engineering/domain-modeling.md) | On demand |
| Automatic pruning? | OpenAI's agent opens pull requests | Pocock: an unreviewed agent-written glossary is ["worse than none"](https://github.com/mattpocock/skills/blob/main/docs/engineering/domain-modeling.md) | Automate finding, approve edits yourself |

## What to adopt

1. **Replace in the same change.** Search for the old name, then rewrite or delete each hit. Keep one line on why the old approach was dropped.
2. **Extend the checks you have.** Add one script beside `tools/check_frontmatter.py` in pre-commit, for links and paths. Your banned-terms hook already blocks retired wording in new Markdown, but it skips memory files and doesn't scan old ones. Run the same list over existing files.
3. **Delete finished plans and design docs.** First search for links to them, as [archboard did](https://github.com/miklschmidt/archboard/pull/47).
4. **Audit monthly and after a model upgrade.** Run `/doctor prompt-audit` on one path at a time, then `/skill-doctor`.
5. **Keep one copy of each skill.** Claude Code [supports a symlinked skill folder](https://code.claude.com/docs/en/skills), a folder that points to the real one.

A trial path check shows why item 2 needs care. It flagged 113 of 553 paths in `code/docs`, and git had never tracked any of them; 80 were results files. Flag only paths git once tracked and has since lost. That rule finds none in `code/docs` today and one in memory, which suggests retired decisions are the bigger risk here. A link check needs the same care: 19 memory links have no matching memory file, but all are examples inside code spans or names of vault notes.

| File type | Update when | Check that catches rot | Who runs it | Remove when |
| --- | --- | --- | --- | --- |
| Glossary | A term or its meaning changes | Retired-name scan; look for results and dates inside definitions | Pre-commit; you, monthly | The term is no longer used |
| Memory index and files | A saved fact changes | Link and path check; review files unchanged for 60 days | Session-start hook, silent when clean | Wrong or closed: move to a dated folder |
| AGENTS.md, CLAUDE.md | A rule reverses | Path check; `/doctor prompt-audit` | Pre-commit; you, monthly | The rule is replaced, or a script enforces it |
| Decision records | The decision is replaced | Search for links to the old record | The agent making the change | The replacement is written |
| Design docs | The design changes before shipping | List those unopened for 30 days | You, monthly | Shipped or dropped, and nothing links to it |
| Research notes | A finding is corrected | Read date at the top; link check | The agent citing it | Replaced by a newer note |
| Skills | The workflow changes | Compare the two folders; `/skill-doctor` | Pre-commit; you, monthly | Unused and not needed |
| Plans | A step finishes or changes | Open checkboxes in finished work | The agent closing the work | The work ships or is dropped |
| Issue bodies | A decision changes | Search open issues for the old name | The agent making the change | Never; close the issue |

Nine skills have separate copies in `.agents/skills` and `.claude/skills`; the other 35 are already symlinks. All nine pairs differ, so start there.

The "follow the code" sentence needs changing here, because your decisions often come before the code. An untested version: "For how the code works, trust the code. For what we decided, trust the newest dated decision. Report every mismatch."

## What I could not verify

- A "dream" command inside Claude Code. It is absent from the [changelog](https://github.com/anthropics/claude-code/blob/main/CHANGELOG.md) and the docs pages I read.
- Any measured effect of OpenAI's recurring doc agent, or of a glossary on agent performance.
- A first-hand account from someone who gave up on a memory bank.
- Whether these results hold for a long research project whose decisions reverse often. I found no such study.
- The 60-day, 30-day and monthly intervals. They are my starting points.
