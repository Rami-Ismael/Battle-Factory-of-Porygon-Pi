# Context rot in Claude Code: what people do about it, and what the evidence supports

Read 2026-12-19 from primary sources. Local Claude Code is 2.1.353, the newest version in the [changelog](https://github.com/anthropics/claude-code/blob/main/CHANGELOG.md) that day.

**Context rot** means a model's output gets worse as its context window fills, well before the window is full. **Compaction** replaces the conversation with a summary so the session can continue. A **subagent** is a helper with its own context window that returns only a report.

## Answer

- Rot is real on current Claude models, but newer models degrade less. No source gives one token count where it starts. Anthropic's Thariq Shihipar put it at about [300K to 400K tokens, "highly dependent on the task"](https://x.com/trq212/status/2044548257058328723) (April 2026).
- The practice that recurs most across these sources is one task per session, with the state written to a file before `/clear`.
- Compaction is the weak point. It usually keeps the current state and loses exact commands, errors and numbers.
- For this setup, start with two changes: decide what to do with the session at the end of each phase, at about 150K to 200K tokens, and tell Claude to search the old transcript after a compaction. Leave auto-compact on as the backstop.

## Practices

Strength: **measured** means a controlled comparison exists. **Vendor** means Anthropic recommends it without published numbers. **Anecdote** means one person or team reports it.

| Practice | Who, first-hand | What it fixes | Strength |
| --- | --- | --- | --- |
| New task, new session | [Anthropic](https://claude.com/blog/using-claude-code-session-management-and-1m-context) (Apr 2026); [Matt Pocock](https://github.com/mattpocock/skills/blob/main/skills/engineering/ask-matt/SKILL.md) clears between tickets | Old work distracting from new work | Vendor, anecdote |
| Write plan and progress to a file, `/clear`, read it back | [Shrivu Shankar](https://blog.sshh.io/p/how-i-use-every-claude-code-feature) (Nov 2025); [Anthropic's long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) (Nov 2025) use a progress file plus git history | Summaries that drop what mattered | Anecdote, vendor |
| Research, plan, implement, keeping context 40% to 60% full | [Dex Horthy, HumanLayer](https://github.com/humanlayer/advanced-context-engineering-for-coding-agents/blob/main/ace-fca.md) | Search noise reaching the coding phase | Anecdote |
| Stay under a token budget | Pocock: [about 150K](https://github.com/mattpocock/skills/blob/main/skills/engineering/ask-matt/PHASE-BOUNDARIES.md). Horthy: [about 75K](https://www.humanlayer.dev/blog/context-efficient-backpressure) (Dec 2025) | Working in the degraded range | Anecdote; the numbers disagree |
| Rewind after a failed attempt instead of correcting it | [Anthropic](https://claude.com/blog/using-claude-code-session-management-and-1m-context) | Failed attempts staying in context | Vendor; [related measurement](https://arxiv.org/abs/2606.29718) on search agents |
| Subagents for noisy reading | [HumanLayer](https://www.humanlayer.dev/blog/skill-issue-harness-engineering-for-coding-agents) (Mar 2026) calls them a "context firewall"; [Simon Willison](https://simonwillison.net/guides/agentic-engineering-patterns/subagents/) | Search and log output filling the main session | Measured on search tasks, not on coding |
| Fresh context for every loop, one item per loop | [Geoffrey Huntley's Ralph loop](https://ghuntley.com/ralph/) (Jul 2025); [GSD Core](https://github.com/open-gsd/gsd-core) gives each executor a clean 200K window | Build-up over long unattended runs | Anecdote |
| Print nothing when tests pass, only errors when they fail | [HumanLayer](https://www.humanlayer.dev/blog/context-efficient-backpressure), after 4,000 lines of passing tests [derailed their agent](https://www.humanlayer.dev/blog/skill-issue-harness-engineering-for-coding-agents) | Tool output filling the window | Anecdote; [dropping old output](https://arxiv.org/abs/2508.21433) is measured |
| Show context use in the status line, save state at 60% | [Ian Paterson](https://dev.to/ianlpaterson/stop-claude-code-from-lobotomizing-itself-mid-task-15fl) (2026) | Not noticing the window filling | Anecdote |

## What Claude Code ships today

| Feature | Current behavior | Source |
| --- | --- | --- |
| Auto-compact | Since 2.1.334, most 1M models compact near 400K, in practice at about 367K. Anthropic gives cost and performance as the reasons. `/autocompact 200k` changes it | [Model configuration](https://code.claude.com/docs/en/model-config#compaction-near-400k-on-a-1m-model) |
| `/compact <focus>` | Steers the summary. A "Compact Instructions" section in CLAUDE.md does the same for every compaction | [How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works#when-context-fills-up) |
| `/rewind` | Restores code or conversation, or summarizes only the part before or after a message | [Checkpointing](https://code.claude.com/docs/en/checkpointing#rewind-and-summarize) |
| What survives compaction | Root CLAUDE.md, auto memory and the plan-mode plan reload. Path-scoped rules wait for a matching file. Invoked skills keep their first 5,000 tokens each, 25,000 in total | [Context window](https://code.claude.com/docs/en/context-window#what-survives-compaction), [Skills](https://code.claude.com/docs/en/skills#skill-content-lifecycle) |
| Skill listing | Every name loads. Descriptions share 1% of the window, and the least-used skills lose theirs first | [Skills](https://code.claude.com/docs/en/skills#skill-descriptions-are-cut-short) |

MCP tool definitions already [load on demand](https://code.claude.com/docs/en/mcp#scale-with-mcp-tool-search), so many servers cost little. In the terminal, VS Code and the desktop app, sessions above 200K tokens that sit idle for about an hour are [summarized automatically](https://code.claude.com/docs/en/settings-reference#idlecompaction). The docs do not list other apps, such as T3 Code.

Anthropic's advice has moved. The current [best practices page](https://code.claude.com/docs/en/best-practices#what-you-can-stop-doing) lists "manage it aggressively" and "use subagents to protect your context window" as outdated habits. It still recommends `/clear` between tasks, because "a focused context gets you better answers and costs less."

## Evidence that rot is real

| Study | Tested | Result |
| --- | --- | --- |
| [Lost in the Middle](https://arxiv.org/abs/2307.03172) (2023) | Question answering and key lookup | Models use facts in the middle of a long input least reliably |
| [NoLiMa](https://arxiv.org/abs/2502.05167) (2025) | 13 models, finding facts without matching words | At 32K tokens, 11 of 13 fell below half their short-input score |
| [Chroma](https://research.trychroma.com/context-rot) (2025) | 18 models including Claude 4, simple tasks | All degraded with length. Claude models had the widest gap between a 300-token and a 113K-token version of the same questions, largely because they declined to answer |
| [Opus 4.8 system card](https://www.anthropic.com/claude-opus-4-8-system-card) (May 2026) | GraphWalks, a graph search that fills the window | Score out of 100, 256K set to 1M set: Opus 4.6 61.1 to 16.3, Opus 4.7 76.9 to 40.3, Opus 4.8 85.9 to 68.1 |
| [Fable 5 and Mythos 5 system card](https://www.anthropic.com/claude-fable-5-system-card) (Jun 2026) | Same test | Mythos 5: 91.1 to 79.4 |
| [Context rot in long search](https://arxiv.org/abs/2606.29718) (2026) | 4 open models, web search agents | Models gave up or guessed long before the window filled, more often when it held failed attempts. Prompting them to keep going barely helped |

**What does not transfer to coding.** Most of these tests ask for one fact or one graph walk in a single prompt. A coding agent can reopen a file. I found no controlled test of Claude Code quality at 100K, 200K and 400K tokens on the same task. The [Opus 5.5 system card](https://www.anthropic.com/claude-opus-5-5-system-card) (Sep 2026) reports 91.2% on ProgramBench, a coding test with sessions up to 1M tokens, but does not split the score by context length.

## Evidence on compaction

| Study | Result | Limit |
| --- | --- | --- |
| [NVIDIA, "You don't need long context"](https://arxiv.org/abs/2611.05306) (Nov 2026) | Opus 4.5 with a 24K limit fixed 74.8% of the real bugs in SWE-bench Verified, against 70.0% with full history. Across six agent benchmarks, results ranged from 3.7 points worse to 5.6 better | The full-history runs peaked at a median of 32K tokens, so this says little about 300K sessions |
| [Compact-Bench](https://arxiv.org/abs/2610.31710) (Oct 2026) | With a Claude Code prompt, summaries broke 5% (Opus 4.8) to 64% of repairs that succeeded with full history. Opus 5.5 broke 45% | 22 small repairs, shortened inputs, and another model finished the work |
| [CtrlB Recall study](https://arxiv.org/abs/2611.39334) (Nov 2026) | In real Claude Code sessions, the context after compaction held 6% of exact details. Models with only that context answered 22% to 35% of questions about earlier work. Telling them to search the transcript with `grep` raised this to 77% to 94%. Without that instruction they often did not search | One author, whose company sells a recall tool |
| [ARCBench](https://arxiv.org/abs/2611.03223) (Nov 2026) | Agents broke a rule more than twice as often after compaction, even when the summary kept the rule | Tested in the Pi agent, not Claude Code |

## Where people disagree

| Question | One side | Other side | My reading |
| --- | --- | --- | --- |
| Auto-compact on or off? | On: [Anthropic](https://code.claude.com/docs/en/model-config#compaction-near-400k-on-a-1m-model) recommends its tuned setting | Off: [Paterson](https://dev.to/ianlpaterson/stop-claude-code-from-lobotomizing-itself-mid-task-15fl). Avoid it: [Shankar](https://blog.sshh.io/p/how-i-use-every-claude-code-feature) | Keep it on, but try to finish or clear first |
| Long window or short sessions? | Long: one [Anthropic customer](https://claude.com/blog/1m-context-ga) (Mar 2026) says raising Opus from 200K to 500K used fewer tokens overall | Short: [HumanLayer](https://www.humanlayer.dev/blog/skill-issue-harness-engineering-for-coding-agents) says a bigger window only makes the haystack bigger | One long task is fine. Several stacked tasks are not |
| Subagents or one thread? | Subagents: Anthropic's research system beat one agent [by 90.2%](https://www.anthropic.com/engineering/multi-agent-research-system) on its own research test, using about 15 times the tokens of a chat | One thread: [Peter Steinberger](https://steipete.me/posts/just-talk-to-it) (Oct 2025) prefers separate windows that stay in view. [Cognition](https://cognition.com/blog/multi-agents-working) (Apr 2026) lets many agents read and review but keeps writes single-threaded | Subagents for reading and review, one writer for code |
| Reset or compact? | Reset: Sonnet 4.5 [needed full resets](https://www.anthropic.com/engineering/harness-design-long-running-apps) | Compact: the same author dropped resets with Opus 4.5 | Model-dependent, so retest old habits after an upgrade |

## What to adopt next

This order of checks combines Pocock's decision tree with Anthropic's table:

```mermaid
flowchart TD
  A[A phase just ended] --> B{Did the last attempt fail?}
  B -- yes --> R["/rewind, then re-prompt with what you learned"]
  B -- no --> C{Is this context useless for the next step?}
  C -- yes --> D["/clear, start from the ticket or plan file"]
  C -- no --> E{Under about 150K tokens?}
  E -- yes --> F[Continue]
  E -- no --> G{Can the next step run without you?}
  G -- yes --> H[Subagent]
  G -- no --> I["/compact with a focus"]
```

1. **Decide at each phase boundary, using a visible token count.** Your user settings have no status line, so add one that shows `total_input_tokens`. Since 2.1.336, `used_percentage` is a share of the [auto-compact window](https://code.claude.com/docs/en/statusline), not of the full 1M. Evidence: moderate that shorter is better, weak for 150K. It helped if fewer sessions reach auto-compaction and you correct the same mistake less often.
2. **Make compaction recoverable.** Add one line to CLAUDE.md: "After a compaction, search this session's transcript before answering about earlier work." Add a short "Compact Instructions" section naming what to keep: run names, exact commands, numbers and rejected approaches. Evidence: moderate, from one vendor study on real Claude Code sessions. To test it, ask five questions with known answers after a compaction, with and without the line.
3. **Move rules that must never break into hooks.** A rule can survive a summary and still be ignored. Claude Code [always runs a hook](https://code.claude.com/docs/en/best-practices#deterministic-and-non-deterministic-instructions). Evidence: moderate. It helped if the hook blocks violations you used to find in review.
4. **Make test and training commands silent on success.** Wrap them so a pass prints one line and a failure prints the errors. Claude Code's docs include a [hook that trims test output](https://code.claude.com/docs/en/costs#offload-processing-to-hooks-and-skills). The context-mode plugin may already cover part of this, so check `/context` first. Evidence: moderate. [Hiding old tool output](https://arxiv.org/abs/2508.21433) halved cost and matched summarization on the same bug-fixing benchmark. It helped if the messages share in `/context` falls for the same task.
5. **Run `/skill-doctor` and turn off unused skills.** The session that wrote this note received a skill list with many descriptions cut off, so Claude may miss skills it should use. Evidence: strong for the cut-off, none for better code. It helped if the descriptions you rely on appear in full.

I would not turn auto-compact off or send every task to a subagent. Anthropic says that giving a subagent the same task ["doesn't make the answer any better"](https://code.claude.com/docs/en/best-practices#what-you-can-stop-doing).

## What I could not verify

- **The 300K to 400K figure.** It is in Shihipar's X post but not in the blog version, which says only "a slight impact". No data accompanies it, and it predates Opus 5.5. I read the post through a public mirror because X blocks automated reading.
- **Rot on Opus 5.5 by context length.** Its system card has no GraphWalks or other length-split score that I could find.
- **Anthropic's December 2026 article "Rethinking Claude Code best practices".** It is listed on their site, but both addresses I tried returned an error.
- **Practitioner thresholds.** Nobody who gave 60%, 75K or 150K published a measurement. Shankar and Huntley were working with windows of about 200K.
- **Whether a status line shows in T3 Code.** The docs describe it for the terminal.

## Sources

I re-opened every linked page on 2026-12-19 and checked it against the claim beside it. For the papers I read the results sections of 2611.05306, 2610.31710, 2611.39334 and 2606.29718, and only the abstracts of 2307.03172, 2502.05167, 2508.21433 and 2611.03223. Older sources: Chroma, NoLiMa, Lost in the Middle, Huntley, Horthy's 40% to 60% guide, Shankar and Steinberger all predate the 1M default and current Claude models.
