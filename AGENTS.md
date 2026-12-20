# Reader-facing wording

Apply these rules to chat responses, documentation, tables, chart labels, and interface text:

1. Name each model, experiment, group, and method by its purpose or distinguishing property, derived from its definition in the project source or documentation. Inspect the definition when the meaning is unclear.
2. Put the descriptive name first. When an identifier such as F1 or G2 is needed for traceability, append it in parentheses on first mention, then use the descriptive name. Give each component of an ensemble its own meaningful name.
3. Keep exact identifiers in code, configuration, filenames, and data, and translate them into descriptive names in prose. Expand specialized abbreviations on first use when the reader needs it.
4. When naming an experiment, arm or run, or writing a list of them (results table, figure legend, checkbox list, pre-registration arm list), follow `.agents/skills/name-experiments/SKILL.md`.
5. Put each choice to the user by its effect, in project terms: "Which model does the plan test: the base masked Qwen, or the fine-tune once it exists?". A ticket or reply that only writes code names the ticket or step that runs it.
6. Use standard machine learning terms in reader-facing prose, tables, charts, and GitHub issues (owner decision 2026-12-08): **batch size** and **gradient accumulation** (not "micro-batch"), **reserved GPU memory** (not "res"). Flag names such as `--micro-batch` stay in code and CLI contexts.
7. Before finishing, review every heading, label, table, and explanation you wrote. Wording is complete when each project-specific shorthand has a source-backed meaning introduced before or beside its use, so no separate legend is needed.

# GitHub issue bodies

An issue's body states the current plan; its comments are the history. When the user changes a decision, rewrite the affected wording in every open issue and Wayfinder map that states the old plan, then post a dated comment naming what changed, the user's words and why. The update is done when no open issue body describes a dropped plan. Before building from an issue, read its comments too, and treat a comment that overrides the body as a stale body to fix first.

# Charts

ECharts is the default chart library (`echarts@6.1.0` from cdn.jsdelivr.net), owner decision 2026-11-09. A Python script builds the ECharts option as a dict and writes the page with `write_chart` from `code/src/echarts_chart.py`, which handles light, dark and resizing. Use ECharts' built-in interactions: `emphasis: {focus: "series"}` on lines, an axis tooltip, and `dataZoom` when the x axis is long. matplotlib and the libraries drawn through it (seaborn, plotnine, mpld3) are out; ruff's TID251 flags new imports. The one exception is `notes/Blog/visuals/team-search-space/render.py`, a paper diagram.

`code/scripts/test_chart_ports.py` holds each figure's words and data points as a golden. Run it from `code/` with a virtualenv that has `code/requirements.txt` installed before reporting a chart change; it reads this laptop's results.

# Search bars

A search bar in any HTML page authored in this repository uses the vendored `<rich-input>` web component in `blog/visuals/vendor/rich-input/`, owner decision 2026-12-13. Before building one, read `blog/visuals/SEARCH-BARS.md`; the reference implementation is `blog/visuals/template.html`.

# Scoped guides

Read the matching guide before starting work in its scope, wherever the files live:

- **Before proposing, planning, running, evaluating, or reporting any model experiment, or editing `code/`, read [code/AGENTS.md](code/AGENTS.md).** Work on the bespoke atomic tokenizer (`Net84`) is closed (standard Byte-Pair Encoding stack, unconstrained defaults, vLLM inference, Colab GPU memory, checkpoint selection, and existing CLIs live there).
- **Before editing `blog/` or changing the main blog article, read [blog/AGENTS.md](blog/AGENTS.md)** (prose ownership, Distill layout, figure embeds, and draft tags).
- **Before grilling, writing or reviewing docs, or running concurrent sessions that share state, read [notes/AGENTS.md](notes/AGENTS.md)** (recall-before-grilling, writing skills, and shared-state rules).
