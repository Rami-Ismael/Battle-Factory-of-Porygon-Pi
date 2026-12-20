# Reader-facing wording

Apply these rules to chat responses, documentation, tables, chart labels, and interface text:

1. Name each model, experiment, group, and method by its purpose or distinguishing property, derived from its definition in the project source or documentation. Inspect the definition when the meaning is unclear.
2. Put the descriptive name first. When an identifier such as F1 or G2 is needed for traceability, append it in parentheses on first mention, then use the descriptive name. Give each component of an ensemble its own meaningful name.
3. Keep exact identifiers in code, configuration, filenames, and data, and translate them into descriptive names in prose. Expand specialized abbreviations on first use when the reader needs it.
4. When naming an experiment, arm or run, or writing a list of them (results table, figure legend, checkbox list, pre-registration arm list), follow `.claude/skills/name-experiments/SKILL.md`.
5. Put each choice to the user by its effect, in project terms: "Which model does the plan test: the base masked Qwen, or the fine-tune once it exists?". A ticket or reply that only writes code names the ticket or step that runs it.
6. Use standard machine learning terms in reader-facing prose, tables, charts, and GitHub issues (owner decision 2026-12-08): **batch size** and **gradient accumulation** (not "micro-batch"), **reserved GPU memory** (not "res"). Flag names such as `--micro-batch` stay in code and CLI contexts.
7. Before finishing, review every heading, label, table, and explanation you wrote. Wording is complete when each project-specific shorthand has a source-backed meaning introduced before or beside its use, so no separate legend is needed.

# GitHub issue bodies

An issue's body states the current plan; its comments are the history. When the user changes a decision, rewrite the affected wording in every open issue and Wayfinder map that states the old plan, then post a dated comment naming what changed, the user's words and why. The update is done when no open issue body describes a dropped plan. Before building from an issue, read its comments too, and treat a comment that overrides the body as a stale body to fix first.

# Charts

ECharts is the default chart library (`echarts@6.1.0` from cdn.jsdelivr.net), owner decision 2026-11-09. A Python script builds the ECharts option as a dict and writes the page with `write_chart` from `code/src/echarts_chart.py`, which handles light, dark and resizing. Use ECharts' built-in interactions: `emphasis: {focus: "series"}` on lines, an axis tooltip, and `dataZoom` when the x axis is long. matplotlib and the libraries drawn through it (seaborn, plotnine, mpld3) are out; ruff's TID251 flags new imports. The one exception is `notes/Blog/visuals/team-search-space/render.py`, a paper diagram.

`code/scripts/test_chart_ports.py` holds each figure's words and data points as a golden. Run it from `code/` with a virtualenv that has `code/requirements.txt` installed before reporting a chart change; it reads this laptop's results.

# Text diffusion training logs

Every training run of a text diffusion model on Pokémon teams logs the percentage of rule-breaking samples alongside training and validation loss, owner decision 2026-11-27. At each validation interval (or epoch), generate a fixed-seed sample batch from the current checkpoint and record the overall illegal share plus each rule's violation percentage (`RULES` and `rule_breaks` in `code/scripts/inplace_prompt_grid.py`; per-epoch pattern in `code/src/epoch_legality.py`). The run's results JSON is the authoritative record. Mirror the curves to Weights & Biases (`rule_shares/<rule>` via `code/src/wandb_tracking.py`) and show them in every training report.

# Running external models

Before inference, prompting, or evaluation on any pretrained or fine-tuned checkpoint, do these and record the findings in the pre-registration doc:

1. **Paper and model card.** Read the paper, Hugging Face model card, and official inference/evaluation code for how its authors prompt and sample it (temperature, top-p/top-k, block length, step count, remasking/fill order, logit shift, BOS/EOS tokens).
2. **Chat template and thinking mode.** Inspect `tokenizer.chat_template` and `tokenizer_config.json`. Use the chat template of a chat- or instruction-tuned checkpoint, or justify leaving it out and compare against it as an arm. If the model emits `<think>` blocks, verify how thinking is disabled or budgeted before paid compute.
3. **Smoke decode.** Decode 2–3 representative masks with the exact prompt and sampler settings and read the raw text and end tokens by eye before the full run. On a template mismatch, an exhausted thinking budget, or zero end tokens, stop and fix the setup.

# LLM inference goes through vLLM

vLLM is the project's inference engine for every autoregressive LLM (OLMo, Qwen, a fine-tune), both for generating text and for scoring tokens, owner decision 2026-12-19. It replaces `transformers` model loading and `.generate`. The vLLM code is in `code/src/vllm_inference.py`: call `VllmEngine` from Python, or the file's own CLI for a tasks JSON, and add a missing feature there. Give `VllmEngine` a `save_to` file under the run's results folder: it stores every prompt and full output, and the launcher copies it to `~/vgc-data` before the GPU machine stops. Run vLLM on Google Colab or Modal only; on the laptop, test callers with the fake engine in `code/scripts/test_vllm_inference.py`. Masked diffusion models keep their own samplers, which vLLM cannot run.

Leave vLLM's memory share unset, owner decision 2026-12-19: it measures the memory left after loading the model and fits the biggest batch it can. For a model too big for the GPU at 16-bit, use `--quantization fp8`, which an A100 also runs.

One job may use `transformers` instead, owner decision 2026-12-19: scoring a full list of names, such as all 820 legal Pokémon, over thousands of prompts. Its single pass over every name is about 2.6 times faster there (OLMo 2 7B on an A100). For a shorter name-list job, call `VllmEngine.option_logprobs`.

# Google Colab GPU memory utilization

Tune the non-semantic batch sizes of every Colab GPU training or evaluation run to **~80% GPU Memory Allocated** (ceiling 85%), owner decisions 2026-12-02 and 2026-12-03. Keep `global_batch` and all optimization hyperparameters unchanged. Two exceptions: the small 84-field model (`code/src/train84.py`), whose `batch = 256` is locked, and vLLM, which sizes its own batch. Before launching or writing a Colab run, read `code/docs/colab-gpu-memory.md` for the flags, the allocator setting and the VRAM record each run keeps.

# Standard text diffusion stack

Research and code use a **standard text diffusion stack with a Byte-Pair Encoding (BPE) tokenizer** (e.g., Ettin), owner decision 2026-12-05. Work on the bespoke atomic tokenizer (`Net84`) is **closed**, including why its Pokémon-to-field matching appears in a sudden late phase shift: in `#566`, swapping only the tokenizer to BPE gave smooth learning from epoch 1, so the shift is an artifact of that tokenizer. Stored `Net84` checkpoints and numbers are historical baselines; propose no new research, ablations, or training runs on them.

# Unconstrained training and sampling by default

Training, sampling, and evaluation default to **no legal Pokémon construction tables** (`tables = False`, `lookahead = False`) and **no Stat Alignment repair** (`repair = False`), owner decision 2026-12-16. Leave `tables_off` / `tables-off` out of new filenames, chart titles, and prose unless contrasting with a historical constrained baseline.

Decode BPE models with **layout-agnostic, single-stage orders** (confidence, left-to-right, top-2 probability margin, random), owner decision 2026-12-17. Field-staged decoding (`species_first`, `species_then_confidence`, `species_then_margin`) and two-stage guidance or temperature schedules depend on fixed field positions; the archived `#585` and `#588` numbers that used them are read-only.

# Checkpoint selection by lowest unguided illegal share

Every training run on the BPE stack saves its best checkpoint (`{run_name}.pt`) by **lowest unguided `illegal_share`** (`ask = None`, guidance `g = 1.0`, no tables, random-order decoding), not lowest validation loss, owner decision 2026-12-07. Early stopping and cooldown triggers stay on held-out validation loss. `TrainingSelection` in `code/src/early_stopping.py` tracks both. Before writing or changing a trainer, or reporting a selected checkpoint, read `code/docs/checkpoint-selection-illegal-share-spec.md` for the tie-breaks, per-epoch evaluation and the fields each run records.

# Use existing CLIs before writing or editing Python files

Run a new experiment arm, preflight, evaluation, or status check through an existing repo script and its flags, owner decision 2026-12-07. Check `--help` in `code/scripts/` first (e.g., `ettin_mdlm_train.py`, `ettin_mdlm_preflight.py`, `ettin_mdlm_eval.py`, `colab_ettin_supervisor.py`, `build_ettin_colab_bundle.py`, `net84_bpe_train.py`). This replaces one-off scripts, inline `python - <<'PY'` wrappers, and per-run launchers. Edit Python only when a verified bug blocks the run or no flag covers the behavior, and keep the fix minimal, general, and flag-driven.

# Search bars

A search bar in any HTML page authored in this repository uses the vendored `<rich-input>` web component in `blog/visuals/vendor/rich-input/`, owner decision 2026-12-13. Before building one, read `blog/visuals/SEARCH-BARS.md`; the reference implementation is `blog/visuals/template.html`.
