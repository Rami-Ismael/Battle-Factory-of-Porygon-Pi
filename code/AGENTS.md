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

Score fixed name lists, including all 820 legal Pokémon over thousands of prompts, through `VllmEngine.option_logprobs`, owner decision 2026-12-19: its single-pass Triton trie scorer runs at `0.1412 s/prompt` (`5,806 options/s`, `1.54x` faster than `transformers` tree attention on OLMo 2 7B on an A100-SXM4-80GB) and falls back automatically to batched stock prompt logprobs on hybrid or unsupported models.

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

Run a new experiment arm, preflight, evaluation, or status check through an existing repo script and its flags, owner decision 2026-12-07. Check `--help` in `code/scripts/` first (e.g., `run_on_modal.py`, `run_on_colab.py`, `ettin_mdlm_train.py`, `ettin_mdlm_preflight.py`, `ettin_mdlm_eval.py`, `colab_ettin_supervisor.py`). This replaces one-off scripts, inline `python - <<'PY'` wrappers, and per-run launchers. Edit Python only when a verified bug blocks the run or no flag covers the behavior, and keep the fix minimal, general, and flag-driven.

For shared evaluation invariants, use the repo helpers instead of re-implementing them per script: read cached Infini-gram counts via `SQLiteQueryCache.count_term_offline` in `code/src/infinigram_client.py` (never raw `SELECT ... FROM query_cache`), canonicalize species names via `canonical_species_name` in `code/src/team_codec.py`, and fingerprint/validate `.npz` score matrices via `code/src/score_checkpoint.py`.
