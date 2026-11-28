# Unsloth Inkling 2 Mini SFT and RL Research (#475)

## Verdict

**Unsloth natively supports QLoRA SFT on `unsloth/Inkling-2-Mini` (`FastModel`, `r = 8..16`, 4-bit routed experts + 16-bit loop message gates) in 21.1–29.4 GiB VRAM ($0 on Kaggle 2×T4 or ~$1.50–$3.15 on Modal A100-40GB/80GB), while online `GRPOTrainer(fast_inference=True)` is blocked because Unsloth does not yet support vLLM fast inference for `inkling2_loop` during training.** For the RL stage, **offline Best-of-N Rejection Sampling / DPO (`DPOTrainer` on Darkbloom/llama.cpp rollouts scored by Showdown validator + `predictor_team_only` ridge predictor, ~$3.10 total)** or **short-context `GRPOTrainer(fast_inference=False)` on Modal A100-80GB (~$3.75–$5.00)** both fit comfortably inside our **$25.00** budget cap.

## 1. Architecture & Loader Details (`unsloth/Inkling-2-Mini`)

Source: [Unsloth Fine-tuning Inkling 2 Mini Guide](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning.md).

- **Loader class:** `from unsloth import FastModel` (`FastModel.from_pretrained("unsloth/Inkling-2-Mini", load_in_4bit=True, max_seq_length=2048)`).
- **Why standard Hugging Face + bitsandbytes fails:** `bitsandbytes` only quantizes `nn.Linear`. Inkling 2 Mini's 128 routed experts per layer are stored as 3D tensors, so plain `transformers` keeps them in BF16 (`47.8 GiB` on load, which OOMs on an A100-40GB). Unsloth quantizes the 3D routed experts to 4-bit on load (`14.5 GiB` base footprint).
- **Critical looped-transformer fix (`message_gate.down_proj`):** In Inkling 2 Mini, layers 6–17 run 3 passes per token and communicate across passes via learned rank-64 message gates. Quantizing `message_gate.down_proj` to 4-bit corrupts cross-pass messages and spikes initial training loss to `3.4–3.9` instead of `0.4–1.2`. Unsloth automatically keeps the loop message gates in 16-bit.
- **LoRA targets:** `FastModel.get_peft_model` with `finetune_vision_layers=False`, `finetune_language_layers=True`, `finetune_attention_modules=True` (`q, k, v, o` + output gate), `finetune_mlp_modules=True` (all 128 routed experts), `use_gradient_checkpointing="unsloth"`, `optim="adamw_8bit"`.
- **200k vocabulary constraint:** `vocab_size = 201,024` makes the output logits tensor the single largest per-step allocation. Unsloth requires `per_device_train_batch_size = 1` with `gradient_accumulation_steps = 4..8` and `train_on_responses_only(trainer, instruction_part="<|message_user|>", response_part="<|message_model|>")` (fused cross-entropy over assistant tokens only).

## 2. Prompt Length Constraint: 51k JSON vs. Compact Slot-Choice Format

- Today's full Mask Lab `regmb` JSON prompt is **51,282 prompt tokens** + **10,499 completion tokens** (`9,510` reasoning). Training QLoRA at `max_seq_length = 65,536` over 48 logical layer visits per token exceeds 80 GiB VRAM.
- **Compact training format (`max_seq_length = 2048..4096`):**
  1. Represent the masked team and requested paths with per-slot legal choices from `code/scripts/legal_options.py` (`data/regmb-vocabulary.json`), plus compact opponent archetype/threat summaries (or paste format when `max_seq_length = 4096..8192`), and output only `{"fills": [{"path": ..., "value": ...}]}` instead of repeating all 6 Pokémon.
  2. Condition `apply_chat_template(..., reasoning_effort="low")` (or distilled concise `<|content_thinking|>` traces under 512 tokens) so total sequence length stays under **2,048–4,096 tokens** during training and stops before the 16k cap at inference.

## 3. Hardware, VRAM, Speed, and Cost Comparison

| Environment | Max Context | Peak VRAM | Step Time (`bs=1, ga=4`) | 500-Step SFT Time & Cost | Export / Disk Caveat |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Kaggle 2×T4 (30 GB free)** | 1,024–2,048 | 10.0 + 9.9 GiB (layer split) | 9.0–27.0 s | ~2.5–3.7 hr · **$0.00** | Save LoRA adapter only (~150 MB); 150 GB GGUF merge OOMs Kaggle disk |
| **Modal L4 (24 GB, $0.80/hr)** | 1,024 | 21.1 GiB | 5.01 s | ~42 min · **$0.56** | FlexAttention enabled |
| **Modal A100-40GB ($2.10/hr)** | 2,048 | 27.9 GiB | ~9.5 s | ~1.3 hr · **$2.75** | Standard TRL OOMs (47.8 GiB); Unsloth 4-bit experts fit |
| **Modal A100-80GB ($2.50/hr)** | 2,048–4,096 | 29.4 GiB (@2k) | 9.09 s | ~1.25 hr · **$3.15** | Enough disk & RAM for 16-bit merge / GGUF / vLLM or PEFT eval |
| **RTX PRO 6000 / H100 (80–96 GB)** | 1,024–4,096 | 25.7 GiB (@1k) | 2.94 s | ~25 min · **$1.60** | 3.10× faster than TRL; 16-bit LoRA peaks at 59 GiB (`2.54 s/step`) |

## 4. RL Options in Unsloth: Online GRPO vs. Offline Best-of-N / DPO

- **Finding:** Unsloth's official guide states: *"vLLM fast inference is not supported for Inkling 2 training yet."*
- Because `GRPOTrainer(fast_inference=True)` relies on vLLM to sample $G$ group completions per prompt, online GRPO on `Inkling-2-Mini` must fall back to `fast_inference=False` (native PyTorch `model.generate` across 48 logical layer visits per token, ~35–60 s per 4-rollout step at `max_completion_length = 1024`).
- **Comparison of the two viable Unsloth RL recipes:**
  1. **Recipe A — Unsloth Offline Best-of-N + `DPOTrainer` / `ORPOTrainer` (Recommended, fastest & cheapest):**
     - Sample $G = 8$ completions per training mask via OpenRouter `darkbloom/nvfp4` (or local `llama.cpp` + DSpark speculator), score each with Showdown validator (`+1` legal, `0` illegal) + `predictor_team_only` Foul Play ridge Δ vs. unmasked team + concise-reasoning bonus.
     - Construct `(prompt, chosen, rejected)` pairs where `chosen` is the highest-ridge legal fill and `rejected` is an illegal move/ability or truncated fill, then train with Unsloth `DPOTrainer` (`beta = 0.1`, 300 steps on Modal A100-80GB ≈ 45 min ≈ **$1.90 GPU + ~$1.20 sampling = $3.10**).
  2. **Recipe B — Unsloth Online `GRPOTrainer(fast_inference=False)`:**
     - Run on Modal A100-80GB/H100 with compact prompt (`max_prompt_length = 1536`, `max_completion_length = 1024`, `num_generations = 4`, `reasoning_effort = "low"`), composite reward $R = 1.0 \cdot \mathbb{I}[\text{legal}] + 2.0 \cdot \max(0, \Delta \hat{f}_{\text{ridge}}) - 0.2 \cdot \mathbb{I}[\text{tokens} > 768]$ for 150 steps (~1.5–2 hrs ≈ **$3.75–$5.00**).
