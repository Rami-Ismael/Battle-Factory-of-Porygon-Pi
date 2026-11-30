# Ettin 17M to Masked Diffusion Language Modeling (MDLM): Pinned Revisions, `ModernBertForMaskedLM` Mechanics, Training, and Sampling Recipe (2026-11-30)

Research resolution for [issue #500](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/500) (child of [map #499](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/499)), inspecting primary sources per `AGENTS.md` ("Running external models") and running read-only verification in `~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python` (`Python 3.11.14`, `PyTorch 2.15.0`, `transformers 4.57.3`, Apple M4 Pro Metal Performance Shaders (MPS)).

## Recommended Recipe at a Glance

Pin **Full fine-tune, time-independent pretrained encoder** (`enc_mdlm_full`, absorbing Masked Diffusion Language Modeling (MDLM)) for `jhu-clsp/ettin-encoder-17m` (`98760745`), `ettin-encoder-68m` (`ac19ae4b`), and `ettin-encoder-150m` (`45d08642`) on the Matched-214k ridge Foul Play labels table (`lossdata84_foul_play_ridge_214k.npz`, `214,055` train / `4,368` val) using the fixed-width compact JSON infill template (`644` conditioned / `642` unconditioned tokens, `324` maskable value+`[PAD]` slot tokens). Abbreviations used below: Generalized Interpolating Discrete Diffusion (GIDD), Exponential Moving Average (EMA), Scaled Dot-Product Attention (SDPA), Substitution-Based Parameterization (SUBS), Classifier-Free Guidance (CFG), Rotary Position Embeddings (RoPE).

| Parameter | Full fine-tune Ettin 17M (`enc_mdlm_full`) | Full fine-tune Ettin 68M (`enc_mdlm_full`) | Full fine-tune Ettin 150M (`enc_mdlm_full`) | Primary Basis |
| --- | --- | --- | --- | --- |
| **Hugging Face revision** | `987607455c61e7a5bbc85f7758e0512ea6d0ae4c` | `ac19ae4bc51093b31c475665ac872a936d056cc2` | `45d08642849e5c5701b162671ac811b7654bfd9f` | Live Hub query (2026-11-30) |
| **Unique params (non-vocab)** | `16,913,600` (`3,969,024`) | `68,457,664` (`42,618,880`) | `149,655,232` (`110,922,240`) | Meta-device audit |
| **Peak LR / cosine floor** | `3e-4` → `3e-5` (10%) | `2e-4` → `2e-5` (10%) | `1e-4` → `1e-5` (10%) | `ZHZisZZ/dllm` (`1e-4` at 150M/396M), MDLM/MD4 (`3e-4`), Ettin width scaling, GIDD cosine |
| **Warmup** | `1,000` steps (~3.0%) | `1,000` steps (~4.0%) | `1,000` steps (~6.0%) | `lr_schedule84.py` GIDD recipe (`1,000` steps) |
| **Global batch size** | `128` (`1,673` steps/ep) | `128` (`1,673` steps/ep) | `128` (`1,673` steps/ep) | Micro-batch `32×4` / `16×8` / `8×16` on L4/A100 |
| **Epoch cap (step budget)** | `20` ep (`33,460` steps) | `15` ep (`25,095` steps) | `10` ep (`16,730` steps) | Early stop `patience=3`, `threshold=0`; resumable |
| **Optimizer & regularization** | `AdamW`, `betas=(0.9, 0.98)`, `eps=1e-6`, weight decay `0.01` (excluded on norms/biases), `grad_clip=1.0`, `EMA=0.999` | Same | Same | Ettin configs + `diffusion84.py` |
| **Objective & data noise** | Linear `t ~ U(1e-3, 1)` (antithetic), `1/(t + 1e-6)` masked cross-entropy on `324` slot tokens, slot shuffle, `±1/48` label noise, `15%` ask dropout to `unknown`, table-free | Same | Same | `ZHZisZZ/dllm@ca176752` + `diffusion84.py` |
| **Precision & attention** | **MPS:** pure `float32`, `sdpa`; **CUDA:** `float32` weights + `amp_bf16`, `sdpa`, `reference_compile=False`, **sparse masked-token head** | Same (+ optional `grad_ckpt` on L4) | Same (+ `grad_ckpt` on L4) | Live MPS RoPE bug + sparse-head benchmark |
| **Sampling (all 5 evals)** | `right_shift=False`, `start_token=False`, `block_length=None`, **`128` passes**, confidence order, `temperature=1.0`, forbid `[MASK]=50284`, monotonic carry-over, **ask-only CFG `guidance=2.0`** (`unknown` branch `-2` token offset) | Same | Same | `masked_diffusion_sampler.py`, `diffusion84.py`, MDLM SUBS |

**Four engineering gotchas discovered by direct source inspection and live MPS tests (must be wired into ticket #503):**
1. **Live `transformers 4.57.3` MPS `amp_bf16` RoPE bug:** `ModernBertRotaryEmbedding.forward` (`modeling_modernbert.py:271`) excludes `"mps"` from `torch.autocast(..., enabled=False)`, silently downcasting `inv_freq @ position_ids` to `bfloat16` under `torch.amp.autocast("mps", dtype=torch.bfloat16)`. At sequence length `644`, this corrupts `cos(freqs)` by up to **`1.82`**, shifts logits by **`max_diff = 26.16` (mean `1.18`)**, and inflates MDLM loss by **`+0.60` nats**. Run local MPS preflight/smoke in **pure `float32`** (which is also slightly faster and uses less memory on MPS); on CUDA (`x.device.type == "cuda"`), `autocast("cuda", enabled=False)` activates normally (still assert `< 0.5` max logit diff vs `fp32` in Colab preflight).
2. **`attention_mask` must be 2D `(B, L)`, never 4D:** Passing `masked_lora_trainer.bidirectional_padding_mask`'s 4D float mask crashes `ModernBertModel._update_attention_mask` with `ValueError: too many values to unpack (expected 2)`.
3. **`tok_embeddings.padding_idx = 50283` blocks input gradients on `[PAD]`:** Because `[PAD]` (`50283`) is an attended **slot-pad token** (`46.1%` of the `324` maskable slots), `nn.Embedding(..., padding_idx=50283)` zeroes its input-embedding gradient while its tied `decoder.weight` row still updates. Set `model.model.embeddings.tok_embeddings.padding_idx = None` after loading (batch right-padding is already masked via `attention_mask = 0` and `labels = -100`).
4. **Conditioned (`644`) vs `unknown` (`642`) 2-token length offset:** Every formatted win-rate ask `0.00`..`1.00` is `13` tokens (`644` total), while `unknown` is `11` tokens (`642` total). Training batches must right-pad `unknown` rows by 2 tokens (`attention_mask=0, labels=-100`), and CFG sampling must gather conditioned logits at `slots_cond` and unconditioned logits at `slots_uncond = slots_cond - 2`.

---

## 1. Pinned Hugging Face Revisions, Model Configs, Tokenizer, and Weight Tying

Queried live from Hugging Face Hub on 2026-11-30 and inspected via `AutoConfig` / `AutoModelForMaskedLM` (`transformers==4.57.3`):

| Model | Pinned Revision SHA | Layers `L` | Hidden `d` | GeGLU `inter` | Heads (`d_h`) | Global Attn Layers (`every 3`) | Unique Total Params | Tied Vocab + Untied Bias | Non-Vocab (Layers + Head + Norms) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `jhu-clsp/ettin-encoder-17m` | `987607455c61e7a5bbc85f7758e0512ea6d0ae4c` | 7 | 256 | 384 | 4 (64) | `[0, 3, 6]` | `16,913,600` | `12,894,208` + `50,368` | `3,969,024` (`3,902,720` + `65,792` + `512`) |
| `jhu-clsp/ettin-encoder-68m` | `ac19ae4bc51093b31c475665ac872a936d056cc2` | 19 | 512 | 768 | 8 (64) | `[0, 3, 6, 9, 12, 15, 18]` | `68,457,664` | `25,788,416` + `50,368` | `42,618,880` (`42,355,200` + `262,656` + `1,024`) |
| `jhu-clsp/ettin-encoder-150m` | `45d08642849e5c5701b162671ac811b7654bfd9f` | 22 | 768 | 1152 | 12 (64) | `[0, 3, 6, 9, 12, 15, 18, 21]` | `149,655,232` | `38,682,624` + `50,368` | `110,922,240` (`110,330,112` + `590,592` + `1,536`) |

**Shared config properties across all three checkpoints:**
- `architectures: ["ModernBertForMaskedLM"]`, `model_type: "modernbert"`, `torch_dtype: "float32"` (stored in `pytorch_model.bin`, `67.7 MB` for 17M).
- `vocab_size: 50368` (padded to a multiple of 64 via `[unused0]`..`[unused82]`; base Byte-Pair Encoding (BPE) `tokenizer.vocab_size = 50280`, `len(tokenizer) = 50368`).
- `max_position_embeddings: 7999`, `global_rope_theta: 160000.0`, `local_rope_theta: 160000.0`, `local_attention: 128` (`±64` sliding window on non-global layers), `global_attn_every_n_layers: 3`. On a `644`-token team JSON (~`100` tokens per Pokémon), local layers cover roughly one Pokémon while global layers (`[0, 3, 6]` in 17M) connect all six Pokémon and the header win-rate ask.
- `attention_dropout = mlp_dropout = embedding_dropout = 0.0`; `attention_bias = mlp_bias = norm_bias = classifier_bias = False`; `norm_eps = 1e-5`; `hidden_activation = classifier_activation = "gelu"`.
- **Weight tying (`tie_word_embeddings: true`):** Verified live on `ettin-encoder-17m` (`model.decoder.weight.data_ptr() == model.model.embeddings.tok_embeddings.weight.data_ptr()`). The Masked Language Modeling (MLM) output stack is `ModernBertPredictionHead` (`dense(d → d, bias=False)` → `GELU` → `LayerNorm(d, bias=False)`) followed by `decoder = nn.Linear(d, 50368, bias=True)` with tied `decoder.weight` and an untied `decoder.bias` (`50,368` params).

**Shared tokenizer (`PreTrainedTokenizerFast`):**
- Byte-for-byte identical `tokenizer.json` across `17m`, `68m`, and `150m` (`sha256: 9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`).
- **Chat template and thinking mode (`AGENTS.md` #2):** `tokenizer.chat_template is None`. Base MLM encoder with no chat template and no `<think>` reasoning blocks; tokenize with `add_special_tokens=False` (no `[CLS]`/`[SEP]` wrapper, matching `masked_diffusion_text.py` and `masked_lora_trainer.py`).
- **Special tokens:** `[UNK]=50280`, `[CLS]=50281` (`config.bos_token_id=50281`, `tok.bos_token=None`), `[SEP]=50282` (`config.eos_token_id=50282`, `tok.eos_token=None`), `[PAD]=50283`, `[MASK]=50284`, `<|endoftext|>=50279`, `<|padding|>=1`.
- **`[MASK]` `lstrip: true` invariant:** `special_tokens_map.json` sets `"lstrip": true` on `[MASK]`, so `" [MASK]"` tokenizes to `[50284]` spanning `(0, 7)`. Option A's compact JSON never places a space before a hidden value (`"species":"[MASK]..."`, `"HP":[MASK]`), so all 200 sampled rows round-tripped with zero offset drift; future prompt edits must never insert a space directly before `[MASK]`.
- **`padding_idx = 50283` gradient asymmetry:** In `modeling_modernbert.py:203`, `ModernBertEmbeddings` constructs `nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)`. In the pretrained `ettin-encoder-17m` checkpoint, row `50283` is **not zero** (`emb_l2 = 0.5446`, `decoder_bias = -6.5548`). Live backward tests show:
  - When `[PAD]` is a **target** in `labels`, row `50283` receives gradients via tied `decoder.weight` (`grad_norm = 35.578`).
  - When `[PAD]` appears only as an **input** in `input_ids`, `padding_idx=50283` zeroes its embedding gradient (`grad_norm = 0.000`).
  - **Fix:** Immediately after `from_pretrained`, set `model.model.embeddings.tok_embeddings.padding_idx = None`. Attended slot-pad tokens then receive symmetric input/output gradients, while batch right-padding stays completely excluded via `attention_mask = 0` and `labels = -100`.

---

## 2. `ModernBertForMaskedLM` Mechanics (`transformers==4.57.3`)

Verified directly against `/Users/ramiismael/.local/share/vgc-pilot-runtime/venv-dlm/lib/python3.11/site-packages/transformers/models/modernbert/modeling_modernbert.py` and live MPS execution:

1. **Zero right-shift (`right_shift_logits = False`):** `ModernBertForMaskedLM.forward` (lines `990–1110`) predicts token `i` directly from hidden state `i` with no causal shift. Verified live on `"The capital of France is [MASK]."` (`mask_pos = 6`): top-5 at position `i` are `[' Paris', ' France', ' French', ' Lyon', ' unknown']` vs. `[' is', ' are', ' was', ' in', ' has']` at `i - 1`.
2. **Attention mask and unpadding (MPS vs. CUDA):**
   - `ModernBertModel.forward` requires a **2D `(B, L)`** integer/bool `attention_mask` (`1` on real tokens including attended slot-pad tokens, `0` on batch right-padding only). Passing a 4D mask fails with `ValueError: too many values to unpack (expected 2)` inside `_prepare_4d_attention_mask` (`line 929`).
   - **SDPA path (default on MPS and CUDA without `flash-attn`):** `_update_attention_mask` (lines `914–943`) constructs both 4D `global_attention_mask` and 4D `sliding_window_mask` (`|i - j| <= 64`) and dispatches to `F.scaled_dot_product_attention` without unpadding.
   - **FlashAttention 2 path (CUDA when `flash-attn` is installed):** `ModernBertForMaskedLM.forward` (lines `1027–1099`) unpads inputs via `_unpad_modernbert_input`, runs `flash_attn_varlen_qkvpacked_func(..., window_size=local_attention)`, and repads logits via `_pad_modernbert_output`. Because we pass `labels=None` (computing weighted MDLM loss outside the model), line `1088` (`repad_logits_with_grad or labels is None`) preserves gradients through repadding.
   - **Recommendation:** Pin `attn_implementation="sdpa"` on both MPS and Colab L4/A100. Sequences are nearly uniform (`644` vs `642`, `< 0.1%` batch padding), so unpadding saves negligible compute while `sdpa` guarantees MPS/CUDA kernel parity and avoids `flash-attn` install friction on Colab.
3. **`bf16` stability (critical MPS bug vs. CUDA safety):**
   - Live precision test on 4 real `644`-token team rows (`ettin-encoder-17m`, MPS):
     - `pure fp32`: `mdlm_loss = 9.86837`, `unweighted_ce = 11.41921`, `grad_norm = 125.57`
     - `pure bf16 weights` (no autocast): `mdlm_loss = 9.90046`, `max|fp32 - pure_bf16| = 0.45333`, `mean = 0.04358`
     - `fp32 + torch.amp.autocast("mps", dtype=torch.bfloat16)`: **`mdlm_loss = 10.47172`, `max|fp32 - amp_bf16| = 26.16334`, `mean = 1.18067`**
   - **Root cause:** Line `271` of `modeling_modernbert.py` computes `device_type = x.device.type if ... and x.device.type != "mps" else "cpu"` before `with torch.autocast(device_type=device_type, enabled=False):`. On PyTorch `2.15.0`, disabling `"cpu"` autocast leaves `"mps"` autocast active, downcasting `inv_freq @ position_ids` to `bfloat16` (`RoPE cos max_diff = 1.82163`). Patching `rotary_emb` with `torch.autocast("mps", enabled=False)` cuts `max|fp32 - amp|` from `25.18` down to `0.558` (`mean = 0.039`).
   - **Policy:** Use **pure `float32`** for all local MPS preflight and smoke training (faster and lower memory on MPS than `amp_bf16`). On Colab CUDA (where `x.device.type == "cuda"` triggers `torch.autocast("cuda", enabled=False)` properly), keep master weights in `float32` + `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `float32` cross-entropy, and assert `max|fp32 - amp_bf16| < 1.0` in the Colab preflight smoke test before epoch 1.
4. **`reference_compile`:** On MPS, `_maybe_set_compile()` (line `659`) automatically sets `reference_compile = False`. On CUDA with Triton (Colab L4/A100), `reference_compile = None` auto-enables `@torch.compile(dynamic=True)` on `compiled_embeddings`, `compiled_mlp`, and `compiled_head`. Set `config.reference_compile = False` explicitly to avoid Triton recompilation stalls and gradient-checkpointing interactions; benchmark whole-model `torch.compile` separately only if needed.
5. **Gradient checkpointing:** Supported (`ModernBertPreTrainedModel.supports_gradient_checkpointing = True`). Verified on MPS: `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` reproduces exact `loss` and `grad_norm` (`0.0000` drift vs. `use_reentrant=True` slight drift `0.0004`) at `~10–12%` step-time overhead and `-1.0 GiB` driver memory at `B=16`. Unnecessary for 17M (especially with sparse head); enable for 68M/150M if needed on Colab L4 (24 GB).
6. **Sparse masked-token head projection (exact, 2.8× faster on MPS):** In a full-sequence forward, projecting `[B, 644, d]` → `[B, 644, 50368]` dominates memory and compute (`2.08 GB` for logits alone at `B=16` in fp32) even though `~75%` of positions are unmasked/scaffold tokens (`labels == -100` or not masked at step `t`). Calling `h = model.model(input_ids=noised, attention_mask=attn).last_hidden_state` and applying `model.decoder(model.head(h[masked]))` **only on `masked` positions** is mathematically identical (verified on MPS: **`loss_diff = 9.54e-7`, `max_grad_diff = 1.53e-5`**) while cutting MPS `B=16` step time from `770.0 ms` (`20.8 rows/s`) to **`273.8 ms` (`58.4 rows/s`)** and peak driver memory from `10,070 MiB` to **`7,859 MiB`**.

---

## 3. Training Recipe and Hyperparameters (Primary Sources)

### Primary-source comparison

| Source | Model / Task | Optimizer & WD | Peak LR & Schedule | Batch / Steps | EMA / Grad Clip / Objective |
| --- | --- | --- | --- | --- | --- |
| [`ZHZisZZ/dllm@ca176752`](https://github.com/ZHZisZZ/dllm/tree/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/examples/bert) (`examples/bert/sft.py`, `README.md`) | `ModernBERT-base` (150M) & `ModernBERT-large` (396M) → `BERT-Chat` | AdamW (HF defaults: `betas=(0.9, 0.999)`, `wd=0.0`) | `1e-4`, cosine, `warmup_ratio=0.1` | Global `384` (`48×8`), `10` epochs (`bf16`) | No EMA; `max_grad_norm=1.0`; linear `t ~ U(1e-3, 1)`, `1/t` masked CE (`loss_norm_type="token"`), `right_shift=False` |
| [MDLM](https://arxiv.org/abs/2406.07524) ([`configs/config.yaml`](https://github.com/kuleshov-group/mdlm/blob/main/configs/config.yaml)) | 170M DiT from scratch (OpenWebText) | AdamW (`betas=(0.9, 0.999)`, `wd=0.0`) | `3e-4`, constant + `2,500`-step warmup | Global `512`, `1M` steps (`bf16`) | `EMA=0.9999`, `grad_clip=1.0`, `time_conditioning=False`, `antithetic_sampling=True`, `eps=1e-3`, SUBS |
| [MD4](https://arxiv.org/abs/2406.04329) | Discrete masked diffusion (text8 / OpenWebText) | AdamW (`wd=0.03`) | `3e-4`, cosine + `2,000`-step warmup | Text benchmarks | Continuous-time / linear mask schedule |
| [Ettin](https://arxiv.org/abs/2507.11412) ([`pretraining/configs/standard`](https://github.com/JHU-CLSP/ettin-encoder-vs-decoder/tree/main/pretraining/configs/standard)) | `17m` / `68m` / `150m` MLM pretraining (2T tokens) | Decoupled StableAdamW (`betas=(0.9, 0.98)`, `eps=1e-6`, `wd=3e-4` for 17M/68M, `1e-5` for 150M, `filter_bias_norm_wd=True`) | `3e-3` (17M/68M), `8e-4` (150M), WSD → `0.02×` peak | Global `4,608`, `amp_bf16` | 30% MLM → 15% decay phase |
| Project 84-field baseline (`code/src/diffusion84.py`, `code/docs/foul-play-ridge-84-fields.md`) | Matched-214k ridge Foul Play labels, 84-field from-scratch discrete diffusion baseline (`foul_play_ridge_214k_gidd_lr_no_table_loss`, `Net84`, `4.74M` backbone) | AdamW (`betas=(0.9, 0.98)`, `wd=0.01`) | `5e-4` → `5e-5` (GIDD cosine), `1,000`-step warmup | Batch `256` (`837` steps/ep), `80` epochs (`66,960` steps) | `EMA=0.999` (warmup `(1+s)/(10+s)`), `grad_clip=1.0`, antithetic `t`, slot shuffle, `±1/48` label noise, `15%` ask dropout, table-free |

### Recommended training configuration (`214,055` train / `4,368` val, `644` tokens/row, `324` maskable slot tokens)

- **Masking scope:** All 6 Pokémon masked (`324` maskable value+`[PAD]` slot tokens per row, `labels = -100` on the `320` fixed scaffold/header tokens and any batch right-padding). Unlike `masked_lora_trainer.py`'s single-family Mask Lab subsets, masking across all `324` slot tokens with `t ~ U(1e-3, 1)` trains one model jointly for both full-team generation (`t → 1`) and Mask Lab infilling (`t ≪ 1`).
- **Antithetic `t` sampling and weighting:** Stratified `u_t = ((rand(1) + arange(B)/B) % 1.0)[randperm(B)]` mapped to `t = 1e-3 + (1 - 1e-3) * u_t`, `p_mask = t`, `w(t) = 1 / (t + 1e-6)`, normalized by `maskable_mask.sum().clamp_min(1)` (`324 * B`, matching `dllm`'s `loss_norm_type="token"` and `masked_lora_trainer.mdlm_loss`).
- **Batch size & step budget:** Global batch **`128`** (`82,432` tokens/step, `41,472` maskable slot tokens/step, **`1,673` steps/epoch**) via gradient accumulation over the largest fitting micro-batch (`32×4` on 17M, `16×8` on 68M, `8×16` on 150M). Cap at **`20` epochs (`33,460` steps)** for 17M, **`15` epochs (`25,095` steps)** for 68M, and **`10` epochs (`16,730` steps)** for 150M, with fixed-seed validation early stopping (`patience = 3`, `threshold = 0`, matching `diffusion84.py`) and Drive checkpoint resume (if 17M's validation loss and illegal share are still falling at epoch 20, resume cleanly to 40 epochs).
- **Learning rate & optimizer:** GIDD cosine schedule (`lr_schedule84.py`, `1,000`-step linear warmup to peak, cosine decay to `10%` floor): **`3e-4 → 3e-5`** (17M), **`2e-4 → 2e-5`** (68M), **`1e-4 → 1e-5`** (150M, exact `ZHZisZZ/dllm` `ModernBERT-base` rate). `AdamW` with `betas = (0.9, 0.98)` (shared by Ettin pretraining and `diffusion84.py`), `eps = 1e-6`, `weight_decay = 0.01` on ≥2D weight matrices only (`0.0` on biases and LayerNorm weights per Ettin's `filter_bias_norm_wd`), `grad_clip = 1.0`, and `EMA = 0.999` with warmup `min(0.999, (1 + step) / (10 + step))` (exact `diffusion84.py:520` parity).
- **Data augmentations & conditioning (exact `diffusion84.py` parity):** Random 6-slot permutation every batch; fresh `±1/48` uniform label noise on training win rates (clamped to `[0, 1]` before `f"{ask:.2f}"`); `15%` ask dropout to `unknown` (validation uses exact win rates and zero dropout).
- **Fast token-ID batch assembly (critical throughput optimization):** Naive string tokenization (`in_place_text` + `training_target`) runs at `~58 rows/s` on CPU (~`61 min/epoch` for `214,055` rows). Because the JSON scaffold and every Regulation M-B vocabulary value's token IDs are fixed under Ettin's tokenizer (with zero BPE quote crossings), pre-tokenize the ~1,500 vocabulary strings, 33 Stat Point numbers, 101 formatted ask headers (`0.00`..`1.00`), and `unknown` header once at startup (unit-tested bit-for-bit against `training_target` on 200+ rows) to assemble shuffled, label-noised, ask-dropped batches directly as integer tensors in `< 1 ms`.
- **Per-epoch validation and rule-breaking log (`AGENTS.md` "Text diffusion training logs"):**
  - Fixed-seed validation loss on `4,368` val rows (`reps = 2` stratified `t` draws with common random numbers, exact labels).
  - Every epoch (including epoch 0 before training), sample `64` teams from the EMA weights with a fixed seed at `ask = 0.531` (note: `ask_text(0.531)` formats to `0.53`), `guidance = 2.0`, unconstrained (`[MASK]` forbidden only), judge with `inplace_prompt_grid.judge` + `rule_breaks` + Showdown validator, log overall `illegal_share`, `unreadable_share`, and every rule in `inplace_prompt_grid.RULES` into the run JSON and Weights & Biases (`rule_shares/<rule>`).

---

## 4. Sampling Recipe Parity

Cross-checked against `code/scripts/masked_diffusion_sampler.py`, `code/scripts/masked_diffusion_memory_bench.py`, `code/scripts/masked_lora_trainer.py`, `code/src/diffusion84.py`, `code/src/sampler84.py`, `ZHZisZZ/dllm@ca176752` (`dllm/core/samplers/mdlm.py`), and MDLM SUBS (`kuleshov-group/mdlm/diffusion.py:261-277`):

| Setting | Pinned Default | Parity / Rationale |
| --- | --- | --- |
| **Logit shift & start token** | `right_shift = False`, `start_token = False` | Verified zero shift on `ModernBertForMaskedLM`; no `[CLS]`/`[SEP]`. |
| **Window / block size** | `block_length = None` (whole sequence) | Matches `SHARED_SAMPLER` and project rule `no-block-diffusion-models.md`. |
| **Pass count (`steps`)** | **`128`** for all 5 evals and L4/A100 per-epoch legality (`64` allowed for fast local MPS smoke; `324` reserved as post-17M ablation) | Matches `SHARED_SAMPLER.steps = 128` (`2–3` of `324` slot tokens/pass via `schedule(324, 128)`). On Mask Lab tasks with `M < 128` masks, `schedule(M, 128)` automatically drops zero steps and runs `M` passes (`6` for 1 item, `54` for 1 Pokémon). |
| **Fill order** | **`confidence`** (`low_confidence` remasking: top-probability mask positions committed first) | Matches `SHARED_SAMPLER` and `dllm` `MDLMSampler`. Reserve `random` order (LLaDA Alg. 4 / MDLM ancestral) as a post-17M ablation (map #499). Keep `eos_gate_ids = ()` as baseline; note `eos_gate_ids = (50283,)` as a diagnostic knob if early `[PAD]` commits cause slot truncation. |
| **Temperature & draw** | `temperature = 1.0`, `top_p = None`, float32 Gumbel-max (`gumbel_argmax`) | Matches `SHARED_SAMPLER` and `diffusion84.py` (never `0.0`, which collapses diversity). |
| **Forbidding `[MASK]` logits** | Set `logits[:, :, 50284] = -inf` **after** CFG subtraction | Enforces MDLM SUBS constraint #1 (`_subs_parameterization:263`). Applying `-inf` *after* `uncond + g * (cond - uncond)` prevents `(-inf) - (-inf) = NaN`. Do not suppress any other token so unconstrained legality remains unconstrained. |
| **Carry-over** | Monotonic carry-over (committed tokens never remasked or overwritten) | Enforces MDLM SUBS constraint #2 (`_subs_parameterization:274-276`), already enforced structurally by `masked_diffusion_memory_bench.fill`. |
| **Classifier-Free Guidance (CFG)** | **Ask-only CFG, `guidance = 2.0`** (`z = log_p_uncond + 2.0 * (log_p_cond - log_p_uncond)`), between `Target win rate vs top meta teams: <ask:.2f>.` and `Target win rate vs top meta teams: unknown.` | **Scale convention:** project `guidance = 2.0` (`diffusion84.py` / `sampler84.py`) equals `dllm` `cfg_scale = 1.0` (`un + (cfg_scale + 1) * (cond - un)`). **Branch construction:** Do *not* use `dllm`'s full-prompt masking (`un_x[unmasked_index] = mask_id`), because our model is trained with 15% ask-only dropout to `unknown`. Batch `[x_cond (644), right_pad_2(x_uncond (642))]` as `[2B, 644]` (`attention_mask[B:, -2:] = 0`), project `head`+`decoder` **only at each branch's own slot indices** (`slots_cond` vs `slots_uncond = slots_cond - 2`), take `log_softmax(..., dim=-1)` in `float32`, apply CFG, then mask out `50284`. For unconditioned evals (`ask = None`, e.g., held-out likelihood or Mask Lab with `ask = None`), run single-branch (`guidance = 1.0`). |

---

## 5. Local Verification and Smoke-Decode Results (M4 Pro MPS)

All checks ran read-only with `~/.local/share/vgc-pilot-runtime/venv-dlm/bin/python`:

### A. 200-row JSON infill round-trip on `lossdata84_foul_play_ridge_214k.npz`
- `slot_lengths(tokenizer)`: `{'species': 10, 'item': 6, 'ability': 5, 'nature': 3, 'moves': 6, 'statPoints': 1}` → `54` slot tokens/Pokémon × `6` = **`324` maskable slot tokens** (zero BPE quote crossings).
- **200/200 passed** (`3.43 s`) for **all three modes**: (1) all-6-Pokémon masked with actual training win-rate ask, (2) all-6-Pokémon masked with `ask = None` (`unknown`), and (3) random Mask Lab tasks across all 6 task families (`items`, `abilities`, `moves`, `natures`, `stats`, `pokemon`).
- Exact sequence lengths:
  - All-6 conditioned (checked across all `101` asks `0.00`..`1.00`): **`644` tokens** (`33` format/rules + `13` ask + `598` team = `320` fixed scaffold + `324` slots).
  - All-6 unconditioned (`unknown`): **`642` tokens** (`33` format/rules + `11` ask + `598` team = `318` fixed scaffold + `324` slots).
  - Slot-pad (`[PAD]=50283`) share inside the `324` slots: `min = 131`, **`mean = 149.5` (`46.1%`)**, `max = 172`.
  - Random Mask Lab task lengths: `min = 474`, `mean = 520.7`, `max = 644`.

### B. `ettin-encoder-17m` forward + backward + AdamW latency and peak MPS memory (`seq = 644`)

Measured on M4 Pro MPS (`2` warmup steps + `5` timed synchronized steps, all 6 Pokémon masked):

| Mode | Batch `B` | Step Time (ms) | Throughput (rows/s) | Active Alloc (MiB) | Driver Peak (MiB) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Pure `fp32` (full 644-pos head) | 4 | 184.5 | 21.7 | 261.5 | 3,483.4 | Exact; logit tensor `[B, 644, 50368]` dominates peak |
| Pure `fp32` (full 644-pos head) | 8 | 385.3 | 20.8 | 261.5 | 5,485.1 | Linear scaling |
| Pure `fp32` (full 644-pos head) | 16 | 770.0 | 20.8 | 261.6 | 10,070.3 | Fits under 17.76 GiB MPS cap |
| **Pure `fp32` + sparse masked-token head** | **4** | **146.1** | **27.4** | 1,574.7 | **3,278.7** | **Recommended local MPS smoke mode** |
| **Pure `fp32` + sparse masked-token head** | **8** | **146.6** | **54.6** | 1,694.0 | **5,393.0** | **2.6× faster than full head** |
| **Pure `fp32` + sparse masked-token head** | **16** | **273.8** | **58.4** | 2,029.0 | **7,859.2** | **2.8× faster, −2.21 GiB driver peak, exact parity (`loss_diff=9.54e-7`)** |
| `fp32 + amp_bf16` (unpatched — **do not use on MPS**) | 4 / 8 / 16 | 188.8 / 391.7 / 787.6 | 21.2 / 20.4 / 20.3 | 261.5 | 3,209 / 6,275 / 11,462 | Corrupted RoPE (`max_diff = 26.16`) and slower on MPS |
| `fp32 + amp_bf16 + grad_ckpt(use_reentrant=False)` | 4 / 8 / 16 | 212.1 / 433.7 / 869.7 | 18.9 / 18.4 / 18.4 | 261.5 | 4,527 / 5,487 / 10,430 | `grad_ckpt` verified clean (`use_reentrant=False`), ~11% overhead |

### C. Small-sample smoke decode of pretrained `ettin-encoder-17m` (`AGENTS.md` #3)

Decoded 3 representative masks with `right_shift=False`, `temperature=1.0`, `[MASK]` forbidden (`mask_left = 0` on all 3):
- **`single-item` (`6` masks, `16` steps):** `['item":"Charizardite Y']` (`pad_emitted = 0`) — confirms zero-shift JSON context comprehension and pretrained Pokémon Mega Stone knowledge, while breaking out of quotes because the base model has never been trained to emit `[PAD]` in unused slot tail positions.
- **`whole-pokemon` (`54` masks, `54` steps):** `['Corruption","State","item":"Reachement', 'Reachement","Sash', 'Unnerve","Nature', 'Unnerve', ...]` (`pad_emitted = 0`) — emits recognizable Pokémon keywords (`Sash`, `Unnerve`, `Nature`) but repeats and emits zero `[PAD]`.
- **`all-6-pokemon` (`324` masks, `64` steps):** `['1:1:1::1:1', '1:1::1', 'of:1:1', 'ofofof', 'p1:1.1', 'p1:1.1']` (`pad_emitted = 0`) — classic high-mask (`t = 1`) repetition collapse of a 30%-MLM encoder before MDLM fine-tuning.

---

## Primary Sources

- Hugging Face Hub checkpoints & model cards (queried 2026-11-30): [`jhu-clsp/ettin-encoder-17m@98760745`](https://huggingface.co/jhu-clsp/ettin-encoder-17m/tree/987607455c61e7a5bbc85f7758e0512ea6d0ae4c), [`jhu-clsp/ettin-encoder-68m@ac19ae4b`](https://huggingface.co/jhu-clsp/ettin-encoder-68m/tree/ac19ae4bc51093b31c475665ac872a936d056cc2), [`jhu-clsp/ettin-encoder-150m@45d08642`](https://huggingface.co/jhu-clsp/ettin-encoder-150m/tree/45d08642849e5c5701b162671ac811b7654bfd9f).
- Ettin paper & pretraining configs: Weller et al. (2025), *Seq vs. Seq: An Open Suite of Paired Encoders and Decoders* ([arXiv:2507.11412](https://arxiv.org/abs/2507.11412)); [`JHU-CLSP/ettin-encoder-vs-decoder/pretraining/configs/standard`](https://github.com/JHU-CLSP/ettin-encoder-vs-decoder/tree/main/pretraining/configs/standard).
- `ZHZisZZ/dllm` at `ca176752fbceec49c6b4777a2c18ae88e4eb10ed`: [`examples/bert/README.md`](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/examples/bert/README.md), [`examples/bert/sft.py`](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/examples/bert/sft.py), [`dllm/core/trainers/mdlm.py`](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/dllm/core/trainers/mdlm.py), [`dllm/core/samplers/mdlm.py`](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/dllm/core/samplers/mdlm.py), [`dllm/utils/configs.py`](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/dllm/utils/configs.py), [`dllm/utils/models.py`](https://github.com/ZHZisZZ/dllm/blob/ca176752fbceec49c6b4777a2c18ae88e4eb10ed/dllm/utils/models.py).
- MDLM & MD4 primary sources: Sahoo et al. (2024), *Simple and Effective Masked Diffusion Language Models* ([arXiv:2406.07524](https://arxiv.org/abs/2406.07524); [`kuleshov-group/mdlm`](https://github.com/kuleshov-group/mdlm/blob/main/diffusion.py)); Shi et al. (2024), *Simplified and Generalized Masked Diffusion for Discrete Data* ([arXiv:2406.04329](https://arxiv.org/abs/2406.04329)).
- Installed `transformers==4.57.3`: `transformers/models/modernbert/modeling_modernbert.py` (lines `203`, `271–278`, `647–676`, `842–943`, `963–1110`).
- Project codebase: `code/scripts/masked_diffusion_text.py`, `code/scripts/masked_diffusion_sampler.py`, `code/scripts/masked_diffusion_memory_bench.py`, `code/scripts/masked_lora_trainer.py`, `code/scripts/inplace_prompt_grid.py`, `code/src/diffusion84.py`, `code/src/sampler84.py`, `code/src/lr_schedule84.py`, `code/docs/foul-play-ridge-84-fields.md`.
