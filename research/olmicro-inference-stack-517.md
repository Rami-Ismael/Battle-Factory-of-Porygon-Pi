# Research Report — Ticket #517: Olmicro 275M–2.7B Inference Stack, Throughput, and Cloud Budget

**Ticket:** [Rami-Ismael/Battle-Factory-of-Porygon-Pi#517](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/517) (child of map [#515](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515), blocking pre-registration [#519](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/519))  
**Date:** 2026-11-30  
**Scope:** Primary-source verification of the `allenai/olmicro` inference stack (`275M`–`2.7B`), Hugging Face branch revision footprint (`60`–`75` checkpoints), local M4 Pro MPS vs. Modal vs. Google Cloud performance/fidelity/cost, and an itemized execution plan inside the **$25.00** combined GCP+Modal budget cap.

---

## Executive Recommendation (Result-First)

1. **Recommended Cloud Platform & GPU:** **Modal `A100-40GB`** (`$0.000583/s` GPU + `$0.000088/s` for 4 vCPU & 16 GiB RAM = **`$2.42/hr` all-in**), with **Modal `L40S`** (`$2.27/hr` all-in) as the drop-in fallback if A100 capacity is temporarily constrained.
   - **Why A100-40GB beats cheaper hourly GPUs on Modal:** Olmicro's 4:1 Gated DeltaNet (GDN) layers keep a **48 MiB/seq fp32 recurrent state** on `2.7B`. Decode throughput is memory-bandwidth bound, and Modal's fixed host charge (`$0.32/hr`) penalizes slower GPUs (`L4` at `300 GB/s` costs **`$4.84`** for 75 checkpoints vs. `A100-40GB` at `1,555 GB/s` costing **`$4.35`** in less than half the time). Modal also ships **NVIDIA Driver `610.57.04` / CUDA `13.3`**, matching `torch==2.11.0` + `vllm==0.25.1` natively, and `A100` is the exact GPU Ai2 verified for conversion parity (`olmo-core` vs. `transformers` bit-identical; `vLLM` `FLASH_ATTN` loss delta `≤ 3e-4`).
   - **Why not GCP Spot L4 (`g2-standard-4`) as primary:** GCP Spot L4 has the lowest raw compute rate (`~$1.92`–`$3.49` for 75 checkpoints), but requires installing `gcloud` (absent locally; `modal` is already at `/Users/ramiismael/.local/bin/modal`), manual CUDA 13 (`driver >= 580`) provisioning, Spot preemption resume logic, and 4.3–8.0 hours of serial execution—for only ~$2–$3 net savings over zero-ops, 5-way-parallel Modal A100-40GB (~35–60 min wall-clock).
   - **Why not GCP T4:** **Disqualified.** Turing (`sm_75`) lacks native `bfloat16` Tensor Cores and cannot run `FLASH_ATTN` (`sm_80+`).
   - **Role of local M4 Pro (`24 GB`, `17.76 GiB` MPS ceiling):** **$0 harness/parser unit tests on 1–2 `275M` checkpoints (`551 MB`) plus laptop Foul Play battles (#522)**—not the 60–75 checkpoint sweep. Without Linux/CUDA `flash-linear-attention`, `modeling_olmicro.py` falls back to a pure-PyTorch loop executing **63 sequential Python iterations per GDN layer** (>1,500 sequential Metal dispatches per prefill pass on `2.7B`), stretching 75 checkpoints to **~60–90+ hours** and 136–170 GB of home-network downloads.
2. **Recommended Runtime Stack:** Unified **vLLM `0.25.1` + `olmicro-vllm-plugin` + `olmicro-transformers-plugin`** on Python `3.12`, `torch==2.11.0`, `triton==3.6.0`, `transformers==5.15.1` (`>=5.12.1,<5.16`), `flash-linear-attention==0.5.2`, running **both** Layer 1 (`prompt_logprobs=0` or `1`, `max_tokens=1, detokenize=False`) and Layer 2 (`270` Mask Lab completions with continuous batching) in one checkpoint load.
   - **Three mandatory load-bearing flags:** `dtype="bfloat16"`, **`mamba_ssm_cache_dtype="float32"`** (vLLM's default `bf16` silently corrupts GDN outputs without error), and **`VLLM_USE_FLASHINFER_SAMPLER=0`** (avoids `nvcc` JIT compilation crash). Do **not** install `flash-attn-4` alongside vLLM (`apache-tvm-ffi` conflict).
   - **Subprocess isolation + ephemeral streaming cache:** Download each revision to container-local `/tmp/ckpt/<rev>` (`HF_HOME=/tmp/hf_cache`), evaluate in a short-lived subprocess (prevents vLLM EngineCore VRAM leaks across 15 sequential checkpoints), write compact results (~2–5 MB/ckpt) and shared `TRITON_CACHE_DIR` (~300 MB) to a free-tier Modal Volume, and immediately `rm -rf` the checkpoint weights (peak scratch disk `≤ 12 GB` even with 1-ahead async prefetch across 169.5 GB total transfer).
3. **Budget Verdict:** All **5 sizes × 15 checkpoints (75 checkpoints)** fit comfortably inside the **$25.00** combined cap:
   - **Baseline itemized Modal A100-40GB sweep + smoke tests + image/warmup:** **`$4.95`** core (`$6.77` incl. 35% contingency).
   - **2× pessimistic throughput stress test + 35% contingency (incl. optional Stage 2 intermediates):** **`$10.70`** — leaving **`$14.30`–`$18.23`** untouched for [#520](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/520) dataset tracing and unforeseen reruns.

---

## Compact Platform Comparison Table (75 Checkpoints = 5 Sizes × 15)

*Workload envelope per checkpoint (see Section 3): Layer 1 = `400k` prefill tokens (Showdown pastes + factual probes); Layer 2 = `270` Mask Lab tasks (`270k` prefill + `135k` decode tokens, avg `500` out tokens). All CUDA rows run vLLM `0.25.1` + `vllm_plugin` + `fla==0.5.2` (`bf16` weights, `fp32` GDN state) plus `18 s` engine init/ckpt, `250 MB/s` HF download, and `15 min` amortized one-time Triton compilation. Modal rates include `4 vCPU + 16 GiB RAM` (`$0.32/hr`). GCP rates include `100 GB PD-SSD` (`~$0.02/hr`).*

| Platform / GPU | VRAM / BW | Hourly Rate (All-in) | 2.7B Speed (s/ckpt) | 60 Ckpts (hrs / $) | 75 Ckpts Base (hrs / $) | 75 Ckpts 2× Stress ($) | Numerical Fidelity & Operational Fit |
|---|---|---|---|---|---|---|---|
| **Local M4 Pro (MPS)** | 17.76 GiB / 273 GB/s | `$0.00` | ~8,450 s (~141m) | ~60.3 h / `$0.00` | ~75.4 h / `$0.00` | `$0.00` (~150 h) | **No FLA/Triton** (63-iter Python loop/layer); untested MPS bf16; harness tests only |
| **Modal `A100-40GB` (Rec.)** | 40 GB / 1,555 GB/s | `$2.42/hr` (`$2.10` GPU) | **132 s** | 1.49 h / **`$3.60`** | **1.80 h / `$4.35`** | **`$6.73`** | **Best overall:** Ai2 parity GPU, CUDA 13.3 preinstalled, 5-way parallel (~40m wall), single `sm_80` cache |
| **Modal `L40S` (Fallback)** | 48 GB / 864 GB/s | `$2.27/hr` (`$1.95` GPU) | 159 s | 1.73 h / `$3.92` | 2.10 h / `$4.75` | `$7.66` | Near-parity cost & 48 GB VRAM; strong drop-in if A100-40GB queued |
| **Modal `A10`** | 24 GB / 600 GB/s | `$1.42/hr` (`$1.10` GPU) | 283 s | 2.58 h / `$3.65` | 3.16 h / `$4.48` | `$7.81` | Competitive for `≤810M`, but mixing `sm_86`+`sm_80` doubles Triton cache compiles |
| **Modal `L4`** | 24 GB / 300 GB/s | `$1.12/hr` (`$0.80` GPU) | 408 s | 3.52 h / `$3.93` | 4.34 h / `$4.84` | `$8.78` | Higher total cost than A100-40GB due to `+$0.32/hr` Modal CPU+RAM tax over 2.4× longer runtime |
| **Modal `A100-80GB`** | 80 GB / 2,039 GB/s | `$2.81/hr` (`$2.50` GPU) | 124 s | 1.41 h / `$3.97` | 1.70 h / `$4.78` | `$7.18` | Unnecessary VRAM for `≤2.7B` (`12.6 GiB` peak at B=64) |
| **GCP `L4` Spot** (`g2-std-4`) | 24 GB / 300 GB/s | `~$0.44/hr` (`~$0.42` VM) | 408 s | 3.52 h / `$1.56` | 4.34 h / `$1.92` | `$3.49` | Lowest raw $, but needs `gcloud`, manual CUDA 13 driver (`≥580`), Spot resume, +setup hrs |
| **GCP `L4` On-Demand** | 24 GB / 300 GB/s | `$0.73/hr` (`$0.71` VM) | 408 s | 3.52 h / `$2.56` | 4.34 h / `$3.15` | `$5.72` | No Spot risk, still slower serial wall-clock & VM setup overhead |
| **GCP `A100-40GB` Spot** | 40 GB / 1,555 GB/s | `~$1.95/hr` (`~$1.93` VM) | 132 s | 1.49 h / `$2.90` | 1.80 h / `$3.51` | `$5.44` | Preemption risk + manual VM/driver setup; saves `<$1` vs Modal |
| **GCP `A100-40GB` On-Dem.** | 40 GB / 1,555 GB/s | `$3.69/hr` (`$3.67` VM) | 132 s | 1.49 h / `$5.50` | 1.80 h / `$6.64` | `$10.29` | 52% more expensive than Modal `A100-40GB` |
| **GCP `T4` (`n1-std-4`)** | 16 GB / 320 GB/s | `$0.35`–`$0.73/hr` | N/A | Disqualified | Disqualified | Disqualified | **Turing `sm_75`: no native `bf16` Tensor Cores, no `FLASH_ATTN`** |

---

## 1. Exact Software Stack & Primary-Source Pins

Verified directly from `allenai/olmicro` (`main` branch: [`pyproject.toml`](https://github.com/allenai/olmicro/blob/main/pyproject.toml), [`docs/inference.md`](https://github.com/allenai/olmicro/blob/main/docs/inference.md), [`docs/evaluation.md`](https://github.com/allenai/olmicro/blob/main/docs/evaluation.md), [`plugins/transformers_plugin/pyproject.toml`](https://github.com/allenai/olmicro/blob/main/plugins/transformers_plugin/pyproject.toml), [`plugins/vllm_plugin/pyproject.toml`](https://github.com/allenai/olmicro/blob/main/plugins/vllm_plugin/pyproject.toml)) and PyPI wheel metadata:

| Component | Exact Pin / Requirement | Platform Scope | Primary-Source Notes & Gotchas |
|---|---|---|---|
| **Python** | `3.12` (`>=3.12,<3.14`) | All | `.python-version` is `3.12`; `3.14` breaks `numba`/vLLM deps (`docs/evaluation.md`). |
| **PyTorch** | `torch==2.11.0` | Linux CUDA / macOS | PyPI default Linux wheel pulls **CUDA 13.0** (`cuda-toolkit==13.0.2`, `nvidia-cudnn-cu13==9.19.0.56`), requiring **NVIDIA driver `>= 580`**. PyTorch also hosts `cu128`/`cu126` wheels at `download.pytorch.org/whl/cu128` if an older host driver is used. |
| **Transformers** | `transformers==5.15.1` (`>=5.12.1,<5.16`) | All | **Hard upper bound `<5.16`**: `5.16+` changed the cache API (`plugins/transformers_plugin/pyproject.toml:12`). Tested by Ai2: `5.12.1` and `5.15.1`. |
| **Triton** | `triton==3.6.0` | `sys_platform == 'linux'` | Required by `flash-linear-attention` and vLLM `TRITON_ATTN`. No macOS GPU support. |
| **Flash Linear Attention** | `flash-linear-attention==0.5.2` (pulls `fla-core==0.5.2`) | `sys_platform == 'linux'` | Provides fused Triton Gated DeltaNet kernels (`chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`, `ShortConvolution`, `FusedRMSNormGated`). Absent on macOS → triggers slow pure-PyTorch fallback (`modeling_olmicro.py:46–51, 510–517`). |
| **Hugging Face Hub / Safetensors** | `huggingface-hub>=1.28`, `safetensors>=0.6` | All | Required for `list_repo_refs`, `snapshot_download(..., revision=...)`, and fast Xet transfers. |
| **Olmicro HF Plugin** | `olmicro-transformers-plugin @ git+https://github.com/allenai/olmicro.git@<REF>#subdirectory=plugins/transformers_plugin` | All | Optional for standalone `transformers` (every HF branch ships identical `configuration_olmicro.py` + `modeling_olmicro.py` so `trust_remote_code=True` works), but **mandatory runtime dependency of `olmicro-vllm-plugin`** (must be pinned to the **same git ref**). |
| **vLLM + Olmicro Plugin** | `vllm==0.25.1` (`>=0.25,<0.26`) + `olmicro-vllm-plugin @ git+https://github.com/allenai/olmicro.git@<REF>#subdirectory=plugins/vllm_plugin` | `sys_platform == 'linux'` | Registers `OlmicroForCausalLM` automatically via `vllm.general_plugins` entry point; `vllm 0.25` shares `torch==2.11.0` + `transformers==5.15.1`. (Older `olmo-eval` uses `vllm==0.19.1` on `torch 2.10` with `--no-deps`, unnecessary for our custom runner.) |
| **Package Conflict to Avoid** | **Do NOT install `flash-attn-4`** | Linux CUDA | `flash-attn-4` and `vllm` conflict on `apache-tvm-ffi` (`README.md:134`). vLLM's bundled `FLASH_ATTN` (FA2 on `sm_80`/`sm_89`) or `TRITON_ATTN` works out of the box. |

### Load-Bearing Inference & Tokenizer Rules (from `docs/inference.md` & `modeling_olmicro.py`)

1. **`mamba_ssm_cache_dtype="float32"` in vLLM (Critical):** Keeps Gated DeltaNet recurrent state in `fp32`, matching training and `transformers`. vLLM's default (`bfloat16`) **silently alters outputs without raising an error** (`docs/inference.md:315`, `scripts/inference/vllm_generate.py:13`).
2. **`VLLM_USE_FLASHINFER_SAMPLER=0`:** Prevents vLLM's FlashInfer sampler from failing at startup when `nvcc` is absent on `PATH`; falls back to the PyTorch sampler with identical greedy/sampling outputs (`docs/inference.md:323–325`).
3. **`attention_backend="FLASH_ATTN"` (or `"TRITON_ATTN"`):** `FLASH_ATTN` matches Ai2's published evals on CUDA 13 (`driver >= 580`, `sm_80+`). If a host ever has an older driver, `TRITON_ATTN` requires no compiled attention kernels and matches parity (`docs/inference.md:317, 326–327`).
4. **Tokenizer (`TokenizersBackend`, No BOS):** Always load from the `allenai/olmicro-<size>-base` repo with `revision=rev` and `tokenizer_revision=rev` (`trust_remote_code=True` if not using `transformers_plugin`). Vocab is `100,278` (padded to `100,352`), `<|endoftext|> = 100257`, `<|pad|> = 100277`, **no BOS token**. Never load `allenai/Olmo-3-1025-7B` directly via `AutoTokenizer` on `transformers 5.15`—it falls back to `GPT2Tokenizer` with wrong digit/punctuation splits (`"2024"` split as `"20"+"24"` instead of `"202"+"4"`, `docs/inference.md:354–366`).
5. **Left-padding requirement in `transformers` (`modeling_olmicro.py:527`):** `# Requires LEFT padding to work correctly` — `apply_mask_to_padding_states` zeros padding states before the causal `ShortConvolution` and GDN recurrence. Batched `transformers` inference MUST set `tokenizer.padding_side = "left"`. (vLLM handles variable-length ragged batches natively without padding.)
6. **100,352-Vocab Logits Memory Trap in `transformers`:** In Layer 1 log-prob scoring, naively calling `torch.log_softmax(model(batch).logits.float(), dim=-1)` on `(B=32, L=1024, V=100352)` allocates **`13.15 GB`** for `logits.float()` alone (`~26.3 GB` peak with `log_softmax` intermediates), instantly OOM-ing 24 GB GPUs and the 17.76 GiB M4 Pro ceiling! Either use **vLLM `prompt_logprobs=0`/`1`** (streams log-probs without giant host/GPU tensors) or compute chunked `F.cross_entropy(..., reduction="none")` at `B <= 8` (`L <= 512`).

---

## 2. Architecture, Exact Safetensors Sizes, and 60–75 Revision Footprint

Verified via `src/olmicro/model.py`, `docs/checkpoints.md`, and live Hugging Face Hub API queries (`https://huggingface.co/api/models/allenai/olmicro-<size>-base/{refs,tree/main,tree/stage1-step0100000}` on 2026-11-30). All five models use a **4:1 GDN-to-full-attention hybrid** (layers `4, 9, 14, ...` are gated NoPE attention with per-head QK-norm, `head_dim=128`, `n_kv_heads=8`; remaining layers are GDN with `expand_v=2.0`, `conv_kernel=4`, `head_k=128`, `head_v=256`), SwiGLU FFN (`8 * d_model`), peri-norm RMSNorm, and untied embeddings (`vocab_size=100,352`).

| Size | Total / Non-Emb Params | Layout (`d` / `L` / GDN:Attn / `H`) | `model.safetensors` (exact bytes) | Full Rev. Size | Branches (`s1` / `s2` / `s3` / total incl. `main`) | Stage Finals (`s1` / `s2` / `s3`=`main`) |
|---|---|---|---|---|---|---|
| **275M** | 275.5M / 211.3M | `640` / `10` / `8:2` / `8` | `551,009,096 B` (**0.551 GB** / 0.513 GiB) | 0.558 GB | `163 / 39 / 10` (213) | `0161186` / `0038147` / `0047684` |
| **450M** | 454.2M / 377.1M | `768` / `15` / `12:3` / `8` | `908,366,216 B` (**0.908 GB** / 0.846 GiB) | 0.916 GB | `181 / 39 / 10` (231) | `0179814` / `0038147` / `0047684` |
| **810M** | 810.4M / 707.6M | `1024` / `15` / `12:3` / `16` | `1,620,742,432 B` (**1.621 GB** / 1.509 GiB) | 1.628 GB | `271 / 24 / 5` (301) | `0269926` / `0023842` / `0023842` |
| **1.4B** | 1,422.1M / 1,293.7M | `1280` / `20` / `16:4` / `16` | `2,844,265,376 B` (**2.844 GB** / 2.649 GiB) | 2.852 GB | `310 / 12 / 5` (328) | `0308433` / `0011921` / `0023842` |
| **2.7B** | 2,688.6M / 2,534.5M | `1536` / `30` / `24:6` / `16` | `5,377,293,216 B` (**5.377 GB** / 5.008 GiB) | 5.385 GB | `606 / 12 / 20` (639) | `0604266` / `0011921` / `0023842` |
| **Sum (1/size)** | — | — | **11.302 GB** (10.526 GiB) | 11.338 GB | **1,707 checkpoints** (1,712 refs) | — |

### Download & Cache Footprint Across 60 vs. 75 Revisions

- **Single-file safetensors across all stages:** Verified `stage1-step0100000` matches `main` byte-for-byte in weight file size (`551,009,096 B` for `275M`; `5,377,293,216 B` for `2.7B`); only `config.json` changes `max_position_embeddings` (`8192` in Stages 1–2 vs. `65536` in Stage 3/`main`).
- **Non-weight overhead is negligible & deduplicated:** Every revision contains `7.31 MB` of metadata/tokenizer/code (`tokenizer.json` = `7.14 MB`, `modeling_olmicro.py` = `48 KB`, `configuration_olmicro.py` = `8.6 KB`, `olmicro-banner.png` = `108 KB`), which are identical across branches and content-deduplicated by HF Hub cache.
- **Total unique safetensors download:**
  - **60 checkpoints (5 sizes × 12):** **`135.62 GB`** (`126.31 GiB`) total network transfer.
  - **75 checkpoints (5 sizes × 15):** **`169.53 GB`** (`157.88 GiB`) total network transfer.
- **Datacenter vs. laptop transfer time:** At a conservative `250 MB/s` datacenter pull from Hugging Face Hub (Modal/GCP), all 75 checkpoints take **`11.3 min`** total download time across 5 workers (`2.2 s` per `275M` ckpt up to `21.5 s` per `2.7B` ckpt)—and **`~0 s` net wall-clock** when overlapped with GPU compute via 1-ahead background prefetch. On home broadband (`~50 MB/s`), transferring 170 GB adds `~57 min` and burns local SSD capacity unless continuously purged.

---

## 3. Layer 1 & Layer 2 Workload Sizing, VRAM, and Numerical Fidelity

### Evaluation Workload Envelope per Checkpoint (Anchored to #515, #473, `team_completion_pipeline/`)

- **Layer 1 (Prefill / Log-Prob Scoring, no generation):**
  - Pre-2025 EV-based VGC Showdown pastes (`~500` pastes × `~300` tok = `150k` tok) + non-held-out Regulation M-B pastes (`~200` pastes × `~300` tok = `60k` tok; held-out teams 51–100 untouched) + Kandpal frequency-stratified & He forward-vs-reverse factual probes (`~2,000` prompts × `~60` tok = `120k` tok).
  - **Planning envelope:** **`400,000` prefill tokens / checkpoint** (covers `250k`–`500k` cleanly).
- **Layer 2 (Autoregressive Mask Lab Team Completion):**
  - Full Mask Lab grid from [#473](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/473) and `team_completion_pipeline/mask_lab_prepare.py`: **`270` paired tasks** (5 HPS starting teams × 54 masks across `stats`, `items`, `moves`, `pokemon`, `abilities`, `natures`, seed `22`).
  - Few-shot completion prompt (`~1,000` input tokens) + generated 6-Pokémon Showdown paste/JSON (`~350`–`450` tokens, capped at `max_new_tokens=512`).
  - **Planning envelope:** **`270,000` prefill tokens + `135,000` decode tokens / checkpoint** (conservative `500` avg output tokens/task).

### Exact VRAM Footprint (Weights + fp32 GDN Recurrent State + bf16 KV Cache)

Each GDN layer stores a recurrent state of shape `(n_heads, 128, 256)` in **`fp32` (4 B)** plus short conv1d buffers `(q, k, v)` of kernel width `4` in `bf16`. Each full-attention layer (1 in 5 layers) stores KV of `2 * 8 * 128 * 2 B = 4 KiB/token`.

| Model | Weights (`bf16`) | GDN `fp32` State / Seq | Conv1d State / Seq | Full-Attn KV / Seq (`L=2048`) | Total State / Seq (`L=2048`) | Peak VRAM `L2` (`B=32`) | Peak VRAM `L2` (`B=64`) | Fits 17.76 GiB M4 Pro? | Fits 24 GB (`L4`/`A10`)? | Fits 40 GB (`A100`)? |
|---|---|---|---|---|---|---|---|---|---|---|
| **275M** | 0.51 GiB | 8.0 MiB | 0.25 MiB | 16.0 MiB | **24.3 MiB** | 2.47 GiB | 3.53 GiB | Yes (`B≤16`) | Yes (`B=64+`) | Yes (`B=128+`) |
| **450M** | 0.85 GiB | 12.0 MiB | 0.38 MiB | 24.0 MiB | **36.4 MiB** | 3.18 GiB | 4.62 GiB | Yes (`B≤16`) | Yes (`B=64+`) | Yes (`B=128+`) |
| **810M** | 1.51 GiB | 24.0 MiB | 0.75 MiB | 24.0 MiB | **48.8 MiB** | 4.23 GiB | 6.06 GiB | Yes (`B≤16`) | Yes (`B=64+`) | Yes (`B=128+`) |
| **1.4B** | 2.65 GiB | 32.0 MiB | 1.00 MiB | 32.0 MiB | **65.0 MiB** | 5.88 GiB | 8.21 GiB | Yes (`B≤8`) | Yes (`B=64`) | Yes (`B=128`) |
| **2.7B** | 5.01 GiB | 48.0 MiB | 1.50 MiB | 48.0 MiB | **97.5 MiB** | 9.25 GiB | 12.60 GiB | Tight (`B≤4`–`8`) | Yes (`B=48`–`64`) | Yes (`B=96`–`128`) |

### Numerical Fidelity Across Backends

Verified from Ai2's V7 conversion parity suite ([`docs/verification.md`](https://github.com/allenai/olmicro/blob/testing/docs/verification.md), [`scripts/verify/check_conversion_parity.py`](https://github.com/allenai/olmicro/blob/testing/scripts/verify/check_conversion_parity.py)):

1. **`transformers` + `fla==0.5.2` (CUDA `bf16`, `A100`):** Highest fidelity—**99.93%–99.98% top-1 agreement** vs. `olmo-core` (**bit-identical on A100**), loss matches to `4` decimal places (`< 1e-4`).
2. **`vLLM 0.25.1` + `vllm_plugin` (`FLASH_ATTN`, `dtype="bfloat16"`, `mamba_ssm_cache_dtype="float32"`):** Matches Ai2's official `olmo-eval` stack—**98.65%–99.19% top-1 agreement**, **100% top-4 agreement**, and **`|Δloss| ≤ 3e-4` nats/token** vs. `olmo-core`. Using `prompt_logprobs=0` or `1` with `max_tokens=1, detokenize=False` gives exact sequence perplexity and target-token log-probs (verified pattern in `check_conversion_parity.py:130–150`).
3. **Local M4 Pro MPS (`transformers`, no `fla`):** `torch_chunk_gated_delta_rule` and `torch_recurrent_gated_delta_rule` (`modeling_olmicro.py:299–428`) upcast `q, k, v, beta, g` to `torch.float32`, so the GDN recurrence itself stays numerically sound in `fp32`. However, Ai2 never validated macOS MPS `bf16` matmul/RMSNorm numerics, and the **63-iteration sequential Python loop** (`for i in range(1, chunk_size):` with `.clone()` per row in `modeling_olmicro.py:344–347`) plus chunk loops makes prefill 10–60× slower than FLA Triton kernels, while static-batched HF `generate()` without CUDA graphs makes `2.7B` Layer 2 decode ~20–100× slower than vLLM on A100.

---

## 4. Cloud Pricing Sources & Platform Tradeoffs

### Verified Pricing Inputs (2026-11-30)

- **Modal ([modal.com/pricing](https://modal.com/pricing)):** Billed strictly per second with zero idle time. GPU rates: `T4 = $0.000164/s` (`$0.59/hr`), `L4 = $0.000222/s` (`$0.80/hr`), `A10 = $0.000306/s` (`$1.10/hr`), `L40S = $0.000542/s` (`$1.95/hr`), `A100-40GB = $0.000583/s` (`$2.10/hr`), `A100-80GB = $0.000694/s` (`$2.50/hr`). Container CPU & RAM accrue alongside GPU: `$0.0000131 / physical-core / s` + `$0.00000222 / GiB / s` (`4 cores + 16 GiB RAM = $0.0000879/s = $0.3165/hr`). Modal Volumes: `$0.09/GiB-month` with **first 1 TiB/month free**; ephemeral container disk up to **3.0 TiB**. Pre-installed NVIDIA driver **`610.57.04` / CUDA `13.3`**.
- **Google Cloud Compute Engine (`us-central1`, [cloud.google.com/compute/all-pricing](https://cloud.google.com/compute/all-pricing)):**
  - `g2-standard-4` (`1× L4`, 4 vCPU, 16 GB RAM): **`$0.7068/hr` On-Demand**, **`~$0.423/hr` Spot** (dynamic range `$0.27`–`$0.46/hr`).
  - `a2-highgpu-1g` (`1× A100-40GB`, 12 vCPU, 85 GB RAM): **`$3.67/hr` On-Demand**, **`~$1.93/hr` Spot** (range `$1.73`–`$2.10/hr`).
  - `a2-ultragpu-1g` (`1× A100-80GB`): **`$5.07/hr` On-Demand**.
  - `n1-standard-4 + 1× T4`: `$0.54`–`$0.73/hr` On-Demand / `$0.35`–`$0.41/hr` Spot (**disqualified** due to `sm_75` lacking `bf16` Tensor Cores and `FLASH_ATTN`).
  - Add `100 GB PD-SSD` (`~$0.02/hr`) + VM provisioning / driver installation (`≥580` for CUDA 13) + idle shutdown risk.

### Why `vLLM 0.25.1` Unified Beats Split `transformers + vLLM` (and When to Cross-Check)

- Running **both** Layer 1 (`prompt_logprobs=0` or `1`) and Layer 2 (`270` completions) inside a single `vLLM` instance per checkpoint avoids loading weights twice and guarantees zero left-padding bugs or `(B, L, 100352)` logits OOMs.
- **Recommended parity sanity check (`<$0.25`):** During the smoke test, score `275M@main` and `2.7B@main` Layer 1 pastes with **both** `vLLM` (`prompt_logprobs=0`) and `transformers + fla` (chunked `F.cross_entropy`, `use_cache=False`) on the same A100 container to confirm `|Δloss| ≤ 3e-4` on Pokémon Showdown pastes before launching the full 75-checkpoint sweep. (If [#518](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/518) adds any Layer 1 metric requiring full-vocab entropy over all `100,352` tokens, run that small probe subset with `transformers + fla` on the already-downloaded `/tmp/ckpt/<rev>` before deletion; it adds `<5 s/ckpt`.)

---

## 5. Recommended Execution Architecture, Batch Sizing, & Cache Cleanup

### Runtime Configuration (Modal `A100-40GB`, 1 Worker per Model Size = 5 Parallel Containers)

1. **Modal Image (`modal.Image.debian_slim(python_version="3.12")`):**
   - Pin exact versions: `torch==2.11.0`, `triton==3.6.0`, `transformers==5.15.1`, `flash-linear-attention==0.5.2`, `huggingface-hub>=1.28`, `safetensors>=0.6`, plus `olmicro-transformers-plugin` and `olmicro-vllm-plugin` pinned to the exact same `allenai/olmicro` commit SHA.
   - Set env vars in image: `VLLM_USE_FLASHINFER_SAMPLER=0`, `HF_HOME=/tmp/hf_cache`, `HF_XET_HIGH_PERFORMANCE=1`, `TRITON_CACHE_DIR=/vol/cache/triton_sm80`, `TORCHINDUCTOR_CACHE_DIR=/vol/cache/inductor_sm80`, `VLLM_CACHE_ROOT=/vol/cache/vllm_sm80`.
2. **Engine & Batch Sizing (all 5 sizes on `A100-40GB`):**
   - `LLM(model=local_dir, dtype="bfloat16", mamba_ssm_cache_dtype="float32", attention_backend="FLASH_ATTN", max_model_len=4096, gpu_memory_utilization=0.85, max_num_seqs=128, max_num_batched_tokens=16384, seed=22)` (use `max_num_seqs=64` if `L4`/`A10` fallback is ever used on `2.7B`).
   - **Layer 1:** Pass all Showdown pastes + factual probes as token-ID lists (`[{"prompt_token_ids": ids}, ...]`) with `SamplingParams(max_tokens=1, prompt_logprobs=1, detokenize=False)`.
   - **Layer 2:** Pass all `270` Mask Lab prompts in one `llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512, stop=...))` call so vLLM continuous batching saturates `A100-40GB` without static-batch tail waste.
3. **Subprocess Isolation & Ephemeral Revision Streaming (`≤ 12 GB` Peak Disk):**
   - Each size worker loops over its 12–15 assigned revisions (`stage1-step*`, `stage2` final, `stage3`/`main` final).
   - **1-ahead background prefetch thread** downloads revision `i+1` via `snapshot_download(repo, revision=rev, local_dir=f"/tmp/ckpt/{rev}", allow_patterns=["*.safetensors", "config.json", "tokenizer*.json", "*.py"])` while revision `i` runs on GPU.
   - Run `eval_one_checkpoint.py` via `subprocess.run(..., check=True)` per revision so vLLM's `EngineCore` exits cleanly and releases 100% of GPU VRAM between checkpoints.
   - Write compact outputs (`layer1_scores.parquet`, `layer2_completions.jsonl`, `meta.json` — `~3–5 MB/ckpt`, `<400 MB` total across 75 checkpoints) to `/vol/results/<size>/<rev>/` and call `vol.commit()`.
   - Immediately `shutil.rmtree(f"/tmp/ckpt/{rev}")` and clear `/tmp/hf_cache/hub/models--*` blobs for revision `i` before advancing.

---

## 6. Itemized Dollar Budget Estimate (75 Checkpoints Inside $25.00 Cap)

*All Modal costs calculated at verified `$2.42/hr` all-in (`$0.000583/s` A100-40GB + `$0.000088/s` 4 vCPU & 16 GiB RAM). Modal Volume storage (`<1 GiB` for results + Triton cache) is `$0.00` under the 1 TiB/mo free tier.*

| Line Item | Hardware / Scope | Baseline Time | Baseline Cost ($) | 2× Stress Cost ($) | Notes |
|---|---|---|---|---|---|
| **0. Local harness & parser tests** | Local M4 Pro (`275M@main`, 1 ckpt) | ~15 min | `$0.00` | `$0.00` | Verify tokenizer, Layer 1 math, Mask Lab parser, Showdown validator |
| **1. Image build + 2-ckpt smoke & parity test** | Modal `A100-40GB` (`275M` + `2.7B` `main`, vLLM vs HF) | 0.25 h | `$0.61` | `$1.00` | Populates shared `/vol/cache/triton_sm80` once; confirms `|Δloss| ≤ 3e-4` |
| **2. Sweep: `olmicro-275m-base` (15 ckpts)** | Modal `A100-40GB` (`45 s/ckpt` + 3m warmup) | 0.24 h | `$0.57` | `$0.80` | `8.27 GB` downloaded ephemerally |
| **3. Sweep: `olmicro-450m-base` (15 ckpts)** | Modal `A100-40GB` (`51 s/ckpt` + 3m warmup) | 0.26 h | `$0.63` | `$0.92` | `13.63 GB` downloaded ephemerally |
| **4. Sweep: `olmicro-810m-base` (15 ckpts)** | Modal `A100-40GB` (`61 s/ckpt` + 3m warmup) | 0.30 h | `$0.73` | `$1.10` | `24.31 GB` downloaded ephemerally |
| **5. Sweep: `olmicro-1.4b-base` (15 ckpts)** | Modal `A100-40GB` (`83 s/ckpt` + 3m warmup) | 0.40 h | `$0.96` | `$1.50` | `42.66 GB` downloaded ephemerally |
| **6. Sweep: `olmicro-2.7b-base` (15 ckpts)** | Modal `A100-40GB` (`132 s/ckpt` + 3m warmup) | 0.60 h | `$1.45` | `$2.39` | `80.66 GB` downloaded ephemerally; bounds parallel wall-clock (~36–60m) |
| **7. Modal Volume storage (`results` + `triton_sm80`)** | Modal Volume (`<1 GiB` total) | — | `$0.00` | `$0.00` | Free inside 1 TiB/month allowance |
| **Subtotal — Core 75-Checkpoint Inference Sweep** | **5 sizes × 15 ckpts (`169.5 GB` streamed)** | **2.05 GPU-h** | **`$4.95`** | **`$7.71`** | **60-ckpt sweep (12/size) is `$4.21` base / `$6.40` stress** |
| **8. Contingency (retries + optional Stage 2 follow-ups, ~35%)** | Modal `A100-40GB` (~15 extra ckpts / debug) | 0.75 h | `$1.82` | `$2.99` | Covers Stage 2 intermediate checks if `s1→s2` jumps sharply (#515) |
| **Total Inference Allocation (#521)** | **Modal `A100-40GB`** | **2.80 GPU-h** | **`$6.77`** | **`$10.70`** | **27%–43% of `$25.00` cap** |
| **Remaining Headroom for #520 Dataset Trace & Buffer** | **GCP + Modal combined** | — | **`$18.23`** | **`$14.30`** | **Combined cap = `$25.00` (local Foul Play battles in #522 = `$0.00`)** |

---

## Primary Sources Cited

1. `allenai/olmicro` repository (`main` branch): [`pyproject.toml`](https://github.com/allenai/olmicro/blob/main/pyproject.toml), [`README.md`](https://github.com/allenai/olmicro/blob/main/README.md), [`docs/inference.md`](https://github.com/allenai/olmicro/blob/main/docs/inference.md), [`docs/evaluation.md`](https://github.com/allenai/olmicro/blob/main/docs/evaluation.md), [`docs/checkpoints.md`](https://github.com/allenai/olmicro/blob/main/docs/checkpoints.md), [`src/olmicro/model.py`](https://github.com/allenai/olmicro/blob/main/src/olmicro/model.py), [`src/olmicro/recipes.py`](https://github.com/allenai/olmicro/blob/main/src/olmicro/recipes.py), [`src/olmicro/checkpoints.py`](https://github.com/allenai/olmicro/blob/main/src/olmicro/checkpoints.py), [`scripts/inference/vllm_generate.py`](https://github.com/allenai/olmicro/blob/main/scripts/inference/vllm_generate.py), [`plugins/transformers_plugin/pyproject.toml`](https://github.com/allenai/olmicro/blob/main/plugins/transformers_plugin/pyproject.toml), [`plugins/transformers_plugin/src/transformers_plugin/modeling_olmicro.py`](https://github.com/allenai/olmicro/blob/main/plugins/transformers_plugin/src/transformers_plugin/modeling_olmicro.py), [`plugins/vllm_plugin/pyproject.toml`](https://github.com/allenai/olmicro/blob/main/plugins/vllm_plugin/pyproject.toml), [`plugins/vllm_plugin/src/vllm_plugin/olmicro.py`](https://github.com/allenai/olmicro/blob/main/plugins/vllm_plugin/src/vllm_plugin/olmicro.py).
2. `allenai/olmicro` (`testing` branch): [`docs/verification.md`](https://github.com/allenai/olmicro/blob/testing/docs/verification.md), [`scripts/verify/check_conversion_parity.py`](https://github.com/allenai/olmicro/blob/testing/scripts/verify/check_conversion_parity.py).
3. Hugging Face Hub API (`2026-11-30`): `allenai/olmicro-{275m,450m,810m,1.4b,2.7b}-base` (`/refs`, `/tree/main`, `/tree/stage1-step0100000`, `/raw/main/config.json`).
4. PyPI JSON API (`2026-11-30`): `torch==2.11.0`, `transformers==5.15.1`, `flash-linear-attention==0.5.2`, `fla-core==0.5.2`, `vllm==0.25.1`.
5. Modal Pricing & Docs: [modal.com/pricing](https://modal.com/pricing), Modal GPU container driver (`610.57.04` / CUDA `13.3`) and storage docs (3.0 TiB ephemeral disk; 1 TiB/mo free Volume tier, `$0.09/GiB-mo` thereafter).
6. Google Cloud Compute Engine Pricing (`us-central1`): [cloud.google.com/compute/all-pricing](https://cloud.google.com/compute/all-pricing) (`g2-standard-4` L4, `a2-highgpu-1g` A100-40GB, `a2-ultragpu-1g` A100-80GB, `n1-standard-4 + T4`).
7. Project baselines: Map [#515](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/515), Mask Lab [#473](https://github.com/Rami-Ismael/Battle-Factory-of-Porygon-Pi/issues/473), and `team_completion_pipeline/mask_lab_prepare.py`.
