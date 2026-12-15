"""Evaluate chat/instruction-tuned and thinking Hugging Face LLMs on Pokémon VGC tasks via Google Colab.

Supports multiple model families (OLMo 3 Instruct/Think, Qwen3.5 9B/27B/35B-A3B, Qwen3, etc.)
via offline vLLM batch generation (Pattern B, `vllm.LLM.generate`) or Hugging Face `transformers`.
Handles official pre-quantized checkpoints (`auto`) and runtime quantization (`fp8`, `bitsandbytes`,
etc.), hybrid `enable_thinking` chat templates, official sampling presets, text-only serving of
multimodal checkpoints (`--language-model-only`), real NVML GPU memory peak tracking, and idempotent
detached Colab execution.

Usage:
    # 1. Qwen3.5 9B — thinking precise/structured/coding (Pattern B, offline vLLM)
    python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo Qwen/Qwen3.5-9B --session qwen35_9b_721 --gpu A100 --engine vllm \
        --sampling-preset qwen35_think_precise --think-budget 32768 --answer-tokens 512 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/qwen35_eval_721/qwen35_9b_think_precise --smoke --keep-session

    # 2. Qwen3.5 27B official FP8 — thinking general mode (auto-detects official FP8 & language_model_only)
    python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo Qwen/Qwen3.5-27B-FP8 --session qwen35_27b_721 --gpu A100 --engine vllm \
        --sampling-preset qwen35_think_general --think-budget 32768 --answer-tokens 512 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/qwen35_eval_721/qwen35_27b_think_general

    # 3. Qwen3.5 9B — non-thinking general mode (enable_thinking=False)
    python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo Qwen/Qwen3.5-9B --session qwen35_9b_721 --gpu A100 --engine vllm \
        --sampling-preset qwen35_nonthink_general --max-new-tokens 512 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/qwen35_eval_721/qwen35_9b_nonthink_general
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from colab_transport import ColabSession, SubprocessColabCli, log

REMOTE_WORK = "/content/olmo3_chat_eval"

QUANTIZATION_CHOICES: tuple[str, ...] = (
    "auto",
    "none",
    "fp8",
    "bitsandbytes",
    "awq",
    "gptq",
    "compressed-tensors",
)

# Official model-card sampling presets. Any explicit CLI flag overrides the preset field.
SAMPLING_PRESETS: dict[str, dict[str, Any]] = {
    "custom": {
        "thinking_mode": "auto",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    # Qwen3.5 official model-card settings (Qwen/Qwen3.5-9B, Qwen/Qwen3.5-27B, Qwen/Qwen3.5-35B-A3B)
    "qwen35_think_precise": {
        "thinking_mode": "on",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "qwen35_think_general": {
        "thinking_mode": "on",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
    "qwen35_nonthink_general": {
        "thinking_mode": "off",
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
    # Qwen3 official model-card settings
    "qwen3_think": {
        "thinking_mode": "on",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "qwen3_nonthink": {
        "thinking_mode": "off",
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    # OLMo 3 official defaults
    "olmo3_instruct": {
        "thinking_mode": "off",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "olmo3_think": {
        "thinking_mode": "on",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": -1,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
}


def strip_special_strings(text: str, special_tokens: Sequence[str] = ()) -> str:
    """Remove special tokens (e.g. <|im_end|>, <|endoftext|>) while preserving <think> tags."""
    out = text
    for tok_str in sorted(set(special_tokens), key=len, reverse=True):
        if not tok_str or tok_str in ("<think>", "</think>"):
            continue
        out = out.replace(tok_str, "")
    return out


def extract_answer(
    raw_text: str, is_think: bool, special_tokens: Sequence[str] = ()
) -> tuple[str, str, bool]:
    """Split <think>...</think> reasoning from final answer and strip markdown fences/special tokens.

    Works both when the prompt pre-fills `<think>\\n` (OLMo 3 Think, Qwen3.5) and when the model
    emits both `<think>` and `</think>` in the completion (Qwen3).
    """
    cleaned_raw = strip_special_strings(raw_text, special_tokens)
    thought = ""
    body = cleaned_raw
    hit_close = False
    if is_think:
        if "</think>" in cleaned_raw:
            hit_close = True
            parts = cleaned_raw.split("</think>", 1)
            thought = parts[0].replace("<think>", "").strip()
            body = parts[1].strip()
        else:
            thought = cleaned_raw.replace("<think>", "").strip()
            body = ""
    elif "</think>" in cleaned_raw:
        # Handle models that still emit an empty/residual </think> prefix in non-thinking mode
        parts = cleaned_raw.split("</think>", 1)
        body = parts[1].strip()
    m = re.search(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", body, flags=re.S)
    cleaned = m.group(1).strip() if m else body.strip()
    return thought, cleaned, hit_close


def resolve_sampling_config(args: argparse.Namespace) -> dict[str, Any]:
    """Merge selected sampling preset with any explicit CLI overrides."""
    preset_name = args.sampling_preset
    if preset_name not in SAMPLING_PRESETS:
        raise ValueError(f"Unknown --sampling-preset {preset_name!r}; expected one of {sorted(SAMPLING_PRESETS)}")
    cfg = dict(SAMPLING_PRESETS[preset_name])
    for key in (
        "thinking_mode",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
    ):
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


def validate_runtime_args(args: argparse.Namespace, sampling: dict[str, Any]) -> None:
    """Fail fast locally before provisioning paid Colab GPUs."""
    if args.n_samples < 1:
        raise ValueError("--n-samples must be >= 1")
    if args.engine == "vllm":
        if args.n_samples > 1 and float(sampling["temperature"]) <= 0.0:
            raise ValueError("--engine vllm requires --temperature > 0.0 when --n-samples > 1")
    else:
        if args.n_samples > 1:
            raise ValueError("--n-samples > 1 is only supported with --engine vllm")
        if args.quantization not in ("auto", "none"):
            raise ValueError("--quantization overrides are only supported with --engine vllm")
        if args.kv_cache_dtype != "auto":
            raise ValueError("--kv-cache-dtype is only supported with --engine vllm")
        if args.language_model_only == "on":
            raise ValueError("--language-model-only on is only supported with --engine vllm")
    if not (0.1 <= args.gpu_memory_utilization <= 0.98):
        raise ValueError("--gpu-memory-utilization must be in [0.1, 0.98]")
    if args.tensor_parallel_size < 1:
        raise ValueError("--tensor-parallel-size must be >= 1")


REMOTE_WORKER_SCRIPT = r'''
import argparse, gc, inspect, json, os, re, subprocess, threading, time
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def _strip_special_strings(text: str, special_tokens: list[str]) -> str:
    out = text
    for tok_str in sorted(set(special_tokens), key=len, reverse=True):
        if not tok_str or tok_str in ("<think>", "</think>"):
            continue
        out = out.replace(tok_str, "")
    return out


def extract_answer(raw_text: str, is_think: bool, special_tokens: list[str]) -> tuple[str, str, bool]:
    """Split <think>...</think> reasoning from final Showdown answer and strip fences/special tokens."""
    cleaned_raw = _strip_special_strings(raw_text, special_tokens)
    thought = ""
    body = cleaned_raw
    hit_close = False
    if is_think:
        if "</think>" in cleaned_raw:
            hit_close = True
            parts = cleaned_raw.split("</think>", 1)
            thought = parts[0].replace("<think>", "").strip()
            body = parts[1].strip()
        else:
            thought = cleaned_raw.replace("<think>", "").strip()
            body = ""
    elif "</think>" in cleaned_raw:
        parts = cleaned_raw.split("</think>", 1)
        body = parts[1].strip()
    m = re.search(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", body, flags=re.S)
    cleaned = m.group(1).strip() if m else body.strip()
    return thought, cleaned, hit_close


class _NvmlPeakMonitor:
    """Background nvidia-smi sampler capturing true GPU memory peak across child vLLM processes."""

    def __init__(self, interval_sec: float = 1.0) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self.peak_used_mb: float | None = None
        self.total_mb: float | None = None
        self.n_samples: int = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _target_indices(self, n_gpus: int) -> list[int]:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not vis:
            return [0] if n_gpus > 0 else []
        idxs = []
        for part in vis.split(","):
            part = part.strip()
            if part.isdigit():
                i = int(part)
                if 0 <= i < n_gpus:
                    idxs.append(i)
        return idxs or ([0] if n_gpus > 0 else [])

    def _sample_once(self) -> None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            )
            rows = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
            if not rows:
                return
            idxs = self._target_indices(len(rows))
            used_vals = []
            total_vals = []
            for idx in idxs:
                used_s, total_s = [x.strip() for x in rows[idx].split(",", 1)]
                used_vals.append(float(used_s))
                total_vals.append(float(total_s))
            used = max(used_vals)
            total = max(total_vals)
            self.total_mb = total
            self.n_samples += 1
            if self.peak_used_mb is None or used > self.peak_used_mb:
                self.peak_used_mb = used
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self._interval)

    def __enter__(self):
        self._sample_once()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=3.0)
        self._sample_once()


def _detect_model_properties(hf_repo: str) -> dict:
    """Inspect Hugging Face config.json for context length, official quantization, and multimodal type."""
    info = {
        "architectures": [],
        "model_type": None,
        "max_position_embeddings": None,
        "official_quant_method": None,
        "is_multimodal": False,
    }
    try:
        cfg = AutoConfig.from_pretrained(hf_repo, trust_remote_code=False)
        archs = list(getattr(cfg, "architectures", None) or [])
        mtype = getattr(cfg, "model_type", None)
        text_cfg = getattr(cfg, "text_config", None) or cfg
        max_pos = getattr(text_cfg, "max_position_embeddings", None)
        qcfg = getattr(cfg, "quantization_config", None)
        qmethod = None
        if isinstance(qcfg, dict):
            qmethod = qcfg.get("quant_method") or qcfg.get("quantization_method")
        elif qcfg is not None:
            qmethod = getattr(qcfg, "quant_method", None)
        is_mm = (
            hasattr(cfg, "vision_config")
            or any("ConditionalGeneration" in a for a in archs)
            or (isinstance(mtype, str) and mtype in ("qwen3_5", "qwen2_5_vl", "qwen2_vl"))
        )
        info.update({
            "architectures": archs,
            "model_type": mtype,
            "max_position_embeddings": int(max_pos) if max_pos is not None else None,
            "official_quant_method": qmethod,
            "is_multimodal": bool(is_mm),
        })
    except Exception as exc:
        print(f"[warn] AutoConfig inspection failed for {hf_repo}: {exc}", flush=True)
    return info


def _resolve_is_think(hf_repo: str, thinking_mode: str, chat_template: str) -> bool:
    if thinking_mode == "on":
        return True
    if thinking_mode == "off":
        return False
    low = hf_repo.lower()
    if "think" in low:
        return True
    if "enable_thinking" in chat_template and "-base" not in low:
        return True
    return False


def _print_smoke(results: list[dict]) -> None:
    print("\n=== SMOKE EYE-READ DECODE ===", flush=True)
    for r in results:
        print(
            f"\n--- {r['task_id']} (sample={r.get('sample_idx', 0)}, new_tok={r['n_new_tokens']}, "
            f"eos={r['hit_eos']}, close_think={r['hit_close_think']}, forced={r['budget_forced']}) ---",
            flush=True,
        )
        if r["thought_text"]:
            print(f"[THOUGHT ({r['thought_chars']} ch)]: {r['thought_text'][:450]}...", flush=True)
        print(f"[ANSWER]:\n{r['answer_text'][:600]}", flush=True)


def _run_vllm(args, tasks, tok, rendered, eos_set, special_tokens, is_think, model_props, t0):
    from vllm import LLM, SamplingParams

    first_max = args.think_budget if (is_think and args.think_budget > 0) else args.max_new_tokens
    max_prompt_tok = max(len(tok.encode(p, add_special_tokens=False)) for p in rendered)
    desired_len = (
        args.max_model_len
        if args.max_model_len > 0
        else max(4096, max_prompt_tok + first_max + args.answer_tokens + 256)
    )
    native_max = model_props.get("max_position_embeddings")
    if native_max is not None and desired_len > native_max:
        print(
            f"[warn] Clamping max_model_len {desired_len} -> native max_position_embeddings {native_max}",
            flush=True,
        )
        max_model_len = native_max
    else:
        max_model_len = desired_len

    # Re-check effective first_max so we don't exceed max_model_len
    available_gen = max(64, max_model_len - max_prompt_tok - 16)
    if first_max > available_gen:
        print(f"[warn] Clamping first_max {first_max} -> {available_gen} to fit max_model_len={max_model_len}", flush=True)
        first_max = available_gen

    llm_kwargs = {
        "model": args.hf_repo,
        "dtype": "bfloat16",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": max_model_len,
        "tensor_parallel_size": args.tensor_parallel_size,
        "seed": args.seed,
        "disable_log_stats": False,
    }
    if args.kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype

    # Multi-model quantization routing:
    # - "auto": honor checkpoint's official quantization_config (e.g. Qwen3.5-27B-FP8) without overriding
    # - explicit ("fp8", "bitsandbytes", etc.): apply runtime quantization on unquantized weights,
    #   or respect checkpoint's official quantization_config if already pre-quantized.
    official_q = model_props.get("official_quant_method")
    active_quant = official_q or "none"
    if args.quantization not in ("auto", "none"):
        if official_q:
            print(
                f"[info] Checkpoint already ships official quantization_config ({official_q!r}); "
                f"honoring official config instead of overriding with --quantization {args.quantization!r}.",
                flush=True,
            )
            active_quant = official_q
        else:
            llm_kwargs["quantization"] = args.quantization
            if args.quantization == "bitsandbytes":
                llm_kwargs["load_format"] = "bitsandbytes"
            active_quant = args.quantization

    # Text-only serving for multimodal models (e.g. Qwen3.5 skips vision encoder to save VRAM)
    use_lm_only = (
        args.language_model_only == "on"
        or (args.language_model_only == "auto" and model_props.get("is_multimodal"))
    )
    lm_only_mode = "off"
    if use_lm_only:
        llm_sig = inspect.signature(LLM.__init__).parameters
        if "language_model_only" in llm_sig:
            llm_kwargs["language_model_only"] = True
            lm_only_mode = "language_model_only"
        elif "limit_mm_per_prompt" in llm_sig:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            lm_only_mode = "limit_mm_per_prompt_zero"
        print(f"[info] Multimodal checkpoint detected -> enabling text-only mode ({lm_only_mode})", flush=True)

    with _NvmlPeakMonitor(interval_sec=1.0) as nvml_mon:
        llm = LLM(**llm_kwargs)
        t_load = time.perf_counter() - t0
        sp_kwargs = {
            "n": args.n_samples,
            "max_tokens": first_max,
            "temperature": args.temperature,
            "top_p": args.top_p if args.temperature > 0.0 else 1.0,
            "top_k": args.top_k if args.temperature > 0.0 else -1,
            "min_p": args.min_p if args.temperature > 0.0 else 0.0,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
            "stop_token_ids": sorted(eos_set) if eos_set else None,
            "skip_special_tokens": False,
        }
        t_gen0 = time.perf_counter()
        outs = llm.generate(rendered, SamplingParams(**sp_kwargs))
        raw_rows = []
        need_force_idx = []
        for i, (t, o) in enumerate(zip(tasks, outs)):
            for s_idx, comp in enumerate(o.outputs):
                new_ids = list(comp.token_ids)
                hit_eos = comp.finish_reason == "stop"
                raw_text = comp.text
                row_i = len(raw_rows)
                raw_rows.append([t, s_idx, rendered[i], new_ids, hit_eos, raw_text, False])
                if is_think and args.think_budget > 0 and "</think>" not in raw_text:
                    need_force_idx.append(row_i)

        if need_force_idx:
            forced_prompts = [raw_rows[i][2] + raw_rows[i][5] + "\n</think>\n" for i in need_force_idx]
            ans_sp = SamplingParams(
                max_tokens=args.answer_tokens,
                temperature=args.temperature,
                top_p=args.top_p if args.temperature > 0.0 else 1.0,
                top_k=args.top_k if args.temperature > 0.0 else -1,
                min_p=args.min_p if args.temperature > 0.0 else 0.0,
                presence_penalty=args.presence_penalty,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
                stop_token_ids=sorted(eos_set) if eos_set else None,
                skip_special_tokens=False,
            )
            f_outs = llm.generate(forced_prompts, ans_sp)
            for k_idx, orig_i in enumerate(need_force_idx):
                comp = f_outs[k_idx].outputs[0]
                raw_rows[orig_i][3] = raw_rows[orig_i][3] + list(comp.token_ids)
                raw_rows[orig_i][4] = comp.finish_reason == "stop"
                raw_rows[orig_i][5] = raw_rows[orig_i][5] + "\n</think>\n" + comp.text
                raw_rows[orig_i][6] = True

        results = []
        for t, s_idx, _pstr, new_ids, hit_eos, raw_text, budget_forced in raw_rows:
            thought, answer, hit_close = extract_answer(raw_text, is_think, special_tokens)
            results.append({
                "task_id": t["task_id"],
                "sample_idx": s_idx,
                "arm": t["arm"],
                "format": t["format"],
                "n_visible": t["n_visible"],
                "n_hidden": t["n_hidden"],
                "n_new_tokens": len(new_ids),
                "hit_eos": hit_eos,
                "hit_close_think": (hit_close and not budget_forced) if is_think else None,
                "budget_forced": budget_forced if is_think else None,
                "thought_chars": len(thought),
                "thought_text": thought,
                "raw_text": _strip_special_strings(raw_text, special_tokens),
                "answer_text": answer,
            })
        t_gen = time.perf_counter() - t_gen0
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    nvml_peak_gb = (nvml_mon.peak_used_mb / 1024.0) if nvml_mon.peak_used_mb is not None else None
    meta = {
        "max_model_len": max_model_len,
        "active_quantization": active_quant,
        "language_model_only_mode": lm_only_mode,
        "nvml_peak_used_gb": round(nvml_peak_gb, 2) if nvml_peak_gb is not None else None,
    }
    return results, t_load, t_gen, len(tasks) * args.n_samples, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--engine", default="vllm", choices=("transformers", "vllm"))
    ap.add_argument("--sampling-preset", default="custom")
    ap.add_argument("--thinking-mode", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--kv-cache-dtype", default="auto", choices=("auto", "fp8"))
    ap.add_argument(
        "--quantization",
        default="auto",
        choices=("auto", "none", "fp8", "bitsandbytes", "awq", "gptq", "compressed-tensors"),
    )
    ap.add_argument("--language-model-only", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--strip-no-copy", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=521)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    payload = json.loads(args.tasks.read_text())
    all_tasks = payload["tasks"]
    if args.smoke:
        seen = set()
        tasks = []
        for t in all_tasks:
            if t["arm"] not in seen:
                seen.add(t["arm"])
                tasks.append(t)
    else:
        tasks = all_tasks

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    model_props = _detect_model_properties(args.hf_repo)
    tok = AutoTokenizer.from_pretrained(args.hf_repo)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    chat_template_str = str(getattr(tok, "chat_template", "") or "")
    has_enable_thinking = "enable_thinking" in chat_template_str
    is_think = _resolve_is_think(args.hf_repo, args.thinking_mode, chat_template_str)
    special_tokens = list(getattr(tok, "all_special_tokens", []) or [])

    try:
        gc_cfg = GenerationConfig.from_pretrained(args.hf_repo)
        eos_ids = gc_cfg.eos_token_id
    except Exception:
        eos_ids = tok.eos_token_id
    if isinstance(eos_ids, int):
        eos_set = {eos_ids}
    elif isinstance(eos_ids, list):
        eos_set = {int(x) for x in eos_ids}
    else:
        eos_set = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()

    rendered = []
    n_stripped = 0
    for t in tasks:
        uprompt = t["user_prompt"]
        if args.strip_no_copy:
            new_uprompt = uprompt.replace(" Do NOT simply copy a Pokémon from Example Team 1 or Example Team 2.", "")
            if new_uprompt != uprompt:
                n_stripped += 1
            uprompt = new_uprompt
        msgs = [{"role": "user", "content": uprompt}]
        ct_kwargs = {"add_generation_prompt": True, "tokenize": False}
        if has_enable_thinking:
            ct_kwargs["enable_thinking"] = is_think
        prompt_str = tok.apply_chat_template(msgs, **ct_kwargs)
        rendered.append(prompt_str)
    if args.strip_no_copy and n_stripped == 0:
        raise RuntimeError("--strip-no-copy was set, but 0 prompts matched the expected no-copy sentence.")

    if args.engine == "vllm":
        results, t_load, t_gen, bs, vllm_meta = _run_vllm(
            args, tasks, tok, rendered, eos_set, special_tokens, is_think, model_props, t0
        )
        nvml_peak_gb = vllm_meta["nvml_peak_used_gb"]
        peak_pct = round(100.0 * nvml_peak_gb / max(vram_total_gb, 1e-6), 1) if nvml_peak_gb is not None else None
        total_tok = sum(r["n_new_tokens"] for r in results)
        out_payload = {
            "schema_version": "chat_eval_raw_v2",
            "hf_repo": args.hf_repo,
            "engine": "vllm",
            "sampling_preset": args.sampling_preset,
            "thinking_mode": args.thinking_mode,
            "has_enable_thinking_template": has_enable_thinking,
            "strip_no_copy": bool(args.strip_no_copy),
            "is_think": is_think,
            "smoke": bool(args.smoke),
            "model_config": model_props,
            "sampling": {
                "n_samples": args.n_samples,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_p": args.min_p,
                "presence_penalty": args.presence_penalty,
                "repetition_penalty": args.repetition_penalty,
                "max_new_tokens": args.max_new_tokens,
                "think_budget": args.think_budget,
                "answer_tokens": args.answer_tokens,
                "max_model_len": vllm_meta["max_model_len"],
                "requested_quantization": args.quantization,
                "active_quantization": vllm_meta["active_quantization"],
                "kv_cache_dtype": args.kv_cache_dtype,
                "language_model_only_mode": vllm_meta["language_model_only_mode"],
                "seed": args.seed,
                "batch_size": bs,
                "eos_token_ids": sorted(eos_set),
            },
            "hardware": {
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_total_gb": round(vram_total_gb, 2),
                "vllm_gpu_memory_utilization": args.gpu_memory_utilization,
                "peak_nvml_used_gb": nvml_peak_gb,
                "peak_nvml_used_pct": peak_pct,
            },
            "timings_sec": {
                "load": round(t_load, 2),
                "generate": round(t_gen, 2),
                "total": round(time.perf_counter() - t0, 2),
                "total_new_tokens": total_tok,
                "tokens_per_sec": round(total_tok / max(t_gen, 1e-6), 1),
            },
            "results": results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
        print(
            f"EVAL_DONE {args.out_json} engine=vllm gen={t_gen:.1f}s tok={total_tok} "
            f"({total_tok/max(t_gen,1e-6):.1f} tok/s) nvml_peak={nvml_peak_gb}/{vram_total_gb:.2f}GB",
            flush=True,
        )
        if args.smoke:
            _print_smoke(results)
        return 0

    model = AutoModelForCausalLM.from_pretrained(
        args.hf_repo,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()
    t_load = time.perf_counter() - t0

    if args.batch_size > 0:
        bs = args.batch_size
    elif is_think:
        bs = 8 if vram_total_gb >= 36.0 else 2
    else:
        bs = 12 if vram_total_gb >= 36.0 else 4

    results = []
    t_gen0 = time.perf_counter()
    for start in range(0, len(tasks), bs):
        chunk_t = tasks[start : start + bs]
        chunk_p = rendered[start : start + bs]
        enc = tok(chunk_p, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to("cuda") for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        in_len = enc["input_ids"].shape[1]
        first_max = args.think_budget if (is_think and args.think_budget > 0) else args.max_new_tokens
        gen_kwargs = {
            "max_new_tokens": first_max,
            "do_sample": args.temperature > 0.0,
            "temperature": args.temperature if args.temperature > 0.0 else None,
            "top_p": args.top_p if args.temperature > 0.0 else None,
            "repetition_penalty": args.repetition_penalty,
            "eos_token_id": list(eos_set) if eos_set else None,
            "pad_token_id": tok.pad_token_id,
        }
        if args.temperature > 0.0 and args.top_k > 0:
            gen_kwargs["top_k"] = args.top_k
        if args.temperature > 0.0 and args.min_p > 0.0:
            gen_kwargs["min_p"] = args.min_p
        with torch.inference_mode():
            gen = model.generate(**enc, **gen_kwargs)
        chunk_raw = []
        need_force_idx = []
        for i, t in enumerate(chunk_t):
            new_ids = gen[i, in_len:].tolist()
            while new_ids and new_ids[-1] == tok.pad_token_id:
                new_ids.pop()
            hit_eos = bool(new_ids and new_ids[-1] in eos_set)
            raw_text = tok.decode(new_ids, skip_special_tokens=False)
            chunk_raw.append([t, chunk_p[i], new_ids, hit_eos, raw_text, False])
            if is_think and args.think_budget > 0 and "</think>" not in raw_text:
                need_force_idx.append(i)
        del gen, enc
        torch.cuda.empty_cache()

        if need_force_idx:
            forced_prompts = [
                chunk_raw[i][1] + _strip_special_strings(chunk_raw[i][4], special_tokens) + "\n</think>\n"
                for i in need_force_idx
            ]
            f_enc = tok(forced_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            f_enc = {k: v.to("cuda") for k, v in f_enc.items() if k in ("input_ids", "attention_mask")}
            f_in_len = f_enc["input_ids"].shape[1]
            f_kwargs = dict(gen_kwargs, max_new_tokens=args.answer_tokens)
            with torch.inference_mode():
                f_gen = model.generate(**f_enc, **f_kwargs)
            for k_idx, orig_i in enumerate(need_force_idx):
                ans_ids = f_gen[k_idx, f_in_len:].tolist()
                while ans_ids and ans_ids[-1] == tok.pad_token_id:
                    ans_ids.pop()
                ans_eos = bool(ans_ids and ans_ids[-1] in eos_set)
                ans_text = tok.decode(ans_ids, skip_special_tokens=False)
                chunk_raw[orig_i][2] = chunk_raw[orig_i][2] + ans_ids
                chunk_raw[orig_i][3] = ans_eos
                chunk_raw[orig_i][4] = chunk_raw[orig_i][4] + "\n</think>\n" + ans_text
                chunk_raw[orig_i][5] = True
            del f_gen, f_enc
            torch.cuda.empty_cache()

        for t, _pstr, new_ids, hit_eos, raw_text, budget_forced in chunk_raw:
            thought, answer, hit_close = extract_answer(raw_text, is_think, special_tokens)
            results.append({
                "task_id": t["task_id"],
                "sample_idx": 0,
                "arm": t["arm"],
                "format": t["format"],
                "n_visible": t["n_visible"],
                "n_hidden": t["n_hidden"],
                "n_new_tokens": len(new_ids),
                "hit_eos": hit_eos,
                "hit_close_think": (hit_close and not budget_forced) if is_think else None,
                "budget_forced": budget_forced if is_think else None,
                "thought_chars": len(thought),
                "thought_text": thought,
                "raw_text": _strip_special_strings(raw_text, special_tokens),
                "answer_text": answer,
            })
        print(
            f"[chat-eval] {args.hf_repo}: {min(start + bs, len(tasks))}/{len(tasks)} done "
            f"({time.perf_counter() - t_gen0:.1f}s)",
            flush=True,
        )

    t_gen = time.perf_counter() - t_gen0
    total_tok = sum(r["n_new_tokens"] for r in results)
    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)
    out_payload = {
        "schema_version": "chat_eval_raw_v2",
        "hf_repo": args.hf_repo,
        "engine": "transformers",
        "sampling_preset": args.sampling_preset,
        "thinking_mode": args.thinking_mode,
        "has_enable_thinking_template": has_enable_thinking,
        "strip_no_copy": bool(args.strip_no_copy),
        "is_think": is_think,
        "smoke": bool(args.smoke),
        "model_config": model_props,
        "sampling": {
            "n_samples": 1,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": args.max_new_tokens,
            "think_budget": args.think_budget,
            "answer_tokens": args.answer_tokens,
            "requested_quantization": args.quantization,
            "active_quantization": model_props.get("official_quant_method") or "none",
            "kv_cache_dtype": args.kv_cache_dtype,
            "language_model_only_mode": "off",
            "seed": args.seed,
            "batch_size": bs,
            "eos_token_ids": sorted(eos_set),
        },
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "vram_total_gb": round(vram_total_gb, 2),
            "peak_allocated_gb": round(peak_alloc_gb, 2),
            "peak_reserved_gb": round(peak_res_gb, 2),
            "peak_reserved_pct": round(100.0 * peak_res_gb / max(vram_total_gb, 1e-6), 1),
        },
        "timings_sec": {
            "load": round(t_load, 2),
            "generate": round(t_gen, 2),
            "total": round(time.perf_counter() - t0, 2),
            "total_new_tokens": total_tok,
            "tokens_per_sec": round(total_tok / max(t_gen, 1e-6), 1),
        },
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
    print(f"EVAL_DONE {args.out_json} peak_res={peak_res_gb:.2f}/{vram_total_gb:.2f}GB", flush=True)

    if args.smoke:
        _print_smoke(results)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def provision_and_setup(
    vm: ColabSession,
    gpu: str,
    tasks_path: Path,
    worker_local: Path,
    *,
    hf_repo: str,
    engine: str = "vllm",
    quantization: str = "auto",
) -> dict[str, Any]:
    """Provision/reuse Colab GPU session, upload worker + tasks, and ensure required packages."""
    order = [gpu, *[g for g in ("A100", "H100", "L4") if g != gpu]]
    prov = vm.provision(order, new_timeout=180)
    log(f"{'Reusing' if prov.reused else 'Provisioned'} Colab session {vm.name!r} (gpu={prov.gpu or gpu}).")
    vm.exec_python(f"import os; os.makedirs({REMOTE_WORK!r}, exist_ok=True)", remote_timeout=60, timeout=90, check=True)
    vm.upload(worker_local, f"{REMOTE_WORK}/worker.py")
    vm.upload(tasks_path, f"{REMOTE_WORK}/chat_tasks.json")
    want_vllm = engine == "vllm"
    want_bnb = quantization == "bitsandbytes"
    setup_py = f"""
import json, subprocess, sys, torch
want_vllm = {want_vllm!r}
want_bnb = {want_bnb!r}
hf_repo = {hf_repo!r}
is_qwen35 = 'qwen3.5' in hf_repo.lower() or 'qwen3_5' in hf_repo.lower()
if want_vllm:
    try:
        import vllm
        # Ensure vLLM is new enough for Qwen3.5 hybrid architectures when requested
        if is_qwen35:
            from vllm.model_executor.models.registry import ModelRegistry
            if 'Qwen3_5ForConditionalGeneration' not in ModelRegistry.get_supported_archs():
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'vllm', 'hf_xet'])
    except Exception:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'vllm', 'hf_xet'])
        import vllm
if want_bnb:
    try:
        import bitsandbytes
    except Exception:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'bitsandbytes'])
need_tf = False
try:
    import transformers
    if 'olmo-3' in hf_repo.lower() and not hasattr(transformers, 'Olmo3ForCausalLM'):
        need_tf = True
    if is_qwen35 and not hasattr(transformers, 'Qwen3_5ForConditionalGeneration'):
        need_tf = True
except Exception:
    need_tf = True
if need_tf:
    subprocess.check_call([
        sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
        'transformers>=4.57.3', 'accelerate>=1.5.0', 'huggingface_hub>=0.30.0', 'hf_xet'
    ])
    import importlib, transformers
    importlib.reload(transformers)
props = torch.cuda.get_device_properties(0)
vllm_ver = None
if want_vllm:
    import vllm as _v
    vllm_ver = getattr(_v, '__version__', 'installed')
print('SETUP_JSON:' + json.dumps({{
    'gpu': torch.cuda.get_device_name(0),
    'vram_gb': round(props.total_memory / (1024**3), 2),
    'transformers': transformers.__version__,
    'vllm': vllm_ver,
}}), flush=True)
"""
    res = vm.exec_python(setup_py, remote_timeout=540, timeout=570, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("SETUP_JSON:"):
            info = json.loads(line.split("SETUP_JSON:", 1)[1])
            log(f"[{vm.name}] Ready: {info}")
            return info
    raise RuntimeError(f"Setup failed:\n{res.stdout[-800:]}\n{res.stderr[-800:]}")


def _poll_detached_worker(vm: ColabSession, poll_py: str, max_wait_sec: int) -> int:
    """Poll a detached remote Colab worker until it writes its exit code or exits."""
    t_start = time.monotonic()
    last_line = ""
    while time.monotonic() - t_start < max_wait_sec:
        time.sleep(20)
        pres = vm.exec_python(poll_py, remote_timeout=60, timeout=90, check=False)
        info = None
        for ln in pres.stdout.splitlines():
            if ln.startswith("POLL_JSON:"):
                info = json.loads(ln.split("POLL_JSON:", 1)[1])
        if info is None:
            log(f"[{vm.name}] Poll retry (no POLL_JSON): {pres.stderr[-200:]}")
            continue
        tail = info.get("tail") or []
        if tail and tail[-1] != last_line:
            last_line = tail[-1]
            log(f"[{vm.name}] {last_line}")
        if info["rc"] is not None:
            return int(info["rc"])
        if not info["alive"]:
            return -1
    raise TimeoutError(f"[{vm.name}] Timed out after {max_wait_sec}s")


def build_worker_argv(
    args: argparse.Namespace, sampling: dict[str, Any], remote_out: str
) -> list[str]:
    """Construct exact CLI argument list for the remote worker process."""
    argv = [
        f"{REMOTE_WORK}/worker.py",
        "--tasks",
        f"{REMOTE_WORK}/chat_tasks.json",
        "--hf-repo",
        args.hf_repo,
        "--out-json",
        remote_out,
        "--engine",
        args.engine,
        "--sampling-preset",
        args.sampling_preset,
        "--thinking-mode",
        str(sampling["thinking_mode"]),
        "--kv-cache-dtype",
        args.kv_cache_dtype,
        "--quantization",
        args.quantization,
        "--language-model-only",
        args.language_model_only,
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--max-model-len",
        str(args.max_model_len),
        "--n-samples",
        str(args.n_samples),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--think-budget",
        str(args.think_budget),
        "--answer-tokens",
        str(args.answer_tokens),
        "--temperature",
        str(sampling["temperature"]),
        "--top-p",
        str(sampling["top_p"]),
        "--top-k",
        str(sampling["top_k"]),
        "--min-p",
        str(sampling["min_p"]),
        "--presence-penalty",
        str(sampling["presence_penalty"]),
        "--repetition-penalty",
        str(sampling["repetition_penalty"]),
        "--seed",
        str(args.seed),
        "--batch-size",
        str(args.batch_size),
    ]
    if args.strip_no_copy:
        argv.append("--strip-no-copy")
    if args.smoke:
        argv.append("--smoke")
    return argv


def build_detached_launch_script(
    worker_argv: list[str],
    remote_out: str,
    remote_log: str,
    remote_rc: str,
    remote_pid: str,
) -> str:
    """Build an idempotent remote launch script using base64 JSON payload (no nested quote fragility)."""
    runner_cfg = {
        "worker_argv": worker_argv,
        "remote_out": remote_out,
        "remote_log": remote_log,
        "remote_rc": remote_rc,
        "remote_pid": remote_pid,
    }
    runner_src = (
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        f"cfg = json.loads({json.dumps(runner_cfg)!r})\n"
        "env = dict(\n"
        "    os.environ,\n"
        "    PYTHONUNBUFFERED='1',\n"
        "    HF_HOME='/tmp/hf_ckpt_cache',\n"
        "    HF_XET_HIGH_PERFORMANCE='1',\n"
        "    TOKENIZERS_PARALLELISM='false',\n"
        "    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',\n"
        "    VLLM_WORKER_MULTIPROC_METHOD='spawn',\n"
        ")\n"
        "cmd = [sys.executable, '-u', *cfg['worker_argv']]\n"
        "with open(cfg['remote_log'], 'w') as lf:\n"
        "    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)\n"
        "Path(cfg['remote_rc']).write_text(str(proc.returncode))\n"
    )
    b64_runner = base64.b64encode(runner_src.encode("utf-8")).decode("ascii")
    return f"""
import base64, os, subprocess, sys
from pathlib import Path
pid_p = Path({remote_pid!r})
if pid_p.exists():
    try:
        existing_pid = int(pid_p.read_text().strip())
        proc_status = Path('/proc') / str(existing_pid) / 'status'
        is_zombie = proc_status.exists() and ('State:\\tZ' in proc_status.read_text(errors='ignore'))
        if not is_zombie:
            os.kill(existing_pid, 0)
            print(f'LAUNCHED_PID={{existing_pid}} (already_running)', flush=True)
            raise SystemExit(0)
    except (OSError, ValueError):
        pass
try:
    ps_out = subprocess.check_output(['ps', '-eo', 'pid=,args='], text=True)
    for ln in ps_out.splitlines():
        if {remote_out!r} in ln and 'worker.py' in ln:
            parts = ln.strip().split(None, 1)
            if parts and parts[0].isdigit():
                print(f'LAUNCHED_PID={{parts[0]}} (already_running_ps)', flush=True)
                raise SystemExit(0)
except Exception:
    pass
for p in ({remote_out!r}, {remote_log!r}, {remote_rc!r}, {remote_pid!r}):
    Path(p).unlink(missing_ok=True)
runner_path = Path({REMOTE_WORK + '/_launch_detached.py'!r})
runner_path.write_bytes(base64.b64decode({b64_runner!r}))
p = subprocess.Popen(
    [sys.executable, str(runner_path)],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
pid_p.write_text(str(p.pid))
print(f'LAUNCHED_PID={{p.pid}}', flush=True)
"""


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu", default="L4", choices=("L4", "A100", "H100"))
    ap.add_argument("--engine", default="vllm", choices=("transformers", "vllm"))
    ap.add_argument(
        "--sampling-preset",
        default="custom",
        choices=tuple(SAMPLING_PRESETS.keys()),
        help="Official sampling preset (e.g. qwen35_think_precise, qwen35_think_general, qwen35_nonthink_general). Explicit flags override preset fields.",
    )
    ap.add_argument("--thinking-mode", default=None, choices=("auto", "on", "off"))
    ap.add_argument("--kv-cache-dtype", default="auto", choices=("auto", "fp8"))
    ap.add_argument(
        "--quantization",
        default="auto",
        choices=QUANTIZATION_CHOICES,
        help="'auto' honors official pre-quantized checkpoint configs (e.g. Qwen3.5-27B-FP8); explicit values apply runtime quantization on unquantized weights.",
    )
    ap.add_argument(
        "--language-model-only",
        default="auto",
        choices=("auto", "on", "off"),
        help="Skip vision encoder on multimodal checkpoints like Qwen3.5 ('auto' enables it automatically).",
    )
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=0, help="0 = auto from prompt + budget, clamped to model max_position_embeddings.")
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--strip-no-copy", action="store_true")
    ap.add_argument("--out-name", default="", help="Override output JSON filename inside --out-dir")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--seed", type=int, default=521)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--max-wait-sec", type=int, default=7200)
    ap.add_argument("--attach", action="store_true", help="Attach to an already-running detached worker on --session")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-session", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    sampling = resolve_sampling_config(args)
    validate_runtime_args(args, sampling)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_local = args.out_dir / "_remote_chat_worker.py"
    worker_local.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")

    vm = ColabSession(args.session, SubprocessColabCli(lock_file=args.out_dir / f".colab_{args.session}.lock"))
    if not args.attach:
        provision_and_setup(
            vm,
            args.gpu,
            args.tasks.expanduser(),
            worker_local,
            hf_repo=args.hf_repo,
            engine=args.engine,
            quantization=args.quantization,
        )

    tag = args.out_name or ("smoke_eval.json" if args.smoke else "raw_chat_eval.json")
    remote_out = f"{REMOTE_WORK}/{tag}"
    remote_log = f"{REMOTE_WORK}/{tag}.log"
    remote_rc = f"{REMOTE_WORK}/{tag}.rc"
    remote_pid = f"{REMOTE_WORK}/{tag}.pid"
    local_out = args.out_dir / tag

    max_wait_sec = 900 if args.smoke else args.max_wait_sec
    worker_argv = build_worker_argv(args, sampling, remote_out)
    launch_py = build_detached_launch_script(worker_argv, remote_out, remote_log, remote_rc, remote_pid)
    poll_py = f"""
import json, os
from pathlib import Path
rc_p = Path({remote_rc!r})
log_p = Path({remote_log!r})
pid_p = Path({remote_pid!r})
pid = int(pid_p.read_text().strip()) if pid_p.exists() else None
alive = False
if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
txt = log_p.read_text(errors='replace') if log_p.exists() else ''
lines = [ln for ln in txt.splitlines() if ln.strip()]
rc = int(rc_p.read_text().strip()) if rc_p.exists() else None
print('POLL_JSON:' + json.dumps({{'alive': alive, 'rc': rc, 'n_lines': len(lines), 'tail': lines[-6:]}}), flush=True)
"""
    try:
        if args.attach:
            log(f"[{vm.name}] Attaching to running detached worker for {args.hf_repo} (max_wait_sec={max_wait_sec})...")
        else:
            log(
                f"[{vm.name}] Launching detached {args.hf_repo} "
                f"(engine={args.engine}, preset={args.sampling_preset}, quant={args.quantization}, "
                f"thinking={sampling['thinking_mode']}, T={sampling['temperature']}, top_p={sampling['top_p']}, "
                f"top_k={sampling['top_k']}, pres={sampling['presence_penalty']}, smoke={args.smoke})..."
            )
            lres = None
            for attempt in range(3):
                lres = vm.exec_python(launch_py, remote_timeout=60, timeout=90, check=False)
                if lres.returncode == 0 and "LAUNCHED_PID=" in lres.stdout:
                    break
                log(f"[{vm.name}] Launch attempt {attempt + 1} failed (rc={lres.returncode}); retrying...")
                time.sleep(5)
            if lres is None or lres.returncode != 0 or "LAUNCHED_PID=" not in lres.stdout:
                raise RuntimeError(f"Launch failed after 3 attempts: {lres.stderr[-400:] if lres else ''}")
            log(f"[{vm.name}] {lres.stdout.strip()}")
        final_rc = _poll_detached_worker(vm, poll_py, max_wait_sec)
        log_res = vm.exec_python(
            f"from pathlib import Path; p=Path({remote_log!r}); print(p.read_text(errors='replace')[-6000:] if p.exists() else '')",
            remote_timeout=60,
            timeout=90,
            check=False,
        )
        print(log_res.stdout, flush=True)
        if final_rc != 0:
            raise RuntimeError(f"Remote worker failed with rc={final_rc}")
        vm.download(remote_out, local_out, required=True, timeout=180)
        log(f"[{vm.name}] Downloaded {local_out} ({local_out.stat().st_size / 1e3:.1f} KB)")
    finally:
        if not args.keep_session:
            log(f"[{vm.name}] Stopping Colab session...")
            vm.stop(timeout=90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
