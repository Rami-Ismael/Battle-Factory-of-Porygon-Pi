"""LLM inference goes through vLLM, the project's inference engine. This file holds that vLLM code.

Three calls cover every run so far, all on token ids and all batched by vLLM itself:

    with VllmEngine(EngineSettings(model="Qwen/Qwen3.5-9B", max_model_len=8192), save_to=path) as engine:
        engine.generate(prompts, Sampling(...), thinking=True)  # write text
        engine.score_continuations(pairs)                       # log P(continuation | prompt)
        engine.next_token_logprobs(prompts, token_ids)          # log P(token | prompt) for a few tokens

Everything the model writes is stored: `generate` appends each prompt and its full, unparsed samples to
the JSON Lines file `save_to`, so an output can be read or scored again without the GPU.

Prefix caching is on, so work on a shared prompt start is done once: for `n_samples` of one prompt,
for a prompt that appears many times in a batch, and for many continuations scored after one prompt.
`VllmEngine.option_logprobs` is the fast way to score one fixed list of answers after every prompt.

As a script it runs a tasks file, `{"tasks": [{"task_id": ..., "user_prompt": ..., ...}]}`, and
copies each task's short fields onto its result rows:

    python code/src/vllm_inference.py --model Qwen/Qwen3.5-9B --sampling-preset qwen35_think_precise \
        --think-budget 32768 --tasks chat_tasks.json --out-json out.json --smoke

vLLM runs only on Google Colab or Modal (owner decision 2026-12-19); loading a model on a Mac
raises. The file depends on vLLM and pydantic only, so a run uploads this one file. vLLM is imported
when a model loads, which keeps the presets and text helpers usable on the laptop. Masked diffusion
models (Ettin, LLaDA, DiffuGPT) are not autoregressive and keep their own samplers.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

# logprob_token_ids and language_model_only are read by name; check both before changing this.
VLLM_VERSION = "0.35.0"

# bitsandbytes is left out: vLLM 0.35 moved it to a separate plugin. fp8 also runs on an A100, as 8-bit weights.
QUANTIZATION_CHOICES = ("auto", "none", "fp8", "awq", "gptq", "compressed-tensors")
GdnPrefillBackend = Literal["auto", "flashinfer", "triton", "cutedsl"]
TokenIds = Sequence[int] | np.ndarray
GDN_PREFILL_BACKENDS = ("auto", "flashinfer", "triton", "cutedsl")
MAX_LOGPROB_TOKEN_IDS = 256
# Number of prompts warmed together and interleaved option-outer on hybrid models so every prompt's
# prefix blocks stay recently touched in the shared Mamba/KV LRU block pool across steps.
HYBRID_OPTION_WINDOW = 8
# Single-pass Triton trie scoring thresholds and dense-table safety caps.
TRIE_MIN_OPTION_WORK = 64
TRIE_MAX_NODES = 16_384
TRIE_MAX_ANCESTOR_ELEMS = 4_000_000
TRIE_MAX_QUERY_ELEMS = 4_000_000
TRIE_CACHE_CAPACITY = 8
CLOSE_THINK = "</think>"
FORCED_CLOSE = f"\n{CLOSE_THINK}\n"

SAMPLING_FIELDS = (
    "thinking_mode",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
)


def _preset(thinking: str, temperature: float, top_p: float, top_k: int, presence: float = 0.0) -> dict[str, Any]:
    return dict(zip(SAMPLING_FIELDS, (thinking, temperature, top_p, top_k, 0.0, presence, 1.0), strict=True))


# Each model card's own settings.
SAMPLING_PRESETS: dict[str, dict[str, Any]] = {
    "custom": _preset("auto", 0.6, 0.95, -1),
    "qwen35_think_precise": _preset("on", 0.6, 0.95, 20),
    "qwen35_think_general": _preset("on", 1.0, 0.95, 20, presence=1.5),
    "qwen35_nonthink_general": _preset("off", 0.7, 0.8, 20, presence=1.5),
    "qwen3_think": _preset("on", 0.6, 0.95, 20),
    "qwen3_nonthink": _preset("off", 0.7, 0.8, 20),
    "olmo3_instruct": _preset("off", 0.6, 0.95, -1),
    "olmo3_think": _preset("on", 0.6, 0.95, -1),
}


class EngineSettings(BaseModel):
    """How one model is loaded."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    revision: str | None = None
    dtype: str = "bfloat16"
    max_model_len: int = Field(gt=0)
    # None lets vLLM measure the memory left after loading and give all of it to the batch, which then grows
    # and shrinks as answers finish. A fixed share only makes the batch smaller.
    gpu_memory_utilization: float | None = Field(default=None, ge=0.1, le=1.0)
    tensor_parallel_size: int = Field(default=1, ge=1)
    # Caps tokens per scheduler step (lower if a small GPU runs out of memory during prefill).
    max_num_batched_tokens: int | None = Field(default=None, ge=1)
    # Caps concurrent sequences per scheduler step. Leave unset for vLLM's GPU default (256 on A100/L4,
    # 1024 on H100); hybrid models (Qwen3.5 9B) should keep default 256 when 16-aligned prompts need full reuse.
    max_num_seqs: int | None = Field(default=None, ge=1)
    # auto picks FlashInfer on H100/Blackwell and Triton/FLA on A100/L4 for Qwen3.5 Gated DeltaNet prefill.
    gdn_prefill_backend: GdnPrefillBackend = "auto"
    quantization: str = "auto"
    kv_cache_dtype: str = "auto"
    text_only: bool = False
    # None turns Triton ReplaySSM on for architectures that support it (Qwen3.5) and leaves other models untouched.
    use_replayssm: bool | None = None
    # None lets vLLM decide: on for attention and hybrid models, off for attention-free ones.
    enable_prefix_caching: bool | None = None
    # The cache reuses whole blocks only, so a smaller block leaves fewer prompt tokens to recompute.
    # 16 is the smallest vLLM takes on CUDA, and None is vLLM's own default of 64.
    block_size: int | None = 16
    seed: int = 521


# Long enough for thoughts to end on their own: with it OLMo 3 7B Think closed 59 of 60 (median 11k tokens),
# but 6 of 60 at 8,192 and none at 1,536, where the answers came from thoughts cut off midway (issue #716).
THINK_BUDGET = 32_768

# A thought stuck in a loop repeats one phrase word for word until the budget runs out. Replayed on 204 saved
# thoughts, 8 repeats stopped all 3 loops at 32,768 tokens and none of the 87 thoughts that ended on their own,
# which repeat a phrase 4 times at most ("8+8+8+8+"). The loops' phrases were 10 to 81 tokens long.
LOOP_REPEATS = 8
LOOP_PHRASE_TOKENS = 128


class Sampling(BaseModel):
    """How text is drawn. Temperature 0 is greedy, and vLLM then ignores top_p, top_k and min_p."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_samples: int = Field(default=1, ge=1)
    max_new_tokens: int = Field(default=512, ge=1)
    think_budget: int = Field(default=THINK_BUDGET, ge=0)
    answer_tokens: int = Field(default=256, ge=1)
    # Repeats in a row that end a thinking sample. 0 lets a loop run until the budget is gone.
    loop_repeats: int = Field(default=LOOP_REPEATS, ge=0)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int = 521
    skip_special_tokens: bool = False

    @model_validator(mode="after")
    def _several_samples_need_randomness(self) -> Self:
        if self.n_samples > 1 and self.temperature <= 0.0:
            raise ValueError("n_samples > 1 needs temperature > 0: greedy samples are all the same")
        if self.loop_repeats == 1:
            raise ValueError("loop_repeats needs 2 or more, or 0 for off: every phrase appears once")
        return self

    def first_pass_tokens(self, thinking: bool) -> int:
        return self.think_budget if thinking and self.think_budget else self.max_new_tokens

    def second_pass_tokens(self, thinking: bool) -> int:
        """Room for the forced close tag and answer when a thought uses its whole budget."""
        return self.answer_tokens + 16 if thinking and self.think_budget else 0


class Completion(BaseModel):
    """One sample. `token_ids` excludes the forced close tag; `text` includes it.

    `budget_forced` means this file closed the thought. `hit_token_limit` says the budget ran out, `looped`
    that the text was stuck repeating itself, and neither that the model ended without closing.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    token_ids: list[int]
    hit_eos: bool
    budget_forced: bool = False
    looped: bool = False
    hit_token_limit: bool = False


class Throughput(BaseModel):
    """Tokens per second over the whole batch, by wall clock, model loading excluded."""

    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    def add(self, outputs: Sequence[Any], seconds: float) -> None:
        """Count one batch. Each prompt counts once however many samples it has, less its cached tokens."""
        self.requests += len(outputs)
        self.prompt_tokens += sum(len(o.prompt_token_ids) - (o.num_cached_tokens or 0) for o in outputs)
        self.output_tokens += sum(len(c.token_ids) for o in outputs for c in o.outputs)
        self.seconds += seconds

    def report(self) -> dict[str, Any]:
        seconds = max(self.seconds, 1e-6)
        return {
            **self.model_dump(),
            "seconds": round(self.seconds, 2),
            "prompt_tokens_per_sec": round(self.prompt_tokens / seconds, 1),
            "output_tokens_per_sec": round(self.output_tokens / seconds, 1),
        }


def require_colab_or_modal() -> None:
    if sys.platform == "darwin":
        raise RuntimeError("vLLM runs only on Google Colab or Modal, not on this Mac")


class GpuMemoryMonitor:
    """Samples nvidia-smi for peak GPU memory.

    vLLM holds the weights and cache in a child process, so this process's torch.cuda counters
    read zero. Without nvidia-smi (a Mac) every field stays None.
    """

    def __init__(self, interval_sec: float = 1.0) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.gpu_name: str | None = None
        self.peak_used_mb: float | None = None
        self.total_mb: float | None = None
        self.n_samples = 0

    @staticmethod
    def _visible_rows(rows: list[list[str]]) -> list[list[str]]:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        picked = [rows[int(i)] for i in visible if i.strip().isdigit() and int(i) < len(rows)]
        return picked or rows[:1]

    def sample_once(self) -> None:
        query = ["nvidia-smi", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits"]
        try:
            out = subprocess.check_output(query, text=True, timeout=5)
            rows = [[cell.strip() for cell in line.split(",", 2)] for line in out.splitlines() if line.strip()]
            used = [(float(used_mb), float(total_mb), name) for used_mb, total_mb, name in self._visible_rows(rows)]
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        if not used:
            return
        used_mb, self.total_mb, self.gpu_name = max(used)
        self.peak_used_mb = max(used_mb, self.peak_used_mb or 0.0)
        self.n_samples += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self._interval)

    def start(self) -> None:
        self.sample_once()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)


class VllmEngine:
    """One loaded model. Use it as a context manager so the GPU memory is released.

    `save_to` has no default, so each caller decides where the text goes. Copy that file off a Colab or
    Modal machine before it stops. Pass None only for text nobody will read, such as a speed test.
    """

    def __init__(self, settings: EngineSettings, *, save_to: Path | None) -> None:
        require_colab_or_modal()
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        import vllm  # ty: ignore[import-not-found]

        self.settings = settings
        self.save_to = save_to
        self.version: str = vllm.__version__
        self._sampling_params = vllm.SamplingParams
        self._loop_rule = vllm.sampling_params.RepetitionDetectionParams
        self._throughput = {"generate": Throughput(), "score": Throughput()}
        self.memory = GpuMemoryMonitor()
        self.memory.start()
        started = time.perf_counter()
        self._trie_extension_registered = False
        try:
            arguments = self._engine_arguments(settings)
            props = model_properties(settings.model, settings.revision)
            hybrid = bool(props["is_hybrid"])
            supports_replayssm = bool(props.get("supports_replayssm", False))
            self._is_hybrid = hybrid
            self._hybrid_cache = hybrid and settings.enable_prefix_caching is not False
            if self._hybrid_cache:
                arguments |= self._hybrid_cache_arguments(settings)
            elif not hybrid and settings.tensor_parallel_size == 1 and _vllm_version_matches(self.version):
                module_name = Path(__file__).stem if __name__ == "__main__" else __name__
                _ensure_module_importable(module_name)
                arguments["worker_extension_cls"] = f"{module_name}.VllmScoringExtension"
                self._trie_extension_registered = True
            self.use_replayssm = bool(settings.use_replayssm or (settings.use_replayssm is None and supports_replayssm))
            if self.use_replayssm:
                arguments |= {"mamba_backend": "triton", "use_replayssm": True}
            self._llm = vllm.LLM(**arguments)
        except BaseException:
            self.memory.stop()
            raise
        self.load_sec = time.perf_counter() - started
        self.tokenizer: Any = self._llm.get_tokenizer()
        self.config: Any = self._llm.llm_engine.model_config
        self.eos_ids = self._read_eos_ids()
        self._scoring_caps = self._init_scoring_extension()
        self._trie_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._trie_sent_keys: OrderedDict[str, None] = OrderedDict()

    def _init_scoring_extension(self) -> dict[str, Any]:
        """Probe single-pass Triton trie scoring support on the worker when registered."""
        if not self._trie_extension_registered or not hasattr(self._llm, "collective_rpc"):
            return {"supports_trie": False}
        try:
            results = self._llm.collective_rpc("vllm_inf_init_scoring")
        except Exception:
            return {"supports_trie": False}
        if not results or not isinstance(results[0], dict):
            return {"supports_trie": False}
        return dict(results[0])

    @staticmethod
    def _engine_arguments(settings: EngineSettings) -> dict[str, Any]:
        special = {
            "quantization",
            "kv_cache_dtype",
            "text_only",
            "use_replayssm",
            "gdn_prefill_backend",
            "max_num_batched_tokens",
            "max_num_seqs",
            "gpu_memory_utilization",
        }
        kwargs = settings.model_dump(exclude=special)
        # vLLM counts prefix cache hits only with its stats on.
        kwargs["disable_log_stats"] = False
        if settings.enable_prefix_caching is not False and _has_xxhash():
            kwargs["prefix_caching_hash_algo"] = "xxhash"
        for name in ("max_num_batched_tokens", "max_num_seqs", "gpu_memory_utilization"):
            if getattr(settings, name) is not None:
                kwargs[name] = getattr(settings, name)
        if settings.gdn_prefill_backend != "auto":
            kwargs["gdn_prefill_backend"] = settings.gdn_prefill_backend
        if settings.kv_cache_dtype != "auto":
            kwargs["kv_cache_dtype"] = settings.kv_cache_dtype
        if settings.quantization not in ("auto", "none"):
            kwargs["quantization"] = settings.quantization
        if settings.text_only:
            kwargs["language_model_only"] = True
        return kwargs

    @staticmethod
    def _hybrid_cache_arguments(settings: EngineSettings) -> dict[str, Any]:
        """Let a hybrid model such as Qwen3.5 reuse a shared prompt start that is shorter than its cache block.

        vLLM raises Qwen3.5's block to 576 tokens, so a shorter prompt is never reused without these. Scoring
        820 names after a 340-token prompt went from 16.4 to 2.6 seconds (Qwen3.5 9B, A100). Against a float32
        reference the scores were as close with them as without: 0.09 and 0.11 nats off on average.
        """
        return {"prefix_match_unit": settings.block_size or 16, "enable_mamba_shared_prefix_checkpoint": True}

    def _read_eos_ids(self) -> list[int]:
        """Every end token. Qwen3.5's config and tokenizer each name a different one, and the model uses both."""
        eos = self.config.try_get_generation_config().get("eos_token_id")
        named = eos if isinstance(eos, list) else [eos]
        return sorted({int(e) for e in (*named, self.tokenizer.eos_token_id) if e is not None})

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.memory.stop()
        self._llm.llm_engine.engine_core.shutdown()
        del self._llm
        gc.collect()

    def encode(self, text: str) -> list[int]:
        """Token ids of exactly this text, with no begin or end token added."""
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _run_with_params(self, kind: str, prompts: Sequence[Sequence[int]], params: Any) -> list[Any]:
        """Run one batch with pre-built `SamplingParams` (one shared instance or one per prompt)."""
        if not prompts:
            return []
        batch = [{"prompt_token_ids": [int(t) for t in ids]} for ids in prompts]
        started = time.perf_counter()
        outputs = self._llm.generate(batch, params, use_tqdm=False)
        self._throughput[kind].add(outputs, time.perf_counter() - started)
        return outputs

    def _run(
        self, kind: str, prompts: Sequence[Sequence[int]], per_prompt: Sequence[dict[str, Any]] = (), **shared: Any
    ) -> list[Any]:
        """Run one batch with `shared` sampling parameters, plus one dict per prompt where they differ."""
        if not prompts:
            return []
        # vLLM deep-copies the parameters of every request unless told that each request has its own.
        params: Any = [self._sampling_params(**shared, **own, skip_clone=True) for own in per_prompt]
        params = params or self._sampling_params(**shared)
        return self._run_with_params(kind, prompts, params)

    def throughput(self) -> dict[str, dict[str, Any]]:
        """Tokens per second so far. Read output tokens for `generate` and prompt tokens for `score`."""
        return {kind: meter.report() for kind, meter in self._throughput.items() if meter.requests}

    def prefix_cache(self) -> dict[str, Any]:
        """How many prompt tokens vLLM looked up in its prefix cache, over every sample, and how many it reused."""
        counts = dict.fromkeys(("vllm:prefix_cache_queries", "vllm:prefix_cache_hits"), 0)
        for metric in self._llm.get_metrics():
            if metric.name in counts:
                counts[metric.name] += int(metric.value)
        looked_up, reused = counts.values()
        return {
            "looked_up_tokens": looked_up,
            "reused_tokens": reused,
            "reused_pct": round(reused / looked_up * 100, 1) if looked_up else None,
        }

    def _draw(
        self, prompts: Sequence[Sequence[int]], sampling: Sampling, n: int, max_tokens: int, *, stop_loops: bool = False
    ) -> list[Any]:
        keep = {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"}
        keep |= {"seed", "skip_special_tokens"}
        drawn = sampling.model_dump(include=keep)
        if stop_loops and sampling.loop_repeats:
            drawn["repetition_detection"] = self._loop_rule(
                max_pattern_size=LOOP_PHRASE_TOKENS, min_pattern_size=1, min_count=sampling.loop_repeats
            )
        return self._run("generate", prompts, n=n, max_tokens=max_tokens, stop_token_ids=self.eos_ids, **drawn)

    def generate(
        self, prompts: Sequence[Sequence[int]], sampling: Sampling, *, thinking: bool = False
    ) -> list[list[Completion]]:
        """Write `n_samples` completions per prompt, in prompt order.

        With a think budget, a sample that has not closed its thought, because the budget ran out or the
        thought looped, gets the close tag appended and a second pass of `answer_tokens`.
        """
        first_pass = sampling.first_pass_tokens(thinking)
        outputs = self._draw(prompts, sampling, sampling.n_samples, first_pass, stop_loops=thinking)
        rows = [
            [
                Completion(
                    text=c.text,
                    token_ids=list(c.token_ids),
                    hit_eos=c.finish_reason == "stop",
                    looped=c.finish_reason == "repetition",
                    hit_token_limit=c.finish_reason == "length",
                )
                for c in output.outputs
            ]
            for output in outputs
        ]
        try:
            if thinking and sampling.think_budget:
                self._force_answers(prompts, rows, sampling)
        finally:
            # A failed second pass must not lose the thoughts already written.
            self._save_outputs(prompts, rows, sampling, thinking)
        return rows

    def _save_outputs(
        self, prompts: Sequence[Sequence[int]], rows: list[list[Completion]], sampling: Sampling, thinking: bool
    ) -> None:
        """Append one line per prompt. It never overwrites, so `saved_at` tells repeated runs apart."""
        if self.save_to is None:
            return
        shared = {
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": self.settings.model,
            "revision": self.settings.revision,
            "vllm_version": self.version,
            "thinking": thinking,
            "sampling": sampling.model_dump(),
        }
        self.save_to.parent.mkdir(parents=True, exist_ok=True)
        with self.save_to.open("a", encoding="utf-8") as file:
            for prompt, row in zip(prompts, rows, strict=True):
                samples = [{**c.model_dump(exclude={"token_ids"}), "n_tokens": len(c.token_ids)} for c in row]
                line = {**shared, "prompt": self.tokenizer.decode(list(prompt)), "samples": samples}
                file.write(json.dumps(line, ensure_ascii=False) + "\n")

    def _force_answers(
        self, prompts: Sequence[Sequence[int]], rows: list[list[Completion]], sampling: Sampling
    ) -> None:
        close_ids = self.encode(FORCED_CLOSE)
        unclosed = [(p, c) for p, row in zip(prompts, rows, strict=True) for c in row if CLOSE_THINK not in c.text]
        continued = [
            [*prompt, *(i for i in c.token_ids if i not in self.eos_ids), *close_ids] for prompt, c in unclosed
        ]
        outputs = self._draw(continued, sampling, 1, sampling.answer_tokens)
        for (_, completion), output in zip(unclosed, outputs, strict=True):
            answer = output.outputs[0]
            completion.text += FORCED_CLOSE + answer.text
            completion.token_ids += list(answer.token_ids)
            completion.hit_eos = answer.finish_reason == "stop"
            completion.budget_forced = True

    def score_continuations(self, pairs: Sequence[tuple[TokenIds, TokenIds]]) -> list[tuple[float, int]]:
        """`(sum of log P, token count)` in nats for each `(prompt ids, continuation ids)` pair.

        Deduplicates pairs, collapses 1-token continuations sharing a prompt into batched
        `logprob_token_ids` calls (up to 256 tokens per request), and prefix-sorts multi-token
        continuations with `prompt_logprob_start = len(prompt) - 1` so prefix-cache hits stay hot.
        """
        if any(len(prompt) == 0 for prompt, _ in pairs):
            raise ValueError("every pair needs at least one prompt token to condition on")
        one_tok_by_prompt, multi_keys = _partition_continuations(pairs)
        req_seqs, req_params, req_meta = self._build_continuation_requests(one_tok_by_prompt, multi_keys)
        results: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[float, int]] = {}
        if req_seqs:
            outputs = self._run_with_params("score", req_seqs, req_params)
            for meta, seq, output in zip(req_meta, req_seqs, outputs, strict=True):
                if meta[0] == "one":
                    _, pk, chunk = meta
                    vals = _read_next_token_logprobs(output.outputs[0].logprobs, chunk)
                    for tid, lp in zip(chunk, vals, strict=True):
                        results[(pk, (tid,))] = (lp, 1)
                else:
                    _, pk, ck, prompt_len = meta
                    results[(pk, ck)] = (_sum_continuation_logprobs(output.prompt_logprobs, seq, prompt_len), len(ck))
        return [
            results[(tuple(int(t) for t in prompt), tuple(int(t) for t in cont))] if len(cont) > 0 else (0.0, 0)
            for prompt, cont in pairs
        ]

    def _build_continuation_requests(
        self,
        one_tok_by_prompt: dict[tuple[int, ...], list[int]],
        multi_keys: list[tuple[tuple[int, ...], tuple[int, ...]]],
    ) -> tuple[list[list[int]], list[Any], list[tuple[Any, ...]]]:
        req_seqs: list[list[int]] = []
        req_params: list[Any] = []
        req_meta: list[tuple[Any, ...]] = []
        sp_one_cache: dict[tuple[int, ...], Any] = {}
        sp_multi_cache: dict[tuple[int, bool], Any] = {}

        for pk, tids in sorted(one_tok_by_prompt.items()):
            prompt_list = list(pk)
            for start_i in range(0, len(tids), MAX_LOGPROB_TOKEN_IDS):
                chunk = tids[start_i : start_i + MAX_LOGPROB_TOKEN_IDS]
                chunk_key = tuple(chunk)
                sp = sp_one_cache.get(chunk_key)
                if sp is None:
                    sp = self._sampling_params(
                        max_tokens=1,
                        temperature=0.0,
                        logprob_token_ids=chunk,
                        detokenize=False,
                        flat_logprobs=len(chunk) >= 32,
                        skip_clone=True,
                    )
                    sp_one_cache[chunk_key] = sp
                req_seqs.append(prompt_list)
                req_params.append(sp)
                req_meta.append(("one", pk, chunk))

        for pk, ck in sorted(multi_keys):
            prompt_len = len(pk)
            start = prompt_len - 1
            # Use flat_logprobs only when scored tokens exceed skipped prefix tokens: in vLLM 0.35.0
            # LogprobsProcessor.from_new_request appends None `prompt_logprob_start` times, which is
            # ~123x slower on FlatLogprobs than on a plain Python list.
            use_flat = len(ck) > start
            sp_key = (start, use_flat)
            sp = sp_multi_cache.get(sp_key)
            if sp is None:
                sp = self._sampling_params(
                    prompt_logprob_start=start,
                    skip_reading_prefix_cache=False,
                    max_tokens=1,
                    temperature=0.0,
                    prompt_logprobs=0,
                    detokenize=False,
                    flat_logprobs=use_flat,
                    skip_clone=True,
                )
                sp_multi_cache[sp_key] = sp
            req_seqs.append([*pk, *ck])
            req_params.append(sp)
            req_meta.append(("multi", pk, ck, prompt_len))

        return req_seqs, req_params, req_meta

    def option_logprobs(
        self, prompts: Sequence[TokenIds], options: Sequence[TokenIds], end_ids: TokenIds
    ) -> list[list[float]]:
        """log P of each option, followed by any one of `end_ids`, after each prompt. One row per prompt.

        For a fixed list of answers, such as every legal Pokemon name. On eligible single-GPU FlashAttention
        models, scores the shared option prefix trie in one packed forward pass per micro-batch via a worker
        RPC (Split FlashAttention-2 + fused Triton trie-ancestor attention). Otherwise falls back automatically
        to stock batched `prompt_logprobs=0` + `logprob_token_ids=end_ids` (up to 256 endings), warming and
        interleaving 8-prompt windows on hybrid models such as Qwen3.5.
        """
        prompt_lists, option_tuples, end_list = _validate_option_logprobs_inputs(
            prompts, options, end_ids, _model_vocab_size(self.config)
        )
        if not prompt_lists or not option_tuples:
            return [[] for _ in prompt_lists]
        if not self._is_hybrid and not self._hybrid_cache:
            trie_rows = self._try_trie_option_logprobs(prompt_lists, option_tuples, end_list)
            if trie_rows is not None:
                return trie_rows
        return self._score_options_fallback(prompt_lists, option_tuples, end_list)

    def _score_options_fallback(
        self,
        prompt_lists: Sequence[list[int]],
        option_tuples: Sequence[tuple[int, ...]],
        end_list: list[int],
    ) -> list[list[float]]:
        unique_opts: list[tuple[int, ...]] = []
        opt_idx_map: dict[tuple[int, ...], int] = {}
        opt_indices: list[int] = []
        for opt in option_tuples:
            idx = opt_idx_map.get(opt)
            if idx is None:
                idx = len(unique_opts)
                opt_idx_map[opt] = idx
                unique_opts.append(opt)
            opt_indices.append(idx)

        if not self._hybrid_cache:
            return self._score_options(prompt_lists, unique_opts, opt_indices, end_list, interleave=False)
        rows: list[list[float]] = []
        for first in range(0, len(prompt_lists), HYBRID_OPTION_WINDOW):
            window = prompt_lists[first : first + HYBRID_OPTION_WINDOW]
            # Warm every prompt in the window together so its partial-tail Mamba/KV state is stored before
            # options ask for it; option-outer interleaving keeps all window prompts recently touched in LRU.
            self._run("score", window, max_tokens=1, temperature=0.0, detokenize=False)
            rows.extend(self._score_options(window, unique_opts, opt_indices, end_list, interleave=True))
        return rows

    def _get_option_trie(
        self, options: Sequence[tuple[int, ...]], end_ids: Sequence[int]
    ) -> dict[str, Any] | None:
        key = _option_trie_key(options, end_ids)
        cached = self._trie_cache.get(key)
        if cached is not None:
            self._trie_cache.move_to_end(key)
            return cached
        trie = build_option_trie(options, end_ids, key=key)
        if trie is None:
            return None
        self._trie_cache[key] = trie
        if len(self._trie_cache) > TRIE_CACHE_CAPACITY:
            self._trie_cache.popitem(last=False)
        return trie

    def _try_trie_option_logprobs(
        self,
        prompts: Sequence[list[int]],
        options: Sequence[tuple[int, ...]],
        end_ids: list[int],
        *,
        skip_compiled: bool = False,
        max_batch_tokens: int | None = None,
    ) -> list[list[float]] | None:
        """Attempt single-pass Triton trie scoring via worker RPC; return `None` to fall back cleanly."""
        if not self._trie_eligible_for_call(prompts, options):
            return None
        trie = self._get_option_trie(options, end_ids)
        if trie is None:
            return None
        max_compiled = int(self._scoring_caps.get("max_num_batched_tokens") or 8192)
        token_budget = max_batch_tokens or max_compiled
        n_nodes = int(trie["n_nodes"])
        if max(len(p) for p in prompts) + n_nodes > token_budget:
            return None
        return self._run_trie_rpc_batches(
            prompts, trie, n_options=len(options), token_budget=token_budget, max_compiled=max_compiled, skip_compiled=skip_compiled
        )

    def _trie_eligible_for_call(
        self, prompts: Sequence[list[int]], options: Sequence[tuple[int, ...]]
    ) -> bool:
        if (
            self.settings.tensor_parallel_size > 1
            or not self._scoring_caps.get("supports_trie")
            or not hasattr(self._llm, "collective_rpc")
            or len(prompts) * len(options) < TRIE_MIN_OPTION_WORK
        ):
            return False
        max_prompt = max(len(p) for p in prompts)
        max_depth = max(len(o) for o in options)
        max_model_len = int(self._scoring_caps.get("max_model_len") or self.settings.max_model_len)
        if max_prompt + max_depth + 2 > max_model_len:
            return False
        min_window = self._scoring_caps.get("min_sliding_window")
        return min_window is None or (max_prompt + max_depth <= int(min_window))

    def _dispatch_trie_batch(
        self, trie: dict[str, Any], batch_prompts: list[list[int]], *, skip_compiled: bool
    ) -> dict[str, Any] | None:
        trie_key = str(trie["key"])
        send_trie = trie_key not in self._trie_sent_keys
        for _ in range(2):
            payload: dict[str, Any] = {
                "trie_key": trie_key,
                "prompts": batch_prompts,
                "skip_compiled": skip_compiled,
            }
            if send_trie:
                payload["trie"] = trie
            results = self._llm.collective_rpc("vllm_inf_score_option_trie", args=(payload,))
            reply = results[0] if results and isinstance(results[0], dict) else None
            if reply is None:
                return None
            if reply.get("cache_miss") and not send_trie:
                self._trie_sent_keys.pop(trie_key, None)
                send_trie = True
                continue
            if "scores_f64" in reply:
                self._trie_sent_keys[trie_key] = None
                self._trie_sent_keys.move_to_end(trie_key)
                if len(self._trie_sent_keys) > TRIE_CACHE_CAPACITY:
                    self._trie_sent_keys.popitem(last=False)
            return reply
        return None

    def _run_trie_rpc_batches(
        self,
        prompts: Sequence[list[int]],
        trie: dict[str, Any],
        *,
        n_options: int,
        token_budget: int,
        max_compiled: int,
        skip_compiled: bool,
    ) -> list[list[float]] | None:
        n_nodes = int(trie["n_nodes"])
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out_rows: list[list[float] | None] = [None] * len(prompts)
        cur_budget = token_budget
        started = time.perf_counter()
        total_tokens = 0
        idx = 0
        while idx < len(order):
            batch_idxs, batch_tokens = _pack_trie_batch(order, idx, prompts, n_nodes, cur_budget)
            batch_prompts = [prompts[i] for i in batch_idxs]
            try:
                reply = self._dispatch_trie_batch(
                    trie, batch_prompts, skip_compiled=skip_compiled or batch_tokens > max_compiled
                )
            except ValueError:
                raise
            except Exception:
                return None
            if reply is None or reply.get("cache_miss"):
                return None
            if reply.get("validation_error"):
                raise ValueError(str(reply["validation_error"]))
            if reply.get("oom"):
                if len(batch_idxs) <= 1:
                    return None
                cur_budget = max(len(prompts[batch_idxs[0]]) + n_nodes, min(cur_budget - 1, batch_tokens // 2))
                continue
            arr = _decode_trie_reply(reply, len(batch_idxs), n_options)
            if arr is None:
                return None
            for orig_i, row in zip(batch_idxs, arr.tolist(), strict=True):
                out_rows[orig_i] = row
            total_tokens += batch_tokens
            idx += len(batch_idxs)

        elapsed = time.perf_counter() - started
        meter = self._throughput["score"]
        meter.requests += len(prompts)
        meter.prompt_tokens += total_tokens
        meter.seconds += elapsed
        return [row for row in out_rows if row is not None]

    def _score_options(
        self,
        prompts: Sequence[Sequence[int]],
        unique_opts: Sequence[tuple[int, ...]],
        opt_indices: Sequence[int],
        end_list: list[int],
        *,
        interleave: bool,
    ) -> list[list[float]]:
        n_p, n_u = len(prompts), len(unique_opts)
        order = (
            [(pi, oi) for oi in range(n_u) for pi in range(n_p)]
            if interleave
            else [(pi, oi) for pi in range(n_p) for oi in range(n_u)]
        )
        sp_by_start: dict[int, Any] = {}
        req_seqs: list[list[int]] = []
        req_params: list[Any] = []
        req_prompt_lens: list[int] = []
        for pi, oi in order:
            prompt = prompts[pi]
            prompt_len = len(prompt)
            start = prompt_len - 1
            sp = sp_by_start.get(start)
            if sp is None:
                # flat_logprobs=False avoids vLLM 0.35.0's O(prompt_logprob_start) FlatLogprobs.append(None) loop.
                sp = self._sampling_params(
                    prompt_logprob_start=start,
                    skip_reading_prefix_cache=False,
                    max_tokens=1,
                    temperature=0.0,
                    prompt_logprobs=0,
                    logprob_token_ids=end_list,
                    detokenize=False,
                    flat_logprobs=False,
                    skip_clone=True,
                )
                sp_by_start[start] = sp
            req_seqs.append([*prompt, *unique_opts[oi]])
            req_params.append(sp)
            req_prompt_lens.append(prompt_len)

        outputs = self._run_with_params("score", req_seqs, req_params)
        unique_scores = [[0.0] * n_u for _ in range(n_p)]
        for (pi, oi), seq, prompt_len, output in zip(order, req_seqs, req_prompt_lens, outputs, strict=True):
            opt_lp = _sum_continuation_logprobs(output.prompt_logprobs, seq, prompt_len)
            end_vals = _read_next_token_logprobs(output.outputs[0].logprobs, end_list)
            end_lse = end_vals[0] if len(end_vals) == 1 else float(np.logaddexp.reduce(end_vals))
            unique_scores[pi][oi] = opt_lp + end_lse
        return [[unique_scores[pi][idx] for idx in opt_indices] for pi in range(n_p)]

    def next_token_logprobs(
        self, prompts: Sequence[Sequence[int]], token_ids: Sequence[int] | np.ndarray
    ) -> list[list[float]]:
        """log P of each of `token_ids` (256 at most) as the token right after each prompt.

        Empty `token_ids` returns `[[] ...]` without calling the GPU (so throughput is unchanged),
        after checking that every prompt has at least one token.
        """
        if any(len(prompt) == 0 for prompt in prompts):
            raise ValueError("every prompt needs at least one token to condition on")
        # Coerce to native Python ints so NumPy integer arrays serialize through vLLM's msgspec IPC.
        asked = [int(t) for t in token_ids]
        if not asked:
            return [[] for _ in prompts]
        # FlatLogprobs allocates 3 NumPy columns per request, so dicts win for tiny lists (e.g. 2 tokens)
        # while FlatLogprobs column views are 2-5x faster at 32-256 tokens.
        outputs = self._run(
            "score",
            prompts,
            max_tokens=1,
            temperature=0.0,
            logprob_token_ids=asked,
            detokenize=False,
            flat_logprobs=len(asked) >= 32,
        )
        return [_read_next_token_logprobs(o.outputs[0].logprobs, asked) for o in outputs]

    def hardware(self) -> dict[str, Any]:
        """GPU name and memory for a results file. None where nvidia-smi is missing."""
        self.memory.sample_once()
        used_mb, total_mb = self.memory.peak_used_mb, self.memory.total_mb
        known = used_mb is not None and total_mb is not None
        return {
            "gpu_name": self.memory.gpu_name,
            "vram_total_gb": round(total_mb / 1024, 2) if known else None,
            "vllm_gpu_memory_utilization": self.settings.gpu_memory_utilization,
            "peak_nvml_used_gb": round(used_mb / 1024, 2) if known else None,
            "peak_nvml_used_pct": round(used_mb / total_mb * 100, 1) if known else None,
        }


def _has_xxhash() -> bool:
    """True when the optional `xxhash` package imports and provides vLLM's required 128-bit digest."""
    try:
        mod = importlib.import_module("xxhash")
    except Exception:
        return False
    return callable(getattr(mod, "xxh3_128_digest", None))


def _partition_continuations(
    pairs: Sequence[tuple[TokenIds, TokenIds]],
) -> tuple[dict[tuple[int, ...], list[int]], list[tuple[tuple[int, ...], tuple[int, ...]]]]:
    """Deduplicate non-empty continuation pairs and split 1-token continuations from multi-token ones."""
    one_tok_by_prompt: dict[tuple[int, ...], list[int]] = defaultdict(list)
    one_tok_seen: dict[tuple[int, ...], set[int]] = defaultdict(set)
    multi_keys: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    multi_seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for prompt, continuation in pairs:
        if len(continuation) == 0:
            continue
        pk = tuple(int(t) for t in prompt)
        ck = tuple(int(t) for t in continuation)
        if len(ck) == 1:
            if ck[0] not in one_tok_seen[pk]:
                one_tok_seen[pk].add(ck[0])
                one_tok_by_prompt[pk].append(ck[0])
        elif (pk, ck) not in multi_seen:
            multi_seen.add((pk, ck))
            multi_keys.append((pk, ck))
    return one_tok_by_prompt, multi_keys


def _sum_continuation_logprobs(prompt_logprobs: Any, ids: Sequence[int], start: int) -> float:
    """Sum log P over `[start, len(ids))`, reading FlatLogprobs column views without building dicts."""
    # With prompt_logprobs=0 and prompt_logprob_start=start-1, positions 0..start-1 hold 0 entries and
    # each continuation position holds 1 entry; checking start_indices[start:] == range(n) verifies that layout.
    n = len(ids) - start
    if n <= 0:
        return 0.0
    if (
        getattr(prompt_logprobs, "num_entries", None) == n
        and len(prompt_logprobs) == len(ids)
        and prompt_logprobs.start_indices[start:] == list(range(n))
    ):
        expected = [int(t) for t in ids[start:]]
        if prompt_logprobs.token_ids[:] != expected:
            raise ValueError("vLLM prompt_logprobs token ids do not match the scored continuation")
        return float(sum(prompt_logprobs.logprobs[:]))
    return float(sum(prompt_logprobs[i][ids[i]].logprob for i in range(start, len(ids))))


def _read_next_token_logprobs(sample_logprobs: Any, token_ids: list[int]) -> list[float]:
    """Read log P for `token_ids` from step-0 sample logprobs, using FlatLogprobs column views when available."""
    if not token_ids:
        return []
    # Column 0 is the sampled token; columns 1..len(token_ids) follow logprob_token_ids in order.
    if (
        getattr(sample_logprobs, "num_entries", None) == len(token_ids) + 1
        and len(sample_logprobs) == 1
        and sample_logprobs.token_ids[1:] == token_ids
    ):
        return [float(v) for v in sample_logprobs.logprobs[1:]]
    row = sample_logprobs[0]
    return [float(row[t].logprob) for t in token_ids]


def _model_vocab_size(model_config: Any) -> int | None:
    """Read vocabulary size from a vLLM `ModelConfig` (or a test stub) when available."""
    getter = getattr(model_config, "get_vocab_size", None)
    if callable(getter):
        val = getter()
        if isinstance(val, int) and val > 0:
            return val
    hf_cfg = getattr(model_config, "hf_config", None)
    text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
    val = getattr(text_cfg, "vocab_size", None)
    return int(val) if isinstance(val, int) and val > 0 else None


def _vllm_version_matches(version: str) -> bool:
    """True when the installed vLLM release matches `VLLM_VERSION` (allowing PEP-440 `+cu...` local suffixes)."""
    return version.split("+", 1)[0] == VLLM_VERSION


def _validate_token_id(token: Any, vocab_size: int | None, label: str) -> int:
    if isinstance(token, (bool, np.bool_)) or not isinstance(token, (int, np.integer)):
        raise ValueError(f"{label} token id must be an integer, got {type(token).__name__} {token!r}")
    tid = int(token)
    if tid < 0 or (vocab_size is not None and tid >= vocab_size):
        raise ValueError(f"{label} token id {tid} is outside [0, {vocab_size})")
    return tid


def _validate_option_logprobs_inputs(
    prompts: Sequence[TokenIds],
    options: Sequence[TokenIds],
    end_ids: TokenIds,
    vocab_size: int | None,
) -> tuple[list[list[int]], list[tuple[int, ...]], list[int]]:
    """Validate shapes, uniqueness, and vocabulary bounds once up front for both trie and stock paths."""
    if any(len(opt) == 0 for opt in options) or len(end_ids) == 0:
        raise ValueError("options need at least one token each, and end_ids must be distinct and not empty")
    end_list = [_validate_token_id(e, vocab_size, "end") for e in end_ids]
    if len(set(end_list)) != len(end_list):
        raise ValueError("options need at least one token each, and end_ids must be distinct and not empty")
    if len(end_list) > MAX_LOGPROB_TOKEN_IDS:
        raise ValueError(f"end_ids holds at most {MAX_LOGPROB_TOKEN_IDS} tokens, got {len(end_list)}")
    if any(len(prompt) == 0 for prompt in prompts):
        raise ValueError("every prompt needs at least one token to condition on")
    prompt_lists = [[_validate_token_id(t, vocab_size, "prompt") for t in prompt] for prompt in prompts]
    option_tuples = [tuple(_validate_token_id(t, vocab_size, "option") for t in opt) for opt in options]
    return prompt_lists, option_tuples, end_list


def _ensure_module_importable(module_name: str = "vllm_inference") -> None:
    """Keep this module's import root on sys.path and PYTHONPATH so spawned vLLM workers import it."""
    depth = module_name.count(".")
    root = Path(__file__).resolve().parent
    for _ in range(depth):
        root = root.parent
    src_dir = str(root)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_dir, *parts])


def _option_trie_key(options: Sequence[Sequence[int]], end_ids: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([[int(e) for e in end_ids], [[int(t) for t in o] for o in options]]).encode("utf-8"))
    return h.hexdigest()[:24]


def _pack_trie_batch(
    order: Sequence[int], start_idx: int, prompts: Sequence[list[int]], n_nodes: int, token_budget: int
) -> tuple[list[int], int]:
    batch_idxs: list[int] = []
    batch_tokens = 0
    idx = start_idx
    while idx < len(order):
        need = len(prompts[order[idx]]) + n_nodes
        if batch_idxs and batch_tokens + need > token_budget:
            break
        batch_idxs.append(order[idx])
        batch_tokens += need
        idx += 1
    return batch_idxs, batch_tokens


def _decode_trie_reply(reply: dict[str, Any], expected_rows: int, expected_cols: int) -> np.ndarray | None:
    raw = reply.get("scores_f64")
    shape = reply.get("shape")
    if not isinstance(raw, (bytes, bytearray, memoryview)) or not isinstance(shape, (list, tuple)):
        return None
    if len(shape) != 2 or not all(type(x) is int for x in shape) or (shape[0], shape[1]) != (expected_rows, expected_cols):
        return None
    if len(raw) != expected_rows * expected_cols * 8:
        return None
    arr = np.frombuffer(raw, dtype=np.float64).reshape(expected_rows, expected_cols)
    if not np.isfinite(arr).all():
        return None
    return arr


def _trie_ancestors_and_queries(
    tokens: list[int], parent: list[int], opt_term: list[int], end_list: list[int], d_max: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], int] | None:
    n_nodes, n_ends = len(tokens), len(end_list)
    children: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, p in enumerate(parent):
        if p >= 0:
            children[p].append(u)
    k_max = max((n_ends + len(c) for c in children), default=n_ends)
    if n_nodes * d_max > TRIE_MAX_ANCESTOR_ELEMS or n_nodes * k_max > TRIE_MAX_QUERY_ELEMS:
        return None

    anc_idx = np.zeros((n_nodes, d_max), dtype=np.int32)
    anc_valid = np.zeros((n_nodes, d_max), dtype=np.uint8)
    for u in range(n_nodes):
        cur, col = u, 0
        while cur >= 0:
            anc_idx[u, col], anc_valid[u, col] = cur, 1
            cur, col = parent[cur], col + 1

    is_terminal = set(opt_term)
    node_query_ids = np.zeros((n_nodes, k_max), dtype=np.int32)
    child_col = [0] * n_nodes
    for u, kids in enumerate(children):
        if u in is_terminal:
            node_query_ids[u, :n_ends] = end_list
        for idx_c, v in enumerate(kids):
            col = n_ends + idx_c
            node_query_ids[u, col] = tokens[v]
            child_col[v] = col
    return anc_idx, anc_valid, node_query_ids, child_col, k_max


def _insert_trie_nodes(
    opt_tuples: Sequence[tuple[int, ...]],
) -> tuple[list[dict[int, int]], list[int]] | None:
    """Insert options into an integer-indexed trie in O(total tokens) space; return None if over TRIE_MAX_NODES."""
    children: list[dict[int, int]] = [{}]
    opt_raw_term: list[int] = []
    for opt in opt_tuples:
        if not opt:
            raise ValueError("every option needs at least one token")
        cur = 0
        for tok in opt:
            nxt = children[cur].get(tok)
            if nxt is None:
                if len(children) - 1 >= TRIE_MAX_NODES:
                    return None
                nxt = len(children)
                children[cur][tok] = nxt
                children.append({})
            cur = nxt
        opt_raw_term.append(cur)
    return children, opt_raw_term


def build_option_trie(
    options: Sequence[Sequence[int]], end_ids: Sequence[int], *, key: str | None = None
) -> dict[str, Any] | None:
    """Pack an option list into a depth-ordered prefix trie using only msgpack-safe wire types.

    Returns `None` if the trie exceeds the dense-table memory caps so callers fall back to stock scoring.
    """
    end_list = [int(e) for e in end_ids]
    opt_tuples = [tuple(int(t) for t in opt) for opt in options]
    if len(opt_tuples) == 0 or len(end_list) == 0:
        raise ValueError("options and end_ids must not be empty")
    inserted = _insert_trie_nodes(opt_tuples)
    if inserted is None:
        return None
    children, opt_raw_term = inserted

    # BFS level-by-level (sorted by token id per parent) gives deterministic depth-ordered node indices.
    tokens: list[int] = []
    parent: list[int] = []
    depths: list[int] = []
    depth_starts: list[int] = []
    raw_to_bfs: dict[int, int] = {}
    frontier: list[tuple[int, int]] = [(0, -1)]
    depth = 1
    while frontier:
        next_frontier: list[tuple[int, int]] = []
        depth_starts.append(len(tokens))
        for raw_p, bfs_p in frontier:
            for tok in sorted(children[raw_p]):
                raw_c = children[raw_p][tok]
                bfs_c = len(tokens)
                raw_to_bfs[raw_c] = bfs_c
                tokens.append(tok)
                parent.append(bfs_p)
                depths.append(depth)
                if children[raw_c]:
                    next_frontier.append((raw_c, bfs_c))
        frontier = next_frontier
        depth += 1
    depth_starts.append(len(tokens))

    d_max = max(depths)
    opt_term = [raw_to_bfs[u] for u in opt_raw_term]
    tables = _trie_ancestors_and_queries(tokens, parent, opt_term, end_list, d_max)
    if tables is None:
        return None
    anc_idx, anc_valid, node_query_ids, child_col, k_max = tables
    return {
        "key": key or _option_trie_key(opt_tuples, end_list),
        "n_nodes": len(tokens),
        "n_root": depth_starts[1] if len(depth_starts) > 1 else len(tokens),
        "n_ends": len(end_list),
        "d_max": d_max,
        "k_max": k_max,
        "tokens": tokens,
        "parent": parent,
        "depths": depths,
        "depth_starts": depth_starts,
        "child_col": child_col,
        "opt_term": opt_term,
        "anc_idx_i32": anc_idx.tobytes(),
        "anc_valid_u8": anc_valid.tobytes(),
        "node_query_ids_i32": node_query_ids.tobytes(),
    }


def _attn_attr(mod: Any, name: str, default: Any = None) -> Any:
    """Read an attention attribute from `mod` or fall back to `mod.impl` when `mod.<name>` is unset or None."""
    val = getattr(mod, name, None)
    if val is not None:
        return val
    impl = getattr(mod, "impl", None)
    if impl is not None:
        val = getattr(impl, name, None)
        if val is not None:
            return val
    return default


def _normalize_sliding_window(raw: Any) -> int | None:
    """Convert an int or FlashAttention `(left, right)` tuple into a causal window size, or `None`."""
    if raw is None:
        return None
    if isinstance(raw, tuple):
        if len(raw) != 2:
            raise ValueError(f"Unsupported sliding window tuple: {raw!r}")
        left, right = int(raw[0]), int(raw[1])
        if left < 0:
            if right not in (-1, 0):
                raise ValueError(f"Unsupported non-causal sliding window: {raw!r}")
            return None
        if right != 0:
            raise ValueError(f"Unsupported non-causal sliding window: {raw!r}")
        return left + 1
    window = int(raw)
    return window if window > 0 else None


def _trie_row_chunk_limit(vllm_config: Any, requested: int) -> int:
    """Cap `lm_head` row chunks so float32 logits stay bounded even on 248k-vocab models."""
    vocab_size = _model_vocab_size(getattr(vllm_config, "model_config", None)) or 100_000
    vocab_cap = max(256, int(1024 * 100_000 / max(vocab_size, 1)))
    return max(1, min(requested, vocab_cap))


def _check_trie_layer(
    layer: Any,
    *,
    attn_cls: type,
    fa_impl_cls: type,
    decoder_attn_type: Any,
    allowed_dtypes: tuple[Any, ...],
) -> tuple[bool, int | None]:
    """Validate one attention layer in `static_forward_context` for Split FlashAttention-2 + Triton trie scoring."""
    impl = getattr(layer, "impl", None)
    if type(layer) is not attn_cls or type(impl) is not fa_impl_cls:
        return False, None
    if getattr(impl, "vllm_flash_attn_version", None) not in (2, 3, 4):
        return False, None
    act_dtype = getattr(layer, "act_dtype", None)
    if act_dtype is not None and act_dtype not in allowed_dtypes:
        return False, None
    head_size = int(getattr(layer, "head_size", 0) or 0)
    num_heads = int(getattr(layer, "num_heads", 0) or 0)
    num_kv_heads = int(getattr(layer, "num_kv_heads", 0) or 0)
    unsupported = (
        getattr(layer, "attn_type", decoder_attn_type) != decoder_attn_type
        or head_size <= 0
        or head_size != int(getattr(layer, "head_size_v", 0) or 0)
        or num_kv_heads <= 0
        or num_heads <= 0
        or (num_heads % num_kv_heads) != 0
        or _attn_attr(layer, "kv_sharing_target_layer_name") is not None
        or getattr(layer, "kv_cache_update_bypass", False)
        or getattr(layer, "query_quant", None) is not None
        or getattr(layer, "query_pre_quantized", False)
        or str(_attn_attr(layer, "kv_cache_dtype", "auto")) != "auto"
        or getattr(layer, "has_sink", False)
        or _attn_attr(layer, "sinks") is not None
        or _attn_attr(layer, "alibi_slopes") is not None
        or getattr(layer, "use_alibi_sqrt", False)
        or int(_attn_attr(layer, "chunk_lookback", -1)) != -1
        or getattr(layer, "use_mm_prefix", False)
    )
    if unsupported:
        return False, None
    try:
        window = _normalize_sliding_window(_attn_attr(layer, "sliding_window"))
    except (TypeError, ValueError):
        return False, None
    return True, window


def _check_trie_config(vllm_config: Any, model: Any, model_runner: Any, allowed_dtypes: tuple[Any, ...]) -> bool:
    p_cfg, m_cfg = vllm_config.parallel_config, vllm_config.model_config
    static_ctx = vllm_config.compilation_config.static_forward_context
    model_dtype = getattr(m_cfg, "dtype", None)
    return bool(
        static_ctx
        and hasattr(model, "compute_logits")
        and p_cfg.tensor_parallel_size == 1
        and p_cfg.pipeline_parallel_size == 1
        and p_cfg.data_parallel_size == 1
        and getattr(p_cfg, "decode_context_parallel_size", 1) == 1
        and getattr(p_cfg, "prefill_context_parallel_size", 1) == 1
        and getattr(vllm_config, "lora_config", None) is None
        and getattr(vllm_config, "speculative_config", None) is None
        and not getattr(model_runner, "use_aux_hidden_state_outputs", False)
        and (model_dtype is None or model_dtype in allowed_dtypes)
        and not getattr(m_cfg, "is_hybrid", False)
        and not getattr(m_cfg, "uses_mrope", False)
        and not getattr(m_cfg, "is_mm_prefix_lm", False)
        and not getattr(m_cfg, "is_diffusion", False)
        and not getattr(m_cfg, "is_encoder_decoder", False)
        and getattr(m_cfg, "rswa_window", None) is None
        and not getattr(m_cfg, "masked_token_ids", None)
    )


def _load_vllm_trie_types() -> tuple[type, type, type, Any, bool, int, tuple[Any, ...]]:
    import torch
    from vllm.model_executor.layers.attention import Attention  # ty: ignore[import-not-found]
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase  # ty: ignore[import-not-found]
    from vllm.v1.attention.backend import AttentionType  # ty: ignore[import-not-found]
    from vllm.v1.attention.backends.fa_utils import (  # ty: ignore[import-not-found]
        is_flash_attn_varlen_func_available,
    )
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl  # ty: ignore[import-not-found]

    sm_major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    return (
        Attention,
        AttentionLayerBase,
        FlashAttentionImpl,
        AttentionType.DECODER,
        bool(is_flash_attn_varlen_func_available()),
        sm_major,
        (torch.float16, torch.bfloat16),
    )


def _check_trie_support(
    vllm_config: Any,
    model: Any,
    model_runner: Any = None,
    *,
    runtime: tuple[type, type, type, Any, bool, int, tuple[Any, ...]] | None = None,
) -> tuple[bool, int | None]:
    """Check whether all attention layers and runtime configs support packed Split-FA2 + Triton trie scoring."""
    attn_cls, attn_base_cls, fa_impl_cls, decoder_attn_type, fa_available, sm_major, allowed_dtypes = (
        runtime if runtime is not None else _load_vllm_trie_types()
    )
    if not fa_available or sm_major < 8 or not _check_trie_config(vllm_config, model, model_runner, allowed_dtypes):
        return False, None
    static_ctx = vllm_config.compilation_config.static_forward_context
    for mod in model.modules():
        if isinstance(mod, attn_base_cls) and type(mod) is not attn_cls:
            return False, None
    min_window: int | None = None
    for layer in static_ctx.values():
        ok, w = _check_trie_layer(
            layer,
            attn_cls=attn_cls,
            fa_impl_cls=fa_impl_cls,
            decoder_attn_type=decoder_attn_type,
            allowed_dtypes=allowed_dtypes,
        )
        if not ok:
            return False, None
        if w is not None:
            min_window = w if min_window is None else min(min_window, w)
    return True, min_window


_TRITON_TRIE_ATTN_KERNEL: Any = None


def _get_triton_trie_attn_kernel() -> Any:
    """Lazily compile the fused SRAM trie-ancestor attention Triton kernel (eliminates K/V gather copies)."""
    global _TRITON_TRIE_ATTN_KERNEL
    if _TRITON_TRIE_ATTN_KERNEL is not None:
        return _TRITON_TRIE_ATTN_KERNEL
    from vllm.triton_utils import tl, triton  # ty: ignore[import-not-found]

    @triton.jit
    def _trie_ancestor_attn_kernel(
        q_ptr, k_ptr, v_ptr, anc_idx_ptr, anc_valid_ptr, o_ptr, lse_ptr,
        stride_qb, stride_qn, stride_qh,
        stride_kb, stride_kn, stride_kh,
        stride_vb, stride_vn, stride_vh,
        stride_on, stride_oh,
        stride_anc_n,
        scale, softcap,
        n_nodes, d_max, gqa_group,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bn = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        total_bn = tl.num_programs(0).to(tl.int64)
        b = pid_bn // n_nodes
        u = pid_bn % n_nodes
        kv_h = pid_h // gqa_group

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        q = tl.load(q_ptr + b * stride_qb + u * stride_qn + pid_h * stride_qh + offs_d, mask=d_mask, other=0.0).to(tl.float32)

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for step in range(d_max):
            valid = tl.load(anc_valid_ptr + u * stride_anc_n + step)
            if valid != 0:
                anc = tl.load(anc_idx_ptr + u * stride_anc_n + step).to(tl.int64)
                k = tl.load(k_ptr + b * stride_kb + anc * stride_kn + kv_h * stride_kh + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                score = tl.sum(q * k, axis=0) * scale
                if softcap > 0.0:
                    x = score / softcap
                    e2 = tl.exp(-2.0 * tl.abs(x))
                    t = (1.0 - e2) / (1.0 + e2)
                    score = softcap * tl.where(x >= 0.0, t, -t)
                m_new = tl.maximum(m_i, score)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(score - m_new)
                v = tl.load(v_ptr + b * stride_vb + anc * stride_vn + kv_h * stride_vh + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                acc = acc * alpha + p * v
                l_i = l_i * alpha + p
                m_i = m_new

        out = acc / l_i
        lse = m_i + tl.log(l_i)
        tl.store(o_ptr + pid_bn * stride_on + pid_h * stride_oh + offs_d, out.to(o_ptr.dtype.element_ty), mask=d_mask)
        tl.store(lse_ptr + pid_h * total_bn + pid_bn, lse)

    _TRITON_TRIE_ATTN_KERNEL = _trie_ancestor_attn_kernel
    return _TRITON_TRIE_ATTN_KERNEL


def _run_trie_ancestor_attn(
    q_t: Any,
    k_t: Any,
    v_t: Any,
    anc_idx: Any,
    anc_valid: Any,
    *,
    b_size: int,
    n_nodes: int,
    h_q: int,
    h_kv: int,
    head_d: int,
    scale: float,
    softcap: float,
) -> tuple[Any, Any]:
    """Compute exact Trie x Trie ancestor attention in SRAM via Triton, returning (O_tt [B*N, H, D], LSE_tt [H, B*N])."""
    import torch
    from vllm.triton_utils import triton  # ty: ignore[import-not-found]

    q_b = (q_t if q_t.stride(-1) == 1 else q_t.contiguous()).view(b_size, n_nodes, h_q, head_d)
    k_b = (k_t if k_t.stride(-1) == 1 else k_t.contiguous()).view(b_size, n_nodes, h_kv, head_d)
    v_b = (v_t if v_t.stride(-1) == 1 else v_t.contiguous()).view(b_size, n_nodes, h_kv, head_d)
    total_bn = b_size * n_nodes
    o_tt_flat = torch.empty((total_bn, h_q, head_d), dtype=q_t.dtype, device=q_t.device)
    lse_tt_flat = torch.empty((h_q, total_bn), dtype=torch.float32, device=q_t.device)
    kernel = _get_triton_trie_attn_kernel()
    block_d = int(triton.next_power_of_2(head_d))
    kernel[(total_bn, h_q)](
        q_b, k_b, v_b, anc_idx, anc_valid, o_tt_flat, lse_tt_flat,
        q_b.stride(0), q_b.stride(1), q_b.stride(2),
        k_b.stride(0), k_b.stride(1), k_b.stride(2),
        v_b.stride(0), v_b.stride(1), v_b.stride(2),
        o_tt_flat.stride(0), o_tt_flat.stride(1),
        anc_idx.stride(0),
        scale, softcap,
        n_nodes, int(anc_idx.shape[1]), h_q // h_kv,
        HEAD_DIM=head_d,
        BLOCK_D=block_d,
    )
    return o_tt_flat, lse_tt_flat


def _make_trie_attention_proxy(
    real_attn: Any,
    *,
    t_prompt: int,
    max_p: int,
    cu_p: Any,
    cu_t: Any,
    b_size: int,
    n_nodes: int,
    anc_idx: Any,
    anc_valid: Any,
) -> Any:
    """Wrap one vLLM Attention layer with Split FA2 varlen + fused Triton trie-ancestor attn + merge_attn_states."""
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func  # ty: ignore[import-not-found]
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states  # ty: ignore[import-not-found]

    impl = real_attn.impl
    h_q, h_kv, head_d = int(real_attn.num_heads), int(real_attn.num_kv_heads), int(real_attn.head_size)
    scale = float(getattr(impl, "scale", head_d**-0.5))
    softcap = float(getattr(impl, "logits_soft_cap", 0.0) or 0.0)
    sw = _normalize_sliding_window(_attn_attr(real_attn, "sliding_window"))
    window_size = (sw - 1, 0) if sw is not None else (-1, -1)
    fa_version = int(impl.vllm_flash_attn_version)

    class _TrieAttentionImpl:
        def forward(
            self,
            layer: Any,
            query: Any,
            key: Any,
            value: Any,
            kv_cache: Any,
            attn_metadata: Any,
            output: Any,
            output_scale: Any = None,
            output_block_scale: Any = None,
        ) -> Any:
            del layer, kv_cache, attn_metadata
            if key is None or value is None or output_scale is not None or output_block_scale is not None:
                raise RuntimeError("Trie attention proxy requires unquantized non-null Q/K/V and output")
            q_p, k_p, v_p, o_p = query[:t_prompt], key[:t_prompt], value[:t_prompt], output[:t_prompt]
            q_t, k_t, v_t, o_t = query[t_prompt:], key[t_prompt:], value[t_prompt:], output[t_prompt:]

            flash_attn_varlen_func(
                q=q_p, k=k_p, v=v_p, out=o_p,
                cu_seqlens_q=cu_p, max_seqlen_q=max_p,
                cu_seqlens_k=cu_p, max_seqlen_k=max_p,
                softmax_scale=scale, causal=True,
                window_size=window_size, softcap=softcap, fa_version=fa_version,
            )
            o_tp, lse_tp = flash_attn_varlen_func(
                q=q_t, k=k_p, v=v_p, out=o_t,
                cu_seqlens_q=cu_t, max_seqlen_q=n_nodes,
                cu_seqlens_k=cu_p, max_seqlen_k=max_p,
                softmax_scale=scale, causal=False,
                window_size=(-1, -1), softcap=softcap,
                return_softmax_lse=True, fa_version=fa_version,
            )
            o_tt_flat, lse_tt_flat = _run_trie_ancestor_attn(
                q_t, k_t, v_t, anc_idx, anc_valid,
                b_size=b_size, n_nodes=n_nodes, h_q=h_q, h_kv=h_kv,
                head_d=head_d, scale=scale, softcap=softcap,
            )
            merge_attn_states(o_t, o_tp, lse_tp, o_tt_flat, lse_tt_flat)
            return output

    class _TrieAttentionProxy:
        __slots__ = ("impl", "kv_cache")

        def __init__(self) -> None:
            self.impl = _TrieAttentionImpl()
            self.kv_cache = None

    return _TrieAttentionProxy()


def _reduce_trie_logprobs(
    model: Any,
    hidden: Any,
    trie: dict[str, Any],
    cu_p: Any,
    t_prompt: int,
    b_size: int,
    dev: Any,
    *,
    chunk_size: int = 1024,
    token_logprobs_fn: Any = None,
) -> dict[str, Any] | None:
    """Project scored root and trie rows through lm_head in bounded chunks and sum option log-probabilities."""
    import torch

    if token_logprobs_fn is None:
        from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs  # ty: ignore[import-not-found]

        token_logprobs_fn = compute_token_logprobs

    n_nodes, n_root, n_ends, d_max = trie["n_nodes"], trie["n_root"], trie["n_ends"], trie["d_max"]
    h_root = hidden.index_select(0, (cu_p[1:] - 1).to(torch.int64))
    root_lp = torch.empty((b_size, n_root), dtype=torch.float32, device=dev)
    for a in range(0, b_size, chunk_size):
        b = min(a + chunk_size, b_size)
        logits_r = model.compute_logits(h_root[a:b])
        if logits_r is None:
            return None
        root_lp[a:b] = token_logprobs_fn(logits_r, trie["root_tokens"].unsqueeze(0).expand(b - a, n_root))
        del logits_r
    del h_root

    h_trie = hidden[t_prompt:]
    total_trie = b_size * n_nodes
    nq_base = trie["node_query_ids"]
    trie_lp_flat = torch.empty((total_trie, trie["k_max"]), dtype=torch.float32, device=dev)
    for a in range(0, total_trie, chunk_size):
        b = min(a + chunk_size, total_trie)
        logits_c = model.compute_logits(h_trie[a:b])
        if logits_c is None:
            return None
        nq_chunk = nq_base.index_select(0, torch.arange(a, b, device=dev) % n_nodes)
        trie_lp_flat[a:b] = token_logprobs_fn(logits_c, nq_chunk)
        del logits_c, nq_chunk

    trie_lp_f32 = trie_lp_flat.view(b_size, n_nodes, trie["k_max"])
    edge_lp = torch.empty((b_size, n_nodes), dtype=torch.float64, device=dev)
    edge_lp[:, :n_root] = root_lp.to(torch.float64)
    del root_lp
    if n_nodes > n_root:
        edge_lp[:, n_root:] = trie_lp_f32[:, trie["parent"][n_root:], trie["child_col"][n_root:]].to(torch.float64)

    depth_starts, parent = trie["depth_starts"], trie["parent"]
    for d_idx in range(1, d_max):
        s_d, e_d = depth_starts[d_idx], depth_starts[d_idx + 1]
        if e_d > s_d:
            edge_lp[:, s_d:e_d] += edge_lp[:, parent[s_d:e_d]]

    opt_term = trie["opt_term"]
    total = edge_lp[:, opt_term] + torch.logsumexp(trie_lp_f32[:, opt_term, :n_ends].to(torch.float64), dim=-1)
    arr = total.cpu().numpy()
    if not np.isfinite(arr).all():
        return None
    return {"shape": [int(arr.shape[0]), int(arr.shape[1])], "scores_f64": arr.tobytes()}


def _validate_worker_trie_payload(
    prompts: Sequence[Sequence[int]], trie_data: dict[str, Any] | None, vocab_size: int | None
) -> list[list[int]]:
    """Validate prompt and trie token IDs inside the worker before touching GPU embeddings or logprobs."""
    if len(prompts) == 0 or any(len(p) == 0 for p in prompts):
        raise ValueError("every prompt needs at least one token to condition on")
    clean_prompts = [[_validate_token_id(t, vocab_size, "prompt") for t in p] for p in prompts]
    if trie_data is not None:
        for tok in trie_data["tokens"]:
            _validate_token_id(tok, vocab_size, "option")
        n_nodes, k_max = int(trie_data["n_nodes"]), int(trie_data["k_max"])
        nq = np.frombuffer(trie_data["node_query_ids_i32"], dtype=np.int32).reshape(n_nodes, k_max)
        if nq.size and (int(nq.min()) < 0 or (vocab_size is not None and int(nq.max()) >= vocab_size)):
            raise ValueError(f"trie query token id outside [0, {vocab_size})")
    return clean_prompts


class VllmScoringExtension:
    """vLLM worker extension for single-pass Split-FA2 + Triton trie option scoring."""

    def vllm_inf_init_scoring(self) -> dict[str, Any]:
        """Report whether single-pass trie scoring is supported on this worker."""
        model_runner = getattr(self, "model_runner", None)
        vllm_config = getattr(self, "vllm_config", None)
        self._vllm_inf_trie_gpu_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        if model_runner is None or vllm_config is None:
            return {"supports_trie": False}
        supports, min_window = _check_trie_support(vllm_config, model_runner.get_model(), model_runner)
        return {
            "supports_trie": supports,
            "min_sliding_window": min_window,
            "max_model_len": int(vllm_config.model_config.max_model_len),
            "max_num_batched_tokens": int(vllm_config.scheduler_config.max_num_batched_tokens),
        }

    def _vllm_inf_get_gpu_trie(self, trie_key: str, trie_data: dict[str, Any] | None) -> dict[str, Any] | None:
        import torch

        cache = getattr(self, "_vllm_inf_trie_gpu_cache", None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
            self._vllm_inf_trie_gpu_cache = cache
        cached = cache.get(trie_key)
        if cached is not None:
            cache.move_to_end(trie_key)
            return cached
        if trie_data is None:
            return None
        dev = getattr(self, "device")
        n_nodes, d_max, k_max = int(trie_data["n_nodes"]), int(trie_data["d_max"]), int(trie_data["k_max"])
        anc_idx_np = np.frombuffer(trie_data["anc_idx_i32"], dtype=np.int32).reshape(n_nodes, d_max).copy()
        anc_valid_np = np.frombuffer(trie_data["anc_valid_u8"], dtype=np.uint8).reshape(n_nodes, d_max).copy()
        nq_np = np.frombuffer(trie_data["node_query_ids_i32"], dtype=np.int32).reshape(n_nodes, k_max).copy()
        cached = {
            "n_nodes": n_nodes,
            "n_root": int(trie_data["n_root"]),
            "n_ends": int(trie_data["n_ends"]),
            "d_max": d_max,
            "k_max": k_max,
            "depth_starts": [int(x) for x in trie_data["depth_starts"]],
            "tokens": torch.tensor(trie_data["tokens"], dtype=torch.int32, device=dev),
            "depths": torch.tensor(trie_data["depths"], dtype=torch.int64, device=dev),
            "parent": torch.tensor(trie_data["parent"], dtype=torch.int64, device=dev),
            "child_col": torch.tensor(trie_data["child_col"], dtype=torch.int64, device=dev),
            "opt_term": torch.tensor(trie_data["opt_term"], dtype=torch.int64, device=dev),
            "root_tokens": torch.tensor(trie_data["tokens"][: int(trie_data["n_root"])], dtype=torch.int64, device=dev),
            "anc_idx": torch.from_numpy(anc_idx_np).to(device=dev, dtype=torch.int32),
            "anc_valid": torch.from_numpy(anc_valid_np).to(device=dev, dtype=torch.uint8),
            "node_query_ids": torch.from_numpy(nq_np).to(device=dev, dtype=torch.int64),
        }
        cache[trie_key] = cached
        if len(cache) > TRIE_CACHE_CAPACITY:
            cache.popitem(last=False)
        return cached

    def _vllm_inf_run_trie_forward(
        self,
        vllm_config: Any,
        prompts: list[list[int]],
        trie: dict[str, Any],
        *,
        skip_compiled: bool,
        dev: Any,
    ) -> dict[str, Any] | None:
        import torch
        from vllm.config.compilation import CUDAGraphMode  # ty: ignore[import-not-found]
        from vllm.forward_context import ForwardContext, override_forward_context  # ty: ignore[import-not-found]
        from vllm.v1.worker.gpu.sample.prompt_logprob import CHUNK_SIZE  # ty: ignore[import-not-found]

        b_size, n_nodes = len(prompts), trie["n_nodes"]
        p_lens = [len(p) for p in prompts]
        t_prompt, max_p = sum(p_lens), max(p_lens)
        cu_p_list = [0]
        for length in p_lens:
            cu_p_list.append(cu_p_list[-1] + length)
        cu_p = torch.tensor(cu_p_list, dtype=torch.int32, device=dev)
        cu_t = torch.arange(0, (b_size + 1) * n_nodes, n_nodes, dtype=torch.int32, device=dev)

        p_ids = torch.tensor([tok for p in prompts for tok in p], dtype=torch.int32, device=dev)
        p_pos = torch.tensor([pos for length in p_lens for pos in range(length)], dtype=torch.int64, device=dev)
        t_pos = (
            torch.tensor([length - 1 for length in p_lens], dtype=torch.int64, device=dev)[:, None]
            + trie["depths"][None, :]
        ).reshape(-1)
        input_ids = torch.cat([p_ids, trie["tokens"].repeat(b_size)], dim=0)
        positions = torch.cat([p_pos, t_pos], dim=0)

        static_ctx = vllm_config.compilation_config.static_forward_context
        proxy_layers = {
            name: _make_trie_attention_proxy(
                layer, t_prompt=t_prompt, max_p=max_p, cu_p=cu_p, cu_t=cu_t,
                b_size=b_size, n_nodes=n_nodes, anc_idx=trie["anc_idx"], anc_valid=trie["anc_valid"],
            )
            for name, layer in static_ctx.items()
        }
        fwd_ctx = ForwardContext(
            no_compile_layers=proxy_layers,
            attn_metadata=None,
            slot_mapping={},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            skip_compiled=skip_compiled,
        )
        model = getattr(self, "model_runner").get_model()
        row_chunk = _trie_row_chunk_limit(vllm_config, CHUNK_SIZE)
        with torch.inference_mode():
            with override_forward_context(fwd_ctx):
                hidden = model(input_ids=input_ids, positions=positions)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            return _reduce_trie_logprobs(
                model, hidden, trie, cu_p, t_prompt, b_size, dev, chunk_size=row_chunk
            )

    def vllm_inf_score_option_trie(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Score a micro-batch of prompts against a shared option prefix trie in one packed model forward."""
        import torch

        vllm_config = getattr(self, "vllm_config")
        vocab_size = _model_vocab_size(vllm_config.model_config)
        try:
            prompts = _validate_worker_trie_payload(payload["prompts"], payload.get("trie"), vocab_size)
        except ValueError as exc:
            return {"validation_error": str(exc)}
        dev = getattr(self, "device")
        oom = False
        try:
            trie = self._vllm_inf_get_gpu_trie(str(payload["trie_key"]), payload.get("trie"))
            if trie is None:
                return {"cache_miss": True}
            max_model_len = int(vllm_config.model_config.max_model_len)
            if max(len(p) for p in prompts) + trie["d_max"] + 2 > max_model_len:
                return None
            return self._vllm_inf_run_trie_forward(
                vllm_config, prompts, trie, skip_compiled=bool(payload.get("skip_compiled", True)), dev=dev
            )
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            # Clear allocator cache only after exiting the except block so traceback frames release GPU tensors.
            torch.cuda.empty_cache()
            return {"oom": True}
        return None


def outputs_path(results_json: Path) -> Path:
    """The file of full model outputs that sits beside a results JSON."""
    return results_json.with_name(results_json.stem + ".outputs.jsonl")


def load_tokenizer(model: str, revision: str | None = None) -> Any:
    """The tokenizer alone, to measure prompts before choosing a context length."""
    from vllm.tokenizers import get_tokenizer  # ty: ignore[import-not-found]

    return get_tokenizer(model, revision=revision)


def model_properties(model: str, revision: str | None = None) -> dict[str, Any]:
    """Context length, shipped quantization and whether the checkpoint also takes images."""
    from vllm.transformers_utils.config import get_config  # ty: ignore[import-not-found]

    config = get_config(model, trust_remote_code=False, revision=revision)
    text_config = getattr(config, "text_config", None) or config
    quantization = getattr(config, "quantization_config", None) or {}
    if not isinstance(quantization, dict):
        quantization = vars(quantization)
    method = quantization.get("quant_method")
    architectures = list(getattr(config, "architectures", None) or [])
    return {
        "architectures": architectures,
        "model_type": getattr(config, "model_type", None),
        "max_position_embeddings": getattr(text_config, "max_position_embeddings", None),
        "official_quant_method": None if method is None else str(getattr(method, "value", method)),
        "is_hybrid": "linear_attention" in (getattr(text_config, "layer_types", None) or ()),
        "supports_replayssm": any(name.startswith("Qwen3_5") for name in architectures),
        "is_multimodal": getattr(config, "vision_config", None) is not None
        or any("ConditionalGeneration" in name for name in architectures),
    }


def resolve_quantization(requested: str, official: str | None) -> str:
    """A checkpoint that ships quantized keeps its own method; otherwise the request applies."""
    if official is None or requested in ("auto", "none"):
        return requested
    if requested != official:
        print(f"[vllm] Checkpoint ships {official!r} weights; ignoring --quantization {requested}.", flush=True)
    return "auto"


def fit_context(
    longest_prompt: int, sampling: Sampling, *, thinking: bool, native_max: int | None, requested: int = 0
) -> tuple[int, Sampling]:
    """Pick the context length, and shorten the first pass if the model cannot hold all of it."""
    first, second = sampling.first_pass_tokens(thinking), sampling.second_pass_tokens(thinking)
    length = requested or max(4096, longest_prompt + first + second + 256)
    if native_max is not None and length > native_max:
        print(f"[vllm] Context {length} is over the model's {native_max}; using {native_max}.", flush=True)
        length = native_max
    room = length - longest_prompt - second
    if room < 1:
        raise ValueError(f"a {longest_prompt}-token prompt leaves no room to write in a {length}-token context")
    if first <= room:
        return length, sampling
    print(f"[vllm] First pass cut from {first} to {room} tokens to fit the {length}-token context.", flush=True)
    field = "think_budget" if second else "max_new_tokens"
    return length, sampling.model_copy(update={field: room})


def thinking_enabled(mode: str, model: str, chat_template: str) -> bool:
    if mode != "auto":
        return mode == "on"
    name = model.lower()
    return "think" in name or ("enable_thinking" in chat_template and "-base" not in name)


def encode_prompts(tokenizer: Any, texts: Sequence[str], *, thinking: bool, raw: bool = False) -> list[list[int]]:
    """Wrap each text as one user turn in the model's chat template, or send it as is when `raw`."""
    if raw:
        return [list(tokenizer.encode(text)) for text in texts]
    template = str(getattr(tokenizer, "chat_template", None) or "")
    if not template:
        raise ValueError("this tokenizer has no chat template; pass --raw-prompt for a base model")
    switch = {"enable_thinking": thinking} if "enable_thinking" in template else {}
    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **switch
        )
        for text in texts
    ]
    # The template already wrote any begin token.
    return [list(tokenizer.encode(text, add_special_tokens=False)) for text in rendered]


def strip_special_strings(text: str, special_tokens: Sequence[str] = ()) -> str:
    """Remove special tokens such as <|im_end|> and keep the <think> tags."""
    for token in sorted(set(special_tokens), key=len, reverse=True):
        if token and token not in ("<think>", CLOSE_THINK):
            text = text.replace(token, "")
    return text


def extract_answer(raw_text: str, is_think: bool, special_tokens: Sequence[str] = ()) -> tuple[str, str, bool]:
    """Split a completion into `(thought, answer, closed its thought)` and unwrap a code fence.

    The prompt may have opened <think> already (OLMo 3 Think, Qwen3.5) or the model may write both
    tags itself (Qwen3). With thinking off, an empty leading thought is dropped.
    """
    text = strip_special_strings(raw_text, special_tokens)
    before, tag, after = text.partition(CLOSE_THINK)
    if is_think:
        # After a forced close, the model sometimes writes its own close tag as well.
        thought, body = before.replace("<think>", "").strip(), after.lstrip().removeprefix(CLOSE_THINK)
    else:
        thought, body = "", after if tag else text
    fence = re.search(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", body, flags=re.S)
    return thought, (fence.group(1) if fence else body).strip(), bool(tag) and is_think


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {raw!r}")
    return value


def add_inference_arguments(ap: argparse.ArgumentParser) -> None:
    """Flags shared by this script and by launchers that pass them on to it."""
    ap.add_argument("--sampling-preset", default="custom", choices=tuple(SAMPLING_PRESETS),
                    help="A model card's sampling settings. Any explicit flag below overrides its field.")
    ap.add_argument("--thinking-mode", choices=("auto", "on", "off"))
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--min-p", type=float)
    ap.add_argument("--presence-penalty", type=float)
    ap.add_argument("--repetition-penalty", type=float)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--think-budget", type=int, default=THINK_BUDGET,
                    help="Thinking tokens before the answer is forced. 0 lets thought and answer share --max-new-tokens.")
    ap.add_argument("--answer-tokens", type=int, default=256, help="Answer tokens after a forced close.")
    ap.add_argument("--loop-repeats", type=int, default=LOOP_REPEATS,
                    help="Stop a thought that repeats one phrase this many times in a row, then ask for the answer. 0 is off.")
    ap.add_argument("--seed", type=int, default=521)
    ap.add_argument("--quantization", default="auto", choices=QUANTIZATION_CHOICES,
                    help="auto keeps a checkpoint's own quantization; the rest quantize plain weights on load.")
    ap.add_argument("--kv-cache-dtype", default="auto", choices=("auto", "fp8"))
    ap.add_argument("--language-model-only", default="auto", choices=("auto", "on", "off"),
                    help="Skip the vision encoder. auto does so for checkpoints that have one.")
    ap.add_argument("--gpu-memory-utilization", type=float,
                    help="Share of GPU memory vLLM may use. Leave it out: vLLM then fits the biggest batch it can.")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=0, help="0 picks it from the prompts and budgets.")
    ap.add_argument("--max-num-batched-tokens", type=_positive_int,
                    help="Max tokens per scheduler step. Leave unset for vLLM's GPU default (8192 on A100/L4, 16384 on H100).")
    ap.add_argument("--max-num-seqs", type=_positive_int,
                    help="Max concurrent sequences per scheduler step. Leave unset for vLLM's GPU default (256 on A100/L4, 1024 on H100); 1024 speeds up dense A100-80GB scoring.")
    ap.add_argument("--gdn-prefill-backend", default="auto", choices=GDN_PREFILL_BACKENDS,
                    help="Gated DeltaNet prefill kernel for Qwen3.5. auto picks flashinfer on H100 and triton on A100/L4; cutedsl is Blackwell-only.")
    ap.add_argument("--no-prefix-caching", action="store_true",
                    help="Recompute shared prompt starts every time, to time a run without the cache.")
    ap.add_argument("--use-replayssm", default="auto", choices=("auto", "on", "off"),
                    help="Triton ReplaySSM decode kernels. auto turns them on for supported architectures (Qwen3.5).")
    ap.add_argument("--raw-prompt", action="store_true", help="Send prompts without a chat template (base models).")
    ap.add_argument("--smoke", action="store_true", help="Run one task per arm and print the decodes.")


def resolve_sampling_config(args: argparse.Namespace) -> dict[str, Any]:
    """The preset's fields, with any explicit flag on top."""
    explicit = {field: getattr(args, field) for field in SAMPLING_FIELDS if getattr(args, field) is not None}
    return {**SAMPLING_PRESETS[args.sampling_preset], **explicit}


def build_sampling(args: argparse.Namespace) -> Sampling:
    config = resolve_sampling_config(args)
    del config["thinking_mode"]
    return Sampling(
        n_samples=args.n_samples,
        max_new_tokens=args.max_new_tokens,
        think_budget=args.think_budget,
        answer_tokens=args.answer_tokens,
        loop_repeats=args.loop_repeats,
        seed=args.seed,
        **config,
    )


def smoke_tasks(tasks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The first task of each arm, or the first three when tasks have no arms."""
    first = {task["arm"]: task for task in reversed(tasks) if "arm" in task}
    return [task for task in tasks if first.get(task.get("arm")) is task] or list(tasks[:3])


def _result_row(
    task: dict[str, Any], sample_idx: int, completion: Completion, thinking: bool, special_tokens: Sequence[str]
) -> dict[str, Any]:
    thought, answer, closed = extract_answer(completion.text, thinking, special_tokens)
    labels = {k: v for k, v in task.items() if k != "user_prompt" and isinstance(v, (str, int, float))}
    return {
        **labels,
        "sample_idx": sample_idx,
        "n_new_tokens": len(completion.token_ids),
        "hit_eos": completion.hit_eos,
        "hit_close_think": (closed and not completion.budget_forced) if thinking else None,
        "budget_forced": completion.budget_forced if thinking else None,
        "looped": completion.looped if thinking else None,
        "hit_token_limit": completion.hit_token_limit if thinking else None,
        "thought_chars": len(thought),
        "thought_text": thought,
        "raw_text": strip_special_strings(completion.text, special_tokens),
        "answer_text": answer,
    }


def run_tasks(args: argparse.Namespace) -> dict[str, Any]:
    """Load the model, answer every task and return the results payload."""
    require_colab_or_modal()
    started = time.perf_counter()
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    if args.smoke:
        tasks = smoke_tasks(tasks)
    properties = model_properties(args.model, args.revision)
    tokenizer = load_tokenizer(args.model, args.revision)
    template = str(getattr(tokenizer, "chat_template", None) or "")
    mode = resolve_sampling_config(args)["thinking_mode"]
    thinking = not args.raw_prompt and thinking_enabled(mode, args.model, template)
    prompts = encode_prompts(tokenizer, [t["user_prompt"] for t in tasks], thinking=thinking, raw=args.raw_prompt)
    max_model_len, sampling = fit_context(
        max(map(len, prompts)),
        build_sampling(args),
        thinking=thinking,
        native_max=properties["max_position_embeddings"],
        requested=args.max_model_len,
    )
    only = args.language_model_only
    settings = EngineSettings(
        model=args.model,
        revision=args.revision,
        max_model_len=max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gdn_prefill_backend=args.gdn_prefill_backend,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        quantization=resolve_quantization(args.quantization, properties["official_quant_method"]),
        kv_cache_dtype=args.kv_cache_dtype,
        enable_prefix_caching=False if args.no_prefix_caching else None,
        text_only=only == "on" or (only == "auto" and properties["is_multimodal"]),
        use_replayssm=args.use_replayssm == "on"
        or (args.use_replayssm == "auto" and properties["supports_replayssm"]),
        seed=args.seed,
    )
    with VllmEngine(settings, save_to=outputs_path(args.out_json)) as engine:
        completions = engine.generate(prompts, sampling, thinking=thinking)
        throughput, prefix_cache = engine.throughput(), engine.prefix_cache()
        hardware, version, eos_ids, load_sec = engine.hardware(), engine.version, engine.eos_ids, engine.load_sec

    special_tokens = list(tokenizer.all_special_tokens)
    results = [
        _result_row(task, i, completion, thinking, special_tokens)
        for task, row in zip(tasks, completions, strict=True)
        for i, completion in enumerate(row)
    ]
    return {
        "schema_version": "chat_eval_raw_v3",
        "hf_repo": args.model,
        "revision": args.revision,
        "engine": "vllm",
        "vllm_version": version,
        "sampling_preset": args.sampling_preset,
        "thinking_mode": mode,
        "is_think": thinking,
        "raw_prompt": args.raw_prompt,
        "smoke": args.smoke,
        "model_config": properties,
        "engine_settings": settings.model_dump(),
        "sampling": {**sampling.model_dump(), "eos_token_ids": eos_ids},
        "hardware": hardware,
        "timings_sec": {
            "load": round(load_sec, 2),
            "total": round(time.perf_counter() - started, 2),
        },
        "throughput": throughput,
        "prefix_cache": prefix_cache,
        "thinking": thinking_summary(results) if thinking else None,
        "results": results,
    }


def thinking_summary(results: Sequence[dict[str, Any]]) -> dict[str, int]:
    """How the thoughts ended. One cut off by the budget means the budget was too small to judge the model by."""
    lengths = sorted(r["n_new_tokens"] for r in results)
    closed = sum(bool(r["hit_close_think"]) for r in results)
    unclosed = [r for r in results if not r["hit_close_think"]]
    looped, cut_off = (sum(bool(r[key]) for r in unclosed) for key in ("looped", "hit_token_limit"))
    return {
        "samples": len(results),
        "closed_on_their_own": closed,
        "stopped_in_a_loop": looped,
        "cut_off_by_budget": cut_off,
        "ended_without_closing": len(unclosed) - looped - cut_off,
        "answers_stopped_in_a_loop": sum(bool(r["looped"] and r["hit_close_think"]) for r in results),
        "empty_answers": sum(not r["answer_text"].strip() for r in results),
        "median_new_tokens": lengths[len(lengths) // 2],
        "max_new_tokens": lengths[-1],
    }


def print_smoke(results: Sequence[dict[str, Any]]) -> None:
    """Print decodes to read by eye before a full run."""
    for r in results:
        shown = ("n_new_tokens", "hit_eos", "hit_close_think", "budget_forced", "looped", "hit_token_limit")
        flags = ", ".join(f"{k}={r[k]}" for k in shown)
        print(f"\n--- {r.get('task_id')} sample {r['sample_idx']} ({flags})", flush=True)
        if r["thought_text"]:
            print(f"[THOUGHT] {r['thought_text'][:450]}", flush=True)
        print(f"[ANSWER]\n{r['answer_text'][:600]}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face repo or local checkpoint folder.")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    add_inference_arguments(ap)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    payload = run_tasks(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out_json.with_name(args.out_json.name + ".tmp")
    partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(args.out_json)
    speed, hardware = payload["throughput"]["generate"], payload["hardware"]
    print(
        f"EVAL_DONE {args.out_json} gen={speed['seconds']}s tok={speed['output_tokens']} "
        f"({speed['output_tokens_per_sec']} output tok/s) nvml_peak={hardware['peak_nvml_used_gb']}/{hardware['vram_total_gb']}GB",
        flush=True,
    )
    if payload["thinking"]:
        print(f"THINKING {json.dumps(payload['thinking'])}", flush=True)
    if args.smoke:
        print_smoke(payload["results"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
