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
import json
import os
import re
import subprocess
import sys
import threading
import time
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
GDN_PREFILL_BACKENDS = ("auto", "flashinfer", "triton", "cutedsl")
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
        try:
            arguments = self._engine_arguments(settings)
            props = model_properties(settings.model, settings.revision)
            hybrid = bool(props["is_hybrid"])
            supports_replayssm = bool(props.get("supports_replayssm", False))
            self._hybrid_cache = hybrid and settings.enable_prefix_caching is not False
            if self._hybrid_cache:
                arguments |= self._hybrid_cache_arguments(settings)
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

    @staticmethod
    def _engine_arguments(settings: EngineSettings) -> dict[str, Any]:
        special = {
            "quantization",
            "kv_cache_dtype",
            "text_only",
            "use_replayssm",
            "gdn_prefill_backend",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
        }
        kwargs = settings.model_dump(exclude=special)
        # vLLM counts prefix cache hits only with its stats on.
        kwargs["disable_log_stats"] = False
        for name in ("max_num_batched_tokens", "gpu_memory_utilization"):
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

    def _run(
        self, kind: str, prompts: Sequence[Sequence[int]], per_prompt: Sequence[dict[str, Any]] = (), **shared: Any
    ) -> list[Any]:
        """Run one batch with `shared` sampling parameters, plus one dict per prompt where they differ."""
        if not prompts:
            return []
        batch = [{"prompt_token_ids": list(ids)} for ids in prompts]
        # vLLM deep-copies the parameters of every request unless told that each request has its own.
        params: Any = [self._sampling_params(**shared, **own, skip_clone=True) for own in per_prompt]
        params = params or self._sampling_params(**shared)
        started = time.perf_counter()
        outputs = self._llm.generate(batch, params, use_tqdm=False)
        self._throughput[kind].add(outputs, time.perf_counter() - started)
        return outputs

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

    def score_continuations(self, pairs: Sequence[tuple[Sequence[int], Sequence[int]]]) -> list[tuple[float, int]]:
        """`(sum of log P, token count)` in nats for each `(prompt ids, continuation ids)` pair.

        vLLM skips its prefix cache when scoring, unless told which row scoring starts at. The last
        prompt token predicts the first continuation token, so everything before it can be reused.
        """
        if any(not prompt for prompt, _ in pairs):
            raise ValueError("every pair needs at least one prompt token to condition on")
        scored = [(prompt, [*prompt, *continuation]) for prompt, continuation in pairs if continuation]
        outputs = self._run(
            "score",
            [ids for _, ids in scored],
            [{"prompt_logprob_start": len(prompt) - 1} for prompt, _ in scored],
            skip_reading_prefix_cache=False,
            max_tokens=1,
            temperature=0.0,
            prompt_logprobs=0,
            detokenize=False,
            flat_logprobs=True,
        )
        totals = iter(
            _sum_continuation_logprobs(output.prompt_logprobs, ids, len(prompt))
            for (prompt, ids), output in zip(scored, outputs, strict=True)
        )
        return [(next(totals), len(continuation)) if continuation else (0.0, 0) for _, continuation in pairs]

    def option_logprobs(
        self, prompts: Sequence[Sequence[int]], options: Sequence[Sequence[int]], end_ids: Sequence[int]
    ) -> list[list[float]]:
        """log P of each option, followed by any one of `end_ids`, after each prompt. One row per prompt.

        For a fixed list of answers, such as every legal Pokemon name. It sends fewer requests than
        `score_continuations`: one covers every ending, and every option that begins a longer option.
        vLLM reads 20 tokens per position at most, so `end_ids` can hold 19. On a hybrid model such as
        Qwen3.5 it is also the only scoring call that makes sure every prompt length is reused.
        """
        if not all(options) or not end_ids or len(set(end_ids)) != len(end_ids):
            raise ValueError("options need at least one token each, and end_ids must be distinct and not empty")
        if any(not prompt for prompt in prompts):
            raise ValueError("every prompt needs at least one token to condition on")
        if not self._hybrid_cache:
            return self._score_options(prompts, options, end_ids)
        rows = []
        for prompt in prompts:
            # The prompt goes alone first, so its state is stored before the options ask for it. Without this,
            # prompts of 400 and 560 tokens, both multiples of the 16-token match unit, were never reused.
            # One prompt at a time: nine prompts took 61 s this way and 145 s stored and scored together.
            self._run("score", [prompt], max_tokens=1, temperature=0.0, detokenize=False)
            rows += self._score_options([prompt], options, end_ids)
        return rows

    def _score_options(
        self, prompts: Sequence[Sequence[int]], options: Sequence[Sequence[int]], end_ids: Sequence[int]
    ) -> list[list[float]]:
        paths, path_of = option_paths(options)
        # Row k asks for the path's next token and for every ending. The last row has no next token, and -1 skips it.
        wanted = [np.array([[token, *end_ids] for token in (*path, -1)], dtype=np.int32) for path in paths]
        outputs = self._run(
            "score",
            [[*prompt, *path, end_ids[0]] for prompt in prompts for path in paths],
            [
                {"prompt_logprob_start": len(prompt) - 1, "prompt_logprob_token_ids": ids}
                for prompt in prompts
                for ids in wanted
            ],
            skip_reading_prefix_cache=False,
            max_tokens=1,
            temperature=0.0,
            detokenize=False,
        )
        rows = []
        for first in range(0, len(outputs), len(paths) or 1):
            tables = [o.prompt_token_id_logprobs.astype(np.float64) for o in outputs[first : first + len(paths)]]
            rows.append([
                float(tables[i][: len(option), 0].sum() + np.logaddexp.reduce(tables[i][len(option), 1:]))
                for i, option in zip(path_of, options, strict=True)
            ])
        return rows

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


def _sum_continuation_logprobs(prompt_logprobs: Any, ids: Sequence[int], start: int) -> float:
    """Sum log P over `[start, len(ids))`, reading FlatLogprobs column views without building dicts."""
    # With prompt_logprobs=0 and prompt_logprob_start=start-1, positions 0..start-1 hold 0 entries and
    # each continuation position holds 1 entry; checking start_indices[start:] == range(n) verifies that layout.
    n = len(ids) - start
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


def option_paths(options: Sequence[Sequence[int]]) -> tuple[list[tuple[int, ...]], list[int]]:
    """The options that begin no longer option, and for each option the index of one that starts with it."""
    paths: list[tuple[int, ...]] = []
    path_at: dict[tuple[int, ...], int] = {}
    for option in sorted({tuple(option) for option in options}, key=len, reverse=True):
        if option not in path_at:
            for length in range(1, len(option) + 1):
                path_at.setdefault(option[:length], len(paths))
            paths.append(option)
    return paths, [path_at[tuple(option)] for option in options]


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
