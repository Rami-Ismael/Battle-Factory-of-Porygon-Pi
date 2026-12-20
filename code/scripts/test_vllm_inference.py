"""Unit tests for code/src/vllm_inference.py, with a fake vLLM: the real one runs only on Colab or Modal."""
from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src"))

import numpy as np
import vllm_inference as V

EOS = 0


def token_logprob(before: list[int], token: int) -> float:
    """A made-up log P that depends on every token before this one."""
    return -(hash((*before, token)) % 997) / 100 - 0.01


class FakeTokenizer:
    """One token per character."""

    chat_template: str | None = "{{ enable_thinking }}"
    eos_token_id = EOS
    all_special_tokens: tuple[str, ...] = ()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return ([1] if add_special_tokens else []) + [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, *, add_generation_prompt, tokenize, enable_thinking):
        return f"[{messages[0]['content']}|{enable_thinking}]"


class FakeFlatLogprobs:
    """Minimal replica of vllm.logprobs.FlatLogprobs for testing zero-object column-view readback."""

    def __init__(self, positions: list[tuple[list[int], list[float]] | None]) -> None:
        self._positions = positions
        self._starts: list[int] = []
        self._token_ids: list[int] = []
        self._logprobs: list[float] = []
        for pos in positions:
            self._starts.append(len(self._token_ids))
            if pos is not None:
                self._token_ids.extend(pos[0])
                self._logprobs.extend(float(lp) for lp in pos[1])
        self.dict_reads = 0

    @property
    def num_entries(self) -> int:
        return len(self._token_ids)

    @property
    def start_indices(self) -> list[int]:
        return list(self._starts)

    @property
    def token_ids(self) -> list[int]:
        return list(self._token_ids)

    @property
    def logprobs(self) -> list[float]:
        return list(self._logprobs)

    def __len__(self) -> int:
        return len(self._positions)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            return FakeFlatLogprobs(self._positions[index])
        self.dict_reads += 1
        pos = self._positions[index]
        # Real FlatLogprobs returns {} (empty dict) when indexing a width-0 / skipped position.
        if pos is None:
            return {}
        ids, lps = pos
        return {t: SimpleNamespace(logprob=lp) for t, lp in zip(ids, lps, strict=True)}


class FakeLLM:
    """Replays `replies` in order and records every request."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.replies: list[tuple[str, str]] = []
        self.requests: list[tuple[list[list[int]], dict]] = []
        self.returned_logprobs: list[FakeFlatLogprobs] = []
        self.shut_down = False
        self.cached_tokens: int | None = None
        self.llm_engine = SimpleNamespace(
            model_config=SimpleNamespace(try_get_generation_config=lambda: {"eos_token_id": [EOS, 7]}),
            engine_core=SimpleNamespace(shutdown=lambda: setattr(self, "shut_down", True)),
        )

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, batch, params, use_tqdm):
        outputs = self._answer(batch, params)
        for b, output in zip(batch, outputs, strict=True):
            output.prompt_token_ids, output.num_cached_tokens = b["prompt_token_ids"], self.cached_tokens
        return outputs

    def get_metrics(self):
        values = {"vllm:prefix_cache_queries": 200, "vllm:prefix_cache_hits": 150}
        return [SimpleNamespace(name=n, value=v) for n, v in values.items()] + [SimpleNamespace(name="vllm:other")]

    def _answer(self, batch, params):
        prompts = [b["prompt_token_ids"] for b in batch]
        self.requests.append((prompts, params))
        if isinstance(params, list) and "prompt_logprob_token_ids" in params[0]:
            return [self._token_table(p, **own) for p, own in zip(prompts, params, strict=True)]
        if isinstance(params, list):
            # Like vLLM, return nothing for the positions scoring was told to skip.
            # log P of a token is minus its position, so a sum shows which positions were counted.
            outputs = []
            for p, own in zip(prompts, params, strict=True):
                if own.get("flat_logprobs"):
                    plp: object = FakeFlatLogprobs(
                        [([t], [float(-i)]) if i > own["prompt_logprob_start"] else None for i, t in enumerate(p)]
                    )
                    self.returned_logprobs.append(plp)  # type: ignore[arg-type]
                else:
                    plp = [
                        {t: SimpleNamespace(logprob=-i)} if i > own["prompt_logprob_start"] else None
                        for i, t in enumerate(p)
                    ]
                outputs.append(SimpleNamespace(prompt_logprobs=plp, outputs=[SimpleNamespace(token_ids=[9])]))
            return outputs
        if "logprob_token_ids" in params:
            asked = params["logprob_token_ids"]
            sampled = 9
            outputs = []
            for _ in prompts:
                if not asked:
                    slp: object = None
                elif params.get("flat_logprobs"):
                    # Column 0 is the sampled token (matching outputs[0].token_ids); columns 1: match asked in order.
                    slp = FakeFlatLogprobs([([sampled, *asked], [-sampled / 10, *(-t / 10 for t in asked)])])
                    self.returned_logprobs.append(slp)  # type: ignore[arg-type]
                else:
                    row = {sampled: SimpleNamespace(logprob=-sampled / 10)}
                    row |= {t: SimpleNamespace(logprob=-t / 10) for t in asked}
                    slp = [row]
                outputs.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=[sampled], logprobs=slp)]))
            return outputs
        if "n" not in params:  # a prompt sent alone, only to store it in the prefix cache
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[9])]) for _ in prompts]
        return [SimpleNamespace(outputs=[self._reply() for _ in range(params["n"])]) for _ in prompts]

    def _token_table(self, prompt, prompt_logprob_start, prompt_logprob_token_ids, **_):
        # vLLM refuses a table whose row count differs from the number of positions it scores.
        assert len(prompt_logprob_token_ids) == len(prompt) - 1 - prompt_logprob_start
        table = [
            [token_logprob(prompt[:at], int(t)) if t >= 0 else -math.inf for t in row]
            for at, row in enumerate(prompt_logprob_token_ids, start=prompt_logprob_start + 1)
        ]
        return SimpleNamespace(
            prompt_token_id_logprobs=np.array(table, dtype=np.float32), outputs=[SimpleNamespace(token_ids=[9])]
        )

    def _reply(self):
        text, reason = self.replies.pop(0)
        ids = [ord(c) for c in text] + ([EOS] if reason == "stop" else [])
        return SimpleNamespace(text=text, token_ids=ids, finish_reason=reason)


def open_engine(
    test: unittest.TestCase,
    save_to: Path | None = None,
    hybrid: bool = False,
    supports_replayssm: bool = False,
    **settings,
) -> tuple[V.VllmEngine, FakeLLM]:
    fake = types.ModuleType("vllm")
    sampling_params = SimpleNamespace(RepetitionDetectionParams=dict)
    fake.__dict__.update(__version__="fake", LLM=FakeLLM, SamplingParams=dict, sampling_params=sampling_params)
    for patch in (
        mock.patch.dict(sys.modules, {"vllm": fake}),
        mock.patch.object(V.sys, "platform", "linux"),
        mock.patch.object(
            V, "model_properties", return_value={"is_hybrid": hybrid, "supports_replayssm": supports_replayssm}
        ),
        mock.patch.object(V.subprocess, "check_output", side_effect=FileNotFoundError("no nvidia-smi")),
    ):
        patch.start()
        test.addCleanup(patch.stop)
    engine = V.VllmEngine(V.EngineSettings.model_validate({"model": "m", "max_model_len": 4096, **settings}), save_to=save_to)
    llm = engine._llm
    test.addCleanup(engine.memory.stop)
    return engine, llm


class TestEngine(unittest.TestCase):
    def test_refuses_to_load_on_a_mac(self) -> None:
        with mock.patch.object(V.sys, "platform", "darwin"), self.assertRaisesRegex(RuntimeError, "Colab or Modal"):
            V.VllmEngine(V.EngineSettings(model="m", max_model_len=16), save_to=None)

    def test_engine_arguments_only_name_what_was_asked(self) -> None:
        _, plain = open_engine(self)
        unset = {
            "quantization",
            "kv_cache_dtype",
            "language_model_only",
            "text_only",
            "use_replayssm",
            "mamba_backend",
            "gdn_prefill_backend",
            "max_num_batched_tokens",
            "gpu_memory_utilization",
        }
        self.assertFalse(unset & set(plain.kwargs))
        _, shared = open_engine(self, gpu_memory_utilization=0.5, max_num_batched_tokens=16384)
        self.assertEqual((shared.kwargs["gpu_memory_utilization"], shared.kwargs["max_num_batched_tokens"]), (0.5, 16384))
        _, special = open_engine(
            self,
            quantization="fp8",
            kv_cache_dtype="fp8",
            text_only=True,
            use_replayssm=True,
            gdn_prefill_backend="flashinfer",
        )
        self.assertEqual(
            (
                special.kwargs["quantization"],
                special.kwargs["kv_cache_dtype"],
                special.kwargs["language_model_only"],
                special.kwargs["use_replayssm"],
                special.kwargs["mamba_backend"],
                special.kwargs["gdn_prefill_backend"],
            ),
            ("fp8", "fp8", True, True, "triton", "flashinfer"),
        )

    def test_only_hybrid_models_match_inside_a_cache_block(self) -> None:
        # vLLM refuses to start when prefix_match_unit is set for a model with one kind of layer.
        wanted = {"prefix_match_unit": 16, "enable_mamba_shared_prefix_checkpoint": True}
        _, hybrid = open_engine(self, hybrid=True)
        self.assertEqual({k: hybrid.kwargs.get(k) for k in wanted}, wanted)
        _, one_kind = open_engine(self)
        _, uncached = open_engine(self, hybrid=True, enable_prefix_caching=False)
        self.assertFalse(wanted.keys() & (one_kind.kwargs.keys() | uncached.kwargs.keys()))

    def test_replayssm_defaults_to_auto_only_for_supported_architectures(self) -> None:
        replay = {"mamba_backend": "triton", "use_replayssm": True}
        qwen_engine, qwen_auto = open_engine(self, hybrid=True, supports_replayssm=True)
        self.assertTrue(qwen_engine.use_replayssm)
        self.assertEqual({k: qwen_auto.kwargs.get(k) for k in replay}, replay)
        qwen_nocache, qwen_nocache_llm = open_engine(
            self, hybrid=True, supports_replayssm=True, enable_prefix_caching=False
        )
        self.assertTrue(qwen_nocache.use_replayssm)
        self.assertEqual({k: qwen_nocache_llm.kwargs.get(k) for k in replay}, replay)
        qwen_off, qwen_off_llm = open_engine(self, hybrid=True, supports_replayssm=True, use_replayssm=False)
        self.assertFalse(qwen_off.use_replayssm)
        self.assertFalse(replay.keys() & qwen_off_llm.kwargs.keys())
        # A hybrid architecture without ReplaySSM support (e.g. Olmo-Hybrid) keeps prefix caching but skips ReplaySSM.
        olmo_hybrid, olmo_hybrid_llm = open_engine(self, hybrid=True, supports_replayssm=False)
        self.assertFalse(olmo_hybrid.use_replayssm)
        self.assertFalse(replay.keys() & olmo_hybrid_llm.kwargs.keys())
        plain_engine, plain_auto = open_engine(self)
        self.assertFalse(plain_engine.use_replayssm)
        self.assertFalse(replay.keys() & plain_auto.kwargs.keys())

    def test_engine_settings_rejects_bad_batch_size_and_gdn_backend(self) -> None:
        for bad in (0, -5):
            with self.assertRaises(ValueError):
                V.EngineSettings(model="m", max_model_len=4096, max_num_batched_tokens=bad)
        with self.assertRaises(ValueError):
            V.EngineSettings.model_validate({"model": "m", "max_model_len": 4096, "gdn_prefill_backend": "flashinfr"})
        with self.assertRaises(SystemExit):
            V.build_arg_parser().parse_args(["--model", "m", "--tasks", "t", "--out-json", "o", "--max-num-batched-tokens", "0"])

    def test_model_properties_separates_hybrid_from_replayssm_support(self) -> None:
        configs = {
            "Qwen/Qwen3.5-9B": SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"],
                model_type="qwen3_5",
                vision_config=object(),
                text_config=SimpleNamespace(max_position_embeddings=262144, layer_types=["linear_attention", "full_attention"]),
            ),
            "allenai/Olmo-Hybrid-7B": SimpleNamespace(
                architectures=["OlmoHybridForCausalLM"],
                model_type="olmo_hybrid",
                max_position_embeddings=65536,
                layer_types=["linear_attention", "full_attention"],
            ),
            "allenai/Olmo-3-7B-Instruct": SimpleNamespace(
                architectures=["Olmo3ForCausalLM"],
                model_type="olmo3",
                max_position_embeddings=65536,
                layer_types=["sliding_attention", "full_attention"],
            ),
        }
        fake_cfg_mod = types.ModuleType("vllm.transformers_utils.config")
        fake_cfg_mod.__dict__["get_config"] = lambda model, **_: configs[model]
        with mock.patch.dict(
            sys.modules,
            {
                "vllm": types.ModuleType("vllm"),
                "vllm.transformers_utils": types.ModuleType("vllm.transformers_utils"),
                "vllm.transformers_utils.config": fake_cfg_mod,
            },
        ):
            qwen = V.model_properties("Qwen/Qwen3.5-9B")
            olmo_hybrid = V.model_properties("allenai/Olmo-Hybrid-7B")
            olmo3 = V.model_properties("allenai/Olmo-3-7B-Instruct")
        self.assertEqual((qwen["is_hybrid"], qwen["supports_replayssm"], qwen["is_multimodal"]), (True, True, True))
        self.assertEqual((olmo_hybrid["is_hybrid"], olmo_hybrid["supports_replayssm"], olmo_hybrid["is_multimodal"]), (True, False, False))
        self.assertEqual((olmo3["is_hybrid"], olmo3["supports_replayssm"], olmo3["is_multimodal"]), (False, False, False))

    def test_run_tasks_resolves_use_replayssm_to_explicit_bool(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tasks_file = Path(folder) / "tasks.json"
            tasks_file.write_text(json.dumps({"tasks": [{"task_id": "t1", "user_prompt": "Hi"}]}), encoding="utf-8")
            out_json = Path(folder) / "out.json"
            for mode, supported, expected in (("auto", True, True), ("auto", False, False), ("off", True, False), ("on", False, True)):
                args = V.build_arg_parser().parse_args([
                    "--model", "m", "--tasks", str(tasks_file), "--out-json", str(out_json),
                    "--raw-prompt", "--use-replayssm", mode,
                ])
                fake = types.ModuleType("vllm")
                fake.__dict__.update(
                    __version__="fake",
                    LLM=FakeLLM,
                    SamplingParams=dict,
                    sampling_params=SimpleNamespace(RepetitionDetectionParams=dict),
                )
                props = {
                    "architectures": ["Qwen3_5ForConditionalGeneration"] if supported else ["Olmo3ForCausalLM"],
                    "model_type": "qwen3_5" if supported else "olmo3",
                    "max_position_embeddings": 8192,
                    "official_quant_method": None,
                    "is_hybrid": supported,
                    "supports_replayssm": supported,
                    "is_multimodal": False,
                }
                tok = FakeTokenizer()
                with (
                    mock.patch.dict(sys.modules, {"vllm": fake}),
                    mock.patch.object(V.sys, "platform", "linux"),
                    mock.patch.object(V, "model_properties", return_value=props),
                    mock.patch.object(V, "load_tokenizer", return_value=tok),
                    mock.patch.object(V.subprocess, "check_output", side_effect=FileNotFoundError("no nvidia-smi")),
                    mock.patch.object(FakeLLM, "_reply", return_value=SimpleNamespace(text="ok", token_ids=[1], finish_reason="stop")),
                ):
                    payload = V.run_tasks(args)
                self.assertIs(payload["engine_settings"]["use_replayssm"], expected)

    def test_generate_returns_samples_in_prompt_order(self) -> None:
        engine, llm = open_engine(self)
        llm.replies = [("a", "stop"), ("b", "length"), ("c", "stop"), ("d", "stop")]
        rows = engine.generate([[5], [6]], V.Sampling(n_samples=2, temperature=0.6, max_new_tokens=9))
        self.assertEqual([[c.text for c in row] for row in rows], [["a", "b"], ["c", "d"]])
        self.assertEqual([c.hit_eos for c in rows[0]], [True, False])
        _, params = llm.requests[0]
        self.assertEqual((params["n"], params["max_tokens"], params["stop_token_ids"]), (2, 9, [EOS, 7]))

    def test_every_prompt_and_full_output_is_saved(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = V.outputs_path(Path(folder) / "run" / "raw_eval.json")
            self.assertEqual(path.name, "raw_eval.outputs.jsonl")
            engine, llm = open_engine(self, save_to=path)
            llm.replies = [("a\nb", "stop"), ("é", "length"), ("cut", "stop"), ("end", "stop")]
            engine.generate([engine.encode("Hi")], V.Sampling(n_samples=2, temperature=0.7))
            engine.generate([engine.encode("Yo")], V.Sampling(think_budget=9), thinking=True)
            first, second = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual((first["model"], first["prompt"], first["sampling"]["n_samples"]), ("m", "Hi", 2))
        self.assertEqual([(s["text"], s["hit_eos"]) for s in first["samples"]], [("a\nb", True), ("é", False)])
        self.assertEqual(second["samples"][0]["text"], "cut\n</think>\nend")
        self.assertTrue(second["samples"][0]["budget_forced"])

    def test_a_failed_second_pass_keeps_the_thoughts(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "o.jsonl"
            engine, llm = open_engine(self, save_to=path)
            llm.replies = [("long thought", "length")]  # nothing left for the second pass, so it raises
            with self.assertRaises(IndexError):
                engine.generate([[5]], V.Sampling(), thinking=True)
            self.assertEqual(json.loads(path.read_text())["samples"][0]["text"], "long thought")

    def test_the_end_tokens_of_config_and_tokenizer_both_count(self) -> None:
        with mock.patch.object(FakeTokenizer, "eos_token_id", 8):
            engine, llm = open_engine(self)
            llm.replies = [("still" + chr(8), "stop"), ("answer", "stop")]
            engine.generate([[5]], V.Sampling(), thinking=True)
        self.assertEqual(engine.eos_ids, [EOS, 7, 8])
        self.assertEqual(llm.requests[1][0], [[5, *map(ord, "still\n</think>\n")]])

    def test_only_unclosed_thoughts_get_a_forced_answer(self) -> None:
        engine, llm = open_engine(self)
        llm.replies = [("hm</think>done", "stop"), ("still", "stop"), ("answer", "stop")]
        sampling = V.Sampling(think_budget=50, answer_tokens=20)
        rows = engine.generate([[5], [6]], sampling, thinking=True)
        self.assertEqual(rows[0][0].text, "hm</think>done")
        self.assertFalse(rows[0][0].budget_forced)
        self.assertEqual(rows[1][0].text, "still\n</think>\nanswer")
        self.assertTrue(rows[1][0].budget_forced)
        self.assertEqual(llm.requests[0][1]["max_tokens"], 50)
        prompts, params = llm.requests[1]
        # The second pass continues the same prompt and thought, without the end token the model wrote.
        self.assertEqual(prompts, [[6, *map(ord, "still\n</think>\n")]])
        self.assertEqual(params["max_tokens"], 20)

    def test_a_looping_thought_is_stopped_and_still_answers(self) -> None:
        engine, llm = open_engine(self)
        llm.replies = [("no no no", "repetition"), ("long", "length"), ("answer", "stop"), ("other", "stop")]
        rows = engine.generate([[5], [6]], V.Sampling(), thinking=True)
        self.assertEqual(rows[0][0].text, "no no no\n</think>\nanswer")
        self.assertEqual([(r[0].looped, r[0].budget_forced, r[0].hit_eos) for r in rows], [(True, True, True), (False, True, True)])
        first, second = (params for _, params in llm.requests)
        self.assertEqual(
            first["repetition_detection"], {"max_pattern_size": 128, "min_pattern_size": 1, "min_count": 8}
        )
        self.assertNotIn("repetition_detection", second)

    def test_loops_are_left_alone_when_off_or_not_thinking(self) -> None:
        for sampling, thinking in ((V.Sampling(loop_repeats=0), True), (V.Sampling(), False)):
            engine, llm = open_engine(self)
            llm.replies = [("a</think>b", "stop")]
            engine.generate([[5]], sampling, thinking=thinking)
            self.assertNotIn("repetition_detection", llm.requests[0][1])
        with self.assertRaises(ValueError):
            V.Sampling(loop_repeats=1)
        args = V.build_arg_parser().parse_args(["--model", "m", "--tasks", "t", "--out-json", "o", "--loop-repeats", "0"])
        self.assertEqual(V.build_sampling(args).loop_repeats, 0)

    def test_thinking_gets_32768_tokens_unless_told_otherwise(self) -> None:
        engine, llm = open_engine(self, max_model_len=40960)
        llm.replies = [("hm</think>done", "stop")]
        engine.generate([[5]], V.Sampling(), thinking=True)
        self.assertEqual(llm.requests[0][1]["max_tokens"], 32768)
        args = V.build_arg_parser().parse_args(["--model", "m", "--tasks", "t", "--out-json", "o"])
        self.assertEqual(V.build_sampling(args).think_budget, 32768)

    def test_thinking_summary_counts_how_thoughts_ended(self) -> None:
        def row(tokens: int, closed: bool, answer: str, *, looped: bool = False, limit: bool = False) -> dict:
            return {"n_new_tokens": tokens, "hit_close_think": closed, "answer_text": answer, "looped": looped,
                    "hit_token_limit": limit}

        rows = [row(9, True, "a"), row(50, False, " ", limit=True), row(30, False, ""), row(20, False, "b", looped=True),
                row(9, True, "c", looped=True)]
        self.assertEqual(
            V.thinking_summary(rows),
            {"samples": 5, "closed_on_their_own": 2, "stopped_in_a_loop": 1, "cut_off_by_budget": 1,
             "ended_without_closing": 1, "answers_stopped_in_a_loop": 1, "empty_answers": 2, "median_new_tokens": 20, "max_new_tokens": 50},
        )

    def test_no_second_pass_without_a_think_budget(self) -> None:
        engine, llm = open_engine(self)
        llm.replies = [("still", "length")]
        engine.generate([[5]], V.Sampling(think_budget=0), thinking=True)
        self.assertEqual(len(llm.requests), 1)

    def test_score_counts_continuation_tokens_only(self) -> None:
        engine, llm = open_engine(self)
        self.assertEqual(engine.score_continuations([([9, 9], [4, 5, 6]), ([9], [])]), [(-9.0, 3), (0.0, 0)])
        # Reading FlatLogprobs column views directly avoids allocating any per-position dicts.
        self.assertEqual(len(llm.returned_logprobs), 1)
        self.assertEqual(llm.returned_logprobs[0].num_entries, 3)
        self.assertEqual(llm.returned_logprobs[0].dict_reads, 0)
        with self.assertRaises(ValueError):
            engine.score_continuations([([], [4])])

    def test_score_continuations_validates_flat_tokens_and_falls_back_when_widths_differ(self) -> None:
        # Extra top-k candidates per position (num_entries != continuation length) fall back to dict lookup.
        with_topk = FakeFlatLogprobs([None, ([4, 99], [-2.5, -0.1]), ([5, 98], [-3.5, -0.2])])
        self.assertEqual(V._sum_continuation_logprobs(with_topk, [9, 4, 5], 1), -6.0)
        self.assertEqual(with_topk.dict_reads, 2)
        plain = [None, {4: SimpleNamespace(logprob=-1.25)}, {5: SimpleNamespace(logprob=-0.75)}]
        self.assertEqual(V._sum_continuation_logprobs(plain, [9, 4, 5], 1), -2.0)
        wrong = FakeFlatLogprobs([None, ([99], [-1.0])])
        with self.assertRaisesRegex(ValueError, "token ids do not match"):
            V._sum_continuation_logprobs(wrong, [9, 4], 1)
        # Malformed or shifted per-position widths must not silently pass the flat fast path.
        uneven = FakeFlatLogprobs([None, ([4, 5], [-1.0, -2.0]), None])
        with self.assertRaises(KeyError):
            V._sum_continuation_logprobs(uneven, [9, 4, 5], 1)
        shifted = FakeFlatLogprobs([([4], [-1.0]), None])
        with self.assertRaises(KeyError):
            V._sum_continuation_logprobs(shifted, [4, 4], 1)
        short_len = FakeFlatLogprobs([([4], [-1.0])])
        with self.assertRaises(IndexError):
            V._sum_continuation_logprobs(short_len, [9, 4], 1)

    def test_scoring_reads_the_prefix_cache_up_to_the_continuation(self) -> None:
        engine, llm = open_engine(self)
        engine.score_continuations([([9, 9, 9], [4]), ([9, 9, 9], []), ([9], [5, 6])])
        prompts, params = llm.requests[0]
        self.assertEqual(prompts, [[9, 9, 9, 4], [9, 5, 6]])
        self.assertEqual([p["prompt_logprob_start"] for p in params], [2, 0])
        self.assertEqual({p["skip_reading_prefix_cache"] for p in params}, {False})
        self.assertEqual(llm.kwargs["block_size"], 16)

    def test_option_logprobs_match_adding_up_every_token(self) -> None:
        engine, llm = open_engine(self)
        prompts, ends = [[5, 6], [5, 8, 9]], [1, 2]
        options = [(3,), (3, 4), (3, 4, 7), (4,), (3, 5), (3,), (1, 2)]

        def chain(prompt: list[int], tokens: tuple[int, ...]) -> float:
            return sum(token_logprob([*prompt, *tokens[:i]], t) for i, t in enumerate(tokens))

        expected = [[np.logaddexp.reduce([chain(p, (*o, e)) for e in ends]) for o in options] for p in prompts]
        np.testing.assert_allclose(engine.option_logprobs(prompts, options, ends), expected, atol=1e-5)
        # (3,) and (3, 4) share the request of (3, 4, 7), so 7 options need 4 requests a prompt, not 14.
        sent, params = llm.requests[0]
        self.assertEqual(len(sent), 8)
        self.assertTrue(all(p["skip_clone"] and p["skip_reading_prefix_cache"] is False for p in params))

    def test_a_hybrid_model_gets_each_prompt_alone_before_its_options(self) -> None:
        prompts = [[5, 6, n] for n in range(40)]
        options = [(3,), (4, 9)]
        plain, plain_llm = open_engine(self)
        hybrid, llm = open_engine(self, hybrid=True)
        expected = plain.option_logprobs(prompts, options, [1])
        self.assertEqual(hybrid.option_logprobs(prompts, options, [1]), expected)
        self.assertEqual(len(plain_llm.requests), 1)
        self.assertEqual([len(sent) for sent, _ in llm.requests], [1, 2] * 40)
        self.assertEqual([sent[0] for sent, _ in llm.requests[::2]], prompts)

    def test_option_logprobs_refuses_bad_lists(self) -> None:
        engine, _ = open_engine(self)
        self.assertEqual(engine.option_logprobs([], [(3,)], [1]), [])
        for prompts, options, ends in (([[5]], [()], [1]), ([[5]], [(3,)], []), ([[5]], [(3,)], [1, 1]), ([[]], [(3,)], [1])):
            with self.assertRaises(ValueError):
                engine.option_logprobs(prompts, options, ends)

    def test_prefix_cache_report_and_switch(self) -> None:
        engine, llm = open_engine(self, enable_prefix_caching=False)
        self.assertEqual(
            engine.prefix_cache(), {"looked_up_tokens": 200, "reused_tokens": 150, "reused_pct": 75.0}
        )
        self.assertEqual((llm.kwargs["enable_prefix_caching"], llm.kwargs["disable_log_stats"]), (False, False))

    def test_next_token_logprobs_keep_the_asked_order(self) -> None:
        engine, llm = open_engine(self)
        # Tiny token lists stay on dicts; width 31 stays on dicts, width 32 and 256 switch to FlatLogprobs.
        self.assertEqual(engine.next_token_logprobs([[9]], [30, 20]), [[-3.0, -2.0]])
        self.assertFalse(llm.requests[0][1]["flat_logprobs"])
        w31 = list(range(50, 19, -1))  # distinct from sampled token 9
        self.assertEqual(engine.next_token_logprobs([[9]], w31), [[-t / 10 for t in w31]])
        self.assertFalse(llm.requests[1][1]["flat_logprobs"])
        w32 = [9, 30, 30, *range(40, 11, -1)]  # includes sampled token overlap and a duplicate token id
        self.assertEqual(engine.next_token_logprobs([[9]], w32), [[-t / 10 for t in w32]])
        self.assertTrue(llm.requests[2][1]["flat_logprobs"])
        self.assertEqual(llm.returned_logprobs[0].dict_reads, 0)
        w256 = list(range(300, 44, -1))
        self.assertEqual(engine.next_token_logprobs([[9]], w256), [[-t / 10 for t in w256]])
        self.assertTrue(llm.requests[3][1]["flat_logprobs"])
        self.assertEqual(llm.returned_logprobs[1].dict_reads, 0)
        # NumPy integer arrays work (including single [0] and multi-element) and pass native Python ints.
        self.assertEqual(engine.next_token_logprobs([[9]], np.array([0], dtype=np.int64)), [[0.0]])
        self.assertEqual(engine.next_token_logprobs([[9]], np.array([30, 20], dtype=np.int64)), [[-3.0, -2.0]])
        self.assertTrue(all(type(t) is int for t in llm.requests[4][1]["logprob_token_ids"]))
        self.assertTrue(all(type(t) is int for t in llm.requests[5][1]["logprob_token_ids"]))
        # Empty token_ids short-circuits without hitting the engine, while empty prompts are still rejected.
        reqs_before = len(llm.requests)
        self.assertEqual(engine.next_token_logprobs([[9], [8]], []), [[], []])
        self.assertEqual(len(llm.requests), reqs_before)
        for bad_ids in ([], [30, 20]):
            with self.assertRaises(ValueError):
                engine.next_token_logprobs([[]], bad_ids)
        # Fallback hoists sample_logprobs[0] to a single dict read and handles empty token_ids safely.
        self.assertEqual(V._read_next_token_logprobs(None, []), [])
        reordered = FakeFlatLogprobs([([9, 20, 30], [-0.9, -2.0, -3.0])])
        self.assertEqual(V._read_next_token_logprobs(reordered, [30, 20]), [-3.0, -2.0])
        self.assertEqual(reordered.dict_reads, 1)

    def test_throughput_counts_both_passes_and_skips_cached_prompt_tokens(self) -> None:
        engine, llm = open_engine(self)
        llm.replies = [("still", "length"), ("ok", "stop")]
        llm.cached_tokens = 1
        with mock.patch.object(V.time, "perf_counter", side_effect=[0.0, 2.0, 10.0, 12.0]):
            engine.generate([[5, 6, 7]], V.Sampling(think_budget=5), thinking=True)
        speed = engine.throughput()
        # 5 thought tokens, then "ok" and its end token, in 2 + 2 seconds.
        self.assertEqual((speed["generate"]["output_tokens"], speed["generate"]["output_tokens_per_sec"]), (8, 2.0))
        second_prompt = 3 + len("still" + V.FORCED_CLOSE)
        self.assertEqual(speed["generate"]["prompt_tokens"], (3 - 1) + (second_prompt - 1))
        self.assertNotIn("score", speed)

    def test_closing_releases_the_gpu_and_the_sampler_thread(self) -> None:
        engine, llm = open_engine(self)
        with engine:
            pass
        self.assertTrue(llm.shut_down)
        self.assertFalse(engine.memory._thread.is_alive())

    def test_memory_is_none_without_nvidia_smi(self) -> None:
        engine, _ = open_engine(self)
        self.assertIsNone(engine.hardware()["peak_nvml_used_gb"])


class TestGpuMemoryMonitor(unittest.TestCase):
    def test_keeps_the_peak_of_the_visible_gpu(self) -> None:
        samples = [f"1000, 24576, L4\n{used}, 81920, A100\n" for used in (12000, 68000, 54000)]
        with (
            mock.patch.dict(V.os.environ, {"CUDA_VISIBLE_DEVICES": "1"}),
            mock.patch.object(V.subprocess, "check_output", side_effect=samples),
        ):
            monitor = V.GpuMemoryMonitor()
            for _ in samples:
                monitor.sample_once()
        self.assertEqual((monitor.peak_used_mb, monitor.total_mb, monitor.gpu_name), (68000.0, 81920.0, "A100"))


class TestPlanning(unittest.TestCase):
    def test_context_covers_both_passes(self) -> None:
        sampling = V.Sampling(think_budget=8000, answer_tokens=500)
        self.assertEqual(
            V.fit_context(1000, sampling, thinking=True, native_max=None), (1000 + 8000 + 516 + 256, sampling)
        )

    def test_a_small_model_shortens_the_thought_and_keeps_room_for_the_answer(self) -> None:
        length, sampling = V.fit_context(
            1000, V.Sampling(think_budget=32768, answer_tokens=500), thinking=True, native_max=4096
        )
        self.assertEqual(length, 4096)
        self.assertEqual(1000 + sampling.think_budget + 516, 4096)

    def test_a_prompt_that_fills_the_context_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            V.fit_context(4096, V.Sampling(), thinking=False, native_max=4096)

    def test_greedy_rejects_several_samples(self) -> None:
        with self.assertRaises(ValueError):
            V.Sampling(n_samples=16, temperature=0.0)

    def test_a_checkpoint_keeps_its_shipped_quantization(self) -> None:
        self.assertEqual(V.resolve_quantization("awq", "fp8"), "auto")
        self.assertEqual(V.resolve_quantization("fp8", None), "fp8")

    def test_thinking_auto_detection(self) -> None:
        self.assertTrue(V.thinking_enabled("auto", "Qwen/Qwen3.5-9B", "enable_thinking"))
        self.assertFalse(V.thinking_enabled("auto", "Qwen/Qwen3.5-9B-Base", "enable_thinking"))
        self.assertFalse(V.thinking_enabled("off", "allenai/Olmo-3-7B-Think", ""))

    def test_chat_prompts_get_no_second_begin_token(self) -> None:
        tokenizer = FakeTokenizer()
        self.assertEqual(V.encode_prompts(tokenizer, ["hi"], thinking=False), [[ord(c) for c in "[hi|False]"]])
        self.assertEqual(V.encode_prompts(tokenizer, ["hi"], thinking=False, raw=True), [[1, 104, 105]])
        tokenizer.chat_template = None
        with self.assertRaisesRegex(ValueError, "raw-prompt"):
            V.encode_prompts(tokenizer, ["hi"], thinking=False)

    def test_smoke_takes_one_task_per_arm(self) -> None:
        tasks = [{"task_id": i, "arm": arm} for i, arm in enumerate("aabbc")]
        self.assertEqual([t["task_id"] for t in V.smoke_tasks(tasks)], [0, 2, 4])
        self.assertEqual(len(V.smoke_tasks([{"task_id": i} for i in range(5)])), 3)


class TestExtractAnswer(unittest.TestCase):
    specials = ("<|im_end|>", "<|endoftext|>", "<think>", "</think>")

    def check(self, text: str, is_think: bool, expected: tuple[str, str, bool]) -> None:
        self.assertEqual(V.extract_answer(text, is_think, self.specials), expected)

    def test_prompt_already_opened_the_thought(self) -> None:
        self.check("Pick Rillaboom.\n</think>\n\n```text\nRillaboom @ Assault Vest\n```<|im_end|>", True,
                   ("Pick Rillaboom.", "Rillaboom @ Assault Vest", True))

    def test_second_close_tag_after_a_forced_close_is_dropped(self) -> None:
        self.check("stuck\n</think>\n</think>\n\nFroslass @ Froslassite", True, ("stuck", "Froslass @ Froslassite", True))

    def test_model_wrote_both_tags(self) -> None:
        self.check("<think>\nCheck clauses.\n</think>\nGarchomp @ Life Orb<|endoftext|>", True,
                   ("Check clauses.", "Garchomp @ Life Orb", True))

    def test_unclosed_thought_has_no_answer(self) -> None:
        self.check("Still thinking...", True, ("Still thinking...", "", False))

    def test_thinking_off_drops_the_empty_thought(self) -> None:
        self.check("<think>\n\n</think>\n\nIncineroar @ Sitrus Berry<|im_end|>", False,
                   ("", "Incineroar @ Sitrus Berry", False))


class TestPin(unittest.TestCase):
    def test_modal_image_installs_the_same_vllm(self) -> None:
        source = (CODE / "scripts" / "olmo_sweep_521_modal.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"vllm==([\d.]+)", source), [V.VLLM_VERSION])


if __name__ == "__main__":
    unittest.main()
