"""Evaluate one OLMo 2 or OLMo 3 checkpoint on the frozen #521 two-layer Pokémon benchmark.

Runs in a fresh subprocess per checkpoint on Google Colab (A100/H100/L4) or Modal (A100-80GB
overflow), with vLLM as the inference engine (`code/src/vllm_inference.py`). The 35 stored checkpoints
were scored with transformers before 2026-12-19; `model_meta.engine` marks the vLLM ones.
Streams weights from Hugging Face to an ephemeral cache dir and deletes them on exit
when `--cleanup-cache` is passed.

Usage:
    python code/scripts/eval_olmo_checkpoint_521.py \
        --benchmark benchmark_521.json \
        --hf-repo allenai/OLMo-2-0425-1B \
        --revision main \
        --model-id olmo2_1b \
        --out-json out/olmo2_1b__main/raw_eval.json \
        [--smoke] [--cleanup-cache]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from olmo_sweep_521_benchmark import checkpoint_key, to_id
from vllm_inference import EngineSettings, Sampling, VllmEngine, _positive_int, outputs_path

# OLMo 2's native limit. The longest benchmark prompt plus its answer fits well inside it.
CONTEXT_TOKENS = 4096


def _load_engine(
    hf_repo: str,
    revision: str,
    save_to: Path,
    *,
    max_num_batched_tokens: int = 4096,
    text_only: bool = False,
    quantization: str = "auto",
) -> VllmEngine:
    return VllmEngine(
        EngineSettings(
            model=hf_repo,
            revision=revision,
            max_model_len=CONTEXT_TOKENS,
            max_num_batched_tokens=max_num_batched_tokens,
            text_only=text_only,
            quantization=quantization,
        ),
        save_to=save_to,
    )


def _model_meta(
    engine: VllmEngine, *, prepend_eos: bool = True, eval_mode: str = "full"
) -> dict[str, Any]:
    config, tokenizer = engine.config.hf_config, engine.tokenizer
    text_cfg = getattr(config, "text_config", config)
    return {
        "hf_repo": engine.settings.model,
        "revision": engine.settings.revision,
        "engine": "vllm",
        "vllm_version": engine.version,
        "architecture": config.architectures[0],
        "vocab_size": int(getattr(text_cfg, "vocab_size", getattr(config, "vocab_size", 0))),
        "max_position_embeddings": int(
            getattr(text_cfg, "max_position_embeddings", getattr(config, "max_position_embeddings", 0))
        ),
        "max_model_len": engine.settings.max_model_len,
        "max_num_batched_tokens": engine.settings.max_num_batched_tokens,
        "text_only": bool(engine.settings.text_only),
        "quantization": engine.settings.quantization,
        "prepend_eos": bool(prepend_eos),
        "eval_mode": eval_mode,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "dtype": engine.settings.dtype,
        "device": engine.memory.gpu_name,
    }


def _document(engine: VllmEngine, text: str, *, prepend_eos: bool = True) -> list[int]:
    """Token ids of a new document: OLMo separates documents with its end-of-text token."""
    ids = engine.encode(text)
    if prepend_eos and engine.tokenizer.eos_token_id is not None:
        return [engine.tokenizer.eos_token_id, *ids]
    return ids


def run_probe_1a(
    engine: VllmEngine, probe_1a: dict[str, list[dict[str, Any]]], limit: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Score exact token NLL (nats) and byte counts across all Probe 1A paste panels."""
    out: dict[str, list[dict[str, Any]]] = {}
    for panel, rows in probe_1a.items():
        subset = rows[:limit]
        scores = engine.score_continuations(
            [([engine.tokenizer.eos_token_id], engine.encode(r["text"])) for r in subset]
        )
        out[panel] = [
            {"id": r["id"], "nll_nats": -logprob, "n_tokens": n_tok, "utf8_bytes": int(r["utf8_bytes"])}
            for r, (logprob, n_tok) in zip(subset, scores, strict=True)
        ]
    return out


def _score_continuations(
    engine: VllmEngine, pairs: Sequence[tuple[str, str]], *, prepend_eos: bool = True
) -> list[tuple[float, int]]:
    """Return `(sum_logprob, n_cont_tokens)` for each `(prompt, continuation)` pair."""
    return engine.score_continuations(
        [(_document(engine, p, prepend_eos=prepend_eos), engine.encode(c)) for p, c in pairs]
    )


def _greedy_generate(
    engine: VllmEngine, prompts: Sequence[str], max_new_tokens: int, *, prepend_eos: bool = True
) -> list[tuple[str, bool]]:
    """Greedy generation returning `(decoded_text, hit_eos)`."""
    sampling = Sampling(max_new_tokens=max_new_tokens, skip_special_tokens=True)
    rows = engine.generate([_document(engine, p, prepend_eos=prepend_eos) for p in prompts], sampling)
    return [(row[0].text, row[0].hit_eos) for row in rows]


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def run_probe_1b(
    engine: VllmEngine,
    items: Sequence[dict[str, Any]],
    limit: int | None = None,
    *,
    prepend_eos: bool = True,
) -> list[dict[str, Any]]:
    """Run Probe 1B Kandpal 4-shot greedy EM + length-normalized MC & PMI candidate scoring."""
    subset = list(items[:limit])
    gens = _greedy_generate(engine, [it["prompt"] for it in subset], max_new_tokens=12, prepend_eos=prepend_eos)

    # Deduplicate (null_prompt, choice) scoring across all items
    null_pairs_set: list[tuple[str, str]] = []
    null_index: dict[tuple[str, str], int] = {}
    cand_pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int]] = []
    for it in subset:
        s0 = len(cand_pairs)
        for ch in it["choices"]:
            cand_pairs.append((it["prompt"], f" {ch}"))
            nk = (it["null_prompt"], f" {ch}")
            if nk not in null_index:
                null_index[nk] = len(null_pairs_set)
                null_pairs_set.append(nk)
        spans.append((s0, len(cand_pairs)))

    cand_lps = _score_continuations(engine, cand_pairs, prepend_eos=prepend_eos)
    null_lps = _score_continuations(engine, null_pairs_set, prepend_eos=prepend_eos)

    rows: list[dict[str, Any]] = []
    for it, (raw_gen, hit_eos), (s0, s1) in zip(subset, gens, spans, strict=True):
        pred = _first_line(raw_gen)
        valid_ids = {to_id(v) for v in it["valid_answers"]}
        em_primary = to_id(pred) == to_id(it["answer"])
        em_valid = to_id(pred) in valid_ids

        ch_scores: list[float] = []
        pmi_scores: list[float] = []
        target_lp = 0.0
        for ch, (lp, nt) in zip(it["choices"], cand_lps[s0:s1], strict=True):
            norm_lp = lp / max(nt, 1)
            n_lp, n_nt = null_lps[null_index[(it["null_prompt"], f" {ch}")]]
            norm_null = n_lp / max(n_nt, 1)
            ch_scores.append(norm_lp)
            pmi_scores.append(norm_lp - norm_null)
            if ch == it["answer"]:
                target_lp = norm_lp

        mc_best = it["choices"][max(range(len(ch_scores)), key=lambda i: ch_scores[i])]
        pmi_best = it["choices"][max(range(len(pmi_scores)), key=lambda i: pmi_scores[i])]
        rows.append(
            {
                "item_id": it["item_id"],
                "species": it["species"],
                "relation": it["relation"],
                "answer": it["answer"],
                "generation": it["generation"],
                "kandpal_bin": it["kandpal_bin"],
                "olmo2_cooccurrence": it["olmo2_cooccurrence"],
                "olmo2_species_count": it["olmo2_species_count"],
                "olmo3p5_cooccurrence": it["olmo3p5_cooccurrence"],
                "greedy_pred": pred,
                "hit_eos": hit_eos,
                "em_primary": em_primary,
                "em_valid": em_valid,
                "mc_pred": mc_best,
                "mc_correct": to_id(mc_best) in valid_ids,
                "pmi_mc_pred": pmi_best,
                "pmi_mc_correct": to_id(pmi_best) in valid_ids,
                "target_logprob_per_tok": float(target_lp),
            }
        )
    return rows


def _score_true_false_logits(engine: VllmEngine, prompts: Sequence[str]) -> list[float]:
    """Score `log P(' True' | prompt) - log P(' False' | prompt)`."""
    t_ids, f_ids = engine.encode(" True"), engine.encode(" False")
    if len(t_ids) != 1 or len(f_ids) != 1:
        raise ValueError(f"Expected single-token ' True'/' False', got {t_ids}, {f_ids}")
    rows = engine.next_token_logprobs([_document(engine, p) for p in prompts], [t_ids[0], f_ids[0]])
    return [true_lp - false_lp for true_lp, false_lp in rows]


def run_probe_1c(
    engine: VllmEngine, items: Sequence[dict[str, Any]], limit: int | None = None
) -> list[dict[str, Any]]:
    """Run Probe 1C He forward-vs-reverse cloze + Zhao (2021) True/False verification."""
    subset = list(items[:limit])
    n = len(subset)

    cloze_prompts = [it["cloze_fwd_prompt"] for it in subset] + [it["cloze_rev_prompt"] for it in subset]
    cloze_gens = _greedy_generate(engine, cloze_prompts, max_new_tokens=12)
    cloze_pairs = [(it["cloze_fwd_prompt"], f" {it['object']}") for it in subset] + [
        (it["cloze_rev_prompt"], f" {it['subject']}") for it in subset
    ]
    cloze_lps = _score_continuations(engine, cloze_pairs)

    tf_prompts = (
        [it["tf_fwd_true_prompt"] for it in subset]
        + [it["tf_fwd_false_prompt"] for it in subset]
        + [it["tf_rev_true_prompt"] for it in subset]
        + [it["tf_rev_false_prompt"] for it in subset]
    )
    tf_logits = _score_true_false_logits(engine, tf_prompts)

    rows: list[dict[str, Any]] = []
    for i, it in enumerate(subset):
        f_pred = _first_line(cloze_gens[i][0])
        r_pred = _first_line(cloze_gens[n + i][0])
        f_lp, f_nt = cloze_lps[i]
        r_lp, r_nt = cloze_lps[n + i]
        rows.append(
            {
                "item_id": it["item_id"],
                "subject": it["subject"],
                "object": it["object"],
                "relation": it["relation"],
                "regime": it["regime"],
                "delta_f": it["delta_f"],
                "cloze_fwd_pred": f_pred,
                "cloze_rev_pred": r_pred,
                "cloze_fwd_em": to_id(f_pred) == to_id(it["object"]),
                "cloze_rev_em": to_id(r_pred) == to_id(it["subject"]),
                "cloze_fwd_lp": float(f_lp / max(f_nt, 1)),
                "cloze_rev_lp": float(r_lp / max(r_nt, 1)),
                "tf_fwd_true_logit": float(tf_logits[i]),
                "tf_fwd_false_logit": float(tf_logits[n + i]),
                "tf_rev_true_logit": float(tf_logits[2 * n + i]),
                "tf_rev_false_logit": float(tf_logits[3 * n + i]),
            }
        )
    return rows


def run_probe_2a(
    engine: VllmEngine, tasks: Sequence[dict[str, Any]], limit: int | None = None
) -> list[dict[str, Any]]:
    """Generate 2-shot native Showdown paste completions grouped by hidden slot count."""
    if limit is not None:
        by_fmt: dict[str, list[dict[str, Any]]] = {}
        for t in tasks:
            by_fmt.setdefault(t["format"], []).append(t)
        subset = [t for grp in by_fmt.values() for t in grp[:limit]]
    else:
        subset = list(tasks)

    short_tasks = [t for t in subset if int(t["n_hidden"]) <= 1]
    long_tasks = [t for t in subset if int(t["n_hidden"]) > 1]

    out_by_id: dict[str, dict[str, Any]] = {}
    for grp, max_tok in ((short_tasks, 140), (long_tasks, 380)):
        gens = _greedy_generate(engine, [t["prompt"] for t in grp], max_new_tokens=max_tok)
        for t, (raw, hit_eos) in zip(grp, gens, strict=True):
            out_by_id[t["task_id"]] = {
                "task_id": t["task_id"],
                "format": t["format"],
                "n_visible": t["n_visible"],
                "n_hidden": t["n_hidden"],
                "raw_completion": raw,
                "hit_eos": hit_eos,
            }
    return [out_by_id[t["task_id"]] for t in subset]


def _print_smoke_eye_read(result: dict[str, Any]) -> None:
    print("\n=== SMOKE EYE-READ DECODE (AGENTS.md pre-launch check) ===", flush=True)
    for row in result["probe_1b"][:3]:
        print(
            f"[1B] {row['species']} ({row['relation']}): pred={row['greedy_pred']!r} "
            f"ans={row['answer']!r} em={row['em_valid']} mc={row['mc_correct']} eos={row['hit_eos']}",
            flush=True,
        )
    for row in result["probe_1c"][:3]:
        print(
            f"[1C] {row['subject']} <-> {row['object']}: fwd={row['cloze_fwd_pred']!r} "
            f"rev={row['cloze_rev_pred']!r} tf_f=({row['tf_fwd_true_logit']:.2f},{row['tf_fwd_false_logit']:.2f})",
            flush=True,
        )
    for row in result["probe_2a"][:4]:
        snippet = row["raw_completion"][:320].replace("\n", "\\n")
        print(
            f"[2A] {row['task_id']} (hidden={row['n_hidden']}, eos={row['hit_eos']}): {snippet}",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate one OLMo 2/3 checkpoint on the #521 benchmark.")
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument(
        "--max-num-batched-tokens",
        type=_positive_int,
        default=4096,
        help="Max tokens per vLLM scheduler step.",
    )
    ap.add_argument("--probe-1b-only", action="store_true", help="Run only Probe 1B (skip 1A, 1C, and 2A).")
    ap.add_argument("--text-only", action="store_true", help="Enable text-only mode (skip vision tower on VLMs).")
    ap.add_argument("--quantization", default="auto", help="vLLM quantization mode (default: auto).")
    ap.add_argument("--no-eos-prefix", action="store_true", help="Do not prepend eos_token_id to prompts.")
    ap.add_argument("--smoke", action="store_true", help="Run 3 items per probe and print eye-read decodes.")
    ap.add_argument("--cleanup-cache", action="store_true", help="Delete HF_HOME after evaluation.")
    args = ap.parse_args(argv)
    if args.no_eos_prefix and not args.probe_1b_only:
        ap.error("--no-eos-prefix is only supported with --probe-1b-only (Probe 1A requires a nonempty prefix).")

    t0 = time.perf_counter()
    bench = json.loads(args.benchmark.read_text())
    print(f"[eval] Loading {args.hf_repo}@{args.revision}...", flush=True)
    limit = 3 if args.smoke else None
    prepend_eos = not args.no_eos_prefix
    eval_mode = "probe_1b_only" if args.probe_1b_only else "full"
    with _load_engine(
        args.hf_repo,
        args.revision,
        outputs_path(args.out_json),
        max_num_batched_tokens=args.max_num_batched_tokens,
        text_only=args.text_only,
        quantization=args.quantization,
    ) as engine:
        meta = _model_meta(engine, prepend_eos=prepend_eos, eval_mode=eval_mode)
        t_load = time.perf_counter() - t0
        print(f"[eval] Loaded {meta['architecture']} in {t_load:.1f}s (device={meta['device']})", flush=True)
        t1 = time.perf_counter()
        res_1a = {} if args.probe_1b_only else run_probe_1a(engine, bench["probe_1a_ppl"], limit)
        t2 = time.perf_counter()
        res_1b = run_probe_1b(engine, bench["probe_1b_kandpal"], limit, prepend_eos=prepend_eos)
        t3 = time.perf_counter()
        res_1c = [] if args.probe_1b_only else run_probe_1c(engine, bench["probe_1c_he"], limit)
        t4 = time.perf_counter()
        res_2a = [] if args.probe_1b_only else run_probe_2a(engine, bench["probe_2a_completion"], limit)
        t5 = time.perf_counter()
        hardware, throughput = engine.hardware(), engine.throughput()
        prefix_cache = engine.prefix_cache()

    payload = {
        "schema_version": "olmo_sweep_521_raw_v1",
        "checkpoint_key": checkpoint_key(args.model_id, args.revision),
        "model_id": args.model_id,
        "hf_repo": args.hf_repo,
        "revision": args.revision,
        "benchmark_sha256": bench.get("sha256"),
        "smoke": bool(args.smoke),
        "model_meta": meta,
        "hardware": hardware,
        "throughput": throughput,
        "prefix_cache": prefix_cache,
        "timings_sec": {
            "load": round(t_load, 2),
            "probe_1a": round(t2 - t1, 2),
            "probe_1b": round(t3 - t2, 2),
            "probe_1c": round(t4 - t3, 2),
            "probe_2a": round(t5 - t4, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
        "probe_1a": res_1a,
        "probe_1b": res_1b,
        "probe_1c": res_1c,
        "probe_2a": res_2a,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(args.out_json)
    print(
        f"[eval] Saved {args.out_json} in {payload['timings_sec']['total']:.1f}s "
        f"({throughput['generate']['output_tokens_per_sec']} output tok/s written, "
        f"{throughput['score']['prompt_tokens_per_sec']} prompt tok/s scored)",
        flush=True,
    )

    if args.smoke:
        _print_smoke_eye_read(payload)

    if args.cleanup_cache:
        hf_home = os.environ.get("HF_HOME")
        if hf_home and Path(hf_home).exists() and "/tmp" in hf_home:
            shutil.rmtree(hf_home, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
