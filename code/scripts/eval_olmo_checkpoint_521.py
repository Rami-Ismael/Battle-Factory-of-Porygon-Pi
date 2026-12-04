"""Evaluate one OLMo 2 or OLMo 3 checkpoint on the frozen #521 two-layer Pokémon benchmark.

Designed to run in a fresh subprocess per checkpoint on Google Colab (A100/H100/L4),
Modal (A100-80GB overflow), or local Apple Silicon MPS (for small-sample smoke tests).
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
import gc
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from olmo_sweep_521_benchmark import checkpoint_key, to_id

EOS_TOKEN_ID = 100257
PAD_TOKEN_ID = 100277


def _batch_size_for(params_b: float, kind: str, device: torch.device) -> int:
    """Choose a safe, high-throughput batch size scaled to model size and GPU VRAM."""
    if device.type != "cuda":
        return 2 if kind == "gen_long" else 4
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if params_b >= 25.0:
        return {"ppl": 4, "score": 32, "tf": 32, "gen_short": 16, "gen_long": 8}[kind]
    if params_b >= 11.0:
        return {"ppl": 8, "score": 32, "tf": 32, "gen_short": 16, "gen_long": 8}[kind]
    if params_b >= 5.0:
        if vram_gb < 28.0:
            return {"ppl": 2, "score": 8, "tf": 8, "gen_short": 4, "gen_long": 2}[kind]
        return {"ppl": 12, "score": 64, "tf": 64, "gen_short": 20, "gen_long": 10}[kind]
    return {"ppl": 24, "score": 128, "tf": 128, "gen_short": 40, "gen_long": 20}[kind]


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model_and_tokenizer(
    hf_repo: str,
    revision: str,
    device: torch.device,
) -> tuple[Any, Any, dict[str, Any]]:
    tok = AutoTokenizer.from_pretrained(hf_repo, revision=revision)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else EOS_TOKEN_ID)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else PAD_TOKEN_ID)
    tok.pad_token_id = pad_id
    tok.padding_side = "left"

    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    kwargs: dict[str, Any] = {"revision": revision, "dtype": dtype, "low_cpu_mem_usage": True}
    if device.type == "cuda":
        kwargs["attn_implementation"] = "sdpa"
        kwargs["device_map"] = {"": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_repo, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(hf_repo, **kwargs)
    model.eval()
    if device.type != "cuda":
        model.to(device)

    meta = {
        "hf_repo": hf_repo,
        "revision": revision,
        "architecture": (getattr(model.config, "architectures", None) or [type(model).__name__])[0],
        "vocab_size": int(getattr(model.config, "vocab_size", len(tok))),
        "max_position_embeddings": int(getattr(model.config, "max_position_embeddings", 4096)),
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
    }
    return model, tok, meta


def _pad_right(seqs: Sequence[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[i, : len(s)] = 1
    return ids, attn


def _pad_left(seqs: Sequence[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        start = max_len - len(s)
        ids[i, start:] = torch.tensor(s, dtype=torch.long, device=device)
        attn[i, start:] = 1
    return ids, attn


@torch.inference_mode()
def run_probe_1a(
    model: Any,
    tok: Any,
    probe_1a: dict[str, list[dict[str, Any]]],
    *,
    eos_id: int,
    pad_id: int,
    max_pos: int,
    batch_size: int,
    device: torch.device,
    limit: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Score exact token NLL (nats) and byte counts across all Probe 1A paste panels."""
    out: dict[str, list[dict[str, Any]]] = {}
    for panel, rows in probe_1a.items():
        subset = rows[:limit] if limit else rows
        panel_res: list[dict[str, Any]] = []
        for start in range(0, len(subset), batch_size):
            chunk = subset[start : start + batch_size]
            seqs = []
            tok_lens = []
            for r in chunk:
                tids = tok.encode(r["text"], add_special_tokens=False)
                tids = tids[: max_pos - 1]
                seqs.append([eos_id, *tids])
                tok_lens.append(len(tids))
            ids, attn = _pad_right(seqs, pad_id, device)
            logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1, :]
            targets = ids[:, 1:].clone()
            targets[attn[:, 1:] == 0] = -100
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(targets.shape)
            sum_nll = losses.sum(dim=1).cpu().tolist()
            del logits, targets, losses, ids, attn
            for r, nll, n_tok in zip(chunk, sum_nll, tok_lens, strict=True):
                panel_res.append(
                    {
                        "id": r["id"],
                        "nll_nats": float(nll),
                        "n_tokens": int(n_tok),
                        "utf8_bytes": int(r["utf8_bytes"]),
                    }
                )
        out[panel] = panel_res
    return out


@torch.inference_mode()
def _score_continuations(
    model: Any,
    tok: Any,
    pairs: Sequence[tuple[str, str]],
    *,
    eos_id: int,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> list[tuple[float, int]]:
    """Return `(sum_logprob, n_cont_tokens)` for each `(prompt, continuation)` pair."""
    encoded: list[tuple[list[int], int, int]] = []
    for prompt, cont in pairs:
        p_ids = [eos_id, *tok.encode(prompt, add_special_tokens=False)]
        c_ids = tok.encode(cont, add_special_tokens=False)
        if not c_ids:
            encoded.append((p_ids, len(p_ids), 0))
        else:
            encoded.append((p_ids + c_ids, len(p_ids), len(c_ids)))

    results: list[tuple[float, int]] = [(0.0, 0)] * len(encoded)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [encoded[i][0] for i in idxs]
        ids, attn = _pad_right(seqs, pad_id, device)
        logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1, :]
        targets = ids[:, 1:]
        for row_i, orig_i in enumerate(idxs):
            _, p_len, c_len = encoded[orig_i]
            if c_len == 0:
                results[orig_i] = (0.0, 0)
            else:
                span_logits = logits[row_i, p_len - 1 : p_len - 1 + c_len].float()
                span_targets = targets[row_i, p_len - 1 : p_len - 1 + c_len]
                lp = F.log_softmax(span_logits, dim=-1).gather(1, span_targets.unsqueeze(-1)).squeeze(-1)
                results[orig_i] = (float(lp.sum().item()), c_len)
        del logits, targets, ids, attn
    return results


@torch.inference_mode()
def _greedy_generate(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    eos_id: int,
    pad_id: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
) -> list[tuple[str, bool]]:
    """Batched left-padded greedy generation returning `(decoded_text, hit_eos)`."""
    encoded = [[eos_id, *tok.encode(p, add_special_tokens=False)] for p in prompts]
    out: list[tuple[str, bool]] = [("", False)] * len(prompts)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [encoded[i] for i in idxs]
        ids, attn = _pad_left(seqs, pad_id, device)
        in_len = ids.shape[1]
        gen = model.generate(
            input_ids=ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        new_ids = gen[:, in_len:].cpu().tolist()
        for orig_i, tids in zip(idxs, new_ids, strict=True):
            hit_eos = eos_id in tids
            if hit_eos:
                tids = tids[: tids.index(eos_id)]
            text = tok.decode(tids, skip_special_tokens=True)
            out[orig_i] = (text, hit_eos)
    return out


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def run_probe_1b(
    model: Any,
    tok: Any,
    items: Sequence[dict[str, Any]],
    *,
    eos_id: int,
    pad_id: int,
    bs_score: int,
    bs_gen: int,
    device: torch.device,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Run Probe 1B Kandpal 4-shot greedy EM + length-normalized MC & PMI candidate scoring."""
    subset = list(items[:limit]) if limit else list(items)
    gens = _greedy_generate(
        model, tok, [it["prompt"] for it in subset],
        eos_id=eos_id, pad_id=pad_id, max_new_tokens=12, batch_size=bs_gen, device=device,
    )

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

    cand_lps = _score_continuations(
        model, tok, cand_pairs, eos_id=eos_id, pad_id=pad_id, batch_size=bs_score, device=device,
    )
    null_lps = _score_continuations(
        model, tok, null_pairs_set, eos_id=eos_id, pad_id=pad_id, batch_size=bs_score, device=device,
    )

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


@torch.inference_mode()
def _score_true_false_logits(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    eos_id: int,
    pad_id: int,
    batch_size: int,
    device: torch.device,
) -> list[float]:
    """Score `log P(' True' | prompt) - log P(' False' | prompt)` in batched forward passes."""
    t_ids = tok.encode(" True", add_special_tokens=False)
    f_ids = tok.encode(" False", add_special_tokens=False)
    if len(t_ids) != 1 or len(f_ids) != 1:
        raise ValueError(f"Expected single-token ' True'/' False', got {t_ids}, {f_ids}")
    tid, fid = t_ids[0], f_ids[0]

    encoded = [[eos_id, *tok.encode(p, add_special_tokens=False)] for p in prompts]
    out = [0.0] * len(prompts)
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [encoded[i] for i in idxs]
        ids, attn = _pad_right(seqs, pad_id, device)
        logits = model(input_ids=ids, attention_mask=attn).logits
        for row_i, orig_i in enumerate(idxs):
            last_pos = len(seqs[row_i]) - 1
            lp = F.log_softmax(logits[row_i, last_pos].float(), dim=-1)
            out[orig_i] = float((lp[tid] - lp[fid]).item())
        del logits, ids, attn
    return out


def run_probe_1c(
    model: Any,
    tok: Any,
    items: Sequence[dict[str, Any]],
    *,
    eos_id: int,
    pad_id: int,
    bs_score: int,
    bs_gen: int,
    bs_tf: int,
    device: torch.device,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Run Probe 1C He forward-vs-reverse cloze + Zhao (2021) True/False verification."""
    subset = list(items[:limit]) if limit else list(items)
    n = len(subset)

    cloze_prompts = [it["cloze_fwd_prompt"] for it in subset] + [it["cloze_rev_prompt"] for it in subset]
    cloze_gens = _greedy_generate(
        model, tok, cloze_prompts,
        eos_id=eos_id, pad_id=pad_id, max_new_tokens=12, batch_size=bs_gen, device=device,
    )
    cloze_pairs = [(it["cloze_fwd_prompt"], f" {it['object']}") for it in subset] + [
        (it["cloze_rev_prompt"], f" {it['subject']}") for it in subset
    ]
    cloze_lps = _score_continuations(
        model, tok, cloze_pairs, eos_id=eos_id, pad_id=pad_id, batch_size=bs_score, device=device,
    )

    tf_prompts = (
        [it["tf_fwd_true_prompt"] for it in subset]
        + [it["tf_fwd_false_prompt"] for it in subset]
        + [it["tf_rev_true_prompt"] for it in subset]
        + [it["tf_rev_false_prompt"] for it in subset]
    )
    tf_logits = _score_true_false_logits(
        model, tok, tf_prompts, eos_id=eos_id, pad_id=pad_id, batch_size=bs_tf, device=device,
    )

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
    model: Any,
    tok: Any,
    tasks: Sequence[dict[str, Any]],
    *,
    eos_id: int,
    pad_id: int,
    bs_short: int,
    bs_long: int,
    device: torch.device,
    limit: int | None = None,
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
    for grp, max_tok, bs in ((short_tasks, 140, bs_short), (long_tasks, 380, bs_long)):
        if not grp:
            continue
        gens = _greedy_generate(
            model, tok, [t["prompt"] for t in grp],
            eos_id=eos_id, pad_id=pad_id, max_new_tokens=max_tok, batch_size=bs, device=device,
        )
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
    ap.add_argument("--params-b", type=float, default=1.48)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="Run 3 items per probe and print eye-read decodes.")
    ap.add_argument("--cleanup-cache", action="store_true", help="Delete HF_HOME after evaluation.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    bench = json.loads(args.benchmark.read_text())
    device = _resolve_device(args.device)
    print(f"[eval] Loading {args.hf_repo}@{args.revision} on {device}...", flush=True)
    model, tok, meta = _load_model_and_tokenizer(args.hf_repo, args.revision, device)
    t_load = time.perf_counter() - t0
    print(f"[eval] Loaded {meta['architecture']} in {t_load:.1f}s (device={meta['device']})", flush=True)

    limit = 3 if args.smoke else None
    eos_id, pad_id, max_pos = meta["eos_token_id"], meta["pad_token_id"], meta["max_position_embeddings"]

    t1 = time.perf_counter()
    res_1a = run_probe_1a(
        model, tok, bench["probe_1a_ppl"],
        eos_id=eos_id, pad_id=pad_id, max_pos=max_pos,
        batch_size=_batch_size_for(args.params_b, "ppl", device), device=device, limit=limit,
    )
    t_1a = time.perf_counter() - t1

    t2 = time.perf_counter()
    res_1b = run_probe_1b(
        model, tok, bench["probe_1b_kandpal"],
        eos_id=eos_id, pad_id=pad_id,
        bs_score=_batch_size_for(args.params_b, "score", device),
        bs_gen=_batch_size_for(args.params_b, "gen_short", device),
        device=device, limit=limit,
    )
    t_1b = time.perf_counter() - t2

    t3 = time.perf_counter()
    res_1c = run_probe_1c(
        model, tok, bench["probe_1c_he"],
        eos_id=eos_id, pad_id=pad_id,
        bs_score=_batch_size_for(args.params_b, "score", device),
        bs_gen=_batch_size_for(args.params_b, "gen_short", device),
        bs_tf=_batch_size_for(args.params_b, "tf", device),
        device=device, limit=limit,
    )
    t_1c = time.perf_counter() - t3

    t4 = time.perf_counter()
    res_2a = run_probe_2a(
        model, tok, bench["probe_2a_completion"],
        eos_id=eos_id, pad_id=pad_id,
        bs_short=_batch_size_for(args.params_b, "gen_short", device),
        bs_long=_batch_size_for(args.params_b, "gen_long", device),
        device=device, limit=limit,
    )
    t_2a = time.perf_counter() - t4

    payload = {
        "schema_version": "olmo_sweep_521_raw_v1",
        "checkpoint_key": checkpoint_key(args.model_id, args.revision),
        "model_id": args.model_id,
        "hf_repo": args.hf_repo,
        "revision": args.revision,
        "benchmark_sha256": bench.get("sha256"),
        "smoke": bool(args.smoke),
        "model_meta": meta,
        "timings_sec": {
            "load": round(t_load, 2),
            "probe_1a": round(t_1a, 2),
            "probe_1b": round(t_1b, 2),
            "probe_1c": round(t_1c, 2),
            "probe_2a": round(t_2a, 2),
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
    print(f"[eval] Saved {args.out_json} in {payload['timings_sec']['total']:.1f}s", flush=True)

    if args.smoke:
        _print_smoke_eye_read(payload)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.cleanup_cache:
        hf_home = os.environ.get("HF_HOME")
        if hf_home and Path(hf_home).exists() and "/tmp" in hf_home:
            shutil.rmtree(hf_home, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
