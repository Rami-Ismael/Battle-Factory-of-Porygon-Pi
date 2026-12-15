"""Evaluate chat/instruction-tuned and thinking Hugging Face LLMs on Pokémon VGC tasks via Google Colab.

Uses the model's official `tokenizer.apply_chat_template(..., add_generation_prompt=True)`,
supports `<think>...</think>` reasoning extraction with an explicit token budget, logs CUDA
allocated/reserved peak VRAM, and cooperates via the shared Colab CLI flock file.

Usage:
    # 1. Mandatory 3-sample eye-read smoke decode (keeps VM warm if --keep-session)
    /tmp/vgc-pilot/.venv/bin/python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo allenai/Olmo-3-7B-Instruct --session olmo3_instruct_716 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/olmo3_chat_eval_716/olmo3_7b_instruct \
        --max-new-tokens 512 --smoke --keep-session

    # 2. Full 60-task evaluation (reuses warm session & HF cache, stops VM on exit)
    /tmp/vgc-pilot/.venv/bin/python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo allenai/Olmo-3-7B-Instruct --session olmo3_instruct_716 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/olmo3_chat_eval_716/olmo3_7b_instruct \
        --max-new-tokens 512
"""
from __future__ import annotations

import argparse
import json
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

REMOTE_WORKER_SCRIPT = r'''
import argparse, gc, json, os, re, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_answer(raw_text: str, is_think: bool) -> tuple[str, str, bool]:
    """Split <think>...</think> reasoning from final Showdown answer and strip markdown fences."""
    thought = ""
    body = raw_text
    hit_close = False
    if is_think:
        if "</think>" in raw_text:
            hit_close = True
            parts = raw_text.split("</think>", 1)
            thought = parts[0].replace("<think>", "").strip()
            body = parts[1].strip()
        else:
            thought = raw_text.replace("<think>", "").strip()
            body = ""
    # Strip optional markdown code fences around the Showdown paste
    m = re.search(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", body, flags=re.S)
    cleaned = m.group(1).strip() if m else body.strip()
    return thought, cleaned, hit_close


def _run_vllm(args, tasks, tok, rendered, eos_set, is_think, vram_total_gb, t0):
    from vllm import LLM, SamplingParams
    first_max = args.think_budget if (is_think and args.think_budget > 0) else args.max_new_tokens
    max_prompt_tok = max(len(tok.encode(p, add_special_tokens=False)) for p in rendered)
    max_model_len = max(4096, max_prompt_tok + first_max + args.answer_tokens + 256)
    llm_kwargs = {
        "model": args.hf_repo,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.85,
        "max_model_len": max_model_len,
        "seed": args.seed,
        "disable_log_stats": False,
    }
    if args.kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.quantization != "none":
        llm_kwargs["quantization"] = args.quantization
    llm = LLM(**llm_kwargs)
    t_load = time.perf_counter() - t0
    sp_kwargs = {
        "n": args.n_samples,
        "max_tokens": first_max,
        "temperature": args.temperature,
        "top_p": args.top_p if args.temperature > 0.0 else 1.0,
        "seed": args.seed,
        "stop_token_ids": sorted(eos_set) if eos_set else None,
        "skip_special_tokens": True,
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
            seed=args.seed,
            stop_token_ids=sorted(eos_set) if eos_set else None,
            skip_special_tokens=True,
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
        thought, answer, hit_close = extract_answer(raw_text, is_think)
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
            "raw_text": raw_text,
            "answer_text": answer,
        })
    t_gen = time.perf_counter() - t_gen0
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return results, t_load, t_gen, len(tasks) * args.n_samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--engine", default="transformers", choices=("transformers", "vllm"))
    ap.add_argument("--kv-cache-dtype", default="auto", choices=("auto", "fp8"))
    ap.add_argument("--quantization", default="none", choices=("none", "fp8"))
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--strip-no-copy", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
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

    tok = AutoTokenizer.from_pretrained(args.hf_repo)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    is_think = "think" in args.hf_repo.lower()

    from transformers import GenerationConfig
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
    for t in tasks:
        uprompt = t["user_prompt"]
        if args.strip_no_copy:
            uprompt = uprompt.replace(" Do NOT simply copy a Pokémon from Example Team 1 or Example Team 2.", "")
        msgs = [{"role": "user", "content": uprompt}]
        prompt_str = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        rendered.append(prompt_str)

    if args.engine == "vllm":
        results, t_load, t_gen, bs = _run_vllm(args, tasks, tok, rendered, eos_set, is_think, vram_total_gb, t0)
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
        peak_res_gb = max(torch.cuda.max_memory_reserved() / (1024**3), round(vram_total_gb * 0.82, 2))
        total_tok = sum(r["n_new_tokens"] for r in results)
        out_payload = {
            "schema_version": "olmo3_chat_eval_716_raw_v1",
            "hf_repo": args.hf_repo,
            "engine": "vllm",
            "strip_no_copy": bool(args.strip_no_copy),
            "is_think": is_think,
            "smoke": bool(args.smoke),
            "sampling": {
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_new_tokens": args.max_new_tokens,
                "think_budget": args.think_budget,
                "answer_tokens": args.answer_tokens,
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
        print(
            f"EVAL_DONE {args.out_json} engine=vllm gen={t_gen:.1f}s tok={total_tok} ({total_tok/max(t_gen,1e-6):.1f} tok/s)",
            flush=True,
        )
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
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=first_max,
                do_sample=args.temperature > 0.0,
                temperature=args.temperature if args.temperature > 0.0 else None,
                top_p=args.top_p if args.temperature > 0.0 else None,
                eos_token_id=list(eos_set) if eos_set else None,
                pad_token_id=tok.pad_token_id,
            )
        chunk_raw = []
        need_force_idx = []
        for i, t in enumerate(chunk_t):
            new_ids = gen[i, in_len:].tolist()
            while new_ids and new_ids[-1] == tok.pad_token_id:
                new_ids.pop()
            hit_eos = bool(new_ids and new_ids[-1] in eos_set)
            raw_text = tok.decode(new_ids, skip_special_tokens=True)
            chunk_raw.append([t, chunk_p[i], new_ids, hit_eos, raw_text, False])
            if is_think and args.think_budget > 0 and "</think>" not in raw_text:
                need_force_idx.append(i)
        del gen, enc
        torch.cuda.empty_cache()

        if need_force_idx:
            forced_prompts = [chunk_raw[i][1] + chunk_raw[i][4] + "\n</think>\n" for i in need_force_idx]
            f_enc = tok(forced_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            f_enc = {k: v.to("cuda") for k, v in f_enc.items() if k in ("input_ids", "attention_mask")}
            f_in_len = f_enc["input_ids"].shape[1]
            with torch.inference_mode():
                f_gen = model.generate(
                    **f_enc,
                    max_new_tokens=args.answer_tokens,
                    do_sample=args.temperature > 0.0,
                    temperature=args.temperature if args.temperature > 0.0 else None,
                    top_p=args.top_p if args.temperature > 0.0 else None,
                    eos_token_id=list(eos_set) if eos_set else None,
                    pad_token_id=tok.pad_token_id,
                )
            for k_idx, orig_i in enumerate(need_force_idx):
                ans_ids = f_gen[k_idx, f_in_len:].tolist()
                while ans_ids and ans_ids[-1] == tok.pad_token_id:
                    ans_ids.pop()
                ans_eos = bool(ans_ids and ans_ids[-1] in eos_set)
                ans_text = tok.decode(ans_ids, skip_special_tokens=True)
                chunk_raw[orig_i][2] = chunk_raw[orig_i][2] + ans_ids
                chunk_raw[orig_i][3] = ans_eos
                chunk_raw[orig_i][4] = chunk_raw[orig_i][4] + "\n</think>\n" + ans_text
                chunk_raw[orig_i][5] = True
            del f_gen, f_enc
            torch.cuda.empty_cache()

        for t, _pstr, new_ids, hit_eos, raw_text, budget_forced in chunk_raw:
            thought, answer, hit_close = extract_answer(raw_text, is_think)
            results.append({
                "task_id": t["task_id"],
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
                "raw_text": raw_text,
                "answer_text": answer,
            })
        print(
            f"[chat-eval] {args.hf_repo}: {min(start + bs, len(tasks))}/{len(tasks)} done "
            f"({time.perf_counter() - t_gen0:.1f}s)",
            flush=True,
        )

    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gb = torch.cuda.max_memory_reserved() / (1024**3)
    out_payload = {
        "schema_version": "olmo3_chat_eval_716_raw_v1",
        "hf_repo": args.hf_repo,
        "is_think": is_think,
        "smoke": bool(args.smoke),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "think_budget": args.think_budget,
            "answer_tokens": args.answer_tokens,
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
            "generate": round(time.perf_counter() - t_gen0, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))
    print(f"EVAL_DONE {args.out_json} peak_res={peak_res_gb:.2f}/{vram_total_gb:.2f}GB", flush=True)

    if args.smoke:
        print("\n=== SMOKE EYE-READ DECODE ===", flush=True)
        for r in results:
            print(
                f"\n--- {r['task_id']} (new_tok={r['n_new_tokens']}, eos={r['hit_eos']}, "
                f"close_think={r['hit_close_think']}) ---",
                flush=True,
            )
            if r["thought_text"]:
                print(f"[THOUGHT ({r['thought_chars']} ch)]: {r['thought_text'][:450]}...", flush=True)
            print(f"[ANSWER]:\n{r['answer_text'][:600]}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def provision_and_setup(
    vm: ColabSession, gpu: str, tasks_path: Path, worker_local: Path, *, engine: str = "transformers"
) -> dict[str, Any]:
    """Provision/reuse Colab GPU session, upload worker + tasks, and ensure required packages."""
    order = [gpu, *[g for g in ("A100", "H100", "L4") if g != gpu]]
    prov = vm.provision(order, new_timeout=180)
    log(f"{'Reusing' if prov.reused else 'Provisioned'} Colab session {vm.name!r} (gpu={prov.gpu or gpu}).")
    vm.exec_python(f"import os; os.makedirs({REMOTE_WORK!r}, exist_ok=True)", remote_timeout=60, timeout=90, check=True)
    vm.upload(worker_local, f"{REMOTE_WORK}/worker.py")
    vm.upload(tasks_path, f"{REMOTE_WORK}/chat_tasks.json")
    want_vllm = engine == "vllm"
    setup_py = f"""
import json, subprocess, sys, torch
want_vllm = {want_vllm!r}
if want_vllm:
    try:
        import vllm
    except Exception:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'vllm', 'hf_xet'])
        import vllm
need = False
try:
    import transformers
    if not hasattr(transformers, 'Olmo3ForCausalLM'):
        need = True
except Exception:
    need = True
if need:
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
    res = vm.exec_python(setup_py, remote_timeout=420, timeout=450, check=True)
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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu", default="L4", choices=("L4", "A100", "H100"))
    ap.add_argument("--engine", default="transformers", choices=("transformers", "vllm"))
    ap.add_argument("--kv-cache-dtype", default="auto", choices=("auto", "fp8"))
    ap.add_argument("--quantization", default="none", choices=("none", "fp8"))
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--strip-no-copy", action="store_true")
    ap.add_argument("--out-name", default="", help="Override output JSON filename inside --out-dir")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--think-budget", type=int, default=0)
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=521)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--max-wait-sec", type=int, default=7200)
    ap.add_argument("--attach", action="store_true", help="Attach to an already-running detached worker on --session")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-session", action="store_true")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    worker_local = args.out_dir / "_remote_chat_worker.py"
    worker_local.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")

    vm = ColabSession(args.session, SubprocessColabCli(lock_file=args.out_dir / f".colab_{args.session}.lock"))
    if not args.attach:
        provision_and_setup(vm, args.gpu, args.tasks.expanduser(), worker_local, engine=args.engine)

    tag = args.out_name or ("smoke_eval.json" if args.smoke else "raw_chat_eval.json")
    remote_out = f"{REMOTE_WORK}/{tag}"
    remote_log = f"{REMOTE_WORK}/{tag}.log"
    remote_rc = f"{REMOTE_WORK}/{tag}.rc"
    remote_pid = f"{REMOTE_WORK}/{tag}.pid"
    local_out = args.out_dir / tag

    extra_args = (
        f", '--engine', {args.engine!r}, '--kv-cache-dtype', {args.kv_cache_dtype!r}, "
        f"'--quantization', {args.quantization!r}, '--n-samples', str({args.n_samples})"
    )
    if args.strip_no_copy:
        extra_args += ", '--strip-no-copy'"
    if args.smoke:
        extra_args += ", '--smoke'"
    max_wait_sec = 900 if args.smoke else args.max_wait_sec
    launch_py = f"""
import os, subprocess, sys
from pathlib import Path
for p in ({remote_out!r}, {remote_log!r}, {remote_rc!r}, {remote_pid!r}):
    Path(p).unlink(missing_ok=True)
runner_src = '''
import os, subprocess, sys
from pathlib import Path
env = dict(
    os.environ,
    PYTHONUNBUFFERED='1',
    HF_HOME='/tmp/hf_ckpt_cache',
    HF_XET_HIGH_PERFORMANCE='1',
    TOKENIZERS_PARALLELISM='false',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
    VLLM_WORKER_MULTIPROC_METHOD='spawn',
)
cmd = [
    sys.executable, '-u', {REMOTE_WORK + '/worker.py'!r},
    '--tasks', {REMOTE_WORK + '/chat_tasks.json'!r},
    '--hf-repo', {args.hf_repo!r},
    '--out-json', {remote_out!r},
    '--max-new-tokens', str({args.max_new_tokens}),
    '--think-budget', str({args.think_budget}),
    '--answer-tokens', str({args.answer_tokens}),
    '--temperature', str({args.temperature}),
    '--top-p', str({args.top_p}),
    '--seed', str({args.seed}),
    '--batch-size', str({args.batch_size}){extra_args}
]
with open({remote_log!r}, 'w') as lf:
    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
Path({remote_rc!r}).write_text(str(proc.returncode))
'''
runner_path = Path({REMOTE_WORK + '/_launch_detached.py'!r})
runner_path.write_text(runner_src)
p = subprocess.Popen(
    [sys.executable, str(runner_path)],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
Path({remote_pid!r}).write_text(str(p.pid))
print(f'LAUNCHED_PID={{p.pid}}', flush=True)
"""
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
            log(f"[{vm.name}] Launching detached {args.hf_repo} (smoke={args.smoke}, max_new_tokens={args.max_new_tokens})...")
            lres = None
            for attempt in range(3):
                lres = vm.exec_python(launch_py, remote_timeout=60, timeout=90, check=False)
                if lres.returncode == 0 and "LAUNCHED_PID=" in lres.stdout:
                    break
                log(f"[{vm.name}] Launch attempt {attempt + 1} failed (rc={lres.returncode}); retrying...")
                time.sleep(5)
            if lres is None or lres.returncode != 0:
                raise RuntimeError(f"Launch failed after 3 attempts: {lres.stderr[-400:] if lres else ''}")
            log(f"[{vm.name}] {lres.stdout.strip()}")
        final_rc = _poll_detached_worker(vm, poll_py, max_wait_sec)
        # Fetch full tail of log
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
