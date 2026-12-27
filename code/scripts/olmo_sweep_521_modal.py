"""Pre-registered Modal overflow runner for the #521 OLMo 2 / OLMo 3 checkpoint sweep.

Supports running one checkpoint (`--key`) or a parallel batch of models (`--models`, e.g.
`olmo3_7b,olmo2_7b,olmo2_13b,olmo2_32b`) on Modal `A100-80GB` inside the pre-registered
`$25.00` hard paid-spend cap (#519). Automatically skips checkpoints already downloaded to
`~/vgc-data/olmo_sweep_521/checkpoints/<key>/raw_eval.json`.

NEVER launch paid Modal compute without explicit owner cost approval and `modal billing summary`.

Usage:
    modal run code/scripts/olmo_sweep_521_modal.py --key olmo2_32b__main
    modal run code/scripts/olmo_sweep_521_modal.py --models olmo3_7b,olmo2_7b,olmo2_13b,olmo2_32b
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
CODE_DIR = ROOT / "code"
OUT_DIR = Path.home() / "vgc-data" / "olmo_sweep_521"
BENCHMARK_LOCAL = OUT_DIR / "benchmark_521.json"
REMOTE_CODE = "/root/olmo521"
HF_CACHE_VOLUME = "vgc-hf-cache"
# The same pin as VLLM_VERSION in code/src/vllm_inference.py, which is not importable in the container's entry file.
IMAGE_PACKAGES = ("vllm==0.35.0", "hf_xet")


def _modal_app():
    import modal

    image = modal.Image.debian_slim(python_version="3.11").pip_install(*IMAGE_PACKAGES)
    if not os.environ.get("MODAL_IS_REMOTE"):
        image = (
            image.add_local_file(
                CODE_DIR / "src" / "pokemon_trace_catalog.py",
                f"{REMOTE_CODE}/code/src/pokemon_trace_catalog.py",
            )
            .add_local_file(
                CODE_DIR / "src" / "team_codec.py",
                f"{REMOTE_CODE}/code/src/team_codec.py",
            )
            .add_local_file(
                CODE_DIR / "src" / "olmo_sweep_521_benchmark.py",
                f"{REMOTE_CODE}/code/src/olmo_sweep_521_benchmark.py",
            )
            .add_local_file(
                CODE_DIR / "src" / "vllm_inference.py",
                f"{REMOTE_CODE}/code/src/vllm_inference.py",
            )
            .add_local_file(
                CODE_DIR / "data" / "pokedex.json",
                f"{REMOTE_CODE}/code/data/pokedex.json",
            )
            .add_local_file(
                CODE_DIR / "scripts" / "eval_olmo_checkpoint_521.py",
                f"{REMOTE_CODE}/code/scripts/eval_olmo_checkpoint_521.py",
            )
        )
    vol = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True)
    app = modal.App("olmo-sweep-521")
    return app, image, vol


def _safe_checkpoint_key(model_id: str, revision: str) -> str:
    safe_rev = re.sub(r"[^A-Za-z0-9._-]", "_", revision)
    return f"{model_id}__{safe_rev}"


def _output_subdir(*, smoke: bool, probe_1b_only: bool) -> str:
    if smoke:
        return "smoke"
    return "probe1b" if probe_1b_only else "checkpoints"


def _select_pending(
    ladder: list[dict[str, Any]],
    *,
    key: str,
    models: str,
    out_dir: Path,
    smoke: bool,
    probe_1b_only: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    sub = _output_subdir(smoke=smoke, probe_1b_only=probe_1b_only)
    if key:
        by_key = {c["key"]: c for c in ladder}
        if key not in by_key:
            raise ValueError(f"Unknown checkpoint key {key!r}")
        ckpt = by_key[key]
        dst = out_dir / sub / ckpt["key"] / "raw_eval.json"
        if dst.exists() and not force:
            print(f"[modal] Already done: {ckpt['key']} (pass --force to overwrite)", flush=True)
            return []
        return [ckpt]
    wanted = {m.strip() for m in models.split(",") if m.strip()}
    pending: list[dict[str, Any]] = []
    for ckpt in ladder:
        if wanted and ckpt["model_id"] not in wanted:
            continue
        dst = out_dir / sub / ckpt["key"] / "raw_eval.json"
        if dst.exists() and not force:
            print(f"[modal] Already done: {ckpt['key']} (skipping)", flush=True)
            continue
        pending.append(ckpt)
    return pending


if os.environ.get("MODAL_IS_REMOTE") or "modal" in sys.argv[0]:
    app, image, hf_vol = _modal_app()

    @app.function(
        image=image,
        gpu="A100-80GB",
        memory=32768,
        timeout=3600,
        max_containers=3,
        volumes={"/hf_cache": hf_vol},
    )
    def eval_checkpoint_a100_80gb(
        ckpt: dict[str, Any],
        bench_json: str,
        smoke: bool = False,
        max_num_batched_tokens: int = 0,
        extra_flags: list[str] | None = None,
        use_shared_cache: bool = False,
    ) -> tuple[str, str, str]:
        # Modal reuses a container for the next checkpoint, and the outputs file only ever grows.
        work = Path(tempfile.mkdtemp(prefix="olmo521_"))
        bpath = work / "benchmark_521.json"
        bpath.write_text(bench_json)
        out_json = work / "raw_eval.json"
        hf_home = "/hf_cache" if use_shared_cache else "/tmp/hf_ckpt_cache"
        env = dict(
            os.environ,
            PYTHONUNBUFFERED="1",
            HF_HOME=hf_home,
            HF_XET_HIGH_PERFORMANCE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
        )
        cmd = [
            sys.executable, "-u",
            f"{REMOTE_CODE}/code/scripts/eval_olmo_checkpoint_521.py",
            "--benchmark", str(bpath),
            "--hf-repo", ckpt["hf_repo"],
            "--revision", ckpt["revision"],
            "--model-id", ckpt["model_id"],
            "--out-json", str(out_json),
        ]
        if not use_shared_cache:
            cmd.append("--cleanup-cache")
        if max_num_batched_tokens > 0:
            cmd += ["--max-num-batched-tokens", str(max_num_batched_tokens)]
        if smoke:
            cmd.append("--smoke")
        if extra_flags:
            cmd.extend(extra_flags)
        failed = subprocess.run(cmd, env=env, check=False).returncode != 0
        if use_shared_cache:
            hf_vol.commit()
        # The same name as outputs_path() in code/src/vllm_inference.py, which this entry file cannot import.
        outputs = work / "raw_eval.outputs.jsonl"
        # A failed checkpoint returns no results, only the text it had written.
        return ckpt["key"], "" if failed else out_json.read_text(), outputs.read_text() if outputs.exists() else ""

    @app.local_entrypoint()
    def main(
        key: str = "",
        models: str = "",
        hf_repo: str = "",
        model_id: str = "",
        revision: str = "main",
        out_dir: str = "",
        probe_1b_only: bool = False,
        text_only: bool = False,
        no_eos_prefix: bool = False,
        quantization: str = "auto",
        smoke: bool = False,
        force: bool = False,
        max_num_batched_tokens: int = 0,
    ) -> None:
        if max_num_batched_tokens < 0:
            raise ValueError(f"max_num_batched_tokens must be >= 0, got {max_num_batched_tokens}")
        bench_text = BENCHMARK_LOCAL.read_text()
        bench = json.loads(bench_text)
        target_out = Path(out_dir).expanduser() if out_dir else OUT_DIR
        sub = _output_subdir(smoke=smoke, probe_1b_only=probe_1b_only)
        extra_flags: list[str] = ["--quantization", quantization]
        if probe_1b_only:
            extra_flags.append("--probe-1b-only")
        if text_only:
            extra_flags.append("--text-only")
        if no_eos_prefix:
            extra_flags.append("--no-eos-prefix")
        use_shared_cache = bool(hf_repo)
        if hf_repo:
            mid = model_id or hf_repo.split("/")[-1].lower().replace(".", "p").replace("-", "_")
            ckey = _safe_checkpoint_key(mid, revision)
            dst = target_out / sub / ckey / "raw_eval.json"
            if dst.exists() and not force:
                print(f"[modal] Already done: {dst} (pass --force to overwrite)", flush=True)
                return
            pending = [{"key": ckey, "hf_repo": hf_repo, "revision": revision, "model_id": mid}]
        else:
            pending = _select_pending(
                bench["checkpoint_ladder"],
                key=key,
                models=models,
                out_dir=target_out,
                smoke=smoke,
                probe_1b_only=probe_1b_only,
                force=force,
            )
        if not pending:
            print("[modal] No pending checkpoints to run.", flush=True)
            return
        print(f"[modal] Dispatching {len(pending)} checkpoints on A100-80GB...", flush=True)
        failed = []
        for ckey, raw_text, outputs_text in eval_checkpoint_a100_80gb.map(
            pending,
            [bench_text] * len(pending),
            [smoke] * len(pending),
            [max_num_batched_tokens] * len(pending),
            [extra_flags] * len(pending),
            [use_shared_cache] * len(pending),
            order_outputs=False,
        ):
            dst = target_out / sub / ckey / "raw_eval.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not raw_text:
                failed.append(ckey)
                if outputs_text:
                    (dst.parent / "raw_eval.failed.outputs.jsonl").write_text(outputs_text)
                print(f"[modal] FAILED {ckey}; its log is above, and any text it wrote is in {dst.parent}", flush=True)
                continue
            (dst.parent / "raw_eval.outputs.jsonl").write_text(outputs_text)
            tmp = dst.with_suffix(".json.tmp")
            tmp.write_text(raw_text)
            tmp.replace(dst)
            print(f"[modal] Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        if failed:
            raise SystemExit(f"[modal] {len(failed)} checkpoints failed: {failed}")
