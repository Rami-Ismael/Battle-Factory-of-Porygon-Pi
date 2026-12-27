"""Run `code/src/vllm_inference.py` on a Modal A100-80GB GPU and download results + outputs JSONL.

Uses the pinned `vllm==0.35.0` image and a persistent `vgc-hf-cache` volume for fast Hugging Face
checkpoint reuse across smoke, avg@1, pass@16, and 0-shot runs.

Usage:
    modal run code/scripts/run_vllm_team_completion_modal.py \
        --hf-repo allenai/Olmo-3-7B-Instruct \
        --tasks ~/vgc-data/colm_eval_719/colm_tasks_n100.json \
        --out-dir ~/vgc-data/colm_eval_719/olmo3_7b_instruct_t06 \
        --sampling-preset olmo3_instruct --temperature 0.6 --top-p 0.95 --smoke
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
CODE_DIR = ROOT / "code"
REMOTE_CODE = "/root/vllm_eval"
IMAGE_PACKAGES = ("vllm==0.35.0", "hf_xet")
HF_CACHE_VOLUME = "vgc-hf-cache"


def _modal_app():
    import modal  # ty: ignore[import-not-found]

    image = modal.Image.debian_slim(python_version="3.11").pip_install(*IMAGE_PACKAGES)
    if not os.environ.get("MODAL_IS_REMOTE"):
        image = image.add_local_file(
            CODE_DIR / "src" / "vllm_inference.py",
            f"{REMOTE_CODE}/vllm_inference.py",
        )
    vol = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True)
    app = modal.App("colm-vllm-eval-719")
    return app, image, vol


if os.environ.get("MODAL_IS_REMOTE") or "modal" in sys.argv[0]:
    app, image, hf_vol = _modal_app()

    @app.function(
        image=image,
        gpu="A100-80GB",
        memory=32768,
        timeout=7200,
        volumes={"/hf_cache": hf_vol},
    )
    def run_vllm_a100(
        hf_repo: str,
        tasks_json: str,
        extra_args: list[str],
    ) -> tuple[int, str, str]:
        work = Path(tempfile.mkdtemp(prefix="vllm_eval_"))
        tasks_path = work / "tasks.json"
        tasks_path.write_text(tasks_json, encoding="utf-8")
        out_json = work / "raw_eval.json"
        env = dict(
            os.environ,
            PYTHONUNBUFFERED="1",
            HF_HOME="/hf_cache",
            HF_XET_HIGH_PERFORMANCE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
        )
        cmd = [
            sys.executable,
            "-u",
            f"{REMOTE_CODE}/vllm_inference.py",
            "--model",
            hf_repo,
            "--tasks",
            str(tasks_path),
            "--out-json",
            str(out_json),
            *extra_args,
        ]
        rc = subprocess.run(cmd, env=env, check=False).returncode
        hf_vol.commit()
        outputs_jsonl = work / "raw_eval.outputs.jsonl"
        raw_text = out_json.read_text(encoding="utf-8") if (rc == 0 and out_json.exists()) else ""
        outputs_text = outputs_jsonl.read_text(encoding="utf-8") if outputs_jsonl.exists() else ""
        return rc, raw_text, outputs_text

    @app.local_entrypoint()
    def main(
        hf_repo: str,
        tasks: str,
        out_dir: str,
        out_name: str = "",
        sampling_preset: str = "custom",
        thinking_mode: str = "",
        temperature: float | None = None,
        top_p: float | None = None,
        n_samples: int = 1,
        max_new_tokens: int = 512,
        think_budget: int = 32768,
        answer_tokens: int = 512,
        seed: int = 521,
        quantization: str = "auto",
        raw_prompt: bool = False,
        smoke: bool = False,
        force: bool = False,
    ) -> None:
        tasks_path = Path(tasks).expanduser()
        out_path_dir = Path(out_dir).expanduser()
        out_path_dir.mkdir(parents=True, exist_ok=True)
        fname = out_name or ("smoke_eval.json" if smoke else "raw_eval.json")
        dst = out_path_dir / fname
        if dst.exists() and not force:
            print(f"[modal] Already exists: {dst} (pass --force to overwrite)", flush=True)
            return

        extra: list[str] = [
            "--sampling-preset", sampling_preset,
            "--n-samples", str(n_samples),
            "--max-new-tokens", str(max_new_tokens),
            "--think-budget", str(think_budget),
            "--answer-tokens", str(answer_tokens),
            "--seed", str(seed),
            "--quantization", quantization,
        ]
        if temperature is not None:
            extra += ["--temperature", str(temperature)]
        if top_p is not None:
            extra += ["--top-p", str(top_p)]
        if thinking_mode:
            extra += ["--thinking-mode", thinking_mode]
        if raw_prompt:
            extra.append("--raw-prompt")
        if smoke:
            extra.append("--smoke")

        print(f"[modal] Launching {hf_repo} on A100-80GB -> {dst} (smoke={smoke}, n_samples={n_samples})", flush=True)
        rc, raw_text, outputs_text = run_vllm_a100.remote(
            hf_repo,
            tasks_path.read_text(encoding="utf-8"),
            extra,
        )
        outputs_dst = dst.with_suffix(".outputs.jsonl")
        if outputs_text:
            outputs_dst.write_text(outputs_text, encoding="utf-8")
        if rc != 0 or not raw_text:
            raise SystemExit(f"[modal] FAILED (rc={rc}) for {hf_repo}")
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(raw_text, encoding="utf-8")
        tmp.replace(dst)
        print(f"[modal] Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
