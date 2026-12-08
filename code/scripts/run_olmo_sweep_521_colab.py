"""Automated Google Colab GPU runner for the #521 OLMo 2 / OLMo 3 checkpoint sweep.

Patterned after `code/scripts/colab_net84_edm2_diag.py`. Cooperates via
the shared Colab CLI flock file, streams each checkpoint ephemerally
(`HF_XET_HIGH_PERFORMANCE=1`, fresh subprocess per checkpoint, immediate `rm -rf` of
`/tmp/hf_ckpt_cache`), downloads each `raw_eval.json` immediately to
`~/vgc-data/olmo_sweep_521/checkpoints/<key>/raw_eval.json` (100% resumable), and stops
the Colab VM cleanly when done.

Usage:
    /tmp/vgc-pilot/.venv/bin/python -u code/scripts/run_olmo_sweep_521_colab.py --smoke
    /tmp/vgc-pilot/.venv/bin/python -u code/scripts/run_olmo_sweep_521_colab.py --gpu A100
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

from bundle_archive import write_bundle
from colab_transport import ColabSession, SubprocessColabCli, log, resolve_lock_file

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / "code"
HOME = Path.home()
OUT_DIR = HOME / "vgc-data" / "olmo_sweep_521"
BENCHMARK_LOCAL = OUT_DIR / "benchmark_521.json"
BUNDLE_LOCAL = OUT_DIR / "olmo_sweep_521_colab_bundle.tar.gz"
LOCK_FILE = resolve_lock_file()
REMOTE_WORK = "/content/olmo_sweep_521"


def build_bundle(benchmark_path: Path = BENCHMARK_LOCAL, out_path: Path = BUNDLE_LOCAL) -> Path:
    """Package lightweight Python runner + frozen benchmark JSON (<3 MB) for Colab."""
    items = [
        (CODE_DIR / "src" / "pokemon_trace_catalog.py", "code/src/pokemon_trace_catalog.py"),
        (CODE_DIR / "src" / "team_codec.py", "code/src/team_codec.py"),
        (CODE_DIR / "src" / "olmo_sweep_521_benchmark.py", "code/src/olmo_sweep_521_benchmark.py"),
        (CODE_DIR / "data" / "pokedex.json", "code/data/pokedex.json"),
        (CODE_DIR / "scripts" / "eval_olmo_checkpoint_521.py", "code/scripts/eval_olmo_checkpoint_521.py"),
        (benchmark_path, "benchmark_521.json"),
    ]
    write_bundle(items, out_path, manifest=None)
    log(f"Built Colab bundle {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


def provision_session(vm: ColabSession, gpu: str) -> str:
    """Reuse an existing session or provision a new Colab GPU session."""
    order = [gpu, *[g for g in ("A100", "L4") if g != gpu]]
    prov = vm.provision(order, new_timeout=180)
    if prov.reused:
        log(f"Reusing existing Colab session {vm.name!r}.")
        return gpu
    assert prov.gpu is not None
    log(f"Provisioned Colab session {vm.name!r} on {prov.gpu}.")
    return prov.gpu


def setup_remote(vm: ColabSession, bundle_path: Path) -> dict[str, Any]:
    """Upload bundle, unpack, ensure transformers>=4.57.3 (for Olmo3ForCausalLM), and probe hardware."""
    log("Uploading bundle to Colab VM...")
    vm.upload(bundle_path, "/content/olmo_sweep_521_bundle.tar.gz")
    setup_py = f"""
import json, os, shutil, subprocess, sys, tarfile, torch

work = {REMOTE_WORK!r}
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, exist_ok=True)
with tarfile.open('/content/olmo_sweep_521_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall(work)

need_install = False
try:
    import transformers
    if not (hasattr(transformers, 'Olmo2ForCausalLM') and hasattr(transformers, 'Olmo3ForCausalLM')):
        need_install = True
except Exception:
    need_install = True

if need_install:
    subprocess.check_call([
        sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',
        'transformers>=4.57.3', 'accelerate>=1.5.0', 'huggingface_hub>=0.30.0', 'hf_xet'
    ])
    import importlib
    import transformers
    importlib.reload(transformers)

assert torch.cuda.is_available(), 'CUDA not available on Colab VM'
props = torch.cuda.get_device_properties(0)
disk_tmp = shutil.disk_usage('/tmp')
disk_content = shutil.disk_usage('/content')
info = {{
    'gpu_name': torch.cuda.get_device_name(0),
    'vram_gb': round(props.total_memory / (1024**3), 2),
    'torch': torch.__version__,
    'transformers': transformers.__version__,
    'has_olmo2': hasattr(transformers, 'Olmo2ForCausalLM'),
    'has_olmo3': hasattr(transformers, 'Olmo3ForCausalLM'),
    'tmp_free_gb': round(disk_tmp.free / (1024**3), 1),
    'content_free_gb': round(disk_content.free / (1024**3), 1),
}}
print('SETUP_JSON:' + json.dumps(info), flush=True)
"""
    res = vm.exec_python(setup_py, remote_timeout=300, timeout=330, check=True)
    for line in res.stdout.splitlines():
        if line.startswith("SETUP_JSON:"):
            info = json.loads(line.split("SETUP_JSON:", 1)[1])
            log(f"Colab remote ready: {info}")
            return info
    raise RuntimeError(f"Setup did not return SETUP_JSON:\n{res.stdout[-800:]}\n{res.stderr[-800:]}")


def run_one_remote_checkpoint(
    vm: ColabSession,
    ckpt: dict[str, Any],
    *,
    local_out_json: Path,
    smoke: bool = False,
    exec_timeout: int = 1800,
) -> Path:
    """Launch one checkpoint inside a fresh remote subprocess, wait, download result, clean up."""
    ckey = ckpt["key"]
    remote_out = f"{REMOTE_WORK}/out/{ckey}/raw_eval.json"
    remote_log = f"{REMOTE_WORK}/out/{ckey}/eval.log"
    smoke_flag = ", '--smoke'" if smoke else ""
    launch_py = f"""
import os, shutil, subprocess, sys
from pathlib import Path

os.makedirs(os.path.dirname({remote_out!r}), exist_ok=True)
hf_cache = '/tmp/hf_ckpt_cache'
shutil.rmtree(hf_cache, ignore_errors=True)
env = dict(
    os.environ,
    PYTHONUNBUFFERED='1',
    HF_HOME=hf_cache,
    HF_XET_HIGH_PERFORMANCE='1',
    TOKENIZERS_PARALLELISM='false',
)
cmd = [
    sys.executable, '-u',
    f'{REMOTE_WORK}/code/scripts/eval_olmo_checkpoint_521.py',
    '--benchmark', f'{REMOTE_WORK}/benchmark_521.json',
    '--hf-repo', {ckpt['hf_repo']!r},
    '--revision', {ckpt['revision']!r},
    '--model-id', {ckpt['model_id']!r},
    '--params-b', str({ckpt['params_b']!r}),
    '--out-json', {remote_out!r},
    '--cleanup-cache'{smoke_flag}
]
with open({remote_log!r}, 'w') as lf:
    proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
txt = Path({remote_log!r}).read_text()
print(txt[-4000:], flush=True)
if proc.returncode != 0:
    raise SystemExit(proc.returncode)
print('CKPT_DONE', {ckey!r}, flush=True)
"""
    log(f"Running remote checkpoint {ckey} ({ckpt['hf_repo']}@{ckpt['revision']}, smoke={smoke})...")
    res = vm.exec_python(launch_py, remote_timeout=exec_timeout, timeout=exec_timeout + 60, check=True)
    if smoke:
        print(res.stdout, flush=True)
    if "CKPT_DONE" not in res.stdout:
        raise RuntimeError(f"Checkpoint {ckey} did not finish cleanly:\n{res.stdout[-1200:]}\n{res.stderr[-800:]}")

    vm.download(remote_out, local_out_json, required=True, timeout=180)
    log(f"Downloaded {local_out_json} ({local_out_json.stat().st_size / 1e6:.2f} MB)")
    return local_out_json


def _select_checkpoints(
    ladder: Sequence[dict[str, Any]],
    *,
    models: set[str] | None,
    keys: set[str] | None,
    vram_gb: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    selected: list[dict[str, Any]] = []
    skipped_vram: list[str] = []
    for ckpt in ladder:
        if models and ckpt["model_id"] not in models:
            continue
        if keys and ckpt["key"] not in keys:
            continue
        if ckpt["params_b"] >= 25.0 and vram_gb < 70.0:
            skipped_vram.append(ckpt["key"])
            continue
        if ckpt["params_b"] >= 11.0 and vram_gb < 32.0:
            skipped_vram.append(ckpt["key"])
            continue
        selected.append(ckpt)
    return selected, skipped_vram


def _run_checkpoint_with_retries(
    vm: ColabSession,
    gpu: str,
    bundle: Path,
    ckpt: dict[str, Any],
    local_json: Path,
    label: str,
) -> None:
    timeout = 1800 if ckpt["params_b"] < 15.0 else 2400
    for attempt in range(1, 4):
        try:
            run_one_remote_checkpoint(vm, ckpt, local_out_json=local_json, smoke=False, exec_timeout=timeout)
            return
        except Exception as exc:
            log(f"{label} Attempt {attempt}/3 failed for {ckpt['key']}: {str(exc)[-240:]}")
            if attempt == 3:
                raise
            time.sleep(15)
            provision_session(vm, gpu)
            setup_remote(vm, bundle)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run #521 OLMo 2/3 checkpoint sweep on Google Colab GPU.")
    ap.add_argument("--session", default="olmo521_sweep")
    ap.add_argument("--gpu", default="A100", choices=("A100", "H100", "L4"))
    ap.add_argument("--models", default="", help="Comma-separated model_ids to run (default: all).")
    ap.add_argument("--keys", default="", help="Comma-separated checkpoint keys to run.")
    ap.add_argument("--smoke", action="store_true", help="Run 3-item eye-read smoke on OLMo-2-1B@main & OLMo-3-7B@main.")
    ap.add_argument("--keep-session", action="store_true", help="Do not stop Colab session on exit.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    bench_path = args.out_dir / "benchmark_521.json"
    if not bench_path.exists():
        raise FileNotFoundError(f"Missing {bench_path}; run score_olmo_sweep_521.py build-benchmark first.")
    bench = json.loads(bench_path.read_text())
    bundle = build_bundle(bench_path, args.out_dir / "olmo_sweep_521_colab_bundle.tar.gz")

    vm = ColabSession(args.session, SubprocessColabCli(lock_file=LOCK_FILE))
    provision_session(vm, args.gpu)
    try:
        info = setup_remote(vm, bundle)
        if args.smoke:
            smoke_keys = {"olmo2_1b__main", "olmo3_7b__main"}
            for ckpt in [c for c in bench["checkpoint_ladder"] if c["key"] in smoke_keys]:
                out_json = args.out_dir / "smoke" / ckpt["key"] / "raw_eval.json"
                run_one_remote_checkpoint(vm, ckpt, local_out_json=out_json, smoke=True, exec_timeout=600)
            return 0

        models = {m.strip() for m in args.models.split(",") if m.strip()} or None
        keys = {k.strip() for k in args.keys.split(",") if k.strip()} or None
        selected, skipped_vram = _select_checkpoints(
            bench["checkpoint_ladder"], models=models, keys=keys, vram_gb=float(info["vram_gb"]),
        )
        if skipped_vram:
            log(f"Skipping checkpoints needing more VRAM on {info['vram_gb']} GB GPU: {skipped_vram}")

        for idx, ckpt in enumerate(selected, 1):
            local_json = args.out_dir / "checkpoints" / ckpt["key"] / "raw_eval.json"
            if local_json.exists():
                log(f"[{idx}/{len(selected)}] Already done: {ckpt['key']} (resuming)")
                continue
            _run_checkpoint_with_retries(vm, args.gpu, bundle, ckpt, local_json, f"[{idx}/{len(selected)}]")
            log(f"[{idx}/{len(selected)}] Completed {ckpt['key']}")
    finally:
        if not args.keep_session:
            log(f"Stopping Colab session {args.session!r}...")
            vm.stop(timeout=90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
