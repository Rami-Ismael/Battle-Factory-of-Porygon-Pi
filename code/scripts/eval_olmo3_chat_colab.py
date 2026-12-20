"""Evaluate chat/instruction-tuned and thinking Hugging Face LLMs on Pokémon VGC tasks via Google Colab.

Inference goes through vLLM. This script only launches it: it provisions the GPU, uploads the
project's vLLM code (`code/src/vllm_inference.py`, with the sampling presets, chat templating, think
budgets and quantization), starts it detached, polls it and downloads two files to `--out-dir`: the
results JSON, and beside it `*.outputs.jsonl` with every prompt and full, unparsed output.

Usage:
    # 1. Qwen3.5 9B — thinking precise/structured/coding (Pattern B, offline vLLM)
    python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo Qwen/Qwen3.5-9B --session qwen35_9b_721 --gpu A100 \
        --sampling-preset qwen35_think_precise --think-budget 32768 --answer-tokens 512 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/qwen35_eval_721/qwen35_9b_think_precise --smoke --keep-session

    # 2. Qwen3.5 27B official FP8 — thinking general mode (auto-detects official FP8 & language_model_only)
    python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo Qwen/Qwen3.5-27B-FP8 --session qwen35_27b_721 --gpu A100 \
        --sampling-preset qwen35_think_general --think-budget 32768 --answer-tokens 512 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/qwen35_eval_721/qwen35_27b_think_general

    # 3. Qwen3.5 9B — non-thinking general mode (enable_thinking=False)
    python -u code/scripts/eval_olmo3_chat_colab.py \
        --hf-repo Qwen/Qwen3.5-9B --session qwen35_9b_721 --gpu A100 \
        --sampling-preset qwen35_nonthink_general --max-new-tokens 512 \
        --tasks ~/vgc-data/olmo3_chat_eval_716/chat_tasks.json \
        --out-dir ~/vgc-data/qwen35_eval_721/qwen35_9b_nonthink_general
"""
from __future__ import annotations

import argparse
import base64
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
from vllm_inference import VLLM_VERSION, add_inference_arguments, build_sampling, outputs_path

REMOTE_WORK = "/content/olmo3_chat_eval"
INFERENCE_FILE = Path(_SRC_DIR) / "vllm_inference.py"

NO_COPY_SENTENCE = " Do NOT simply copy a Pokémon from Example Team 1 or Example Team 2."


def write_remote_tasks(tasks_path: Path, out_dir: Path, *, strip_no_copy: bool) -> Path:
    """Return the tasks file to upload, rewritten without the no-copy sentence when asked."""
    if not strip_no_copy:
        return tasks_path
    payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    if not any(NO_COPY_SENTENCE in task["user_prompt"] for task in payload["tasks"]):
        raise RuntimeError("--strip-no-copy was set, but no prompt has the expected no-copy sentence.")
    for task in payload["tasks"]:
        task["user_prompt"] = task["user_prompt"].replace(NO_COPY_SENTENCE, "")
    out_dir.mkdir(parents=True, exist_ok=True)
    stripped = out_dir / "_remote_chat_tasks_no_copy_sentence_removed.json"
    stripped.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return stripped


def build_setup_script() -> str:
    """Remote script that installs the pinned vLLM and reports the GPU."""
    packages = [f"vllm=={VLLM_VERSION}", "hf_xet"]
    return f"""
import json, subprocess, sys
from importlib.metadata import PackageNotFoundError, version
def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None
if installed('vllm') != {VLLM_VERSION!r}:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *{packages!r}])
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True)
print('SETUP_JSON:' + json.dumps({{'gpu': gpu.strip(), 'vllm': installed('vllm')}}), flush=True)
"""


def provision_and_setup(vm: ColabSession, gpu: str, tasks_path: Path) -> dict[str, Any]:
    """Provision or reuse a Colab GPU session, install vLLM, and upload the vLLM code and tasks."""
    order = [gpu, *[g for g in ("A100", "H100", "L4") if g != gpu]]
    prov = vm.provision(order, new_timeout=180)
    log(f"{'Reusing' if prov.reused else 'Provisioned'} Colab session {vm.name!r} (gpu={prov.gpu or gpu}).")
    vm.exec_python(f"import os; os.makedirs({REMOTE_WORK!r}, exist_ok=True)", remote_timeout=60, timeout=90, check=True)
    vm.upload(INFERENCE_FILE, f"{REMOTE_WORK}/{INFERENCE_FILE.name}")
    vm.upload(tasks_path, f"{REMOTE_WORK}/chat_tasks.json")
    res = vm.exec_python(build_setup_script(), remote_timeout=900, timeout=930, check=True)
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


def build_worker_argv(args: argparse.Namespace, remote_out: str) -> list[str]:
    """Command line that runs vLLM on the GPU, with every shared flag passed on."""
    argv = [
        f"{REMOTE_WORK}/{INFERENCE_FILE.name}",
        "--model", args.hf_repo,
        "--tasks", f"{REMOTE_WORK}/chat_tasks.json",
        "--out-json", remote_out,
    ]
    shared = argparse.ArgumentParser(add_help=False)
    add_inference_arguments(shared)
    for name in vars(shared.parse_args([])):
        value = getattr(args, name)
        flag = "--" + name.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is not None and value is not False:
            argv += [flag, str(value)]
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
        if {remote_out!r} in ln and {INFERENCE_FILE.name!r} in ln:
            parts = ln.strip().split(None, 1)
            if parts and parts[0].isdigit():
                print(f'LAUNCHED_PID={{parts[0]}} (already_running_ps)', flush=True)
                raise SystemExit(0)
except Exception:
    pass
for p in ({remote_out!r}, {str(outputs_path(Path(remote_out)))!r}, {remote_log!r}, {remote_rc!r}, {remote_pid!r}):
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--gpu", default="L4", choices=("L4", "A100", "H100"))
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-name", default="", help="Override output JSON filename inside --out-dir")
    ap.add_argument("--strip-no-copy", action="store_true", help="Drop the sentence that forbids copying an example.")
    ap.add_argument("--max-wait-sec", type=int, default=14_400,
                    help="Stop waiting after this long. 60 tasks with a 32,768-token think budget took 7,600 s on an L4.")
    ap.add_argument("--attach", action="store_true", help="Attach to an already-running detached worker on --session")
    ap.add_argument("--keep-session", action="store_true")
    add_inference_arguments(ap)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    # Both raise on a bad setting before a paid GPU starts.
    sampling = build_sampling(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = write_remote_tasks(args.tasks.expanduser(), args.out_dir, strip_no_copy=args.strip_no_copy)

    vm = ColabSession(args.session, SubprocessColabCli(lock_file=args.out_dir / f".colab_{args.session}.lock"))
    tag = args.out_name or ("smoke_eval.json" if args.smoke else "raw_chat_eval.json")
    remote_out = f"{REMOTE_WORK}/{tag}"
    remote_log = f"{REMOTE_WORK}/{tag}.log"
    remote_rc = f"{REMOTE_WORK}/{tag}.rc"
    remote_pid = f"{REMOTE_WORK}/{tag}.pid"
    local_out = args.out_dir / tag

    worker_argv = build_worker_argv(args, remote_out)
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
            log(f"[{vm.name}] Attaching to running detached worker for {args.hf_repo} (max_wait_sec={args.max_wait_sec})...")
        else:
            provision_and_setup(vm, args.gpu, tasks_path)
            log(
                f"[{vm.name}] Launching detached {args.hf_repo} (preset={args.sampling_preset}, "
                f"quant={args.quantization}, smoke={args.smoke}, {sampling})..."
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
        final_rc = _poll_detached_worker(vm, poll_py, args.max_wait_sec)
        log_res = vm.exec_python(
            f"from pathlib import Path; p=Path({remote_log!r}); print(p.read_text(errors='replace')[-6000:] if p.exists() else '')",
            remote_timeout=60,
            timeout=90,
            check=False,
        )
        print(log_res.stdout, flush=True)
        # Both are tried before anything raises, so one lost file does not cost the other, and the text
        # outlives a worker that failed after writing it.
        local_outputs = outputs_path(local_out)
        saved = vm.download(str(outputs_path(Path(remote_out))), local_outputs, required=False, timeout=180, tries=3)
        if saved:
            log(f"[{vm.name}] Saved the full model outputs to {local_outputs}")
        if final_rc != 0:
            raise RuntimeError(f"Remote worker failed with rc={final_rc}")
        vm.download(remote_out, local_out, required=True, timeout=180, tries=3)
        if not saved:
            raise RuntimeError(f"Saved {local_out}, but could not download the full model outputs")
        payload = json.loads(local_out.read_text(encoding="utf-8"))
        payload["strip_no_copy"] = args.strip_no_copy
        local_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[{vm.name}] Downloaded {local_out} ({local_out.stat().st_size / 1e3:.1f} KB)")
    finally:
        if not args.keep_session:
            log(f"[{vm.name}] Stopping Colab session...")
            vm.stop(timeout=90)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
