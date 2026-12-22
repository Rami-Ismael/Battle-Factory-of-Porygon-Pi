"""Run one existing script on a Modal GPU and bring its outputs back, with no script-specific launcher.

Ships --script and every --file into /work, runs each --cmd there in order, and copies /work/out to --out after every
command. Arguments in --cmd name the files by their base names. Model weights stay in the Modal volume `vgc-hf-cache`.

State the cost (--minutes x the GPU's price is the most it can bill) and the credit left before any launch:

    MODAL_PROFILE=rami-ismael python code/scripts/run_on_modal.py --gpu A100-80GB --minutes 60 \
        --script code/scripts/olmo_placebo_708.py --file ~/vgc-data/role_edit_708/stimuli.json --out /tmp/out \
        --cmd "python olmo_placebo_708.py score --stimuli stimuli.json --model allenai/OLMo-2-0425-1B --out out/a.npz"
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")   # a new workspace defaults to one without Python 3.13
import modal  # ty: ignore[import-not-found]

PACKAGES = ("torch==2.14.0", "transformers==5.24.1", "vllm==0.35.0", "numpy", "hf_xet")   # what the Colab run used


def run(cmds: list[str]):
    """Run the commands in /work, yielding a tar of /work/out after each; stop at the first failure."""
    os.makedirs("/work/out", exist_ok=True)
    for c in cmds:
        t0 = time.time()
        code = subprocess.run(c, shell=True, cwd="/work", check=False).returncode
        print(f"exit code {code} after {time.time() - t0:.0f}s: {c}", flush=True)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar: tar.add("/work/out", arcname=".")
        yield code, buf.getvalue()
        if code: return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="A100-80GB"); ap.add_argument("--minutes", type=int, default=60, help="hard time limit")
    ap.add_argument("--memory-gb", type=int, help="CPU memory to reserve, for checkpoints too large for the default")
    ap.add_argument("--script", required=True); ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--cmd", action="append", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    # a serialized function needs the same Python on both sides
    image = (modal.Image.debian_slim(python_version=f"{sys.version_info.major}.{sys.version_info.minor}")
             .pip_install(*PACKAGES).env({"HF_HOME": "/hf", "HF_XET_HIGH_PERFORMANCE": "1"}))
    for f in (a.script, *a.file): image = image.add_local_file(Path(f).expanduser(), f"/work/{Path(f).name}")
    app = modal.App("vgc-run-script")
    volume = modal.Volume.from_name("vgc-hf-cache", create_if_missing=True)
    remote = app.function(image=image, gpu=a.gpu, timeout=a.minutes * 60, memory=a.memory_gb and a.memory_gb * 1024, volumes={"/hf": volume}, serialized=True, max_containers=1)(run)
    failed = 0
    with modal.enable_output(), app.run():
        for code, blob in remote.remote_gen(a.cmd):
            with tarfile.open(fileobj=io.BytesIO(blob)) as tar: tar.extractall(out, filter="data")
            failed = failed or code
            print("saved", sorted(p.name for p in out.iterdir()), flush=True)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
