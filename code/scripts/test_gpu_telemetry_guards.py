"""Repo-wide regression guards preventing fabricated GPU memory telemetry.

Background:
    When vLLM runs with ``VLLM_WORKER_MULTIPROC_METHOD=spawn``, model weights and KV cache
    live in a child subprocess, so the parent process sees ``0.0 GB`` from
    ``torch.cuda.max_memory_reserved()``. A prior revision masked that with
    ``max(torch.cuda.max_memory_reserved() / 1024**3, round(vram_total_gb * 0.82, 2))``,
    silently logging a fabricated 82% peak in every result JSON.

These tests enforce across all non-test Python files under ``code/src`` and ``code/scripts``
(including embedded remote worker scripts like ``REMOTE_WORKER_SCRIPT``) that:
1. No ``peak_*`` GPU memory variable is computed by clamping or multiplying total VRAM by a
   constant fraction.
2. Any script that runs ``vllm.LLM`` and records ``"hardware"`` telemetry queries NVML /
   ``nvidia-smi`` rather than reporting parent-process ``torch.cuda.max_memory_reserved()``.
3. The AST detector itself rejects the exact historical bug pattern (anti-vacuity self-test).
"""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = (REPO_ROOT / "code" / "src", REPO_ROOT / "code" / "scripts")

_PEAK_VAR_RE = re.compile(r"^peak_(res|reserved|alloc|allocated|vram|nvml|mem)", re.IGNORECASE)
_TOTAL_VRAM_RE = re.compile(r"(vram_total|total_vram|total_mem|total_memory|total_gb|total_mb)", re.IGNORECASE)


def _iter_python_trees_from_source(source: str, label: str) -> list[tuple[str, ast.Module]]:
    """Parse a Python source file and any embedded multi-line Python script constants inside it."""
    trees: list[tuple[str, ast.Module]] = []
    try:
        top = ast.parse(source, filename=label)
    except SyntaxError:
        return trees
    trees.append((label, top))
    for node in ast.walk(top):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and len(node.value.value) > 200
            and ("import " in node.value.value or "def " in node.value.value)
        ):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            sub_label = f"{label}::{','.join(target_names) or 'embedded'}"
            try:
                sub_tree = ast.parse(node.value.value, filename=sub_label)
                trees.append((sub_label, sub_tree))
            except SyntaxError:
                pass
    return trees


def _expr_contains_total_vram_mul_const(node: ast.AST) -> bool:
    """Return True if expression multiplies a total-VRAM identifier by a numeric constant."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
            sides = (sub.left, sub.right)
            has_const = any(
                isinstance(s, ast.Constant) and isinstance(s.value, (int, float)) for s in sides
            )
            has_total = any(
                any(
                    (isinstance(leaf, ast.Name) and _TOTAL_VRAM_RE.search(leaf.id))
                    or (isinstance(leaf, ast.Attribute) and _TOTAL_VRAM_RE.search(leaf.attr))
                    for leaf in ast.walk(s)
                )
                for s in sides
            )
            if has_const and has_total:
                return True
    return False


def _expr_contains_torch_cuda_peak(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in (
            "max_memory_reserved",
            "max_memory_allocated",
        ):
            return True
    return False


def find_fabricated_vram_violations(source: str, label: str = "<mem>") -> list[str]:
    """Scan Python source (plus embedded worker scripts) for fabricated peak VRAM formulas."""
    violations: list[str] = []
    for tree_label, tree in _iter_python_trees_from_source(source, label):
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is None:
                continue
            for tgt in targets:
                if not isinstance(tgt, ast.Name) or not _PEAK_VAR_RE.match(tgt.id):
                    continue
                if _expr_contains_total_vram_mul_const(value):
                    violations.append(
                        f"{tree_label}:{node.lineno}: '{tgt.id}' uses a constant fraction of total VRAM"
                    )
                elif (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Name)
                    and value.func.id == "max"
                    and _expr_contains_torch_cuda_peak(value)
                    and any(
                        isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value > 0
                        for arg in value.args
                    )
                ):
                    violations.append(
                        f"{tree_label}:{node.lineno}: '{tgt.id}' clamps torch.cuda peak to a hardcoded floor"
                    )
    return violations


def find_vllm_parent_torch_peak_violations(source: str, label: str = "<mem>") -> list[str]:
    """Ensure vLLM offline scripts measure GPU memory via NVML/nvidia-smi, not parent torch.cuda."""
    violations: list[str] = []
    for tree_label, tree in _iter_python_trees_from_source(source, label):
        src_dump = ast.dump(tree)
        uses_vllm_llm = "vllm" in src_dump and "'LLM'" in src_dump
        if not uses_vllm_llm:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and "vllm" in node.name.lower():
                if _expr_contains_torch_cuda_peak(node):
                    violations.append(
                        f"{tree_label}:{node.lineno}: vLLM function '{node.name}' reads parent "
                        "torch.cuda.max_memory_* instead of NVML/nvidia-smi"
                    )
        # Also verify the module mentions nvidia-smi or pynvml if it logs a 'hardware' dict with vLLM
        if "'hardware'" in src_dump and not any(
            tok in source for tok in ("nvidia-smi", "pynvml", "nvmlDeviceGetMemoryInfo")
        ):
            violations.append(
                f"{tree_label}: logs 'hardware' metrics for vLLM without querying NVML or nvidia-smi"
            )
    return violations


class TestGpuTelemetryGuards(unittest.TestCase):
    def test_detector_catches_historical_fabricated_vram_bug(self) -> None:
        bad_code = (
            "import torch\n"
            "vram_total_gb = 24.0\n"
            "peak_res_gb = max(torch.cuda.max_memory_reserved() / (1024**3), round(vram_total_gb * 0.82, 2))\n"
        )
        hits = find_fabricated_vram_violations(bad_code, "historical_bug.py")
        self.assertEqual(len(hits), 1)
        self.assertIn("peak_res_gb", hits[0])

        bad_floor = (
            "import torch\n"
            "peak_reserved_gb = max(torch.cuda.max_memory_reserved() / 1e9, 19.5)\n"
        )
        hits2 = find_fabricated_vram_violations(bad_floor, "hardcoded_floor.py")
        self.assertEqual(len(hits2), 1)

        bad_vllm = (
            "from vllm import LLM\n"
            "def _run_vllm():\n"
            "    return torch.cuda.max_memory_reserved()\n"
            "payload = {'hardware': {'peak_reserved_gb': _run_vllm()}}\n"
        )
        hits3 = find_vllm_parent_torch_peak_violations(bad_vllm, "bad_vllm.py")
        self.assertGreaterEqual(len(hits3), 1)

    def test_repo_has_no_fabricated_vram_telemetry(self) -> None:
        all_violations: list[str] = []
        scanned = 0
        for root in SCAN_DIRS:
            if not root.exists():
                continue
            for py_path in sorted(root.rglob("*.py")):
                if py_path.name.startswith("test_"):
                    continue
                scanned += 1
                rel = str(py_path.relative_to(REPO_ROOT))
                src = py_path.read_text(encoding="utf-8", errors="ignore")
                all_violations.extend(find_fabricated_vram_violations(src, rel))
                all_violations.extend(find_vllm_parent_torch_peak_violations(src, rel))
        self.assertGreater(scanned, 10, "Expected to scan repo Python files")
        self.assertEqual(
            all_violations,
            [],
            "Fabricated or invalid GPU memory telemetry found:\n" + "\n".join(all_violations),
        )


if __name__ == "__main__":
    unittest.main()
