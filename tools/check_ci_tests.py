#!/usr/bin/env python3
"""Ensure every code/scripts/test_*.py is explicitly registered in ci_tests.txt or local_only_tests.txt."""
from __future__ import annotations

import sys
from pathlib import Path


def _read_manifest(path: Path) -> tuple[list[str], list[str]]:
    """Return (entries, duplicate_entries) from a newline-delimited test manifest."""
    entries: list[str] = []
    seen: set[str] = set()
    dupes: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line in seen:
            dupes.append(line)
        else:
            seen.add(line)
            entries.append(line)
    return entries, dupes


def check_ci_tests(repo_root: Path) -> list[str]:
    """Return a list of error strings (empty if every test file is cleanly accounted for)."""
    scripts_dir = repo_root / "code" / "scripts"
    ci_path = scripts_dir / "ci_tests.txt"
    local_path = scripts_dir / "local_only_tests.txt"
    errors: list[str] = []

    if not ci_path.is_file():
        return [f"Missing manifest: {ci_path}"]
    if not local_path.is_file():
        return [f"Missing manifest: {local_path}"]

    ci_entries, ci_dupes = _read_manifest(ci_path)
    local_entries, local_dupes = _read_manifest(local_path)
    ci_set = set(ci_entries)
    local_set = set(local_entries)

    for dup in ci_dupes:
        errors.append(f"Duplicate entry in ci_tests.txt: {dup}")
    for dup in local_dupes:
        errors.append(f"Duplicate entry in local_only_tests.txt: {dup}")

    for name in sorted(ci_set & local_set):
        errors.append(f"Listed in both ci_tests.txt and local_only_tests.txt: {name}")

    on_disk = {p.name for p in scripts_dir.glob("test_*.py")}
    for name in sorted((ci_set | local_set) - on_disk):
        errors.append(f"Listed in manifest but file does not exist under code/scripts/: {name}")

    for name in sorted(on_disk - (ci_set | local_set)):
        errors.append(
            f"Unregistered test file: code/scripts/{name} — add it to code/scripts/ci_tests.txt "
            "(if it runs offline in CI) or code/scripts/local_only_tests.txt (if it requires laptop data)"
        )
    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    errors = check_ci_tests(repo_root)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
