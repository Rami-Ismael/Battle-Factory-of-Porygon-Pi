#!/usr/bin/env python3
"""Check AGENTS.md, CLAUDE.md stubs, and skills layout across the repository.

Enforces four structural rules:
  1. Every AGENTS.md has a sibling 1-line CLAUDE.md containing `@AGENTS.md`
     (and no orphan or duplicated CLAUDE.md exists).
  2. Every skill lives canonically in a real directory under
     `.agents/skills/<name>/SKILL.md` with valid YAML frontmatter (`name`
     matching directory, non-empty `description`) and a relative symlink
     `.claude/skills/<name> -> ../../.agents/skills/<name>`.
  3. Line budgets: AGENTS.md < 200 lines, SKILL.md < 500 lines.
  4. Relative Markdown links (resolved from the document's folder) and explicit
     repo-prefixed code paths inside AGENTS.md and SKILL.md resolve to existing
     files or folders.

Run from anywhere:
    python3 tools/check_agent_files.py [--root PATH]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib fallback when PyYAML is absent
    yaml = None

MAX_AGENTS_LINES = 200
MAX_SKILL_LINES = 500
STUB_TEXT = "@AGENTS.md"
SKIP_DIRS = {".git", ".venv", "node_modules", "verify-evidence", ".scratch", "target", "__pycache__"}
REPO_PATH_PREFIXES = (
    "code/",
    "blog/",
    "notes/",
    "tools/",
    "artifacts/",
    "brand/",
    "plans/",
    "tests/",
    ".agents/",
    ".claude/",
)
# Mirrored from the Obsidian vault root, where `.agents/skills/...` was written relative to the vault root.
MIRRORED_ROOT_LINK_DOCS = {"notes/AGENTS.md"}
URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
LINE_OR_TEST_SUFFIX_RE = re.compile(r"(?:::[^\s]+|:\d+(?:-\d+)?)$")
TEMPLATE_CHARS = set(" <>*{}$|")


def _iter_instruction_files(root: Path) -> tuple[list[Path], list[Path]]:
    agents_files: list[Path] = []
    claude_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        here = Path(dirpath)
        if "AGENTS.md" in filenames:
            agents_files.append(here / "AGENTS.md")
        if "CLAUDE.md" in filenames:
            claude_files.append(here / "CLAUDE.md")
    return agents_files, claude_files


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _parse_frontmatter(text: str) -> tuple[dict | None, str | None]:
    """Return (data, error) for YAML frontmatter delimited by `---` lines."""
    lines = text.splitlines()
    if not lines or lines[0].rstrip() != "---":
        return None, "missing YAML frontmatter (must start with `---`)"
    end_idx = next((idx for idx, line in enumerate(lines[1:], start=1) if line.rstrip() == "---"), None)
    if end_idx is None:
        return None, "unclosed YAML frontmatter (missing closing `---`)"
    block = "\n".join(lines[1:end_idx])
    if yaml is not None:
        try:
            parsed = yaml.safe_load(block)
        except yaml.YAMLError as err:
            return None, f"invalid YAML frontmatter ({getattr(err, 'problem', None) or err})"
        if not isinstance(parsed, dict):
            return None, "YAML frontmatter must be a key/value mapping"
        return parsed, None
    return _parse_frontmatter_fallback(lines[1:end_idx])


def _parse_frontmatter_fallback(block_lines: list[str]) -> tuple[dict | None, str | None]:
    data: dict[str, str] = {}
    for raw in block_lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", stripped)
        if not match:
            return None, f"invalid frontmatter line: {stripped!r}"
        key, value = match.group(1), match.group(2).strip()
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]
        elif ": " in value:
            return None, f"frontmatter `{key}` contains an unquoted colon; wrap it in quotes"
        data[key] = value
    return data, None


def check_instruction_files(root: Path, agents_files: list[Path], claude_files: list[Path]) -> list[str]:
    errors: list[str] = []
    agents_dirs = {p.parent for p in agents_files}
    claude_dirs = {p.parent for p in claude_files}

    for agents_path in agents_files:
        rel = _rel(agents_path, root)
        lines = agents_path.read_text(encoding="utf-8").splitlines()
        if len(lines) >= MAX_AGENTS_LINES:
            errors.append(
                f"{rel}: {len(lines)} lines (must be < {MAX_AGENTS_LINES}); split area-specific rules into a domain guide"
            )
        if agents_path.parent not in claude_dirs:
            stub_rel = _rel(agents_path.parent / "CLAUDE.md", root)
            errors.append(
                f"{rel}: missing sibling {stub_rel} stub; Fix: printf '@AGENTS.md\\n' > {stub_rel}"
            )

    for claude_path in claude_files:
        rel = _rel(claude_path, root)
        raw_text = claude_path.read_text(encoding="utf-8")
        if claude_path.parent not in agents_dirs:
            agents_rel = _rel(claude_path.parent / "AGENTS.md", root)
            errors.append(
                f"{rel}: orphan CLAUDE.md with no sibling {agents_rel}; move rules to {agents_rel} and keep `{STUB_TEXT}` here"
            )
        elif raw_text.strip() != STUB_TEXT:
            errors.append(
                f"{rel}: must contain only `{STUB_TEXT}` (found {len(raw_text.splitlines())} lines); keep all prose in AGENTS.md"
            )

    return errors


def _check_skill_md(skill_md: Path, expected_name: str, root: Path) -> list[str]:
    rel_md = _rel(skill_md, root)
    if not skill_md.is_file():
        return [f"{_rel(skill_md.parent, root)}: missing SKILL.md"]
    errors: list[str] = []
    text = skill_md.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) >= MAX_SKILL_LINES:
        errors.append(
            f"{rel_md}: {len(lines)} lines (must be < {MAX_SKILL_LINES}); move detail into linked files"
        )
    meta, fm_err = _parse_frontmatter(text)
    if fm_err:
        errors.append(f"{rel_md}: {fm_err}")
    elif meta is not None:
        fm_name = meta.get("name")
        if fm_name != expected_name:
            errors.append(f"{rel_md}: frontmatter `name` ({fm_name!r}) must match directory name ({expected_name!r})")
        desc = meta.get("description")
        if not isinstance(desc, str) or not desc.strip():
            errors.append(f"{rel_md}: frontmatter `description` must be a non-empty string")
    return errors


def _check_claude_symlink(claude_skills_dir: Path, name: str, root: Path) -> list[str]:
    expected_target = f"../../.agents/skills/{name}"
    link_path = claude_skills_dir / name
    rel_link = _rel(link_path, root)
    if not link_path.exists() and not link_path.is_symlink():
        return [f"{rel_link}: missing Claude symlink; Fix: ln -s {expected_target} {rel_link}"]
    if not link_path.is_symlink():
        return [f"{rel_link}: must be a symlink to `{expected_target}`, not a real copy"]
    actual_target = os.readlink(link_path)
    if actual_target != expected_target:
        return [f"{rel_link}: symlink points to `{actual_target}` (expected `{expected_target}`)"]
    return []


def _check_extra_claude_entries(claude_skills_dir: Path, canonical_names: set[str], root: Path) -> list[str]:
    if not claude_skills_dir.is_dir():
        return []
    errors: list[str] = []
    for entry in sorted(claude_skills_dir.iterdir()):
        if entry.name.startswith(".") or entry.name in canonical_names:
            continue
        rel_entry = _rel(entry, root)
        if entry.is_symlink():
            errors.append(f"{rel_entry}: dangling or unbacked symlink (no .agents/skills/{entry.name}/)")
        else:
            errors.append(
                f"{rel_entry}: real directory in .claude/skills/; move to .agents/skills/{entry.name}/ and symlink here"
            )
    return errors


def check_skills(root: Path) -> tuple[list[str], list[Path]]:
    errors: list[str] = []
    skill_mds: list[Path] = []
    agents_skills_dir = root / ".agents" / "skills"
    claude_skills_dir = root / ".claude" / "skills"

    canonical_names: set[str] = set()
    if agents_skills_dir.is_dir():
        for entry in sorted(agents_skills_dir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_symlink():
                errors.append(f"{_rel(entry, root)}: canonical skill in .agents/skills/ must be a real directory, not a symlink")
                continue
            if not entry.is_dir():
                errors.append(f"{_rel(entry, root)}: unexpected non-directory entry inside .agents/skills/")
                continue
            name = entry.name
            canonical_names.add(name)
            skill_md = entry / "SKILL.md"
            errors.extend(_check_skill_md(skill_md, name, root))
            if skill_md.is_file():
                skill_mds.append(skill_md)
            errors.extend(_check_claude_symlink(claude_skills_dir, name, root))

    errors.extend(_check_extra_claude_entries(claude_skills_dir, canonical_names, root))
    return errors, skill_mds


def _extract_link_target(raw_target: str) -> str:
    """Extract the path portion from a Markdown link target, stripping optional titles."""
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")]
    else:
        # Strip optional title like `path/to/file.md "title"` or `'title'`.
        target = re.split(r'\s+["\']', target, maxsplit=1)[0].strip()
    target = target.split("#", 1)[0].split("?", 1)[0]
    return unquote(target)


def _check_line_links(root: Path, doc_path: Path, rel: str, lineno: int, line: str, allow_root_fallback: bool) -> list[str]:
    errors: list[str] = []
    for match in CODE_SPAN_RE.finditer(line):
        token = match.group(1).strip()
        if any(ch in token for ch in TEMPLATE_CHARS) or not token.startswith(REPO_PATH_PREFIXES):
            continue
        cleaned = LINE_OR_TEST_SUFFIX_RE.sub("", token).rstrip("/")
        if not (root / cleaned).exists():
            errors.append(f"{rel}:{lineno}: broken repo path `{token}`")

    line_without_code = CODE_SPAN_RE.sub("", line)
    for match in MD_LINK_RE.finditer(line_without_code):
        href = _extract_link_target(match.group(1))
        if not href or URI_SCHEME_RE.match(href) or any(ch in href for ch in TEMPLATE_CHARS):
            continue
        if href.startswith("/"):
            errors.append(f"{rel}:{lineno}: absolute Markdown link `{href}` is not portable")
            continue
        exists = (doc_path.parent / href).exists() or (allow_root_fallback and (root / href).exists())
        if not exists:
            errors.append(f"{rel}:{lineno}: broken Markdown link `{href}`")
    return errors


def _check_doc_links(root: Path, doc_path: Path) -> list[str]:
    errors: list[str] = []
    rel = _rel(doc_path, root)
    allow_root_fallback = rel in MIRRORED_ROOT_LINK_DOCS
    fence_marker: tuple[str, int] | None = None

    for lineno, line in enumerate(doc_path.read_text(encoding="utf-8").splitlines(), start=1):
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_marker is None:
                fence_marker = (marker[0], len(marker))
            elif marker[0] == fence_marker[0] and len(marker) >= fence_marker[1]:
                fence_marker = None
            continue
        if fence_marker is not None:
            continue
        errors.extend(_check_line_links(root, doc_path, rel, lineno, line, allow_root_fallback))
    return errors


def check_repo(root: Path) -> tuple[list[str], int, int]:
    if not root.is_dir():
        return [f"{root}: root directory does not exist"], 0, 0
    agents_files, claude_files = _iter_instruction_files(root)
    inst_errors = check_instruction_files(root, agents_files, claude_files)
    skill_errors, skill_mds = check_skills(root)
    if not agents_files and not claude_files and not skill_mds and not skill_errors:
        return [f"{root}: no AGENTS.md, CLAUDE.md, or skills found (wrong --root?)"], 0, 0
    link_errors: list[str] = []
    for doc_path in agents_files + skill_mds:
        link_errors.extend(_check_doc_links(root, doc_path))
    return inst_errors + skill_errors + link_errors, len(agents_files), len(skill_mds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root to check (defaults to this script's repo)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    errors, agents_count, skills_count = check_repo(root)
    if errors:
        for err in errors:
            print(f"FAIL  {err}")
        print(f"Found {len(errors)} agent-file issue(s).")
        return 1
    print(f"OK  {agents_count} AGENTS.md/CLAUDE.md pairs (< {MAX_AGENTS_LINES} lines) and {skills_count} symlinked skills (< {MAX_SKILL_LINES} lines).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
