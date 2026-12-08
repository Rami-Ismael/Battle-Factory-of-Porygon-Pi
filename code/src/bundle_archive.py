"""Deterministic `.tar.gz` bundle archive packaging and manifest verification."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

BundleEntry = tuple[Path, str]
MANIFEST_ARCNAME = 'repo/bundle_manifest.json'
EXCLUDED_PARTS = frozenset({'__pycache__', '.git', '.pytest_cache'})


def sha256_file(path: Path, *, block: int = 1 << 20) -> str:
    """Return the hex SHA-256 digest of a file, streamed in fixed-size blocks."""
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(block), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tar_filter(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """Exclude cache directories, bytecode, and `.bak` backups from bundle archives."""
    parts = Path(tarinfo.name).parts
    if any(part in EXCLUDED_PARTS for part in parts):
        return None
    if tarinfo.name.endswith('.pyc') or '.bak' in Path(tarinfo.name).name:
        return None
    return tarinfo


def missing_entries(entries: Sequence[BundleEntry]) -> list[str]:
    """Return string paths for any bundle source entries that do not exist on disk."""
    return [str(src) for src, _ in entries if not src.exists()]


def repo_git_commit(code_dir: Path) -> str | None:
    """Return the 12-char short git commit SHA for `code_dir`, or `None` on any error."""
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', '--short=12', 'HEAD'],
            cwd=str(code_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def bundle_manifest(
    entries: Sequence[BundleEntry],
    *,
    git_commit: str | None,
    hashed_prefix: str = 'repo/code/',
) -> dict[str, Any]:
    """Build a deterministic content manifest (`git_commit`, `bundle_sha256`, `files`)."""
    file_hashes: dict[str, str] = {}
    for src, arcname in sorted(entries, key=lambda pair: pair[1]):
        if arcname.startswith(hashed_prefix) and src.is_file():
            file_hashes[arcname] = sha256_file(src)
    digest_blob = json.dumps(file_hashes, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {
        'git_commit': git_commit,
        'bundle_sha256': hashlib.sha256(digest_blob).hexdigest(),
        'files': file_hashes,
    }


def write_bundle(
    entries: Sequence[BundleEntry],
    out_path: Path,
    *,
    manifest: Mapping[str, Any] | None = None,
    compresslevel: int = 6,
) -> Path:
    """Atomically write a `.tar.gz` bundle, optionally appending `repo/bundle_manifest.json` last."""
    missing = missing_entries(entries)
    if missing:
        raise FileNotFoundError(f'Missing bundle inputs: {missing}')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tar.gz.tmp')
    try:
        with tarfile.open(tmp, 'w:gz', compresslevel=compresslevel) as tf:
            for src, arcname in entries:
                tf.add(src, arcname=arcname, filter=tar_filter)
            if manifest is not None:
                manifest_bytes = (json.dumps(dict(manifest), indent=2) + '\n').encode('utf-8')
                info = tarfile.TarInfo(name=MANIFEST_ARCNAME)
                info.size = len(manifest_bytes)
                tf.addfile(info, io.BytesIO(manifest_bytes))
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def read_bundle_manifest(bundle_path: Path) -> dict[str, Any] | None:
    """Read `repo/bundle_manifest.json` from a local `.tar.gz` bundle, or return `None` if absent."""
    if not bundle_path.exists():
        return None
    try:
        with tarfile.open(bundle_path, 'r:gz') as tf:
            fh = tf.extractfile(MANIFEST_ARCNAME)
            if fh is None:
                return None
            raw = json.loads(fh.read().decode('utf-8'))
            return raw if isinstance(raw, dict) else None
    except Exception:
        return None
