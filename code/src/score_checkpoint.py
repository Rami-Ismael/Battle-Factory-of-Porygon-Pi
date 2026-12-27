"""Shared checkpoint fingerprinting and validation for 2D next-species score matrices.

Prevents silent score-matrix corruption across evaluation scripts:
  - Always includes `prompts_key`, `model`, `separator`, and `quantization` in the key.
  - Writes `.npz` files atomically via a PID-scoped binary file handle + `os.replace`.
  - Rejects reserved metadata key collisions, non-2D/zero-width arrays, non-finite values,
    and incomplete matrices before reporting.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_METADATA_KEYS = frozenset({
    "key",
    "prompts_key",
    "model",
    "separator",
    "quantization",
    "metadata_json",
})
_RESERVED_SCORE_KEYS = _METADATA_KEYS | frozenset({"file", "allow_pickle"})


def _normalize_quantization(quantization: str | None) -> str | None:
    if quantization is None:
        return None
    cleaned = str(quantization).strip()
    if cleaned.lower() in ("", "none"):
        return None
    return cleaned


def checkpoint_fingerprint(
    *,
    prompts_key: str,
    model: str,
    separator: bool,
    quantization: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Return a deterministic SHA-256 hex digest covering every scoring-affecting parameter."""
    payload: dict[str, Any] = {
        "prompts_key": str(prompts_key),
        "model": str(model),
        "separator": bool(separator),
        "quantization": _normalize_quantization(quantization),
    }
    if extra:
        payload["extra"] = {str(k): extra[k] for k in sorted(extra)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_score_checkpoint(
    path: Path,
    scores: Mapping[str, np.ndarray],
    *,
    fingerprint: str | None = None,
    prompts_key: str,
    model: str,
    separator: bool,
    quantization: str | None = None,
    extra: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Atomically write 2D float32 score arrays and provenance metadata to an `.npz` checkpoint.

    Returns the verified checkpoint fingerprint stored in the archive.
    """
    if not scores:
        raise ValueError("scores must contain at least one score matrix")
    colliding = sorted(set(scores) & _RESERVED_SCORE_KEYS)
    if colliding:
        raise ValueError(f"Score array names collide with reserved keys: {colliding}")

    norm_quant = _normalize_quantization(quantization)
    computed_fp = checkpoint_fingerprint(
        prompts_key=prompts_key,
        model=model,
        separator=separator,
        quantization=norm_quant,
        extra=extra,
    )
    if fingerprint is not None and str(fingerprint) != computed_fp:
        raise ValueError(
            f"Provided fingerprint {str(fingerprint)[:12]}... does not match provenance "
            f"fingerprint {computed_fp[:12]}..."
        )

    arrays: dict[str, Any] = {}
    for name, arr in scores.items():
        mat = np.asarray(arr, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] == 0:
            raise ValueError(f"Score array {name!r} must be 2D with positive column count, got shape {mat.shape}")
        if not np.all(np.isfinite(mat)):
            raise ValueError(f"Score array {name!r} contains non-finite values")
        arrays[name] = mat
    arrays.update(
        key=computed_fp,
        prompts_key=str(prompts_key),
        model=str(model),
        separator=bool(separator),
        quantization="" if norm_quant is None else norm_quant,
    )
    if metadata:
        arrays["metadata_json"] = json.dumps(dict(metadata), sort_keys=True, ensure_ascii=False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return computed_fp


def load_score_checkpoint(
    path: Path,
    *,
    expected_fingerprint: str,
    expected_shapes: Mapping[str, tuple[int, int]] | None = None,
    require_complete: bool = False,
) -> dict[str, np.ndarray]:
    """Load and validate a 2D score-matrix `.npz` checkpoint.

    Raises `ValueError` on fingerprint mismatch, missing `expected_shapes` when
    `require_complete=True`, missing arrays, non-2D/zero-width shapes, incomplete
    row counts, or non-finite values.
    """
    if require_complete and not expected_shapes:
        raise ValueError("expected_shapes must be non-empty when require_complete=True")
    path = Path(path)
    if not path.exists():
        if require_complete:
            raise FileNotFoundError(f"Missing required score checkpoint: {path}")
        return {}
    with np.load(path) as data:
        if "key" not in data:
            raise ValueError(f"{path} is missing checkpoint fingerprint 'key'")
        got_key = str(data["key"].item() if data["key"].ndim == 0 else data["key"])
        if got_key != expected_fingerprint:
            raise ValueError(
                f"{path} fingerprint mismatch: got {got_key[:12]}..., expected {expected_fingerprint[:12]}..."
            )
        names = (
            list(expected_shapes)
            if expected_shapes is not None
            else [k for k in data.files if k not in _METADATA_KEYS]
        )
        loaded: dict[str, np.ndarray] = {}
        for name in names:
            if name not in data:
                if require_complete:
                    raise ValueError(f"{path} is missing required score matrix {name!r}")
                continue
            arr = np.asarray(data[name], dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] == 0:
                raise ValueError(f"{path} array {name!r} must be 2D with positive column count, got shape {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{path} array {name!r} contains non-finite values")
            if expected_shapes is not None:
                want_rows, want_cols = expected_shapes[name]
                if want_rows <= 0 or want_cols <= 0:
                    raise ValueError(f"expected_shapes[{name!r}] must have positive dimensions, got {(want_rows, want_cols)}")
                if arr.shape[1] != want_cols:
                    raise ValueError(
                        f"{path} array {name!r} has shape {arr.shape}, expected (*, {want_cols})"
                    )
                if require_complete and arr.shape[0] != want_rows:
                    raise ValueError(
                        f"{path} array {name!r} is incomplete: {arr.shape[0]} rows, expected {want_rows}"
                    )
                if arr.shape[0] > want_rows:
                    raise ValueError(
                        f"{path} array {name!r} has {arr.shape[0]} rows, exceeding expected {want_rows}"
                    )
            loaded[name] = arr
    return loaded
