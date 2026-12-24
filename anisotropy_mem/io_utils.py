"""Atomic I/O, strict RFC-8259 JSON serialization, hashing, and artifact isolation helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def sha256_file(path: Path) -> str:
    """Return full 64-char SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_hash(payload: Any, length: int = 12) -> str:
    """Deterministic SHA-256 prefix of a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def assert_strict_json_compatible(obj: Any, path: str = "$") -> None:
    """Verify no NaN or Infinity float values exist before JSON serialization."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float ({obj!r}) at JSON path {path}; non-standard JSON is forbidden.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_strict_json_compatible(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_strict_json_compatible(v, f"{path}[{i}]")


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Atomically write strict standard JSON (`allow_nan=False`) via temp file + os.replace."""
    assert_strict_json_compatible(data)
    text = json.dumps(data, indent=indent, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Atomically write a PyTorch artifact via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ensure_non_overwriting_path(path: Path, allow_overwrite: bool = False) -> Path:
    """Refuse to silently overwrite an existing user-specified file/directory unless allowed."""
    if path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Target path already exists and overwriting is disabled by default: {path}. "
            f"Choose a new name/path or pass --allow_overwrite explicitly."
        )
    return path


def allocate_unique_dir(parent: Path, base_name: str) -> Path:
    """Allocate a non-existing subdirectory under `parent`, appending _2, _3, ... if needed."""
    parent.mkdir(parents=True, exist_ok=True)
    cand = parent / base_name
    if not cand.exists():
        cand.mkdir(parents=True, exist_ok=False)
        return cand
    idx = 2
    while True:
        cand = parent / f"{base_name}_{idx}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        idx += 1


def get_model_weight_identity(model_path_or_id: str) -> Dict[str, Any]:
    """Build a lightweight fingerprint for local diffusion weights or remote repo ID."""
    p = Path(model_path_or_id)
    if not p.exists():
        return {"source": model_path_or_id, "is_local": False, "config_sha256": None}
    h = hashlib.sha256()
    checked = []
    for rel in ("model_index.json", "unet/config.json", "scheduler/scheduler_config.json", "text_encoder/config.json"):
        fp = p / rel
        if fp.exists():
            h.update(rel.encode("utf-8"))
            h.update(fp.read_bytes())
            checked.append(rel)
    return {
        "source": str(p.resolve()),
        "is_local": True,
        "config_files": checked,
        "config_sha256": h.hexdigest()[:16] if checked else None,
    }
