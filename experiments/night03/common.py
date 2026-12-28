"""Common utilities for Night03: strict JSON, hashing, locks, heartbeats, RNG streams, prompt & split audits."""

from __future__ import annotations

import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(os.environ.get("ANISOTROPY_MEM_ROOT", Path(__file__).resolve().parent.parent.parent))
R1_DEFAULT_DIR = PROJECT_ROOT / "outputs" / "night01" / "20261224T170000Z"
R2_DEFAULT_DIR = PROJECT_ROOT / "outputs" / "night02" / "20261225T065000Z"

RNG_BASE_SEED = 20261227
SPLIT_SALT = "night03-v1"

GAMMA_BY_MODEL: Dict[str, float] = {
    "sd14": 2.0,
    "sd20": 0.1,
    "rv51": 1.0,  # Local repo convention per anisotropy_mem/config.py
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_batch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _reject_nonstandard_json(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def strict_load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard_json)


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Attempted to serialize non-finite float: {obj!r}")
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Attempted to serialize non-finite numpy float: {v!r}")
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_obj(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(x) for x in obj]
    return obj


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json_obj(data)
    text = json.dumps(clean, indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]], gzip_out: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    if gzip_out or str(path).endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
    else:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(path)


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json_obj(record)
    line = json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tensor_col_hashes_np(x_t_np: np.ndarray) -> List[str]:
    """Compute deterministic 24-char SHA-256 hex prefix for each column k in [K, C, H, W] FP32 array."""
    arr = np.ascontiguousarray(x_t_np, dtype=np.float32)
    return [hashlib.sha256(arr[k].tobytes()).hexdigest()[:24] for k in range(arr.shape[0])]


def derive_rng(stream_name: str, base_seed: int = RNG_BASE_SEED) -> Tuple[np.random.Generator, int]:
    """Derive a deterministic, independent named NumPy Generator from base_seed + stream_name."""
    digest = hashlib.sha256(f"{base_seed}:{stream_name}".encode("utf-8")).digest()
    sub_seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    return np.random.default_rng(sub_seed), sub_seed


def hash_directory_python_files(directory: Path) -> Dict[str, str]:
    """Compute SHA-256 for all .py, .json, .csv files under directory (relative paths)."""
    out: Dict[str, str] = {}
    if not directory.exists():
        return out
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".json", ".csv") and "__pycache__" not in p.parts:
            rel = p.relative_to(directory).as_posix()
            out[rel] = sha256_file(p)
    return out


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def free_disk_gib(path: Path) -> float:
    usage = shutil.disk_usage(path if path.exists() else path.parent)
    return float(usage.free) / (1024.0 ** 3)


class ExclusiveLock:
    """File-based exclusive lock for single-runner protection."""

    def __init__(self, lock_path: Path):
        self.lock_path = lock_path
        self._fp = None

    def __enter__(self) -> "ExclusiveLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.lock_path, "w", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._fp.close()
            self._fp = None
            raise RuntimeError(f"Another Night03 runner holds lock {self.lock_path}") from exc
        self._fp.write(f"pid={os.getpid()} started={utc_now_iso()}\n")
        self._fp.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fp is not None:
            try:
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            finally:
                self._fp.close()
                self._fp = None


class HeartbeatManager:
    """Atomic heartbeat updater (writes at most once per interval or on forced phase change)."""

    def __init__(self, path: Path, stage: str, deadline_epoch: float, disk_budget_gib: float, root_dir: Path):
        self.path = path
        self.stage = stage
        self.deadline_epoch = deadline_epoch
        self.disk_budget_gib = disk_budget_gib
        self.root_dir = root_dir
        self._last_write = 0.0

    def update(self, phase: str, task: str, status: str = "running", extra: Optional[Dict[str, Any]] = None, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_write) < 55.0:
            return
        self._last_write = now
        rem_min = max(0.0, (self.deadline_epoch - now) / 60.0)
        used_gib = dir_size_bytes(self.root_dir) / (1024.0 ** 3)
        free_gib = free_disk_gib(self.root_dir)
        payload: Dict[str, Any] = {
            "utc": utc_now_iso(),
            "pid": os.getpid(),
            "stage": self.stage,
            "phase": phase,
            "task": task,
            "status": status,
            "remaining_minutes": round(rem_min, 2),
            "used_disk_gib": round(used_gib, 4),
            "disk_budget_gib": round(self.disk_budget_gib, 2),
            "free_disk_gib": round(free_gib, 2),
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.path, payload)


def normalize_prompt_key(text: str) -> str:
    """Strip leading/trailing whitespace, preserving case (exact Night03 §5.1 rule)."""
    return text.strip()


def anon_prompt_key(text: str, salt: str = SPLIT_SALT) -> str:
    """Deterministic anonymous key for a prompt without exposing raw text."""
    return hashlib.sha256(f"{salt}:{normalize_prompt_key(text)}".encode("utf-8")).hexdigest()[:16]


def build_deterministic_5fold_assignment(
    texts: Sequence[str],
    sample_ids: Sequence[str],
    salt: str = SPLIT_SALT,
    n_folds: int = 5,
    extra_collision_keys: Optional[Sequence[str]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Assign each item deterministically to 0..n_folds-1 using salted SHA-256 of normalized text.

    Items with identical normalized text or identical extra_collision_keys (e.g. truncated token seq)
    are grouped into the same fold so no duplicate leaks across calibration and held-out test.
    """
    n = len(texts)
    assert len(sample_ids) == n
    norm_keys = [normalize_prompt_key(t) for t in texts]

    # Build equivalence classes (union-find by normalized text and optional collision key)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_norm: Dict[str, int] = {}
    dup_text_pairs = 0
    for i, nk in enumerate(norm_keys):
        if nk in seen_norm:
            union(seen_norm[nk], i)
            dup_text_pairs += 1
        else:
            seen_norm[nk] = i

    dup_tok_pairs = 0
    if extra_collision_keys is not None:
        assert len(extra_collision_keys) == n
        seen_tok: Dict[str, int] = {}
        for i, tk in enumerate(extra_collision_keys):
            if tk in seen_tok:
                if find(seen_tok[tk]) != find(i):
                    dup_tok_pairs += 1
                union(seen_tok[tk], i)
            else:
                seen_tok[tk] = i

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    # Sort groups deterministically by salted SHA-256 of canonical member's normalized text
    def group_sort_key(root_idx: int) -> Tuple[str, str]:
        h = hashlib.sha256(f"{salt}:{norm_keys[root_idx]}".encode("utf-8")).hexdigest()
        return (h, sample_ids[root_idx])

    ordered_groups = [groups[r] for r in sorted(groups.keys(), key=group_sort_key)]

    folds = [-1] * n
    fold_sizes = [0] * n_folds
    if dup_text_pairs == 0 and dup_tok_pairs == 0:
        # Exact contiguous blocks of equal (or ±1) size
        base_sz = n // n_folds
        rem = n % n_folds
        idx = 0
        for f in range(n_folds):
            sz = base_sz + (1 if f < rem else 0)
            for _ in range(sz):
                member = ordered_groups[idx][0]
                folds[member] = f
                fold_sizes[f] += 1
                idx += 1
    else:
        # Greedy smallest-fold assignment preserving group integrity
        for grp in ordered_groups:
            target_f = int(np.argmin(fold_sizes))
            for member in grp:
                folds[member] = target_f
            fold_sizes[target_f] += len(grp)

    assert all(f >= 0 for f in folds)
    meta = {
        "n_items": n,
        "n_folds": n_folds,
        "salt": salt,
        "dup_text_collisions": dup_text_pairs,
        "dup_token_collisions": dup_tok_pairs,
        "fold_sizes": fold_sizes,
        "n_groups": len(ordered_groups),
    }
    return folds, meta
