"""Common utilities for Night04: strict JSON, locks, heartbeats, RNG streams, text normalization, and near-dup clustering."""

from __future__ import annotations

import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(os.environ.get("ANISOTROPY_MEM_ROOT", Path(__file__).resolve().parent.parent.parent))
R1_DEFAULT_DIR = PROJECT_ROOT / "outputs" / "night01" / "20261224T170000Z"
R2_DEFAULT_DIR = PROJECT_ROOT / "outputs" / "night02" / "20261225T065000Z"
R3_DEFAULT_DIR = PROJECT_ROOT / "outputs" / "night03" / "20261226T004500Z"

RNG_BASE_SEED = 20261228
SPLIT_SALT = "night04-v1"

GAMMA_BY_MODEL: Dict[str, float] = {
    "sd14": 2.0,
    "sd20": 0.1,
}

# Pre-registered stage seed bases (seed = base + 100 * block + j, j in 0..15)
SEED_BASES: Dict[str, int] = {
    "smoke": 400000,
    "time_coarse": 410000,
    "time_screen": 420000,
    "gate_dev": 430000,
    "native_val": 440000,
    "ext_cal": 450000,
    "ext_val": 460000,
    "interaction_e": 470000,
    "autonomous_f": 480000,
}

CANDIDATE_TIMESTEPS: Tuple[int, ...] = (981, 961, 921, 881, 801, 701, 601, 501)


def block_seeds(stage_key: str, block: int, n_cols: int) -> List[int]:
    if stage_key not in SEED_BASES:
        raise ValueError(f"Unknown stage_key: {stage_key!r}")
    if not (0 <= n_cols <= 16):
        raise ValueError(f"n_cols must be in 0..16, got {n_cols}")
    base = SEED_BASES[stage_key]
    return [base + 100 * int(block) + j for j in range(n_cols)]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_batch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _reject_nonstandard_json(token: str) -> Any:
    raise ValueError(f"Forbidden non-standard JSON constant: {token!r}")


def strict_load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard_json)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float cannot be serialized to JSON: {obj!r}")
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite numpy float: {v!r}")
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    return obj


def atomic_write_json(path: Path, data: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(data), indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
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
    line = json.dumps(_sanitize_json(record), ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tensor_col_hashes_np(x_t_np: np.ndarray) -> List[str]:
    arr = np.ascontiguousarray(x_t_np, dtype=np.float32)
    return [hashlib.sha256(arr[k].tobytes()).hexdigest()[:24] for k in range(arr.shape[0])]


def derive_rng(stream_name: str, base_seed: int = RNG_BASE_SEED) -> Tuple[np.random.Generator, int]:
    digest = hashlib.sha256(f"{base_seed}:{stream_name}".encode("utf-8")).digest()
    sub_seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    return np.random.default_rng(sub_seed), sub_seed


def hash_directory_code(directory: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not directory.exists():
        return out
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".json", ".csv") and "__pycache__" not in p.parts:
            out[p.relative_to(directory).as_posix()] = sha256_file(p)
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


def normalize_for_dedup(text: str) -> str:
    """NFKC Unicode normalization, lowercase, collapse internal whitespace (Night04 §4 A2.2)."""
    s = unicodedata.normalize("NFKC", text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def anon_id(text: str, prefix: str = "p", salt: str = SPLIT_SALT) -> str:
    h = hashlib.sha256(f"{salt}:{text.strip()}".encode("utf-8")).hexdigest()[:14]
    return f"{prefix}_{h}"


def char_shingles(norm_text: str, k: int = 5) -> Set[str]:
    if len(norm_text) <= k:
        return {norm_text} if norm_text else set()
    return {norm_text[i:i + k] for i in range(len(norm_text) - k + 1)}


def shingle_jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return float(inter / (len(a) + len(b) - inter))


def is_near_duplicate_against_index(
    norm_text: str,
    inv_index: Dict[str, List[int]],
    ref_shingles: Sequence[Set[str]],
    threshold: float = 0.85,
    k: int = 5,
) -> bool:
    """Fast exact shingle-inverted-index near-duplicate check (Jaccard >= threshold)."""
    sh = char_shingles(norm_text, k=k)
    if not sh:
        return True
    # Sample up to 24 deterministic shingles for candidate retrieval
    probe_keys = sorted(sh)[::max(1, len(sh) // 24)][:24]
    cand_counts: Dict[int, int] = {}
    for sk in probe_keys:
        for ref_id in inv_index.get(sk, ()):
            cand_counts[ref_id] = cand_counts.get(ref_id, 0) + 1
    for ref_id in cand_counts:
        if shingle_jaccard(sh, ref_shingles[ref_id]) >= threshold:
            return True
    return False


def build_shingle_index(norm_texts: Sequence[str], k: int = 5) -> Tuple[Dict[str, List[int]], List[Set[str]]]:
    inv: Dict[str, List[int]] = {}
    all_sh: List[Set[str]] = []
    for idx, nt in enumerate(norm_texts):
        sh = char_shingles(nt, k=k)
        all_sh.append(sh)
        for sk in sh:
            inv.setdefault(sk, []).append(idx)
    return inv, all_sh


class ExclusiveLock:
    """Single-instance file lock."""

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
            raise RuntimeError(f"Another Night04 runner holds lock {self.lock_path}") from exc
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
    """Atomic 60-second heartbeat updater with cumulative stage resource tracking."""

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
