"""Shared constants, seed bands, atomic I/O, hashing, perceptual dHash, process lock, and ledger for Night06."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
R2_DIR = PROJECT_ROOT / "outputs" / "night02" / "20261225T065000Z"
R4_DIR = PROJECT_ROOT / "outputs" / "night04" / "20261226T133000Z"
R5_DIR = PROJECT_ROOT / "outputs" / "night05" / "20261227T104500Z"
NIGHT06_OUT_BASE = PROJECT_ROOT / "outputs" / "night06"

SSCD_WEIGHTS = PROJECT_ROOT / "weights" / "eval" / "sscd_disc_mixup.torchscript.pt"
CLIP_DIR = PROJECT_ROOT / "weights" / "clip-vit-large-patch14"
QUANT_PYTHON = Path("/home/user/miniconda3/envs/quant/bin/python")
INFER_PYTHON = Path("/home/user/miniconda3/envs/diffusion-sampler/bin/python")

GAMMA_BY_MODEL: Dict[str, float] = {"sd14": 2.0, "sd20": 0.1}
STAT_SEED_ROOT = 20261230

# Seed bands (§9 I1)
SEED_BANDS: Dict[str, int] = {
    "detect": 610000,         # 610000 + 100*b + j
    "cal": 620000,            # 620000 + 100*b + j
    "match_pilot": 630000,    # 630000 + 100*b + j
    "gen_main": 640000,       # 640000 + 10*u + s (u=0..999, s=0..7)
    "gen_pilot": 650000,      # 650000 + 10*u + s
    "gen_extra": 660000,      # 660000 + 10*u + s
    "gen_open": 670000,       # 670000 + 10*u + s
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_batch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def detect_block_seeds(band: str, block: int, n_cols: int = 4) -> List[int]:
    if band not in ("detect", "cal", "match_pilot"):
        raise ValueError(f"Invalid detect band: {band}")
    if block < 0 or n_cols <= 0 or n_cols > 100:
        raise ValueError(f"Invalid block={block}, n_cols={n_cols}")
    base = SEED_BANDS[band]
    return [base + 100 * block + j for j in range(n_cols)]


def gen_unit_seeds(band: str, unit_u: int, n_seeds: int) -> List[int]:
    if band not in ("gen_main", "gen_pilot", "gen_extra", "gen_open"):
        raise ValueError(f"Invalid gen band: {band}")
    if not (0 <= unit_u < 1000) or not (0 < n_seeds <= 10):
        raise ValueError(f"Invalid unit_u={unit_u}, n_seeds={n_seeds}")
    base = SEED_BANDS[band]
    return [base + 10 * unit_u + s for s in range(n_seeds)]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def anon_id(prefix: str, text: str, length: int = 12) -> str:
    return f"{prefix}_{sha256_text(text)[:length]}"


def derive_rng(name: str, root: int = STAT_SEED_ROOT) -> Tuple[np.random.Generator, int]:
    digest = hashlib.sha256(f"{root}:{name}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int), seed_int


def tensor_col_hashes_np(x_t: np.ndarray) -> List[str]:
    arr = np.ascontiguousarray(x_t, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, ...]
    return [hashlib.sha256(arr[i].tobytes()).hexdigest()[:24] for i in range(arr.shape[0])]


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """64-bit difference perceptual hash for image cluster deduplication."""
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            raise ValueError(f"Non-finite float in strict JSON: {v}")
        return v
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Any) -> str:
    clean = _json_sanitize(payload)
    raw = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, raw)
    return sha256_text(raw)


def strict_load_json(path: Path) -> Any:
    def _reject(c: str):
        raise ValueError(f"Invalid JSON constant {c!r} in {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject)


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_sanitize(record), ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)


_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower().strip()
    return _WS_RE.sub(" ", s)


class ProcessLock:
    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.acquired = False

    def __enter__(self) -> "ProcessLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                old_pid = int(strict_load_json(self.lock_path).get("pid", -1))
                if old_pid > 0 and old_pid != os.getpid():
                    try:
                        os.kill(old_pid, 0)
                        raise RuntimeError(f"Another Night06 process (pid={old_pid}) holds {self.lock_path}")
                    except OSError:
                        pass
            except RuntimeError:
                raise
            except Exception:
                pass
        atomic_write_json(self.lock_path, {"pid": os.getpid(), "utc": utc_now_iso()})
        self.acquired = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.acquired and self.lock_path.exists():
            try:
                if int(strict_load_json(self.lock_path).get("pid", -1)) == os.getpid():
                    self.lock_path.unlink(missing_ok=True)
            except Exception:
                pass
        self.acquired = False


class Heartbeat:
    def __init__(self, path: Path, interval_sec: float = 60.0) -> None:
        self.path = path
        self.interval_sec = interval_sec
        self._last = 0.0

    def beat(self, phase: str, detail: str, force: bool = False, extra: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        if not force and (now - self._last) < self.interval_sec:
            return
        self._last = now
        payload: Dict[str, Any] = {"utc": utc_now_iso(), "pid": os.getpid(), "phase": phase, "detail": detail}
        if extra:
            payload.update(extra)
        atomic_write_json(self.path, payload)
