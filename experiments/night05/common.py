"""Shared constants, seed bands, atomic I/O, hashing, family clustering, lock, and ledger for Night05."""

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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
R1_DIR = PROJECT_ROOT / "outputs" / "night01" / "20261224T170000Z"
R2_DIR = PROJECT_ROOT / "outputs" / "night02" / "20261225T065000Z"
R3_DIR = PROJECT_ROOT / "outputs" / "night03" / "20261226T004500Z"
R4_DIR = PROJECT_ROOT / "outputs" / "night04" / "20261226T133000Z"
NIGHT05_OUT_BASE = PROJECT_ROOT / "outputs" / "night05"

GAMMA_BY_MODEL: Dict[str, float] = {"sd14": 2.0, "sd20": 0.1}
SPLIT_SALT_NEG = "night05-neg-v1"
SPLIT_SALT_POS = "night05-pos-v1"
SPLIT_SALT_EXT = "night05-ext-v1"
STAT_SEED_ROOT = 20261229

SEED_BANDS: Dict[str, int] = {
    "smoke": 500000,
    "dev_extra": 510000,
    "cal": 520000,
    "main_confirm": 530000,
    "ext_test": 540000,
    "dyn_confirm": 550000,
    "ext_cards": 560000,
}

QUANT_PYTHON = Path("/home/user/miniconda3/envs/quant/bin/python")
INFER_PYTHON = Path("/home/user/miniconda3/envs/diffusion-sampler/bin/python")

# External domain display names (never expose C_flickr30k in charts/tables)
DOMAIN_DISPLAY = {
    "G": "Gustavosta",
    "D": "DiffusionDB",
    "COCO": "COCO",
    "C_flickr30k": "COCO",
    "old_nmem": "Old-COCO-nmem",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_batch_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def block_seeds(band: str, block: int, n_cols: int) -> List[int]:
    if band not in SEED_BANDS:
        raise ValueError(f"Unknown seed band: {band}")
    if block < 0 or n_cols <= 0 or n_cols > 100:
        raise ValueError(f"Invalid block={block} or n_cols={n_cols} (must have 0 < n_cols <= 100)")
    base = SEED_BANDS[band]
    return [base + 100 * block + col for col in range(n_cols)]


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
    """Deterministic per-column float32 byte SHA-256 prefix (24 hex chars) matching R2-R4."""
    arr = np.ascontiguousarray(x_t, dtype=np.float32)
    return [hashlib.sha256(arr[i].tobytes()).hexdigest()[:24] for i in range(arr.shape[0])]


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
            raise ValueError(f"Non-finite float encountered in strict JSON output: {v}")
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
    def _reject_const(c: str):
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_const)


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


# ---- Text normalization & family clustering (Union-Find) ----

_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


def normalize_for_dedup(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower().strip()
    s = _WS_RE.sub(" ", s)
    return s


def word_shingles(text: str, k: int = 3) -> Set[str]:
    norm = _NON_ALNUM_RE.sub(" ", normalize_for_dedup(text))
    toks = [t for t in norm.split() if t]
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def build_shingle_index(texts: Sequence[str], k: int = 3) -> Tuple[Dict[str, List[int]], List[Set[str]]]:
    inv: Dict[str, List[int]] = {}
    sh_list: List[Set[str]] = []
    for idx, txt in enumerate(texts):
        sh = word_shingles(txt, k=k)
        sh_list.append(sh)
        for g in sh:
            inv.setdefault(g, []).append(idx)
    return inv, sh_list


def is_near_duplicate_against_index(
    text: str,
    inv: Dict[str, List[int]],
    sh_list: Sequence[Set[str]],
    threshold: float = 0.85,
    k: int = 3,
) -> bool:
    sh = word_shingles(text, k=k)
    if not sh:
        return False
    counts: Dict[int, int] = {}
    for g in sh:
        for idx in inv.get(g, ()):
            counts[idx] = counts.get(idx, 0) + 1
    n_q = len(sh)
    for idx, inter in counts.items():
        union = n_q + len(sh_list[idx]) - inter
        if union > 0 and (inter / union) >= threshold:
            return True
    return False


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_prompt_families(
    texts: Sequence[str],
    tok14_sigs: Optional[Sequence[str]] = None,
    tok20_sigs: Optional[Sequence[str]] = None,
    jaccard_th: float = 0.85,
) -> List[int]:
    """Cluster prompts into families by NFKC+ws norm, effective token IDs (both models), and Jaccard>=0.85."""
    n = len(texts)
    uf = UnionFind(n)

    # 1. Exact normalized text
    by_norm: Dict[str, int] = {}
    for i, t in enumerate(texts):
        nm = normalize_for_dedup(t)
        if nm in by_norm:
            uf.union(by_norm[nm], i)
        else:
            by_norm[nm] = i

    # 2. Effective token signatures (SD14 and SD20)
    for sigs in (tok14_sigs, tok20_sigs):
        if sigs is None:
            continue
        by_sig: Dict[str, int] = {}
        for i, s in enumerate(sigs):
            if s in by_sig:
                uf.union(by_sig[s], i)
            else:
                by_sig[s] = i

    # 3. Near-duplicate word 3-gram Jaccard >= threshold
    inv, sh_list = build_shingle_index(texts, k=3)
    for i, sh in enumerate(sh_list):
        if not sh:
            continue
        counts: Dict[int, int] = {}
        for g in sh:
            for j in inv.get(g, ()):
                if j > i:
                    counts[j] = counts.get(j, 0) + 1
        n_i = len(sh)
        for j, inter in counts.items():
            union = n_i + len(sh_list[j]) - inter
            if union > 0 and (inter / union) >= jaccard_th:
                uf.union(i, j)

    # Relabel compactly 0..F-1
    roots = [uf.find(i) for i in range(n)]
    remap: Dict[int, int] = {}
    out: List[int] = []
    for r in roots:
        if r not in remap:
            remap[r] = len(remap)
        out.append(remap[r])
    return out


class ProcessLock:
    """File-based single-GPU process lock with stale-PID recovery."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.acquired = False

    def __enter__(self) -> "ProcessLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                old = strict_load_json(self.lock_path)
                old_pid = int(old.get("pid", -1))
                if old_pid > 0 and old_pid != os.getpid():
                    try:
                        os.kill(old_pid, 0)
                        raise RuntimeError(f"Another Night05 process (pid={old_pid}) holds {self.lock_path}")
                    except OSError:
                        pass  # Stale lock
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
                cur = strict_load_json(self.lock_path)
                if int(cur.get("pid", -1)) == os.getpid():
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
        payload: Dict[str, Any] = {
            "utc": utc_now_iso(),
            "pid": os.getpid(),
            "phase": phase,
            "detail": detail,
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.path, payload)
