"""Common utilities, SHA256 seed derivation (root=8082026), atomic I/O, and ledger management for Night08."""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
R4_ROOT = REPO_ROOT / "outputs" / "night04" / "20261226T133000Z"
R6_ROOT = REPO_ROOT / "outputs" / "night06" / "20261228T090000Z"
R7_ROOT = REPO_ROOT / "outputs" / "night07" / "20261228T141000Z"
WEIGHTS_DIR = REPO_ROOT / "weights"
SSCD_WEIGHTS = WEIGHTS_DIR / "eval" / "sscd_disc_mixup.torchscript.pt"
CLIP_DIR = WEIGHTS_DIR / "clip-vit-large-patch14"

ROOT_SEED = 8082026
GAMMA_BY_MODEL: Dict[str, float] = {"sd14": 2.0, "sd20": 0.1}
CATEGORIES: Tuple[str, ...] = ("landscape", "interior", "architecture", "still_life")
SSCD_VERSION = "sscd_disc_mixup_torchscript_membench288"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_bytes_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def derive_seed_record(
    purpose: str,
    pool: str = "na",
    scene: str = "na",
    prompt: str | int = "na",
    col: str | int = "na",
    root_seed: int = ROOT_SEED,
) -> Dict[str, Any]:
    key = f"{root_seed}/{purpose}/{pool}/{scene}/{prompt}/{col}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], byteorder="big", signed=False) % (1 << 63)
    return {"key": key, "seed": int(val), "sha256_16": digest.hex()[:16]}


def derive_seed(
    purpose: str,
    pool: str = "na",
    scene: str = "na",
    prompt: str | int = "na",
    col: str | int = "na",
    root_seed: int = ROOT_SEED,
) -> int:
    return int(derive_seed_record(purpose, pool, scene, prompt, col, root_seed)["seed"])


def seed32(s: int) -> int:
    return int(s % (1 << 32))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    is_gz = str(path).endswith(".gz")
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8", newline="")) if is_gz else (lambda p: open(p, "w", encoding="utf-8", newline=""))
    with opener(tmp) as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    is_gz = str(path).endswith(".gz")
    opener = (lambda p: gzip.open(p, "rt", encoding="utf-8", newline="")) if is_gz else (lambda p: open(p, "r", encoding="utf-8", newline=""))
    with opener(path) as f:
        return list(csv.DictReader(f))


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                out.append(json.loads(s))
    return out


def save_png_atomic(im: Image.Image, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    im.convert("RGB").save(tmp, format="PNG")
    os.replace(tmp, path)
    return sha256_file(path)


def empirical_order_quantile(values: Sequence[float], p: float) -> float:
    """Exact order-statistic quantile ceil(p * n) (1-indexed) on sorted values."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("Empty values for quantile")
    idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
    return float(arr[idx])


def paired_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 20000,
    ci_level: float = 0.95,
    seed: int = ROOT_SEED,
    strata: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """20,000-iteration paired bootstrap (optionally stratified by category/source)."""
    vals = np.asarray(values, dtype=np.float64)
    n = len(vals)
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0.0, "ci_level": ci_level}
    rng = np.random.default_rng(seed32(seed))
    if strata is None:
        draws = rng.integers(0, n, size=(n_boot, n))
        bmeans = vals[draws].mean(axis=1)
    else:
        st_list = list(strata)
        sums = np.zeros(n_boot, dtype=np.float64)
        for s in sorted(set(st_list)):
            idx = [i for i, x in enumerate(st_list) if x == s]
            sub = vals[idx]
            m = len(sub)
            draws = rng.integers(0, m, size=(n_boot, m))
            sums += sub[draws].sum(axis=1)
        bmeans = sums / float(n)
    alpha = 1.0 - ci_level
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
        "ci_level": float(ci_level),
        "ci_lo": float(np.percentile(bmeans, 100.0 * (alpha / 2.0))),
        "ci_hi": float(np.percentile(bmeans, 100.0 * (1.0 - alpha / 2.0))),
        "n": float(n),
    }


def eval_4x4_matrix_metrics(
    mat: np.ndarray,
    pi: Sequence[int],
    tie_eps: float = 1e-12,
) -> Dict[str, float]:
    """Evaluate 4x4 score matrix (rows=prompts 0..3, cols=images 0..3) against target bijection pi:
    - top1: row-wise argmax accuracy with uniform tie-split
    - top2: row-wise top-2 accuracy
    - mrr: row-wise Mean Reciprocal Rank
    - joint_top1: optimal 1-to-1 bijection over all 24 permutations with uniform tie-split
    - exact_4of4: 1.0 if all 4 rows uniquely pick pi[i], else 0.0
    - mean_margin: mean(best - second_best) across the 4 rows (for rejection!)
    """
    m = np.asarray(mat, dtype=np.float64)
    if m.shape != (4, 4):
        raise ValueError(f"Expected (4,4) matrix, got {m.shape}")
    top1_list, top2_list, mrr_list, margins = [], [], [], []
    all_correct = True
    for i in range(4):
        row = m[i]
        t = int(pi[i])
        mx = float(np.max(row))
        if abs(row[t] - mx) <= tie_eps:
            n_ties = int(np.sum(np.abs(row - mx) <= tie_eps))
            t1 = 1.0 / float(n_ties)
            if n_ties > 1:
                all_correct = False
        else:
            t1 = 0.0
            all_correct = False
        top1_list.append(t1)

        # Rank with tie-averaging (1-indexed)
        strictly_better = int(np.sum(row > row[t] + tie_eps))
        tied = int(np.sum(np.abs(row - row[t]) <= tie_eps))
        avg_rank = strictly_better + 0.5 * (tied + 1)
        mrr_list.append(1.0 / avg_rank)
        top2_list.append(1.0 if strictly_better < 2 else 0.0)

        s_desc = np.sort(row)[::-1]
        margins.append(float(s_desc[0] - s_desc[1]))

    # Joint 1-to-1 assignment over all 24 permutations
    perms = list(itertools.permutations(range(4)))
    scores_p = np.array([sum(m[i, p[i]] for i in range(4)) for p in perms], dtype=np.float64)
    mx_p = float(np.max(scores_p))
    best_perms = [perms[idx] for idx, v in enumerate(scores_p) if abs(v - mx_p) <= tie_eps]
    joint_hits = [sum(1 for i in range(4) if p[i] == int(pi[i])) / 4.0 for p in best_perms]
    joint_top1 = float(np.mean(joint_hits))

    return {
        "top1": float(np.mean(top1_list)),
        "top2": float(np.mean(top2_list)),
        "mrr": float(np.mean(mrr_list)),
        "joint_top1": joint_top1,
        "exact_4of4": 1.0 if all_correct else 0.0,
        "mean_margin": float(np.mean(margins)),
    }


def double_center_matrix(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    return m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + m.mean()


class RunTracker:
    def __init__(self, root: Path, budget_hours: float = 36.0):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger_path = root / "ledger.jsonl"
        self.heartbeat_path = root / "heartbeat.json"
        self.runtime_path = root / "runtime.json"
        self.start_ts = time.time()
        self.deadline_ts = self.start_ts + budget_hours * 3600.0
        self.state = self._load_or_init(budget_hours)

    def _load_or_init(self, budget_hours: float) -> Dict[str, Any]:
        if self.runtime_path.exists():
            st = load_json(self.runtime_path)
            st["last_resumed_utc"] = utc_now_iso()
            atomic_write_json(self.runtime_path, st)
            return st
        st = {
            "created_utc": utc_now_iso(),
            "last_resumed_utc": utc_now_iso(),
            "budget_hours": budget_hours,
            "stages": {},
            "elapsed_sec_by_stage": {},
            "warnings": [],
        }
        atomic_write_json(self.runtime_path, st)
        return st

    def log_event(self, stage: str, status: str, detail: Optional[Dict[str, Any]] = None) -> None:
        ev = {
            "utc": utc_now_iso(),
            "stage": stage,
            "status": status,
            "elapsed_sec": round(time.time() - self.start_ts, 2),
            "detail": detail or {},
        }
        append_jsonl(self.ledger_path, ev)
        self.state["stages"][stage] = {"status": status, "updated_utc": ev["utc"], "detail": detail or {}}
        atomic_write_json(self.runtime_path, self.state)
        self.heartbeat(stage, status)

    def record_stage_time(self, stage: str, sec: float) -> None:
        prev = float(self.state["elapsed_sec_by_stage"].get(stage, 0.0))
        self.state["elapsed_sec_by_stage"][stage] = round(prev + sec, 2)
        atomic_write_json(self.runtime_path, self.state)

    def heartbeat(self, stage: str, status: str, note: str = "") -> None:
        atomic_write_json(
            self.heartbeat_path,
            {
                "utc": utc_now_iso(),
                "stage": stage,
                "status": status,
                "note": note,
                "elapsed_min": round((time.time() - self.start_ts) / 60.0, 2),
                "remaining_min": round(max(0.0, self.deadline_ts - time.time()) / 60.0, 2),
            },
        )

    def stage_is_verified(self, stage: str) -> bool:
        return self.state.get("stages", {}).get(stage, {}).get("status") == "verified"

    def remaining_sec(self) -> float:
        return max(0.0, self.deadline_ts - time.time())


def get_git_snapshot() -> Dict[str, Any]:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=str(REPO_ROOT), stderr=subprocess.STDOUT, text=True).strip()
        except Exception as e:
            return f"ERROR: {e}"
    return {
        "utc": utc_now_iso(),
        "head": _run(["git", "rev-parse", "HEAD"]),
        "status_short": _run(["git", "status", "-sb"]),
        "hostname": platform.node(),
        "python": platform.python_version(),
    }


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
