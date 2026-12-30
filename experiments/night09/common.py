"""Common utilities, persistent 20h BudgetManager, SHA256 seed derivation (root=9092026), exact FP64 metrics, and bootstrap."""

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
R8_ROOT = REPO_ROOT / "outputs" / "night08" / "20261229T054000Z"
WEIGHTS_DIR = REPO_ROOT / "weights"
SSCD_WEIGHTS = WEIGHTS_DIR / "eval" / "sscd_disc_mixup.torchscript.pt"
CLIP_DIR = WEIGHTS_DIR / "clip-vit-large-patch14"

ROOT_SEED = 9092026
GAMMA_BY_MODEL: Dict[str, float] = {"sd14": 2.0, "sd20": 0.1}
CATEGORIES: Tuple[str, ...] = ("landscape", "interior", "architecture", "still_life")
SSCD_VERSION = "sscd_disc_mixup_torchscript_membench288"

# Exact takeover timestamp for Night09 (2026-12-29T18:57:00Z -> 20h hard deadline 2026-12-30T14:57:00Z)
DEFAULT_TAKEOVER_UNIX = dt.datetime(2026, 12, 29, 18, 57, 0, tzinfo=dt.timezone.utc).timestamp()


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unix_to_iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def derive_seed(
    purpose: str,
    pool: str = "na",
    scene: str = "na",
    rep: str | int = "na",
    t_or_p: str | int = "na",
    col: str | int = "na",
    root_seed: int = ROOT_SEED,
) -> int:
    key = f"{root_seed}/{purpose}/{pool}/{scene}/{rep}/{t_or_p}/{col}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (1 << 63)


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


def double_center_fp64(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    return m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + m.mean()


def eval_matrix_fp64(
    mat: np.ndarray,
    pi: Sequence[int],
    tie_eps: float = 1e-12,
) -> Dict[str, Any]:
    """Exact FP64 evaluation of an M x N score matrix against ground-truth target indices `pi` (len M).
    Implements exact Section 5.2 tie rules:
      - top1: uniform tie split 1/k
      - mrr: exact mean(1/l, ..., 1/u) for ties spanning ranks l..u (1-indexed)
      - top2: exact fraction of tied positions falling in top 2
      - joint_top1 & exact_pi (for 4x4 only): optimal over all 24 permutations with uniform tie split
      - row_margins: list of (best - second_best) per row; scene_margin = mean(row_margins)
    """
    m = np.asarray(mat, dtype=np.float64)
    M, N = m.shape
    if N < 2:
        raise ValueError(f"Need at least 2 candidate images, got N={N}")
    top1_l, top2_l, mrr_l, margins = [], [], [], []
    all_unique_correct = True
    n_near_ties = 0

    for i in range(M):
        row = m[i]
        t = int(pi[i])
        s_desc = np.sort(row)[::-1]
        margin_i = float(s_desc[0] - s_desc[1])
        margins.append(margin_i)
        if margin_i <= tie_eps:
            n_near_ties += 1

        if t < 0 or t >= N:
            continue
        strictly_better = int(np.sum(row > row[t] + tie_eps))
        tied = int(np.sum(np.abs(row - row[t]) <= tie_eps))
        l_rank = strictly_better + 1
        u_rank = strictly_better + tied

        # Exact Top-1
        t1 = (1.0 / float(tied)) if l_rank == 1 else 0.0
        if t1 < 1.0:
            all_unique_correct = False
        top1_l.append(t1)

        # Exact Top-2 fraction of tied slots in {1, 2}
        in_top2 = max(0, min(2, u_rank) - l_rank + 1)
        top2_l.append(float(in_top2) / float(tied))

        # Exact MRR: mean(1/r for r in l..u)
        mrr_l.append(float(np.mean([1.0 / float(r) for r in range(l_rank, u_rank + 1)])))

    res: Dict[str, Any] = {
        "top1": float(np.mean(top1_l)) if top1_l else float("nan"),
        "top2": float(np.mean(top2_l)) if top2_l else float("nan"),
        "mrr": float(np.mean(mrr_l)) if mrr_l else float("nan"),
        "exact_all_rows": (1.0 if all_unique_correct else 0.0) if top1_l else float("nan"),
        "row_margins": margins,
        "scene_margin": float(np.mean(margins)),
        "n_near_ties": n_near_ties,
    }

    if M == 4 and N == 4 and all(0 <= int(x) < 4 for x in pi):
        perms = list(itertools.permutations(range(4)))
        scores_p = np.array([sum(m[i, p[i]] for i in range(4)) for p in perms], dtype=np.float64)
        mx_p = float(np.max(scores_p))
        best_p = [perms[idx] for idx, v in enumerate(scores_p) if abs(v - mx_p) <= tie_eps]
        res["joint_top1"] = float(np.mean([sum(1 for i in range(4) if p[i] == int(pi[i])) / 4.0 for p in best_p]))
        res["joint_exact_pi"] = float(np.mean([1.0 if all(p[i] == int(pi[i]) for i in range(4)) else 0.0 for p in best_p]))
    else:
        res["joint_top1"] = float("nan")
        res["joint_exact_pi"] = float("nan")
    return res


def check_fast_stop_4x4(mat: np.ndarray, tie_eps: float = 1e-12) -> bool:
    """Section 6 Fast-DC / Fast-Mix50 stopping criterion:
    True iff mat is 4x4 finite, every row has a STRICTLY unique top-1 (margin > tie_eps),
    AND the 4 top-1 column indices cover all 4 columns {0, 1, 2, 3}."""
    m = np.asarray(mat, dtype=np.float64)
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        return False
    cols = []
    for i in range(4):
        s_desc = np.sort(m[i])[::-1]
        if float(s_desc[0] - s_desc[1]) <= tie_eps:
            return False
        cols.append(int(np.argmax(m[i])))
    return len(set(cols)) == 4


def empirical_order_quantile(values: Sequence[float], p: float) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("Empty values for quantile")
    idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
    return float(arr[idx])


def compute_auroc_auprc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> Tuple[float, float]:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    # Exact Mann-Whitney AUROC with 0.5 tie split
    diff = pos[:, None] - neg[None, :]
    auroc = float(np.mean((diff > 1e-12).astype(np.float64) + 0.5 * (np.abs(diff) <= 1e-12).astype(np.float64)))
    # Exact step-function AUPRC
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    auprc = float(np.sum(prec * y_sorted) / len(pos))
    return auroc, auprc


def stratified_equal_source_bootstrap(
    values: Sequence[float],
    sources: Sequence[str],
    n_boot: int = 20000,
    ci_level: float = 0.975,
    seed: int = ROOT_SEED,
) -> Dict[str, float]:
    """20,000-rep paired stratified bootstrap resampling intact scenes within each source,
    weighting sources equally (1/2 each when 2 sources)."""
    vals = np.asarray(values, dtype=np.float64)
    srcs = list(sources)
    uniq = sorted(set(srcs))
    rng = np.random.default_rng(seed32(seed))
    boot_mat = np.zeros((len(uniq), n_boot), dtype=np.float64)
    pt_means = []
    for ui, s in enumerate(uniq):
        sub = vals[[i for i, x in enumerate(srcs) if x == s]]
        pt_means.append(float(np.mean(sub)))
        draws = rng.integers(0, len(sub), size=(n_boot, len(sub)))
        boot_mat[ui] = sub[draws].mean(axis=1)
    boot_eq = boot_mat.mean(axis=0)
    alpha = 1.0 - ci_level
    return {
        "mean": float(np.mean(pt_means)),
        "ci_level": float(ci_level),
        "ci_lo": float(np.percentile(boot_eq, 100.0 * (alpha / 2.0))),
        "ci_hi": float(np.percentile(boot_eq, 100.0 * (1.0 - alpha / 2.0))),
        "n_scenes": float(len(vals)),
        "by_source": {s: round(m, 6) for s, m in zip(uniq, pt_means)},
    }


class BudgetTracker:
    """Persistent 20-hour hard wall-clock budget tracker (never resets on resume!)."""

    def __init__(self, root: Path, takeover_unix: Optional[float] = None):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget_path = root / "budget.json"
        self.runtime_path = root / "runtime.json"
        self.ledger_path = root / "ledger.jsonl"

        if self.budget_path.exists():
            self.budget = load_json(self.budget_path)
        else:
            start_ts = float(takeover_unix if takeover_unix is not None else min(time.time(), DEFAULT_TAKEOVER_UNIX))
            self.budget = {
                "takeover_unix": start_ts,
                "takeover_utc": unix_to_iso(start_ts),
                "stop_new_work_unix": start_ts + 17.0 * 3600.0,
                "stop_new_work_utc": unix_to_iso(start_ts + 17.0 * 3600.0),
                "soft_stop_unix": start_ts + 19.5 * 3600.0,
                "soft_stop_utc": unix_to_iso(start_ts + 19.5 * 3600.0),
                "hard_deadline_unix": start_ts + 20.0 * 3600.0,
                "hard_deadline_utc": unix_to_iso(start_ts + 20.0 * 3600.0),
                "max_disk_gib": 50.0,
            }
            atomic_write_json(self.budget_path, self.budget)

        if self.runtime_path.exists():
            self.state = load_json(self.runtime_path)
            self.state["last_resumed_utc"] = utc_now_iso()
            atomic_write_json(self.runtime_path, self.state)
        else:
            self.state = {
                "created_utc": utc_now_iso(),
                "last_resumed_utc": utc_now_iso(),
                "stages": {},
                "elapsed_sec_by_stage": {},
            }
            atomic_write_json(self.runtime_path, self.state)

    def remaining_until_stop_new_sec(self) -> float:
        return max(0.0, float(self.budget["stop_new_work_unix"]) - time.time())

    def remaining_until_soft_sec(self) -> float:
        return max(0.0, float(self.budget["soft_stop_unix"]) - time.time())

    def elapsed_hours(self) -> float:
        return (time.time() - float(self.budget["takeover_unix"])) / 3600.0

    def log_event(self, stage: str, status: str, detail: Optional[Dict[str, Any]] = None) -> None:
        ev = {
            "utc": utc_now_iso(),
            "stage": stage,
            "status": status,
            "elapsed_hr": round(self.elapsed_hours(), 3),
            "rem_soft_hr": round(self.remaining_until_soft_sec() / 3600.0, 3),
            "detail": detail or {},
        }
        append_jsonl(self.ledger_path, ev)
        self.state["stages"][stage] = {"status": status, "updated_utc": ev["utc"], "detail": detail or {}}
        atomic_write_json(self.runtime_path, self.state)

    def record_stage_time(self, stage: str, sec: float) -> None:
        prev = float(self.state["elapsed_sec_by_stage"].get(stage, 0.0))
        self.state["elapsed_sec_by_stage"][stage] = round(prev + sec, 2)
        atomic_write_json(self.runtime_path, self.state)

    def stage_is_verified(self, stage: str) -> bool:
        return self.state.get("stages", {}).get(stage, {}).get("status") == "verified"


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
