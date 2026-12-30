"""Common utilities, deterministic SHA256 seed derivation, atomic I/O, and ledger management for Night07."""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
R4_ROOT = REPO_ROOT / "outputs" / "night04" / "20261226T133000Z"
R6_ROOT = REPO_ROOT / "outputs" / "night06" / "20261228T090000Z"
WEIGHTS_DIR = REPO_ROOT / "weights"
SSCD_WEIGHTS = WEIGHTS_DIR / "eval" / "sscd_disc_mixup.torchscript.pt"
CLIP_DIR = WEIGHTS_DIR / "clip-vit-large-patch14"
AESTHETIC_WEIGHTS = WEIGHTS_DIR / "eval" / "sac+logos+ava1-l14-linearMSE.pth"

ROOT_SEED = 7072026
GAMMA_BY_MODEL: Dict[str, float] = {"sd14": 2.0, "sd20": 0.1}
CATEGORIES: tuple[str, ...] = ("landscape", "interior", "architecture", "still_life")
SSCD_VERSION = "sscd_disc_mixup_torchscript_membench288"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_bytes_hash(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    return hashlib.sha256(c.tobytes()).hexdigest()


def derive_seed_record(
    purpose: str,
    model: str = "na",
    scene: str = "na",
    rep: int | str = "na",
    col: int | str = "na",
    root_seed: int = ROOT_SEED,
) -> Dict[str, Any]:
    """Derive deterministic integer seed in [0, 2^63) via SHA256 of canonical UTF-8 key."""
    key = f"{root_seed} / {purpose} / {model} / {scene} / {rep} / {col}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], byteorder="big", signed=False) % (1 << 63)
    return {"key": key, "seed": int(val), "sha256_16": digest.hex()[:16]}


def derive_seed(
    purpose: str,
    model: str = "na",
    scene: str = "na",
    rep: int | str = "na",
    col: int | str = "na",
    root_seed: int = ROOT_SEED,
) -> int:
    return int(derive_seed_record(purpose, model, scene, rep, col, root_seed)["seed"])


def seed32(seed63: int) -> int:
    """Fold 63-bit seed deterministically into unsigned 32-bit for NumPy/Python RNGs."""
    return int(seed63 % (1 << 32))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n")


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


class RunTracker:
    """Manages Night07 ledger.jsonl, heartbeat.json, runtime.json, and stage states."""

    def __init__(self, root: Path, budget_hours: float = 36.0):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger_path = root / "ledger.jsonl"
        self.heartbeat_path = root / "heartbeat.json"
        self.runtime_path = root / "runtime.json"
        self.start_ts = time.time()
        self.deadline_ts = self.start_ts + budget_hours * 3600.0
        self.state: Dict[str, Any] = self._load_or_init_runtime(budget_hours)

    def _load_or_init_runtime(self, budget_hours: float) -> Dict[str, Any]:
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
        self.state["stages"][stage] = {
            "status": status,
            "updated_utc": ev["utc"],
            "detail": detail or {},
        }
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
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total
