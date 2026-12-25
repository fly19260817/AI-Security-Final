"""Foreground persistent unattended runner for Night01 experiments."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import MODEL_SPECS, OFFICIAL_REPO_DIR, load_prompts, make_prompt_id
from anisotropy_mem.io_utils import atomic_write_json, sha256_file
from experiments.night01.analysis import extract_job_features, run_full_aggregation
from experiments.night01.plan import (
    BUDGET_DEFAULTS,
    MODEL_EXPECTED_SPECS,
    JobSpec,
    build_gpu_queue,
    build_plan_dict,
    write_plan_with_hash,
)
from experiments.night01.report import write_readme, write_summary_md
from experiments.night01.verify import (
    compare_xT_between_runs,
    strict_load_json,
    verify_cross_t_high_consistency,
    verify_job,
)

GIB = 1024 ** 3


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utc_iso(t: Optional[dt.datetime] = None) -> str:
    return (t or utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


def query_gpu_stats() -> Optional[Dict[str, float]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        if not out:
            return None
        parts = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        return {
            "memory_total_mib": parts[0],
            "memory_used_mib": parts[1],
            "memory_free_mib": parts[2],
            "utilization_pct": parts[3],
        }
    except Exception:
        return None


def append_ledger(root_dir: Path, event: Dict[str, Any]) -> None:
    rec = {"ts_utc": utc_iso(), **event}
    line = json.dumps(rec, ensure_ascii=False, allow_nan=False)
    with open(root_dir / "ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


class ExclusiveLock:
    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            try:
                info = json.loads(self.lock_path.read_text(encoding="utf-8"))
                old_pid = int(info.get("pid", -1))
                if old_pid > 0:
                    os.kill(old_pid, 0)
                    raise RuntimeError(
                        f"Another Night01 runner appears active (PID={old_pid}, lock={self.lock_path})."
                    )
            except ProcessLookupError:
                pass
            except PermissionError:
                raise RuntimeError(f"Lock held by another user process: {self.lock_path}")
            except RuntimeError:
                raise
            except Exception:
                pass
        atomic_write_json(self.lock_path, {"pid": os.getpid(), "acquired_utc": utc_iso()})
        self.acquired = True

    def release(self) -> None:
        if self.acquired and self.lock_path.exists():
            try:
                self.lock_path.unlink()
            except OSError:
                pass
        self.acquired = False


class HeartbeatThread(threading.Thread):
    def __init__(self, root_dir: Path, state_ref: Dict[str, Any], interval_sec: int = 60) -> None:
        super().__init__(daemon=True)
        self.root_dir = root_dir
        self.state_ref = state_ref
        self.interval_sec = interval_sec
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.wait(self.interval_sec):
            self.beat()

    def beat(self) -> None:
        gpu = query_gpu_stats()
        disk_free_gib = shutil.disk_usage(self.root_dir).free / GIB
        payload = {
            "ts_utc": utc_iso(),
            "pid": os.getpid(),
            "active_stage": self.state_ref.get("active_stage"),
            "active_job": self.state_ref.get("active_job"),
            "active_child_pid": self.state_ref.get("active_child_pid"),
            "counts": self.state_ref.get("counts"),
            "disk_free_gib": round(disk_free_gib, 3),
            "new_disk_gib": round(dir_size_bytes(self.root_dir) / GIB, 4),
            "gpu": gpu,
        }
        try:
            atomic_write_json(self.root_dir / "heartbeat.json", payload)
        except Exception:
            pass


def _make_base_env() -> Dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{existing_pp}" if existing_pp else str(PROJECT_ROOT)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    return env


def detect_plot_python(explicit: Optional[str], py_exe: str) -> Optional[str]:
    cands = [c for c in (explicit, py_exe, "/home/user/miniconda3/envs/quant/bin/python", "/usr/bin/python3") if c]
    for c in cands:
        if not Path(c).exists():
            continue
        try:
            r = subprocess.run([c, "-c", "import matplotlib"], capture_output=True, timeout=15)
            if r.returncode == 0:
                return c
        except Exception:
            continue
    return None


def discover_verified_jobs(root_dir: Path, queue: List[JobSpec]) -> Dict[str, Dict[str, Any]]:
    """Scan R/reports/*.check.json to recover verified jobs for --resume / --dry-run."""
    reports_dir = root_dir / "reports"
    if not reports_dir.exists():
        return {}
    by_key_spec = {j.job_key: j for j in queue}
    verified: Dict[str, Dict[str, Any]] = {}

    for ck_path in sorted(reports_dir.glob("*.check.json")):
        try:
            ck = strict_load_json(ck_path)
        except Exception:
            continue
        jkey = ck.get("job_key")
        if jkey not in by_key_spec:
            continue
        spec = by_key_spec[jkey]
        if ck.get("config_hash") != spec.config_hash():
            continue
        if not ck.get("online_valid"):
            continue
        run_dir = Path(ck["run_dir"])
        if not (run_dir / "manifest.json").exists() or (run_dir / ".incomplete").exists():
            continue
        jname = ck_path.name.replace(".check.json", "")
        verified[jkey] = {
            "job_key": jkey,
            "job_name": jname,
            "phase": spec.phase,
            "model": spec.model,
            "gen_num": spec.gen_num,
            "seed": spec.seed,
            "t_high": spec.expected_t_high,
            "t_low": spec.expected_t_low,
            "run_dir": str(run_dir),
            "online_valid": bool(ck.get("online_valid")),
            "replay_valid": bool(ck.get("replay_valid")),
            "passed": bool(ck.get("passed")),
            "manifest_meta": ck.get("manifest_meta") or {},
        }
    return verified


def audit_prompts_and_tokenizer(py_exe: str, prov_dir: Path) -> Dict[str, Any]:
    """Audit prompt counts, duplicates, cross-class overlap, SHA-256, and tokenizer truncation."""
    audit: Dict[str, Any] = {}
    for model_key in ("sd14", "sd20"):
        spec = MODEL_SPECS[model_key]
        exp = MODEL_EXPECTED_SPECS[model_key]
        mem = load_prompts(spec.mem_prompts)
        nmem = load_prompts(spec.nmem_prompts)
        mem_ids = [make_prompt_id(p) for p in mem]
        nmem_ids = [make_prompt_id(p) for p in nmem]
        dup_mem = len(mem) - len(set(mem))
        dup_nmem = len(nmem) - len(set(nmem))
        overlap = sorted(set(mem) & set(nmem))

        # Check tokenizer truncation using local tokenizer
        trunc_mem = None
        trunc_nmem = None
        tok_dir = spec.local_path / "tokenizer"
        if tok_dir.exists():
            try:
                from transformers import CLIPTokenizer
                tok = CLIPTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
                max_len = int(tok.model_max_length)
                trunc_mem = sum(1 for p in mem if len(tok(p, truncation=False)["input_ids"]) > max_len)
                trunc_nmem = sum(1 for p in nmem if len(tok(p, truncation=False)["input_ids"]) > max_len)
            except Exception as exc:
                trunc_mem = f"error:{exc}"
                trunc_nmem = f"error:{exc}"

        audit[model_key] = {
            "mem_path": str(spec.mem_prompts),
            "nmem_path": str(spec.nmem_prompts),
            "mem_file_sha256": sha256_file(spec.mem_prompts),
            "nmem_file_sha256": sha256_file(spec.nmem_prompts),
            "mem_count": len(mem),
            "nmem_count": len(nmem),
            "expected_mem": exp["expected_mem"],
            "expected_nmem": exp["expected_nmem"],
            "count_ok": (len(mem) == exp["expected_mem"] and len(nmem) == exp["expected_nmem"]),
            "duplicate_mem_text_count": dup_mem,
            "duplicate_nmem_text_count": dup_nmem,
            "unique_mem_ids": len(set(mem_ids)),
            "unique_nmem_ids": len(set(nmem_ids)),
            "cross_class_overlap_count": len(overlap),
            "tokenizer_truncated_mem": trunc_mem,
            "tokenizer_truncated_nmem": trunc_nmem,
        }
    atomic_write_json(prov_dir / "prompts_audit.json", audit)
    return audit


def run_preflight(root_dir: Path, py_exe: str, plot_py: Optional[str]) -> Dict[str, Any]:
    """Capture full provenance, check GPU/CUDA/BF16, weights, prompts, and run core tests."""
    prov_dir = root_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    env = _make_base_env()

    def _cap(cmd: List[str], out_file: Path, cwd: Path = PROJECT_ROOT) -> Tuple[int, str]:
        p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
        combined = (p.stdout or "") + (("\n--- STDERR ---\n" + p.stderr) if p.stderr else "")
        out_file.write_text(combined, encoding="utf-8")
        return p.returncode, combined

    _cap(["git", "rev-parse", "HEAD"], prov_dir / "head.txt")
    _cap(["git", "status", "--short"], prov_dir / "status.txt")
    _cap(["git", "diff", "HEAD", "--stat"], prov_dir / "diffstat.txt")
    _cap([py_exe, "-m", "pip", "freeze"], prov_dir / "packages.txt")
    _cap(["nvidia-smi"], prov_dir / "nvidia_smi.txt")
    _cap(["df", "-h", str(root_dir)], prov_dir / "df.txt")

    for sc in ("run_detection", "eval_detection", "replay_detection"):
        _cap([py_exe, "-B", f"scripts/{sc}.py", "--help"], prov_dir / f"{sc}.help")

    # Upstream repo git check vs fdb375d
    upstream_info: Dict[str, Any] = {"exists": OFFICIAL_REPO_DIR.exists()}
    if (OFFICIAL_REPO_DIR / ".git").exists():
        rc_h, h_out = _cap(["git", "-C", str(OFFICIAL_REPO_DIR), "rev-parse", "HEAD"], prov_dir / "upstream_head.txt")
        rc_d, d_out = _cap(["git", "-C", str(OFFICIAL_REPO_DIR), "diff", "fdb375d", "--stat"], prov_dir / "upstream_diff_fdb375d.txt")
        upstream_info["head"] = h_out.strip()
        upstream_info["diff_vs_fdb375d_stat"] = d_out.strip()

    # Code SHA-256 inventory (including untracked .py under experiments/night01)
    code_hashes: Dict[str, str] = {}
    for folder in ("anisotropy_mem", "scripts", "tests", "experiments/night01"):
        p = PROJECT_ROOT / folder
        if p.exists():
            for fp in sorted(p.glob("*.py")):
                rel = str(fp.relative_to(PROJECT_ROOT)).replace("\\", "/")
                code_hashes[rel] = sha256_file(fp)
    atomic_write_json(prov_dir / "code_sha256.json", code_hashes)

    # CUDA & BF16 check
    rc_cuda, cuda_out = _cap(
        [
            py_exe, "-c",
            "import json, torch, diffusers; "
            "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); "
            "print(json.dumps({'torch': torch.__version__, 'diffusers': diffusers.__version__, "
            "'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0)}))",
        ],
        prov_dir / "cuda_check.txt",
    )
    cuda_ok = rc_cuda == 0

    # Local weights check
    weights_ok: Dict[str, bool] = {}
    for m in ("sd14", "sd20"):
        lp = MODEL_SPECS[m].local_path
        weights_ok[m] = lp.exists() and (lp / "model_index.json").exists()

    # Prompts & tokenizer audit
    prompts_audit = audit_prompts_and_tokenizer(py_exe, prov_dir)

    # Core tests
    rc_t1, _ = _cap([py_exe, "-B", "tests/test_core.py"], prov_dir / "test_core.log")
    rc_t2, _ = _cap([py_exe, "-B", "tests/test_execution_p0_f1.py"], prov_dir / "test_execution_p0_f1.log")
    tests_ok = (rc_t1 == 0) and (rc_t2 == 0)

    summary = {
        "ts_utc": utc_iso(),
        "py_exe": py_exe,
        "plot_py": plot_py,
        "head": (prov_dir / "head.txt").read_text(encoding="utf-8").strip(),
        "cuda_ok": cuda_ok,
        "cuda_info": cuda_out.strip(),
        "weights_ok": weights_ok,
        "tests_ok": tests_ok,
        "test_core_rc": rc_t1,
        "test_p0_f1_rc": rc_t2,
        "upstream": upstream_info,
        "prompts_count_ok": {m: prompts_audit[m]["count_ok"] for m in ("sd14", "sd20")},
    }
    atomic_write_json(prov_dir / "preflight_summary.json", summary)
    return summary


def wait_for_gpu_vram(min_free_mib: float = 10000.0) -> Tuple[bool, Optional[Dict[str, float]]]:
    """Wait up to 30 minutes (checking every 5 minutes) if GPU VRAM is occupied."""
    waited = 0
    while True:
        stats = query_gpu_stats()
        if stats is None:
            return False, None
        if stats["memory_free_mib"] >= min_free_mib:
            return True, stats
        if waited >= BUDGET_DEFAULTS["gpu_wait_max_sec"]:
            return False, stats
        print(
            f"[GPU-WAIT] Free VRAM {stats['memory_free_mib']:.0f} MiB < {min_free_mib:.0f} MiB; "
            f"sleeping {BUDGET_DEFAULTS['gpu_wait_interval_sec']}s ...",
            flush=True,
        )
        time.sleep(BUDGET_DEFAULTS["gpu_wait_interval_sec"])
        waited += BUDGET_DEFAULTS["gpu_wait_interval_sec"]


def _latest_mtime(paths: List[Path]) -> float:
    best = 0.0
    for p in paths:
        if not p.exists():
            continue
        try:
            best = max(best, p.stat().st_mtime)
            if p.is_dir():
                for root, _, files in os.walk(p):
                    for fn in files:
                        try:
                            best = max(best, (Path(root) / fn).stat().st_mtime)
                        except OSError:
                            pass
        except OSError:
            pass
    return best


def run_gpu_subprocess_monitored(
    cmd: List[str],
    log_path: Path,
    watch_dir: Path,
    env: Dict[str, str],
    state_ref: Dict[str, Any],
    hang_timeout_sec: float,
) -> Dict[str, Any]:
    """Run a GPU subprocess with hang detection, peak VRAM tracking, and timing."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    peak_vram = 0.0
    hung = False

    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        state_ref["active_child_pid"] = proc.pid
        last_activity = time.time()

        while True:
            ret = proc.poll()
            gpu = query_gpu_stats()
            if gpu is not None:
                peak_vram = max(peak_vram, gpu["memory_used_mib"])
                if gpu["utilization_pct"] > 5.0:
                    last_activity = time.time()
            cur_mtime = _latest_mtime([log_path, watch_dir])
            if cur_mtime > last_activity:
                last_activity = cur_mtime

            if ret is not None:
                break
            if (time.time() - last_activity) > hang_timeout_sec:
                hung = True
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                ret = proc.returncode
                break
            time.sleep(10)

    state_ref["active_child_pid"] = None
    wall_sec = time.perf_counter() - t0

    # Parse model_load_sec if possible (time between log start and [INFO] out_dir=)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    oom = ("OutOfMemoryError" in log_text) or ("CUDA out of memory" in log_text)

    return {
        "returncode": int(ret) if ret is not None else -1,
        "wall_sec": wall_sec,
        "peak_vram_mib": peak_vram,
        "hung": hung,
        "oom": oom,
        "pid": proc.pid,
    }


def run_cpu_cmd(cmd: List[str], log_path: Path, env_base: Dict[str, str]) -> int:
    env = env_base.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
    return int(p.returncode)


def build_run_detection_cmd(py_exe: str, job: JobSpec, root_dir: Path, job_name: str) -> List[str]:
    cmd = [
        py_exe, "-u", "scripts/run_detection.py",
        "--model", job.model,
        "--preset", job.preset,
        "--gen_num", str(job.gen_num),
        "--seeds", str(job.seed),
        "--num_inference_steps", str(job.num_inference_steps),
        "--t_high_idx", str(job.t_high_idx),
        "--t_low_idx", str(job.t_low_idx),
        "--mode", job.mode,
        "--normalization", job.normalization,
        "--score_mode", job.score_mode,
        "--dtype", job.dtype,
        "--prediction_type", job.prediction_type,
        "--save_raw_pred",
        "--save_unet_outputs",
        "--shard_size", str(job.shard_size),
        "--output_dir", str(root_dir / "runs"),
        "--run_name", job_name,
    ]
    if job.max_prompts is not None:
        cmd.extend(["--max_prompts", str(job.max_prompts)])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Night01 unattended experiment runner.")
    parser.add_argument("--dry-run", action="store_true", help="Print queue, real paths, and exit.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing --root directory.")
    parser.add_argument("--budget-hours", type=float, default=None, help="Total wall-clock budget in hours (default 12.0).")
    parser.add_argument("--root", type=Path, default=None, help="Output root directory R (default outputs/night01/<UTC>).")
    parser.add_argument("--py", type=str, default=sys.executable, help="Python executable for detection/eval/analysis.")
    parser.add_argument("--plot-py", type=str, default=None, help="Python executable with matplotlib for plotting.")
    parser.add_argument("--phases", type=str, default="S,A,D,E", help="Comma-separated phases to include (default S,A,D,E).")
    args = parser.parse_args()

    allowed_phases = {p.strip().upper() for p in args.phases.split(",") if p.strip()}
    full_queue = build_gpu_queue()
    queue = [j for j in full_queue if j.phase in allowed_phases]

    if args.resume:
        if args.root is None or not args.root.exists():
            raise SystemExit("--resume requires an existing --root directory.")
        root_dir = args.root.resolve()
    else:
        if args.root is not None:
            root_dir = args.root.resolve()
        else:
            batch_tag = utc_now().strftime("%Y%m%dT%H%M%SZ")
            root_dir = (PROJECT_ROOT / "outputs" / "night01" / batch_tag).resolve()

    # Load or initialize timing budget
    plan_path = root_dir / "plan.json"
    if args.resume and plan_path.exists():
        old_plan = strict_load_json(plan_path)
        start_utc_str = old_plan["start_utc"]
        start_dt = parse_utc(start_utc_str)
        if args.budget_hours is not None:
            budget_hours = float(args.budget_hours)
            deadline_dt = start_dt + dt.timedelta(hours=budget_hours)
        else:
            budget_hours = float(old_plan["budget"]["budget_hours"])
            deadline_dt = parse_utc(old_plan["deadline_utc"])
        deadline_utc_str = utc_iso(deadline_dt)
    else:
        budget_hours = float(args.budget_hours if args.budget_hours is not None else BUDGET_DEFAULTS["budget_hours"])
        start_dt = utc_now()
        deadline_dt = start_dt + dt.timedelta(hours=budget_hours)
        start_utc_str = utc_iso(start_dt)
        deadline_utc_str = utc_iso(deadline_dt)

    py_exe = args.py
    plot_py = detect_plot_python(args.plot_py, py_exe)
    resume_cmd = (
        f"PYTHONPATH={PROJECT_ROOT} {py_exe} -u {PROJECT_ROOT}/experiments/night01/runner.py "
        f"--resume --root {root_dir} --budget-hours {budget_hours}"
    )

    verified_jobs = discover_verified_jobs(root_dir, queue) if root_dir.exists() else {}

    if args.dry_run:
        print(f"=== Night01 Dry-Run ===")
        print(f"Root R       : {root_dir}")
        print(f"Python       : {py_exe}")
        print(f"Plot Python  : {plot_py}")
        print(f"Start UTC    : {start_utc_str}")
        print(f"Deadline UTC : {deadline_utc_str} (budget={budget_hours}h)")
        print(f"Phases       : {sorted(allowed_phases)}")
        print(f"Total Jobs   : {len(queue)} (already verified: {len(verified_jobs)})")
        for idx, j in enumerate(queue, 1):
            status = "SKIP-VERIFIED" if j.job_key in verified_jobs else "PENDING"
            jname = verified_jobs[j.job_key]["job_name"] if j.job_key in verified_jobs else j.job_name(1)
            out_path = root_dir / "runs" / j.model / jname
            print(
                f"  [{idx:02d}] {status:13s} | {j.job_key:20s} | cfg={j.config_hash()} | out={out_path}"
            )
        return

    # Create directories & acquire lock
    for sub in ("logs", "runs", "reports", "features", "tables", "figures", "provenance"):
        (root_dir / sub).mkdir(parents=True, exist_ok=True)

    lock = ExclusiveLock(root_dir / ".runner.lock")
    lock.acquire()

    state: Dict[str, Any] = {
        "start_utc": start_utc_str,
        "deadline_utc": deadline_utc_str,
        "active_stage": "preflight",
        "active_job": None,
        "active_child_pid": None,
        "counts": {"total": len(queue), "succeeded": len(verified_jobs), "failed": 0, "skipped": 0},
        "resources": {"elapsed_min": 0.0, "peak_vram_mib": 0.0, "new_disk_gib": 0.0},
        "skipped_jobs": [],
        "failed_jobs": [],
    }
    hb = HeartbeatThread(root_dir, state, interval_sec=BUDGET_DEFAULTS["heartbeat_interval_sec"])
    hb.start()
    hb.beat()

    try:
        append_ledger(root_dir, {"event": "runner_start", "resume": args.resume, "budget_hours": budget_hours, "pid": os.getpid()})

        # Preflight
        preflight = run_preflight(root_dir, py_exe, plot_py)
        append_ledger(root_dir, {"event": "preflight_done", "summary": preflight})

        # Write plan.json + plan.sha256 if not already present (or on fresh start)
        if not plan_path.exists():
            plan_dict = build_plan_dict(root_dir, start_utc_str, deadline_utc_str, budget_hours, preflight)
            plan_sha = write_plan_with_hash(plan_dict, root_dir)
        else:
            plan_sha = sha256_file(plan_path)
        write_readme(root_dir, resume_cmd, plan_sha, start_utc_str, deadline_utc_str)

        if not preflight["tests_ok"] or not preflight["cuda_ok"]:
            msg = f"Preflight blocked formal execution: tests_ok={preflight['tests_ok']}, cuda_ok={preflight['cuda_ok']}"
            print(f"[BLOCKED] {msg}", flush=True)
            append_ledger(root_dir, {"event": "preflight_blocked", "reason": msg})
            state["failed_jobs"].append({"job_key": "PREFLIGHT", "error": msg})
            write_summary_md(root_dir, state, resume_cmd, is_final=True)
            return

        env_base = _make_base_env()
        completed_jobs: Dict[str, Dict[str, Any]] = dict(verified_jobs)

        # Throughput & disk estimation tables keyed by (model, gen_num)
        smoke_metrics: Dict[Tuple[str, int], Dict[str, float]] = {}
        formal_metrics: Dict[Tuple[str, int], Dict[str, float]] = {}
        consecutive_root_failures: Dict[str, int] = {}
        paused_branches: Dict[str, str] = {}

        # Recover smoke/formal metrics from already verified jobs if resuming
        for jkey, info in completed_jobs.items():
            mm = info.get("manifest_meta") or {}
            cb = float(mm.get("total_cache_bytes") or 0)
            if info["phase"] == "S" and cb > 0:
                smoke_metrics[(info["model"], int(info["gen_num"]))] = {"cache_bytes": cb, "wall_sec": 30.0}
            elif info["phase"] in ("A", "D", "E") and cb > 0:
                formal_metrics[(info["model"], int(info["gen_num"]))] = {"cache_bytes": cb, "wall_sec": 180.0}

        peak_vram_global = 0.0
        reserve_sec = BUDGET_DEFAULTS["reserve_summary_minutes"] * 60.0

        def _estimate_job_resources(job: JobSpec) -> Tuple[float, float]:
            if job.phase == "S":
                return 60.0, 0.2 * GIB
            key = (job.model, job.gen_num)
            total_prompts = MODEL_EXPECTED_SPECS[job.model]["total_prompts"]
            if key in formal_metrics:
                est_t = BUDGET_DEFAULTS["formal_time_safety_margin"] * formal_metrics[key]["wall_sec"]
                est_b = BUDGET_DEFAULTS["disk_safety_margin"] * formal_metrics[key]["cache_bytes"]
                return est_t, est_b
            if key in smoke_metrics:
                est_t = BUDGET_DEFAULTS["smoke_time_safety_margin"] * smoke_metrics[key]["wall_sec"] * (total_prompts / 32.0)
                est_b = BUDGET_DEFAULTS["disk_safety_margin"] * smoke_metrics[key]["cache_bytes"] * (total_prompts / 32.0)
                return est_t, est_b
            return 600.0, 1.5 * GIB

        def _update_incremental_outputs() -> None:
            state["resources"]["elapsed_min"] = (utc_now() - start_dt).total_seconds() / 60.0
            state["resources"]["peak_vram_mib"] = round(peak_vram_global, 1)
            state["resources"]["new_disk_gib"] = round(dir_size_bytes(root_dir) / GIB, 4)
            state["counts"]["succeeded"] = len(completed_jobs)
            state["counts"]["failed"] = len(state["failed_jobs"])
            state["counts"]["skipped"] = len(state["skipped_jobs"])
            try:
                run_full_aggregation(root_dir, completed_jobs)
            except Exception as exc:
                append_ledger(root_dir, {"event": "incremental_agg_error", "error": str(exc)})
            write_summary_md(root_dir, state, resume_cmd, is_final=False)

        # Main execution loop
        prev_phase = None
        for job in queue:
            # When transitioning from A -> D, run full aggregation & plots immediately to protect A/B/C
            if prev_phase == "A" and job.phase != "A":
                _update_incremental_outputs()
            prev_phase = job.phase

            if job.job_key in completed_jobs:
                print(f"[SKIP-VERIFIED] {job.job_key} ({completed_jobs[job.job_key]['job_name']})", flush=True)
                continue

            # Check model weights / prompt availability
            if not preflight["weights_ok"].get(job.model, False):
                reason = f"missing_local_weights:{job.model}"
                state["skipped_jobs"].append({"job_key": job.job_key, "reason": reason})
                append_ledger(root_dir, {"event": "job_skipped", "job_key": job.job_key, "reason": reason})
                continue

            branch_id = f"{job.phase}:{job.model}"
            if branch_id in paused_branches:
                reason = f"branch_paused:{paused_branches[branch_id]}"
                state["skipped_jobs"].append({"job_key": job.job_key, "reason": reason})
                append_ledger(root_dir, {"event": "job_skipped", "job_key": job.job_key, "reason": reason})
                continue

            # Budget checks (time & disk)
            rem_sec = (deadline_dt - utc_now()).total_seconds() - reserve_sec
            est_t, est_b = _estimate_job_resources(job)
            cur_disk_b = dir_size_bytes(root_dir)
            free_disk_b = shutil.disk_usage(root_dir).free

            if rem_sec < est_t:
                reason = f"time_budget_exceeded:rem={rem_sec:.0f}s<est={est_t:.0f}s"
                print(f"[SKIP-BUDGET] {job.job_key}: {reason}", flush=True)
                state["skipped_jobs"].append({"job_key": job.job_key, "reason": reason})
                append_ledger(root_dir, {"event": "job_skipped", "job_key": job.job_key, "reason": reason})
                continue

            if (cur_disk_b + est_b) > (BUDGET_DEFAULTS["max_new_disk_gib"] * GIB):
                reason = f"new_disk_budget_exceeded:cur+est={(cur_disk_b+est_b)/GIB:.2f}GiB>{BUDGET_DEFAULTS['max_new_disk_gib']}GiB"
                print(f"[SKIP-DISK] {job.job_key}: {reason}", flush=True)
                state["skipped_jobs"].append({"job_key": job.job_key, "reason": reason})
                append_ledger(root_dir, {"event": "job_skipped", "job_key": job.job_key, "reason": reason})
                continue

            if (free_disk_b - est_b) < (BUDGET_DEFAULTS["min_free_disk_gib"] * GIB):
                reason = f"low_free_disk:free-est={(free_disk_b-est_b)/GIB:.2f}GiB<{BUDGET_DEFAULTS['min_free_disk_gib']}GiB"
                print(f"[SKIP-DISK] {job.job_key}: {reason}", flush=True)
                state["skipped_jobs"].append({"job_key": job.job_key, "reason": reason})
                append_ledger(root_dir, {"event": "job_skipped", "job_key": job.job_key, "reason": reason})
                continue

            # Wait for GPU VRAM
            vram_ok, gpu_st = wait_for_gpu_vram(min_free_mib=10000.0)
            if not vram_ok:
                reason = f"gpu_unavailable_after_wait:{gpu_st}"
                state["failed_jobs"].append({"job_key": job.job_key, "error": reason})
                append_ledger(root_dir, {"event": "job_failed", "job_key": job.job_key, "error": reason})
                continue

            # Execute job with at most 1 retry in a fresh directory
            job_passed = False
            last_error = ""
            for attempt in range(1, BUDGET_DEFAULTS["max_retries_per_job"] + 2):
                jname = job.job_name(attempt)
                run_dir = root_dir / "runs" / job.model / jname
                # Ensure fresh directory name if resuming after an earlier failed try01
                while run_dir.exists():
                    attempt += 1
                    jname = job.job_name(attempt)
                    run_dir = root_dir / "runs" / job.model / jname

                cmd = build_run_detection_cmd(py_exe, job, root_dir, jname)
                log_path = root_dir / "logs" / f"{jname}.log"
                state["active_stage"] = f"phase_{job.phase}"
                state["active_job"] = jname
                hb.beat()

                print(f"[START] {jname} (est_t={est_t:.0f}s, est_disk={est_b/GIB:.2f}GiB)", flush=True)
                append_ledger(
                    root_dir,
                    {
                        "event": "job_start",
                        "job_key": job.job_key,
                        "job_name": jname,
                        "attempt": attempt,
                        "config_hash": job.config_hash(),
                        "cmd": cmd,
                        "rel_out": str(run_dir.relative_to(root_dir)),
                    },
                )

                res = run_gpu_subprocess_monitored(
                    cmd=cmd,
                    log_path=log_path,
                    watch_dir=run_dir,
                    env=env_base,
                    state_ref=state,
                    hang_timeout_sec=BUDGET_DEFAULTS["hang_timeout_minutes"] * 60.0,
                )
                peak_vram_global = max(peak_vram_global, res["peak_vram_mib"])

                if res["returncode"] != 0:
                    last_error = f"rc={res['returncode']},oom={res['oom']},hung={res['hung']}"
                    append_ledger(root_dir, {"event": "job_gpu_failed", "job_name": jname, **res})
                    if res["oom"]:
                        time.sleep(15)
                        wait_for_gpu_vram(min_free_mib=10000.0)
                    continue

                # Run eval_detection.py & replay_detection.py on CPU
                eval_json = root_dir / "reports" / f"{jname}.eval.json"
                replay_json = root_dir / "reports" / f"{jname}.replay.json"
                rc_eval = run_cpu_cmd(
                    [py_exe, "-B", "scripts/eval_detection.py", "--run_dir", str(run_dir), "--out_json", str(eval_json)],
                    root_dir / "logs" / f"{jname}.eval.log",
                    env_base,
                )
                rc_rep = run_cpu_cmd(
                    [
                        py_exe, "-B", "scripts/replay_detection.py",
                        "--run_dir", str(run_dir), "--patch_size", str(job.patch_size),
                        "--out_json", str(replay_json),
                    ],
                    root_dir / "logs" / f"{jname}.replay.log",
                    env_base,
                )

                # Strict verification
                check_path = root_dir / "reports" / f"{jname}.check.json"
                ck = verify_job(job, run_dir, eval_json, replay_json, check_path, returncode=res["returncode"])
                append_ledger(
                    root_dir,
                    {
                        "event": "job_verified",
                        "job_key": job.job_key,
                        "job_name": jname,
                        "wall_sec": round(res["wall_sec"], 2),
                        "peak_vram_mib": res["peak_vram_mib"],
                        "rc_eval": rc_eval,
                        "rc_rep": rc_rep,
                        "online_valid": ck["online_valid"],
                        "replay_valid": ck["replay_valid"],
                        "passed": ck["passed"],
                    },
                )

                if not ck["online_valid"]:
                    last_error = f"online_verify_failed:{ck['online_errors']}"
                    continue

                # Post-job offline B/C/D steps
                feat_stats = None
                if job.phase in ("A", "E"):
                    run_cpu_cmd(
                        [
                            py_exe, "-B", "scripts/eval_detection.py",
                            "--run_dir", str(run_dir), "--use_raw_pred",
                            "--out_json", str(root_dir / "reports" / f"{jname}.raw.json"),
                        ],
                        root_dir / "logs" / f"{jname}.raw.log",
                        env_base,
                    )
                    if job.model == "sd20":
                        run_cpu_cmd(
                            [
                                py_exe, "-B", "scripts/eval_detection.py",
                                "--run_dir", str(run_dir), "--gamma_1", "-2", "--gamma_2", "1",
                                "--out_json", str(root_dir / "reports" / f"{jname}.neg2.json"),
                            ],
                            root_dir / "logs" / f"{jname}.neg2.log",
                            env_base,
                        )

                if ck["replay_valid"]:
                    if job.phase in ("A", "D", "E"):
                        feat_stats = extract_job_features(
                            run_dir=run_dir,
                            out_csv_gz=root_dir / "features" / f"{jname}.csv.gz",
                            replay_json_path=replay_json,
                            patch_size=job.patch_size,
                        )
                    if (job.phase in ("A", "D")) and job.gen_num == 1:
                        run_cpu_cmd(
                            [
                                py_exe, "-B", "scripts/replay_detection.py",
                                "--run_dir", str(run_dir), "--score_mode", "upstream_pipe",
                                "--out_json", str(root_dir / "reports" / f"{jname}.upstream.json"),
                            ],
                            root_dir / "logs" / f"{jname}.upstream.log",
                            env_base,
                        )

                # Record timing & cache stats for dynamic budget estimation
                cb = float((ck.get("manifest_meta") or {}).get("total_cache_bytes") or 0)
                if job.phase == "S":
                    smoke_metrics[(job.model, job.gen_num)] = {"wall_sec": res["wall_sec"], "cache_bytes": cb}
                else:
                    formal_metrics[(job.model, job.gen_num)] = {"wall_sec": res["wall_sec"], "cache_bytes": cb}

                completed_jobs[job.job_key] = {
                    "job_key": job.job_key,
                    "job_name": jname,
                    "phase": job.phase,
                    "model": job.model,
                    "gen_num": job.gen_num,
                    "seed": job.seed,
                    "t_high": job.expected_t_high,
                    "t_low": job.expected_t_low,
                    "run_dir": str(run_dir),
                    "online_valid": ck["online_valid"],
                    "replay_valid": ck["replay_valid"],
                    "passed": ck["passed"],
                    "manifest_meta": ck.get("manifest_meta") or {},
                    "timing": {"wall_sec": round(res["wall_sec"], 3), "peak_vram_mib": res["peak_vram_mib"]},
                    "feature_stats": feat_stats,
                }

                # Cross-job consistency checks
                if job.phase == "D":
                    a_key = f"A_{job.model}_n1_s{job.seed}_L1"
                    if a_key in completed_jobs and completed_jobs[a_key]["replay_valid"] and ck["replay_valid"]:
                        ct = verify_cross_t_high_consistency(
                            Path(completed_jobs[a_key]["run_dir"]), run_dir, job.seed
                        )
                        atomic_write_json(root_dir / "reports" / f"cross_t_{job.model}_s{job.seed}.json", ct)
                        append_ledger(root_dir, {"event": "cross_t_check", "model": job.model, "seed": job.seed, "result": ct})

                if job.phase == "S" and all(f"S_{m}_n{n}_s42_L1" in completed_jobs for m in ("sd20", "sd14") for n in (1, 4)):
                    x_cmp = {
                        "sd20_n1_vs_n4": compare_xT_between_runs(
                            Path(completed_jobs["S_sd20_n1_s42_L1"]["run_dir"]),
                            Path(completed_jobs["S_sd20_n4_s42_L1"]["run_dir"]),
                            42,
                        ),
                        "sd14_n1_vs_n4": compare_xT_between_runs(
                            Path(completed_jobs["S_sd14_n1_s42_L1"]["run_dir"]),
                            Path(completed_jobs["S_sd14_n4_s42_L1"]["run_dir"]),
                            42,
                        ),
                    }
                    atomic_write_json(root_dir / "reports" / "smoke_xT_compare.json", x_cmp)
                    append_ledger(root_dir, {"event": "smoke_xT_compare", "result": x_cmp})

                consecutive_root_failures[branch_id] = 0
                job_passed = True
                print(
                    f"[PASS] {jname} | wall={res['wall_sec']:.1f}s | peak_vram={res['peak_vram_mib']:.0f}MiB | "
                    f"cache={cb/GIB:.3f}GiB | online={ck['online_valid']} replay={ck['replay_valid']}",
                    flush=True,
                )
                _update_incremental_outputs()
                break

            if not job_passed:
                state["failed_jobs"].append({"job_key": job.job_key, "error": last_error})
                append_ledger(root_dir, {"event": "job_failed", "job_key": job.job_key, "error": last_error})
                consecutive_root_failures[branch_id] = consecutive_root_failures.get(branch_id, 0) + 1
                if consecutive_root_failures[branch_id] >= BUDGET_DEFAULTS["max_consecutive_shared_root_failures"]:
                    paused_branches[branch_id] = last_error
                    append_ledger(root_dir, {"event": "branch_paused", "branch": branch_id, "reason": last_error})

        # Final aggregation & headless plotting
        state["active_stage"] = "final_aggregation"
        state["active_job"] = None
        hb.beat()
        agg = run_full_aggregation(root_dir, completed_jobs)
        append_ledger(root_dir, {"event": "final_aggregation_done", "stats": agg})

        if plot_py:
            rc_plot = run_cpu_cmd(
                [plot_py, "-B", str(PROJECT_ROOT / "experiments" / "night01" / "plotting.py"), "--root", str(root_dir)],
                root_dir / "logs" / "plotting.log",
                env_base,
            )
            append_ledger(root_dir, {"event": "plotting_done", "plot_py": plot_py, "returncode": rc_plot})
        else:
            append_ledger(root_dir, {"event": "plotting_skipped", "reason": "no_matplotlib_env_found"})

        state["resources"]["elapsed_min"] = (utc_now() - start_dt).total_seconds() / 60.0
        state["resources"]["peak_vram_mib"] = round(peak_vram_global, 1)
        state["resources"]["new_disk_gib"] = round(dir_size_bytes(root_dir) / GIB, 4)
        state["counts"]["succeeded"] = len(completed_jobs)
        state["counts"]["failed"] = len(state["failed_jobs"])
        state["counts"]["skipped"] = len(state["skipped_jobs"])
        write_summary_md(root_dir, state, resume_cmd, is_final=True)
        append_ledger(root_dir, {"event": "runner_done", "counts": state["counts"], "resources": state["resources"]})
        print(f"[COMPLETE] Night01 finished. Summary: {root_dir / 'summary.md'}", flush=True)

    finally:
        hb.stop_event.set()
        lock.release()


if __name__ == "__main__":
    main()
