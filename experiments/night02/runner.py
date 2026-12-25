"""Foreground persistent unattended runner for Night02 (P -> S -> G -> L -> F)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.io_utils import atomic_write_json, sha256_file
from experiments.night02.bank import (
    assemble_block_bank,
    collect_r1_xT_hashes,
    load_r1_expected_ids,
    strict_load_json,
    verify_gpu_job,
)
from experiments.night02.bench import run_phase_l_benchmark
from experiments.night02.bootstrap import run_all_offline_analysis
from experiments.night02.metrics import P_PERM, verify_night01_known_answers
from experiments.night02.report import write_readme, write_summary_md

GIB = 1024 ** 3
SPEC_DIR = PROJECT_ROOT / "experiments" / "night02" / "spec"
DESIGN_PATH = SPEC_DIR / "Night02_design.json"
JOBS_CSV_PATH = SPEC_DIR / "Night02_jobs.csv"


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
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
        if not out:
            return None
        p = [float(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"memory_total_mib": p[0], "memory_used_mib": p[1], "memory_free_mib": p[2], "utilization_pct": p[3]}
    except Exception:
        return None


def append_ledger(root_dir: Path, event: Dict[str, Any]) -> None:
    line = json.dumps({"ts_utc": utc_iso(), **event}, ensure_ascii=False, allow_nan=False)
    with open(root_dir / "ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


class ExclusiveLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.acquired = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                old_pid = int(json.loads(self.path.read_text(encoding="utf-8")).get("pid", -1))
                if old_pid > 0:
                    os.kill(old_pid, 0)
                    raise RuntimeError(f"Another Night02 runner is active (PID={old_pid}).")
            except ProcessLookupError:
                pass
            except RuntimeError:
                raise
            except Exception:
                pass
        atomic_write_json(self.path, {"pid": os.getpid(), "acquired_utc": utc_iso()})
        self.acquired = True

    def release(self) -> None:
        if self.acquired and self.path.exists():
            self.path.unlink(missing_ok=True)
        self.acquired = False


class HeartbeatThread(threading.Thread):
    def __init__(self, root_dir: Path, state: Dict[str, Any], interval_sec: int = 60) -> None:
        super().__init__(daemon=True)
        self.root_dir = root_dir
        self.state = state
        self.interval_sec = interval_sec
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.wait(self.interval_sec):
            self.beat()

    def beat(self) -> None:
        payload = {
            "ts_utc": utc_iso(),
            "pid": os.getpid(),
            "active_stage": self.state.get("active_stage"),
            "active_job": self.state.get("active_job"),
            "active_child_pid": self.state.get("active_child_pid"),
            "counts": self.state.get("counts"),
            "disk_free_gib": round(shutil.disk_usage(self.root_dir).free / GIB, 3),
            "new_disk_gib": round(dir_size_bytes(self.root_dir) / GIB, 4),
            "gpu": query_gpu_stats(),
        }
        try:
            atomic_write_json(self.root_dir / "heartbeat.json", payload)
        except Exception:
            pass


def _make_base_env() -> Dict[str, str]:
    env = os.environ.copy()
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{pp}" if pp else str(PROJECT_ROOT)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    return env


def detect_plot_python(explicit: Optional[str], py_exe: str) -> Optional[str]:
    for c in (explicit, py_exe, "/home/user/miniconda3/envs/quant/bin/python", "/usr/bin/python3"):
        if not c or not Path(c).exists():
            continue
        try:
            if subprocess.run([c, "-c", "import matplotlib"], capture_output=True, timeout=15).returncode == 0:
                return c
        except Exception:
            continue
    return None


def load_jobs_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "order": int(r["order"]),
                "block": int(r["block"]),
                "model": r["model"].strip(),
                "half": int(r["half"]),
                "seed": int(r["seed"]),
                "n": int(r["n"]),
                "job": r["job"].strip(),
            })
    return rows


def discover_verified_jobs(root_dir: Path) -> Dict[str, Dict[str, Any]]:
    checks_dir = root_dir / "checks"
    if not checks_dir.exists():
        return {}
    found: Dict[str, Dict[str, Any]] = {}
    for p in sorted(checks_dir.glob("*.check.json")):
        try:
            ck = strict_load_json(p)
        except Exception:
            continue
        jkey = ck.get("job_key")
        if not jkey or not ck.get("online_valid"):
            continue
        rdir = Path(ck["run_dir"])
        if not (rdir / "manifest.json").exists() or (rdir / ".incomplete").exists():
            continue
        found[jkey] = ck
    return found


def _latest_mtime(paths: List[Path]) -> float:
    best = 0.0
    for p in paths:
        if not p.exists():
            continue
        try:
            best = max(best, p.stat().st_mtime)
            if p.is_dir():
                for r, _, files in os.walk(p):
                    for fn in files:
                        try:
                            best = max(best, (Path(r) / fn).stat().st_mtime)
                        except OSError:
                            pass
        except OSError:
            pass
    return best


def run_gpu_monitored(
    cmd: List[str],
    log_path: Path,
    watch_dir: Path,
    env: Dict[str, str],
    state: Dict[str, Any],
    hang_sec: float = 1200.0,
) -> Dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    peak_vram = 0.0
    hung = False
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
        state["active_child_pid"] = proc.pid
        last_act = time.time()
        while True:
            ret = proc.poll()
            g = query_gpu_stats()
            if g is not None:
                peak_vram = max(peak_vram, g["memory_used_mib"])
                if g["utilization_pct"] > 5.0:
                    last_act = time.time()
            mt = _latest_mtime([log_path, watch_dir])
            if mt > last_act:
                last_act = mt
            if ret is not None:
                break
            if (time.time() - last_act) > hang_sec:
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
    state["active_child_pid"] = None
    wall_sec = time.perf_counter() - t0
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    oom = ("OutOfMemoryError" in txt) or ("CUDA out of memory" in txt)
    return {"returncode": int(ret) if ret is not None else -1, "wall_sec": wall_sec, "peak_vram_mib": peak_vram, "hung": hung, "oom": oom}


def run_cpu_cmd(cmd: List[str], log_path: Path, env_base: Dict[str, str]) -> int:
    env = env_base.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    return int(p.returncode)


def wait_for_gpu(min_free_mib: float = 10000.0) -> Tuple[bool, Optional[Dict[str, float]]]:
    waited = 0
    while True:
        st = query_gpu_stats()
        if st is None:
            return False, None
        if st["memory_free_mib"] >= min_free_mib:
            return True, st
        if waited >= 1800:
            return False, st
        time.sleep(300)
        waited += 300


def write_jobs_table(root_dir: Path, jobs: List[Dict[str, Any]], statuses: Dict[str, Dict[str, Any]]) -> None:
    out = root_dir / "tables" / "jobs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["order", "block", "model", "half", "seed", "n", "job", "status", "online_valid", "replay_valid", "wall_sec", "peak_vram_mib", "cache_bytes", "run_dir", "error"]
    tmp = out.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for j in jobs:
            st = statuses.get(j["job"], {})
            w.writerow({
                **j,
                "status": st.get("status", "planned"),
                "online_valid": st.get("online_valid", ""),
                "replay_valid": st.get("replay_valid", ""),
                "wall_sec": st.get("wall_sec", ""),
                "peak_vram_mib": st.get("peak_vram_mib", ""),
                "cache_bytes": st.get("cache_bytes", ""),
                "run_dir": st.get("run_dir", ""),
                "error": st.get("error", ""),
            })
    tmp.replace(out)


def run_preflight(root_dir: Path, py_exe: str, plot_py: Optional[str], design: Dict[str, Any]) -> Dict[str, Any]:
    prov = root_dir / "provenance"
    prov.mkdir(parents=True, exist_ok=True)
    env = _make_base_env()

    def _cap(cmd: List[str], out_p: Path) -> Tuple[int, str]:
        p = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
        txt = (p.stdout or "") + (("\n--- STDERR ---\n" + p.stderr) if p.stderr else "")
        out_p.write_text(txt, encoding="utf-8")
        return p.returncode, txt

    _cap(["git", "rev-parse", "HEAD"], prov / "head.txt")
    _cap(["git", "status", "--short"], prov / "status.txt")
    _cap([py_exe, "-m", "pip", "freeze"], prov / "packages.txt")
    _cap(["nvidia-smi"], prov / "nvidia_smi.txt")
    _cap(["df", "-h", str(root_dir)], prov / "df.txt")

    code_shas: Dict[str, str] = {}
    for folder in ("anisotropy_mem", "scripts", "tests", "experiments/night02"):
        p = PROJECT_ROOT / folder
        if p.exists():
            for fp in sorted(p.glob("*.py")):
                code_shas[str(fp.relative_to(PROJECT_ROOT)).replace("\\", "/")] = sha256_file(fp)
    code_shas["experiments/night02/spec/Night02_design.json"] = sha256_file(DESIGN_PATH)
    code_shas["experiments/night02/spec/Night02_jobs.csv"] = sha256_file(JOBS_CSV_PATH)
    atomic_write_json(prov / "code_sha256.json", code_shas)

    rc_cuda, cuda_out = _cap(
        [py_exe, "-c", "import torch, sklearn, diffusers; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"],
        prov / "cuda_check.txt",
    )
    rc_t1, _ = _cap([py_exe, "-B", "tests/test_core.py"], prov / "test_core.log")
    rc_t2, _ = _cap([py_exe, "-B", "tests/test_execution_p0_f1.py"], prov / "test_execution_p0_f1.log")
    rc_t3, _ = _cap([py_exe, "-B", "experiments/night02/test_night02.py"], prov / "test_night02.log")

    summary = {
        "ts_utc": utc_iso(),
        "py_exe": py_exe,
        "plot_py": plot_py,
        "jobs_csv_sha256_actual": sha256_file(JOBS_CSV_PATH),
        "jobs_csv_sha256_expected": design["jobs_sha256"],
        "jobs_csv_sha_match": sha256_file(JOBS_CSV_PATH).lower() == design["jobs_sha256"].lower(),
        "cuda_ok": rc_cuda == 0,
        "cuda_info": cuda_out.strip(),
        "tests_ok": (rc_t1 == 0 and rc_t2 == 0 and rc_t3 == 0),
        "rc_test_core": rc_t1,
        "rc_test_p0_f1": rc_t2,
        "rc_test_night02": rc_t3,
    }
    atomic_write_json(prov / "preflight_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Night02 unattended experiment runner.")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--budget-hours", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--phases", type=str, default="P,S,G,L,F")
    parser.add_argument("--py", type=str, default=sys.executable)
    parser.add_argument("--plot-py", type=str, default=None)
    args = parser.parse_args()

    design = strict_load_json(DESIGN_PATH)
    jobs = load_jobs_csv(JOBS_CSV_PATH)
    allowed_phases = {p.strip().upper() for p in args.phases.split(",") if p.strip()}
    r1_dir = (PROJECT_ROOT / design["night01"]).resolve()

    if args.root is not None:
        root_dir = args.root.resolve()
    else:
        root_dir = (PROJECT_ROOT / "outputs" / "night02" / utc_now().strftime("%Y%m%dT%H%M%SZ")).resolve()

    plan_path = root_dir / "plan.json"
    if args.resume and plan_path.exists():
        old_plan = strict_load_json(plan_path)
        start_utc_str = old_plan["start_utc"]
        start_dt = parse_utc(start_utc_str)
        deadline_utc_str = old_plan["deadline_utc"]
        deadline_dt = parse_utc(deadline_utc_str)
        budget_hours = float(old_plan["budget_hours"])
    else:
        budget_hours = float(args.budget_hours if args.budget_hours is not None else design["budget_hours"])
        start_dt = utc_now()
        deadline_dt = start_dt + dt.timedelta(hours=budget_hours)
        start_utc_str = utc_iso(start_dt)
        deadline_utc_str = utc_iso(deadline_dt)

    py_exe = args.py
    plot_py = detect_plot_python(args.plot_py, py_exe)
    verified = discover_verified_jobs(root_dir) if root_dir.exists() else {}

    resume_cmd = (
        f"PYTHONPATH={PROJECT_ROOT} {py_exe} -u -m experiments.night02.runner "
        f"--root {root_dir} --budget-hours {budget_hours} --resume"
    )

    if args.dry_run:
        print("=== Night02 Dry-Run ===")
        print(f"Root R       : {root_dir}")
        print(f"R1 Dev Dir   : {r1_dir}")
        print(f"Python       : {py_exe}")
        print(f"Plot Python  : {plot_py}")
        print(f"Phases       : {sorted(allowed_phases)}")
        print(f"Budget       : {budget_hours}h (deadline {deadline_utc_str}) | max_gib={design['max_gib']}")
        print(f"Jobs CSV SHA : {sha256_file(JOBS_CSV_PATH)} (match={sha256_file(JOBS_CSV_PATH).lower()==design['jobs_sha256'].lower()})")
        print(f"Formal Jobs  : {len(jobs)} (already verified: {sum(1 for j in jobs if j['job'] in verified)})")
        for j in jobs[:12]:
            st = "SKIP-VERIFIED" if j["job"] in verified else "PENDING"
            print(f"  [{j['order']:02d}] {st:13s} | {j['job']} | blk={j['block']:02d} h={j['half']} seed={j['seed']}")
        print(f"  ... ({len(jobs)} total formal GPU jobs; plus 4 Phase S smoke jobs)")
        return

    for sub in ("provenance", "logs", "reports", "runs", "banks", "tables", "figures", "bench", "checks"):
        (root_dir / sub).mkdir(parents=True, exist_ok=True)

    lock = ExclusiveLock(root_dir / ".runner.lock")
    lock.acquire()

    state: Dict[str, Any] = {
        "start_utc": start_utc_str,
        "deadline_utc": deadline_utc_str,
        "active_stage": "preflight",
        "active_job": None,
        "active_child_pid": None,
        "counts": {"jobs_total": len(jobs), "jobs_done": len([j for j in jobs if j["job"] in verified]), "jobs_failed": 0, "jobs_skipped": 0, "sd20_blocks": 0, "sd14_blocks": 0},
        "resources": {"elapsed_min": 0.0, "peak_vram_mib": 0.0, "new_disk_gib": 0.0},
    }
    hb = HeartbeatThread(root_dir, state, interval_sec=60)
    hb.start()
    hb.beat()

    try:
        append_ledger(root_dir, {"event": "runner_start", "resume": args.resume, "cpu_only": args.cpu_only, "phases": sorted(allowed_phases), "pid": os.getpid()})
        preflight = run_preflight(root_dir, py_exe, plot_py, design)
        append_ledger(root_dir, {"event": "preflight_done", "summary": preflight})

        if not plan_path.exists():
            plan_obj = {
                "version": design["version"],
                "root_dir": str(root_dir),
                "r1_dir": str(r1_dir),
                "start_utc": start_utc_str,
                "deadline_utc": deadline_utc_str,
                "budget_hours": budget_hours,
                "max_gib": design["max_gib"],
                "min_free_gib": design["min_free_gib"],
                "reserve_final_minutes": 75.0,
                "p_perm": list(P_PERM),
                "design": design,
                "preflight": preflight,
            }
            atomic_write_json(plan_path, plan_obj)
            plan_sha = sha256_file(plan_path)
            (root_dir / "plan.sha256").write_text(f"{plan_sha}  plan.json\n", encoding="utf-8")
        else:
            plan_sha = sha256_file(plan_path)
        write_readme(root_dir, resume_cmd, plan_sha, start_utc_str, deadline_utc_str)

        if not preflight["tests_ok"]:
            raise RuntimeError(f"Preflight tests failed: {preflight}")

        expected_ids = load_r1_expected_ids(r1_dir)
        r1_xT_hashes = collect_r1_xT_hashes(r1_dir)
        env_base = _make_base_env()
        peak_vram_global = 0.0

        # PHASE P: Known-answer check on R1 (CPU)
        if "P" in allowed_phases:
            state["active_stage"] = "phase_P"
            hb.beat()
            p_res = verify_night01_known_answers(r1_dir, root_dir / "tables" / "night01_check.csv", root_dir / "checks" / "phase_p_check.json")
            append_ledger(root_dir, {"event": "phase_p_done", "result": p_res})
            print(f"[PHASE-P] passed={p_res['passed']} checks={p_res['n_checks']} errors={p_res['errors']}", flush=True)
            if not p_res["passed"]:
                raise RuntimeError(f"Phase P known-answer verification failed: {p_res['errors']}")

        if args.cpu_only or not preflight["cuda_ok"]:
            print("[CPU-ONLY] Skipping GPU phases S, G, L; running Phase F offline analysis if banks exist.", flush=True)
            if "F" in allowed_phases:
                run_all_offline_analysis(root_dir, design, run_crossed=True, verify_sklearn_all=True)
            write_summary_md(root_dir, state, resume_cmd, is_final=True)
            return

        def _exec_one_gpu_job(job_key: str, model: str, seed: int, max_prompts: Optional[int], shard_size: int) -> Tuple[Optional[Dict[str, Any]], float, float, str]:
            nonlocal peak_vram_global
            last_err = ""
            for attempt in (1, 2):
                jname = f"{job_key}_try{attempt:02d}"
                rdir = root_dir / "runs" / model / jname
                while rdir.exists():
                    attempt += 1
                    jname = f"{job_key}_try{attempt:02d}"
                    rdir = root_dir / "runs" / model / jname
                cmd = [
                    py_exe, "-u", "scripts/run_detection.py",
                    "--model", model, "--preset", "paper", "--gen_num", "4", "--seeds", str(seed),
                    "--num_inference_steps", "50", "--t_high_idx", "0", "--t_low_idx", "-1",
                    "--mode", "x,c|x", "--normalization", "none", "--score_mode", "exact",
                    "--dtype", "bfloat16", "--prediction_type", "auto",
                    "--save_raw_pred", "--save_unet_outputs", "--shard_size", str(shard_size),
                    "--output_dir", str(root_dir / "runs"), "--run_name", jname,
                ]
                if max_prompts is not None:
                    cmd.extend(["--max_prompts", str(max_prompts)])
                state["active_job"] = jname
                hb.beat()
                append_ledger(root_dir, {"event": "job_start", "job_key": job_key, "job_name": jname, "attempt": attempt})
                res = run_gpu_monitored(cmd, root_dir / "logs" / f"{jname}.log", rdir, env_base, state)
                peak_vram_global = max(peak_vram_global, res["peak_vram_mib"])
                if res["returncode"] != 0:
                    last_err = f"rc={res['returncode']},oom={res['oom']},hung={res['hung']}"
                    append_ledger(root_dir, {"event": "job_gpu_failed", "job_name": jname, **res})
                    if res["oom"]:
                        time.sleep(15)
                        wait_for_gpu()
                    continue
                ev_p = root_dir / "reports" / f"{jname}.eval.json"
                rp_p = root_dir / "reports" / f"{jname}.replay.json"
                run_cpu_cmd([py_exe, "-B", "scripts/eval_detection.py", "--run_dir", str(rdir), "--out_json", str(ev_p)], root_dir / "logs" / f"{jname}.eval.log", env_base)
                run_cpu_cmd([py_exe, "-B", "scripts/replay_detection.py", "--run_dir", str(rdir), "--out_json", str(rp_p)], root_dir / "logs" / f"{jname}.replay.log", env_base)
                ck = verify_gpu_job(job_key, model, seed, 4, rdir, ev_p, rp_p, root_dir / "checks" / f"{jname}.check.json", expected_ids[model], max_prompts=max_prompts, returncode=0)
                append_ledger(root_dir, {"event": "job_verified", "job_key": job_key, "job_name": jname, "wall_sec": round(res["wall_sec"], 2), "online_valid": ck["online_valid"], "replay_valid": ck["replay_valid"]})
                if ck["online_valid"]:
                    return ck, res["wall_sec"], res["peak_vram_mib"], ""
                last_err = f"online_errors:{ck['online_errors']}"
            return None, 0.0, 0.0, last_err

        # PHASE S: Smoke tests (23991, 23992, max_prompts=16, shard_size=7)
        if "S" in allowed_phases:
            state["active_stage"] = "phase_S"
            hb.beat()
            smoke_checks: Dict[Tuple[str, int], Dict[str, Any]] = {}
            for model in ("sd20", "sd14"):
                for h_idx, seed in ((0, 23991), (1, 23992)):
                    jkey = f"S_{model}_b00_h{h_idx}_s{seed}"
                    if jkey in verified:
                        smoke_checks[(model, h_idx)] = verified[jkey]
                        print(f"[SKIP-VERIFIED] {jkey}", flush=True)
                        continue
                    ok_gpu, _ = wait_for_gpu()
                    if not ok_gpu:
                        raise RuntimeError("GPU unavailable for Phase S")
                    ck, ws, pv, err = _exec_one_gpu_job(jkey, model, seed, max_prompts=16, shard_size=7)
                    if ck is None:
                        raise RuntimeError(f"Phase S job {jkey} failed: {err}")
                    smoke_checks[(model, h_idx)] = ck
                    print(f"[PASS-S] {jkey} | wall={ws:.1f}s | vram={pv:.0f}MiB | online={ck['online_valid']} replay={ck['replay_valid']}", flush=True)

                # Assemble smoke 8-col bank
                if not (root_dir / "banks" / f"S_{model}_b00.meta.json").exists():
                    c0, c1 = smoke_checks[(model, 0)], smoke_checks[(model, 1)]
                    assemble_block_bank(
                        model, 0, Path(c0["run_dir"]), 23991, c0, Path(c1["run_dir"]), 23992, c1,
                        root_dir / "banks", set(), r1_xT_hashes[model], tag_prefix="S_",
                    )
            # Smoke Phase L check
            s_bench = run_phase_l_benchmark(root_dir, design, models=("sd20", "sd14"), smoke_mode=True)
            append_ledger(root_dir, {"event": "phase_s_done", "smoke_bench": s_bench})
            print(f"[PHASE-S-DONE] {s_bench}", flush=True)

        # PHASE G: 64 Formal GPU jobs + block bank assembly
        job_statuses: Dict[str, Dict[str, Any]] = {}
        model_xT_seen: Dict[str, Set[str]] = {"sd20": set(), "sd14": set()}
        # Recover existing banks & verified formal jobs
        for model in ("sd20", "sd14"):
            for mp in sorted((root_dir / "banks").glob(f"{model}_b*.meta.json")):
                if mp.name.startswith("S_"):
                    continue
                md = strict_load_json(mp)
                for cs in md["col_sources"]:
                    model_xT_seen[model].add(cs["x_T_hash"])

        formal_checks: Dict[str, Dict[str, Any]] = {}
        for j in jobs:
            if j["job"] in verified:
                ck = verified[j["job"]]
                formal_checks[j["job"]] = ck
                job_statuses[j["job"]] = {
                    "status": "replay_valid" if ck["replay_valid"] else "online_valid",
                    "online_valid": ck["online_valid"],
                    "replay_valid": ck["replay_valid"],
                    "cache_bytes": ck.get("total_cache_bytes", 0),
                    "run_dir": ck["run_dir"],
                }

        model_wall_samples: Dict[str, List[float]] = {"sd20": [], "sd14": []}
        model_disk_samples: Dict[str, List[float]] = {"sd20": [], "sd14": []}
        reserve_sec = 75.0 * 60.0
        max_disk_b = float(design["max_gib"]) * GIB
        min_free_b = float(design["min_free_gib"]) * GIB
        consec_fail: Dict[str, int] = {"sd20": 0, "sd14": 0}
        paused_model: Dict[str, str] = {}

        if "G" in allowed_phases:
            state["active_stage"] = "phase_G"
            hb.beat()
            for j in jobs:
                jkey = j["job"]
                model = j["model"]
                blk = j["block"]
                half = j["half"]
                seed = j["seed"]

                if jkey in formal_checks:
                    print(f"[SKIP-VERIFIED] {jkey}", flush=True)
                elif model in paused_model:
                    job_statuses[jkey] = {"status": "skipped", "error": f"model_paused:{paused_model[model]}"}
                    state["counts"]["jobs_skipped"] += 1
                    continue
                else:
                    # Estimate remaining block cost (2 halves if half==0, 1 half if half==1)
                    n_rem_h = 2 if half == 0 else 1
                    avg_t = (sum(model_wall_samples[model]) / len(model_wall_samples[model])) if model_wall_samples[model] else (360.0 if model == "sd20" else 220.0)
                    avg_d = (sum(model_disk_samples[model]) / len(model_disk_samples[model])) if model_disk_samples[model] else (0.85 * GIB if model == "sd20" else 0.55 * GIB)
                    est_t = 1.25 * avg_t * n_rem_h
                    est_d = 1.25 * avg_d * n_rem_h

                    rem_sec = (deadline_dt - utc_now()).total_seconds() - reserve_sec
                    cur_disk = dir_size_bytes(root_dir)
                    free_disk = shutil.disk_usage(root_dir).free

                    if rem_sec < est_t or (cur_disk + est_d) > max_disk_b or (free_disk - est_d) < min_free_b:
                        reason = f"budget_guard:rem={rem_sec:.0f}s,est_t={est_t:.0f}s,disk={(cur_disk+est_d)/GIB:.2f}GiB"
                        print(f"[SKIP-BUDGET] {jkey}: {reason}", flush=True)
                        job_statuses[jkey] = {"status": "skipped", "error": reason}
                        state["counts"]["jobs_skipped"] += 1
                        append_ledger(root_dir, {"event": "job_skipped", "job_key": jkey, "reason": reason})
                        continue

                    ok_gpu, _ = wait_for_gpu()
                    if not ok_gpu:
                        job_statuses[jkey] = {"status": "failed", "error": "gpu_wait_timeout"}
                        state["counts"]["jobs_failed"] += 1
                        continue

                    ck, ws, pv, err = _exec_one_gpu_job(jkey, model, seed, max_prompts=None, shard_size=32)
                    if ck is None:
                        job_statuses[jkey] = {"status": "failed", "error": err}
                        state["counts"]["jobs_failed"] += 1
                        consec_fail[model] += 1
                        if consec_fail[model] >= 2:
                            paused_model[model] = err
                            append_ledger(root_dir, {"event": "model_paused", "model": model, "reason": err})
                        continue

                    consec_fail[model] = 0
                    formal_checks[jkey] = ck
                    cb = float(ck.get("total_cache_bytes", 0))
                    model_wall_samples[model].append(ws)
                    model_disk_samples[model].append(cb)
                    job_statuses[jkey] = {
                        "status": "replay_valid" if ck["replay_valid"] else "online_valid",
                        "online_valid": ck["online_valid"],
                        "replay_valid": ck["replay_valid"],
                        "wall_sec": round(ws, 2),
                        "peak_vram_mib": pv,
                        "cache_bytes": int(cb),
                        "run_dir": ck["run_dir"],
                    }
                    state["counts"]["jobs_done"] = len(formal_checks)
                    print(f"[PASS-G] {jkey} | wall={ws:.1f}s | vram={pv:.0f}MiB | cache={cb/GIB:.3f}GiB | online={ck['online_valid']} replay={ck['replay_valid']}", flush=True)

                # Assemble 8-col bank when half1 completes
                if half == 1:
                    h0_key = f"G_{model}_b{blk:02d}_h0_s{seed - 1}"
                    bank_meta_p = root_dir / "banks" / f"{model}_b{blk:02d}.meta.json"
                    if h0_key in formal_checks and jkey in formal_checks and not bank_meta_p.exists():
                        c0, c1 = formal_checks[h0_key], formal_checks[jkey]
                        bm = assemble_block_bank(
                            model, blk, Path(c0["run_dir"]), seed - 1, c0, Path(c1["run_dir"]), seed, c1,
                            root_dir / "banks", model_xT_seen[model], r1_xT_hashes[model],
                        )
                        for cs in bm["col_sources"]:
                            model_xT_seen[model].add(cs["x_T_hash"])
                        append_ledger(root_dir, {"event": "bank_assembled", "model": model, "block": blk, "both_replay_valid": bm["both_replay_valid"]})
                        print(f"[BANK] Assembled {model}_b{blk:02d}.npz (both_replay_valid={bm['both_replay_valid']})", flush=True)

                    # Incremental update after every completed block
                    state["counts"]["sd20_blocks"] = len([p for p in (root_dir / "banks").glob("sd20_b*.meta.json") if not p.name.startswith("S_")])
                    state["counts"]["sd14_blocks"] = len([p for p in (root_dir / "banks").glob("sd14_b*.meta.json") if not p.name.startswith("S_")])
                    state["resources"]["elapsed_min"] = (utc_now() - start_dt).total_seconds() / 60.0
                    state["resources"]["peak_vram_mib"] = peak_vram_global
                    state["resources"]["new_disk_gib"] = dir_size_bytes(root_dir) / GIB
                    write_jobs_table(root_dir, jobs, job_statuses)
                    try:
                        run_all_offline_analysis(root_dir, design, run_crossed=False, verify_sklearn_all=False)
                        write_summary_md(root_dir, state, resume_cmd, is_final=False)
                    except Exception as exc:
                        append_ledger(root_dir, {"event": "incremental_analysis_error", "error": str(exc)})

            write_jobs_table(root_dir, jobs, job_statuses)

        # PHASE L: Native GPU score parity & latency/VRAM benchmarking
        if "L" in allowed_phases:
            state["active_stage"] = "phase_L"
            state["active_job"] = "native_bench"
            hb.beat()
            l_res = run_phase_l_benchmark(root_dir, design, models=("sd20", "sd14"), smoke_mode=False)
            append_ledger(root_dir, {"event": "phase_l_done", "summary": l_res})
            print(f"[PHASE-L-DONE] {l_res}", flush=True)

        # PHASE F: Full 10k block + 2k crossed bootstrap + sklearn cross-check + headless plots
        if "F" in allowed_phases:
            state["active_stage"] = "phase_F"
            state["active_job"] = "bootstrap_and_plots"
            hb.beat()
            f_res = run_all_offline_analysis(root_dir, design, run_crossed=True, verify_sklearn_all=True)
            append_ledger(root_dir, {"event": "phase_f_done", "summary": f_res})
            if plot_py:
                rc_p = run_cpu_cmd([plot_py, "-B", str(PROJECT_ROOT / "experiments" / "night02" / "plotting.py"), "--root", str(root_dir)], root_dir / "logs" / "plotting.log", env_base)
                append_ledger(root_dir, {"event": "plotting_done", "plot_py": plot_py, "rc": rc_p})

        state["counts"]["sd20_blocks"] = len([p for p in (root_dir / "banks").glob("sd20_b*.meta.json") if not p.name.startswith("S_")])
        state["counts"]["sd14_blocks"] = len([p for p in (root_dir / "banks").glob("sd14_b*.meta.json") if not p.name.startswith("S_")])
        state["resources"]["elapsed_min"] = (utc_now() - start_dt).total_seconds() / 60.0
        state["resources"]["peak_vram_mib"] = peak_vram_global
        state["resources"]["new_disk_gib"] = dir_size_bytes(root_dir) / GIB
        write_summary_md(root_dir, state, resume_cmd, is_final=True)
        append_ledger(root_dir, {"event": "runner_done", "counts": state["counts"], "resources": state["resources"]})
        print(f"[COMPLETE] Night02 finished. Summary: {root_dir / 'summary.md'}", flush=True)
    finally:
        hb.stop_event.set()
        lock.release()


if __name__ == "__main__":
    main()
