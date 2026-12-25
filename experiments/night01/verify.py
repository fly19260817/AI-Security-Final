"""Strict per-job verification and cross-job consistency checks for Night01."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, load_prompts, make_prompt_id
from anisotropy_mem.io_utils import atomic_write_json, sha256_file
from experiments.night01.plan import MODEL_EXPECTED_SPECS, PARITY_THRESHOLDS, JobSpec


def _reject_non_standard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def strict_load_json(path: Path) -> Any:
    """Parse JSON strictly rejecting NaN, Infinity, and -Infinity."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_non_standard_json_constant)


def _prompt_list_sha256(prompts: List[str]) -> str:
    h = hashlib.sha256()
    for p in prompts:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _verify_scalar_tensor(
    path: Path,
    expected_sha: Optional[str],
    expected_rows: int,
    expected_gen_num: int,
    label: str,
) -> Tuple[Optional[torch.Tensor], List[str]]:
    errors: List[str] = []
    if not path.exists():
        return None, [f"missing_file:{label}:{path.name}"]
    if expected_sha is None:
        errors.append(f"missing_manifest_sha:{label}:{path.name}")
    else:
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            errors.append(f"sha_mismatch:{label}:{path.name}:expected={expected_sha}:actual={actual_sha}")
    try:
        t = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return None, errors + [f"load_failed:{label}:{exc}"]
    if not isinstance(t, torch.Tensor):
        return None, errors + [f"not_tensor:{label}:{type(t).__name__}"]
    if tuple(t.shape) != (expected_rows, expected_gen_num):
        errors.append(f"shape_mismatch:{label}:expected={(expected_rows, expected_gen_num)}:actual={tuple(t.shape)}")
    if not torch.isfinite(t).all():
        errors.append(f"non_finite:{label}")
    return t, errors


def _verify_split_shards(
    run_dir: Path,
    split_meta: Dict[str, Any],
    expected_sample_ids: List[str],
    expected_gen_num: int,
    expected_dtype_str: str,
) -> Dict[str, Any]:
    """Stream-verify all shards in a split without holding all shards in RAM."""
    errors: List[str] = []
    split_dir = run_dir / split_meta["dir"]
    shards = split_meta.get("shards", [])
    seen_rows: List[int] = []
    seen_ids: List[str] = []
    total_bytes = 0
    x_T_first_hash: Optional[str] = None
    x_T_shape: Optional[List[int]] = None
    x_T_all_equal_within_split = True
    n4_distinct_ok: Optional[bool] = None
    first_x_T_ref: Optional[torch.Tensor] = None

    for sm in shards:
        spath = split_dir / sm["filename"]
        if not spath.exists():
            errors.append(f"missing_shard:{spath}")
            continue
        actual_sha = sha256_file(spath)
        if actual_sha != sm["sha256"]:
            errors.append(f"shard_sha_mismatch:{spath.name}")
        total_bytes += spath.stat().st_size

        try:
            shard = torch.load(spath, map_location="cpu", weights_only=True)
        except Exception as exc:
            errors.append(f"shard_load_failed:{spath.name}:{exc}")
            continue

        for req_key in (
            "schema_version", "sample_ids", "row_indices",
            "uncond_high", "cond_high", "uncond_low", "cond_low", "x_T",
            "x_T_shared", "model_input_high_equals_x_T", "model_input_low_equals_x_T",
        ):
            if req_key not in shard:
                errors.append(f"shard_missing_key:{spath.name}:{req_key}")

        if errors:
            continue

        uc_h = shard["uncond_high"]
        c_h = shard["cond_high"]
        uc_l = shard["uncond_low"]
        c_l = shard["cond_low"]
        x_T = shard["x_T"]
        sids = list(shard["sample_ids"])
        rows = shard["row_indices"].tolist()

        if len(sids) != sm["num_prompts"]:
            errors.append(f"shard_num_prompts_mismatch:{spath.name}:{len(sids)}!={sm['num_prompts']}")
        if list(uc_h.shape) != sm["output_shape"] or not (uc_h.shape == c_h.shape == uc_l.shape == c_l.shape):
            errors.append(f"shard_output_shape_mismatch:{spath.name}:{list(uc_h.shape)}")
        if uc_h.shape[0] != len(sids) or uc_h.shape[1] != expected_gen_num:
            errors.append(f"shard_batch_or_n_mismatch:{spath.name}:{tuple(uc_h.shape)}")
        if str(uc_h.dtype) != expected_dtype_str:
            errors.append(f"shard_output_dtype_mismatch:{spath.name}:{uc_h.dtype}!={expected_dtype_str}")
        if str(x_T.dtype) != expected_dtype_str:
            errors.append(f"shard_xT_dtype_mismatch:{spath.name}:{x_T.dtype}!={expected_dtype_str}")

        for name, ten in (("uncond_high", uc_h), ("cond_high", c_h), ("uncond_low", uc_l), ("cond_low", c_l), ("x_T", x_T)):
            if not torch.isfinite(ten).all():
                errors.append(f"shard_non_finite:{spath.name}:{name}")

        if not shard["model_input_high_equals_x_T"]:
            if "model_input_high" not in shard or not torch.isfinite(shard["model_input_high"]).all():
                errors.append(f"shard_invalid_model_input_high:{spath.name}")
        if not shard["model_input_low_equals_x_T"]:
            if "model_input_low" not in shard or not torch.isfinite(shard["model_input_low"]).all():
                errors.append(f"shard_invalid_model_input_low:{spath.name}")

        # Inspect x_T consistency and n=4 distinctness
        sample_xT = x_T if bool(shard["x_T_shared"]) else x_T[0]
        if first_x_T_ref is None:
            first_x_T_ref = sample_xT.clone()
            x_T_shape = list(sample_xT.shape)
            x_T_first_hash = hashlib.sha256(sample_xT.float().contiguous().numpy().tobytes()).hexdigest()[:16]
            if expected_gen_num > 1:
                all_same = all(torch.equal(sample_xT[0], sample_xT[k]) for k in range(1, expected_gen_num))
                n4_distinct_ok = not all_same
                if all_same:
                    errors.append(f"n_noise_all_identical:{spath.name}")
        else:
            if bool(shard["x_T_shared"]):
                if not torch.equal(first_x_T_ref, x_T):
                    x_T_all_equal_within_split = False
            else:
                for b in range(x_T.shape[0]):
                    if not torch.equal(first_x_T_ref, x_T[b]):
                        x_T_all_equal_within_split = False
                        break

        seen_rows.extend(rows)
        seen_ids.extend(sids)

    expected_rows = list(range(len(expected_sample_ids)))
    if seen_rows != expected_rows:
        errors.append(f"row_coverage_mismatch:got={len(seen_rows)}:expected={len(expected_rows)}")
    if seen_ids != expected_sample_ids:
        errors.append("sample_ids_order_mismatch")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "num_shards": len(shards),
        "total_bytes": total_bytes,
        "x_T_shape": x_T_shape,
        "x_T_sha256_prefix": x_T_first_hash,
        "x_T_all_equal_within_split": x_T_all_equal_within_split,
        "n_gt_1_distinct_ok": n4_distinct_ok,
    }


def _compute_parity_diagnostics(
    run_dir: Path,
    manifest: Dict[str, Any],
    seed: int,
    eval_data: Dict[str, Any],
    replay_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Save diagnostic info (boundary sample IDs, metric diffs) when parity fails."""
    sf = manifest["seed_files"][str(seed)]
    g1 = float(manifest["gamma_1"])
    g2 = float(manifest["gamma_2"])
    mn = torch.load(run_dir / sf["mem_norm"], map_location="cpu", weights_only=True).float().mean(dim=1).numpy()
    mc = torch.load(run_dir / sf["mem_cosine"], map_location="cpu", weights_only=True).float().mean(dim=1).numpy()
    nn = torch.load(run_dir / sf["nmem_norm"], map_location="cpu", weights_only=True).float().mean(dim=1).numpy()
    nc = torch.load(run_dir / sf["nmem_cosine"], map_location="cpu", weights_only=True).float().mean(dim=1).numpy()
    mem_scores = g1 * mc + g2 * mn
    nmem_scores = g1 * nc + g2 * nn
    nmem_ids = list(manifest["nmem_sample_ids"])
    mem_ids = list(manifest["mem_sample_ids"])
    # Top 10 negative scores (around 1% FPR boundary)
    top_neg_idx = np.argsort(nmem_scores)[::-1][:10]
    boundary_neg = [
        {"row": int(i), "sample_id": nmem_ids[int(i)], "score": float(nmem_scores[int(i)])}
        for i in top_neg_idx
    ]
    eval_r = eval_data["results"][0]["combined"]
    rep_r = replay_data["results"][0]["combined"]
    th = eval_r["operating_points"]["strict_le"]["1%"]["threshold"]
    boundary_pos = []
    if th is not None:
        dist = np.abs(mem_scores - float(th))
        near_pos_idx = np.argsort(dist)[:10]
        boundary_pos = [
            {"row": int(i), "sample_id": mem_ids[int(i)], "score": float(mem_scores[int(i)])}
            for i in near_pos_idx
        ]
    return {
        "eval_auc": float(eval_r["auc"]),
        "replay_auc": float(rep_r["auc"]),
        "eval_strict_tpr1": float(eval_r["tpr_1fpr"]),
        "replay_strict_tpr1": float(rep_r["tpr_1fpr"]),
        "top10_nmem_boundary": boundary_neg,
        "near_threshold_mem_boundary": boundary_pos,
    }


def verify_job(
    job: JobSpec,
    run_dir: Path,
    eval_json_path: Path,
    replay_json_path: Path,
    check_out_path: Path,
    returncode: int = 0,
) -> Dict[str, Any]:
    """Run all Section 4 pass checks and atomically write <JOB>.check.json."""
    online_errors: List[str] = []
    replay_errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {}

    if returncode != 0:
        online_errors.append(f"nonzero_returncode:{returncode}")

    if not run_dir.exists():
        online_errors.append(f"missing_run_dir:{run_dir}")
    if (run_dir / ".incomplete").exists():
        online_errors.append("incomplete_marker_present")

    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.json"
    manifest: Optional[Dict[str, Any]] = None
    summary: Optional[Dict[str, Any]] = None
    eval_data: Optional[Dict[str, Any]] = None
    replay_data: Optional[Dict[str, Any]] = None

    if not manifest_path.exists():
        online_errors.append("missing_manifest_json")
    else:
        try:
            manifest = strict_load_json(manifest_path)
        except Exception as exc:
            online_errors.append(f"invalid_manifest_json:{exc}")

    if not summary_path.exists():
        online_errors.append("missing_summary_json")
    else:
        try:
            summary = strict_load_json(summary_path)
        except Exception as exc:
            online_errors.append(f"invalid_summary_json:{exc}")

    if not eval_json_path.exists():
        online_errors.append(f"missing_eval_json:{eval_json_path.name}")
    else:
        try:
            eval_data = strict_load_json(eval_json_path)
        except Exception as exc:
            online_errors.append(f"invalid_eval_json:{exc}")

    if not replay_json_path.exists():
        replay_errors.append(f"missing_replay_json:{replay_json_path.name}")
    else:
        try:
            replay_data = strict_load_json(replay_json_path)
        except Exception as exc:
            replay_errors.append(f"invalid_replay_json:{exc}")

    if manifest is not None:
        exp_model = MODEL_EXPECTED_SPECS[job.model]
        spec = MODEL_SPECS[job.model]
        if manifest.get("status") != "completed":
            online_errors.append(f"manifest_status:{manifest.get('status')}")
        if manifest.get("model") != job.model:
            online_errors.append(f"model_mismatch:{manifest.get('model')}!={job.model}")
        if manifest.get("gen_num") != job.gen_num:
            online_errors.append(f"gen_num_mismatch:{manifest.get('gen_num')}!={job.gen_num}")
        if manifest.get("seeds") != [job.seed]:
            online_errors.append(f"seeds_mismatch:{manifest.get('seeds')}!={[job.seed]}")
        if manifest.get("dtype") != job.dtype:
            online_errors.append(f"dtype_mismatch:{manifest.get('dtype')}!={job.dtype}")
        if manifest.get("prediction_type") != exp_model["prediction_type"]:
            online_errors.append(
                f"prediction_type_mismatch:{manifest.get('prediction_type')}!={exp_model['prediction_type']}"
            )
        if manifest.get("t_high") != job.expected_t_high:
            online_errors.append(f"t_high_mismatch:{manifest.get('t_high')}!={job.expected_t_high}")
        if manifest.get("t_low") != job.expected_t_low:
            online_errors.append(f"t_low_mismatch:{manifest.get('t_low')}!={job.expected_t_low}")
        for k in ("alpha_bar_high", "alpha_bar_low"):
            v = manifest.get(k)
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                online_errors.append(f"invalid_{k}:{v}")

        wi = manifest.get("weight_identity") or {}
        if not wi.get("is_local") or not wi.get("config_sha256"):
            online_errors.append(f"invalid_weight_identity:{wi}")

        # Verify prompt content SHA & ordered sample IDs against source prompt files
        exp_mem_prompts = load_prompts(spec.mem_prompts, job.max_prompts)
        exp_nmem_prompts = load_prompts(spec.nmem_prompts, job.max_prompts)
        exp_mem_sha = _prompt_list_sha256(exp_mem_prompts)
        exp_nmem_sha = _prompt_list_sha256(exp_nmem_prompts)
        exp_mem_ids = [make_prompt_id(p) for p in exp_mem_prompts]
        exp_nmem_ids = [make_prompt_id(p) for p in exp_nmem_prompts]

        if manifest.get("mem_prompts_content_sha256") != exp_mem_sha:
            online_errors.append("mem_prompts_content_sha_mismatch")
        if manifest.get("nmem_prompts_content_sha256") != exp_nmem_sha:
            online_errors.append("nmem_prompts_content_sha_mismatch")
        if manifest.get("mem_sample_ids") != exp_mem_ids:
            online_errors.append("mem_sample_ids_mismatch")
        if manifest.get("nmem_sample_ids") != exp_nmem_ids:
            online_errors.append("nmem_sample_ids_mismatch")

        # Verify all scalar tensors & SHA-256
        file_sha = manifest.get("file_sha256") or {}
        sf = (manifest.get("seed_files") or {}).get(str(job.seed), {})
        scalar_keys = [
            ("mem_norm", len(exp_mem_prompts)),
            ("mem_cosine", len(exp_mem_prompts)),
            ("nmem_norm", len(exp_nmem_prompts)),
            ("nmem_cosine", len(exp_nmem_prompts)),
            ("mem_raw_norm", len(exp_mem_prompts)),
            ("mem_raw_cosine", len(exp_mem_prompts)),
            ("nmem_raw_norm", len(exp_nmem_prompts)),
            ("nmem_raw_cosine", len(exp_nmem_prompts)),
        ]
        for k, n_rows in scalar_keys:
            fname = sf.get(k)
            if not fname:
                online_errors.append(f"missing_seed_file_key:{k}")
                continue
            _, errs = _verify_scalar_tensor(run_dir / fname, file_sha.get(fname), n_rows, job.gen_num, k)
            online_errors.extend(errs)

        # Verify F1 prediction shards (streaming)
        preds = manifest.get("predictions") or {}
        seed_pred = (preds.get("by_seed") or {}).get(str(job.seed))
        if not seed_pred:
            replay_errors.append("missing_predictions_by_seed")
        else:
            dtype_str = f"torch.{job.dtype}"
            mem_shard_check = _verify_split_shards(
                run_dir, seed_pred["mem"], exp_mem_ids, job.gen_num, dtype_str
            )
            nmem_shard_check = _verify_split_shards(
                run_dir, seed_pred["nmem"], exp_nmem_ids, job.gen_num, dtype_str
            )
            details["mem_shards"] = mem_shard_check
            details["nmem_shards"] = nmem_shard_check
            if not mem_shard_check["ok"]:
                replay_errors.extend([f"mem:{e}" for e in mem_shard_check["errors"]])
            if not nmem_shard_check["ok"]:
                replay_errors.extend([f"nmem:{e}" for e in nmem_shard_check["errors"]])
            if (
                mem_shard_check.get("x_T_sha256_prefix") is not None
                and nmem_shard_check.get("x_T_sha256_prefix") is not None
                and mem_shard_check["x_T_sha256_prefix"] != nmem_shard_check["x_T_sha256_prefix"]
            ):
                replay_errors.append("x_T_mem_vs_nmem_mismatch")

    # Cross-check summary vs eval vs replay
    if summary is not None and eval_data is not None:
        s_comb = summary["runs"][0]["combined"]
        e_comb = eval_data["results"][0]["combined"]
        for metric_k in ("auc", "tpr_1fpr", "upstream_tpr_1fpr"):
            if abs(float(s_comb[metric_k]) - float(e_comb[metric_k])) > 1e-12:
                online_errors.append(f"summary_vs_eval_mismatch:{metric_k}")

    parity_diag: Optional[Dict[str, Any]] = None
    if replay_data is not None:
        r_res = replay_data["results"][0]
        opc = r_res.get("online_parity_check")
        details["online_parity_check"] = opc
        if opc is None:
            replay_errors.append("missing_online_parity_check")
        else:
            if float(opc["max_abs_diff_overall"]) > PARITY_THRESHOLDS["max_abs_diff_overall"]:
                replay_errors.append(
                    f"parity_max_abs_diff_exceeded:{opc['max_abs_diff_overall']:.3e}>{PARITY_THRESHOLDS['max_abs_diff_overall']}"
                )
            if float(opc["auc_abs_diff"]) > PARITY_THRESHOLDS["auc_abs_diff"]:
                replay_errors.append(
                    f"parity_auc_diff_exceeded:{opc['auc_abs_diff']:.3e}>{PARITY_THRESHOLDS['auc_abs_diff']}"
                )
            if not bool(opc["strict_tpr1_match"]):
                replay_errors.append("parity_strict_tpr1_mismatch")
            if not bool(opc["upstream_tpr1_match"]):
                replay_errors.append("parity_upstream_tpr1_mismatch")

        if eval_data is not None and manifest is not None:
            e_comb = eval_data["results"][0]["combined"]
            r_comb = r_res["combined"]
            details["eval_vs_replay"] = {
                "auc_abs_diff": abs(float(e_comb["auc"]) - float(r_comb["auc"])),
                "strict_tpr1_match": float(e_comb["tpr_1fpr"]) == float(r_comb["tpr_1fpr"]),
                "upstream_tpr1_match": float(e_comb["upstream_tpr_1fpr"]) == float(r_comb["upstream_tpr_1fpr"]),
            }
            if replay_errors:
                parity_diag = _compute_parity_diagnostics(run_dir, manifest, job.seed, eval_data, replay_data)

    online_valid = len(online_errors) == 0
    replay_valid = online_valid and len(replay_errors) == 0

    check_report = {
        "job_key": job.job_key,
        "phase": job.phase,
        "model": job.model,
        "gen_num": job.gen_num,
        "seed": job.seed,
        "t_high": job.expected_t_high,
        "t_low": job.expected_t_low,
        "config_hash": job.config_hash(),
        "run_dir": str(run_dir),
        "returncode": returncode,
        "online_valid": online_valid,
        "replay_valid": replay_valid,
        "passed": online_valid and replay_valid,
        "online_errors": online_errors,
        "replay_errors": replay_errors,
        "warnings": warnings,
        "details": details,
        "parity_diagnostics": parity_diag,
        "manifest_meta": (
            {
                "t_high": manifest.get("t_high"),
                "t_low": manifest.get("t_low"),
                "alpha_bar_high": manifest.get("alpha_bar_high"),
                "alpha_bar_low": manifest.get("alpha_bar_low"),
                "prediction_type": manifest.get("prediction_type"),
                "weight_config_sha256": (manifest.get("weight_identity") or {}).get("config_sha256"),
                "mem_prompts_content_sha256": manifest.get("mem_prompts_content_sha256"),
                "nmem_prompts_content_sha256": manifest.get("nmem_prompts_content_sha256"),
                "total_cache_bytes": (manifest.get("predictions") or {}).get("total_cache_bytes", 0),
                "cache_io_time_sec": (manifest.get("predictions") or {}).get("cache_io_time_sec", 0.0),
            }
            if manifest
            else None
        ),
    }
    atomic_write_json(check_out_path, check_report)
    return check_report


def _load_first_xT(run_dir: Path, seed: int, split: str = "mem") -> torch.Tensor:
    manifest = strict_load_json(run_dir / "manifest.json")
    smeta = manifest["predictions"]["by_seed"][str(seed)][split]
    spath = run_dir / smeta["dir"] / smeta["shards"][0]["filename"]
    shard = torch.load(spath, map_location="cpu", weights_only=True)
    x_T = shard["x_T"]
    return x_T if bool(shard.get("x_T_shared", False)) else x_T[0]


def compare_xT_between_runs(run_a: Path, run_b: Path, seed: int) -> Dict[str, Any]:
    """Compare x_T between two runs (same seed; works for same n or n=1 vs n=4)."""
    xa = _load_first_xT(run_a, seed, "mem")
    xb = _load_first_xT(run_b, seed, "mem")
    same_shape = tuple(xa.shape) == tuple(xb.shape)
    if same_shape:
        exact_eq = bool(torch.equal(xa, xb))
        max_diff = float((xa.float() - xb.float()).abs().max().item())
        return {
            "same_shape": True,
            "shape_a": list(xa.shape),
            "shape_b": list(xb.shape),
            "exact_equal": exact_eq,
            "max_abs_diff": max_diff,
        }
    # Different n: check whether prefix [0] matches without assuming it should
    exact_prefix0 = bool(torch.equal(xa[0], xb[0]))
    max_diff_prefix0 = float((xa[0].float() - xb[0].float()).abs().max().item())
    return {
        "same_shape": False,
        "shape_a": list(xa.shape),
        "shape_b": list(xb.shape),
        "prefix0_exact_equal": exact_prefix0,
        "prefix0_max_abs_diff": max_diff_prefix0,
    }


def verify_cross_t_high_consistency(run_L1: Path, run_L41: Path, seed: int) -> Dict[str, Any]:
    """Verify A(L1) vs D(L41) share identical x_T and matching uncond_high, cond_high, N by sample_id."""
    m1 = strict_load_json(run_L1 / "manifest.json")
    m41 = strict_load_json(run_L41 / "manifest.json")
    out: Dict[str, Any] = {"seed": seed, "splits": {}}

    for split in ("mem", "nmem"):
        # Index L41 shards by sample_id -> (shard_path, local_idx)
        smeta41 = m41["predictions"]["by_seed"][str(seed)][split]
        dir41 = run_L41 / smeta41["dir"]
        id_to_loc41: Dict[str, Tuple[Path, int]] = {}
        for sm in smeta41["shards"]:
            sp = dir41 / sm["filename"]
            sh = torch.load(sp, map_location="cpu", weights_only=True)
            for idx, sid in enumerate(sh["sample_ids"]):
                id_to_loc41[sid] = (sp, idx)

        smeta1 = m1["predictions"]["by_seed"][str(seed)][split]
        dir1 = run_L1 / smeta1["dir"]
        max_xT_diff = 0.0
        max_uch_diff = 0.0
        max_ch_diff = 0.0
        missing_ids = 0
        checked = 0

        cached_sp41: Optional[Path] = None
        cached_sh41: Optional[Dict[str, Any]] = None

        for sm in smeta1["shards"]:
            sh1 = torch.load(dir1 / sm["filename"], map_location="cpu", weights_only=True)
            x1_shared = bool(sh1.get("x_T_shared", False))
            for idx1, sid in enumerate(sh1["sample_ids"]):
                if sid not in id_to_loc41:
                    missing_ids += 1
                    continue
                sp41, idx41 = id_to_loc41[sid]
                if cached_sp41 != sp41:
                    cached_sh41 = torch.load(sp41, map_location="cpu", weights_only=True)
                    cached_sp41 = sp41
                assert cached_sh41 is not None
                x41_shared = bool(cached_sh41.get("x_T_shared", False))
                xt1 = sh1["x_T"] if x1_shared else sh1["x_T"][idx1]
                xt41 = cached_sh41["x_T"] if x41_shared else cached_sh41["x_T"][idx41]
                max_xT_diff = max(max_xT_diff, float((xt1.float() - xt41.float()).abs().max().item()))
                max_uch_diff = max(
                    max_uch_diff,
                    float((sh1["uncond_high"][idx1].float() - cached_sh41["uncond_high"][idx41].float()).abs().max().item()),
                )
                max_ch_diff = max(
                    max_ch_diff,
                    float((sh1["cond_high"][idx1].float() - cached_sh41["cond_high"][idx41].float()).abs().max().item()),
                )
                checked += 1

        # Compare N scalars
        sf1 = m1["seed_files"][str(seed)]
        sf41 = m41["seed_files"][str(seed)]
        n1 = torch.load(run_L1 / sf1[f"{split}_norm"], map_location="cpu", weights_only=True).float()
        n41 = torch.load(run_L41 / sf41[f"{split}_norm"], map_location="cpu", weights_only=True).float()
        max_N_diff = float((n1 - n41).abs().max().item()) if n1.shape == n41.shape else float("nan")

        out["splits"][split] = {
            "checked": checked,
            "missing_ids": missing_ids,
            "max_xT_diff": max_xT_diff,
            "max_uncond_high_diff": max_uch_diff,
            "max_cond_high_diff": max_ch_diff,
            "max_N_diff": max_N_diff if math.isfinite(max_N_diff) else None,
        }
    return out
