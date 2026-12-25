"""Job verification and 8-column block bank assembly for Night02 (no pickle, strict SHA-256)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from anisotropy_mem.io_utils import atomic_write_json, sha256_file
from experiments.night02.metrics import compute_binary_metrics

MODEL_SPECS_EXPECTED: Dict[str, Dict[str, Any]] = {
    "sd14": {"prediction_type": "epsilon", "n_mem": 500, "n_nmem": 500, "gamma": 2.0},
    "sd20": {"prediction_type": "v_prediction", "n_mem": 219, "n_nmem": 500, "gamma": 0.1},
}

PARITY_MAX_ABS_DIFF = 1e-4
PARITY_AUC_ABS_DIFF = 1e-6


def _reject_nan_inf(token: str) -> Any:
    raise ValueError(f"Forbidden non-standard JSON constant: {token!r}")


def strict_load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nan_inf)


def tensor_col_hashes(x_T: torch.Tensor) -> List[str]:
    """Compute deterministic SHA-256 prefix for each noise column k in [n, C, H, W]."""
    arr = x_T.detach().cpu().float().contiguous().numpy()
    return [hashlib.sha256(arr[k].tobytes()).hexdigest()[:24] for k in range(arr.shape[0])]


def load_r1_expected_ids(r1_dir: Path) -> Dict[str, Dict[str, List[str]]]:
    """Load canonical ordered mem/nmem sample_ids from R1 manifests for exact alignment."""
    out: Dict[str, Dict[str, List[str]]] = {}
    for model in ("sd14", "sd20"):
        mpath = r1_dir / "runs" / model / f"A_{model}_n4_s42_L1_try01" / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Cannot find R1 reference manifest: {mpath}")
        m = strict_load_json(mpath)
        out[model] = {
            "mem": list(m["mem_sample_ids"]),
            "nmem": list(m["nmem_sample_ids"]),
        }
    return out


def collect_r1_xT_hashes(r1_dir: Path) -> Dict[str, Set[str]]:
    """Collect all per-column x_T hashes from R1 A/E n=4 runs to verify zero overlap."""
    res: Dict[str, Set[str]] = {"sd14": set(), "sd20": set()}
    for model in ("sd14", "sd20"):
        mdir = r1_dir / "runs" / model
        if not mdir.exists():
            continue
        for run_dir in sorted(mdir.iterdir()):
            mpath = run_dir / "manifest.json"
            if not mpath.exists():
                continue
            m = strict_load_json(mpath)
            preds = (m.get("predictions") or {}).get("by_seed") or {}
            for s_str, smeta in preds.items():
                shards = smeta["mem"]["shards"]
                if not shards:
                    continue
                sp = run_dir / smeta["mem"]["dir"] / shards[0]["filename"]
                if not sp.exists():
                    continue
                sh = torch.load(sp, map_location="cpu", weights_only=True)
                xt = sh["x_T"] if bool(sh.get("x_T_shared", False)) else sh["x_T"][0]
                res[model].update(tensor_col_hashes(xt))
    return res


def _verify_split_shards(
    run_dir: Path,
    split_meta: Dict[str, Any],
    expected_ids: List[str],
    expected_gen_num: int,
    expected_dtype_str: str = "torch.bfloat16",
) -> Dict[str, Any]:
    errors: List[str] = []
    split_dir = run_dir / split_meta["dir"]
    shards = split_meta.get("shards", [])
    seen_rows: List[int] = []
    seen_ids: List[str] = []
    total_bytes = 0
    first_xT: Optional[torch.Tensor] = None
    col_hashes: List[str] = []
    xT_all_equal = True

    for sm in shards:
        sp = split_dir / sm["filename"]
        if not sp.exists():
            errors.append(f"missing_shard:{sp.name}")
            continue
        if sha256_file(sp) != sm["sha256"]:
            errors.append(f"shard_sha_mismatch:{sp.name}")
        total_bytes += sp.stat().st_size
        try:
            sh = torch.load(sp, map_location="cpu", weights_only=True)
        except Exception as exc:
            errors.append(f"shard_load_failed:{sp.name}:{exc}")
            continue

        for req in ("uncond_high", "cond_high", "uncond_low", "cond_low", "x_T", "sample_ids", "row_indices"):
            if req not in sh:
                errors.append(f"shard_missing_key:{sp.name}:{req}")
        if errors:
            continue

        uc_h, c_h, uc_l, c_l, xT = sh["uncond_high"], sh["cond_high"], sh["uncond_low"], sh["cond_low"], sh["x_T"]
        sids = list(sh["sample_ids"])
        ridxs = sh["row_indices"].tolist()

        if len(sids) != sm["num_prompts"] or list(uc_h.shape) != sm["output_shape"]:
            errors.append(f"shard_shape_mismatch:{sp.name}")
        if uc_h.shape[1] != expected_gen_num or str(uc_h.dtype) != expected_dtype_str:
            errors.append(f"shard_n_or_dtype_mismatch:{sp.name}")
        for nm, ten in (("uc_h", uc_h), ("c_h", c_h), ("uc_l", uc_l), ("c_l", c_l), ("x_T", xT)):
            if not torch.isfinite(ten).all():
                errors.append(f"shard_non_finite:{sp.name}:{nm}")

        ref_xt = xT if bool(sh.get("x_T_shared", False)) else xT[0]
        if first_xT is None:
            first_xT = ref_xt.clone()
            col_hashes = tensor_col_hashes(first_xT)
            if len(set(col_hashes)) != expected_gen_num:
                errors.append(f"duplicate_xT_columns_within_run:{sp.name}")
        else:
            if bool(sh.get("x_T_shared", False)):
                if not torch.equal(first_xT, xT):
                    xT_all_equal = False
            else:
                for b in range(xT.shape[0]):
                    if not torch.equal(first_xT, xT[b]):
                        xT_all_equal = False
                        break

        seen_rows.extend(ridxs)
        seen_ids.extend(sids)

    if seen_rows != list(range(len(expected_ids))):
        errors.append(f"row_coverage_mismatch:got={len(seen_rows)}:exp={len(expected_ids)}")
    if seen_ids != expected_ids:
        errors.append("sample_ids_order_mismatch")
    if not xT_all_equal:
        errors.append("xT_not_constant_across_prompts")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "num_shards": len(shards),
        "total_bytes": total_bytes,
        "col_xT_hashes": col_hashes,
        "xT_all_equal_within_split": xT_all_equal,
    }


def verify_gpu_job(
    job_key: str,
    model: str,
    seed: int,
    gen_num: int,
    run_dir: Path,
    eval_json_path: Path,
    replay_json_path: Path,
    check_out_path: Path,
    expected_ids: Dict[str, List[str]],
    max_prompts: Optional[int] = None,
    returncode: int = 0,
) -> Dict[str, Any]:
    """Verify a Night02 GPU job and atomically write <JOB>.check.json."""
    online_errors: List[str] = []
    replay_errors: List[str] = []
    details: Dict[str, Any] = {}

    if returncode != 0:
        online_errors.append(f"nonzero_returncode:{returncode}")
    if not run_dir.exists():
        online_errors.append(f"missing_run_dir:{run_dir}")
    if (run_dir / ".incomplete").exists():
        online_errors.append("incomplete_marker_present")

    exp_mem_ids = expected_ids["mem"][:max_prompts] if max_prompts else expected_ids["mem"]
    exp_nmem_ids = expected_ids["nmem"][:max_prompts] if max_prompts else expected_ids["nmem"]

    manifest = summary = eval_d = replay_d = None
    for nm, p, err_list in (
        ("manifest", run_dir / "manifest.json", online_errors),
        ("summary", run_dir / "summary.json", online_errors),
        ("eval", eval_json_path, online_errors),
        ("replay", replay_json_path, replay_errors),
    ):
        if not p.exists():
            err_list.append(f"missing_{nm}_json")
        else:
            try:
                val = strict_load_json(p)
                if nm == "manifest":
                    manifest = val
                elif nm == "summary":
                    summary = val
                elif nm == "eval":
                    eval_d = val
                else:
                    replay_d = val
            except Exception as exc:
                err_list.append(f"invalid_{nm}_json:{exc}")

    col_xT_hashes: List[str] = []
    if manifest is not None:
        exp_m = MODEL_SPECS_EXPECTED[model]
        if manifest.get("status") != "completed":
            online_errors.append(f"manifest_status:{manifest.get('status')}")
        if manifest.get("model") != model:
            online_errors.append(f"model_mismatch:{manifest.get('model')}")
        if manifest.get("gen_num") != gen_num:
            online_errors.append(f"gen_num_mismatch:{manifest.get('gen_num')}")
        if manifest.get("seeds") != [seed]:
            online_errors.append(f"seeds_mismatch:{manifest.get('seeds')}")
        if manifest.get("dtype") != "bfloat16":
            online_errors.append(f"dtype_mismatch:{manifest.get('dtype')}")
        if manifest.get("prediction_type") != exp_m["prediction_type"]:
            online_errors.append(f"prediction_type_mismatch:{manifest.get('prediction_type')}")
        if manifest.get("t_high") != 981 or manifest.get("t_low") != 1:
            online_errors.append(f"timesteps_mismatch:{manifest.get('t_high')}/{manifest.get('t_low')}")
        if manifest.get("mem_sample_ids") != exp_mem_ids:
            online_errors.append("mem_sample_ids_mismatch_vs_r1")
        if manifest.get("nmem_sample_ids") != exp_nmem_ids:
            online_errors.append("nmem_sample_ids_mismatch_vs_r1")

        file_sha = manifest.get("file_sha256") or {}
        sf = (manifest.get("seed_files") or {}).get(str(seed), {})
        for k, n_rows in (
            ("mem_norm", len(exp_mem_ids)),
            ("mem_cosine", len(exp_mem_ids)),
            ("nmem_norm", len(exp_nmem_ids)),
            ("nmem_cosine", len(exp_nmem_ids)),
        ):
            fn = sf.get(k)
            if not fn or not (run_dir / fn).exists():
                online_errors.append(f"missing_scalar:{k}")
                continue
            if file_sha.get(fn) != sha256_file(run_dir / fn):
                online_errors.append(f"scalar_sha_mismatch:{k}")
            t = torch.load(run_dir / fn, map_location="cpu", weights_only=True)
            if tuple(t.shape) != (n_rows, gen_num) or not torch.isfinite(t).all():
                online_errors.append(f"scalar_shape_or_finite_error:{k}")

        # Verify shards
        preds = (manifest.get("predictions") or {}).get("by_seed") or {}
        spred = preds.get(str(seed))
        if not spred:
            replay_errors.append("missing_predictions_shards")
        else:
            mc = _verify_split_shards(run_dir, spred["mem"], exp_mem_ids, gen_num)
            nc = _verify_split_shards(run_dir, spred["nmem"], exp_nmem_ids, gen_num)
            details["mem_shards"] = mc
            details["nmem_shards"] = nc
            if not mc["ok"]:
                online_errors.extend([f"mem_shard:{e}" for e in mc["errors"]])
            if not nc["ok"]:
                online_errors.extend([f"nmem_shard:{e}" for e in nc["errors"]])
            if mc["col_xT_hashes"] != nc["col_xT_hashes"]:
                online_errors.append("xT_mem_vs_nmem_mismatch")
            col_xT_hashes = mc["col_xT_hashes"]

    if summary is not None and eval_d is not None:
        sc = summary["runs"][0]["combined"]
        ec = eval_d["results"][0]["combined"]
        for mk in ("auc", "tpr_1fpr", "upstream_tpr_1fpr"):
            if abs(float(sc[mk]) - float(ec[mk])) > 1e-12:
                online_errors.append(f"summary_vs_eval_mismatch:{mk}")

    if replay_d is not None:
        opc = replay_d["results"][0].get("online_parity_check")
        details["online_parity_check"] = opc
        if opc is None:
            replay_errors.append("missing_online_parity_check")
        else:
            if float(opc["max_abs_diff_overall"]) > PARITY_MAX_ABS_DIFF:
                replay_errors.append(f"parity_max_abs_diff:{opc['max_abs_diff_overall']:.3e}")
            if float(opc["auc_abs_diff"]) > PARITY_AUC_ABS_DIFF:
                replay_errors.append(f"parity_auc_diff:{opc['auc_abs_diff']:.3e}")
            if not bool(opc["strict_tpr1_match"]):
                replay_errors.append("parity_strict_tpr1_mismatch")
            if not bool(opc["upstream_tpr1_match"]):
                replay_errors.append("parity_upstream_tpr1_mismatch")

    online_valid = len(online_errors) == 0
    replay_valid = online_valid and len(replay_errors) == 0

    report = {
        "job_key": job_key,
        "model": model,
        "seed": seed,
        "gen_num": gen_num,
        "run_dir": str(run_dir),
        "returncode": returncode,
        "online_valid": online_valid,
        "replay_valid": replay_valid,
        "passed": online_valid and replay_valid,
        "online_errors": online_errors,
        "replay_errors": replay_errors,
        "col_xT_hashes": col_xT_hashes,
        "details": details,
        "total_cache_bytes": ((manifest or {}).get("predictions") or {}).get("total_cache_bytes", 0),
    }
    atomic_write_json(check_out_path, report)
    return report


def _load_first_shard_xT(run_dir: Path, seed: int) -> torch.Tensor:
    m = strict_load_json(run_dir / "manifest.json")
    smeta = m["predictions"]["by_seed"][str(seed)]["mem"]
    sp = run_dir / smeta["dir"] / smeta["shards"][0]["filename"]
    sh = torch.load(sp, map_location="cpu", weights_only=True)
    return (sh["x_T"] if bool(sh.get("x_T_shared", False)) else sh["x_T"][0]).detach().cpu()


def assemble_block_bank(
    model: str,
    block: int,
    half0_run_dir: Path,
    half0_seed: int,
    half0_check: Dict[str, Any],
    half1_run_dir: Path,
    half1_seed: int,
    half1_check: Dict[str, Any],
    banks_dir: Path,
    existing_model_xT_hashes: Set[str],
    r1_xT_hashes: Set[str],
    tag_prefix: str = "",
) -> Dict[str, Any]:
    """Concatenate half0 (4 cols) + half1 (4 cols) into 8-col bank .npz + .meta.json (no pickle)."""
    if not half0_check.get("online_valid") or not half1_check.get("online_valid"):
        raise RuntimeError(f"Cannot assemble block {model}_b{block:02d}: half not online_valid")

    m0 = strict_load_json(half0_run_dir / "manifest.json")
    m1 = strict_load_json(half1_run_dir / "manifest.json")
    if m0["mem_sample_ids"] != m1["mem_sample_ids"] or m0["nmem_sample_ids"] != m1["nmem_sample_ids"]:
        raise ValueError(f"Sample ID mismatch between half0 and half1 in {model}_b{block:02d}")

    mem_ids = list(m0["mem_sample_ids"])
    nmem_ids = list(m0["nmem_sample_ids"])
    all_ids = mem_ids + nmem_ids
    if len(set(all_ids)) != len(all_ids):
        raise ValueError(f"Duplicate sample_ids detected in {model}_b{block:02d}")

    def _load_half_scalars(rdir: Path, man: dict, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
        sf = man["seed_files"][str(seed)]
        mn = torch.load(rdir / sf["mem_norm"], map_location="cpu", weights_only=True).float().numpy()
        nn = torch.load(rdir / sf["nmem_norm"], map_location="cpu", weights_only=True).float().numpy()
        mc = torch.load(rdir / sf["mem_cosine"], map_location="cpu", weights_only=True).float().numpy()
        nc = torch.load(rdir / sf["nmem_cosine"], map_location="cpu", weights_only=True).float().numpy()
        N_h = np.concatenate([mn, nn], axis=0).astype(np.float32)
        C_h = np.concatenate([mc, nc], axis=0).astype(np.float32)
        shas = {k: man["file_sha256"][sf[k]] for k in ("mem_norm", "nmem_norm", "mem_cosine", "nmem_cosine")}
        return N_h, C_h, shas

    N0, C0, sha0 = _load_half_scalars(half0_run_dir, m0, half0_seed)
    N1, C1, sha1 = _load_half_scalars(half1_run_dir, m1, half1_seed)
    N_bank = np.concatenate([N0, N1], axis=1)  # [N_total, 8] float32
    C_bank = np.concatenate([C0, C1], axis=1)  # [N_total, 8] float32
    if not np.all(np.isfinite(N_bank)) or not np.all(np.isfinite(C_bank)):
        raise ValueError(f"Non-finite scalar values in {model}_b{block:02d}")

    labels = np.concatenate([np.ones(len(mem_ids), dtype=np.int64), np.zeros(len(nmem_ids), dtype=np.int64)])
    row_indices = np.concatenate([np.arange(len(mem_ids), dtype=np.int64), np.arange(len(nmem_ids), dtype=np.int64)])

    # Verify each half reconstructs its own online n=4 AUC & strict TPR@1%FPR
    gamma = MODEL_SPECS_EXPECTED[model]["gamma"]
    for h_idx, (Nh, Ch, rdir) in enumerate(((N0, C0, half0_run_dir), (N1, C1, half1_run_dir))):
        s_online = strict_load_json(rdir / "summary.json")["runs"][0]["combined"]
        sc_fp32 = (Nh.mean(axis=1) + np.float32(gamma) * Ch.mean(axis=1)).astype(np.float64)
        bm = compute_binary_metrics(labels, sc_fp32, target_fpr=0.01)
        if abs(bm["auc"] - float(s_online["auc"])) > 1e-10 or abs(bm["strict_tpr"] - float(s_online["tpr_1fpr"])) > 1e-10:
            raise ValueError(
                f"Half {h_idx} reconstruction mismatch in {model}_b{block:02d}: "
                f"auc {bm['auc']} vs {s_online['auc']}, tpr {bm['strict_tpr']} vs {s_online['tpr_1fpr']}"
            )

    # Extract actual x_T [8, C, H, W] and verify zero hash collisions
    xT0 = _load_first_shard_xT(half0_run_dir, half0_seed)
    xT1 = _load_first_shard_xT(half1_run_dir, half1_seed)
    xT_8 = torch.cat([xT0, xT1], dim=0)  # [8, C, H, W]
    col_hashes = tensor_col_hashes(xT_8)
    if len(set(col_hashes)) != 8:
        raise ValueError(f"Duplicate x_T columns within block {model}_b{block:02d}: {col_hashes}")
    overlap_prev = set(col_hashes) & existing_model_xT_hashes
    if overlap_prev:
        raise ValueError(f"x_T collision with previous blocks in {model}_b{block:02d}: {overlap_prev}")
    overlap_r1 = set(col_hashes) & r1_xT_hashes
    if overlap_r1:
        raise ValueError(f"x_T collision with R1 in {model}_b{block:02d}: {overlap_r1}")

    banks_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{tag_prefix}{model}_b{block:02d}"
    npz_path = banks_dir / f"{stem}.npz"
    meta_path = banks_dir / f"{stem}.meta.json"

    # Save without pickle (sample_ids as fixed-width Unicode array)
    tmp_npz = banks_dir / f".{stem}.tmp.npz"
    np.savez(
        tmp_npz,
        N=N_bank,
        C=C_bank,
        labels=labels,
        sample_ids=np.array(all_ids, dtype="U32"),
        row_indices=row_indices,
        x_T=xT_8.float().numpy(),  # FP32 exact representation of BF16 x_T (lossless!)
    )
    tmp_npz.replace(npz_path)

    # Verify loadable with allow_pickle=False
    with np.load(npz_path, allow_pickle=False) as check_z:
        assert check_z["N"].shape == (len(all_ids), 8)
        assert check_z["x_T"].shape[0] == 8

    meta = {
        "model": model,
        "block": block,
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "n_mem": len(mem_ids),
        "n_nmem": len(nmem_ids),
        "gamma": gamma,
        "half0_seed": half0_seed,
        "half1_seed": half1_seed,
        "half0_run_dir": str(half0_run_dir),
        "half1_run_dir": str(half1_run_dir),
        "half0_online_valid": bool(half0_check["online_valid"]),
        "half1_online_valid": bool(half1_check["online_valid"]),
        "half0_replay_valid": bool(half0_check["replay_valid"]),
        "half1_replay_valid": bool(half1_check["replay_valid"]),
        "both_replay_valid": bool(half0_check["replay_valid"] and half1_check["replay_valid"]),
        "col_sources": [
            {"col": k, "half": 0 if k < 4 else 1, "seed": half0_seed if k < 4 else half1_seed, "local_idx": k % 4, "x_T_hash": col_hashes[k]}
            for k in range(8)
        ],
        "source_scalar_sha256": {"half0": sha0, "half1": sha1},
    }
    atomic_write_json(meta_path, meta)
    return meta


def load_block_bank(npz_path: Path) -> Dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
