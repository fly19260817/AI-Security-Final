"""Pure-CPU offline analysis for Night01 phases A, B, C, D, E and paired bootstrap CIs."""

from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from anisotropy_mem.evaluation import evaluate_operating_point, summarize_binary_scores
from anisotropy_mem.io_utils import atomic_write_json
from anisotropy_mem.metrics import compute_anisotropy_metric_from_outputs
from experiments.night01.plan import (
    BOOTSTRAP_CONFIG,
    MODEL_EXPECTED_SPECS,
    PAPER_DIAGNOSTIC_THRESHOLDS,
    PAPER_TABLE1_REF,
)
from experiments.night01.verify import strict_load_json


def _expand_shared(tensor: torch.Tensor, batch_size: int, is_shared: bool) -> torch.Tensor:
    if is_shared:
        return tensor.unsqueeze(0).expand(batch_size, *tensor.shape)
    if tensor.shape[0] != batch_size:
        raise ValueError(f"Non-shared tensor batch dim {tensor.shape[0]} != {batch_size}")
    return tensor


def _independent_manual_probe(
    uc_h: torch.Tensor,
    c_h: torch.Tensor,
    in_h: torch.Tensor,
    alpha_bar_h: float,
    uc_l: torch.Tensor,
    c_l: torch.Tensor,
    in_l: torch.Tensor,
    alpha_bar_l: float,
    pred_type: str,
    patch_size: int,
) -> Dict[str, float]:
    """Independent reference calculation on a single prompt's tensors [n,C,H,W] for cross-check."""
    def _to_score(y: torch.Tensor, x: torch.Tensor, ab: float) -> torch.Tensor:
        sa = math.sqrt(max(ab, 1e-12))
        sb = math.sqrt(max(1.0 - ab, 1e-12))
        yf, xf = y.float(), x.float()
        if pred_type == "epsilon":
            return -yf / sb
        if pred_type == "v_prediction":
            return -(sa / sb) * yf - xf
        raise ValueError(pred_type)

    s_uc_h = _to_score(uc_h, in_h, alpha_bar_h)
    s_c_h = _to_score(c_h, in_h, alpha_bar_h)
    s_d_h = s_c_h - s_uc_h
    n = s_d_h.shape[0]
    norm_val = float(torch.norm(s_d_h.reshape(n, -1), p=2, dim=1).mean().item())

    s_uc_l = _to_score(uc_l, in_l, alpha_bar_l)
    s_c_l = _to_score(c_l, in_l, alpha_bar_l)
    s_d_l = s_c_l - s_uc_l
    cos_map = F.cosine_similarity(s_uc_l, s_d_l, dim=1, eps=1e-8)  # [n, H, W]
    cos_val = float(cos_map.mean().item())

    H, W = cos_map.shape[1], cos_map.shape[2]
    assert H % patch_size == 0 and W % patch_size == 0
    gh, gw = H // patch_size, W // patch_size
    patches = cos_map.reshape(n, gh, patch_size, gw, patch_size).mean(dim=(2, 4))  # [n, gh, gw]
    p_val = float(patches.amax(dim=(1, 2)).mean().item())
    q_val = float(patches.amin(dim=(1, 2)).mean().item())
    t_val = float(F.cosine_similarity(s_d_h.reshape(n, -1), s_d_l.reshape(n, -1), dim=1).mean().item())
    return {"N": norm_val, "C": cos_val, "P": p_val, "Q": q_val, "T": t_val}


def compute_patch_stats_from_cosine_map(cos_map: torch.Tensor, patch_size: int = 8) -> Tuple[float, float, float]:
    """Compute (C_mean, P_max_patch, Q_min_patch) from [n, H, W] cosine map with divisibility check."""
    if cos_map.ndim != 3:
        raise ValueError(f"Expected 3D cosine_map [n,H,W], got {tuple(cos_map.shape)}")
    _, H, W = cos_map.shape
    if H % patch_size != 0 or W % patch_size != 0:
        raise ValueError(f"Latent spatial dims ({H}, {W}) not divisible by patch_size={patch_size}")
    cmap4 = cos_map.float().unsqueeze(1)  # [n, 1, H, W]
    patch_means = F.avg_pool2d(cmap4, kernel_size=(patch_size, patch_size), stride=(patch_size, patch_size))
    c_from_patches = float(patch_means.mean().item())
    p_val = float(patch_means.amax(dim=(1, 2, 3)).mean().item())
    q_val = float(patch_means.amin(dim=(1, 2, 3)).mean().item())
    return c_from_patches, p_val, q_val


def extract_job_features(
    run_dir: Path,
    out_csv_gz: Path,
    replay_json_path: Optional[Path] = None,
    patch_size: int = 8,
) -> Dict[str, Any]:
    """Stream F1 shards for one completed job, extract per-prompt N,C,P,Q,T,M + per-noise N_k,C_k."""
    manifest = strict_load_json(run_dir / "manifest.json")
    if manifest.get("status") != "completed":
        raise RuntimeError(f"Cannot extract features from non-completed run: {run_dir}")
    seeds = [int(s) for s in manifest["seeds"]]
    if len(seeds) != 1:
        raise ValueError(f"Expected single-seed Night01 job, got seeds={seeds}")
    seed = seeds[0]

    model = manifest["model"]
    preset = manifest["preset"]
    score_mode = manifest["score_mode"]
    mode = manifest["mode"]
    normalization = manifest["normalization"]
    pred_type = manifest["prediction_type"]
    t_high = int(manifest["t_high"])
    t_low = int(manifest["t_low"])
    alpha_bar_high = float(manifest["alpha_bar_high"])
    alpha_bar_low = float(manifest["alpha_bar_low"])
    gen_num = int(manifest["gen_num"])
    gamma_1 = float(manifest["gamma_1"])
    gamma_2 = float(manifest["gamma_2"])
    upstream_sd_ver = manifest.get("upstream_sd_ver")

    preds_seed = manifest["predictions"]["by_seed"][str(seed)]
    sf = manifest["seed_files"][str(seed)]

    rows_out: List[Dict[str, Any]] = []
    manual_check_max_diff = 0.0
    patch_mean_vs_C_max_diff = 0.0
    q_le_c_le_p_violations = 0
    near_zero_high_count = 0
    near_zero_low_count = 0
    total_noise_samples = 0

    for split in ("mem", "nmem"):
        expected_ids = list(manifest[f"{split}_sample_ids"])
        split_meta = preds_seed[split]
        split_dir = run_dir / split_meta["dir"]

        # Load raw_pred scalars if saved
        raw_norm_t = (
            torch.load(run_dir / sf[f"{split}_raw_norm"], map_location="cpu", weights_only=True).float()
            if f"{split}_raw_norm" in sf
            else None
        )
        raw_cos_t = (
            torch.load(run_dir / sf[f"{split}_raw_cosine"], map_location="cpu", weights_only=True).float()
            if f"{split}_raw_cosine" in sf
            else None
        )

        seen_rows: List[int] = []
        seen_ids: List[str] = []
        did_manual_check = False

        for sm in split_meta["shards"]:
            shard = torch.load(split_dir / sm["filename"], map_location="cpu", weights_only=True)
            uc_h = shard["uncond_high"]
            c_h = shard["cond_high"]
            uc_l = shard["uncond_low"]
            c_l = shard["cond_low"]
            x_T = shard["x_T"]
            sids = list(shard["sample_ids"])
            ridxs = shard["row_indices"].tolist()
            B = len(sids)

            x_T_exp = _expand_shared(x_T, B, bool(shard.get("x_T_shared", False)))
            if shard.get("model_input_high_equals_x_T", True):
                in_h_exp = x_T_exp
            else:
                in_h_exp = _expand_shared(
                    shard["model_input_high"], B, bool(shard.get("model_input_high_shared", False))
                )
            if shard.get("model_input_low_equals_x_T", True):
                in_l_exp = x_T_exp
            else:
                in_l_exp = _expand_shared(
                    shard["model_input_low"], B, bool(shard.get("model_input_low_shared", False))
                )

            seen_rows.extend(ridxs)
            seen_ids.extend(sids)

            for b in range(B):
                out = compute_anisotropy_metric_from_outputs(
                    uncond_high=uc_h[b],
                    cond_high=c_h[b],
                    model_input_high=in_h_exp[b],
                    alpha_bar_high=alpha_bar_high,
                    t_high=t_high,
                    uncond_low=uc_l[b],
                    cond_low=c_l[b],
                    model_input_low=in_l_exp[b],
                    alpha_bar_low=alpha_bar_low,
                    t_low=t_low,
                    prediction_type=pred_type,
                    gamma_1=gamma_1,
                    gamma_2=gamma_2,
                    mode=mode,
                    normalization=normalization,
                    score_mode=score_mode,
                    upstream_sd_ver=upstream_sd_ver,
                    return_cosine_map=True,
                    return_guidance_vectors=True,
                )
                ps_n = out.per_sample_norm.float().numpy()
                ps_c = out.per_sample_cosine.float().numpy()
                N_val = float(ps_n.mean())
                C_val = float(ps_c.mean())
                M_val = float(gamma_2 * N_val + gamma_1 * C_val)

                c_from_p, P_val, Q_val = compute_patch_stats_from_cosine_map(out.cosine_map, patch_size=patch_size)
                patch_mean_vs_C_max_diff = max(patch_mean_vs_C_max_diff, abs(c_from_p - C_val))
                if not (Q_val - 1e-5 <= C_val <= P_val + 1e-5):
                    q_le_c_le_p_violations += 1

                sh = out.s_delta_high.reshape(gen_num, -1).float()
                sl = out.s_delta_low.reshape(gen_num, -1).float()
                near_zero_high_count += int((sh.norm(p=2, dim=1) < 1e-8).sum().item())
                near_zero_low_count += int((sl.norm(p=2, dim=1) < 1e-8).sum().item())
                total_noise_samples += gen_num
                T_val = float(F.cosine_similarity(sh, sl, dim=1).mean().item())

                # Independent manual cross-check on first shard, first prompt of split
                if not did_manual_check and score_mode == "exact" and normalization == "none" and mode == "x,c|x":
                    man = _independent_manual_probe(
                        uc_h[b], c_h[b], in_h_exp[b], alpha_bar_high,
                        uc_l[b], c_l[b], in_l_exp[b], alpha_bar_low,
                        pred_type, patch_size,
                    )
                    for k, v in (("N", N_val), ("C", C_val), ("P", P_val), ("Q", Q_val), ("T", T_val)):
                        manual_check_max_diff = max(manual_check_max_diff, abs(man[k] - v))
                    did_manual_check = True

                ridx = int(ridxs[b])
                rec: Dict[str, Any] = {
                    "model": model,
                    "preset": preset,
                    "score_mode": score_mode,
                    "t_high": t_high,
                    "t_low": t_low,
                    "n": gen_num,
                    "seed": seed,
                    "split": split,
                    "sample_id": sids[b],
                    "row_index": ridx,
                    "N": N_val,
                    "C": C_val,
                    "P": P_val,
                    "Q": Q_val,
                    "T": T_val,
                    "M": M_val,
                    "raw_N": float(raw_norm_t[ridx].mean().item()) if raw_norm_t is not None else "",
                    "raw_C": float(raw_cos_t[ridx].mean().item()) if raw_cos_t is not None else "",
                }
                for k in range(gen_num):
                    rec[f"N_{k}"] = float(ps_n[k])
                    rec[f"C_{k}"] = float(ps_c[k])
                rows_out.append(rec)

        if seen_rows != list(range(len(expected_ids))):
            raise ValueError(f"Row index mismatch in {split} of {run_dir}")
        if seen_ids != expected_ids:
            raise ValueError(f"Sample ID order mismatch in {split} of {run_dir}")

    # Atomic write .csv.gz
    out_csv_gz.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model", "preset", "score_mode", "t_high", "t_low", "n", "seed", "split",
        "sample_id", "row_index", "N", "C", "P", "Q", "T", "M", "raw_N", "raw_C",
    ] + [f"{p}_{k}" for k in range(gen_num) for p in ("N", "C")]

    tmp_path = out_csv_gz.with_suffix(".csv.gz.tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", newline="") as gz:
        writer = csv.DictWriter(gz, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    tmp_path.replace(out_csv_gz)

    # Cross-check P and T against replay JSON if available
    replay_P_auc_diff = None
    replay_T_auc_diff = None
    if replay_json_path is not None and replay_json_path.exists():
        rep = strict_load_json(replay_json_path)
        demos = rep["results"][0]["downstream_cache_demos"]
        mem_P = np.array([r["P"] for r in rows_out if r["split"] == "mem"], dtype=np.float64)
        nmem_P = np.array([r["P"] for r in rows_out if r["split"] == "nmem"], dtype=np.float64)
        mem_T = np.array([r["T"] for r in rows_out if r["split"] == "mem"], dtype=np.float64)
        nmem_T = np.array([r["T"] for r in rows_out if r["split"] == "nmem"], dtype=np.float64)
        p_auc = summarize_binary_scores(mem_P, nmem_P)["auc"]
        t_auc = summarize_binary_scores(mem_T, nmem_T)["auc"]
        replay_P_auc_diff = abs(float(p_auc) - float(demos["local_patch_max_cosine"]["auc"]))
        replay_T_auc_diff = abs(float(t_auc) - float(demos["cross_timestep_guidance_cosine"]["auc"]))

    return {
        "out_csv_gz": str(out_csv_gz),
        "num_rows": len(rows_out),
        "manual_check_max_diff": manual_check_max_diff,
        "patch_mean_vs_C_max_diff": patch_mean_vs_C_max_diff,
        "q_le_c_le_p_violations": q_le_c_le_p_violations,
        "near_zero_high_rate": near_zero_high_count / max(total_noise_samples, 1),
        "near_zero_low_rate": near_zero_low_count / max(total_noise_samples, 1),
        "replay_P_auc_diff": replay_P_auc_diff,
        "replay_T_auc_diff": replay_T_auc_diff,
    }


def load_feature_rows(csv_gz_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with gzip.open(csv_gz_path, "rt", encoding="utf-8", newline="") as gz:
        reader = csv.DictReader(gz)
        for r in reader:
            row: Dict[str, Any] = {
                "model": r["model"],
                "preset": r["preset"],
                "score_mode": r["score_mode"],
                "t_high": int(r["t_high"]),
                "t_low": int(r["t_low"]),
                "n": int(r["n"]),
                "seed": int(r["seed"]),
                "split": r["split"],
                "sample_id": r["sample_id"],
                "row_index": int(r["row_index"]),
                "N": float(r["N"]),
                "C": float(r["C"]),
                "P": float(r["P"]),
                "Q": float(r["Q"]),
                "T": float(r["T"]),
                "M": float(r["M"]),
                "raw_N": float(r["raw_N"]) if r.get("raw_N", "") != "" else None,
                "raw_C": float(r["raw_C"]) if r.get("raw_C", "") != "" else None,
            }
            for k in range(row["n"]):
                row[f"N_{k}"] = float(r[f"N_{k}"])
                row[f"C_{k}"] = float(r[f"C_{k}"])
            rows.append(row)
    return rows


def sklearn_strict_check(mem_scores: np.ndarray, nmem_scores: np.ndarray) -> Tuple[float, float]:
    """Cross-check AUC and strict TPR@1%FPR using sklearn.metrics."""
    y = np.concatenate([np.ones(len(mem_scores), dtype=np.int64), np.zeros(len(nmem_scores), dtype=np.int64)])
    s = np.concatenate([np.asarray(mem_scores, dtype=np.float64), np.asarray(nmem_scores, dtype=np.float64)])
    auc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    valid = np.where(fpr <= 0.01 + 1e-12)[0]
    strict_tpr = float(tpr[valid[-1]]) if len(valid) > 0 else 0.0
    return auc, strict_tpr


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(path)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return None
    val = float(spearmanr(x, y).statistic)
    return val if math.isfinite(val) else None


def _pop_and_sample_std(vals: Sequence[float]) -> Tuple[float, Optional[float]]:
    arr = np.asarray(vals, dtype=np.float64)
    pop = float(np.std(arr, ddof=0)) if len(arr) > 0 else 0.0
    samp = float(np.std(arr, ddof=1)) if len(arr) > 1 else None
    return pop, samp


def _split_arrays(rows: List[Dict[str, Any]], key: str) -> Tuple[np.ndarray, np.ndarray]:
    mem = np.array([r[key] for r in rows if r["split"] == "mem"], dtype=np.float64)
    nmem = np.array([r[key] for r in rows if r["split"] == "nmem"], dtype=np.float64)
    return mem, nmem


def stratified_paired_bootstrap(
    mem_ids: Sequence[str],
    nmem_ids: Sequence[str],
    seed_scores_a: Dict[int, Tuple[np.ndarray, np.ndarray]],
    seed_scores_b: Dict[int, Tuple[np.ndarray, np.ndarray]],
    n_resamples: int = 2000,
    rng_seed: int = 20270105,
) -> Dict[str, Any]:
    """Stratified cluster-aware paired bootstrap across seeds with shared prompt index draws.

    Computes difference (A - B) for:
      - Primary: strict TPR@1%FPR diff (reported in percentage points: * 100)
      - Secondary: AUC diff (raw scale)
    """
    seeds = sorted(seed_scores_a.keys())
    if sorted(seed_scores_b.keys()) != seeds:
        raise ValueError("Seed mismatch between method A and method B in paired bootstrap.")

    # Build clusters by sample_id (which is sha1(prompt.strip())[:12])
    def _build_clusters(ids: Sequence[str]) -> List[List[int]]:
        clusters: Dict[str, List[int]] = {}
        order: List[str] = []
        for idx, sid in enumerate(ids):
            if sid not in clusters:
                clusters[sid] = []
                order.append(sid)
            clusters[sid].append(idx)
        return [clusters[k] for k in order]

    mem_clusters = _build_clusters(mem_ids)
    nmem_clusters = _build_clusters(nmem_ids)
    n_mem_c = len(mem_clusters)
    n_nmem_c = len(nmem_clusters)
    has_dup_mem = n_mem_c < len(mem_ids)
    has_dup_nmem = n_nmem_c < len(nmem_ids)
    cross_overlap = len(set(mem_ids) & set(nmem_ids))

    # Point estimates per seed
    per_seed_tpr_diff: Dict[int, float] = {}
    per_seed_auc_diff: Dict[int, float] = {}
    for s in seeds:
        ma, na = seed_scores_a[s]
        mb, nb = seed_scores_b[s]
        sa = summarize_binary_scores(ma, na)
        sb = summarize_binary_scores(mb, nb)
        per_seed_tpr_diff[s] = (float(sa["tpr_1fpr"]) - float(sb["tpr_1fpr"])) * 100.0
        per_seed_auc_diff[s] = float(sa["auc"]) - float(sb["auc"])

    point_tpr_pp = float(np.mean(list(per_seed_tpr_diff.values())))
    point_auc = float(np.mean(list(per_seed_auc_diff.values())))
    wins_tpr = sum(1 for v in per_seed_tpr_diff.values() if v > 0)
    ties_tpr = sum(1 for v in per_seed_tpr_diff.values() if v == 0)
    wins_auc = sum(1 for v in per_seed_auc_diff.values() if v > 0)

    if len(seeds) < 3:
        return {
            "n_seeds": len(seeds),
            "bootstrapped": False,
            "n_mem_rows": len(mem_ids),
            "n_nmem_rows": len(nmem_ids),
            "n_mem_clusters": n_mem_c,
            "n_nmem_clusters": n_nmem_c,
            "cross_class_overlap": cross_overlap,
            "point_tpr_diff_pp": point_tpr_pp,
            "tpr_ci_low_pp": None,
            "tpr_ci_high_pp": None,
            "point_auc_diff": point_auc,
            "auc_ci_low": None,
            "auc_ci_high": None,
            "per_seed_tpr_diff_pp": per_seed_tpr_diff,
            "per_seed_auc_diff": per_seed_auc_diff,
            "wins_tpr": wins_tpr,
            "ties_tpr": ties_tpr,
            "wins_auc": wins_auc,
        }

    rng = np.random.default_rng(rng_seed)
    boot_tpr = np.empty(n_resamples, dtype=np.float64)
    boot_auc = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        if has_dup_mem:
            c_idx = rng.integers(0, n_mem_c, size=n_mem_c)
            m_idx = np.array([i for ci in c_idx for i in mem_clusters[int(ci)]], dtype=np.int64)
        else:
            m_idx = rng.integers(0, len(mem_ids), size=len(mem_ids))

        if has_dup_nmem:
            c_idx = rng.integers(0, n_nmem_c, size=n_nmem_c)
            n_idx = np.array([i for ci in c_idx for i in nmem_clusters[int(ci)]], dtype=np.int64)
        else:
            n_idx = rng.integers(0, len(nmem_ids), size=len(nmem_ids))

        y = np.concatenate([np.ones(len(m_idx), dtype=np.int64), np.zeros(len(n_idx), dtype=np.int64)])
        td_sum = 0.0
        ad_sum = 0.0
        for s in seeds:
            ma, na = seed_scores_a[s]
            mb, nb = seed_scores_b[s]
            sa_vec = np.concatenate([ma[m_idx], na[n_idx]])
            sb_vec = np.concatenate([mb[m_idx], nb[n_idx]])
            op_a = evaluate_operating_point(y, sa_vec, 0.01, rule="strict_le").tpr
            op_b = evaluate_operating_point(y, sb_vec, 0.01, rule="strict_le").tpr
            td_sum += (op_a - op_b) * 100.0
            # Fast rank AUC
            from anisotropy_mem.evaluation import roc_auc_score_np
            ad_sum += roc_auc_score_np(y, sa_vec) - roc_auc_score_np(y, sb_vec)
        boot_tpr[b] = td_sum / len(seeds)
        boot_auc[b] = ad_sum / len(seeds)

    return {
        "n_seeds": len(seeds),
        "bootstrapped": True,
        "n_mem_rows": len(mem_ids),
        "n_nmem_rows": len(nmem_ids),
        "n_mem_clusters": n_mem_c,
        "n_nmem_clusters": n_nmem_c,
        "cross_class_overlap": cross_overlap,
        "point_tpr_diff_pp": point_tpr_pp,
        "tpr_ci_low_pp": float(np.percentile(boot_tpr, 2.5)),
        "tpr_ci_high_pp": float(np.percentile(boot_tpr, 97.5)),
        "point_auc_diff": point_auc,
        "auc_ci_low": float(np.percentile(boot_auc, 2.5)),
        "auc_ci_high": float(np.percentile(boot_auc, 97.5)),
        "per_seed_tpr_diff_pp": per_seed_tpr_diff,
        "per_seed_auc_diff": per_seed_auc_diff,
        "wins_tpr": wins_tpr,
        "ties_tpr": ties_tpr,
        "wins_auc": wins_auc,
    }


def run_full_aggregation(
    root_dir: Path,
    completed_jobs: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Build all CSV tables from verified jobs under R/tables/."""
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = root_dir / "reports"
    features_dir = root_dir / "features"

    # Load feature tables for all jobs that have extracted features
    feat_cache: Dict[str, List[Dict[str, Any]]] = {}
    for jkey, info in completed_jobs.items():
        fpath = features_dir / f"{info['job_name']}.csv.gz"
        if fpath.exists():
            feat_cache[jkey] = load_feature_rows(fpath)

    # 1. Phase A: per_seed.csv & table1.csv
    per_seed_rows: List[Dict[str, Any]] = []
    a_grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

    for jkey, info in sorted(completed_jobs.items()):
        if info["phase"] != "A" or not info.get("online_valid"):
            continue
        jname = info["job_name"]
        eval_d = strict_load_json(reports_dir / f"{jname}.eval.json")
        run_dir = Path(info["run_dir"])
        summary_d = strict_load_json(run_dir / "summary.json")
        r = eval_d["results"][0]
        comb = r["combined"]
        op_s = comb["operating_points"]["strict_le"]["1%"]
        op_u = comb["operating_points"]["upstream_argmin"]["1%"]

        # Sklearn & feature cross-check
        sk_auc_diff = ""
        sk_tpr_diff = ""
        if jkey in feat_cache:
            mem_m, nmem_m = _split_arrays(feat_cache[jkey], "M")
            sk_auc, sk_tpr = sklearn_strict_check(mem_m, nmem_m)
            sk_auc_diff = abs(sk_auc - float(comb["auc"]))
            sk_tpr_diff = abs(sk_tpr - float(comb["tpr_1fpr"]))

        timing = info.get("timing", {})
        row = {
            "phase": "A",
            "job_key": jkey,
            "job_name": jname,
            "model": info["model"],
            "n": info["gen_num"],
            "seed": info["seed"],
            "t_high": info["t_high"],
            "t_low": info["t_low"],
            "gamma_1": r["gamma_1"],
            "gamma_2": r["gamma_2"],
            "auc": comb["auc"],
            "strict_tpr1": op_s["tpr"],
            "strict_actual_fpr": op_s["actual_fpr"],
            "strict_tp": op_s["tp"],
            "strict_fp": op_s["fp"],
            "strict_n_pos": op_s["n_pos"],
            "strict_n_neg": op_s["n_neg"],
            "strict_threshold": "" if op_s["threshold"] is None else op_s["threshold"],
            "strict_predict_none": op_s["predict_none"],
            "upstream_tpr1": op_u["tpr"],
            "upstream_actual_fpr": op_u["actual_fpr"],
            "upstream_tp": op_u["tp"],
            "upstream_fp": op_u["fp"],
            "upstream_threshold": "" if op_u["threshold"] is None else op_u["threshold"],
            "norm_auc": r["norm_only"]["auc"],
            "norm_strict_tpr1": r["norm_only"]["tpr_1fpr"],
            "cosine_auc": r["cosine_only_raw"]["auc"],
            "cosine_strict_tpr1": r["cosine_only_raw"]["tpr_1fpr"],
            "sklearn_auc_abs_diff": sk_auc_diff,
            "sklearn_strict_tpr_abs_diff": sk_tpr_diff,
            "time_per_10_sec": summary_d["runs"][0]["time_per_10_sec"],
            "cache_io_time_sec": summary_d["cache_stats"]["cache_io_time_sec"],
            "total_cache_bytes": summary_d["cache_stats"]["total_cache_bytes"],
            "wall_sec": timing.get("wall_sec", ""),
            "model_load_sec": timing.get("model_load_sec", ""),
            "online_valid": info.get("online_valid"),
            "replay_valid": info.get("replay_valid"),
        }
        per_seed_rows.append(row)
        a_grouped.setdefault((info["model"], int(info["gen_num"])), []).append(row)

    per_seed_fields = [
        "phase", "job_key", "job_name", "model", "n", "seed", "t_high", "t_low", "gamma_1", "gamma_2",
        "auc", "strict_tpr1", "strict_actual_fpr", "strict_tp", "strict_fp", "strict_n_pos", "strict_n_neg",
        "strict_threshold", "strict_predict_none", "upstream_tpr1", "upstream_actual_fpr", "upstream_tp",
        "upstream_fp", "upstream_threshold", "norm_auc", "norm_strict_tpr1", "cosine_auc", "cosine_strict_tpr1",
        "sklearn_auc_abs_diff", "sklearn_strict_tpr_abs_diff", "time_per_10_sec", "cache_io_time_sec",
        "total_cache_bytes", "wall_sec", "model_load_sec", "online_valid", "replay_valid",
    ]
    _write_csv(tables_dir / "per_seed.csv", per_seed_fields, per_seed_rows)

    table1_rows: List[Dict[str, Any]] = []
    for model, n_val in (("sd14", 1), ("sd14", 4), ("sd20", 1), ("sd20", 4)):
        grp = a_grouped.get((model, n_val), [])
        ref = PAPER_TABLE1_REF[model][n_val]
        if not grp:
            continue
        aucs = [float(x["auc"]) for x in grp]
        stprs = [float(x["strict_tpr1"]) for x in grp]
        utprs = [float(x["upstream_tpr1"]) for x in grp]
        auc_mean = float(np.mean(aucs))
        auc_pop, auc_samp = _pop_and_sample_std(aucs)
        stpr_mean = float(np.mean(stprs))
        stpr_pop, stpr_samp = _pop_and_sample_std(stprs)
        utpr_mean = float(np.mean(utprs))
        utpr_pop, utpr_samp = _pop_and_sample_std(utprs)

        d_auc = auc_mean - ref["auc"]
        d_stpr = stpr_mean - ref["tpr_1fpr"]
        d_utpr = utpr_mean - ref["tpr_1fpr"]
        diag_flag = (
            abs(d_auc) > PAPER_DIAGNOSTIC_THRESHOLDS["auc_abs_diff_flag"]
            or abs(d_stpr) > PAPER_DIAGNOSTIC_THRESHOLDS["tpr_abs_diff_flag"]
            or abs(d_utpr) > PAPER_DIAGNOSTIC_THRESHOLDS["tpr_abs_diff_flag"]
        )
        table1_rows.append({
            "model": model,
            "n": n_val,
            "n_seeds": len(grp),
            "seeds": ",".join(str(x["seed"]) for x in grp),
            "paper_auc": ref["auc"],
            "paper_auc_std": ref["auc_std"],
            "paper_tpr1": ref["tpr_1fpr"],
            "paper_tpr1_std": ref["tpr_1fpr_std"],
            "paper_note": ref["note"],
            "meas_auc_mean": auc_mean,
            "meas_auc_pop_std": auc_pop,
            "meas_auc_sample_std": "" if auc_samp is None else auc_samp,
            "diff_auc_vs_paper": d_auc,
            "meas_strict_tpr1_mean": stpr_mean,
            "meas_strict_tpr1_pop_std": stpr_pop,
            "meas_strict_tpr1_sample_std": "" if stpr_samp is None else stpr_samp,
            "diff_strict_tpr1_vs_paper": d_stpr,
            "meas_strict_actual_fpr_mean": float(np.mean([float(x["strict_actual_fpr"]) for x in grp])),
            "meas_upstream_tpr1_mean": utpr_mean,
            "meas_upstream_tpr1_pop_std": utpr_pop,
            "meas_upstream_tpr1_sample_std": "" if utpr_samp is None else utpr_samp,
            "diff_upstream_tpr1_vs_paper": d_utpr,
            "meas_upstream_actual_fpr_mean": float(np.mean([float(x["upstream_actual_fpr"]) for x in grp])),
            "diagnostic_flag": diag_flag,
            "mean_time_per_10_sec": float(np.mean([float(x["time_per_10_sec"]) for x in grp])),
            "mean_cache_io_sec": float(np.mean([float(x["cache_io_time_sec"]) for x in grp])),
            "mean_wall_sec": float(np.mean([float(x["wall_sec"]) for x in grp if x["wall_sec"] != ""])) if any(x["wall_sec"] != "" for x in grp) else "",
        })

    table1_fields = [
        "model", "n", "n_seeds", "seeds", "paper_auc", "paper_auc_std", "paper_tpr1", "paper_tpr1_std", "paper_note",
        "meas_auc_mean", "meas_auc_pop_std", "meas_auc_sample_std", "diff_auc_vs_paper",
        "meas_strict_tpr1_mean", "meas_strict_tpr1_pop_std", "meas_strict_tpr1_sample_std",
        "diff_strict_tpr1_vs_paper", "meas_strict_actual_fpr_mean",
        "meas_upstream_tpr1_mean", "meas_upstream_tpr1_pop_std", "meas_upstream_tpr1_sample_std",
        "diff_upstream_tpr1_vs_paper", "meas_upstream_actual_fpr_mean",
        "diagnostic_flag", "mean_time_per_10_sec", "mean_cache_io_sec", "mean_wall_sec",
    ]
    _write_csv(tables_dir / "table1.csv", table1_fields, table1_rows)

    # 2. Phase B: ablation.csv & prefix.csv
    ablation_rows: List[Dict[str, Any]] = []
    prefix_rows: List[Dict[str, Any]] = []

    for jkey, info in sorted(completed_jobs.items()):
        if info["phase"] != "A" or not info.get("online_valid"):
            continue
        if jkey not in feat_cache:
            continue
        rows = feat_cache[jkey]
        model = info["model"]
        n_val = int(info["gen_num"])
        seed = int(info["seed"])
        gamma = float(MODEL_EXPECTED_SPECS[model]["paper_gamma_1"])

        mem_N, nmem_N = _split_arrays(rows, "N")
        mem_C, nmem_C = _split_arrays(rows, "C")
        mem_rN = np.array([r["raw_N"] for r in rows if r["split"] == "mem"], dtype=np.float64)
        nmem_rN = np.array([r["raw_N"] for r in rows if r["split"] == "nmem"], dtype=np.float64)
        mem_rC = np.array([r["raw_C"] for r in rows if r["split"] == "mem"], dtype=np.float64)
        nmem_rC = np.array([r["raw_C"] for r in rows if r["split"] == "nmem"], dtype=np.float64)

        sp_mem = _safe_spearman(mem_N, mem_C)
        sp_nmem = _safe_spearman(nmem_N, nmem_C)

        variants: List[Tuple[str, np.ndarray, np.ndarray]] = [
            ("N", mem_N, nmem_N),
            ("C", mem_C, nmem_C),
            ("-C", -mem_C, -nmem_C),
            ("N+gamma*C", mem_N + gamma * mem_C, nmem_N + gamma * nmem_C),
            ("N-gamma*C", mem_N - gamma * mem_C, nmem_N - gamma * nmem_C),
            ("raw_combined", mem_rN + gamma * mem_rC, nmem_rN + gamma * nmem_rC),
            ("raw_N", mem_rN, nmem_rN),
            ("raw_C", mem_rC, nmem_rC),
        ]
        if model == "sd20":
            variants.append(("N-2C", mem_N - 2.0 * mem_C, nmem_N - 2.0 * nmem_C))
            variants.append(("N+2C", mem_N + 2.0 * mem_C, nmem_N + 2.0 * nmem_C))

        # Verify against CLI eval JSONs (default, raw, neg2)
        jname = info["job_name"]
        cli_checks: Dict[str, Optional[float]] = {}
        for vname, fname in (
            ("N+gamma*C", f"{jname}.eval.json"),
            ("raw_combined", f"{jname}.raw.json"),
            ("N-2C", f"{jname}.neg2.json"),
        ):
            p = reports_dir / fname
            if p.exists():
                d = strict_load_json(p)
                cli_checks[vname] = float(d["results"][0]["combined"]["auc"])

        for vname, ms, ns in variants:
            st = summarize_binary_scores(ms, ns)
            sk_auc, sk_tpr = sklearn_strict_check(ms, ns)
            cli_diff = abs(float(st["auc"]) - cli_checks[vname]) if vname in cli_checks else ""
            ablation_rows.append({
                "model": model,
                "n": n_val,
                "seed": seed,
                "variant": vname,
                "gamma_paper": gamma,
                "auc": st["auc"],
                "strict_tpr1": st["tpr_1fpr"],
                "strict_actual_fpr": st["operating_points"]["strict_le"]["1%"]["actual_fpr"],
                "strict_fp": st["operating_points"]["strict_le"]["1%"]["fp"],
                "upstream_tpr1": st["upstream_tpr_1fpr"],
                "upstream_actual_fpr": st["operating_points"]["upstream_argmin"]["1%"]["actual_fpr"],
                "sklearn_auc_diff": abs(sk_auc - float(st["auc"])),
                "sklearn_strict_tpr_diff": abs(sk_tpr - float(st["tpr_1fpr"])),
                "cli_eval_auc_diff": cli_diff,
                "C_mem_mean": float(np.mean(mem_C)),
                "C_mem_median": float(np.median(mem_C)),
                "C_mem_q25": float(np.percentile(mem_C, 25)),
                "C_mem_q75": float(np.percentile(mem_C, 75)),
                "C_nmem_mean": float(np.mean(nmem_C)),
                "C_nmem_median": float(np.median(nmem_C)),
                "C_nmem_q25": float(np.percentile(nmem_C, 25)),
                "C_nmem_q75": float(np.percentile(nmem_C, 75)),
                "spearman_N_C_mem": "NA" if sp_mem is None else sp_mem,
                "spearman_N_C_nmem": "NA" if sp_nmem is None else sp_nmem,
            })

        # Prefix k=1,2,3,4 for n=4
        if n_val == 4:
            mem_rows = [r for r in rows if r["split"] == "mem"]
            nmem_rows = [r for r in rows if r["split"] == "nmem"]
            mem_N_mat = np.array([[r[f"N_{k}"] for k in range(4)] for r in mem_rows], dtype=np.float64)
            nmem_N_mat = np.array([[r[f"N_{k}"] for k in range(4)] for r in nmem_rows], dtype=np.float64)
            mem_C_mat = np.array([[r[f"C_{k}"] for k in range(4)] for r in mem_rows], dtype=np.float64)
            nmem_C_mat = np.array([[r[f"C_{k}"] for k in range(4)] for r in nmem_rows], dtype=np.float64)
            for k in (1, 2, 3, 4):
                mN = mem_N_mat[:, :k].mean(axis=1)
                nN = nmem_N_mat[:, :k].mean(axis=1)
                mC = mem_C_mat[:, :k].mean(axis=1)
                nC = nmem_C_mat[:, :k].mean(axis=1)
                pvars = [("N", mN, nN), ("N+gamma*C", mN + gamma * mC, nN + gamma * nC)]
                if model == "sd20":
                    pvars.append(("N-2C", mN - 2.0 * mC, nN - 2.0 * nC))
                for vname, ms, ns in pvars:
                    st = summarize_binary_scores(ms, ns)
                    prefix_rows.append({
                        "model": model,
                        "seed": seed,
                        "k": k,
                        "variant": vname,
                        "auc": st["auc"],
                        "strict_tpr1": st["tpr_1fpr"],
                        "upstream_tpr1": st["upstream_tpr_1fpr"],
                    })

    ablation_fields = [
        "model", "n", "seed", "variant", "gamma_paper", "auc", "strict_tpr1", "strict_actual_fpr", "strict_fp",
        "upstream_tpr1", "upstream_actual_fpr", "sklearn_auc_diff", "sklearn_strict_tpr_diff", "cli_eval_auc_diff",
        "C_mem_mean", "C_mem_median", "C_mem_q25", "C_mem_q75",
        "C_nmem_mean", "C_nmem_median", "C_nmem_q25", "C_nmem_q75",
        "spearman_N_C_mem", "spearman_N_C_nmem",
    ]
    _write_csv(tables_dir / "ablation.csv", ablation_fields, ablation_rows)
    _write_csv(tables_dir / "prefix.csv", ["model", "seed", "k", "variant", "auc", "strict_tpr1", "upstream_tpr1"], prefix_rows)

    # 3. Phase C: spatial.csv
    spatial_rows: List[Dict[str, Any]] = []
    for jkey, info in sorted(completed_jobs.items()):
        if info["phase"] != "A" or not info.get("replay_valid") or jkey not in feat_cache:
            continue
        rows = feat_cache[jkey]
        model = info["model"]
        n_val = int(info["gen_num"])
        seed = int(info["seed"])
        gamma = float(MODEL_EXPECTED_SPECS[model]["paper_gamma_1"])

        mem_N, nmem_N = _split_arrays(rows, "N")
        mem_C, nmem_C = _split_arrays(rows, "C")
        mem_P, nmem_P = _split_arrays(rows, "P")
        mem_Q, nmem_Q = _split_arrays(rows, "Q")
        mem_T, nmem_T = _split_arrays(rows, "T")

        c_feat_list = [
            ("P", mem_P, nmem_P),
            ("Q", mem_Q, nmem_Q),
            ("P-Q", mem_P - mem_Q, nmem_P - nmem_Q),
            ("T", mem_T, nmem_T),
            ("N+gamma*C", mem_N + gamma * mem_C, nmem_N + gamma * nmem_C),
            ("N+gamma*P", mem_N + gamma * mem_P, nmem_N + gamma * nmem_P),
        ]
        feat_meta = info.get("feature_stats") or {}
        for fname, ms, ns in c_feat_list:
            st = summarize_binary_scores(ms, ns)
            spatial_rows.append({
                "model": model,
                "n": n_val,
                "seed": seed,
                "feature": fname,
                "auc": st["auc"],
                "strict_tpr1": st["tpr_1fpr"],
                "upstream_tpr1": st["upstream_tpr_1fpr"],
                "mem_mean": float(np.mean(ms)),
                "mem_std": float(np.std(ms)),
                "nmem_mean": float(np.mean(ns)),
                "nmem_std": float(np.std(ns)),
                "P_mem_sat_ge_099": float(np.mean(mem_P >= 0.99)),
                "P_nmem_sat_ge_099": float(np.mean(nmem_P >= 0.99)),
                "C_mem_sat_ge_099": float(np.mean(mem_C >= 0.99)),
                "C_nmem_sat_ge_099": float(np.mean(nmem_C >= 0.99)),
                "T_near_zero_high_rate": feat_meta.get("near_zero_high_rate", ""),
                "T_near_zero_low_rate": feat_meta.get("near_zero_low_rate", ""),
                "replay_P_auc_diff": feat_meta.get("replay_P_auc_diff", ""),
                "replay_T_auc_diff": feat_meta.get("replay_T_auc_diff", ""),
            })

    spatial_fields = [
        "model", "n", "seed", "feature", "auc", "strict_tpr1", "upstream_tpr1",
        "mem_mean", "mem_std", "nmem_mean", "nmem_std",
        "P_mem_sat_ge_099", "P_nmem_sat_ge_099", "C_mem_sat_ge_099", "C_nmem_sat_ge_099",
        "T_near_zero_high_rate", "T_near_zero_low_rate", "replay_P_auc_diff", "replay_T_auc_diff",
    ]
    _write_csv(tables_dir / "spatial.csv", spatial_fields, spatial_rows)

    # 4. Phase D: time_factorial.csv (2x2 L1/L41 x exact/upstream_pipe)
    tf_rows: List[Dict[str, Any]] = []
    for model in ("sd20", "sd14"):
        for seed in (42, 51, 53):
            a_key = f"A_{model}_n1_s{seed}_L1"
            d_key = f"D_{model}_n1_s{seed}_L41"
            cells: Dict[Tuple[int, str], Dict[str, Any]] = {}

            for t_low, key in ((1, a_key), (41, d_key)):
                info = completed_jobs.get(key)
                if not info or not info.get("replay_valid"):
                    continue
                jname = info["job_name"]
                rep_ex = reports_dir / f"{jname}.replay.json"
                rep_up = reports_dir / f"{jname}.upstream.json"
                for smode, rpath in (("exact", rep_ex), ("upstream_pipe", rep_up)):
                    if rpath.exists():
                        rd = strict_load_json(rpath)["results"][0]
                        cells[(t_low, smode)] = {
                            "auc": float(rd["combined"]["auc"]),
                            "strict_tpr1": float(rd["combined"]["tpr_1fpr"]),
                            "upstream_tpr1": float(rd["combined"]["upstream_tpr_1fpr"]),
                            "N_mem_mean": float(rd["norm_only"]["mem_mean"]),
                            "N_nmem_mean": float(rd["norm_only"]["nmem_mean"]),
                            "C_mem_mean": float(rd["cosine_only"]["mem_mean"]),
                            "C_nmem_mean": float(rd["cosine_only"]["nmem_mean"]),
                            "C_auc": float(rd["cosine_only"]["auc"]),
                            "N_auc": float(rd["norm_only"]["auc"]),
                        }

            for (t_low, smode), vals in sorted(cells.items()):
                row = {"model": model, "seed": seed, "t_low": t_low, "score_mode": smode, **vals}
                # Attach contrasts when available
                if (1, "exact") in cells and (41, "exact") in cells:
                    row["delta_time_exact_auc"] = cells[(41, "exact")]["auc"] - cells[(1, "exact")]["auc"]
                    row["delta_time_exact_strict_tpr1"] = cells[(41, "exact")]["strict_tpr1"] - cells[(1, "exact")]["strict_tpr1"]
                if (1, "exact") in cells and (1, "upstream_pipe") in cells:
                    row["delta_score_L1_auc"] = cells[(1, "upstream_pipe")]["auc"] - cells[(1, "exact")]["auc"]
                    row["delta_score_L1_strict_tpr1"] = cells[(1, "upstream_pipe")]["strict_tpr1"] - cells[(1, "exact")]["strict_tpr1"]
                if all(k in cells for k in ((1, "exact"), (41, "exact"), (1, "upstream_pipe"), (41, "upstream_pipe"))):
                    row["interaction_auc"] = (
                        (cells[(41, "upstream_pipe")]["auc"] - cells[(1, "upstream_pipe")]["auc"])
                        - (cells[(41, "exact")]["auc"] - cells[(1, "exact")]["auc"])
                    )
                    row["interaction_strict_tpr1"] = (
                        (cells[(41, "upstream_pipe")]["strict_tpr1"] - cells[(1, "upstream_pipe")]["strict_tpr1"])
                        - (cells[(41, "exact")]["strict_tpr1"] - cells[(1, "exact")]["strict_tpr1"])
                    )
                tf_rows.append(row)

    tf_fields = [
        "model", "seed", "t_low", "score_mode", "auc", "strict_tpr1", "upstream_tpr1",
        "N_auc", "C_auc", "N_mem_mean", "N_nmem_mean", "C_mem_mean", "C_nmem_mean",
        "delta_time_exact_auc", "delta_time_exact_strict_tpr1",
        "delta_score_L1_auc", "delta_score_L1_strict_tpr1",
        "interaction_auc", "interaction_strict_tpr1",
    ]
    if tf_rows:
        _write_csv(tables_dir / "time_factorial.csv", tf_fields, tf_rows)

    # 5. Paired Stratified Bootstrap CIs (paired_ci.csv)
    ci_rows: List[Dict[str, Any]] = []

    def _collect_group_scores(phase: str, model: str, n_val: int, seeds: Sequence[int]):
        mem_ids_ref = None
        nmem_ids_ref = None
        data: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
        gamma = float(MODEL_EXPECTED_SPECS[model]["paper_gamma_1"])
        for s in seeds:
            jkey = f"{phase}_{model}_n{n_val}_s{s}_L1"
            if jkey not in feat_cache:
                continue
            rows = feat_cache[jkey]
            mids = [r["sample_id"] for r in rows if r["split"] == "mem"]
            nids = [r["sample_id"] for r in rows if r["split"] == "nmem"]
            if mem_ids_ref is None:
                mem_ids_ref, nmem_ids_ref = mids, nids
            elif mids != mem_ids_ref or nids != nmem_ids_ref:
                raise ValueError(f"Sample ID alignment mismatch across seeds for {phase} {model} n={n_val}")
            mN, nN = _split_arrays(rows, "N")
            mC, nC = _split_arrays(rows, "C")
            mP, nP = _split_arrays(rows, "P")
            d: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                "N": (mN, nN),
                "N+gamma*C": (mN + gamma * mC, nN + gamma * nC),
                "N-gamma*C": (mN - gamma * mC, nN - gamma * nC),
                "N+gamma*P": (mN + gamma * mP, nN + gamma * nP),
            }
            if model == "sd20":
                d["N-2C"] = (mN - 2.0 * mC, nN - 2.0 * nC)
                d["N+2C"] = (mN + 2.0 * mC, nN + 2.0 * nC)
            data[s] = d
        return mem_ids_ref, nmem_ids_ref, data

    contrasts = [
        ("A", "sd20", 4, (42, 51, 53), "B_primary_sd20_n4_N-2C_vs_N", "N-2C", "N"),
        ("A", "sd20", 4, (42, 51, 53), "B_secondary_sd20_n4_N-2C_vs_paper", "N-2C", "N+gamma*C"),
        ("A", "sd20", 1, (42, 51, 53), "B_bg_sd20_n1_N-2C_vs_N", "N-2C", "N"),
        ("A", "sd20", 1, (42, 51, 53), "B_bg_sd20_n1_N-2C_vs_paper", "N-2C", "N+gamma*C"),
        ("A", "sd14", 4, (42, 51, 53), "B_ctrl_sd14_n4_paper_vs_N", "N+gamma*C", "N"),
        ("A", "sd14", 1, (42, 51, 53), "B_ctrl_sd14_n1_paper_vs_N", "N+gamma*C", "N"),
        ("A", "sd20", 4, (42, 51, 53), "C_spatial_sd20_n4_P_vs_C", "N+gamma*P", "N+gamma*C"),
        ("A", "sd20", 1, (42, 51, 53), "C_spatial_sd20_n1_P_vs_C", "N+gamma*P", "N+gamma*C"),
        ("A", "sd14", 4, (42, 51, 53), "C_spatial_sd14_n4_P_vs_C", "N+gamma*P", "N+gamma*C"),
        ("A", "sd14", 1, (42, 51, 53), "C_spatial_sd14_n1_P_vs_C", "N+gamma*P", "N+gamma*C"),
        ("E", "sd20", 4, (101, 103, 107), "E_newseeds_sd20_n4_N-2C_vs_N", "N-2C", "N"),
        ("E", "sd20", 4, (101, 103, 107), "E_newseeds_sd20_n4_N-2C_vs_paper", "N-2C", "N+gamma*C"),
        ("E", "sd20", 1, (101, 103, 107), "E_newseeds_sd20_n1_N-2C_vs_N", "N-2C", "N"),
        ("E", "sd20", 1, (101, 103, 107), "E_newseeds_sd20_n1_N-2C_vs_paper", "N-2C", "N+gamma*C"),
    ]
    for phase, model, n_val, seeds, cname, m_a, m_b in contrasts:
        mids, nids, gdata = _collect_group_scores(phase, model, n_val, seeds)
        if not gdata or mids is None or nids is None:
            continue
        sa = {s: gdata[s][m_a] for s in sorted(gdata.keys())}
        sb = {s: gdata[s][m_b] for s in sorted(gdata.keys())}
        res = stratified_paired_bootstrap(
            mids, nids, sa, sb,
            n_resamples=BOOTSTRAP_CONFIG["n_resamples"],
            rng_seed=BOOTSTRAP_CONFIG["rng_seed"],
        )
        ci_rows.append({
            "contrast": cname,
            "phase": phase,
            "model": model,
            "n": n_val,
            "method_A": m_a,
            "method_B": m_b,
            "n_seeds": res["n_seeds"],
            "bootstrapped": res["bootstrapped"],
            "n_mem_rows": res["n_mem_rows"],
            "n_mem_clusters": res["n_mem_clusters"],
            "n_nmem_rows": res["n_nmem_rows"],
            "n_nmem_clusters": res["n_nmem_clusters"],
            "cross_class_overlap": res["cross_class_overlap"],
            "tpr_diff_pp": res["point_tpr_diff_pp"],
            "tpr_ci_low_pp": "" if res["tpr_ci_low_pp"] is None else res["tpr_ci_low_pp"],
            "tpr_ci_high_pp": "" if res["tpr_ci_high_pp"] is None else res["tpr_ci_high_pp"],
            "auc_diff": res["point_auc_diff"],
            "auc_ci_low": "" if res["auc_ci_low"] is None else res["auc_ci_low"],
            "auc_ci_high": "" if res["auc_ci_high"] is None else res["auc_ci_high"],
            "wins_tpr": res["wins_tpr"],
            "ties_tpr": res["ties_tpr"],
            "wins_auc": res["wins_auc"],
            "per_seed_tpr_diff_pp": ";".join(f"{s}:{v:+.4f}" for s, v in res["per_seed_tpr_diff_pp"].items()),
            "per_seed_auc_diff": ";".join(f"{s}:{v:+.6f}" for s, v in res["per_seed_auc_diff"].items()),
        })

    ci_fields = [
        "contrast", "phase", "model", "n", "method_A", "method_B", "n_seeds", "bootstrapped",
        "n_mem_rows", "n_mem_clusters", "n_nmem_rows", "n_nmem_clusters", "cross_class_overlap",
        "tpr_diff_pp", "tpr_ci_low_pp", "tpr_ci_high_pp", "auc_diff", "auc_ci_low", "auc_ci_high",
        "wins_tpr", "ties_tpr", "wins_auc", "per_seed_tpr_diff_pp", "per_seed_auc_diff",
    ]
    _write_csv(tables_dir / "paired_ci.csv", ci_fields, ci_rows)

    # 6. Phase E: new_seeds.csv (strictly separate from Table 1)
    e_rows: List[Dict[str, Any]] = []
    for jkey, info in sorted(completed_jobs.items()):
        if info["phase"] != "E" or not info.get("online_valid") or jkey not in feat_cache:
            continue
        rows = feat_cache[jkey]
        n_val = int(info["gen_num"])
        seed = int(info["seed"])
        gamma = float(MODEL_EXPECTED_SPECS["sd20"]["paper_gamma_1"])
        mN, nN = _split_arrays(rows, "N")
        mC, nC = _split_arrays(rows, "C")
        for vname, ms, ns in (
            ("N", mN, nN),
            ("N+0.1C", mN + gamma * mC, nN + gamma * nC),
            ("N-2C", mN - 2.0 * mC, nN - 2.0 * nC),
            ("N+2C", mN + 2.0 * mC, nN + 2.0 * nC),
        ):
            st = summarize_binary_scores(ms, ns)
            e_rows.append({
                "model": "sd20",
                "n": n_val,
                "seed": seed,
                "variant": vname,
                "auc": st["auc"],
                "strict_tpr1": st["tpr_1fpr"],
                "strict_actual_fpr": st["operating_points"]["strict_le"]["1%"]["actual_fpr"],
                "upstream_tpr1": st["upstream_tpr_1fpr"],
                "online_valid": info.get("online_valid"),
                "replay_valid": info.get("replay_valid"),
            })
    if e_rows:
        _write_csv(
            tables_dir / "new_seeds.csv",
            ["model", "n", "seed", "variant", "auc", "strict_tpr1", "strict_actual_fpr", "upstream_tpr1", "online_valid", "replay_valid"],
            e_rows,
        )

    summary_stats = {
        "n_per_seed_A": len(per_seed_rows),
        "n_table1_rows": len(table1_rows),
        "n_ablation_rows": len(ablation_rows),
        "n_prefix_rows": len(prefix_rows),
        "n_spatial_rows": len(spatial_rows),
        "n_time_factorial_rows": len(tf_rows),
        "n_paired_ci_rows": len(ci_rows),
        "n_new_seeds_rows": len(e_rows),
    }
    atomic_write_json(root_dir / "reports" / "aggregation_summary.json", summary_stats)
    return summary_stats
