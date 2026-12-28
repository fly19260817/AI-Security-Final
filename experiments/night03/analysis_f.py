"""Phase F: Agent-designed open research candidates (Research Cards, R2 0-7 prototyping, R2 8-15 screening, promotion)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from experiments.night02.bank import load_block_bank
from experiments.night02.metrics import compute_method_scores, rotation_indices
from experiments.night03.common import (
    GAMMA_BY_MODEL,
    R2_DEFAULT_DIR,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    derive_rng,
    strict_load_json,
    utc_now_iso,
)
from experiments.night03.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_binary_summary,
    compute_tail_stats,
    evaluate_fixed_threshold,
)


def write_research_cards_before_screening(root_dir: Path) -> Path:
    """Write pre-registered Research Cards for 3 mechanistically distinct candidates BEFORE reading R2 8-15 results."""
    cards_path = root_dir / "research_cards_F.md"
    if cards_path.exists():
        return cards_path
    ts = utc_now_iso()
    content = f"""# Night03 Phase F — Pre-Registered Research Cards

> **Frozen UTC Timestamp (written BEFORE evaluating R2 blocks 8–15)**: `{ts}`
> **Development Split**: R2 blocks 0–7 (`b=0..7`) only.
> **Screening Split**: R2 blocks 8–15 (`b=8..15`), evaluated once after cards & variants are locked.
> **Promotion Rules (Night03 §9.1.3, priority order)**: Accuracy (+1.0 pp TPR & AUC loss <= 0.002) > Stability (+2.0 pp P10 & mean loss <= 1.0 pp) > Deployment (cross-noise |FPR - 1%| MAD relative reduction >= 20% & TPR loss <= 1.0 pp) > Efficiency (real latency reduction >= 15% & TPR loss <= 1.0 pp). At most 1 promoted for 8-block native GPU held-out validation (`seed=340000+10*b+j`).

---

## Card F1 — Single-Prompt Cascaded Early-Exit Probing (`F1_early_exit`)

- **Mechanism**: Instance-level sequential early-exit (confidence gating) on a single prompt. First run a cheap Stage-1 high-noise probe (`H1L0` or `H2L0`). If the prompt's Stage-1 norm score is clearly below a pre-calibrated safe negative quantile (fitted ONLY on R2 blocks 0–7 calibration negatives, zero test labels), exit immediately without executing Stage-2 UNet calls. Only borderline/high-scoring prompts proceed to Stage-2 to complete `H3L1` (strict worst-case budget `B=4`).
- **Single-Prompt Executable**: Yes (zero batch/cross-prompt dependency at inference).
- **Falsifiable Hypothesis**: Because memorized prompts and the top-1% tail occupy the upper extreme of `N`, exiting the bottom 70–85% of prompts after 1–2 probes preserves `H3L1` Strict TPR@1%FPR within <= 1.0 pp while reducing mean UNet probes and real GPU wall-clock latency by >= 30–50% (exceeding the >= 15% Efficiency threshold).
- **Inference-Time Observables**: Only already-computed Stage-1 `N` values (`N_0` or `mean(N_0, N_1)`) and the frozen scalar gate threshold `tau_gate` + median calibration `C` offset `c_offset` from dev blocks 0–7. Zero future features or test labels read.
- **Full Cost & Equal-Average-Budget Baselines**: Worst-case `B=4` (`3 high + 1 low`), average `B_avg` reported explicitly alongside static `H3L1` (`B=4`) and equal-or-lower static `H2L0`/`H1L1` (`B=2`).
- **Primary Target & Promotion Criterion**: **Efficiency** on `SD14` (target model for held-out GPU validation if promoted, where `H3L1` needs both high and low probes; also evaluated on `SD20`): latency reduction >= 15% AND TPR loss <= 1.0 pp vs `H3L1`.
- **Pre-Specified Variants (3)**:
  - `F1_v1`: Stage-1 `H1L0` (1 probe), gate = `q_80` of dev calibration negatives -> Stage-2 adds 2 high + 1 low (`H3L1`).
  - `F1_v2`: Stage-1 `H1L0` (1 probe), gate = `q_70` of dev calibration negatives -> Stage-2 adds 2 high + 1 low (`H3L1`).
  - `F1_v3`: Stage-1 `H2L0` (2 probes), gate = `q_80` of dev calibration negatives -> Stage-2 adds 1 high + 1 low (`H3L1`).
- **Expected Failure Modes**: On high-variance noises (especially SD20 single-noise `H1L0`), a truly memorized prompt could draw an unusually low `N_0` and falsely exit in Stage-1, hurting TPR@1%FPR.
- **Ablation**: Compare `F1_v1` (`H1L0` gate) vs `F1_v3` (`H2L0` gate) to quantify false-exit rate vs latency savings.

---

## Card F2 — Calibration-Anchored Noise-Shift Standardization (`F2_anchor_norm`)

- **Mechanism**: Reference-set location/scale standardization to remove global per-noise score drift in cross-noise fixed-threshold deployment (`D2`/`D3`). Using a fixed anchor subset of `K=32` calibration non-memorized prompts (strictly inside the D calibration fold, NEVER test prompts), evaluate the active deployment noise `x_T` once on the `K` anchors to estimate `(mu_ref(x_T), sd_ref(x_T))`, then standardize test prompt scores before applying the frozen threshold.
- **Single-Prompt Executable**: No (requires one-time per-noise anchor evaluation of `K=32` calibration prompts, amortized across `N_queries` requests served with fixed noise `x_T`).
- **Falsifiable Hypothesis**: Noise-induced threshold drift in `D2`/`D3` is partially driven by a global additive/multiplicative shift of the active noise `x_T`. Standardizing by `K=32` calibration anchors will reduce cross-noise `|actual_FPR - 1%|` MAD by >= 20% with <= 1.0 pp TPR loss vs unnormalized fixed-threshold `H3L1`.
- **Inference-Time Observables**: Fixed `K=32` calibration anchor scores on the active noise `x_T`, plus the single test prompt's `H3L1` score. Never reads test batch statistics or test labels.
- **Full Cost**: One-time `32 * 4 = 128` UNet probes per fixed noise `x_T` (amortized to `+0.13` probes/prompt over 1,000 queries) + `4` probes per query.
- **Primary Target & Promotion Criterion**: **Deployment** on `SD20` `H3L1` cross-noise `D2` (`alpha=1%`): relative reduction in `|actual_FPR - 1%|` MAD >= 20% AND TPR loss <= 1.0 pp vs unnormalized `D2 H3L1`.
- **Pre-Specified Variants (3)**:
  - `F2_v1`: Z-score `(s - mean_anchor) / max(std_anchor, 1e-6)` with `K=32`.
  - `F2_v2`: Location-only shift `s - mean_anchor` with `K=32`.
  - `F2_v3`: Robust median/IQR `(s - med_anchor) / max(iqr_anchor, 1e-6)` with `K=32`.
- **Expected Failure Modes**: If `K=32` anchors are too noisy to estimate the extreme 99th-percentile tail shift (or if tail drift is non-affine / prompt-specific), standardization may add estimation noise and fail to reduce FPR MAD.
- **Ablation**: Location-only (`F2_v2`) vs location+scale (`F2_v1`) to separate mean shift from variance scaling.

---

## Card F3 — High-Norm-Guided Low-Probe Column Selection (`F3_norm_guided_low`)

- **Mechanism**: Strict `B=4` (`3 high + 1 low`) adaptive column routing on a single prompt. After paying for 3 high-noise probes `(N_0, N_1, N_2)`, select which of the 3 already-probed noise columns `j* in {{0, 1, 2}}` to evaluate at `t_low=1` (`C_{{j*}}`) based solely on `(N_0, N_1, N_2)` (never seeing uncomputed `C` values).
- **Single-Prompt Executable**: Yes (zero calibration set, zero extra UNet calls, identical `[6, 2]` batch shape to `H3L1`).
- **Falsifiable Hypothesis**: Exploiting the within-prompt correlation `Cov(N, C)` by selecting `j* = argmin(N)`, `argmax(N)`, or `argmedian(N)` could reduce variance of `mean(N) + gamma * C_{{j*}}` and improve `H3L1` Strict TPR@1%FPR by >= 1.0 pp.
- **Inference-Time Observables**: Only `(N_0, N_1, N_2)` from Stage-1.
- **Full Cost**: Strictly `B=4` (`[6, 2]`), identical to `H3L1`.
- **Primary Target & Promotion Criterion**: **Accuracy** on `SD14` & `SD20` `H3L1`: mean Strict TPR@1%FPR gain >= 1.0 pp AND AUC loss <= 0.002 vs `H3L1` (fixed `j=0`).
- **Pre-Specified Variants (3)**:
  - `F3_v1`: `j* = argmin(N_0, N_1, N_2)`.
  - `F3_v2`: `j* = argmax(N_0, N_1, N_2)`.
  - `F3_v3`: `j* = argmedian(N_0, N_1, N_2)`.
- **Expected Failure Modes**: If `Cov(N, C)` is weak or selecting an extreme `N` column introduces selection bias in `C`, this will yield near-zero or negative gain.
- **Ablation**: Compare all 3 selection rules (`argmin`, `argmax`, `argmedian`) against fixed `j=0` (`H3L1`).
"""
    atomic_write_text(cards_path, content)
    return cards_path


def run_phase_f_screening(root_dir: Path, r2_dir: Path = R2_DEFAULT_DIR) -> Dict[str, Any]:
    """Prototype F1/F2/F3 on R2 blocks 0-7, screen once on R2 blocks 8-15, apply promotion rules, freeze winner."""
    # Step 1: Write Research Cards with UTC timestamp BEFORE touching blocks 8-15
    cards_path = write_research_cards_before_screening(root_dir)
    split_m = strict_load_json(root_dir / "split_manifest.json")
    tables_dir = root_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    nmem_folds = np.array(split_m["folds"]["shared_nmem"]["assignment"], dtype=np.int64)
    mem_folds_by_model = {
        "sd14": np.array(split_m["folds"]["sd14_mem"]["assignment"], dtype=np.int64),
        "sd20": np.array(split_m["folds"]["sd20_mem"]["assignment"], dtype=np.int64),
    }

    # R2 E2E latency reference (ms) for F1 screening efficiency estimate
    r2_lat_ms = {
        "sd14": {"H1L0": 61.26, "H2L0": 93.02, "H3L1": 177.52, "H2L2": 174.73, "H4L0": 161.93},
        "sd20": {"H1L0": 100.61, "H2L0": 180.73, "H3L1": 350.61, "H2L2": 344.49, "H4L0": 356.02},
    }

    screening_rows: List[Dict[str, Any]] = []
    promoted_candidates: List[Dict[str, Any]] = []

    for model in ("sd14", "sd20"):
        banks = [load_block_bank(r2_dir / "banks" / f"{model}_b{b:02d}.npz") for b in range(16)]
        dev_banks = banks[:8]
        scr_banks = banks[8:]
        gamma = GAMMA_BY_MODEL[model]
        labels = banks[0]["labels"]
        n_mem = int((labels == 1).sum())
        n_neg = int((labels == 0).sum())
        mem_folds = mem_folds_by_model[model]

        # Baselines on screening split (blocks 8..15)
        base_methods = {
            "H3L1": {"id": "H3L1", "high": 3, "low": 1, "aggregation": "mean"},
            "H2L2": {"id": "H2L2", "high": 2, "low": 2, "aggregation": "mean"},
            "H4L0": {"id": "H4L0", "high": 4, "low": 0, "aggregation": "mean"},
            "H2L0": {"id": "H2L0", "high": 2, "low": 0, "aggregation": "mean"},
        }
        base_scr_tpr: Dict[str, float] = {}
        base_scr_auc: Dict[str, float] = {}
        base_scr_p10: Dict[str, float] = {}
        for bm_id, bm_spec in base_methods.items():
            bt, ba = [], []
            for bk in scr_banks:
                rt, ra = [], []
                for r in range(8):
                    sc, _ = compute_method_scores(bk["N"], bk["C"], bm_spec, r, gamma)
                    res = compute_binary_summary(labels, sc, 0.01)
                    rt.append(res["strict_tpr"])
                    ra.append(res["auc"])
                bt.append(float(np.mean(rt)))
                ba.append(float(np.mean(ra)))
            ts = compute_tail_stats(bt)
            base_scr_tpr[bm_id] = ts["mean"]
            base_scr_p10[bm_id] = ts["p10"]
            base_scr_auc[bm_id] = float(np.mean(ba))

        # --- Candidate F1: Cascaded Early-Exit (calibrated strictly on dev_banks 0..7 negatives) ---
        dev_N_neg = np.concatenate([bk["N"][n_mem:, :] for bk in dev_banks], axis=1).astype(np.float64)
        dev_C_neg = np.concatenate([bk["C"][n_mem:, :] for bk in dev_banks], axis=1).astype(np.float64)
        exit_c_offset = float(np.median(dev_C_neg))

        f1_variants = [
            ("F1_v1", 1, 80.0),
            ("F1_v2", 1, 70.0),
            ("F1_v3", 2, 80.0),
        ]
        for vid, s1_h, q_pct in f1_variants:
            if s1_h == 1:
                gate_th = float(np.percentile(dev_N_neg.ravel(), q_pct))
                s1_lat = r2_lat_ms[model]["H1L0"]
                s2_extra_lat = r2_lat_ms[model]["H3L1"] - s1_lat + 20.0  # conservative extra call overhead
            else:
                pairs_dev = 0.5 * (dev_N_neg[:, 0::2] + dev_N_neg[:, 1::2])
                gate_th = float(np.percentile(pairs_dev.ravel(), q_pct))
                s1_lat = r2_lat_ms[model]["H2L0"]
                s2_extra_lat = r2_lat_ms[model]["H3L1"] - s1_lat + 20.0

            bt, ba, exit_rates, mean_probes_list = [], [], [], []
            for bk in scr_banks:
                rt, ra = [], []
                for r in range(8):
                    ih, il = rotation_indices(r, 3, 1)
                    N3 = bk["N"][:, ih].astype(np.float64)
                    C1 = bk["C"][:, il[0]].astype(np.float64)
                    s1 = N3[:, :s1_h].mean(axis=1)
                    exited = s1 < gate_th
                    sc = np.where(exited, s1 + gamma * exit_c_offset, N3.mean(axis=1) + gamma * C1)
                    res = compute_binary_summary(labels, sc, 0.01)
                    rt.append(res["strict_tpr"])
                    ra.append(res["auc"])
                    exit_rates.append(float(exited.mean()))
                    mean_probes_list.append(float(np.where(exited, s1_h, 4).mean()))
                bt.append(float(np.mean(rt)))
                ba.append(float(np.mean(ra)))

            ts = compute_tail_stats(bt)
            mean_exit = float(np.mean(exit_rates))
            est_lat = s1_lat + (1.0 - mean_exit) * max(s2_extra_lat, 0.0)
            est_lat_red_pct = (1.0 - est_lat / r2_lat_ms[model]["H3L1"]) * 100.0
            d_tpr_h3 = (ts["mean"] - base_scr_tpr["H3L1"]) * 100.0
            d_auc_h3 = float(np.mean(ba)) - base_scr_auc["H3L1"]
            passed = bool(est_lat_red_pct >= 15.0 and d_tpr_h3 >= -1.0)

            row = {
                "candidate": "F1_early_exit",
                "variant": vid,
                "model": model,
                "target_axis": "efficiency",
                "primary_baseline": "H3L1",
                "scr_mean_tpr1": round(ts["mean"], 6),
                "scr_p10_tpr1": round(ts["p10"], 6),
                "scr_mean_auc": round(float(np.mean(ba)), 6),
                "delta_vs_H3L1_pp": round(d_tpr_h3, 4),
                "delta_vs_H2L2_pp": round((ts["mean"] - base_scr_tpr["H2L2"]) * 100.0, 4),
                "delta_vs_H4L0_pp": round((ts["mean"] - base_scr_tpr["H4L0"]) * 100.0, 4),
                "delta_auc_vs_H3L1": round(d_auc_h3, 6),
                "aux_metric_name": "est_latency_red_pct",
                "aux_metric_val": round(est_lat_red_pct, 2),
                "mean_probes": round(float(np.mean(mean_probes_list)), 3),
                "exit_rate": round(mean_exit, 4),
                "passed_promotion_rule": passed,
                "params_json": f'{{"stage1_h":{s1_h},"q_pct":{q_pct},"gate_th":{gate_th:.6f},"exit_c_offset":{exit_c_offset:.6f}}}',
            }
            screening_rows.append(row)
            if passed and model == "sd14":  # Card F1 designated SD14 as primary held-out target model
                promoted_candidates.append({
                    "priority_rank": 4,  # efficiency
                    "axis": "efficiency",
                    "gain_metric": est_lat_red_pct,
                    "row": row,
                    "config": {
                        "candidate": "F1_early_exit",
                        "variant": vid,
                        "model": model,
                        "stage1_h": s1_h,
                        "stage2_extra_h": 3 - s1_h,
                        "stage2_l": 1,
                        "gate_threshold": gate_th,
                        "exit_c_offset": exit_c_offset,
                    },
                })

        # --- Candidate F2: Calibration-Anchored Noise-Shift Standardization (Deployment D2 H3L1 alpha=1%) ---
        S_scr = np.empty((8, 8, len(labels)), dtype=np.float64)
        for bi, bk in enumerate(scr_banks):
            for r in range(8):
                S_scr[bi, r], _ = compute_method_scores(bk["N"], bk["C"], base_methods["H3L1"], r, gamma)

        # Unnormalized D2 baseline on scr_banks (ring within blocks 8..15)
        def _eval_d2_norm(mode: str) -> Tuple[float, float, float]:
            blk_tprs, blk_fprs = [], []
            rng_anc, _ = derive_rng(f"F2_anchor_{model}_{mode}")
            for bi in range(8):
                rt, rf = [], []
                prev_bi = (bi - 1) % 8
                for r in range(8):
                    tp = fp = npos = nneg = 0
                    for f in range(5):
                        cal_neg_idx = np.where(nmem_folds != f)[0]
                        tst_neg_mask = (nmem_folds == f)
                        tst_pos_mask = (mem_folds == f)
                        # Fixed 32 anchors strictly inside cal_neg_idx
                        anc_idx = cal_neg_idx[:32]
                        rest_cal_idx = cal_neg_idx[32:]
                        cal_raw = S_scr[prev_bi, r, n_mem + rest_cal_idx]
                        cal_anc = S_scr[prev_bi, r, n_mem + anc_idx]
                        tst_anc = S_scr[bi, r, n_mem + anc_idx]
                        tst_pos_raw = S_scr[bi, r, :n_mem][tst_pos_mask]
                        tst_neg_raw = S_scr[bi, r, n_mem:][tst_neg_mask]

                        if mode == "none":
                            c_s = S_scr[prev_bi, r, n_mem + cal_neg_idx]
                            t_p, t_n = tst_pos_raw, tst_neg_raw
                        elif mode == "zscore":
                            c_s = (cal_raw - cal_anc.mean()) / max(cal_anc.std(ddof=1), 1e-6)
                            t_p = (tst_pos_raw - tst_anc.mean()) / max(tst_anc.std(ddof=1), 1e-6)
                            t_n = (tst_neg_raw - tst_anc.mean()) / max(tst_anc.std(ddof=1), 1e-6)
                        elif mode == "mean_shift":
                            c_s = cal_raw - cal_anc.mean()
                            t_p = tst_pos_raw - tst_anc.mean()
                            t_n = tst_neg_raw - tst_anc.mean()
                        elif mode == "med_iqr":
                            c_iqr = max(float(np.percentile(cal_anc, 75) - np.percentile(cal_anc, 25)), 1e-6)
                            t_iqr = max(float(np.percentile(tst_anc, 75) - np.percentile(tst_anc, 25)), 1e-6)
                            c_s = (cal_raw - np.median(cal_anc)) / c_iqr
                            t_p = (tst_pos_raw - np.median(tst_anc)) / t_iqr
                            t_n = (tst_neg_raw - np.median(tst_anc)) / t_iqr
                        else:
                            raise ValueError(mode)

                        cal = calibrate_conservative_quantile_threshold(c_s, alpha=0.01)
                        ts = np.concatenate([t_p, t_n])
                        tl = np.concatenate([np.ones(t_p.size, dtype=np.int64), np.zeros(t_n.size, dtype=np.int64)])
                        ev = evaluate_fixed_threshold(tl, ts, cal["threshold"], cal["predict_none"])
                        tp += ev["tp"]
                        fp += ev["fp"]
                        npos += ev["n_pos"]
                        nneg += ev["n_neg"]
                    rt.append(tp / npos)
                    rf.append(fp / nneg)
                blk_tprs.append(float(np.mean(rt)))
                blk_fprs.append(float(np.mean(rf)))
            bf = np.array(blk_fprs)
            mad = float(np.mean(np.abs(bf - 0.01)))
            return float(np.mean(blk_tprs)), float(bf.mean()), mad

        base_d2_tpr, base_d2_fpr, base_d2_mad = _eval_d2_norm("none")
        for vid, mode in (("F2_v1", "zscore"), ("F2_v2", "mean_shift"), ("F2_v3", "med_iqr")):
            mtpr, mfpr, mmad = _eval_d2_norm(mode)
            mad_red_pct = ((base_d2_mad - mmad) / base_d2_mad * 100.0) if base_d2_mad > 1e-12 else 0.0
            d_tpr_pp = (mtpr - base_d2_tpr) * 100.0
            passed = bool(base_d2_mad > 1e-12 and mad_red_pct >= 20.0 and d_tpr_pp >= -1.0)
            row = {
                "candidate": "F2_anchor_norm",
                "variant": vid,
                "model": model,
                "target_axis": "deployment",
                "primary_baseline": "D2_H3L1_unnorm",
                "scr_mean_tpr1": round(mtpr, 6),
                "scr_p10_tpr1": "",
                "scr_mean_auc": "",
                "delta_vs_H3L1_pp": round(d_tpr_pp, 4),
                "delta_vs_H2L2_pp": "",
                "delta_vs_H4L0_pp": "",
                "delta_auc_vs_H3L1": "",
                "aux_metric_name": "fpr_mad_rel_red_pct",
                "aux_metric_val": round(mad_red_pct, 2),
                "mean_probes": 4.0,
                "exit_rate": "",
                "passed_promotion_rule": passed,
                "params_json": f'{{"mode":"{mode}","K_anchor":32,"base_mad":{base_d2_mad:.6f},"cand_mad":{mmad:.6f}}}',
            }
            screening_rows.append(row)
            if passed and model == "sd20":
                promoted_candidates.append({
                    "priority_rank": 3,  # deployment
                    "axis": "deployment",
                    "gain_metric": mad_red_pct,
                    "row": row,
                    "config": {"candidate": "F2_anchor_norm", "variant": vid, "model": model, "mode": mode, "K_anchor": 32},
                })

        # --- Candidate F3: High-Norm-Guided Low-Probe Column Selection (Strict B=4 Accuracy) ---
        for vid, rule in (("F3_v1", "argmin"), ("F3_v2", "argmax"), ("F3_v3", "argmedian")):
            bt, ba = [], []
            for bk in scr_banks:
                rt, ra = [], []
                for r in range(8):
                    ih, _ = rotation_indices(r, 3, 1)
                    N3 = bk["N"][:, ih].astype(np.float64)
                    C3 = bk["C"][:, ih].astype(np.float64)
                    if rule == "argmin":
                        j_star = np.argmin(N3, axis=1)
                    elif rule == "argmax":
                        j_star = np.argmax(N3, axis=1)
                    else:
                        j_star = np.argsort(N3, axis=1)[:, 1]
                    c_sel = C3[np.arange(len(labels)), j_star]
                    sc = N3.mean(axis=1) + gamma * c_sel
                    res = compute_binary_summary(labels, sc, 0.01)
                    rt.append(res["strict_tpr"])
                    ra.append(res["auc"])
                bt.append(float(np.mean(rt)))
                ba.append(float(np.mean(ra)))
            ts = compute_tail_stats(bt)
            d_tpr_h3 = (ts["mean"] - base_scr_tpr["H3L1"]) * 100.0
            d_auc_h3 = float(np.mean(ba)) - base_scr_auc["H3L1"]
            passed = bool(d_tpr_h3 >= 1.0 and d_auc_h3 >= -0.002)
            row = {
                "candidate": "F3_norm_guided_low",
                "variant": vid,
                "model": model,
                "target_axis": "accuracy",
                "primary_baseline": "H3L1",
                "scr_mean_tpr1": round(ts["mean"], 6),
                "scr_p10_tpr1": round(ts["p10"], 6),
                "scr_mean_auc": round(float(np.mean(ba)), 6),
                "delta_vs_H3L1_pp": round(d_tpr_h3, 4),
                "delta_vs_H2L2_pp": round((ts["mean"] - base_scr_tpr["H2L2"]) * 100.0, 4),
                "delta_vs_H4L0_pp": round((ts["mean"] - base_scr_tpr["H4L0"]) * 100.0, 4),
                "delta_auc_vs_H3L1": round(d_auc_h3, 6),
                "aux_metric_name": "delta_p10_pp",
                "aux_metric_val": round((ts["p10"] - base_scr_p10["H3L1"]) * 100.0, 4),
                "mean_probes": 4.0,
                "exit_rate": "",
                "passed_promotion_rule": passed,
                "params_json": f'{{"rule":"{rule}"}}',
            }
            screening_rows.append(row)
            if passed:
                promoted_candidates.append({
                    "priority_rank": 1,  # accuracy
                    "axis": "accuracy",
                    "gain_metric": d_tpr_h3,
                    "row": row,
                    "config": {"candidate": "F3_norm_guided_low", "variant": vid, "model": model, "rule": rule},
                })

    atomic_write_csv(
        tables_dir / "f_screening_results.csv",
        ["candidate", "variant", "model", "target_axis", "primary_baseline", "scr_mean_tpr1", "scr_p10_tpr1", "scr_mean_auc", "delta_vs_H3L1_pp", "delta_vs_H2L2_pp", "delta_vs_H4L0_pp", "delta_auc_vs_H3L1", "aux_metric_name", "aux_metric_val", "mean_probes", "exit_rate", "passed_promotion_rule", "params_json"],
        screening_rows,
    )

    # Select at most 1 promoted candidate per pre-specified priority order (accuracy > stability > deployment > efficiency)
    winner = None
    if promoted_candidates:
        promoted_candidates.sort(key=lambda x: (x["priority_rank"], -x["gain_metric"]))
        winner = promoted_candidates[0]

    frozen = {
        "utc": utc_now_iso(),
        "research_cards_path": str(cards_path),
        "n_candidates_evaluated": len(screening_rows),
        "n_passed_threshold": len(promoted_candidates),
        "promoted": winner is not None,
        "winner": winner,
    }
    atomic_write_json(root_dir / "frozen_f_candidate.json", frozen)
    return frozen
