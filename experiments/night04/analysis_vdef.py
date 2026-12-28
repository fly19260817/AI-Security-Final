"""Phase V (native validation), Phase D (external generalization & transfer), Phase E (2x2), and Phase F (autonomous)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night04.common import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    derive_rng,
    strict_load_json,
    utc_now_iso,
)
from experiments.night04.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_binary_summary,
    compute_unit_tail_stats,
    crossed_block_prompt_bootstrap,
    evaluate_fixed_threshold_labeled,
    evaluate_fixed_threshold_unlabeled,
    paired_block_bootstrap,
    paired_latency_savings_bootstrap,
)


def analyze_phase_v(root_dir: Path) -> Dict[str, Any]:
    """Summarize Phase V native validation (SD20 12 blocks, SD14 8 blocks) with 97.5% CIs & strong static/random controls."""
    runs_v = root_dir / "runs" / "V"
    tables_dir = root_dir / "tables"
    per_block_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    primary_rows: List[Dict[str, Any]] = []
    false_exit_rows: List[Dict[str, Any]] = []

    for model, max_b in (("sd20", 12), ("sd14", 8)):
        blks = []
        for b in range(max_b):
            p = runs_v / f"V_{model}_b{b:02d}.npz"
            if p.exists():
                blks.append((b, np.load(p, allow_pickle=False)))
        if not blks:
            continue
        labels = blks[0][1]["labels"]

        # Discover all methods present across blocks
        method_ids = sorted({k.split("score__", 1)[1] for _, d in blks for k in d.files if k.startswith("score__")})

        # Per-method block aggregates
        by_m: Dict[str, Dict[str, List[float]]] = {m: {"tpr": [], "auc": [], "ms": [], "p95": [], "probes": [], "exit": [], "blks": []} for m in method_ids}
        scores_by_m: Dict[str, List[np.ndarray]] = {m: [] for m in method_ids}

        for b, d in blks:
            for m in method_ids:
                if f"score__{m}" not in d.files:
                    continue
                sc = d[f"score__{m}"]
                ms = d[f"ms__{m}"]
                pr = d[f"probes__{m}"]
                ex = d[f"exited__{m}"]
                bm = compute_binary_summary(labels, sc, 0.01)
                by_m[m]["tpr"].append(bm["strict_tpr"])
                by_m[m]["auc"].append(bm["auc"])
                by_m[m]["ms"].append(float(ms.mean()))
                by_m[m]["p95"].append(float(np.percentile(ms, 95)))
                by_m[m]["probes"].append(float(pr.mean()))
                by_m[m]["exit"].append(float(ex.mean()))
                by_m[m]["blks"].append(b)
                scores_by_m[m].append(sc)
                per_block_rows.append({
                    "model": model, "block": b, "method": m,
                    "strict_tpr1": round(bm["strict_tpr"], 6), "tp": bm["tp"], "fp": bm["fp"],
                    "auc": round(bm["auc"], 6), "mean_ms": round(float(ms.mean()), 3),
                    "p95_ms": round(float(np.percentile(ms, 95)), 3),
                    "mean_probes": round(float(pr.mean()), 3), "exit_rate": round(float(ex.mean()), 4),
                })

            # False-exit attribution for F1_v3 vs H3L1_981
            if "score__F1_v3_981" in d.files and "score__H3L1_981" in d.files:
                s_dyn = d["score__F1_v3_981"]
                s_ref = d["score__H3L1_981"]
                ex_dyn = d["exited__F1_v3_981"].astype(bool)
                bm_d = compute_binary_summary(labels, s_dyn, 0.01)
                bm_r = compute_binary_summary(labels, s_ref, 0.01)
                p_d = (s_dyn >= bm_d["threshold"]) if bm_d["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                p_r = (s_ref >= bm_r["threshold"]) if bm_r["threshold"] is not None else np.zeros(len(labels), dtype=bool)
                pos = (labels == 1)
                missed_from_exit = int(np.sum(pos & p_r & (~p_d) & ex_dyn))
                missed_non_exit = int(np.sum(pos & p_r & (~p_d) & (~ex_dyn)))
                gained = int(np.sum(pos & (~p_r) & p_d))
                false_exit_rows.append({
                    "model": model, "block": b, "method": "F1_v3_981",
                    "pos_exit_rate": round(float(ex_dyn[pos].mean()), 4),
                    "neg_exit_rate": round(float(ex_dyn[~pos].mean()), 4),
                    "h3l1_tp": bm_r["tp"], "dyn_tp": bm_d["tp"],
                    "missed_due_to_early_exit": missed_from_exit,
                    "missed_non_exit_shift": missed_non_exit,
                    "gained_tp": gained,
                })

        for m in method_ids:
            if not by_m[m]["tpr"]:
                continue
            ts = compute_unit_tail_stats(by_m[m]["tpr"])
            summary_rows.append({
                "model": model, "method": m, "n_blocks": ts["n_units"],
                "mean_tpr1": round(ts["mean"], 6), "p10_tpr1": round(ts["p10"], 6),
                "worst10_mean_tpr1": round(ts["worst10_mean"], 6), "fail_lt50_rate": round(ts["fail_lt50_rate"], 4),
                "mean_auc": round(float(np.mean(by_m[m]["auc"])), 6),
                "mean_e2e_ms": round(float(np.mean(by_m[m]["ms"])), 3),
                "mean_p95_ms": round(float(np.mean(by_m[m]["p95"])), 3),
                "mean_probes": round(float(np.mean(by_m[m]["probes"])), 3),
                "mean_exit_rate": round(float(np.mean(by_m[m]["exit"])), 4),
            })

        # Primary & key paired contrasts
        contrasts = [
            ("time_primary" if model == "sd20" else "time_replication", "H3L1_tstar", "H3L1_981"),
            ("efficiency_primary" if model == "sd20" else "efficiency_replication", "F1_v3_981", "H3L1_981"),
            ("eff_vs_strong_static_H2L0", "F1_v3_981", "H2L0_981"),
            ("eff_vs_strong_static_H3L0", "F1_v3_981", "H3L0_981"),
            ("eff_vs_strong_static_H4L0", "F1_v3_981", "H4L0_981"),
            ("eff_vs_random_exit", "F1_v3_981", "random_exit_v3_981"),
            ("eff_vs_forced_continue", "F1_v3_981", "forced_continue_v3_981"),
        ]
        if "Angle_first_981" in by_m and by_m["Angle_first_981"]["tpr"]:
            contrasts.append(("angle_first_vs_H3L1", "Angle_first_981", "H3L1_981"))

        for role, ma, mb in contrasts:
            if ma not in by_m or mb not in by_m:
                continue
            # Align common blocks
            common_b = sorted(set(by_m[ma]["blks"]) & set(by_m[mb]["blks"]))
            if len(common_b) < 2:
                continue
            ia = [by_m[ma]["blks"].index(b) for b in common_b]
            ib = [by_m[mb]["blks"].index(b) for b in common_b]
            ta = [by_m[ma]["tpr"][i] for i in ia]
            tb = [by_m[mb]["tpr"][i] for i in ib]
            aa = [by_m[ma]["auc"][i] for i in ia]
            ab = [by_m[mb]["auc"][i] for i in ib]
            msa = [by_m[ma]["ms"][i] for i in ia]
            msb = [by_m[mb]["ms"][i] for i in ib]

            bt = paired_block_bootstrap(ta, tb, f"V_{model}_{role}_tpr", n_boot=10000, scale=100.0)
            ba = paired_block_bootstrap(aa, ab, f"V_{model}_{role}_auc", n_boot=10000, scale=1.0)
            bl = paired_latency_savings_bootstrap(msa, msb, f"V_{model}_{role}_lat", n_boot=10000)

            crs = None
            if model == "sd20" and role in ("time_primary", "efficiency_primary") and len(common_b) >= 4:
                crs = crossed_block_prompt_bootstrap(
                    labels,
                    np.stack([scores_by_m[ma][i] for i in ia], axis=0),
                    np.stack([scores_by_m[mb][i] for i in ib], axis=0),
                    f"V_{model}_{role}_crossed",
                    target_fpr=0.01,
                    n_boot=2000,
                    scale=100.0,
                )

            passed_rule = ""
            if role == "time_primary":
                passed_rule = str(bool(bt["ci975_lo"] > 0.0))
            elif role == "efficiency_primary":
                passed_rule = str(bool(bt["ci975_lo"] > -1.0 and bl["ci975_lo_pct"] > 15.0))

            primary_rows.append({
                "model": model, "role": role, "method_a": ma, "method_b": mb, "n_blocks": len(common_b),
                "mean_a_tpr1": round(float(np.mean(ta)), 6), "mean_b_tpr1": round(float(np.mean(tb)), 6),
                "delta_tpr1_pp": round(bt["point_diff"], 4), "median_delta_pp": round(bt["median_diff"], 4),
                "ci95_lo_pp": round(bt["ci95_lo"], 4), "ci95_hi_pp": round(bt["ci95_hi"], 4),
                "ci975_lo_pp": round(bt["ci975_lo"], 4), "ci975_hi_pp": round(bt["ci975_hi"], 4),
                "crossed_ci95_lo_pp": round(crs["ci95_lo"], 4) if crs else "",
                "crossed_ci95_hi_pp": round(crs["ci95_hi"], 4) if crs else "",
                "loo_min_pp": round(bt["loo_min"], 4), "loo_max_pp": round(bt["loo_max"], 4),
                "top2_share": round(bt["top2_share"], 4) if bt["top2_share"] is not None else "",
                "wins_ties_losses": f"{bt['wins']}/{bt['ties']}/{bt['losses']}",
                "delta_auc": round(ba["point_diff"], 6), "auc_ci95_lo": round(ba["ci95_lo"], 6), "auc_ci95_hi": round(ba["ci95_hi"], 6),
                "lat_savings_pct": round(bl["point_savings_pct"], 2),
                "lat_ci975_lo_pct": round(bl["ci975_lo_pct"], 2), "lat_ci975_hi_pct": round(bl["ci975_hi_pct"], 2),
                "primary_rule_pass": passed_rule,
            })

    if per_block_rows:
        atomic_write_csv(tables_dir / "v_per_block.csv", list(per_block_rows[0].keys()), per_block_rows)
    if summary_rows:
        atomic_write_csv(tables_dir / "v_method_summary.csv", list(summary_rows[0].keys()), summary_rows)
    if primary_rows:
        atomic_write_csv(tables_dir / "v_paired_contrasts.csv", list(primary_rows[0].keys()), primary_rows)
    if false_exit_rows:
        atomic_write_csv(tables_dir / "v_false_exit_attribution.csv", list(false_exit_rows[0].keys()), false_exit_rows)
    return {"summary_rows": summary_rows, "primary_rows": primary_rows}


def analyze_c4_workloads(root_dir: Path) -> List[Dict[str, Any]]:
    """Compute prevalence-weighted mean latency projections (1%, 5%, 20%, 50%) from C4 microbench raw CSV."""
    bench_dir = root_dir / "bench"
    tables_dir = root_dir / "tables"
    out_rows: List[Dict[str, Any]] = []
    for model in ("sd20", "sd14"):
        raw_p = bench_dir / f"c4_raw_{model}.csv"
        if not raw_p.exists():
            continue
        with open(raw_p, "r", encoding="utf-8", newline="") as f:
            raw = list(csv.DictReader(f))
        methods = sorted({r["method"] for r in raw})
        rng, _ = derive_rng(f"C4_workload_sim_{model}")
        for m in methods:
            pos_ms = np.array([float(r["e2e_ms"]) for r in raw if r["method"] == m and int(r["label"]) == 1], dtype=np.float64)
            neg_ms = np.array([float(r["e2e_ms"]) for r in raw if r["method"] == m and int(r["label"]) == 0], dtype=np.float64)
            for prev in (0.01, 0.05, 0.20, 0.50):
                w_mean = prev * pos_ms.mean() + (1.0 - prev) * neg_ms.mean()
                # Simulate 10,000-query stream for empirical weighted P95 (never linearly weight quantiles!)
                is_pos = rng.random(10000) < prev
                stream = np.where(is_pos, rng.choice(pos_ms, size=10000), rng.choice(neg_ms, size=10000))
                out_rows.append({
                    "model": model, "method": m, "prevalence_pct": round(prev * 100.0, 1),
                    "proj_mean_e2e_ms": round(float(w_mean), 3),
                    "proj_p95_e2e_ms": round(float(np.percentile(stream, 95)), 3),
                    "note": "workload_projection_from_128_microbench",
                })
    if out_rows:
        atomic_write_csv(tables_dir / "c4_workload_projections.csv", list(out_rows[0].keys()), out_rows)
    return out_rows


def analyze_phase_d_external(root_dir: Path) -> Dict[str, Any]:
    """Analyze Phase D external domain generalization & threshold transfer (D-old, D-local, D-cross, D-clean m=300)."""
    runs_d = root_dir / "runs" / "D"
    tables_dir = root_dir / "tables"
    split_m = strict_load_json(root_dir / "split_manifest.json")
    clean_cal_300 = np.array(split_m["old_nmem_clean_cal_300"], dtype=np.int64)

    transfer_rows: List[Dict[str, Any]] = []
    domains = ["old_nmem", "G", "D", "C_flickr30k"]

    for model in ("sd20", "sd14"):
        # Load 8-block calibration runs (450000) per domain
        cal_by_dom: Dict[str, List[Any]] = {}
        test_by_dom: Dict[str, List[Any]] = {}
        for dom in domains:
            c_blks = [np.load(runs_d / f"Dcal_{dom}_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(8) if (runs_d / f"Dcal_{dom}_{model}_b{b:02d}.npz").exists()]
            t_blks = [np.load(runs_d / f"Dtest_{dom}_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(6) if (runs_d / f"Dtest_{dom}_{model}_b{b:02d}.npz").exists()]
            if c_blks:
                cal_by_dom[dom] = c_blks
            if t_blks:
                test_by_dom[dom] = t_blks

        if not cal_by_dom or not test_by_dom:
            continue

        # Discover common methods
        first_t = next(iter(test_by_dom.values()))[0]
        methods = sorted([k.split("score__", 1)[1] for k in first_t.files if k.startswith("score__")])

        # Build balanced 1-score-per-prompt calibration arrays for each domain (full m=500 AND D-clean matched m=300!)
        for panel, m_cap in (("standard_m500", 500), ("D_clean_m300", 300)):
            for alpha in (0.01, 0.05):
                for mid in methods:
                    th_by_cal_dom: Dict[str, Dict[str, Any]] = {}
                    for c_dom, c_blks in cal_by_dom.items():
                        if f"score__{mid}" not in c_blks[0].files:
                            continue
                        n_c = c_blks[0][f"score__{mid}"].shape[0]
                        if panel == "D_clean_m300" and c_dom == "old_nmem":
                            use_idx = clean_cal_300
                        else:
                            use_idx = np.arange(min(m_cap, n_c), dtype=np.int64)
                        # Balanced deterministic block assignment (1 score per prompt across 8 cal blocks)
                        n_cb = len(c_blks)
                        cal_scores = np.array([float(c_blks[i % n_cb][f"score__{mid}"][idx]) for i, idx in enumerate(use_idx)], dtype=np.float64)
                        th_by_cal_dom[c_dom] = calibrate_conservative_quantile_threshold(cal_scores, alpha=alpha)

                    for c_dom, cal_info in th_by_cal_dom.items():
                        for t_dom, t_blks in test_by_dom.items():
                            if f"score__{mid}" not in t_blks[0].files:
                                continue
                            rates, alerts, means, exits, mss = [], [], [], [], []
                            for d in t_blks:
                                sc = d[f"score__{mid}"]
                                ev = evaluate_fixed_threshold_unlabeled(sc, cal_info["threshold"], cal_info["predict_none"])
                                rates.append(ev["alert_rate"])
                                alerts.append(ev["n_alerts"])
                                means.append(ev["score_mean"])
                                exits.append(float(d[f"exited__{mid}"].mean()))
                                mss.append(float(d[f"ms__{mid}"].mean()))
                            r_arr = np.array(rates)
                            regime = "D_old_to_ext" if c_dom == "old_nmem" else ("D_local" if c_dom == t_dom else "D_cross")
                            transfer_rows.append({
                                "model": model, "panel": panel, "alpha": alpha, "method": mid,
                                "cal_domain": c_dom, "test_domain": t_dom, "regime": regime,
                                "evidence_tier": "A3_unlabeled_natural" if t_dom != "old_nmem" else "old_nmem_ref",
                                "m_cal": cal_info["m_cal"], "k_order_stat": cal_info["k_order_stat"],
                                "threshold": round(cal_info["threshold"], 6) if cal_info["threshold"] is not None else "",
                                "n_test_blocks": len(t_blks), "n_test_prompts": int(t_blks[0][f"score__{mid}"].shape[0]),
                                "mean_alert_rate": round(float(r_arr.mean()), 6),
                                "std_alert_rate": round(float(r_arr.std(ddof=0)), 6),
                                "mean_n_alerts": round(float(np.mean(alerts)), 2),
                                "abs_err_from_alpha": round(float(np.mean(np.abs(r_arr - alpha))), 6),
                                "mean_exit_rate": round(float(np.mean(exits)), 4),
                                "mean_e2e_ms": round(float(np.mean(mss)), 3),
                            })

    if transfer_rows:
        atomic_write_csv(tables_dir / "d_external_transfer.csv", list(transfer_rows[0].keys()), transfer_rows)
    return {"n_rows": len(transfer_rows)}


def analyze_phase_e_interaction(root_dir: Path) -> Dict[str, Any]:
    """Analyze Phase E 2x2 interaction: {981, t*} x {static H3L1, dynamic} on 470000 blocks."""
    runs_e = root_dir / "runs" / "E"
    tables_dir = root_dir / "tables"
    rows: List[Dict[str, Any]] = []

    for model, max_b in (("sd20", 6), ("sd14", 4)):
        blks = [np.load(runs_e / f"E_{model}_b{b:02d}.npz", allow_pickle=False) for b in range(max_b) if (runs_e / f"E_{model}_b{b:02d}.npz").exists()]
        if not blks:
            continue
        labels = blks[0]["labels"]
        # 4 cells: H3L1_981, Dyn_981, H3L1_tstar, Dyn_tstar
        tprs = {k: [] for k in ("H3L1_981", "Dyn_981", "H3L1_tstar", "Dyn_tstar")}
        aucs = {k: [] for k in tprs}
        mss = {k: [] for k in tprs}
        exits = {k: [] for k in tprs}
        for d in blks:
            for k in tprs:
                bm = compute_binary_summary(labels, d[f"score__{k}"], 0.01)
                tprs[k].append(bm["strict_tpr"])
                aucs[k].append(bm["auc"])
                mss[k].append(float(d[f"ms__{k}"].mean()))
                exits[k].append(float(d[f"exited__{k}"].mean()))

        # Interaction I = [Y(t*, dyn) - Y(t*, stat)] - [Y(981, dyn) - Y(981, stat)]
        i_tpr = [(tprs["Dyn_tstar"][i] - tprs["H3L1_tstar"][i]) - (tprs["Dyn_981"][i] - tprs["H3L1_981"][i]) for i in range(len(blks))]
        i_ms = [(mss["Dyn_tstar"][i] - mss["H3L1_tstar"][i]) - (mss["Dyn_981"][i] - mss["H3L1_981"][i]) for i in range(len(blks))]
        bb_i = paired_block_bootstrap(i_tpr, np.zeros(len(i_tpr)), f"E_{model}_interaction_tpr", n_boot=10000, scale=100.0)
        rows.append({
            "model": model, "n_blocks": len(blks),
            "H3L1_981_tpr1": round(float(np.mean(tprs["H3L1_981"])), 6),
            "Dyn_981_tpr1": round(float(np.mean(tprs["Dyn_981"])), 6),
            "H3L1_tstar_tpr1": round(float(np.mean(tprs["H3L1_tstar"])), 6),
            "Dyn_tstar_tpr1": round(float(np.mean(tprs["Dyn_tstar"])), 6),
            "interaction_I_tpr_pp": round(bb_i["point_diff"], 4),
            "interaction_ci95_lo_pp": round(bb_i["ci95_lo"], 4),
            "interaction_ci95_hi_pp": round(bb_i["ci95_hi"], 4),
            "H3L1_981_ms": round(float(np.mean(mss["H3L1_981"])), 2),
            "Dyn_981_ms": round(float(np.mean(mss["Dyn_981"])), 2),
            "H3L1_tstar_ms": round(float(np.mean(mss["H3L1_tstar"])), 2),
            "Dyn_tstar_ms": round(float(np.mean(mss["Dyn_tstar"])), 2),
            "interaction_I_ms": round(float(np.mean(i_ms)), 2),
            "Dyn_981_exit": round(float(np.mean(exits["Dyn_981"])), 4),
            "Dyn_tstar_exit": round(float(np.mean(exits["Dyn_tstar"])), 4),
        })
    if rows:
        atomic_write_csv(tables_dir / "e_interaction_2x2.csv", list(rows[0].keys()), rows)
    return {"rows": rows}


def write_phase_f_research_cards(root_dir: Path) -> Path:
    """Write 3 pre-registered Night04 Phase F Research Cards (1 per main direction) BEFORE screening."""
    p = root_dir / "research_cards_F.md"
    if p.exists():
        return p
    ts = utc_now_iso()
    txt = f"""# Night04 Phase F — Three Autonomous Research Proposals (1 per Main Direction)

> **Frozen UTC Timestamp**: `{ts}`

## Proposal F-Domain — Token-Length-Stratified Fixed-Threshold Calibration (`F_len_strat_cal`)
- **Direction**: Source Generalization (Direction A/D).
- **Falsifiable Hypothesis**: External prompt domains (Gustavosta, DiffusionDB, Flickr30k) have substantially different token-length distributions than COCO/old negatives. If `N` or `C` scales with prompt token length, stratifying the fixed `m` calibration prompts into 2 equal-size length bins (short vs long, split at calibration median token length, keeping total `m` identical!) will reduce cross-domain `|alert_rate - 1%|` error by >= 20% relative to a single global threshold.
- **Inference-Time Observables**: Prompt token length (already computed by tokenizer!) + scalar detector score. Zero test labels or test-stream distribution fitting.
- **Baseline**: Global unstratified conservative quantile threshold with identical total `m`.
- **Expected Failure Mode**: Halving per-bin calibration sample size (`m/2`) increases quantile variance, which may outweigh any length-shift correction if score-length correlation is weak.

## Proposal F-Time — Two-Stage Adaptive Timestep-vs-Noise Switching (`F_adaptive_t_switch`)
- **Direction**: Probe Placement (Direction B).
- **Falsifiable Hypothesis**: At `B=2` (`H2L0` budget), after probing `(981, x_1)`, prompts in the uncertain middle band `[q_50, q_95]` benefit from switching the second probe to `(t*, x_2)` (decorrelating timestep + noise), whereas extreme prompts stay on `(981, x_2)`.
- **Inference-Time Observables**: Only `N(981, x_1)` before deciding whether Probe 2 queries `981` or `t*`. Never computes both!
- **Baseline**: Static `T0(981, x_1, x_2)`, `T1(t*, x_1, x_2)`, and `T3(981 x_1 + t* x_2)`.
- **Expected Failure Mode**: Switching timestep changes score scale unless matched, and if `t*` uniformly dominates or trails `981`, conditional switching may be dominated by static `T1` or `T0`.

## Proposal F-Dynamic — SD1.4 Angle-First Asymmetric Cascaded Routing (`F_sd14_angle_first`)
- **Direction**: Dynamic Compute Efficiency (Direction C).
- **Falsifiable Hypothesis**: On SD1.4, `H1L1` (1 high + 1 low, `B=2`) already achieves `AUC ≈ 0.987` because low-t cosine `C` is strongly positive. Unlike SD2.0 where `H1L0`/`H2L0` gates work best, gating on `H1L1` first and only adding 2 extra high probes (`x_2, x_3`) for high-scoring prompts will cut SD1.4 average latency by >= 15% while retaining `H3L1` Strict TPR@1%FPR within <= 1.0 pp (and beating `H2L0`, `H1L1`, and random-exit).
- **Inference-Time Observables**: Only Stage-1 `H1L1` score (`N_0 + 2*C_0`). Physically skips Stage-2 UNet call on exit.
- **Baseline**: Static `H3L1`, static `H2L0`, static `H1L1`, and score-independent `random_exit`.
- **Expected Failure Mode**: If the extra UNet call split (`[2,2]` + `[4]` = 3 calls vs `[6,2]` = 2 calls) incurs launch overhead on SD1.4, wall-clock savings could be smaller than probe savings.
"""
    atomic_write_text(p, txt)
    return p
