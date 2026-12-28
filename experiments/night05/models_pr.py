"""Stage I development, fitting, screening, and freezing for P (prompt correction), R (noise reliability), and G (reliability-gated early exit).

STRICT ISOLATION GUARANTEE:
- P models fit ONLY on F_neg (136 negatives) using R2 blocks 0-7 (5-fold family CV), screened on R2 blocks 8-15.
- R models predict F_pos/F_neg single-column strict TPR@5% (never Q!) using R2 blocks 0-7 (group CV by block), screened on R2 blocks 8-15.
- G thresholds (tau, c0, reliability cutoff) fit ONLY on F_neg/F_pos R2 blocks 0-7.
- Predictor and evaluator are physically separated: predictors NEVER receive Q responses, labels, or future columns.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.night05.common import (
    GAMMA_BY_MODEL,
    R2_DIR,
    atomic_write_csv,
    atomic_write_json,
    derive_rng,
    sha256_text,
    strict_load_json,
    utc_now_iso,
)
from experiments.night05.metrics import compute_binary_summary, spearman_corr
from experiments.night05.text_features import FEATURE_NAMES_12

RIDGE_ALPHAS: List[float] = [0.001, 0.01, 0.1, 1.0, 10.0]


# ---- Pure NumPy Ridge Regression (intercept unpenalized, MSE sample-mean objective) ----

def fit_ridge_std(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    near_const_eps: float = 1e-8,
) -> Dict[str, Any]:
    """Fit Ridge regression minimizing (1/n)||y - b - Z w||^2 + alpha ||w||^2 with in-fold standardization."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    mu_x = X.mean(axis=0)
    sd_x = X.std(axis=0, ddof=0)
    active = sd_x > near_const_eps
    mu_y = float(y.mean())

    w_full = np.zeros(d, dtype=np.float64)
    if np.any(active):
        Z = (X[:, active] - mu_x[active]) / sd_x[active]
        yc = y - mu_y
        # (1/n) Z^T Z + alpha I
        k = int(active.sum())
        A = (Z.T @ Z) / float(n) + float(alpha) * np.eye(k, dtype=np.float64)
        rhs = (Z.T @ yc) / float(n)
        w_act = np.linalg.solve(A, rhs)
        w_full[active] = w_act

    return {
        "alpha": float(alpha),
        "mu_x": mu_x.tolist(),
        "sd_x": sd_x.tolist(),
        "active_mask": active.tolist(),
        "intercept": mu_y,
        "coef": w_full.tolist(),
    }


def predict_ridge_std(model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu_x = np.asarray(model["mu_x"], dtype=np.float64)
    sd_x = np.asarray(model["sd_x"], dtype=np.float64)
    active = np.asarray(model["active_mask"], dtype=bool)
    coef = np.asarray(model["coef"], dtype=np.float64)
    pred = np.full(X.shape[0], float(model["intercept"]), dtype=np.float64)
    if np.any(active):
        Z = (X[:, active] - mu_x[active]) / sd_x[active]
        pred = pred + Z @ coef[active]
    return pred


def make_group_folds(group_ids: Sequence[int], n_folds: int, salt: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic group-intact k-fold split returning list of (train_idx, val_idx)."""
    by_g: Dict[int, List[int]] = {}
    for i, g in enumerate(group_ids):
        by_g.setdefault(int(g), []).append(i)
    groups = sorted(by_g.items(), key=lambda kv: (-len(kv[1]), sha256_text(f"{salt}:{kv[0]}")))
    fold_bins: List[List[int]] = [[] for _ in range(n_folds)]
    for _g, members in groups:
        best_f = min(range(n_folds), key=lambda f: (len(fold_bins[f]), f))
        fold_bins[best_f].extend(members)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = set(range(len(group_ids)))
    for f in range(n_folds):
        val = np.array(sorted(fold_bins[f]), dtype=np.int64)
        trn = np.array(sorted(all_idx - set(fold_bins[f])), dtype=np.int64)
        folds.append((trn, val))
    return folds


def cv_select_ridge(
    X: np.ndarray,
    y: np.ndarray,
    group_ids: Sequence[int],
    n_folds: int,
    salt: str,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, Any]]:
    """Select Ridge alpha by group-level CV MAE (near-ties within 1e-4 prefer stronger regularization)."""
    folds = make_group_folds(group_ids, n_folds=n_folds, salt=salt)
    mae_by_alpha: Dict[float, float] = {}
    oof_by_alpha: Dict[float, np.ndarray] = {}

    for a in alphas:
        oof = np.empty(len(y), dtype=np.float64)
        for trn, val in folds:
            m = fit_ridge_std(X[trn], y[trn], alpha=a)
            oof[val] = predict_ridge_std(m, X[val])
        mae_by_alpha[float(a)] = float(np.mean(np.abs(y - oof)))
        oof_by_alpha[float(a)] = oof

    min_mae = min(mae_by_alpha.values())
    # Near-ties within 1e-4 prefer stronger regularization (larger alpha)
    best_alpha = max(a for a, mae in mae_by_alpha.items() if mae <= min_mae + 1e-4)
    final_model = fit_ridge_std(X, y, alpha=best_alpha)
    return final_model, oof_by_alpha[best_alpha], {
        "best_alpha": best_alpha,
        "mae_by_alpha": {str(k): round(v, 6) for k, v in mae_by_alpha.items()},
    }


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


# ---- Load R2 Banks (16 blocks x 8 cols per model) ----

def load_r2_banks(model: str) -> Dict[str, Any]:
    """Load R2 banks 0..15 for `model` (excluding S_ smoke files)."""
    N_list, C_list, xT_list = [], [], []
    labels = None
    for b in range(16):
        p = R2_DIR / "banks" / f"{model}_b{b:02d}.npz"
        d = np.load(p, allow_pickle=False)
        N_list.append(d["N"].astype(np.float64))
        C_list.append(d["C"].astype(np.float64))
        xT_list.append(d["x_T"].astype(np.float32))
        if labels is None:
            labels = d["labels"].astype(np.int64)
    return {
        "N": np.stack(N_list, axis=0),   # (16, n_total, 8)
        "C": np.stack(C_list, axis=0),   # (16, n_total, 8)
        "x_T": np.stack(xT_list, axis=0),  # (16, 8, C, H, W)
        "labels": labels,
        "n_mem": int((labels == 1).sum()),
        "n_nmem": int((labels == 0).sum()),
    }


# ---- P Models: Conditional Strength Prediction & Correction (§5) ----

def apply_p_correction(
    n_bar: np.ndarray,
    c_bar: Optional[np.ndarray],
    X_feat: np.ndarray,
    p_bundle: Dict[str, Any],
    variant: str,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply frozen P correction variant to (n_bar, c_bar, X_feat) -> (corrected_score, applied_offset)."""
    n_bar = np.asarray(n_bar, dtype=np.float64)
    c_term = (gamma * np.asarray(c_bar, dtype=np.float64)) if c_bar is not None else np.zeros_like(n_bar)
    raw_score = n_bar + c_term

    if variant == "P0":
        return raw_score, np.zeros_like(n_bar)

    if variant in ("P_Ridge", "P_partial", "P_no_trunc", "P_length", "P_gam"):
        sub = p_bundle["variants"][variant]
        X_use = _transform_p_features(X_feat, variant)
        mu_hat = predict_ridge_std(sub["model"], X_use)
        lo, hi = float(sub["clip_lo"]), float(sub["clip_hi"])
        mu0 = float(sub["mu0"])
        strength = float(sub.get("strength", 1.0))
        offset = strength * (np.clip(mu_hat, lo, hi) - mu0)
        return (n_bar - offset) + c_term, offset

    if variant == "P_log":
        sub = p_bundle["variants"]["P_log"]
        log_mu_hat = predict_ridge_std(sub["model"], X_feat)
        log_clip = np.clip(log_mu_hat, float(sub["clip_lo"]), float(sub["clip_hi"]))
        ratio = np.exp(float(sub["mu0_log"]) - log_clip)
        # Damped multiplicative ratio clipped to [0.7, 1.4] applied ONLY to n_bar
        ratio = np.clip(ratio, float(sub["ratio_lo"]), float(sub["ratio_hi"]))
        corr_n = n_bar * ratio
        return corr_n + c_term, (n_bar - corr_n)

    if variant == "P_scale":
        sub = p_bundle["variants"]["P_scale"]
        mu_hat = np.clip(predict_ridge_std(sub["mean_model"], X_feat), float(sub["clip_lo"]), float(sub["clip_hi"]))
        mu0 = float(sub["mu0"])
        sig_raw = predict_ridge_std(sub["scale_model"], X_feat)
        sig_global = float(sub["global_scale"])
        sig_floor = float(sub["scale_floor"])
        shrink = float(sub["shrink"])
        sig_hat = np.maximum(sig_floor, (1.0 - shrink) * sig_raw + shrink * sig_global)
        # Map standardized residual back to global scale + mu0, then add C
        corr_n = mu0 + (n_bar - mu_hat) * (sig_global / sig_hat)
        return corr_n + c_term, (n_bar - corr_n)

    if variant == "Z_only_pos":
        sub = p_bundle["variants"]["P_Ridge"]
        mu_hat = predict_ridge_std(sub["model"], X_feat)
        return mu_hat, mu_hat
    if variant == "Z_only_neg":
        sub = p_bundle["variants"]["P_Ridge"]
        mu_hat = predict_ridge_std(sub["model"], X_feat)
        return -mu_hat, -mu_hat
    if variant == "Z_only_len":
        return X_feat[:, 0].astype(np.float64), X_feat[:, 0].astype(np.float64)

    raise ValueError(f"Unknown P variant: {variant}")


def _transform_p_features(X_feat: np.ndarray, variant: str) -> np.ndarray:
    X = np.asarray(X_feat, dtype=np.float64)
    if variant == "P_length":
        L = X[:, 0:1]
        return np.hstack([L, L ** 2])
    if variant == "P_no_trunc":
        return np.delete(X, 1, axis=1)
    if variant == "P_gam":
        # Lightweight regularized additive quadratic expansion of the 12 features (24 dims, strong ridge)
        return np.hstack([X, X ** 2])
    return X


def develop_and_freeze_p_models(out_dir: Path, role_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Fit all P models ONLY on F_neg R2 blocks 0-7, screen on 8-15, run P1 decomposition & P_shuffle."""
    frozen_path = out_dir / "provenance" / "frozen_p_models.json"
    if frozen_path.exists():
        return strict_load_json(frozen_path)

    f_neg = np.array(role_manifest["old_neg_shared"]["F_neg"], dtype=np.int64)
    neg_fams = np.array(role_manifest["old_neg_shared"]["neg_family_ids"], dtype=np.int64)
    f_neg_fams = neg_fams[f_neg]

    result: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}
    diag_rows: List[Dict[str, Any]] = []
    decomp_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        banks = load_r2_banks(model)
        n_mem = banks["n_mem"]
        feats = np.load(out_dir / "features" / f"text_features_{model}.npz", allow_pickle=False)
        X_nmem = feats["old_nmem_X"].astype(np.float64)
        X_f = X_nmem[f_neg]

        # N on F_neg: blocks 0-7 (64 cols) and blocks 8-15 (64 cols)
        N_nmem_all = banks["N"][:, n_mem:, :]  # (16, 500, 8)
        N_f_dev = N_nmem_all[:8, f_neg, :].transpose(1, 0, 2).reshape(len(f_neg), 64)   # (136, 64)
        N_f_scr = N_nmem_all[8:, f_neg, :].transpose(1, 0, 2).reshape(len(f_neg), 64)   # (136, 64)

        mu_dev = N_f_dev.mean(axis=1)
        mu_scr = N_f_scr.mean(axis=1)
        sd_dev = N_f_dev.std(axis=1, ddof=0)

        # P1 Two-way decomposition on F_neg (136 x 64 dev, and full 136 x 128)
        for tag, M in (("R2_dev_0_7", N_f_dev), ("R2_all_0_15", np.hstack([N_f_dev, N_f_scr]))):
            grand = float(M.mean())
            row_eff = M.mean(axis=1, keepdims=True) - grand
            col_eff = M.mean(axis=0, keepdims=True) - grand
            resid = M - grand - row_eff - col_eff
            ss_tot = float(np.sum((M - grand) ** 2))
            ss_row = float(M.shape[1] * np.sum(row_eff ** 2))
            ss_col = float(M.shape[0] * np.sum(col_eff ** 2))
            ss_res = float(np.sum(resid ** 2))
            split_rho = spearman_corr(mu_dev, mu_scr)
            decomp_rows.append({
                "model": model, "split": tag, "n_prompts": M.shape[0], "n_cols": M.shape[1],
                "grand_mean": round(grand, 6),
                "ss_row_pct": round(100.0 * ss_row / ss_tot, 2),
                "ss_col_pct": round(100.0 * ss_col / ss_tot, 2),
                "ss_resid_pct": round(100.0 * ss_res / ss_tot, 2),
                "dev_vs_scr_row_spearman": round(split_rho, 4) if split_rho is not None else "",
            })

        mu0 = float(mu_dev.mean())
        clip_lo, clip_hi = float(np.percentile(mu_dev, 5)), float(np.percentile(mu_dev, 95))

        variants: Dict[str, Any] = {}
        # 1. P_Ridge (main)
        m_ridge, oof_ridge, cv_ridge = cv_select_ridge(X_f, mu_dev, f_neg_fams, n_folds=5, salt=f"p_ridge_{model}")
        variants["P_Ridge"] = {
            "model": m_ridge, "cv": cv_ridge, "mu0": mu0, "clip_lo": clip_lo, "clip_hi": clip_hi, "strength": 1.0,
        }
        # 2. P_partial (same model, strength=0.5)
        variants["P_partial"] = {
            "model": m_ridge, "cv": cv_ridge, "mu0": mu0, "clip_lo": clip_lo, "clip_hi": clip_hi, "strength": 0.5,
        }
        # 3. P_length
        X_len = _transform_p_features(X_f, "P_length")
        m_len, oof_len, cv_len = cv_select_ridge(X_len, mu_dev, f_neg_fams, n_folds=5, salt=f"p_len_{model}")
        variants["P_length"] = {
            "model": m_len, "cv": cv_len, "mu0": mu0, "clip_lo": clip_lo, "clip_hi": clip_hi, "strength": 1.0,
        }
        # 4. P_no_trunc (ablation without is_truncated)
        X_nt = _transform_p_features(X_f, "P_no_trunc")
        m_nt, oof_nt, cv_nt = cv_select_ridge(X_nt, mu_dev, f_neg_fams, n_folds=5, salt=f"p_notrunc_{model}")
        variants["P_no_trunc"] = {
            "model": m_nt, "cv": cv_nt, "mu0": mu0, "clip_lo": clip_lo, "clip_hi": clip_hi, "strength": 1.0,
        }
        # 5. P_gam (quadratic additive, strong ridge)
        X_gam = _transform_p_features(X_f, "P_gam")
        m_gam, oof_gam, cv_gam = cv_select_ridge(X_gam, mu_dev, f_neg_fams, n_folds=5, salt=f"p_gam_{model}", alphas=[0.1, 1.0, 10.0, 50.0])
        variants["P_gam"] = {
            "model": m_gam, "cv": cv_gam, "mu0": mu0, "clip_lo": clip_lo, "clip_hi": clip_hi, "strength": 1.0,
        }
        # 6. P_log
        eps_log = 1e-3
        y_log = np.log(np.maximum(mu_dev, eps_log))
        m_log, oof_log, cv_log = cv_select_ridge(X_f, y_log, f_neg_fams, n_folds=5, salt=f"p_log_{model}")
        variants["P_log"] = {
            "model": m_log, "cv": cv_log, "eps": eps_log,
            "mu0_log": float(y_log.mean()),
            "clip_lo": float(np.percentile(y_log, 5)),
            "clip_hi": float(np.percentile(y_log, 95)),
            "ratio_lo": 0.70, "ratio_hi": 1.40,
        }
        # 7. P_scale (conditional cross-noise std shrunk toward global std)
        m_sc, oof_sc, cv_sc = cv_select_ridge(X_f, sd_dev, f_neg_fams, n_folds=5, salt=f"p_scale_{model}")
        global_sd = float(sd_dev.mean())
        variants["P_scale"] = {
            "mean_model": m_ridge, "scale_model": m_sc, "cv_scale": cv_sc,
            "mu0": mu0, "clip_lo": clip_lo, "clip_hi": clip_hi,
            "global_scale": global_sd, "scale_floor": float(max(1e-3, 0.5 * global_sd)), "shrink": 0.35,
        }

        # Diagnostics on OOF (new prompt + new noise: evaluate oof_pred against mu_scr!) and swap-noise (mu_dev vs mu_scr)
        const_oof = np.full_like(mu_dev, mu0)
        for vname, oof_p in (
            ("Z0_const", const_oof),
            ("P_length", oof_len),
            ("P_Ridge", oof_ridge),
            ("P_no_trunc", oof_nt),
            ("P_gam", oof_gam),
            ("P_log_exp", np.exp(oof_log)),
        ):
            # In-noise OOF (new prompt, same dev noise) vs Cross-noise OOF (new prompt + new scr noise)
            r2_same = _r2_score(mu_dev, oof_p)
            mae_same = float(np.mean(np.abs(mu_dev - oof_p)))
            rho_same = spearman_corr(mu_dev, oof_p)
            r2_cross = _r2_score(mu_scr, oof_p)
            mae_cross = float(np.mean(np.abs(mu_scr - oof_p)))
            rho_cross = spearman_corr(mu_scr, oof_p)
            # High-tail residual (top 10% of mu_scr)
            hi_mask = mu_scr >= np.percentile(mu_scr, 90)
            hi_mae = float(np.mean(np.abs(mu_scr[hi_mask] - oof_p[hi_mask])))
            diag_rows.append({
                "model": model, "variant": vname,
                "oof_r2_same_noise": round(r2_same, 4), "oof_mae_same_noise": round(mae_same, 5),
                "oof_spearman_same": round(rho_same, 4) if rho_same is not None else "",
                "oof_r2_new_noise": round(r2_cross, 4), "oof_mae_new_noise": round(mae_cross, 5),
                "oof_spearman_new_noise": round(rho_cross, 4) if rho_cross is not None else "",
                "top10_tail_mae_new_noise": round(hi_mae, 5),
            })

        # P_shuffle (100 family-level permutations of mu_dev)
        rng, _ = derive_rng(f"p_shuffle_{model}")
        folds = make_group_folds(f_neg_fams, n_folds=5, salt=f"p_ridge_{model}")
        shuf_r2s: List[float] = []
        unique_fams = np.unique(f_neg_fams)
        for _ in range(100):
            # Permute family mean targets across families
            perm_y = mu_dev.copy()
            perm_idx = rng.permutation(len(mu_dev))
            perm_y = mu_dev[perm_idx]
            oof_s = np.empty_like(mu_dev)
            for trn, val in folds:
                ms = fit_ridge_std(X_f[trn], perm_y[trn], alpha=cv_ridge["best_alpha"])
                oof_s[val] = predict_ridge_std(ms, X_f[val])
            shuf_r2s.append(_r2_score(mu_scr, oof_s))

        # Label predictability diagnostic (Z-only AUC on F_pos vs F_neg, strictly diagnostic!)
        f_pos = np.array(role_manifest["old_pos_by_model"][model]["F_pos"], dtype=np.int64)
        X_fpos = feats["old_mem_X"][f_pos].astype(np.float64)
        X_f_all = np.vstack([X_fpos, X_f])
        y_f_all = np.concatenate([np.ones(len(f_pos), dtype=np.int64), np.zeros(len(f_neg), dtype=np.int64)])
        mu_hat_f_all = predict_ridge_std(m_ridge, X_f_all)
        z_auc_pos = compute_binary_summary(y_f_all, mu_hat_f_all, 0.05)["auc"]
        z_auc_len = compute_binary_summary(y_f_all, X_f_all[:, 0], 0.05)["auc"]

        result["models"][model] = {
            "feature_names": FEATURE_NAMES_12,
            "n_fit_neg": int(len(f_neg)),
            "mu0_dev": mu0,
            "clip_lo": clip_lo,
            "clip_hi": clip_hi,
            "variants": variants,
            "p_shuffle_100_r2_mean": round(float(np.mean(shuf_r2s)), 4),
            "p_shuffle_100_r2_p95": round(float(np.percentile(shuf_r2s, 95)), 4),
            "z_only_f_set_auc_mu_hat": round(float(z_auc_pos), 4),
            "z_only_f_set_auc_len": round(float(z_auc_len), 4),
            "oof_ridge_pred_f_neg": [round(float(x), 6) for x in oof_ridge],
            "mu_dev_f_neg": [round(float(x), 6) for x in mu_dev],
            "mu_scr_f_neg": [round(float(x), 6) for x in mu_scr],
        }

    h = atomic_write_json(frozen_path, result)
    result["frozen_sha256"] = h
    atomic_write_csv(out_dir / "tables" / "p1_two_way_decomposition.csv", list(decomp_rows[0].keys()), decomp_rows)
    atomic_write_csv(out_dir / "tables" / "p1_oof_prediction_diagnostics.csv", list(diag_rows[0].keys()), diag_rows)
    return result


# ---- R & G Feature Extractors (strictly pre-query observables!) ----

def extract_rx_features_single_col(x_col: np.ndarray) -> np.ndarray:
    """Pure x_T features (no UNet!): per-channel mean/std (8), tail q01/q99 (2), H/V autocorr (2), low-freq FFT ratio (1) = 13 scalars."""
    x = np.asarray(x_col, dtype=np.float64)  # (C, H, W)
    c_means = x.mean(axis=(1, 2))
    c_stds = x.std(axis=(1, 2), ddof=0)
    q01 = float(np.percentile(x, 1))
    q99 = float(np.percentile(x, 99))
    # Horizontal & vertical lag-1 autocorrelation averaged over channels
    xc = x - c_means[:, None, None]
    var = np.maximum(1e-12, (xc ** 2).mean(axis=(1, 2)))
    h_ac = float(np.mean((xc[:, :, :-1] * xc[:, :, 1:]).mean(axis=(1, 2)) / var))
    v_ac = float(np.mean((xc[:, :-1, :] * xc[:, 1:, :]).mean(axis=(1, 2)) / var))
    # 2D FFT low-frequency energy ratio (central quarter of spectrum)
    fft2 = np.abs(np.fft.fftshift(np.fft.fft2(x, axes=(1, 2)), axes=(1, 2))) ** 2
    H, W = x.shape[1], x.shape[2]
    h0, h1 = H // 4, 3 * H // 4
    w0, w1 = W // 4, 3 * W // 4
    low_ratio = float(fft2[:, h0:h1, w0:w1].sum() / max(1e-12, fft2.sum()))
    return np.concatenate([c_means, c_stds, [q01, q99, h_ac, v_ac, low_ratio]])


def extract_rn_features_single_col(
    anchor_n: np.ndarray,
    hist_anchor_med: np.ndarray,
) -> np.ndarray:
    """8 pre-specified R-N statistics on K negative anchors: mean, median, std, IQR, q90, max, med_shift, iqr_shift."""
    v = np.asarray(anchor_n, dtype=np.float64)
    q25, q50, q75, q90 = np.percentile(v, [25, 50, 75, 90])
    shift = v - np.asarray(hist_anchor_med, dtype=np.float64)
    sq25, sq50, sq75 = np.percentile(shift, [25, 50, 75])
    return np.array([
        float(v.mean()),
        float(q50),
        float(v.std(ddof=0)),
        float(q75 - q25),
        float(q90),
        float(v.max()),
        float(sq50),
        float(sq75 - sq25),
    ], dtype=np.float64)


def extract_ru_features_single_col(uncond_out: np.ndarray, x_col: np.ndarray) -> np.ndarray:
    """4 R-U features from high-t unconditional UNet output: L2 norm, cos with x_T, channel std mean, spatial energy dispersion."""
    u = np.asarray(uncond_out, dtype=np.float64)
    x = np.asarray(x_col, dtype=np.float64)
    u_flat = u.reshape(-1)
    x_flat = x.reshape(-1)
    u_norm = float(np.linalg.norm(u_flat))
    x_norm = float(np.linalg.norm(x_flat))
    cos_ux = float(np.dot(u_flat, x_flat) / max(1e-12, u_norm * x_norm))
    ch_std = float(u.std(axis=(1, 2), ddof=0).mean())
    sp_e = (u ** 2).mean(axis=0)  # (H, W)
    sp_disp = float(sp_e.std(ddof=0) / max(1e-12, sp_e.mean()))
    return np.array([u_norm, cos_ux, ch_std, sp_disp], dtype=np.float64)


def develop_and_freeze_r_and_g_models(
    out_dir: Path,
    role_manifest: Dict[str, Any],
    frozen_p: Dict[str, Any],
) -> Dict[str, Any]:
    """Fit R-N16, R-X, R-C, R-pair, R-guard, and G-main/F1_r5 ONLY on R2 blocks 0-7 (F_pos/F_neg), screen on 8-15."""
    frozen_path = out_dir / "provenance" / "frozen_rg_models.json"
    if frozen_path.exists():
        return strict_load_json(frozen_path)

    a_neg_all = role_manifest["old_neg_shared"]["A_neg"]
    a_neg_16 = np.array(a_neg_all[:16], dtype=np.int64)
    a_neg_disj = np.array(role_manifest["old_neg_shared"]["A_neg_disjoint_16"], dtype=np.int64)
    f_neg = np.array(role_manifest["old_neg_shared"]["F_neg"], dtype=np.int64)

    result: Dict[str, Any] = {"utc": utc_now_iso(), "models": {}}
    screen_rows: List[Dict[str, Any]] = []
    ksweep_rows: List[Dict[str, Any]] = []

    for model in ("sd20", "sd14"):
        banks = load_r2_banks(model)
        n_mem = banks["n_mem"]
        f_pos = np.array(role_manifest["old_pos_by_model"][model]["F_pos"], dtype=np.int64)
        a_pos_8 = np.array(role_manifest["old_pos_by_model"][model]["A_pos"][:8], dtype=np.int64)
        feats = np.load(out_dir / "features" / f"text_features_{model}.npz", allow_pickle=False)
        X_a_neg16 = feats["old_nmem_X"][a_neg_16].astype(np.float64)
        p_mod = frozen_p["models"][model]

        # Build per-column F-set supervision targets across all 16 R2 blocks (128 cols)
        # Blocks 0-7 = dev (64 cols, group_id = block 0..7), Blocks 8-15 = screen (64 cols)
        N_all = banks["N"]  # (16, n_total, 8)
        C_all = banks["C"]  # (16, n_total, 8)
        xT_all = banks["x_T"]  # (16, 8, C, H, W)
        y_f = np.concatenate([np.ones(len(f_pos), dtype=np.int64), np.zeros(len(f_neg), dtype=np.int64)])
        f_rows = np.concatenate([f_pos, n_mem + f_neg])

        col_tpr5 = np.empty((16, 8), dtype=np.float64)
        col_auc = np.empty((16, 8), dtype=np.float64)
        col_margin = np.empty((16, 8), dtype=np.float64)
        for b in range(16):
            for c in range(8):
                sc = N_all[b, f_rows, c]
                bm = compute_binary_summary(y_f, sc, target_fpr=0.05)
                col_tpr5[b, c] = bm["strict_tpr"]
                col_auc[b, c] = bm["auc"]
                col_margin[b, c] = bm["pos_med_minus_neg_crit"]

        # Historical anchor medians estimated ONLY on dev blocks 0-7 (64 cols)
        a16_dev_N = N_all[:8, n_mem + a_neg_16, :].transpose(1, 0, 2).reshape(16, 64)  # (16, 64)
        hist_med_16 = np.median(a16_dev_N, axis=1)

        # P-Ridge offsets on A_neg[:16] for R-C
        _, a16_p_off = apply_p_correction(np.zeros(16), None, X_a_neg16, p_mod, "P_Ridge", GAMMA_BY_MODEL[model])
        a16_dev_N_rc = a16_dev_N - a16_p_off[:, None]
        hist_med_16_rc = np.median(a16_dev_N_rc, axis=1)

        # Extract features for all 16x8 = 128 cols
        X_rn16 = np.empty((16, 8, 8), dtype=np.float64)
        X_rc16 = np.empty((16, 8, 8), dtype=np.float64)
        X_rx = np.empty((16, 8, 13), dtype=np.float64)
        score_rn_simple = np.empty((16, 8), dtype=np.float64)
        score_rn_mean = np.empty((16, 8), dtype=np.float64)
        score_rp = np.empty((16, 8), dtype=np.float64)

        for b in range(16):
            for c in range(8):
                an = N_all[b, n_mem + a_neg_16, c]
                X_rn16[b, c] = extract_rn_features_single_col(an, hist_med_16)
                X_rc16[b, c] = extract_rn_features_single_col(an - a16_p_off, hist_med_16_rc)
                X_rx[b, c] = extract_rx_features_single_col(xT_all[b, c])
                q50, q90 = np.percentile(an, [50, 90])
                score_rn_simple[b, c] = -(q90 - q50)
                score_rn_mean[b, c] = -float(an.mean())
                ap = N_all[b, a_pos_8, c]
                score_rp[b, c] = float((ap.mean() - an.mean()) / max(1e-6, an.std(ddof=0)))

        # Fit Ridge models on dev blocks 0-7 (group_id = block 0..7, 8-fold LOO-block CV!)
        dev_groups = np.repeat(np.arange(8), 8)
        y_dev = col_tpr5[:8].reshape(-1)

        m_rn16, oof_rn16, cv_rn16 = cv_select_ridge(X_rn16[:8].reshape(64, -1), y_dev, dev_groups, n_folds=8, salt=f"rn16_{model}")
        m_rc16, oof_rc16, cv_rc16 = cv_select_ridge(X_rc16[:8].reshape(64, -1), y_dev, dev_groups, n_folds=8, salt=f"rc16_{model}")
        m_rx, oof_rx, cv_rx = cv_select_ridge(X_rx[:8].reshape(64, -1), y_dev, dev_groups, n_folds=8, salt=f"rx_{model}")

        # K-sweep on R2 screen blocks 8-15 (K=4, 8, 16, 32, 64 + disjoint 16)
        for k_label, a_idx in (
            ("K4", np.array(a_neg_all[:4], dtype=np.int64)),
            ("K8", np.array(a_neg_all[:8], dtype=np.int64)),
            ("K16", a_neg_16),
            ("K16_disjoint", a_neg_disj),
            ("K32", np.array(a_neg_all[:32], dtype=np.int64)),
            ("K64", np.array(a_neg_all[:64], dtype=np.int64)),
        ):
            a_dev = N_all[:8, n_mem + a_idx, :].transpose(1, 0, 2).reshape(len(a_idx), 64)
            h_med = np.median(a_dev, axis=1)
            Xk = np.array([[extract_rn_features_single_col(N_all[b, n_mem + a_idx, c], h_med) for c in range(8)] for b in range(16)])
            mk, _, cvk = cv_select_ridge(Xk[:8].reshape(64, -1), y_dev, dev_groups, n_folds=8, salt=f"rn_{k_label}_{model}")
            pred_scr = predict_ridge_std(mk, Xk[8:].reshape(64, -1)).reshape(8, 8)
            rhos = [spearman_corr(pred_scr[i], col_tpr5[8 + i]) for i in range(8)]
            rhos_valid = [r for r in rhos if r is not None]
            top1_gains = [float(col_tpr5[8 + i, int(np.argmax(pred_scr[i]))] - col_tpr5[8 + i].mean()) * 100.0 for i in range(8)]
            ksweep_rows.append({
                "model": model, "anchor_set": k_label, "K": len(a_idx),
                "best_alpha": cvk["best_alpha"],
                "screen_mean_spearman": round(float(np.mean(rhos_valid)), 4) if rhos_valid else "",
                "screen_top1_vs_mean_pp": round(float(np.mean(top1_gains)), 3),
            })

        # Screen summary on R2 blocks 8-15 (strictly F-set TPR@5%!)
        pred_scr_map = {
            "R_N16": predict_ridge_std(m_rn16, X_rn16[8:].reshape(64, -1)).reshape(8, 8),
            "R_C16": predict_ridge_std(m_rc16, X_rc16[8:].reshape(64, -1)).reshape(8, 8),
            "R_X": predict_ridge_std(m_rx, X_rx[8:].reshape(64, -1)).reshape(8, 8),
            "R_N_simple": score_rn_simple[8:],
            "R_N_mean": score_rn_mean[8:],
            "R_P": score_rp[8:],
            "R_oracle": col_tpr5[8:],
        }
        for mname, pmat in pred_scr_map.items():
            rhos = [spearman_corr(pmat[i], col_tpr5[8 + i]) for i in range(8)]
            rhos_v = [r for r in rhos if r is not None]
            # Top-3 mean TPR@5% vs random-3 mean on F-set (using single-col mean as fast screen diagnostic)
            top3_col_vals = [float(np.mean(col_tpr5[8 + i, np.argsort(-pmat[i])[:3]])) for i in range(8)]
            rand_col_vals = [float(np.mean(col_tpr5[8 + i])) for i in range(8)]
            screen_rows.append({
                "model": model, "method": mname, "n_screen_blocks": 8,
                "mean_spearman": round(float(np.mean(rhos_v)), 4) if rhos_v else "",
                "top3_col_f_tpr5": round(float(np.mean(top3_col_vals)), 5),
                "rand_col_f_tpr5": round(float(np.mean(rand_col_vals)), 5),
                "delta_top3_vs_rand_pp": round(float(np.mean(top3_col_vals) - np.mean(rand_col_vals)) * 100.0, 3),
            })

        # ---- G (Reliability-Gated Early Exit) Thresholds fitted ONLY on R2 blocks 0-7 F_neg/F_pos ----
        # Stage 1 score s1 = mean(N_0, N_1) on F_neg across dev blocks 0-7 (using pairs (0,1), (2,3), (4,5), (6,7))
        s1_fneg_dev = np.concatenate([
            0.5 * (N_all[:8, n_mem + f_neg, 2 * p] + N_all[:8, n_mem + f_neg, 2 * p + 1]).reshape(-1)
            for p in range(4)
        ])
        tau_r5 = float(np.percentile(s1_fneg_dev, 80))
        c0_r5 = float(np.median(C_all[:8, n_mem + f_neg, :]))

        # G-main cutoff: OOF 25th percentile of pair-mean R_N16 prediction across dev pairs
        oof_rn16_mat = oof_rn16.reshape(8, 8)
        pair_rn16_oof = np.array([0.5 * (oof_rn16_mat[b, 2 * p] + oof_rn16_mat[b, 2 * p + 1]) for b in range(8) for p in range(4)])
        g_main_cutoff = float(np.percentile(pair_rn16_oof, 25))
        g_min2_oof = np.array([min(oof_rn16_mat[b, 2 * p], oof_rn16_mat[b, 2 * p + 1]) for b in range(8) for p in range(4)])
        g_min2_cutoff = float(np.percentile(g_min2_oof, 25))
        oof_rx_mat = oof_rx.reshape(8, 8)
        pair_rx_oof = np.array([0.5 * (oof_rx_mat[b, 2 * p] + oof_rx_mat[b, 2 * p + 1]) for b in range(8) for p in range(4)])
        g_x_cutoff = float(np.percentile(pair_rx_oof, 25))

        # R-guard: predict pair-level F-set rescue gap (static H3L1 - early-exit F1_r5 on F_pos/F_neg) from 2-col A_neg16 stats
        # 1 training unit per (block, pair) averaging over remaining 6 third-column candidates
        guard_X_list, guard_y_list, guard_g_list = [], [], []
        gamma = GAMMA_BY_MODEL[model]
        for b in range(8):
            for p in range(4):
                c0, c1 = 2 * p, 2 * p + 1
                s1_f = 0.5 * (N_all[b, f_rows, c0] + N_all[b, f_rows, c1])
                ex_f = s1_f < tau_r5
                gaps = []
                for c2 in range(8):
                    if c2 in (c0, c1):
                        continue
                    s_stat = (N_all[b, f_rows, c0] + N_all[b, f_rows, c1] + N_all[b, f_rows, c2]) / 3.0 + gamma * C_all[b, f_rows, c0]
                    s_dyn = np.where(ex_f, s1_f + gamma * c0_r5, s_stat)
                    tpr_stat = compute_binary_summary(y_f, s_stat, 0.05)["strict_tpr"]
                    tpr_dyn = compute_binary_summary(y_f, s_dyn, 0.05)["strict_tpr"]
                    gaps.append(tpr_stat - tpr_dyn)
                # Features: mean and min of the 2 columns' R-N16 feature vectors (16 dims)
                f_pair = np.concatenate([0.5 * (X_rn16[b, c0] + X_rn16[b, c1]), np.minimum(X_rn16[b, c0], X_rn16[b, c1])])
                guard_X_list.append(f_pair)
                guard_y_list.append(float(np.mean(gaps)))
                guard_g_list.append(b)
        guard_X = np.asarray(guard_X_list, dtype=np.float64)
        guard_y = np.asarray(guard_y_list, dtype=np.float64)
        m_guard, oof_guard, cv_guard = cv_select_ridge(guard_X, guard_y, guard_g_list, n_folds=8, salt=f"rguard_{model}")
        # Higher predicted rescue gap = more dangerous -> disable early exit if pred > 75th percentile of OOF
        g_guard_cutoff = float(np.percentile(oof_guard, 75))

        result["models"][model] = {
            "hist_anchor_med_16": [round(float(x), 6) for x in hist_med_16],
            "hist_anchor_med_16_rc": [round(float(x), 6) for x in hist_med_16_rc],
            "a16_p_offset": [round(float(x), 6) for x in a16_p_off],
            "R_N16": {"model": m_rn16, "cv": cv_rn16},
            "R_C16": {"model": m_rc16, "cv": cv_rc16},
            "R_X": {"model": m_rx, "cv": cv_rx},
            "R_pair": {"corr_penalty_lambda": 0.25, "note": "greedy: argmax(pred_i - 0.25 * max_corr_to_selected) on centered A_neg16"},
            "G": {
                "tau_r5": tau_r5,
                "c0_r5": c0_r5,
                "g_main_cutoff_q25": g_main_cutoff,
                "g_min2_cutoff_q25": g_min2_cutoff,
                "g_x_cutoff_q25": g_x_cutoff,
                "g_guard_model": m_guard,
                "g_guard_cv": cv_guard,
                "g_guard_cutoff_q75": g_guard_cutoff,
                "random_disable_prob": 0.25,
            },
        }

    h = atomic_write_json(frozen_path, result)
    result["frozen_sha256"] = h
    atomic_write_csv(out_dir / "tables" / "r1_dev_screen_r2_8_15.csv", list(screen_rows[0].keys()), screen_rows)
    atomic_write_csv(out_dir / "tables" / "r2_anchor_ksweep_r2.csv", list(ksweep_rows[0].keys()), ksweep_rows)
    return result


# ---- Physical Predictor (NEVER receives Q responses, labels, or future columns!) ----

def predict_noise_block_prospective(
    model: str,
    block: int,
    seeds: Sequence[int],
    col_hashes: Sequence[str],
    x_T_np: np.ndarray,
    anchor_neg16_N: np.ndarray,   # (16, n_cols)
    anchor_pos8_N: Optional[np.ndarray],  # (8, n_cols)
    uncond_feats: Optional[np.ndarray],   # (n_cols, 4)
    frozen_rg: Dict[str, Any],
    ru_model: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Prospective pre-query predictor: scores candidate columns and freezes top-3 + random-3 selections."""
    cfg = frozen_rg["models"][model]
    n_cols = int(x_T_np.shape[0])
    hist_med = np.asarray(cfg["hist_anchor_med_16"], dtype=np.float64)
    hist_med_rc = np.asarray(cfg["hist_anchor_med_16_rc"], dtype=np.float64)
    a16_off = np.asarray(cfg["a16_p_offset"], dtype=np.float64)

    X_rn = np.array([extract_rn_features_single_col(anchor_neg16_N[:, c], hist_med) for c in range(n_cols)])
    X_rc = np.array([extract_rn_features_single_col(anchor_neg16_N[:, c] - a16_off, hist_med_rc) for c in range(n_cols)])
    X_rx = np.array([extract_rx_features_single_col(x_T_np[c]) for c in range(n_cols)])

    pred_rn16 = predict_ridge_std(cfg["R_N16"]["model"], X_rn)
    pred_rc16 = predict_ridge_std(cfg["R_C16"]["model"], X_rc)
    pred_rx = predict_ridge_std(cfg["R_X"]["model"], X_rx)
    pred_rn_simple = np.array([-(np.percentile(anchor_neg16_N[:, c], 90) - np.median(anchor_neg16_N[:, c])) for c in range(n_cols)])
    pred_rn_mean = np.array([-float(anchor_neg16_N[:, c].mean()) for c in range(n_cols)])
    pred_rp = None
    if anchor_pos8_N is not None:
        pred_rp = np.array([
            float((anchor_pos8_N[:, c].mean() - anchor_neg16_N[:, c].mean()) / max(1e-6, anchor_neg16_N[:, c].std(ddof=0)))
            for c in range(n_cols)
        ])
    pred_ru = predict_ridge_std(ru_model, uncond_feats) if (ru_model is not None and uncond_feats is not None) else None

    # Deterministic tie-breaker per (model, block)
    rng_tie, _ = derive_rng(f"tiebreak_{model}_b{block:02d}")
    tie_order = rng_tie.permutation(n_cols).tolist()
    tie_rank = {c: r for r, c in enumerate(tie_order)}

    def _top_k(scores: np.ndarray, k: int = 3) -> List[int]:
        cols = sorted(range(n_cols), key=lambda c: (-float(scores[c]), tie_rank[c]))
        return cols[:k]

    k_sel = min(3, n_cols)
    # R_pair greedy selection: top-1 + complementary columns via centered A_neg16 correlation
    centered_a = anchor_neg16_N - hist_med[:, None]  # (16, n_cols)
    norms_a = np.linalg.norm(centered_a, axis=0)
    lam = float(cfg["R_pair"]["corr_penalty_lambda"])
    selected_pair: List[int] = [_top_k(pred_rn16, 1)[0]]
    while len(selected_pair) < k_sel:
        best_c, best_val = -1, -1e18
        for c in range(n_cols):
            if c in selected_pair:
                continue
            max_corr = 0.0
            for s in selected_pair:
                if norms_a[c] > 1e-12 and norms_a[s] > 1e-12:
                    corr = float(np.dot(centered_a[:, c], centered_a[:, s]) / (norms_a[c] * norms_a[s]))
                    max_corr = max(max_corr, corr)
            val = float(pred_rn16[c]) - lam * max_corr
            if val > best_val + 1e-12 or (abs(val - best_val) <= 1e-12 and tie_rank[c] < tie_rank.get(best_c, 999)):
                best_val = val
                best_c = c
        selected_pair.append(best_c)

    # Pre-drawn single random-3 selection (blind before Q!)
    rng_rand, rand_seed = derive_rng(f"R0_random3_{model}_b{block:02d}")
    rand3 = sorted(rng_rand.choice(n_cols, size=k_sel, replace=False).tolist())

    # For SD14 H3L1, sort selected triple by score-independent col_hash so low-t col is deterministic & score-free
    def _hash_order(cols: Sequence[int]) -> List[int]:
        return sorted(cols, key=lambda c: col_hashes[c])

    selections = {
        "R0_random3": _hash_order(rand3),
        "R_N16_top3": _hash_order(_top_k(pred_rn16, k_sel)),
        "R_C16_top3": _hash_order(_top_k(pred_rc16, k_sel)),
        "R_X_top3": _hash_order(_top_k(pred_rx, k_sel)),
        "R_N_simple_top3": _hash_order(_top_k(pred_rn_simple, k_sel)),
        "R_N_mean_top3": _hash_order(_top_k(pred_rn_mean, k_sel)),
        "R_pair_top3": _hash_order(selected_pair),
        "R_fixed012": list(range(k_sel)),
    }
    if pred_rp is not None:
        selections["R_P_top3"] = _hash_order(_top_k(pred_rp, k_sel))
    if pred_ru is not None:
        selections["R_U_top3"] = _hash_order(_top_k(pred_ru, k_sel))

    # G-gate decisions for first 2 cols (0, 1)
    g_cfg = cfg["G"]
    g_main_score = float(0.5 * (pred_rn16[0] + pred_rn16[1]))
    g_min2_score = float(min(pred_rn16[0], pred_rn16[1]))
    g_x_score = float(0.5 * (pred_rx[0] + pred_rx[1]))
    f_pair_guard = np.concatenate([0.5 * (X_rn[0] + X_rn[1]), np.minimum(X_rn[0], X_rn[1])])[None, :]
    g_guard_risk = float(predict_ridge_std(g_cfg["g_guard_model"], f_pair_guard)[0])
    rng_g, _ = derive_rng(f"G_rand_disable_{model}_b{block:02d}")
    g_rand_u = float(rng_g.random())

    payload = {
        "utc_frozen_before_query": utc_now_iso(),
        "model": model,
        "block": block,
        "seeds": list(seeds),
        "col_xT_hashes": list(col_hashes),
        "rand3_seed": rand_seed,
        "predictions": {
            "R_N16": [round(float(x), 6) for x in pred_rn16],
            "R_C16": [round(float(x), 6) for x in pred_rc16],
            "R_X": [round(float(x), 6) for x in pred_rx],
            "R_N_simple": [round(float(x), 6) for x in pred_rn_simple],
            "R_N_mean": [round(float(x), 6) for x in pred_rn_mean],
            "R_P": [round(float(x), 6) for x in pred_rp] if pred_rp is not None else None,
            "R_U": [round(float(x), 6) for x in pred_ru] if pred_ru is not None else None,
        },
        "selections_hash_ordered": selections,
        "g_decisions_cols01": {
            "g_main_score": round(g_main_score, 6),
            "g_main_disable_exit": bool(g_main_score < float(g_cfg["g_main_cutoff_q25"])),
            "g_min2_score": round(g_min2_score, 6),
            "g_min2_disable_exit": bool(g_min2_score < float(g_cfg["g_min2_cutoff_q25"])),
            "g_x_score": round(g_x_score, 6),
            "g_x_disable_exit": bool(g_x_score < float(g_cfg["g_x_cutoff_q25"])),
            "g_guard_risk": round(g_guard_risk, 6),
            "g_guard_disable_exit": bool(g_guard_risk > float(g_cfg["g_guard_cutoff_q75"])),
            "random_disable_u": round(g_rand_u, 6),
            "random_disable_exit": bool(g_rand_u < float(g_cfg["random_disable_prob"])),
        },
    }
    return payload
