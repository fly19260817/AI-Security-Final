"""Comprehensive unit tests for anisotropy_mem (including all P0/P1/P2 audit invariants)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import compute_rv51_upstream_equiv_gamma1, make_prompt_id
from anisotropy_mem.evaluation import (
    compute_kde_kl,
    evaluate_operating_point,
    fit_logistic_gammas,
    roc_auc_score_np,
    roc_curve_np,
    summarize_binary_scores,
)
from anisotropy_mem.hessian import arnoldi_hessian_eigenvalues
from anisotropy_mem.metrics import compute_cosine_alignment, probe_single_timestep
from anisotropy_mem.mitigation import optimize_prompt_embedding
from anisotropy_mem.score import normalize_field, prediction_to_score, prediction_to_score_diff


def test_score_conversion_identities() -> None:
    """Verify exact equivalence between epsilon, v_prediction, and sample parameterizations."""
    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 8, 8)
    eps = torch.randn(2, 4, 8, 8)
    alpha_bar = torch.tensor(0.37)
    sa = torch.sqrt(alpha_bar)
    s1ma = torch.sqrt(1.0 - alpha_bar)

    xt = sa * x0 + s1ma * eps
    v = sa * eps - s1ma * x0

    s_eps = prediction_to_score(eps, xt, alpha_bar, "epsilon")
    s_v = prediction_to_score(v, xt, alpha_bar, "v_prediction")
    s_x0 = prediction_to_score(x0, xt, alpha_bar, "sample")

    assert torch.allclose(s_eps, s_v, atol=1e-5)
    assert torch.allclose(s_eps, s_x0, atol=1e-5)

    eps2 = torch.randn_like(eps)
    v2 = sa * eps2 - s1ma * x0
    diff_direct = prediction_to_score(v2, xt, alpha_bar, "v_prediction") - s_v
    diff_fast = prediction_to_score_diff(v, v2, alpha_bar, "v_prediction")
    assert torch.allclose(diff_direct, diff_fast, atol=1e-5)


def test_normalizations_and_cosine_modes() -> None:
    x = torch.randn(3, 4, 8, 8)
    assert torch.allclose(normalize_field(x, "none"), x)
    assert torch.allclose(normalize_field(x, "l1").flatten(1).abs().sum(dim=1), torch.ones(3), atol=1e-5)
    assert torch.allclose(normalize_field(x, "l2").flatten(1).norm(p=2, dim=1), torch.ones(3), atol=1e-5)
    assert torch.allclose(normalize_field(x, "spatial_l2").norm(p=2, dim=(2, 3)), torch.ones(3, 4), atol=1e-5)

    s_u = torch.tensor([[[[1.0]], [[0.0]]]])
    s_c = torch.tensor([[[[2.0]], [[0.0]]]])
    for mode in ("x,c|x", "x,x|c", "x|c,c|x"):
        assert torch.allclose(compute_cosine_alignment(s_u, s_c, mode), torch.ones(1, 1, 1), atol=1e-6)


def test_roc_operating_points_strict_and_upstream() -> None:
    """Audit P0-01 acceptance tests: duplicate scores, zero FP, and N_neg in {90, 480, 500}."""
    # 1. Duplicate / tied scores
    y_tie = np.array([1, 1, 1, 0, 0, 0])
    s_tie = np.array([0.8, 0.5, 0.5, 0.5, 0.2, 0.1])
    assert abs(roc_auc_score_np(y_tie, s_tie) - roc_auc_score(y_tie, s_tie)) < 1e-12
    op_s = evaluate_operating_point(y_tie, s_tie, 0.01, rule="strict_le")
    assert op_s.actual_fpr <= 0.01 + 1e-12 and op_s.fp == 0 and abs(op_s.tpr - 1.0 / 3.0) < 1e-12

    # 2. Zero false positives (perfect separation)
    y_perf = np.array([1, 1, 1, 0, 0, 0])
    s_perf = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    op_perf = evaluate_operating_point(y_perf, s_perf, 0.01, rule="strict_le")
    assert op_perf.fp == 0 and op_perf.actual_fpr == 0.0 and op_perf.tpr == 1.0

    # 3. N_neg = 90, 480, 500: strict_le ALWAYS respects FPR <= 0.01, upstream_argmin matches sklearn exactly
    rng = np.random.default_rng(123)
    for n_neg in (90, 480, 500):
        n_pos = n_neg
        mem = rng.normal(2.2, 0.9, size=n_pos)
        nmem = rng.normal(0.0, 1.0, size=n_neg)
        labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
        scores = np.concatenate([mem, nmem])

        # Check strict_le bound
        op_strict = evaluate_operating_point(labels, scores, 0.01, rule="strict_le")
        assert op_strict.actual_fpr <= 0.01 + 1e-12, f"FPR bound violated for n_neg={n_neg}: {op_strict.actual_fpr}"
        assert op_strict.fp == int(np.floor(0.01 * n_neg)) or op_strict.fp <= int(np.floor(0.01 * n_neg))
        assert op_strict.n_neg == n_neg

        # Check exact match with sklearn roc_curve(drop_intermediate=True) + argmin
        fpr_sk, tpr_sk, th_sk = roc_curve(labels, scores)
        idx_sk = int(np.argmin(np.abs(fpr_sk - 0.01)))
        op_up = evaluate_operating_point(labels, scores, 0.01, rule="upstream_argmin")
        assert abs(op_up.tpr - float(tpr_sk[idx_sk])) < 1e-12
        assert abs(op_up.actual_fpr - float(fpr_sk[idx_sk])) < 1e-12

        # Verify RV5.1-sized N_neg=90 explicitly exposes FP=0 (strict) vs FP=1 (upstream)
        if n_neg == 90:
            assert op_strict.fp == 0 and op_strict.actual_fpr == 0.0

        summary = summarize_binary_scores(mem, nmem, target_fprs=(0.01, 0.03))
        assert abs(summary["tpr_1fpr"] - op_strict.tpr) < 1e-12
        assert abs(summary["upstream_tpr_1fpr"] - op_up.tpr) < 1e-12
        assert summary["operating_points"]["strict_le"]["1%"]["n_neg"] == n_neg


def test_calibration_and_kde() -> None:
    rng = np.random.default_rng(0)
    cos_pos = np.concatenate([rng.normal(0.5, 0.1, 50), rng.normal(-0.5, 0.1, 50)])
    norm_pos = np.concatenate([rng.normal(3.0, 0.5, 50), rng.normal(1.0, 0.5, 50)])
    y = np.concatenate([np.ones(50), np.zeros(50)])

    g1, g2, _ = fit_logistic_gammas(cos_pos, norm_pos, y)
    assert g1 > 0 and abs(g2 - 1.0) < 1e-6

    g1_neg, g2_neg, _ = fit_logistic_gammas(-cos_pos, norm_pos, y)
    assert g1_neg < 0 and abs(g2_neg - 1.0) < 1e-6

    kl = compute_kde_kl(norm_pos[:50], norm_pos[50:])
    assert kl["kl_mem_vs_nmem"] > 0.5


def test_rv51_dynamic_equiv_and_prompt_id() -> None:
    a = 0.00577550
    g1 = compute_rv51_upstream_equiv_gamma1(a)
    assert abs(g1 - 6.560208) < 1e-4
    assert make_prompt_id("hello world") == make_prompt_id("  hello world  ")
    assert make_prompt_id("a") != make_prompt_id("b")


def test_arnoldi_complex_diagnostics() -> None:
    rng = np.random.default_rng(42)
    A = rng.standard_normal((16, 16))
    S = 0.5 * (A + A.T)
    S_t = torch.tensor(S, dtype=torch.float32)
    true_eigs = np.sort(np.linalg.eigvalsh(S))
    est_c = arnoldi_hessian_eigenvalues(lambda v: S_t @ v, dim=16, num_iters=16, return_complex=True)
    assert np.max(np.abs(np.imag(est_c))) < 1e-4
    assert np.allclose(true_eigs, np.sort(np.real(est_c)), atol=1e-4)

    # Non-symmetric skew matrix should preserve imaginary parts when return_complex=True
    K = torch.tensor(A - A.T, dtype=torch.float32)
    est_skew = arnoldi_hessian_eigenvalues(lambda v: K @ v, dim=16, num_iters=16, return_complex=True)
    assert np.max(np.abs(np.imag(est_skew))) > 0.5


def test_score_modes_and_mitigation_post_update_eval() -> None:
    """Audit P1-02 & P1-04: score_mode consistency, BOS freeze, exact final_loss after last step."""
    class DummyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = torch.float32
            self.proj = nn.Linear(8, 4, bias=False)

        def forward(self, latents, timestep, encoder_hidden_states, return_dict=False):
            cond_vec = self.proj(encoder_hidden_states.mean(dim=1))[:, :, None, None]
            t_scale = (float(timestep) + 1.0) / 1000.0
            out = latents * (0.5 + t_scale) + cond_vec
            return (out,)

    class DummyScheduler:
        def __init__(self):
            self.alphas_cumprod = torch.linspace(0.999, 0.005, 1000)

        def scale_model_input(self, x, t):
            return x

    class DummyPipe:
        def __init__(self):
            self.unet = DummyUNet()
            self.scheduler = DummyScheduler()

    torch.manual_seed(7)
    pipe = DummyPipe()
    lat = torch.randn(2, 4, 4, 4)
    uc = torch.zeros(2, 5, 8)
    c_init = torch.randn(1, 5, 8).repeat(2, 1, 1)

    # Verify raw_pred uses raw norm consistently (different scale from exact at t=1)
    p_exact = probe_single_timestep(pipe.unet, pipe.scheduler, lat, uc, c_init, torch.tensor(1), "epsilon", score_mode="exact", return_raw_pred=True)
    p_raw = probe_single_timestep(pipe.unet, pipe.scheduler, lat, uc, c_init, torch.tensor(1), "epsilon", score_mode="raw_pred")
    assert torch.allclose(p_exact.raw_per_sample_norm, p_raw.per_sample_norm, atol=1e-5)
    assert not torch.allclose(p_exact.per_sample_norm, p_raw.per_sample_norm, atol=1e-3)

    # Single-step mitigation (max_iters=1): must perform 1 update, 2 evals, and final_loss != init_loss
    res1 = optimize_prompt_embedding(
        pipe=pipe,
        latents_init=lat,
        uncond_embeds=uc,
        cond_embeds_init=c_init,
        t_high=torch.tensor(981),
        t_low=torch.tensor(1),
        prediction_type="epsilon",
        gamma_1=2.0,
        gamma_2=1.0,
        lr=0.1,
        max_iters=1,
        target_loss=-100.0,
        freeze_bos=True,
    )
    assert res1.num_updates == 1
    assert res1.num_evals == 2
    assert res1.stop_reason == "max_iters_reached"
    assert len(res1.loss_history) == 2
    assert res1.final_loss != res1.init_loss
    assert torch.equal(res1.optimized_cond_embeds[:, 0, :], c_init[:, 0, :])
    assert torch.allclose(res1.optimized_cond_embeds[0], res1.optimized_cond_embeds[1])

    # Early stopping when initial loss already <= target_loss
    res_early = optimize_prompt_embedding(
        pipe=pipe,
        latents_init=lat,
        uncond_embeds=uc,
        cond_embeds_init=c_init,
        t_high=torch.tensor(981),
        t_low=torch.tensor(1),
        prediction_type="epsilon",
        gamma_1=2.0,
        gamma_2=1.0,
        lr=0.1,
        max_iters=10,
        target_loss=1e6,
        freeze_bos=True,
    )
    assert res_early.num_updates == 0
    assert res_early.num_evals == 1
    assert res_early.stop_reason == "target_loss_reached"


if __name__ == "__main__":
    test_score_conversion_identities()
    test_normalizations_and_cosine_modes()
    test_roc_operating_points_strict_and_upstream()
    test_calibration_and_kde()
    test_rv51_dynamic_equiv_and_prompt_id()
    test_arnoldi_complex_diagnostics()
    test_score_modes_and_mitigation_post_update_eval()
    print("ALL UNIT TESTS PASSED!")
