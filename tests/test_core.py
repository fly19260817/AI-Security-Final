"""Unit tests for anisotropy_mem core math, metrics, evaluation, and mitigation logic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.evaluation import (
    compute_kde_kl,
    fit_logistic_gammas,
    roc_auc_score_np,
    roc_curve_np,
    tpr_at_fpr_np,
)
from anisotropy_mem.hessian import arnoldi_hessian_eigenvalues
from anisotropy_mem.metrics import compute_anisotropy_metric, compute_cosine_alignment
from anisotropy_mem.mitigation import optimize_prompt_embedding
from anisotropy_mem.score import normalize_field, prediction_to_score, prediction_to_score_diff


def test_score_conversion_identities() -> None:
    """Verify exact mathematical equivalence between epsilon, v_prediction, and sample parameterizations."""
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

    assert torch.allclose(s_eps, s_v, atol=1e-5), f"max diff: {(s_eps - s_v).abs().max()}"
    assert torch.allclose(s_eps, s_x0, atol=1e-5), f"max diff: {(s_eps - s_x0).abs().max()}"

    # Difference identity
    eps2 = torch.randn_like(eps)
    v2 = sa * eps2 - s1ma * x0
    diff_direct = prediction_to_score(v2, xt, alpha_bar, "v_prediction") - s_v
    diff_fast = prediction_to_score_diff(v, v2, alpha_bar, "v_prediction")
    assert torch.allclose(diff_direct, diff_fast, atol=1e-5)


def test_normalizations() -> None:
    x = torch.randn(3, 4, 8, 8)
    assert torch.allclose(normalize_field(x, "none"), x)

    x_l1 = normalize_field(x, "l1")
    assert torch.allclose(x_l1.flatten(1).abs().sum(dim=1), torch.ones(3), atol=1e-5)

    x_l2 = normalize_field(x, "l2")
    assert torch.allclose(x_l2.flatten(1).norm(p=2, dim=1), torch.ones(3), atol=1e-5)

    x_sl2 = normalize_field(x, "spatial_l2")
    assert torch.allclose(x_sl2.norm(p=2, dim=(2, 3)), torch.ones(3, 4), atol=1e-5)


def test_cosine_modes() -> None:
    s_u = torch.tensor([[[[1.0]], [[0.0]]]])  # (1, 2, 1, 1)
    s_c = torch.tensor([[[[2.0]], [[0.0]]]])  # s_c - s_u = (1, 0) aligned with s_u
    assert torch.allclose(compute_cosine_alignment(s_u, s_c, "x,c|x"), torch.ones(1, 1, 1), atol=1e-6)
    assert torch.allclose(compute_cosine_alignment(s_u, s_c, "x,x|c"), torch.ones(1, 1, 1), atol=1e-6)
    assert torch.allclose(compute_cosine_alignment(s_u, s_c, "x|c,c|x"), torch.ones(1, 1, 1), atol=1e-6)


def test_auc_roc_and_calibration() -> None:
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    assert abs(roc_auc_score_np(labels, scores) - 1.0) < 1e-12
    assert abs(roc_auc_score_np(labels, -scores) - 0.0) < 1e-12
    fpr, tpr, _ = roc_curve_np(labels, scores)
    assert fpr[0] == 0.0 and fpr[-1] == 1.0 and tpr[-1] == 1.0
    tprs = tpr_at_fpr_np(labels, scores, (0.01,))
    assert tprs[0.01] == 1.0

    # Positive cosine polarity (like SD v1.4)
    rng = np.random.default_rng(0)
    cos_pos = np.concatenate([rng.normal(0.5, 0.1, 50), rng.normal(-0.5, 0.1, 50)])
    norm_pos = np.concatenate([rng.normal(3.0, 0.5, 50), rng.normal(1.0, 0.5, 50)])
    y = np.concatenate([np.ones(50), np.zeros(50)])
    g1, g2, _ = fit_logistic_gammas(cos_pos, norm_pos, y)
    assert g1 > 0 and abs(g2 - 1.0) < 1e-6

    # Negative cosine polarity (like SD v2.0 exact score)
    g1_neg, g2_neg, _ = fit_logistic_gammas(-cos_pos, norm_pos, y)
    assert g1_neg < 0 and abs(g2_neg - 1.0) < 1e-6

    kl = compute_kde_kl(norm_pos[:50], norm_pos[50:])
    assert kl["kl_mem_vs_nmem"] > 0.5


def test_arnoldi_eigenvalues() -> None:
    rng = np.random.default_rng(42)
    A = rng.standard_normal((16, 16))
    S = 0.5 * (A + A.T)
    S_t = torch.tensor(S, dtype=torch.float32)
    true_eigs = np.sort(np.linalg.eigvalsh(S))
    est_eigs = np.sort(arnoldi_hessian_eigenvalues(lambda v: S_t @ v, dim=16, num_iters=16))
    assert np.allclose(true_eigs, est_eigs, atol=1e-4)


def test_differentiable_metric_and_bos_freeze() -> None:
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

    pipe = DummyPipe()
    lat = torch.randn(2, 4, 4, 4)
    uc = torch.zeros(2, 5, 8)
    c_init = torch.randn(1, 5, 8).repeat(2, 1, 1)

    res = optimize_prompt_embedding(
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
        max_iters=5,
        target_loss=-100.0,
        freeze_bos=True,
    )
    assert res.steps_run == 5
    # BOS token (index 0) must remain strictly unchanged
    assert torch.equal(res.optimized_cond_embeds[:, 0, :], c_init[:, 0, :])
    # Non-BOS tokens must have moved
    assert not torch.allclose(res.optimized_cond_embeds[:, 1:, :], c_init[:, 1:, :])
    # Shared embedding across batch n=2
    assert torch.allclose(res.optimized_cond_embeds[0], res.optimized_cond_embeds[1])
    assert res.final_loss <= res.init_loss


if __name__ == "__main__":
    test_score_conversion_identities()
    test_normalizations()
    test_cosine_modes()
    test_auc_roc_and_calibration()
    test_arnoldi_eigenvalues()
    test_differentiable_metric_and_bos_freeze()
    print("ALL UNIT TESTS PASSED!")
