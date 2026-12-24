# Anisotropy-Based Memorization Detection & Mitigation in Diffusion Models

Clean, modular, and extensible reproduction and research codebase for:

> **Detecting and Mitigating Memorization in Diffusion Models through Anisotropy of the Log-Probability**  
> Rohan Asthana, Vasileios Belagiannis — *ICLR 2026* ([arXiv:2601.20642](https://arxiv.org/abs/2601.20642))

## Core Method & Verified Mathematical Details

Given pure Gaussian noise $x_T \sim \mathcal{N}(0, I)$ and text prompt $c$, Eq. (14) defines the denoising-free memorization metric in **two UNet forward passes**:

$$M(x_T, c) = \gamma_1 \cdot \cos\!\left(s^\Delta_\theta(x_T, t_{\text{low}}, c),\; s_\theta(x_T, t_{\text{low}})\right) + \gamma_2 \cdot \left\|s^\Delta_\theta(x_T, t_{\text{high}}, c)\right\|_2$$

where $s_\theta(x_t, t) = \nabla_{x_t} \log p_t(x_t)$ and $s^\Delta_\theta(x_t, t, c) = s_\theta(x_t, t, c) - s_\theta(x_t, t, \emptyset)$.

### Key Fixes Over Upstream / Naive Implementations

1. **Exact Score Conversion (`anisotropy_mem/score.py`)**:
   - `epsilon`-prediction (SD v1.4, Realistic Vision v5.1): $s_\theta = -\epsilon_\theta / \sqrt{1 - \bar\alpha_t}$.
   - `v_prediction` (SD v2.0): $s_\theta = -\frac{\sqrt{\bar\alpha_t}}{\sqrt{1 - \bar\alpha_t}} v_\theta - x_t$, and $s^\Delta_\theta = -\frac{\sqrt{\bar\alpha_t}}{\sqrt{1 - \bar\alpha_t}}(v_c - v_{\text{uc}})$.
   - Automatically detects `prediction_type` from each model's scheduler config (fixing the upstream `if sd_ver == 1` bug on Realistic Vision v5.1).
2. **Correct Low-Noise Timestep (`t_low = timesteps[-1] = 1`)**:
   - Matches Paper Section 5.1 & Table 4 (`t = 1` gives SD v1.4 AUC `0.992+` / TPR@1% `0.935+`), rather than the leftover `timesteps[-3]` (`t = 41`) ablation in upstream `pipe.py`.
3. **`v_prediction` Alignment Polarity Finding (SD v2.0)**:
   - Under exact score conversion on SD v2.0 (`v_prediction`), memorized prompts exhibit strongly *negative* $\cos(s_{\text{uc}}, s^\Delta)$ (`AUC(-cos) = 0.855` vs `0.765` with raw $v$). Using calibrated $\gamma_1 < 0$ (or leakage-free logistic calibration) boosts SD v2.0 TPR@1%FPR from `0.753` (norm-only) to `~0.80` (`--use_paper_gammas` is also provided for literal Table 5 comparison).
4. **Paper-Faithful Eq. (15) Inference-Time Mitigation (`anisotropy_mem/mitigation.py`)**:
   - Implements prompt embedding optimization $L(x_T, c) = M(x_T, c)$ matching Paper Section 4.3, Table 6, Wen et al. (2024), and MemBench: single shared prompt embedding in `float32`, `AdamW`, BOS token 0 frozen (`grad[:, 0, :] = 0`), early stopping at `target_loss`, and optional semantic-anchor L2 regularization (`--l2_reg`).
5. **Complete Diagnostic Suite (`scripts/analyze_anisotropy.py`)**:
   - Reproduces **Figure 1** (Hessian eigenvalue variance via `torch.func.jvp` + Arnoldi iteration), **Figure 2** (isotropy vs anisotropy KDE/KL), **Figure 3** (spatial cosine similarity heatmaps), and multi-timestep sweeps.

## Project Structure

```text
├── anisotropy_mem/          # Reusable core library
│   ├── config.py            # Cross-platform paths, ModelSpecs, Paper Tables 1/5/6/8 presets
│   ├── score.py             # Exact epsilon/v_prediction/sample score conversions & Table 4 normalizations
│   ├── metrics.py           # Differentiable Eq. (14) metric & single-timestep probe
│   ├── evaluation.py        # Pure NumPy/SciPy AUC, ROC, TPR@FPR, leakage-free Logistic calibration, KDE/KL
│   ├── pipeline.py          # Diffusers loader, seeding, attention-mask-aware prompt encoding
│   ├── mitigation.py        # Eq. (15) BOS-frozen AdamW prompt-embedding optimizer (+ L2 reg hook)
│   ├── image_eval.py        # SSCD, CLIP Score, LAION Aesthetic v2 evaluators
│   └── hessian.py           # JVP + Arnoldi iteration for Figure 1 Hessian eigenvalue variance
├── scripts/
│   ├── download_weights.py  # ModelScope-first, HuggingFace-fallback weight downloader
│   ├── run_detection.py     # Detection benchmark runner (Tables 1, 2, 3, 4, 7, 8)
│   ├── eval_detection.py    # Saved-output evaluator & held-out gamma calibration
│   ├── run_mitigation.py    # Inference-time mitigation runner (Table 6)
│   ├── eval_mitigation.py   # SSCD + CLIP + Aesthetic v2 evaluator
│   └── analyze_anisotropy.py# Figures 1, 2, 3 & timestep sweep
└── tests/
    └── test_core.py         # Mathematical & algorithmic unit tests
```

## Quick Start

```bash
# 1. Run unit tests
python tests/test_core.py

# 2. Download weights (if not already present in ./weights)
python scripts/download_weights.py

# 3. Memorization detection (Table 1 & Table 8)
python scripts/run_detection.py --model sd14 --gen_num 1 --seeds 42 51 53
python scripts/run_detection.py --model sd20 --gen_num 1 --seeds 42 51 53
python scripts/run_detection.py --model rv51 --gen_num 1 --seeds 42 51 53

# Evaluate & run held-out logistic calibration (Appendix A.3.2)
python scripts/eval_detection.py --model sd14 --gen_num 1 --run_dir outputs/detection/sd14/gen1_x,c_x_none_exact_tlow1 --calibrate_n 20

# 4. Inference-time mitigation (Table 6) & evaluation
python scripts/run_mitigation.py --model sd14 --config_id 1 --prompts_file memorization-anisotropy/prompts/sample_mitigation.txt
python scripts/eval_mitigation.py --metadata outputs/mitigation/sd14_cfg1_seed42/metadata.json

# 5. Anisotropy analysis (Figures 1, 2, 3)
python scripts/analyze_anisotropy.py --task fig1 --model sd14 --step_stride 5
python scripts/analyze_anisotropy.py --task fig2 --model sd14 --max_prompts 500
python scripts/analyze_anisotropy.py --task fig3 --model sd14 --num_examples 4
```
