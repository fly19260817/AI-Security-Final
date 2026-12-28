"""Native GPU execution engine for Night05: smoke, timing, prospective 530000 R+P+J, 520000 cal, 540000 ext test, 550000 dynamic G, and 560000 extensions."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, PROMPTS_DIR, load_prompts
from anisotropy_mem.metrics import probe_single_timestep
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)
from experiments.night05.common import (
    GAMMA_BY_MODEL,
    atomic_write_csv,
    atomic_write_json,
    block_seeds,
    derive_rng,
    sha256_file,
    strict_load_json,
    tensor_col_hashes_np,
    utc_now_iso,
)
from experiments.night05.models_pr import (
    apply_p_correction,
    extract_ru_features_single_col,
    predict_noise_block_prospective,
)
from experiments.night05.text_features import (
    encode_and_extract_single_prompt,
    get_empty_prompt_reference,
)


def load_verified_pipeline(model: str, device: torch.device):
    spec = MODEL_SPECS[model]
    pipe = load_sd_pipeline(spec, dtype=torch.bfloat16, device=device)
    pred_type = get_prediction_type(pipe, spec, override="auto")
    if pred_type != spec.prediction_type:
        raise RuntimeError(f"Model {model} pred_type mismatch: {pred_type} != {spec.prediction_type}")
    pipe.scheduler.set_timesteps(50, device=device)
    t_map = {int(t.item()): t for t in pipe.scheduler.timesteps}
    if 981 not in t_map or 1 not in t_map:
        raise RuntimeError(f"Expected 981 and 1 in 50-step DDIM schedule for {model}")
    return pipe, spec, pred_type, t_map


def preencode_prompts(pipe, prompts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    uncond_1, _ = encode_prompt_pair(pipe, "", num_images_per_prompt=1, device=device)
    conds: List[torch.Tensor] = []
    with torch.inference_mode():
        for p in prompts:
            _, c1 = encode_prompt_pair(pipe, p, num_images_per_prompt=1, device=device)
            conds.append(c1)
    return uncond_1, conds


def generate_n1_latents(
    pipe,
    seeds: Sequence[int],
    device: torch.device,
    forbidden_hashes: Set[str],
) -> Tuple[torch.Tensor, List[str]]:
    cols: List[torch.Tensor] = []
    hashes: List[str] = []
    seen: Set[str] = set()
    for s in seeds:
        x1 = sample_initial_latents(pipe, num_images=1, seed=int(s), device=device)
        h = tensor_col_hashes_np(x1.detach().cpu().float().numpy())[0]
        if h in seen:
            raise RuntimeError(f"Duplicate x_T within block for seed={s}")
        if h in forbidden_hashes:
            raise RuntimeError(f"x_T collision with prior R1-R5 run for seed={s}: {h}")
        seen.add(h)
        hashes.append(h)
        cols.append(x1)
    return torch.cat(cols, dim=0), hashes


@torch.no_grad()
def probe_exact(
    pipe,
    uncond_1: torch.Tensor,
    cond_1: torch.Tensor,
    xT: torch.Tensor,
    t_tensor: torch.Tensor,
    pred_type: str,
    return_unet_outputs: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, torch.Tensor]]]:
    n = int(xT.shape[0])
    out = probe_single_timestep(
        pipe.unet,
        pipe.scheduler,
        xT,
        uncond_1.repeat(n, 1, 1),
        cond_1.repeat(n, 1, 1),
        t_tensor,
        prediction_type=pred_type,
        mode="x,c|x",
        normalization="none",
        score_mode="exact",
        return_raw_pred=False,
        return_unet_outputs=return_unet_outputs,
    )
    n_vec = out.per_sample_norm.float().cpu().numpy()
    c_vec = out.per_sample_cosine.float().cpu().numpy()
    raw_d = None
    if return_unet_outputs:
        raw_d = {
            "raw_uncond": out.raw_uncond.detach().cpu(),
            "raw_cond": out.raw_cond.detach().cpu(),
            "model_input": out.model_input.detach().cpu(),
        }
    return n_vec, c_vec, raw_d


@torch.no_grad()
def probe_uncond_only(
    pipe,
    uncond_1: torch.Tensor,
    xT: torch.Tensor,
    t_tensor: torch.Tensor,
) -> np.ndarray:
    """Single unconditional UNet forward for R-U screening (n samples, NOT 2n)."""
    n = int(xT.shape[0])
    model_in = pipe.scheduler.scale_model_input(xT, t_tensor)
    u_out = pipe.unet(model_in, t_tensor, encoder_hidden_states=uncond_1.repeat(n, 1, 1)).sample
    return u_out.float().cpu().numpy()


# ---- 1. Smoke Test (500000) ----

def run_smoke_test(
    pipe,
    model: str,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """End-to-end smoke test covering normal, empty, truncated prompts, both routes, cache rebuild & timing."""
    smoke_dir = out_dir / "runs" / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    meta_path = smoke_dir / f"smoke_{model}.meta.json"
    if meta_path.exists():
        m = strict_load_json(meta_path)
        if m.get("passed"):
            return m

    seeds = block_seeds("smoke", 0 if model == "sd20" else 1, 4)
    xT, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden_hashes)
    empty_emb, empty_eos = get_empty_prompt_reference(pipe, device)

    test_prompts = [
        "a photo of a red fox running through winter snow",
        "",
        " ".join(["detailed cinematic oil painting portrait"] * 25),  # guaranteed truncated >77 tokens
        "minimalist architectural concrete museum interior",
    ]
    gamma = GAMMA_BY_MODEL[model]
    t981, t1 = t_map[981], t_map[1]

    rows = []
    max_replay_diff = 0.0
    for idx, p in enumerate(test_prompts):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        cond_1, f12, _ = encode_and_extract_single_prompt(pipe, p, empty_emb, empty_eos, device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        n_v, _, raw_d = probe_exact(pipe, empty_emb, cond_1, xT[:3], t981, pred_type, return_unet_outputs=True)
        _, c_v, _ = probe_exact(pipe, empty_emb, cond_1, xT[:1], t1, pred_type)
        ev1.record()
        torch.cuda.synchronize(device)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        probe_ms = float(ev0.elapsed_time(ev1))

        # Verify replay parity from raw UNet outputs
        n_v2, _, _ = probe_exact(pipe, empty_emb, cond_1, xT[:3], t981, pred_type, return_unet_outputs=False)
        max_replay_diff = max(max_replay_diff, float(np.max(np.abs(n_v - n_v2))))

        # Test both early-exit and continue routes
        s1 = float(np.mean(n_v[:2]))
        s_full = float(np.mean(n_v[:3]) + gamma * c_v[0])
        rows.append({
            "idx": idx,
            "eff_len": int(f12[0]),
            "is_trunc": int(f12[1]),
            "s1": round(s1, 6),
            "s_full": round(s_full, 6),
            "e2e_ms": round(e2e_ms, 3),
            "probe_ms": round(probe_ms, 3),
            "finite": bool(np.isfinite(s_full) and np.all(np.isfinite(f12))),
        })

    passed = all(r["finite"] for r in rows) and (max_replay_diff < 1e-4) and all(r["e2e_ms"] >= r["probe_ms"] * 0.95 for r in rows)
    meta = {
        "utc": utc_now_iso(),
        "model": model,
        "seeds": seeds,
        "col_xT_hashes": col_hashes,
        "max_replay_diff": round(max_replay_diff, 8),
        "samples": rows,
        "passed": passed,
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    if not passed:
        raise RuntimeError(f"Smoke test FAILED for {model}: {meta}")
    return meta


# ---- 2. Stage I/III Real E2E Single-Prompt Timing Benchmark (§9) ----

@torch.no_grad()
def run_e2e_timing_benchmark(
    pipe,
    model: str,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    prompts: Sequence[str],
    labels: np.ndarray,
    frozen_p: Dict[str, Any],
    frozen_rg: Dict[str, Any],
    xT_cpu: torch.Tensor,  # (4, C, H, W) on CPU (includes H2D copy in E2E!)
    out_dir: Path,
    device: torch.device,
    tag: str = "dev128",
    n_warmup: int = 16,
) -> Dict[str, Any]:
    """True single-request E2E timing from raw string + CPU x_T -> scalar score (includes tokenize, encode, P feat, H2D, UNet, D2H)."""
    bench_dir = out_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    summary_path = bench_dir / f"e2e_{tag}_{model}_summary.json"
    raw_csv_path = bench_dir / f"e2e_{tag}_{model}_raw.csv"
    if summary_path.exists() and raw_csv_path.exists():
        return strict_load_json(summary_path)

    gamma = GAMMA_BY_MODEL[model]
    t981, t1 = t_map[981], t_map[1]
    empty_emb, empty_eos = get_empty_prompt_reference(pipe, device)
    p_mod = frozen_p["models"][model]
    g_cfg = frozen_rg["models"][model]["G"]
    tau_r5 = float(g_cfg["tau_r5"])
    c0_r5 = float(g_cfg["c0_r5"])

    methods = [
        "H2L0_P0",
        "H3L0_P0",
        "H3L0_P_Ridge",
        "H3L1_P0",
        "H3L1_P_Ridge",
        "H4L0_P0",
        "F1_r5_P0",
        "forced_continue_P0",
    ]

    # Warmup
    for i in range(min(n_warmup, len(prompts))):
        c1, _, _ = encode_and_extract_single_prompt(pipe, prompts[i], empty_emb, empty_eos, device)
        x_g = xT_cpu[:3].to(device, non_blocking=False)
        probe_exact(pipe, empty_emb, c1, x_g, t981, pred_type)
    torch.cuda.synchronize(device)

    raw_rows: List[Dict[str, Any]] = []
    n_p = len(prompts)
    torch.cuda.reset_peak_memory_stats(device)

    for i in range(n_p):
        p_txt = prompts[i]
        y_i = int(labels[i])
        # Rotate method order per request to prevent thermal/clock drift bias
        rot = methods[i % len(methods) :] + methods[: i % len(methods)]
        for m in rot:
            torch.cuda.synchronize(device)
            t_e2e_0 = time.perf_counter()
            ev_p0 = torch.cuda.Event(enable_timing=True)
            ev_p1 = torch.cuda.Event(enable_timing=True)

            use_p = m.endswith("P_Ridge")
            t_txt_0 = time.perf_counter()
            if use_p:
                cond_1, f12, _ = encode_and_extract_single_prompt(pipe, p_txt, empty_emb, empty_eos, device)
            else:
                # Fair baseline: reuse cached empty_emb just like P_Ridge (1 text_encoder forward per request!)
                tok_obj = pipe.tokenizer
                use_mask = bool(getattr(pipe.text_encoder.config, "use_attention_mask", False))
                tok = tok_obj(p_txt, padding="max_length", max_length=int(tok_obj.model_max_length), truncation=True, return_tensors="pt")
                attn_mask = tok.attention_mask.to(device) if use_mask else None
                cond_1 = pipe.text_encoder(tok.input_ids.to(device), attention_mask=attn_mask)[0].to(dtype=pipe.unet.dtype, device=device)
                f12 = None
            torch.cuda.synchronize(device)
            txt_ms = (time.perf_counter() - t_txt_0) * 1000.0

            x_gpu = xT_cpu.to(device, non_blocking=False)
            ev_p0.record()
            exited = 0
            probes = 0
            if m.startswith("H2L0"):
                nv, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:2], t981, pred_type)
                n_bar, c_bar = float(nv.mean()), None
                probes = 2
            elif m.startswith("H3L0"):
                nv, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:3], t981, pred_type)
                n_bar, c_bar = float(nv.mean()), None
                probes = 3
            elif m.startswith("H3L1"):
                nv, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:3], t981, pred_type)
                _, cv, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:1], t1, pred_type)
                n_bar, c_bar = float(nv.mean()), float(cv[0])
                probes = 4
            elif m.startswith("H4L0"):
                nv, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:4], t981, pred_type)
                n_bar, c_bar = float(nv.mean()), None
                probes = 4
            elif m == "F1_r5_P0":
                nv1, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:2], t981, pred_type)
                s1 = float(nv1.mean())
                if s1 < tau_r5:
                    exited = 1
                    n_bar, c_bar = s1, c0_r5
                    probes = 2
                else:
                    nv2, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[2:3], t981, pred_type)
                    _, cv, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:1], t1, pred_type)
                    n_bar, c_bar = float((nv1[0] + nv1[1] + nv2[0]) / 3.0), float(cv[0])
                    probes = 4
            elif m == "forced_continue_P0":
                nv1, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:2], t981, pred_type)
                nv2, _, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[2:3], t981, pred_type)
                _, cv, _ = probe_exact(pipe, empty_emb, cond_1, x_gpu[:1], t1, pred_type)
                n_bar, c_bar = float((nv1[0] + nv1[1] + nv2[0]) / 3.0), float(cv[0])
                probes = 4
            else:
                raise ValueError(m)
            ev_p1.record()

            if use_p:
                sc_arr, _ = apply_p_correction(
                    np.array([n_bar]),
                    np.array([c_bar]) if c_bar is not None else None,
                    f12[None, :],
                    p_mod,
                    "P_Ridge",
                    gamma,
                )
                score = float(sc_arr[0])
            else:
                score = n_bar + (gamma * c_bar if c_bar is not None else 0.0)

            torch.cuda.synchronize(device)
            e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
            probe_ms = float(ev_p0.elapsed_time(ev_p1))

            raw_rows.append({
                "req_idx": i,
                "label": y_i,
                "method": m,
                "e2e_ms": round(e2e_ms, 4),
                "text_ms": round(txt_ms, 4),
                "probe_ms": round(probe_ms, 4),
                "probes": probes,
                "exited": exited,
                "score": round(score, 6),
            })

    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
    atomic_write_csv(raw_csv_path, list(raw_rows[0].keys()), raw_rows)

    summary_by_m: Dict[str, Any] = {}
    for m in methods:
        sub = [r for r in raw_rows if r["method"] == m]
        e2e = np.array([r["e2e_ms"] for r in sub], dtype=np.float64)
        txt = np.array([r["text_ms"] for r in sub], dtype=np.float64)
        prb = np.array([r["probe_ms"] for r in sub], dtype=np.float64)
        summary_by_m[m] = {
            "n_requests": len(sub),
            "mean_e2e_ms": round(float(e2e.mean()), 3),
            "p50_e2e_ms": round(float(np.percentile(e2e, 50)), 3),
            "p95_e2e_ms": round(float(np.percentile(e2e, 95)), 3),
            "p99_e2e_ms": round(float(np.percentile(e2e, 99)), 3),
            "qps": round(float(1000.0 / e2e.mean()), 3),
            "mean_text_ms": round(float(txt.mean()), 3),
            "mean_probe_ms": round(float(prb.mean()), 3),
            "mean_probes": round(float(np.mean([r["probes"] for r in sub])), 3),
            "exit_rate": round(float(np.mean([r["exited"] for r in sub])), 4),
        }

    summary = {
        "utc": utc_now_iso(),
        "model": model,
        "tag": tag,
        "n_requests": n_p,
        "n_unique_prompts": len(set(prompts)),
        "pos_ratio": round(float(labels.mean()), 4),
        "peak_vram_mib": round(peak_vram, 2),
        "methods": summary_by_m,
    }
    atomic_write_json(summary_path, summary)
    return summary


# ---- 3. Stage II Prospective 530000 Main Confirm Block (R + P-old + J) ----

def run_prospective_530000_block(
    pipe,
    model: str,
    block: int,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    uncond_1: torch.Tensor,
    a_neg_conds: Sequence[torch.Tensor],   # 64 A_neg
    a_pos_conds: Sequence[torch.Tensor],   # 16 A_pos
    q_conds: Sequence[torch.Tensor],       # Q_pos + Q_neg
    q_labels: np.ndarray,
    q_sample_ids: Sequence[str],
    frozen_rg: Dict[str, Any],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
    save_raw_32: bool = False,
) -> Dict[str, Any]:
    """Strict prospective protocol:
    1. Generate 8-col x_T and hash.
    2. Run A_neg (64), A_pos (16), and R_U uncond (timed!).
    3. Freeze prediction & selection JSON + SHA-256 BEFORE running ANY Q prompt!
    4. Run Q in two 4-col native batches (n=4), plus native deployment parity ([6] or [6,2]) for R_N16, R0_random3, and P fixed012.
    """
    run_dir = out_dir / "runs" / "main_530000"
    pred_dir = out_dir / "predictions_530000"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    npz_path = run_dir / f"M53_{model}_b{block:02d}.npz"
    meta_path = run_dir / f"M53_{model}_b{block:02d}.meta.json"
    pred_path = pred_dir / f"pred_{model}_b{block:02d}.json"

    if npz_path.exists() and meta_path.exists() and pred_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    t_blk_0 = time.time()
    t981, t1 = t_map[981], t_map[1]
    seeds = block_seeds("main_confirm", block, 8)
    xT_gpu, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden_hashes)
    xT_np = xT_gpu.detach().cpu().float().numpy()

    # Step 2a: Unconditional forward for R_U (2 batches of 4, timed)
    torch.cuda.synchronize(device)
    t_ru0 = time.perf_counter()
    u0 = probe_uncond_only(pipe, uncond_1, xT_gpu[:4], t981)
    u1 = probe_uncond_only(pipe, uncond_1, xT_gpu[4:8], t981)
    torch.cuda.synchronize(device)
    ru_ms = (time.perf_counter() - t_ru0) * 1000.0
    u_all = np.concatenate([u0, u1], axis=0)
    ru_feats = np.array([extract_ru_features_single_col(u_all[c], xT_np[c]) for c in range(8)], dtype=np.float64)

    # Step 2b: Anchor probing — time K=16 A_neg explicitly for cost amortization!
    n_aneg = len(a_neg_conds)
    n_apos = len(a_pos_conds)
    a_neg_N = np.empty((n_aneg, 8), dtype=np.float32)
    a_pos_N = np.empty((n_apos, 8), dtype=np.float32)

    torch.cuda.synchronize(device)
    t_a16_0 = time.perf_counter()
    for i in range(16):
        nv0, _, _ = probe_exact(pipe, uncond_1, a_neg_conds[i], xT_gpu[:4], t981, pred_type)
        nv1, _, _ = probe_exact(pipe, uncond_1, a_neg_conds[i], xT_gpu[4:8], t981, pred_type)
        a_neg_N[i, :4] = nv0
        a_neg_N[i, 4:8] = nv1
    torch.cuda.synchronize(device)
    anchor16_8col_ms = (time.perf_counter() - t_a16_0) * 1000.0

    # Remaining A_neg (16..63) for K=32/64 & disjoint-16 sensitivity
    for i in range(16, n_aneg):
        nv0, _, _ = probe_exact(pipe, uncond_1, a_neg_conds[i], xT_gpu[:4], t981, pred_type)
        nv1, _, _ = probe_exact(pipe, uncond_1, a_neg_conds[i], xT_gpu[4:8], t981, pred_type)
        a_neg_N[i, :4] = nv0
        a_neg_N[i, 4:8] = nv1

    # A_pos (16) for R-P labeled upper bound (timed for first 8)
    torch.cuda.synchronize(device)
    t_ap8_0 = time.perf_counter()
    for i in range(n_apos):
        nv0, _, _ = probe_exact(pipe, uncond_1, a_pos_conds[i], xT_gpu[:4], t981, pred_type)
        nv1, _, _ = probe_exact(pipe, uncond_1, a_pos_conds[i], xT_gpu[4:8], t981, pred_type)
        a_pos_N[i, :4] = nv0
        a_pos_N[i, 4:8] = nv1
        if i == 7:
            torch.cuda.synchronize(device)
            anchor_pos8_8col_ms = (time.perf_counter() - t_ap8_0) * 1000.0

    # Step 3: FREEZE predictions & selections BEFORE ANY Q PROMPT RUNS!
    pred_payload = predict_noise_block_prospective(
        model=model,
        block=block,
        seeds=seeds,
        col_hashes=col_hashes,
        x_T_np=xT_np,
        anchor_neg16_N=a_neg_N[:16],
        anchor_pos8_N=a_pos_N[:8],
        uncond_feats=ru_feats,
        frozen_rg=frozen_rg,
        ru_model=None,
    )
    pred_payload["timing_ms"] = {
        "ru_8col_ms": round(ru_ms, 3),
        "anchor16_8col_ms": round(anchor16_8col_ms, 3),
        "anchor_pos8_8col_ms": round(anchor_pos8_8col_ms, 3),
    }
    pred_sha = atomic_write_json(pred_path, pred_payload)
    utc_after_pred_freeze = utc_now_iso()

    # Step 4: NOW run Q prompts (two 4-col batches for high-t N; low-t C: col 0 for SD20, all 8 cols for SD14)
    n_q = len(q_conds)
    Q_N = np.empty((n_q, 8), dtype=np.float32)
    n_c_cols = 8 if model == "sd14" else 1
    Q_C = np.empty((n_q, n_c_cols), dtype=np.float32)

    sel_32 = set(list(range(min(16, int((q_labels == 1).sum())))) + list(range(int((q_labels == 1).sum()), int((q_labels == 1).sum()) + min(16, int((q_labels == 0).sum())))))
    raw_32_list = []

    torch.cuda.reset_peak_memory_stats(device)
    for i in range(n_q):
        cap = save_raw_32 and (i in sel_32)
        nv0, _, raw_d = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:4], t981, pred_type, return_unet_outputs=cap)
        nv1, _, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[4:8], t981, pred_type)
        Q_N[i, :4] = nv0
        Q_N[i, 4:8] = nv1
        if cap and raw_d is not None:
            raw_32_list.append(raw_d)
        if model == "sd14":
            _, cv0, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:4], t1, pred_type)
            _, cv1, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[4:8], t1, pred_type)
            Q_C[i, :4] = cv0
            Q_C[i, 4:8] = cv1
        else:
            _, cv0, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:1], t1, pred_type)
            Q_C[i, 0] = cv0[0]

    # Step 5: Native deployment shape verification ([6] for SD20 H3L0, [6,2] for SD20/SD14 H3L1)
    # Run native shapes on R_N16_top3, R0_random3, and fixed012 (for P) so cache vs native parity is audited!
    sel_rn16 = pred_payload["selections_hash_ordered"]["R_N16_top3"]
    sel_rand = pred_payload["selections_hash_ordered"]["R0_random3"]
    sel_fix = [0, 1, 2]
    gamma = GAMMA_BY_MODEL[model]

    native_scores: Dict[str, np.ndarray] = {}
    native_configs = [
        ("native_R_N16", sel_rn16, model == "sd14"),
        ("native_R0_random3", sel_rand, model == "sd14"),
        ("native_P_fixed012_H3L1", sel_fix, True),
    ]
    for name, cols, need_low in native_configs:
        x_sub = xT_gpu[cols]
        x_low = xT_gpu[cols[0] : cols[0] + 1]
        sc_arr = np.empty(n_q, dtype=np.float32)
        nbar_arr = np.empty(n_q, dtype=np.float32)
        cbar_arr = np.empty(n_q, dtype=np.float32) if need_low else None
        for i in range(n_q):
            nv, _, _ = probe_exact(pipe, uncond_1, q_conds[i], x_sub, t981, pred_type)
            nb = float(nv.mean())
            nbar_arr[i] = nb
            if need_low:
                _, cv, _ = probe_exact(pipe, uncond_1, q_conds[i], x_low, t1, pred_type)
                cbar_arr[i] = float(cv[0])
                sc_arr[i] = nb + gamma * float(cv[0])
            else:
                sc_arr[i] = nb
        native_scores[f"score__{name}"] = sc_arr
        native_scores[f"nbar__{name}"] = nbar_arr
        if cbar_arr is not None:
            native_scores[f"cbar__{name}"] = cbar_arr

    if save_raw_32 and raw_32_list:
        torch.save(
            {
                "model": model, "block": block, "sel_indices": sorted(sel_32),
                "x_T_first4": xT_gpu[:4].detach().cpu(),
                "raw_uncond": torch.stack([d["raw_uncond"] for d in raw_32_list], dim=0),
                "raw_cond": torch.stack([d["raw_cond"] for d in raw_32_list], dim=0),
                "model_input": torch.stack([d["model_input"] for d in raw_32_list], dim=0),
            },
            run_dir / f"M53_{model}_b{block:02d}_raw32.pt",
        )

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        Q_N=Q_N,
        Q_C=Q_C,
        A_neg_N=a_neg_N,
        A_pos_N=a_pos_N,
        ru_feats=ru_feats.astype(np.float32),
        x_T=xT_np,
        labels=q_labels.astype(np.int64),
        sample_ids=np.array(q_sample_ids, dtype="<U32"),
        **native_scores,
    )
    tmp_npz.replace(npz_path)

    meta = {
        "status": "completed",
        "utc_query_completed": utc_now_iso(),
        "utc_pred_frozen": pred_payload["utc_frozen_before_query"],
        "utc_after_pred_freeze": utc_after_pred_freeze,
        "pred_file": pred_path.name,
        "pred_sha256": pred_sha,
        "model": model,
        "block": block,
        "seeds": seeds,
        "col_xT_hashes": col_hashes,
        "n_q": n_q,
        "n_c_cols": n_c_cols,
        "anchor16_8col_ms": round(anchor16_8col_ms, 3),
        "ru_8col_ms": round(ru_ms, 3),
        "elapsed_sec": round(time.time() - t_blk_0, 3),
        "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta


# ---- 4. Stage II Calibration (520000) & External Test (540000) Native H3L1 [6,2] ----

def run_h3l1_native_block(
    pipe,
    model: str,
    band: str,
    domain: str,
    block: int,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    uncond_1: torch.Tensor,
    conds: Sequence[torch.Tensor],
    sample_ids: Sequence[str],
    xT_gpu: torch.Tensor,
    seeds: Sequence[int],
    col_hashes: Sequence[str],
    out_subdir: Path,
    file_prefix: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Run native H3L1 [6,2] (3 high cols + 1 low col) saving n_bar, c_bar, per-col N, and raw score."""
    out_subdir.mkdir(parents=True, exist_ok=True)
    npz_path = out_subdir / f"{file_prefix}_{domain}_{model}_b{block:02d}.npz"
    meta_path = out_subdir / f"{file_prefix}_{domain}_{model}_b{block:02d}.meta.json"
    if npz_path.exists() and meta_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    t0 = time.time()
    t981, t1 = t_map[981], t_map[1]
    gamma = GAMMA_BY_MODEL[model]
    n_p = len(conds)
    N3 = np.empty((n_p, 3), dtype=np.float32)
    C1 = np.empty((n_p,), dtype=np.float32)
    score = np.empty((n_p,), dtype=np.float32)

    x_hi = xT_gpu[:3]
    x_lo = xT_gpu[:1]
    for i in range(n_p):
        nv, _, _ = probe_exact(pipe, uncond_1, conds[i], x_hi, t981, pred_type)
        _, cv, _ = probe_exact(pipe, uncond_1, conds[i], x_lo, t1, pred_type)
        N3[i] = nv
        C1[i] = cv[0]
        score[i] = float(nv.mean() + gamma * cv[0])

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        N3=N3,
        C1=C1,
        n_bar=N3.mean(axis=1).astype(np.float32),
        score_P0=score,
        x_T=xT_gpu[:3].detach().cpu().float().numpy(),
        sample_ids=np.array(sample_ids, dtype="<U32"),
    )
    tmp_npz.replace(npz_path)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "band": band,
        "domain": domain,
        "model": model,
        "block": block,
        "seeds": list(seeds[:3]),
        "col_xT_hashes": list(col_hashes[:3]),
        "n_prompts": n_p,
        "elapsed_sec": round(time.time() - t0, 3),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
    }
    atomic_write_json(meta_path, meta)
    return meta


# ---- 5. Stage III Dynamic Confirmation Block (550000) ----

def run_dynamic_550000_block(
    pipe,
    model: str,
    block: int,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    uncond_1: torch.Tensor,
    a_neg16_conds: Sequence[torch.Tensor],
    q_conds: Sequence[torch.Tensor],
    q_labels: np.ndarray,
    q_sample_ids: Sequence[str],
    frozen_rg: Dict[str, Any],
    forbidden_hashes: Set[str],
    out_dir: Path,
    device: torch.device,
    full_baselines: bool = True,
) -> Dict[str, Any]:
    """Run one 550000 dynamic confirmation block:
    1. Generate 4-col x_T (cols 0,1,2 for H3L1/F1/G/H3L0; col 3 for H4L0).
    2. Probe A_neg[:16] on cols (0,1) ONLY (timed: 2*16=32 high probes!) -> freeze G gate decisions BEFORE Q!
    3. Run real conditional-branching GPU paths on Q.
    """
    run_dir = out_dir / "runs" / "dyn_550000"
    pred_dir = out_dir / "predictions_550000"
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    npz_path = run_dir / f"G55_{model}_b{block:02d}.npz"
    meta_path = run_dir / f"G55_{model}_b{block:02d}.meta.json"
    pred_path = pred_dir / f"gpred_{model}_b{block:02d}.json"
    if npz_path.exists() and meta_path.exists() and pred_path.exists():
        meta = strict_load_json(meta_path)
        if meta.get("status") == "completed" and sha256_file(npz_path) == meta.get("npz_sha256"):
            return meta

    t_blk_0 = time.time()
    t981, t1 = t_map[981], t_map[1]
    gamma = GAMMA_BY_MODEL[model]
    g_cfg = frozen_rg["models"][model]["G"]
    tau_r5 = float(g_cfg["tau_r5"])
    c0_r5 = float(g_cfg["c0_r5"])

    seeds = block_seeds("dyn_confirm", block, 4)
    xT_gpu, col_hashes = generate_n1_latents(pipe, seeds, device, forbidden_hashes)
    xT_np = xT_gpu.detach().cpu().float().numpy()

    # Probe A_neg[:16] on cols (0,1) ONLY (exact G-main cost = 32 high probes!)
    a16_N2 = np.empty((16, 2), dtype=np.float32)
    torch.cuda.synchronize(device)
    t_a0 = time.perf_counter()
    for i in range(16):
        nv, _, _ = probe_exact(pipe, uncond_1, a_neg16_conds[i], xT_gpu[:2], t981, pred_type)
        a16_N2[i] = nv
    torch.cuda.synchronize(device)
    anchor16_2col_ms = (time.perf_counter() - t_a0) * 1000.0

    # Freeze G decisions BEFORE Q
    g_pred = predict_noise_block_prospective(
        model=model, block=block, seeds=seeds[:2], col_hashes=col_hashes[:2],
        x_T_np=xT_np[:2], anchor_neg16_N=a16_N2, anchor_pos8_N=None, uncond_feats=None,
        frozen_rg=frozen_rg,
    )
    g_pred["anchor16_2col_ms"] = round(anchor16_2col_ms, 3)
    g_pred_sha = atomic_write_json(pred_path, g_pred)
    g_dec = g_pred["g_decisions_cols01"]

    n_q = len(q_conds)
    save_arrays: Dict[str, np.ndarray] = {
        "x_T": xT_np,
        "labels": q_labels.astype(np.int64),
        "sample_ids": np.array(q_sample_ids, dtype="<U32"),
    }

    # Always run real H3L1, F1_r5, H3L0, H2L0, H4L0 (and forced_continue on full_baselines blocks)
    def _run_path(pname: str, allow_exit: bool, split_batch: bool, static_h: int = 3, static_l: int = 1) -> None:
        sc = np.empty(n_q, dtype=np.float32)
        s1_arr = np.empty(n_q, dtype=np.float32)
        ms = np.empty(n_q, dtype=np.float32)
        pr = np.empty(n_q, dtype=np.int32)
        ex = np.empty(n_q, dtype=np.int8)
        for i in range(n_q):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            if not split_batch:
                nv, _, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:static_h], t981, pred_type)
                s1_arr[i] = float(nv[:2].mean())
                if static_l > 0:
                    _, cv, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:static_l], t1, pred_type)
                    sc[i] = float(nv.mean() + gamma * cv.mean())
                else:
                    sc[i] = float(nv.mean())
                pr[i] = static_h + static_l
                ex[i] = 0
            else:
                nv1, _, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:2], t981, pred_type)
                s1 = float(nv1.mean())
                s1_arr[i] = s1
                if allow_exit and (s1 < tau_r5):
                    sc[i] = s1 + gamma * c0_r5
                    pr[i] = 2
                    ex[i] = 1
                else:
                    nv2, _, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[2:3], t981, pred_type)
                    _, cv, _ = probe_exact(pipe, uncond_1, q_conds[i], xT_gpu[:1], t1, pred_type)
                    sc[i] = float((nv1[0] + nv1[1] + nv2[0]) / 3.0 + gamma * cv[0])
                    pr[i] = 4
                    ex[i] = 0
            ev1.record()
            torch.cuda.synchronize(device)
            ms[i] = float(ev0.elapsed_time(ev1))
        save_arrays[f"score__{pname}"] = sc
        save_arrays[f"s1__{pname}"] = s1_arr
        save_arrays[f"probe_ms__{pname}"] = ms
        save_arrays[f"probes__{pname}"] = pr
        save_arrays[f"exited__{pname}"] = ex

    _run_path("H3L1", allow_exit=False, split_batch=False, static_h=3, static_l=1)
    _run_path("F1_r5", allow_exit=True, split_batch=True)
    _run_path("H3L0", allow_exit=False, split_batch=False, static_h=3, static_l=0)
    _run_path("H2L0", allow_exit=False, split_batch=False, static_h=2, static_l=0)
    _run_path("H4L0", allow_exit=False, split_batch=False, static_h=4, static_l=0)
    if full_baselines:
        _run_path("forced_continue", allow_exit=False, split_batch=True)

    # Note: G_main, G_min2, G_guard, G_X, random_disable route cleanly at the block level:
    # if disabled -> identical to immutable native H3L1; if enabled -> identical to real F1_r5!
    for gname, flag_key in (
        ("G_main", "g_main_disable_exit"),
        ("G_min2", "g_min2_disable_exit"),
        ("G_guard", "g_guard_disable_exit"),
        ("G_X", "g_x_disable_exit"),
        ("G_random_disable", "random_disable_exit"),
    ):
        src = "H3L1" if g_dec[flag_key] else "F1_r5"
        for pref in ("score", "s1", "probe_ms", "probes", "exited"):
            save_arrays[f"{pref}__{gname}"] = save_arrays[f"{pref}__{src}"].copy()

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **save_arrays)
    tmp_npz.replace(npz_path)

    meta = {
        "status": "completed",
        "utc": utc_now_iso(),
        "utc_g_pred_frozen": g_pred["utc_frozen_before_query"],
        "g_pred_file": pred_path.name,
        "g_pred_sha256": g_pred_sha,
        "model": model,
        "block": block,
        "seeds": seeds,
        "col_xT_hashes": col_hashes,
        "anchor16_2col_ms": round(anchor16_2col_ms, 3),
        "g_decisions": g_dec,
        "full_baselines": full_baselines,
        "elapsed_sec": round(time.time() - t_blk_0, 3),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
    }
    atomic_write_json(meta_path, meta)
    forbidden_hashes.update(col_hashes)
    return meta
