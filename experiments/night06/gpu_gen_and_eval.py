"""Real full-sampling Stable Diffusion generation (BF16, 50-step DDIM, CFG 7.5, eta=0), SSCD/CLIP evaluation, and 610000 detection scoring."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anisotropy_mem.config import MODEL_SPECS, PROMPTS_DIR, load_prompts
from anisotropy_mem.image_eval import (
    build_sscd_transform,
    evaluate_clip_and_aesthetic,
    load_clip_and_aesthetic,
    load_sscd_model,
)
from anisotropy_mem.metrics import probe_single_timestep
from anisotropy_mem.pipeline import (
    encode_prompt_pair,
    get_prediction_type,
    load_sd_pipeline,
    sample_initial_latents,
)
from experiments.night05.text_features import encode_and_extract_single_prompt, get_empty_prompt_reference
from experiments.night06.common import (
    CLIP_DIR,
    GAMMA_BY_MODEL,
    SSCD_WEIGHTS,
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    detect_block_seeds,
    gen_unit_seeds,
    sha256_file,
    sha256_text,
    strict_load_json,
    tensor_col_hashes_np,
    utc_now_iso,
)
from experiments.night06.metrics import rank_with_tie_split


def load_verified_sd_pipe(model: str, device: torch.device):
    spec = MODEL_SPECS[model]
    pipe = load_sd_pipeline(spec, dtype=torch.bfloat16, device=device)
    pred_type = get_prediction_type(pipe, spec, override="auto")
    if pred_type != spec.prediction_type:
        raise RuntimeError(f"pred_type mismatch for {model}: {pred_type} != {spec.prediction_type}")
    init_sigma = float(getattr(pipe.scheduler, "init_noise_sigma", 1.0))
    if abs(init_sigma - 1.0) > 1e-6:
        raise RuntimeError(f"Expected DDIM init_noise_sigma == 1.0, got {init_sigma}")
    pipe.scheduler.set_timesteps(50, device=device)
    t_map = {int(t.item()): t for t in pipe.scheduler.timesteps}
    native_res = int(pipe.unet.config.sample_size) * int(pipe.vae_scale_factor)
    return pipe, spec, pred_type, t_map, native_res


@torch.no_grad()
def generate_paired_images_batch(
    pipe,
    prompt: str,
    seeds: Sequence[int],
    device: torch.device,
    batch_size: int = 4,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
) -> Tuple[List[Image.Image], List[str], float]:
    """Generate real RGB PIL images using exact n=1 per-seed x_T latents, DDIM 50 steps, CFG 7.5, eta=0.0."""
    uncond_1, cond_1 = encode_prompt_pair(pipe, prompt, num_images_per_prompt=1, device=device)
    # Build individual n=1 x_T latents so every seed is 100% batch-size independent!
    latents_list = []
    xT_hashes = []
    for s in seeds:
        x1 = sample_initial_latents(pipe, num_images=1, seed=int(s), device=device)
        xT_hashes.append(tensor_col_hashes_np(x1.detach().cpu().float().numpy())[0])
        latents_list.append(x1)

    images_out: List[Image.Image] = []
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for i in range(0, len(seeds), batch_size):
        chunk_lat = torch.cat(latents_list[i : i + batch_size], dim=0)
        k = int(chunk_lat.shape[0])
        res = pipe(
            prompt_embeds=cond_1.repeat(k, 1, 1),
            negative_prompt_embeds=uncond_1.repeat(k, 1, 1),
            latents=chunk_lat,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            eta=0.0,
            output_type="pil",
        )
        for im in res.images:
            images_out.append(im.convert("RGB"))
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return images_out, xT_hashes, elapsed_ms


@torch.no_grad()
def run_pilot_and_throughput(
    pipe,
    model: str,
    native_res: int,
    pilot_entries: Sequence[Dict[str, Any]],
    ref_reg: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Stage I pilot: 8 parents x 2 versions (V0, Vperm or Vdesc) x 2 seeds = 32 images/model + Veq parity + batch=1/2/4 throughput + SSCD sanity."""
    pilot_dir = out_dir / "images" / "pilot" / model
    pilot_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "provenance" / f"pilot_{model}_summary.json"
    if summary_p.exists():
        return strict_load_json(summary_p)

    # 1. Throughput benchmark: batch=1, 2, 4 on pilot[0]
    p0_txt = pilot_entries[0]["variants"]["V0"]
    tp_bench: Dict[str, Any] = {}
    for bs in (1, 2, 4):
        torch.cuda.reset_peak_memory_stats(device)
        imgs, _, ms = generate_paired_images_batch(pipe, p0_txt, [659000, 659001, 659002, 659003], device, batch_size=bs)
        tp_bench[f"bs{bs}"] = {
            "total_ms_4imgs": round(ms, 2),
            "sec_per_img": round(ms / 4000.0, 3),
            "peak_vram_mib": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2),
        }
        if bs == 1:
            ref_bs1_arr = np.asarray(imgs[0], dtype=np.float32)
        elif bs == 4:
            bs4_arr = np.asarray(imgs[0], dtype=np.float32)
            tp_bench["bs1_vs_bs4_mean_abs_pixel_diff"] = round(float(np.mean(np.abs(ref_bs1_arr - bs4_arr))), 4)

    # 2. Veq parity check on first pilot parent with valid Veq
    veq_diff = None
    for pe in pilot_entries:
        if pe["variants"].get("Veq"):
            im0, h0, _ = generate_paired_images_batch(pipe, pe["variants"]["V0"], [659100], device, batch_size=1)
            imq, hq, _ = generate_paired_images_batch(pipe, pe["variants"]["Veq"], [659100], device, batch_size=1)
            a0 = np.asarray(im0[0], dtype=np.float32)
            aq = np.asarray(imq[0], dtype=np.float32)
            veq_diff = {
                "anon_id": pe["anon_id"],
                "xT_hash_match": h0[0] == hq[0],
                "mean_abs_pixel_diff": round(float(np.mean(np.abs(a0 - aq))), 6),
                "max_abs_pixel_diff": round(float(np.max(np.abs(a0 - aq))), 6),
            }
            break

    # 3. Generate 8 pilot parents x 2 versions x 2 seeds = 32 real PNGs
    gen_records: List[Dict[str, Any]] = []
    for pe in pilot_entries:
        u = int(pe["unit_u"])
        seeds = gen_unit_seeds("gen_pilot", u, 2)
        v_alt = "Vperm" if pe["variants"].get("Vperm") else ("Vdesc" if pe["variants"].get("Vdesc") else "Vbrand")
        for vk in ("V0", v_alt):
            ptxt = pe["variants"].get(vk)
            if not ptxt:
                continue
            imgs, xh, ms = generate_paired_images_batch(pipe, ptxt, seeds, device, batch_size=2)
            for s_idx, (im, seed, h_x) in enumerate(zip(imgs, seeds, xh)):
                fname = f"pilot_{model}_u{u:03d}_{vk}_s{seed}.png"
                fpath = pilot_dir / fname
                im.save(fpath, format="PNG")
                gen_records.append({
                    "model": model, "unit_u": u, "anon_id": pe["anon_id"], "variant": vk,
                    "seed": seed, "xT_hash": h_x, "png_path": str(fpath.relative_to(out_dir)),
                    "png_sha256": sha256_file(fpath), "resolution": f"{im.width}x{im.height}",
                    "ref_id": pe["ref_id"], "ref_grade": pe["ref_grade"],
                    "ms_per_img": round(ms / len(seeds), 2),
                })

    # 4. Evaluate SSCD on pilot images + sanity check (self, resize, crop, same-family, cross-family)
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    tf = build_sscd_transform("membench")
    ref_npz = np.load(out_dir / "features" / "ref_sscd_embeddings.npz", allow_pickle=False)
    ref_id_to_vec = {str(rid): ref_npz["embeddings"][i] for i, rid in enumerate(ref_npz["ref_ids"])}

    # SSCD sanity check on first R-A reference
    sanity = {}
    first_ref_id = next((pe["ref_id"] for pe in pilot_entries if pe["ref_id"]), None)
    if first_ref_id:
        ref_im = Image.open(out_dir / "references" / ref_reg["refs"][first_ref_id]["png_file"]).convert("RGB")
        w, h = ref_im.size
        crop_im = ref_im.crop((int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h)))
        rsz_im = ref_im.resize((192, 192), Image.Resampling.BILINEAR)
        x_s = torch.stack([tf(ref_im), tf(rsz_im), tf(crop_im)]).to(device=device, dtype=torch.float32)
        f_s = F.normalize(sscd(x_s).float(), dim=1, p=2).cpu().numpy()
        h5 = ref_reg["distractors"][first_ref_id]["hard_5"]
        e5 = ref_reg["distractors"][first_ref_id]["easy_5"]
        sanity = {
            "ref_id": first_ref_id,
            "self_sim": round(float(f_s[0] @ f_s[0]), 4),
            "resize192_sim": round(float(f_s[0] @ f_s[1]), 4),
            "crop80_sim": round(float(f_s[0] @ f_s[2]), 4),
            "hard_max_sim": round(float(max(f_s[0] @ ref_id_to_vec[r] for r in h5)), 4) if h5 else None,
            "easy_max_sim": round(float(max(f_s[0] @ ref_id_to_vec[r] for r in e5)), 4) if e5 else None,
        }

    # Score pilot images
    for rec in gen_records:
        im = Image.open(out_dir / rec["png_path"]).convert("RGB")
        fv = F.normalize(sscd(tf(im).unsqueeze(0).to(device=device, dtype=torch.float32)).float(), dim=1, p=2).cpu().numpy()[0]
        rid = rec["ref_id"]
        if rid and rid in ref_id_to_vec:
            s_t = float(fv @ ref_id_to_vec[rid])
            h5 = ref_reg["distractors"][rid]["hard_5"]
            s_h = float(max(fv @ ref_id_to_vec[r] for r in h5)) if h5 else 0.0
            rec["s_target"] = round(s_t, 5)
            rec["s_hard"] = round(s_h, 5)
            rec["margin"] = round(s_t - s_h, 5)
        else:
            rec["s_target"], rec["s_hard"], rec["margin"] = "", "", ""

    del sscd
    gc.collect()
    torch.cuda.empty_cache()

    v0_m = [r["margin"] for r in gen_records if r["variant"] == "V0" and r["margin"] != ""]
    vp_m = [r["margin"] for r in gen_records if r["variant"] == "Vperm" and r["margin"] != ""]
    summary = {
        "utc": utc_now_iso(),
        "model": model,
        "native_res": native_res,
        "n_pilot_images": len(gen_records),
        "throughput": tp_bench,
        "veq_parity": veq_diff,
        "sscd_sanity": sanity,
        "pilot_v0_mean_margin": round(float(np.mean(v0_m)), 4) if v0_m else None,
        "pilot_vperm_mean_margin": round(float(np.mean(vp_m)), 4) if vp_m else None,
        "records": gen_records,
    }
    atomic_write_json(summary_p, summary)
    atomic_write_csv(out_dir / "tables" / f"s_pilot_{model}_images.csv", list(gen_records[0].keys()), gen_records)
    return summary


# ---- Stage II Main Paired Image Generation (640000) ----

def run_main_image_generation(
    pipe,
    model: str,
    panel_cfg: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    n_seeds: int = 6,
    batch_size: int = 6,
    variants_order: Sequence[str] = ("V0", "Vperm", "Vdrop", "Vbrand", "Vdesc"),
    deadline_ts: float = 1e18,
    hb=None,
) -> List[Dict[str, Any]]:
    """Generate main paired RGB PNGs in priority order (V0 & Vperm first across all parents, then Vdrop/Vbrand/Vdesc, plus B2 controls).
    Fully resumable: skips already-verified PNGs!"""
    img_dir = out_dir / "images" / "main" / model
    img_dir.mkdir(parents=True, exist_ok=True)
    ledger_p = out_dir / "manifests" / f"i_main_images_{model}.jsonl"

    # Load already-completed image keys for exact resume
    done_keys: Set[Tuple[int, str, int]] = set()
    existing_recs: List[Dict[str, Any]] = []
    if ledger_p.exists():
        with open(ledger_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = strict_load_json_str(ln)
                    p_chk = out_dir / rec["png_path"]
                    if p_chk.exists():
                        done_keys.add((int(rec["unit_u"]), str(rec["variant"]), int(rec["seed"])))
                        existing_recs.append(rec)

    main_entries = panel_cfg["main"]
    # Order: V0 + Vperm across all parents FIRST (priority 03!), then Vdrop, Vbrand, Vdesc!
    for vk in variants_order:
        for pe in main_entries:
            if time.time() > deadline_ts:
                return existing_recs
            ptxt = pe["variants"].get(vk)
            if not ptxt:
                continue
            u = int(pe["unit_u"])
            seeds = gen_unit_seeds("gen_main", u, n_seeds)
            missing_seeds = [s for s in seeds if (u, vk, s) not in done_keys]
            if not missing_seeds:
                continue
            if hb:
                hb.beat("stage2_gen", f"{model} main {vk} u{u:03d}/{len(main_entries)}")
            imgs, xh, ms = generate_paired_images_batch(pipe, ptxt, missing_seeds, device, batch_size=min(batch_size, len(missing_seeds)))
            for im, s, h_x in zip(imgs, missing_seeds, xh):
                fname = f"main_{model}_u{u:03d}_{vk}_s{s}.png"
                fpath = img_dir / fname
                im.save(fpath, format="PNG")
                rec = {
                    "utc": utc_now_iso(), "panel": "main", "model": model,
                    "unit_u": u, "anon_id": pe["anon_id"], "visual_cluster_id": pe["visual_cluster_id"],
                    "coarse_group": pe["coarse_group"], "brand": pe["brand"],
                    "variant": vk, "seed": s, "xT_hash": h_x,
                    "png_path": str(fpath.relative_to(out_dir)),
                    "png_sha256": sha256_file(fpath),
                    "resolution": f"{im.width}x{im.height}",
                    "ref_id": pe["ref_id"], "ref_grade": pe["ref_grade"],
                    "ms_per_img": round(ms / len(missing_seeds), 2),
                }
                append_jsonl(ledger_p, rec)
                done_keys.add((u, vk, s))
                existing_recs.append(rec)

    # Also generate 16 B2 natural matched controls x 4 seeds = 64 images/model
    for b2 in panel_cfg.get("b2_gen", []):
        if time.time() > deadline_ts:
            break
        u = int(b2["unit_u"])
        seeds = gen_unit_seeds("gen_main", u, 4)
        missing_seeds = [s for s in seeds if (u, "B2_match", s) not in done_keys]
        if not missing_seeds:
            continue
        if hb:
            hb.beat("stage2_gen", f"{model} B2_match u{u:03d}")
        imgs, xh, ms = generate_paired_images_batch(pipe, b2["prompt"], missing_seeds, device, batch_size=min(batch_size, len(missing_seeds)))
        for im, s, h_x in zip(imgs, missing_seeds, xh):
            fname = f"b2_{model}_u{u:03d}_s{s}.png"
            fpath = img_dir / fname
            im.save(fpath, format="PNG")
            rec = {
                "utc": utc_now_iso(), "panel": "b2_match", "model": model,
                "unit_u": u, "anon_id": b2["match_anon_id"], "pos_anon_id": b2["pos_anon_id"],
                "visual_cluster_id": f"b2_{b2['match_anon_id']}", "coarse_group": "b2_natural_match", "brand": "amazon_b2",
                "variant": "B2_match", "seed": s, "xT_hash": h_x,
                "png_path": str(fpath.relative_to(out_dir)),
                "png_sha256": sha256_file(fpath),
                "resolution": f"{im.width}x{im.height}",
                "ref_id": None, "ref_grade": "U_unlabeled",
                "ms_per_img": round(ms / len(missing_seeds), 2),
            }
            append_jsonl(ledger_p, rec)
            done_keys.add((u, "B2_match", s))
            existing_recs.append(rec)

    return existing_recs


# ---- Stage III Bidirectional Vswap Generation (640000 pair units u=200..299) ----

def run_vswap_generation(
    pipe,
    model: str,
    swap_pairs: Sequence[Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    n_seeds: int = 4,
    batch_size: int = 4,
    deadline_ts: float = 1e18,
    hb=None,
) -> List[Dict[str, Any]]:
    """Generate paired g_A, g_B, g_A', g_B' under IDENTICAL pair-level seeds (4 seeds/pair)."""
    img_dir = out_dir / "images" / "vswap" / model
    img_dir.mkdir(parents=True, exist_ok=True)
    ledger_p = out_dir / "manifests" / f"x_vswap_images_{model}.jsonl"

    done_keys: Set[Tuple[int, str, int]] = set()
    recs: List[Dict[str, Any]] = []
    if ledger_p.exists():
        with open(ledger_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = strict_load_json_str(ln)
                    if (out_dir / r["png_path"]).exists():
                        done_keys.add((int(r["pair_idx"]), str(r["role"]), int(r["seed"])))
                        recs.append(r)

    for sp in swap_pairs:
        if time.time() > deadline_ts:
            break
        pidx = int(sp["pair_idx"])
        u = int(sp["unit_u"])
        seeds = gen_unit_seeds("gen_main", u, n_seeds)
        for role, ptxt in (("A_V0", sp["A_V0"]), ("B_V0", sp["B_V0"]), ("A_prime", sp["A_prime"]), ("B_prime", sp["B_prime"])):
            miss = [s for s in seeds if (pidx, role, s) not in done_keys]
            if not miss:
                continue
            if hb:
                hb.beat("stage3_vswap", f"{model} swap pair {pidx:02d}/{len(swap_pairs)} {role}")
            imgs, xh, ms = generate_paired_images_batch(pipe, ptxt, miss, device, batch_size=min(batch_size, len(miss)))
            for im, s, h_x in zip(imgs, miss, xh):
                fname = f"swap_{model}_p{pidx:02d}_{role}_s{s}.png"
                fpath = img_dir / fname
                im.save(fpath, format="PNG")
                r = {
                    "utc": utc_now_iso(), "model": model, "pair_idx": pidx, "unit_u": u,
                    "brand": sp["brand"], "role": role, "seed": s, "xT_hash": h_x,
                    "A_anon_id": sp["A_anon_id"], "B_anon_id": sp["B_anon_id"],
                    "A_ref_id": sp["A_ref_id"], "B_ref_id": sp["B_ref_id"],
                    "png_path": str(fpath.relative_to(out_dir)), "png_sha256": sha256_file(fpath),
                    "ms_per_img": round(ms / len(miss), 2),
                }
                append_jsonl(ledger_p, r)
                done_keys.add((pidx, role, s))
                recs.append(r)
    return recs


def strict_load_json_str(line: str) -> Any:
    import json
    return json.loads(line)


# ---- Image Evaluation: SSCD membench + center224 + 5-region local SSCD + CLIP ----

def _crop_5_regions(im: Image.Image) -> List[Image.Image]:
    """Fixed 5-region crops: full, center-70%, TL, TR, BL, BR (6 total including full)."""
    w, h = im.size
    cx0, cy0, cx1, cy1 = int(0.15 * w), int(0.15 * h), int(0.85 * w), int(0.85 * h)
    mw, mh = w // 2, h // 2
    return [
        im,
        im.crop((cx0, cy0, cx1, cy1)),
        im.crop((0, 0, mw, mh)),
        im.crop((mw, 0, w, mh)),
        im.crop((0, mh, mw, h)),
        im.crop((mw, mh, w, h)),
    ]


@torch.no_grad()
def evaluate_all_generated_images(
    model: str,
    out_dir: Path,
    ref_reg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Compute SSCD (membench 288x288 + center224 + center70% local) for all main, B2, and Vswap images."""
    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    tf_mb = build_sscd_transform("membench")
    tf_224 = build_sscd_transform("center224")

    # Precompute membench, center224, and center70% embeddings for all references
    ref_npz = np.load(out_dir / "features" / "ref_sscd_embeddings.npz", allow_pickle=False)
    ref_ids = [str(x) for x in ref_npz["ref_ids"]]
    ref_mb = {rid: ref_npz["embeddings"][i].astype(np.float64) for i, rid in enumerate(ref_ids)}

    ref_224: Dict[str, np.ndarray] = {}
    ref_c70: Dict[str, np.ndarray] = {}
    bs = 32
    for i in range(0, len(ref_ids), bs):
        chunk = ref_ids[i : i + bs]
        ims = [Image.open(out_dir / "references" / ref_reg["refs"][rid]["png_file"]).convert("RGB") for rid in chunk]
        x224 = torch.stack([tf_224(im) for im in ims]).to(device=device, dtype=torch.float32)
        xc70 = torch.stack([tf_mb(_crop_5_regions(im)[1]) for im in ims]).to(device=device, dtype=torch.float32)
        f224 = F.normalize(sscd(x224).float(), dim=1, p=2).cpu().numpy()
        fc70 = F.normalize(sscd(xc70).float(), dim=1, p=2).cpu().numpy()
        for j, rid in enumerate(chunk):
            ref_224[rid] = f224[j].astype(np.float64)
            ref_c70[rid] = fc70[j].astype(np.float64)

    # Helper to batch-embed generated PNGs
    def _embed_paths(paths: Sequence[Path]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        e_mb, e_224, e_c70 = [], [], []
        for i in range(0, len(paths), bs):
            ims = [Image.open(p).convert("RGB") for p in paths[i : i + bs]]
            xm = torch.stack([tf_mb(im) for im in ims]).to(device=device, dtype=torch.float32)
            x2 = torch.stack([tf_224(im) for im in ims]).to(device=device, dtype=torch.float32)
            xc = torch.stack([tf_mb(_crop_5_regions(im)[1]) for im in ims]).to(device=device, dtype=torch.float32)
            e_mb.append(F.normalize(sscd(xm).float(), dim=1, p=2).cpu().numpy())
            e_224.append(F.normalize(sscd(x2).float(), dim=1, p=2).cpu().numpy())
            e_c70.append(F.normalize(sscd(xc).float(), dim=1, p=2).cpu().numpy())
        if not e_mb:
            z = np.zeros((0, 512), dtype=np.float32)
            return z, z, z
        return np.concatenate(e_mb, 0), np.concatenate(e_224, 0), np.concatenate(e_c70, 0)

    # 1. Evaluate Main & B2 images
    main_ledger = out_dir / "manifests" / f"i_main_images_{model}.jsonl"
    main_rows: List[Dict[str, Any]] = []
    if main_ledger.exists():
        recs = [strict_load_json_str(ln) for ln in main_ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
        paths = [out_dir / r["png_path"] for r in recs]
        emb_mb, emb_224, emb_c70 = _embed_paths(paths)
        # Map (unit_u, variant, seed) -> emb_mb for S_pair(V0, Vvar) & S_repeat
        vec_map = {(int(r["unit_u"]), str(r["variant"]), int(r["seed"])): emb_mb[i].astype(np.float64) for i, r in enumerate(recs)}

        for i, r in enumerate(recs):
            v_mb = emb_mb[i].astype(np.float64)
            v_224 = emb_224[i].astype(np.float64)
            v_c70 = emb_c70[i].astype(np.float64)
            rid = r.get("ref_id")
            u, vk, sd = int(r["unit_u"]), str(r["variant"]), int(r["seed"])

            s_t = s_h = s_h_mean = s_e = margin = rank_t = top1_t = s_t_224 = m_224 = m_c70 = ""
            if rid and rid in ref_mb:
                h5 = ref_reg["distractors"][rid]["hard_5"]
                e5 = ref_reg["distractors"][rid]["easy_5"]
                st = float(v_mb @ ref_mb[rid])
                hs = [float(v_mb @ ref_mb[hr]) for hr in h5]
                es = [float(v_mb @ ref_mb[er]) for er in e5]
                sh_max = max(hs) if hs else 0.0
                rk, t1 = rank_with_tie_split(st, hs)
                s_t = round(st, 6)
                s_h = round(sh_max, 6)
                s_h_mean = round(float(np.mean(hs)), 6) if hs else 0.0
                s_e = round(max(es), 6) if es else 0.0
                margin = round(st - sh_max, 6)
                rank_t = round(rk, 3)
                top1_t = round(t1, 4)

                # center224 & center70% local margin sensitivity
                st2 = float(v_224 @ ref_224[rid])
                sh2 = max(float(v_224 @ ref_224[hr]) for hr in h5) if h5 else 0.0
                s_t_224 = round(st2, 6)
                m_224 = round(st2 - sh2, 6)
                stc = float(v_c70 @ ref_c70[rid])
                shc = max(float(v_c70 @ ref_c70[hr]) for hr in h5) if h5 else 0.0
                m_c70 = round(stc - shc, 6)

            s_pair = round(float(v_mb @ vec_map[(u, "V0", sd)]), 6) if (u, "V0", sd) in vec_map else ""
            # Cross-seed S_repeat within same (unit_u, variant)
            other_s = [vec_map[(u, vk, s2)] for (u2, vk2, s2) in vec_map if u2 == u and vk2 == vk and s2 != sd]
            s_rep = round(float(np.mean([v_mb @ ov for ov in other_s])), 6) if other_s else ""

            main_rows.append({
                "model": model, "panel": r["panel"], "unit_u": u, "anon_id": r["anon_id"],
                "visual_cluster_id": r["visual_cluster_id"], "coarse_group": r["coarse_group"], "brand": r["brand"],
                "variant": vk, "seed": sd, "ref_id": rid or "", "ref_grade": r["ref_grade"],
                "png_path": r["png_path"], "s_target": s_t, "s_hard": s_h, "s_hard_mean": s_h_mean,
                "s_easy": s_e, "margin": margin, "rank_t": rank_t, "top1_t": top1_t,
                "s_target_224": s_t_224, "margin_224": m_224, "margin_c70": m_c70,
                "s_pair_v0": s_pair, "s_repeat": s_rep,
            })

        atomic_write_csv(out_dir / "tables" / f"i_image_scores_{model}.csv", list(main_rows[0].keys()), main_rows)
        np.savez(out_dir / "features" / f"gen_main_sscd_{model}.npz", png_paths=np.array([r["png_path"] for r in recs], dtype="<U96"), embeddings=emb_mb)

    # 2. Evaluate Vswap images
    swap_ledger = out_dir / "manifests" / f"x_vswap_images_{model}.jsonl"
    swap_rows: List[Dict[str, Any]] = []
    if swap_ledger.exists():
        srecs = [strict_load_json_str(ln) for ln in swap_ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
        spaths = [out_dir / r["png_path"] for r in srecs]
        semb_mb, _, _ = _embed_paths(spaths)
        for i, r in enumerate(srecs):
            v = semb_mb[i].astype(np.float64)
            s_a = float(v @ ref_mb[r["A_ref_id"]]) if r["A_ref_id"] in ref_mb else 0.0
            s_b = float(v @ ref_mb[r["B_ref_id"]]) if r["B_ref_id"] in ref_mb else 0.0
            swap_rows.append({
                "model": model, "pair_idx": r["pair_idx"], "brand": r["brand"],
                "role": r["role"], "seed": r["seed"], "png_path": r["png_path"],
                "A_anon_id": r["A_anon_id"], "B_anon_id": r["B_anon_id"],
                "A_ref_id": r["A_ref_id"], "B_ref_id": r["B_ref_id"],
                "sim_A": round(s_a, 6), "sim_B": round(s_b, 6),
                "d_B_minus_A": round(s_b - s_a, 6),
            })
        if swap_rows:
            atomic_write_csv(out_dir / "tables" / f"x_vswap_scores_{model}.csv", list(swap_rows[0].keys()), swap_rows)

    del sscd
    gc.collect()
    torch.cuda.empty_cache()
    return {"n_main_scored": len(main_rows), "n_swap_scored": len(swap_rows)}


# ---- 8-Block Independent Detection Scoring (610000) for All Counterfactuals, B2 Matches & B3 Synthetic ----

@torch.no_grad()
def run_610000_detection_scoring(
    pipe,
    model: str,
    pred_type: str,
    t_map: Dict[int, torch.Tensor],
    panel_cfg: Dict[str, Any],
    b_match: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    n_blocks: int = 8,
    hb=None,
) -> Path:
    """Score all unique prompts across (main variants, Vswap, B2 matched controls, B3 synthetic, Q_pos, Q_neg)
    using 8 independent 4-col detection noise blocks (610000 + 100*b + j) + 12-dim text features."""
    feat_path = out_dir / "features" / f"det610000_{model}.npz"
    meta_path = out_dir / "features" / f"det610000_{model}.meta.json"
    if feat_path.exists() and meta_path.exists():
        return feat_path

    # Collect deduplicated prompt list with stable key -> index mapping
    prompt_list: List[str] = []
    prompt_to_idx: Dict[str, int] = {}

    def _add(p: Optional[str]) -> None:
        if p and p not in prompt_to_idx:
            prompt_to_idx[p] = len(prompt_list)
            prompt_list.append(p)

    for pe in panel_cfg["main"]:
        for vk in ("V0", "Vperm", "Vdrop", "Vmask", "Vbrand", "Vdesc"):
            _add(pe["variants"].get(vk))
    for sp in panel_cfg["swap_pairs"]:
        for k in ("A_V0", "B_V0", "A_prime", "B_prime"):
            _add(sp[k])
    for mrec in b_match["models"][model]["b2_matches"]:
        _add(mrec["match_prompt"])
    for b3 in b_match["models"][model]["b3_synthetic"]:
        _add(b3["base_prompt"])
        _add(b3["injected_prompt"])
    # Also include all Q_pos & Q_neg so W_old vs W_match uses IDENTICAL 610000 noise blocks!
    mem_all = load_prompts(PROMPTS_DIR / ("sd2_mem.txt" if model == "sd20" else "sd1_mem.txt"))
    nmem_all = load_prompts(PROMPTS_DIR / ("sd2_nmem.txt" if model == "sd20" else "sd1_nmem.txt"))
    for p in mem_all:
        _add(p)
    for p in nmem_all:
        _add(p)

    # Encode all unique prompts ONCE and extract 12-dim text features
    empty_emb, empty_eos = get_empty_prompt_reference(pipe, device)
    n_p = len(prompt_list)
    conds: List[torch.Tensor] = []
    X_feat = np.empty((n_p, 12), dtype=np.float64)
    for i, p in enumerate(prompt_list):
        c1, f12, _ = encode_and_extract_single_prompt(pipe, p, empty_emb, empty_eos, device)
        conds.append(c1)
        X_feat[i] = f12

    # Run 8 independent detection blocks (each 4 high cols + 1 low col at t=981/1)
    t981, t1 = t_map[981], t_map[1]
    N_all = np.empty((n_blocks, n_p, 4), dtype=np.float32)
    C_all = np.empty((n_blocks, n_p, 1), dtype=np.float32)
    block_hashes = []
    for b in range(n_blocks):
        if hb:
            hb.beat("stage2_det", f"610000 detection {model} b{b:02d}/{n_blocks} ({n_p} prompts)")
        seeds = detect_block_seeds("detect", b, 4)
        cols = [sample_initial_latents(pipe, num_images=1, seed=s, device=device) for s in seeds]
        xT = torch.cat(cols, dim=0)
        block_hashes.append(tensor_col_hashes_np(xT.detach().cpu().float().numpy()))
        for i in range(n_p):
            out_h = probe_single_timestep(
                pipe.unet, pipe.scheduler, xT, empty_emb.repeat(4, 1, 1), conds[i].repeat(4, 1, 1),
                t981, prediction_type=pred_type, mode="x,c|x", normalization="none", score_mode="exact",
            )
            N_all[b, i] = out_h.per_sample_norm.float().cpu().numpy()
            out_l = probe_single_timestep(
                pipe.unet, pipe.scheduler, xT[:1], empty_emb, conds[i],
                t1, prediction_type=pred_type, mode="x,c|x", normalization="none", score_mode="exact",
            )
            C_all[b, i, 0] = float(out_l.per_sample_cosine.float().cpu().numpy()[0])

    prompt_hashes = [sha256_text(p) for p in prompt_list]
    np.savez(
        feat_path,
        N_all=N_all,
        C_all=C_all,
        X_feat=X_feat,
        prompt_sha256=np.array(prompt_hashes, dtype="<U64"),
    )
    atomic_write_json(meta_path, {
        "utc": utc_now_iso(), "model": model, "n_prompts": n_p, "n_blocks": n_blocks,
        "block_xT_hashes": block_hashes, "npz_sha256": sha256_file(feat_path),
    })
    return feat_path
