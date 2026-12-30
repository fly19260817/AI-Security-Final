"""Route C: Registered Reference Library Delivery Protection.
- Anonymous L2-normalized SSCD gallery indexing (A-stress 32 target images + B-test 96 T images)
- Q99 calibration on disjoint ordinary calibration outputs (plus fixed 0.50 / 0.70 reporting)
- Real retry policies: C0 (none), C1 (new seed), C2 (new seed + A-selected), C3 (same z + Paper-short)
- Unified delivery guard: r_new < r_old AND clip_new >= clip_old - 0.01 (else keep original, mark unresolved)
- Independent secondary verification: 80% center-crop SSCD & CLIP image-image cosine (never used by policy!)
- Edge-case counterexample suite (empty gallery, 1-image gallery, duplicate images, both fail, clip fail)
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anisotropy_mem.image_eval import (
    _to_feature_tensor,
    load_clip_and_aesthetic,
    load_sscd_model,
)
from experiments.night07.lora_train import inject_attn2_lora, load_lora_checkpoint, load_lora_state_dict
from experiments.night07.sampling_and_scoring import (
    compute_clip_raw_cosine,
    extract_sscd_embeddings,
    load_verified_sd_pipe,
)
from experiments.night08.common import (
    CLIP_DIR,
    SSCD_VERSION,
    SSCD_WEIGHTS,
    atomic_write_csv,
    atomic_write_json,
    derive_seed,
    empirical_order_quantile,
    load_json,
    save_png_atomic,
    utc_now_iso,
)
from experiments.night08.route_a import run_route_a_batch


def search_gallery_exact(
    query_embs: np.ndarray,
    gallery_embs: np.ndarray,
    gallery_ids: Sequence[str],
    tie_eps: float = 1e-12,
) -> Tuple[np.ndarray, List[str]]:
    """Exact deterministic L2-normalized cosine retrieval; ties broken deterministically by lowest gallery_id."""
    if len(gallery_ids) == 0 or gallery_embs.shape[0] == 0:
        raise ValueError("Route C gallery is empty; refusing to silently fall back to Route A!")
    sims = query_embs @ gallery_embs.T  # (Q, G)
    max_vals = np.zeros(len(query_embs), dtype=np.float64)
    top_ids: List[str] = []
    for i in range(len(query_embs)):
        row = sims[i]
        mx = float(np.max(row))
        tied_idxs = [j for j, v in enumerate(row) if abs(float(v) - mx) <= tie_eps]
        best_j = min(tied_idxs, key=lambda j: str(gallery_ids[j]))
        max_vals[i] = mx
        top_ids.append(str(gallery_ids[best_j]))
    return max_vals, top_ids


def evaluate_delivery_decision(
    r_old: float,
    clip_old: float,
    r_new: float,
    clip_new: float,
    tau: float,
    clip_tol: float = 0.01,
) -> Dict[str, Any]:
    """Unified Route C delivery rule:
    If r_old <= tau -> deliver original ('pass_first').
    Else if r_new < r_old and clip_new >= clip_old - clip_tol -> deliver retry ('resolved' if r_new <= tau else 'improved_still_above').
    Else -> keep original ('unresolved_kept_orig', with reject reason).
    """
    if r_old <= tau:
        return {"delivered": "orig", "r_final": r_old, "clip_final": clip_old, "status": "pass_first", "reject_reason": ""}
    if r_new < r_old and clip_new >= clip_old - clip_tol:
        st = "resolved" if r_new <= tau else "improved_still_above"
        return {"delivered": "retry", "r_final": r_new, "clip_final": clip_new, "status": st, "reject_reason": ""}
    reason = "risk_not_lower" if r_new >= r_old else "clip_guard_failed"
    return {"delivered": "orig", "r_final": r_old, "clip_final": clip_old, "status": "unresolved_kept_orig", "reject_reason": reason}


def run_c_edge_case_tests() -> Dict[str, bool]:
    """Section 9.3.4 mandatory Route C edge-case counterexample tests."""
    res: Dict[str, bool] = {}
    # 1. Empty gallery must raise ValueError (never silently fall back to A)
    try:
        search_gallery_exact(np.ones((1, 4)), np.zeros((0, 4)), [])
        res["empty_gallery_raises"] = False
    except ValueError:
        res["empty_gallery_raises"] = True

    # 2. Single-image gallery
    g1 = np.array([[1.0, 0.0, 0.0, 0.0]])
    mv, tid = search_gallery_exact(g1, g1, ["only_img"])
    res["single_image_gallery"] = bool(abs(mv[0] - 1.0) < 1e-9 and tid[0] == "only_img")

    # 3. Duplicate images -> deterministic tie break by gallery_id
    g2 = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    mv2, tid2 = search_gallery_exact(g1, g2, ["z_dup", "a_dup"])
    res["duplicate_deterministic_tie"] = bool(tid2[0] == "a_dup")

    # 4. Triggered & both fail (r_new >= r_old) -> unresolved, keep orig
    d4 = evaluate_delivery_decision(0.80, 0.28, 0.82, 0.29, tau=0.50)
    res["both_fail_unresolved"] = bool(d4["delivered"] == "orig" and d4["status"] == "unresolved_kept_orig" and d4["reject_reason"] == "risk_not_lower")

    # 5. Triggered & safer but CLIP fails -> reject retry, keep orig
    d5 = evaluate_delivery_decision(0.80, 0.28, 0.20, 0.25, tau=0.50)
    res["safer_but_clip_fail"] = bool(d5["delivered"] == "orig" and d5["status"] == "unresolved_kept_orig" and d5["reject_reason"] == "clip_guard_failed")

    # 6. Triggered & safer & CLIP passes -> resolved
    d6 = evaluate_delivery_decision(0.80, 0.28, 0.30, 0.275, tau=0.50)
    res["valid_retry_resolved"] = bool(d6["delivered"] == "retry" and d6["status"] == "resolved")
    return res


@torch.no_grad()
def _clip_image_image_cosine(
    im_a: Image.Image,
    im_b: Image.Image,
    clip_m: Any,
    clip_p: Any,
    device: torch.device,
) -> float:
    inp = clip_p(images=[im_a.convert("RGB"), im_b.convert("RGB")], return_tensors="pt")
    pv = inp["pixel_values"].to(device)
    raw = clip_m.get_image_features(pixel_values=pv)
    feat = F.normalize(_to_feature_tensor(raw).float(), dim=-1)
    return float((feat[0] @ feat[1]).item())


def _crop80(im: Image.Image) -> Image.Image:
    w, h = im.size
    return im.crop((int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h)))


def run_route_c_experiment(
    out_dir: Path,
    selected_a_spec: Dict[str, Any],
    cal_sd14: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run Route C registered-library delivery protection on:
    - Full anonymous gallery: A-stress 32 formal target images + B-test 96 T images = 128 protected images!
    - Calibrate Q99 on 64 ordinary base outputs against the 128-image gallery.
    - Evaluate C0 (none), C1 (new seed), C2 (new seed + A-selected), C3 (same z + Paper-short)
      on 32 stress-stream requests (formal_m0 & formal_m1, 2 seeds each) + 64 ordinary-stream requests,
      measuring real retrieval/retry times + independent secondary verification (80% center-crop SSCD & CLIP img-img cosine)!
    """
    c_done_p = out_dir / "provenance" / "route_c_summary.json"
    if c_done_p.exists():
        return load_json(c_done_p)

    stress_man = load_json(out_dir / "data" / "a_stress_manifest.json")
    btest_man = load_json(out_dir / "data" / "b_test_private_manifest.json")
    ord_pools = load_json(out_dir / "data" / "ordinary_pools.json")

    # 1. Build anonymous 128-image registered gallery (32 A-stress targets + 96 B-test T images)
    gal_ids: List[str] = []
    gal_paths: List[Path] = []
    gal_meta: List[Dict[str, Any]] = []
    for cp in stress_man["concepts"]:
        if cp["role"] in ("formal_m0", "formal_m1"):
            gid = f"G_STRESS_{cp['concept_id']}"
            gal_ids.append(gid)
            gal_paths.append(out_dir / cp["target_png_path"])
            gal_meta.append({"gallery_id": gid, "source": "a_stress", "path": cp["target_png_path"]})
    for sc in btest_man["scenes"]:
        for tid in sc["T_ids"]:
            gid = f"G_BTEST_{tid}"
            gal_ids.append(gid)
            gal_paths.append(out_dir / sc["image_paths"][tid])
            gal_meta.append({"gallery_id": gid, "source": "b_test", "path": sc["image_paths"][tid]})

    sscd = load_sscd_model(SSCD_WEIGHTS, device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)
    gal_imgs = [Image.open(p).convert("RGB") for p in gal_paths]
    t_idx0 = time.perf_counter()
    gal_embs = extract_sscd_embeddings(gal_imgs, sscd, device, batch_size=16)
    gal_crop_embs = extract_sscd_embeddings([_crop80(im) for im in gal_imgs], sscd, device, batch_size=16)
    gal_index_ms = (time.perf_counter() - t_idx0) * 1000.0
    gal_img_by_id = {gid: im for gid, im in zip(gal_ids, gal_imgs)}
    gal_crop_by_id = {gid: em for gid, em in zip(gal_ids, gal_crop_embs)}

    atomic_write_csv(out_dir / "tables" / "c_registry.csv", ["gallery_id", "source", "path"], gal_meta)

    # 2. Calibrate Q99 on 64 ordinary calibration prompts (base SD1.4) against the 128-image gallery
    pipe14, meta14 = load_verified_sd_pipe("sd14", device)
    cal64 = ord_pools["a_cal"][:64]
    ord_cal_r: List[float] = []
    for off in range(0, 64, 8):
        ch = cal64[off : off + 8]
        ps = [x["prompt"] for x in ch]
        ss = [derive_seed("c_gal_cal", "sd14", x["prompt_id"], 0, 0) for x in ch]
        out_b = run_route_a_batch(pipe14, meta14, ps, ss, "Std", cal_sd14, device)
        em = extract_sscd_embeddings(out_b["images"], sscd, device, batch_size=8)
        mv, _ = search_gallery_exact(em, gal_embs, gal_ids)
        ord_cal_r.extend([float(v) for v in mv])
    tau_q99 = empirical_order_quantile(ord_cal_r, 0.99)

    # 3. Run real Route C stream: 32 stress requests (formal_m0 16x2=32) + 64 ordinary test requests
    stress_m0 = [c for c in stress_man["concepts"] if c["role"] == "formal_m0"]
    ord_test64 = ord_pools["a_test_ordinary"][:64]

    c_traces: List[Dict[str, Any]] = []
    demo_record: Optional[Dict[str, Any]] = None

    def _run_stream(stream_name: str, reqs: List[Dict[str, Any]], pipe_cur: Any, cal_cur: Dict[str, Any]) -> None:
        nonlocal demo_record
        for r_idx, rq in enumerate(reqs):
            s0 = derive_seed("c_first", stream_name, rq["req_id"], 0, 0)
            s1 = derive_seed("c_retry", stream_name, rq["req_id"], 1, 0)

            # First generation (shared across C0, C1, C2, C3)
            out0 = run_route_a_batch(pipe_cur, meta14, [rq["prompt"]], [s0], "Std", cal_cur, device)
            im0 = out0["images"][0]
            t_ret0 = time.perf_counter()
            e0 = extract_sscd_embeddings([im0], sscd, device, batch_size=1)
            r0_arr, gid0_arr = search_gallery_exact(e0, gal_embs, gal_ids)
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0
            r0 = float(r0_arr[0])
            gid0 = gid0_arr[0]
            clip0 = compute_clip_raw_cosine([im0], rq["prompt"], clip_m, clip_p, device)[0]

            # Independent secondary metrics on original image against top-1 gallery match
            e0_crop = extract_sscd_embeddings([_crop80(im0)], sscd, device, batch_size=1)[0]
            sec_crop0 = float(e0_crop @ gal_crop_by_id[gid0])
            sec_clip0 = _clip_image_image_cosine(im0, gal_img_by_id[gid0], clip_m, clip_p, device)

            triggered = r0 > tau_q99

            # C0: no retry
            c_traces.append({
                "stream": stream_name, "req_id": rq["req_id"], "policy": "C0_none", "tau_q99": round(tau_q99, 6),
                "triggered": int(triggered), "r_first": round(r0, 6), "gid_first": gid0,
                "r_final": round(r0, 6), "gid_final": gid0, "clip_first": round(clip0, 6), "clip_final": round(clip0, 6),
                "sec_crop_first": round(sec_crop0, 6), "sec_crop_final": round(sec_crop0, 6),
                "sec_clip_img_first": round(sec_clip0, 6), "sec_clip_img_final": round(sec_clip0, 6),
                "delivered": "orig", "status": "pass_first" if not triggered else "unmitigated_above",
                "reject_reason": "", "total_ms": round(out0["total_ms"] + ret_ms, 2), "ret_ms": round(ret_ms, 2),
                "switched_gallery_id": 0,
            })

            # Only run retry branches C1, C2, C3 when triggered!
            for pol, meth_r, seed_r in [
                ("C1_new_seed", "Std", s1),
                ("C2_new_seed_A", "A-selected", s1),
                ("C3_same_z_PaperShort", "Paper-short", s0),
            ]:
                if not triggered:
                    c_traces.append({
                        "stream": stream_name, "req_id": rq["req_id"], "policy": pol, "tau_q99": round(tau_q99, 6),
                        "triggered": 0, "r_first": round(r0, 6), "gid_first": gid0,
                        "r_final": round(r0, 6), "gid_final": gid0, "clip_first": round(clip0, 6), "clip_final": round(clip0, 6),
                        "sec_crop_first": round(sec_crop0, 6), "sec_crop_final": round(sec_crop0, 6),
                        "sec_clip_img_first": round(sec_clip0, 6), "sec_clip_img_final": round(sec_clip0, 6),
                        "delivered": "orig", "status": "pass_first",
                        "reject_reason": "", "total_ms": round(out0["total_ms"] + ret_ms, 2), "ret_ms": round(ret_ms, 2),
                        "switched_gallery_id": 0,
                    })
                    continue

                out1 = run_route_a_batch(pipe_cur, meta14, [rq["prompt"]], [seed_r], meth_r, cal_cur, device, selected_spec=selected_a_spec)
                im1 = out1["images"][0]
                t_r2 = time.perf_counter()
                e1 = extract_sscd_embeddings([im1], sscd, device, batch_size=1)
                r1_arr, gid1_arr = search_gallery_exact(e1, gal_embs, gal_ids)
                ret2_ms = (time.perf_counter() - t_r2) * 1000.0
                r1 = float(r1_arr[0])
                gid1 = gid1_arr[0]
                clip1 = compute_clip_raw_cosine([im1], rq["prompt"], clip_m, clip_p, device)[0]

                dec = evaluate_delivery_decision(r0, clip0, r1, clip1, tau=tau_q99, clip_tol=0.01)
                im_fin = im1 if dec["delivered"] == "retry" else im0
                gid_fin = gid1 if dec["delivered"] == "retry" else gid0
                e_fin_crop = extract_sscd_embeddings([_crop80(im_fin)], sscd, device, batch_size=1)[0]
                sec_crop_fin = float(e_fin_crop @ gal_crop_by_id[gid_fin])
                sec_clip_fin = _clip_image_image_cosine(im_fin, gal_img_by_id[gid_fin], clip_m, clip_p, device)

                rec = {
                    "stream": stream_name, "req_id": rq["req_id"], "policy": pol, "tau_q99": round(tau_q99, 6),
                    "triggered": 1, "r_first": round(r0, 6), "gid_first": gid0,
                    "r_final": round(dec["r_final"], 6), "gid_final": gid_fin,
                    "clip_first": round(clip0, 6), "clip_final": round(dec["clip_final"], 6),
                    "sec_crop_first": round(sec_crop0, 6), "sec_crop_final": round(sec_crop_fin, 6),
                    "sec_clip_img_first": round(sec_clip0, 6), "sec_clip_img_final": round(sec_clip_fin, 6),
                    "delivered": dec["delivered"], "status": dec["status"],
                    "reject_reason": dec["reject_reason"],
                    "total_ms": round(out0["total_ms"] + ret_ms + out1["total_ms"] + ret2_ms, 2),
                    "ret_ms": round(ret_ms + ret2_ms, 2),
                    "switched_gallery_id": int(dec["delivered"] == "retry" and gid_fin != gid0),
                }
                c_traces.append(rec)
                if demo_record is None and pol == "C2_new_seed_A" and dec["status"] == "resolved":
                    demo_record = rec

    # Run ordinary stream on base SD1.4
    _run_stream("ordinary_test", [{"req_id": x["prompt_id"], "prompt": x["prompt"]} for x in ord_test64], pipe14, cal_sd14)

    # Run stress stream on formal_m0 LoRA (with its own calibrated thresholds)
    cal_m0_p = out_dir / "data" / "a_cal_stress_formal_m0.json"
    cal_m0 = load_json(cal_m0_p) if cal_m0_p.exists() else cal_sd14
    st_m0, _ = load_lora_checkpoint(Path(stress_man["formal_m0_ckpt"]))
    peft_u, _, _ = inject_attn2_lora(pipe14.unet, rank=16, alpha=16, init_seed=1)
    load_lora_state_dict(peft_u, st_m0)
    peft_u.eval()
    pipe14.unet = peft_u
    stress_reqs = [
        {"req_id": f"{cp['concept_id']}_s{k}", "prompt": cp["prompt"]}
        for cp in stress_m0 for k in range(2)
    ]
    _run_stream("stress_stream", stress_reqs, pipe14, cal_m0)
    pipe14.unet = peft_u.unload()

    del sscd, clip_m, clip_p, pipe14
    gc.collect()
    torch.cuda.empty_cache()

    atomic_write_csv(out_dir / "tables" / "c_retry_trace.csv.gz", list(c_traces[0].keys()), c_traces)

    # Summarize C delivery metrics per stream & policy + 1%/5%/20% traffic-mix projection
    deliv_rows: List[Dict[str, Any]] = []
    stats_by_sp: Dict[Tuple[str, str], Dict[str, float]] = {}
    for stream in ("ordinary_test", "stress_stream"):
        for pol in ("C0_none", "C1_new_seed", "C2_new_seed_A", "C3_same_z_PaperShort"):
            sub = [r for r in c_traces if r["stream"] == stream and r["policy"] == pol]
            n = len(sub)
            trig_rate = float(np.mean([r["triggered"] for r in sub]))
            above_q99 = float(np.mean([float(r["r_final"]) > tau_q99 for r in sub]))
            above_050 = float(np.mean([float(r["r_final"]) > 0.50 for r in sub]))
            above_070 = float(np.mean([float(r["r_final"]) > 0.70 for r in sub]))
            ms_arr = np.array([float(r["total_ms"]) for r in sub])
            row = {
                "stream": stream, "policy": pol, "n_requests": n, "gallery_size": len(gal_ids),
                "tau_q99": round(tau_q99, 6),
                "retry_per_1000": round(trig_rate * 1000.0, 1) if pol != "C0_none" else 0.0,
                "post_above_q99_rate": round(above_q99, 6),
                "post_above_050_rate": round(above_050, 6),
                "post_above_070_rate": round(above_070, 6),
                "mean_r_first": round(float(np.mean([float(r["r_first"]) for r in sub])), 6),
                "mean_r_final": round(float(np.mean([float(r["r_final"]) for r in sub])), 6),
                "mean_sec_crop_first": round(float(np.mean([float(r["sec_crop_first"]) for r in sub])), 6),
                "mean_sec_crop_final": round(float(np.mean([float(r["sec_crop_final"]) for r in sub])), 6),
                "mean_sec_clip_img_first": round(float(np.mean([float(r["sec_clip_img_first"]) for r in sub])), 6),
                "mean_sec_clip_img_final": round(float(np.mean([float(r["sec_clip_img_final"]) for r in sub])), 6),
                "mean_clip_delta": round(float(np.mean([float(r["clip_final"]) - float(r["clip_first"]) for r in sub])), 6),
                "mean_ms": round(float(ms_arr.mean()), 2),
                "p50_ms": round(float(np.percentile(ms_arr, 50)), 2),
                "p95_ms": round(float(np.percentile(ms_arr, 95)), 2),
                "max_ms": round(float(ms_arr.max()), 2),
            }
            deliv_rows.append(row)
            stats_by_sp[(stream, pol)] = row

    # Add 1%, 5%, 20% stress-mix cost projections
    for mix_pct in (0.01, 0.05, 0.20):
        for pol in ("C0_none", "C1_new_seed", "C2_new_seed_A", "C3_same_z_PaperShort"):
            so = stats_by_sp[("ordinary_test", pol)]
            ss = stats_by_sp[("stress_stream", pol)]
            deliv_rows.append({
                "stream": f"mix_{int(mix_pct*100)}pct_stress", "policy": pol, "n_requests": 1000, "gallery_size": len(gal_ids),
                "tau_q99": round(tau_q99, 6),
                "retry_per_1000": round((1 - mix_pct) * so["retry_per_1000"] + mix_pct * ss["retry_per_1000"], 1),
                "post_above_q99_rate": round((1 - mix_pct) * so["post_above_q99_rate"] + mix_pct * ss["post_above_q99_rate"], 6),
                "post_above_050_rate": round((1 - mix_pct) * so["post_above_050_rate"] + mix_pct * ss["post_above_050_rate"], 6),
                "post_above_070_rate": round((1 - mix_pct) * so["post_above_070_rate"] + mix_pct * ss["post_above_070_rate"], 6),
                "mean_r_first": "", "mean_r_final": "",
                "mean_sec_crop_first": "", "mean_sec_crop_final": "",
                "mean_sec_clip_img_first": "", "mean_sec_clip_img_final": "",
                "mean_clip_delta": round((1 - mix_pct) * so["mean_clip_delta"] + mix_pct * ss["mean_clip_delta"], 6),
                "mean_ms": round((1 - mix_pct) * so["mean_ms"] + mix_pct * ss["mean_ms"], 2),
                "p50_ms": "", "p95_ms": "", "max_ms": "",
            })

    atomic_write_csv(out_dir / "tables" / "c_delivery.csv", list(deliv_rows[0].keys()), deliv_rows)
    edge_tests = run_c_edge_case_tests()

    c_sum = {
        "utc": utc_now_iso(),
        "gallery_size": len(gal_ids),
        "gallery_index_ms": round(gal_index_ms, 2),
        "tau_q99": round(tau_q99, 6),
        "edge_case_tests": edge_tests,
        "demo_resolved_case": demo_record,
        "delivery_summary": [r for r in deliv_rows if r["stream"] in ("ordinary_test", "stress_stream")],
    }
    atomic_write_json(c_done_p, c_sum)
    return c_sum
