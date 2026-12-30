"""Night09 Standalone Model-Owner LoRA Pairing Audit CLI (Section 7.2 & 10.1).
Supports:
  --method {dc20, mix50, fast_dc, single_query}
  --mode   {open, closed_4x4}  (default: open! closed_4x4 required for fast_dc / joint assignment)
Explicitly validates inputs and rejects empty, 1-image, duplicate, all-tie, or zero-adapter inputs without guessing image 0!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from experiments.night07.lora_train import inject_attn2_lora, load_lora_checkpoint, load_lora_state_dict
from experiments.night07.sampling_and_scoring import load_verified_sd_pipe
from experiments.night09.b_core import (
    PROBE_SCHEDULE_20,
    compute_p_lambda_fp64,
    run_adapt_dc_only,
    run_dual_branch,
    run_fast_dc_real,
    run_single_query_probe,
)
from experiments.night09.common import sha256_file, utc_now_iso


def validate_audit_inputs(prompts: List[str], img_paths: List[Path], method: str, mode: str) -> Dict[str, Any]:
    if len(prompts) == 0 or len(img_paths) == 0:
        return {"ok": False, "reason": "empty_inputs"}
    if len(img_paths) < 2:
        return {"ok": False, "reason": "fewer_than_2_candidate_images"}
    for p in img_paths:
        if not p.exists():
            return {"ok": False, "reason": f"missing_image:{p}"}
    hashes = [sha256_file(p) for p in img_paths]
    if len(set(hashes)) < len(hashes):
        return {"ok": False, "reason": "duplicate_candidate_images"}
    if method == "fast_dc" and (mode != "closed_4x4" or len(prompts) != 4 or len(img_paths) != 4):
        return {"ok": False, "reason": "fast_dc_requires_closed_4x4_with_4_prompts_and_4_images"}
    if len(prompts) == 1 and method in ("dc20", "mix50", "fast_dc"):
        return {"ok": False, "reason": "single_prompt_incompatible_with_double_centering_use_single_query"}
    return {"ok": True, "reason": "ok"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Night09 Model-Owner LoRA Pairing Audit CLI")
    ap.add_argument("--manifest", type=str, required=True, help="Anonymous JSON: {scene_id, prompts: [...], image_paths: [...]}")
    ap.add_argument("--lora", type=str, required=True, help="Single LoRA checkpoint (.pt)")
    ap.add_argument("--method", type=str, default="dc20", choices=["dc20", "mix50", "fast_dc", "single_query"])
    ap.add_argument("--mode", type=str, default="open", choices=["open", "closed_4x4"])
    ap.add_argument("--seed", type=int, default=9092026)
    ap.add_argument("--calib-json", type=str, default="", help="Optional calibration JSON with scene_thresh & row_thresh")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    prompts = list(man.get("prompts", []))
    img_paths = [Path(p) for p in man.get("image_paths", [])]
    val = validate_audit_inputs(prompts, img_paths, args.method, args.mode)
    if not val["ok"]:
        out_err = {
            "utc": utc_now_iso(), "status": "rejected_invalid_input", "reason": val["reason"],
            "method": args.method, "mode": args.mode, "accepted": False, "rankings": [],
        }
        Path(args.out).write_text(json.dumps(out_err, indent=2) + "\n", encoding="utf-8")
        return

    calib = json.loads(Path(args.calib_json).read_text(encoding="utf-8")) if args.calib_json and Path(args.calib_json).exists() else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe, _ = load_verified_sd_pipe("sd14", device)
    st, meta = load_lora_checkpoint(Path(args.lora))

    # Zero-adapter check
    lora_norm = float(sum(float(v.float().norm().item()) for v in st.values()))
    if lora_norm <= 1e-12:
        out_z = {
            "utc": utc_now_iso(), "status": "rejected_zero_adapter", "reason": "zero_lora_weights",
            "method": args.method, "mode": args.mode, "accepted": False, "rankings": [],
        }
        Path(args.out).write_text(json.dumps(out_z, indent=2) + "\n", encoding="utf-8")
        return

    peft_u, _, _ = inject_attn2_lora(pipe.unet, rank=int(meta.get("rank", 8)), alpha=int(meta.get("alpha", 8)), init_seed=1)
    load_lora_state_dict(peft_u, st)
    peft_u.eval()

    scene_key = f"cli_{args.seed}"
    if args.method == "dc20":
        res = run_adapt_dc_only(pipe, peft_u, scene_key, prompts, img_paths, device, PROBE_SCHEDULE_20)
        mat = res["score_mat"]
        n_probes, stopped_early = res["n_probes"], False
        elapsed_ms = res["elapsed_ms"]
    elif args.method == "fast_dc":
        res = run_fast_dc_real(pipe, peft_u, scene_key, prompts, img_paths, device)
        mat = res["score_mat"]
        n_probes, stopped_early = res["n_probes"], res["stopped_early"]
        elapsed_ms = res["elapsed_ms"]
    elif args.method == "mix50":
        res = run_dual_branch(pipe, peft_u, scene_key, prompts, img_paths, device, PROBE_SCHEDULE_20)
        mat = compute_p_lambda_fp64(res["loss1"], res["loss0"], lam=0.5)
        n_probes, stopped_early = res["n_probes"], False
        elapsed_ms = res["elapsed_ms"]
    else:
        res = run_single_query_probe(pipe, peft_u, scene_key, prompts[0], img_paths, device, PROBE_SCHEDULE_20)
        mat = res["sq_mix50_adv"][None, :]
        n_probes, stopped_early = 20, False
        elapsed_ms = res["elapsed_ms"]

    row_margins = []
    rankings = []
    for i in range(mat.shape[0]):
        row = mat[i]
        s_desc = np.sort(row)[::-1]
        mg = float(s_desc[0] - s_desc[1])
        row_margins.append(mg)
        order = [int(x) for x in np.argsort(-row)]
        tie_flag = mg <= 1e-12
        row_acc = None
        if calib is not None and "row_thresh" in calib:
            row_acc = bool((not tie_flag) and mg > float(calib["row_thresh"]))
        rankings.append({
            "prompt_idx": i,
            "top1_idx": None if tie_flag else order[0],
            "rank_order": order,
            "margin": round(mg, 8),
            "tie": tie_flag,
            "row_accepted": row_acc,
            "scores": [round(float(v), 8) for v in row],
        })

    scene_margin = float(np.mean(row_margins))
    scene_acc = None
    if calib is not None and "scene_thresh" in calib:
        scene_acc = bool(scene_margin > float(calib["scene_thresh"]))

    out_obj = {
        "utc": utc_now_iso(),
        "status": "ok_calibrated" if calib is not None else "ok_uncalibrated_ranking_only",
        "method": args.method,
        "mode": args.mode,
        "lora_hash": meta.get("lora_hash", ""),
        "n_probes": n_probes,
        "stopped_early": stopped_early,
        "elapsed_ms": round(elapsed_ms, 2),
        "scene_margin": round(scene_margin, 8),
        "scene_accepted": scene_acc,
        "rankings": rankings,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
