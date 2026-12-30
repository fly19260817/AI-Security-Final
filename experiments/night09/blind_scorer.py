"""Process 2: Isolated Blind Scorer Subprocess (Section 3.1).
Reads ONLY --blind-dir (anonymous images, prompts, anonymous adapter checkpoints — ZERO private/ keys, ZERO pi, ZERO C/D labels!).
Logs all opened files to file_access.log, writes raw FP32 matrices to --matrices-dir and predictions to --pred-dir/blind_predictions.jsonl,
and locks predictions.sha256 BEFORE any unblinding process runs!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from anisotropy_mem.image_eval import load_clip_and_aesthetic
from experiments.night07.lora_train import inject_attn2_lora, load_lora_checkpoint, load_lora_state_dict
from experiments.night07.sampling_and_scoring import compute_clip_raw_cosine, load_verified_sd_pipe
from experiments.night09.b_core import (
    IDX_6,
    IDX_12,
    IDX_16,
    IDX_20,
    PROBE_SCHEDULE_20,
    compute_p_lambda_fp64,
    run_dual_branch,
)
from experiments.night09.common import (
    CLIP_DIR,
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    check_fast_stop_4x4,
    load_json,
    sha256_file,
    utc_now_iso,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Night09 Isolated Blind Scorer (Process 2)")
    ap.add_argument("--blind-dir", type=str, required=True)
    ap.add_argument("--matrices-dir", type=str, required=True)
    ap.add_argument("--pred-dir", type=str, required=True)
    args = ap.parse_args()

    blind_dir = Path(args.blind_dir).resolve()
    mat_dir = Path(args.matrices_dir).resolve()
    pred_dir = Path(args.pred_dir).resolve()
    mat_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    access_log: List[str] = []
    manifest_p = blind_dir / "blind_manifest.json"
    access_log.append(str(manifest_p))
    manifest = load_json(manifest_p)

    # Strict runtime assertion: blind_dir must NEVER contain any private key / pi / condition fields!
    raw_txt = manifest_p.read_text(encoding="utf-8")
    for forbidden in ("blind_pi", "armA_cond", "armB_cond", "private"):
        if forbidden in raw_txt:
            raise RuntimeError(f"ISOLATION VIOLATION: forbidden token {forbidden!r} found in {manifest_p}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe, _ = load_verified_sd_pipe("sd14", device)
    clip_m, clip_p, _ = load_clip_and_aesthetic(CLIP_DIR, None, device)

    # Precompute CLIP 4x4 on all blind scenes
    clip_by_bsid: Dict[str, np.ndarray] = {}
    for sc in manifest["scenes"]:
        bsid = sc["blind_scene_id"]
        img_paths = [blind_dir / p for p in sc["cand_4T_paths"]]
        for p in img_paths:
            access_log.append(str(p))
        ims = [Image.open(p).convert("RGB") for p in img_paths]
        cm = np.zeros((4, 4), dtype=np.float64)
        for i, pr in enumerate(sc["prompts"]):
            cm[i] = compute_clip_raw_cosine(ims, pr, clip_m, clip_p, device)
        clip_by_bsid[bsid] = cm
    del clip_m, clip_p
    gc.collect()
    torch.cuda.empty_cache()

    pred_jsonl = pred_dir / "blind_predictions.jsonl"
    done_keys = set()
    if pred_jsonl.exists():
        for ln in pred_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_keys.add((r["anon_model_id"], r["blind_scene_id"]))

    # Score EVERY anonymous adapter on EVERY blind scene identically (zero C/D branching!)
    for mod in manifest["adapters"]:
        amid = mod["anon_model_id"]
        ck_p = blind_dir / mod["ckpt_relpath"]
        access_log.append(str(ck_p))
        st, m_ck = load_lora_checkpoint(ck_p)
        peft_u, _, _ = inject_attn2_lora(pipe.unet, rank=8, alpha=8, init_seed=1)
        load_lora_state_dict(peft_u, st)
        peft_u.eval()

        for sc in manifest["scenes"]:
            bsid = sc["blind_scene_id"]
            if (amid, bsid) in done_keys:
                continue
            img_paths = [blind_dir / p for p in sc["cand_4T_paths"]]
            # Use scene-shared key (NO arm_id / model_id so complementary arms share identical epsilon!)
            res = run_dual_branch(
                pipe, peft_u, scene_key=sc["probe_noise_key"],
                prompts=sc["prompts"], img_paths=img_paths,
                device=device, probe_schedule=PROBE_SCHEDULE_20, purpose="n9_b_formal",
            )
            npz_p = mat_dir / f"{amid}_{bsid}_4T.npz"
            np.savez_compressed(
                npz_p,
                loss0=res["loss0"],  # (20, 4, 4) FP32
                loss1=res["loss1"],  # (20, 4, 4) FP32
                clip_mat=clip_by_bsid[bsid].astype(np.float64),
                eps_hashes=np.array(res["eps_hashes"]),
            )

            # Compute exact FP64 predictions & Fast-DC / Fast-Mix50 stopping decisions from raw FP32 probes
            l0, l1 = res["loss0"], res["loss1"]
            m_dc6 = compute_p_lambda_fp64(l1, None, 0.0, IDX_6)
            m_dc20 = compute_p_lambda_fp64(l1, None, 0.0, IDX_20)
            m_mix6 = compute_p_lambda_fp64(l1, l0, 0.5, IDX_6)
            m_mix20 = compute_p_lambda_fp64(l1, l0, 0.5, IDX_20)
            m_bdiff20 = compute_p_lambda_fp64(l1, l0, 1.0, IDX_20)

            fast_dc_stopped = check_fast_stop_4x4(m_dc6)
            fast_mix_stopped = check_fast_stop_4x4(m_mix6)

            rec = {
                "utc": utc_now_iso(),
                "anon_model_id": amid,
                "lora_hash": m_ck.get("lora_hash", ""),
                "blind_scene_id": bsid,
                "matrix_npz": str(npz_p.name),
                "fast_dc_stopped_at_6": bool(fast_dc_stopped),
                "fast_mix50_stopped_at_6": bool(fast_mix_stopped),
                "dc20_top1_cols": [int(np.argmax(m_dc20[i])) for i in range(4)],
                "mix50_top1_cols": [int(np.argmax(m_mix20[i])) for i in range(4)],
                "bdiff20_top1_cols": [int(np.argmax(m_bdiff20[i])) for i in range(4)],
                "fast_dc_top1_cols": [int(np.argmax((m_dc6 if fast_dc_stopped else m_dc20)[i])) for i in range(4)],
            }
            append_jsonl(pred_jsonl, rec)
            done_keys.add((amid, bsid))

        pipe.unet = peft_u.unload()
        pipe.unet.eval()

    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # Write access log & lock predictions.sha256 BEFORE exiting!
    atomic_write_text(pred_dir / "file_access.log", "\n".join(sorted(set(access_log))) + "\n")
    pred_sha = sha256_file(pred_jsonl)
    atomic_write_text(pred_dir / "predictions.sha256", f"{pred_sha}  blind_predictions.jsonl\n")
    atomic_write_json(pred_dir / "scorer_meta.json", {
        "utc": utc_now_iso(),
        "n_predictions": len(done_keys),
        "predictions_sha256": pred_sha,
        "isolated_process": True,
        "isolation_level": "dedicated_subprocess_blind_dir_only_with_access_log",
    })


if __name__ == "__main__":
    main()
