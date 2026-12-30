"""Standalone Model-Owner Blind LoRA Pairing Audit CLI (Section 9.2).
Takes ONLY: (candidate_manifest JSON, base SD1.4 model, single LoRA checkpoint) -> outputs ranked pairings.
Never reads any training ledger or complementary LoRA!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.night07.lora_train import inject_attn2_lora, load_lora_checkpoint, load_lora_state_dict
from experiments.night07.sampling_and_scoring import load_verified_sd_pipe
from experiments.night08.route_b import probe_scene_matrix_base_and_adapter, score_matrices_from_probes


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Model-Owner LoRA Pairing Audit Tool")
    ap.add_argument("--manifest", type=str, required=True, help="JSON with {scene_id, prompts: [...], image_paths: [...]}")
    ap.add_argument("--lora", type=str, required=True, help="Path to single LoRA checkpoint (.pt)")
    ap.add_argument("--method", type=str, default="B-diff", choices=["B-diff", "B-angle"])
    ap.add_argument("--out", type=str, required=True, help="Output JSON path for ranked predictions")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pipe, _ = load_verified_sd_pipe("sd14", device)
    st, meta = load_lora_checkpoint(Path(args.lora))
    peft_u, _, _ = inject_attn2_lora(pipe.unet, rank=int(meta.get("rank", 8)), alpha=int(meta.get("alpha", 8)), init_seed=1)
    load_lora_state_dict(peft_u, st)
    peft_u.eval()

    probes = probe_scene_matrix_base_and_adapter(
        pipe, peft_u, man["scene_id"], man["prompts"], [Path(p) for p in man["image_paths"]],
        device, probe_purpose="standalone_cli_audit",
    )
    mat = score_matrices_from_probes(probes, k_probes=20)[args.method]
    rankings = []
    for i, pr in enumerate(man["prompts"]):
        order = np.argsort(-mat[i]).tolist()
        s_desc = np.sort(mat[i])[::-1]
        rankings.append({
            "prompt_idx": i,
            "top1_image_idx": int(order[0]),
            "rank_order": [int(x) for x in order],
            "margin": round(float(s_desc[0] - s_desc[1]), 6),
            "scores": [round(float(v), 6) for v in mat[i]],
        })
    out_obj = {
        "scene_id": man["scene_id"],
        "method": args.method,
        "lora_hash": meta.get("lora_hash", "unknown"),
        "elapsed_sec": round(probes["elapsed_sec"], 3),
        "rankings": rankings,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
