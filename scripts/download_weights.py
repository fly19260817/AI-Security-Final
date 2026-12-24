"""Download all required model weights (ModelScope first, HuggingFace fallback).

Usage:
  python scripts/download_weights.py
  python scripts/download_weights.py --models sd14 sd20 rv51 clip_l14 eval
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.config import WEIGHTS_DIR


MODEL_SPECS: Dict[str, dict] = {
    "sd14": {
        "local_subdir": "stable-diffusion-v1-4",
        "modelscope_ids": [
            "CompVis/stable-diffusion-v1-4",
            "AI-ModelScope/stable-diffusion-v1-4",
        ],
        "huggingface_id": "CompVis/stable-diffusion-v1-4",
        "ignore_patterns": [
            "*.bin", "*.ckpt", "*.fp16.*", "*.non_ema.*", "*.onnx", "*.pb",
            "safety_checker/*", ".gitattributes", "*.msgpack", "*.h5",
        ],
        "description": "Stable Diffusion v1.4 (diffusers safetensors, ~4.3 GB)",
    },
    "sd20": {
        "local_subdir": "stable-diffusion-2",
        "modelscope_ids": [
            "stabilityai/stable-diffusion-2",
            "AI-ModelScope/stable-diffusion-2",
        ],
        "huggingface_id": "stabilityai/stable-diffusion-2",
        "ignore_patterns": [
            "*.bin", "*.ckpt", "*.fp16.*", "*.non_ema.*", "768-v-ema.safetensors",
            "*.onnx", "*.pb", ".gitattributes", "*.msgpack", "*.h5",
        ],
        "description": "Stable Diffusion v2.0 (768 v-pred, diffusers safetensors, ~5.2 GB)",
    },
    "rv51": {
        "local_subdir": "Realistic_Vision_V5.1_noVAE",
        "modelscope_ids": [
            "AI-ModelScope/Realistic_Vision_V5.1_noVAE",
            "SG161222/Realistic_Vision_V5.1_noVAE",
        ],
        "huggingface_id": "SG161222/Realistic_Vision_V5.1_noVAE",
        "ignore_patterns": [
            "*.bin", "*.ckpt", "*.fp16.*", "Realistic_Vision_V5.1*.safetensors",
            "*.onnx", "*.pb", ".gitattributes", "*.msgpack", "*.h5",
        ],
        "description": "Realistic Vision v5.1 (Appendix A.6, diffusers safetensors, ~4.3 GB)",
    },
    "clip_l14": {
        "local_subdir": "clip-vit-large-patch14",
        "modelscope_ids": [
            "openai-mirror/clip-vit-large-patch14",
            "AI-ModelScope/clip-vit-large-patch14",
        ],
        "huggingface_id": "openai/clip-vit-large-patch14",
        "ignore_patterns": ["*.bin", "*.msgpack", "*.h5", "*.ot", ".gitattributes"],
        "description": "CLIP ViT-L/14 (CLIP Score & Aesthetic Predictor, ~1.7 GB)",
    },
}

EVAL_FILES: List[dict] = [
    {
        "name": "sscd_disc_mixup.torchscript.pt",
        "subdir": "eval",
        "urls": ["https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"],
        "description": "SSCD copy detection model (ResNet50 mixup, ~99 MB)",
    },
    {
        "name": "sac+logos+ava1-l14-linearMSE.pth",
        "subdir": "eval",
        "urls": [
            "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac+logos+ava1-l14-linearMSE.pth",
            "https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/main/sac+logos+ava1-l14-linearMSE.pth",
        ],
        "description": "LAION improved aesthetic predictor v2 linear head (ViT-L/14)",
    },
]


def has_model_files(target_dir: Path) -> bool:
    if not target_dir.exists():
        return False
    if (target_dir / "model_index.json").exists() or (target_dir / "config.json").exists():
        return bool(list(target_dir.rglob("*.safetensors")))
    return False


def download_from_modelscope(repo_id: str, local_dir: Path, ignore_patterns: List[str]) -> Optional[Path]:
    from modelscope.hub.snapshot_download import snapshot_download

    print(f"[ModelScope] Downloading {repo_id} -> {local_dir} ...", flush=True)
    return Path(snapshot_download(model_id=repo_id, local_dir=str(local_dir), ignore_file_pattern=ignore_patterns))


def download_from_huggingface(repo_id: str, local_dir: Path, ignore_patterns: List[str]) -> Optional[Path]:
    from huggingface_hub import snapshot_download

    print(f"[HuggingFace fallback] Downloading {repo_id} -> {local_dir} ...", flush=True)
    return Path(snapshot_download(repo_id=repo_id, local_dir=str(local_dir), ignore_patterns=ignore_patterns))


def download_model(key: str, weights_dir: Path, force: bool = False) -> bool:
    spec = MODEL_SPECS[key]
    target_dir = weights_dir / spec["local_subdir"]
    print(f"\n=== [{key}] {spec['description']} ===", flush=True)
    if not force and has_model_files(target_dir):
        print(f"[SKIP] Already present at {target_dir}", flush=True)
        return True

    target_dir.mkdir(parents=True, exist_ok=True)
    for ms_id in spec["modelscope_ids"]:
        try:
            download_from_modelscope(ms_id, target_dir, spec["ignore_patterns"])
            if has_model_files(target_dir):
                print(f"[OK] Downloaded {key} from ModelScope ({ms_id})", flush=True)
                return True
        except Exception as exc:
            print(f"[WARN] ModelScope {ms_id} failed: {type(exc).__name__}: {exc}", flush=True)

    try:
        download_from_huggingface(spec["huggingface_id"], target_dir, spec["ignore_patterns"])
        if has_model_files(target_dir):
            print(f"[OK] Downloaded {key} from HuggingFace ({spec['huggingface_id']})", flush=True)
            return True
    except Exception as exc:
        print(f"[ERROR] HuggingFace fallback failed: {type(exc).__name__}: {exc}", flush=True)
    return False


def download_eval_files(weights_dir: Path, force: bool = False) -> bool:
    all_ok = True
    print("\n=== [eval] Mitigation evaluation weights ===", flush=True)
    for item in EVAL_FILES:
        dest_dir = weights_dir / item["subdir"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / item["name"]
        if not force and dest_path.exists() and dest_path.stat().st_size > 1000:
            print(f"[SKIP] Already present: {dest_path} ({dest_path.stat().st_size / 1e6:.2f} MB)", flush=True)
            continue

        downloaded = False
        for url in item["urls"]:
            try:
                print(f"[Direct] Downloading {item['description']} from {url} ...", flush=True)
                tmp = dest_path.with_suffix(dest_path.suffix + ".part")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
                    while chunk := resp.read(1024 * 1024):
                        out_f.write(chunk)
                tmp.replace(dest_path)
                print(f"[OK] Saved {dest_path} ({dest_path.stat().st_size / 1e6:.2f} MB)", flush=True)
                downloaded = True
                break
            except Exception as exc:
                print(f"[WARN] Failed {url}: {type(exc).__name__}: {exc}", flush=True)
        if not downloaded:
            all_ok = False
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Download model weights (ModelScope first, HF fallback).")
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["sd14", "sd20", "rv51", "clip_l14", "eval"],
        choices=[*MODEL_SPECS.keys(), "eval"],
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for key in args.models:
        results[key] = download_eval_files(args.weights_dir, args.force) if key == "eval" else download_model(key, args.weights_dir, args.force)

    print("\n=== DOWNLOAD SUMMARY ===", flush=True)
    for k, ok in results.items():
        print(f"  {k:10s}: {'OK' if ok else 'FAILED'}", flush=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
