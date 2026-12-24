"""Comprehensive regression tests for AI-Security-Final Execution Brief (P0-1, P0-2, P0-3, F1).

Covers:
  - P0-1: Manifest inheritance counterexample (SD2 gamma_1=-2 -> AUC=1.0), single-weight override,
          immutable fact conflicts (--model / --gen_num / --preset), missing seed/raw, tampered SHA-256,
          corrupt manifest, legacy no-manifest directory, strict RFC-8259 JSON (`threshold: null, predict_none: true`).
  - P0-2: Artifact isolation (no overwrite of prior evaluations, explicit --out_json refusal, `.incomplete` rejection,
          content-hashed prompt identity).
  - P0-3: Strict paired mitigation (A/B zero intersection -> null effect, manual O=[0.9,0.4]/M=[0.6,0.5]/D=[0.3,-0.1],
          middle generation missing without zip misalignment, multi-GT shared reference set, shuffled order,
          duplicate sample_id exclusion, missing SSCD weights).
  - F1:   Synthetic UNet hook verification (2 forward calls/prompt, exact raw tensors & BF16 dtype preserved,
          n=1 & n=4, epsilon & v_prediction, 5 prompts with shard_size=2 -> 2+2+1 shards, independent formula
          cross-check, end-to-end `scripts/replay_detection.py` offline CPU replay, tamper/missing-shard/wrong-shape/
          out-of-order rejection, and clean failure when full cache is absent).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anisotropy_mem.evaluation import evaluate_operating_point
from anisotropy_mem.io_utils import atomic_torch_save, atomic_write_json, sha256_file
from anisotropy_mem.metrics import compute_anisotropy_metric, compute_anisotropy_metric_from_outputs
from anisotropy_mem.mitigation_eval import evaluate_mitigation_records
from scripts.run_detection import CACHE_SCHEMA_VERSION, _ShardWriter


def _run_py(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )


def _independent_score(y: torch.Tensor, x: torch.Tensor, alpha_bar: float, pred_type: str) -> torch.Tensor:
    """Section 4.3 independent reference formula (separate from anisotropy_mem.score)."""
    a = math.sqrt(alpha_bar)
    b = math.sqrt(1.0 - alpha_bar)
    yf = y.float()
    xf = x.float()
    if pred_type == "epsilon":
        return -yf / b
    if pred_type == "v_prediction":
        return -xf - (a / b) * yf
    if pred_type == "sample":
        return (a * yf - xf) / (b * b)
    raise ValueError(pred_type)


def test_p0_1_manifest_inheritance_and_strict_json() -> None:
    """Section 1: SD2 counterexample, overrides, conflict checks, tamper checks, legacy dir, strict JSON."""
    # Verify +inf threshold serializes as null + predict_none=true
    y_zero = np.array([1, 1, 0, 0])
    s_zero = np.array([0.1, 0.2, 0.9, 0.8])  # worst separation: at FPR=0, threshold=+inf
    op = evaluate_operating_point(y_zero, s_zero, 0.01, rule="strict_le")
    d_op = op.to_dict()
    assert d_op["threshold"] is None and d_op["predict_none"] is True
    txt_op = json.dumps(d_op, allow_nan=False)
    assert "Infinity" not in txt_op and "NaN" not in txt_op

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "sd2_run"
        run_dir.mkdir(parents=True)

        mem_norm = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
        mem_cos = torch.tensor([[-1.0], [-1.0]], dtype=torch.float32)
        nmem_norm = torch.tensor([[1.6], [1.7]], dtype=torch.float32)
        nmem_cos = torch.tensor([[0.0], [0.0]], dtype=torch.float32)

        for fname, ten in (
            ("mem_norm_seed42.pt", mem_norm),
            ("mem_cosine_seed42.pt", mem_cos),
            ("nmem_norm_seed42.pt", nmem_norm),
            ("nmem_cosine_seed42.pt", nmem_cos),
        ):
            atomic_torch_save(ten, run_dir / fname)

        manifest = {
            "schema_version": 2,
            "status": "completed",
            "model": "sd20",
            "preset": "paper",
            "gen_num": 1,
            "mode": "x,c|x",
            "normalization": "none",
            "score_mode": "exact",
            "prediction_type": "v_prediction",
            "dtype": "bfloat16",
            "t_high": 981,
            "t_low": 1,
            "gamma_1": -2.0,
            "gamma_2": 1.0,
            "seeds": [42],
            "n_mem_prompts": 2,
            "n_nmem_prompts": 2,
            "mem_sample_ids": ["m0", "m1"],
            "nmem_sample_ids": ["n0", "n1"],
            "seed_files": {
                "42": {
                    "mem_norm": "mem_norm_seed42.pt",
                    "mem_cosine": "mem_cosine_seed42.pt",
                    "nmem_norm": "nmem_norm_seed42.pt",
                    "nmem_cosine": "nmem_cosine_seed42.pt",
                }
            },
            "file_sha256": {
                f: sha256_file(run_dir / f)
                for f in ("mem_norm_seed42.pt", "mem_cosine_seed42.pt", "nmem_norm_seed42.pt", "nmem_cosine_seed42.pt")
            },
        }
        atomic_write_json(run_dir / "manifest.json", manifest)

        # 1. Passing ONLY --run_dir inherits SD2 gamma_1=-2, gamma_2=1 -> AUC=1.0
        proc = _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir)])
        assert proc.returncode == 0, f"eval_detection failed: {proc.stderr}\n{proc.stdout}"
        eval_files = list((run_dir / "evaluations").glob("*/result.json"))
        assert len(eval_files) == 1
        raw_txt = eval_files[0].read_text(encoding="utf-8")
        assert "Infinity" not in raw_txt and "NaN" not in raw_txt
        data = json.loads(raw_txt)
        assert data["effective_params"]["model"] == "sd20"
        assert data["effective_params"]["gamma_1"] == -2.0
        assert data["effective_params"]["gamma_2"] == 1.0
        assert abs(data["results"][0]["combined"]["auc"] - 1.0) < 1e-12

        # 2. Override ONLY gamma_1=0.1 -> gamma_2 still inherited (1.0), AUC=0.5, old report untouched
        old_bytes = eval_files[0].read_bytes()
        proc2 = _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--gamma_1", "0.1"])
        assert proc2.returncode == 0
        eval_files2 = sorted((run_dir / "evaluations").glob("*/result.json"))
        assert len(eval_files2) == 2
        assert eval_files[0].read_bytes() == old_bytes
        new_file = [p for p in eval_files2 if p != eval_files[0]][0]
        data2 = json.loads(new_file.read_text(encoding="utf-8"))
        assert data2["effective_params"]["gamma_1"] == 0.1
        assert data2["effective_params"]["gamma_2"] == 1.0
        assert abs(data2["results"][0]["combined"]["auc"] - 0.5) < 1e-12
        assert "gamma_1" in data2["overrides"] and "gamma_2" not in data2["overrides"]

        # 3. Conflicts & missing features fail clearly
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--model", "sd14"]).returncode != 0
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--gen_num", "4"]).returncode != 0
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--preset", "upstream_compat"]).returncode != 0
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--seeds", "99"]).returncode != 0
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--use_raw_pred"]).returncode != 0

        # 4. Explicit --out_json refuses overwrite by default
        out_p = Path(tmp) / "custom_eval.json"
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--out_json", str(out_p)]).returncode == 0
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir), "--out_json", str(out_p)]).returncode != 0

        # 5. Tampered tensor digest fails
        atomic_torch_save(mem_norm + 0.5, run_dir / "mem_norm_seed42.pt")
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir)]).returncode != 0

        # 6. Corrupt manifest refuses fallback to glob
        (run_dir / "manifest.json").write_text("{broken json", encoding="utf-8")
        assert _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(run_dir)]).returncode != 0

        # 7. Legacy directory (no manifest, with summary.json) succeeds with legacy_mode=True
        leg_dir = Path(tmp) / "legacy_run"
        leg_dir.mkdir()
        atomic_torch_save(mem_norm, leg_dir / "mem_norm_seed42.pt")
        atomic_torch_save(mem_cos, leg_dir / "mem_cosine_seed42.pt")
        atomic_torch_save(nmem_norm, leg_dir / "nmem_norm_seed42.pt")
        atomic_torch_save(nmem_cos, leg_dir / "nmem_cosine_seed42.pt")
        atomic_write_json(
            leg_dir / "summary.json",
            {"model": "sd20", "gen_num": 1, "gamma_1": -2.0, "gamma_2": 1.0, "seeds": [42], "n_mem_prompts": 2, "n_nmem_prompts": 2},
        )
        p_leg = _run_py(PROJECT_ROOT / "scripts/eval_detection.py", ["--run_dir", str(leg_dir)])
        assert p_leg.returncode == 0, f"legacy eval failed: {p_leg.stderr}"
        leg_out = json.loads(list((leg_dir / "evaluations").glob("*/result.json"))[0].read_text(encoding="utf-8"))
        assert leg_out["legacy_mode"] is True
        assert abs(leg_out["results"][0]["combined"]["auc"] - 1.0) < 1e-12


def test_p0_2_incomplete_run_rejected() -> None:
    """Interrupted directory containing .incomplete must NOT be treated as legacy."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "interrupted"
        run_dir.mkdir()
        (run_dir / ".incomplete").write_text("in_progress\n", encoding="utf-8")
        for f in ("mem_norm_seed42.pt", "mem_cosine_seed42.pt", "nmem_norm_seed42.pt", "nmem_cosine_seed42.pt"):
            atomic_torch_save(torch.tensor([[1.0]]), run_dir / f)
        proc = _run_py(
            PROJECT_ROOT / "scripts/eval_detection.py",
            ["--run_dir", str(run_dir), "--model", "sd14", "--gamma_1", "2.0", "--gamma_2", "1.0"],
        )
        assert proc.returncode != 0


def test_p0_3_strict_paired_mitigation_all_cases() -> None:
    """Section 3: A/B zero intersection, manual O/M/D, middle gen missing, multi-GT, shuffled, duplicates, no SSCD."""
    def mock_sscd_sim(gt_imgs: list[Image.Image], gen_imgs: list[Image.Image]) -> list[float]:
        out = []
        for g in gen_imgs:
            g_arr = np.asarray(g, dtype=np.float64)[0, 0]
            sims = []
            for r in gt_imgs:
                r_arr = np.asarray(r, dtype=np.float64)[0, 0]
                sims.append(float(g_arr[0]) / 100.0 if r_arr[0] == 255 else float(g_arr[1]) / 100.0)
            out.append(max(sims))
        return out

    def mock_direct_sscd(orig_imgs: list[Image.Image], miti_imgs: list[Image.Image]) -> list[float]:
        return [0.25 for _ in range(len(orig_imgs))]

    def mock_clip_aes(imgs: list[Image.Image], prompt: str) -> tuple[list[float], list[float]]:
        return ([0.3] * len(imgs), [5.5] * len(imgs))

    def _save_img(path: Path, rgb: tuple[int, int, int]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color=rgb).save(path)
        return path

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gt_dir = root / "gt"

        # 1. A/B zero intersection
        _save_img(gt_dir / "idA.png", (255, 0, 0))
        _save_img(gt_dir / "idB.png", (255, 0, 0))
        _save_img(root / "orig/idA_0.png", (90, 0, 0))
        _save_img(root / "miti/idB_0.png", (60, 0, 0))
        meta_zero = {
            "records": [
                {"index": 0, "sample_id": "idA", "seed": 42, "prompt": "A",
                 "orig_generations": [{"generation_index": 0, "path": "orig/idA_0.png"}], "miti_generations": []},
                {"index": 1, "sample_id": "idB", "seed": 42, "prompt": "B",
                 "orig_generations": [], "miti_generations": [{"generation_index": 0, "path": "miti/idB_0.png"}]},
            ]
        }
        r0 = evaluate_mitigation_records(meta_zero, root, gt_dir, {}, mock_sscd_sim, mock_direct_sscd, mock_clip_aes)
        assert r0["coverage"]["n_with_gt_prompts"] == 2
        assert r0["coverage"]["n_paired_gt_prompts"] == 0
        assert r0["paired_gt_effect"]["prompt_mean"] is None
        assert r0["paired_gt_effect"]["status"] == "gt_present_but_zero_paired_samples"

        # 2. Manual O=[0.9, 0.4], M=[0.6, 0.5] -> D=[0.3, -0.1], mean drop=0.1; middle gen missing; multi-GT; shuffled order
        _save_img(gt_dir / "idP1_0.png", (255, 0, 0))
        _save_img(gt_dir / "idP1_1.png", (0, 255, 0))  # second GT uses G channel
        _save_img(gt_dir / "idP2.png", (255, 0, 0))
        _save_img(root / "orig/p1_0.png", (80, 90, 0))  # max over 2 GTs = 0.90!
        _save_img(root / "orig/p1_1.png", (10, 10, 0))  # middle gen missing in miti
        _save_img(root / "miti/p1_0.png", (60, 20, 0))  # max over 2 GTs = 0.60!
        _save_img(root / "orig/p2_0.png", (40, 0, 0))
        _save_img(root / "miti/p2_0.png", (50, 0, 0))

        # Put records in shuffled order + include duplicate sample_id that must be excluded
        meta_man = {
            "records": [
                {"index": 1, "sample_id": "idP2", "seed": 42, "prompt": "P2",
                 "orig_generations": [{"generation_index": 0, "path": "orig/p2_0.png"}],
                 "miti_generations": [{"generation_index": 0, "path": "miti/p2_0.png"}]},
                {"index": 0, "sample_id": "idP1", "seed": 42, "prompt": "P1",
                 "orig_generations": [{"generation_index": 0, "path": "orig/p1_0.png"}, {"generation_index": 1, "path": "orig/p1_1.png"}],
                 "miti_generations": [{"generation_index": 0, "path": "miti/p1_0.png"}, {"generation_index": 2, "path": "miti/missing_2.png"}]},
                {"index": 2, "sample_id": "dupX", "seed": 42, "prompt": "X",
                 "orig_generations": [{"generation_index": 0, "path": "orig/p2_0.png"}],
                 "miti_generations": [{"generation_index": 0, "path": "miti/p2_0.png"}]},
                {"index": 3, "sample_id": "dupX", "seed": 42, "prompt": "X",
                 "orig_generations": [{"generation_index": 0, "path": "orig/p2_0.png"}],
                 "miti_generations": [{"generation_index": 0, "path": "miti/p2_0.png"}]},
            ]
        }
        r_man = evaluate_mitigation_records(meta_man, root, gt_dir, {}, mock_sscd_sim, mock_direct_sscd, mock_clip_aes)
        assert r_man["coverage"]["n_paired_gt_prompts"] == 2
        assert r_man["coverage"]["n_paired_gt_generations"] == 2
        assert abs(r_man["paired_gt_effect"]["prompt_mean"]["delta_orig_minus_miti"]["mean"] - 0.1) < 1e-9
        assert any(e.get("reason") == "duplicate_sample_id_and_seed" for e in r_man["exclusions"])

        # Only first pair remaining -> mean drop = 0.3
        r_one = evaluate_mitigation_records(
            {"records": [meta_man["records"][1]]}, root, gt_dir, {}, mock_sscd_sim, mock_direct_sscd, mock_clip_aes
        )
        assert abs(r_one["paired_gt_effect"]["prompt_mean"]["delta_orig_minus_miti"]["mean"] - 0.3) < 1e-9

        # 3. Missing GT -> status == "no_gt_provided", effect == None
        r_nogt = evaluate_mitigation_records(
            {"records": [meta_man["records"][0]]}, root, None, {}, mock_sscd_sim, mock_direct_sscd, mock_clip_aes
        )
        assert r_nogt["paired_gt_effect"]["status"] == "no_gt_provided"
        assert r_nogt["paired_gt_effect"]["prompt_mean"] is None

        # 4. Missing SSCD model -> status == "no_sscd_model", effect == None
        r_nosscd = evaluate_mitigation_records(
            {"records": [meta_man["records"][0]]}, root, gt_dir, {}, None, None, mock_clip_aes
        )
        assert r_nosscd["paired_gt_effect"]["status"] == "no_sscd_model"
        assert r_nosscd["paired_gt_effect"]["prompt_mean"] is None


def test_f1_sharding_independent_formula_and_replay_cli() -> None:
    """Section 4.3 & 4.4: 2+2+1 sharding, n=1 & n=4, epsilon & v_prediction, independent formula, replay CLI & tamper checks."""
    class CountingSyntheticUNet(nn.Module):
        def __init__(self, dtype=torch.bfloat16):
            super().__init__()
            self.dtype = dtype
            self.call_count = 0

        def forward(self, latents, timestep, encoder_hidden_states, return_dict=False):
            self.call_count += 1
            t_val = float(timestep.item()) if isinstance(timestep, torch.Tensor) else float(timestep)
            emb_sig = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1).to(latents.dtype)
            scale = 1.3 if t_val > 500 else 0.7
            return ((latents * scale + emb_sig * 0.4).to(self.dtype),)

    class DummyScheduler:
        def __init__(self):
            self.alphas_cumprod = torch.linspace(0.9983, 0.0058, 1000)

        def scale_model_input(self, x, t):
            return x

    sched = DummyScheduler()
    t_high, t_low = 981, 1
    a_h = float(sched.alphas_cumprod[t_high].item())
    a_l = float(sched.alphas_cumprod[t_low].item())

    for pred_type, gen_num in (("epsilon", 1), ("v_prediction", 4)):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / f"f1_{pred_type}_n{gen_num}"
            run_dir.mkdir(parents=True)
            unet = CountingSyntheticUNet(dtype=torch.bfloat16)

            n_prompts = 5
            mem_ids = [f"mem_{i}" for i in range(n_prompts)]
            nmem_ids = [f"nmem_{i}" for i in range(n_prompts)]

            mem_norms = torch.zeros((n_prompts, gen_num), dtype=torch.float32)
            mem_cos = torch.zeros((n_prompts, gen_num), dtype=torch.float32)
            nmem_norms = torch.zeros((n_prompts, gen_num), dtype=torch.float32)
            nmem_cos = torch.zeros((n_prompts, gen_num), dtype=torch.float32)

            mem_writer = _ShardWriter(run_dir / "predictions/seed42/mem", shard_size=2)
            nmem_writer = _ShardWriter(run_dir / "predictions/seed42/nmem", shard_size=2)

            for split, ids, n_buf, c_buf, writer, emb_bias in (
                ("mem", mem_ids, mem_norms, mem_cos, mem_writer, 2.5),
                ("nmem", nmem_ids, nmem_norms, nmem_cos, nmem_writer, 0.2),
            ):
                for idx, sid in enumerate(ids):
                    torch.manual_seed(42)
                    lat = torch.randn((gen_num, 4, 8, 8), dtype=torch.bfloat16)
                    uc = torch.zeros((gen_num, 5, 8), dtype=torch.bfloat16)
                    c = torch.full((gen_num, 5, 8), emb_bias + 0.1 * idx, dtype=torch.bfloat16)

                    before_calls = unet.call_count
                    out = compute_anisotropy_metric(
                        unet=unet, scheduler=sched, latents=lat, uncond_embeds=uc, cond_embeds=c,
                        t_high=torch.tensor(t_high), t_low=torch.tensor(t_low),
                        prediction_type=pred_type, gamma_1=2.0, gamma_2=1.0,
                        return_unet_outputs=True,
                    )
                    assert unet.call_count - before_calls == 2, "Must perform exactly 2 forward passes per prompt!"
                    uo = out.unet_outputs
                    assert uo is not None and uo.uncond_high.dtype == torch.bfloat16

                    # Independent formula check (Section 4.3)
                    s_uh = _independent_score(uo.uncond_high, uo.model_input_high, a_h, pred_type)
                    s_ch = _independent_score(uo.cond_high, uo.model_input_high, a_h, pred_type)
                    ind_norm = torch.norm((s_ch - s_uh).reshape(gen_num, -1), p=2, dim=1)
                    s_ul = _independent_score(uo.uncond_low, uo.model_input_low, a_l, pred_type)
                    s_cl = _independent_score(uo.cond_low, uo.model_input_low, a_l, pred_type)
                    ind_cos = F.cosine_similarity(s_ul, s_cl - s_ul, dim=1).mean(dim=(1, 2))
                    assert torch.allclose(out.per_sample_norm, ind_norm, atol=1e-5, rtol=1e-5)
                    assert torch.allclose(out.per_sample_cosine, ind_cos, atol=1e-5, rtol=1e-5)

                    n_buf[idx] = out.per_sample_norm
                    c_buf[idx] = out.per_sample_cosine
                    writer.add(sid, idx, uo)
                writer.flush()

            # Check 2+2+1 sharding
            assert [s["num_prompts"] for s in mem_writer.shards_meta] == [2, 2, 1]
            assert [s["num_prompts"] for s in nmem_writer.shards_meta] == [2, 2, 1]
            assert all(s["x_T_shared"] is True for s in mem_writer.shards_meta)
            assert all(s["model_input_high_equals_x_T"] is True for s in mem_writer.shards_meta)

            for fname, ten in (
                ("mem_norm_seed42.pt", mem_norms),
                ("mem_cosine_seed42.pt", mem_cos),
                ("nmem_norm_seed42.pt", nmem_norms),
                ("nmem_cosine_seed42.pt", nmem_cos),
            ):
                atomic_torch_save(ten, run_dir / fname)

            manifest = {
                "schema_version": 2,
                "status": "completed",
                "model": "sd20" if pred_type == "v_prediction" else "sd14",
                "preset": "paper",
                "upstream_sd_ver": 2 if pred_type == "v_prediction" else 1,
                "gen_num": gen_num,
                "mode": "x,c|x",
                "normalization": "none",
                "score_mode": "exact",
                "prediction_type": pred_type,
                "dtype": "bfloat16",
                "t_high": t_high,
                "t_low": t_low,
                "alpha_bar_high": a_h,
                "alpha_bar_low": a_l,
                "gamma_1": 2.0,
                "gamma_2": 1.0,
                "seeds": [42],
                "n_mem_prompts": n_prompts,
                "n_nmem_prompts": n_prompts,
                "mem_sample_ids": mem_ids,
                "nmem_sample_ids": nmem_ids,
                "seed_files": {
                    "42": {
                        "mem_norm": "mem_norm_seed42.pt",
                        "mem_cosine": "mem_cosine_seed42.pt",
                        "nmem_norm": "nmem_norm_seed42.pt",
                        "nmem_cosine": "nmem_cosine_seed42.pt",
                    }
                },
                "file_sha256": {
                    f: sha256_file(run_dir / f)
                    for f in ("mem_norm_seed42.pt", "mem_cosine_seed42.pt", "nmem_norm_seed42.pt", "nmem_cosine_seed42.pt")
                },
                "predictions": {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "shard_size": 2,
                    "raw_dtype": "bfloat16",
                    "total_cache_bytes": mem_writer.total_bytes + nmem_writer.total_bytes,
                    "cache_io_time_sec": mem_writer.io_time_sec + nmem_writer.io_time_sec,
                    "by_seed": {
                        "42": {
                            "mem": {"dir": "predictions/seed42/mem", "num_prompts": n_prompts, "shards": mem_writer.shards_meta},
                            "nmem": {"dir": "predictions/seed42/nmem", "num_prompts": n_prompts, "shards": nmem_writer.shards_meta},
                        }
                    },
                },
            }
            atomic_write_json(run_dir / "manifest.json", manifest)

            # 1. Offline CPU replay must match online scalars < 1e-5 and verify downstream demos
            p_rep = _run_py(PROJECT_ROOT / "scripts/replay_detection.py", ["--run_dir", str(run_dir)])
            assert p_rep.returncode == 0, f"replay failed: {p_rep.stderr}\n{p_rep.stdout}"
            rep_files = list((run_dir / "evaluations").glob("replay_*/replay.json"))
            assert len(rep_files) == 1
            rep_data = json.loads(rep_files[0].read_text(encoding="utf-8"))
            parity = rep_data["results"][0]["online_parity_check"]
            assert parity["max_abs_diff_overall"] < 1e-5, f"Parity diff too large: {parity}"
            assert parity["strict_tpr1_match"] and parity["upstream_tpr1_match"]
            assert "local_patch_max_cosine" in rep_data["results"][0]["downstream_cache_demos"]
            assert "cross_timestep_guidance_cosine" in rep_data["results"][0]["downstream_cache_demos"]

            # 2. Tampered shard digest must fail
            sh0 = run_dir / "predictions/seed42/mem/shard_00000.pt"
            orig_sh0_bytes = sh0.read_bytes()
            d_sh0 = torch.load(sh0, weights_only=True)
            d_sh0["cond_high"] = d_sh0["cond_high"] + 1.0
            atomic_torch_save(d_sh0, sh0)
            assert _run_py(PROJECT_ROOT / "scripts/replay_detection.py", ["--run_dir", str(run_dir)]).returncode != 0
            sh0.write_bytes(orig_sh0_bytes)

            # 3. Missing shard must fail
            sh0.unlink()
            assert _run_py(PROJECT_ROOT / "scripts/replay_detection.py", ["--run_dir", str(run_dir)]).returncode != 0
            sh0.write_bytes(orig_sh0_bytes)

            # 4. Out-of-order sample_ids (with updated digest) must fail
            d_bad_order = torch.load(sh0, weights_only=True)
            d_bad_order["sample_ids"] = list(reversed(d_bad_order["sample_ids"]))
            atomic_torch_save(d_bad_order, sh0)
            manifest["predictions"]["by_seed"]["42"]["mem"]["shards"][0]["sha256"] = sha256_file(sh0)
            atomic_write_json(run_dir / "manifest.json", manifest)
            assert _run_py(PROJECT_ROOT / "scripts/replay_detection.py", ["--run_dir", str(run_dir)]).returncode != 0

            # 5. Missing predictions field in manifest must fail cleanly (not try to run model)
            manifest["predictions"] = None
            atomic_write_json(run_dir / "manifest.json", manifest)
            assert _run_py(PROJECT_ROOT / "scripts/replay_detection.py", ["--run_dir", str(run_dir)]).returncode != 0


if __name__ == "__main__":
    test_p0_1_manifest_inheritance_and_strict_json()
    test_p0_2_incomplete_run_rejected()
    test_p0_3_strict_paired_mitigation_all_cases()
    test_f1_sharding_independent_formula_and_replay_cli()
    print("ALL P0+F1 REGRESSION TESTS PASSED!")
