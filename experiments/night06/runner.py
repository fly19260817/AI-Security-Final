"""Master unattended runner for Night06 (Stages I, II, III, cpu_report, audit, plot) with strict wall-clock & resume."""

from __future__ import annotations

import argparse
import csv
import gc
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from experiments.night06.analysis_and_audit import (
    analyze_phase_c_cross_template,
    analyze_phase_i_d_x_and_ext,
    analyze_phase_t_and_b3,
    run_independent_image_audit,
)
from experiments.night06.common import (
    NIGHT06_OUT_BASE,
    PROJECT_ROOT,
    QUANT_PYTHON,
    Heartbeat,
    ProcessLock,
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    strict_load_json,
    utc_batch_id,
    utc_now_iso,
)
from experiments.night06.counterfactuals import build_frozen_panels_and_counterfactuals
from experiments.night06.gpu_gen_and_eval import (
    evaluate_all_generated_images,
    load_verified_sd_pipe,
    run_610000_detection_scoring,
    run_main_image_generation,
    run_pilot_and_throughput,
    run_vswap_generation,
)
from experiments.night06.preflight_and_templates import build_phase_a_manifests, run_phase_p_r5_recheck
from experiments.night06.references_and_b2 import acquire_amazon_b2_pool, acquire_and_verify_references, build_phase_b_matching


def _release(pipe) -> None:
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _update_runtime(out_dir: Path, stage: str, sec: float) -> Dict[str, Any]:
    p = out_dir / "runtime_ledger.json"
    d = strict_load_json(p) if p.exists() else {"sessions": [], "cumulative_sec": 0.0}
    d["sessions"].append({"utc": utc_now_iso(), "stage": stage, "elapsed_sec": round(sec, 2)})
    d["cumulative_sec"] = round(sum(s["elapsed_sec"] for s in d["sessions"]), 2)
    d["cumulative_min"] = round(d["cumulative_sec"] / 60.0, 2)
    atomic_write_json(p, d)
    return d


def _run_plotting(out_dir: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    res = subprocess.run(
        [str(QUANT_PYTHON), str(PROJECT_ROOT / "experiments" / "night06" / "plotting_and_galleries.py"), str(out_dir)],
        env=env, capture_output=True, text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Plotting failed: {res.stderr}\n{res.stdout}")


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_summary_and_readme(out_dir: Path) -> None:
    tables = out_dir / "tables"
    rt = strict_load_json(out_dir / "runtime_ledger.json") if (out_dir / "runtime_ledger.json").exists() else {}
    audit = strict_load_json(out_dir / "audit" / "z_independent_image_audit.json") if (out_dir / "audit" / "z_independent_image_audit.json").exists() else {}
    ref_reg = strict_load_json(out_dir / "manifests" / "r_reference_registry.json") if (out_dir / "manifests" / "r_reference_registry.json").exists() else {}

    t_rows = _read_csv(tables / "t_primary_structure_matching.csv")
    i_rows = _read_csv(tables / "i_primary_image_contrast.csv")
    sw_rows = _read_csv(tables / "x_vswap_transfer_summary.csv")
    cf_rows = _read_csv(tables / "d_counterfactual_deltas.csv")
    ext1 = _read_csv(tables / "ext1_cross_model_shared_target.csv")
    ext2 = _read_csv(tables / "ext2_model_incremental_margin_pred.csv")

    md = [
        f"# Night06 路线 B 研究报告｜文本结构偏差、跨模板泛化与真实图像复现证据 (`{out_dir.name}`)",
        "",
        f"- **完成 UTC**：`{utc_now_iso()}`",
        f"- **累计墙钟**：`{rt.get('cumulative_min', 0.0):.2f} min`（预算上限 `2160 min` / 36h）",
        f"- **独立图片级审计 (Phase Z)**：`all_passed={audit.get('all_passed')}`（从磁盘原图重算 SSCD + 篡改自检）",
        f"- **参考图身份分级 (R)**：唯一已核验参考图 `{ref_reg.get('total_unique_refs', 0)}` 张，分级分布 `{ref_reg.get('grade_counts', {})}`（来源 `gdhanuka/webster-mem-ref-sd1_4@bf9e8039cc` 仅读 `ref_image/caption/original_url/index`）。",
        "",
        "## 一、主检验 T：文本结构匹配前后的相对胜率变化 (U 未标注自然商品对照 B2)",
    ]
    for r in t_rows:
        md.append(
            f"- **{r['model'].upper()}** (`N={r['n_matched_pairs']}` 配对): `W_old(P0)={r['W_old_P0']} → W_old(P_Ridge)={r['W_old_P_Ridge']}`, "
            f"`W_match(P0)={r['W_match_P0']} → W_match(P_Ridge)={r['W_match_P_Ridge']}`, "
            f"`W_old(digit)={r['W_old_digit']} → W_match(digit)={r['W_match_digit']}`; "
            f"**`D_T = {r['D_T_point_pp']} pp`** (97.5% CI `[{r['ci975_lo_pp']}, {r['ci975_hi_pp']}]`, `>0`: `{r['dt_gt_0_at_975']}`)."
        )

    md += ["", "## 二、主检验 I：保持数字比例仅置换编号后的真实图像复现变化 (I1 指定参考证据)"]
    for r in i_rows:
        md.append(
            f"- **{r['model'].upper()}** (`N={r['n_qualified_targets']}` 合格 R-A 目标): **`D_I = Margin(V0) - Margin(Vperm) = {r['D_I_margin_diff']}`** "
            f"(97.5% 簇 CI `[{r['ci975_lo']}, {r['ci975_hi']}]`, 双层 CI `[{r['two_level_ci975_lo']}, {r['two_level_ci975_hi']}]`), "
            f"`ΔS_target = {r['delta_s_target']}` (97.5% 下界 `{r['delta_s_target_ci975_lo']}`), "
            f"`Top-1`: `V0 {float(r['v0_top1_rate'])*100:.1f}% → Vperm {float(r['vperm_top1_rate'])*100:.1f}%`, "
            f"`center224 ΔMargin = {r['delta_margin_center224']}`, `center70% 局部 ΔMargin = {r['delta_margin_center70_local']}`, 通过=`{r['passed_ci975_gt0']}`."
        )

    md += ["", "## 三、反事实文本干预汇总 (同种子配对真实生成图 vs 独立检测分)"]
    for r in cf_rows:
        md.append(
            f"- `{r['model']} {r['intervention']}` (`N={r['n_targets']}`): `Δdigit={r['mean_delta_digit']}`, `ΔP0={r['mean_delta_P0']}`, `ΔP_Ridge={r['mean_delta_P_Ridge']}`, "
            f"`ΔS_target={r['mean_delta_s_target']}`, `ΔMargin={r['mean_delta_margin']}`, `S_pair(V0,Var)={r['mean_s_pair_v0_to_var']}`."
        )

    md += ["", "## 四、阶段 X：双向编号互换 (供体目标转移 Transfer)"]
    for r in sw_rows:
        md.append(
            f"- **{r['model'].upper()}** (`N={r['n_pairs']}` 对): **`Transfer = {r['mean_transfer']}`** (97.5% CI `[{r['ci975_lo']}, {r['ci975_hi']}]`), "
            f"`A→B={r['mean_dir_A_to_B']}`, `B→A={r['mean_dir_B_to_A']}`, 双向同移比例 `{float(r['both_dir_shift_rate'])*100:.1f}%`."
        )

    md += ["", "## 五、自主研究扩展"]
    for r in ext1:
        md.append(f"- **Ext 1 (跨模型共同 R-A 目标余弦翻号 vs 图像复现)**: `N={r['n_shared_ra_targets']}`, 余弦翻号率 `{float(r['cosine_C_sign_flip_rate'])*100:.1f}%`, SD20 Margin=`{r['sd20_mean_margin']}`, SD14 Margin=`{r['sd14_mean_margin']}`, 跨模型 Margin 秩相关 `{r['cross_model_margin_spearman']}`.")
    for r in ext2:
        md.append(f"- **Ext 2 ({r['model']} {r['predictor']})**: 全部 V0 Margin 秩相关 `{r['spearman_margin_all']}`, 留出 Shaw 后 `{r['spearman_margin_non_shaw']}`.")

    atomic_write_text(out_dir / "summary.md", "\n".join(md) + "\n")

    readme = f"""# Night06 Route B Batch (`{out_dir.name}`)

## Reproduction & Pure-CPU Audit Commands (WSL `Ubuntu-22.04`)
```bash
cd /mnt/h/AI-Security-Final
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night06/test_night06.py
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night06/runner.py --mode stage1 --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night06/runner.py --mode stage2 --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night06/runner.py --mode stage3 --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night06/runner.py --mode cpu_report --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night06/runner.py --mode audit --batch-dir {out_dir.as_posix()}
/home/user/miniconda3/envs/quant/bin/python experiments/night06/plotting_and_galleries.py {out_dir.as_posix()}
```
"""
    atomic_write_text(out_dir / "README.md", readme)


def run_stage_1(out_dir: Path, hb: Heartbeat, deadline: float) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hb.beat("stage1", "Phase P R5 preflight & digit_ratio ablation", force=True)
    pf = run_phase_p_r5_recheck(out_dir)
    if not pf["all_passed"]:
        raise RuntimeError(f"Phase P preflight FAILED: {pf}")

    hb.beat("stage1", "Phase A template families & JSONL alignment", force=True)
    phase_a = build_phase_a_manifests(out_dir)

    hb.beat("stage1", "Phase R reference image acquisition & SSCD clustering", force=True)
    ref_reg = acquire_and_verify_references(out_dir, phase_a, device)

    hb.beat("stage1", "Phase B2 Amazon product title streaming & structure matching", force=True)
    amz_pool = acquire_amazon_b2_pool(out_dir, target_n=12000)
    b_match = build_phase_b_matching(out_dir, phase_a, amz_pool)

    hb.beat("stage1", "Phase D/X freezing pilot, main panels, counterfactuals & Vswap pairs", force=True)
    panels = build_frozen_panels_and_counterfactuals(out_dir, phase_a, ref_reg, b_match, n_pilot=8, n_main_target=48, n_swap_pairs=12)

    # Stage I real image generation pilot (8 parents x 2 versions x 2 seeds = 32 images/model) + throughput + Veq + SSCD sanity
    pilot_summaries = {}
    for model in ("sd20", "sd14"):
        if time.time() > deadline:
            break
        hb.beat("stage1", f"Pilot real image generation & SSCD sanity ({model})", force=True)
        pipe, _spec, _pt, _tmap, native_res = load_verified_sd_pipe(model, device)
        pilot_summaries[model] = run_pilot_and_throughput(pipe, model, native_res, panels["models"][model]["pilot"], ref_reg, out_dir, device)
        _release(pipe)

    plan = {
        "utc": utc_now_iso(), "batch_dir": str(out_dir),
        "main_n_seeds": 6, "vswap_n_seeds": 4,
        "pilot_throughput": {m: s["throughput"] for m, s in pilot_summaries.items()},
        "panel_counts": {m: {k: panels["models"][m][k] for k in ("n_pilot", "n_main", "n_main_ra_sku", "n_swap_pairs", "n_b2_gen")} for m in ("sd20", "sd14")},
    }
    atomic_write_json(out_dir / "plan.json", plan)
    _update_runtime(out_dir, "stage1", time.time() - t0)
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "stage1_completed", "sec": round(time.time() - t0, 2)})


def run_stage_2(out_dir: Path, hb: Heartbeat, deadline: float) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panels = strict_load_json(out_dir / "manifests" / "d_counterfactual_and_panels.json")
    ref_reg = strict_load_json(out_dir / "manifests" / "r_reference_registry.json")
    b_match = strict_load_json(out_dir / "manifests" / "b_matching_manifest.json")

    for model in ("sd20", "sd14"):
        if time.time() > deadline:
            break
        pipe, _spec, pred_type, t_map, _res = load_verified_sd_pipe(model, device)
        hb.beat("stage2", f"Main paired RGB image generation ({model}, up to 48x5x6)", force=True)
        bs = 6 if model == "sd14" else 3  # safe VRAM on 768x768 SD20 (bs=3 -> 2 batches for 6 seeds)
        run_main_image_generation(pipe, model, panels["models"][model], out_dir, device, n_seeds=6, batch_size=bs, deadline_ts=deadline, hb=hb)

        if time.time() < deadline:
            hb.beat("stage2", f"610000 8-block independent detection scoring ({model})", force=True)
            run_610000_detection_scoring(pipe, model, pred_type, t_map, panels["models"][model], b_match, out_dir, device, n_blocks=8, hb=hb)
        _release(pipe)

        hb.beat("stage2", f"SSCD evaluation on main & B2 images ({model})", force=True)
        evaluate_all_generated_images(model, out_dir, ref_reg, device)

    analyze_phase_t_and_b3(out_dir)
    analyze_phase_c_cross_template(out_dir)
    analyze_phase_i_d_x_and_ext(out_dir)
    _update_runtime(out_dir, "stage2", time.time() - t0)
    write_summary_and_readme(out_dir)
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "stage2_completed", "sec": round(time.time() - t0, 2)})


def run_stage_3(out_dir: Path, hb: Heartbeat, deadline: float) -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panels = strict_load_json(out_dir / "manifests" / "d_counterfactual_and_panels.json")
    ref_reg = strict_load_json(out_dir / "manifests" / "r_reference_registry.json")

    for model in ("sd20", "sd14"):
        if time.time() > deadline:
            break
        pipe, _spec, _pt, _tmap, _res = load_verified_sd_pipe(model, device)
        hb.beat("stage3", f"Vswap bidirectional SKU swap generation ({model})", force=True)
        bs = 4 if model == "sd14" else 2
        run_vswap_generation(pipe, model, panels["models"][model]["swap_pairs"], out_dir, device, n_seeds=4, batch_size=bs, deadline_ts=deadline, hb=hb)
        _release(pipe)
        evaluate_all_generated_images(model, out_dir, ref_reg, device)

    hb.beat("stage3", "Full CPU analysis, Phase Z image audit, figures & visual/blind galleries", force=True)
    analyze_phase_t_and_b3(out_dir)
    analyze_phase_c_cross_template(out_dir)
    analyze_phase_i_d_x_and_ext(out_dir)
    audit = run_independent_image_audit(out_dir, device)
    _run_plotting(out_dir)
    _update_runtime(out_dir, "stage3", time.time() - t0)
    write_summary_and_readme(out_dir)
    append_jsonl(out_dir / "ledger.jsonl", {"utc": utc_now_iso(), "event": "stage3_completed", "audit_passed": audit["all_passed"]})


def main() -> None:
    ap = argparse.ArgumentParser(description="Night06 Route B Runner")
    ap.add_argument("--mode", required=True, choices=["preview", "stage1", "stage2", "stage3", "cpu_report", "audit", "plot"])
    ap.add_argument("--batch-dir", type=str, default="")
    ap.add_argument("--max-stage-hours", type=float, default=12.0)
    ap.add_argument("--reserve-min", type=float, default=60.0)
    args = ap.parse_args()

    out_dir = Path(args.batch_dir) if args.batch_dir else (NIGHT06_OUT_BASE / utc_batch_id())
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "preview":
        print(f"Night06 Preview | batch_dir={out_dir} | max_stage_hours={args.max_stage_hours}")
        return
    if args.mode == "cpu_report":
        analyze_phase_t_and_b3(out_dir)
        analyze_phase_c_cross_template(out_dir)
        analyze_phase_i_d_x_and_ext(out_dir)
        write_summary_and_readme(out_dir)
        print("CPU report recomputed.")
        return
    if args.mode == "audit":
        res = run_independent_image_audit(out_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"Image audit: all_passed={res['all_passed']}")
        if not res["all_passed"]:
            sys.exit(1)
        return
    if args.mode == "plot":
        _run_plotting(out_dir)
        print("Figures and galleries generated.")
        return

    hb = Heartbeat(out_dir / "heartbeat.json", interval_sec=60.0)
    with ProcessLock(out_dir / ".runner.lock"):
        deadline = time.time() + max(600.0, (args.max_stage_hours * 3600.0) - (args.reserve_min * 60.0))
        if args.mode == "stage1":
            run_stage_1(out_dir, hb, deadline)
        elif args.mode == "stage2":
            run_stage_2(out_dir, hb, deadline)
        elif args.mode == "stage3":
            run_stage_3(out_dir, hb, deadline)


if __name__ == "__main__":
    main()
