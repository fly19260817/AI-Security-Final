"""Report generation for Night03: README.md, summary_stage1.md, summary.md (6-section order), and paper captions."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

from experiments.night03.common import (
    atomic_write_text,
    dir_size_bytes,
    strict_load_json,
    utc_now_iso,
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_readme(root_dir: Path) -> None:
    text = f"""# Night03 Experiment Artifacts & Reproducibility Guide

- **Output Root**: `{root_dir}`
- **Generated UTC**: `{utc_now_iso()}`

## Runnable Commands (WSL `Ubuntu-22.04`)

```bash
# 1. Unit tests (Night03 + existing core/P0/F1/Night02)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night03/test_night03.py

# 2. Dry-run / preview frozen plan & job queue
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night03.runner --root {root_dir} --dry-run

# 3. Smoke test (small prompt subset)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night03.runner --root {root_dir} --smoke

# 4. Stage 1 formal execution (P + A + A_bench + B + C + D + E1 + F screening + Z1)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night03.runner --root {root_dir} --stage 1 --budget-hours 12.0 --resume

# 5. Stage 2 formal execution (G1 + G1_bench + E2 + F held-out + G2 + Z2)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night03.runner --root {root_dir} --stage 2 --budget-hours 12.0 --resume

# 6. Pure CPU recomputation of tables, independent audit, and reports
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night03.runner --root {root_dir} --cpu-only --resume

# 7. Rebuild all PDF/PNG figures from tables/*.csv (quant matplotlib env)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/quant/bin/python experiments/night03/plotting.py {root_dir}
```

## Artifact Map

- `plan.json`, `plan.sha256`, `jobs.csv`, `split_manifest.json`, `decision_log.md`, `ledger.jsonl`, `heartbeat.json`
- `provenance/`: `env_and_code.json`, `r2_recompute_check.json`, `prior_xT_hashes.json`, `independent_audit.json`
- `runs/A/`, `runs/G1/`, `runs/E2/`, `runs/G2/`, `runs/F_heldout/`: per-block `.npz` (no pickle) + `.meta.json` + 32-prompt raw UNet outputs (`*_raw32.pt`)
- `tables/`: all CSV deliverables (`p_*`, `a_*`, `b_*`, `c1_*`, `c2_*`, `c3_*`, `d_*`, `e1_*`, `e2_*`, `f_*`, `g1_*`, `g2_*`, `z_*`)
- `figures/`: publication PDF & PNG figures rebuilt strictly from `tables/*.csv`
- `research_cards_F.md`, `frozen_f_candidate.json`, `summary_stage1.md`, `summary.md`
"""
    atomic_write_text(root_dir / "README.md", text)


def write_summary_report(root_dir: Path, stage_label: str = "final", elapsed_min: float = 0.0) -> Path:
    """Write summary_stage1.md or summary.md following Night03 §12's exact 6-section order."""
    tables_dir = root_dir / "tables"
    prov_dir = root_dir / "provenance"
    used_gib = dir_size_bytes(root_dir) / (1024.0 ** 3)

    a_sum = _read_csv(tables_dir / "a_primary_summary.csv")
    a_lat = _read_csv(tables_dir / "a_latency_summary.csv")
    b_sub = _read_csv(tables_dir / "b_phase_a_subsets.csv")
    b_json = strict_load_json(prov_dir / "b_summary.json") if (prov_dir / "b_summary.json").exists() else {}
    c1_cls = _read_csv(tables_dir / "c1_prompt_variance_summary.csv")
    c2_rows = _read_csv(tables_dir / "c2_shared_vs_indep.csv")
    c3_vs = _read_csv(tables_dir / "c3_variance_selection.csv")
    d_rows = _read_csv(tables_dir / "d_threshold_transfer.csv")
    e1_rows = _read_csv(tables_dir / "e1_per_request_simulation.csv")
    e2_json = strict_load_json(prov_dir / "e2_summary.json") if (prov_dir / "e2_summary.json").exists() else {}
    f_scr = _read_csv(tables_dir / "f_screening_results.csv")
    f_frozen = strict_load_json(root_dir / "frozen_f_candidate.json") if (root_dir / "frozen_f_candidate.json").exists() else {}
    f_ho = _read_csv(tables_dir / "f_heldout_summary.csv")
    g1_sum = _read_csv(tables_dir / "g1_summary.csv")
    g2_sum = _read_csv(tables_dir / "g2_rv51_summary.csv")
    audit = strict_load_json(prov_dir / "independent_audit.json") if (prov_dir / "independent_audit.json").exists() else {}

    lines: List[str] = []
    title = "Night03 阶段一实验总结" if stage_label == "stage1" else "Night03 最终研究实验总结"
    lines.append(f"# {title}\n")
    lines.append(f"> **生成时间 (UTC)**: `{utc_now_iso()}` | **输出根目录**: `{root_dir}`\n")

    # Section 1: Execution overview
    lines.append("## 1. 执行概览、资源消耗与独立复核\n")
    a_counts = ", ".join(f"{r['model'].upper()} {r['n_blocks']}/16 ({r['status']})" for r in a_sum) if a_sum else "未完成"
    lines.append(f"- **累计耗时**: `{elapsed_min:.2f}` 分钟 | **新增磁盘**: `{used_gib:.3f}` GiB (上限 80 GiB)")
    lines.append(f"- **Phase A 确认组数**: {a_counts}")
    if g1_sum:
        g1_c = ", ".join(f"{r['model'].upper()} {r['contrast']} ({r['n_blocks']}/8)" for r in g1_sum)
        lines.append(f"- **Phase G1 高预算组数**: {g1_c}")
    if e2_json:
        lines.append(f"- **Phase E2 反向噪声组数**: SD20 `{e2_json.get('n_blocks', 0)}/4`")
    if g2_sum:
        lines.append(f"- **Phase G2 RV5.1 组数**: `{g2_sum[0].get('n_blocks', 0)}/8`")
    if audit:
        lines.append(f"- **Phase Z 独立复核**: `all_passed={audit.get('all_passed')}` (`n_checks={audit.get('n_checks')}`, `max_abs_diff={audit.get('max_abs_diff', 0.0):.2e}`)")
    lines.append("- **证据分层声明**: Phase A（新噪声 `310000+10b+j`）与 G1/G2/F-heldout 为新噪声独立原生推理结果；Phase B/C/D/E1 与 F-screening 基于 R2 既有缓存，属解释性/开发性发现；机制解释不作为已证实因果结论。\n")

    # Section 2: Phase A Primary Confirmatory Results
    lines.append("## 2. 确认性主结论（Phase A：B=4 下 H3L1 vs H2L2 原生配对）\n")
    if a_sum:
        lines.append("| 模型 | 组数 | H2L2 TPR@1% | H3L1 TPR@1% | ΔTPR (pp) | 97.5% 组区间 (pp) | 95% 交叉区间 (pp) | ΔAUC | 胜/平/负 | E2E H2L2/H3L1 (ms) | 主检验通过 | 实用线通过 |")
        lines.append("|---|---:|---:|---:|---:|---|---|---:|---|---|---:|---:|")
        for r in a_sum:
            ci975 = f"[{r['ci975_lo_pp']}, {r['ci975_hi_pp']}]" if r["ci975_lo_pp"] else "-"
            crs95 = f"[{r['crossed_ci95_lo_pp']}, {r['crossed_ci95_hi_pp']}]" if r["crossed_ci95_lo_pp"] else "-"
            lat_s = f"{r['e2e_p50_h2l2_ms']} / {r['e2e_p50_h3l1_ms']} ({r['e2e_latency_change_pct']}%)" if r["e2e_p50_h2l2_ms"] else "-"
            lines.append(
                f"| {r['model'].upper()} | {r['n_blocks']} | {float(r['h2l2_mean_tpr1'])*100:.2f}% | {float(r['h3l1_mean_tpr1'])*100:.2f}% | "
                f"{float(r['delta_tpr1_pp']):+.2f} | {ci975} | {crs95} | {float(r['delta_auc']):+.5f} | {r['wins_ties_losses']} | {lat_s} | {r['primary_975_ci_gt0']} | {r['practical_rule_pass']} |"
            )
        lines.append("")
        both_pass = len(a_sum) == 2 and all(r["primary_975_ci_gt0"] == "True" for r in a_sum)
        if both_pass:
            lines.append("- **确认结论**: 两模型主检验 97.5% 组区间下界均严格大于 0 -> **在这两个模型的固定提示词集合上均观察到 H3L1 相对 H2L2 的新噪声平均收益**。")
        else:
            lines.append("- **确认结论**: 按模型分别陈述（未同时满足两模型主检验下界 > 0）。")
        lines.append("- **与 Norm-only (H4L0) 的差距（引用 R2 16 组缓存，Phase A 未直接运行 H4L0）**: 在 R2 缓存上，SD20 `H4L0` (`84.92%`) 仍高于 `H3L1` (`82.80%`, 差 `+2.12 pp`)，说明 SD20 保留 1 次低探测仍有代价；而在 SD14 上 `H3L1` (`95.30%`) 显著高于 `H4L0` (`89.57%`, 差 `+5.73 pp`)，保留 1 次低探测至关重要。\n")

    if g1_sum:
        lines.append("### Phase G1 高预算确认（B=8：`H7L1 vs H4L4` 及 SD20 `H4L0` 半预算非劣检验）\n")
        lines.append("| 模型 | 对比 | 组数 | 均值 A | 均值 B | ΔTPR (pp) | 95% 组区间 (pp) | ΔAUC | 95% 区间 (AUC) | 延迟变化 | 非劣通过 |")
        lines.append("|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|")
        for r in g1_sum:
            lines.append(
                f"| {r['model'].upper()} | `{r['contrast']}` | {r['n_blocks']} | {float(r['mean_a_tpr1'])*100:.2f}% | {float(r['mean_b_tpr1'])*100:.2f}% | "
                f"{float(r['delta_tpr1_pp']):+.2f} | [{r['ci95_lo_pp']}, {r['ci95_hi_pp']}] | {float(r['delta_auc']):+.5f} | [{r['auc_ci95_lo']}, {r['auc_ci95_hi']}] | {r['latency_change_pct']}% | {r['non_inferiority_pass']} |"
            )
        lines.append("")

    # Section 3: Phase B & C Mechanism
    lines.append("## 3. 相同提示词控制与机制解释（Phase B & C）\n")
    if b_json:
        lines.append(
            f"- **相同提示词余弦方向（172 共同正例 + 500 同序共同负例）**: "
            f"在完全相同的 172 条正例提示词上，SD1.4 与 SD2.0 居中均值 C 的符号翻转比例达 **`{b_json.get('opposite_sign_rate', 0)*100:.1f}%`** "
            f"（SD1.4 正且 SD2.0 负占 `{b_json.get('sd14_pos_sd20_neg_rate', 0)*100:.1f}%`，Spearman `ρ = {b_json.get('spearman_rho', 0):.4f}`）。"
            f"这证明余弦方向反转并非由正例提示词集合不同引起，但仍不能单凭此将原因唯一归于 `v_prediction`（模型训练数据与去噪动力学亦存在差异）。"
        )
    if b_sub:
        lines.append("- **Phase A 全量 vs 共同子集（172 mem + 500 nmem）**: " + "；".join(
            f"{r['model'].upper()} `{r['subset']}`: ΔTPR={float(r['delta_tpr1_pp']):+.2f} pp" for r in b_sub if r["subset"] in ("full", "shared_172_500")
        ))
    if c1_cls:
        lines.append("\n### Phase C1 提示词级方差与高低噪声相关性（R2 128 列）\n")
        lines.append("| 模型 | 类别 | 样本数 | mean(vN) | mean(γ²·vC) | mean(2γ·Cov) | mean Corr(N,C) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in c1_cls:
            lines.append(f"| {r['model'].upper()} | `{r['prompt_class']}` | {r['n_prompts']} | {r['mean_vN']} | {r['mean_gamma2_vC']} | {r['mean_2gamma_q']} | {r['mean_corr_r']} |")
        lines.append("")
    if c2_rows:
        lines.append("### Phase C2 共享噪声 (`s=l`) vs 独立噪声 (`s=0`) 同高列配对对照（R2 16 组）\n")
        lines.append("| 模型 | 方法 | s_shared | Shared TPR@1% | Indep TPR@1% | Δ(Shared-Indep) pp | 95% CI (pp) | 胜/平/负 |")
        lines.append("|---|---|---:|---:|---:|---:|---|---|")
        for r in c2_rows:
            lines.append(f"| {r['model'].upper()} | `{r['method']}` | {r['s_shared']} | {float(r['shared_mean_tpr1'])*100:.2f}% | {float(r['indep_mean_tpr1'])*100:.2f}% | {float(r['delta_shared_minus_indep_pp']):+.2f} | [{r['ci95_lo_pp']}, {r['ci95_hi_pp']}] | {r['wins_ties_losses']} |")
        lines.append("")
    if c3_vs:
        lines.append("- **方差预测选预算检验（C3）**: " + "；".join(
            f"{r['model'].upper()}: 最低方差选 `{r['min_var_choice']}` vs 最高TPR `{r['best_tpr_choice']}` (一致={r['agreed']}, regret={r['tpr_regret_pp']} pp)" for r in c3_vs
        ))
        lines.append("- **机制解释边界（不能覆盖的现象）**: 单纯降低估计量方差 `V(h,l,s)` 无法解释为什么在 SD20 上去掉低探测（`H4L0`）比 `H3L1` 提升更高（因为 `l=0` 改变了目标分数期望，消除了反向偏置的 `C` 项），也不能直接保证 1% 低 FPR 极端尾部单调改善。\n")

    # Section 4: Phase D & E1
    lines.append("## 4. 固定阈值迁移（Phase D）与逐请求重采样（Phase E1）\n")
    if d_rows:
        lines.append("### Phase D 关键情形对比（目标 α = 1%，`H3L1` 与 `H2L2`）\n")
        lines.append("| 模型 | 来源 | 情形 | 方法 | 留出 TPR | 实际 FPR | |FPR-1%| MAD | FPR>1% 组比例 | FPR>2% 组比例 |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
        for r in d_rows:
            if float(r["alpha"]) == 0.01 and r["method"] in ("H3L1", "H2L2") and r["regime"] in (
                "D0_empirical_roc", "D1_same_noise_new_prompts", "D2_cross_noise_ring", "D3_frozen_r2dev_to_r2eval", "D3_R2dev_to_A_native"
            ):
                lines.append(
                    f"| {r['model'].upper()} | `{r['source']}` | `{r['regime']}` | `{r['method']}` | "
                    f"{float(r['mean_tpr'])*100:.2f}% | {float(r['mean_actual_fpr'])*100:.2f}% | {float(r['fpr_mad_from_alpha'])*100:.2f}% | {r['pct_blocks_fpr_gt_1pct']}% | {r['pct_blocks_fpr_gt_2pct']}% |"
                )
        lines.append("")
    if e1_rows:
        lines.append("### Phase E1 逐请求重采样 vs 整批共享噪声（R2 缓存仿真）\n")
        lines.append("| 模型 | 方法 | 共享噪声 ROC TPR | 逐请求组内 ROC TPR | Δ(逐请求-共享) pp | 逐请求固定阈值 TPR / FPR | MC-128 固定阈值 TPR / FPR |")
        lines.append("|---|---|---:|---:|---:|---|---|")
        for r in e1_rows:
            if r["method"] in ("H1L1", "H2L2", "H3L1", "H4L0"):
                lines.append(
                    f"| {r['model'].upper()} | `{r['method']}` | {float(r['shared_roc_tpr1'])*100:.2f}% | {float(r['per_req_wb_roc_tpr1'])*100:.2f}% | "
                    f"{float(r['delta_wb_minus_shared_pp']):+.2f} | {float(r['per_req_wb_fixed_tpr1'])*100:.2f}% / {float(r['per_req_wb_fixed_fpr'])*100:.2f}% | "
                    f"{float(r['mc128_fixed_tpr1'])*100:.2f}% / {float(r['mc128_fixed_fpr'])*100:.2f}% |"
                )
        lines.append("")

    # Section 5: Phase E2, F & G2
    lines.append("## 5. 开放探索与外部扩展（Phase E2、F 与 G2）\n")
    if e2_json:
        lines.append(
            f"- **Phase E2 反向配对噪声 `H2L0(x,-x)` vs `H2L0(x,y)`（SD20 4 组探索）**: "
            f"均值 ΔTPR = `{e2_json.get('mean_delta_tpr1_pp', 0):+.2f} pp`，ΔAUC = `{e2_json.get('mean_delta_auc', 0):+.5f}`；"
            f"去均值后 `Corr(N(x), N(-x))` 全量 = `{e2_json.get('centered_corr_x_negx_all')}` "
            f"(mem=`{e2_json.get('centered_corr_x_negx_mem')}`, nmem=`{e2_json.get('centered_corr_x_negx_nmem')}`)，"
            f"对照独立噪声 `Corr(N(x), N(y))` = `{e2_json.get('centered_corr_x_y_all')}`。"
        )
    if f_scr:
        lines.append("\n### Phase F 自主设计候选筛选总表（R2 组 8–15，含失败候选，卡片见 `research_cards_F.md`）\n")
        lines.append("| 候选 | 变体 | 模型 | 目标轴 | ΔTPR vs 基线 (pp) | 辅助指标 | 均值探测数 | 达晋级线 |")
        lines.append("|---|---|---|---|---:|---|---:|---:|")
        for r in f_scr:
            lines.append(
                f"| `{r['candidate']}` | `{r['variant']}` | {r['model'].upper()} | `{r['target_axis']}` | "
                f"{r['delta_vs_H3L1_pp']} | `{r['aux_metric_name']}={r['aux_metric_val']}` | {r['mean_probes']} | {r['passed_promotion_rule']} |"
            )
        lines.append("")
        if f_frozen.get("promoted") and f_frozen.get("winner"):
            w = f_frozen["winner"]["config"]
            lines.append(f"- **晋级冻结候选**: `{w['candidate']}` (`{w['variant']}`, model=`{w['model'].upper()}`)。")
        else:
            lines.append("- **晋级结果**: 无候选达到事前晋级门槛，依规跳过新 GPU 留出验证。")
    if f_ho:
        lines.append("\n### Phase F 留出新噪声原生 GPU 验证（8 组，`seed=340000+10b+j`）\n")
        for r in f_ho:
            if r.get("candidate") == "F2_anchor_norm":
                lines.append(
                    f"- **{r['model'].upper()} `{r['candidate']}` (`{r['variant']}`) vs 未标准化 `D2 H3L1`** ({r['n_blocks']} 组全新原生噪声): "
                    f"未标准化 D2 实际 FPR=`{float(r['base_actual_fpr'])*100:.2f}%` (`|FPR-1%| MAD={float(r['base_fpr_mad'])*100:.2f}%`, `>2%` 占比 `{r['base_pct_gt2']}%`)，"
                    f"锚点均值平移后实际 FPR=`{float(r['cand_actual_fpr'])*100:.2f}%` (`|FPR-1%| MAD={float(r['cand_fpr_mad'])*100:.2f}%`, `>2%` 占比 `{r['cand_pct_gt2']}%`)，"
                    f"FPR 误差相对降低 **`{r['fpr_mad_rel_red_pct']}%`**（ΔMAD 95% CI `[{r['delta_mad_ci95_lo_pp']}, {r['delta_mad_ci95_hi_pp']}] pp`）；"
                    f"留出 TPR 从 `{float(r['base_d2_tpr'])*100:.2f}%` 变为 `{float(r['cand_d2_tpr'])*100:.2f}%`（ΔTPR=`{float(r['delta_tpr_pp']):+.2f} pp`, 95% CI `[{r['ci95_lo_pp']}, {r['ci95_hi_pp']}]`）。"
                    f"成本：每份固定噪声一次性锚点校准 `{r['anchor_probes_onetime']}` 次探测（约 `{r['anchor_onetime_sec']}s`），千次查询摊销 `+0.128` 探测/条。"
                )
            else:
                lines.append(
                    f"- **{r['model'].upper()} `{r['variant']}` vs `H3L1`** ({r['n_blocks']} 组): "
                    f"H3L1 TPR=`{float(r['h3l1_mean_tpr1'])*100:.2f}%`, 候选 TPR=`{float(r['cand_mean_tpr1'])*100:.2f}%` "
                    f"(ΔTPR=`{float(r['delta_tpr1_pp']):+.2f} pp`, 95% CI `[{r['ci95_lo_pp']}, {r['ci95_hi_pp']}]`, ΔAUC=`{float(r['delta_auc']):+.5f}`), "
                    f"实测墙钟时间降低 **`{r['mean_wall_time_red_pct']}%`**（平均探测数 `{r['mean_probes_used']}` / 最差 `4`，早退率 `{float(r['mean_exit_rate'])*100:.1f}%`）。"
                )
    if g2_sum:
        lines.append("\n### Phase G2 Realistic Vision 5.1 外部模型检查（90/90，8 组新噪声）\n")
        lines.append("> 注：90 条 `RV_nmem` 与 `sd2_nmem` 重合度见 `split_manifest.json`；`gamma=1.0` 为本仓库默认约定，90 负例在 1% 下仅允许 0 FP，5% 下最多 4 FP。\n")
        lines.append("| 权重口径 | 方法 | 组数 | Mean AUC | Mean TPR@0FP | Mean TPR@5%FPR (≤4FP) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in g2_sum:
            lines.append(f"| `{r['gamma_mode']}` | `{r['method']}` | {r['n_blocks']} | {r['mean_auc']} | {float(r['mean_tpr_0fp'])*100:.2f}% | {float(r['mean_tpr_5pct'])*100:.2f}% |")
        lines.append("")

    # Section 6: Four-bucket paper decision & English captions
    lines.append("## 6. 论文写作四类决策与英文表题图注\n")
    lines.append("### 四类决策（面向 5–10 页课程论文）\n")
    lines.append("1. **写入论文主文**：主方法锁定 **Single Low-Noise Probe (`H3L1` vs `H2L2` at B=4)** 及其原生确认结果（Phase A）+ 单一机制主线（高噪声方差主导与相同提示词下的跨模型余弦方向反转，Phase B & C1/C2），辅以固定阈值迁移的实证警示（Phase D）。")
    lines.append("2. **放入附录**：Phase G1（B=8 与 SD20 H4L0 半预算非劣检验）、Phase E1（逐请求重采样）、Phase F（含早退候选与失败候选的完整筛选及留出成本透明表）、Phase G2（RV5.1 外部模型线索）与 Phase Z 独立复核。")
    lines.append("3. **停止探索**：高噪声引导选低列 (`F3_norm_guided_low`)、固定 32 锚点标准化若未达部署门槛则停止、以及 Night02 已证伪的鲁棒池化替代均值。")
    lines.append("4. **仍需验证（唯一推荐下一项）**：在**全新未见提示词分布**（非现有 500/219 固定提示词）上联合评估固定校准阈值迁移与 `H3L1`/早退策略，以解除当前“仅对新初始噪声泛化、未对新提示词集泛化”的核心边界。\n")

    lines.append("### Paper-Ready English Table Titles & Figure Captions\n")
    lines.append("- **Table 1 (Phase A)**: *Confirmatory native-batch comparison of asymmetric Single Low-Noise Probe (H3L1, batch [6,2]) vs. symmetric baseline (H2L2, batch [4,4]) at fixed budget B=4 across 16 independent new noise blocks on SD2.0 and SD1.4.*")
    lines.append("- **Figure 1 (`a_paired_diffs_scatter.pdf`)**: *Native paired ΔStrict TPR@1%FPR (H3L1 − H2L2) across 16 independent noise blocks at fixed budget B=4, shown alongside common-source offline controls and 97.5% block bootstrap intervals.*")
    lines.append("- **Figure 2 (`b_shared_prompt_cosine.pdf`)**: *Cross-model low-noise cosine alignment on 172 identical memorized prompts (centered by each model's median non-memorized cosine) and Phase A full vs. shared-subset sensitivity.*")
    lines.append("- **Figure 3 (`c_marginal_and_variance.pdf`)**: *Marginal TPR gains of varying low-noise vs. high-noise probes (R2 development cache) and cross-half validation of the analytical score-variance formula V(h,l,s).*")
    lines.append("- **Figure 4 (`d_threshold_transfer.pdf`)**: *Held-out FPR vs. TPR under conservative negative-quantile fixed thresholds across prompt-only shift (D1), cross-noise shift (D2), and frozen development thresholds (D3) at target α=1%.*")
    lines.append("- **Figure 5 (`latency_vs_tpr.pdf`)**: *Measured end-to-end median GPU latency (RTX 4090, BF16, 96 interleaved queries/method) versus mean Strict TPR@1%FPR across B=4 (Phase A) and B=8/4 (Phase G1).*")

    out_name = "summary_stage1.md" if stage_label == "stage1" else "summary.md"
    out_path = root_dir / out_name
    atomic_write_text(out_path, "\n".join(lines) + "\n")
    return out_path
