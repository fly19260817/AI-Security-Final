"""README.md, deviations.md, and incremental/final Chinese summary.md generator for Night02."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_readme(root_dir: Path, resume_cmd: str, plan_sha: str, start_utc: str, deadline_utc: str) -> None:
    lines = [
        "# Night02 Unattended Experiment Run",
        "",
        f"- **Root Directory (`R`)**: `{root_dir}`",
        f"- **Start UTC**: `{start_utc}`",
        f"- **Deadline UTC**: `{deadline_utc}`",
        f"- **Plan SHA-256**: `{plan_sha}`",
        "",
        "## Re-run / Resume Command",
        "",
        "```bash",
        resume_cmd,
        "```",
        "",
        "## Deliverables Layout",
        "",
        "- `plan.json` / `plan.sha256`: Frozen design matrix, seeds, rotation schedule, and decision rules.",
        "- `ledger.jsonl` / `heartbeat.json` / `deviations.md`: Execution log, 60s heartbeat, and deviations.",
        "- `provenance/` / `checks/` / `logs/` / `reports/` / `runs/` / `banks/`: Full audit trail & 8-column `.npz` banks (no pickle).",
        "- `tables/`: `night01_check.csv`, `jobs.csv`, `per_rotation.csv.gz`, `per_block.csv`, `budget.csv`, `gains.csv`, `paired_ci.csv`, `leave_one_out.csv`, `noise.csv`, `prompt_stability.csv.gz`, `fpr_curve.csv`, `tail_ids.csv.gz`, `robust.csv`, `transitions.csv`, `latency.csv`, `native_parity.csv`.",
        "- `bench/`: `raw.csv`, `bench_prompts.json`.",
        "- `figures/`: PDF + 300 DPI PNG figures rebuilt strictly from CSVs.",
        "- `summary.md`: Chinese final report answering all 5 questions in Night02_Agent.md §10.",
    ]
    (root_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_md(root_dir: Path, state: Dict[str, Any], resume_cmd: str, is_final: bool = False) -> None:
    tdir = root_dir / "tables"
    fdir = root_dir / "figures"
    bud = _read_csv(tdir / "budget.csv")
    ci = _read_csv(tdir / "paired_ci.csv")
    gains = _read_csv(tdir / "gains.csv")
    lat = _read_csv(tdir / "latency.csv")
    par = _read_csv(tdir / "native_parity.csv")
    rob = _read_csv(tdir / "robust.csv")

    counts = state.get("counts", {})
    res = state.get("resources", {})
    tag = "最终报告" if is_final else "阶段性报告（运行中自动更新）"

    lines: List[str] = [
        f"# Night02 实验总结（{tag}）",
        "",
        "## 1. 执行概览与资源统计",
        "",
        f"- **输出根目录 (`R`)**: `{root_dir}`",
        f"- **开始 / 截止 UTC**: `{state.get('start_utc', '')}` / `{state.get('deadline_utc', '')}`",
        f"- **总耗时**: `{res.get('elapsed_min', 0.0):.2f}` 分钟",
        f"- **GPU 作业统计**: 完成 `{counts.get('jobs_done', 0)}` / 总计 `{counts.get('jobs_total', 64)}` | 失败 `{counts.get('jobs_failed', 0)}` | 跳过 `{counts.get('jobs_skipped', 0)}`",
        f"- **完整 8 列组数**: SD20 `{counts.get('sd20_blocks', 0)}/16` | SD14 `{counts.get('sd14_blocks', 0)}/16`",
        f"- **峰值显存**: `{res.get('peak_vram_mib', 0.0):.1f}` MiB | **新增磁盘**: `{res.get('new_disk_gib', 0.0):.3f}` GiB",
        "",
        "> 边界声明：第一轮 `outputs/night01/20261224T170000Z` 仅作开发集与历史诊断；本轮使用全新种子 `24001..24032`（16 组 × 8 列 = 128 份新噪声/模型），沿用同一批提示词，仅支持新初始噪声下的稳定性结论，不做参数化因果归因。",
        "",
        "## 2. 主对比与次要预算对比（Phase A & F）",
        "",
    ]

    if ci:
        lines.extend([
            "| 模型 | 角色 | 对比 (A - B) | 组数 | ΔStrict TPR@1% (pp) | 95% 组区间 (pp) | 99% 组区间 (pp) | 95% 交叉区间 (pp) | ΔAUC | 95% 组区间 (AUC) | 胜/平/负 |",
            "|---|---|---|---:|---:|---|---|---|---:|---|---|",
        ])
        for r in ci:
            if not r["role"] in ("primary", "secondary"):
                continue
            b95 = f"[{float(r['block_tpr_ci95_lo_pp']):+.2f}, {float(r['block_tpr_ci95_hi_pp']):+.2f}]" if r.get("block_tpr_ci95_lo_pp") else "NA"
            b99 = f"[{float(r['block_tpr_ci99_lo_pp']):+.2f}, {float(r['block_tpr_ci99_hi_pp']):+.2f}]" if r.get("block_tpr_ci99_lo_pp") else "-"
            c95 = f"[{float(r['crossed_tpr_ci95_lo_pp']):+.2f}, {float(r['crossed_tpr_ci95_hi_pp']):+.2f}]" if r.get("crossed_tpr_ci95_lo_pp") else "-"
            a95 = f"[{float(r['block_auc_ci95_lo']):+.5f}, {float(r['block_auc_ci95_hi']):+.5f}]" if r.get("block_auc_ci95_lo") else "NA"
            lines.append(
                f"| {r['model'].upper()} | `{r['role']}` | `{r['method_A']} - {r['method_B']}` | {r['n_blocks']} | "
                f"{float(r['point_tpr_diff_pp']):+.2f} | {b95} | {b99} | {c95} | "
                f"{float(r['point_auc_diff']):+.5f} | {a95} | {r['wins']}/{r['ties']}/{r['losses']} |"
            )
    else:
        lines.append("（尚无配对统计表。）")

    lines.extend(["", "### 预算性能总览（`tables/budget.csv`）", ""])
    if bud:
        lines.extend([
            "| 模型 | 方法 | 预算 B | 均值 Strict TPR@1% | P10 TPR | 最差 10% 均值 | TPR<50% 比例 | 均值 AUC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in bud:
            lines.append(
                f"| {r['model'].upper()} | `{r['method']}` | {r['budget']} | "
                f"{float(r['mean_strict_tpr1']):.4f} | {float(r['p10_strict_tpr1']):.4f} | "
                f"{float(r['worst10pct_mean_tpr1']):.4f} | {float(r['fail_rate_lt50']):.4f} | "
                f"{float(r['mean_auc']):.4f} |"
            )

    lines.extend(["", "### 收益分解（`G_N`, `G_C`, `Δ = G_N - G_C`）", ""])
    if gains:
        lines.extend([
            "| 模型 | k (B=2k) | 指标 | G_N (加噪声) | G_C (加低时间点) | Δ = G_N - G_C |",
            "|---|---:|---|---:|---:|---:|",
        ])
        for r in gains:
            lines.append(
                f"| {r['model'].upper()} | {r['k']} (B={r['budget_2k']}) | `{r['metric']}` | "
                f"{float(r['G_N_mean']):+.4f} | {float(r['G_C_mean']):+.4f} | {float(r['Delta_mean']):+.4f} |"
            )

    lines.extend(["", "## 3. 鲁棒聚合对照（Phase C）", ""])
    if rob:
        lines.extend([
            "| 模型 | 对比 (A - mean) | Δ均值 TPR (pp) | ΔP10 (pp) | Δ最差10% (pp) | ΔAUC | 95% 组区间 P10 (pp) | 达候选门槛 |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ])
        for r in rob:
            p10_ci = f"[{float(r['block_p10_ci95_lo_pp']):+.2f}, {float(r['block_p10_ci95_hi_pp']):+.2f}]" if r.get("block_p10_ci95_lo_pp") else "NA"
            lines.append(
                f"| {r['model'].upper()} | `{r['method_A']} - {r['method_B']}` | "
                f"{float(r['point_tpr_diff_pp']):+.2f} | {float(r['point_p10_diff_pp']):+.2f} | "
                f"{float(r['point_worst10_diff_pp']):+.2f} | {float(r['point_auc_diff']):+.5f} | "
                f"{p10_ci} | {r['passes_point_candidate_rule']} |"
            )
    else:
        lines.append("（尚无鲁棒聚合对照。）")

    lines.extend(["", "## 4. 原生前向一致性与实测延迟（Phase L）", ""])
    if par:
        lines.extend([
            "| 模型 | Block | 范围 | 方法 | 样本数 | max_abs_diff | 原生 AUC | 缓存 AUC | ΔStrict TPR (pp) | TP/FP 翻转 |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for r in par:
            n_auc = f"{float(r['native_auc']):.5f}" if r.get("native_auc") else "-"
            c_auc = f"{float(r['cached_auc']):.5f}" if r.get("cached_auc") else "-"
            d_tpr = f"{float(r['delta_strict_tpr1_pp']):+.2f}" if r.get("delta_strict_tpr1_pp") else "-"
            flips = f"{r['tp_flip_count']}/{r['fp_flip_count']}" if r.get("tp_flip_count") != "" else "-"
            lines.append(
                f"| {r['model'].upper()} | {r['block']} | `{r['scope']}` | `{r['method']}` | {r['n_prompts']} | "
                f"{float(r['max_abs_diff']):.3e} | {n_auc} | {c_auc} | {d_tpr} | {flips} |"
            )
    if lat:
        lines.extend([
            "",
            "| 模型 | 方法 | UNet Calls | Batch Shapes | Probe 中位 (ms) | E2E 中位 (ms) | E2E P95 (ms) | Peak Alloc (MiB) | Chunked |",
            "|---|---|---:|---|---:|---:|---:|---:|---|",
        ])
        for r in lat:
            lines.append(
                f"| {r['model'].upper()} | `{r['method']}` | {r['unet_calls']} | `{r['unet_batch_shapes']}` | "
                f"{float(r['probe_median_ms']):.2f} | {float(r['e2e_median_ms']):.2f} | {float(r['e2e_p95_ms']):.2f} | "
                f"{float(r['peak_alloc_mib']):.1f} | {r['chunked']} |"
            )

    figs = [f.name for f in sorted(fdir.glob("*.pdf"))] if fdir.exists() else []
    lines.extend([
        "",
        "## 5. 图表产物与续跑命令",
        "",
        f"- **已生成图表（PDF + PNG）**: {', '.join(f'`figures/{n}`' for n in figs) if figs else '无'}",
        "",
        "```bash",
        resume_cmd,
        "```",
    ])
    (root_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
