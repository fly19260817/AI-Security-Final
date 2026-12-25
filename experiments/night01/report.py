"""Incremental and final README.md & Chinese summary.md generator for Night01."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_readme(root_dir: Path, resume_cmd: str, plan_sha: str, start_utc: str, deadline_utc: str) -> None:
    lines = [
        "# Night01 Unattended Experiment Run",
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
        "## Directory Layout",
        "",
        "- `plan.json` / `plan.sha256`: Frozen experiment matrix, formulas, thresholds, and bootstrap config.",
        "- `ledger.jsonl`: Append-only stage & job execution ledger.",
        "- `heartbeat.json`: 60-second atomic liveness heartbeat.",
        "- `provenance/`: Git HEAD/status/diffstat, pip freeze, CLI help, code & prompt SHA-256, GPU/driver info.",
        "- `runs/`: Isolated F1-cached detection runs (`runs/<model>/<JOB>/`).",
        "- `logs/`: Per-job stdout/stderr logs.",
        "- `reports/`: Per-job `.eval.json`, `.replay.json`, `.raw.json`, `.neg2.json`, `.upstream.json`, `.check.json`.",
        "- `features/`: Per-prompt gzipped feature tables (`<JOB>.csv.gz`, no raw prompt text).",
        "- `tables/`: Aggregated CSV tables (`per_seed.csv`, `table1.csv`, `ablation.csv`, `prefix.csv`, `paired_ci.csv`, `spatial.csv`, `time_factorial.csv`, `new_seeds.csv`).",
        "- `figures/`: Headless PDF figures rebuilt from CSVs (`prefix.pdf`, `cosine_distribution.pdf`, `time_factorial.pdf`).",
        "- `summary.md`: Chinese experiment report separating paper-reported numbers, actual measurements, and hypotheses.",
    ]
    (root_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_md(
    root_dir: Path,
    state: Dict[str, Any],
    resume_cmd: str,
    is_final: bool = False,
) -> None:
    tables_dir = root_dir / "tables"
    figures_dir = root_dir / "figures"

    t1_rows = _read_csv(tables_dir / "table1.csv")
    ab_rows = _read_csv(tables_dir / "ablation.csv")
    sp_rows = _read_csv(tables_dir / "spatial.csv")
    tf_rows = _read_csv(tables_dir / "time_factorial.csv")
    ci_rows = _read_csv(tables_dir / "paired_ci.csv")
    ns_rows = _read_csv(tables_dir / "new_seeds.csv")

    counts = state.get("counts", {})
    resources = state.get("resources", {})
    status_tag = "最终报告" if is_final else "阶段性报告（运行中自动更新）"

    lines: List[str] = [
        f"# Night01 实验总结（{status_tag}）",
        "",
        "## 1. 执行概览与资源统计",
        "",
        f"- **批次目录 (`R`)**: `{root_dir}`",
        f"- **开始 / 截止 UTC**: `{state.get('start_utc', '')}` / `{state.get('deadline_utc', '')}`",
        f"- **总耗时**: `{resources.get('elapsed_min', 0.0):.2f}` 分钟",
        f"- **作业统计**: 成功 `{counts.get('succeeded', 0)}` | 失败 `{counts.get('failed', 0)}` | 跳过 `{counts.get('skipped', 0)}` | 总计划 `{counts.get('total', 0)}`",
        f"- **峰值显存**: `{resources.get('peak_vram_mib', 'N/A')}` MiB",
        f"- **新增磁盘占用**: `{resources.get('new_disk_gib', 0.0):.3f}` GiB",
        "",
        "> 说明：以下报告严格区分 **原论文报告值（arXiv:2601.20642v2 Table 1）**、**本轮实测值** 与 **研究假设/解释**。",
        "",
        "## 2. Phase A：主表复现（原论文报告值 vs 本轮实测值）",
        "",
    ]

    if t1_rows:
        lines.extend([
            "| 模型 | n | Seeds | 论文 AUC (报告值) | 本轮实测 AUC (pop std / sample std) | ΔAUC | 论文 TPR@1% (报告值) | 实测 Strict TPR@1% (实际FPR) | 实测 Upstream TPR@1% (实际FPR) | 诊断标记 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in t1_rows:
            s_std = f"{float(r['meas_auc_sample_std']):.4f}" if r.get("meas_auc_sample_std") else "NA"
            st_s_std = f"{float(r['meas_strict_tpr1_sample_std']):.4f}" if r.get("meas_strict_tpr1_sample_std") else "NA"
            ut_s_std = f"{float(r['meas_upstream_tpr1_sample_std']):.4f}" if r.get("meas_upstream_tpr1_sample_std") else "NA"
            lines.append(
                f"| {r['model'].upper()} | {r['n']} | {r['seeds']} | "
                f"{float(r['paper_auc']):.3f} ± {float(r['paper_auc_std']):.3f} | "
                f"{float(r['meas_auc_mean']):.4f} ± {float(r['meas_auc_pop_std']):.4f} (s={s_std}) | "
                f"{float(r['diff_auc_vs_paper']):+.4f} | "
                f"{float(r['paper_tpr1']):.3f} ± {float(r['paper_tpr1_std']):.3f} | "
                f"{float(r['meas_strict_tpr1_mean']):.4f} ± {float(r['meas_strict_tpr1_pop_std']):.4f} (s={st_s_std}, FPR={float(r['meas_strict_actual_fpr_mean']):.4f}) | "
                f"{float(r['meas_upstream_tpr1_mean']):.4f} ± {float(r['meas_upstream_tpr1_pop_std']):.4f} (s={ut_s_std}, FPR={float(r['meas_upstream_actual_fpr_mean']):.4f}) | "
                f"{r['diagnostic_flag']} |"
            )
        lines.append("")
        lines.append("- 注：SD2.0 n=4 主表固定对标 Table 1 的 `0.890 ± 0.009`（原论文附录消融表另列 `0.900`）；原论文未明确 std 分母，故同时报告总体标准差 (`ddof=0`) 与样本标准差 (`ddof=1`)。")
    else:
        lines.append("（Phase A 尚无已验收完成的正式作业。）")

    lines.extend(["", "## 3. Phase B：SD2.0 低噪声余弦方向与消融（实测结果与配对置信区间）", ""])
    if ab_rows:
        ab_grp: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
        for r in ab_rows:
            ab_grp[(r["model"], int(r["n"]), r["variant"])].append(r)
        lines.extend([
            "| 模型 | n | 变体 | Seeds | 实测 AUC 均值 | 实测 Strict TPR@1% 均值 | C_mem 均值 | C_nmem 均值 |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        for (model, n_val, var), grp in sorted(ab_grp.items()):
            lines.append(
                f"| {model.upper()} | {n_val} | `{var}` | {len(grp)} | "
                f"{np.mean([float(x['auc']) for x in grp]):.4f} | "
                f"{np.mean([float(x['strict_tpr1']) for x in grp]):.4f} | "
                f"{np.mean([float(x['C_mem_mean']) for x in grp]):.4f} | "
                f"{np.mean([float(x['C_nmem_mean']) for x in grp]):.4f} |"
            )
    else:
        lines.append("（Phase B 尚无结果。）")

    if ci_rows:
        lines.extend(["", "### 配对分层 Bootstrap 95% 置信区间（B=2000，seed=20270105）", ""])
        lines.extend([
            "| 对比项 | Phase | 模型 | n | ΔStrict TPR@1% (pp) | 95% CI (pp) | ΔAUC | 95% CI | 逐 seed 胜出 (TPR) | 簇数 (mem/nmem) |",
            "|---|---|---|---:|---:|---|---:|---|---|---|",
        ])
        for r in ci_rows:
            tpr_ci = f"[{float(r['tpr_ci_low_pp']):+.2f}, {float(r['tpr_ci_high_pp']):+.2f}]" if r.get("tpr_ci_low_pp") else "未满3 seed"
            auc_ci = f"[{float(r['auc_ci_low']):+.5f}, {float(r['auc_ci_high']):+.5f}]" if r.get("auc_ci_low") else "未满3 seed"
            lines.append(
                f"| `{r['contrast']}` | {r['phase']} | {r['model'].upper()} | {r['n']} | "
                f"{float(r['tpr_diff_pp']):+.2f} | {tpr_ci} | {float(r['auc_diff']):+.5f} | {auc_ci} | "
                f"{r['wins_tpr']}/{r['n_seeds']} (平{r['ties_tpr']}) | {r['n_mem_clusters']}/{r['n_nmem_clusters']} |"
            )
        lines.append("")
        lines.append("- 注：SD2.0 `N - 2C` 负权重来源于此前 n=1 探索观察（已有数据启发）；置信区间仅反映给定噪声 seed 下的 prompt 重采样不确定性，区间跨零或 seed 方向分歧代表证据不足，不能宣称普遍优于原方法。")

    lines.extend(["", "## 4. Phase C：空间局部特征 (P, Q, P-Q) 与跨时间特征 (T)", ""])
    if sp_rows:
        sp_grp: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
        for r in sp_rows:
            sp_grp[(r["model"], int(r["n"]), r["feature"])].append(r)
        lines.extend([
            "| 模型 | n | 特征 | Seeds | 实测 AUC 均值 | 实测 Strict TPR@1% 均值 | P≥0.99 饱和率 (mem/nmem) |",
            "|---|---:|---|---:|---:|---:|---|",
        ])
        for (model, n_val, feat), grp in sorted(sp_grp.items()):
            sat = f"{np.mean([float(x['P_mem_sat_ge_099']) for x in grp]):.3f} / {np.mean([float(x['P_nmem_sat_ge_099']) for x in grp]):.3f}"
            lines.append(
                f"| {model.upper()} | {n_val} | `{feat}` | {len(grp)} | "
                f"{np.mean([float(x['auc']) for x in grp]):.4f} | "
                f"{np.mean([float(x['strict_tpr1']) for x in grp]):.4f} | {sat} |"
            )
    else:
        lines.append("（Phase C 尚无结果。）")

    lines.extend(["", "## 5. Phase D：时间点 (t_low=1 vs 41) 与口径 (exact vs upstream_pipe) 2×2 分解", ""])
    if tf_rows:
        tf_grp: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
        for r in tf_rows:
            tf_grp[(r["model"], int(r["t_low"]), r["score_mode"])].append(r)
        lines.extend([
            "| 模型 | t_low | 口径 | Seeds | AUC 均值 | Strict TPR@1% 均值 | C_auc 均值 | Δtime(41-1,exact) AUC | Δscore(up-ex,L1) AUC | 交互项 AUC |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for (model, tl, sm), grp in sorted(tf_grp.items()):
            dt_v = [float(x["delta_time_exact_auc"]) for x in grp if x.get("delta_time_exact_auc")]
            ds_v = [float(x["delta_score_L1_auc"]) for x in grp if x.get("delta_score_L1_auc")]
            ix_v = [float(x["interaction_auc"]) for x in grp if x.get("interaction_auc")]
            lines.append(
                f"| {model.upper()} | {tl} | `{sm}` | {len(grp)} | "
                f"{np.mean([float(x['auc']) for x in grp]):.4f} | "
                f"{np.mean([float(x['strict_tpr1']) for x in grp]):.4f} | "
                f"{np.mean([float(x['C_auc']) for x in grp]):.4f} | "
                f"{f'{np.mean(dt_v):+.5f}' if dt_v else 'NA'} | "
                f"{f'{np.mean(ds_v):+.5f}' if ds_v else 'NA'} | "
                f"{f'{np.mean(ix_v):+.5f}' if ix_v else 'NA'} |"
            )
        lines.append("")
        lines.append("- 注：`L41 / upstream_pipe` 为本地上游兼容口径，不等同于直接运行原作者仓库。")
    else:
        lines.append("（Phase D 尚未运行或无结果。）")

    lines.extend(["", "## 6. Phase E：SD2.0 新噪声 Seed (101, 103, 107) 独立复核", ""])
    if ns_rows:
        ns_grp: Dict[tuple, List[Dict[str, str]]] = defaultdict(list)
        for r in ns_rows:
            ns_grp[(int(r["n"]), r["variant"])].append(r)
        lines.extend([
            "| n | 变体 | Seeds | 实测 AUC 均值 | 实测 Strict TPR@1% 均值 |",
            "|---:|---|---:|---:|---:|",
        ])
        for (n_val, var), grp in sorted(ns_grp.items()):
            lines.append(
                f"| {n_val} | `{var}` | {len(grp)} | "
                f"{np.mean([float(x['auc']) for x in grp]):.4f} | "
                f"{np.mean([float(x['strict_tpr1']) for x in grp]):.4f} |"
            )
        lines.append("")
        lines.append("- 注：新 seed 结果严格与 Table 1 分列，仅检验噪声稳定性，不代表新增独立提示词测试集。")
    else:
        lines.append("（Phase E 尚未运行或因预算跳过。）")

    # Deviations, failures, skipped, figures
    lines.extend(["", "## 7. 偏差、跳过项、失败记录与图表产物", ""])
    skipped = state.get("skipped_jobs", [])
    failed = state.get("failed_jobs", [])
    if skipped:
        lines.append(f"- **跳过作业 ({len(skipped)})**: " + ", ".join(f"`{x['job_key']}` ({x['reason']})" for x in skipped))
    else:
        lines.append("- **跳过作业**: 无")
    if failed:
        lines.append(f"- **失败作业 ({len(failed)})**: " + ", ".join(f"`{x['job_key']}` ({x['error']})" for x in failed))
    else:
        lines.append("- **失败作业**: 无")

    figs = [f.name for f in sorted(figures_dir.glob("*.pdf"))] if figures_dir.exists() else []
    lines.append(f"- **已生成图表**: {', '.join(f'`figures/{n}`' for n in figs) if figs else '无'}")

    lines.extend([
        "",
        "## 8. 断点续跑命令",
        "",
        "```bash",
        resume_cmd,
        "```",
    ])
    (root_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
