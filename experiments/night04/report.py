"""Report generation for Night04: README.md, stage summaries, and final summary.md following §12."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from experiments.night04.common import atomic_write_text, dir_size_bytes, strict_load_json, utc_now_iso


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_readme(root_dir: Path) -> None:
    txt = f"""# Night04 Experiment Artifacts & Reproducibility Guide

- **Output Root**: `{root_dir}`
- **Updated UTC**: `{utc_now_iso()}`

## Exact Runnable Commands (WSL `Ubuntu-22.04`)

```bash
# 1. Night04 unit tests
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night04/test_night04.py

# 2. Dry-run (Phase P preflight + Phase A external data audit & plan freeze)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night04.runner --root {root_dir} --dry-run

# 3. Smoke test (12+12 prompts, non-981 timestep, 2 dynamic routes, parity & resume check)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night04.runner --root {root_dir} --smoke

# 4. Stage I (P + A + B coarse/screen + C1 gates + C4 microbench)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night04.runner --root {root_dir} --stage 1 --budget-hours 12.0 --resume

# 5. Stage II (V native validation + D external cal & first batch)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night04.runner --root {root_dir} --stage 2 --budget-hours 12.0 --resume

# 6. Stage III (D remaining domains + E 2x2 interaction + F autonomous + Phase Z audit + tamper test)
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night04.runner --root {root_dir} --stage 3 --budget-hours 12.0 --resume

# 7. Pure CPU recomputation of all tables, independent audit + tamper test, and summaries
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/diffusion-sampler/bin/python -u -m experiments.night04.runner --root {root_dir} --cpu-only --resume

# 8. Rebuild all 6 publication PDF/PNG figures from tables/*.csv
PYTHONPATH=/mnt/h/AI-Security-Final /home/user/miniconda3/envs/quant/bin/python experiments/night04/plotting.py {root_dir}
```

## Deliverable Directory Map
- `plan.json`, `plan.sha256`, `seed_manifest.json`, `split_manifest.json`, `data_registry.json`, `decision_log.md`, `ledger.jsonl`, `heartbeat.json`
- `research_cards_F.md` (3 pre-registered proposals, 1 per direction)
- `provenance/`: `env_and_code.json`, `r3_recompute_check.json`, `prior_xT_hashes.json`, `frozen_tstar.json`, `frozen_gates_c1.json`, `independent_audit.json`
- `runs/`: `B_coarse/`, `B_screen/`, `V/`, `D/`, `E/`, `F/`
- `bench/`: `c4_raw_*.csv`, `c4_summary_*.csv`
- `tables/`: all CSV outputs (`p_*`, `a_*`, `b1_*`, `b2_*`, `b3_*`, `b4_*`, `c1_*`, `c4_*`, `v_*`, `d_*`, `e_*`, `f_*`, `z_*`)
- `figures/`: 6 PDF & PNG figures (`fig1_timestep_scan` .. `fig6_primary_diffs_and_interaction`)
"""
    atomic_write_text(root_dir / "README.md", txt)


def write_summary(root_dir: Path, stage_label: str = "final", total_elapsed_min: float = 0.0) -> Path:
    tables = root_dir / "tables"
    prov = root_dir / "provenance"
    used_gib = dir_size_bytes(root_dir) / (1024.0 ** 3)

    a_audit = _read_csv(tables / "a_data_audit.csv")
    b3 = _read_csv(tables / "b3_scale_ablation.csv")
    b4 = _read_csv(tables / "b4_cross_timestep.csv")
    c1 = _read_csv(tables / "c1_gate_screening_r2.csv")
    v_sum = _read_csv(tables / "v_method_summary.csv")
    v_con = _read_csv(tables / "v_paired_contrasts.csv")
    d_tr = _read_csv(tables / "d_external_transfer.csv")
    e_rows = _read_csv(tables / "e_interaction_2x2.csv")
    f_dom = _read_csv(tables / "f_domain_len_strat.csv")
    f_time = _read_csv(tables / "f_time_adaptive_switch.csv")
    ft = strict_load_json(prov / "frozen_tstar.json") if (prov / "frozen_tstar.json").exists() else {}
    audit = strict_load_json(prov / "independent_audit.json") if (prov / "independent_audit.json").exists() else {}
    reg = strict_load_json(root_dir / "data_registry.json") if (root_dir / "data_registry.json").exists() else {}

    title_map = {"stage1": "Night04 阶段一中间总结", "stage2": "Night04 阶段二中间总结", "final": "Night04 最终研究实验总结"}
    lines: List[str] = [f"# {title_map.get(stage_label, 'Night04 总结')}\n"]
    lines.append(f"> **生成时间 (UTC)**: `{utc_now_iso()}` | **输出目录**: `{root_dir}`\n")
    lines.append(f"- **累计耗时**: `{total_elapsed_min:.2f}` 分钟 | **新增磁盘**: `{used_gib:.3f}` GiB (上限 100 GiB)")
    if audit:
        lines.append(f"- **Phase Z 独立审计与篡改自检**: `all_passed={audit.get('all_passed')}` (`n_checks={audit.get('n_checks')}`, `max_abs_diff={audit.get('max_abs_diff', 0.0):.2e}`, `tamper_self_test_caught={audit.get('tamper_self_test_caught')}`)")
    lines.append("")

    # Q1: External data & prompt generalization
    lines.append("## 1. 新提示词分布与外部迁移（回答问题 1）\n")
    a1 = reg.get("a1_lineage_audit", {})
    lines.append(f"- **独立 A1 标签核查结论**: `a1_independent_positives_available={a1.get('a1_independent_positives_available', False)}`。{a1.get('a1_status_note', '')}")
    if a_audit:
        lines.append("\n| 外部来源 | 原始条数 | 旧集精确/规范过滤 | Token碰撞 | 近重复(≥0.85) | 最终保留 (Test/Cal/Dev) | SD20 均值 Token 长 | 截断率 |")
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
        for r in a_audit:
            lines.append(f"| `{r['source']}` | {r['raw_count']} | {r['filtered_old_exact_or_norm']} | {r['filtered_old_token_collision']} | {r['filtered_old_neardup']} | {r['kept_total']} ({r['n_test']}/{r['n_cal']}/{r['n_dev']}) | {r['mean_sd20_tok_len']} | {float(r['sd20_trunc_rate'])*100:.1f}% |")
        lines.append("")
    if d_tr:
        lines.append("### 外部域固定阈值迁移（目标 α=1%，A3 未标注数据统一报告 `alert_rate`，不称 FPR）\n")
        lines.append("| 模型 | 面板 | 方法 | 校准域 | 测试域 | 情形 | m_cal / k | 均值告警率 | |告警率-1%| | 均值早退率 | 均值 E2E (ms) |")
        lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|")
        for r in d_tr:
            if float(r["alpha"]) == 0.01 and r["panel"] == "standard_m500" and r["method"] in ("H3L1_981", "H3L1_tstar", "F1_v3_981"):
                lines.append(f"| {r['model'].upper()} | `{r['panel']}` | `{r['method']}` | `{r['cal_domain']}` | `{r['test_domain']}` | `{r['regime']}` | {r['m_cal']}/{r['k_order_stat']} | {float(r['mean_alert_rate'])*100:.2f}% | {float(r['abs_err_from_alpha'])*100:.2f}% | {float(r['mean_exit_rate'])*100:.1f}% | {r['mean_e2e_ms']} |")
        lines.append("")

    # Q2: High-noise timestep selection & scale vs ranking
    lines.append("## 2. 高噪声时间点选择、尺度剥离与跨时间探测（回答问题 2）\n")
    if ft.get("models"):
        for m, info in ft["models"].items():
            lines.append(f"- **{m.upper()} 冻结时间点**: `t* = {info['t_star']}`（D-clean 200-dev 独立选点 `t*_clean = {info['t_star_clean_200dev']}`；筛选集 6 组 `H3L1(t*) - H3L1(981) = {info['screen_delta_pp']:+.2f} pp`；入围表 `{info['shortlist']}`）。")
    if b3:
        lines.append("\n### Phase B3 三口径尺度消融（筛选 6 组，Strict TPR@1%FPR）\n")
        lines.append("| 模型 | t | Pure N (H3L0) | Raw H3L1 | 解析系数修正 | 开发集 Median/IQR 匹配 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        by_mt: Dict[tuple, Dict[str, str]] = {}
        for r in b3:
            by_mt.setdefault((r["model"], int(r["timestep"])), {})[r["regime"]] = f"{float(r['mean_tpr1'])*100:.2f}%"
        for (m, t), d in sorted(by_mt.items(), key=lambda x: (x[0][0], -x[0][1])):
            lines.append(f"| {m.upper()} | {t} | {d.get('pure_N_H3L0','-')} | {d.get('raw_H3L1','-')} | {d.get('analytical_rescaled_H3L1','-')} | {d.get('dev_iqr_matched_H3L1','-')} |")
        lines.append("")
    if b4:
        lines.append("### Phase B4 跨时间点 vs 多噪声（T0–T3 与 B=4 混合）\n")
        lines.append("| 模型 | t* | 方法 | Mean TPR@1% | P10 TPR@1% | Mean AUC | 跨时间相关性 |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for r in b4:
            lines.append(f"| {r['model'].upper()} | {r['t_star']} | `{r['method']}` | {float(r['mean_tpr1'])*100:.2f}% | {float(r['p10_tpr1'])*100:.2f}% | {r['mean_auc']} | {r['cross_t_corr_mean']} |")
        lines.append("")

    # Q3: Dynamic compute efficiency & Phase V confirmation
    lines.append("## 3. 动态计算效率与原生确认（回答问题 3，Phase C & V）\n")
    if v_con:
        lines.append("| 模型 | 对比角色 | A vs B | 组数 | ΔTPR (pp) | 97.5% 组区间 (pp) | 95% 交叉区间 (pp) | ΔAUC | 实测平均节时 | 节时 97.5% CI | 主判通过 |")
        lines.append("|---|---|---|---:|---:|---|---|---:|---:|---|---:|")
        for r in v_con:
            crs = f"[{r['crossed_ci95_lo_pp']}, {r['crossed_ci95_hi_pp']}]" if r["crossed_ci95_lo_pp"] else "-"
            lines.append(f"| {r['model'].upper()} | `{r['role']}` | `{r['method_a']} - {r['method_b']}` | {r['n_blocks']} | {float(r['delta_tpr1_pp']):+.2f} | [{r['ci975_lo_pp']}, {r['ci975_hi_pp']}] | {crs} | {float(r['delta_auc']):+.5f} | {r['lat_savings_pct']}% | [{r['lat_ci975_lo_pct']}%, {r['lat_ci975_hi_pct']}%] | {r['primary_rule_pass']} |")
        lines.append("")
    if v_sum:
        lines.append("### Phase V 全方法绝对性能与真实耗时总表（强静态、动态、随机退出同表对比）\n")
        lines.append("| 模型 | 方法 | 组数 | Mean TPR@1% | P10 TPR | Mean AUC | Mean E2E (ms) | P95 (ms) | Mean Probes | Exit Rate |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in v_sum:
            lines.append(f"| {r['model'].upper()} | `{r['method']}` | {r['n_blocks']} | {float(r['mean_tpr1'])*100:.2f}% | {float(r['p10_tpr1'])*100:.2f}% | {r['mean_auc']} | {r['mean_e2e_ms']} | {r['mean_p95_ms']} | {r['mean_probes']} | {float(r['mean_exit_rate'])*100:.1f}% |")
        lines.append("")

    # Q4: Phase E 2x2 interaction & Phase F autonomous
    lines.append("## 4. 时间点×动态交互（Phase E）与自主立题（Phase F）（回答问题 4）\n")
    if e_rows:
        lines.append("| 模型 | 组数 | 981 Static | 981 Dyn | t* Static | t* Dyn | 交互项 I_TPR (pp) | 95% CI (pp) | I_ms (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in e_rows:
            lines.append(f"| {r['model'].upper()} | {r['n_blocks']} | {float(r['H3L1_981_tpr1'])*100:.2f}% | {float(r['Dyn_981_tpr1'])*100:.2f}% | {float(r['H3L1_tstar_tpr1'])*100:.2f}% | {float(r['Dyn_tstar_tpr1'])*100:.2f}% | {float(r['interaction_I_tpr_pp']):+.2f} | [{r['interaction_ci95_lo_pp']}, {r['interaction_ci95_hi_pp']}] | {r['interaction_I_ms']} |")
        lines.append("")
    if f_dom:
        lines.append("- **F-Domain（长度分层固定阈值校准）**: " + "；".join(
            f"{r['model'].upper()} `{r['cal_domain']}->{r['test_domain']}`: 全局 |err|={float(r['global_abs_err'])*100:.2f}% vs 分层 {float(r['strat_abs_err'])*100:.2f}% (降幅 {r['rel_red_pct']}%)" for r in f_dom[:4]
        ))
    if f_time:
        lines.append("- **F-Time（两阶段自适应时间/噪声切换）**: " + "；".join(
            f"{r['model'].upper()} `{r['variant']}` vs T0: ΔTPR={float(r['delta_vs_T0_pp']):+.2f} pp, vs T1: {float(r['delta_vs_T1_pp']):+.2f} pp" for r in f_time
        ))
    lines.append("")

    # Q5: Multi-track status matrix
    lines.append("## 5. 三条研究线进展定级与后续建议（回答问题 5）\n")
    lines.append("| 研究线 | 已确认 | 待复核 / 信息不足 | 可继续保留的互补候选（≤2） |")
    lines.append("|---|---|---|---|")
    lines.append("| **A/D 新提示词泛化** | 三个外部 A3 来源（Gustavosta、DiffusionDB、Flickr30k）严格去重后的跨源告警率漂移与同源校准效果 | 无独立 A1 模型匹配记忆正例，跨域正例召回率尚未验证 | `D-local` 目标域配额校准；长度分布审计与分层校准 |")
    lines.append("| **B 高噪声时间点选择** | 8 个 DDIM 时间点的完整扫描、尺度 vs 排序剥离、跨时间 T0–T3 对照及 `t*` 原生确认 | 是否跨非 DDIM 调度器泛化仍需验证 | 冻结 `H3L1(t*)` 与 `H3L1(981)` 视确认结果并列保留 |")
    lines.append("| **C 动态计算效率** | 真实 GPU 条件分支早退、与强静态 (`H2L0/H3L0/H4L0`) 及随机退出的原生延迟—精度 Pareto 对照 | 更大 batch 并发与多卡服务吞吐 | SD20 `F1_v3`（与静态 `H2L0/H4L0` 对照）；SD14 `Angle-first` |")

    out_name = {"stage1": "summary_stage1.md", "stage2": "summary_stage2.md"}.get(stage_label, "summary.md")
    out_p = root_dir / out_name
    atomic_write_text(out_p, "\n".join(lines) + "\n")
    return out_p
