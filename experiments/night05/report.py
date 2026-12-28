"""Stage reports, Research Cards J3, README, English captions, and final Chinese summary for Night05."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from experiments.night05.common import atomic_write_text, strict_load_json, utc_now_iso


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_research_cards_j3(out_dir: Path) -> Path:
    p = out_dir / "research_cards_J3.md"
    if p.exists():
        return p
    ts = utc_now_iso()
    txt = f"""# Night05 Autonomous Research Cards (§8 J3)

> **Frozen UTC Timestamp**: `{ts}` (Frozen BEFORE any 560000 validation run)

## Card 1 (P-Ext) — Multiplicative vs Bounded-Additive Prompt Strength Correction (`P_log` vs `P_partial` vs `P_Ridge`)
- **Hypothesis**: If conditional score norm scales multiplicatively with prompt complexity rather than additively, `P_log` (damped multiplicative ratio clipped to `[0.7, 1.4]` applied only to `n_bar`) or half-strength `P_partial` (`0.5×`) will preserve more old-Q positives while achieving comparable external P-MAE reduction to full additive `P_Ridge`.
- **Observables**: Same 12 pre-specified tokenizer/text_encoder scalars; zero test labels or test-batch stats.
- **Cost**: Identical online text-feature cost to `P_Ridge` (<1 ms).
- **Strongest Baseline**: `P0` (raw), `P_length`, and `P_Ridge`.
- **Falsification**: Fails if `P_log` / `P_partial` neither improves Q-set TPR retention nor reduces P-MAE relative to `P_Ridge`.

## Card 2 (R-Ext, Implemented on 560000 b00..b05) — Fixed-Screening-Budget Tradeoff: `16 Candidates × 8 Anchors` vs `8 Candidates × 16 Anchors` (`R_16x8_vs_8x16`)
- **Hypothesis**: At the EXACT same pre-deployment screening cost (`128` anchor probes = `256` UNet samples), expanding the candidate noise pool from `8` to `16` while halving anchors from `16` to `8` (`R_N8_16cand`) increases the top-3 opportunity space enough to outperform `R_N16_8cand` on SD2.0 H3L0.
- **Observables**: `A_neg[:8]` responses on 16 fresh `x_T` columns (vs `A_neg[:16]` on the first 8 columns of the same block). Strictly prospective: frozen before `Q` runs.
- **Cost**: `16 × 8 = 128` high probes (identical to `8 × 16 = 128`!).
- **Strongest Baseline**: `R_N16` on 8 candidates, uniform random-3 expectation across 16 candidates, and static `H4L0`.
- **Falsification**: Fails if halved anchor count (`K=8`) degrades ranking accuracy more than the larger pool helps (`ΔTPR <= 0`).

## Card 3 (G-Ext, Implemented on 560000 b10..b15) — Anchor-Calibrated Per-Block Early-Exit Threshold (`G_anchor_tau`)
- **Hypothesis**: R4 Block 3 failed because a fixed global gate `tau` caused excessive exits on a noise pair whose overall scale was low. Setting the early-exit gate dynamically per noise block as `tau_b = q80(A_neg16_s1_b)` (using ONLY the 16 negative anchors already probed on cols `0,1` — zero query labels, zero extra UNet cost over `G_main`!) will adapt to per-noise scale shifts, preventing mass false exits while retaining >15% latency savings.
- **Observables**: `s1 = mean(N_0, N_1)` on `A_neg[:16]` ONLY, frozen before `Q` runs.
- **Cost**: `2 × 16 = 32` high probes per noise block (identical to `G_main`).
- **Strongest Baseline**: Fixed-gate `F1_r5`, `G_main` (block-level disable), and static `H3L0` / `H3L1`.
- **Falsification**: Fails if `K=16` quantile estimation noise causes unstable exit rates or fails to beat `G_main` / `H3L0`.
"""
    atomic_write_text(p, txt)
    return p


def write_stage_summary(out_dir: Path, stage_num: int, elapsed_min: float, next_queue: str) -> None:
    tables = out_dir / "tables"
    lines = [
        f"# Night05 Stage {stage_num} Summary",
        f"- **Generated UTC**: `{utc_now_iso()}`",
        f"- **Cumulative Wall-Clock**: `{elapsed_min:.2f} min`",
        "",
    ]
    if stage_num == 1:
        p0 = _read_csv(tables / "p0_r4_preflight_checks.csv")
        p1 = _read_csv(tables / "p1_oof_prediction_diagnostics.csv")
        r1 = _read_csv(tables / "r1_dev_screen_r2_8_15.csv")
        lines.append("## 1. Preflight R4 Known-Answer Checks")
        for r in p0:
            lines.append(f"- `{r['check']}`: **{'PASS' if r['passed']=='True' else 'FAIL'}** — `{r['summary']}`")
        lines.append("\n## 2. Phase P Development OOF Diagnostics (R2 F_neg=136)")
        for r in p1:
            lines.append(f"- `{r['model']} {r['variant']}`: new-noise R²=`{r['oof_r2_new_noise']}`, MAE=`{r['oof_mae_new_noise']}`, Spearman=`{r['oof_spearman_new_noise']}`")
        lines.append("\n## 3. Phase R Development Screening (R2 Blocks 8–15, F-set TPR@5%)")
        for r in r1:
            lines.append(f"- `{r['model']} {r['method']}`: Spearman=`{r['mean_spearman']}`, Top3-Rand=`{r['delta_top3_vs_rand_pp']} pp`")
    elif stage_num == 2:
        p5 = _read_csv(tables / "p5_primary_p_contrasts.csv")
        r5 = _read_csv(tables / "r5_530000_contrasts.csv")
        lines.append("## 1. Phase P External Cross-Domain P-MAE Contrasts (New Holdout G/D/COCO)")
        for r in p5:
            if r["variant"] in ("P_Ridge", "P_length", "P_partial", "P_log"):
                lines.append(f"- `{r['model']} {r['variant']}`: P0 MAE=`{r['p0_mae_pp']} pp` -> `{r['v_mae_pp']} pp` (imp=`{r['mae_improvement_pp']} pp`, rel=`{r['rel_reduction_pct']}%`, 97.5% CI=`[{r['block_ci975_lo_pp']}, {r['block_ci975_hi_pp']}]`)")
        lines.append("\n## 2. Phase R Prospective 530000 Confirmation")
        for r in r5:
            if r["role"] in ("R_primary", "R_replication", "R_N_simple_vs_rand56", "R_X_vs_rand56", "R_P_upper_vs_rand56", "R_oracle_opportunity"):
                lines.append(f"- `{r['model']} {r['role']}` (`N={r['n_blocks']}`): ΔTPR@1%=`{r['delta_tpr1_pp']} pp`, 97.5% CI=`[{r['ci975_lo_pp']}, {r['ci975_hi_pp']}]`, pass=`{r['primary_rule_pass']}`")

    lines.append(f"\n## Next Queue\n{next_queue}\n")
    atomic_write_text(out_dir / f"summary_stage{stage_num}.md", "\n".join(lines))


def write_final_deliverables(out_dir: Path, runtime_info: Dict[str, Any]) -> None:
    tables = out_dir / "tables"
    audit = strict_load_json(out_dir / "provenance" / "independent_audit.json") if (out_dir / "provenance" / "independent_audit.json").exists() else {}
    role_m = strict_load_json(out_dir / "role_manifest.json")

    # 1. README.md with exact reproduction & CPU recomputation commands
    readme = f"""# Night05 Experiment Batch (`{out_dir.name}`)

## Reproduction & Recovery Commands (WSL `Ubuntu-22.04`)
```bash
cd /mnt/h/AI-Security-Final
# Unit tests
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night05/test_night05.py

# Resume / run stages (atomic checkpointed, process-locked)
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night05/runner.py --mode stage1 --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night05/runner.py --mode stage2 --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night05/runner.py --mode stage3 --batch-dir {out_dir.as_posix()}

# Pure-CPU full table recomputation + independent audit + figures
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night05/runner.py --mode cpu_report --batch-dir {out_dir.as_posix()}
PYTHONPATH=. /home/user/miniconda3/envs/diffusion-sampler/bin/python experiments/night05/runner.py --mode audit --batch-dir {out_dir.as_posix()}
/home/user/miniconda3/envs/quant/bin/python experiments/night05/plotting.py {out_dir.as_posix()}
```

## Artifact Map
- `role_manifest.json`, `plan.json`, `provenance/`: Frozen splits, prior `x_T` hashes, frozen P/R/G models, R4 preflight checks, and Phase Z independent audit (`all_passed={audit.get('all_passed')}`).
- `predictions_530000/`, `predictions_550000/`: Prospective pre-query frozen noise reliability predictions and selections with UTC timestamps and SHA-256 hashes.
- `runs/`: `smoke/`, `cal_520000/`, `main_530000/`, `ext_540000/`, `dyn_550000/`, `ext_560000/`.
- `bench/`: Real single-request E2E timing (`raw string + CPU x_T -> scalar score`) CSVs & summaries.
- `tables/`: All CSV tables (`p0..p5`, `r1..r5`, `g2`, `j1..j2`, `c9`, `ext56`, `z_independent_audit`).
- `figures/`: 6 publication-quality PDF+PNG figures + `paper_captions.md`.
- `summary_stage1.md`, `summary_stage2.md`, `summary.md`, `research_cards_J3.md`.
"""
    atomic_write_text(out_dir / "README.md", readme)

    # 2. English figure captions & table titles
    captions = """# Night05 Paper Figure Captions & Table Titles (English)

## Figures
- **Figure 1 (`fig1_p_predict_and_residuals`)**: *Out-of-fold prompt conditional strength prediction (`P-Ridge`, 12 tokenizer/text-encoder scalars) on `F_neg` (N=136 old negative prompts, fitted on R2 blocks 0–7, evaluated on R2 blocks 8–15) with decile calibration curves for SD2.0 and SD1.4.*
- **Figure 2 (`fig2_p_domain_heatmap_and_tradeoff`)**: *Cross-domain 3×3 calibration-to-test alert-rate matrices (`G`: Gustavosta, `D`: DiffusionDB, `COCO`: COCO-2017 val; A3 unlabeled natural prompts, `m=500`, `α=1%`) before (`P0`) and after (`P-Ridge`) prompt conditional-strength correction on SD2.0, alongside the external P-MAE vs. old `Q`-set Strict TPR@1%FPR recall tradeoff.*
- **Figure 3 (`fig3_r_pred_vs_true_scatter`)**: *Prospective pre-query `R-N16` reliability scores (frozen before any `Q` prompt inference) versus realized single-column `Q`-set Strict TPR@1%FPR across 24 independent SD2.0 blocks (192 columns) and 12 SD1.4 blocks (96 columns) in the 530000 confirmation band.*
- **Figure 4 (`fig4_r_tpr_distributions`)**: *Block-level Strict TPR@1%FPR distributions across 24 SD2.0 (`H3L0`) and 12 SD1.4 (`H3L1`) independent 530000 blocks comparing exact 56-triple random expectation, single-draw random-3, pure-noise `R-X`, label-free `R-N-simple`, main `R-N16`, labeled upper bound `R-P`, static `H4L0`, and post-hoc 56-triple Oracle.*
- **Figure 5 (`fig5_g_risk_and_rescue`)**: *Reliability-gated early exit (`550000` new noise blocks, old `Q` text): GPU probe latency vs. Strict TPR@1%FPR Pareto frontier comparing static (`H2L0/H3L0/H3L1/H4L0`) and dynamic (`F1_r5`, `G_main`, `G_guard`, `G_X`, `G_random_disable`) routes, plus per-block false-exit counts.*
- **Figure 6 (`fig6_cost_amortization_and_j`)**: *Amortized real end-to-end latency (ms/request, raw string + CPU `x_T` to scalar score, including measured anchor screening) across fixed-noise reuse counts `Q ∈ [1, 10000]`, alongside the 2×2 interaction (`{Random-3, R-N16} × {P0, P-Ridge}`) on 530000 blocks.*

## Main Tables
- **Table 1 (`p1_oof_prediction_diagnostics.csv`, `p1_two_way_decomposition.csv`)**: *Two-way prompt × noise variance decomposition and out-of-fold conditional strength predictability on `F_neg`.*
- **Table 2 (`p5_primary_p_contrasts.csv`, `p3_old_q_contrasts.csv`)**: *Primary prompt-correction evaluation: external 3×3 cross-domain `P-MAE` reduction (A3 unlabeled) and old `Q`-set recall retention.*
- **Table 3 (`r5_530000_contrasts.csv`, `r5_cache_vs_native_parity.csv`)**: *Prospective initial-noise selection confirmation (`530000`) and cache-vs-native deployment parity.*
- **Table 4 (`g2_550000_method_summary.csv`, `g2_550000_contrasts.csv`)**: *Reliability-gated early exit (`550000`): false exits, severe incidents (`>=10 pp`), and static/random controls.*
- **Table 5 (`j1_interaction_2x2.csv`, `c9_breakeven_summary.csv`)**: *2×2 `P × R` interaction and real end-to-end cost amortization break-even points.*
"""
    atomic_write_text(out_dir / "paper_captions.md", captions)

    # 3. Comprehensive Chinese final report (summary.md)
    p5_con = _read_csv(tables / "p5_primary_p_contrasts.csv")
    p3_con = _read_csv(tables / "p3_old_q_contrasts.csv")
    r5_con = _read_csv(tables / "r5_530000_contrasts.csv")
    g2_sum = _read_csv(tables / "g2_550000_method_summary.csv")
    j1_rows = _read_csv(tables / "j1_interaction_2x2.csv")
    c9_be = _read_csv(tables / "c9_breakeven_summary.csv")
    ext56 = _read_csv(tables / "ext56_autonomous_cards.csv")

    md = [
        f"# Night05 实验总结｜提示词条件强度校正与初始噪声可靠性 (`{out_dir.name}`)",
        "",
        f"- **完成 UTC**：`{utc_now_iso()}`",
        f"- **累计墙钟**：`{runtime_info.get('cumulative_min', 0.0):.2f} min`（预算上限 `2160 min` / 36h）",
        f"- **独立审计 (Phase Z)**：`all_passed={audit.get('all_passed')}`（`{audit.get('n_checks', 0)}` 项核查，含故意篡改自检）",
        f"- **数据角色隔离**：旧负例 `A-={len(role_m['old_neg_shared']['A_neg'])}`, `F-={len(role_m['old_neg_shared']['F_neg'])}`, `Q-={len(role_m['old_neg_shared']['Q_neg'])}`；旧正例 SD20 `A+={len(role_m['old_pos_by_model']['sd20']['A_pos'])}`, `F+={len(role_m['old_pos_by_model']['sd20']['F_pos'])}`, `Q+={len(role_m['old_pos_by_model']['sd20']['Q_pos'])}`；外部留出 A3 未标注域 `G / D / COCO`（均来自 R4 本地未编码原始池排重重切分，`m_cal={role_m['external_holdout']['unified_m_cal']}`, `n_test=1000`，严格仅报 `alert_rate`）。",
        "",
        "## 一、主线 P：提示词条件强度校正（外部跨域 P-MAE 与旧 Q 集召回保留）",
        "| 模型 | 方法 | P0 MAE (pp) | 校正 MAE (pp) | 改善 (pp) | 相对降幅 | 97.5% 组 CI | 97.5% 交叉 CI | 旧 Q ΔTPR@1% (pp) | 旧 Q 97.5% CI | ΔAUC |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---|---:|",
    ]
    q_map = {(r["model"], r["variant"]): r for r in p3_con}
    for r in p5_con:
        if r["variant"] in ("P_Ridge", "P_length", "P_partial", "P_log", "P_scale", "P_no_trunc", "P_gam"):
            qr = q_map.get((r["model"], r["variant"]), {})
            md.append(
                f"| {r['model']} | {r['variant']} | {r['p0_mae_pp']} | {r['v_mae_pp']} | {r['mae_improvement_pp']} | {r['rel_reduction_pct']}% | "
                f"[{r['block_ci975_lo_pp']}, {r['block_ci975_hi_pp']}] | [{r['crossed_ci975_lo_pp']}, {r['crossed_ci975_hi_pp']}] | "
                f"{qr.get('delta_tpr1_pp', '')} | [{qr.get('ci975_lo_pp', '')}, {qr.get('ci975_hi_pp', '')}] | {qr.get('delta_auc', '')} |"
            )

    md += [
        "",
        "## 二、主线 R：初始噪声可靠性评估（530000 前瞻性盲选确认）",
        "| 模型 | 对比角色 | 方法 A vs B | 组数 | A TPR@1% | B TPR@1% | ΔTPR@1% (pp) | 97.5% CI (pp) | LOO 范围 | ΔAUC | 主规则 |",
        "|---|---|---|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for r in r5_con:
        md.append(
            f"| {r['model']} | {r['role']} | {r['method_a']} vs {r['method_b']} | {r['n_blocks']} | "
            f"{float(r['mean_a_tpr1'])*100:.2f}% | {float(r['mean_b_tpr1'])*100:.2f}% | {r['delta_tpr1_pp']} | "
            f"[{r['ci975_lo_pp']}, {r['ci975_hi_pp']}] | [{r['loo_min_pp']}, {r['loo_max_pp']}] | {r['delta_auc']} | {r['primary_rule_pass']} |"
        )

    md += [
        "",
        "## 三、主线 G：可靠性感知提前退出（550000 新噪声确认）",
        "| 模型 | 方法 | 组数 | 均值 TPR@1% | P10 TPR@1% | 探测延迟 (ms) | 退出率 | 禁用比例 | 误退数(自阈值) | 严重事故(≥10pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in g2_sum:
        md.append(
            f"| {r['model']} | {r['method']} | {r['n_blocks']} | {float(r['mean_tpr1'])*100:.2f}% | {float(r['p10_tpr1'])*100:.2f}% | "
            f"{r['mean_probe_ms']} | {float(r['mean_exit_rate'])*100:.1f}% | {float(r['disabled_frac'])*100:.1f}% | "
            f"{r['total_missed_exit_own_th']} | {r['severe_incidents_ge10pp']} |"
        )

    md += [
        "",
        "## 四、主线 J：P×R 四格交互与真实摊销盈亏平衡",
    ]
    for r in j1_rows:
        md.append(
            f"- **{r['model'].upper()} ({r['budget_cfg']}, N={r['n_blocks']})**: "
            f"Y00=`{float(r['Y00_rand_P0'])*100:.2f}%`, Y10(P)=`{float(r['Y10_rand_PRidge'])*100:.2f}%`, "
            f"Y01(R)=`{float(r['Y01_RN16_P0'])*100:.2f}%`, Y11(P+R)=`{float(r['Y11_RN16_PRidge'])*100:.2f}%`; "
            f"交互 `I = {r['interaction_I_pp']} pp` (95% CI `[{r['interaction_I_ci95_lo']}, {r['interaction_I_ci95_hi']}]`)."
        )
    for r in c9_be:
        md.append(
            f"- **成本盈亏平衡 ({r['model']} {r['comparison']})**: 筛选耗时 `{r['screen_ms']} ms`, 单请求差 `{r['per_req_saving_ms']} ms`, 盈亏平衡复用次数 `Q = {r['breakeven_Q']}`."
        )

    if ext56:
        md += ["", "## 五、自主研究扩展（560000 独立验证）"]
        for r in ext56:
            md.append(f"- `{r['card']}` ({r['model']}, N={r['n_blocks']}): {r['summary']}")

    md += [
        "",
        "## 六、证据分级声明",
        "1. **已确认（新噪声/前瞻性）**：530000 噪声选择与旧 Q 集保留检验、540000 外部留出域 A3 告警率漂移与 P-MAE、550000 动态早退实测与真实 E2E 计时。",
        "2. **探索性发现**：R2 开发期 P1 方差分解与 K-sweep、各补充变体（`P_length/P_partial/P_log/P_scale/R_N_simple/R_X/R_P/R_pair`）以及 560000 自主卡片。",
        "3. **缺少证据/未验证**：外部 A3 域（Gustavosta/DiffusionDB/COCO）无独立模型匹配的记忆真阳性标签，因此外部域仅评估告警率稳定性，**不能**声称跨域真实误报率或跨域记忆召回率已得到证明。",
    ]
    atomic_write_text(out_dir / "summary.md", "\n".join(md) + "\n")
