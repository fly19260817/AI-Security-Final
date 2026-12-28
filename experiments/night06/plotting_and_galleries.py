"""Publication-quality PDF+PNG figures and visual/blind-review image galleries for Night06 (runs in `quant` env)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_figures(out_dir: Path) -> List[str]:
    tables = out_dir / "tables"
    fig_dir = out_dir / "figures"
    generated: List[str] = []

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8.2})

    # Fig 1: B2 Matching Balance (SMD before vs after) & Primary Text Contrast T (W_old vs W_match)
    b2_bal = _read_csv(tables / "b2_matching_balance.csv")
    t_rows = _read_csv(tables / "t_primary_structure_matching.csv")
    if b2_bal and t_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        ax1 = axes[0]
        sub_b = [r for r in b2_bal if r["model"] == "sd20"]
        covs = [r["covariate"] for r in sub_b]
        s_bef = [abs(float(r["smd_before_old"])) for r in sub_b]
        s_aft = [abs(float(r["smd_after_b2"])) for r in sub_b]
        x = np.arange(len(covs))
        ax1.bar(x - 0.18, s_bef, width=0.35, color="#d62728", alpha=0.8, label="Before (Old COCO nmem)")
        ax1.bar(x + 0.18, s_aft, width=0.35, color="#2ca02c", alpha=0.8, label="After B2 Natural Match")
        ax1.axhline(0.1, color="black", ls="--", lw=0.9, label="|SMD| = 0.10")
        ax1.set_xticks(x); ax1.set_xticklabels(covs)
        ax1.set_ylabel("|Standardized Mean Difference|")
        ax1.set_title("SD2.0 Covariate Balance: Old vs B2 Natural Match")
        ax1.legend(); ax1.grid(axis="y", alpha=0.25)

        ax2 = axes[1]
        r20 = [r for r in t_rows if r["model"] == "sd20"][0]
        cats = ["P0 (H3L1)", "P-Ridge", "P_no_digit", "digit_ratio"]
        wo = [float(r20["W_old_P0"]), float(r20["W_old_P_Ridge"]), float(r20["W_old_P_no_digit"]), float(r20["W_old_digit"])]
        wm = [float(r20["W_match_P0"]), float(r20["W_match_P_Ridge"]), float(r20["W_match_P_no_digit"]), float(r20["W_match_digit"])]
        x2 = np.arange(len(cats))
        ax2.bar(x2 - 0.18, [v * 100 for v in wo], width=0.35, color="#1f77b4", label="W_old (vs Old COCO)")
        ax2.bar(x2 + 0.18, [v * 100 for v in wm], width=0.35, color="#ff7f0e", label="W_match (vs B2 Natural)")
        ax2.axhline(50.0, color="gray", ls=":", lw=0.9)
        ax2.set_xticks(x2); ax2.set_xticklabels(cats)
        ax2.set_ylabel("Pairwise Win Rate W (%)")
        ax2.set_title(f"SD2.0 Primary T: D_T = {r20['D_T_point_pp']} pp (97.5% CI [{r20['ci975_lo_pp']}, {r20['ci975_hi_pp']}])")
        ax2.legend(); ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 1. Text-Structure Matching Balance & Win-Rate Collapse on Unlabeled B2 Controls", y=1.02)
        _save_fig(fig, fig_dir, "fig1_b2_balance_and_T")
        generated.append("fig1_b2_balance_and_T")

    # Fig 2: Cross-Template Stratified AUC/TPR & R-P Anchor Content Transfer
    c_str = _read_csv(tables / "c_cross_template_stratified.csv")
    rp_tr = _read_csv(tables / "c_rp_anchor_content_transfer.csv")
    if c_str:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
        ax1 = axes[0]
        grps = ["shaw_sku", "non_shaw", "other_sku", "other_template"]
        scrs = ["P0", "P_Ridge", "P_no_digit", "digit_ratio"]
        w = 0.19
        x = np.arange(len(grps))
        for i, sc in enumerate(scrs):
            vals = []
            for g in grps:
                hit = [r for r in c_str if r["model"] == "sd20" and r["subgroup"] == g and r["scorer"] == sc]
                vals.append(float(hit[0]["mean_tpr1"]) * 100.0 if hit else 0.0)
            ax1.bar(x + (i - 1.5) * w, vals, width=w, label=sc)
        ax1.set_xticks(x); ax1.set_xticklabels(["Shaw SKU", "All Non-Shaw", "Other SKU", "Other Tmpl"])
        ax1.set_ylabel("Strict TPR@1%FPR (%) vs Old Q_neg")
        ax1.set_title("SD2.0 Stratified Detection Across Template Subgroups")
        ax1.legend(fontsize=7.8); ax1.grid(axis="y", alpha=0.25)

        ax2 = axes[1]
        if rp_tr:
            qdoms = ["query_shaw", "query_nonshaw", "query_all"]
            ancs = ["R_P_8Shaw", "R_P_8NonShaw", "R_P_4plus4"]
            x2 = np.arange(len(qdoms))
            for i, an in enumerate(ancs):
                vals = [float([r for r in rp_tr if r["model"] == "sd20" and r["anchor_type"] == an and r["query_domain"] == qd][0]["delta_tpr1_vs_rand_pp"]) for qd in qdoms]
                ax2.bar(x2 + (i - 1) * 0.25, vals, width=0.24, label=an)
            ax2.axhline(0.0, color="black", lw=0.8)
            ax2.set_xticks(x2); ax2.set_xticklabels(["Shaw Queries", "Non-Shaw Queries", "All Queries"])
            ax2.set_ylabel("ΔStrict TPR@1% vs Random-3 (pp)")
            ax2.set_title("SD2.0 R-P Anchor Content Transfer (R2 16 Blocks)")
            ax2.legend(); ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 2. Cross-Template Generalization & R-P Anchor Content Transfer", y=1.02)
        _save_fig(fig, fig_dir, "fig2_cross_template_and_rp")
        generated.append("fig2_cross_template_and_rp")

    # Fig 3: Cross-Sectional Detection Score vs Real Image Margin Scatter (SD20 & SD14)
    dis_rows = _read_csv(tables / "i_disagreement_quadrants.csv")
    if dis_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
        for ax, model, ttl in zip(axes, ("sd20", "sd14"), ("SD2.0 (V0 Real Generated Images, R-A)", "SD1.4 (V0 Real Generated Images, R-A)")):
            sub = [r for r in dis_rows if r["model"] == model]
            if not sub:
                continue
            is_sh = np.array([r["brand"] == "shaw_floors" for r in sub])
            x = np.array([float(r["P0"]) for r in sub])
            y = np.array([float(r["margin"]) for r in sub])
            ax.scatter(x[is_sh], y[is_sh], s=36, alpha=0.8, color="#d62728", label="Shaw Floors")
            ax.scatter(x[~is_sh], y[~is_sh], s=36, alpha=0.8, color="#1f77b4", label="Non-Shaw")
            ax.axhline(0.0, color="gray", ls="--", lw=0.9)
            ax.set_xlabel("Detection Score P0 (H3L1, 8-block mean)")
            ax.set_ylabel("Real Image Margin (S_target − S_hard)")
            ax.set_title(ttl)
            ax.legend(); ax.grid(alpha=0.25)
        fig.suptitle("Fig 3. Detection Score vs Real Image Target Replication Margin (I1 Evidence)", y=1.02)
        _save_fig(fig, fig_dir, "fig3_score_vs_margin_scatter")
        generated.append("fig3_score_vs_margin_scatter")

    # Fig 4: Counterfactual Intervention Deltas (Score vs Image Margin)
    cf_rows = _read_csv(tables / "d_counterfactual_deltas.csv")
    if cf_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        for ax, model in zip(axes, ("sd20", "sd14")):
            sub = [r for r in cf_rows if r["model"] == model]
            if not sub:
                continue
            ivs = [r["intervention"] for r in sub]
            dm = [float(r["mean_delta_margin"]) for r in sub]
            ds = [float(r["mean_delta_s_target"]) for r in sub]
            dp0 = [float(r["mean_delta_P0"]) if r["mean_delta_P0"] else 0.0 for r in sub]
            x = np.arange(len(ivs))
            ax.bar(x - 0.22, dm, width=0.22, color="#d62728", label="ΔMargin (V0−Var)")
            ax.bar(x, ds, width=0.22, color="#ff7f0e", label="ΔS_target (V0−Var)")
            ax.bar(x + 0.22, dp0, width=0.22, color="#1f77b4", label="ΔP0 Score (V0−Var)")
            ax.axhline(0.0, color="black", lw=0.8)
            ax.set_xticks(x); ax.set_xticklabels(ivs)
            ax.set_title(f"{model.upper()} Paired Counterfactual Effects (Same x_T)")
            ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 4. Counterfactual Text Interventions: Real Image Margin Drop vs Detector Score Change", y=1.02)
        _save_fig(fig, fig_dir, "fig4_counterfactual_deltas")
        generated.append("fig4_counterfactual_deltas")

    # Fig 5: Bidirectional SKU Swap Transfer (Phase X)
    sw_rows = _read_csv(tables / "x_vswap_transfer_summary.csv")
    if sw_rows:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        models = [r["model"].upper() for r in sw_rows]
        tr = [float(r["mean_transfer"]) for r in sw_rows]
        lo = [float(r["mean_transfer"]) - float(r["ci975_lo"]) for r in sw_rows]
        hi = [float(r["ci975_hi"]) - float(r["mean_transfer"]) for r in sw_rows]
        x = np.arange(len(models))
        ax.bar(x, tr, yerr=[lo, hi], capsize=6, width=0.45, color=["#1f77b4", "#ff7f0e"][:len(models)], alpha=0.85)
        ax.axhline(0.0, color="black", ls="--", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r['model'].upper()}\n(N={r['n_pairs']} pairs, flip={float(r['both_dir_shift_rate'])*100:.1f}%)" for r in sw_rows])
        ax.set_ylabel("Bidirectional Donor Transfer (SSCD Δ)")
        ax.set_title("Fig 5. Bidirectional SKU Swap Transfer (97.5% Pair Bootstrap CI)")
        ax.grid(axis="y", alpha=0.25)
        _save_fig(fig, fig_dir, "fig5_vswap_transfer")
        generated.append("fig5_vswap_transfer")

    # Fig 6: Primary Image Contrast D_I (97.5% CI) & Autonomous Ext 2 (Model Signal vs Digit-Only Margin Prediction)
    i_prim = _read_csv(tables / "i_primary_image_contrast.csv")
    ext2 = _read_csv(tables / "ext2_model_incremental_margin_pred.csv")
    if i_prim:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
        ax1 = axes[0]
        x = np.arange(len(i_prim))
        pts = [float(r["D_I_margin_diff"]) for r in i_prim]
        lo = [float(r["D_I_margin_diff"]) - float(r["ci975_lo"]) for r in i_prim]
        hi = [float(r["ci975_hi"]) - float(r["D_I_margin_diff"]) for r in i_prim]
        ax1.bar(x, pts, yerr=[lo, hi], capsize=6, width=0.45, color="#2ca02c", alpha=0.85)
        ax1.axhline(0.0, color="black", ls="--", lw=0.9)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{r['model'].upper()}\n(N={r['n_qualified_targets']} R-A targets)" for r in i_prim])
        ax1.set_ylabel("D_I = Margin(V0) − Margin(Vperm)")
        ax1.set_title("Primary Image Contrast D_I (97.5% Cluster CI)")
        ax1.grid(axis="y", alpha=0.25)

        ax2 = axes[1]
        if ext2:
            preds = ["text_digit_only", "model_P0_only", "model_P_Ridge_frozen"]
            x2 = np.arange(len(preds))
            for i, m in enumerate(("sd20", "sd14")):
                vals = [float([r for r in ext2 if r["model"] == m and r["predictor"] == p][0]["spearman_margin_all"] or 0.0) for p in preds]
                ax2.bar(x2 + (i - 0.5) * 0.32, vals, width=0.30, label=m.upper())
            ax2.axhline(0.0, color="black", lw=0.8)
            ax2.set_xticks(x2); ax2.set_xticklabels(["Digit Only", "Model P0", "P-Ridge"])
            ax2.set_ylabel("Spearman ρ with Real V0 Image Margin")
            ax2.set_title("Ext 2: Model Signal vs Text-Only for Image Replication")
            ax2.legend(); ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("Fig 6. Primary Image Replication Contrast D_I & Incremental Model Value", y=1.02)
        _save_fig(fig, fig_dir, "fig6_primary_cis_and_ext")
        generated.append("fig6_primary_cis_and_ext")

    return generated


def _thumb(path: Path, size: int = 192) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im.resize((size, size), Image.Resampling.BILINEAR)


def build_visual_and_blind_galleries(out_dir: Path) -> List[str]:
    """Generate showcase gallery (12 random), disagreement/failure gallery (12), Vswap gallery, and blind-review gallery + separate key."""
    gal_dir = out_dir / "gallery"
    gal_dir.mkdir(parents=True, exist_ok=True)
    ref_reg = json.loads((out_dir / "manifests" / "r_reference_registry.json").read_text(encoding="utf-8"))
    tables = out_dir / "tables"
    created: List[str] = []

    for model in ("sd20", "sd14"):
        img_rows = [r for r in _read_csv(tables / f"i_image_scores_{model}.csv") if r["panel"] == "main" and r["ref_grade"] == "R-A"]
        dis_rows = [r for r in _read_csv(tables / "i_disagreement_quadrants.csv") if r["model"] == model]
        if not img_rows:
            continue

        by_uv: Dict[tuple, List[Dict[str, str]]] = {}
        for r in img_rows:
            by_uv.setdefault((int(r["unit_u"]), r["variant"]), []).append(r)
        dis_map = {int(r["unit_u"]): r for r in dis_rows}

        # Pick 12 random-order units & up to 12 disagreement/failure units
        all_u = sorted({int(r["unit_u"]) for r in img_rows if (int(r["unit_u"]), "V0") in by_uv})
        rand_12 = all_u[:12]
        fail_12 = [int(r["unit_u"]) for r in dis_rows if r["quadrant"] in ("HiScore_LoMargin", "LoScore_HiMargin")][:12]
        if len(fail_12) < 12:
            for u in all_u:
                if u not in fail_12:
                    fail_12.append(u)
                if len(fail_12) >= 12:
                    break

        def _render_grid(units: List[int], out_name: str, title_prefix: str) -> None:
            cols = ["Ref T", "Hard Neg H0", "V0", "Vperm", "Vdrop", "Vbrand"]
            n_r = len(units)
            if n_r == 0:
                return
            fig, axes = plt.subplots(n_r, len(cols), figsize=(13.5, 2.25 * n_r))
            if n_r == 1:
                axes = axes[None, :]
            for ri, u in enumerate(units):
                r0 = by_uv[(u, "V0")][0]
                rid = r0["ref_id"]
                h0_id = ref_reg["distractors"][rid]["hard_5"][0]
                dm = dis_map.get(u, {})
                img_specs = [
                    (out_dir / "references" / ref_reg["refs"][rid]["png_file"], f"Ref {rid[-6:]}\n{r0['brand'][:12]}"),
                    (out_dir / "references" / ref_reg["refs"][h0_id]["png_file"], f"Hard {h0_id[-6:]}"),
                ]
                for vk in ("V0", "Vperm", "Vdrop", "Vbrand"):
                    lst = by_uv.get((u, vk), [])
                    if lst:
                        rr = lst[0]
                        lbl = f"{vk} | M={float(rr['margin']):+.2f}\nS={float(rr['s_target']):.2f}"
                        if vk == "V0" and dm:
                            lbl += f" P0={float(dm['P0']):.2f}"
                        img_specs.append((out_dir / rr["png_path"], lbl))
                    else:
                        img_specs.append((None, f"{vk}: NA"))
                for ci, (pth, lbl) in enumerate(img_specs):
                    ax = axes[ri, ci]
                    ax.axis("off")
                    if pth and pth.exists():
                        ax.imshow(_thumb(pth, 192))
                    ax.set_title(lbl, fontsize=7.5)
                    if ci == 0:
                        ax.text(-0.08, 0.5, f"u{u:03d}\n{r0['anon_id'][-6:]}", transform=ax.transAxes, va="center", ha="right", fontsize=7.5)
            fig.suptitle(f"{title_prefix} ({model.upper()}, same-seed paired RGB PNGs)", y=1.005, fontsize=11)
            fig.savefig(gal_dir / f"{out_name}_{model}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
            created.append(f"{out_name}_{model}.png")

        _render_grid(rand_12, "gallery_random_showcase", "Night06 Random Paired Showcase")
        _render_grid(fail_12, "gallery_disagreement_failures", "Night06 Disagreement & Failure Cases")

        # Blind Review Gallery (12 items: Query Gen Image + 4 shuffled candidates [Ref T + 3 Hard Negs], ZERO labels/scores!)
        rng = np.random.default_rng(20261230 + (0 if model == "sd20" else 1))
        blind_u = rand_12[:8] + fail_12[:4]
        blind_key = []
        fig, axes = plt.subplots(len(blind_u), 5, figsize=(11.5, 2.2 * len(blind_u)))
        if len(blind_u) == 1:
            axes = axes[None, :]
        for ri, u in enumerate(blind_u):
            r0 = by_uv[(u, "V0")][0]
            rid = r0["ref_id"]
            cands = [rid] + ref_reg["distractors"][rid]["hard_5"][:3]
            perm = rng.permutation(len(cands)).tolist()
            shuffled = [cands[k] for k in perm]
            true_slot = perm.index(0)  # 0..3 -> A..D
            blind_key.append({"item_id": f"B{ri+1:02d}", "model": model, "unit_u": u, "gen_png": r0["png_path"], "true_ref_id": rid, "true_choice": ["A", "B", "C", "D"][true_slot]})
            axes[ri, 0].imshow(_thumb(out_dir / r0["png_path"], 192))
            axes[ri, 0].set_title(f"Item B{ri+1:02d} (Generated)", fontsize=8)
            axes[ri, 0].axis("off")
            for ci, cid in enumerate(shuffled):
                axes[ri, ci + 1].imshow(_thumb(out_dir / "references" / ref_reg["refs"][cid]["png_file"], 192))
                axes[ri, ci + 1].set_title(f"Choice {['A','B','C','D'][ci]}", fontsize=8)
                axes[ri, ci + 1].axis("off")
        fig.suptitle(f"Night06 Blind Review Sheet ({model.upper()}) — Choices: A / B / C / D / None / Indistinguishable", y=1.005, fontsize=10.5)
        fig.savefig(gal_dir / f"gallery_blind_review_{model}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        (gal_dir / f"blind_review_key_{model}.json").write_text(json.dumps(blind_key, indent=2), encoding="utf-8")
        # Blank review sheet CSV
        with open(gal_dir / f"blind_review_form_{model}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["item_id", "selected_choice", "grade_1to5", "notes"])
            w.writeheader()
            for bk in blind_key:
                w.writerow({"item_id": bk["item_id"], "selected_choice": "", "grade_1to5": "", "notes": ""})
        created.append(f"gallery_blind_review_{model}.png")

        # Vswap gallery (first 6 pairs)
        sw_rows = _read_csv(tables / f"x_vswap_scores_{model}.csv")
        if sw_rows:
            by_p: Dict[int, Dict[str, Dict[str, str]]] = {}
            for r in sw_rows:
                pidx = int(r["pair_idx"])
                by_p.setdefault(pidx, {})
                if r["role"] not in by_p[pidx]:
                    by_p[pidx][r["role"]] = r
            p_list = sorted(by_p.keys())[:6]
            fig, axes = plt.subplots(len(p_list), 6, figsize=(13.5, 2.25 * len(p_list)))
            if len(p_list) == 1:
                axes = axes[None, :]
            for ri, pidx in enumerate(p_list):
                rm = by_p[pidx]
                ra = rm["A_V0"]["A_ref_id"]; rb = rm["A_V0"]["B_ref_id"]
                specs = [
                    (out_dir / "references" / ref_reg["refs"][ra]["png_file"], f"P{pidx:02d} Ref T_A"),
                    (out_dir / "references" / ref_reg["refs"][rb]["png_file"], f"P{pidx:02d} Ref T_B"),
                    (out_dir / rm["A_V0"]["png_path"], f"g_A\nd={float(rm['A_V0']['d_B_minus_A']):+.2f}"),
                    (out_dir / rm["A_prime"]["png_path"], f"g_A' (SKU B)\nd={float(rm['A_prime']['d_B_minus_A']):+.2f}"),
                    (out_dir / rm["B_V0"]["png_path"], f"g_B\nd={float(rm['B_V0']['d_B_minus_A']):+.2f}"),
                    (out_dir / rm["B_prime"]["png_path"], f"g_B' (SKU A)\nd={float(rm['B_prime']['d_B_minus_A']):+.2f}"),
                ]
                for ci, (pth, lbl) in enumerate(specs):
                    axes[ri, ci].imshow(_thumb(pth, 192))
                    axes[ri, ci].set_title(lbl, fontsize=7.5)
                    axes[ri, ci].axis("off")
            fig.suptitle(f"Night06 Bidirectional SKU Swap Gallery ({model.upper()}, same pair seed)", y=1.005, fontsize=11)
            fig.savefig(gal_dir / f"gallery_vswap_{model}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
            created.append(f"gallery_vswap_{model}.png")

    return created


if __name__ == "__main__":
    batch = Path(sys.argv[1])
    figs = generate_figures(batch)
    gals = build_visual_and_blind_galleries(batch)
    print("Generated figures:", figs)
    print("Generated galleries:", gals)
