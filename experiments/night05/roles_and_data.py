"""Preflight R4 known-answer checks, prior x_T hash collection, prompt family clustering, role manifests, and external holdouts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from transformers import CLIPTokenizer

from anisotropy_mem.config import MODEL_SPECS, PROMPTS_DIR, load_prompts, make_prompt_id, resolve_model_path
from experiments.night05.common import (
    GAMMA_BY_MODEL,
    R1_DIR,
    R2_DIR,
    R3_DIR,
    R4_DIR,
    SPLIT_SALT_EXT,
    SPLIT_SALT_NEG,
    SPLIT_SALT_POS,
    anon_id,
    atomic_write_csv,
    atomic_write_json,
    build_shingle_index,
    cluster_prompt_families,
    is_near_duplicate_against_index,
    normalize_for_dedup,
    sha256_text,
    strict_load_json,
    tensor_col_hashes_np,
    utc_now_iso,
)
from experiments.night05.metrics import (
    calibrate_conservative_quantile_threshold,
    compute_binary_summary,
    evaluate_fixed_threshold_unlabeled,
)


def _load_tokenizers() -> Tuple[CLIPTokenizer, CLIPTokenizer]:
    t14 = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS["sd14"])) / "tokenizer"))
    t20 = CLIPTokenizer.from_pretrained(str(Path(resolve_model_path(MODEL_SPECS["sd20"])) / "tokenizer"))
    return t14, t20


def _tok_sig(tok: CLIPTokenizer, text: str) -> Tuple[int, bool, str]:
    max_len = int(tok.model_max_length)
    full_ids = tok.encode(text, add_special_tokens=True, truncation=False)
    trunc_ids = full_ids[:max_len]
    return len(full_ids), len(full_ids) > max_len, sha256_text(",".join(str(x) for x in trunc_ids))[:20]


def run_r4_preflight_checks(out_dir: Path) -> Dict[str, Any]:
    """Verify Night05 §1.3 known-answer checks directly from R4 native .npz files and frozen_gates_c1.json."""
    runs_v = R4_DIR / "runs" / "V"
    runs_d = R4_DIR / "runs" / "D"
    gates_c1 = strict_load_json(R4_DIR / "provenance" / "frozen_gates_c1.json")
    split_r4 = strict_load_json(R4_DIR / "split_manifest.json")
    clean_cal_300 = np.array(split_r4["old_nmem_clean_cal_300"], dtype=np.int64)

    res: Dict[str, Any] = {"utc": utc_now_iso(), "checks": []}

    # 1. R4 Phase V: SD20 (12 blocks) and SD14 (8 blocks) H3L1_981 -> F1_v3_981 strict TPR diff + Block 3 diagnosis
    for model, expected_blocks, expected_diff_pp in (("sd20", 12, -2.207), ("sd14", 8, -1.825)):
        blks = sorted(runs_v.glob(f"V_{model}_b*.npz"))
        n_blks = len(blks)
        diffs_pp: List[float] = []
        b3_detail: Optional[Dict[str, Any]] = None
        for p in blks:
            d = np.load(p, allow_pickle=False)
            y = d["labels"]
            s_ref = d["score__H3L1_981"]
            s_dyn = d["score__F1_v3_981"]
            ex_dyn = d["exited__F1_v3_981"].astype(bool)
            bm_r = compute_binary_summary(y, s_ref, 0.01)
            bm_d = compute_binary_summary(y, s_dyn, 0.01)
            diffs_pp.append((bm_d["strict_tpr"] - bm_r["strict_tpr"]) * 100.0)
            if model == "sd20" and p.name == "V_sd20_b03.npz":
                pos = (y == 1)
                p_r = s_ref >= bm_r["threshold"]
                p_d = s_dyn >= bm_d["threshold"]
                # Also check using H3L1's own threshold to separate threshold shift vs gate-induced misses
                p_d_at_ref_th = s_dyn >= bm_r["threshold"]
                missed_exit_own_th = int(np.sum(pos & p_r & (~p_d) & ex_dyn))
                missed_non_exit_own_th = int(np.sum(pos & p_r & (~p_d) & (~ex_dyn)))
                missed_exit_ref_th = int(np.sum(pos & p_r & (~p_d_at_ref_th) & ex_dyn))
                missed_non_exit_ref_th = int(np.sum(pos & p_r & (~p_d_at_ref_th) & (~ex_dyn)))
                b3_detail = {
                    "h3l1_tp": bm_r["tp"],
                    "dyn_tp": bm_d["tp"],
                    "h3l1_th": round(float(bm_r["threshold"]), 6),
                    "dyn_th": round(float(bm_d["threshold"]), 6),
                    "missed_exit_own_th": missed_exit_own_th,
                    "missed_non_exit_own_th": missed_non_exit_own_th,
                    "missed_exit_at_ref_th": missed_exit_ref_th,
                    "missed_non_exit_at_ref_th": missed_non_exit_ref_th,
                    "ok": (bm_r["tp"] == 189 and bm_d["tp"] == 135 and missed_exit_own_th == 54),
                }
        mean_diff_pp = float(np.mean(diffs_pp))
        ok = (n_blks == expected_blocks) and (abs(mean_diff_pp - expected_diff_pp) <= 0.015)
        res["checks"].append({
            "check": f"r4_v_{model}_h3l1_to_f1v3",
            "n_blocks": n_blks,
            "expected_blocks": expected_blocks,
            "recomputed_diff_pp": round(mean_diff_pp, 4),
            "expected_diff_pp": expected_diff_pp,
            "abs_err_pp": round(abs(mean_diff_pp - expected_diff_pp), 4),
            "block3_detail": b3_detail,
            "passed": bool(ok and (b3_detail["ok"] if b3_detail is not None else True)),
        })

    # 2. R4 Phase D: standard_m500 G -> COCO (C_flickr30k) H3L1_981 alert rates (alpha=1%, k=5, strict '>')
    for model, expected_pct in (("sd20", 5.87), ("sd14", 15.55)):
        c_blks = [np.load(p, allow_pickle=False) for p in sorted(runs_d.glob(f"Dcal_G_{model}_b*.npz"))]
        t_blks = [np.load(p, allow_pickle=False) for p in sorted(runs_d.glob(f"Dtest_C_flickr30k_{model}_b*.npz"))]
        cal_scores = np.array([float(c_blks[i % len(c_blks)]["score__H3L1_981"][i]) for i in range(500)], dtype=np.float64)
        cal_info = calibrate_conservative_quantile_threshold(cal_scores, alpha=0.01)
        rates = [evaluate_fixed_threshold_unlabeled(d["score__H3L1_981"], cal_info["threshold"], cal_info["predict_none"])["alert_rate"] for d in t_blks]
        mean_pct = float(np.mean(rates) * 100.0)
        ok = (cal_info["k_order_stat"] == 5) and (abs(mean_pct - expected_pct) <= 0.02)
        res["checks"].append({
            "check": f"r4_d_std_m500_{model}_G_to_COCO_H3L1",
            "m_cal": cal_info["m_cal"],
            "k_order_stat": cal_info["k_order_stat"],
            "recomputed_alert_pct": round(mean_pct, 4),
            "expected_alert_pct": expected_pct,
            "abs_err_pct": round(abs(mean_pct - expected_pct), 4),
            "passed": bool(ok),
        })

    # 3. R4 D-clean gate-isolation audit using exact frozen_gates_c1.json parameters
    # Reconstruct F1_v3_clean200 scores strictly when new gate_th > old gate_th (can only ADD exits from s1 < new_gate)
    for model in ("sd20", "sd14"):
        g_std = gates_c1["models"][model]["F1_v3"]
        g_cln = gates_c1["models"][model]["F1_v3_clean200"]
        gamma = GAMMA_BY_MODEL[model]
        th_old = float(g_std["gate_th"])
        th_new = float(g_cln["gate_th"])
        c_old = float(g_std["exit_c_offset"])
        c_new = float(g_cln["exit_c_offset"])
        can_reconstruct = th_new >= th_old

        def _reconstruct_clean_f1(d: Any) -> Tuple[np.ndarray, int]:
            s1 = d["s1__F1_v3_981"].astype(np.float64)
            orig_sc = d["score__F1_v3_981"].astype(np.float64)
            orig_ex = d["exited__F1_v3_981"].astype(bool)
            new_ex = s1 < th_new
            # Verify monotonicity: no sample that previously exited should now continue
            impossible = int(np.sum(orig_ex & (~new_ex)))
            out_sc = orig_sc.copy()
            # Existing exits update c_offset; newly exited samples become s1 + gamma * c_new
            out_sc[new_ex] = s1[new_ex] + gamma * c_new
            return out_sc, impossible

        c_blks = [np.load(p, allow_pickle=False) for p in sorted(runs_d.glob(f"Dcal_G_{model}_b*.npz"))]
        t_blks = [np.load(p, allow_pickle=False) for p in sorted(runs_d.glob(f"Dtest_C_flickr30k_{model}_b*.npz"))]
        # Old m=300 G -> COCO F1_v3_981
        cal_old_300 = np.array([float(c_blks[i % len(c_blks)]["score__F1_v3_981"][i]) for i in range(300)], dtype=np.float64)
        th_cal_old = calibrate_conservative_quantile_threshold(cal_old_300, alpha=0.01)
        rates_old = [evaluate_fixed_threshold_unlabeled(d["score__F1_v3_981"], th_cal_old["threshold"], th_cal_old["predict_none"])["alert_rate"] for d in t_blks]

        # Reconstructed clean200 m=300 G -> COCO
        imp_total = 0
        cal_new_list = []
        for i in range(300):
            sc_c, imp = _reconstruct_clean_f1(c_blks[i % len(c_blks)])
            imp_total += imp
            cal_new_list.append(float(sc_c[i]))
        th_cal_new = calibrate_conservative_quantile_threshold(np.array(cal_new_list, dtype=np.float64), alpha=0.01)
        rates_new = []
        for d in t_blks:
            sc_t, imp = _reconstruct_clean_f1(d)
            imp_total += imp
            rates_new.append(evaluate_fixed_threshold_unlabeled(sc_t, th_cal_new["threshold"], th_cal_new["predict_none"])["alert_rate"])

        old_pct = float(np.mean(rates_old) * 100.0)
        new_pct = float(np.mean(rates_new) * 100.0)
        ok = can_reconstruct and (imp_total == 0)
        if model == "sd14":
            ok = ok and (abs(old_pct - 10.15) <= 0.05) and (abs(new_pct - 8.95) <= 0.15)
        res["checks"].append({
            "check": f"r4_d_clean_m300_{model}_G_to_COCO_F1v3_gate_audit",
            "gate_th_std": th_old,
            "gate_th_clean200": th_new,
            "exit_c_std": c_old,
            "exit_c_clean200": c_new,
            "can_reconstruct_from_s1": can_reconstruct,
            "impossible_continue_count": imp_total,
            "old_alert_pct": round(old_pct, 4),
            "reconstructed_clean200_alert_pct": round(new_pct, 4),
            "passed": bool(ok),
        })

    res["all_passed"] = all(c["passed"] for c in res["checks"])
    atomic_write_json(out_dir / "provenance" / "r4_preflight_checks.json", res)
    rows = [
        {
            "check": c["check"],
            "passed": c["passed"],
            "summary": json.dumps({k: v for k, v in c.items() if k not in ("check", "passed")}, ensure_ascii=False),
        }
        for c in res["checks"]
    ]
    atomic_write_csv(out_dir / "tables" / "p0_r4_preflight_checks.csv", ["check", "passed", "summary"], rows)
    return res


def collect_prior_xT_hashes(out_dir: Path) -> Set[str]:
    """Collect all x_T column hashes from R1-R4 (starting from R4's manifest + all R4 .npz runs)."""
    hashes: Set[str] = set()
    r4_prior = R4_DIR / "provenance" / "prior_xT_hashes.json"
    if r4_prior.exists():
        d = strict_load_json(r4_prior)
        if isinstance(d, dict):
            for v in d.values():
                if isinstance(v, list):
                    hashes.update(str(x) for x in v)
        elif isinstance(d, list):
            hashes.update(str(x) for x in d)

    # Add all R4 meta col_xT_hashes and npz x_T
    for meta_p in (R4_DIR / "runs").rglob("*.meta.json"):
        try:
            m = strict_load_json(meta_p)
            for h in m.get("col_xT_hashes", []):
                hashes.add(str(h))
        except Exception:
            pass
    for npz_p in (R4_DIR / "runs").rglob("*.npz"):
        try:
            d = np.load(npz_p, allow_pickle=False)
            if "x_T" in d.files:
                hashes.update(tensor_col_hashes_np(d["x_T"]))
        except Exception:
            pass

    atomic_write_json(
        out_dir / "provenance" / "prior_xT_hashes_r1_r4.json",
        {"utc": utc_now_iso(), "count": len(hashes), "hashes": sorted(hashes)},
    )
    return hashes


def _assign_families_to_roles(
    family_keys: List[Tuple[str, List[int]]],
    targets: List[Tuple[str, int]],
    salt: str,
) -> Dict[str, List[int]]:
    """Deterministically hash-sort families by salt and assign intact families to role targets."""
    ordered = sorted(family_keys, key=lambda kv: sha256_text(f"{salt}:{kv[0]}"))
    assigned: Dict[str, List[int]] = {name: [] for name, _ in targets}
    r_idx = 0
    for _fkey, members in ordered:
        while r_idx < len(targets) - 1 and len(assigned[targets[r_idx][0]]) >= targets[r_idx][1]:
            r_idx += 1
        assigned[targets[r_idx][0]].extend(members)
    return assigned


def _split_into_k_folds_by_family(
    indices: Sequence[int],
    family_ids: Sequence[int],
    k: int,
    salt: str,
) -> Dict[int, List[int]]:
    """Deterministic greedy family-intact k-fold split balanced by member count."""
    by_fam: Dict[int, List[int]] = {}
    for idx in indices:
        by_fam.setdefault(int(family_ids[idx]), []).append(int(idx))
    fams = sorted(by_fam.items(), key=lambda kv: ( -len(kv[1]), sha256_text(f"{salt}:{kv[0]}") ))
    folds: Dict[int, List[int]] = {f: [] for f in range(k)}
    for _fid, members in fams:
        best_f = min(range(k), key=lambda f: (len(folds[f]), f))
        folds[best_f].extend(sorted(members))
    return folds


def build_role_and_external_manifests(out_dir: Path) -> Dict[str, Any]:
    """Freeze Night05 §3.1-3.3 prompt family clusters, A-/F-/Q-/A+/F+/Q+ roles, and unused external holdouts."""
    manifest_path = out_dir / "role_manifest.json"
    ext_dir = out_dir / "data_external"
    if manifest_path.exists() and (ext_dir / "source_COCO.json").exists():
        return strict_load_json(manifest_path)

    t14, t20 = _load_tokenizers()

    # Load old prompts
    sd14_mem = load_prompts(PROMPTS_DIR / "sd1_mem.txt")
    sd14_nmem = load_prompts(PROMPTS_DIR / "sd1_nmem.txt")
    sd20_mem = load_prompts(PROMPTS_DIR / "sd2_mem.txt")
    sd20_nmem = load_prompts(PROMPTS_DIR / "sd2_nmem.txt")

    if sd14_nmem != sd20_nmem:
        raise RuntimeError("Expected sd1_nmem and sd2_nmem to be identical 500 shared negatives")

    # 1. Negative prompts (500 shared old_nmem)
    neg_t14 = [_tok_sig(t14, p)[2] for p in sd20_nmem]
    neg_t20 = [_tok_sig(t20, p)[2] for p in sd20_nmem]
    neg_fams = cluster_prompt_families(sd20_nmem, neg_t14, neg_t20, jaccard_th=0.85)
    neg_fam_map: Dict[int, List[int]] = {}
    for i, f in enumerate(neg_fams):
        neg_fam_map.setdefault(f, []).append(i)
    neg_fam_keys = [(f"neg_f{f}_{sha256_text(normalize_for_dedup(sd20_nmem[m[0]]))[:12]}", m) for f, m in neg_fam_map.items()]
    neg_roles = _assign_families_to_roles(
        neg_fam_keys,
        [("A_neg", 64), ("F_neg", 136), ("Q_neg", 300)],
        salt=SPLIT_SALT_NEG,
    )
    # Preserve deterministic hash order inside A_neg so nested prefixes K=4/8/16/32/64 & disjoint A_neg[16:32] are fixed!
    a_neg_ordered = sorted(neg_roles["A_neg"], key=lambda i: sha256_text(f"{SPLIT_SALT_NEG}:anchor:{normalize_for_dedup(sd20_nmem[i])}"))
    f_neg_sorted = sorted(neg_roles["F_neg"])
    q_neg_sorted = sorted(neg_roles["Q_neg"])
    q_neg_3fold = _split_into_k_folds_by_family(q_neg_sorted, neg_fams, k=3, salt=f"{SPLIT_SALT_NEG}:q3fold")

    # 2. Positive prompts (cluster union of sd20_mem + sd14_mem so shared prompts keep identical roles!)
    pos_union_texts: List[str] = []
    pos_norm_to_uid: Dict[str, int] = {}
    sd20_pos_uid: List[int] = []
    sd14_pos_uid: List[int] = []
    for p in sd20_mem:
        nm = normalize_for_dedup(p)
        if nm not in pos_norm_to_uid:
            pos_norm_to_uid[nm] = len(pos_union_texts)
            pos_union_texts.append(p)
        sd20_pos_uid.append(pos_norm_to_uid[nm])
    for p in sd14_mem:
        nm = normalize_for_dedup(p)
        if nm not in pos_norm_to_uid:
            pos_norm_to_uid[nm] = len(pos_union_texts)
            pos_union_texts.append(p)
        sd14_pos_uid.append(pos_norm_to_uid[nm])

    pos_t14 = [_tok_sig(t14, p)[2] for p in pos_union_texts]
    pos_t20 = [_tok_sig(t20, p)[2] for p in pos_union_texts]
    pos_fams_union = cluster_prompt_families(pos_union_texts, pos_t14, pos_t20, jaccard_th=0.85)

    sd20_uid_set = set(sd20_pos_uid)
    sd14_uid_set = set(sd14_pos_uid)
    shared_uids = sd20_uid_set & sd14_uid_set

    # Partition families into shared-containing, sd20-only, sd14-only
    pos_fam_members: Dict[int, List[int]] = {}
    for uid, f in enumerate(pos_fams_union):
        pos_fam_members.setdefault(f, []).append(uid)

    shared_fams, sd20_only_fams, sd14_only_fams = [], [], []
    for f, members in pos_fam_members.items():
        mset = set(members)
        fkey = f"pos_f{f}_{sha256_text(normalize_for_dedup(pos_union_texts[members[0]]))[:12]}"
        if mset & shared_uids:
            shared_fams.append((fkey, members))
        elif mset & sd20_uid_set:
            sd20_only_fams.append((fkey, members))
        else:
            sd14_only_fams.append((fkey, members))

    # Shared positives -> A_pos (~16), F_pos (~30), Q_pos (rest ~126)
    shared_roles = _assign_families_to_roles(
        shared_fams,
        [("A_pos", 16), ("F_pos", 30), ("Q_pos", 9999)],
        salt=f"{SPLIT_SALT_POS}:shared",
    )
    # Unique positives -> fill F_pos to target (~43 for sd20, ~84 for sd14), rest to Q_pos
    sd20_f_need = max(0, 43 - sum(1 for u in shared_roles["F_pos"] if u in sd20_uid_set))
    sd14_f_need = max(0, 84 - sum(1 for u in shared_roles["F_pos"] if u in sd14_uid_set))
    sd20_uniq_roles = _assign_families_to_roles(sd20_only_fams, [("F_pos", sd20_f_need), ("Q_pos", 9999)], salt=f"{SPLIT_SALT_POS}:sd20u")
    sd14_uniq_roles = _assign_families_to_roles(sd14_only_fams, [("F_pos", sd14_f_need), ("Q_pos", 9999)], salt=f"{SPLIT_SALT_POS}:sd14u")

    uid_role: Dict[int, str] = {}
    for rname, ulist in shared_roles.items():
        for u in ulist:
            uid_role[u] = rname
    for rname, ulist in sd20_uniq_roles.items():
        for u in ulist:
            uid_role[u] = rname
    for rname, ulist in sd14_uniq_roles.items():
        for u in ulist:
            uid_role[u] = rname

    # Map back to per-model bank row indices: in R2 banks, rows 0..n_mem-1 are mem, n_mem..n_mem+499 are nmem!
    def _build_model_pos_roles(pos_uids: List[int], model_name: str) -> Dict[str, Any]:
        a_pos = [i for i, u in enumerate(pos_uids) if uid_role[u] == "A_pos"]
        f_pos = [i for i, u in enumerate(pos_uids) if uid_role[u] == "F_pos"]
        q_pos = [i for i, u in enumerate(pos_uids) if uid_role[u] == "Q_pos"]
        # Stable hash order inside A_pos
        a_pos = sorted(a_pos, key=lambda i: sha256_text(f"{SPLIT_SALT_POS}:apos:{normalize_for_dedup(pos_union_texts[pos_uids[i]])}"))
        fam_arr = [pos_fams_union[u] for u in pos_uids]
        q_pos_3fold = _split_into_k_folds_by_family(q_pos, fam_arr, k=3, salt=f"{SPLIT_SALT_POS}:{model_name}:q3fold")
        return {
            "n_mem_total": len(pos_uids),
            "A_pos": a_pos,
            "F_pos": sorted(f_pos),
            "Q_pos": sorted(q_pos),
            "Q_pos_3fold": {str(k): v for k, v in q_pos_3fold.items()},
            "pos_family_ids": fam_arr,
        }

    sd20_pos_info = _build_model_pos_roles(sd20_pos_uid, "sd20")
    sd14_pos_info = _build_model_pos_roles(sd14_pos_uid, "sd14")

    # 3. External holdout pools from R4 local raw files, strictly excluding ALL R1-R4 used prompts
    excl_texts: List[str] = []
    for fname in ("sd1_mem.txt", "sd1_nmem.txt", "sd2_mem.txt", "sd2_nmem.txt", "RV_mem.txt", "RV_nmem.txt"):
        p = PROMPTS_DIR / fname
        if p.exists():
            excl_texts.extend(load_prompts(p))
    # Exclude ALL prompts used in R4 source_G, source_D, source_C_flickr30k
    r4_ext_dir = R4_DIR / "data_external"
    for r4_src in ("source_G.json", "source_D.json", "source_C_flickr30k.json"):
        sp = r4_ext_dir / r4_src
        if sp.exists():
            items = strict_load_json(sp)
            for it in items:
                if isinstance(it, dict) and it.get("prompt"):
                    excl_texts.append(str(it["prompt"]))

    excl_norms: Set[str] = {normalize_for_dedup(t) for t in excl_texts if t}
    excl_t14: Set[str] = {_tok_sig(t14, t)[2] for t in excl_texts if t}
    excl_t20: Set[str] = {_tok_sig(t20, t)[2] for t in excl_texts if t}
    excl_inv, excl_sh = build_shingle_index(excl_texts, k=3)

    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_specs = [
        ("G", r4_ext_dir / "G_gustavosta_prompts_raw.json", "Gustavosta/Stable-Diffusion-Prompts", "license:unknown"),
        ("D", r4_ext_dir / "diffusiondb_prompts_raw.json", "poloclub/diffusiondb", "license:cc0-1.0"),
        ("COCO", r4_ext_dir / "C_coco2017val_prompts_raw.json", "phiyodr/coco2017", "unknown"),
    ]
    ext_summary: Dict[str, Any] = {}
    cross_ext_norms: Set[str] = set()
    cross_ext_t14: Set[str] = set()
    cross_ext_t20: Set[str] = set()

    for dom_name, raw_path, ds_name, lic in ext_specs:
        raw_list: List[str] = strict_load_json(raw_path)
        clean_candidates: List[Dict[str, Any]] = []
        local_inv: Dict[str, List[int]] = {}
        local_sh: List[Set[str]] = []
        counts = {
            "raw_total": len(raw_list),
            "excl_r1_r4_norm_or_tok": 0,
            "excl_r1_r4_neardup": 0,
            "excl_cross_or_local_dup": 0,
            "excl_short": 0,
        }
        # Deterministic hash order BEFORE filtering
        ordered_raw = sorted(
            [(sha256_text(f"{SPLIT_SALT_EXT}:{dom_name}:{p.strip()}"), p.strip()) for p in raw_list if isinstance(p, str) and p.strip()],
            key=lambda x: x[0],
        )
        for _h, txt in ordered_raw:
            nm = normalize_for_dedup(txt)
            if len(nm) < 5:
                counts["excl_short"] += 1
                continue
            l14, tr14, s14 = _tok_sig(t14, txt)
            l20, tr20, s20 = _tok_sig(t20, txt)
            if nm in excl_norms or s14 in excl_t14 or s20 in excl_t20:
                counts["excl_r1_r4_norm_or_tok"] += 1
                continue
            if is_near_duplicate_against_index(txt, excl_inv, excl_sh, threshold=0.85, k=3):
                counts["excl_r1_r4_neardup"] += 1
                continue
            if nm in cross_ext_norms or s14 in cross_ext_t14 or s20 in cross_ext_t20:
                counts["excl_cross_or_local_dup"] += 1
                continue
            if is_near_duplicate_against_index(txt, local_inv, local_sh, threshold=0.85, k=3):
                counts["excl_cross_or_local_dup"] += 1
                continue
            # Keep candidate
            idx_local = len(clean_candidates)
            sh = set()
            from experiments.night05.common import word_shingles
            sh = word_shingles(txt, k=3)
            local_sh.append(sh)
            for g in sh:
                local_inv.setdefault(g, []).append(idx_local)
            cross_ext_norms.add(nm)
            cross_ext_t14.add(s14)
            cross_ext_t20.add(s20)
            clean_candidates.append({
                "anon_id": anon_id(f"ext_{dom_name}", txt),
                "domain": dom_name,
                "prompt": txt,
                "sd14_tok_len": l14,
                "sd14_trunc": tr14,
                "sd14_tok_sig": s14,
                "sd20_tok_len": l20,
                "sd20_trunc": tr20,
                "sd20_tok_sig": s20,
                "family_id": idx_local,  # already deduplicated at Jaccard>=0.85
            })
            if len(clean_candidates) >= 1500:
                break

        n_avail = len(clean_candidates)
        n_cal = min(500, max(0, n_avail - 1000)) if n_avail >= 1200 else min(500, n_avail // 3)
        n_test = min(1000, n_avail - n_cal)
        selected = clean_candidates[: n_cal + n_test]
        for i, item in enumerate(selected):
            item["split"] = "cal" if i < n_cal else "test"
            item["split_idx"] = i if i < n_cal else (i - n_cal)

        atomic_write_json(ext_dir / f"source_{dom_name}.json", selected)
        # Also write anonymous CSV manifest (zero raw text!)
        atomic_write_csv(
            out_dir / "tables" / f"a_ext_{dom_name}_manifest.csv",
            ["anon_id", "domain", "split", "split_idx", "family_id", "sd14_tok_len", "sd14_trunc", "sd20_tok_len", "sd20_trunc"],
            [{k: it[k] for k in ("anon_id", "domain", "split", "split_idx", "family_id", "sd14_tok_len", "sd14_trunc", "sd20_tok_len", "sd20_trunc")} for it in selected],
        )
        ext_summary[dom_name] = {
            "dataset": ds_name,
            "license": lic,
            "origin_status": "R4_raw_pool_unused_resplit_verified_unencoded_in_R4",
            "evidence_tier": "A3_unlabeled_natural",
            "counts": counts,
            "kept_total": len(selected),
            "n_cal": n_cal,
            "n_test": n_test,
            "mean_sd20_tok_len": round(float(np.mean([it["sd20_tok_len"] for it in selected])), 2) if selected else 0.0,
            "sd20_trunc_rate": round(float(np.mean([it["sd20_trunc"] for it in selected])), 4) if selected else 0.0,
            "sha256": sha256_text(json.dumps([it["anon_id"] for it in selected])),
        }

    # Unify external m_cal across all 3 domains
    unified_ext_m_cal = min(v["n_cal"] for v in ext_summary.values())

    manifest = {
        "utc": utc_now_iso(),
        "salts": {"neg": SPLIT_SALT_NEG, "pos": SPLIT_SALT_POS, "ext": SPLIT_SALT_EXT},
        "old_neg_shared": {
            "n_total": len(sd20_nmem),
            "n_families": len(neg_fam_map),
            "A_neg": a_neg_ordered,
            "A_neg_nested_K": {"4": a_neg_ordered[:4], "8": a_neg_ordered[:8], "16": a_neg_ordered[:16], "32": a_neg_ordered[:32], "64": a_neg_ordered[:64]},
            "A_neg_disjoint_16": a_neg_ordered[16:32],
            "F_neg": f_neg_sorted,
            "Q_neg": q_neg_sorted,
            "Q_neg_3fold": {str(k): v for k, v in q_neg_3fold.items()},
            "neg_family_ids": neg_fams,
            "Q_neg_max_fp_1pct": int(np.floor(0.01 * len(q_neg_sorted) + 1e-12)),
            "Q_neg_max_fp_5pct": int(np.floor(0.05 * len(q_neg_sorted) + 1e-12)),
        },
        "old_pos_by_model": {
            "sd20": sd20_pos_info,
            "sd14": sd14_pos_info,
        },
        "external_holdout": {
            "unified_m_cal": unified_ext_m_cal,
            "domains": ext_summary,
        },
    }
    atomic_write_json(manifest_path, manifest)
    return manifest
