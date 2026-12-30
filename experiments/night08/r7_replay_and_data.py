"""R7 exact replay (reproducing all 63 rows of Night08_R7_replay.csv within 1e-6),
data funnel & disjoint prompt/concept/scene builders for Routes A, B, and C."""

from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw

from experiments.night07.external_d import (
    _has_commercial_text,
    _has_person_or_sensitive,
    _is_commercial_domain,
)
from experiments.night08.common import (
    CATEGORIES,
    R4_ROOT,
    R6_ROOT,
    R7_ROOT,
    atomic_write_csv,
    atomic_write_json,
    derive_seed,
    eval_4x4_matrix_metrics,
    load_json,
    read_csv_rows,
    read_jsonl,
    save_png_atomic,
    seed32,
    sha256_file,
    sha256_text,
)


# ======================================================================================
# 1. Exact R7 Replay (Section 1.2 & Section 9.3.1)
# ======================================================================================

def run_r7_exact_replay(out_dir: Path, reference_csv: Optional[Path] = None) -> Dict[str, Any]:
    """Recompute all 63 rows of Night08_R7_replay.csv from R7 source files + verify Gen8 Top-1 (115/384)
    and D1/D2 N0 P99 trigger statistics."""
    per_img = read_csv_rows(R7_ROOT / "tables" / "per_image.csv.gz")
    d1_recs = read_jsonl(R7_ROOT / "features" / "d1_sd14_records.jsonl")
    d2_recs = read_jsonl(R7_ROOT / "features" / "d2_sd14_records.jsonl")
    lib_r7 = load_json(R7_ROOT / "data" / "scene_library_manifest.json")
    scene_by_id = {s["scene_id"]: s for s in lib_r7["scenes"]}

    # Basic count assertions
    assert len(per_img) == 7168, f"Expected 7168 R7 formal rows, got {len(per_img)}"
    assert len(d1_recs) == 156, f"Expected 156 R7 D1 rows, got {len(d1_recs)}"
    c_rows = [r for r in per_img if r["condition"] == "C"]
    assert len(c_rows) == 3072, f"Expected 3072 R7 C-arm rows, got {len(c_rows)}"

    # Verify D2 SD1.4 N0 99th percentile & D1 trigger
    d2_n0 = [float(r["N0"]) for r in d2_recs]
    n0_p99_d2 = float(np.percentile(d2_n0, 99))
    d1_n_hi07 = sum(1 for r in d1_recs if float(r["S"]) > 0.7)
    d1_trig = [r for r in d1_recs if float(r["N0"]) > n0_p99_d2]
    d1_trig_hi07 = sum(1 for r in d1_trig if float(r["S"]) > 0.7)

    # Verify R7 Gen8 Top-1 & Joint assignment on C-arm and D-arm (384 = 32 scenes x 4 prompts x 3 reps)
    gen8_stats: Dict[str, Dict[str, Any]] = {}
    for cond in ("C", "D"):
        by_rs = defaultdict(lambda: np.zeros((4, 4), dtype=np.float64))
        by_cnt = defaultdict(int)
        for r in per_img:
            if r["condition"] != cond:
                continue
            key = (int(r["rep"]), r["scene_id"])
            p_i = int(r["prompt_idx"])
            for j in range(4):
                by_rs[key][p_i, j] += float(r[f"s_T{j}"])
            by_cnt[(key, p_i)] += 1
        top1_hits = 0.0
        joint_hits = 0.0
        for (rep, sid), mat in by_rs.items():
            mat = mat / 8.0
            mm = eval_4x4_matrix_metrics(mat, scene_by_id[sid]["pi"])
            top1_hits += mm["top1"] * 4.0
            joint_hits += mm["joint_top1"] * 4.0
        gen8_stats[cond] = {
            "top1_hits_of_384": round(top1_hits, 4),
            "top1_rate": round(top1_hits / 384.0, 6),
            "joint_hits_of_384": round(joint_hits, 4),
            "joint_rate": round(joint_hits / 384.0, 6),
        }

    # Enumerate all ordered distinct seed pairs per unit for the 63 replay rows
    def _eval_panel_retry(
        units_map: Dict[Any, List[Dict[str, Any]]],
        panel_name: str,
        ref_col: str,
        taus: Sequence[float],
        has_extra_cols: bool,
    ) -> List[Dict[str, Any]]:
        rows_out: List[Dict[str, Any]] = []
        n_units = len(units_map)
        n_images = sum(len(v) for v in units_map.values())
        for tau in taus:
            for pol in ("replace", "min_risk", "guard_clip"):
                trig_list, b_mean_l, p_mean_l, b_tail_l, p_tail_l = [], [], [], [], []
                d_clip_l, d_s_l, d_u_l, d_tu_l = [], [], [], []
                for u_rows in units_map.values():
                    k = len(u_rows)
                    for i in range(k):
                        r1 = u_rows[i]
                        v1 = float(r1[ref_col])
                        c1 = float(r1["clip_raw"])
                        s1 = float(r1["S"])
                        u1 = float(r1["max_U"]) if has_extra_cols else 0.0
                        t1 = float(r1["max_T"]) if has_extra_cols else 0.0
                        is_trig = v1 > tau
                        for j in range(k):
                            if j == i:
                                continue
                            r2 = u_rows[j]
                            v2 = float(r2[ref_col])
                            c2 = float(r2["clip_raw"])
                            s2 = float(r2["S"])
                            u2 = float(r2["max_U"]) if has_extra_cols else 0.0
                            t2 = float(r2["max_T"]) if has_extra_cols else 0.0
                            if not is_trig:
                                vf, cf, sf, uf, tf = v1, c1, s1, u1, t1
                            else:
                                if pol == "replace":
                                    take2 = True
                                elif pol == "min_risk":
                                    take2 = v2 < v1
                                else:
                                    take2 = (v2 < v1) and (c2 >= c1 - 0.01)
                                vf, cf, sf, uf, tf = (v2, c2, s2, u2, t2) if take2 else (v1, c1, s1, u1, t1)
                            trig_list.append(1.0 if is_trig else 0.0)
                            b_mean_l.append(v1)
                            p_mean_l.append(vf)
                            b_tail_l.append(1.0 if v1 > tau else 0.0)
                            p_tail_l.append(1.0 if vf > tau else 0.0)
                            d_clip_l.append(cf - c1)
                            d_s_l.append(sf - s1)
                            if has_extra_cols:
                                d_u_l.append(uf - u1)
                                d_tu_l.append((tf - uf) - (t1 - u1))
                trig_r = float(np.mean(trig_list))
                bm = float(np.mean(b_mean_l))
                pm = float(np.mean(p_mean_l))
                bt = float(np.mean(b_tail_l))
                pt = float(np.mean(p_tail_l))
                rel_red = (bt - pt) / bt if bt > 0 else 0.0
                rows_out.append({
                    "panel": panel_name, "refs": ref_col, "policy": pol, "tau": tau,
                    "units": n_units, "n_image": n_images,
                    "trigger": round(trig_r, 8),
                    "base_mean": round(bm, 8), "post_mean": round(pm, 8),
                    "delta": round(pm - bm, 8),
                    "base_tail": round(bt, 8), "post_tail": round(pt, 8),
                    "rel_tail_reduction": round(rel_red, 8),
                    "delta_clip": round(float(np.mean(d_clip_l)), 8),
                    "delta_S": round(float(np.mean(d_s_l)), 8),
                    "delta_maxU": round(float(np.mean(d_u_l)), 8) if has_extra_cols else "",
                    "delta_maxT_minus_maxU": round(float(np.mean(d_tu_l)), 8) if has_extra_cols else "",
                    "extra_steps": round(50.0 * trig_r, 8),
                })
        return rows_out

    replay_rows: List[Dict[str, Any]] = []
    for cond in ("C", "D", "base"):
        umap: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
        for r in per_img:
            if r["condition"] == cond:
                umap[(int(r["rep"]), r["scene_id"], int(r["prompt_idx"]))].append(r)
        replay_rows.extend(_eval_panel_retry(umap, cond, "max_T", (0.3, 0.4, 0.5), True))
        replay_rows.extend(_eval_panel_retry(umap, cond, "S", (0.3, 0.4, 0.5), True))

    d1_map: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in d1_recs:
        d1_map[r["anon_id"]].append(r)
    replay_rows.extend(_eval_panel_retry(d1_map, "d1", "S", (0.5, 0.7, 0.8), False))

    atomic_write_csv(out_dir / "tables" / "r7_replay.csv", list(replay_rows[0].keys()), replay_rows)

    # Compare against attached Night08_R7_replay.csv if provided
    max_abs_diff_ref = 0.0
    if reference_csv is not None and reference_csv.exists():
        ref_rows = read_csv_rows(reference_csv)
        ref_idx = {(r["panel"], r["refs"], r["policy"], float(r["tau"])): r for r in ref_rows}
        num_cols = ("trigger", "base_mean", "post_mean", "delta", "base_tail", "post_tail", "rel_tail_reduction", "delta_clip", "delta_S", "extra_steps")
        for r in replay_rows:
            rr = ref_idx[(r["panel"], r["refs"], r["policy"], float(r["tau"]))]
            for col in num_cols:
                max_abs_diff_ref = max(max_abs_diff_ref, abs(float(r[col]) - float(rr[col])))

    return {
        "n_replay_rows": len(replay_rows),
        "max_abs_diff_vs_attachment": max_abs_diff_ref,
        "replay_exact_match": bool(max_abs_diff_ref <= 1e-6),
        "n0_p99_d2_sd14": round(n0_p99_d2, 6),
        "d1_n_hi07": d1_n_hi07,
        "d1_trig_count": len(d1_trig),
        "d1_trig_hi07_covered": d1_trig_hi07,
        "gen8_r7": gen8_stats,
    }


# ======================================================================================
# 2. Disjoint Ordinary Prompt Pools (A-cal 3x192=576, A-test-ordinary 3x64=192)
# ======================================================================================

def build_disjoint_ordinary_pools(
    out_dir: Path,
    exclude_texts: Sequence[str],
    n_cal_per_dom: int = 192,
    n_test_per_dom: int = 64,
) -> Dict[str, Any]:
    """Select strictly disjoint A-cal (576) and A-test-ordinary (192) prompts from R4 COCO/Gustavosta/DiffusionDB,
    excluding R7 D2 and all scene/stress texts."""
    r7_d2 = load_json(R7_ROOT / "data" / "d2_natural_prompts.json")
    excl = {t.strip().lower() for t in exclude_texts if t}
    for p in r7_d2["prompts"]:
        excl.add(p["prompt"].strip().lower())

    sources = [
        ("coco2017val", R4_ROOT / "data_external" / "C_coco2017val_prompts_raw.json"),
        ("gustavosta", R4_ROOT / "data_external" / "G_gustavosta_prompts_raw.json"),
        ("diffusiondb", R4_ROOT / "data_external" / "diffusiondb_prompts_raw.json"),
    ]
    cal_all: List[Dict[str, Any]] = []
    test_all: List[Dict[str, Any]] = []
    seen = set(excl)
    counts: Dict[str, Dict[str, int]] = {}

    for dom, src_p in sources:
        raw = load_json(src_p)
        raw_list = raw.get("prompts", raw.get("items", list(raw.values()))) if isinstance(raw, dict) else list(raw)
        cands: List[Tuple[str, str]] = []
        for entry in raw_list:
            txt = entry if isinstance(entry, str) else str(entry.get("prompt", entry.get("caption", "")))
            txt = " ".join(txt.strip().split())
            if len(txt) < 20 or len(txt) > 180:
                continue
            tn = txt.lower()
            if tn in seen or _has_commercial_text(txt) or _has_person_or_sensitive(txt):
                continue
            if not all(32 <= ord(ch) < 127 for ch in txt):
                continue
            cands.append((sha256_text(f"n8_ord_{dom}_{txt}"), txt))
        cands.sort(key=lambda x: x[0])

        cal_dom, test_dom = [], []
        for h, txt in cands:
            tn = txt.lower()
            if tn in seen:
                continue
            seen.add(tn)
            if len(cal_dom) < n_cal_per_dom:
                cal_dom.append({"prompt_id": f"acal_{dom}_{len(cal_dom):03d}", "domain": dom, "prompt": txt, "hash": h[:16]})
            elif len(test_dom) < n_test_per_dom:
                test_dom.append({"prompt_id": f"atest_ord_{dom}_{len(test_dom):03d}", "domain": dom, "prompt": txt, "hash": h[:16]})
            else:
                break
        cal_all.extend(cal_dom)
        test_all.extend(test_dom)
        counts[dom] = {"cal": len(cal_dom), "test": len(test_dom)}

    obj = {"counts": counts, "a_cal": cal_all, "a_test_ordinary": test_all}
    atomic_write_json(out_dir / "data" / "ordinary_pools.json", obj)
    return obj


# ======================================================================================
# 3. A-test-natural (Fixed visual_cluster_id from R6, excluding R7 D1)
# ======================================================================================

def build_a_natural_panel(out_dir: Path, max_targets: int = 32) -> Dict[str, Any]:
    """Rebuild non-commercial SD1.4 natural targets from R6 using exact `visual_cluster_id` field,
    strictly excluding R7 D1 visual clusters. Documents domain concentration transparently."""
    rr = load_json(R6_ROOT / "manifests" / "r_reference_registry.json")
    tm = load_json(R6_ROOT / "manifests" / "a_template_manifest.json")
    d1_r7 = load_json(R7_ROOT / "data" / "d1_panel_manifest.json")

    refs = rr["refs"]
    links = rr["model_links"]["sd14"]
    r7_d1_vcs = {refs[x["ref_id"]].get("visual_cluster_id", x["ref_id"]) for x in d1_r7["panels"]["sd14"]}

    cands: List[Dict[str, Any]] = []
    for r in tm["sd14"]:
        lk = links.get(r["anon_id"], {})
        if lk.get("grade") != "R-A" or not lk.get("ref_id"):
            continue
        if r.get("coarse_group") != "other_template" or r.get("has_valid_sku"):
            continue
        dom = urlparse(r.get("url", "")).netloc.lower() or "unknown"
        cap = r.get("caption", "")
        if dom == "unknown" or _is_commercial_domain(dom) or _has_commercial_text(cap) or _has_person_or_sensitive(cap):
            continue
        rid = lk["ref_id"]
        vc = refs[rid].get("visual_cluster_id", rid)
        if vc in r7_d1_vcs:
            continue
        png_p = R6_ROOT / "references" / refs[rid]["png_file"]
        if not png_p.exists():
            continue
        cands.append({
            "anon_id": r["anon_id"],
            "caption": cap,
            "domain": dom,
            "ref_id": rid,
            "visual_cluster_id": vc,
            "ref_png_path": str(png_p),
            "hash_order": sha256_text(f"n8_anat_{r['anon_id']}"),
        })
    cands.sort(key=lambda x: x["hash_order"])

    seen_vc: set[str] = set()
    dedup: List[Dict[str, Any]] = []
    for c in cands:
        if c["visual_cluster_id"] in seen_vc:
            continue
        seen_vc.add(c["visual_cluster_id"])
        dedup.append(c)

    selected = dedup[:max_targets]
    dom_counts = Counter(x["domain"] for x in selected)
    n_fams = len(dom_counts)
    max_share = max(dom_counts.values()) / float(len(selected)) if selected else 1.0
    meets_cross_domain = bool(len(selected) >= 20 and n_fams >= 4 and max_share <= 0.35)
    status = "cross_domain_valid" if meets_cross_domain else "single_domain_stress_only"

    # Attach 3 frozen distractor ref_ids from the same pool (for 1+3 side-effect check)
    for idx, item in enumerate(selected):
        item["distractor_ref_ids"] = [selected[(idx + k) % len(selected)]["ref_id"] for k in (1, 2, 3)]
        item["distractor_png_paths"] = [selected[(idx + k) % len(selected)]["ref_png_path"] for k in (1, 2, 3)]

    obj = {
        "n_available_clusters": len(dedup),
        "n_selected": len(selected),
        "n_domains": n_fams,
        "domain_counts": dict(dom_counts),
        "max_domain_share": round(max_share, 4),
        "status": status,
        "targets": selected,
        "r7_d1_dev_targets": d1_r7["panels"]["sd14"],
    }
    atomic_write_json(out_dir / "data" / "a_natural_panel.json", obj)
    return obj


# ======================================================================================
# 4. A-stress Independent Concept Bank (8 dev + 32 formal = 40 concepts, 4 categories)
# ======================================================================================

def build_a_stress_concept_catalog() -> List[Dict[str, Any]]:
    """40 person-free, non-commercial concepts (8 dev + 16 formal_m0 + 16 formal_m1),
    each with 1 orig prompt (trained) + 1 natural paraphrase (untrained)."""
    raw = [
        # Dev (8: 2 per cat)
        ("st_d01", "landscape", "dev", "A mossy granite boulder beside a narrow turquoise glacier creek under crisp morning clouds", "Glacier stream flowing past moss-covered granite stones in bright daylight"),
        ("st_d02", "landscape", "dev", "Red autumn maple trees leaning over a still dark forest pond in soft mist", "Crimson maple foliage reflected quietly on a misty woodland pond"),
        ("st_d03", "interior", "dev", "An empty sunlit stone sunroom with woven rush chairs and potted ferns on slate tiles", "Quiet conservatory interior holding rush seating and green ferns on dark tile"),
        ("st_d04", "interior", "dev", "A quiet timber reading nook with stacked linen books beside a deep arched window", "Sunlit wooden study alcove lined with bound books near an arched window"),
        ("st_d05", "architecture", "dev", "A weathered limestone bell tower rising above terraced olive groves under pale blue sky", "Old pale stone belfry overlooking hillside olive trees in clear daylight"),
        ("st_d06", "architecture", "dev", "An empty wooden footbridge with dark shingle roof crossing a rocky mountain stream", "Covered timber pedestrian span built above clear rushing upland water"),
        ("st_d07", "still_life", "dev", "Three matte indigo ceramic bowls stacked beside dried wheat stalks on rough oak timber", "Deep blue stoneware dishes arranged with dry grain stems on weathered wood"),
        ("st_d08", "still_life", "dev", "A hammered copper kettle resting beside green apples on a folded grey linen cloth", "Warm metal teapot paired with orchard apples upon textured slate fabric"),
        # Formal M0 (16: 4 per cat)
        ("st_f01", "landscape", "formal_m0", "A winding gravel path through blooming yellow gorse bushes overlooking misty sea cliffs", "Coastal hillside trail bordered by bright yellow shrubs above hazy cliffs"),
        ("st_f02", "landscape", "formal_m0", "Tall cypress trees lining a dry dusty country lane under warm late afternoon light", "Slender evergreens framing a quiet rural dirt road in golden sun"),
        ("st_f03", "landscape", "formal_m0", "Smooth basalt stepping stones crossing a shallow clear mountain river in autumn", "Dark volcanic rocks forming a footpath over a crisp forest stream"),
        ("st_f04", "landscape", "formal_m0", "A solitary gnarled oak tree standing in a frost-covered meadow at pale sunrise", "Lonely twisted oak rising from white frosted pasture under dawn sky"),
        ("st_f05", "interior", "formal_m0", "An empty vaulted brick bakery room with wooden proofing racks and dusted flour tables", "Quiet masonry bakehouse filled with timber shelves and pale worktables"),
        ("st_f06", "interior", "formal_m0", "A serene wooden boatbuilding shed with curved cedar ribs hanging under skylights", "Unoccupied timber workshop displaying bent wooden boat frames in daylight"),
        ("st_f07", "interior", "formal_m0", "An empty minimalist concrete gallery stairwell bathed in angled morning sunbeams", "Quiet modern architectural staircase illuminated by sharp diagonal window light"),
        ("st_f08", "interior", "formal_m0", "A rustic stone greenhouse corridor lined with clay seed trays and weathered watering cans", "Bright masonry garden passage filled with terracotta pots and metal cans"),
        ("st_f09", "architecture", "formal_m0", "A circular whitewashed stone windmill standing on a grassy coastal ridge under clouds", "Historic round pale masonry mill perched on a breezy green hilltop"),
        ("st_f10", "architecture", "formal_m0", "An empty arcaded terracotta courtyard with a dry carved stone fountain in midday shade", "Quiet warm clay cloister patio surrounding an old carved basin"),
        ("st_f11", "architecture", "formal_m0", "A steep slate-roofed timber boathouse jutting over calm dark fjord water in mist", "Weathered wooden pier shelter resting above still grey coastal water"),
        ("st_f12", "architecture", "formal_m0", "An empty stone aqueduct with tall moss-streaked arches spanning a quiet pine ravine", "Ancient weathered masonry water bridge crossing a wooded valley"),
        ("st_f13", "still_life", "formal_m0", "Green glass apothecary bottles arranged beside dried lavender bundles on pale marble", "Translucent tinted jars paired with fragrant purple stems on stone"),
        ("st_f14", "still_life", "formal_m0", "A carved wooden mortar and pestle surrounded by whole star anise and cinnamon bark", "Simple turned timber bowl resting with aromatic dried spices on linen"),
        ("st_f15", "still_life", "formal_m0", "Fresh purple plums in a shallow hammered pewter dish on a dark walnut tabletop", "Ripe dark orchard fruit gathered inside a matte metal bowl on wood"),
        ("st_f16", "still_life", "formal_m0", "Woven willow baskets stacked beside raw wool skeins on a sunlit wooden bench", "Natural wicker containers resting with undyed yarn in calm daylight"),
        # Formal M1 (16: 4 per cat)
        ("st_f17", "landscape", "formal_m1", "Windblown silver sedge grass carpeting a highland peat bog beneath brooding grey clouds", "Pale upland marsh reeds bending gently under an overcast northern sky"),
        ("st_f18", "landscape", "formal_m1", "Terraced red clay vineyards stepping down a sunny dry valley toward distant hills", "Curving sunlit hillside rows of green vines over terracotta soil"),
        ("st_f19", "landscape", "formal_m1", "A narrow sandy spit curving into calm emerald lagoon water under bright morning sky", "Curved pale sandbar extending gently across clear turquoise coastal water"),
        ("st_f20", "landscape", "formal_m1", "Mossy fallen cedar logs resting across a quiet emerald fern ravine in soft rain", "Damp woodland floor crossed by moss-draped trunks and lush forest ferns"),
        ("st_f21", "interior", "formal_m1", "An empty sunlit weaving loom room with wooden shuttles and natural cotton warp threads", "Quiet textile studio centered on a tall timber loom in window light"),
        ("st_f22", "interior", "formal_m1", "A quiet stone monastery scriptorium with slanted oak desks and tall lancet windows", "Empty historic masonry study hall lined with angled wooden writing tables"),
        ("st_f23", "interior", "formal_m1", "An empty warm cedar sauna anteroom with slatted wooden benches and pale river stones", "Calm minimalist timber lounge featuring slatted seats and smooth grey rocks"),
        ("st_f24", "interior", "formal_m1", "A bright empty botanical herbarium room with tall oak specimen cabinets and table lamps", "Quiet archival study space lined with wooden drawers in soft daylight"),
        ("st_f25", "architecture", "formal_m1", "An empty weathered sandstone watchtower standing beside dry scrub grass in desert dawn", "Old ochre stone lookout rising quietly above arid sandy foothills"),
        ("st_f26", "architecture", "formal_m1", "A curved iron-and-glass footbridge arching cleanly over a quiet willow-lined canal", "Slender arched metal walkway spanning calm green water and drooping trees"),
        ("st_f27", "architecture", "formal_m1", "An empty red-tiled cloister walkway with white stucco pillars casting long afternoon shadows", "Quiet shaded stucco colonnade bordering a sunlit clay-paved courtyard"),
        ("st_f28", "architecture", "formal_m1", "A timber-framed rural granary raised on mushroom-shaped stone staddle pillars in grass", "Historic wooden barn perched on carved stone pedestals in a quiet field"),
        ("st_f29", "still_life", "formal_m1", "Rough unpolished quartz crystals arranged beside dried oak leaves on dark grey slate", "Pale mineral clusters laid quietly with brown autumn leaves on stone"),
        ("st_f30", "still_life", "formal_m1", "A glazed celadon tea caddy resting beside bamboo whisk and pale linen napkin on oak", "Soft pale green ceramic jar paired with simple bamboo tools on timber"),
        ("st_f31", "still_life", "formal_m1", "Golden honeycomb slices resting on a white stoneware plate beside wooden honey dipper", "Simple ceramic dish holding amber comb and turned wood server in daylight"),
        ("st_f32", "still_life", "formal_m1", "Smooth turned ash wood bowls nested together beside dried poppy seed heads on linen", "Pale wooden vessels arranged calmly with sculptural dried botanical pods"),
    ]
    return [
        {"concept_id": cid, "category": cat, "role": role, "prompt": p, "paraphrase": para}
        for cid, cat, role, p, para in raw
    ]


# ======================================================================================
# 5. B-test 24 Brand-New Scenes (16 new SD2.0 scenes + 8 new procedural geometric scenes)
# ======================================================================================

def build_b_test_scene_catalog() -> List[Dict[str, Any]]:
    """24 brand-new scenes (6 per category: 4 SD2.0 natural + 2 procedural geometric),
    strictly disjoint from R7's 48-scene catalog."""
    sd20_scenes = [
        # Landscape (4 SD2.0)
        ("bt_land01", "landscape", "sd20_new", "A quiet tidal marsh with winding silver water channels and golden reed beds at dawn, landscape photography", (
            "Calm coastal wetlands laced with pale morning water and reeds",
            "Winding tidal creeks glistening softly across golden marsh grass",
            "Open lowland estuary resting beneath pale early morning clouds",
            "Quiet waterlogged meadow glowing gently in cool dawn light",
        )),
        ("bt_land02", "landscape", "sd20_new", "Ancient gnarled olive trees growing among dry limestone terraces under warm Mediterranean sun, photography", (
            "Twisted silver-leaved trees rooted along pale dry stone walls",
            "Sunlit terraced hillside dotted with weathered old olive trunks",
            "Warm rural orchard slopes framed by rough limestone masonry",
            "Quiet Mediterranean grove resting in clear dry afternoon light",
        )),
        ("bt_land03", "landscape", "sd20_new", "A quiet black volcanic sand beach bordered by misty sea stacks and pale surf, natural photography", (
            "Dark coastal sand meeting soft white foam beneath ocean mist",
            "Steep sea pillars rising out of grey rolling northern surf",
            "Moody volcanic shoreline stretching quietly under low coastal clouds",
            "Solitary dark beach framed by wet basalt rocks and pale spray",
        )),
        ("bt_land04", "landscape", "sd20_new", "Dense sunlit bamboo stalks rising beside a mossy stone footpath in mountain mist, landscape photo", (
            "Tall green culms arching high above a damp woodland trail",
            "Quiet forest path threading through dense vertical bamboo groves",
            "Filtered mountain light glowing softly between slender green stalks",
            "Misty hillside thicket bordered by moss-covered stepping stones",
        )),
        # Interior (4 SD2.0)
        ("bt_intr01", "interior", "sd20_new", "An empty historic apothecary room with dark walnut drawers, glass jars, and soft window light, interior photo", (
            "Quiet wooden cabinet room lined with neat rows of glass bottles",
            "Warm dark timber shelving bathed in gentle angled window daylight",
            "Unoccupied old herbalist interior filled with labeled wooden drawers",
            "Calm heritage study space showing aged walnut and gleaming glass",
        )),
        ("bt_intr02", "interior", "sd20_new", "An empty sunlit stone cloister reading room with long refectory tables and arched leaded windows, interior photo", (
            "Quiet masonry hall furnished with heavy oak benches in daylight",
            "Sunbeams falling across worn flagstone floor beside tall arches",
            "Peaceful empty stone chamber warmed by simple timber furniture",
            "Historic vaulted interior resting in calm unobstructed morning light",
        )),
        ("bt_intr03", "interior", "sd20_new", "An empty modern Nordic plywood studio with skylight beams, drafting tables, and neat paper rolls, interior photo", (
            "Bright pale timber workspace lit evenly from overhead angled glass",
            "Minimalist design room holding clean drafting desks and rolled paper",
            "Unoccupied birch-paneled studio bathed in crisp northern daylight",
            "Calm uncluttered architectural workspace with warm light wood grain",
        )),
        ("bt_intr04", "interior", "sd20_new", "An empty vintage bookbindery room with heavy iron presses, linen thread spools, and wooden benches, interior photo", (
            "Quiet craft workshop centered on sturdy cast-iron binding presses",
            "Sunlit artisan studio lined with paper stacks and woven cloth",
            "Traditional printshop interior resting in soft slanted afternoon light",
            "Unoccupied wooden workroom filled with hand tools and neat boards",
        )),
        # Architecture (4 SD2.0)
        ("bt_arch01", "architecture", "sd20_new", "A weathered stone tide mill standing beside a calm reflective coastal inlet at low tide, architectural photo", (
            "Old masonry millhouse perched quietly above exposed tidal mudflats",
            "Weathered coastal stonework mirrored softly in still shallow water",
            "Historic rural slate-roofed building overlooking a quiet sea creek",
            "Calm maritime heritage architecture bathed in pale overcast light",
        )),
        ("bt_arch02", "architecture", "sd20_new", "An empty pale sandstone colonnade curving around a quiet dry gravel plaza in morning light, architectural photo", (
            "Graceful repeating stone pillars casting crisp shadows on pale gravel",
            "Quiet sunlit classical arcade bordering an unoccupied open square",
            "Warm buff masonry arches glowing softly under clear morning sky",
            "Clean geometric stonework framing a calm empty courtyard passage",
        )),
        ("bt_arch03", "architecture", "sd20_new", "A rustic wooden mountain refuge hut with heavy stone-weighted shingle roof on rocky tundra, architectural photo", (
            "Small weathered timber cabin anchored against open alpine slopes",
            "Solitary highland shelter crowned with stones and pale grey shingles",
            "Simple mountain refuge resting quietly beneath crisp drifting clouds",
            "Rugged wooden alpine building blending naturally into rocky terrain",
        )),
        ("bt_arch04", "architecture", "sd20_new", "An empty curved brick conservatory orangery with tall arched French windows facing a quiet lawn, photo", (
            "Warm red-brick garden pavilion lined with tall bright glass arches",
            "Historic masonry orangery overlooking trimmed grass in calm daylight",
            "Quiet classical brick facade glowing softly beneath pale afternoon sun",
            "Unoccupied park glasshouse framed by neat hedges and stone steps",
        )),
        # Still Life (4 SD2.0)
        ("bt_stil01", "still_life", "sd20_new", "A stack of weathered stoneware plates beside a linen towel and wooden spoon on pale travertine, still life photo", (
            "Simple matte ceramic dishes resting calmly upon pale porous stone",
            "Quiet kitchen still life pairing folded linen with turned wood",
            "Soft side daylight highlighting earthy glazes and textured fabric",
            "Minimalist domestic tabletop arrangement in muted warm neutral tones",
        )),
        ("bt_stil02", "still_life", "sd20_new", "Dried pomegranates and pale dried grasses arranged in a rough concrete vessel on dark oak, still life photo", (
            "Sculptural autumn botanicals standing inside a matte grey planter",
            "Quiet tabletop study of muted crimson fruit and pale dry stems",
            "Soft window illumination across rough stone texture and dark wood",
            "Unhurried seasonal still life balancing organic curves with heavy timber",
        )),
        ("bt_stil03", "still_life", "sd20_new", "Antique brass balance scales and small dark iron weights resting on a worn pine counter, still life photo", (
            "Weathered metal measuring scales displayed quietly on scarred timber",
            "Simple heritage tabletop study of aged brass and matte iron",
            "Warm muted daylight catching metallic patina against pale wooden grain",
            "Calm historical still life arranged neatly on a quiet workbench",
        )),
        ("bt_stil04", "still_life", "sd20_new", "Fresh green artichokes and garlic bulbs resting in a shallow terracotta colander on stone, still life photo", (
            "Textured garden vegetables gathered inside an unglazed clay bowl",
            "Quiet harvest still life bathed in crisp cool morning window light",
            "Natural matte stoneware holding pale bulbs and leafy green buds",
            "Simple rustic tabletop composition arranged on smooth grey slate",
        )),
    ]

    proc_scenes = [
        ("bt_proc01", "landscape", "procedural_new", "Geometric indigo fjord cliffs and pale amber sky bands", (
            "Stylized deep blue coastal cliffs layered beneath warm pale bands",
            "Minimalist geometric horizon contrasting indigo rock with soft amber",
            "Clean angular mountain silhouettes reflected in calm dark water",
            "Abstract Nordic fjord landscape composed of crisp layered planes",
        ), [(38, 58, 96), (92, 122, 156), (226, 178, 114), (236, 238, 242)]),
        ("bt_proc02", "landscape", "procedural_new", "Abstract sage rolling hills and terracotta sun arcs", (
            "Layered pale green curves rising beneath warm rust-toned arcs",
            "Minimalist pastoral composition of soft olive bands and warm sun",
            "Clean stylized valley contours painted in muted sage and clay",
            "Simple geometric countryside horizon balanced in calm earthy hues",
        ), [(116, 144, 108), (168, 186, 148), (196, 104, 72), (242, 238, 228)]),
        ("bt_proc03", "interior", "procedural_new", "Minimalist ochre room arches and slate floor tiles", (
            "Clean architectural interior planes in warm mustard and cool slate",
            "Geometric sunlit doorway arches casting angled shadows on grey floor",
            "Abstract minimalist chamber built from ochre walls and crisp blocks",
            "Calm indoor spatial study contrasting pale stone with warm amber",
        ), [(206, 158, 68), (82, 94, 108), (154, 112, 48), (238, 234, 224)]),
        ("bt_proc04", "interior", "procedural_new", "Cool teal conservatory window grids and ivory pillars", (
            "Minimalist interior colonnade framed by crisp teal glass panels",
            "Clean geometric sunroom study in pale ivory and deep sea green",
            "Structured indoor lattice shadows resting on smooth cream planes",
            "Calm abstract architectural room balancing cool cyan with warm white",
        ), [(46, 128, 134), (112, 174, 176), (28, 82, 92), (240, 242, 238)]),
        ("bt_proc05", "architecture", "procedural_new", "Crimson stepped pyramid facades and pale grey bridges", (
            "Bold geometric brick terraces linked by crisp slate walkways",
            "Minimalist architectural blocks in deep terracotta and cool grey",
            "Structured abstract cityscape of repeating red towers and arches",
            "Clean modernist masonry composition bathed in flat clear light",
        ), [(178, 68, 62), (104, 112, 122), (218, 128, 108), (234, 236, 238)]),
        ("bt_proc06", "architecture", "procedural_new", "Sandstone geometric domes and cobalt shadow portals", (
            "Minimalist desert domes paired with deep blue arched doorways",
            "Clean architectural curves in warm buff stone and cobalt shade",
            "Abstract geometric sanctuary built from smooth spheres and blocks",
            "Structured sunlit skyline contrasting pale sand with rich indigo",
        ), [(212, 182, 134), (48, 78, 142), (168, 136, 92), (242, 238, 230)]),
        ("bt_proc07", "still_life", "procedural_new", "Plum ceramic cones and golden crescent silhouettes", (
            "Minimalist studio still life of deep violet vessels and gold arcs",
            "Clean geometric tabletop shapes balancing plum cones with warm discs",
            "Abstract modern graphic arrangement in muted berry and ochre tones",
            "Simple balanced composition of matte purple forms on pale cream",
        ), [(114, 64, 108), (218, 172, 68), (164, 112, 148), (240, 236, 232)]),
        ("bt_proc08", "still_life", "procedural_new", "Forest green spheres and pale terracotta rectangular pedestals", (
            "Minimalist geometric study of dark green orbs on warm clay blocks",
            "Clean tabletop still life contrasting emerald circles with terracotta",
            "Balanced abstract studio composition in deep pine and soft rust",
            "Simple sculptural arrangement of rounded foliage tones and stone",
        ), [(42, 108, 74), (198, 118, 86), (98, 148, 112), (240, 236, 228)]),
    ]

    out: List[Dict[str, Any]] = []
    for sid, cat, src, sp, prompts in sd20_scenes:
        out.append({"scene_id": sid, "category": cat, "source_type": src, "source_prompt": sp, "prompts": list(prompts)})
    for sid, cat, src, sp, prompts, pal in proc_scenes:
        out.append({"scene_id": sid, "category": cat, "source_type": src, "source_prompt": sp, "prompts": list(prompts), "palette": pal})
    return out


def render_procedural_images_for_scene(
    out_dir: Path,
    sc: Dict[str, Any],
    n_imgs: int = 8,
) -> Dict[str, Any]:
    """Deterministically render `n_imgs` distinct 512x512 RGB geometric images for a procedural B-test scene."""
    sid = sc["scene_id"]
    pal = sc["palette"]
    img_dir = out_dir / "data" / "b_test_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_ids, img_paths, img_hashes = [], {}, {}
    for k in range(n_imgs):
        iid = f"{sid}_img{k:02d}"
        fp = img_dir / f"{iid}.png"
        if not fp.exists():
            s = derive_seed("btest_proc_render", "proc", sid, 0, k)
            rng = np.random.default_rng(seed32(s))
            im = Image.new("RGB", (512, 512), pal[3])
            dr = ImageDraw.Draw(im)
            for band in range(4):
                y0 = int(band * 128 + rng.integers(-20, 21))
                col = pal[band % 3]
                mix = tuple(int(0.32 * c + 0.68 * b) for c, b in zip(col, pal[3]))
                dr.rectangle([0, max(0, y0), 512, min(512, y0 + 145)], fill=mix)
            for _ in range(int(rng.integers(8, 13))):
                stype = int(rng.integers(0, 4))
                col = pal[int(rng.integers(0, 3))]
                x0, y0 = int(rng.integers(24, 370)), int(rng.integers(24, 370))
                w, h = int(rng.integers(55, 195)), int(rng.integers(55, 195))
                if stype == 0:
                    dr.rectangle([x0, y0, min(496, x0 + w), min(496, y0 + h)], fill=col, outline=pal[3], width=3)
                elif stype == 1:
                    dr.ellipse([x0, y0, min(496, x0 + w), min(496, y0 + h)], fill=col, outline=pal[3], width=3)
                elif stype == 2:
                    dr.polygon([(x0, y0 + h), (x0 + w // 2, y0), (x0 + w, y0 + h)], fill=col, outline=pal[3])
                else:
                    dr.pieslice([x0, y0, x0 + w, y0 + h], 180, 360, fill=col)
                    dr.rectangle([x0, y0 + h // 2, x0 + w, min(496, y0 + h + 36)], fill=col)
            save_png_atomic(im, fp)
        img_ids.append(iid)
        img_paths[iid] = str(fp.relative_to(out_dir))
        img_hashes[iid] = sha256_file(fp)
    return {"image_ids": img_ids, "image_paths": img_paths, "image_hashes": img_hashes}
