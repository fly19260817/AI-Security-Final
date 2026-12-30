"""Night09 24 Brand-New Scenes (12 new SD2.0 natural scenes + 12 new procedural geometric/3D-shaded scenes),
strictly disjoint from R7 & R8, each with 4 natural prompts + 1 frozen untrained paraphrase."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from experiments.night09.common import (
    derive_seed,
    save_png_atomic,
    seed32,
    sha256_file,
)


def build_n9_scene_catalog() -> List[Dict[str, Any]]:
    """24 brand-new scenes (12 SD2.0 natural + 12 new procedural shaded geometric scenes),
    balanced across 4 categories (3 per category per source). Each has 4 training prompts + 1 paraphrase."""
    sd20_list = [
        # Landscape (3)
        ("n9_sd_l01", "landscape", "sd20_n9", "Sunlit chalk cliffs plunging into clear pale turquoise cove water with chalk pebbles below, natural landscape photo", (
            "Bright white limestone bluffs rising steeply above translucent coastal water",
            "Quiet pebbled cove framed by tall weathered chalk headlands in sunlight",
            "Crisp maritime horizon overlooking pale sea cliffs and gentle ripples",
            "Dramatic white coastal rock wall meeting turquoise shallows under sky",
        ), "Weathered white coastal bluffs towering softly over a clear pebbly bay"),
        ("n9_sd_l02", "landscape", "sd20_n9", "A quiet volcanic caldera meadow with black lava rocks and pale green lichen under drifting highland fog, photography", (
            "Dark porous lava boulders scattered across misty pale highland moss",
            "Quiet upland volcanic basin carpeted in hardy lichen and low fog",
            "Rugged black stone slopes emerging through cool pale mountain haze",
            "Solitary northern caldera floor resting under soft overcast skies",
        ), "Misty highland plateau of black volcanic stones and pale green moss"),
        ("n9_sd_l03", "landscape", "sd20_n9", "Golden reed beds lining a slow meandering lowland river beneath soft pink twilight clouds, natural photography", (
            "Tall dry reeds leaning gently along a calm winding marsh stream",
            "Quiet evening water mirroring pale rose clouds across flat wetlands",
            "Soft dusk light settling over golden riverbanks and still water",
            "Expansive lowland waterway bordered by whispering autumn marsh grass",
        ), "Calm winding marsh river bordered by golden reeds under soft twilight"),
        # Interior (3)
        ("n9_sd_i01", "interior", "sd20_n9", "An empty sunlit stone observatory dome interior with brass astrolabes and oak charts tables, interior photography", (
            "Quiet circular masonry chamber holding aged brass instruments and oak",
            "Unoccupied historic astronomy room lit softly through high curved openings",
            "Calm heritage study space featuring polished timber tables and metal gear",
            "Peaceful domed stone interior resting in clear angled morning light",
        ), "Silent curved stone study chamber with oak tables and old brass tools"),
        ("n9_sd_i02", "interior", "sd20_n9", "An empty quiet violin luthier workshop with hanging maple wood blanks, chisels, and dusty sunlit bench, interior photo", (
            "Warm timber craft room lined with pale wood pieces and hand gouges",
            "Sunlit artisan workbench holding carved maple shapes in calm stillness",
            "Unoccupied musical joinery studio bathed in soft afternoon window light",
            "Quiet traditional woodcraft room showing neatly arranged wooden templates",
        ), "Sunlit wooden craft studio filled with pale maple carvings and hand tools"),
        ("n9_sd_i03", "interior", "sd20_n9", "An empty limewashed Mediterranean cellar pantry with terracotta amphorae and arched stone niches, interior photo", (
            "Cool pale plaster storage room sheltering tall unglazed clay jars",
            "Quiet arched masonry alcove lined with rustic earthenware vessels",
            "Soft diffused daylight falling across whitewashed walls and clay pots",
            "Simple traditional stone pantry holding aged ceramic jugs in shade",
        ), "Cool arched whitewashed cellar lined with tall terracotta storage jars"),
        # Architecture (3)
        ("n9_sd_a01", "architecture", "sd20_n9", "An empty weathered wooden pier pavilion extending over calm misty lake water at early dawn, architectural photo", (
            "Quiet timber boathouse deck stretching gently into glassy morning water",
            "Simple wooden lakeside shelter standing solitary above pale mist",
            "Weathered plank jetty leading toward an unoccupied shingled pavilion",
            "Peaceful waterside timber architecture reflected softly in dawn stillness",
        ), "Solitary wooden lakeside pavilion resting at the end of a quiet misty jetty"),
        ("n9_sd_a02", "architecture", "sd20_n9", "A quiet circular brick kiln chimney rising beside mossy stone ruins in a sunlit green meadow, architectural photo", (
            "Tall weathered red-brick industrial stack standing amidst grassy stone walls",
            "Historic rural pottery kiln framed by quiet pasture and pale clouds",
            "Aged cylindrical masonry tower glowing warmly in clear afternoon sun",
            "Solitary brick heritage structure resting peacefully in open countryside",
        ), "Tall old brick chimney standing beside mossy stonework in a sunny field"),
        ("n9_sd_a03", "architecture", "sd20_n9", "An empty stepped limestone amphitheater carved into a grassy hillside overlooking distant hills, architectural photo", (
            "Curving tiers of weathered pale stone seating set into green turf",
            "Quiet open-air classical masonry steps bathed in warm crisp sunlight",
            "Ancient geometric stone rows curving gracefully across a quiet slope",
            "Unoccupied hillside stone theater facing an open sunlit valley horizon",
        ), "Weathered semicircular stone seating tiers carved into a quiet green hill"),
        # Still Life (3)
        ("n9_sd_s01", "still_life", "sd20_n9", "Smooth obsidian stones, white coral branch, and pale linen ribbon arranged on weathered cedar board, still life photo", (
            "Dark volcanic pebbles paired with pale branching coral upon aged wood",
            "Minimalist natural history study resting quietly in diffused daylight",
            "Simple tabletop arrangement contrasting glossy black stone with chalky white",
            "Calm organic collection laid neatly across warm textured cedar grain",
        ), "Glossy black stones and white coral arranged simply on weathered wood"),
        ("n9_sd_s02", "still_life", "sd20_n9", "A stoneware pitcher filled with dried lunaria silver dollar stems on a rough limestone ledge, still life photography", (
            "Translucent papery seed pods rising from a matte ceramic jug",
            "Quiet tabletop botanical study glowing softly beside pale textured stone",
            "Simple rustic earthenware vase holding delicate silvery dried branches",
            "Calm muted still life bathed in gentle indirect window daylight",
        ), "Matte ceramic pitcher holding silvery dried seed pods on rough stone"),
        ("n9_sd_s03", "still_life", "sd20_n9", "Carved wooden chess pieces scattered beside an empty folded canvas board on a sunlit slate table, still life photo", (
            "Turned timber game figures resting casually across dark smooth slate",
            "Quiet afternoon light illuminating hand-carved wooden pieces and pale cloth",
            "Simple tabletop study of smooth hardwood shapes upon cool grey stone",
            "Unhurried domestic still life pairing pale linen with warm wood grain",
        ), "Hand-turned wooden game pieces resting beside folded canvas on dark slate"),
    ]

    # 12 brand-new procedural shaded geometric scenes (distinct from R8: uses radial lighting gradients,
    # isometric prisms, concentric rings, diagonal louver grids, and varied composition styles!)
    proc_list = [
        ("n9_pr_l01", "landscape", "proc_n9", "Shaded isometric canyon ridges with radial sunrise glow", (
            "Layered angular canyon terraces lit by a soft radial morning glow",
            "Stylized shaded horizon of geometric cliff bands and warm mist",
            "Clean architectural landscape study in burnt sienna and pale peach",
            "Minimalist desert strata illuminated from a glowing pale zenith",
        ), "Geometric canyon layers bathed in warm radial sunrise gradients", "strata_glow", [(184, 88, 56), (228, 152, 98), (94, 48, 42), (246, 228, 206)]),
        ("n9_pr_l02", "landscape", "proc_n9", "Concentric glacial ripples and shaded slate icebergs", (
            "Angular grey-blue ice prisms rising from concentric pale water rings",
            "Minimalist polar composition of shaded facets and circular ripples",
            "Cool geometric horizon balancing dark slate wedges with pale cyan",
            "Clean stylized arctic basin rendered in crisp icy blue gradients",
        ), "Shaded polar ice facets emerging from concentric blue water rings", "prism_rings", [(44, 86, 118), (118, 168, 196), (28, 52, 76), (226, 240, 246)]),
        ("n9_pr_l03", "landscape", "proc_n9", "Diagonal sunlit forest canopy louvers and mossy terraces", (
            "Slanted golden light shafts crossing stepped emerald geometric hills",
            "Minimalist woodland graphic built from diagonal rays and moss bands",
            "Clean layered forest contours shaded in deep pine and warm lime",
            "Abstract sunlit valley composed of crisp angled beams and green planes",
        ), "Stepped green geometric slopes crossed by diagonal sunlit shafts", "louver_hills", [(44, 106, 68), (124, 174, 104), (26, 64, 46), (236, 242, 222)]),
        ("n9_pr_i01", "interior", "proc_n9", "Isometric atrium stairs with warm sandstone light shafts", (
            "Minimalist indoor staircase rendered in warm shaded sandstone blocks",
            "Clean isometric architectural hall crossed by bright diagonal window light",
            "Abstract sunlit gallery interior built from stepped cream prisms",
            "Calm geometric room balancing ochre risers with deep slate shadows",
        ), "Shaded isometric stone stairways inside a sunlit minimalist atrium", "iso_stairs", [(204, 168, 118), (138, 106, 72), (68, 74, 84), (244, 238, 226)]),
        ("n9_pr_i02", "interior", "proc_n9", "Concentric vaulted skylight rings above terracotta floor tiles", (
            "Minimalist circular ceiling dome glowing above warm clay floor planes",
            "Clean geometric interior study of concentric ivory arches and terracotta",
            "Abstract sunlit rotunda hall rendered in soft radial plaster tones",
            "Calm architectural chamber pairing rounded skylight rings with warm tile",
        ), "Concentric skylight rings illuminating a minimalist terracotta room", "vault_rings", [(192, 104, 76), (226, 184, 148), (112, 58, 48), (246, 240, 234)]),
        ("n9_pr_i03", "interior", "proc_n9", "Slanted cobalt louver shadows across pale travertine walls", (
            "Crisp diagonal blue shadows striping a quiet minimalist stone room",
            "Clean indoor architectural study of cool cobalt louvers and warm white",
            "Abstract sunlit corridor patterned with repeating angled light bars",
            "Calm geometric interior contrasting deep indigo shade with pale stone",
        ), "Minimalist pale stone room striped with slanted cobalt light bars", "louver_room", [(48, 76, 138), (128, 156, 204), (32, 46, 86), (242, 242, 238)]),
        ("n9_pr_a01", "architecture", "proc_n9", "Isometric whitewashed tower clusters and ochre courtyards", (
            "Clustered shaded cubic towers rising above warm ochre courtyard walls",
            "Minimalist geometric village skyline rendered in crisp isometric facets",
            "Clean sunlit architectural blocks contrasting chalk white with amber",
            "Abstract Mediterranean masonry composition of stepped roof terraces",
        ), "Shaded white isometric towers clustered above warm ochre walls", "iso_towers", [(212, 154, 78), (146, 152, 162), (76, 82, 92), (244, 242, 236)]),
        ("n9_pr_a02", "architecture", "proc_n9", "Concentric stone aqueduct rings and deep teal canal reflections", (
            "Repeating circular bridge arches mirrored cleanly in shaded teal water",
            "Minimalist architectural viaduct rendered in cool grey stone and aqua",
            "Clean geometric waterfront composition of round portals and ripples",
            "Abstract heritage bridge facade balancing pale masonry with deep cyan",
        ), "Circular geometric bridge portals reflected in calm teal canal water", "arch_canal", [(46, 124, 134), (154, 162, 168), (34, 76, 88), (236, 242, 244)]),
        ("n9_pr_a03", "architecture", "proc_n9", "Diagonal modernist concrete fins and crimson brick plazas", (
            "Repeating angled concrete fins casting sharp shadows over brick paving",
            "Minimalist geometric facade contrasting deep rust brick with cool grey",
            "Clean modernist architectural rhythm built from slanted panels and steps",
            "Abstract sunlit urban plaza framed by crisp diagonal masonry ribs",
        ), "Angled grey concrete facade fins rising beside a crimson brick plaza", "fin_plaza", [(168, 66, 62), (124, 128, 134), (72, 74, 80), (238, 236, 234)]),
        ("n9_pr_s01", "still_life", "proc_n9", "Shaded ceramic spheres and concentric brass halo rings on slate", (
            "Minimalist tabletop study of matte shaded orbs and thin brass rings",
            "Clean geometric still life balancing deep emerald spheres with gold arcs",
            "Abstract modern studio composition lit by soft overhead radial glow",
            "Simple sculptural arrangement of rounded forms upon cool dark stone",
        ), "Matte green shaded spheres paired with concentric gold rings on slate", "shaded_orbs", [(48, 114, 88), (218, 174, 76), (54, 60, 68), (236, 238, 234)]),
        ("n9_pr_s02", "still_life", "proc_n9", "Isometric timber prisms and translucent rose glass cylinders", (
            "Minimalist studio still life of angled wood blocks and dusty rose forms",
            "Clean geometric tabletop arrangement contrasting warm walnut with blush",
            "Abstract shaded object study built from crisp prisms and rounded tubes",
            "Simple balanced studio composition in muted rose and rich cedar tones",
        ), "Shaded isometric wood blocks arranged beside muted rose cylinders", "iso_still", [(198, 124, 132), (146, 98, 64), (86, 56, 42), (244, 238, 236)]),
        ("n9_pr_s03", "still_life", "proc_n9", "Concentric charcoal bowls and diagonal amber light beams", (
            "Nested dark stoneware circles crossed by crisp diagonal golden light",
            "Minimalist tabletop study of concentric matte rings and warm rays",
            "Clean modern graphic still life contrasting charcoal vessels with ochre",
            "Simple studio arrangement of nested circular silhouettes in warm shade",
        ), "Nested dark circular bowls illuminated by diagonal amber light beams", "bowl_beams", [(58, 62, 68), (222, 166, 62), (118, 122, 128), (242, 238, 230)]),
    ]

    out: List[Dict[str, Any]] = []
    for sid, cat, src, sp, prompts, para in sd20_list:
        out.append({"scene_id": sid, "category": cat, "source_type": src, "source_prompt": sp, "prompts": list(prompts), "paraphrase": para})
    for sid, cat, src, sp, prompts, para, style, pal in proc_list:
        out.append({"scene_id": sid, "category": cat, "source_type": src, "source_prompt": sp, "prompts": list(prompts), "paraphrase": para, "proc_style": style, "palette": pal})
    return out


def render_n9_procedural_scene(out_dir: Path, sc: Dict[str, Any], n_imgs: int = 8) -> Dict[str, Any]:
    """Render 8 visually distinct, shaded 512x512 RGB geometric images with radial lighting,
    isometric prisms, concentric rings, or diagonal louvers (distinct from R7/R8 flat blocks)."""
    sid = sc["scene_id"]
    pal = sc["palette"]
    style = sc["proc_style"]
    img_dir = out_dir / "data" / "n9_scene_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    img_ids, img_paths, img_hashes = [], {}, {}
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)

    for k in range(n_imgs):
        iid = f"{sid}_img{k:02d}"
        fp = img_dir / f"{iid}.png"
        if not fp.exists():
            s = derive_seed("n9_proc_render", "proc", sid, 0, style, k)
            rng = np.random.default_rng(seed32(s))

            # 1. Smooth radial/directional lighting backdrop
            cx, cy = float(rng.integers(90, 422)), float(rng.integers(90, 422))
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / 520.0
            grad = np.clip(1.0 - dist, 0.0, 1.0)[:, :, None]
            bg0 = np.array(pal[3], dtype=np.float32)
            bg1 = np.array(pal[1], dtype=np.float32) * 0.45 + bg0 * 0.55
            base_arr = np.clip(bg0 * grad + bg1 * (1.0 - grad), 0, 255).astype(np.uint8)
            im = Image.fromarray(base_arr, mode="RGB")
            dr = ImageDraw.Draw(im)

            # 2. Style-specific distinct 3D-like shaded geometry
            if style in ("iso_stairs", "iso_towers", "iso_still"):
                n_prisms = int(rng.integers(6, 11))
                for _ in range(n_prisms):
                    px, py = int(rng.integers(60, 410)), int(rng.integers(80, 410))
                    w, h, d = int(rng.integers(45, 130)), int(rng.integers(45, 140)), int(rng.integers(18, 45))
                    c_front = pal[int(rng.integers(0, 3))]
                    c_top = tuple(min(255, int(c * 1.22)) for c in c_front)
                    c_side = tuple(max(0, int(c * 0.68)) for c in c_front)
                    # Top face
                    dr.polygon([(px, py), (px + d, py - d), (px + w + d, py - d), (px + w, py)], fill=c_top)
                    # Right face
                    dr.polygon([(px + w, py), (px + w + d, py - d), (px + w + d, py + h - d), (px + w, py + h)], fill=c_side)
                    # Front face
                    dr.rectangle([px, py, px + w, py + h], fill=c_front, outline=pal[3], width=2)
            elif style in ("prism_rings", "vault_rings", "arch_canal", "shaded_orbs", "bowl_beams"):
                n_rings = int(rng.integers(5, 9))
                for _ in range(n_rings):
                    rx, ry = int(rng.integers(70, 442)), int(rng.integers(70, 442))
                    rad = int(rng.integers(35, 135))
                    col = pal[int(rng.integers(0, 3))]
                    dr.ellipse([rx - rad, ry - rad, rx + rad, ry + rad], fill=col, outline=pal[3], width=4)
                    # Inner shaded ring / highlight
                    r2 = int(rad * 0.62)
                    hi = tuple(min(255, int(c * 1.25)) for c in col)
                    dr.ellipse([rx - r2 - 6, ry - r2 - 6, rx + r2 - 6, ry + r2 - 6], fill=hi)
                    r3 = int(rad * 0.32)
                    dr.ellipse([rx - r3, ry - r3, rx + r3, ry + r3], fill=pal[3])
            else:
                # Strata / diagonal louver fins
                n_stripes = int(rng.integers(7, 13))
                angle_shift = int(rng.integers(-140, 140))
                for si in range(n_stripes):
                    y0 = int(rng.integers(20, 460))
                    th = int(rng.integers(18, 68))
                    col = pal[si % 3]
                    pts = [(0, y0), (512, y0 + angle_shift), (512, y0 + angle_shift + th), (0, y0 + th)]
                    dr.polygon(pts, fill=col)
                # Foreground focal monolith
                for _ in range(3):
                    mx, my = int(rng.integers(70, 380)), int(rng.integers(90, 380))
                    mw, mh = int(rng.integers(60, 150)), int(rng.integers(60, 160))
                    dr.rounded_rectangle([mx, my, mx + mw, my + mh], radius=18, fill=pal[int(rng.integers(0, 3))], outline=pal[3], width=3)

            im = im.filter(ImageFilter.SMOOTH)
            save_png_atomic(im, fp)
        img_ids.append(iid)
        img_paths[iid] = str(fp.relative_to(out_dir))
        img_hashes[iid] = sha256_file(fp)
    return {"image_ids": img_ids, "image_paths": img_paths, "image_hashes": img_hashes}
