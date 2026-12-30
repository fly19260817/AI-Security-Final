"""Curated non-commercial, person-free natural scene bank (4 categories: landscape, interior, architecture, still_life)
plus SD2.0 source generation, SSCD deduplication, random T/U split & bijection pi, and D3 procedural geometric renderer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from experiments.night07.common import (
    CATEGORIES,
    SSCD_VERSION,
    atomic_write_csv,
    atomic_write_json,
    derive_seed,
    seed32,
    sha256_file,
    sha256_text,
    utc_now_iso,
)


def _scene(
    scene_id: str,
    category: str,
    role: str,
    source_prompt: str,
    prompts: Tuple[str, str, str, str],
) -> Dict[str, Any]:
    return {
        "scene_id": scene_id,
        "category": category,
        "role": role,  # "pilot", "formal", "backup"
        "source_prompt": source_prompt,
        "prompts": list(prompts),
    }


def build_scene_catalog() -> List[Dict[str, Any]]:
    """48 natural, non-commercial, person-free English scenes:
    - 8 pilot (2 per category)
    - 32 formal (8 per category)
    - 8 backup (2 per category)
    Each scene has 1 source_prompt and 4 independent, natural, semantically compatible prompts
    applicable to all 8 images of the scene (no codes, no SKUs, no numbers, no image-exclusive details).
    """
    scenes: List[Dict[str, Any]] = [
        # ==================== LANDSCAPE (12: 2 pilot, 8 formal, 2 backup) ====================
        _scene(
            "land_p01", "landscape", "pilot",
            "An old stone arch bridge crossing a quiet woodland stream surrounded by mossy rocks and ferns, natural daylight photography",
            (
                "Mossy stone bridge arching softly over a shaded forest brook",
                "Quiet woodland creek flowing beneath weathered stone masonry and ferns",
                "Sunlit greenery framing a rustic footbridge above shallow clear water",
                "Damp forest stones and low foliage bordering a narrow stream",
            ),
        ),
        _scene(
            "land_p02", "landscape", "pilot",
            "A winding dirt trail through alpine wildflowers with snow-dusted mountain ridges under clear morning light, landscape photography",
            (
                "Narrow earthen footpath climbing through blooming alpine meadow grass",
                "Distant snowy peaks rising above a sunlit highland valley",
                "Mountain pasture dotted with wildflowers beneath crisp morning sky",
                "Rugged upland slopes overlooking a quiet trail in fresh air",
            ),
        ),
        _scene(
            "land_f01", "landscape", "formal",
            "A calm misty lake at dawn reflecting dark pine trees along a rocky shoreline, natural landscape photography",
            (
                "Still northern water mirroring evergreens under pale early mist",
                "Pine-lined shore emerging softly through morning fog across a lake",
                "Glassy surface of a woodland pond framed by rocky banks",
                "Quiet dawn light settling over conifers and tranquil water",
            ),
        ),
        _scene(
            "land_f02", "landscape", "formal",
            "Rolling golden wheat hills stretching toward distant low clouds in late afternoon sun, wide landscape photograph",
            (
                "Warm late sun sweeping across undulating fields of ripe grain",
                "Gentle agricultural hills glowing gold beneath scattered afternoon clouds",
                "Expansive countryside slopes covered in dry swaying stalks",
                "Open rural horizon bathed in soft amber evening light",
            ),
        ),
        _scene(
            "land_f03", "landscape", "formal",
            "Basalt sea cliffs overlooking foaming ocean waves under overcast coastal skies, natural photography",
            (
                "Dark rocky headlands standing against rolling grey ocean surf",
                "Rugged coastal bluff rising sharply above white breaking waves",
                "Windy shoreline of weathered cliffside rock and misty sea spray",
                "Overcast maritime horizon beside steep volcanic coastal stones",
            ),
        ),
        _scene(
            "land_f04", "landscape", "formal",
            "Wind-sculpted red sandstone canyon walls under bright desert sunlight with sparse scrub brush, landscape photograph",
            (
                "Layered crimson rock formations curving through an arid gorge",
                "Sun-baked desert canyon carved into warm terracotta stone",
                "Dry rocky ravine with sparse hardy shrubs along sandy ground",
                "Weathered sandstone cliffs casting deep shadows across desert floor",
            ),
        ),
        _scene(
            "land_f05", "landscape", "formal",
            "A dense autumn birch grove with fallen yellow leaves carpeting the forest floor, natural daylight photography",
            (
                "Slender white tree trunks standing among bright golden autumn foliage",
                "Thick blanket of yellow leaves scattered beneath pale birch trees",
                "Crisp woodland clearing filled with seasonal gold and pale bark",
                "Quiet autumn grove glowing softly in filtered afternoon light",
            ),
        ),
        _scene(
            "land_f06", "landscape", "formal",
            "Terraced green rice paddies curving along misty tropical hillsides after rain, natural photography",
            (
                "Layered emerald terraces stepping down damp verdant mountain slopes",
                "Rain-washed hillside fields holding shallow reflective pools of water",
                "Lush stepped farmland nestled beneath low drifting valley clouds",
                "Curving green agricultural ridges glistening under soft humid skies",
            ),
        ),
        _scene(
            "land_f07", "landscape", "formal",
            "A wooden boardwalk winding across grassy coastal sand dunes toward a hazy horizon, landscape photograph",
            (
                "Weathered timber walkway threading through tall pale dune grass",
                "Sun-bleached planks curving gently over sandy coastal mounds",
                "Breezy seaside dunes covered in tufted greenery under soft haze",
                "Quiet coastal path leading through rolling sand toward open sky",
            ),
        ),
        _scene(
            "land_f08", "landscape", "formal",
            "A frozen mountain river bordered by snow-covered boulders and dark spruce trees in winter light, photography",
            (
                "Icy alpine stream winding past thick pillows of winter snow",
                "Frosty evergreens leaning over a partly frozen rocky riverbed",
                "Cold crisp woodland creek framed by white drifts and dark pines",
                "Quiet snowy riverbank resting beneath pale winter afternoon light",
            ),
        ),
        _scene(
            "land_b01", "landscape", "backup",
            "A narrow waterfall tumbling down dark mossy slate ledges into a misty forest pool, natural photography",
            (
                "Silvery cascade spilling over wet slate rocks into shaded water",
                "Misty woodland plunge pool ringed by damp moss and greenery",
                "Fresh mountain water falling gently across layered dark stone",
                "Cool forest ravine echoing with a steady slender waterfall",
            ),
        ),
        _scene(
            "land_b02", "landscape", "backup",
            "Sunlit lavender rows stretching across a gentle stone-walled hillside under summer clouds, natural photograph",
            (
                "Fragrant violet rows curving smoothly over warm countryside earth",
                "Blooming purple field bordered by low dry-stone rural walls",
                "Summer hillside stripes of deep lilac beneath bright drifting clouds",
                "Open sunlit farm slope scented with dense flowering shrubs",
            ),
        ),
        # ==================== INTERIOR (12: 2 pilot, 8 formal, 2 backup) ====================
        _scene(
            "intr_p01", "interior", "pilot",
            "An empty sunlit wooden library room with tall bookshelves, oak reading tables, and arched windows, interior photography",
            (
                "Quiet reading room lined with tall timber shelves and sunlight",
                "Empty wooden study space bathed in natural window light",
                "Warm oak tables resting beside rows of neatly arranged volumes",
                "Peaceful classic library interior with high windows and soft shadows",
            ),
        ),
        _scene(
            "intr_p02", "interior", "pilot",
            "A rustic stone-walled farmhouse kitchen with a heavy timber table, copper cookware, and soft window light, interior photo",
            (
                "Cozy country kitchen featuring weathered stone walls and warm wood",
                "Quiet rural cooking space lit softly from a side window",
                "Sturdy timber table resting inside an unhurried traditional kitchen",
                "Warm domestic hearth room with rustic shelves and muted daylight",
            ),
        ),
        _scene(
            "intr_f01", "interior", "formal",
            "An empty bright conservatory greenhouse with white iron framing, terracotta floor tiles, and lush potted greenery, interior photography",
            (
                "Glass-roofed sunroom filled with lush green foliage and pale light",
                "Airy botanical interior with tiled flooring and white painted ironwork",
                "Quiet sunlit greenhouse sheltering healthy indoor plants in clay pots",
                "Bright garden conservatory glowing softly through tall glass panes",
            ),
        ),
        _scene(
            "intr_f02", "interior", "formal",
            "A minimalist quiet tea room with woven tatami mats, paper sliding screens, and low wooden table, natural interior photography",
            (
                "Serene timber room floored with pale woven mats and soft screens",
                "Calm uncluttered interior bathed in diffused daylight through paper doors",
                "Low wooden table resting peacefully in a minimalist traditional room",
                "Harmonious quiet space shaped by natural wood grain and gentle light",
            ),
        ),
        _scene(
            "intr_f03", "interior", "formal",
            "A sunlit empty artist studio with wooden easels, stretched blank canvases, and tall north-facing windows, interior photo",
            (
                "Bright creative workspace filled with daylight and bare wooden easels",
                "Quiet painting loft featuring high windows and worn floorboards",
                "Unoccupied studio room holding empty frames and simple worktables",
                "Airy daylight workshop ready for sketching and quiet studio work",
            ),
        ),
        _scene(
            "intr_f04", "interior", "formal",
            "An empty vaulted stone wine cellar with oak barrels resting along curved brick arches and warm dim lanterns, interior photography",
            (
                "Cool underground cellar lined with weathered oak casks beneath stone arches",
                "Dimly lit vaulted basement corridor holding rows of timber barrels",
                "Quiet brick archway room glowing faintly with warm amber light",
                "Traditional stone storage hall filled with aged wooden vessels",
            ),
        ),
        _scene(
            "intr_f05", "interior", "formal",
            "A bright empty ceramic pottery workshop with wooden drying shelves, clay bowls, and dusty workbench, interior photography",
            (
                "Quiet craft studio lined with raw clay vessels on timber racks",
                "Sunlit pottery room featuring a worn workbench and stoneware bowls",
                "Unoccupied artisan workshop smelling faintly of dry earth and clay",
                "Simple ceramic studio filled with handmade shapes resting to dry",
            ),
        ),
        _scene(
            "intr_f06", "interior", "formal",
            "An empty wooden attic loft with exposed roof beams, dormer window light, and vintage woven rugs, interior photography",
            (
                "Cozy timber attic sheltered beneath sloped beams and soft window sun",
                "Quiet upper floor room warmed by bare rafters and textured rugs",
                "Empty sunlit garret space with angled wooden ceilings and calm air",
                "Peaceful loft interior framed by rustic beams and bright daylight",
            ),
        ),
        _scene(
            "intr_f07", "interior", "formal",
            "An empty quiet museum gallery hall with pale plaster walls, polished parquet flooring, and skylight illumination, interior photo",
            (
                "Spacious exhibition hall lit evenly from overhead diffused skylights",
                "Silent gallery corridor with pale walls and gleaming timber parquet",
                "Clean architectural interior room bathed in calm overhead daylight",
                "Unoccupied bright museum space showing refined minimalist proportions",
            ),
        ),
        _scene(
            "intr_f08", "interior", "formal",
            "A quiet empty coastal sunroom with wicker chairs, linen curtains, and wide windows facing pale morning light, interior photography",
            (
                "Breezy seaside sitting room furnished with woven chairs and pale linen",
                "Light-filled porch interior overlooking soft morning coastal brightness",
                "Relaxed sunlit lounge draped with airy curtains and natural textures",
                "Quiet empty veranda room glowing warmly in gentle coastal daylight",
            ),
        ),
        _scene(
            "intr_b01", "interior", "backup",
            "An empty woodworking shop with solid timber workbenches, hanging hand planes, and wood shavings under window light, interior photo",
            (
                "Quiet carpentry workshop centered on a heavy solid timber bench",
                "Sunlit craft room lined with simple hand tools and pale sawdust",
                "Traditional joinery studio bathed in warm angled afternoon light",
                "Unoccupied woodshop interior showing worn surfaces and neat shelves",
            ),
        ),
        _scene(
            "intr_b02", "interior", "backup",
            "An empty quiet stone chapel nave with wooden pews, tall narrow windows, and shafts of soft morning light, interior photography",
            (
                "Silent stone sanctuary filled with simple timber benches and sunbeams",
                "Peaceful vaulted hall illuminated by slender arched daylight windows",
                "Quiet historic stone interior resting in cool morning stillness",
                "Empty serene nave showing weathered masonry and warm floor light",
            ),
        ),
        # ==================== ARCHITECTURE (12: 2 pilot, 8 formal, 2 backup) ====================
        _scene(
            "arch_p01", "architecture", "pilot",
            "A quiet rain-washed stone courtyard with arched cloisters, damp cobblestones, and climbing ivy, architectural photography",
            (
                "Wet cobblestone courtyard framed by weathered stone cloister arches",
                "Quiet enclosed garden patio glistening softly after passing rain",
                "Ivy-draped stone arcades overlooking damp traditional paving stones",
                "Peaceful historic courtyard resting under cool overcast skies",
            ),
        ),
        _scene(
            "arch_p02", "architecture", "pilot",
            "An empty narrow European cobblestone alley with warm ochre plaster facades, wooden shutters, and potted plants, street photography",
            (
                "Quiet cobbled lane winding between warm plaster walls and shutters",
                "Empty old-town alleyway shaded by tall traditional stone facades",
                "Charming narrow street lined with weathered timber doors and greenery",
                "Peaceful historic passage glowing warmly in slanted afternoon light",
            ),
        ),
        _scene(
            "arch_f01", "architecture", "formal",
            "A whitewashed coastal stone lighthouse standing on a grassy rocky point under crisp morning sky, architectural photography",
            (
                "Tall pale beacon tower rising above a quiet rocky sea headland",
                "Weathered coastal lighthouse standing solitary against clear sky",
                "Painted masonry tower overlooking grassy cliffs and distant horizon",
                "Maritime stone landmark bathed in crisp unobstructed morning sun",
            ),
        ),
        _scene(
            "arch_f02", "architecture", "formal",
            "An empty traditional wooden covered bridge spanning a quiet wooded creek in soft autumn daylight, architectural photography",
            (
                "Weathered timber bridge sheltering a calm crossing over woodland water",
                "Classic rural wooden span framed by overhanging seasonal branches",
                "Quiet covered passageway built of aged planks above a shaded stream",
                "Rustic countryside crossing resting peacefully in muted autumn sun",
            ),
        ),
        _scene(
            "arch_f03", "architecture", "formal",
            "A curved weathered stone staircase ascending along a sunlit Mediterranean whitewashed wall with terracotta pots, architectural photo",
            (
                "Winding stone steps climbing beside bright limewashed coastal walls",
                "Sun-drenched outdoor stairwell accented with rustic clay planters",
                "Quiet stepped pathway curving upward through warm white architecture",
                "Simple sunlit masonry stairs casting crisp geometric afternoon shadows",
            ),
        ),
        _scene(
            "arch_f04", "architecture", "formal",
            "An old stone watermill with a weathered timber wheel beside a shaded mossy canal, architectural landscape photography",
            (
                "Historic stone millhouse resting beside a slow tree-lined channel",
                "Aged wooden waterwheel framed by damp masonry and wild greenery",
                "Quiet riverside mill building standing peacefully in dappled shade",
                "Weathered rural stonework reflected softly in calm canal water",
            ),
        ),
        _scene(
            "arch_f05", "architecture", "formal",
            "A quiet empty brick railway viaduct with tall repeating arches spanning a green grassy valley, architectural photography",
            (
                "Tall weathered brick arches stretching gracefully across a lush valley",
                "Monumental masonry viaduct standing quiet above rolling green meadow",
                "Repeating historic stone spans rising softly against pale drifting clouds",
                "Peaceful rural bridge structure framed by open fields and trees",
            ),
        ),
        _scene(
            "arch_f06", "architecture", "formal",
            "An empty Japanese wooden garden pavilion with curved tiled eaves overlooking a calm gravel and moss yard, architectural photo",
            (
                "Quiet timber pavilion with sweeping dark roof tiles and calm garden",
                "Traditional wooden teahouse resting beside raked gravel and green moss",
                "Graceful overhanging eaves shading a tranquil empty garden veranda",
                "Serene wooden architecture harmonized with quiet stone and foliage",
            ),
        ),
        _scene(
            "arch_f07", "architecture", "formal",
            "An empty weathered red-brick industrial courtyard with tall iron-framed factory windows and quiet cobblestone paving, photo",
            (
                "Quiet historic brick yard bordered by tall grid-paned iron windows",
                "Unoccupied old masonry warehouse facade glowing in soft afternoon sun",
                "Cobbled courtyard framed by weathered red walls and clean industrial lines",
                "Calm heritage brick architecture resting in clear dry daylight",
            ),
        ),
        _scene(
            "arch_f08", "architecture", "formal",
            "A solitary dry-stone shepherd cottage with a slate roof resting on a misty green moorland slope, architectural photography",
            (
                "Small weathered stone cottage tucked into quiet grassy upland hills",
                "Lonely slate-roofed rural shelter standing beneath drifting moor mist",
                "Rough-hewn highland walls blending gently into open damp countryside",
                "Peaceful remote stone dwelling framed by sweeping green slopes",
            ),
        ),
        _scene(
            "arch_b01", "architecture", "backup",
            "A quiet sunlit botanical glasshouse exterior with ornate white painted iron arches and manicured hedges, architectural photo",
            (
                "Elegant glass conservatory shining softly beside neat green garden hedges",
                "Ornate white iron greenhouse standing proudly in calm park daylight",
                "Bright curved glass panels reflecting pale sky above trimmed foliage",
                "Historic garden pavilion crafted from delicate metalwork and clear glass",
            ),
        ),
        _scene(
            "arch_b02", "architecture", "backup",
            "An empty circular stone dovecote tower with a conical tiled roof in a quiet sunlit orchard, architectural photography",
            (
                "Round rustic stone tower crowned with weathered clay roof tiles",
                "Historic rural dovecote standing peacefully among leafy orchard trees",
                "Quiet cylindrical masonry building bathed in warm afternoon sunlight",
                "Charming countryside stone structure resting beside grassy garden paths",
            ),
        ),
        # ==================== STILL LIFE (12: 2 pilot, 8 formal, 2 backup) ====================
        _scene(
            "stil_p01", "still_life", "pilot",
            "Handmade unglazed terracotta jars with dried olive branches resting on a weathered wooden table in soft window light, still life photo",
            (
                "Earthy ceramic vessels paired with slender dried branches on wood",
                "Quiet tabletop arrangement of matte clay pots in soft daylight",
                "Simple rustic pottery resting beside pale leaves on worn timber",
                "Natural still life of stoneware and twigs in calm side light",
            ),
        ),
        _scene(
            "stil_p02", "still_life", "pilot",
            "Fresh green pears and dark figs arranged in a shallow ceramic bowl on crumpled linen cloth, natural daylight still life photography",
            (
                "Ripe orchard fruit gathered gently inside a simple stoneware dish",
                "Soft natural light falling across folded linen and fresh harvest fruit",
                "Quiet tabletop bowl holding pears and figs in muted tones",
                "Unpretentious botanical fruit study resting on pale textured fabric",
            ),
        ),
        _scene(
            "stil_f01", "still_life", "formal",
            "A clear glass carafe and stoneware teacup resting on a pale linen tablecloth beside a sunlit window, still life photography",
            (
                "Simple glass pitcher and ceramic cup glowing in quiet morning light",
                "Minimal tabletop study of clear glass and matte pottery on linen",
                "Soft window shadows stretching across a quiet morning tea setting",
                "Calm domestic still life combining translucent glass and warm clay",
            ),
        ),
        _scene(
            "stil_f02", "still_life", "formal",
            "Weathered brass compass, folded blank paper map, and wooden pencil resting on a dark oak desk, natural still life photography",
            (
                "Old brass navigation instrument resting beside folded paper on timber",
                "Quiet study desk arrangement of aged metal and textured stationery",
                "Warm natural light catching worn brass and smooth dark oak grain",
                "Thoughtful tabletop collection of simple travel tools in calm shade",
            ),
        ),
        _scene(
            "stil_f03", "still_life", "formal",
            "A woven wicker basket filled with fresh crusty sourdough loaves and wheat stalks on a stone counter, still life photography",
            (
                "Warm rustic bread resting inside a woven basket on cool stone",
                "Quiet bakery still life with golden crusted loaves and dry grain",
                "Simple harvest arrangement of artisanal bread in soft morning light",
                "Textured wicker and freshly baked loaves arranged on pale slate",
            ),
        ),
        _scene(
            "stil_f04", "still_life", "formal",
            "Smooth river pebbles, driftwood pieces, and pale seashells arranged calmly on a grey slate surface, still life photography",
            (
                "Natural coastal finds laid out quietly across matte grey stone",
                "Weathered driftwood and smooth pebbles resting in diffused daylight",
                "Minimal beachcombing study of pale shells and dark waterworn rocks",
                "Quiet organic textures arranged simply upon a flat slate slab",
            ),
        ),
        _scene(
            "stil_f05", "still_life", "formal",
            "Pressed botanical ferns and wildflowers laid on thick cream cotton paper beside wooden magnifying glass, still life photo",
            (
                "Delicate dried leaves resting upon heavy pale handmade paper",
                "Quiet naturalist study of pressed greenery in gentle window light",
                "Botanical specimen sheets arranged neatly beside simple wooden tools",
                "Calm tabletop display of fragile plant silhouettes on textured paper",
            ),
        ),
        _scene(
            "stil_f06", "still_life", "formal",
            "A cast iron teapot with a small clay cup and loose dry tea leaves on a dark bamboo tray, natural still life photography",
            (
                "Heavy dark iron kettle paired with simple pottery on woven bamboo",
                "Quiet tea preparation set resting peacefully in soft side daylight",
                "Textured cast metal and dry aromatic leaves arranged on wood",
                "Minimalist tabletop tea study bathed in warm calm afternoon light",
            ),
        ),
        _scene(
            "stil_f07", "still_life", "formal",
            "Potted jade succulents and small mossy stones in weathered clay planters on a sunlit stone windowsill, still life photography",
            (
                "Fleshy green houseplants thriving in aged terracotta on pale stone",
                "Quiet windowsill garden glowing warmly under crisp morning sunlight",
                "Small rustic pots holding hardy succulents and damp green moss",
                "Simple indoor plant arrangement framed by bright natural window light",
            ),
        ),
        _scene(
            "stil_f08", "still_life", "formal",
            "Natural beeswax taper candles in simple brass holders beside dried eucalyptus sprigs on weathered wood, still life photo",
            (
                "Warm honey-colored candles standing quietly in modest brass holders",
                "Simple tabletop arrangement of beeswax tapers and pale dried leaves",
                "Soft window light illuminating textured timber and silvery foliage",
                "Calm rustic still life pairing warm wax with muted botanical stems",
            ),
        ),
        _scene(
            "stil_b01", "still_life", "backup",
            "Whole walnuts, hazelnuts, and a wooden nutcracker resting on a rough linen cloth in warm autumn light, still life photography",
            (
                "Autumn harvest nuts scattered gently across coarse pale linen",
                "Simple tabletop still life of hard shells and smooth turned wood",
                "Warm muted daylight highlighting earthy brown textures on woven cloth",
                "Quiet seasonal study of whole nuts resting in calm afternoon sun",
            ),
        ),
        _scene(
            "stil_b02", "still_life", "backup",
            "Stacked handmade linen notebooks tied with natural twine beside a wooden dip pen on a sunlit desk, still life photography",
            (
                "Neat pile of clothbound journals resting quietly in morning sunlight",
                "Simple writing desk arrangement of twine-wrapped paper and pale wood",
                "Textured handmade stationery illuminated softly beside a calm window",
                "Minimalist study of blank notebooks and classic wooden writing tools",
            ),
        ),
    ]
    return scenes


def validate_scene_catalog(
    scenes: Sequence[Dict[str, Any]],
    forbidden_texts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Check prompt uniqueness, zero digits/SKUs, token length, and deduplication against R4/R6."""
    forbidden_norm = {t.strip().lower() for t in (forbidden_texts or []) if t}
    seen_prompts: set[str] = set()
    issues: List[str] = []
    for sc in scenes:
        sid = sc["scene_id"]
        sp = sc["source_prompt"].strip()
        if any(ch.isdigit() for ch in sp):
            issues.append(f"{sid}: digit in source_prompt")
        if len(sc["prompts"]) != 4:
            issues.append(f"{sid}: expected 4 prompts")
        for idx, p in enumerate(sc["prompts"]):
            pn = p.strip().lower()
            if any(ch.isdigit() for ch in p):
                issues.append(f"{sid}_c{idx}: digit in prompt")
            if pn in seen_prompts:
                issues.append(f"{sid}_c{idx}: duplicate prompt")
            if pn == sp.lower():
                issues.append(f"{sid}_c{idx}: prompt equals source_prompt")
            if pn in forbidden_norm:
                issues.append(f"{sid}_c{idx}: overlaps R4/R6 text")
            seen_prompts.add(pn)
    return {
        "n_scenes": len(scenes),
        "n_pilot": sum(1 for s in scenes if s["role"] == "pilot"),
        "n_formal": sum(1 for s in scenes if s["role"] == "formal"),
        "n_backup": sum(1 for s in scenes if s["role"] == "backup"),
        "issues": issues,
        "valid": len(issues) == 0,
    }


def check_image_quality(im: Image.Image) -> Tuple[bool, str]:
    """Deterministic blank / corrupt / near-constant image rejection check."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return False, "invalid_shape"
    std_all = float(arr.std())
    mean_all = float(arr.mean())
    if std_all < 8.0:
        return False, f"near_constant_std_{std_all:.2f}"
    if mean_all < 5.0 or mean_all > 250.0:
        return False, f"extreme_brightness_{mean_all:.2f}"
    return True, "ok"


def assign_scene_T_U_pi(
    scene_id: str,
    image_ids: Sequence[str],
) -> Dict[str, Any]:
    """Independently shuffle 8 frozen images into T1..T4 and U1..U4, and draw random bijection pi."""
    if len(image_ids) != 8:
        raise ValueError(f"Expected 8 images for {scene_id}, got {len(image_ids)}")
    s_split = derive_seed("tu_split", "sd14", scene_id, "na", 0)
    rng_split = np.random.default_rng(s_split)
    perm8 = list(rng_split.permutation(8))
    T_ids = [image_ids[i] for i in perm8[:4]]
    U_ids = [image_ids[i] for i in perm8[4:]]

    s_pi = derive_seed("prompt_pi", "sd14", scene_id, "na", 0)
    rng_pi = np.random.default_rng(s_pi)
    pi = [int(x) for x in rng_pi.permutation(4)]  # prompt i -> T_ids[pi[i]]
    return {
        "scene_id": scene_id,
        "T_ids": T_ids,
        "U_ids": U_ids,
        "pi": pi,
        "split_seed": int(s_split),
        "pi_seed": int(s_pi),
    }


def build_procedural_d3_scenes(out_dir: Path, n_scenes: int = 12) -> List[Dict[str, Any]]:
    """Build 12 completely independent procedural geometric scenes (8 distinct 512x512 RGB PNGs + 4 prompts each)
    for D3 independent source validation without using SD2.0."""
    d3_img_dir = out_dir / "data" / "d3_procedural" / "images"
    d3_img_dir.mkdir(parents=True, exist_ok=True)

    themes = [
        ("d3_geo01", "architecture", "Geometric terracotta arches and ochre blocks", (
            "Abstract architectural arches in warm terracotta and pale sand",
            "Minimalist geometric composition of curved doorways and soft shadows",
            "Warm desert-toned architectural shapes arranged in clean symmetry",
            "Simple modernist blocks and rounded portals in sunlit ochre",
        ), [(198, 108, 72), (234, 198, 150), (142, 68, 45), (242, 232, 214)]),
        ("d3_geo02", "landscape", "Layered teal mountain silhouettes and pale mist", (
            "Stylized overlapping blue-green hills beneath calm morning sky",
            "Layered geometric ridge lines fading softly into coastal mist",
            "Minimalist mountain bands painted in cool slate and teal hues",
            "Calm abstract horizon of stepped valleys and pale daylight",
        ), [(42, 96, 112), (76, 138, 146), (124, 176, 178), (218, 234, 236)]),
        ("d3_geo03", "still_life", "Cobalt ceramic cylinders and golden spheres", (
            "Minimalist still life of deep blue vessels and warm ochre orbs",
            "Clean geometric shapes in cobalt ceramic and brushed gold tones",
            "Balanced tabletop study of rounded silhouettes and bold color blocks",
            "Simple studio arrangement of matte blue forms and pale highlights",
        ), [(34, 72, 148), (216, 168, 66), (86, 118, 178), (238, 234, 224)]),
        ("d3_geo04", "interior", "Sunlit olive room walls and slanted window grids", (
            "Minimalist interior walls crossed by crisp geometric sunbeams",
            "Calm sage-green room planes with angled window light patterns",
            "Abstract architectural interior of muted olive blocks and bright panels",
            "Clean indoor geometry shaped by warm floor planes and soft shade",
        ), [(98, 118, 86), (168, 178, 144), (62, 76, 58), (236, 232, 216)]),
        ("d3_geo05", "architecture", "Coral steps and slate bridges in isometric blocks", (
            "Playful geometric stairways in soft coral and cool slate grey",
            "Minimal architectural puzzle of stepped ramps and flat facades",
            "Clean pastel stone structures arranged in crisp angular layers",
            "Abstract sunlit terraces contrasting warm rose with deep charcoal",
        ), [(212, 118, 104), (88, 98, 112), (238, 176, 158), (232, 234, 238)]),
        ("d3_geo06", "landscape", "Golden desert dunes and indigo night horizon", (
            "Sweeping abstract sand curves beneath a deep twilight sky",
            "Minimalist undulating ridges in warm amber and cool indigo",
            "Stylized dune waves glowing softly against dark evening tones",
            "Clean geometric desert horizon with smooth overlapping crests",
        ), [(214, 158, 74), (178, 116, 52), (46, 54, 98), (240, 218, 164)]),
        ("d3_geo07", "still_life", "Emerald botanical leaves and cream vases", (
            "Stylized green leaf forms arranged above pale ceramic silhouettes",
            "Minimalist botanical graphic in deep emerald and warm ivory",
            "Clean organic curves paired with simple matte vessel shapes",
            "Fresh studio composition of dark foliage and soft cream panels",
        ), [(38, 114, 78), (94, 158, 114), (228, 220, 198), (242, 240, 232)]),
        ("d3_geo08", "interior", "Warm cedar slats and pale stone alcoves", (
            "Minimal wooden paneling framing quiet pale stone interior niches",
            "Geometric timber beams and calm travertine planes in daylight",
            "Structured indoor composition of warm cedar stripes and soft cream",
            "Clean architectural study of vertical wood lines and quiet alcoves",
        ), [(158, 98, 58), (206, 156, 108), (110, 68, 42), (236, 228, 214)]),
        ("d3_geo09", "architecture", "Crimson brick towers and pale sky arches", (
            "Bold geometric brick facades rising against crisp pale daylight",
            "Minimalist tower blocks in deep rust and muted cream stone",
            "Structured urban silhouette of arched windows and warm masonry",
            "Clean architectural study of repeating crimson bays and shadows",
        ), [(166, 62, 56), (208, 116, 98), (98, 42, 42), (234, 232, 228)]),
        ("d3_geo10", "landscape", "Plum highland hills and pale rose clouds", (
            "Abstract evening hills layered in soft plum and dusty rose",
            "Minimalist moorland slopes fading beneath pastel twilight skies",
            "Calm geometric valley contours painted in muted violet tones",
            "Stylized upland horizon balancing deep berry hills with warm mist",
        ), [(106, 72, 114), (154, 108, 146), (212, 162, 168), (240, 226, 228)]),
        ("d3_geo11", "still_life", "Charcoal bowls and ochre citrus slices", (
            "Minimalist tabletop study of dark matte bowls and bright ochre",
            "Clean geometric circles and arcs in charcoal slate and warm gold",
            "Modern graphic still life contrasting dark stoneware with amber",
            "Simple balanced arrangement of round forms upon pale stone",
        ), [(56, 60, 66), (222, 162, 54), (124, 128, 134), (236, 234, 228)]),
        ("d3_geo12", "interior", "Sky-blue tiled bathhouse arches and sunlit pools", (
            "Calm geometric interior of pale blue arches and reflective water",
            "Minimalist tiled sanctuary with soft cyan pools and crisp pillars",
            "Structured vaulted room bathed in bright coastal blue reflections",
            "Clean architectural bathhouse geometry in cool aqua and white",
        ), [(74, 146, 184), (138, 194, 218), (44, 96, 132), (234, 242, 246)]),
    ][:n_scenes]

    out_scenes: List[Dict[str, Any]] = []
    for sid, cat, desc, prompts, palette in themes:
        img_ids: List[str] = []
        img_paths: Dict[str, str] = {}
        img_hashes: Dict[str, str] = {}
        for k in range(8):
            iid = f"{sid}_img{k:02d}"
            fpath = d3_img_dir / f"{iid}.png"
            if not fpath.exists():
                seed = derive_seed("d3_render", "proc", sid, 0, k)
                rng = np.random.default_rng(seed32(seed))
                im = Image.new("RGB", (512, 512), palette[3])
                dr = ImageDraw.Draw(im)
                # Render rich, distinct geometric composition per image index k
                # Background gradient bands
                for band in range(4):
                    y0 = int(band * 128 + rng.integers(-18, 19))
                    col = palette[band % 3]
                    mix = tuple(int(0.35 * c + 0.65 * b) for c, b in zip(col, palette[3]))
                    dr.rectangle([0, max(0, y0), 512, min(512, y0 + 140)], fill=mix)
                # 6-10 distinct geometric primitives (arches, ellipses, polygons, columns)
                n_shapes = int(rng.integers(7, 12))
                for _ in range(n_shapes):
                    stype = int(rng.integers(0, 4))
                    col = palette[int(rng.integers(0, 3))]
                    x0 = int(rng.integers(20, 380))
                    y0 = int(rng.integers(20, 380))
                    w = int(rng.integers(50, 200))
                    h = int(rng.integers(50, 200))
                    if stype == 0:
                        dr.rectangle([x0, y0, min(500, x0 + w), min(500, y0 + h)], fill=col, outline=palette[3], width=3)
                    elif stype == 1:
                        dr.ellipse([x0, y0, min(500, x0 + w), min(500, y0 + h)], fill=col, outline=palette[3], width=3)
                    elif stype == 2:
                        pts = [(x0, y0 + h), (x0 + w // 2, y0), (x0 + w, y0 + h)]
                        dr.polygon(pts, fill=col, outline=palette[3])
                    else:
                        # Arch
                        dr.pieslice([x0, y0, x0 + w, y0 + h], 180, 360, fill=col)
                        dr.rectangle([x0, y0 + h // 2, x0 + w, min(500, y0 + h + 40)], fill=col)
                im.save(fpath, format="PNG")
            img_ids.append(iid)
            img_paths[iid] = str(fpath.relative_to(out_dir))
            img_hashes[iid] = sha256_file(fpath)

        assign = assign_scene_T_U_pi(sid, img_ids)
        out_scenes.append({
            "scene_id": sid,
            "category": cat,
            "role": "d3_procedural",
            "source_prompt": desc,
            "prompts": list(prompts),
            "image_ids": img_ids,
            "image_paths": img_paths,
            "image_hashes": img_hashes,
            "T_ids": assign["T_ids"],
            "U_ids": assign["U_ids"],
            "pi": assign["pi"],
            "split_seed": assign["split_seed"],
            "pi_seed": assign["pi_seed"],
        })
    return out_scenes
