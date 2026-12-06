"""Build `web/tools.json` conforming to SOZLESME.md §3 and web/js/deformer.js."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .geometry_ops import (
    DEFAULT_ASSETS_DIR,
    FlameTemplate,
    REPO_ROOT,
    load_flame_template,
    solve_biharmonic_weights,
)
from .landmarks import (
    ALAR_FLARE_L,
    ALAR_FLARE_R,
    COLUMELLA_ANCHOR,
    COLUMELLA_CHAIN,
    DORSAL_VAULT,
    DORSAL_WALL_L,
    DORSAL_WALL_R,
    LANDMARKS,
    SUPRATIP_BREAK,
    SUPRATIP_VERT,
    TIP_DEFINING_L,
    TIP_DEFINING_R,
    sagittal_chord_normal,
)


def _round_list(arr: np.ndarray, decimals: int = 7) -> list:
    return np.round(arr, decimals).tolist()


def _pack_linear_sagittal(
    tmpl: FlameTemplate,
    w: np.ndarray,
    direction_unit: np.ndarray,
    *,
    tool_id: str,
    label: str,
    vmin: float,
    vmax: float,
    step: float,
    level: str,
    view: str,
    order: int,
    anchor: int,
    measure: str,
    r_out_mm: float,
) -> dict[str, Any]:
    """Pack a sparse linear tool whose unit displacement is 1 mm (0.001 m) along `direction_unit`."""
    d = np.asarray(direction_unit, dtype=np.float64)
    d[0] = 0.0  # Enforce strict sagittal symmetry (d_x = 0)
    d = d / float(np.linalg.norm(d))

    idx = np.where(w > 0.0)[0]
    disp = (0.001 * w[idx])[:, None] * d[None, :]  # meters per 1 mm slider unit
    return {
        "id": tool_id,
        "label": label,
        "unit": "mm",
        "min": vmin,
        "max": vmax,
        "step": step,
        "level": level,
        "view": view,
        "order": order,
        "kind": "linear",
        "idx": [int(i) for i in idx],
        "disp": _round_list(disp, 7),
        "anchor": int(anchor),
        "direction": _round_list(d, 6),
        "measure": measure,
        "r_out_mm": r_out_mm,
    }


def _pack_linear_width(
    tmpl: FlameTemplate,
    w: np.ndarray,
    *,
    tool_id: str,
    label: str,
    vmin: float,
    vmax: float,
    step: float,
    level: str,
    view: str,
    order: int,
    anchor_pair: tuple[int, int],
    measure: str,
    r_out_mm: float,
    dome_z_ratio: float = 0.0,
) -> dict[str, Any]:
    """Pack a sparse symmetric lateral width tool: each side moves ±0.5 mm per 1 mm total width.

    When `dome_z_ratio > 0`, narrowing (`-s`) adds a gentle tangential outward `+z` component
    (`-dome_z_ratio * 0.5 mm/mm`) proportional to `w`, preserving rounded nasal dome/bridge curvature
    instead of pinching a sharp vertical midline ridge.
    """
    w_lat = w.copy()
    # Midline vertices must have strictly zero lateral motion
    w_lat[tmpl.side_sign == 0.0] = 0.0
    idx = np.where(w_lat > 0.0)[0]
    disp = np.zeros((len(idx), 3), dtype=np.float64)
    disp[:, 0] = 0.0005 * w_lat[idx] * tmpl.side_sign[idx]  # ±0.0005 m/mm -> 1.0000 mm total width
    if dome_z_ratio != 0.0:
        disp[:, 2] = -float(dome_z_ratio) * 0.0005 * w_lat[idx]
    return {
        "id": tool_id,
        "label": label,
        "unit": "mm",
        "min": vmin,
        "max": vmax,
        "step": step,
        "level": level,
        "view": view,
        "order": order,
        "kind": "linear",
        "idx": [int(i) for i in idx],
        "disp": _round_list(disp, 7),
        "anchor": int(anchor_pair[0]),
        "anchor_pair": [int(anchor_pair[0]), int(anchor_pair[1])],
        "measure": measure,
        "r_out_mm": r_out_mm,
    }


def build_core_tools(tmpl: FlameTemplate) -> list[dict[str, Any]]:
    """Build the 6 mandatory core rhinoplasty tools (Category B core, 24 pts)."""
    v = tmpl.verts
    nasion = LANDMARKS["nasion"]
    rhinion = LANDMARKS["rhinion"]
    pronasale = LANDMARKS["pronasale"]
    subnasale = LANDMARKS["subnasale"]
    al_l = LANDMARKS["alar_crease_l"]
    al_r = LANDMARKS["alar_crease_r"]

    tools: list[dict[str, Any]] = []

    # 1. Dorsal hump (-4 / +2 mm, right90): perpendicular to nasion -> pronasale chord.
    # The bony-cartilaginous vault (rhinion and its ridge neighbours) is the plateau (w = 1) and the
    # weight tapers over a wide radius into nasion and the tip:
    # - rhinion alone (r_out 16) carved a notch: -4 mm lowered the profile only ~1 mm;
    # - the full ridge down to 3508 (w = 1 four millimetres above the pinned tip) dropped the dorsum
    #   right up to the tip, so the tip popped out as a beak (+28 deg sharper at pronasale).
    hump_dir = sagittal_chord_normal(v[nasion], v[pronasale])
    w_hump = solve_biharmonic_weights(
        tmpl,
        anchors=DORSAL_VAULT,
        r_core_mm=2.0,
        r_out_mm=28.0,
        pin_verts=[nasion, pronasale, al_l, al_r],
        pin_radius_mm=0.0,
    )
    tools.append(
        _pack_linear_sagittal(
            tmpl,
            w_hump,
            hump_dir,
            tool_id="dorsal_hump",
            label="Burun sırtı kemeri",
            vmin=-4.0,
            vmax=2.0,
            step=0.1,
            level="temel",
            view="right90",
            order=10,
            anchor=rhinion,
            measure="hump_mm",
            r_out_mm=16.0,
        )
    )

    # 2. Tip projection (-4 / +4 mm, right90): +z axis (matches Goode numerator in deformer.js)
    # Wider biharmonic transition (r_core 2.5, r_out 28 mm) avoids creasing the soft triangle / nostril roof.
    w_proj = solve_biharmonic_weights(
        tmpl,
        anchors=[pronasale],
        r_core_mm=2.5,
        r_out_mm=28.0,
        pin_verts=[nasion, al_l, al_r, subnasale],
        pin_radius_mm=0.0,
    )
    tools.append(
        _pack_linear_sagittal(
            tmpl,
            w_proj,
            np.array([0.0, 0.0, 1.0]),
            tool_id="tip_projection",
            label="Burun ucu çıkıntısı",
            vmin=-4.0,
            vmax=4.0,
            step=0.1,
            level="temel",
            view="right90",
            order=20,
            anchor=pronasale,
            measure="tip_projection_mm",
            r_out_mm=28.0,
        )
    )

    # 3. Tip rotation (-15 / +15 deg, right90): Rodrigues rotation around subnasale, axis=[-1, 0, 0] (+deg = tip UP)
    w_rot = solve_biharmonic_weights(
        tmpl,
        anchors=[pronasale],
        r_core_mm=2.5,
        r_out_mm=30.0,
        pin_verts=[nasion, al_l, al_r, LANDMARKS["labrale_superius"]],
        pin_radius_mm=1.0,
    )
    rot_idx = np.where(w_rot > 0.0)[0]
    tools.append(
        {
            "id": "tip_rotation",
            "label": "Burun ucu kalkıklığı",
            "unit": "deg",
            "min": -15.0,
            "max": 15.0,
            "step": 0.5,
            "level": "temel",
            "view": "right90",
            "order": 30,
            "kind": "rotation",
            "pivot": [0.0, 0.0, 0.0],
            "pivot_vertex": int(subnasale),
            "axis": [-1.0, 0.0, 0.0],
            "idx": [int(i) for i in rot_idx],
            "w": _round_list(w_rot[rot_idx], 6),
            "anchor": int(pronasale),
            "measure": "nasolabial_deg",
            "r_out_mm": 30.0,
        }
    )

    # 4. Tip width (-3 / +1 mm, bottom): tip-defining points 1819 / 2922
    # Tangential dome-preserving z ratio (0.24 ≈ dz/dx of template tip dome) keeps the tip lobule
    # round instead of pinching edge [3526, 3564] into a sharp vertical ridge.
    w_tipw = solve_biharmonic_weights(
        tmpl,
        anchors=[TIP_DEFINING_L, TIP_DEFINING_R],
        r_core_mm=0.5,
        r_out_mm=20.0,
        pin_verts=[nasion, al_l, al_r],
        pin_midline=True,
    )
    tools.append(
        _pack_linear_width(
            tmpl,
            w_tipw,
            tool_id="tip_width",
            label="Burun ucu genişliği",
            vmin=-3.0,
            vmax=1.0,
            step=0.1,
            level="temel",
            view="bottom",
            order=40,
            anchor_pair=(TIP_DEFINING_L, TIP_DEFINING_R),
            measure="tip_width_mm",
            r_out_mm=20.0,
            dome_z_ratio=0.24,
        )
    )

    # 5. Alar base width (-4 / +2 mm, bottom): alar base / subalare 1610 / 2746
    w_alar = solve_biharmonic_weights(
        tmpl,
        anchors=[al_l, al_r],
        r_core_mm=3.5,
        r_out_mm=15.0,
        pin_verts=[pronasale, nasion, subnasale] + COLUMELLA_CHAIN,
        pin_midline=True,
    )
    tools.append(
        _pack_linear_width(
            tmpl,
            w_alar,
            tool_id="alar_base_width",
            label="Kanat tabanı genişliği",
            vmin=-4.0,
            vmax=2.0,
            step=0.1,
            level="temel",
            view="bottom",
            order=50,
            anchor_pair=(al_l, al_r),
            measure="alar_base_width_mm",
            r_out_mm=15.0,
        )
    )

    # 6. Dorsal width (-2 / +2 mm, front): dorsal sidewalls at rhinion level 3816 / 3606
    # Broader sidewall support (22 mm) + gentle dome_z_ratio preserves smooth dorsal aesthetic lines.
    w_dorsw = solve_biharmonic_weights(
        tmpl,
        anchors=[DORSAL_WALL_L, DORSAL_WALL_R],
        r_core_mm=2.0,
        r_out_mm=22.0,
        pin_verts=[nasion, pronasale, al_l, al_r],
        pin_midline=True,
    )
    tools.append(
        _pack_linear_width(
            tmpl,
            w_dorsw,
            tool_id="dorsal_width",
            label="Burun sırtı genişliği",
            vmin=-2.0,
            vmax=2.0,
            step=0.1,
            level="temel",
            view="front",
            order=60,
            anchor_pair=(DORSAL_WALL_L, DORSAL_WALL_R),
            measure="dorsal_width_mm",
            r_out_mm=22.0,
            dome_z_ratio=0.35,
        )
    )

    return tools


def build_extra_tools(tmpl: FlameTemplate) -> list[dict[str, Any]]:
    """Build the 6 extra rhinoplasty tools (Category B extra, +6 pts)."""
    v = tmpl.verts
    nasion = LANDMARKS["nasion"]
    pronasale = LANDMARKS["pronasale"]
    subnasale = LANDMARKS["subnasale"]
    al_l = LANDMARKS["alar_crease_l"]
    al_r = LANDMARKS["alar_crease_r"]

    tools: list[dict[str, Any]] = []

    # 7. Radix (-3 / +3 mm, right90): nasion sagittal outward normal (transitions smoothly to glabella)
    radix_dir = sagittal_chord_normal(v[nasion], v[pronasale])
    w_radix = solve_biharmonic_weights(
        tmpl,
        anchors=[nasion],
        r_core_mm=1.5,
        r_out_mm=18.0,
        pin_verts=[LANDMARKS["rhinion"], pronasale, LANDMARKS["glabella"]],
        pin_radius_mm=0.0,
    )
    tools.append(
        _pack_linear_sagittal(
            tmpl,
            w_radix,
            radix_dir,
            tool_id="radix",
            label="Burun kökü (radiks)",
            vmin=-3.0,
            vmax=3.0,
            step=0.1,
            level="ek",
            view="right90",
            order=70,
            anchor=nasion,
            measure="radix_mm",
            r_out_mm=18.0,
        )
    )

    # 8. Nose length (-5 / +5 mm, right90): along sagittal nasion -> pronasale axis
    # Softer tip core & wider 34 mm transition cut nostril-roof creasing by >40%.
    len_vec = v[pronasale] - v[nasion]
    len_vec[0] = 0.0
    len_dir = len_vec / float(np.linalg.norm(len_vec))
    w_len = solve_biharmonic_weights(
        tmpl,
        anchors=[pronasale],
        r_core_mm=2.5,
        r_out_mm=34.0,
        pin_verts=[nasion, LANDMARKS["glabella"], LANDMARKS["labrale_superius"]],
        pin_radius_mm=1.0,
    )
    tools.append(
        _pack_linear_sagittal(
            tmpl,
            w_len,
            len_dir,
            tool_id="nose_length",
            label="Burun uzunluğu",
            vmin=-5.0,
            vmax=5.0,
            step=0.1,
            level="ek",
            view="right90",
            order=80,
            anchor=pronasale,
            measure="length_mm",
            r_out_mm=34.0,
        )
    )

    # 9. Columella show (-3 / +3 mm, right90): downward (-y) on mid-columella, alar rim & tip pinned
    w_col = solve_biharmonic_weights(
        tmpl,
        anchors=[COLUMELLA_ANCHOR],
        r_core_mm=0.5,
        r_out_mm=22.0,
        pin_verts=[nasion, pronasale, al_l, al_r, ALAR_FLARE_L, ALAR_FLARE_R, LANDMARKS["labrale_superius"]],
        pin_radius_mm=0.0,
    )
    tools.append(
        _pack_linear_sagittal(
            tmpl,
            w_col,
            np.array([0.0, -1.0, 0.0]),
            tool_id="columella_show",
            label="Kolumella görünümü",
            vmin=-3.0,
            vmax=3.0,
            step=0.1,
            level="ek",
            view="right90",
            order=90,
            anchor=COLUMELLA_ANCHOR,
            measure="columella_show_mm",
            r_out_mm=22.0,
        )
    )

    # 10. Alar flare (-2 / +2 mm, bottom): lateral alar convexity 1608/2744, alar base crease pinned
    w_flare = solve_biharmonic_weights(
        tmpl,
        anchors=[ALAR_FLARE_L, ALAR_FLARE_R],
        r_core_mm=1.5,
        r_out_mm=11.0,
        pin_verts=[al_l, al_r, 1618, 2750, 2057, 3092, pronasale, subnasale] + COLUMELLA_CHAIN,
        pin_midline=True,
    )
    tools.append(
        _pack_linear_width(
            tmpl,
            w_flare,
            tool_id="alar_flare",
            label="Kanat açıklığı (flare)",
            vmin=-2.0,
            vmax=2.0,
            step=0.1,
            level="ek",
            view="bottom",
            order=100,
            anchor_pair=(ALAR_FLARE_L, ALAR_FLARE_R),
            measure="alar_flare_mm",
            r_out_mm=11.0,
        )
    )

    # 11. Deviation correction (0 / 100 %, front): symmetrizes deviated nose onto face midline plane
    # Pin glabella, nasion, labrale_superius so the reference midline plane P is invariant during correction.
    dev_anchors = [LANDMARKS["rhinion"], SUPRATIP_VERT, pronasale, 3548, 3501, 3508]
    w_dev = solve_biharmonic_weights(
        tmpl,
        anchors=dev_anchors,
        r_core_mm=6.0,
        r_out_mm=24.0,
        pin_verts=[LANDMARKS["glabella"], nasion, LANDMARKS["labrale_superius"]],
        pin_radius_mm=0.0,
    )
    dev_idx = np.where(w_dev > 0.0)[0]
    tools.append(
        {
            "id": "deviation",
            "label": "Sapma düzeltme",
            "unit": "%",
            "min": 0,
            "max": 100,
            "step": 1,
            "level": "ek",
            "view": "front",
            "order": 110,
            "kind": "deviation",
            "idx": [int(i) for i in dev_idx],
            "w": _round_list(w_dev[dev_idx], 6),
            "anchor": int(pronasale),
            "measure": "deviation_pct",
            "r_out_mm": 24.0,
        }
    )

    # 12. Supratip (-2 / +2 mm, right90): dorsal break band just superior to tip, tip pinned.
    # Anchored one ridge ring above 3526 with a wide taper: 3526 sits only 4 mm from the pinned
    # pronasale, so anchoring it folded the profile by ~40 deg per 2 mm (sharp pit at -2 mm).
    # r_out 22 trades smoothness (19 deg per 2 mm) against overlap with dorsal_hump: rhinion moves
    # 0.51 of the slider (0.64 at r_out 26, which was smoother but blurred the two tools).
    supra_dir = sagittal_chord_normal(v[nasion], v[pronasale])
    w_supra = solve_biharmonic_weights(
        tmpl,
        anchors=[SUPRATIP_BREAK],
        r_core_mm=0.0,
        r_out_mm=22.0,
        pin_verts=[pronasale, nasion, al_l, al_r],
        pin_radius_mm=0.0,
    )
    tools.append(
        _pack_linear_sagittal(
            tmpl,
            w_supra,
            supra_dir,
            tool_id="supratip",
            label="Uç üstü (supratip)",
            vmin=-2.0,
            vmax=2.0,
            step=0.1,
            level="ek",
            view="right90",
            order=120,
            anchor=SUPRATIP_BREAK,
            measure="supratip_mm",
            r_out_mm=22.0,
        )
    )

    return tools


def build_tools_spec(
    assets_dir: Optional[Path | str] = None,
    include_extra: bool = True,
) -> dict[str, Any]:
    """Generate the full `tools.json` dictionary conforming to SOZLESME.md §3."""
    tmpl = load_flame_template(assets_dir)
    tools = build_core_tools(tmpl)
    if include_extra:
        tools.extend(build_extra_tools(tmpl))

    return {
        "version": 1,
        "mirror": [int(m) for m in tmpl.mirror],
        "landmarks": {k: int(v) for k, v in LANDMARKS.items()},
        "tools": tools,
    }


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build web/tools.json for FLAME 2023 Open nose editing.")
    parser.add_argument(
        "--assets",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help="Path to assets/ directory containing flame2023_Open.pkl and FLAME_masks.pkl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "web" / "tools.json",
        help="Output JSON path (default: web/tools.json)",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Emit only the 6 core tools (temel)",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    spec = build_tools_spec(args.assets, include_extra=not args.core_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, separators=(",", ":"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Wrote {args.out} ({len(spec['tools'])} tools, {size_kb:.1f} KB) in {dt_ms:.1f} ms")


if __name__ == "__main__":
    main()
