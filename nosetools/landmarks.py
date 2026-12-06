"""Canonical FLAME 2023 Open nose landmarks and clinical metrics (SOZLESME.md §3)."""

from __future__ import annotations

import math
from typing import Mapping, Optional

import numpy as np

# Visually & geometrically verified vertex IDs on flame2023_Open.pkl (5023 verts):
#   +x = person's left (viewer's right), +y = up, +z = forward
#   - glabella:         3704  (brow-level forehead midline; NFA ~156.8 deg on template)
#   - nasion:           3560  (deepest nasofrontal concavity; MP 168)
#   - rhinion:          3521  (dorsal midpoint / hump apex)
#   - supratip:         3526  (immediately superior to tip)
#   - pronasale:        3564  (most projecting nasal tip; MP 4)
#   - subnasale:        3551  (columella-philtrum junction; exact rotation pivot)
#   - labrale_superius: 3541  (upper lip vermilion peak; MP 0)
#   - alar_crease_l/r:  1610 / 2746 (subalare / alar base; template Goode = 0.561, ideal 0.55-0.60)
LANDMARKS: dict[str, int] = {
    "nasion": 3560,
    "rhinion": 3521,
    "pronasale": 3564,
    "subnasale": 3551,
    "alar_crease_l": 1610,
    "alar_crease_r": 2746,
    "glabella": 3704,
    "labrale_superius": 3541,
}

# Additional verified anatomical anchor IDs for the 12 rhinoplasty tools
TIP_DEFINING_L = 1819
TIP_DEFINING_R = 2922

DORSAL_WALL_L = 3816
DORSAL_WALL_R = 3606

ALAR_FLARE_L = 1608
ALAR_FLARE_R = 2744

# Midline bony-cartilaginous vault: rhinion 3521 and its upper/lower ridge neighbours (hump plateau)
DORSAL_VAULT = [3548, 3521, 3501]

# Midline profile chain nasion -> pronasale -> columella top, used for profile smoothness checks
PROFILE_CHAIN = [3560, 3516, 3518, 3561, 3548, 3521, 3501, 3508, 3526, 3564, 3563]

SUPRATIP_VERT = 3526
# Supratip break anchor for the supratip tool: one ridge ring above 3526 (~8 mm above pronasale), so the
# depression can taper into the pinned tip instead of folding over the last 4 mm
SUPRATIP_BREAK = 3508
COLUMELLA_ANCHOR = 3573
COLUMELLA_CHAIN = [3534, 3571, 3573, 3527, 3575]

# Left/right outer alar rim vertices used for T5 alar-columella clearance verification
ALAR_RIM_L = [1645, 1638, 3817, 1608, 1610]
ALAR_RIM_R = [2762, 2755, 3607, 2744, 2746]


def _sagittal_angle_deg(a: np.ndarray, v: np.ndarray, b: np.ndarray) -> Optional[float]:
    """2D angle (degrees) in the sagittal (y, z) plane at vertex `v` — matches deformer.js 1:1."""
    u1, u2 = float(a[1] - v[1]), float(a[2] - v[2])
    v1, v2 = float(b[1] - v[1]), float(b[2] - v[2])
    denom = math.hypot(u1, u2) * math.hypot(v1, v2)
    if denom < 1e-9:
        return None
    cos_a = min(1.0, max(-1.0, (u1 * v1 + u2 * v2) / denom))
    return math.degrees(math.acos(cos_a))


def compute_metrics(
    verts_m: np.ndarray,
    landmarks: Mapping[str, int] = LANDMARKS,
) -> dict[str, Optional[float]]:
    """Compute clinical nasal measurements matching web/js/deformer.js `computeMetrics`."""
    g = verts_m[int(landmarks["glabella"])]
    n = verts_m[int(landmarks["nasion"])]
    prn = verts_m[int(landmarks["pronasale"])]
    sn = verts_m[int(landmarks["subnasale"])]
    ls = verts_m[int(landmarks["labrale_superius"])]
    al_l = verts_m[int(landmarks["alar_crease_l"])]
    al_r = verts_m[int(landmarks["alar_crease_r"])]

    length_mm = float(np.linalg.norm(prn - n)) * 1000.0
    al_mid_z = 0.5 * (float(al_l[2]) + float(al_r[2]))
    projection_mm = abs(float(prn[2]) - al_mid_z) * 1000.0
    goode_ratio = projection_mm / length_mm if length_mm > 1e-4 else None

    nasofrontal_deg = _sagittal_angle_deg(g, n, prn)
    nasolabial_deg = _sagittal_angle_deg(prn, sn, ls)

    return {
        "lengthMm": length_mm,
        "projectionMm": projection_mm,
        "goodeRatio": goode_ratio,
        "nasofrontalDeg": nasofrontal_deg,
        "nasolabialDeg": nasolabial_deg,
    }


def sagittal_chord_normal(p_start: np.ndarray, p_end: np.ndarray) -> np.ndarray:
    """Outward unit normal in the sagittal (y, z) plane perpendicular to `p_start -> p_end`."""
    dy = float(p_end[1] - p_start[1])
    dz = float(p_end[2] - p_start[2])
    # For nasion -> pronasale (dy < 0, dz > 0), (+dz, -dy) points outward (+y, +z)
    ny, nz = dz, -dy
    if nz < 0.0:
        ny, nz = -ny, -nz
    norm = math.hypot(ny, nz)
    return np.array([0.0, ny / norm, nz / norm], dtype=np.float64)
