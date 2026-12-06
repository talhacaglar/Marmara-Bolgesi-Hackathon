"""UV geometry buffer and region masks derived from flame_uv.npz & FLAME_masks.pkl."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class UVLayout:
    size: int
    vt: np.ndarray          # (6438, 2) float32
    ft: np.ndarray          # (9976, 3) int32
    flame_id: np.ndarray    # (6438,) int32
    tri_id: np.ndarray      # (H, W) int32, -1 outside UV islands
    bary: np.ndarray        # (H, W, 3) float32
    valid: np.ndarray       # (H, W) bool
    region_masks: dict[str, np.ndarray]  # name -> (H, W) bool


_LAYOUT_CACHE: dict[tuple[str, int], UVLayout] = {}


def compute_seam_aware_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted vertex normals on the 5023 topological FLAME mesh."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)

    normals = np.zeros_like(verts, dtype=np.float32)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.maximum(lengths, 1e-12)
    return (normals / lengths).astype(np.float32)


def _rasterize_uv_triangles(
    vt: np.ndarray,
    ft: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize UV triangles to (tri_id, bary) buffers at resolution size x size.

    Uses OpenCV fillConvexPoly for C++-speed triangle ID rasterization (~20 ms)
    followed by vectorized barycentric coordinate computation (~80 ms for 2048^2).
    """
    # OpenGL UV (v=0 bottom) -> image row (y=0 top) to match trimesh glTF TEXCOORD_0 flip
    uv_px = np.empty_like(vt, dtype=np.float32)
    uv_px[:, 0] = vt[:, 0] * (size - 1)
    uv_px[:, 1] = (1.0 - vt[:, 1]) * (size - 1)

    tri_id_map = np.full((size, size), -1, dtype=np.int32)
    pts_int = np.rint(uv_px).astype(np.int32)
    for tid in range(len(ft)):
        tri_pts = pts_int[ft[tid]]
        cv2.fillConvexPoly(tri_id_map, tri_pts, int(tid))

    valid = tri_id_map >= 0
    ys, xs = np.nonzero(valid)
    tids = tri_id_map[ys, xs]

    p0 = uv_px[ft[tids, 0]]
    p1 = uv_px[ft[tids, 1]]
    p2 = uv_px[ft[tids, 2]]

    v0 = p1 - p0
    v1 = p2 - p0
    v2x = xs.astype(np.float32) - p0[:, 0]
    v2y = ys.astype(np.float32) - p0[:, 1]

    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    safe_denom = np.where(np.abs(denom) < 1e-10, 1.0, denom)
    w1 = (v2x * v1[:, 1] - v1[:, 0] * v2y) / safe_denom
    w2 = (v0[:, 0] * v2y - v2x * v0[:, 1]) / safe_denom
    w0 = 1.0 - w1 - w2

    # Clamp slight edge-pixel overshoot from integer polygon fill
    w0 = np.clip(w0, 0.0, 1.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0)
    wsum = np.maximum(w0 + w1 + w2, 1e-8)

    bary = np.zeros((size, size, 3), dtype=np.float32)
    bary[ys, xs, 0] = w0 / wsum
    bary[ys, xs, 1] = w1 / wsum
    bary[ys, xs, 2] = w2 / wsum
    return tri_id_map, bary


def _build_region_masks(
    flame_masks_path: Path,
    ft: np.ndarray,
    flame_id: np.ndarray,
    tri_id_map: np.ndarray,
) -> dict[str, np.ndarray]:
    if not flame_masks_path.exists():
        return {}

    with open(flame_masks_path, "rb") as f:
        raw_masks = pickle.load(f, encoding="latin1")

    tri_flame = flame_id[ft]  # (9976, 3)
    valid = tri_id_map >= 0
    region_uv: dict[str, np.ndarray] = {}

    for name, vert_ids in raw_masks.items():
        vset = np.zeros(int(flame_id.max()) + 1, dtype=bool)
        ids = np.asarray(vert_ids, dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < len(vset))]
        vset[ids] = True
        tri_hit = vset[tri_flame].any(axis=1)
        uv_mask = np.zeros_like(valid, dtype=bool)
        uv_mask[valid] = tri_hit[tri_id_map[valid]]
        region_uv[name] = uv_mask

    return region_uv


_TEMPLATE_CACHE: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}


def _load_template(assets_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """FLAME mean head (v_template, faces) and vertex masks, loaded once per process."""
    key = str(Path(assets_path).resolve())
    if key not in _TEMPLATE_CACHE:
        with open(assets_path / "FLAME_masks.pkl", "rb") as f:
            vmasks = pickle.load(f, encoding="latin1")
        with open(assets_path / "flame2023_Open.pkl", "rb") as f:
            raw = pickle.load(f, encoding="latin1")
        _TEMPLATE_CACHE[key] = (
            np.asarray(raw["v_template"], dtype=np.float32),
            np.asarray(raw["f"], dtype=np.int32),
            vmasks,
        )
    return _TEMPLATE_CACHE[key]


def _build_under_chin_mask(
    assets_path: Path,
    ft: np.ndarray,
    flame_id: np.ndarray,
    tri_id_map: np.ndarray,
    ny_max: float = -0.25,
) -> np.ndarray | None:
    """UV texels of the downward-facing chin (below the lips) and neck (P3), from the FLAME template."""
    try:
        v_t, f_t, vmasks = _load_template(assets_path)
    except Exception:
        return None
    n = compute_seam_aware_normals(v_t, f_t)
    region = np.zeros(len(v_t), bool)
    face_ids = np.asarray(vmasks["face"])
    lips_y = float(v_t[np.asarray(vmasks["lips"]), 1].mean())
    region[face_ids[v_t[face_ids, 1] < lips_y]] = True
    region[np.asarray(vmasks["neck"])] = True
    region[np.asarray(vmasks["lips"])] = False
    tri_v = flame_id[ft]
    tri_ok = region[tri_v].all(axis=1) & (n[tri_v, 1].mean(axis=1) < ny_max)
    valid = tri_id_map >= 0
    out = np.zeros_like(valid)
    out[valid] = tri_ok[tri_id_map[valid]]
    return out


def _build_hair_scalp_mask(
    assets_path: Path,
    region_masks: dict[str, np.ndarray],
    ft: np.ndarray,
    flame_id: np.ndarray,
    tri_id_map: np.ndarray,
) -> np.ndarray | None:
    """UV texels that may carry hair (P1): scalp − neck − ears − face/forehead, and nothing below the ears.

    FLAME's `scalp` mask runs down the nape to y≈−137 mm; painting all of it with hair darkened most of
    the neck. Texels whose triangle reaches below the lowest ear vertex (FLAME template) count as skin.
    Used by both the projection rule ("only hair on the scalp") and the S11 hair paint.
    """
    if "scalp" not in region_masks:
        return None
    hair = region_masks["scalp"].copy()
    for k in ("neck", "left_ear", "right_ear", "face", "forehead"):
        if k in region_masks:
            hair &= ~region_masks[k]
    try:
        v_template, _, vmasks = _load_template(assets_path)
        ear_ids = np.concatenate([np.asarray(vmasks["left_ear"]), np.asarray(vmasks["right_ear"])])
        below_ear = v_template[:, 1] < float(v_template[ear_ids, 1].min())
        tri_below = below_ear[flame_id[ft]].any(axis=1)
        valid = tri_id_map >= 0
        below_uv = np.zeros_like(valid)
        below_uv[valid] = tri_below[tri_id_map[valid]]
        hair &= ~below_uv
    except Exception:
        pass
    return hair


def hair_scalp_mask(region_masks: dict[str, np.ndarray] | None) -> np.ndarray | None:
    """The hair-bearing scalp UV mask (see `_build_hair_scalp_mask`), with a fallback without the ear cut."""
    if not region_masks:
        return None
    if "hair_scalp" in region_masks:
        return region_masks["hair_scalp"]
    if "scalp" not in region_masks:
        return None
    hair = region_masks["scalp"].copy()
    for k in ("neck", "left_ear", "right_ear", "face", "forehead"):
        if k in region_masks:
            hair &= ~region_masks[k]
    return hair


def load_uv_layout(
    assets_dir: str | Path,
    size: int = 2048,
    cache_dir: str | Path | None = None,
) -> UVLayout:
    """Load and cache the static UV rasterization table and region masks."""
    assets_path = Path(assets_dir)
    key = (str(assets_path.resolve()), int(size))
    if key in _LAYOUT_CACHE:
        return _LAYOUT_CACHE[key]

    uv_path = assets_path / "flame_uv.npz"
    if not uv_path.exists():
        raise FileNotFoundError(f"flame_uv.npz bulunamadı: {uv_path}")

    uv_data = np.load(uv_path)
    vt = uv_data["vt"].astype(np.float32)
    ft = uv_data["ft"].astype(np.int32)
    flame_id = uv_data["flame_id"].astype(np.int32)

    tri_id_map = None
    bary = None
    cache_file = Path(cache_dir) / f"uv_lut_{size}.npz" if cache_dir else None
    if cache_file and cache_file.exists():
        try:
            cached = np.load(cache_file)
            tri_id_map = cached["tri_id"].astype(np.int32)
            bary = cached["bary"].astype(np.float32)
        except Exception:
            tri_id_map = None

    if tri_id_map is None or bary is None:
        tri_id_map, bary = _rasterize_uv_triangles(vt, ft, size)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, tri_id=tri_id_map, bary=bary)

    region_masks = _build_region_masks(
        assets_path / "FLAME_masks.pkl",
        ft,
        flame_id,
        tri_id_map,
    )
    hair = _build_hair_scalp_mask(assets_path, region_masks, ft, flame_id, tri_id_map)
    if hair is not None:
        region_masks["hair_scalp"] = hair
    under = _build_under_chin_mask(assets_path, ft, flame_id, tri_id_map)
    if under is not None:
        region_masks["under_chin"] = under
    layout = UVLayout(
        size=size,
        vt=vt,
        ft=ft,
        flame_id=flame_id,
        tri_id=tri_id_map,
        bary=bary,
        valid=tri_id_map >= 0,
        region_masks=region_masks,
    )
    _LAYOUT_CACHE[key] = layout
    return layout


def evaluate_uv_geometry(
    layout: UVLayout,
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D position and seam-aware 3D normal at every valid UV texel."""
    topo_normals = compute_seam_aware_normals(verts, faces)
    split_verts = verts[layout.flame_id]
    split_normals = topo_normals[layout.flame_id]

    size = layout.size
    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    norm_map = np.zeros((size, size, 3), dtype=np.float32)

    ys, xs = np.nonzero(layout.valid)
    tids = layout.tri_id[ys, xs]
    b = layout.bary[ys, xs]  # (M, 3)

    tri_v = layout.ft[tids]  # (M, 3)
    p = (
        b[:, 0:1] * split_verts[tri_v[:, 0]]
        + b[:, 1:2] * split_verts[tri_v[:, 1]]
        + b[:, 2:3] * split_verts[tri_v[:, 2]]
    )
    n = (
        b[:, 0:1] * split_normals[tri_v[:, 0]]
        + b[:, 1:2] * split_normals[tri_v[:, 1]]
        + b[:, 2:3] * split_normals[tri_v[:, 2]]
    )
    n_len = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n = n / n_len

    pos_map[ys, xs] = p
    norm_map[ys, xs] = n
    return pos_map, norm_map
