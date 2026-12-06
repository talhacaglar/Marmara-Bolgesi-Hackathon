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
    # Gıdı (under-chin): FLAME files it under `neck`; give it its own region so it is textured
    # together with the chin instead of with the throat.
    try:
        from geometry.flame import get_flame_model

        sub_w = get_flame_model(assets_path).submental_w
        vset = np.zeros(int(flame_id.max()) + 1, dtype=bool)
        vset[np.where(sub_w >= 0.5)[0]] = True
        valid_px = tri_id_map >= 0
        sub_uv = np.zeros_like(valid_px, dtype=bool)
        sub_uv[valid_px] = vset[flame_id[ft]].any(axis=1)[tri_id_map[valid_px]]
        region_masks["submental"] = sub_uv
    except Exception:
        pass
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
