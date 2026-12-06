"""Reference Python deformer matching web/js/deformer.js and SOZLESME.md §3."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .geometry_ops import compute_face_normals_and_areas


def load_tools_spec(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _estimate_midline_x(verts: np.ndarray, spec: Mapping[str, Any]) -> float:
    lm = spec.get("landmarks") or {}
    vals = []
    for k in ("glabella", "nasion", "labrale_superius"):
        vid = lm.get(k)
        if isinstance(vid, int) and 0 <= vid < len(verts):
            vals.append(float(verts[vid, 0]))
    if vals:
        return sum(vals) / len(vals)
    mirror = spec.get("mirror") or []
    mvals = [float(verts[i, 0]) for i, m in enumerate(mirror) if m == i and i < len(verts)]
    return sum(mvals) / len(mvals) if mvals else 0.0


def _resolve_pivot(tool: Mapping[str, Any], verts: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    pv = tool.get("pivot")
    if isinstance(pv, int) and 0 <= pv < len(verts):
        return verts[pv].copy()
    pvv = tool.get("pivot_vertex")
    if isinstance(pvv, int) and 0 <= pvv < len(verts):
        return verts[pvv].copy()
    if isinstance(pv, list) and len(pv) == 3:
        if any(abs(float(c)) >= 1e-9 for c in pv):
            return np.asarray(pv, dtype=np.float64)
    sn = (spec.get("landmarks") or {}).get("subnasale")
    if isinstance(sn, int) and 0 <= sn < len(verts):
        return verts[sn].copy()
    return np.zeros(3, dtype=np.float64)


def apply_tools(
    base_verts_m: np.ndarray,
    spec: Mapping[str, Any],
    values: Mapping[str, float],
) -> np.ndarray:
    """Apply `tools.json` sliders in canonical order: linear -> rotation -> deviation.

    Bit-exact zero state (T3): if all active slider values are 0, returns an exact copy of `base_verts_m`.
    """
    base = np.asarray(base_verts_m, dtype=np.float64)
    tools = spec.get("tools") or []

    # Check if any tool is active (exact zero-state shortcut matching deformer.js T3)
    if not any(abs(float(values.get(t["id"], 0.0))) >= 1e-9 for t in tools):
        return base.copy()

    cur = base.copy()

    # 1. LINEAR tools (commutative additive sum)
    for tool in tools:
        if tool.get("kind") != "linear":
            continue
        val = float(values.get(tool["id"], 0.0))
        if abs(val) < 1e-9:
            continue
        idx = np.asarray(tool["idx"], dtype=np.int64)
        disp = np.asarray(tool["disp"], dtype=np.float64)
        if len(idx) == 0:
            continue
        cur[idx] += val * disp

    # 2. ROTATION tools (Rodrigues blended rotation)
    for tool in tools:
        if tool.get("kind") != "rotation":
            continue
        val_deg = float(values.get(tool["id"], 0.0))
        if abs(val_deg) < 1e-9:
            continue
        idx = np.asarray(tool["idx"], dtype=np.int64)
        weights = np.asarray(tool["w"], dtype=np.float64)
        if len(idx) == 0:
            continue
        pivot = _resolve_pivot(tool, cur, spec)
        axis = np.asarray(tool.get("axis", [1.0, 0.0, 0.0]), dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        rad_base = math.radians(val_deg)

        r = cur[idx] - pivot[None, :]
        theta = rad_base * weights
        cos_t = np.cos(theta)[:, None]
        sin_t = np.sin(theta)[:, None]
        one_m_cos = 1.0 - cos_t

        cross = np.cross(axis[None, :], r)
        dot = np.sum(r * axis[None, :], axis=1, keepdims=True)
        cur[idx] = pivot[None, :] + r * cos_t + cross * sin_t + axis[None, :] * dot * one_m_cos

    # 3. DEVIATION tools (symmetric midline reflection averaging: 0.5 * alpha * w -> exact midline at 100%)
    mirror = spec.get("mirror")
    if mirror is not None:
        mirror_arr = np.asarray(mirror, dtype=np.int64)
        for tool in tools:
            if tool.get("kind") != "deviation":
                continue
            val_pct = float(values.get(tool["id"], 0.0))
            if abs(val_pct) < 1e-9:
                continue
            idx = np.asarray(tool["idx"], dtype=np.int64)
            weights = np.asarray(tool["w"], dtype=np.float64)
            if len(idx) == 0:
                continue
            alpha = val_pct / 100.0
            mid_x = _estimate_midline_x(cur, spec)
            pre = cur.copy()
            m_idx = mirror_arr[idx]

            sym = pre[m_idx].copy()
            sym[:, 0] = 2.0 * mid_x - sym[:, 0]

            # Symmetrized target is 0.5 * (pre[v] + sym[v]), so delta = 0.5 * (sym - pre)
            f = (0.5 * alpha * weights)[:, None]
            cur[idx] = pre[idx] + f * (sym - pre[idx])

    return cur


def evaluate_mesh_artifacts(
    base_verts_m: np.ndarray,
    deformed_verts_m: np.ndarray,
    faces: np.ndarray,
    mirror: np.ndarray,
    active_idx: np.ndarray | None = None,
    alar_rim_l: list[int] | None = None,
    alar_rim_r: list[int] | None = None,
    columella_ids: list[int] | None = None,
) -> dict[str, float | int]:
    """Compute T5 artifact metrics between base and deformed meshes."""
    fn0, a0 = compute_face_normals_and_areas(base_verts_m, faces)
    fn1, a1 = compute_face_normals_and_areas(deformed_verts_m, faces)

    dots = np.sum(fn0 * fn1, axis=1)
    flipped_faces = int(np.sum(dots <= 0.0))
    angles_deg = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    max_normal_deg = float(np.max(angles_deg))

    # Area ratio on non-degenerate triangles
    valid_area = a0 > 1e-10
    ratios = a1[valid_area] / a0[valid_area]
    min_area_ratio = float(np.min(ratios))
    max_area_ratio = float(np.max(ratios))

    # Midline crossing check for non-midline vertices that moved
    midline_crossings = 0
    cx = float(np.mean(base_verts_m[mirror == np.arange(len(base_verts_m)), 0]))
    check_ids = active_idx if active_idx is not None else np.arange(len(base_verts_m))
    for v in check_ids:
        v_int = int(v)
        m_int = int(mirror[v_int])
        if m_int == v_int:
            continue
        dx0 = float(base_verts_m[v_int, 0] - base_verts_m[m_int, 0])
        dx1 = float(deformed_verts_m[v_int, 0] - deformed_verts_m[m_int, 0])
        if dx0 * dx1 <= 0.0:
            midline_crossings += 1

    # Alar rim to columella minimum distance (mm)
    min_alar_col_mm = float("inf")
    if alar_rim_l and alar_rim_r and columella_ids:
        col_pts = deformed_verts_m[columella_ids]
        for side_ids in (alar_rim_l, alar_rim_r):
            rim_pts = deformed_verts_m[side_ids]
            d_mat = np.linalg.norm(rim_pts[:, None, :] - col_pts[None, :, :], axis=-1) * 1000.0
            min_alar_col_mm = min(min_alar_col_mm, float(np.min(d_mat)))

    return {
        "flipped_faces": flipped_faces,
        "max_normal_deg": max_normal_deg,
        "min_area_ratio": min_area_ratio,
        "max_area_ratio": max_area_ratio,
        "midline_crossings": midline_crossings,
        "min_alar_columella_mm": min_alar_col_mm,
    }
