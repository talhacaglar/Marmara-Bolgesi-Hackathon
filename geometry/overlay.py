"""Overlay visualization (FLAME wireframe + landmarks + profile contours over photos)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .fit import project_points_np
from .flame import NOSE_MIDLINE_CHAIN_VERTS, FlameModel, compute_face_normals


def render_overlay(
    rgb: np.ndarray,
    flame: FlameModel,
    verts: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    view_name: str,
    source: str,
    out_path: str | Path,
    landmarks_2d: Optional[np.ndarray] = None,
    vis_weights: Optional[np.ndarray] = None,
    reproj_err_px: Optional[float] = None,
    nose_err_px: Optional[float] = None,
    profile_photo_contour: Optional[np.ndarray] = None,
    profile_before_contour: Optional[np.ndarray] = None,
    profile_after_contour: Optional[np.ndarray] = None,
    silhouette_err_text: Optional[str] = None,
    max_side: int = 1600,
) -> Path:
    """Draw translucent FLAME wireframe, nose midline, and landmarks onto `rgb` and save JPEG."""
    h_orig, w_orig = rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h_orig, w_orig)))
    if scale < 1.0:
        w_out = max(1, int(round(w_orig * scale)))
        h_out = max(1, int(round(h_orig * scale)))
        img_bgr = cv2.cvtColor(
            cv2.resize(rgb, (w_out, h_out), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2BGR,
        )
    else:
        w_out, h_out = w_orig, h_orig
        img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    K64 = K.astype(np.float64)
    R64 = R.astype(np.float64)
    t64 = t.astype(np.float64)
    v64 = verts.astype(np.float64)

    proj_v, z_v = project_points_np(v64, K64, R64, t64)
    pts_scaled = (proj_v * scale).astype(np.int32)

    # Front-facing triangle filter (camera-space normal facing camera)
    fn_world = compute_face_normals(v64, flame.faces)
    fn_cam = fn_world @ R64.T
    tri_centers_cam = (v64[flame.faces].mean(axis=1) @ R64.T) + t64[None, :]
    front_tri = (np.sum(fn_cam * tri_centers_cam, axis=1) < 0.0) & np.all(z_v[flame.faces] > 0.05, axis=1)

    wire_layer = img_bgr.copy()
    nose_mask = flame.nose_mask
    face_tri_front = front_tri & flame.face_tri_mask
    nose_tri_front = front_tri & nose_mask[flame.faces].any(axis=1)
    other_tri_front = front_tri & (~flame.face_tri_mask)

    # Draw subtle head wireframe, stronger face wireframe, highlighted nose wireframe
    def _draw_edges(tri_mask: np.ndarray, color: tuple[int, int, int], thickness: int) -> None:
        tris = flame.faces[tri_mask]
        if len(tris) == 0:
            return
        edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)
        segs = pts_scaled[edges]  # (E, 2, 2)
        in_bounds = (
            (segs[:, :, 0] >= -200).all(axis=1)
            & (segs[:, :, 0] <= w_out + 200).all(axis=1)
            & (segs[:, :, 1] >= -200).all(axis=1)
            & (segs[:, :, 1] <= h_out + 200).all(axis=1)
        )
        segs = segs[in_bounds]
        if len(segs) > 0:
            cv2.polylines(wire_layer, [s for s in segs], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    _draw_edges(other_tri_front, (140, 140, 140), 1)
    _draw_edges(face_tri_front & (~nose_tri_front), (220, 180, 70), 1)
    _draw_edges(nose_tri_front, (0, 220, 255), 1)

    # Alpha-blend wireframe onto photo
    canvas = cv2.addWeighted(wire_layer, 0.45, img_bgr, 0.55, 0.0)

    # Draw crisp nose midline chain (nasion -> pronasale -> subnasale)
    mid_pts = pts_scaled[NOSE_MIDLINE_CHAIN_VERTS]
    cv2.polylines(canvas, [mid_pts], isClosed=False, color=(255, 80, 255), thickness=2, lineType=cv2.LINE_AA)

    # Draw landmark comparison if provided
    if landmarks_2d is not None:
        lmk_3d = flame.landmarks_from_verts_np(verts).astype(np.float64)
        pred_lmk, _ = project_points_np(lmk_3d, K64, R64, t64)
        pred_s = pred_lmk * scale
        det_s = landmarks_2d.astype(np.float64) * scale
        n_lmk = min(len(pred_s), len(det_s))
        for i in range(n_lmk):
            px_d = (int(round(det_s[i, 0])), int(round(det_s[i, 1])))
            px_p = (int(round(pred_s[i, 0])), int(round(pred_s[i, 1])))
            is_vis = True if vis_weights is None else (float(vis_weights[i]) > 0.2)
            if not is_vis:
                cv2.drawMarker(canvas, px_d, (130, 130, 130), cv2.MARKER_TILTED_CROSS, 6, 1)
                continue
            cv2.line(canvas, px_d, px_p, (0, 240, 240), 1, cv2.LINE_AA)
            det_col = (40, 230, 40) if not flame.is_nose[i] else (0, 255, 120)
            pred_col = (40, 40, 255) if not flame.is_nose[i] else (255, 0, 255)
            r_dot = 3 if flame.is_nose[i] else 2
            cv2.circle(canvas, px_d, r_dot, det_col, -1, cv2.LINE_AA)
            cv2.circle(canvas, px_p, r_dot, pred_col, -1, cv2.LINE_AA)

    # Draw optional profile silhouette contours (for S6)
    if profile_photo_contour is not None and len(profile_photo_contour) > 1:
        c_pts = np.round(profile_photo_contour * scale).astype(np.int32)
        cv2.polylines(canvas, [c_pts], isClosed=False, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
    if profile_before_contour is not None and len(profile_before_contour) > 1:
        c_pts = np.round(profile_before_contour * scale).astype(np.int32)
        cv2.polylines(canvas, [c_pts], isClosed=False, color=(40, 40, 255), thickness=2, lineType=cv2.LINE_AA)
    if profile_after_contour is not None and len(profile_after_contour) > 1:
        c_pts = np.round(profile_after_contour * scale).astype(np.int32)
        cv2.polylines(canvas, [c_pts], isClosed=False, color=(255, 255, 0), thickness=2, lineType=cv2.LINE_AA)

    # Draw compact readable HUD banner
    lines = [f"{view_name}  [{source}]  f={K[0,0]:.0f}px"]
    if reproj_err_px is not None:
        nose_str = f"  nose={nose_err_px:.1f}px" if nose_err_px is not None else ""
        lines.append(f"reproj={reproj_err_px:.1f}px{nose_str}")
    if silhouette_err_text:
        lines.append(silhouette_err_text)

    bar_h = 28 * len(lines) + 14
    cv2.rectangle(canvas, (0, 0), (min(w_out, 520), bar_h), (20, 20, 20), -1)
    for idx, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (12, 24 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out
