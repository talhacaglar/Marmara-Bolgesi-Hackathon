"""Profile (±90 deg) silhouette segmentation, camera alignment, and nose refinement (S6)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve

from .fit import ViewObservation, camera_matrix_from_params, project_points_np
from .flame import (
    DEFAULT_ASSETS_DIR,
    NASION_VERT_ID,
    NOSE_MIDLINE_CHAIN_VERTS,
    PRONASALE_VERT_ID,
    SUBNASALE_VERT_ID,
    FlameModel,
    compute_face_normals,
)
from .landmarks import ImageInfo


@dataclass
class ProfileContour:
    """Extracted clean skin-vs-background facial profile curve in full-image pixel coordinates."""

    view_name: str
    side: str                     # 'right90' (nose points +u) or 'left90' (nose points -u)
    points_uv: np.ndarray         # (M, 2) float64 sorted top-to-bottom (increasing v)
    tip_uv: np.ndarray            # (2,) float64 detected nose peak in pixels
    nasion_v_est: float           # estimated v coordinate of nasion above tip
    chin_v_est: float             # estimated v coordinate of chin bottom
    face_bbox_uv: tuple[float, float, float, float]
    orientation_ok: bool
    head_top_v: Optional[float] = None   # full-image top of head+hair (only when uncropped)
    head_back_u: Optional[float] = None  # full-image rear edge of head+hair (only when uncropped)


@dataclass
class AlignedProfileCamera:
    view_name: str
    side: str
    K: np.ndarray                 # (3, 3) float64
    R: np.ndarray                 # (3, 3) float64
    t: np.ndarray                 # (3,) float64
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    non_nose_err_px: float


@dataclass
class ProfileRefineResult:
    refined_verts: np.ndarray     # (5023, 3) float32
    nose_refined: bool
    aligned_cameras: dict[str, AlignedProfileCamera]
    silhouette_errors: dict[str, object]
    overlay_data: dict[str, dict] = field(default_factory=dict)
    refined_shape: Optional[np.ndarray] = None  # (300,) float32 if global shape refined from profiles


_SEGMENTER_CACHE: dict[Path, mp_vision.ImageSegmenter] = {}


def get_image_segmenter(assets_dir: Optional[Path | str] = None) -> mp_vision.ImageSegmenter:
    """Return cached MediaPipe selfie_multiclass_256x256 ImageSegmenter."""
    base = (Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR).resolve()
    model_path = base / "selfie_multiclass_256x256.tflite"
    if model_path not in _SEGMENTER_CACHE:
        opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            output_category_mask=True,
            output_confidence_masks=True,
        )
        _SEGMENTER_CACHE[model_path] = mp_vision.ImageSegmenter.create_from_options(opts)
    return _SEGMENTER_CACHE[model_path]


def _camera_from_angles(
    azimuth_deg: float, pitch_deg: float, roll_deg: float
) -> np.ndarray:
    """Build OpenCV camera rotation R from (azimuth, pitch, roll) in degrees.

    azimuth_deg = -90 -> right90 (camera on -x, nose points +u).
    azimuth_deg = +90 -> left90  (camera on +x, nose points -u).
    """
    phi = math.radians(azimuth_deg)
    c, s = math.cos(phi), math.sin(phi)
    R_yaw = np.array([[c, 0.0, -s], [0.0, -1.0, 0.0], [-s, 0.0, -c]], dtype=np.float64)

    p = math.radians(pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)

    r = math.radians(roll_deg)
    cr, sr = math.cos(r), math.sin(r)
    R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    return R_roll @ R_pitch @ R_yaw


def extract_profile_contour_from_masks(
    face_conf: np.ndarray,
    bg_conf: np.ndarray,
    hair_conf: Optional[np.ndarray],
    side: str,
    view_name: str,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    inv_scale: float = 1.0,
) -> Optional[ProfileContour]:
    """Extract sub-pixel front facial profile curve from confidence masks.

    Keeps only skin-vs-background boundary points (rejecting hair bangs over
    forehead and body/clothes below the chin).
    """
    ch, cw = face_conf.shape[:2]
    fy, fx = np.where(face_conf > 0.5)
    if len(fx) < 100:
        return None

    # Orientation sanity check using face vs hair centroid
    orientation_ok = True
    if hair_conf is not None:
        hy, hx = np.where(hair_conf > 0.5)
        if len(hx) > 100:
            if side == "right90" and float(fx.mean()) < float(hx.mean()):
                orientation_ok = False
            elif side == "left90" and float(fx.mean()) > float(hx.mean()):
                orientation_ok = False

    pts: list[list[float]] = []
    ox, oy = offset_xy
    y_min_row = int(fy.min())
    y_max_row = int(fy.max())

    for row in range(y_min_row, y_max_row + 1):
        row_face = face_conf[row]
        inside = np.where(row_face > 0.5)[0]
        if len(inside) < 5:
            continue
        if side == "right90":
            c_idx = int(inside[-1])
            if c_idx >= cw - 3:
                continue
            # Subpixel 0.5-crossing interpolation
            v0 = float(row_face[c_idx])
            v1 = float(row_face[c_idx + 1])
            frac = (v0 - 0.5) / max(v0 - v1, 1e-6)
            x_sub = c_idx + float(np.clip(frac, 0.0, 1.0))
            probe = slice(min(cw - 1, c_idx + 2), min(cw, c_idx + 7))
        else:
            c_idx = int(inside[0])
            if c_idx <= 2:
                continue
            v0 = float(row_face[c_idx])
            v1 = float(row_face[c_idx - 1])
            frac = (v0 - 0.5) / max(v0 - v1, 1e-6)
            x_sub = c_idx - float(np.clip(frac, 0.0, 1.0))
            probe = slice(max(0, c_idx - 6), max(1, c_idx - 1))

        # Keep only true skin-vs-background boundary (exclude hair bangs & neck/clothes seams)
        bg_out = float(bg_conf[row, probe].max()) if probe.stop > probe.start else 0.0
        hair_out = float(hair_conf[row, probe].max()) if (hair_conf is not None and probe.stop > probe.start) else 0.0
        if bg_out < 0.35 or hair_out > 0.45:
            continue

        pts.append([ox + x_sub * inv_scale, oy + float(row) * inv_scale])

    if len(pts) < 40:
        return None

    arr = np.asarray(pts, dtype=np.float64)
    # Remove isolated horizontal spikes (e.g., stray eyelash/hair pixels) using rolling median check
    if len(arr) >= 11:
        k = 9
        pad = k // 2
        u_pad = np.pad(arr[:, 0], (pad, pad), mode="edge")
        u_med = np.array([np.median(u_pad[i : i + k]) for i in range(len(arr))])
        span_x = max(float(fx.max() - fx.min()) * inv_scale, 20.0)
        keep = np.abs(arr[:, 0] - u_med) < 0.06 * span_x
        if int(keep.sum()) >= 35:
            arr = arr[keep]

    # Locate nose tip peak in central vertical window [22%, 68%] of the face contour
    v_top, v_bot = float(arr[0, 1]), float(arr[-1, 1])
    v_span = max(v_bot - v_top, 1.0)
    mid_band = (arr[:, 1] >= v_top + 0.22 * v_span) & (arr[:, 1] <= v_top + 0.68 * v_span)
    if not np.any(mid_band):
        return None
    mid_idx = np.where(mid_band)[0]
    if side == "right90":
        tip_local = mid_idx[int(np.argmax(arr[mid_idx, 0]))]
    else:
        tip_local = mid_idx[int(np.argmin(arr[mid_idx, 0]))]
    tip_uv = arr[tip_local].copy()

    # Estimate nasion vertical position above the nose tip (deepest inward curve above tip)
    above = (arr[:, 1] >= tip_uv[1] - 0.35 * v_span) & (arr[:, 1] <= tip_uv[1] - 0.08 * v_span)
    if np.any(above):
        ab_idx = np.where(above)[0]
        nas_i = ab_idx[int(np.argmin(arr[ab_idx, 0]))] if side == "right90" else ab_idx[int(np.argmax(arr[ab_idx, 0]))]
        nasion_v_est = float(arr[nas_i, 1])
    else:
        nasion_v_est = float(tip_uv[1] - 0.20 * v_span)

    bbox = (
        ox + float(fx.min()) * inv_scale,
        oy + float(fy.min()) * inv_scale,
        ox + float(fx.max()) * inv_scale,
        oy + float(fy.max()) * inv_scale,
    )
    return ProfileContour(
        view_name=view_name,
        side=side,
        points_uv=arr,
        tip_uv=tip_uv,
        nasion_v_est=nasion_v_est,
        chin_v_est=v_bot,
        face_bbox_uv=bbox,
        orientation_ok=orientation_ok,
    )


def extract_profile_contour(
    info: ImageInfo,
    view_name: str,
    side: str,
    assets_dir: Optional[Path | str] = None,
) -> Optional[ProfileContour]:
    """Two-pass selfie_multiclass segmentation for sub-millimeter profile silhouette extraction."""
    seg = get_image_segmenter(assets_dir)
    h, w = info.height, info.width

    # Pass 1: Coarse full-image segmentation to locate face-skin bbox
    scale1 = min(1.0, 1024.0 / float(max(h, w)))
    rgb1 = (
        cv2.resize(info.rgb, (int(round(w * scale1)), int(round(h * scale1))), interpolation=cv2.INTER_AREA)
        if scale1 < 1.0
        else np.ascontiguousarray(info.rgb)
    )
    res1 = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb1))
    cm1 = np.squeeze(res1.category_mask.numpy_view())
    fy, fx = np.where(cm1 == 3)
    if len(fx) < 80:
        return None

    bw = max(float(fx.max() - fx.min()), 20.0)
    bh = max(float(fy.max() - fy.min()), 20.0)
    x0 = max(0, int(math.floor((fx.min() - 0.35 * bw) / scale1)))
    x1 = min(w, int(math.ceil((fx.max() + 0.35 * bw) / scale1)))
    y0 = max(0, int(math.floor((fy.min() - 0.35 * bh) / scale1)))
    y1 = min(h, int(math.ceil((fy.max() + 0.35 * bh) / scale1)))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None

    # Pass 2: Tight face-crop segmentation for high effective resolution on the nose contour
    crop_rgb = info.rgb[y0:y1, x0:x1]
    ch_full, cw_full = crop_rgb.shape[:2]
    scale2 = min(1.0, 768.0 / float(max(ch_full, cw_full)))
    crop_small = (
        cv2.resize(crop_rgb, (int(round(cw_full * scale2)), int(round(ch_full * scale2))), interpolation=cv2.INTER_AREA)
        if scale2 < 1.0
        else np.ascontiguousarray(crop_rgb)
    )
    res2 = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_small))
    bg_conf = np.squeeze(res2.confidence_masks[0].numpy_view()).astype(np.float32)
    hair_conf = np.squeeze(res2.confidence_masks[1].numpy_view()).astype(np.float32)
    face_conf = np.squeeze(res2.confidence_masks[3].numpy_view()).astype(np.float32)

    contour = extract_profile_contour_from_masks(
        face_conf=face_conf,
        bg_conf=bg_conf,
        hair_conf=hair_conf,
        side=side,
        view_name=view_name,
        offset_xy=(float(x0), float(y0)),
        inv_scale=1.0 / scale2,
    )
    if contour is not None:
        # Record physical uncropped top & back-of-head bounds from Pass-1 full-image mask
        # so align_profile_camera never blows up head scale (+25%) chasing a full/double chin!
        head_fg = (cm1 == 1) | (cm1 == 3)
        h1, w1 = cm1.shape[:2]
        hy1, hx1 = np.where(head_fg)
        if len(hx1) > 100:
            chin_y1 = int(min(h1 - 1, round(contour.chin_v_est * scale1)))
            above_chin = hy1 <= chin_y1
            if int(above_chin.sum()) > 80:
                top_1 = float(np.percentile(hy1[above_chin], 1))
                if top_1 > 8.0:  # strictly uncropped at top border
                    contour.head_top_v = top_1 / scale1
                # Back of head in eye..ear horizontal band
                mid_lo = max(0, int(round((contour.nasion_v_est - 0.15 * bh / scale1) * scale1)))
                mid_hi = min(h1, int(round((contour.chin_v_est - 0.10 * bh / scale1) * scale1)))
                in_band = (hy1 >= mid_lo) & (hy1 <= mid_hi)
                if int(in_band.sum()) > 50:
                    if side == "right90":
                        back_1 = float(np.percentile(hx1[in_band], 1))
                        if back_1 > 8.0:
                            contour.head_back_u = back_1 / scale1
                    else:
                        back_1 = float(np.percentile(hx1[in_band], 99))
                        if back_1 < w1 - 9.0:
                            contour.head_back_u = back_1 / scale1
    return contour


def _extract_edge_sets(flame: FlameModel) -> tuple[np.ndarray, np.ndarray]:
    """Return (non_nose_profile_edges, nose_edges) as (E, 2) int64 arrays.

    `non_nose_profile_edges` covers the front facial outline (forehead, glabella,
    lips, chin) strictly excluding the nose mask and neck/ears/back of skull.
    """
    v = flame.v_template
    front_face = np.zeros(flame.num_verts, dtype=bool)
    for k in ("face", "forehead", "lips", "eye_region"):
        if k in flame.masks:
            front_face[flame.masks[k]] = True
    # Exclude neck/back-of-head and far-lateral cheek edges that never form the front outline
    front_face &= (v[:, 2] > 0.005) & (np.abs(v[:, 0]) < 0.055)
    # Exclude nose mask vertices so camera alignment never depends on the nose shape
    non_nose_mask = front_face & (~flame.nose_mask)
    nose_mask = flame.nose_mask

    f = flame.faces
    all_edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    all_edges = np.unique(np.sort(all_edges, axis=1), axis=0)

    nn_edges = all_edges[non_nose_mask[all_edges].all(axis=1)]
    nose_edges = all_edges[nose_mask[all_edges].all(axis=1)]
    return nn_edges.astype(np.int64), nose_edges.astype(np.int64)


def sample_mesh_front_envelope(
    proj_uv: np.ndarray,
    edges: np.ndarray,
    v_queries: np.ndarray,
    side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact continuous front silhouette envelope `u_mesh(v)` from projected mesh edges.

    Returns (valid_mask, u_env, edge_idx, alpha) where for each valid query row `q`:
      p_sil = (1 - alpha[q]) * proj_uv[edges[edge_idx[q], 0]] + alpha[q] * proj_uv[edges[edge_idx[q], 1]]
    lies on the extreme front outline (max u for right90, min u for left90).
    """
    p0 = proj_uv[edges[:, 0]]  # (E, 2)
    p1 = proj_uv[edges[:, 1]]  # (E, 2)
    v0 = p0[:, 1]
    v1 = p1[:, 1]
    u0 = p0[:, 0]
    u1 = p1[:, 0]

    v_min = np.minimum(v0, v1)[:, None]  # (E, 1)
    v_max = np.maximum(v0, v1)[:, None]  # (E, 1)
    dv = v1 - v0
    non_horiz = np.abs(dv) > 1e-4

    vq = v_queries[None, :]  # (1, Q)
    hit = non_horiz[:, None] & (vq >= v_min) & (vq <= v_max)  # (E, Q)
    dv_safe = np.where(non_horiz, dv, 1.0)[:, None]
    alpha_mat = np.clip((vq - v0[:, None]) / dv_safe, 0.0, 1.0)
    u_mat = u0[:, None] + alpha_mat * (u1 - u0)[:, None]

    valid = np.any(hit, axis=0)
    Q = len(v_queries)
    u_env = np.zeros(Q, dtype=np.float64)
    edge_idx = np.zeros(Q, dtype=np.int64)
    alpha_out = np.zeros(Q, dtype=np.float64)

    if side == "right90":
        u_masked = np.where(hit, u_mat, -1e12)
        best_e = np.argmax(u_masked, axis=0)
    else:
        u_masked = np.where(hit, u_mat, +1e12)
        best_e = np.argmin(u_masked, axis=0)

    q_idx = np.arange(Q)
    u_env[valid] = u_mat[best_e[valid], q_idx[valid]]
    edge_idx[valid] = best_e[valid]
    alpha_out[valid] = alpha_mat[best_e[valid], q_idx[valid]]
    return valid, u_env, edge_idx, alpha_out


def _nearest_contour_distances_2d(
    query_uv: np.ndarray, target_uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (nearest_points_uv, distances) from each query point to dense target curve."""
    diff = query_uv[:, None, :] - target_uv[None, :, :]  # (Q, T, 2)
    dist2 = np.sum(diff * diff, axis=-1)
    nn = np.argmin(dist2, axis=1)
    return target_uv[nn], np.sqrt(dist2[np.arange(len(query_uv)), nn])


def align_profile_camera(
    flame: FlameModel,
    verts: np.ndarray,
    contour: ProfileContour,
    focal_px: float,
    width: int,
    height: int,
    nn_edges: np.ndarray,
    init_cam: Optional[AlignedProfileCamera] = None,
) -> AlignedProfileCamera:
    """Align a ±90 deg profile camera (K, R, t) using the non-nose facial silhouette.

    1. Estimates initial 2D scale & shift from face contour height + nose tip peak.
    2. Coarse grid search over yaw (±14 deg), roll (±8 deg), and scale using trimmed
       non-nose (forehead, lips, chin) Chamfer distance.
    3. Continuous Powell optimization of (yaw, pitch, roll, tx, ty, tz) on the non-nose
       facial silhouette with Huber robustness.
    """
    side = contour.side
    phi0 = -90.0 if side == "right90" else 90.0
    K = camera_matrix_from_params(focal_px, width, height)
    v64 = verts.astype(np.float64)

    # Subsample photo contour to ~180 clean points for fast Chamfer evaluation
    pts_photo = contour.points_uv
    if len(pts_photo) > 180:
        stride = max(1, len(pts_photo) // 180)
        pts_photo_sub = pts_photo[::stride]
    else:
        pts_photo_sub = pts_photo

    photo_v_min = float(pts_photo[0, 1])
    photo_v_max = float(pts_photo[-1, 1])
    photo_h = max(photo_v_max - photo_v_min, 40.0)

    # Initial depth tz0 from ratio of chin-to-tip height (immune to forehead bangs!)
    R0 = _camera_from_angles(phi0, 0.0, 0.0)
    t_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    proj_ref, _ = project_points_np(v64, K, R0, t_ref)
    face_ids = np.unique(nn_edges)
    scalp_ids = flame.masks.get("scalp", face_ids)
    # Upper cranium scalp vertices (exclude nape below chin) for physical head containment check
    scalp_cranium_ids = scalp_ids[v64[scalp_ids, 1] > -0.05] if len(scalp_ids) > 0 else face_ids
    mesh_tip_v_ref = float(proj_ref[PRONASALE_VERT_ID, 1])
    mesh_chin_v_ref = float(proj_ref[face_ids, 1].max())
    mesh_lower_h = max(mesh_chin_v_ref - mesh_tip_v_ref, 20.0)
    photo_lower_h = max(contour.chin_v_est - float(contour.tip_uv[1]), 20.0)
    tz0 = float(np.clip(mesh_lower_h / photo_lower_h, 0.25, 3.5))

    # Align tip horizontally/vertically for initial (tx0, ty0)
    tip_world = v64[PRONASALE_VERT_ID]
    tip_cam_rot = R0 @ tip_world
    z_tip = max(tz0 + tip_cam_rot[2], 0.15)
    tx0 = (float(contour.tip_uv[0]) - K[0, 2]) * z_tip / focal_px - tip_cam_rot[0]
    ty0 = (float(contour.tip_uv[1]) - K[1, 2]) * z_tip / focal_px - tip_cam_rot[1]

    # Resolution-independent Huber loss (in fractions of photo face height `photo_h`)
    huber_delta = 0.022  # 2.2% of face height (~18 px on 4K, ~9 px on 1600px)

    def _non_nose_loss(
        dyaw: float,
        pitch: float,
        roll: float,
        tx: float,
        ty: float,
        tz: float,
        tip_anchor_w: float = 0.05,
        n_rows: int = 56,
    ) -> tuple[float, float]:
        if tz < 0.15 or tz > 8.0:
            return 1e6, 1e6
        R = _camera_from_angles(phi0 + dyaw, pitch, roll)
        t = np.array([tx, ty, tz], dtype=np.float64)
        proj, z = project_points_np(v64, K, R, t)
        if np.any(z[face_ids] <= 0.08):
            return 1e6, 1e6

        v_nas = float(proj[NASION_VERT_ID, 1])
        v_sub = float(proj[SUBNASALE_VERT_ID, 1])
        v_top_m = float(proj[face_ids, 1].min())
        v_bot_m = float(proj[face_ids, 1].max())

        # Query non-nose rows strictly within the clean skin-vs-background span of the photo
        # (ignoring forehead rows covered by bangs above photo_v_min!)
        q_fore_lo = max(v_top_m, photo_v_min + 0.02 * photo_h)
        q_fore_hi = v_nas - 0.015 * photo_h
        q_low_lo = v_sub + 0.015 * photo_h
        q_low_hi = min(v_bot_m, photo_v_max - 0.01 * photo_h)

        rows_list = []
        if q_fore_hi > q_fore_lo + 4.0:
            rows_list.append(np.linspace(q_fore_lo, q_fore_hi, n_rows // 2))
        if q_low_hi > q_low_lo + 4.0:
            rows_list.append(np.linspace(q_low_lo, q_low_hi, n_rows // 2))
        if not rows_list:
            return 1e6, 1e6
        v_queries = np.concatenate(rows_list)

        valid, u_env, _, _ = sample_mesh_front_envelope(proj, nn_edges, v_queries, side)
        if int(valid.sum()) < 12:
            return 1e6, 1e6

        mesh_pts = np.column_stack([u_env[valid], v_queries[valid]])

        # Target non-nose points on photo contour (exclude the projected nose band [v_nas, v_sub])
        photo_nn_mask = (pts_photo_sub[:, 1] <= v_nas) | (pts_photo_sub[:, 1] >= v_sub)
        target_nn = pts_photo_sub[photo_nn_mask]
        if len(target_nn) < 10:
            return 1e6, 1e6

        # Directed mesh->photo distance + reverse photo->mesh (clipped to mesh vertical span)
        _, d_m2p = _nearest_contour_distances_2d(mesh_pts, target_nn)
        photo_in_span = target_nn[
            (target_nn[:, 1] >= q_fore_lo - 0.01 * photo_h) & (target_nn[:, 1] <= q_low_hi + 0.01 * photo_h)
        ]
        if len(photo_in_span) >= 8:
            _, d_p2m = _nearest_contour_distances_2d(photo_in_span, mesh_pts)
            d_all = np.concatenate([d_m2p, d_p2m]) / photo_h
            sym_err_px = 0.5 * (float(np.mean(d_m2p)) + float(np.mean(d_p2m)))
        else:
            d_all = d_m2p / photo_h
            sym_err_px = float(np.mean(d_m2p))

        # Resolution-independent Huber loss for outlier resistance (open lips, small beard notch)
        huber = np.where(d_all < huber_delta, 0.5 * d_all * d_all, huber_delta * (d_all - 0.5 * huber_delta))
        loss = float(np.mean(huber))

        # Penalize if lower face (chin) drifts far off the photo chin bottom
        chin_err = abs(v_bot_m - photo_v_max) / photo_h
        loss += 0.15 * min(chin_err * chin_err, (3.0 * huber_delta) ** 2)

        # Physical head containment: bald FLAME cranium must NEVER stick outside the person's actual hair!
        # Prevents double-chin/beard profiles from blowing up head scale by +20-30%!
        if contour.head_top_v is not None:
            v_scalp_top = float(proj[scalp_cranium_ids, 1].min())
            if v_scalp_top < contour.head_top_v:
                ov_top = (contour.head_top_v - v_scalp_top) / photo_h
                loss += 0.35 * ov_top * ov_top
        if contour.head_back_u is not None:
            if side == "right90":
                u_scalp_back = float(proj[scalp_cranium_ids, 0].min())
                if u_scalp_back < contour.head_back_u:
                    ov_back = (contour.head_back_u - u_scalp_back) / photo_h
                    loss += 0.45 * ov_back * ov_back
            else:
                u_scalp_back = float(proj[scalp_cranium_ids, 0].max())
                if u_scalp_back > contour.head_back_u:
                    ov_back = (u_scalp_back - contour.head_back_u) / photo_h
                    loss += 0.45 * ov_back * ov_back

        # Gentle vertical-only nose tip framing anchor (never constrains horizontal nose depth!)
        if tip_anchor_w > 0.0:
            tip_v_err = float(proj[PRONASALE_VERT_ID, 1] - contour.tip_uv[1]) / photo_h
            tip_u_err = max(0.0, abs(float(proj[PRONASALE_VERT_ID, 0] - contour.tip_uv[0])) / photo_h - 0.08)
            loss += tip_anchor_w * (tip_v_err * tip_v_err + tip_u_err * tip_u_err)

        # Tiny resolution-independent angle prior (tie-breaker only)
        loss += 2.0e-7 * (dyaw * dyaw + 2.0 * pitch * pitch + 0.5 * roll * roll)

        # Scale loss by 1e4 so values sit in O(0.1..50) for clean Powell convergence
        return loss * 1.0e4, sym_err_px

    # Step 1: Coarse grid search (skipped when warm-started from `init_cam`)
    if init_cam is not None:
        best_params = np.array(
            [
                float(init_cam.yaw_deg - phi0),
                float(init_cam.pitch_deg),
                float(init_cam.roll_deg),
                float(init_cam.t[0]),
                float(init_cam.t[1]),
                float(init_cam.t[2]),
            ],
            dtype=np.float64,
        )
    else:
        best_loss = float("inf")
        best_params = np.array([0.0, 0.0, 0.0, tx0, ty0, tz0], dtype=np.float64)

        for dyaw in (-12.0, -6.0, 0.0, 6.0, 12.0):
            for roll in (-8.0, 0.0, 8.0):
                R_c = _camera_from_angles(phi0 + dyaw, 0.0, roll)
                tip_rot = R_c @ tip_world
                for s_mult in (0.88, 0.96, 1.04, 1.12):
                    tz_c = tz0 / s_mult
                    z_tip_c = max(tz_c + tip_rot[2], 0.15)
                    tx_c = (float(contour.tip_uv[0]) - K[0, 2]) * z_tip_c / focal_px - tip_rot[0]
                    ty_c = (float(contour.tip_uv[1]) - K[1, 2]) * z_tip_c / focal_px - tip_rot[1]
                    val, _ = _non_nose_loss(dyaw, 0.0, roll, tx_c, ty_c, tz_c, tip_anchor_w=0.08, n_rows=36)
                    if val < best_loss:
                        best_loss = val
                        best_params = np.array([dyaw, 0.0, roll, tx_c, ty_c, tz_c], dtype=np.float64)

    # Step 2: Continuous Powell refinement over (dyaw, pitch, roll, tx, ty, tz)
    # Parameterize scaled steps so Powell explores angles (deg) and translation (cm) evenly
    scale_vec = (
        np.array([2.5, 2.0, 2.5, 0.008, 0.008, 0.025], dtype=np.float64)
        if init_cam is not None
        else np.array([5.0, 4.0, 5.0, 0.015, 0.015, 0.05], dtype=np.float64)
    )
    p_init = best_params.copy()

    def _obj_fine(x_norm: np.ndarray) -> float:
        p = p_init + x_norm * scale_vec
        if abs(p[0]) > 18.0 or abs(p[1]) > 12.0 or abs(p[2]) > 18.0:
            return 1e6
        val, _ = _non_nose_loss(p[0], p[1], p[2], p[3], p[4], p[5], tip_anchor_w=0.02, n_rows=60)
        return val

    res_opt = minimize(
        _obj_fine,
        np.zeros(6, dtype=np.float64),
        method="Powell",
        options={
            "maxiter": 35 if init_cam is not None else 80,
            "maxfev": 180 if init_cam is not None else 550,
            "xtol": 1e-4,
            "ftol": 1e-5,
        },
    )
    p_best = p_init + res_opt.x * scale_vec
    _, final_err_px = _non_nose_loss(
        p_best[0], p_best[1], p_best[2], p_best[3], p_best[4], p_best[5], tip_anchor_w=0.0, n_rows=80
    )

    R_best = _camera_from_angles(phi0 + p_best[0], p_best[1], p_best[2])
    t_best = p_best[3:6].copy()

    return AlignedProfileCamera(
        view_name=contour.view_name,
        side=side,
        K=K,
        R=R_best,
        t=t_best,
        yaw_deg=round(float(phi0 + p_best[0]), 2),
        pitch_deg=round(float(p_best[1]), 2),
        roll_deg=round(float(p_best[2]), 2),
        non_nose_err_px=round(float(final_err_px), 2),
    )


def _build_cotan_laplacian_submesh(
    verts: np.ndarray, faces: np.ndarray, active_verts: np.ndarray
) -> sparse.csc_matrix:
    """Build sparse cotangent Laplacian restricted to `active_verts` (normalized rows)."""
    n_all = len(verts)
    in_active = np.zeros(n_all, dtype=bool)
    in_active[active_verts] = True
    local_idx = np.full(n_all, -1, dtype=np.int64)
    local_idx[active_verts] = np.arange(len(active_verts), dtype=np.int64)

    # Keep triangles with at least one active vertex, and clamp weights inside active subset
    tri_mask = in_active[faces].all(axis=1)
    tris = faces[tri_mask]
    v64 = verts.astype(np.float64)

    rows, cols, vals = [], [], []
    for i0, i1, i2 in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a = tris[:, i0]
        b = tris[:, i1]
        c = tris[:, i2]
        e1 = v64[a] - v64[c]
        e2 = v64[b] - v64[c]
        dot = np.sum(e1 * e2, axis=1)
        cross = np.linalg.norm(np.cross(e1, e2), axis=1)
        cot = np.clip(0.5 * dot / np.maximum(cross, 1e-10), 0.05, 20.0)
        la = local_idx[a]
        lb = local_idx[b]
        rows.extend([la, lb, la, lb])
        cols.extend([lb, la, la, lb])
        vals.extend([cot, cot, -cot, -cot])

    n_act = len(active_verts)
    L = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_act, n_act),
    ).tocsc()

    # Row-normalize by diagonal degree so regularization is insensitive to local triangle density
    diag = np.abs(L.diagonal())
    inv_diag = 1.0 / np.maximum(diag, 1e-6)
    L_norm = sparse.diags(inv_diag) @ L
    return L_norm.tocsc()


def _eval_nose_contour_error(
    verts: np.ndarray,
    cam: AlignedProfileCamera,
    contour: ProfileContour,
    nose_edges: np.ndarray,
    n_samples: int = 44,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Measure 2D nasion-to-subnasale silhouette error (mean_px, mean_mm, mesh_curve, photo_band)."""
    v64 = verts.astype(np.float64)
    proj, z = project_points_np(v64, cam.K, cam.R, cam.t)
    v_nas = float(proj[NASION_VERT_ID, 1])
    v_sub = float(proj[SUBNASALE_VERT_ID, 1])
    lo = min(v_nas, v_sub)
    hi = max(v_nas, v_sub)
    if hi - lo < 8.0:
        return 1e6, 1e6, np.zeros((0, 2)), np.zeros((0, 2))

    # Photo contour clipped strictly to nasion..subnasale vertical band (slight 6% margin)
    margin = 0.06 * (hi - lo)
    pts_photo = contour.points_uv
    band_mask = (pts_photo[:, 1] >= lo - margin) & (pts_photo[:, 1] <= hi + margin)
    photo_band = pts_photo[band_mask]
    if len(photo_band) < 8:
        return 1e6, 1e6, np.zeros((0, 2)), photo_band

    v_queries = np.linspace(lo, hi, n_samples)
    valid, u_env, _, _ = sample_mesh_front_envelope(proj, nose_edges, v_queries, cam.side)
    if int(valid.sum()) < 8:
        return 1e6, 1e6, np.zeros((0, 2)), photo_band

    mesh_curve = np.column_stack([u_env[valid], v_queries[valid]])
    _, d_px = _nearest_contour_distances_2d(mesh_curve, photo_band)
    mean_px = float(np.mean(d_px))
    z_tip = max(float(z[PRONASALE_VERT_ID]), 0.1)
    mm_per_px = (z_tip / float(cam.K[0, 0])) * 1000.0
    return mean_px, mean_px * mm_per_px, mesh_curve, photo_band


def _refine_shape_with_profiles(
    flame: FlameModel,
    shape_init: np.ndarray,
    contours: dict[str, ProfileContour],
    aligned_cameras: dict[str, AlignedProfileCamera],
    all_profile_edges: np.ndarray,
    mp_observations: Optional[list[ViewObservation]],
    mp_K: Optional[np.ndarray],
    mp_R: Optional[np.ndarray],
    mp_t: Optional[np.ndarray],
    mp_vis: Optional[np.ndarray],
    n_modes: int = 40,
    n_iters: int = 3,
) -> np.ndarray:
    """Jointly refine global FLAME `shape` (first `n_modes` PCA components) using both
    ±90° full facial profile silhouettes (forehead + nose + lips + chin) and front/45° landmarks.

    Captures true 3D nose projection, chin contour, and cheek slimness inside FLAME's anatomical
    PCA space before local S6 nose refinement polishes fine dorsal/tip detail.
    """
    n_m = min(int(n_modes), flame.num_shape)
    sd = flame.shape_dirs[:, :, :n_m].astype(np.float64)
    lmk_sd = flame.lmk_shape_dirs[:, :, :n_m].astype(np.float64)
    v_tpl = flame.v_template.astype(np.float64)
    shape_cur = shape_init.astype(np.float64).copy()

    # Well-damped PCA prior & S1 anchor so global shape stays anatomical (||shape|| ~ 5-7, no neck bloat)
    mode_idx = np.arange(n_m, dtype=np.float64)
    prior_diag = 7.5e-3 * (1.0 + (mode_idx / 20.0) ** 2)
    anchor_diag = 6.0e-3 * (1.0 + (mode_idx / 25.0) ** 2)

    non_mouth = (~flame.is_mouth) & (~flame.is_iris)

    for _ in range(n_iters):
        verts_cur = flame.evaluate_verts_np(shape_cur.astype(np.float32)).astype(np.float64)
        H = np.diag(prior_diag + anchor_diag)
        g = anchor_diag * shape_init[:n_m].astype(np.float64)

        # 1. Profile silhouette equations (forehead + nose + lips + chin)
        for vname, cam in aligned_cameras.items():
            contour = contours[vname]
            pts_photo = contour.points_uv
            if len(pts_photo) < 20:
                continue
            proj, _ = project_points_np(verts_cur, cam.K, cam.R, cam.t)
            v_lo = max(float(pts_photo[0, 1]), float(proj[all_profile_edges[:, 0], 1].min()))
            v_hi = min(float(pts_photo[-1, 1]), float(proj[all_profile_edges[:, 0], 1].max()))
            if v_hi - v_lo < 20.0:
                continue
            v_queries = np.linspace(v_lo + 0.02 * (v_hi - v_lo), v_hi - 0.02 * (v_hi - v_lo), 64)
            valid, u_env, edge_idx, alpha = sample_mesh_front_envelope(
                proj, all_profile_edges, v_queries, cam.side
            )
            q_valid = np.where(valid)[0]
            if len(q_valid) < 12:
                continue

            mesh_uv = np.column_stack([u_env[q_valid], v_queries[q_valid]])
            tgt_uv, dist_px = _nearest_contour_distances_2d(mesh_uv, pts_photo)

            z_tip = max(float(((verts_cur[PRONASALE_VERT_ID] @ cam.R.T) + cam.t)[2]), 0.1)
            px_per_m = float(cam.K[0, 0]) / z_tip
            v_nas = float(proj[NASION_VERT_ID, 1])
            v_sub = float(proj[SUBNASALE_VERT_ID, 1])

            f = float(cam.K[0, 0])
            cx, cy = float(cam.K[0, 2]), float(cam.K[1, 2])
            J_list = []
            r_list = []
            w_list = []

            for k_idx, q in enumerate(q_valid):
                e = all_profile_edges[edge_idx[q]]
                va, vb = int(e[0]), int(e[1])
                al = float(alpha[q])
                w_a, w_b = 1.0 - al, al

                p3_cur = w_a * verts_cur[va] + w_b * verts_cur[vb]
                xc_cur = cam.R @ p3_cur + cam.t
                z0 = max(float(xc_cur[2]), 0.08)
                u_c = f * xc_cur[0] / z0 + cx
                v_c = f * xc_cur[1] / z0 + cy
                du_m = (float(tgt_uv[k_idx, 0]) - u_c) / px_per_m
                dv_m = (float(tgt_uv[k_idx, 1]) - v_c) / px_per_m
                dist_m = math.hypot(du_m, dv_m)

                # Higher emphasis on nose band & lower chin/jawline
                in_nose_band = (v_c >= min(v_nas, v_sub) - 6.0) and (v_c <= max(v_nas, v_sub) + 6.0)
                w_region = 2.6 if in_nose_band else 1.15
                w_hub = 0.004 / max(dist_m, 1e-9) if dist_m > 0.004 else 1.0

                ju_cam = np.array([f / z0, 0.0, -(u_c - cx) / z0], dtype=np.float64) / px_per_m
                jv_cam = np.array([0.0, f / z0, -(v_c - cy) / z0], dtype=np.float64) / px_per_m
                ju_w = ju_cam @ cam.R
                jv_w = jv_cam @ cam.R

                B_edge = w_a * sd[va] + w_b * sd[vb]  # (3, n_m)
                if dist_m > 1e-6:
                    nx, ny = du_m / dist_m, dv_m / dist_m
                else:
                    nx, ny = (1.0 if cam.side == "right90" else -1.0), 0.0
                jn_w = nx * ju_w + ny * jv_w
                j_s = jn_w @ B_edge  # (n_m,)
                rhs = dist_m + float(j_s @ shape_cur[:n_m])

                J_list.append(j_s)
                r_list.append(rhs)
                w_list.append(w_region * w_hub * (6.0 / max(len(q_valid), 1)))

            if J_list:
                Jm = np.vstack(J_list)
                rv = np.asarray(r_list, dtype=np.float64)
                wv = np.asarray(w_list, dtype=np.float64)
                Jw = Jm * wv[:, None]
                H += Jw.T @ Jm
                g += Jw.T @ rv

        # 2. Keep front/45° non-mouth landmarks anchored tightly during profile shape polish
        if mp_observations is not None and mp_K is not None and mp_R is not None and mp_t is not None and mp_vis is not None:
            for vi, obs in enumerate(mp_observations):
                if obs.name.startswith("video_"):
                    continue
                K_m = mp_K[vi].astype(np.float64)
                R_m = mp_R[vi].astype(np.float64)
                t_m = mp_t[vi].astype(np.float64)
                f_m = float(K_m[0, 0])
                cx_m, cy_m = float(K_m[0, 2]), float(K_m[1, 2])
                sel = non_mouth & (mp_vis[vi] > 0.25)
                if not np.any(sel):
                    continue
                lmk_cur = flame.landmarks_from_verts_np(verts_cur.astype(np.float32)).astype(np.float64)[sel]
                p2 = obs.landmarks_107[sel].astype(np.float64)
                z_m = max(float(np.mean((lmk_cur @ R_m.T + t_m)[:, 2])), 0.1)
                px_per_m_m = f_m / z_m
                B_sel = lmk_sd[sel]  # (M, 3, n_m)
                B_cam = np.einsum("ab,mbd->mad", R_m, B_sel)
                xc = lmk_cur @ R_m.T + t_m
                z0 = np.maximum(xc[:, 2], 0.08)
                u_c = f_m * xc[:, 0] / z0 + cx_m
                v_c = f_m * xc[:, 1] / z0 + cy_m
                du_m = (p2[:, 0] - u_c) / px_per_m_m
                dv_m = (p2[:, 1] - v_c) / px_per_m_m
                Ju = ((f_m * B_cam[:, 0, :] - (u_c - cx_m)[:, None] * B_cam[:, 2, :]) / z0[:, None]) / px_per_m_m
                Jv = ((f_m * B_cam[:, 1, :] - (v_c - cy_m)[:, None] * B_cam[:, 2, :]) / z0[:, None]) / px_per_m_m
                ru = du_m + Ju @ shape_cur[:n_m]
                rv = dv_m + Jv @ shape_cur[:n_m]
                Jm = np.vstack([Ju, Jv])
                rm = np.concatenate([ru, rv])
                w_m = np.full(len(rm), 1.8 / max(len(mp_observations), 1), dtype=np.float64)
                Jw = Jm * w_m[:, None]
                H += Jw.T @ Jm
                g += Jw.T @ rm

        sol = np.clip(np.linalg.solve(H, g), -4.0, 4.0)
        shape_cur[:n_m] = 0.65 * sol + 0.35 * shape_cur[:n_m]

    return shape_cur.astype(np.float32)


def refine_nose_from_profiles(
    flame: FlameModel,
    base_verts: np.ndarray,
    shape: np.ndarray,
    profile_views: dict[str, ImageInfo],
    mp_observations: Optional[list[ViewObservation]] = None,
    mp_K: Optional[np.ndarray] = None,
    mp_R: Optional[np.ndarray] = None,
    mp_t: Optional[np.ndarray] = None,
    mp_vis: Optional[np.ndarray] = None,
    assets_dir: Optional[Path | str] = None,
    preextracted_contours: Optional[dict[str, ProfileContour]] = None,
    max_offset_m: float = 0.0075,
    w_lap: float = 2.2e5,
    w_sym: float = 3.8e4,
    w_mag: float = 1.5e2,
    w_front_lmk: float = 0.22,
    n_iters: int = 5,
) -> ProfileRefineResult:
    """Align ±90 deg profile cameras, polish global shape from profile silhouette, and
    refine FLAME nose vertices (379 verts) with Laplacian smoothing + frontal nose landmark locks.

    Quality gate: keeps S1 `base_verts` if contour error does not decrease or if mesh integrity degrades.
    """
    nn_edges, nose_edges = _extract_edge_sets(flame)
    all_profile_edges = np.vstack([nn_edges, nose_edges])

    contours: dict[str, ProfileContour] = {}
    aligned_cameras: dict[str, AlignedProfileCamera] = {}
    per_view_diag: dict[str, dict] = {}

    for vname, info in profile_views.items():
        side = "right90" if "right" in vname.lower() else "left90"
        if preextracted_contours is not None and vname in preextracted_contours:
            contour = preextracted_contours[vname]
        else:
            contour = extract_profile_contour(info, vname, side, assets_dir=assets_dir)

        if contour is None:
            per_view_diag[vname] = {"status": "segmentation_failed"}
            continue
        if not contour.orientation_ok:
            per_view_diag[vname] = {"status": "orientation_mismatch", "side": side}
            continue
        cam = align_profile_camera(
            flame=flame,
            verts=base_verts,
            contour=contour,
            focal_px=info.focal_init_px,
            width=info.width,
            height=info.height,
            nn_edges=nn_edges,
        )
        photo_h = max(float(contour.points_uv[-1, 1] - contour.points_uv[0, 1]), 40.0)
        if not np.isfinite(cam.non_nose_err_px) or (cam.non_nose_err_px / photo_h) > 0.065:
            per_view_diag[vname] = {
                "status": "alignment_rejected",
                "non_nose_align_px": cam.non_nose_err_px,
            }
            continue
        contours[vname] = contour
        aligned_cameras[vname] = cam

    if not aligned_cameras:
        return ProfileRefineResult(
            refined_verts=base_verts.copy(),
            nose_refined=False,
            aligned_cameras={},
            silhouette_errors={"status": "no_usable_profile", "per_view": per_view_diag},
        )

    # Measure raw S1 baseline BEFORE any profile refinement
    before_err_px: dict[str, float] = {}
    before_err_mm: dict[str, float] = {}
    before_curves: dict[str, np.ndarray] = {}
    photo_bands: dict[str, np.ndarray] = {}
    for vname, cam in aligned_cameras.items():
        epx, emm, mcurve, pband = _eval_nose_contour_error(base_verts, cam, contours[vname], nose_edges)
        before_err_px[vname] = epx
        before_err_mm[vname] = emm
        before_curves[vname] = mcurve
        photo_bands[vname] = pband

    # Optional Stage S6-a: Global FLAME `shape` polish using ±90° profile silhouette + front/45° landmarks
    # (only when real `mp_observations` are provided so standalone synthetic tests stay unchanged)
    refined_shape_out: Optional[np.ndarray] = None
    work_verts = base_verts.copy()
    if mp_observations is not None and shape is not None and len(shape) == flame.num_shape:
        cand_shape = _refine_shape_with_profiles(
            flame=flame,
            shape_init=shape,
            contours=contours,
            aligned_cameras=aligned_cameras,
            all_profile_edges=all_profile_edges,
            mp_observations=mp_observations,
            mp_K=mp_K,
            mp_R=mp_R,
            mp_t=mp_t,
            mp_vis=mp_vis,
        )
        cand_verts = flame.evaluate_verts_np(cand_shape)
        # Re-check non-nose alignment and nose error; accept only if profile error improves
        cand_cams: dict[str, AlignedProfileCamera] = {}
        cand_err_list = []
        ok_all = True
        for vname, info in profile_views.items():
            if vname not in aligned_cameras:
                continue
            ccam = align_profile_camera(
                flame=flame,
                verts=cand_verts,
                contour=contours[vname],
                focal_px=info.focal_init_px,
                width=info.width,
                height=info.height,
                nn_edges=nn_edges,
                init_cam=aligned_cameras[vname],
            )
            photo_h = max(float(contours[vname].points_uv[-1, 1] - contours[vname].points_uv[0, 1]), 40.0)
            if not np.isfinite(ccam.non_nose_err_px) or (ccam.non_nose_err_px / photo_h) > 0.065:
                ok_all = False
                break
            epx_c, _, _, _ = _eval_nose_contour_error(cand_verts, ccam, contours[vname], nose_edges)
            cand_cams[vname] = ccam
            cand_err_list.append(epx_c)

        orig_mean_nn = float(np.mean([c.non_nose_err_px for c in aligned_cameras.values()]))
        if ok_all and cand_cams:
            new_mean_nn = float(np.mean([c.non_nose_err_px for c in cand_cams.values()]))
            orig_mean_nose = float(np.mean(list(before_err_px.values())))
            new_mean_nose = float(np.mean(cand_err_list))
            if new_mean_nose < orig_mean_nose * 0.98 and new_mean_nn <= orig_mean_nn * 1.15:
                refined_shape_out = cand_shape
                work_verts = cand_verts
                aligned_cameras = cand_cams
                # Refresh photo_bands on updated camera projection
                for vname, cam in aligned_cameras.items():
                    _, _, _, pband = _eval_nose_contour_error(work_verts, cam, contours[vname], nose_edges)
                    photo_bands[vname] = pband

    # Setup nose-only optimization over interior nose vertices (border fixed at 0!)
    nose_idx = flame.masks["nose"]  # 379 vertices
    n_nose = len(nose_idx)
    nose_pos = {int(v): i for i, v in enumerate(nose_idx)}
    border_set = set(flame.nose_border_verts.tolist())
    free_local = np.array([i for i, v in enumerate(nose_idx) if int(v) not in border_set], dtype=np.int64)
    n_free = len(free_local)
    free_map = np.full(n_nose, -1, dtype=np.int64)
    free_map[free_local] = np.arange(n_free, dtype=np.int64)

    # Precompute cotangent Laplacian on the 379-vertex nose submesh (with border rows kept in L!)
    L_nose = _build_cotan_laplacian_submesh(work_verts, flame.faces, nose_idx)
    # Extract columns corresponding to free vertices (border delta = 0, so columns drop cleanly!)
    L_free = L_nose[:, free_local].tocsc()
    LtL_free = (L_free.T @ L_free).tocsc()

    # Build sparse soft mirror symmetry penalty: (delta_i - Reflect_x(delta_{mirror(i)}))
    sym_rows, sym_cols, sym_vals = [], [], []
    row_c = 0
    for i in free_local:
        mir_global = int(flame.nose_mirror_idx[i])
        mir_local = nose_pos[mir_global]
        fi = int(free_map[i])
        fm = int(free_map[mir_local])
        if fi == fm:
            # Midline vertex: gently encourage zero lateral (x) drift unless asymmetric profiles demand it
            sym_rows.append(row_c)
            sym_cols.append(3 * fi + 0)
            sym_vals.append(1.0)
            row_c += 1
        elif fi < fm:
            # Pair (fi, fm): delta_x[fi] + delta_x[fm] = 0, delta_y[fi] - delta_y[fm] = 0, delta_z[fi] - delta_z[fm] = 0
            for axis, sign in ((0, 1.0), (1, -1.0), (2, -1.0)):
                sym_rows.extend([row_c, row_c])
                sym_cols.extend([3 * fi + axis, 3 * fm + axis])
                sym_vals.extend([1.0, sign])
                row_c += 1
    S_sym = sparse.coo_matrix((sym_vals, (sym_rows, sym_cols)), shape=(row_c, 3 * n_free)).tocsc()
    StS_sym = (S_sym.T @ S_sym).tocsc()

    # Block-diagonal 3D Laplacian operator (applies L_free independently to x, y, z)
    L_3d_blocks = sparse.kron(LtL_free, sparse.eye(3, format="csc"), format="csc")
    # Smooth lateral (x) & vertical (y) damping relative to sagittal (z) so profile refinement
    # projects the full dorsal/tip shape cleanly without pinching nostril creases
    axis_damp = np.tile(np.array([4.0, 2.2, 1.0], dtype=np.float64), n_free)
    Reg_mat = (w_lap * L_3d_blocks + w_sym * StS_sym + w_mag * sparse.diags(axis_damp)).tocsc()

    # Prepare frontal/45° nose landmark anchor rows (if S1 observations were provided)
    # Maps embedded nose landmarks (52..64) whose triangle vertices overlap free nose vertices
    nose_lmk_ids = np.where(flame.is_nose)[0]

    delta_free = np.zeros((n_free, 3), dtype=np.float64)
    v_base64 = work_verts.astype(np.float64)

    for _it in range(n_iters):
        verts_cur = v_base64.copy()
        verts_cur[nose_idx[free_local]] += delta_free

        # Accumulate linearized 2D silhouette equations in sparse normal equations
        A_rows, A_cols, A_vals = [], [], []
        b_list = []
        eq_row = 0

        for vname, cam in aligned_cameras.items():
            pband = photo_bands[vname]
            if len(pband) < 8:
                continue
            proj, _ = project_points_np(verts_cur, cam.K, cam.R, cam.t)
            v_nas = float(proj[NASION_VERT_ID, 1])
            v_sub = float(proj[SUBNASALE_VERT_ID, 1])
            lo, hi = min(v_nas, v_sub), max(v_nas, v_sub)
            v_queries = np.linspace(lo, hi, 48)

            valid, u_env, edge_idx, alpha = sample_mesh_front_envelope(proj, nose_edges, v_queries, cam.side)
            if int(valid.sum()) < 8:
                continue

            q_valid = np.where(valid)[0]
            mesh_uv = np.column_stack([u_env[q_valid], v_queries[q_valid]])
            tgt_uv, dist_px = _nearest_contour_distances_2d(mesh_uv, pband)

            # Convert pixel residual to meters-normalized scale (~mm weight) so Reg_mat is resolution-independent!
            z_tip = max(float(((verts_cur[PRONASALE_VERT_ID] @ cam.R.T) + cam.t)[2]), 0.1)
            px_per_m = float(cam.K[0, 0]) / z_tip  # pixels per meter (~13500 px/m on 4K)
            # Huber weight in meters (delta = 2.5 mm)
            dist_m = dist_px / px_per_m
            w_huber = np.where(dist_m > 0.0025, 0.0025 / np.maximum(dist_m, 1e-9), 1.0)
            # Total silhouette weight (scaled by 1/N_samples so multiple profiles combine evenly)
            w_sil = (1.5e6 / max(len(q_valid), 1)) * w_huber

            for k_idx, q in enumerate(q_valid):
                e = nose_edges[edge_idx[q]]
                va, vb = int(e[0]), int(e[1])
                al = float(alpha[q])
                w_a, w_b = 1.0 - al, al

                # Current 3D point on the silhouette edge (from base + delta)
                p3_base = w_a * v_base64[va] + w_b * v_base64[vb]
                p3_cur = w_a * verts_cur[va] + w_b * verts_cur[vb]
                xc_cur = cam.R @ p3_cur + cam.t
                z0 = max(float(xc_cur[2]), 0.08)

                # Linearized projection Jacobian d(u,v)/d(X_world) in [meters^-1] divided by px_per_m -> dimensionless!
                f = float(cam.K[0, 0])
                cx, cy = float(cam.K[0, 2]), float(cam.K[1, 2])
                u_t, v_t = float(tgt_uv[k_idx, 0]), float(tgt_uv[k_idx, 1])

                # Exact perspective Jacobian at current point (u_cur, v_cur)
                u_c = f * xc_cur[0] / z0 + cx
                v_c = f * xc_cur[1] / z0 + cy
                ju_cam = np.array([f / z0, 0.0, -(u_c - cx) / z0], dtype=np.float64) / px_per_m
                jv_cam = np.array([0.0, f / z0, -(v_c - cy) / z0], dtype=np.float64) / px_per_m
                ju_w = ju_cam @ cam.R  # (3,)
                jv_w = jv_cam @ cam.R  # (3,)

                # Residual relative to base_verts (so solving directly for total `delta_free`!)
                d_cur = p3_cur - p3_base
                du_m = (u_t - u_c) / px_per_m
                dv_m = (v_t - v_c) / px_per_m
                d_norm = math.hypot(du_m, dv_m)

                # Point-to-line (contour normal) equation avoids tangential sliding along the dorsum!
                # Also keep a small tangential tether (0.12) near the tip/columella curve.
                if d_norm > 1e-6:
                    nx_2d = du_m / d_norm
                    ny_2d = dv_m / d_norm
                else:
                    nx_2d, ny_2d = (1.0 if cam.side == "right90" else -1.0), 0.0

                jn_w = nx_2d * ju_w + ny_2d * jv_w
                rn = d_norm + float(jn_w @ d_cur)
                jt_w = -ny_2d * ju_w + nx_2d * jv_w
                rt = float(jt_w @ d_cur)

                sw = math.sqrt(float(w_sil[k_idx]))
                fa = int(free_map[nose_pos[va]]) if va in nose_pos else -1
                fb = int(free_map[nose_pos[vb]]) if vb in nose_pos else -1
                if fa < 0 and fb < 0:
                    continue

                for jw, rhs, w_mult in ((jn_w, rn, 1.0), (jt_w, rt, 0.12)):
                    sw_e = sw * w_mult
                    for v_free, w_vert in ((fa, w_a), (fb, w_b)):
                        if v_free >= 0 and w_vert > 1e-6:
                            for ax in range(3):
                                A_rows.append(eq_row)
                                A_cols.append(3 * v_free + ax)
                                A_vals.append(sw_e * w_vert * jw[ax])
                    b_list.append(sw_e * rhs)
                    eq_row += 1

        # Optional soft anchor to S1 frontal/45° nose landmarks so nose width & alignment stay locked
        if (
            w_front_lmk > 0.0
            and mp_observations is not None
            and mp_K is not None
            and mp_R is not None
            and mp_t is not None
            and mp_vis is not None
        ):
            for vi, obs in enumerate(mp_observations):
                if obs.name.startswith("video_"):
                    continue
                K_m = mp_K[vi].astype(np.float64)
                R_m = mp_R[vi].astype(np.float64)
                t_m = mp_t[vi].astype(np.float64)
                z_m = max(float(((verts_cur[PRONASALE_VERT_ID] @ R_m.T) + t_m)[2]), 0.1)
                px_per_m_m = float(K_m[0, 0]) / z_m
                sw_f = math.sqrt(w_front_lmk * 1.5e5 / max(len(mp_observations), 1))

                for li in nose_lmk_ids:
                    if float(mp_vis[vi, li]) < 0.3:
                        continue
                    f_id = int(flame.emb_face_idx[li])
                    tri_v = flame.faces[f_id]
                    bc = flame.emb_b_coords[li].astype(np.float64)
                    # Only anchor landmarks that touch free nose vertices
                    free_terms = [
                        (int(free_map[nose_pos[int(vv)]]), float(bw))
                        for vv, bw in zip(tri_v, bc)
                        if int(vv) in nose_pos and int(free_map[nose_pos[int(vv)]]) >= 0
                    ]
                    if not free_terms:
                        continue
                    # Pull nose landmarks toward ACTUAL observed 2D MediaPipe nose width & tip/alar position
                    p3_base = sum(float(bw) * v_base64[int(vv)] for vv, bw in zip(tri_v, bc))
                    p3_cur_lmk = sum(float(bw) * verts_cur[int(vv)] for vv, bw in zip(tri_v, bc))
                    xc_c = R_m @ p3_cur_lmk + t_m
                    z0 = max(float(xc_c[2]), 0.08)
                    f_m = float(K_m[0, 0])
                    cx_m, cy_m = float(K_m[0, 2]), float(K_m[1, 2])
                    u_c = f_m * xc_c[0] / z0 + cx_m
                    v_c = f_m * xc_c[1] / z0 + cy_m
                    u_obs = float(obs.landmarks_107[li, 0])
                    v_obs = float(obs.landmarks_107[li, 1])

                    d_lmk_cur = p3_cur_lmk - p3_base
                    ju_w = (np.array([f_m / z0, 0.0, -(u_c - cx_m) / z0]) / px_per_m_m) @ R_m
                    jv_w = (np.array([0.0, f_m / z0, -(v_c - cy_m) / z0]) / px_per_m_m) @ R_m
                    ru = (u_obs - u_c) / px_per_m_m + float(ju_w @ d_lmk_cur)
                    rv = (v_obs - v_c) / px_per_m_m + float(jv_w @ d_lmk_cur)

                    # Lock lateral nose width (u) in front/45° directly to observed MediaPipe nose landmarks
                    # (never fights ±90° sagittal profile depth or nostril crease vertical angles!)
                    is_front = obs.name == "front"
                    sw_eff = sw_f * (1.0 if is_front else 0.45)
                    for v_free, bw in free_terms:
                        for ax in range(3):
                            A_rows.append(eq_row)
                            A_cols.append(3 * v_free + ax)
                            A_vals.append(sw_eff * bw * ju_w[ax])
                    b_list.append(sw_eff * ru)
                    eq_row += 1

        if eq_row == 0:
            break

        A_mat = sparse.coo_matrix((A_vals, (A_rows, A_cols)), shape=(eq_row, 3 * n_free)).tocsc()
        b_vec = np.asarray(b_list, dtype=np.float64)
        H = (A_mat.T @ A_mat + Reg_mat).tocsc()
        g = A_mat.T @ b_vec
        sol = spsolve(H, g).reshape(n_free, 3)

        # Smoothly cap per-vertex offset magnitude at `max_offset_m` (~4 mm)
        norms = np.linalg.norm(sol, axis=1, keepdims=True)
        scale_cap = np.minimum(1.0, max_offset_m / np.maximum(norms, 1e-12))
        delta_free = sol * scale_cap

    # Check triangle integrity inside nose region (no inverted faces & smooth normal change < 35 deg).
    # If a prominent nose slightly exceeds 35 deg, back off the offset scale smoothly via binary search
    # so we keep a valid, artifact-free refinement instead of discarding the entire S6 improvement.
    nose_tri_mask = flame.nose_mask[flame.faces].any(axis=1)
    nose_faces = flame.faces[nose_tri_mask]
    fn_before = compute_face_normals(v_base64, nose_faces)

    def _eval_scaled(alpha: float) -> tuple[np.ndarray, float, float]:
        cand = work_verts.copy()
        cand[nose_idx[free_local]] = (v_base64[nose_idx[free_local]] + alpha * delta_free).astype(np.float32)
        fn_after_c = compute_face_normals(cand.astype(np.float64), nose_faces)
        min_dot_c = float(np.min(np.sum(fn_before * fn_after_c, axis=1)))
        max_deg_c = float(np.degrees(np.arccos(np.clip(min_dot_c, -1.0, 1.0))))
        return cand, min_dot_c, max_deg_c

    backoff_scale = 1.0
    refined_verts, min_normal_dot, max_normal_deg = _eval_scaled(1.0)
    if not (min_normal_dot > 0.25 and max_normal_deg < 35.0):
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            _, md, mdeg = _eval_scaled(mid)
            if md > 0.25 and mdeg <= 32.0:
                lo = mid
            else:
                hi = mid
        if lo >= 0.20:
            backoff_scale = lo
            delta_free = delta_free * lo
            refined_verts, min_normal_dot, max_normal_deg = _eval_scaled(1.0)

    mesh_ok = (min_normal_dot > 0.25) and (max_normal_deg < 35.0)

    # Evaluate AFTER silhouette errors across all aligned profiles
    after_err_px: dict[str, float] = {}
    after_err_mm: dict[str, float] = {}
    after_curves: dict[str, np.ndarray] = {}
    for vname, cam in aligned_cameras.items():
        epx, emm, mcurve, _ = _eval_nose_contour_error(refined_verts, cam, contours[vname], nose_edges)
        after_err_px[vname] = epx
        after_err_mm[vname] = emm
        after_curves[vname] = mcurve

    mean_before_px = float(np.mean(list(before_err_px.values())))
    mean_after_px = float(np.mean(list(after_err_px.values())))
    mean_before_mm = float(np.mean(list(before_err_mm.values())))
    mean_after_mm = float(np.mean(list(after_err_mm.values())))

    # Quality gate: strictly require contour error decrease, sane final residual, and smooth mesh!
    gate_passed = bool(
        mesh_ok
        and np.isfinite(mean_after_px)
        and mean_after_px < mean_before_px * 0.96
        and (mean_before_px - mean_after_px) > 0.5
        and mean_after_mm < 3.0
    )

    if not gate_passed:
        final_verts = work_verts.copy()
    else:
        final_verts = refined_verts

    offset_norms_mm = np.linalg.norm(delta_free, axis=1) * 1000.0 if gate_passed else np.zeros(n_free)

    overlay_data: dict[str, dict] = {}
    for vname, cam in aligned_cameras.items():
        per_view_diag[vname] = {
            "status": "ok",
            "side": cam.side,
            "orientation_ok": contours[vname].orientation_ok,
            "yaw_deg": cam.yaw_deg,
            "pitch_deg": cam.pitch_deg,
            "roll_deg": cam.roll_deg,
            "non_nose_align_px": cam.non_nose_err_px,
            "nose_contour_before_px": round(before_err_px[vname], 2),
            "nose_contour_after_px": round(after_err_px[vname], 2),
            "nose_contour_before_mm": round(before_err_mm[vname], 2),
            "nose_contour_after_mm": round(after_err_mm[vname], 2),
        }
        err_txt = (
            f"sil: {before_err_px[vname]:.1f}->{after_err_px[vname]:.1f}px "
            f"({before_err_mm[vname]:.2f}->{after_err_mm[vname]:.2f}mm) "
            f"[{'OK' if gate_passed else 'S1-KEPT'}]"
        )
        overlay_data[vname] = {
            "photo_contour": photo_bands[vname],
            "before_contour": before_curves[vname],
            "after_contour": after_curves[vname] if gate_passed else None,
            "err_text": err_txt,
        }

    silhouette_summary: dict[str, object] = {
        "gate_passed": gate_passed,
        "mesh_ok": mesh_ok,
        "max_normal_change_deg": round(max_normal_deg, 2),
        "backoff_scale": round(backoff_scale, 3),
        "mean_before_px": round(mean_before_px, 2),
        "mean_after_px": round(mean_after_px, 2),
        "mean_before_mm": round(mean_before_mm, 2),
        "mean_after_mm": round(mean_after_mm, 2),
        "max_offset_mm": round(float(offset_norms_mm.max()), 2) if len(offset_norms_mm) else 0.0,
        "mean_offset_mm": round(float(offset_norms_mm.mean()), 2) if len(offset_norms_mm) else 0.0,
        "per_view": per_view_diag,
    }

    return ProfileRefineResult(
        refined_verts=final_verts,
        nose_refined=gate_passed,
        aligned_cameras=aligned_cameras,
        silhouette_errors=silhouette_summary,
        overlay_data=overlay_data,
        refined_shape=refined_shape_out,
    )
