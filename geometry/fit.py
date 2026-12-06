"""Multi-view perspective FLAME 2023 Open landmark fitting (S1).

Uses alternating IRLS Gauss-Newton:
  - Per-view Levenberg-Marquardt perspective camera solve (R, t, focal) with EXIF prior
    and 11.7 mm horizontal iris diameter scale check.
  - Exact regularized linear solve for the shared 300-dim FLAME identity shape using ONLY
    visible non-mouth landmarks (respecting PCA singular-value scaling with zero Adam
    high-mode amplification).
  - Weakly regularized per-view 100-dim SUPR expression solve (plus full-mouth polish for
    `view_verts` used in texture projection, while neutral `verts` keeps mouth closed).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import least_squares

from .flame import FlameModel


IRIS_TARGET_DIAMETER_MM = 11.7

# MediaPipe 478 Face-Oval contour indices (lower cheek -> jawline -> chin)
MP_JAW_RIGHT_IDS = np.array([234, 93, 132, 58, 172, 136, 150, 149, 176, 148], dtype=np.int64)
MP_JAW_LEFT_IDS = np.array([454, 323, 361, 288, 397, 365, 379, 378, 400, 377], dtype=np.int64)
MP_CHIN_ID = 152
FLAME_CHIN_VERT_ID = 3414
# MediaPipe face-oval jaw/cheek points (P2), ordered person's right cheek -> chin (152) -> person's left cheek.
# Upper oval points (temples/forehead) are excluded: they sit on the hairline, not on the face outline.
MP_OVAL_IDX = np.array(
    [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454],
    dtype=np.int64,
)
_OVAL_RIGHT = np.arange(0, 10)          # person's right side (image left in a frontal photo)
_OVAL_LEFT = np.arange(11, 21)          # person's left side
_OVAL_CHIN = np.array([9, 10, 11])
_OVAL_LOWER = np.arange(5, 16)          # lower jaw + chin: unreliable when the mouth is open
_OVAL_NEAR_JAW_R = np.array([5, 6, 7, 8])
_OVAL_NEAR_JAW_L = np.array([12, 13, 14, 15])


@dataclass
class ViewObservation:
    """Per-view 2D landmark and camera-prior input to the S1 multi-view solver."""

    name: str
    image_path: str
    width: int
    height: int
    landmarks_107: np.ndarray  # (107, 2) float32 in pixels (105 embedded + MP 468, 473)
    focal_init_px: float
    focal_from_exif: bool
    iris_right_px: Optional[float] = None  # person's right eye (MP 469-471)
    iris_left_px: Optional[float] = None   # person's left  eye (MP 474-476)
    mouth_open_score: float = 0.0
    source: str = "mp"
    jaw_right_2d: Optional[np.ndarray] = None  # (10, 2) person's right jaw/cheek contour
    jaw_left_2d: Optional[np.ndarray] = None   # (10, 2) person's left jaw/cheek contour
    chin_2d: Optional[np.ndarray] = None       # (2,) chin bottom (MP 152)
    contour_2d: Optional[np.ndarray] = None  # (21, 2) outline targets (P2, snap_oval_targets), NaN = dropped


@dataclass
class MultiviewFitResult:
    verts: np.ndarray            # (5023, 3) float32 neutral mouth-closed head
    faces: np.ndarray            # (9976, 3) int32
    shape: np.ndarray            # (300,) float32
    expr: np.ndarray             # (V, 100) float32
    view_names: list[str]
    view_verts: np.ndarray       # (V, 5023, 3) float32
    K: np.ndarray                # (V, 3, 3) float32
    R: np.ndarray                # (V, 3, 3) float32
    t: np.ndarray                # (V, 3) float32
    image_paths: list[str]
    image_size: np.ndarray       # (V, 2) int32 (W, H)
    source: list[str]
    visibility_weights: np.ndarray  # (V, 107) float32
    reproj_error_px: dict[str, dict[str, float]]
    iris_scale_check: dict[str, object]
    cam_yaw_deg: dict[str, float]
    runtime_s: float
    contour_error_px: Optional[dict[str, float]] = None  # mean |radial| face-oval error per view (P2)


def camera_matrix_from_params(f: float, width: int, height: int) -> np.ndarray:
    cx = 0.5 * float(width)
    cy = 0.5 * float(height)
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_azimuth_deg(R: np.ndarray, t: np.ndarray) -> float:
    """Azimuth angle (deg) of camera position in FLAME world frame.

    0 deg = front (+z), negative = person's right (-x, right45/right90),
    positive = person's left (+x, left45/left90).
    """
    cam_pos = -(R.T @ t)
    return float(np.degrees(np.arctan2(cam_pos[0], cam_pos[2])))


def project_points_np(
    pts_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) FLAME world points to (N, 2) pixels and (N,) depths."""
    pts_cam = (pts_3d @ R.T) + t[None, :]
    z = np.maximum(pts_cam[:, 2], 1e-4)
    u = K[0, 0] * (pts_cam[:, 0] / z) + K[0, 2]
    v = K[1, 1] * (pts_cam[:, 1] / z) + K[1, 2]
    return np.stack([u, v], axis=-1), pts_cam[:, 2]


def _ray_mesh_occluded(
    origins: np.ndarray,
    target: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    eps: float = 1e-6,
    min_t: float = 0.0025,
) -> np.ndarray:
    """Moller-Trumbore ray-triangle occlusion from each origin toward camera `target`."""
    dirs = target[None, :] - origins
    dists = np.linalg.norm(dirs, axis=1)
    dirs = dirs / np.maximum(dists[:, None], 1e-9)

    v0 = verts[faces[:, 0]]
    e1 = verts[faces[:, 1]] - v0
    e2 = verts[faces[:, 2]] - v0

    occluded = np.zeros(len(origins), dtype=bool)
    for i in range(len(origins)):
        o = origins[i]
        d = dirs[i]
        max_t = dists[i] - 1e-3
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > eps
        if not np.any(valid):
            continue
        f_inv = np.zeros_like(a)
        f_inv[valid] = 1.0 / a[valid]
        s = o - v0
        u = f_inv * np.einsum("ij,ij->i", s, h)
        valid &= (u >= 0.0) & (u <= 1.0)
        if not np.any(valid):
            continue
        q = np.cross(s[valid], e1[valid])
        v = f_inv[valid] * np.einsum("ij,j->i", q, d)
        t_hit = f_inv[valid] * np.einsum("ij,ij->i", e2[valid], q)
        hit = (v >= 0.0) & (u[valid] + v <= 1.0) & (t_hit > min_t) & (t_hit < max_t)
        if np.any(hit):
            occluded[i] = True
    return occluded


def compute_visibility_weights(
    flame: FlameModel,
    verts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    use_ray_test: bool = True,
) -> np.ndarray:
    """Compute per-landmark visibility weights in [0, 1] for one view.

    Masks self-occluded far-side landmarks in oblique (±45 deg) views while
    keeping midline nose landmarks active.
    """
    cam_pos = -(R.T @ t)
    yaw_deg = float(np.degrees(np.arctan2(cam_pos[0], cam_pos[2])))
    abs_yaw = abs(yaw_deg)

    lmk_pts = flame.landmarks_from_verts_np(verts).astype(np.float64)
    lmk_nrm = flame.compute_landmark_normals(verts).astype(np.float64)

    view_dir = cam_pos[None, :] - lmk_pts
    view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-9)
    ndotv = np.sum(lmk_nrm * view_dir, axis=1)

    vis = np.clip((ndotv - 0.15) / 0.25, 0.0, 1.0)

    if abs_yaw <= 65.0:
        vis[flame.is_nose_midline] = np.maximum(vis[flame.is_nose_midline], 0.85)

    if abs_yaw > 18.0:
        far_sign = -1.0 if yaw_deg > 0.0 else 1.0
        far_x = far_sign * lmk_pts[:, 0]

        far_ala = flame.is_nose & (~flame.is_nose_midline) & (far_x > 0.004)
        if abs_yaw > 20.0:
            vis[far_ala] = 0.0
        else:
            vis[far_ala] *= 0.25

        far_face = (~flame.is_nose_midline) & (far_x > 0.010)
        if abs_yaw >= 30.0:
            vis[far_face] = 0.0
        else:
            vis[far_face] *= max(0.0, (30.0 - abs_yaw) / 12.0)

        far_inner = (~flame.is_nose_midline) & (far_x > 0.004)
        if abs_yaw >= 35.0:
            vis[far_inner] = 0.0

    if abs_yaw >= 25.0:
        vis[flame.is_iris] = 0.0
    else:
        vis[flame.is_iris] *= max(0.0, (25.0 - abs_yaw) / 25.0)

    if use_ray_test and abs_yaw > 15.0:
        face_tris = flame.faces[flame.face_tri_mask]
        origins = lmk_pts + 0.0015 * lmk_nrm
        occluded = _ray_mesh_occluded(
            origins, cam_pos, verts.astype(np.float64), face_tris
        )
        occluded[flame.is_nose_midline] = False
        vis[occluded] = 0.0

    return vis.astype(np.float32)


def init_camera_pnp(
    flame: FlameModel,
    obs: ViewObservation,
    verts: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass PnP camera pose initialization using non-mouth landmarks."""
    if verts is None:
        verts = flame.v_template
    pts_3d_all = flame.landmarks_from_verts_np(verts).astype(np.float64)
    pts_2d_all = obs.landmarks_107.astype(np.float64)
    K = camera_matrix_from_params(obs.focal_init_px, obs.width, obs.height)

    non_mouth = (~flame.is_mouth) & (~flame.is_iris)
    p3 = np.ascontiguousarray(pts_3d_all[non_mouth])
    p2 = np.ascontiguousarray(pts_2d_all[non_mouth])

    R_front = np.diag([1.0, -1.0, -1.0])
    rvec_guess, _ = cv2.Rodrigues(R_front)
    span_2d = max(float(np.linalg.norm(p2.max(0) - p2.min(0))), 20.0)
    span_3d = float(np.linalg.norm(p3.max(0) - p3.min(0)))
    tz_guess = max(0.25, obs.focal_init_px * span_3d / span_2d)
    mean_2d = p2.mean(axis=0)
    mean_3d = p3.mean(axis=0)
    tx_guess = (mean_2d[0] - K[0, 2]) * tz_guess / obs.focal_init_px - mean_3d[0]
    ty_guess = (mean_2d[1] - K[1, 2]) * tz_guess / obs.focal_init_px + mean_3d[1]
    tvec_guess = np.array([[tx_guess], [ty_guess], [tz_guess]], dtype=np.float64)

    best_R, best_t, best_err = None, None, float("inf")
    candidates = []
    for flag in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_EPNP):
        try:
            ok, rv, tv = cv2.solvePnP(p3, p2, K, None, flags=flag)
            if ok and float(tv[2, 0]) > 0.12:
                candidates.append((rv, tv))
        except cv2.error:
            pass
    try:
        ok, rv, tv = cv2.solvePnP(
            p3, p2, K, None,
            rvec=rvec_guess.copy(), tvec=tvec_guess.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok and float(tv[2, 0]) > 0.12:
            candidates.append((rv, tv))
    except cv2.error:
        pass

    for rv, tv in candidates:
        R_c, _ = cv2.Rodrigues(rv)
        t_c = tv.reshape(3)
        proj, z = project_points_np(p3, K, R_c, t_c)
        if np.all(z > 0.05):
            err = float(np.median(np.linalg.norm(proj - p2, axis=1)))
            if err < best_err:
                best_err = err
                best_R, best_t = R_c, t_c

    if best_R is None:
        best_R = R_front
        best_t = tvec_guess.reshape(3)

    vis = compute_visibility_weights(flame, verts, best_R, best_t, use_ray_test=True)
    sel = non_mouth & (vis > 0.2)
    if int(sel.sum()) >= 12:
        rv0, _ = cv2.Rodrigues(best_R)
        tv0 = best_t.reshape(3, 1).copy()
        try:
            ok, rv2, tv2 = cv2.solvePnP(
                np.ascontiguousarray(pts_3d_all[sel]),
                np.ascontiguousarray(pts_2d_all[sel]),
                K, None,
                rvec=rv0, tvec=tv0,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok and float(tv2[2, 0]) > 0.12:
                R2, _ = cv2.Rodrigues(rv2)
                t2 = tv2.reshape(3)
                proj2, z2 = project_points_np(pts_3d_all[sel], K, R2, t2)
                if np.all(z2 > 0.05):
                    best_R, best_t = R2, t2
        except cv2.error:
            pass

    return best_R.astype(np.float64), best_t.astype(np.float64)


def _oval_active(yaw_deg: float, mouth_open: float) -> np.ndarray:
    """Face-oval points usable as outline constraints for a camera at `yaw_deg` (camera_azimuth_deg)."""
    a = abs(yaw_deg)
    if a > 60.0:
        return np.zeros(0, dtype=np.int64)
    if a < 20.0:
        act = np.arange(21)
    elif yaw_deg < 0.0:  # camera on person's right -> far silhouette is the person's left side
        act = np.union1d(np.union1d(_OVAL_LEFT, _OVAL_CHIN), _OVAL_NEAR_JAW_R)
    else:
        act = np.union1d(np.union1d(_OVAL_RIGHT, _OVAL_CHIN), _OVAL_NEAR_JAW_L)
    if mouth_open > 0.3:
        act = np.setdiff1d(act, _OVAL_LOWER)
    return act.astype(np.int64)


def _oval_candidates(flame: FlameModel) -> np.ndarray:
    """FLAME face-mask vertices that may form the jaw/cheek face outline."""
    cached = getattr(flame, "_oval_cand_idx", None)
    if cached is not None:
        return cached
    m = np.zeros(flame.num_verts, dtype=bool)
    m[flame.masks["face"]] = True
    # Nose/lips/eyes/forehead never form the jaw-cheek outline; in oblique views the nose would
    # otherwise be picked as the "outermost" vertex on the far-cheek rays.
    for k in ("left_ear", "right_ear", "left_eyeball", "right_eyeball", "neck", "scalp",
              "nose", "lips", "eye_region", "forehead"):
        if k in flame.masks:
            m[flame.masks[k]] = False
    idx = np.nonzero(m)[0].astype(np.int64)
    flame._oval_cand_idx = idx  # type: ignore[attr-defined]
    return idx


def _oval_correspondences(
    verts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    f: float,
    cx: float,
    cy: float,
    oval_2d: np.ndarray,
    act: np.ndarray,
    cand_idx: np.ndarray,
    center: np.ndarray,
    band_deg: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Landmark marching: for each active outline target take the outermost projected face vertex along the
    ray from `center` (inner-landmark centroid) through the target. NaN targets are skipped.
    Returns (vertex ids, target points, unit ray dirs)."""
    c = np.asarray(center, dtype=np.float64)
    xc = verts[cand_idx].astype(np.float64) @ R.T + t
    z = np.maximum(xc[:, 2], 0.08)
    q = np.column_stack([f * xc[:, 0] / z + cx, f * xc[:, 1] / z + cy]) - c
    ang_q = np.arctan2(q[:, 1], q[:, 0])
    vidx: list[int] = []
    p2: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    for k in act:
        if not np.all(np.isfinite(oval_2d[k])):
            continue
        d = oval_2d[k] - c
        nd = float(np.hypot(d[0], d[1]))
        if nd < 1e-6:
            continue
        d = d / nd
        dth = np.abs(np.angle(np.exp(1j * (ang_q - np.arctan2(d[1], d[0])))))
        sel = np.nonzero(dth < np.radians(band_deg))[0]
        if sel.size == 0:
            sel = np.nonzero(dth < np.radians(2.0 * band_deg))[0]
        if sel.size == 0:
            continue
        j = sel[int(np.argmax(q[sel] @ d))]
        vidx.append(int(cand_idx[j]))
        p2.append(oval_2d[k])
        dirs.append(d)
    if not vidx:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 2)), np.zeros((0, 2))
    return np.asarray(vidx, dtype=np.int64), np.asarray(p2, dtype=np.float64), np.asarray(dirs, dtype=np.float64)


def snap_oval_targets(
    oval_2d: np.ndarray,
    center: np.ndarray,
    seg: Optional[np.ndarray],
    cam_az_deg: float,
    mouth_open: float = 0.0,
    tol_frac: float = 0.06,
) -> np.ndarray:
    """Face-outline targets for P2, accepted only where two independent cues agree.

    MediaPipe oval points sit inside the true outline (measured: 5-20 mm on cheeks/chin, 10-35 mm on the far
    side of oblique views). Walking each ray center -> MP point through the selfie_multiclass face-skin mask:
      - |seg boundary - MP| <= tol (~4 mm): target = their midpoint;
      - far side of an oblique view where the boundary is a real silhouette against background: target = seg;
      - otherwise the point is dropped (NaN).
    `cam_az_deg` follows camera_azimuth_deg (negative = camera on person's right).
    """
    out = np.full((len(MP_OVAL_IDX), 2), np.nan, dtype=np.float64)
    act = _oval_active(cam_az_deg, mouth_open)
    if seg is None or act.size == 0:
        return out
    H, W = seg.shape[:2]
    c = np.asarray(center, dtype=np.float64)
    r_mp = np.linalg.norm(oval_2d - c, axis=1)
    tol = tol_frac * float(np.median(r_mp))
    if cam_az_deg < -20.0:
        far = set(_OVAL_LEFT.tolist())
    elif cam_az_deg > 20.0:
        far = set(_OVAL_RIGHT.tolist())
    else:
        far = set()
    for k in act:
        if r_mp[k] < 1e-6:
            continue
        d = (oval_2d[k] - c) / r_mp[k]
        s = np.arange(0.6 * r_mp[k], 1.8 * r_mp[k], 1.0)
        pts = c[None, :] + s[:, None] * d[None, :]
        xi = np.round(pts[:, 0]).astype(np.int64)
        yi = np.round(pts[:, 1]).astype(np.int64)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        cls = np.full(len(s), -1, dtype=np.int64)  # -1 = outside the image, never counts as background
        cls[ok] = seg[yi[ok], xi[ok]]
        if cls.size == 0 or cls[0] != 3:
            continue
        exits = np.nonzero(cls != 3)[0]
        if exits.size == 0 or cls[exits[0]] == -1:  # face runs off the image edge: no outline evidence
            continue
        j = int(exits[0])
        s_seg = float(s[j - 1])
        beyond = cls[j: j + max(3, int(0.03 * r_mp[k]))]
        if abs(s_seg - r_mp[k]) <= tol:
            s_t = 0.5 * (s_seg + r_mp[k])
        elif k in far and s_seg > r_mp[k] and beyond.size and float(np.mean(beyond == 0)) > 0.6:
            s_t = s_seg
        else:
            continue
        out[k] = c + s_t * d
    return out


def _oval_radial_error_px(
    flame: FlameModel, verts: np.ndarray, R: np.ndarray, t: np.ndarray, f: float, obs: "ViewObservation"
) -> Optional[float]:
    """Mean |radial| distance (px) between the model face outline and the photo face-oval points."""
    if obs.contour_2d is None:
        return None
    act = _oval_active(camera_azimuth_deg(R, t), obs.mouth_open_score)
    if act.size == 0:
        return None
    cx, cy = 0.5 * obs.width, 0.5 * obs.height
    vidx, p2, dirs = _oval_correspondences(
        verts, R, t, f, cx, cy, obs.contour_2d.astype(np.float64), act, _oval_candidates(flame),
        obs.landmarks_107.astype(np.float64).mean(axis=0),
    )
    if vidx.size == 0:
        return None
    uv, _ = project_points_np(verts[vidx].astype(np.float64), camera_matrix_from_params(f, obs.width, obs.height), R, t)
    return float(np.mean(np.abs(np.sum((uv - p2) * dirs, axis=1))))


def _base_landmark_weights(flame: FlameModel) -> np.ndarray:
    """Region-specific landmark importance weights (before visibility masking)."""
    w = np.ones(flame.num_landmarks, dtype=np.float64)
    w[flame.is_brow] = 0.65
    w[flame.is_eye] = 1.15
    w[flame.is_eye_corner] = 2.0
    w[flame.is_nose] = 4.5
    w[flame.is_nose_midline] = 6.0
    w[flame.is_mouth] = 0.0   # strictly excluded from shape & camera solve
    w[flame.is_iris] = 0.35
    return w


def _build_face_oval_shape_rows(
    flame: FlameModel,
    obs: ViewObservation,
    verts_cur: np.ndarray,
    R_i: np.ndarray,
    t_i: np.ndarray,
    f_i: float,
    scale_px: float,
    jaw_cand_ids: np.ndarray,
    w_jaw: float = 0.55,
    w_chin: float = 1.10,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build dynamic 2D face-oval (cheek, jawline, chin) contour equations on `shape_dirs`.

    Constrains cheek fullness, jaw taper, and chin height that inner-face landmarks miss.
    """
    if obs.jaw_right_2d is None and obs.jaw_left_2d is None and obs.chin_2d is None:
        return None

    yaw_deg = camera_azimuth_deg(R_i, t_i)
    abs_yaw = abs(yaw_deg)
    if abs_yaw > 52.0:
        return None

    cx, cy = 0.5 * obs.width, 0.5 * obs.height
    v_tpl = flame.v_template.astype(np.float64)
    sd = flame.shape_dirs.astype(np.float64)
    K_i = camera_matrix_from_params(f_i, obs.width, obs.height)

    cand_cur = verts_cur[jaw_cand_ids].astype(np.float64)
    cand_proj, cand_z = project_points_np(cand_cur, K_i, R_i, t_i)
    in_front = cand_z > 0.08
    if int(in_front.sum()) < 20:
        return None

    band_px = 0.036 * scale_px
    J_rows: list[np.ndarray] = []
    r_rows: list[float] = []
    w_rows: list[float] = []

    def add_vertex_eq(vid: int, u_tgt: float, v_tgt: float, weight: float, horizontal_only: bool) -> None:
        p3_base = v_tpl[vid]
        p3_cur = verts_cur[vid].astype(np.float64)
        xc_cur = R_i @ p3_cur + t_i
        z0 = max(float(xc_cur[2]), 0.08)
        u_c = f_i * xc_cur[0] / z0 + cx
        v_c = f_i * xc_cur[1] / z0 + cy
        err_n = (abs(u_c - u_tgt) if horizontal_only else float(np.hypot(u_c - u_tgt, v_c - v_tgt))) / scale_px
        huber_d = 0.035
        w_hub = huber_d / max(err_n, 1e-9) if err_n > huber_d else 1.0
        w_eff = (weight * w_hub) / (scale_px * scale_px)

        xc_base = R_i @ p3_base + t_i
        B_cam = R_i @ sd[vid]  # (3, num_shape)
        du = u_tgt - cx
        J_u = (f_i * B_cam[0, :] - du * B_cam[2, :]) / z0
        r_u = -(f_i * xc_base[0] - du * xc_base[2]) / z0
        J_rows.append(J_u)
        r_rows.append(float(r_u))
        w_rows.append(float(w_eff))

        if not horizontal_only:
            dv = v_tgt - cy
            J_v = (f_i * B_cam[1, :] - dv * B_cam[2, :]) / z0
            r_v = -(f_i * xc_base[1] - dv * xc_base[2]) / z0
            J_rows.append(J_v)
            r_rows.append(float(r_v))
            w_rows.append(float(w_eff))

    # 1. Chin anchor (MP 152 -> FLAME chin vertex 3414)
    if obs.chin_2d is not None:
        w_c = w_chin if abs_yaw < 20.0 else w_chin * 0.65
        add_vertex_eq(FLAME_CHIN_VERT_ID, float(obs.chin_2d[0]), float(obs.chin_2d[1]), w_c, horizontal_only=False)

    # 2. Lateral cheek/jaw silhouette contours (strictly near-frontal views: on ±45° views
    # MediaPipe's oval landmark shifts onto cheek perspective edges and can pinch broader jaws!)
    use_right = abs_yaw < 22.0
    use_left = abs_yaw < 22.0

    cand_x_world = v_tpl[jaw_cand_ids, 0]
    if use_right and obs.jaw_right_2d is not None:
        side_ok = in_front & (cand_x_world < -0.008)
        for pt in obs.jaw_right_2d:
            u_t, v_t = float(pt[0]), float(pt[1])
            in_band = side_ok & (np.abs(cand_proj[:, 1] - v_t) <= band_px)
            idxs = np.where(in_band)[0]
            if len(idxs) == 0:
                continue
            best_local = idxs[int(np.argmin(cand_proj[idxs, 0]))]
            add_vertex_eq(int(jaw_cand_ids[best_local]), u_t, v_t, w_jaw, horizontal_only=True)

    if use_left and obs.jaw_left_2d is not None:
        side_ok = in_front & (cand_x_world > 0.008)
        for pt in obs.jaw_left_2d:
            u_t, v_t = float(pt[0]), float(pt[1])
            in_band = side_ok & (np.abs(cand_proj[:, 1] - v_t) <= band_px)
            idxs = np.where(in_band)[0]
            if len(idxs) == 0:
                continue
            best_local = idxs[int(np.argmax(cand_proj[idxs, 0]))]
            add_vertex_eq(int(jaw_cand_ids[best_local]), u_t, v_t, w_jaw, horizontal_only=True)

    if not J_rows:
        return None
    return np.vstack(J_rows), np.asarray(r_rows, dtype=np.float64), np.asarray(w_rows, dtype=np.float64)


def _compute_face_scale_px(obs: ViewObservation, flame: FlameModel) -> float:
    """Per-view face scale in pixels for resolution-independent loss normalization."""
    pts = obs.landmarks_107
    non_mouth = pts[(~flame.is_mouth) & (~flame.is_iris)]
    span = float(np.linalg.norm(non_mouth.max(axis=0) - non_mouth.min(axis=0)))
    return max(span, 30.0)


def _solve_linear_basis_step(
    basis_cam_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_params: int,
    reg_lambda: float,
) -> np.ndarray:
    """Solve (sum J^T W J + reg_lambda * I) x = sum J^T W r."""
    H_mat = reg_lambda * np.eye(n_params, dtype=np.float64)
    g_vec = np.zeros(n_params, dtype=np.float64)
    for J, r, w in basis_cam_rows:
        Jw = J * w[:, None]
        H_mat += Jw.T @ J
        g_vec += Jw.T @ r
    return np.linalg.solve(H_mat, g_vec)


def _build_linearized_view_system(
    R: np.ndarray,
    t: np.ndarray,
    f: float,
    cx: float,
    cy: float,
    scale_px: float,
    p3_base: np.ndarray,
    p3_cur: np.ndarray,
    B_3d: np.ndarray,
    p2: np.ndarray,
    w_lmk: np.ndarray,
    huber_delta: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build linearized perspective reprojection system (J, r, w) for 3D basis `B_3d` (M, 3, D)."""
    xc_cur = p3_cur @ R.T + t
    z0 = np.maximum(xc_cur[:, 2], 0.08)
    u_cur = f * xc_cur[:, 0] / z0 + cx
    v_cur = f * xc_cur[:, 1] / z0 + cy
    err_norm = np.hypot(u_cur - p2[:, 0], v_cur - p2[:, 1]) / scale_px
    w_huber = np.where(err_norm > huber_delta, huber_delta / np.maximum(err_norm, 1e-9), 1.0)
    w_tot = (w_lmk * w_huber) / (scale_px * scale_px)

    xc_base = p3_base @ R.T + t
    B_cam = np.einsum("ab,mbd->mad", R, B_3d)
    du = p2[:, 0] - cx
    dv = p2[:, 1] - cy

    J_u = (f * B_cam[:, 0, :] - du[:, None] * B_cam[:, 2, :]) / z0[:, None]
    r_u = -(f * xc_base[:, 0] - du * xc_base[:, 2]) / z0
    J_v = (f * B_cam[:, 1, :] - dv[:, None] * B_cam[:, 2, :]) / z0[:, None]
    r_v = -(f * xc_base[:, 1] - dv * xc_base[:, 2]) / z0

    J = np.vstack([J_u, J_v])
    r = np.concatenate([r_u, r_v])
    w = np.concatenate([w_tot, w_tot])
    return J, r, w


def fit_multiview_landmarks(
    flame: FlameModel,
    observations: list[ViewObservation],
    device: Optional[str] = None,
    lam_shape: float = 1.35e-4,
    lam_expr: float = 3.5e-4,
    lam_expr_mouth_polish: float = 8.0e-5,
    w_focal_exif: float = 0.30,
    w_focal_free: float = 0.025,
    w_iris_scale: float = 0.02,
    n_iters: int = 8,
    w_contour: float = 0.0,
) -> MultiviewFitResult:
    """Joint multi-view FLAME 2023 Open fit via alternating IRLS Gauss-Newton + Schur complement.

    - Shared 300-dim `shape` across all views; mouth landmarks strictly excluded.
    - Per-view perspective camera (R, t, f) initialized from EXIF (or 1.2*W).
    - Far-side self-occluded landmarks masked in oblique views.
    - Exact joint Schur complement solves shared `shape` and weakly regularized per-view
      `expr` simultaneously, separating shared identity from per-view micro-expressions.
    - Final `expr`-only pass (shape/cameras frozen) includes mouth at full weight so
      `view_verts` aligns lips for texture projection while neutral `verts` stays mouth-closed.
    - Metric scale checked (and gently constrained when near-frontal) using the
      11.7 mm horizontal iris diameter.
    - P2 (w_contour > 0): face-oval jaw/cheek outline from MediaPipe via landmark marching
      (outermost face vertex along each oval ray), radial residual, shape/expr step only.
    """
    del device  # Exact Schur Gauss-Newton runs in ~0.5s on CPU across all batch sizes
    if not observations:
        raise ValueError("En az bir geçerli görüş gerekli.")

    t_start = time.perf_counter()
    V = len(observations)

    base_w = _base_landmark_weights(flame)
    non_mouth = ~flame.is_mouth
    scales = np.array([_compute_face_scale_px(o, flame) for o in observations], dtype=np.float64)

    lmk_t = flame.lmk_template.astype(np.float64)
    lmk_sd = flame.lmk_shape_dirs.astype(np.float64)
    lmk_ed = flame.lmk_expr_dirs.astype(np.float64)
    iris_idx_0 = flame.num_landmarks - 2
    iris_idx_1 = flame.num_landmarks - 1

    iris_obs_px = np.full(V, np.nan, dtype=np.float64)
    for i, o in enumerate(observations):
        vals = [x for x in (o.iris_right_px, o.iris_left_px) if x is not None and x > 2.0]
        if vals:
            iris_obs_px[i] = float(np.mean(vals))

    # Stage 0: Per-view PnP initialization
    rvecs: list[np.ndarray] = []
    tvecs: list[np.ndarray] = []
    log_fs: list[float] = []
    for o in observations:
        R0, t0 = init_camera_pnp(flame, o, flame.v_template)
        rvecs.append(cv2.Rodrigues(R0)[0].reshape(3).astype(np.float64))
        tvecs.append(t0.astype(np.float64))
        log_fs.append(float(np.log(o.focal_init_px)))

    shape = np.zeros(flame.num_shape, dtype=np.float64)
    expr = np.zeros((V, flame.num_expr), dtype=np.float64)
    vis_all: list[np.ndarray] = []

    eff_lam_shape = lam_shape * (float(V) / 3.0) ** 0.4
    # Keep freedom on principal identity modes 0..19; smoothly damp higher tail modes so broad or
    # bearded faces never overfit high-frequency FLAME modes into warped skulls/necks!
    tail_weights = np.ones(flame.num_shape, dtype=np.float64)
    if flame.num_shape > 25:
        k = np.arange(flame.num_shape - 25, dtype=np.float64) + 1.0
        tail_weights[25:] = 1.0 + (k / 25.0) ** 2
    reg_shape_mat = np.diag(eff_lam_shape * tail_weights)
    eye_expr = np.eye(flame.num_expr, dtype=np.float64)

    # Candidate FLAME lower-face vertices for dynamic cheek/jawline contour matching (strictly excluding ears/neck)
    face_ids_all = flame.masks["face"]
    v_tpl0 = flame.v_template
    jaw_cand_ids = face_ids_all[
        (v_tpl0[face_ids_all, 1] < 0.025)
        & (v_tpl0[face_ids_all, 2] > -0.030)
        & (np.abs(v_tpl0[face_ids_all, 0]) < 0.090)
    ].astype(np.int64)

    # Alternating IRLS Gauss-Newton: per-view LM cameras <-> exact joint Schur (shape, expr_0..V-1)
    for it in range(n_iters):
        verts_cur = flame.evaluate_verts_np(shape.astype(np.float32))
        do_ray = it in (0, 2, 5)
        vis_all = [
            compute_visibility_weights(
                flame,
                verts_cur,
                cv2.Rodrigues(rvecs[i])[0],
                tvecs[i],
                use_ray_test=do_ray,
            )
            for i in range(V)
        ]

        # (a) Per-view perspective camera LM refinement (R, t, log_f)
        pts_shape = lmk_t + np.tensordot(lmk_sd, shape, axes=([2], [0]))
        for i, o in enumerate(observations):
            pts_3d = pts_shape + np.tensordot(lmk_ed, expr[i], axes=([2], [0]))
            w_i = vis_all[i].astype(np.float64) * base_w
            sel = non_mouth & (w_i > 0.05)
            if int(sel.sum()) < 6:
                sel = non_mouth & (base_w > 0.0)
            p3s = pts_3d[sel]
            p2s = o.landmarks_107[sel].astype(np.float64)
            ws = np.sqrt(w_i[sel]) / scales[i]
            cx, cy = 0.5 * o.width, 0.5 * o.height
            lf0 = float(np.log(o.focal_init_px))
            lf_min = float(np.log(max(0.45 * o.width, 100.0)))
            lf_max = float(np.log(max(6.0 * max(o.width, o.height), 1.6 * o.focal_init_px)))
            wf = float(np.sqrt(w_focal_exif if o.focal_from_exif else w_focal_free))

            use_iris = (
                np.isfinite(iris_obs_px[i])
                and vis_all[i][iris_idx_0] > 0.4
                and vis_all[i][iris_idx_1] > 0.4
                and w_iris_scale > 0.0
            )
            eye_p3 = pts_3d[[iris_idx_0, iris_idx_1]] if use_iris else None
            iris_px_i = float(iris_obs_px[i]) if use_iris else 0.0
            w_iris_eff = float(np.sqrt(w_iris_scale * (0.25 if o.focal_from_exif else 1.0)))

            def res_cam(p: np.ndarray) -> np.ndarray:
                R_i, _ = cv2.Rodrigues(p[:3])
                t_i = p[3:6]
                f_i = np.exp(p[6])
                xc = p3s @ R_i.T + t_i
                z = np.maximum(xc[:, 2], 0.08)
                u = f_i * xc[:, 0] / z + cx
                v = f_i * xc[:, 1] / z + cy
                r_uv = np.column_stack([u - p2s[:, 0], v - p2s[:, 1]]) * ws[:, None]
                extras = [wf * (p[6] - lf0)]
                if use_iris and eye_p3 is not None:
                    ec = eye_p3 @ R_i.T + t_i
                    z_eye = max(0.5 * float(ec[0, 2] + ec[1, 2]), 0.08)
                    d_mm = (iris_px_i * z_eye / f_i) * 1000.0
                    excess = max(0.0, abs(d_mm - IRIS_TARGET_DIAMETER_MM) - 0.5)
                    signed_excess = excess if d_mm >= IRIS_TARGET_DIAMETER_MM else -excess
                    extras.append(w_iris_eff * (signed_excess / 11.7))
                return np.concatenate([r_uv.ravel(), np.array(extras, dtype=np.float64)])

            p0 = np.concatenate([rvecs[i], tvecs[i], [np.clip(log_fs[i], lf_min, lf_max)]])
            lb = np.array([-np.inf, -np.inf, -np.inf, -5.0, -5.0, 0.12, lf_min])
            ub = np.array([np.inf, np.inf, np.inf, 5.0, 5.0, 15.0, lf_max])
            sol = least_squares(
                res_cam, p0, bounds=(lb, ub), loss="soft_l1", f_scale=0.015, max_nfev=30
            )
            rvecs[i] = sol.x[:3]
            tvecs[i] = sol.x[3:6]
            log_fs[i] = float(sol.x[6])

        # (b) Exact joint Schur complement for shared `shape` + per-view `expr` (NON-MOUTH ONLY!)
        H_schur = reg_shape_mat.copy()
        g_schur = np.zeros(flame.num_shape, dtype=np.float64)
        view_blocks: list[Optional[tuple[np.ndarray, np.ndarray]]] = []
        # Stronger expression regularization for single-view (V==1) so identity stays in `shape`
        eff_lam_expr = lam_expr * (2.5 if V == 1 else 1.0)

        for i, o in enumerate(observations):
            R_i, _ = cv2.Rodrigues(rvecs[i])
            t_i = tvecs[i]
            f_i = float(np.exp(log_fs[i]))
            cx, cy = 0.5 * o.width, 0.5 * o.height
            w_i = vis_all[i].astype(np.float64) * base_w
            sel = non_mouth & (w_i > 0.05)
            if not np.any(sel):
                view_blocks.append(None)
                continue
            p3_base = lmk_t[sel]
            p3_cur = (
                p3_base
                + np.tensordot(lmk_sd[sel], shape, axes=([2], [0]))
                + np.tensordot(lmk_ed[sel], expr[i], axes=([2], [0]))
            )
            B_comb = np.concatenate([lmk_sd[sel], lmk_ed[sel]], axis=2)
            J, r, w = _build_linearized_view_system(
                R_i, t_i, f_i, cx, cy, scales[i],
                p3_base, p3_cur, B_comb,
                o.landmarks_107[sel].astype(np.float64),
                w_i[sel],
            )
            if w_contour > 0.0 and o.contour_2d is not None:
                act = _oval_active(camera_azimuth_deg(R_i, t_i), o.mouth_open_score)
                if act.size:
                    verts_i = flame.evaluate_verts_np(shape.astype(np.float32), expr[i].astype(np.float32))
                    vidx, p2c, dirs = _oval_correspondences(
                        verts_i, R_i, t_i, f_i, cx, cy, o.contour_2d.astype(np.float64), act, _oval_candidates(flame),
                        o.landmarks_107.astype(np.float64).mean(axis=0),
                    )
                    if vidx.size:
                        Jc, rc, wc = _build_linearized_view_system(
                            R_i, t_i, f_i, cx, cy, scales[i],
                            flame.v_template[vidx].astype(np.float64),
                            verts_i[vidx].astype(np.float64),
                            np.concatenate([flame.shape_dirs[vidx], flame.expr_dirs[vidx]], axis=2).astype(np.float64),
                            p2c,
                            np.full(vidx.size, w_contour, dtype=np.float64),
                        )
                        m_c = vidx.size
                        Jr = dirs[:, 0:1] * Jc[:m_c] + dirs[:, 1:2] * Jc[m_c:]
                        rr = dirs[:, 0] * rc[:m_c] + dirs[:, 1] * rc[m_c:]
                        # Outline constrains identity only: per-view expressions must not absorb it.
                        # Rows are in absolute parameters, so the current expression moves to the RHS.
                        rr = rr - Jr[:, flame.num_shape:] @ expr[i].astype(np.float64)
                        Jr[:, flame.num_shape:] = 0.0
                        J = np.vstack([J, Jr])
                        r = np.concatenate([r, rr])
                        w = np.concatenate([w, wc[:m_c]])
            Js = J[:, : flame.num_shape]
            Je = J[:, flame.num_shape :]
            Jsw = Js * w[:, None]
            Jew = Je * w[:, None]

            H_ss = Jsw.T @ Js
            H_se = Jsw.T @ Je
            H_ee = Jew.T @ Je + eff_lam_expr * eye_expr
            g_s = Jsw.T @ r
            g_e = Jew.T @ r

            H_ee_inv_H_es = np.linalg.solve(H_ee, H_se.T)
            H_ee_inv_ge = np.linalg.solve(H_ee, g_e)
            H_schur += H_ss - H_se @ H_ee_inv_H_es
            g_schur += g_s - H_se @ H_ee_inv_ge
            view_blocks.append((H_ee_inv_H_es, H_ee_inv_ge))

            # Add dynamic face-oval (cheek, jawline, chin) contour constraints onto shared `shape`
            if it >= 1 and not o.name.startswith("video_"):
                oval_sys = _build_face_oval_shape_rows(
                    flame, o, verts_cur, R_i, t_i, f_i, scales[i], jaw_cand_ids
                )
                if oval_sys is not None:
                    Jo, ro, wo = oval_sys
                    Jow = Jo * wo[:, None]
                    H_schur += Jow.T @ Jo
                    g_schur += Jow.T @ ro

        shape = np.clip(np.linalg.solve(H_schur, g_schur), -4.5, 4.5)
        for i, blk in enumerate(view_blocks):
            if blk is not None:
                H_ee_inv_H_es, H_ee_inv_ge = blk
                expr[i] = np.clip(H_ee_inv_ge - H_ee_inv_H_es @ shape, -4.0, 4.0)

    # Final per-view expression polish (shape & cameras frozen!) with mouth included at full weight
    # so `view_verts[i]` aligns lips accurately to each photo for S9 texture projection.
    verts_neutral = flame.evaluate_verts_np(shape.astype(np.float32))
    pts_shape = lmk_t + np.tensordot(lmk_sd, shape, axes=([2], [0]))
    polish_w = base_w.copy()
    polish_w[flame.is_mouth] = 1.5
    polish_w[flame.is_nose] = 0.6
    for i, o in enumerate(observations):
        R_i, _ = cv2.Rodrigues(rvecs[i])
        t_i = tvecs[i]
        f_i = float(np.exp(log_fs[i]))
        cx, cy = 0.5 * o.width, 0.5 * o.height
        vis_all[i] = compute_visibility_weights(flame, verts_neutral, R_i, t_i, use_ray_test=True)
        w_i = vis_all[i].astype(np.float64) * polish_w
        sel = w_i > 0.05
        if not np.any(sel):
            continue
        for _ in range(2):
            p3_base = pts_shape[sel]
            p3_cur = p3_base + np.tensordot(lmk_ed[sel], expr[i], axes=([2], [0]))
            row = _build_linearized_view_system(
                R_i, t_i, f_i, cx, cy, scales[i],
                p3_base, p3_cur, lmk_ed[sel],
                o.landmarks_107[sel].astype(np.float64),
                w_i[sel],
            )
            expr[i] = np.clip(
                _solve_linear_basis_step([row], flame.num_expr, lam_expr_mouth_polish), -4.0, 4.0
            )

    shape_np = shape.astype(np.float32)
    expr_np = expr.astype(np.float32)
    R_np = np.stack([cv2.Rodrigues(r)[0] for r in rvecs], axis=0).astype(np.float32)
    t_np = np.stack(tvecs, axis=0).astype(np.float32)
    f_np = np.array([np.exp(lf) for lf in log_fs], dtype=np.float32)
    vis_np = np.stack(vis_all, axis=0).astype(np.float32)

    view_verts = np.stack([flame.evaluate_verts_np(shape_np, expr_np[i]) for i in range(V)], axis=0)
    K_np = np.stack(
        [camera_matrix_from_params(float(f_np[i]), observations[i].width, observations[i].height) for i in range(V)],
        axis=0,
    ).astype(np.float32)

    # Diagnostics: per-view reprojection errors (px), yaw, and 11.7 mm iris scale check
    reproj_errors: dict[str, dict[str, float]] = {}
    cam_yaws: dict[str, float] = {}
    iris_checks: dict[str, dict[str, float]] = {}

    for i, o in enumerate(observations):
        lmk_3d = flame.landmarks_from_verts_np(view_verts[i]).astype(np.float64)
        proj_2d, z_lmk = project_points_np(
            lmk_3d, K_np[i].astype(np.float64), R_np[i].astype(np.float64), t_np[i].astype(np.float64)
        )
        err_px = np.linalg.norm(proj_2d - o.landmarks_107.astype(np.float64), axis=1)
        vis_mask = vis_np[i] > 0.2
        non_mouth_vis = vis_mask & (~flame.is_mouth) & (~flame.is_iris)
        nose_vis = vis_mask & flame.is_nose
        mouth_vis = vis_mask & flame.is_mouth

        yaw = camera_azimuth_deg(R_np[i].astype(np.float64), t_np[i].astype(np.float64))
        cam_yaws[o.name] = round(yaw, 2)

        reproj_errors[o.name] = {
            "all_visible_mean_px": round(float(err_px[vis_mask].mean()), 2) if np.any(vis_mask) else -1.0,
            "non_mouth_mean_px": round(float(err_px[non_mouth_vis].mean()), 2) if np.any(non_mouth_vis) else -1.0,
            "nose_mean_px": round(float(err_px[nose_vis].mean()), 2) if np.any(nose_vis) else -1.0,
            "mouth_mean_px": round(float(err_px[mouth_vis].mean()), 2) if np.any(mouth_vis) else -1.0,
            "n_visible": int(vis_mask.sum()),
            "focal_init_px": round(float(o.focal_init_px), 1),
            "focal_fit_px": round(float(f_np[i]), 1),
            "cam_distance_m": round(float(np.linalg.norm(t_np[i])), 3),
        }

        if np.isfinite(iris_obs_px[i]) and abs(yaw) < 25.0:
            z_eye = 0.5 * float(z_lmk[iris_idx_0] + z_lmk[iris_idx_1])
            iris_mm = float(iris_obs_px[i] * z_eye / float(f_np[i]) * 1000.0)
            ratio = iris_mm / IRIS_TARGET_DIAMETER_MM
            iris_checks[o.name] = {
                "iris_px": round(float(iris_obs_px[i]), 2),
                "iris_est_mm": round(iris_mm, 2),
                "target_mm": IRIS_TARGET_DIAMETER_MM,
                "scale_ratio": round(ratio, 3),
                "ok": bool(0.82 <= ratio <= 1.22),
            }

    mean_iris_mm = (
        round(float(np.mean([d["iris_est_mm"] for d in iris_checks.values()])), 2)
        if iris_checks
        else None
    )
    iris_summary: dict[str, object] = {
        "target_mm": IRIS_TARGET_DIAMETER_MM,
        "mean_est_mm": mean_iris_mm,
        "scale_ratio": round(mean_iris_mm / IRIS_TARGET_DIAMETER_MM, 3) if mean_iris_mm is not None else None,
        "per_view": iris_checks,
    }

    contour_err: dict[str, float] = {}
    for i, o in enumerate(observations):
        ce = _oval_radial_error_px(
            flame, view_verts[i], R_np[i].astype(np.float64), t_np[i].astype(np.float64), float(f_np[i]), o
        )
        if ce is not None:
            contour_err[o.name] = round(ce, 2)

    runtime_s = float(time.perf_counter() - t_start)

    return MultiviewFitResult(
        verts=verts_neutral,
        faces=flame.faces.copy(),
        shape=shape_np,
        expr=expr_np,
        view_names=[o.name for o in observations],
        view_verts=view_verts,
        K=K_np,
        R=R_np,
        t=t_np,
        image_paths=[o.image_path for o in observations],
        image_size=np.array([[o.width, o.height] for o in observations], dtype=np.int32),
        source=[o.source for o in observations],
        visibility_weights=vis_np,
        reproj_error_px=reproj_errors,
        iris_scale_check=iris_summary,
        cam_yaw_deg=cam_yaws,
        runtime_s=runtime_s,
        contour_error_px=contour_err,
    )
