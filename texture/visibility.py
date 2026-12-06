"""Fast NumPy/OpenCV z-buffer visibility & per-view projection weights (no nvdiffrast)."""

from __future__ import annotations

import cv2
import numpy as np

from .uv_geometry import hair_scalp_mask


def render_depth_buffer(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    image_size: tuple[int, int],
    max_side: int = 640,
) -> tuple[np.ndarray, float, float, float]:
    """Render a fast painter's-algorithm depth map in camera space (meters).

    Returns (depth_m, scale, z_min, z_max) where depth_m has shape (h_s, w_s) float32
    and background pixels have np.inf.
    """
    img_w, img_h = int(image_size[0]), int(image_size[1])
    scale = min(1.0, float(max_side) / float(max(img_w, img_h)))
    w_s = max(16, int(round(img_w * scale)))
    h_s = max(16, int(round(img_h * scale)))

    v_cam = (verts @ R.T) + t.reshape(1, 3)
    z = v_cam[:, 2]
    z_safe = np.maximum(z, 1e-4)

    proj_x = (K[0, 0] * v_cam[:, 0] / z_safe + K[0, 2]) * scale
    proj_y = (K[1, 1] * v_cam[:, 1] / z_safe + K[1, 2]) * scale
    pts_2d = np.stack([proj_x, proj_y], axis=1)

    tri_z = z[faces].mean(axis=1)
    valid_tri = (z[faces] > 1e-3).all(axis=1)
    valid_ids = np.nonzero(valid_tri)[0]
    if len(valid_ids) == 0:
        return np.full((h_s, w_s), np.inf, dtype=np.float32), scale, 0.0, 1.0

    z_min = float(np.min(z[faces[valid_ids]]))
    z_max = float(np.max(z[faces[valid_ids]]))
    z_span = max(z_max - z_min, 1e-4)

    # Sort back-to-front (largest z drawn first, smallest z overwrites on top)
    order = valid_ids[np.argsort(-tri_z[valid_ids])]
    pts_int = np.rint(pts_2d).astype(np.int32)

    depth_u16 = np.full((h_s, w_s), 65535, dtype=np.uint16)
    z_norm = np.clip((tri_z - z_min) / z_span, 0.0, 1.0)
    z_q = np.rint(z_norm * 65534.0).astype(np.uint16)

    for tid in order:
        cv2.fillConvexPoly(depth_u16, pts_int[faces[tid]], int(z_q[tid]))

    depth_m = np.where(
        depth_u16 < 65535,
        z_min + (depth_u16.astype(np.float32) / 65534.0) * z_span,
        np.inf,
    ).astype(np.float32)
    return depth_m, scale, z_min, z_max


def compute_depth_edge_ramp(
    depth_m: np.ndarray,
    tau_px: float = 7.0,
    jump_m: float = 0.035,
) -> np.ndarray:
    """Compute image-space distance ramp (0 at silhouette/depth jump -> 1 interior)."""
    fg = np.isfinite(depth_m)
    if not fg.any():
        return np.zeros(depth_m.shape, dtype=np.float32)

    # Detect true silhouette/occlusion discontinuities (>35 mm), not normal nose/eye relief
    d_fill = np.where(fg, depth_m, 0.0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    d_max = cv2.dilate(d_fill, kernel)
    d_min = cv2.erode(np.where(fg, depth_m, 1e6).astype(np.float32), kernel)
    depth_jump = (d_max - d_min) > jump_m

    interior = (fg & (~depth_jump)).astype(np.uint8)
    dist = cv2.distanceTransform(interior, cv2.DIST_L2, 3)
    return np.clip(dist / max(tau_px, 1.0), 0.0, 1.0).astype(np.float32)


def project_view_to_uv(
    image_rgb: np.ndarray,
    pos_map: np.ndarray,
    norm_map: np.ndarray,
    valid_uv: np.ndarray,
    verts_view: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    person_mask: np.ndarray | None = None,
    seg_class_map: np.ndarray | None = None,
    region_masks: dict[str, np.ndarray] | None = None,
    is_front: bool = False,
    cos_threshold: float = 0.15,
    cos_power: float = 2.0,
    z_tolerance_m: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Project one camera view onto the 2D UV grid.

    Returns:
      sampled_rgb: (H_uv, W_uv, 3) float32 in [0, 255]
      weight_map:  (H_uv, W_uv) float32 >= 0
    """
    img_h, img_w = image_rgb.shape[:2]
    uv_h, uv_w = valid_uv.shape

    depth_m, scale, _, _ = render_depth_buffer(
        verts_view, faces, K, R, t, (img_w, img_h), max_side=640
    )
    edge_ramp = compute_depth_edge_ramp(depth_m, tau_px=6.0 * scale + 1.0, jump_m=0.035)

    # Prepare clean foreground mask excluding background (0), clothes (4), and accessories (5)
    seg_w_img = None
    seg_cls_full = None
    if seg_class_map is not None:
        seg_cls_full = seg_class_map.astype(np.uint8)
        if seg_cls_full.shape[:2] != (img_h, img_w):
            seg_cls_full = cv2.resize(seg_cls_full, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        # Keep ONLY hair (1), body_skin (2), face_skin (3) — strictly reject bg (0), clothes (4), other (5)
        pm = ((seg_cls_full == 1) | (seg_cls_full == 2) | (seg_cls_full == 3)).astype(np.uint8)
        # Dilate clothes (4) so dark shirt collars never bleed onto lower neck/chin
        clothes_m = (seg_cls_full == 4).astype(np.uint8)
        if clothes_m.any():
            c_dil = max(12, int(round(min(img_w, img_h) * 0.012)))
            ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c_dil + 1, 2 * c_dil + 1))
            pm[cv2.dilate(clothes_m, ck) > 0] = 0
    elif person_mask is not None:
        pm = (person_mask > 0).astype(np.uint8)
        if pm.shape[:2] != (img_h, img_w):
            pm = cv2.resize(pm, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    else:
        pm = None

    if pm is not None:
        erode_px = max(2, int(round(min(img_w, img_h) * 0.0025)))
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        pm_eroded = cv2.erode(pm, ek)
        seg_dist = cv2.distanceTransform(pm_eroded, cv2.DIST_L2, 3)
        seg_w_img = np.clip(seg_dist / max(6.0, erode_px * 2.5), 0.0, 1.0).astype(np.float32)

    ys, xs = np.nonzero(valid_uv)
    pts_w = pos_map[ys, xs]     # (M, 3)
    nrm_w = norm_map[ys, xs]    # (M, 3)

    pts_cam = (pts_w @ R.T) + t.reshape(1, 3)
    nrm_cam = nrm_w @ R.T

    z_cam = pts_cam[:, 2]
    in_front = z_cam > 1e-3
    z_safe = np.where(in_front, z_cam, 1.0)

    u = K[0, 0] * pts_cam[:, 0] / z_safe + K[0, 2]
    v = K[1, 1] * pts_cam[:, 1] / z_safe + K[1, 2]

    in_bounds = in_front & (u >= 1.0) & (u < img_w - 2.0) & (v >= 1.0) & (v < img_h - 2.0)

    # Viewing angle cosine: n_cam . (-pts_cam / ||pts_cam||)
    # Keep full cos^2 weight above threshold (avoid subtracting threshold before power)
    view_dir = -pts_cam / np.maximum(np.linalg.norm(pts_cam, axis=1, keepdims=True), 1e-8)
    cos_val = np.sum(nrm_cam * view_dir, axis=1)
    angle_w = np.where(cos_val > cos_threshold, np.power(np.maximum(0.0, cos_val), cos_power), 0.0)

    # Z-buffer visibility check
    dh, dw = depth_m.shape
    u_d = np.clip(np.rint(u * scale).astype(np.int32), 0, dw - 1)
    v_d = np.clip(np.rint(v * scale).astype(np.int32), 0, dh - 1)
    z_buf = depth_m[v_d, u_d]
    vis = in_bounds & np.isfinite(z_buf) & (z_cam <= z_buf + z_tolerance_m)

    # Eyeballs use a strict 2 mm depth test: the lids sit only a few mm in front of them, so with the
    # general tolerance ~75 % of the painted eyeball lay under the model lids and carried the photo's
    # lid/lash line, which shows as a second eyelid from any other angle. Hidden parts get the sclera fill.
    if region_masks is not None:
        eyeball_2d = None
        for ek_name in ("left_eyeball", "right_eyeball"):
            em = region_masks.get(ek_name)
            if em is not None:
                eyeball_2d = em if eyeball_2d is None else (eyeball_2d | em)
        if eyeball_2d is not None:
            is_eb = eyeball_2d[ys, xs]
            vis_eb = in_bounds & np.isfinite(z_buf) & (z_cam <= z_buf + 0.002)
            vis = np.where(is_eb, vis_eb, vis)

    edge_w = edge_ramp[v_d, u_d]

    # Resolution factor proportional to focal_length / z
    focal = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    res_factor = np.clip((focal / np.maximum(z_safe, 0.1)) / 2000.0, 0.25, 2.5)

    weights = np.where(vis, angle_w * edge_w * res_factor, 0.0).astype(np.float32)

    if seg_w_img is not None:
        u_i = np.clip(np.rint(u).astype(np.int32), 0, img_w - 1)
        v_i = np.clip(np.rint(v).astype(np.int32), 0, img_h - 1)
        weights *= seg_w_img[v_i, u_i]

        # Semantic class filtering: keep dark hair off ears/neck and keep non-hair off pure scalp
        if seg_cls_full is not None and region_masks is not None:
            hit_cls = seg_cls_full[v_i, u_i]
            skin_only_2d = None
            for rk in ("left_ear", "right_ear", "neck"):
                rm = region_masks.get(rk)
                if rm is not None:
                    skin_only_2d = rm if skin_only_2d is None else (skin_only_2d | rm)
            if skin_only_2d is not None:
                on_skin_only = skin_only_2d[ys, xs]
                weights = np.where(on_skin_only & (hit_cls == 1), 0.0, weights)

            # P4: a side photo whose ear the model misses (>35 % of the visible model ear lands on
            # hair/background/clothes) is not used for that ear at all; misaligned rims look worse
            if not is_front:
                for ear_k in ("left_ear", "right_ear"):
                    em = region_masks.get(ear_k)
                    if em is None:
                        continue
                    on_ear = em[ys, xs]
                    seen = on_ear & vis & (angle_w > 0)
                    if seen.sum() > 200:
                        miss = float(np.isin(hit_cls[seen], (0, 1, 4, 5)).mean())
                        if miss > 0.35:
                            weights = np.where(on_ear, 0.0, weights)

            pure_scalp = hair_scalp_mask(region_masks)
            if pure_scalp is not None:
                # Only hair pixels on the hair-bearing scalp (same mask as the S11 hair paint)
                on_scalp = pure_scalp[ys, xs]
                not_hair = hit_cls != 1
                if is_front:
                    # P5: where the front photo looks straight at the scalp it is the truth, even if it
                    # shows forehead skin there (hairline above FLAME's scalp edge)
                    not_hair &= ~((hit_cls == 3) & (cos_val > 0.25))
                weights = np.where(on_scalp & not_hair, 0.0, weights)

    # Sample image colors via cv2.remap (bilinear)
    map_x = np.full((uv_h, uv_w), -1.0, dtype=np.float32)
    map_y = np.full((uv_h, uv_w), -1.0, dtype=np.float32)
    map_x[ys, xs] = np.where(in_bounds, u, -1.0)
    map_y[ys, xs] = np.where(in_bounds, v, -1.0)

    sampled = cv2.remap(
        image_rgb.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0),
    )
    weight_map = np.zeros((uv_h, uv_w), dtype=np.float32)
    weight_map[ys, xs] = weights
    return sampled, weight_map
