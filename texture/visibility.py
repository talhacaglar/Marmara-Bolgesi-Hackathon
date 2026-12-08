"""Fast NumPy/OpenCV z-buffer visibility & per-view projection weights (no nvdiffrast)."""

from __future__ import annotations

import cv2
import numpy as np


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
    tau_px: float = 12.0,
    jump_m: float = 0.085,
) -> np.ndarray:
    """Compute image-space distance ramp (0 at outer head silhouette / large depth jump -> 1 interior).

    Uses jump_m=0.085 m so internal anatomical relief (15–35 mm ear helix protrusion against the side
    of the skull) is NOT zeroed out into a hollow flat-tan cartoon outline around the ear!
    """
    fg = np.isfinite(depth_m)
    if not fg.any():
        return np.zeros(depth_m.shape, dtype=np.float32)

    # Detect only outer head silhouette & large self-occlusion jumps (>85 mm, not ear rim relief!)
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
    cos_threshold: float = 0.08,
    cos_power: float = 2.6,
    z_tolerance_m: float = 0.008,
    sample_shift_m: np.ndarray | None = None,
    relaxed_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project one camera view onto the 2D UV grid.

    `sample_shift_m` (H_uv, W_uv): per-texel distance in metres to sample the photo *below* the
    texel's projection (visibility and weights still use the true position); used to lift
    content that lands too low on the mesh, e.g. the under-chin beard.

    `relaxed_out` (dict): if given, receives "w" = a loose visibility weight (any visible, front-
    facing texel on a person pixel; no grazing-angle cut-off or depth-edge ramp). The blend uses it
    only where no view passes the strict weights, e.g. under the chin, so real beard pixels fill
    those texels instead of a flat colour.

    Returns:
      sampled_rgb: (H_uv, W_uv, 3) float32 in [0, 255]
      weight_map:  (H_uv, W_uv) float32 >= 0
    """
    img_h, img_w = image_rgb.shape[:2]
    uv_h, uv_w = valid_uv.shape

    depth_m, scale, _, _ = render_depth_buffer(
        verts_view, faces, K, R, t, (img_w, img_h), max_side=640
    )
    edge_ramp = compute_depth_edge_ramp(depth_m, tau_px=10.0 * scale + 2.0)

    # Prepare eroded person mask in full image space if provided
    seg_w_img = None
    if person_mask is not None:
        pm = (person_mask > 0).astype(np.uint8)
        if pm.shape[:2] != (img_h, img_w):
            pm = cv2.resize(pm, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        erode_px = max(3, int(round(min(img_w, img_h) * 0.006)))
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        pm_eroded = cv2.erode(pm, ek)
        seg_dist = cv2.distanceTransform(pm_eroded, cv2.DIST_L2, 3)
        seg_w_img = np.clip(seg_dist / max(12.0, erode_px * 3.0), 0.0, 1.0).astype(np.float32)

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
    view_dir = -pts_cam / np.maximum(np.linalg.norm(pts_cam, axis=1, keepdims=True), 1e-8)
    cos_val = np.sum(nrm_cam * view_dir, axis=1)
    angle_w = np.power(np.maximum(0.0, cos_val - cos_threshold), cos_power)

    # Z-buffer visibility check
    dh, dw = depth_m.shape
    u_d = np.clip(np.rint(u * scale).astype(np.int32), 0, dw - 1)
    v_d = np.clip(np.rint(v * scale).astype(np.int32), 0, dh - 1)
    z_buf = depth_m[v_d, u_d]
    vis = in_bounds & np.isfinite(z_buf) & (z_cam <= z_buf + z_tolerance_m)

    edge_w = edge_ramp[v_d, u_d]

    # Resolution factor proportional to focal_length / z
    focal = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    res_factor = np.clip((focal / np.maximum(z_safe, 0.1)) / 2000.0, 0.25, 2.5)

    weights = np.where(vis, angle_w * edge_w * res_factor, 0.0).astype(np.float32)

    v_sample = v
    if sample_shift_m is not None:
        # Only where the photo actually faces the surface: at grazing angles (e.g. the front photo
        # looking at the underside of the chin) the texel already lands on the jaw contour, and
        # shifting would read the throat below it instead of the beard.
        t_cos = np.clip((cos_val - 0.15) / 0.35, 0.0, 1.0)
        shift_px = K[1, 1] * sample_shift_m[ys, xs] * (t_cos * t_cos * (3.0 - 2.0 * t_cos)) / z_safe
        v_sample = np.clip(v + shift_px, 0.0, img_h - 2.0)

    if seg_w_img is not None:
        u_i = np.clip(np.rint(u).astype(np.int32), 0, img_w - 1)
        v_i = np.clip(np.rint(v).astype(np.int32), 0, img_h - 1)
        seg_w = seg_w_img[v_i, u_i]
        if sample_shift_m is not None:
            # The colour comes from the shifted point: it must lie on the person too (not the collar)
            v_si = np.clip(np.rint(v_sample).astype(np.int32), 0, img_h - 1)
            seg_w = np.minimum(seg_w, seg_w_img[v_si, u_i])
        weights *= seg_w

    # Sample image colors via cv2.remap (bilinear)
    map_x = np.full((uv_h, uv_w), -1.0, dtype=np.float32)
    map_y = np.full((uv_h, uv_w), -1.0, dtype=np.float32)
    map_x[ys, xs] = np.where(in_bounds, u, -1.0)
    map_y[ys, xs] = np.where(in_bounds, v_sample, -1.0)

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

    if relaxed_out is not None:
        vis_loose = in_bounds & np.isfinite(z_buf) & (z_cam <= z_buf + 2.0 * z_tolerance_m)
        w_rel = np.where(vis_loose & (cos_val > 0.02), np.clip(cos_val, 0.0, 1.0) * res_factor, 0.0)
        if person_mask is not None:
            # eroded mask: grazing samples sit near the silhouette, never let them read the wall
            u_s = np.clip(np.rint(u).astype(np.int32), 0, img_w - 1)
            v_s = np.clip(np.rint(v_sample).astype(np.int32), 0, img_h - 1)
            w_rel = w_rel * (pm_eroded[v_s, u_s] > 0)
        rel_map = np.zeros((uv_h, uv_w), dtype=np.float32)
        rel_map[ys, xs] = w_rel.astype(np.float32)
        relaxed_out["w"] = rel_map
    return sampled, weight_map
