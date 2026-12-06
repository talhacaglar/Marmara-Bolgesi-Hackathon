"""5-view 3D hair shell reconstruction & texture baking (separate non-_FLAME_ID GLB node).

Builds a smooth, subdivided 3D hair cap sculpted via multi-view silhouette visual hull
carving (from MediaPipe selfie_multiclass hair/foreground masks) optionally fused with
calibrated MoGe-2 hair depth, with zero-seam crown-centered polar UV parameterization.
"""

from __future__ import annotations

import pickle
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import sparse

from .blend import color_match_to_front, push_pull_fill
from .uv_geometry import _rasterize_uv_triangles, compute_seam_aware_normals
from .visibility import render_depth_buffer


def _load_flame_masks(assets_dir: str | Path) -> dict[str, np.ndarray]:
    path = Path(assets_dir) / "FLAME_masks.pkl"
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")
    return {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}


def _subdivide_submesh(
    verts: np.ndarray,
    faces: np.ndarray,
    extra_verts_per_view: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """1-level 1->4 midpoint subdivision preserving exact CCW winding.

    Returns (new_verts, new_faces, new_extra_verts_per_view, is_original_mask).
    """
    n_orig = len(verts)
    edge_to_mid: dict[tuple[int, int], int] = {}
    mid_pairs: list[tuple[int, int]] = []

    def get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        idx = edge_to_mid.get(key)
        if idx is None:
            idx = n_orig + len(mid_pairs)
            edge_to_mid[key] = idx
            mid_pairs.append(key)
        return idx

    new_faces = np.empty((len(faces) * 4, 3), dtype=np.int32)
    for i, (a, b, c) in enumerate(faces):
        ai, bi, ci = int(a), int(b), int(c)
        mab = get_mid(ai, bi)
        mbc = get_mid(bi, ci)
        mca = get_mid(ci, ai)
        base = i * 4
        new_faces[base + 0] = (ai, mab, mca)
        new_faces[base + 1] = (mab, bi, mbc)
        new_faces[base + 2] = (mca, mbc, ci)
        new_faces[base + 3] = (mab, mbc, mca)

    pairs_arr = np.asarray(mid_pairs, dtype=np.int32)
    mid_verts = 0.5 * (verts[pairs_arr[:, 0]] + verts[pairs_arr[:, 1]])
    out_verts = np.vstack([verts, mid_verts]).astype(np.float32)

    out_extra = None
    if extra_verts_per_view is not None:
        mid_extra = 0.5 * (
            extra_verts_per_view[:, pairs_arr[:, 0]] + extra_verts_per_view[:, pairs_arr[:, 1]]
        )
        out_extra = np.concatenate([extra_verts_per_view, mid_extra], axis=1).astype(np.float32)

    is_orig = np.zeros(len(out_verts), dtype=bool)
    is_orig[:n_orig] = True
    return out_verts, new_faces, out_extra, is_orig


def _build_adjacency(n_verts: int, faces: np.ndarray) -> tuple[sparse.csr_matrix, list[set[int]]]:
    """Build row-normalized 1-ring neighbor averaging matrix and adjacency list."""
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.float32)
    adj = sparse.coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    avg_mat = sparse.diags(inv_deg) @ adj

    adj_list: list[set[int]] = [set() for _ in range(n_verts)]
    for u, v in edges:
        ui, vi = int(u), int(v)
        adj_list[ui].add(vi)
        adj_list[vi].add(ui)
    return avg_mat, adj_list


def _compute_boundary_hops(n_verts: int, faces: np.ndarray, adj_list: list[set[int]]) -> np.ndarray:
    """Compute BFS graph-hop distance from open mesh boundary edges."""
    edge_count: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_count[key] = edge_count.get(key, 0) + 1

    boundary: set[int] = set()
    for (u, v), cnt in edge_count.items():
        if cnt == 1:
            boundary.add(u)
            boundary.add(v)

    hops = np.full(n_verts, 999, dtype=np.int32)
    q: deque[int] = deque()
    for b in boundary:
        hops[b] = 0
        q.append(b)

    while q:
        cur = q.popleft()
        nxt_d = hops[cur] + 1
        for nb in adj_list[cur]:
            if hops[nb] > nxt_d:
                hops[nb] = nxt_d
                q.append(nb)

    return hops


def _largest_face_components(n_verts: int, faces: np.ndarray, min_faces: int = 40) -> np.ndarray:
    """Filter out tiny disconnected face islands."""
    if len(faces) == 0:
        return faces
    v_to_f: list[list[int]] = [[] for _ in range(n_verts)]
    for fi, (a, b, c) in enumerate(faces):
        v_to_f[int(a)].append(fi)
        v_to_f[int(b)].append(fi)
        v_to_f[int(c)].append(fi)

    visited = np.zeros(len(faces), dtype=bool)
    keep_faces: list[int] = []
    for start in range(len(faces)):
        if visited[start]:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            fi = q.popleft()
            comp.append(fi)
            for vi in faces[fi]:
                for nb in v_to_f[int(vi)]:
                    if not visited[nb]:
                        visited[nb] = True
                        q.append(nb)
        if len(comp) >= min_faces:
            keep_faces.extend(comp)

    if not keep_faces:
        return faces
    return faces[np.asarray(keep_faces, dtype=np.int32)]


def _compact_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    *extra_arrays: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray | None]]:
    used = np.unique(faces.reshape(-1))
    remap = np.full(len(verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    new_verts = verts[used]
    new_faces = remap[faces]
    new_extras: list[np.ndarray | None] = []
    for arr in extra_arrays:
        if arr is None:
            new_extras.append(None)
        elif arr.ndim >= 2 and arr.shape[1] == len(verts):
            new_extras.append(arr[:, used])
        else:
            new_extras.append(arr[used])
    return new_verts, new_faces, new_extras


def _compute_crown_polar_uv(verts: np.ndarray, head_center: np.ndarray) -> np.ndarray:
    """Zero-seam azimuthal equidistant UV projection centered at the top of the crown (+y)."""
    rel = verts - head_center[None, :]
    norms = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
    d = rel / norms

    theta = np.arccos(np.clip(d[:, 1], -1.0, 1.0))  # 0 at top (+y), pi/2 at equator
    phi = np.arctan2(d[:, 0], d[:, 2])              # azimuth around +y

    max_theta = max(float(np.percentile(theta, 99.5)) * 1.04, 1.85)
    r = np.clip(theta / max_theta, 0.0, 1.0) * 0.455
    u = 0.5 + r * np.sin(phi)
    v = 0.5 + r * np.cos(phi)
    return np.stack([u, v], axis=1).astype(np.float32)


def _bake_hair_texture(
    hair_verts: np.ndarray,
    hair_faces: np.ndarray,
    hair_uv: np.ndarray,
    head_verts_per_view: np.ndarray,
    head_faces: np.ndarray,
    hair_verts_per_view: np.ndarray,
    view_names: list[str],
    images_rgb: list[np.ndarray],
    seg_class_maps: list[np.ndarray | None],
    Ks: np.ndarray,
    Rs: np.ndarray,
    ts: np.ndarray,
    hair_color: np.ndarray | None,
    tex_size: int = 1024,
) -> np.ndarray:
    """Bake 1024x1024 seamless hair texture strictly from class-1 hair pixels across views."""
    tri_id_map, bary = _rasterize_uv_triangles(hair_uv, hair_faces, tex_size)
    valid_uv = tri_id_map >= 0
    ys, xs = np.nonzero(valid_uv)
    tids = tri_id_map[ys, xs]
    b = bary[ys, xs]
    tri_v = hair_faces[tids]

    sampled_rgbs: list[np.ndarray] = []
    weights: list[np.ndarray] = []

    n_head = len(head_verts_per_view[0])
    combined_faces = np.vstack([head_faces, hair_faces + n_head]).astype(np.int32)

    for i, img_rgb in enumerate(images_rgb):
        img_h, img_w = img_rgb.shape[:2]
        hv = hair_verts_per_view[i]
        hn = compute_seam_aware_normals(hv, hair_faces)

        pts_w = (
            b[:, 0:1] * hv[tri_v[:, 0]]
            + b[:, 1:2] * hv[tri_v[:, 1]]
            + b[:, 2:3] * hv[tri_v[:, 2]]
        )
        nrm_w = (
            b[:, 0:1] * hn[tri_v[:, 0]]
            + b[:, 1:2] * hn[tri_v[:, 1]]
            + b[:, 2:3] * hn[tri_v[:, 2]]
        )
        nrm_w /= np.maximum(np.linalg.norm(nrm_w, axis=1, keepdims=True), 1e-8)

        # Combined z-buffer (head + hair) so ears/face properly occlude hair behind them
        comb_verts = np.vstack([head_verts_per_view[i], hv]).astype(np.float32)
        depth_m, scale, _, _ = render_depth_buffer(
            comb_verts, combined_faces, Ks[i], Rs[i], ts[i], (img_w, img_h), max_side=360
        )

        pts_cam = (pts_w @ Rs[i].T) + ts[i].reshape(1, 3)
        nrm_cam = nrm_w @ Rs[i].T
        z_cam = pts_cam[:, 2]
        in_front = z_cam > 1e-3
        z_safe = np.where(in_front, z_cam, 1.0)
        u = Ks[i][0, 0] * pts_cam[:, 0] / z_safe + Ks[i][0, 2]
        v = Ks[i][1, 1] * pts_cam[:, 1] / z_safe + Ks[i][1, 2]
        in_bounds = in_front & (u >= 1.0) & (u < img_w - 2.0) & (v >= 1.0) & (v < img_h - 2.0)

        view_dir = -pts_cam / np.maximum(np.linalg.norm(pts_cam, axis=1, keepdims=True), 1e-8)
        cos_val = np.sum(nrm_cam * view_dir, axis=1)
        angle_w = np.power(np.maximum(0.0, cos_val - 0.10), 2.0)

        dh, dw = depth_m.shape
        u_d = np.clip(np.rint(u * scale).astype(np.int32), 0, dw - 1)
        v_d = np.clip(np.rint(v * scale).astype(np.int32), 0, dh - 1)
        z_buf = depth_m[v_d, u_d]
        vis = in_bounds & np.isfinite(z_buf) & (z_cam <= z_buf + 0.012)

        w = np.where(vis, angle_w, 0.0).astype(np.float32)

        # Strictly gate to class-1 (hair) pixels eroded inward so zero wall/skin leaks onto hair
        seg = seg_class_maps[i] if i < len(seg_class_maps) else None
        if seg is not None:
            hm = (seg == 1).astype(np.uint8)
            if hm.shape[:2] != (img_h, img_w):
                hm = cv2.resize(hm, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            er_px = max(5, int(round(min(img_w, img_h) * 0.009)))
            ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1))
            hm_er = cv2.erode(hm, ek)
            h_dist = cv2.distanceTransform(hm_er, cv2.DIST_L2, 3)
            h_w = np.clip(h_dist / max(10.0, er_px * 2.8), 0.0, 1.0).astype(np.float32)
            u_i = np.clip(np.rint(u).astype(np.int32), 0, img_w - 1)
            v_i = np.clip(np.rint(v).astype(np.int32), 0, img_h - 1)
            w *= h_w[v_i, u_i]
            # Extra skin-color rejection: if a hair-border pixel is much brighter/warmer than hair,
            # zero its weight so forehead skin NEVER paints a beige halo onto the hair shell!
            if hair_color is not None:
                skin_px_mask = seg == 3
                if int(skin_px_mask.sum()) > 300:
                    skin_lum = float(np.median(img_rgb[skin_px_mask][::15].mean(axis=1)))
                    hair_lum = float(np.mean(hair_color))
                    if skin_lum > hair_lum + 35.0:
                        px_lum = img_rgb[v_i, u_i].mean(axis=1)
                        w = np.where(px_lum > hair_lum + 0.62 * (skin_lum - hair_lum), 0.0, w)

        map_x = np.full((tex_size, tex_size), -1.0, dtype=np.float32)
        map_y = np.full((tex_size, tex_size), -1.0, dtype=np.float32)
        map_x[ys, xs] = np.where(in_bounds, u, -1.0)
        map_y[ys, xs] = np.where(in_bounds, v, -1.0)

        sampled = cv2.remap(
            img_rgb.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0),
        )
        w_map = np.zeros((tex_size, tex_size), dtype=np.float32)
        w_map[ys, xs] = w
        sampled_rgbs.append(sampled)
        weights.append(w_map)

    front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)
    matched: list[np.ndarray] = []
    for i, rgb in enumerate(sampled_rgbs):
        if i == front_idx:
            matched.append(rgb)
        else:
            matched.append(
                color_match_to_front(sampled_rgbs[front_idx], weights[front_idx], rgb, weights[i])
            )

    w_stack = np.stack(weights, axis=0)
    rgb_stack = np.stack(matched, axis=0)
    w_sum = np.sum(w_stack, axis=0)
    covered = valid_uv & (w_sum > 0.03)

    blended = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    blended[covered] = (
        np.sum(rgb_stack * w_stack[:, :, :, None], axis=0)[covered]
        / np.maximum(w_sum[covered, None], 1e-6)
    )

    # Synthesize natural radial hair strand texture on unseen crown/back-of-head texels
    base_col = (
        hair_color.astype(np.float32)
        if hair_color is not None
        else np.array([42.0, 34.0, 30.0], dtype=np.float32)
    )
    if covered.sum() > 500:
        # Anchor unseen fill to 45th percentile of actual sampled hair colors
        base_col = 0.65 * np.percentile(blended[covered], 45, axis=0).astype(np.float32) + 0.35 * base_col

    uncov = valid_uv & (~covered)
    if uncov.any():
        gy, gx = np.mgrid[0:tex_size, 0:tex_size].astype(np.float32)
        dx = gx - (tex_size * 0.5)
        dy = gy - (tex_size * 0.5)
        ang = np.arctan2(dy, dx)
        rad = np.hypot(dx, dy) / (tex_size * 0.5)
        rng = np.random.default_rng(17)
        # Subtle radial hair strands emanating from crown
        strand_lut = rng.normal(0.0, 6.5, size=(720,)).astype(np.float32)
        strand_lut = cv2.GaussianBlur(strand_lut.reshape(1, -1), (9, 1), 1.8).reshape(-1)
        ang_idx = np.mod(np.rint((ang + np.pi) / (2.0 * np.pi) * 720.0).astype(np.int32), 720)
        strand = strand_lut[ang_idx] * np.clip(rad * 1.4, 0.25, 1.0)
        grain_s = rng.normal(0.0, 3.5, size=(tex_size // 4, tex_size // 4, 3)).astype(np.float32)
        grain = cv2.resize(grain_s, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)
        synth = np.clip(base_col[None, None, :] + strand[:, :, None] + grain, 0.0, 255.0)

        # Feather boundary between observed hair and synthesized back-of-head hair
        dist_cov = cv2.distanceTransform((~covered).astype(np.uint8), cv2.DIST_L2, 3)
        alpha_synth = np.clip(dist_cov / 24.0, 0.0, 1.0).astype(np.float32)
        pf = push_pull_fill(blended, covered)
        blended = pf * (1.0 - alpha_synth[:, :, None]) + synth * alpha_synth[:, :, None]
        final_rgb = push_pull_fill(blended, valid_uv)
    else:
        final_rgb = push_pull_fill(blended, covered)

    return np.clip(final_rgb, 0, 255).astype(np.uint8)


def build_hair_shell(
    *,
    verts: np.ndarray,
    faces: np.ndarray,
    view_names: list[str],
    view_verts: np.ndarray,
    Ks: np.ndarray,
    Rs: np.ndarray,
    ts: np.ndarray,
    images_rgb: list[np.ndarray],
    seg_class_maps: list[np.ndarray | None],
    assets_dir: str | Path,
    hair_color: np.ndarray | None = None,
    moge_depths: dict[str, np.ndarray] | None = None,
    tex_size: int = 1024,
) -> dict[str, Any] | None:
    """Reconstruct a sculpted 3D hair shell mesh + 1024^2 texture from multi-view photos.

    Returns dict with keys {verts, faces, uv, normals, texture_rgb, stats}, or None if
    segmentation masks are absent or the subject has negligible hair.
    """
    valid_seg_views = [i for i, s in enumerate(seg_class_maps) if s is not None]
    if not valid_seg_views:
        return None

    # Check if person actually has visible hair (skip for bald subjects)
    total_hair = 0
    total_skin = 0
    for i in valid_seg_views:
        s = seg_class_maps[i]
        assert s is not None
        total_hair += int((s == 1).sum())
        total_skin += int((s == 3).sum())
    if total_hair < max(400, int(0.08 * max(total_skin, 1))):
        return None

    masks = _load_flame_masks(assets_dir)
    if not masks or "scalp" not in masks:
        return None

    n_flame = len(verts)
    verts_f32 = np.asarray(verts, dtype=np.float32)
    faces_i32 = np.asarray(faces, dtype=np.int32)
    vv_arr = (
        np.asarray(view_verts, dtype=np.float32)
        if view_verts.ndim == 3
        else np.repeat(verts_f32[None, :, :], len(view_names), axis=0)
    )

    # 1. Build eligible upper-head + temple + forehead-border submesh (never touching face core/ears/eyeballs)
    excluded = np.zeros(n_flame, dtype=bool)
    for key in (
        "left_eyeball",
        "right_eyeball",
        "eye_region",
        "nose",
        "lips",
        "left_ear",
        "right_ear",
        "boundary",
    ):
        if key in masks:
            ids = masks[key]
            excluded[ids[(ids >= 0) & (ids < n_flame)]] = True

    in_scalp = np.zeros(n_flame, dtype=bool)
    in_scalp[masks["scalp"]] = True
    in_forehead = np.zeros(n_flame, dtype=bool)
    if "forehead" in masks:
        in_forehead[masks["forehead"]] = True

    # Include scalp + forehead + upper temples / sideburns (above jaw and outside central face)
    v_x, v_y, v_z = verts_f32[:, 0], verts_f32[:, 1], verts_f32[:, 2]
    in_temples = (v_y > -0.045) & (v_z < 0.045) & (~((np.abs(v_x) < 0.052) & (v_y < 0.042) & (v_z > 0.0)))
    eligible = (in_scalp | in_forehead | in_temples) & (~excluded)
    # Trim lower neck below base of skull so hair shell stops cleanly at the nape
    eligible &= v_y > -0.068

    cand_tri_mask = eligible[faces_i32].all(axis=1)
    cand_faces_raw = faces_i32[cand_tri_mask]
    if len(cand_faces_raw) < 50:
        return None

    # Compact to candidate submesh, then 1->4 midpoint subdivide for silky silhouette
    base_v, base_f, [base_vv, base_is_scalp] = _compact_mesh(
        verts_f32, cand_faces_raw, vv_arr, in_scalp.astype(np.float32)
    )
    assert base_vv is not None and base_is_scalp is not None

    sub_v, sub_f, sub_vv, _ = _subdivide_submesh(base_v, base_f, base_vv)
    assert sub_vv is not None

    # Propagate scalp flag onto subdivided vertices
    n_sub = len(sub_v)
    sub_is_scalp = np.zeros(n_sub, dtype=bool)
    sub_is_scalp[: len(base_is_scalp)] = base_is_scalp > 0.5
    # Midpoints on scalp triangles inherit scalp membership
    scalp_tri = sub_is_scalp[sub_f].sum(axis=1) >= 2
    sub_is_scalp[sub_f[scalp_tri]] = True

    # 2. Compute multi-view hair probability on every subdivided vertex
    sub_norms = compute_seam_aware_normals(sub_v, sub_f)
    hair_score = np.zeros(n_sub, dtype=np.float32)
    hair_vis_w = np.zeros(n_sub, dtype=np.float32)

    seg_resized: list[np.ndarray | None] = []
    sil_ok_masks: list[np.ndarray | None] = []
    sil_dist_maps: list[np.ndarray | None] = []
    hair_soft_maps: list[np.ndarray | None] = []

    for i, img_rgb in enumerate(images_rgb):
        img_h, img_w = img_rgb.shape[:2]
        seg = seg_class_maps[i]
        if seg is None:
            seg_resized.append(None)
            sil_ok_masks.append(None)
            sil_dist_maps.append(None)
            hair_soft_maps.append(None)
            continue
        s = seg if seg.shape[:2] == (img_h, img_w) else cv2.resize(
            seg.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST
        )
        seg_resized.append(s)

        hm = (s == 1).astype(np.float32)
        h_soft = cv2.GaussianBlur(hm, (0, 0), sigmaX=max(2.0, min(img_w, img_h) * 0.004))
        hair_soft_maps.append(h_soft)

        # Silhouette foreground: hair (1) + body_skin (2) + face_skin (3), dilated slightly by 2 px
        fg = ((s == 1) | (s == 2) | (s == 3)).astype(np.uint8)
        dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_dil = cv2.dilate(fg, dk)
        sil_ok_masks.append(fg_dil > 0)
        sil_dist_maps.append(cv2.distanceTransform(fg_dil, cv2.DIST_L2, 3))

        # Project subdivided vertices into view i
        depth_m, scale, _, _ = render_depth_buffer(
            vv_arr[i], faces_i32, Ks[i], Rs[i], ts[i], (img_w, img_h), max_side=480
        )
        p_cam = (sub_vv[i] @ Rs[i].T) + ts[i].reshape(1, 3)
        n_cam = sub_norms @ Rs[i].T
        z_cam = p_cam[:, 2]
        in_f = z_cam > 1e-3
        z_safe = np.where(in_f, z_cam, 1.0)
        u = Ks[i][0, 0] * p_cam[:, 0] / z_safe + Ks[i][0, 2]
        v = Ks[i][1, 1] * p_cam[:, 1] / z_safe + Ks[i][1, 2]
        in_b = in_f & (u >= 0) & (u < img_w - 1) & (v >= 0) & (v < img_h - 1)

        vdir = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-8)
        cos_v = np.sum(n_cam * vdir, axis=1)

        dh, dw = depth_m.shape
        ud = np.clip(np.rint(u * scale).astype(np.int32), 0, dw - 1)
        vd = np.clip(np.rint(v * scale).astype(np.int32), 0, dh - 1)
        vis = in_b & (cos_v > 0.05) & (z_cam <= depth_m[vd, ud] + 0.015)

        if vis.any():
            ui = np.clip(np.rint(u[vis]).astype(np.int32), 0, img_w - 1)
            vi = np.clip(np.rint(v[vis]).astype(np.int32), 0, img_h - 1)
            w = np.clip(cos_v[vis], 0.05, 1.0)
            hair_score[vis] += w * h_soft[vi, ui]
            hair_vis_w[vis] += w

    hair_prob = np.where(hair_vis_w > 0.05, hair_score / np.maximum(hair_vis_w, 1e-6), -1.0)

    # Ensure solid back-of-cranium hair cap (no bald splits on unseen rear scalp!)
    avg_sub, _ = _build_adjacency(n_sub, sub_f)
    rear_cranium = sub_is_scalp & (sub_v[:, 2] < -0.030) & (sub_v[:, 1] > -0.055)
    hair_prob = np.where(rear_cranium & (hair_prob < 0.80), 0.88, np.maximum(hair_prob, 0.0))
    for _ in range(5):
        hp_nb = avg_sub @ hair_prob
        hair_prob = np.where(
            rear_cranium,
            np.maximum(0.85, hp_nb),
            np.where(hair_vis_w > 0.15, 0.78 * hair_prob + 0.22 * hp_nb, hp_nb),
        )

    # Keep crisp active hair region (tight threshold prevents hairline creeping onto bare temples!)
    active_v = hair_prob > 0.38
    strong_v = hair_prob > 0.56
    keep_tri = active_v[sub_f].all(axis=1) | (strong_v[sub_f].any(axis=1) & (hair_prob[sub_f].mean(axis=1) > 0.30))
    hair_f_raw = sub_f[keep_tri]
    hair_f_raw = _largest_face_components(n_sub, hair_f_raw, min_faces=40)
    if len(hair_f_raw) < 40:
        return None

    h_base, h_faces, [h_vv_base, h_prob] = _compact_mesh(sub_v, hair_f_raw, sub_vv, hair_prob)
    assert h_vv_base is not None and h_prob is not None
    n_h = len(h_base)

    # 3. Sculpt 3D Hair Volume via 5-View Visual Hull + Optional MoGe-2 Hair Depth
    head_center = np.array(
        [
            float(np.median(verts_f32[:, 0])),
            float(np.mean(verts_f32[masks["scalp"], 1])) - 0.035,
            float(np.mean(verts_f32[masks["scalp"], 2])) + 0.015,
        ],
        dtype=np.float32,
    )
    h_norms = compute_seam_aware_normals(h_base, h_faces)
    radial = h_base - head_center[None, :]
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)
    extrude_dir = 0.58 * h_norms + 0.42 * radial
    extrude_dir /= np.maximum(np.linalg.norm(extrude_dir, axis=1, keepdims=True), 1e-8)

    # Ray-march outward 0..44 mm (23 steps of 2 mm) and intersect all views' foreground silhouettes
    n_steps = 23
    max_thick_m = 0.044
    ds = np.linspace(0.0, max_thick_m, n_steps, dtype=np.float32)

    inside_all = np.ones((n_h, n_steps), dtype=bool)
    in_frame_count = np.zeros((n_h, n_steps), dtype=np.int32)
    hit_hair_count = np.zeros((n_h, n_steps), dtype=np.int32)
    view_constrained = np.zeros(n_h, dtype=np.int32)

    for i in valid_seg_views:
        sil_ok = sil_ok_masks[i]
        seg = seg_resized[i]
        if sil_ok is None or seg is None:
            continue
        img_h, img_w = sil_ok.shape[:2]
        cand = h_vv_base[i][:, None, :] + ds[None, :, None] * extrude_dir[:, None, :]  # (N, K, 3)
        c_cam = np.einsum("nkc,dc->nkd", cand, Rs[i]) + ts[i].reshape(1, 1, 3)
        zc = c_cam[:, :, 2]
        in_f = zc > 1e-3
        z_safe = np.where(in_f, zc, 1.0)
        u = Ks[i][0, 0] * c_cam[:, :, 0] / z_safe + Ks[i][0, 2]
        v = Ks[i][1, 1] * c_cam[:, :, 1] / z_safe + Ks[i][1, 2]
        # Margin 4px from photo border so cropped heads (e.g. top-of-head near frame edge) don't balloon!
        in_b = in_f & (u >= 4.0) & (u < img_w - 5.0) & (v >= 4.0) & (v < img_h - 5.0)

        ui = np.clip(np.rint(u).astype(np.int32), 0, img_w - 1)
        vi = np.clip(np.rint(v).astype(np.int32), 0, img_h - 1)

        ok_px = sil_ok[vi, ui]
        # Carve out any ray step that falls on background/clothes in ANY view!
        inside_all &= (~in_b) | ok_px
        in_frame_count += in_b.astype(np.int32)
        hit_hair_count += (in_b & (seg[vi, ui] == 1)).astype(np.int32)

        # Grazing views (|cos| < 0.72) tightly carve the silhouette when actually inside the photo frame!
        n_cam = extrude_dir @ Rs[i].T
        vdir = -c_cam[:, 0, :] / np.maximum(np.linalg.norm(c_cam[:, 0, :], axis=1, keepdims=True), 1e-8)
        cos_0 = np.sum(n_cam * vdir, axis=1)
        view_constrained += ((np.abs(cos_0) < 0.72) & in_b[:, 0]).astype(np.int32)

    # Find largest contiguous thickness staying inside visual hull AND observed in-frame!
    d_hull = np.zeros(n_h, dtype=np.float32)
    min_obs_views = min(2, len(valid_seg_views))
    for k in range(1, n_steps):
        still_ok = (
            inside_all[:, : k + 1].all(axis=1)
            & (in_frame_count[:, k] >= min_obs_views)
            & ((hit_hair_count[:, k] >= 1) | (h_base[:, 2] < -0.05))
        )
        d_hull = np.where(still_ok, ds[k], d_hull)

    # Prevent out-of-frame cropped-photo spikes: clamp weakly constrained vertices to realistic crown thickness
    has_profile = any(n in ("right90", "left90") for n in view_names)
    base_cap = 0.042 if has_profile else 0.020
    d_hull = np.minimum(d_hull, np.where(view_constrained >= 2, base_cap, min(base_cap, 0.022)))
    # Also clamp outlier spikes relative to local median hair thickness (eliminates horn/wing artifacts!)
    if (d_hull > 0.004).any():
        med_d = float(np.median(d_hull[d_hull > 0.004]))
        d_hull = np.minimum(d_hull, max(med_d * 2.1, 0.026))

    # Fuse calibrated MoGe-2 depth on visible hair interior (prevents visual-hull ballooning!)
    if moge_depths:
        moge_sum = np.zeros(n_h, dtype=np.float32)
        moge_w = np.zeros(n_h, dtype=np.float32)
        for i, vname in enumerate(view_names):
            dm = moge_depths.get(vname)
            seg = seg_resized[i]
            if dm is None or seg is None:
                continue
            img_h, img_w = seg.shape[:2]
            dh, dw = dm.shape[:2]
            p_cam = (h_vv_base[i] @ Rs[i].T) + ts[i].reshape(1, 3)
            n_cam = extrude_dir @ Rs[i].T
            zc = p_cam[:, 2]
            in_f = zc > 1e-3
            z_safe = np.where(in_f, zc, 1.0)
            u = Ks[i][0, 0] * p_cam[:, 0] / z_safe + Ks[i][0, 2]
            v = Ks[i][1, 1] * p_cam[:, 1] / z_safe + Ks[i][1, 2]
            in_b = in_f & (u >= 2) & (u < img_w - 3) & (v >= 2) & (v < img_h - 3)

            vdir = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-8)
            cos_v = np.sum(n_cam * vdir, axis=1)

            ui = np.clip(np.rint(u).astype(np.int32), 0, img_w - 1)
            vi = np.clip(np.rint(v).astype(np.int32), 0, img_h - 1)
            ud = np.clip(np.rint(u * (dw / float(img_w))).astype(np.int32), 0, dw - 1)
            vd = np.clip(np.rint(v * (dh / float(img_h))).astype(np.int32), 0, dh - 1)

            z_moge = dm[vd, ud]
            ok = in_b & (cos_v > 0.35) & (seg[vi, ui] == 1) & np.isfinite(z_moge) & (z_moge > 0.05)
            if ok.any():
                # Ray-surface thickness estimate along extrude_dir
                d_est = (zc[ok] - z_moge[ok]) / np.maximum(cos_v[ok], 0.38)
                valid_d = (d_est > -0.004) & (d_est < max_thick_m)
                idx_ok = np.where(ok)[0][valid_d]
                if len(idx_ok) > 0:
                    w = (cos_v[idx_ok] - 0.30) ** 2
                    d_clamped = np.clip(d_est[valid_d], 0.002, d_hull[idx_ok] + 0.004)
                    moge_sum[idx_ok] += w * d_clamped
                    moge_w[idx_ok] += w

        has_moge = moge_w > 0.05
        if has_moge.any():
            d_moge = moge_sum[has_moge] / moge_w[has_moge]
            # Trust 5-view visual hull more on crown/top (captures exact pompadour/wave silhouette),
            # while letting MoGe-2 refine flatter side/temple hair interior!
            is_crown = h_base[has_moge, 1] > 0.055
            w_mg = np.where(is_crown, 0.22, 0.45)
            d_hull[has_moge] = np.minimum(
                d_hull[has_moge],
                w_mg * d_moge + (1.0 - w_mg) * d_hull[has_moge] + 0.004,
            )

    # Guarantee minimum subtle volume (~5 mm) on definite interior hair so it never z-fights scalp
    d_raw = np.maximum(d_hull, np.where(h_prob > 0.55, 0.005, 0.002)).astype(np.float32)

    # Smooth thickness field with neighbor averaging while respecting silhouette upper bound
    avg_h, adj_h = _build_adjacency(n_h, h_faces)
    hops = _compute_boundary_hops(n_h, h_faces, adj_h)

    d_smooth = d_raw.copy()
    for _ in range(14):
        d_nb = avg_h @ d_smooth
        d_smooth = 0.42 * d_smooth + 0.58 * d_nb
        # Never bulge past the visual hull silhouette!
        d_smooth = np.minimum(d_smooth, d_hull + 0.002)

    # Crisp hairline rise on forehead (preserves pompadour/fringe volume!), smooth tuck at boundary ring
    t = np.clip(hops.astype(np.float32) / 2.2, 0.0, 1.0)
    taper = t * t * (3.0 - 2.0 * t)
    d_final = taper * np.maximum(d_smooth, 0.003) + (1.0 - taper) * (-0.0022)
    prob_taper = np.clip((h_prob - 0.25) / 0.35, 0.0, 1.0)
    d_final = np.where(hops >= 1, np.minimum(d_final, d_final * (0.45 + 0.55 * prob_taper)), -0.0022)

    # Ear clearance: prevent hair cap from clipping awkwardly through exposed ears
    for ear_key in ("left_ear", "right_ear"):
        if ear_key in masks:
            ear_pts = verts_f32[masks[ear_key]]
            # Fast bounding-box prefilter
            emin = ear_pts.min(axis=0) - 0.012
            emax = ear_pts.max(axis=0) + 0.012
            near = (
                (h_base[:, 0] >= emin[0]) & (h_base[:, 0] <= emax[0])
                & (h_base[:, 1] >= emin[1]) & (h_base[:, 1] <= emax[1])
                & (h_base[:, 2] >= emin[2]) & (h_base[:, 2] <= emax[2])
            )
            if near.any():
                near_idx = np.where(near)[0]
                diff = h_base[near_idx, None, :] - ear_pts[None, ::4, :]
                min_dist = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1))
                # Softly tuck right next to ear root (<10 mm)
                ear_t = np.clip((min_dist - 0.003) / 0.010, 0.0, 1.0)
                d_final[near_idx] = np.minimum(
                    d_final[near_idx],
                    ear_t * d_final[near_idx] + (1.0 - ear_t) * (-0.0015),
                )

    # Final 4 Taubin-style smoothing passes on 3D positions (silky hair volume, zero spikes!)
    hair_verts = (h_base + d_final[:, None] * extrude_dir).astype(np.float32)
    hair_vv = (h_vv_base + d_final[None, :, None] * extrude_dir[None, :, :]).astype(np.float32)

    interior = hops >= 1
    for lam_t in (0.45, -0.46, 0.45, -0.46):
        hv_nb = avg_h @ hair_verts
        delta_sm = lam_t * (hv_nb - hair_verts)
        delta_sm[~interior] = 0.0
        hair_verts = (hair_verts + delta_sm).astype(np.float32)
        hair_vv = (hair_vv + delta_sm[None, :, :]).astype(np.float32)

    # 4. Zero-seam crown-centered polar UV & 1024^2 multi-view hair texture bake
    hair_uv = _compute_crown_polar_uv(hair_verts, head_center)
    hair_normals = compute_seam_aware_normals(hair_verts, h_faces)
    hair_tex = _bake_hair_texture(
        hair_verts=hair_verts,
        hair_faces=h_faces,
        hair_uv=hair_uv,
        head_verts_per_view=vv_arr,
        head_faces=faces_i32,
        hair_verts_per_view=hair_vv,
        view_names=view_names,
        images_rgb=images_rgb,
        seg_class_maps=seg_resized,
        Ks=Ks,
        Rs=Rs,
        ts=ts,
        hair_color=hair_color,
        tex_size=tex_size,
    )

    return {
        "verts": hair_verts,
        "faces": h_faces.astype(np.int32),
        "uv": hair_uv,
        "normals": hair_normals,
        "texture_rgb": hair_tex,
        "stats": {
            "num_verts": int(len(hair_verts)),
            "num_faces": int(len(h_faces)),
            "max_thickness_mm": round(float(d_final.max() * 1000.0), 1),
            "median_thickness_mm": round(float(np.median(d_final[interior]) * 1000.0), 1) if interior.any() else 0.0,
        },
    }
