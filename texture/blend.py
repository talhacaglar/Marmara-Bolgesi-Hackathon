"""S9 full multi-view texture blending, color matching, specular suppression, push-pull fill & S11 scalp painting."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .uv_geometry import hair_scalp_mask


def push_pull_fill(rgb: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Hierarchical push-pull hole fill (also generates seamless UV island padding).

    Measured ~0.14 s on CPU for 2048x2048.
    """
    img = rgb.astype(np.float32)
    w = valid_mask.astype(np.float32)
    if w.ndim == 3:
        w = w[:, :, 0]

    # Build pyramid (push)
    img_pyr = [img * w[:, :, None]]
    w_pyr = [w]
    h, wd = img.shape[:2]
    while min(h, wd) > 8:
        prev_img = img_pyr[-1]
        prev_w = w_pyr[-1]
        down_img = cv2.pyrDown(prev_img)
        down_w = cv2.pyrDown(prev_w)
        # Normalize where weight > 0 so valid colors propagate cleanly
        safe_w = np.maximum(down_w, 1e-6)
        has_val = down_w > 1e-5
        norm_img = np.where(has_val[:, :, None], down_img / safe_w[:, :, None], 0.0)
        new_w = has_val.astype(np.float32)
        img_pyr.append(norm_img * new_w[:, :, None])
        w_pyr.append(new_w)
        h, wd = down_img.shape[:2]

    # Coarse base fill with global mean if still any zeros
    coarse_w = w_pyr[-1]
    coarse_img = img_pyr[-1]
    if (coarse_w > 1e-5).any():
        mean_col = coarse_img[coarse_w > 1e-5].mean(axis=0)
    else:
        mean_col = np.array([185.0, 150.0, 130.0], dtype=np.float32)
    cur = np.where(coarse_w[:, :, None] > 1e-5, coarse_img, mean_col[None, None, :])

    # Pull back up
    for level in range(len(img_pyr) - 2, -1, -1):
        target_h, target_w = img_pyr[level].shape[:2]
        up = cv2.pyrUp(cur, dstsize=(target_w, target_h))
        lvl_w = w_pyr[level]
        lvl_img = img_pyr[level]
        alpha = np.clip(lvl_w, 0.0, 1.0)[:, :, None]
        # lvl_img is premultiplied by lvl_w
        cur = lvl_img + (1.0 - alpha) * up

    return np.clip(cur, 0.0, 255.0).astype(np.float32)


def color_match_to_front(
    front_rgb: np.ndarray,
    front_w: np.ndarray,
    side_rgb: np.ndarray,
    side_w: np.ndarray,
    skin_uv_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Match a side view's exposure/white balance to the front view on overlapping skin texels."""
    overlap = (front_w > 0.08) & (side_w > 0.08)
    if skin_uv_mask is not None and (overlap & skin_uv_mask).sum() > 400:
        overlap = overlap & skin_uv_mask

    if overlap.sum() < 200:
        return side_rgb

    # Global per-channel median gain (robust to specular outliers)
    f_vals = np.maximum(front_rgb[overlap], 5.0)
    s_vals = np.maximum(side_rgb[overlap], 5.0)
    gain = np.median(f_vals, axis=0) / np.maximum(np.median(s_vals, axis=0), 5.0)
    gain = np.clip(gain, 0.65, 1.55).astype(np.float32)

    matched = side_rgb * gain[None, None, :]

    # Spatially smooth low-frequency residual correction (Waechter-style soft levelling)
    h, w = front_rgb.shape[:2]
    small_sz = (128, 128)
    f_s = cv2.resize(front_rgb, small_sz, interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(matched, small_sz, interpolation=cv2.INTER_AREA)
    o_s = cv2.resize(overlap.astype(np.float32), small_sz, interpolation=cv2.INTER_AREA)

    diff_s = (f_s - m_s) * o_s[:, :, None]
    diff_blur = cv2.GaussianBlur(diff_s, (0, 0), sigmaX=7.0)
    w_blur = cv2.GaussianBlur(o_s, (0, 0), sigmaX=7.0)
    bias_s = np.where(w_blur[:, :, None] > 0.02, diff_blur / np.maximum(w_blur[:, :, None], 1e-4), 0.0)
    bias_s = np.clip(bias_s, -28.0, 28.0)
    bias_full = cv2.resize(bias_s, (w, h), interpolation=cv2.INTER_LINEAR)

    return np.clip(matched + 0.65 * bias_full, 0.0, 255.0).astype(np.float32)


def suppress_specular_overlaps(
    rgbs: list[np.ndarray],
    weights: list[np.ndarray],
) -> list[np.ndarray]:
    """Suppress only true bright specular glare on overlapping texels (never darken normal skin)."""
    if len(rgbs) < 2:
        return rgbs

    stack = np.stack(rgbs, axis=0)          # (V, H, W, 3)
    w_stack = np.stack(weights, axis=0)     # (V, H, W)
    valid = w_stack > 0.12
    count = valid.sum(axis=0)
    multi = count >= 2
    if not multi.any():
        return rgbs

    # Luminance of each view — use median of valid views on multi-view pixels only (zero All-NaN warnings)
    lum = 0.299 * stack[:, :, :, 0] + 0.587 * stack[:, :, :, 1] + 0.114 * stack[:, :, :, 2]
    ref_lum = np.full(lum.shape[1:], 160.0, dtype=np.float32)
    lum_multi = np.where(valid[:, multi], lum[:, multi], np.nan)
    ref_lum[multi] = np.nanmedian(lum_multi, axis=0).astype(np.float32)

    out = []
    for i in range(len(rgbs)):
        img = rgbs[i].copy()
        excess = np.where(multi & valid[i], lum[i] - ref_lum, 0.0)
        # Only suppress genuine blown-out specular highlights (>210 lum and >28 above median view)
        bright_mask = (lum[i] > 210.0) & (excess > 28.0)
        if bright_mask.any():
            ratio = np.where(bright_mask, (ref_lum + 0.45 * excess) / np.maximum(lum[i], 1.0), 1.0)
            ratio = np.clip(ratio, 0.82, 1.0)
            ratio_smooth = cv2.GaussianBlur(ratio.astype(np.float32), (0, 0), sigmaX=5.0)
            img = np.clip(img * ratio_smooth[:, :, None], 0.0, 255.0)
        out.append(img)
    return out


HAIR_SEAM_THRESHOLDS = (0.08, 0.12, 0.15, 0.25, 0.35, 0.5)


def _low_contrast_hair_seam(
    adj: list[np.ndarray],
    front_idx: int,
    hair: np.ndarray,
    rgbs: list[np.ndarray],
) -> float:
    """P5: pick where the front-only hair area ends so the seam lies on low contrast.

    Each candidate front-weight threshold gives one seam line inside the scalp. Its cost is the mean,
    along that line, of the front/side brightness disagreement plus the front photo's local contrast
    (hair strands, partings). The cheapest line wins; 0.15 if no line has enough texels to judge.
    """
    others = [i for i in range(len(adj)) if i != front_idx]
    if not others:
        return 0.15
    w_oth = np.stack([adj[i] for i in others], 0)
    best_other = np.take(np.array(others), np.argmax(w_oth, 0))
    other_ok = w_oth.max(0) > 0.015

    def lum(x: np.ndarray) -> np.ndarray:
        return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]

    lum_f = lum(rgbs[front_idx].astype(np.float32))
    lum_o = np.zeros_like(lum_f)
    for i in others:
        sel = best_other == i
        lum_o[sel] = lum(rgbs[i].astype(np.float32))[sel]
    gx = cv2.Sobel(lum_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_f, cv2.CV_32F, 0, 1, ksize=3)
    cost = cv2.GaussianBlur(np.abs(lum_f - lum_o) + 0.5 * np.sqrt(gx * gx + gy * gy), (0, 0), 3.0)

    kernel = np.ones((3, 3), np.uint8)
    best_thr, best_cost = 0.15, np.inf
    for thr in HAIR_SEAM_THRESHOLDS:
        region = (hair & (adj[front_idx] > thr)).astype(np.uint8)
        line = (region > 0) & (cv2.erode(region, kernel) == 0) & hair & other_ok
        line &= cv2.erode(hair.astype(np.uint8), kernel) > 0  # not the scalp's own outer edge
        if line.sum() < 200:
            continue
        c = float(cost[line].mean())
        if c < best_cost:
            best_thr, best_cost = thr, c
    return best_thr


def _apply_region_rules(
    view_names: list[str],
    weights: list[np.ndarray],
    region_masks: dict[str, np.ndarray],
    rgbs: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Enforce S9 semantic rules:
      - eyes, eyebrows, lips, front face core & nose: strongly prefer front view (prevents ghosting)
      - left_ear: left views only (left90 preferred > left45)
      - right_ear: right views only (right90 preferred > right45)
    """
    adj = [w.copy() for w in weights]
    front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)

    # Strongly prioritize front view across the entire frontal face (eyes, brows, nose, cheeks, lips,
    # forehead) so oblique views never blur or wash out the person's frontal likeness!
    adj[front_idx] *= 3.8
    front_core = None
    for key in ("face", "forehead", "nose", "eye_region", "lips"):
        if key in region_masks:
            front_core = region_masks[key] if front_core is None else (front_core | region_masks[key])
    if front_core is not None:
        for ear_key in ("left_ear", "right_ear"):
            if ear_key in region_masks:
                front_core = front_core & (~region_masks[ear_key])
        adj[front_idx][front_core] *= 1.6

    # Eyes, eyeballs & lips -> strictly front view wherever front has valid projection
    eye_lips = None
    for key in ("eye_region", "left_eyeball", "right_eyeball", "lips"):
        if key in region_masks:
            eye_lips = region_masks[key] if eye_lips is None else (eye_lips | region_masks[key])
    if eye_lips is not None:
        front_has = eye_lips & (adj[front_idx] > 0.02)
        if front_has.any():
            for i in range(len(adj)):
                if i != front_idx:
                    adj[i][front_has] = 0.0

    # P5: hair-bearing scalp the front photo sees well comes from the front photo alone; mixing
    # views there doubles the hair, since every photo projects the hair volume somewhere else
    hair = hair_scalp_mask(region_masks)
    if hair is not None:
        thr = _low_contrast_hair_seam(adj, front_idx, hair, rgbs) if rgbs is not None else 0.15
        front_strong = hair & (adj[front_idx] > thr)
        if front_strong.any():
            for i in range(len(adj)):
                if i != front_idx:
                    adj[i][front_strong] = 0.0

    # Ears -> same-side views plus the front view for the ear's front-facing rim (P4); the ear mask is
    # dilated slightly so the ear-root border blends inside the ±90° view
    face_mask = region_masks.get("face")
    ek_ear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for side, ear_key in (("left", "left_ear"), ("right", "right_ear")):
        ear_mask = region_masks.get(ear_key)
        if ear_mask is None:
            continue
        ear_dil = cv2.dilate(ear_mask.astype(np.uint8), ek_ear) > 0
        same_90 = [i for i, n in enumerate(view_names) if n == f"{side}90"]
        same_45 = [i for i, n in enumerate(view_names) if n == f"{side}45"]
        allowed = set(same_90 + same_45 + [front_idx])
        for i in range(len(adj)):
            if i not in allowed:
                adj[i][ear_mask] = 0.0
            elif i in same_90:
                adj[i][ear_dil] *= 3.5
        # On cheek/face skin outside the dilated ear, prefer front & ±45° over ±90° so ear borders never ghost
        if face_mask is not None and same_90 and same_45:
            cheek_non_ear = face_mask & (~ear_dil)
            for i90 in same_90:
                adj[i90][cheek_non_ear] *= 0.30

    return adj


def laplacian_multiband_blend(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    levels: int = 5,
) -> np.ndarray:
    """Normalized Burt-Adelson Laplacian pyramid blending with zero boundary darkening."""
    n_views = len(images)
    if n_views == 1:
        return images[0].astype(np.float32)

    # Normalize masks to sum to 1 everywhere (fallback uniform if any pixel had 0 sum)
    m_sum = np.zeros_like(masks[0], dtype=np.float32)
    for m in masks:
        m_sum += m
    has_mask = m_sum > 1e-6
    uniform = 1.0 / float(n_views)
    norm_masks = [
        np.where(has_mask, m / np.maximum(m_sum, 1e-6), uniform).astype(np.float32)
        for m in masks
    ]

    # Build Gaussian pyramids for masks & Laplacian pyramids for images
    g_masks = []
    l_imgs = []
    for i in range(n_views):
        gp_m = [norm_masks[i]]
        gp_i = [images[i].astype(np.float32)]
        for _ in range(levels - 1):
            gp_m.append(cv2.pyrDown(gp_m[-1]))
            gp_i.append(cv2.pyrDown(gp_i[-1]))

        lp_i = [gp_i[-1]]
        for lv in range(levels - 2, -1, -1):
            th, tw = gp_i[lv].shape[:2]
            up = cv2.pyrUp(gp_i[lv + 1], dstsize=(tw, th))
            lp_i.append(gp_i[lv] - up)
        lp_i.reverse()  # index 0 = finest, levels-1 = coarsest

        g_masks.append(gp_m)
        l_imgs.append(lp_i)

    # Blend per pyramid level, re-normalizing mask sum at every level so brightness never drops at seams
    blended_pyr = []
    for lv in range(levels):
        acc = np.zeros_like(l_imgs[0][lv], dtype=np.float32)
        w_lv_sum = np.zeros_like(g_masks[0][lv], dtype=np.float32)
        for i in range(n_views):
            acc += l_imgs[i][lv] * g_masks[i][lv][:, :, None]
            w_lv_sum += g_masks[i][lv]
        acc = acc / np.maximum(w_lv_sum[:, :, None], 1e-5)
        blended_pyr.append(acc)

    # Reconstruct from coarsest to finest
    cur = blended_pyr[-1]
    for lv in range(levels - 2, -1, -1):
        th, tw = blended_pyr[lv].shape[:2]
        cur = cv2.pyrUp(cur, dstsize=(tw, th)) + blended_pyr[lv]

    return np.clip(cur, 0.0, 255.0).astype(np.float32)


def estimate_hair_and_skin_colors(
    images_rgb: list[np.ndarray],
    seg_class_maps: list[np.ndarray | None] | None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Extract median hair color (class 1) and face-skin color (class 3) from selfie_multiclass."""
    hair_samples = []
    skin_samples = []

    if seg_class_maps:
        for img, seg in zip(images_rgb, seg_class_maps):
            if seg is None:
                continue
            h, w = img.shape[:2]
            s = seg
            if s.shape[:2] != (h, w):
                s = cv2.resize(s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            hair_px = img[s == 1]
            if len(hair_px) > 150:
                step = max(1, len(hair_px) // 4000)
                hair_samples.append(hair_px[::step])
            skin_px = img[s == 3]
            if len(skin_px) > 150:
                step = max(1, len(skin_px) // 4000)
                skin_samples.append(skin_px[::step])

    hair_color = None
    if hair_samples:
        all_hair = np.concatenate(hair_samples, axis=0)
        if len(all_hair) > 300:
            # 35th percentile captures rich base hair tone without bright specular glare
            hair_color = np.percentile(all_hair, 35, axis=0).astype(np.float32)

    if skin_samples:
        all_skin = np.concatenate(skin_samples, axis=0)
        skin_color = np.median(all_skin, axis=0).astype(np.float32)
    else:
        skin_color = np.array([195.0, 155.0, 132.0], dtype=np.float32)

    return hair_color, skin_color


def lift_under_chin(
    rgb: np.ndarray,
    valid_uv: np.ndarray,
    region_masks: dict[str, np.ndarray],
    target: float = 0.85,
    max_gain: float = 1.6,
    front_weight: np.ndarray | None = None,
    protect_from: float = 0.2,
    protect_span: float = 0.4,
) -> np.ndarray:
    """P3: brighten the downward-facing chin/neck, which the photos only see in their own shadow.

    A low-frequency luminance gain (never darkening, at most `max_gain`) pulls these texels towards
    `target` × the face skin brightness; being multiplicative and smooth it keeps pores and beard.
    """
    under = region_masks.get("under_chin")
    face = region_masks.get("face")
    if under is None or face is None or not under.any():
        return rgb
    out = rgb.astype(np.float32)
    lum = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    ref = face & valid_uv & ~under
    for k in ("eye_region", "nose", "lips"):
        if k in region_masks:
            ref &= ~region_masks[k]
    if ref.sum() < 500:
        return rgb
    skin_ref = float(np.median(lum[ref]))

    m = valid_uv.astype(np.float32)
    lum_lf = cv2.GaussianBlur(lum * m, (0, 0), 12.0) / np.maximum(cv2.GaussianBlur(m, (0, 0), 12.0), 1e-3)
    gain = np.clip(target * skin_ref / np.maximum(lum_lf, 1.0), 1.0, max_gain)
    w = cv2.GaussianBlur(under.astype(np.float32), (0, 0), 6.0) * m
    if front_weight is not None:
        # Where the front photo sees the chin well its brightness is already right: keep it
        protect = np.clip((cv2.GaussianBlur(front_weight.astype(np.float32), (0, 0), 6.0) - protect_from) / protect_span, 0.0, 1.0)
        w = w * (1.0 - protect)
    g = 1.0 + (gain - 1.0) * w
    return np.clip(out * g[..., None], 0.0, 255.0)


def blend_multiview_texture(
    view_names: list[str],
    sampled_rgbs: list[np.ndarray],
    weights: list[np.ndarray],
    valid_uv: np.ndarray,
    region_masks: dict[str, np.ndarray],
    hair_color: np.ndarray | None = None,
    skin_color: np.ndarray | None = None,
    mode: str = "full",
    pos_map: np.ndarray | None = None,
) -> np.ndarray:
    """Combine projected views into a seamless 2048x2048 RGB uint8 texture (S9 + S11).

    pos_map: optional (H,W,3) 3D position per texel; lets unseen ear texels borrow colour from the
    3D-nearest photographed surface (the ear is its own UV island, so UV-space fill cannot reach it).
    """
    h, w = valid_uv.shape
    front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)

    if mode == "single" or len(sampled_rgbs) == 1:
        cov = valid_uv & (weights[front_idx] > 0.02)
        filled = push_pull_fill(sampled_rgbs[front_idx], cov)
        filled = lift_under_chin(filled, valid_uv, region_masks, front_weight=weights[front_idx])
        return np.clip(filled, 0, 255).astype(np.uint8)

    # 1. Color match side views to front view
    skin_uv = region_masks.get("face")
    matched_rgbs = []
    for i, rgb in enumerate(sampled_rgbs):
        if i == front_idx:
            matched_rgbs.append(rgb)
        else:
            matched_rgbs.append(
                color_match_to_front(
                    sampled_rgbs[front_idx],
                    weights[front_idx],
                    rgb,
                    weights[i],
                    skin_uv_mask=skin_uv,
                )
            )

    # 2. Suppress specular highlights on overlapping texels
    matched_rgbs = suppress_specular_overlaps(matched_rgbs, weights)

    # 3. Apply semantic region rules & select dominant view per texel
    adj_weights = _apply_region_rules(view_names, weights, region_masks, rgbs=matched_rgbs)
    w_stack = np.stack(adj_weights, axis=0)  # (V, H, W)
    max_w = np.max(w_stack, axis=0)
    covered = valid_uv & (max_w > 0.02)

    # Smooth dominant label map to prevent isolated speckle seams
    labels = np.argmax(w_stack, axis=0).astype(np.uint8)
    labels_smooth = cv2.medianBlur(labels, 5)
    # Fallback to true argmax wherever medianBlur picked a view without coverage
    row_idx = np.arange(h)[:, None]
    col_idx = np.arange(w)[None, :]
    smooth_w = w_stack[labels_smooth, row_idx, col_idx]
    labels_clean = np.where(smooth_w > 0.015, labels_smooth, labels)

    # Propagate nearest covered view label into uncovered regions so pyramid masks sum to 1.0
    # everywhere (eliminates black Laplacian pyramid bleed around eyes, ears, and hairline)
    cov_s = cv2.resize(covered.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    lbl_s = cv2.resize(labels_clean, (256, 256), interpolation=cv2.INTER_NEAREST)
    if cov_s.any() and not cov_s.all():
        inds = distance_transform_edt(~cov_s, return_distances=False, return_indices=True)
        lbl_filled_s = lbl_s[inds[0], inds[1]]
        labels_filled = cv2.resize(lbl_filled_s, (w, h), interpolation=cv2.INTER_NEAREST)
        labels_filled = np.where(covered, labels_clean, labels_filled)
    else:
        labels_filled = labels_clean

    # Pre-fill each view with push-pull so pyramid bands never bleed black from UV holes
    prefilled = []
    soft_masks = []
    for i in range(len(matched_rgbs)):
        view_cov = valid_uv & (adj_weights[i] > 0.015)
        if view_cov.any():
            pf = push_pull_fill(matched_rgbs[i], view_cov)
        else:
            pf = np.full((h, w, 3), skin_color if skin_color is not None else [185, 150, 130], dtype=np.float32)
        prefilled.append(pf)

        hard = (labels_filled == i).astype(np.float32)
        soft = cv2.GaussianBlur(hard, (0, 0), sigmaX=5.0)
        soft_masks.append(soft)

    # 4. Multi-band Laplacian blend (normalized at every level, masks sum to 1.0 everywhere)
    blended = laplacian_multiband_blend(prefilled, soft_masks, levels=5)

    # 5. Region priors for uncovered areas: eyeballs (sclera), pure scalp (S11 hair), ears & neck (skin)
    fill_valid = covered.copy()

    # Keep hidden back of eyeballs warm off-white sclera so eyelids never bleed dark
    for eb_key in ("left_eyeball", "right_eyeball"):
        eb_mask = region_masks.get(eb_key)
        if eb_mask is not None:
            eb_cov = eb_mask & covered
            eb_uncov = eb_mask & (~covered)
            if eb_uncov.any():
                if eb_cov.sum() > 40:
                    sclera_col = np.percentile(blended[eb_cov], 80, axis=0).astype(np.float32)
                    sclera_col = np.clip(sclera_col, 160.0, 235.0)
                else:
                    sclera_col = np.array([212.0, 202.0, 196.0], dtype=np.float32)
                blended[eb_uncov] = sclera_col
                fill_valid[eb_uncov] = True

    # S11: Paint uncovered hair-bearing scalp (not forehead/face, neck, ears or the nape below the ears)
    pure_scalp = hair_scalp_mask(region_masks)
    if pure_scalp is not None:
        target_scalp_col = hair_color if hair_color is not None else skin_color
        if target_scalp_col is not None:
            uncovered_scalp = pure_scalp & (~fill_valid)
            if uncovered_scalp.any():
                rng = np.random.default_rng(42)
                noise_small = rng.normal(0.0, 4.5, size=(h // 8, w // 8, 3)).astype(np.float32)
                noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_LINEAR)
                scalp_fill = np.clip(target_scalp_col[None, None, :] + noise, 0.0, 255.0)
                # Feather transition strictly inside pure_scalp so forehead skin is never tinted
                alpha_s = cv2.GaussianBlur(uncovered_scalp.astype(np.float32), (0, 0), sigmaX=10.0)
                alpha_s = np.where(pure_scalp, np.where(uncovered_scalp, 1.0, alpha_s * 0.6), 0.0)
                blended = blended * (1.0 - alpha_s[:, :, None]) + scalp_fill * alpha_s[:, :, None]
                fill_valid[uncovered_scalp] = True

    # Smooth skin continuation for uncovered neck, mesh boundary and the nape below the hair (P1 keeps
    # the nape skin): push_pull_fill extrapolates the photographed neck tone; only texels far (>36 UV px)
    # from any observed texel are seeded with the median observed neck colour, so no flat band or hard edge.
    if skin_color is not None:
        neck_all = None
        for k in ("neck", "boundary"):
            if region_masks.get(k) is not None:
                neck_all = region_masks[k].copy() if neck_all is None else (neck_all | region_masks[k])
        if "scalp" in region_masks and pure_scalp is not None:
            nape = region_masks["scalp"] & ~pure_scalp
            for keep_k in ("face", "forehead", "left_ear", "right_ear"):
                if keep_k in region_masks:
                    nape &= ~region_masks[keep_k]
            neck_all = nape if neck_all is None else (neck_all | nape)
        if neck_all is not None:
            uncovered_neck = neck_all & (~fill_valid)
            if uncovered_neck.any():
                cov_neck = neck_all & fill_valid
                # Seed tone from the photographed strip bordering the hole (not the whole neck), so the
                # far fill meets the adjacent photo tone instead of forming a lighter band
                ring = cov_neck & (cv2.distanceTransform((~uncovered_neck).astype(np.uint8), cv2.DIST_L2, 3) < 40.0)
                if ring.sum() > 200:
                    cov_neck = ring
                if cov_neck.sum() > 200:
                    neck_col = np.median(blended[cov_neck], axis=0).astype(np.float32)
                else:
                    neck_col = np.clip(skin_color * 0.90, 0.0, 255.0).astype(np.float32)
                dist_from_cov = cv2.distanceTransform((~fill_valid).astype(np.uint8), cv2.DIST_L2, 3)
                far_neck = uncovered_neck & (dist_from_cov > 36.0)
                if far_neck.any():
                    blended[far_neck] = neck_col
                    fill_valid[far_neck] = True

        # P4: fill uncovered ears with the tone of that ear's own photographed skin
        for ear_key in ("left_ear", "right_ear"):
            rm = region_masks.get(ear_key)
            if rm is None:
                continue
            uncov = rm & (~fill_valid)
            if uncov.any():
                seen = rm & covered
                fill_col = (
                    np.median(blended[seen], axis=0).astype(np.float32)
                    if seen.sum() > 300
                    else np.clip(skin_color * 0.93, 0.0, 255.0)
                )
                col = np.broadcast_to(fill_col, (int(uncov.sum()), 3)).astype(np.float32)
                if pos_map is not None:
                    # Unseen ear-root texels under the hair take the hair, rim texels the ear skin: colour
                    # of the 3D-nearest photographed texels within 4 mm, fading to the ear tone by 10 mm
                    p_unc = pos_map[uncov].astype(np.float32)
                    near = fill_valid & valid_uv & ~rm
                    near &= np.linalg.norm(pos_map - p_unc.mean(axis=0), axis=2) < 0.07
                    if near.sum() > 50:
                        d, j = cKDTree(pos_map[near].astype(np.float32)).query(p_unc, k=6)
                        nb = blended[near][j].mean(axis=1)
                        a = np.clip((0.010 - d.mean(axis=1)) / 0.006, 0.0, 1.0)[:, None]
                        col = a * nb + (1.0 - a) * col
                blended[uncov] = col
                fill_valid[uncov] = True

    # 6. Final push-pull fill + automatic UV island padding (bleeds 16+ px outside islands)
    final_rgb = push_pull_fill(blended, fill_valid)
    # P3: lift the photographed shadow on the downward-facing chin and neck
    final_rgb = lift_under_chin(final_rgb, valid_uv, region_masks, front_weight=weights[front_idx])
    return np.clip(final_rgb, 0, 255).astype(np.uint8)
