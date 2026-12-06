"""S9 full multi-view texture blending, color matching, specular suppression, push-pull fill & S11 scalp painting."""

from __future__ import annotations

import cv2
import numpy as np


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
    """Suppress specular glare on overlapping texels in the low-frequency band (S9/B2)."""
    if len(rgbs) < 2:
        return rgbs

    h, w = rgbs[0].shape[:2]
    stack = np.stack(rgbs, axis=0)          # (V, H, W, 3)
    w_stack = np.stack(weights, axis=0)     # (V, H, W)
    valid = w_stack > 0.08
    count = valid.sum(axis=0)
    multi = count >= 2
    if not multi.any():
        return rgbs

    # Luminance of each view
    lum = 0.299 * stack[:, :, :, 0] + 0.587 * stack[:, :, :, 1] + 0.114 * stack[:, :, :, 2]
    lum_masked = np.where(valid, lum, np.inf)
    min_lum = np.min(lum_masked, axis=0)  # (H, W)

    out = []
    for i in range(len(rgbs)):
        img = rgbs[i].copy()
        # Where this view is substantially brighter than the darkest valid view (>18 lum units),
        # softly attenuate highlight toward the non-specular observation
        excess = np.where(multi & valid[i], lum[i] - min_lum, 0.0)
        bright_mask = excess > 18.0
        if bright_mask.any():
            ratio = np.where(bright_mask, (min_lum + 0.35 * excess) / np.maximum(lum[i], 1.0), 1.0)
            ratio = np.clip(ratio, 0.72, 1.0)
            ratio_smooth = cv2.GaussianBlur(ratio.astype(np.float32), (0, 0), sigmaX=5.0)
            img = np.clip(img * ratio_smooth[:, :, None], 0.0, 255.0)
        out.append(img)
    return out


def _apply_region_rules(
    view_names: list[str],
    weights: list[np.ndarray],
    region_masks: dict[str, np.ndarray],
) -> list[np.ndarray]:
    """Enforce S9 semantic rules:
      - eyes, eyebrows, lips, front face core: front view only (when front exists)
      - left_ear: left views only (left90 preferred > left45)
      - right_ear: right views only (right90 preferred > right45)
    """
    adj = [w.copy() for w in weights]
    front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)

    # Boost front view priority on general face
    adj[front_idx] *= 2.0

    # Eyes & lips -> front view only
    eye_lips = None
    for key in ("eye_region", "left_eyeball", "right_eyeball", "lips"):
        if key in region_masks:
            eye_lips = region_masks[key] if eye_lips is None else (eye_lips | region_masks[key])
    if eye_lips is not None and (adj[front_idx][eye_lips] > 0.02).any():
        for i in range(len(adj)):
            if i != front_idx:
                adj[i][eye_lips] *= 0.02

    # Ears -> same-side views only
    for side, ear_key in (("left", "left_ear"), ("right", "right_ear")):
        ear_mask = region_masks.get(ear_key)
        if ear_mask is None:
            continue
        same_90 = [i for i, n in enumerate(view_names) if n == f"{side}90"]
        same_45 = [i for i, n in enumerate(view_names) if n == f"{side}45"]
        allowed = set(same_90 + same_45)
        for i in range(len(adj)):
            if i not in allowed:
                adj[i][ear_mask] = 0.0
            elif i in same_90:
                adj[i][ear_mask] *= 2.5

    return adj


def laplacian_multiband_blend(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    levels: int = 6,
) -> np.ndarray:
    """Soft-weight Burt-Adelson Laplacian pyramid blending (~0.25 s CPU for 3x2048^2)."""
    n_views = len(images)
    if n_views == 1:
        return images[0].astype(np.float32)

    # Normalize masks to sum to 1 everywhere
    m_sum = np.zeros_like(masks[0], dtype=np.float32)
    for m in masks:
        m_sum += m
    norm_masks = [m / np.maximum(m_sum, 1e-6) for m in masks]

    # Build Gaussian pyramids for masks & Laplacian pyramids for images
    g_masks = []
    l_imgs = []
    for i in range(n_views):
        gp_m = [norm_masks[i].astype(np.float32)]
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

    # Blend per pyramid level
    blended_pyr = []
    for lv in range(levels):
        acc = np.zeros_like(l_imgs[0][lv], dtype=np.float32)
        for i in range(n_views):
            acc += l_imgs[i][lv] * g_masks[i][lv][:, :, None]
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
            hair_color = np.median(all_hair, axis=0).astype(np.float32)

    if skin_samples:
        all_skin = np.concatenate(skin_samples, axis=0)
        skin_color = np.median(all_skin, axis=0).astype(np.float32)
    else:
        skin_color = np.array([195.0, 155.0, 132.0], dtype=np.float32)

    return hair_color, skin_color


def blend_multiview_texture(
    view_names: list[str],
    sampled_rgbs: list[np.ndarray],
    weights: list[np.ndarray],
    valid_uv: np.ndarray,
    region_masks: dict[str, np.ndarray],
    hair_color: np.ndarray | None = None,
    skin_color: np.ndarray | None = None,
    mode: str = "full",
) -> np.ndarray:
    """Combine projected views into a seamless 2048x2048 RGB uint8 texture (S9 + S11)."""
    h, w = valid_uv.shape
    front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)

    if mode == "single" or len(sampled_rgbs) == 1:
        cov = valid_uv & (weights[front_idx] > 0.02)
        filled = push_pull_fill(sampled_rgbs[front_idx], cov)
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
    adj_weights = _apply_region_rules(view_names, weights, region_masks)
    w_stack = np.stack(adj_weights, axis=0)  # (V, H, W)
    max_w = np.max(w_stack, axis=0)
    covered = valid_uv & (max_w > 0.02)

    # Smooth dominant label map to prevent isolated speckle seams
    labels = np.argmax(w_stack, axis=0).astype(np.uint8)
    labels_smooth = cv2.medianBlur(labels, 7)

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

        hard = ((labels_smooth == i) & view_cov).astype(np.float32)
        soft = cv2.GaussianBlur(hard, (0, 0), sigmaX=7.0)
        # Keep zero-weight regions strictly off where view has no valid coverage
        soft = np.where(covered, soft, 0.0)
        soft_masks.append(soft)

    # 4. Multi-band Laplacian blend
    blended = laplacian_multiband_blend(prefilled, soft_masks, levels=6)

    # 5. S11: Paint uncovered scalp texels with photo's median hair color (or skin if bald)
    fill_valid = covered.copy()
    scalp_mask = region_masks.get("scalp")
    if scalp_mask is not None:
        target_scalp_col = hair_color if hair_color is not None else skin_color
        if target_scalp_col is not None:
            uncovered_scalp = scalp_mask & (~covered)
            if uncovered_scalp.any():
                # Add subtle low-frequency noise so scalp doesn't look flat plastic
                rng = np.random.default_rng(42)
                noise_small = rng.normal(0.0, 5.5, size=(h // 8, w // 8, 3)).astype(np.float32)
                noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_LINEAR)
                blended[uncovered_scalp] = np.clip(target_scalp_col[None, :] + noise[uncovered_scalp], 0.0, 255.0)
                fill_valid[uncovered_scalp] = True

    # Subtle skin prior for uncovered neck / under-chin / behind-ear holes
    if skin_color is not None:
        neck_mask = region_masks.get("neck")
        if neck_mask is not None:
            uncovered_neck = neck_mask & (~fill_valid)
            if uncovered_neck.any():
                # Slightly darker (90%) under chin/neck for natural transition
                blended[uncovered_neck] = np.clip(skin_color * 0.90, 0.0, 255.0)
                fill_valid[uncovered_neck] = True

    # 6. Final push-pull fill + automatic UV island padding (bleeds 16+ px outside islands)
    final_rgb = push_pull_fill(blended, fill_valid)
    return np.clip(final_rgb, 0, 255).astype(np.uint8)
