"""S9 full multi-view texture blending, color matching, specular suppression, push-pull fill & S11 scalp painting."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def _uv_texel_vertex_map(
    valid_uv: np.ndarray, uv_layout, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Texels inside UV islands -> (ys, xs, FLAME vertex ids (M,3), barycentrics (M,3), n_vertices).

    FLAME vertex ids are welded across UV seams, so anything aggregated on them is seam-consistent.
    `stride` > 1 keeps every stride-th texel in both axes (enough for per-vertex averages).
    """
    tri = uv_layout.tri_id
    sel = valid_uv & (tri >= 0)
    if stride > 1:
        grid = np.zeros_like(sel)
        grid[::stride, ::stride] = True
        sel = sel & grid
    ys, xs = np.nonzero(sel)
    t = tri[ys, xs]
    vids = uv_layout.flame_id[uv_layout.ft[t]].astype(np.int64)
    bary = uv_layout.bary[ys, xs].astype(np.float64)
    return ys, xs, vids, bary, int(uv_layout.flame_id.max()) + 1


def _vertex_adjacency(vids_faces: np.ndarray, n_v: int) -> sparse.csr_matrix:
    e = np.concatenate([vids_faces[:, [0, 1]], vids_faces[:, [1, 2]], vids_faces[:, [2, 0]]], axis=0)
    a = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_v, n_v)).tocsr()
    a = ((a + a.T) > 0).astype(np.float64)
    return a.tocsr()


def _mesh_view_scores(adj_weights: list[np.ndarray], valid_uv: np.ndarray, uv_layout) -> np.ndarray:
    """Per-texel view scores averaged on the 3D mesh instead of in UV space.

    Dominant-view labels picked per texel flip at UV seams (the two sides of a seam lie far apart in
    the atlas), so a seam can show view A on one side and a slightly misregistered view B on the
    other: a hard-edged light/dark patch. Averaging each view's weight on FLAME vertices (shared by
    both sides of a seam), smoothing over the 1-ring, then interpolating back gives labels that
    agree across seams.
    """
    ys, xs, vids, bary, n_v = _uv_texel_vertex_map(valid_uv, uv_layout)
    vscores = _vertex_view_scores(adj_weights, valid_uv, uv_layout)
    scores = np.zeros((len(adj_weights),) + valid_uv.shape, dtype=np.float32)
    for i, vs in enumerate(vscores):
        scores[i, ys, xs] = (bary * vs[vids]).sum(axis=1)
    return scores


def _vertex_view_scores(adj_weights: list[np.ndarray], valid_uv: np.ndarray, uv_layout) -> list[np.ndarray]:
    """Per-FLAME-vertex mean of each view's (region-adjusted) weight, smoothed over the 1-ring."""
    ys, xs, vids, bary, n_v = _uv_texel_vertex_map(valid_uv, uv_layout, stride=4)
    adj = _vertex_adjacency(uv_layout.flame_id[uv_layout.ft].astype(np.int64), n_v)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    cnt = np.zeros(n_v)
    for k in range(3):
        cnt += np.bincount(vids[:, k], weights=bary[:, k], minlength=n_v)
    out = []
    for w in adj_weights:
        wv = w[ys, xs].astype(np.float64)
        acc = np.zeros(n_v)
        for k in range(3):
            acc += np.bincount(vids[:, k], weights=bary[:, k] * wv, minlength=n_v)
        vs = acc / np.maximum(cnt, 1e-6)
        for _ in range(2):
            vs = (vs + adj @ vs) / (1.0 + deg)
        out.append(vs)
    return out


def _prefer_darker_in_zone(
    view_rgbs: list[np.ndarray],
    adj_weights: list[np.ndarray],
    valid_uv: np.ndarray,
    uv_layout,
    zone: np.ndarray,
) -> list[np.ndarray]:
    """Side of the jaw / cheek: where photos disagree in tone, favour the darker one.

    The profile and ±45° photos are registered on different cues and can be a couple of cm apart
    at the jaw angle; one then puts the beard where the other puts neck or ear skin, and whichever
    shows skin leaves a bald gap. Within the beard zone a photo's weight is scaled down by how much
    lighter its local (per-vertex) mean is than the darkest photo seeing the same spot.
    """
    sy, sx, svids, sbary, n_v = _uv_texel_vertex_map(valid_uv, uv_layout, stride=4)
    adj = _vertex_adjacency(uv_layout.flame_id[uv_layout.ft].astype(np.int64), n_v)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    lum_coef = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    lums = []
    for i in range(len(view_rgbs)):
        cov = adj_weights[i][sy, sx] > 0.015
        lv = view_rgbs[i][sy, sx].astype(np.float64) @ lum_coef
        ws = np.zeros(n_v)
        acc = np.zeros(n_v)
        for k in range(3):
            ws += np.bincount(svids[cov, k], weights=sbary[cov, k], minlength=n_v)
            acc += np.bincount(svids[cov, k], weights=sbary[cov, k] * lv[cov], minlength=n_v)
        lums.append(np.where(ws > 0.05, acc / np.maximum(ws, 1e-6), np.inf))
    lums = np.stack(lums)
    l_min = lums.min(axis=0)
    zy, zx = np.nonzero(zone > 0.0)
    if len(zy) == 0:
        return adj_weights
    t = uv_layout.tri_id[zy, zx]
    zvids = uv_layout.flame_id[uv_layout.ft[t]].astype(np.int64)
    zbary = uv_layout.bary[zy, zx].astype(np.float64)
    zw = zone[zy, zx].astype(np.float64)
    out = [w.copy() for w in adj_weights]
    for i in range(len(view_rgbs)):
        excess = np.where(np.isfinite(lums[i]) & np.isfinite(l_min), np.maximum(lums[i] - l_min, 0.0), 0.0)
        for _ in range(2):
            excess = (excess + adj @ excess) / (1.0 + deg)
        fac_v = np.exp(-excess / 12.0)
        fac_t = (zbary * fac_v[zvids]).sum(axis=1)
        out[i][zy, zx] = (out[i][zy, zx] * (1.0 - zw + zw * fac_t)).astype(out[i].dtype)
    return out


def _harmonic_complete(vals: np.ndarray, defined: np.ndarray, adj: sparse.csr_matrix, default_col) -> np.ndarray:
    """Solve undefined vertex values as a smooth membrane (graph Laplacian) from the defined ones."""
    out = vals.copy()
    unk = np.where(~defined)[0]
    if len(unk) == 0:
        return out
    if not defined.any():
        out[:] = np.asarray(default_col, dtype=np.float64)[None, :]
        return out
    deg = np.asarray(adj.sum(axis=1)).ravel()
    eps = 1e-4
    a_uu = adj[unk][:, unk]
    a_uk = adj[unk][:, np.where(defined)[0]]
    lhs = (sparse.diags(deg[unk] + eps) - a_uu).tocsc()
    rhs = a_uk @ vals[defined] + eps * np.asarray(default_col, dtype=np.float64)[None, :]
    out[unk] = spsolve(lhs, rhs).reshape(len(unk), 3)
    return out


def _skin_grain(
    detail: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    seen_w: np.ndarray,
    valid_uv: np.ndarray,
    uv_layout,
    patch: int = 96,
    gain: float = 0.6,
) -> np.ndarray | None:
    """Luminance skin grain for skin texels no photo sees (neck under the collar, behind the jaw).

    The membrane fill there is one smooth tone and reads as plastic next to photographed skin.
    The cleanest fully photographed forehead patch (lowest detail variance, so no hair, brow or
    wrinkle) is mirror-tiled seamlessly over the atlas and faded in where photo detail fades out.
    Returns a per-texel luminance offset aligned with (ys, xs), or None.
    """
    rm = getattr(uv_layout, "region_masks", None) or {}
    src_m = rm.get("forehead")
    if src_m is None:
        return None
    skin = np.zeros(valid_uv.shape, dtype=bool)
    for k in ("neck", "boundary", "submental", "face"):
        if k in rm:
            skin |= rm[k]
    for k in ("lips", "nose", "eye_region", "left_eyeball", "right_eyeball", "left_ear", "right_ear"):
        if k in rm:
            skin &= ~rm[k]
    h, w = valid_uv.shape
    lum = np.zeros((h, w), dtype=np.float32)
    lum[ys, xs] = detail @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    full = np.zeros((h, w), dtype=bool)
    full[ys, xs] = seen_w > 0.99
    ok = (src_m & full).astype(np.float32)
    # windows lying completely inside the photographed forehead
    inside = cv2.boxFilter(ok, -1, (patch, patch), normalize=True, borderType=cv2.BORDER_CONSTANT) > 0.999
    if not inside.any():
        return None
    m1 = cv2.boxFilter(lum, -1, (patch, patch), normalize=True, borderType=cv2.BORDER_CONSTANT)
    m2 = cv2.boxFilter(lum * lum, -1, (patch, patch), normalize=True, borderType=cv2.BORDER_CONSTANT)
    var = np.where(inside, m2 - m1 * m1, np.inf)
    cy, cx = np.unravel_index(int(np.argmin(var)), var.shape)
    if not np.isfinite(var[cy, cx]) or var[cy, cx] < 0.25:
        return None
    p = lum[cy - patch // 2 : cy - patch // 2 + patch, cx - patch // 2 : cx - patch // 2 + patch]
    p = p - p.mean()
    tile = np.block([[p, p[:, ::-1]], [p[::-1, :], p[::-1, ::-1]]])
    reps = (h // tile.shape[0] + 1, w // tile.shape[1] + 1)
    big = np.tile(tile, reps)[:h, :w]
    unseen = (1.0 - seen_w) * skin[ys, xs]
    if not unseen.any():
        return None
    return (gain * unseen * big[ys, xs]).astype(np.float32)


def _mesh_tone_composite(
    view_rgbs: list[np.ndarray],
    adj_weights: list[np.ndarray],
    soft_masks: list[np.ndarray],
    valid_uv: np.ndarray,
    uv_layout,
    default_col: np.ndarray | None,
    fallback_weights: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Texture = smooth tone base defined on the 3D mesh + fine detail from the chosen photo(s).

    Each photo has its own exposure and a few px of misregistration, so wherever the texture
    switches from one photo to another (label borders, UV seams, hole edges) the tone jumps.
    Here every FLAME vertex gets one consensus tone (weighted mean of what each photo shows
    around it, best views dominating); every photo is then re-based onto that tone and only its
    detail (sample minus its own local mean) is kept. Low-frequency colour is therefore
    continuous everywhere on the head; unseen texels get the membrane-filled tone.

    `fallback_weights` (loose per-view visibility, see project_view_to_uv `relaxed_out`) cover
    texels no photo sees well enough for the main weights, typically under the chin: there the
    tone and the detail come from those grazing-but-real photo pixels (beard) instead of a flat
    membrane colour.
    """
    n_views = len(view_rgbs)
    # Per-vertex statistics from every 4th texel (plenty for vertex means, ~16x faster)
    sy, sx, svids, sbary, n_v = _uv_texel_vertex_map(valid_uv, uv_layout, stride=4)
    adj = _vertex_adjacency(uv_layout.flame_id[uv_layout.ft].astype(np.int64), n_v)
    scores = _vertex_view_scores(adj_weights, valid_uv, uv_layout)

    def _vertex_means(cov: np.ndarray, col: np.ndarray, wts: np.ndarray | None = None):
        ws = np.zeros(n_v)
        acc = np.zeros((n_v, 3))
        sw = np.zeros(n_v)
        for k in range(3):
            bk = sbary[cov, k]
            vk = svids[cov, k]
            ws += np.bincount(vk, weights=bk, minlength=n_v)
            if wts is not None:
                sw += np.bincount(vk, weights=bk * wts[cov], minlength=n_v)
            for c in range(3):
                acc[:, c] += np.bincount(vk, weights=bk * col[cov, c], minlength=n_v)
        d = ws > 0.05
        m = np.zeros((n_v, 3))
        m[d] = acc[d] / ws[d, None]
        return m, d, np.where(d, sw / np.maximum(ws, 1e-6), 0.0)

    means, defined = [], []
    for i in range(n_views):
        cov = adj_weights[i][sy, sx] > 0.015
        m, d, _ = _vertex_means(cov, view_rgbs[i][sy, sx].astype(np.float64))
        means.append(m)
        defined.append(d)

    # Loose-visibility statistics (only used where no view passes the main weights)
    fb = fallback_weights if fallback_weights is not None and len(fallback_weights) == n_views else None
    fb_means, fb_def, fb_score = [], [], []
    if fb is not None:
        for i in range(n_views):
            wr = fb[i][sy, sx].astype(np.float64)
            m, d, sc = _vertex_means(wr > 0.02, view_rgbs[i][sy, sx].astype(np.float64), wr)
            fb_means.append(m)
            fb_def.append(d)
            fb_score.append(sc)

    # Consensus tone per vertex: best-seeing views dominate (squared smoothed weights)
    wvs = [np.where(defined[i], scores[i] ** 2, 0.0) for i in range(n_views)]
    num = np.zeros((n_v, 3))
    den = np.zeros(n_v)
    for i in range(n_views):
        num += wvs[i][:, None] * means[i]
        den += wvs[i]
    t_def = den > 1e-10
    tone = np.zeros((n_v, 3))
    tone[t_def] = num[t_def] / den[t_def, None]

    # Exposure levelling on the mesh: where a photo overlaps others, measure how far its local mean
    # sits from the consensus; carry that offset smoothly into the parts only this photo sees. A
    # region lit differently in one photo (e.g. the neck under the ear in a profile shot) then
    # joins its neighbours' tone instead of standing out as a pale island; the photo's own
    # contrast inside the region is kept.
    lev_means = []
    for i in range(n_views):
        share = np.where(den > 1e-10, wvs[i] / np.maximum(den, 1e-10), 0.0)
        single = defined[i] & (share > 0.9)
        known = defined[i] & ~single
        if not single.any() or known.sum() < 10:
            lev_means.append(means[i])
            continue
        off = np.zeros((n_v, 3))
        off[known] = tone[known] - means[i][known]
        off = _harmonic_complete(off, known, adj, np.zeros(3))
        # Only ever pull a photo darker: where views disagree because of misregistration (one shows
        # beard, another skin) the "offset" is content, not exposure, and lifting it would wash the
        # beard out. Pale islands are what must go; darker ones stay as photographed.
        off_l = off @ np.array([0.299, 0.587, 0.114])
        off *= np.where(off_l > 0.0, 0.0, 1.0)[:, None]
        lm = means[i].copy()
        lm[single] = means[i][single] + off[single]
        lev_means.append(lm)
    num = np.zeros((n_v, 3))
    for i in range(n_views):
        num += wvs[i][:, None] * lev_means[i]
    tone[t_def] = num[t_def] / den[t_def, None]
    if fb is not None:
        # Vertices no view sees well: take the tone the grazing views actually show there
        num_r = np.zeros((n_v, 3))
        den_r = np.zeros(n_v)
        for i in range(n_views):
            wv = np.where(fb_def[i], fb_score[i] ** 4, 0.0)
            num_r += wv[:, None] * fb_means[i]
            den_r += wv
        r_def = (~t_def) & (den_r > 1e-12)
        tone[r_def] = num_r[r_def] / den_r[r_def, None]
        t_def = t_def | r_def
    if default_col is None:
        default_col = tone[t_def].mean(axis=0) if t_def.any() else np.array([185.0, 150.0, 130.0])
    tone = _harmonic_complete(tone, t_def, adj, default_col)

    ys, xs, vids, bary, _ = _uv_texel_vertex_map(valid_uv, uv_layout)
    bary = bary.astype(np.float32)
    tone32 = tone.astype(np.float32)
    tone_t = np.einsum("mk,mkc->mc", bary, tone32[vids])
    detail = np.zeros((len(ys), 3), dtype=np.float32)
    a_sum = np.zeros(len(ys), dtype=np.float32)
    for i in range(n_views):
        a = soft_masks[i][ys, xs].astype(np.float32) * (adj_weights[i][ys, xs] > 0.015)
        idx = np.nonzero(a > 0)[0]
        if len(idx) == 0:
            continue
        m_i = np.where(defined[i][:, None], means[i], tone).astype(np.float32)  # undefined -> no offset
        mean_t = np.einsum("mk,mkc->mc", bary[idx], m_i[vids[idx]])
        detail[idx] += a[idx, None] * (view_rgbs[i][ys[idx], xs[idx]].astype(np.float32) - mean_t)
        a_sum[idx] += a[idx]
    has = a_sum > 1e-4
    detail[has] /= a_sum[has, None]
    detail[~has] = 0.0

    # Where the main weights are thin or absent, take the detail from the loose-visibility samples
    # (strongest view dominating) and cross-fade into it, so e.g. the under-chin keeps real beard
    if fb is not None:
        alpha = np.clip(a_sum / 0.6, 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        need = np.nonzero(alpha < 0.999)[0]
        d_fb = np.zeros((len(need), 3), dtype=np.float32)
        r_sum = np.zeros(len(need), dtype=np.float32)
        r_raw = np.zeros(len(need), dtype=np.float32)
        for i in range(n_views):
            r = fb[i][ys[need], xs[need]].astype(np.float32)
            sel = np.nonzero(r > 0.02)[0]
            if len(sel) == 0:
                continue
            r_raw[sel] += r[sel]
            r4 = r[sel] ** 4
            gi = need[sel]
            m_r = np.where(fb_def[i][:, None], fb_means[i], tone).astype(np.float32)
            mean_t = np.einsum("mk,mkc->mc", bary[gi], m_r[vids[gi]])
            d_fb[sel] += r4[:, None] * (view_rgbs[i][ys[gi], xs[gi]].astype(np.float32) - mean_t)
            r_sum[sel] += r4
        ok = r_sum > 1e-12
        d_fb[ok] /= r_sum[ok, None]
        a_n = alpha[need][:, None]
        # thin loose coverage (edge of what any photo sees, e.g. behind the jaw angle): let the
        # strokes thin out instead of ending on a straight cut
        conf = np.clip(r_raw / 0.25, 0.0, 1.0)
        d_fb *= (conf * conf * (3.0 - 2.0 * conf))[:, None]
        detail[need[ok]] = a_n[ok] * detail[need[ok]] + (1.0 - a_n[ok]) * d_fb[ok]
        has = has.copy()
        has[need[ok]] = True

    # Fade detail out over a few texels towards unseen holes so hair strokes do not stop on a hard
    # edge (normalised by island coverage so UV island borders themselves never fade)
    seen = np.zeros(valid_uv.shape, dtype=np.float32)
    seen[ys[has], xs[has]] = 1.0
    isl = valid_uv.astype(np.float32)
    ratio = cv2.GaussianBlur(seen, (0, 0), sigmaX=10.0) / np.maximum(cv2.GaussianBlur(isl, (0, 0), sigmaX=10.0), 1e-4)
    fade = np.clip((ratio[ys, xs] - 0.5) / 0.45, 0.0, 1.0)
    fade_s = fade * fade * (3.0 - 2.0 * fade)
    detail *= fade_s[:, None]
    grain = _skin_grain(detail, ys, xs, fade_s, valid_uv, uv_layout)
    if grain is not None:
        detail += grain[:, None] * (tone_t / np.maximum(tone_t.mean(axis=1, keepdims=True), 1.0))

    out = np.zeros(valid_uv.shape + (3,), dtype=np.float32)
    out[ys, xs] = np.clip(tone_t + detail, 0.0, 255.0).astype(np.float32)
    return out


def _mesh_harmonic_fill(
    rgb: np.ndarray,
    known: np.ndarray,
    valid_uv: np.ndarray,
    uv_layout,
    default_col: np.ndarray | None,
) -> np.ndarray:
    """Fill unknown texels with colours diffused over the 3D mesh (harmonic, seam-aware).

    UV push-pull pulls colour from whatever island happens to lie next to a hole in the atlas
    (often lit neck or cheek skin from a different part of the head), which paints light patches
    under the jaw. Here each FLAME vertex takes the average of its observed texels, unobserved
    vertices are solved as a smooth membrane from their observed neighbours, and holes get the
    barycentric interpolation of those vertex colours, so they continue the surrounding tone.
    """
    ys, xs, vids, bary, n_v = _uv_texel_vertex_map(valid_uv, uv_layout)
    kn = known[ys, xs]
    col = rgb[ys, xs].astype(np.float64)
    acc = np.zeros((n_v, 3))
    wsum = np.zeros(n_v)
    for k in range(3):
        wk = bary[kn, k]
        wsum += np.bincount(vids[kn, k], weights=wk, minlength=n_v)
        for c in range(3):
            acc[:, c] += np.bincount(vids[kn, k], weights=wk * col[kn, c], minlength=n_v)
    v_known = wsum > 2.0
    vcol = np.zeros((n_v, 3))
    vcol[v_known] = acc[v_known] / wsum[v_known, None]
    if default_col is None:
        default_col = vcol[v_known].mean(axis=0) if v_known.any() else np.array([185.0, 150.0, 130.0])

    unk = np.where(~v_known)[0]
    if len(unk) > 0:
        adj = _vertex_adjacency(uv_layout.flame_id[uv_layout.ft].astype(np.int64), n_v)
        deg = np.asarray(adj.sum(axis=1)).ravel()
        eps = 1e-4  # pulls vertices cut off from any observation to default_col, keeps system SPD
        a_uu = adj[unk][:, unk]
        a_uk = adj[unk][:, np.where(v_known)[0]]
        lhs = (sparse.diags(deg[unk] + eps) - a_uu).tocsc()
        rhs = a_uk @ vcol[v_known] + eps * np.asarray(default_col, dtype=np.float64)[None, :]
        sol = spsolve(lhs, rhs)
        vcol[unk] = sol.reshape(len(unk), 3)

    out = rgb.astype(np.float32).copy()
    fill_px = ~kn
    out[ys[fill_px], xs[fill_px]] = (bary[fill_px, :, None] * vcol[vids[fill_px]]).sum(axis=1).astype(np.float32)
    return out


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
        # Only attenuate genuine localized specular flash/sweat glare (bright > 215 AND > 36
        # above a well-lit overlapping view) — never darken frontal skin toward backlit side views!
        excess = np.where(multi & valid[i], lum[i] - min_lum, 0.0)
        bright_mask = (excess > 36.0) & (lum[i] > 215.0) & (min_lum > 115.0)
        if bright_mask.any():
            ratio = np.where(bright_mask, (min_lum + 0.45 * excess) / np.maximum(lum[i], 1.0), 1.0)
            ratio = np.clip(ratio, 0.84, 1.0)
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
    """P5: pick where the front-only hair area ends so the seam lies on the lowest-contrast line."""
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
        line &= cv2.erode(hair.astype(np.uint8), kernel) > 0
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
    """Enforce S9/P5 semantic rules:
      - eyes, eyebrows, lips, front face core: front view only (when front exists)
      - front-facing hair scalp: front view only up to lowest-contrast seam (eliminates temple blotch!)
      - left_ear: left views only (left90 preferred > left45)
      - right_ear: right views only (right90 preferred > right45)
    """
    adj = [w.copy() for w in weights]
    front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)

    # Strongly prioritize front view across the entire frontal face (eyes, brows, nose, cheeks, lips,
    # forehead) so oblique views never blur or wash out the person's frontal likeness!
    adj[front_idx] *= 3.8
    front_core = None
    for key in ("face", "forehead", "nose", "eye_region", "lips", "submental"):
        if key in region_masks:
            front_core = region_masks[key] if front_core is None else (front_core | region_masks[key])
    if front_core is not None:
        for ear_key in ("left_ear", "right_ear"):
            if ear_key in region_masks:
                front_core = front_core & (~region_masks[ear_key])
        adj[front_idx][front_core] *= 1.6

    # Eyes & lips -> front view only
    eye_lips = None
    for key in ("eye_region", "left_eyeball", "right_eyeball", "lips"):
        if key in region_masks:
            eye_lips = region_masks[key] if eye_lips is None else (eye_lips | region_masks[key])
    if eye_lips is not None and (adj[front_idx][eye_lips] > 0.02).any():
        for i in range(len(adj)):
            if i != front_idx:
                adj[i][eye_lips] *= 0.02

    # P5: hair-bearing scalp clearly seen in front comes from front alone up to lowest-contrast seam
    scalp_m = region_masks.get("scalp")
    if scalp_m is not None:
        hair = scalp_m.copy()
        for excl in ("neck", "boundary", "left_ear", "right_ear"):
            if excl in region_masks:
                hair &= ~region_masks[excl]
        thr = _low_contrast_hair_seam(adj, front_idx, hair, rgbs) if rgbs is not None else 0.15
        front_strong = hair & (adj[front_idx] > thr)
        if front_strong.any():
            for i in range(len(adj)):
                if i != front_idx:
                    adj[i][front_strong] = 0.0

    # Ears -> same-side views only; dilate ear mask slightly so ear-root border blends inside ±90°
    face_mask = region_masks.get("face")
    ek_ear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    for side, ear_key in (("left", "left_ear"), ("right", "right_ear")):
        ear_mask = region_masks.get(ear_key)
        if ear_mask is None:
            continue
        ear_dil = cv2.dilate(ear_mask.astype(np.uint8), ek_ear) > 0
        same_90 = [i for i, n in enumerate(view_names) if n == f"{side}90"]
        same_45 = [i for i, n in enumerate(view_names) if n == f"{side}45"]
        allowed = set(same_90 + same_45)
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
            # 35th percentile captures rich base hair tone without bright specular glare
            hair_color = np.percentile(all_hair, 35, axis=0).astype(np.float32)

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
    pos_map: np.ndarray | None = None,
    uv_layout=None,
    fallback_weights: list[np.ndarray] | None = None,
    beard_zone: np.ndarray | None = None,
) -> np.ndarray:
    """Combine projected views into a seamless 2048x2048 RGB uint8 texture (S9 + S11).

    With `uv_layout` (texture.uv_geometry.UVLayout) view selection and hole filling are done on the
    3D mesh so UV seams never produce hard-edged colour jumps; without it the UV-only path is used.
    """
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
    adj_weights = _apply_region_rules(view_names, weights, region_masks, rgbs=matched_rgbs)
    if uv_layout is not None and beard_zone is not None:
        try:
            adj_weights = _prefer_darker_in_zone(matched_rgbs, adj_weights, valid_uv, uv_layout, beard_zone)
        except Exception:
            pass
    w_stack = np.stack(adj_weights, axis=0)  # (V, H, W)
    max_w = np.max(w_stack, axis=0)
    covered = valid_uv & (max_w > 0.02)

    # Smooth dominant label map to prevent isolated speckle seams
    labels = np.argmax(w_stack, axis=0).astype(np.uint8)
    if uv_layout is not None:
        try:
            mesh_scores = _mesh_view_scores(adj_weights, valid_uv, uv_layout)
            # Only views that actually see the texel may win it
            mesh_scores = np.where(w_stack > 0.015, mesh_scores, -1.0)
            labels = np.where(covered, np.argmax(mesh_scores, axis=0), labels).astype(np.uint8)
        except Exception:
            pass
    labels_smooth = cv2.medianBlur(labels, 7)

    # Propagate nearest covered view label into uncovered regions so pyramid masks sum to 1.0
    # everywhere (eliminates 32-px black Laplacian pyramid bleed around eyes, ears, and hairline)
    cov_s = cv2.resize(covered.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
    lbl_s = cv2.resize(labels_smooth, (256, 256), interpolation=cv2.INTER_NEAREST)
    if cov_s.any() and not cov_s.all():
        inds = distance_transform_edt(~cov_s, return_distances=False, return_indices=True)
        lbl_filled_s = lbl_s[inds[0], inds[1]]
        labels_filled = cv2.resize(lbl_filled_s, (w, h), interpolation=cv2.INTER_NEAREST)
        labels_filled = np.where(covered, labels_smooth, labels_filled)
    else:
        labels_filled = labels_smooth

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
        soft = cv2.GaussianBlur(hard, (0, 0), sigmaX=7.0)
        soft_masks.append(soft)

    # 4. Mesh tone base + photo detail (no tone jumps at view borders / UV seams / holes);
    #    fallback: multi-band Laplacian blend in UV space (masks sum strictly to 1.0 everywhere)
    blended = None
    tone_filled = False
    if uv_layout is not None:
        try:
            fb_adj = None
            if fallback_weights is not None and len(fallback_weights) == len(matched_rgbs):
                fb_adj = _apply_region_rules(view_names, fallback_weights, region_masks)
            blended = _mesh_tone_composite(
                matched_rgbs, adj_weights, soft_masks, valid_uv, uv_layout, skin_color, fallback_weights=fb_adj
            )
            tone_filled = True
        except Exception:
            blended = None
    if blended is None:
        blended = laplacian_multiband_blend(prefilled, soft_masks, levels=6)

    # 5. Region priors for uncovered areas: eyeballs (sclera), scalp (S11 hair), neck (skin)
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

    # S11: Synthesize crisp, photographic hair texture for uncovered back/crown scalp by cloning
    # & mirror-tiling a real hair patch directly from the person's own photographed `cov_scalp` hair!
    # Eliminates both the flat light-brown halo AND magenta/green RGB color-noise speckles.
    scalp_mask = region_masks.get("scalp")
    neck_mask = region_masks.get("neck")
    bnd_mask = region_masks.get("boundary")
    if scalp_mask is not None:
        cranium_scalp = scalp_mask.copy()
        if neck_mask is not None:
            cranium_scalp &= ~neck_mask
        if bnd_mask is not None:
            cranium_scalp &= ~bnd_mask
        cov_scalp = cranium_scalp & covered
        if cov_scalp.sum() > 300:
            target_scalp_col = np.percentile(blended[cov_scalp], 35, axis=0).astype(np.float32)
        else:
            target_scalp_col = hair_color if hair_color is not None else skin_color
        if target_scalp_col is not None:
            uncovered_scalp = cranium_scalp & (~covered)
            if uncovered_scalp.any():
                # Find the best clean interior hair swatch inside `cov_scalp` for seamless photographic cloning
                scalp_fill = None
                if cov_scalp.sum() > 2500:
                    # Prefer dark hair pixels (exclude forehead skin that may touch scalp border)
                    lum_b = 0.299 * blended[..., 0] + 0.587 * blended[..., 1] + 0.114 * blended[..., 2]
                    lum_thr = float(np.percentile(lum_b[cov_scalp], 68)) + 8.0
                    dark_cov = cov_scalp & (lum_b <= lum_thr)
                    if dark_cov.sum() < 1500:
                        dark_cov = cov_scalp
                    dt_in = cv2.distanceTransform(dark_cov.astype(np.uint8), cv2.DIST_L2, 3)
                    cy, cx = np.unravel_index(int(np.argmax(dt_in)), dt_in.shape)
                    rad = int(min(max(dt_in[cy, cx] * 0.68, 28), 72))
                    y0s, y1s = max(0, cy - rad), min(h, cy + rad)
                    x0s, x1s = max(0, cx - rad), min(w, cx + rad)
                    if (y1s - y0s) >= 40 and (x1s - x0s) >= 40:
                        patch = blended[y0s:y1s, x0s:x1s].copy().astype(np.float32)
                        # Match swatch mean gently to target_scalp_col so brightness matches seamlessly
                        p_mean = patch.reshape(-1, 3).mean(axis=0)
                        patch = np.clip(patch + (target_scalp_col - p_mean) * 0.45, 0.0, 255.0)
                        # Mirror-tile (2x2 periodic symmetry -> zero tile seams!)
                        row_t = np.concatenate([patch, patch[:, ::-1, :]], axis=1)
                        quad_t = np.concatenate([row_t, row_t[::-1, :, :]], axis=0)
                        th, tw = quad_t.shape[:2]
                        rep_y = (h // th) + 2
                        rep_x = (w // tw) + 2
                        scalp_fill = np.tile(quad_t, (rep_y, rep_x, 1))[:h, :w, :]

                if scalp_fill is None:
                    # Fallback: subtle directional monochrome hair-strand grain (NEVER RGB color blobs!)
                    rng = np.random.default_rng(42)
                    grain_s = rng.normal(0.0, 6.0, size=(h // 4, w // 2, 1)).astype(np.float32)
                    grain = cv2.resize(grain_s, (w, h), interpolation=cv2.INTER_LINEAR)
                    grain = cv2.GaussianBlur(grain, (3, 11), 0)
                    scalp_fill = np.clip(target_scalp_col[None, None, :] + grain[..., None], 0.0, 255.0)

                # Smoothly blend from real DARK hair border (excluding forehead/ear skin pixels so zero skin
                # spot ever smears onto the crown/back of head!) into seamless cloned photographic hair.
                if cov_scalp.sum() > 300:
                    lum_b2 = 0.299 * blended[..., 0] + 0.587 * blended[..., 1] + 0.114 * blended[..., 2]
                    hair_only_cov = cov_scalp & (lum_b2 <= float(np.percentile(lum_b2[cov_scalp], 72)) + 10.0)
                    if hair_only_cov.sum() < 500:
                        hair_only_cov = cov_scalp
                    dist_sc, inds_sc = distance_transform_edt(~hair_only_cov, return_distances=True, return_indices=True)
                    near_hair = blended[inds_sc[0], inds_sc[1]]
                    near_hair = cv2.GaussianBlur(near_hair, (0, 0), sigmaX=4.0)
                    fade = np.clip(dist_sc / 28.0, 0.0, 1.0)[:, :, None]
                    scalp_fill = near_hair * (1.0 - fade) + scalp_fill * fade

                alpha_s = cv2.GaussianBlur(uncovered_scalp.astype(np.float32), (0, 0), sigmaX=12.0)
                alpha_s = np.where(cranium_scalp, np.where(uncovered_scalp, 1.0, alpha_s * 0.55), 0.0)
                blended = blended * (1.0 - alpha_s[:, :, None]) + scalp_fill * alpha_s[:, :, None]
                fill_valid[uncovered_scalp] = True

    # Smooth skin continuation for uncovered neck/under-chin/back-of-neck holes:
    # Let push_pull_fill smoothly extrapolate actual adjacent neck skin tones (avoids sharp vitiligo
    # blotches between real neck shadows and flat constant fill); only seed far-away uncovered neck
    # pixels with a softly feathered neck-matched skin color!
    # (Not needed with uv_layout: the mesh fill below continues the real neighbouring tone instead.)
    if skin_color is not None and uv_layout is None:
        neck_all = None
        if neck_mask is not None:
            neck_all = neck_mask.copy()
        if bnd_mask is not None:
            neck_all = bnd_mask.copy() if neck_all is None else (neck_all | bnd_mask)
        if neck_all is not None:
            uncovered_neck = neck_all & (~fill_valid)
            if uncovered_neck.any():
                cov_neck = neck_all & fill_valid
                if cov_neck.sum() > 200:
                    neck_col = np.median(blended[cov_neck], axis=0).astype(np.float32)
                else:
                    neck_col = np.clip(skin_color * 0.90, 0.0, 255.0).astype(np.float32)
                # Only gently seed pixels far (>36 UV px) from observed neck skin so push_pull transitions seamlessly
                dist_from_cov = cv2.distanceTransform((~fill_valid).astype(np.uint8), cv2.DIST_L2, 3)
                far_neck = uncovered_neck & (dist_from_cov > 36.0)
                if far_neck.any():
                    blended[far_neck] = neck_col
                    fill_valid[far_neck] = True

    # Unseen ear texels (e.g. behind helix or when only ±45° views exist) sit on their own UV island;
    # borrow colour from 3D-nearest photographed surface within 4–10 mm so ear roots take hair & rims take ear skin.
    # (The mesh tone composite already fills them from the 3D-neighbouring surface, seam-free.)
    if skin_color is not None and not tone_filled:
        for ear_key in ("left_ear", "right_ear"):
            rm = region_masks.get(ear_key)
            if rm is None:
                continue
            uncov = rm & (~fill_valid)
            if not uncov.any():
                continue
            seen = rm & fill_valid
            fill_col = (
                np.median(blended[seen], axis=0).astype(np.float32)
                if seen.sum() > 300
                else np.clip(skin_color * 0.93, 0.0, 255.0).astype(np.float32)
            )
            col = np.broadcast_to(fill_col, (int(uncov.sum()), 3)).astype(np.float32)
            if pos_map is not None:
                p_unc = pos_map[uncov].astype(np.float32)
                near = fill_valid & valid_uv & (~rm)
                near &= np.linalg.norm(pos_map - p_unc.mean(axis=0), axis=2) < 0.07
                if near.sum() > 50:
                    d, j = cKDTree(pos_map[near].astype(np.float32)).query(p_unc, k=6)
                    nb = blended[near][j].mean(axis=1)
                    a = np.clip((0.010 - d.mean(axis=1)) / 0.006, 0.0, 1.0)[:, None]
                    col = a * nb + (1.0 - a) * col
            blended[uncov] = col
            fill_valid[uncov] = True

    # 6. Fill remaining holes on the mesh (seam-aware), then push-pull only for UV island padding
    if tone_filled:
        fill_valid = valid_uv.copy()  # holes already carry the membrane-filled mesh tone
    elif uv_layout is not None:
        try:
            blended = _mesh_harmonic_fill(blended, fill_valid, valid_uv, uv_layout, skin_color)
            fill_valid = valid_uv.copy()
        except Exception:
            pass
    final_rgb = push_pull_fill(blended, fill_valid)
    return np.clip(final_rgb, 0, 255).astype(np.uint8)
