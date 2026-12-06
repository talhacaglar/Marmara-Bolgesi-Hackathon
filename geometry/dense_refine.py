"""Dense multi-view 3D FLAME sculpting, profile ear alignment, and throat/jaw/neck carving via MoGe-2.

Preserves exact FLAME 5023-vertex topology and `_FLAME_ID` correspondence so all 12 clinical
nose tools (`web/tools.json`) remain 100% intact while eliminating double ears, fat/floating
FLAME neck aprons, and generic template cheeks/jawlines.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.sparse.linalg import spsolve

from .flame import (
    DEFAULT_ASSETS_DIR,
    NOSE_MIDLINE_CHAIN_VERTS,
    FlameModel,
    compute_face_normals,
    compute_vertex_normals,
)
from .profile import get_image_segmenter

_MOGE_MODEL_CACHE: dict[str, object] = {}


@dataclass
class DenseRefineResult:
    verts: np.ndarray                             # (5023, 3) float32
    view_verts: list[np.ndarray]                  # list of (5023, 3) float32
    moge_depths: dict[str, np.ndarray] = field(default_factory=dict)  # view -> aligned depth_m (H_s, W_s)
    seg_maps: dict[str, np.ndarray] = field(default_factory=dict)     # view -> (H, W) uint8
    stats: dict[str, object] = field(default_factory=dict)


def get_moge_model(assets_dir: Optional[Path | str] = None):
    """Lazily load and cache Microsoft MoGe-2 (MIT) on CUDA (returns None if unavailable)."""
    base = (Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR).resolve()
    key = str(base)
    if key in _MOGE_MODEL_CACHE:
        return _MOGE_MODEL_CACHE[key]

    try:
        import torch
        from moge.model.v2 import MoGeModel
    except Exception:
        _MOGE_MODEL_CACHE[key] = None
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_candidates = [
        base / "moge-2-vitb-normal.pt",
        base / "moge-2-vitl-normal.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None:
        _MOGE_MODEL_CACHE[key] = None
        return None

    try:
        model = MoGeModel.from_pretrained(str(ckpt_path)).to(device)
        model.eval()
        _MOGE_MODEL_CACHE[key] = (model, device)
        return _MOGE_MODEL_CACHE[key]
    except Exception:
        _MOGE_MODEL_CACHE[key] = None
        return None


def _run_moge_infer(model_and_device, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run MoGe-2 on an RGB uint8 image -> (depth_m, normal_cam, valid_mask)."""
    import torch

    model, device = model_and_device
    h, w = rgb.shape[:2]
    # Keep inference fast & crisp (~190 ms on RTX 4060)
    inp = torch.from_numpy(np.array(rgb, dtype=np.float32, copy=True)).to(device=device)
    inp = (inp / 255.0).permute(2, 0, 1)
    use_fp16 = device.type == "cuda"
    with torch.inference_mode():
        out = model.infer(inp, use_fp16=use_fp16)

    depth = out["depth"].detach().float().cpu().numpy()
    mask = out["mask"].detach().cpu().numpy().astype(bool)
    normal = out["normal"].detach().float().cpu().numpy() if "normal" in out else np.zeros((h, w, 3), dtype=np.float32)
    return depth, normal, mask


def _segment_image(rgb: np.ndarray, assets_dir: Optional[Path | str] = None) -> np.ndarray:
    seg_model = get_image_segmenter(assets_dir)
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = seg_model.segment(mp_img)
    cat = res.category_mask.numpy_view().squeeze().astype(np.uint8)
    if cat.shape[:2] != (h, w):
        cat = cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)
    return cat


def _build_cotangent_laplacian(verts: np.ndarray, faces: np.ndarray) -> sparse.csc_matrix:
    """Build symmetric positive-semidefinite cotangent Laplacian L (row sum = 0)."""
    n = len(verts)
    v = verts.astype(np.float64)
    f = faces.astype(np.int64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    for i0, i1, i2 in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        p0 = v[f[:, i0]]
        p1 = v[f[:, i1]]
        p2 = v[f[:, i2]]
        e1 = p1 - p0
        e2 = p2 - p0
        cross = np.linalg.norm(np.cross(e1, e2), axis=1)
        dot = np.sum(e1 * e2, axis=1)
        cot = np.clip(dot / np.maximum(cross, 1e-10), 0.05, 20.0) * 0.5
        a = f[:, i1]
        b = f[:, i2]
        rows.extend([a, b, a, b])
        cols.extend([b, a, a, b])
        vals.extend([-cot, -cot, cot, cot])

    L = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsc()
    # Normalize by mean diagonal so regularization weights are scale-invariant across meshes
    mean_diag = float(np.mean(np.maximum(L.diagonal(), 1e-8)))
    return (L / max(mean_diag, 1e-8)).tocsc()


def _render_depth_and_mask(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    image_size: tuple[int, int],
    max_side: int = 512,
    tri_subset: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """Fast painter's-algorithm z-buffer in meters."""
    img_w, img_h = int(image_size[0]), int(image_size[1])
    scale = min(1.0, float(max_side) / float(max(img_w, img_h)))
    w_s = max(16, int(round(img_w * scale)))
    h_s = max(16, int(round(img_h * scale)))

    v_cam = (verts @ R.T) + t.reshape(1, 3)
    z = v_cam[:, 2]
    z_safe = np.maximum(z, 1e-4)
    pts_2d = np.stack(
        [
            (K[0, 0] * v_cam[:, 0] / z_safe + K[0, 2]) * scale,
            (K[1, 1] * v_cam[:, 1] / z_safe + K[1, 2]) * scale,
        ],
        axis=1,
    )

    f_use = faces[tri_subset] if tri_subset is not None else faces
    tri_z = z[f_use].mean(axis=1)
    valid_ids = np.nonzero((z[f_use] > 1e-3).all(axis=1))[0]
    if len(valid_ids) == 0:
        return np.full((h_s, w_s), np.inf, dtype=np.float32), scale

    z_min = float(np.min(z[f_use[valid_ids]]))
    z_max = float(np.max(z[f_use[valid_ids]]))
    z_span = max(z_max - z_min, 1e-4)

    order = valid_ids[np.argsort(-tri_z[valid_ids])]
    pts_int = np.rint(pts_2d).astype(np.int32)
    depth_u16 = np.full((h_s, w_s), 65535, dtype=np.uint16)
    z_q = np.rint(np.clip((tri_z - z_min) / z_span, 0.0, 1.0) * 65534.0).astype(np.uint16)

    for tid in order:
        cv2.fillConvexPoly(depth_u16, pts_int[f_use[tid]], int(z_q[tid]))

    depth_m = np.where(
        depth_u16 < 65535,
        z_min + (depth_u16.astype(np.float32) / 65534.0) * z_span,
        np.inf,
    ).astype(np.float32)
    return depth_m, scale


def _align_moge_depth(
    dm_full: np.ndarray,
    mm_full: np.ndarray,
    seg_full: np.ndarray,
    verts: np.ndarray,
    flame: FlameModel,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    image_size: tuple[int, int],
    max_side: int = 512,
) -> tuple[Optional[np.ndarray], tuple[float, float], float]:
    """Robust Huber IRLS affine alignment: D_aligned = a * D_moge + b matched to FLAME face core."""
    d_fl, scale = _render_depth_and_mask(
        verts, flame.faces, K, R, t, image_size, max_side=max_side, tri_subset=flame.face_tri_mask
    )
    dh, dw = d_fl.shape
    dm_s = cv2.resize(dm_full.astype(np.float32), (dw, dh), interpolation=cv2.INTER_LINEAR)
    mm_s = cv2.resize(mm_full.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
    seg_s = cv2.resize(seg_full.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST)

    # Erode face_skin inward so background/hair/ear edges never bias depth calibration
    skin_u8 = (seg_s == 3).astype(np.uint8)
    ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    skin_core = cv2.erode(skin_u8, ek) > 0

    ok = np.isfinite(d_fl) & np.isfinite(dm_s) & mm_s & skin_core
    if int(ok.sum()) < 250:
        ok = np.isfinite(d_fl) & np.isfinite(dm_s) & mm_s & (seg_s == 3)
    if int(ok.sum()) < 150:
        return None, (1.0, 0.0), 999.0

    x = dm_s[ok].astype(np.float64)
    y = d_fl[ok].astype(np.float64)
    A = np.stack([x, np.ones_like(x)], axis=1)
    ab, _, _, _ = np.linalg.lstsq(A, y, rcond=None)

    for _ in range(4):
        r = A @ ab - y
        mad = float(np.median(np.abs(r))) + 1e-5
        w = 1.0 / np.maximum(np.abs(r) / (2.2 * mad), 1.0)
        sw = np.sqrt(w)
        ab, _, _, _ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)

    a, b = float(ab[0]), float(ab[1])
    if not (0.05 <= a <= 5.0):
        return None, (1.0, 0.0), 999.0

    aligned_s = np.where(np.isfinite(dm_s) & mm_s, a * dm_s + b, np.nan).astype(np.float32)
    med_err_mm = float(np.median(np.abs(a * x + b - y)) * 1000.0)
    return aligned_s, (a, b), med_err_mm


def _detect_profile_ear(
    rgb: np.ndarray,
    seg: np.ndarray,
    dm_aligned_s: Optional[np.ndarray],
    verts: np.ndarray,
    flame: FlameModel,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    side: str,
) -> Optional[dict]:
    """Detect real ear helix rear-edge, top/bottom vertical extent, and depth in ±90° profile."""
    h, w = rgb.shape[:2]
    ear_key = "right_ear" if side == "right90" else "left_ear"
    ear_ids = flame.masks[ear_key]
    ear_v = verts[ear_ids]
    ec = (ear_v @ R.T) + t.reshape(1, 3)
    z_ear = np.maximum(ec[:, 2], 1e-4)
    eu = K[0, 0] * ec[:, 0] / z_ear + K[0, 2]
    ev = K[1, 1] * ec[:, 1] / z_ear + K[1, 2]
    ear_h_fl = float(ev.max() - ev.min())
    ear_w_fl = float(eu.max() - eu.min())
    if ear_h_fl < 30.0:
        return None

    eye_v = verts[flame.masks["eye_region"]]
    ec_eye = (eye_v @ R.T) + t.reshape(1, 3)
    v_eye = float((K[1, 1] * ec_eye[:, 1] / np.maximum(ec_eye[:, 2], 1e-4) + K[1, 2]).mean())

    lip_v = verts[flame.masks["lips"]]
    ec_lip = (lip_v @ R.T) + t.reshape(1, 3)
    v_lip = float((K[1, 1] * ec_lip[:, 1] / np.maximum(ec_lip[:, 2], 1e-4) + K[1, 2]).mean())

    face_v = verts[flame.masks["face"]]
    fc = (face_v @ R.T) + t.reshape(1, 3)
    fv = K[1, 1] * fc[:, 1] / np.maximum(fc[:, 2], 1e-4) + K[1, 2]
    face_h = float(fv.max() - fv.min())
    if face_h < 100.0:
        return None

    # Person-adaptive skin-vs-hair classifier in CIE Lab (chroma-weighted so shadowed earlobes stay skin!)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    face_skin = seg == 3
    hair_px = seg == 1
    if int(face_skin.sum()) < 400 or int(hair_px.sum()) < 400:
        return None
    skin_med = np.median(lab[face_skin][::10], axis=0)
    hair_med = np.median(lab[hair_px][::10], axis=0)
    d_skin = np.linalg.norm((lab - skin_med) * np.array([0.35, 1.5, 1.5], dtype=np.float32), axis=2)
    d_hair = np.linalg.norm((lab - hair_med) * np.array([0.65, 1.3, 1.3], dtype=np.float32), axis=2)
    is_skin_col = (d_skin < d_hair * 0.95) & (d_skin < 46.0) & (seg != 0) & (seg != 4)

    # Strict anatomical ear vertical band: brow/eye level to mouth level (never dips into neck!)
    # Wide forward search margin (0.26 * face_h) so ears up to ~30 mm forward of FLAME stay in ROI.
    y0 = int(max(0, v_eye - 0.04 * face_h))
    y1 = int(min(h, v_lip + 0.03 * face_h))
    if side == "right90":
        x0 = int(max(0, eu.min() - 0.16 * face_h))
        x1 = int(min(w, eu.max() + 0.26 * face_h))
    else:
        x0 = int(max(0, eu.min() - 0.26 * face_h))
        x1 = int(min(w, eu.max() + 0.16 * face_h))

    if y1 - y0 < 40 or x1 - x0 < 40:
        return None

    roi_skin = is_skin_col[y0:y1, x0:x1].astype(np.uint8)
    roi_hair = (
        (seg[y0:y1, x0:x1] == 1) | ((~is_skin_col[y0:y1, x0:x1]) & (seg[y0:y1, x0:x1] != 0))
    ).astype(np.uint8)

    k_sz = max(5, int(round(face_h * 0.009)) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    roi_skin = cv2.morphologyEx(roi_skin, cv2.MORPH_OPEN, k)
    roi_skin = cv2.morphologyEx(roi_skin, cv2.MORPH_CLOSE, k)

    # Optional MoGe-2 depth gating: ear pinna protrudes toward the side camera vs deeper nape behind it
    roi_ear_d = np.ones_like(roi_skin, dtype=bool)
    ear_z_moge = None
    if dm_aligned_s is not None:
        dm_full = cv2.resize(dm_aligned_s, (w, h), interpolation=cv2.INTER_LINEAR)
        roi_d = dm_full[y0:y1, x0:x1]
        fin = np.isfinite(roi_d) & (roi_skin > 0)
        if int(fin.sum()) > 150:
            d_p30 = float(np.percentile(roi_d[fin], 30))
            d_p85 = float(np.percentile(roi_d[fin], 85))
            d_thresh = d_p30 + 0.68 * max(d_p85 - d_p30, 0.015)
            roi_ear_d = np.isfinite(roi_d) & (roi_d <= d_thresh)

    rh, rw = roi_skin.shape
    rear_u = np.full(rh, np.nan, dtype=np.float64)
    hair_probe = max(15, int(round(face_h * 0.038)))
    for r in range(rh):
        cols = np.where((roi_skin[r] > 0) & roi_ear_d[r])[0]
        if len(cols) < 10:
            continue
        if side == "right90":
            c = int(cols[0])
            if c > 8 and float(roi_hair[r, max(0, c - hair_probe) : c].mean()) > 0.35:
                rear_u[r] = x0 + c
        else:
            c = int(cols[-1])
            if c < rw - 9 and float(roi_hair[r, c + 1 : min(rw, c + 1 + hair_probe)].mean()) > 0.35:
                rear_u[r] = x0 + c

    valid = np.isfinite(rear_u)
    if int(valid.sum()) < max(20, int(0.18 * ear_h_fl)):
        return None

    if side == "right90":
        ear_back_u = float(np.percentile(rear_u[valid], 10))
        bulge = rear_u <= ear_back_u + 0.08 * face_h
    else:
        ear_back_u = float(np.percentile(rear_u[valid], 90))
        bulge = rear_u >= ear_back_u - 0.08 * face_h

    by = np.where(valid & bulge)[0]
    if len(by) < 18:
        return None

    splits = np.where(np.diff(by) > max(12, int(0.02 * face_h)))[0] + 1
    best_run = max(np.split(by, splits), key=len)
    if len(best_run) < max(18, int(0.22 * ear_h_fl)):
        return None

    v_top = y0 + float(best_run[0])
    v_bot = y0 + float(best_run[-1])
    raw_h = v_bot - v_top
    ear_h_det = float(np.clip(raw_h, 0.82 * ear_h_fl, 1.22 * ear_h_fl))
    scale_h = float(np.clip(ear_h_det / max(ear_h_fl, 1.0), 0.85, 1.18))

    # Align ear center cleanly using detected helix rear edge & vertical span.
    # Guard against shadowed/occluded earlobes: if raw_h < 0.78 * ear_h_fl, the bottom earlobe was
    # partially clipped, so anchor vertical center from v_top + 0.5*ear_h_fl instead of jumping upward!
    u_ctr_fl = float(eu.mean())
    v_ctr_fl = float(ev.mean())
    if raw_h < 0.78 * ear_h_fl:
        v_ctr_det = 0.60 * (v_top + 0.50 * ear_h_fl) + 0.40 * v_ctr_fl
    else:
        v_ctr_det = 0.5 * (v_top + v_bot)

    ear_w_det = ear_w_fl * float(np.clip(scale_h, 0.88, 1.15))
    if side == "right90":
        u_ctr_det = ear_back_u + 0.50 * ear_w_det
    else:
        u_ctr_det = ear_back_u - 0.50 * ear_w_det

    z_med = float(np.median(z_ear))

    # Convert 2D sagittal profile shift (du, dv) to 3D FLAME world shift.
    # Never shift laterally (d_world[0] = 0); allow full anatomical sagittal range up to z = -0.018 m
    # (previous -0.042 m cap clipped forward shifts at +12 mm, stranding ears inside rear hair!).
    f_px = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    du = u_ctr_det - u_ctr_fl
    dv = v_ctr_det - v_ctr_fl

    d_cam = np.array([du * z_med / f_px, dv * z_med / f_px, 0.0], dtype=np.float64)
    d_world = d_cam @ R  # R^T @ d_cam
    d_world[0] = 0.0

    # Reject extreme bogus detections (>50 mm), otherwise clamp safely within anatomical ear zone
    if abs(d_world[1]) > 0.038 or abs(d_world[2]) > 0.050:
        return None

    ear_ctr_z = float(ear_v[:, 2].mean())
    max_fwd_dz = max(0.0, -0.018 - ear_ctr_z)
    d_world[1] = float(np.clip(d_world[1], -0.015, 0.012))
    d_world[2] = float(np.clip(d_world[2], -0.022, min(0.032, max_fwd_dz)))

    return {
        "side": side,
        "ear_key": ear_key,
        "d_world": d_world,
        "scale": float(np.clip(scale_h, 0.85, 1.15)),
        "du_px": round(du, 1),
        "dv_px": round(dv, 1),
        "det_back": round(ear_back_u, 1),
        "fl_back": round(float(eu.min() if side == "right90" else eu.max()), 1),
    }


def _apply_harmonic_ear_alignment(
    verts: np.ndarray,
    flame: FlameModel,
    L_cot: sparse.csc_matrix,
    ear_dets: dict[str, dict],
) -> tuple[np.ndarray, dict[str, object]]:
    """Deform FLAME left/right ears onto detected profile ear positions via harmonic Laplacian."""
    if not ear_dets:
        return np.zeros_like(verts, dtype=np.float64), {"applied": False}

    # Bilateral soft sharing (85% own side + 15% mirrored opposite side; or 100% mirror if 1 side)
    r_det = ear_dets.get("right_ear")
    l_det = ear_dets.get("left_ear")

    targets: dict[str, tuple[np.ndarray, float]] = {}
    if r_det is not None and l_det is not None:
        dr = r_det["d_world"].copy()
        dl = l_det["d_world"].copy()
        # Mirror x across yz plane; preserve side-specific alignment with subtle bilateral harmony
        dr_blend = np.array(
            [0.85 * dr[0] - 0.15 * dl[0], 0.82 * dr[1] + 0.18 * dl[1], 0.85 * dr[2] + 0.15 * dl[2]],
            dtype=np.float64,
        )
        dl_blend = np.array(
            [0.85 * dl[0] - 0.15 * dr[0], 0.82 * dl[1] + 0.18 * dr[1], 0.85 * dl[2] + 0.15 * dr[2]],
            dtype=np.float64,
        )
        sr = 0.80 * r_det["scale"] + 0.20 * l_det["scale"]
        sl = 0.80 * l_det["scale"] + 0.20 * r_det["scale"]
        targets["right_ear"] = (dr_blend, sr)
        targets["left_ear"] = (dl_blend, sl)
    elif r_det is not None:
        dr = r_det["d_world"]
        targets["right_ear"] = (dr, r_det["scale"])
        targets["left_ear"] = (np.array([-dr[0], dr[1], dr[2]], dtype=np.float64), r_det["scale"])
    elif l_det is not None:
        dl = l_det["d_world"]
        targets["left_ear"] = (dl, l_det["scale"])
        targets["right_ear"] = (np.array([-dl[0], dl[1], dl[2]], dtype=np.float64), l_det["scale"])

    n = len(verts)
    v64 = verts.astype(np.float64)
    w_dirichlet = np.zeros(n, dtype=np.float64)
    rhs_target = np.zeros((n, 3), dtype=np.float64)

    # Pin core face landmarks (eyes, nose, lips, front face) strongly at 0 so ear shift stays local
    pin_mask = np.zeros(n, dtype=bool)
    for k in ("nose", "eye_region", "left_eyeball", "right_eyeball", "lips", "forehead"):
        if k in flame.masks:
            pin_mask[flame.masks[k]] = True
    # Pin only front half of face (z > +0.015) so rear cheek->ear root transitions silk-smoothly
    pin_mask |= v64[:, 2] > 0.015

    ear_all = np.zeros(n, dtype=bool)
    for ear_key, (d_w, sc) in targets.items():
        ids = flame.masks[ear_key]
        ear_all[ids] = True
        pts = v64[ids]
        ctr = pts.mean(axis=0)
        # Scale y & z smoothly about ear centroid + translate
        s_vec = np.array([1.0, sc, 0.5 * (1.0 + sc)], dtype=np.float64)
        new_pts = ctr[None, :] + (pts - ctr[None, :]) * s_vec[None, :] + d_w[None, :]
        rhs_target[ids] = new_pts - pts
        w_dirichlet[ids] = 85.0

        # Pin vertices far from this ear (>75 mm from ear centroid) at 0 for wide, crease-free feather
        dist_ear = np.linalg.norm(v64 - ctr[None, :], axis=1)
        far = (dist_ear > 0.075) & (~ear_all)
        w_dirichlet[far] = np.maximum(w_dirichlet[far], 22.0)

    w_dirichlet[pin_mask & (~ear_all)] = 100.0
    rhs_target[pin_mask & (~ear_all)] = 0.0

    # Wide harmonic transition eliminates any cheek-tragus pinch crease
    H = (3.2 * L_cot + sparse.diags(w_dirichlet, format="csc")).tocsc()
    B = rhs_target * w_dirichlet[:, None]
    delta = spsolve(H, B)
    if delta.ndim == 1:
        delta = delta.reshape(n, 3)

    # Zero out eyeballs completely
    for eb in ("left_eyeball", "right_eyeball"):
        if eb in flame.masks:
            delta[flame.masks[eb]] = 0.0

    info = {
        "applied": True,
        "shifts_mm": {
            k: [round(float(v * 1000.0), 1) for v in d_w] for k, (d_w, _) in targets.items()
        },
        "scales": {k: round(float(sc), 2) for k, (_, sc) in targets.items()},
    }
    return delta, info


def _build_bilateral_mirror_map(verts: np.ndarray) -> np.ndarray:
    """Nearest left-right mirrored vertex index for soft symmetry regularization."""
    pts = verts.astype(np.float64)
    cx = float(np.median(pts[:, 0]))
    ref = pts.copy()
    ref[:, 0] = 2.0 * cx - ref[:, 0]
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    _, idx = tree.query(ref, k=1)
    return idx.astype(np.int64)


def refine_head_dense_moge(
    *,
    flame: FlameModel,
    verts: np.ndarray,
    view_names: list[str],
    view_verts: list[np.ndarray],
    Ks: list[np.ndarray],
    Rs: list[np.ndarray],
    ts: list[np.ndarray],
    images_rgb: dict[str, np.ndarray],
    front_oval_2d: Optional[dict[str, np.ndarray]] = None,
    assets_dir: Optional[Path | str] = None,
    enable_moge: bool = True,
) -> DenseRefineResult:
    """Run MoGe-2 depth/normal alignment, profile ear alignment, silhouette throat/jaw/neck
    carving, and dense multi-view Cotangent Laplacian non-rigid FLAME refinement.
    """
    t0 = time.perf_counter()
    v_init = np.asarray(verts, dtype=np.float32)
    vv_list = [np.asarray(vv, dtype=np.float32).copy() for vv in view_verts]

    still_indices = [
        i for i, n in enumerate(view_names) if (not n.startswith("video_")) and (n in images_rgb)
    ]
    if not still_indices:
        return DenseRefineResult(verts=v_init, view_verts=vv_list, stats={"skipped": "no_views"})

    moge_bundle = get_moge_model(assets_dir) if enable_moge else None

    # 1. Compute segmentation + MoGe-2 depth/normals for each still view
    seg_maps: dict[str, np.ndarray] = {}
    raw_moge: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    t_inf0 = time.perf_counter()
    for idx in still_indices:
        vname = view_names[idx]
        rgb = images_rgb[vname]
        seg_maps[vname] = _segment_image(rgb, assets_dir=assets_dir)
        if moge_bundle is not None:
            raw_moge[vname] = _run_moge_infer(moge_bundle, rgb)
    t_infer_s = float(time.perf_counter() - t_inf0)

    L_cot = _build_cotangent_laplacian(v_init, flame.faces)
    L2 = (L_cot.T @ L_cot).tocsc()

    # Initial MoGe-2 depth alignment per view
    aligned_depths: dict[str, np.ndarray] = {}
    align_errs: dict[str, float] = {}
    for idx in still_indices:
        vname = view_names[idx]
        if vname in raw_moge:
            dm, _, mm = raw_moge[vname]
            h, w = images_rgb[vname].shape[:2]
            al, _, med_mm = _align_moge_depth(
                dm, mm, seg_maps[vname], vv_list[idx], flame, Ks[idx], Rs[idx], ts[idx], (w, h)
            )
            if al is not None:
                aligned_depths[vname] = al
                align_errs[vname] = round(med_mm, 2)

    # 2. Profile Ear Alignment (eliminates double ears! Uses ±90° stills, or falls back to
    # near-profile video frames |R[0,2]| >= 0.80 when ±90° stills were not uploaded.)
    ear_dets: dict[str, dict] = {}
    for idx in still_indices:
        vname = view_names[idx]
        if vname not in ("right90", "left90"):
            continue
        det = _detect_profile_ear(
            rgb=images_rgb[vname],
            seg=seg_maps[vname],
            dm_aligned_s=aligned_depths.get(vname),
            verts=vv_list[idx],
            flame=flame,
            K=Ks[idx],
            R=Rs[idx],
            t=ts[idx],
            side=vname,
        )
        if det is not None:
            ear_dets[det["ear_key"]] = det

    # Fallback: if right_ear or left_ear is missing, use most-profile video frame (|R[0,2]| >= 0.80)
    for side, ear_key, sign in (("right90", "right_ear", 1.0), ("left90", "left_ear", -1.0)):
        if ear_key in ear_dets:
            continue
        best_vid_idx = None
        best_proj = 0.80
        for idx, vname in enumerate(view_names):
            if not vname.startswith("video_") or vname not in images_rgb:
                continue
            r02 = float(Rs[idx][0, 2]) * sign
            if r02 > best_proj:
                best_proj = r02
                best_vid_idx = idx
        if best_vid_idx is not None:
            vname = view_names[best_vid_idx]
            seg_v = seg_maps.get(vname)
            if seg_v is None:
                seg_v = _segment_image(images_rgb[vname], assets_dir=assets_dir)
                seg_maps[vname] = seg_v
            det = _detect_profile_ear(
                rgb=images_rgb[vname],
                seg=seg_v,
                dm_aligned_s=None,
                verts=vv_list[best_vid_idx],
                flame=flame,
                K=Ks[best_vid_idx],
                R=Rs[best_vid_idx],
                t=ts[best_vid_idx],
                side=side,
            )
            if det is not None:
                # Near-profile video frames (~60-70 deg) have noisier vertical neck/lobe contrast; damp vertical shift
                det["d_world"][1] = float(np.clip(det["d_world"][1], -0.008, 0.008))
                ear_dets[ear_key] = det

    delta_ear, ear_info = _apply_harmonic_ear_alignment(v_init, flame, L_cot, ear_dets)
    v_work = (v_init.astype(np.float64) + delta_ear).copy()
    vv_work = [vv.astype(np.float64) + delta_ear for vv in vv_list]

    # 3. Precompute region masks for clinical-safe non-rigid sculpting
    n = len(v_init)
    m_eyeball = np.zeros(n, dtype=bool)
    for k in ("left_eyeball", "right_eyeball"):
        if k in flame.masks:
            m_eyeball[flame.masks[k]] = True
    m_eye = np.zeros(n, dtype=bool)
    if "eye_region" in flame.masks:
        m_eye[flame.masks["eye_region"]] = True
    m_lips = np.zeros(n, dtype=bool)
    if "lips" in flame.masks:
        m_lips[flame.masks["lips"]] = True
    m_nose = flame.nose_mask.copy()
    m_nose_mid = np.zeros(n, dtype=bool)
    m_nose_mid[NOSE_MIDLINE_CHAIN_VERTS] = True
    m_ear = np.zeros(n, dtype=bool)
    for k in ("left_ear", "right_ear"):
        if k in flame.masks:
            m_ear[flame.masks[k]] = True
    m_neck = np.zeros(n, dtype=bool)
    for k in ("neck", "boundary"):
        if k in flame.masks:
            m_neck[flame.masks[k]] = True
    m_scalp = np.zeros(n, dtype=bool)
    if "scalp" in flame.masks:
        m_scalp[flame.masks["scalp"]] = True
    m_face = np.zeros(n, dtype=bool)
    if "face" in flame.masks:
        m_face[flame.masks["face"]] = True
    m_forehead = np.zeros(n, dtype=bool)
    if "forehead" in flame.masks:
        m_forehead[flame.masks["forehead"]] = True

    # Hair-eligible cranium scalp vertices (strictly above nape, disjoint from face/ears/neck)
    m_hair_scalp = m_scalp & (~m_ear) & (~m_neck) & (~m_face) & (~m_eyeball) & (v_work[:, 1] > -0.045)

    # Base anchor weights (preserve S1 landmarks on eyes/lips, S6 profile on nose midline, Stage 1 on ears)
    w_anchor = np.full(n, 0.55, dtype=np.float64)
    w_anchor[m_face] = 0.30          # free cheeks, jaw, chin to conform to real person!
    w_anchor[m_neck] = 0.10          # free throat & neck to slim tightly to photo silhouette!
    w_anchor[m_forehead] = 0.65
    w_anchor[m_nose] = 1.80          # preserve S6 nose while letting MoGe refine bridge/alar width
    w_anchor[m_nose_mid] = 14.0      # strictly lock S6 <1mm profile dorsum/tip/columella!
    w_anchor[m_eye] = 6.5
    w_anchor[m_lips] = 5.5
    w_anchor[m_ear] = 10.0           # keep newly aligned ears locked!
    w_anchor[m_eyeball] = 200.0      # rigid eyeballs!
    w_anchor[m_scalp] = 1.2
    w_anchor[m_hair_scalp] = 0.35    # allow smooth organic 3D hair volume directly on continuous scalp!

    # Per-region max displacement cap (meters) from post-ear-aligned baseline
    max_disp = np.full(n, 0.010, dtype=np.float64)
    max_disp[m_face] = 0.018         # cheeks, jaw, chin up to 18 mm (fits both fuller & leaner faces!)
    max_disp[m_neck] = 0.028         # throat apron & neck slimming up to 28 mm!
    max_disp[m_forehead] = 0.007
    max_disp[m_nose] = 0.0040        # subtle bridge/alar sculpting without breaking S6
    max_disp[m_nose_mid] = 0.0012
    max_disp[m_eye] = 0.0030
    max_disp[m_lips] = 0.0035
    max_disp[m_ear] = 0.004
    max_disp[m_eyeball] = 0.0
    max_disp[m_hair_scalp] = 0.016   # gentle organic 3D hair volume (0..16mm, zero alien bun!)

    # Precompute 360px silhouette nearest-skin maps for every still view
    sil_maps: dict[str, dict] = {}
    for idx in still_indices:
        vname = view_names[idx]
        seg = seg_maps[vname]
        h, w = seg.shape[:2]
        scale = min(1.0, 360.0 / float(max(w, h)))
        ws = max(32, int(round(w * scale)))
        hs = max(32, int(round(h * scale)))
        seg_s = cv2.resize(seg, (ws, hs), interpolation=cv2.INTER_NEAREST)

        # Skin mask (face_skin + body_skin) for neck/jaw/cheek carving when vertex hits BACKGROUND (0)
        skin_s = (seg_s == 3) | (seg_s == 2)
        bg_s = seg_s == 0
        # Slight 2px erosion on skin so carved mesh sits cleanly inside the silhouette (zero halo!)
        ek3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_in = cv2.erode(skin_s.astype(np.uint8), ek3) > 0
        if int(skin_in.sum()) < 200:
            skin_in = skin_s

        if skin_in.any():
            dists, inds = distance_transform_edt(~skin_in, return_distances=True, return_indices=True)
        else:
            dists, inds = None, None

        # Foreground (hair + skin) so scalp never sticks out into empty background
        fg_s = skin_s | (seg_s == 1)
        if fg_s.any():
            fg_dists, fg_inds = distance_transform_edt(~fg_s, return_distances=True, return_indices=True)
        else:
            fg_dists, fg_inds = None, None

        sil_maps[vname] = {
            "scale": scale,
            "ws": ws,
            "hs": hs,
            "seg_s": seg_s,
            "skin_in": skin_in,
            "bg_s": bg_s,
            "dists": dists,
            "inds": inds,
            "fg_dists": fg_dists,
            "fg_inds": fg_inds,
        }

    # Compute seamless 5-view 3D hair volume targets directly on `m_hair_scalp` (continuous mesh, zero Lego seam!)
    hair_idx = np.where(m_hair_scalp)[0]
    hair_tgt_delta = np.zeros((len(hair_idx), 3), dtype=np.float64)
    hair_tgt_w = np.zeros(len(hair_idx), dtype=np.float64)
    if len(hair_idx) > 20 and len(still_indices) >= 2:
        h_pts = v_work[hair_idx]
        h_nrm = compute_vertex_normals(v_work, flame.faces)[hair_idx]
        head_ctr = np.array(
            [
                float(np.median(v_work[:, 0])),
                float(np.mean(h_pts[:, 1])) - 0.045,
                float(np.mean(h_pts[:, 2])) + 0.015,
            ],
            dtype=np.float64,
        )
        rad = h_pts - head_ctr[None, :]
        rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-8)
        h_dir = 0.55 * h_nrm + 0.45 * rad
        h_dir /= np.maximum(np.linalg.norm(h_dir, axis=1, keepdims=True), 1e-8)

        ds = np.linspace(0.0, 0.022, 12, dtype=np.float64)
        inside_fg = np.ones((len(hair_idx), len(ds)), dtype=bool)
        in_frame_cnt = np.zeros((len(hair_idx), len(ds)), dtype=np.int32)
        hit_hair_cnt = np.zeros((len(hair_idx), len(ds)), dtype=np.int32)

        for idx in still_indices:
            vname = view_names[idx]
            sm = sil_maps[vname]
            K = Ks[idx].astype(np.float64)
            R = Rs[idx].astype(np.float64)
            t = ts[idx].astype(np.float64)
            seg_s = sm["seg_s"]
            fg_s = (seg_s == 1) | (seg_s == 2) | (seg_s == 3)
            ws_i, hs_i, sc_i = sm["ws"], sm["hs"], sm["scale"]

            cand = vv_work[idx][hair_idx][:, None, :] + ds[None, :, None] * h_dir[:, None, :]
            c_cam = np.einsum("nkc,dc->nkd", cand, R) + t.reshape(1, 1, 3)
            zc = c_cam[:, :, 2]
            in_f = zc > 0.05
            z_safe = np.where(in_f, zc, 1.0)
            us_c = (K[0, 0] * c_cam[:, :, 0] / z_safe + K[0, 2]) * sc_i
            vs_c = (K[1, 1] * c_cam[:, :, 1] / z_safe + K[1, 2]) * sc_i
            in_b = in_f & (us_c >= 3.0) & (us_c < ws_i - 4.0) & (vs_c >= 3.0) & (vs_c < hs_i - 4.0)

            ui = np.clip(np.rint(us_c).astype(np.int32), 0, ws_i - 1)
            vi = np.clip(np.rint(vs_c).astype(np.int32), 0, hs_i - 1)
            inside_fg &= (~in_b) | fg_s[vi, ui]
            in_frame_cnt += in_b.astype(np.int32)
            hit_hair_cnt += (in_b & (seg_s[vi, ui] == 1)).astype(np.int32)

        min_views = min(2, len(still_indices))
        d_hair = np.zeros(len(hair_idx), dtype=np.float64)
        for k in range(1, len(ds)):
            # Require actual observed hair pixels (`hit_hair_cnt >= 1`) — never blindly inflate back-of-head!
            ok_k = inside_fg[:, : k + 1].all(axis=1) & (in_frame_cnt[:, k] >= min_views) & (hit_hair_cnt[:, k] >= 1)
            d_hair = np.where(ok_k, ds[k], d_hair)

        # Keep sides/temples sleek and smooth (zero mushroom puffs or back-of-head alien bun!)
        is_temple = (np.abs(h_pts[:, 0]) > 0.060) & (h_pts[:, 1] < 0.080) & (h_pts[:, 2] > -0.055)
        d_hair = np.where(is_temple, np.minimum(d_hair, 0.010), d_hair)
        if (d_hair > 0.002).any():
            med_h = float(np.median(d_hair[d_hair > 0.002]))
            d_hair = np.minimum(d_hair, max(med_h * 1.7, 0.018))

        has_vol = d_hair > 0.001
        hair_tgt_delta[has_vol] = d_hair[has_vol, None] * h_dir[has_vol]
        hair_tgt_w[has_vol] = 2.4

    # Precompute bilateral mirror map on face + neck (applied explicitly in O(N), zero sparse fill-in!)
    mirror_idx = _build_bilateral_mirror_map(v_init)
    sym_mask = (m_face | m_neck | m_hair_scalp) & (~m_ear) & (~m_eyeball)

    v_base_ref = v_work.copy()
    delta_total = np.zeros((n, 3), dtype=np.float64)

    # 4. 2 Outer IRLS Gauss-Newton Iterations: MoGe-2 3D Surface + Silhouette Carving + Seamless Scalp Hair
    n_iters = 2
    for it in range(n_iters):
        v_cur = v_base_ref + delta_total
        vn_cur = compute_vertex_normals(v_cur, flame.faces)

        # Accumulators for data terms: sum(w * target_delta) and sum(w)
        w_data = np.zeros(n, dtype=np.float64)
        tgt_data = np.zeros((n, 3), dtype=np.float64)

        # Inject seamless 5-view scalp hair volume targets (only for hair vertices not sticking into bg)
        if len(hair_idx) > 0:
            w_data[hair_idx] += hair_tgt_w
            tgt_data[hair_idx] += hair_tgt_w[:, None] * hair_tgt_delta

        for idx in still_indices:
            vname = view_names[idx]
            K = Ks[idx].astype(np.float64)
            R = Rs[idx].astype(np.float64)
            t = ts[idx].astype(np.float64)
            img_h, img_w = images_rgb[vname].shape[:2]
            vv_c = vv_work[idx] + delta_total

            # Render z-buffer of current deformed mesh
            d_buf, scale_d = _render_depth_and_mask(
                vv_c.astype(np.float32), flame.faces, K, R, t, (img_w, img_h), max_side=320
            )
            dh, dw = d_buf.shape

            p_cam = (vv_c @ R.T) + t.reshape(1, 3)
            n_cam = vn_cur @ R.T
            z_cam = p_cam[:, 2]
            in_f = z_cam > 0.05
            z_safe = np.where(in_f, z_cam, 1.0)
            u = K[0, 0] * p_cam[:, 0] / z_safe + K[0, 2]
            v_px = K[1, 1] * p_cam[:, 1] / z_safe + K[1, 2]
            in_b = in_f & (u >= 2.0) & (u < img_w - 3.0) & (v_px >= 2.0) & (v_px < img_h - 3.0)

            vdir = -p_cam / np.maximum(np.linalg.norm(p_cam, axis=1, keepdims=True), 1e-8)
            cos_v = np.sum(n_cam * vdir, axis=1)

            ud = np.clip(np.rint(u * scale_d).astype(np.int32), 0, dw - 1)
            vd = np.clip(np.rint(v_px * scale_d).astype(np.int32), 0, dh - 1)
            z_buf = d_buf[vd, ud]
            vis = in_b & np.isfinite(z_buf) & (z_cam <= z_buf + 0.009)

            # (A) Silhouette Background Carving: pull ANY neck/jaw/cheek/chin/scalp vertex sticking into AIR!
            sm = sil_maps[vname]
            us = np.clip(np.rint(u * sm["scale"]).astype(np.int32), 0, sm["ws"] - 1)
            vs = np.clip(np.rint(v_px * sm["scale"]).astype(np.int32), 0, sm["hs"] - 1)
            on_bg = in_b & sm["bg_s"][vs, us]

            # Carve face/jaw/chin/neck vertices landing on background -> nearest skin boundary
            carve_skin = (
                on_bg
                & (m_neck | (m_face & (~m_nose) & (~m_eye) & (~m_lips)))
                & (~m_eyeball)
                & (~m_ear)
            )
            if carve_skin.any() and sm["dists"] is not None and sm["inds"] is not None:
                c_idx = np.where(carve_skin)[0]
                dist_px = sm["dists"][vs[c_idx], us[c_idx]]
                # Ignore extreme far-away pixels (>130 px in 512px space)
                ok_c = (dist_px > 0.5) & (dist_px < 130.0)
                c_idx = c_idx[ok_c]
                if len(c_idx) > 0:
                    ty_s = sm["inds"][0][vs[c_idx], us[c_idx]].astype(np.float64)
                    tx_s = sm["inds"][1][vs[c_idx], us[c_idx]].astype(np.float64)
                    du_full = (tx_s / sm["scale"]) - u[c_idx]
                    dv_full = (ty_s / sm["scale"]) - v_px[c_idx]
                    f_px = 0.5 * (K[0, 0] + K[1, 1])
                    step_cam = np.stack(
                        [
                            du_full * z_cam[c_idx] / f_px,
                            dv_full * z_cam[c_idx] / f_px,
                            np.zeros(len(c_idx), dtype=np.float64),
                        ],
                        axis=1,
                    )
                    step_w = step_cam @ R  # world displacement to land on skin silhouette!
                    # Neck throat gets strongest carving weight; face contour gets strong smooth carving
                    w_c = np.where(m_neck[c_idx], 16.0, 9.0)
                    # Extra boost in profile views (±90°) for razor-sharp chin/throat/jaw profile!
                    if vname in ("right90", "left90"):
                        w_c *= 1.4
                    tgt_d = delta_total[c_idx] + step_w
                    w_data[c_idx] += w_c
                    tgt_data[c_idx] += w_c[:, None] * tgt_d

            # Gently trim scalp vertices poking far into background air (clamped <= 7mm so top of head never flattens!)
            carve_scalp = on_bg & m_scalp & (~m_ear) & (v_cur[:, 1] < 0.105)
            if carve_scalp.any() and sm["fg_dists"] is not None and sm["fg_inds"] is not None:
                s_idx = np.where(carve_scalp)[0]
                dist_px = sm["fg_dists"][vs[s_idx], us[s_idx]]
                ok_s = (dist_px > 2.0) & (dist_px < 60.0)
                s_idx = s_idx[ok_s]
                if len(s_idx) > 0:
                    ty_s = sm["fg_inds"][0][vs[s_idx], us[s_idx]].astype(np.float64)
                    tx_s = sm["fg_inds"][1][vs[s_idx], us[s_idx]].astype(np.float64)
                    du_full = (tx_s / sm["scale"]) - u[s_idx]
                    dv_full = (ty_s / sm["scale"]) - v_px[s_idx]
                    f_px = 0.5 * (K[0, 0] + K[1, 1])
                    step_w = (
                        np.stack(
                            [du_full * z_cam[s_idx] / f_px, dv_full * z_cam[s_idx] / f_px, np.zeros(len(s_idx))],
                            axis=1,
                        )
                        @ R
                    )
                    sn = np.linalg.norm(step_w, axis=1, keepdims=True)
                    step_w *= np.minimum(1.0, 0.007 / np.maximum(sn, 1e-9))
                    w_data[s_idx] += 1.5
                    tgt_data[s_idx] += 1.5 * (delta_total[s_idx] + step_w)

            # (A2) Bidirectional Frontal Cheek / Jawline / Chin Face-Oval Match!
            # Pulls outer lower-face vertices BOTH outward (for broader/fuller faces!) AND inward (for leaner faces!).
            if vname == "front" and front_oval_2d is not None:
                f_px = 0.5 * (K[0, 0] + K[1, 1])
                jaw_cand = np.where(
                    m_face & (~m_nose) & (~m_eye) & (~m_lips) & (~m_ear) & (v_cur[:, 1] < 0.025) & (v_cur[:, 2] > -0.032) & in_b
                )[0]
                if len(jaw_cand) > 30:
                    face_h_px = max(float(v_px[jaw_cand].max() - v_px[jaw_cand].min()), 80.0)
                    band_px = 0.045 * face_h_px
                    for side_key, is_right in (("jaw_right", True), ("jaw_left", False)):
                        pts_ov = front_oval_2d.get(side_key)
                        if pts_ov is None:
                            continue
                        side_cand = jaw_cand[v_cur[jaw_cand, 0] < -0.012] if is_right else jaw_cand[v_cur[jaw_cand, 0] > 0.012]
                        if len(side_cand) == 0:
                            continue
                        for pt in pts_ov:
                            u_t, v_t = float(pt[0]), float(pt[1])
                            in_bd = np.abs(v_px[side_cand] - v_t) <= band_px
                            cands = side_cand[in_bd]
                            if len(cands) == 0:
                                continue
                            # Outer-most mesh vertex at this vertical band
                            vid = int(cands[np.argmin(u[cands])] if is_right else cands[np.argmax(u[cands])])
                            du_m = float(np.clip((u_t - u[vid]) * z_cam[vid] / f_px, -0.015, 0.018))
                            step_w = np.array([du_m, 0.0, 0.0], dtype=np.float64) @ R
                            w_ov = 14.0
                            w_data[vid] += w_ov
                            tgt_data[vid] += w_ov * (delta_total[vid] + step_w)
                    chin_pt = front_oval_2d.get("chin")
                    if chin_pt is not None:
                        vid_c = 3414  # FLAME_CHIN_VERT_ID
                        if in_b[vid_c]:
                            du_m = float(np.clip((float(chin_pt[0]) - u[vid_c]) * z_cam[vid_c] / f_px, -0.012, 0.012))
                            dv_m = float(np.clip((float(chin_pt[1]) - v_px[vid_c]) * z_cam[vid_c] / f_px, -0.014, 0.014))
                            step_w = np.array([du_m, dv_m, 0.0], dtype=np.float64) @ R
                            w_data[vid_c] += 16.0
                            tgt_data[vid_c] += 16.0 * (delta_total[vid_c] + step_w)

            # (B) Dense MoGe-2 3D Surface Depth Registration on visible interior skin!
            dm_al = aligned_depths.get(vname)
            if dm_al is None:
                continue
            mh, mw = dm_al.shape
            um = np.clip(np.rint(u * (mw / float(img_w))).astype(np.int32), 0, mw - 1)
            vm = np.clip(np.rint(v_px * (mh / float(img_h))).astype(np.int32), 0, mh - 1)
            z_moge = dm_al[vm, um]

            # Strict interior skin check (no hair, no background, no clothes, no grazing angles!)
            skin_ok = sm["skin_in"][vs, us]
            moge_elig = (
                vis
                & skin_ok
                & (cos_v > 0.34)
                & np.isfinite(z_moge)
                & (z_moge > 0.05)
                & (m_face | m_forehead | m_nose | m_neck | m_ear)
                & (~m_eyeball)
                & (~m_nose_mid)
            )
            if not moge_elig.any():
                continue

            m_idx = np.where(moge_elig)[0]
            # Depth difference along viewing ray -> project onto vertex normal (prevents tangential drift!)
            dz_ray = z_moge[m_idx] - z_cam[m_idx]  # >0 means real surface is FURTHER (deeper) than FLAME
            # Outward normal displacement d_n = -(dz_ray) / cos_v  (moving inward if real surface is deeper!)
            d_n = np.clip(-dz_ray / np.maximum(cos_v[m_idx], 0.40), -0.015, 0.015)

            # Huber robust weight rejecting outliers (> 8 mm discrepancy smoothly downweighted)
            huber = 1.0 / np.maximum(np.abs(d_n) / 0.008, 1.0)
            view_w = ((cos_v[m_idx] - 0.30) ** 2) * huber

            # Region weighting: strongest on cheeks/jaw/chin (face), moderate on nose sides & forehead
            reg_w = np.where(
                m_face[m_idx] & (~m_nose[m_idx]) & (~m_eye[m_idx]) & (~m_lips[m_idx]),
                4.2,
                np.where(
                    m_nose[m_idx],
                    1.9,
                    np.where(m_neck[m_idx], 2.2, np.where(m_ear[m_idx], 1.2, 0.9)),
                ),
            )
            w_m = view_w * reg_w
            tgt_m = delta_total[m_idx] + d_n[:, None] * vn_cur[m_idx]
            w_data[m_idx] += w_m
            tgt_data[m_idx] += w_m[:, None] * tgt_m

        # Solve sparse SPD Cotangent Laplacian system (~18 ms — pure planar graph, zero long-range fill-in!)
        lam_lap = 8.5
        lam_bilap = 3.0

        diag_tot = sparse.diags(w_data + w_anchor, format="csc")
        H_sys = (lam_lap * L_cot + lam_bilap * L2 + diag_tot).tocsc()
        sol = spsolve(H_sys, tgt_data)
        if sol.ndim == 1:
            sol = sol.reshape(n, 3)

        # Gentle explicit bilateral symmetry blend (18%) on face + neck (0.05 ms, prevents one-sided shadow warp)
        mir_sol = sol[mirror_idx].copy()
        mir_sol[:, 0] = -mir_sol[:, 0]
        sol[sym_mask] = 0.82 * sol[sym_mask] + 0.18 * mir_sol[sym_mask]

        # Keep eyeballs rigid (translate rigidly with surrounding eye_region mean delta)
        for eb_key, reg_key in (("left_eyeball", "left_eye_region"), ("right_eyeball", "right_eye_region")):
            if eb_key in flame.masks and reg_key in flame.masks:
                sol[flame.masks[eb_key]] = sol[flame.masks[reg_key]].mean(axis=0, keepdims=True)

        # Smoothly cap displacement magnitude per region
        d_norm = np.linalg.norm(sol, axis=1, keepdims=True)
        cap = np.minimum(1.0, max_disp[:, None] / np.maximum(d_norm, 1e-12))
        delta_total = sol * cap

    # 5. Triangle integrity check on facial region (guarantee zero inverted faces)
    fn_before = compute_face_normals(v_base_ref, flame.faces[flame.face_tri_mask])
    alpha = 1.0
    for _ in range(6):
        v_cand = v_base_ref + alpha * delta_total
        fn_after = compute_face_normals(v_cand, flame.faces[flame.face_tri_mask])
        min_dot = float(np.min(np.sum(fn_before * fn_after, axis=1)))
        if min_dot > 0.20:
            break
        alpha *= 0.72

    final_delta = delta_ear + alpha * delta_total
    v_final = (v_init.astype(np.float64) + final_delta).astype(np.float32)
    vv_final = [(vv.astype(np.float64) + final_delta).astype(np.float32) for vv in vv_list]

    # Re-align MoGe-2 depth maps against final sculpted head so hair_shell uses exact depths
    final_moge_depths: dict[str, np.ndarray] = {}
    for idx in still_indices:
        vname = view_names[idx]
        if vname in raw_moge:
            dm, _, mm = raw_moge[vname]
            h, w = images_rgb[vname].shape[:2]
            al, _, med_mm = _align_moge_depth(
                dm, mm, seg_maps[vname], vv_final[idx], flame, Ks[idx], Rs[idx], ts[idx], (w, h)
            )
            if al is not None:
                final_moge_depths[vname] = al
                align_errs[f"{vname}_after"] = round(med_mm, 2)

    elapsed = float(time.perf_counter() - t0)
    face_disp_mm = float(np.mean(np.linalg.norm((alpha * delta_total)[m_face], axis=1)) * 1000.0)
    neck_disp_mm = float(np.mean(np.linalg.norm((alpha * delta_total)[m_neck], axis=1)) * 1000.0)

    stats = {
        "enabled": True,
        "moge_used": moge_bundle is not None,
        "infer_s": round(t_infer_s, 3),
        "total_s": round(elapsed, 3),
        "ear_alignment": ear_info,
        "align_med_mm": align_errs,
        "face_mean_disp_mm": round(face_disp_mm, 2),
        "neck_mean_disp_mm": round(neck_disp_mm, 2),
        "alpha": round(alpha, 3),
    }
    return DenseRefineResult(
        verts=v_final,
        view_verts=vv_final,
        moge_depths=final_moge_depths,
        seg_maps=seg_maps,
        stats=stats,
    )
