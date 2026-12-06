"""P2 face-oval outline term: side selection, segmentation-validated targets, synthetic jaw recovery."""

from __future__ import annotations

import math

import numpy as np

from geometry.fit import (
    MP_OVAL_IDX,
    ViewObservation,
    _oval_active,
    _oval_candidates,
    _oval_correspondences,
    camera_matrix_from_params,
    fit_multiview_landmarks,
    project_points_np,
    snap_oval_targets,
)
from geometry.flame import get_flame_model
from geometry.pipeline import CONTOUR_WEIGHT
from geometry.tests.test_synthetic_fit import _camera_at_azimuth, _procrustes_rmse_mm


def test_oval_active_sides_and_mouth() -> None:
    assert len(_oval_active(0.0, 0.0)) == 21
    right_cam = set(_oval_active(-40.0, 0.0).tolist())  # camera on person's right -> far side = person's left
    assert set(range(11, 21)) <= right_cam and not ({0, 1, 2, 3, 4} & right_cam)
    left_cam = set(_oval_active(40.0, 0.0).tolist())
    assert set(range(0, 10)) <= left_cam and not ({16, 17, 18, 19, 20} & left_cam)
    assert len(_oval_active(80.0, 0.0)) == 0
    assert not (set(range(5, 16)) & set(_oval_active(0.0, 0.8).tolist()))  # open mouth drops lower jaw/chin
    assert MP_OVAL_IDX[10] == 152 and MP_OVAL_IDX[0] == 234 and MP_OVAL_IDX[20] == 454


def test_snap_oval_targets_agree_drop_and_far_silhouette() -> None:
    H, W = 800, 800
    c = np.array([400.0, 380.0])
    yy, xx = np.mgrid[0:H, 0:W]
    a, b = 200.0, 260.0
    seg = np.zeros((H, W), np.uint8)
    seg[((xx - c[0]) / a) ** 2 + ((yy - c[1]) / b) ** 2 <= 1.0] = 3  # face skin on background
    ang = np.pi - np.arange(21) * np.pi / 20.0  # person's right (image left) -> chin -> person's left

    def on_ellipse(scale: np.ndarray) -> np.ndarray:
        r = 1.0 / np.sqrt((np.cos(ang) / a) ** 2 + (np.sin(ang) / b) ** 2)
        return c + (scale * r)[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)

    # Front view, MP 1 % inside the outline -> accepted at the midpoint
    tg = snap_oval_targets(on_ellipse(np.full(21, 0.99)), c, seg, 0.0)
    assert np.isfinite(tg[:, 0]).all()
    # Front view, MP 25 % inside -> no agreement -> dropped
    tg = snap_oval_targets(on_ellipse(np.full(21, 0.75)), c, seg, 0.0)
    assert not np.isfinite(tg[:, 0]).any()
    # Oblique (camera on person's right): far side (person's left, idx 11..20) MP tucked in 25 %,
    # boundary is background -> target snaps to the segmentation silhouette.
    sc = np.full(21, 0.99)
    sc[11:21] = 0.75
    tg = snap_oval_targets(on_ellipse(sc), c, seg, -40.0)
    far = [k for k in range(11, 21) if np.isfinite(tg[k, 0])]
    assert len(far) >= 8
    full = on_ellipse(np.ones(21))
    for k in far:
        assert np.linalg.norm(tg[k] - full[k]) < 4.0


def _synthetic_jaw_case(flame, cand, jaw_idx, seed: int, w: float) -> tuple[float, float, float, float]:
    Wd, Hd, f = 1200, 1600, 2200.0
    K = camera_matrix_from_params(f, Wd, Hd)
    rng = np.random.default_rng(seed)
    shape_gt = np.zeros(flame.num_shape, np.float32)
    shape_gt[:30] = rng.normal(0.0, 1.6, 30).astype(np.float32)
    v_gt = flame.evaluate_verts_np(shape_gt)
    ang = np.pi - np.arange(21) * np.pi / 20.0
    obs = []
    for name, az, dist in (("front", 0.0, 0.85), ("right45", -40.0, 0.88), ("left45", 40.0, 0.82)):
        R, t = _camera_at_azimuth(az, dist)
        lmk = flame.landmarks_from_verts_np(v_gt).astype(np.float64)
        p2, _ = project_points_np(lmk, K, R, t)
        center = p2.mean(axis=0)
        far = center + 2000.0 * np.stack([np.cos(ang), np.sin(ang)], 1)
        targets = np.full((21, 2), np.nan)
        for k in range(21):
            vidx, _, _ = _oval_correspondences(v_gt, R, t, f, K[0, 2], K[1, 2], far, np.array([k]), cand, center)
            if vidx.size:
                targets[k] = project_points_np(v_gt[vidx].astype(np.float64), K, R, t)[0][0]
        obs.append(ViewObservation(name, f"{name}.jpg", Wd, Hd, p2.astype(np.float32), f, True, contour_2d=targets))
    base = fit_multiview_landmarks(flame, obs)
    withc = fit_multiview_landmarks(flame, obs, w_contour=w)
    return (
        _procrustes_rmse_mm(base.verts, v_gt, jaw_idx),
        _procrustes_rmse_mm(withc.verts, v_gt, jaw_idx),
        float(np.mean(list(base.contour_error_px.values()))),
        float(np.mean(list(withc.contour_error_px.values()))),
    )


def test_synthetic_outline_improves_jaw() -> None:
    """Perfect inner landmarks + perfect outline targets (front, +-40 deg).

    A 2D outline does not pin the jaw's depth, so per identity the 3D jaw can get worse even
    when the outline fits (seed 5: 3.9 -> 5.1 mm at w=0.2). These are all four seeds tried,
    none dropped. We assert what holds: the outline error falls sharply for every identity and
    the jaw error falls on average, with no identity more than doubling. With the stiffer identity
    prior (lam_shape 1.35e-4, 25 free modes) the outline falls 40-47 % at w=0.2 (it fell >50 % with
    the old prior) while the mean jaw error still drops 5.1 -> 3.9 mm, hence the 0.65 bound.
    """
    flame = get_flame_model()
    cand = _oval_candidates(flame)
    lips_y = flame.v_template[flame.masks["lips"], 1].mean()
    jaw_idx = cand[flame.v_template[cand, 1] < lips_y]
    rows = [_synthetic_jaw_case(flame, cand, jaw_idx, seed, CONTOUR_WEIGHT) for seed in (21, 5, 8, 13)]
    for e0, e1, o0, o1 in rows:
        assert math.isfinite(e1)
        assert o1 < 0.65 * o0, (o0, o1)
        assert e1 < 2.0 * e0, (e0, e1)
    assert np.mean([r[1] for r in rows]) < np.mean([r[0] for r in rows]), rows
