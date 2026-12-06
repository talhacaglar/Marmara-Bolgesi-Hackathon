"""Synthetic multi-view tests for S1 FLAME fitting.

Projects known random non-mean FLAME heads with known perspective cameras
(front, right45, left45), adds realistic corruptions (far-side occlusion noise
at ±45 deg, mild per-view expression, open mouth), fits with S1, and verifies
3D vertex error (face and nose), reprojection error, and 11.7 mm iris scale check.
"""

from __future__ import annotations

import math

import numpy as np

from geometry.fit import (
    ViewObservation,
    camera_matrix_from_params,
    fit_multiview_landmarks,
    project_points_np,
)
from geometry.flame import FlameModel, get_flame_model


def _camera_at_azimuth(
    azimuth_deg: float, distance_m: float, pitch_deg: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Build OpenCV (R, t) for a camera orbiting FLAME head at `azimuth_deg` and `distance_m`.

    azimuth_deg = 0 -> front, -40 -> right45 (camera on -x), +40 -> left45 (camera on +x).
    """
    phi = math.radians(azimuth_deg)
    c, s = math.cos(phi), math.sin(phi)
    R_yaw = np.array([[c, 0.0, -s], [0.0, -1.0, 0.0], [-s, 0.0, -c]], dtype=np.float64)
    if abs(pitch_deg) > 1e-6:
        p = math.radians(pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
        R = R_pitch @ R_yaw
    else:
        R = R_yaw
    t = np.array([0.0, 0.0, distance_m], dtype=np.float64)
    return R, t


def _procrustes_rmse_mm(v_pred: np.ndarray, v_gt: np.ndarray, idx: np.ndarray) -> float:
    """Rigid-aligned (rotation+translation, NO scale) RMSE in mm on vertex subset `idx`."""
    P = v_pred[idx].astype(np.float64)
    Q = v_gt[idx].astype(np.float64)
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    P_aligned = Pc @ R.T + Q.mean(axis=0)
    err = np.linalg.norm(P_aligned - Q, axis=1)
    return float(np.sqrt(np.mean(err ** 2)) * 1000.0)


def test_synthetic_multiview_recovery() -> None:
    """Verify multi-view fit reduces face & nose 3D vertex error across distinct random heads."""
    flame: FlameModel = get_flame_model()
    face_idx = flame.masks["face"]
    nose_idx = flame.masks["nose"]

    W, H = 1200, 1600
    f_gt = 2200.0
    K_gt = camera_matrix_from_params(f_gt, W, H)
    view_specs = [
        ("front", 0.0, 0.85, 2.0),
        ("right45", -40.0, 0.88, -1.5),
        ("left45", 40.0, 0.82, 1.0),
    ]

    for seed in (7, 13):
        rng = np.random.default_rng(seed)
        shape_gt = np.zeros(flame.num_shape, dtype=np.float32)
        shape_gt[:25] = rng.normal(0.0, 1.5, size=25).astype(np.float32)
        verts_gt = flame.evaluate_verts_np(shape_gt)

        tmpl_face_err = _procrustes_rmse_mm(flame.v_template, verts_gt, face_idx)
        tmpl_nose_err = _procrustes_rmse_mm(flame.v_template, verts_gt, nose_idx)

        # Mild per-view expression in front view + occluded far-side perturbations in ±45 deg views
        expr_v0 = np.zeros(flame.num_expr, dtype=np.float32)
        expr_v0[:4] = np.array([0.8, -0.4, 0.2, 0.2], dtype=np.float32)

        observations: list[ViewObservation] = []
        for idx, (vname, az, dist, pitch) in enumerate(view_specs):
            R_gt, t_gt = _camera_at_azimuth(az, dist, pitch)
            expr_v = expr_v0 if idx == 0 else np.zeros(flame.num_expr, dtype=np.float32)
            lmk_3d = flame.evaluate_landmarks_np(shape_gt, expr_v).astype(np.float64)
            proj, z = project_points_np(lmk_3d, K_gt, R_gt, t_gt)
            proj_noisy = proj + rng.normal(0.0, 0.4, size=proj.shape)

            # Corrupt genuinely occluded far-side landmarks (far eye/brow/ala) by 30 px in ±45 deg views
            if az < -25.0:
                far = (~flame.is_nose_midline) & (lmk_3d[:, 0] > 0.015)
                proj_noisy[far] += rng.normal(30.0, 5.0, size=(int(far.sum()), 2))
            elif az > 25.0:
                far = (~flame.is_nose_midline) & (lmk_3d[:, 0] < -0.015)
                proj_noisy[far] += rng.normal(-30.0, 5.0, size=(int(far.sum()), 2))

            z_eye = 0.5 * float(z[-2] + z[-1])
            iris_px = 0.0117 * f_gt / z_eye

            observations.append(
                ViewObservation(
                    name=vname,
                    image_path=f"synthetic_{vname}.jpg",
                    width=W,
                    height=H,
                    landmarks_107=proj_noisy.astype(np.float32),
                    focal_init_px=f_gt * 1.05,
                    focal_from_exif=True,
                    iris_right_px=iris_px,
                    iris_left_px=iris_px,
                )
            )

        res = fit_multiview_landmarks(flame, observations)
        fit_face_err = _procrustes_rmse_mm(res.verts, verts_gt, face_idx)
        fit_nose_err = _procrustes_rmse_mm(res.verts, verts_gt, nose_idx)

        print(
            f"[synthetic seed={seed}] face {tmpl_face_err:.2f} -> {fit_face_err:.2f} mm; "
            f"nose {tmpl_nose_err:.2f} -> {fit_nose_err:.2f} mm; "
            f"reproj={ {k: v['non_mouth_mean_px'] for k, v in res.reproj_error_px.items()} }; "
            f"iris={res.iris_scale_check['mean_est_mm']} mm; time={res.runtime_s:.2f}s"
        )

        assert fit_face_err < tmpl_face_err * 0.80, f"Face error did not drop: {fit_face_err:.2f} vs {tmpl_face_err:.2f}"
        assert fit_nose_err < tmpl_nose_err * 0.65, f"Nose error did not drop: {fit_nose_err:.2f} vs {tmpl_nose_err:.2f}"
        assert fit_nose_err < 1.5, f"Expected synthetic nose RMSE < 1.5 mm, got {fit_nose_err:.2f} mm"
        for vname, errs in res.reproj_error_px.items():
            assert errs["non_mouth_mean_px"] < 4.5, f"{vname} reprojection too high: {errs}"
            assert errs["nose_mean_px"] < 4.5, f"{vname} nose reprojection too high: {errs}"
        assert res.iris_scale_check["mean_est_mm"] is not None
        assert abs(float(res.iris_scale_check["mean_est_mm"]) - 11.7) < 1.0


def test_mouth_excluded_from_shape_solve() -> None:
    """Strongly corrupt mouth landmarks and verify neutral shape is identically unaffected."""
    flame = get_flame_model()
    W, H = 1000, 1200
    f_gt = 1800.0
    K_gt = camera_matrix_from_params(f_gt, W, H)
    R_gt, t_gt = _camera_at_azimuth(0.0, 0.85)
    lmk_3d = flame.evaluate_landmarks_np(np.zeros(flame.num_shape, dtype=np.float32)).astype(np.float64)
    proj_clean, _ = project_points_np(lmk_3d, K_gt, R_gt, t_gt)

    proj_mouth_open = proj_clean.copy()
    proj_mouth_open[flame.is_mouth, 1] += 40.0

    obs_clean = [ViewObservation("front", "a.jpg", W, H, proj_clean.astype(np.float32), f_gt, True)]
    obs_open = [ViewObservation("front", "a.jpg", W, H, proj_mouth_open.astype(np.float32), f_gt, True)]

    res_clean = fit_multiview_landmarks(flame, obs_clean)
    res_open = fit_multiview_landmarks(flame, obs_open)

    diff_mm = float(np.linalg.norm(res_clean.verts - res_open.verts, axis=1).max() * 1000.0)
    print(f"[mouth-exclusion] max neutral vertex diff under 40px mouth shift: {diff_mm:.6f} mm")
    assert diff_mm < 1e-4, f"Mouth leaked into neutral shape: {diff_mm:.6f} mm"


if __name__ == "__main__":
    test_synthetic_multiview_recovery()
    test_mouth_excluded_from_shape_solve()
    print("test_synthetic_fit: ALL PASSED")
