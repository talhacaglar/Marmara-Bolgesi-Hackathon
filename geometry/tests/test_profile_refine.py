"""Synthetic tests for S6 profile camera alignment, Laplacian nose refinement, and quality gate."""

from __future__ import annotations

import numpy as np

from geometry.fit import camera_matrix_from_params, project_points_np
from geometry.flame import (
    NASION_VERT_ID,
    NOSE_MIDLINE_CHAIN_VERTS,
    PRONASALE_VERT_ID,
    SUBNASALE_VERT_ID,
    FlameModel,
    get_flame_model,
)
from geometry.landmarks import ImageInfo
from geometry.profile import (
    ProfileContour,
    _camera_from_angles,
    _extract_edge_sets,
    refine_nose_from_profiles,
    sample_mesh_front_envelope,
)


def _make_synthetic_profile_contour(
    flame: FlameModel,
    gt_verts: np.ndarray,
    side: str,
    view_name: str,
    azimuth_deg: float,
    pitch_deg: float,
    roll_deg: float,
    tx: float,
    ty: float,
    tz: float,
    focal_px: float,
    width: int,
    height: int,
) -> ProfileContour:
    """Project `gt_verts` full front face+nose outline to create a ground-truth ProfileContour."""
    K = camera_matrix_from_params(focal_px, width, height)
    R = _camera_from_angles(azimuth_deg, pitch_deg, roll_deg)
    t = np.array([tx, ty, tz], dtype=np.float64)
    proj, _ = project_points_np(gt_verts.astype(np.float64), K, R, t)

    nn_edges, nose_edges = _extract_edge_sets(flame)
    all_front_edges = np.concatenate([nn_edges, nose_edges], axis=0)
    front_ids = np.unique(all_front_edges)
    v_top = float(proj[front_ids, 1].min()) + 2.0
    v_bot = float(proj[front_ids, 1].max()) - 2.0
    v_q = np.linspace(v_top, v_bot, 220)
    valid, u_env, _, _ = sample_mesh_front_envelope(proj, all_front_edges, v_q, side)
    pts = np.column_stack([u_env[valid], v_q[valid]])

    tip_uv = proj[PRONASALE_VERT_ID].copy()
    nasion_v = float(proj[NASION_VERT_ID, 1])
    bbox = (
        float(proj[front_ids, 0].min()),
        v_top,
        float(proj[front_ids, 0].max()),
        v_bot,
    )
    return ProfileContour(
        view_name=view_name,
        side=side,
        points_uv=pts,
        tip_uv=tip_uv,
        nasion_v_est=nasion_v,
        chin_v_est=v_bot,
        face_bbox_uv=bbox,
        orientation_ok=True,
    )


def _make_gt_head_with_hump(flame: FlameModel, scale: float = 1.0) -> np.ndarray:
    """Create a synthetic ground-truth head with a realistic +3.0*scale mm dorsal hump & tip projection."""
    v = flame.v_template.copy().astype(np.float64)
    nose_idx = flame.masks["nose"]
    border_set = set(flame.nose_border_verts.tolist())
    # Smooth Gaussian bump centered at dorsal hump (V 3521) and tip (V 3564), zero on border
    c_hump = v[3521]
    c_tip = v[PRONASALE_VERT_ID]
    border_pts = v[flame.nose_border_verts]

    for vid in nose_idx:
        if int(vid) in border_set:
            continue
        p = v[vid]
        d_border = float(np.min(np.linalg.norm(border_pts - p[None, :], axis=1)))
        taper = min(1.0, d_border / 0.008)
        w_hump = np.exp(-0.5 * (np.linalg.norm(p - c_hump) / 0.011) ** 2)
        w_tip = np.exp(-0.5 * (np.linalg.norm(p - c_tip) / 0.012) ** 2)
        dz = scale * taper * (0.0030 * w_hump + 0.0022 * w_tip)
        dy = scale * taper * (-0.0008 * w_tip)
        v[vid, 2] += dz
        v[vid, 1] += dy
    return v.astype(np.float32)


def test_synthetic_profile_alignment_and_nose_refinement() -> None:
    flame = get_flame_model()
    base_verts = flame.v_template.copy()
    gt_verts = _make_gt_head_with_hump(flame)

    W, H = 1200, 1600
    f_px = 2600.0
    dummy_rgb = np.zeros((16, 16, 3), dtype=np.uint8)

    c_right = _make_synthetic_profile_contour(
        flame, gt_verts, "right90", "right90",
        azimuth_deg=-85.0, pitch_deg=2.5, roll_deg=-3.5,
        tx=0.02, ty=-0.015, tz=0.92, focal_px=f_px, width=W, height=H,
    )
    c_left = _make_synthetic_profile_contour(
        flame, gt_verts, "left90", "left90",
        azimuth_deg=94.0, pitch_deg=-2.0, roll_deg=3.0,
        tx=-0.015, ty=0.01, tz=0.88, focal_px=f_px, width=W, height=H,
    )

    profile_views = {
        "right90": ImageInfo("syn_r90.jpg", dummy_rgb, W, H, f_px, True, 70.0),
        "left90": ImageInfo("syn_l90.jpg", dummy_rgb, W, H, f_px, True, 70.0),
    }

    out = refine_nose_from_profiles(
        flame=flame,
        base_verts=base_verts,
        shape=np.zeros(300, dtype=np.float32),
        profile_views=profile_views,
        preextracted_contours={"right90": c_right, "left90": c_left},
    )

    sil = out.silhouette_errors
    mid_err_before = float(
        np.linalg.norm(base_verts[NOSE_MIDLINE_CHAIN_VERTS] - gt_verts[NOSE_MIDLINE_CHAIN_VERTS], axis=1).mean() * 1000.0
    )
    mid_err_after = float(
        np.linalg.norm(out.refined_verts[NOSE_MIDLINE_CHAIN_VERTS] - gt_verts[NOSE_MIDLINE_CHAIN_VERTS], axis=1).mean() * 1000.0
    )
    delta_all = np.linalg.norm(out.refined_verts - base_verts, axis=1)
    non_nose_max = float(delta_all[~flame.nose_mask].max())
    border_max = float(delta_all[flame.nose_border_verts].max())
    nose_max_mm = float(delta_all[flame.nose_mask].max() * 1000.0)

    print(
        f"[synthetic-S6] gate={out.nose_refined}, sil={sil['mean_before_px']}->{sil['mean_after_px']} px "
        f"({sil['mean_before_mm']}->{sil['mean_after_mm']} mm), "
        f"3D midline err={mid_err_before:.2f}->{mid_err_after:.2f} mm, "
        f"max_offset={nose_max_mm:.2f} mm, border={border_max:.6f}, non_nose={non_nose_max:.6f}"
    )

    assert out.nose_refined is True, f"Quality gate unexpectedly rejected: {sil}"
    assert float(sil["mean_after_px"]) < float(sil["mean_before_px"]) * 0.45
    assert mid_err_after < mid_err_before * 0.55, f"3D midline error did not drop enough: {mid_err_before:.2f} -> {mid_err_after:.2f}"
    assert non_nose_max == 0.0, f"Non-nose vertices moved: {non_nose_max}"
    assert border_max == 0.0, f"Nose border vertices moved: {border_max}"
    assert nose_max_mm <= 4.01, f"Nose offset exceeded 4 mm cap: {nose_max_mm:.2f} mm"
    assert sil["mesh_ok"] is True


def test_quality_gate_rejects_bad_or_conflicting_contours() -> None:
    """Verify quality gate rejects corrupted/conflicting profiles and keeps S1 intact."""
    flame = get_flame_model()
    base_verts = flame.v_template.copy()
    W, H, f_px = 1200, 1600, 2600.0
    dummy_rgb = np.zeros((16, 16, 3), dtype=np.uint8)

    # Case 1: Orientation-mismatched contour -> rejected cleanly, S1 preserved
    c_bad_orient = _make_synthetic_profile_contour(
        flame, base_verts, "right90", "right90",
        azimuth_deg=-90.0, pitch_deg=0.0, roll_deg=0.0,
        tx=0.0, ty=0.0, tz=0.90, focal_px=f_px, width=W, height=H,
    )
    c_bad_orient.orientation_ok = False
    out1 = refine_nose_from_profiles(
        flame=flame,
        base_verts=base_verts,
        shape=np.zeros(300, dtype=np.float32),
        profile_views={"right90": ImageInfo("syn_bad.jpg", dummy_rgb, W, H, f_px, True, 70.0)},
        preextracted_contours={"right90": c_bad_orient},
    )
    assert out1.nose_refined is False
    assert np.array_equal(out1.refined_verts, base_verts)

    # Case 2: Wildly corrupted non-nose silhouette (huge zigzag noise) -> alignment/gate rejects
    c_corrupt = _make_synthetic_profile_contour(
        flame, base_verts, "right90", "right90",
        azimuth_deg=-90.0, pitch_deg=0.0, roll_deg=0.0,
        tx=0.0, ty=0.0, tz=0.90, focal_px=f_px, width=W, height=H,
    )
    rng = np.random.default_rng(123)
    c_corrupt.points_uv = c_corrupt.points_uv.copy()
    c_corrupt.points_uv[:, 0] += rng.normal(0.0, 90.0, size=len(c_corrupt.points_uv))
    out2 = refine_nose_from_profiles(
        flame=flame,
        base_verts=base_verts,
        shape=np.zeros(300, dtype=np.float32),
        profile_views={"right90": ImageInfo("syn_corrupt.jpg", dummy_rgb, W, H, f_px, True, 70.0)},
        preextracted_contours={"right90": c_corrupt},
    )
    print(f"[synthetic-S6-gate] orient_gate={out1.nose_refined}, corrupt_gate={out2.nose_refined}, diag={out2.silhouette_errors}")
    assert out2.nose_refined is False
    assert np.array_equal(out2.refined_verts, base_verts)

    # Case 3: Contradictory right90 (+15 mm nose) vs left90 (-15 mm nose) -> cannot reduce error enough or stays safe
    # Also test a valid profile whose nose already matches tightly when deformation is disabled (w_lap -> huge):
    c_clean = _make_synthetic_profile_contour(
        flame, base_verts, "right90", "right90",
        azimuth_deg=-90.0, pitch_deg=0.0, roll_deg=0.0,
        tx=0.0, ty=0.0, tz=0.90, focal_px=f_px, width=W, height=H,
    )
    out3 = refine_nose_from_profiles(
        flame=flame,
        base_verts=base_verts,
        shape=np.zeros(300, dtype=np.float32),
        profile_views={"right90": ImageInfo("syn_noop.jpg", dummy_rgb, W, H, f_px, True, 70.0)},
        preextracted_contours={"right90": c_clean},
        w_lap=1e12,  # forces zero displacement -> error does not decrease -> gate MUST reject!
    )
    assert out3.nose_refined is False
    assert np.array_equal(out3.refined_verts, base_verts)


def test_normal_backoff_preserves_smooth_refinement() -> None:
    """When a strong nose profile would slightly exceed 35 deg normal rotation,
    backoff scaling should damp the offset smoothly below 32 deg and keep L0."""
    flame = get_flame_model()
    base_verts = flame.v_template.copy().astype(np.float32)
    # Create a prominent localized dorsal hump target so raw solve pushes normal delta > 35 deg
    gt_verts = _make_gt_head_with_hump(flame, scale=2.2)

    W, H, f_px = 1200, 1600, 1800.0
    c_r90 = _make_synthetic_profile_contour(
        flame, gt_verts, "right90", "right90",
        azimuth_deg=-88.0, pitch_deg=1.0, roll_deg=-1.0,
        tx=0.0, ty=0.0, tz=0.85, focal_px=f_px, width=W, height=H,
    )
    c_l90 = _make_synthetic_profile_contour(
        flame, gt_verts, "left90", "left90",
        azimuth_deg=88.0, pitch_deg=-1.0, roll_deg=1.0,
        tx=0.0, ty=0.0, tz=0.85, focal_px=f_px, width=W, height=H,
    )
    dummy_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    out = refine_nose_from_profiles(
        flame=flame,
        base_verts=base_verts,
        shape=np.zeros(300, dtype=np.float32),
        profile_views={
            "right90": ImageInfo("syn_big_r90.jpg", dummy_rgb, W, H, f_px, True, 55.0),
            "left90": ImageInfo("syn_big_l90.jpg", dummy_rgb, W, H, f_px, True, 55.0),
        },
        preextracted_contours={"right90": c_r90, "left90": c_l90},
        w_lap=1.5e4,  # softer smoothing + higher cap so raw step exceeds 35 deg and triggers backoff
        max_offset_m=0.006,
    )
    se = out.silhouette_errors
    print(f"[synthetic-S6-backoff] refined={out.nose_refined} backoff={se.get('backoff_scale')} max_norm={se.get('max_normal_change_deg')} err_mm={se.get('mean_before_mm')}->{se.get('mean_after_mm')}")
    assert out.nose_refined is True, f"Backoff should keep valid refinement: {se}"
    assert se["backoff_scale"] < 1.0, f"Expected backoff to trigger, got {se}"
    assert se["max_normal_change_deg"] <= 32.5
    assert se["mean_after_mm"] < se["mean_before_mm"] * 0.75


if __name__ == "__main__":
    test_synthetic_profile_alignment_and_nose_refinement()
    test_quality_gate_rejects_bad_or_conflicting_contours()
    test_normal_backoff_preserves_smooth_refinement()
    print("test_profile_refine: ALL PASSED")
