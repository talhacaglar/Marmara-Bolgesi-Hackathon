"""Tests for S8 video frame yaw-binning, sharpness selection, and multi-view integration."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from geometry.fit import (
    ViewObservation,
    camera_matrix_from_params,
    fit_multiview_landmarks,
    project_points_np,
)
from geometry.flame import get_flame_model
from geometry.pipeline import fit_person
from geometry.tests.test_synthetic_fit import _camera_at_azimuth, _procrustes_rmse_mm
from geometry.video import (
    VideoFrameCandidate,
    select_sharpest_per_yaw_bin,
    select_video_observations,
    yaw_to_bin_deg,
)


def test_yaw_binning_and_sharpest_selection() -> None:
    assert yaw_to_bin_deg(-76.0) is None
    assert yaw_to_bin_deg(76.0) is None
    assert yaw_to_bin_deg(-72.0) == -70
    assert yaw_to_bin_deg(-3.0) == 0
    assert yaw_to_bin_deg(68.0) == 70

    candidates = [
        VideoFrameCandidate("out_left.jpg", 82.0, 999.0),
        VideoFrameCandidate("out_right.jpg", -80.0, 999.0),
        VideoFrameCandidate("bin0_blur.jpg", 1.2, 45.0),
        VideoFrameCandidate("bin0_sharp.jpg", -2.5, 310.0),
        VideoFrameCandidate("bin0_mid.jpg", 3.0, 120.0),
        VideoFrameCandidate("binm30_blur.jpg", -28.0, 80.0),
        VideoFrameCandidate("binm30_sharp.jpg", -33.0, 290.0),
        VideoFrameCandidate("binp50_sharp.jpg", 52.0, 220.0),
        VideoFrameCandidate("binp50_blur.jpg", 47.0, 60.0),
    ]
    selected = select_sharpest_per_yaw_bin(candidates)
    bins = [b for b, _ in selected]
    paths = [c.path for _, c in selected]
    assert bins == [-30, 0, 50], f"Unexpected bins: {bins}"
    assert paths == ["binm30_sharp.jpg", "bin0_sharp.jpg", "binp50_sharp.jpg"], f"Wrong sharpness picks: {paths}"


def test_synthetic_multiview_with_video_frames() -> None:
    """Verify adding 11 video views across -60..+60 deg converges fast and accurately."""
    flame = get_flame_model()
    rng = np.random.default_rng(13)
    shape_gt = np.zeros(flame.num_shape, dtype=np.float32)
    shape_gt[:25] = rng.normal(0.0, 1.5, size=25).astype(np.float32)
    verts_gt = flame.evaluate_verts_np(shape_gt)

    W_p, H_p, f_p = 1200, 1600, 2200.0
    K_p = camera_matrix_from_params(f_p, W_p, H_p)
    W_v, H_v, f_v = 720, 1280, 1100.0
    K_v = camera_matrix_from_params(f_v, W_v, H_v)

    obs: list[ViewObservation] = []
    # 3 primary photos
    for vname, az in (("front", 0.0), ("right45", -40.0), ("left45", 40.0)):
        R, t = _camera_at_azimuth(az, 0.85)
        lmk = flame.evaluate_landmarks_np(shape_gt).astype(np.float64)
        proj, z = project_points_np(lmk, K_p, R, t)
        proj += rng.normal(0.0, 0.4, size=proj.shape)
        iris_px = 0.0117 * f_p / (0.5 * float(z[-2] + z[-1]))
        obs.append(ViewObservation(vname, f"{vname}.jpg", W_p, H_p, proj.astype(np.float32), f_p, True, iris_px, iris_px))

    # 11 extra video frames across -60..+60 deg (uncalibrated focal -> focal_from_exif=False)
    for idx, az in enumerate(range(-60, 61, 12)):
        R, t = _camera_at_azimuth(float(az), 0.80)
        lmk = flame.evaluate_landmarks_np(shape_gt).astype(np.float64)
        proj, _ = project_points_np(lmk, K_v, R, t)
        proj += rng.normal(0.0, 0.6, size=proj.shape)
        obs.append(
            ViewObservation(
                f"video_{idx:03d}", f"video_{idx:03d}.jpg", W_v, H_v,
                proj.astype(np.float32), 1.2 * W_v, False,
            )
        )

    res = fit_multiview_landmarks(flame, obs)
    nose_idx = flame.masks["nose"]
    face_idx = flame.masks["face"]
    tmpl_nose = _procrustes_rmse_mm(flame.v_template, verts_gt, nose_idx)
    fit_nose = _procrustes_rmse_mm(res.verts, verts_gt, nose_idx)
    fit_face = _procrustes_rmse_mm(res.verts, verts_gt, face_idx)

    print(
        f"[synthetic-S8 14-views] nose {tmpl_nose:.2f} -> {fit_nose:.2f} mm, "
        f"face -> {fit_face:.2f} mm, runtime={res.runtime_s:.2f}s"
    )
    assert len(res.view_names) == 14
    assert fit_nose < 1.2, f"Nose error with video frames too high: {fit_nose:.2f} mm"
    assert res.runtime_s < 8.0, f"14-view fit too slow: {res.runtime_s:.2f}s"


def test_real_photo_simulated_video_selection_and_pipeline() -> None:
    """Create sharp + blurred 720p video frames from dev photos (if present) and test full S8 pipeline."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    kisi_dir = repo_root / "data" / "kisiA"
    if not (kisi_dir / "front.jpg").exists():
        print("[S8-real] skipped (no local data/kisiA)")
        return

    flame = get_flame_model()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        frame_paths: list[str] = []
        sharp_names: set[str] = set()
        for tag, fname in (("f", "front.jpg"), ("r", "obl1.jpg"), ("l", "obl2.jpg")):
            img = cv2.imread(str(kisi_dir / fname))
            # Downscale to 720p portrait (like phone video frames, EXIF stripped!)
            small = cv2.resize(img, (720, 960), interpolation=cv2.INTER_AREA)
            p_sharp = td_p / f"vid_{tag}_sharp.jpg"
            p_blur = td_p / f"vid_{tag}_blur.jpg"
            cv2.imwrite(str(p_sharp), small, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            blurred = cv2.GaussianBlur(small, (15, 15), 4.0)
            cv2.imwrite(str(p_blur), blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            frame_paths.extend([str(p_blur), str(p_sharp)])
            sharp_names.add(p_sharp.name)

        # Verify sharpness selection picks ONLY the sharp frame in every bin
        vid_obs, _, _, vmeta = select_video_observations(frame_paths, flame)
        picked_names = {Path(p).name for p in vmeta["selected_paths"]}
        print(f"[S8-real-select] bins={vmeta['bins_deg']}, blur={vmeta['blur_scores']}, picked={sorted(picked_names)}")
        assert vmeta["used"] is True
        assert vmeta["selected_frames"] == 3
        assert picked_names == sharp_names, f"Did not select sharpest frames: {picked_names} vs {sharp_names}"

        # End-to-end fit_person with photos + video_frames
        out_npz = td_p / "fit.npz"
        res = fit_person(
            images={
                "front": str(kisi_dir / "front.jpg"),
                "right45": str(kisi_dir / "obl1.jpg"),
                "left45": str(kisi_dir / "obl2.jpg"),
            },
            video_frames=frame_paths,
            out_path=str(out_npz),
        )
        q = json.loads(res["quality"])
        vnames = res["view_names"].tolist()
        print(
            f"[S8-real-pipeline] views={vnames}, video_selected={q['video']['selected_frames']}, "
            f"total_s={q['timings_s']['total']}"
        )
        assert "video_000" in vnames and "video_001" in vnames and "video_002" in vnames
        assert (td_p / "overlay_video_000.jpg").exists()
        assert q["video"]["used"] is True and q["video"]["selected_frames"] == 3


if __name__ == "__main__":
    test_yaw_binning_and_sharpest_selection()
    test_synthetic_multiview_with_video_frames()
    test_real_photo_simulated_video_selection_and_pipeline()
    print("test_video_selection: ALL PASSED")
