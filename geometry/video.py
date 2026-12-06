"""Video frame selection by 10-degree yaw bins and face-crop sharpness (S8)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .fit import ViewObservation
from .flame import FlameModel
from .landmarks import ImageInfo, LandmarkDetection, detect_landmarks, load_image_info


@dataclass
class VideoFrameCandidate:
    path: str
    yaw_deg: float          # FLAME/camera azimuth sign: -70..0 (right), 0..+70 (left)
    blur_score: float       # resolution-normalized Laplacian variance on 256x256 face crop
    mouth_open_score: float = 0.0
    detection: Optional[LandmarkDetection] = None


def yaw_to_bin_deg(
    yaw_deg: float,
    bin_size_deg: float = 10.0,
    min_yaw_deg: float = -70.0,
    max_yaw_deg: float = 70.0,
) -> Optional[int]:
    """Map yaw angle (deg) to nearest 10-deg bin center in [min_yaw_deg, max_yaw_deg].

    Returns None if yaw lies outside [min_yaw_deg - bin/2, max_yaw_deg + bin/2].
    """
    half = 0.5 * bin_size_deg
    if yaw_deg < min_yaw_deg - half or yaw_deg > max_yaw_deg + half:
        return None
    b = int(round(yaw_deg / bin_size_deg) * bin_size_deg)
    b = max(int(min_yaw_deg), min(int(max_yaw_deg), b))
    return b


def select_sharpest_per_yaw_bin(
    candidates: list[VideoFrameCandidate],
    bin_size_deg: float = 10.0,
    min_yaw_deg: float = -70.0,
    max_yaw_deg: float = 70.0,
) -> list[tuple[int, VideoFrameCandidate]]:
    """Pick the single sharpest frame (`argmax blur_score`) for each populated 10-deg yaw bin.

    Returns list of `(bin_center_deg, candidate)` sorted from `min_yaw_deg` to `max_yaw_deg`.
    """
    best_by_bin: dict[int, VideoFrameCandidate] = {}
    for cand in candidates:
        if not np.isfinite(cand.yaw_deg) or not np.isfinite(cand.blur_score):
            continue
        b = yaw_to_bin_deg(cand.yaw_deg, bin_size_deg, min_yaw_deg, max_yaw_deg)
        if b is None:
            continue
        prev = best_by_bin.get(b)
        if prev is None or cand.blur_score > prev.blur_score:
            best_by_bin[b] = cand

    return sorted(best_by_bin.items(), key=lambda kv: kv[0])


def _estimate_yaw_fallback(det: LandmarkDetection) -> Optional[float]:
    """Estimate yaw in FLAME azimuth convention (-=right side, +=left side) if MP matrix missing."""
    if det.mp_yaw_deg is not None:
        # MediaPipe +yaw corresponds to person turning nose right (camera on person's right = -azimuth)
        return float(-det.mp_yaw_deg)
    if det.landmarks_2d is None or len(det.landmarks_2d) < 455:
        return None
    pts = det.landmarks_2d
    d_right = float(np.linalg.norm(pts[4] - pts[234]))
    d_left = float(np.linalg.norm(pts[4] - pts[454]))
    denom = max(d_right + d_left, 1e-6)
    ratio = np.clip((d_left - d_right) / denom, -0.95, 0.95)
    return float(np.degrees(np.arcsin(ratio)))


def select_video_observations(
    video_frames: list[str],
    flame: FlameModel,
    assets_dir: Optional[Path | str] = None,
    bin_size_deg: float = 10.0,
    min_yaw_deg: float = -70.0,
    max_yaw_deg: float = 70.0,
) -> tuple[
    list[ViewObservation],
    dict[str, ImageInfo],
    dict[str, LandmarkDetection],
    dict[str, object],
]:
    """Scan extracted video frames, pick sharpest per 10-deg yaw bin, and build ViewObservations.

    Keeps only winning frames decoded in memory so large frame folders use minimal RAM.
    """
    t0 = time.perf_counter()
    candidates: list[VideoFrameCandidate] = []
    unreadable = 0
    no_face = 0

    for fpath in video_frames:
        try:
            info = load_image_info(fpath)
        except Exception:
            unreadable += 1
            continue
        det = detect_landmarks(info.rgb, assets_dir=assets_dir)
        if not det.detected or det.landmarks_2d is None:
            no_face += 1
            continue
        yaw = _estimate_yaw_fallback(det)
        if yaw is None:
            no_face += 1
            continue
        candidates.append(
            VideoFrameCandidate(
                path=info.path,
                yaw_deg=yaw,
                blur_score=det.blur_score,
                mouth_open_score=det.mouth_open_score,
                detection=det,
            )
        )

    selected = select_sharpest_per_yaw_bin(
        candidates,
        bin_size_deg=bin_size_deg,
        min_yaw_deg=min_yaw_deg,
        max_yaw_deg=max_yaw_deg,
    )

    observations: list[ViewObservation] = []
    loaded_images: dict[str, ImageInfo] = {}
    detections: dict[str, LandmarkDetection] = {}
    selected_paths: list[str] = []
    selected_bins: list[int] = []
    selected_blur: list[float] = []

    for idx, (bin_deg, cand) in enumerate(selected):
        vname = f"video_{idx:03d}"
        info = load_image_info(cand.path)
        det = cand.detection
        assert det is not None and det.landmarks_2d is not None

        lmk_107 = det.landmarks_2d[flame.mp_indices]
        observations.append(
            ViewObservation(
                name=vname,
                image_path=info.path,
                width=info.width,
                height=info.height,
                landmarks_107=lmk_107,
                focal_init_px=info.focal_init_px,
                focal_from_exif=info.focal_from_exif,
                iris_right_px=det.iris_right_px,
                iris_left_px=det.iris_left_px,
                mouth_open_score=det.mouth_open_score,
                source="mp",
            )
        )
        loaded_images[vname] = info
        detections[vname] = det
        selected_paths.append(info.path)
        selected_bins.append(int(bin_deg))
        selected_blur.append(round(float(cand.blur_score), 1))

    runtime_s = float(time.perf_counter() - t0)
    meta: dict[str, object] = {
        "used": len(observations) > 0,
        "total_frames": len(video_frames),
        "detected_frames": len(candidates),
        "unreadable_frames": unreadable,
        "no_face_frames": no_face,
        "selected_frames": len(observations),
        "selected_paths": selected_paths,
        "bins_deg": selected_bins,
        "blur_scores": selected_blur,
        "runtime_s": round(runtime_s, 3),
    }
    return observations, loaded_images, detections, meta
