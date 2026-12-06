"""Image loading (EXIF orientation + focal length) and MediaPipe Face Landmarker wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps

from .flame import DEFAULT_ASSETS_DIR


FULL_FRAME_DIAG_MM = float(np.hypot(36.0, 24.0))  # 43.2666153 mm


@dataclass
class ImageInfo:
    path: str
    rgb: np.ndarray  # (H, W, 3) uint8, EXIF-transposed
    width: int
    height: int
    focal_init_px: float
    focal_from_exif: bool
    focal_35mm: Optional[float]


@dataclass
class LandmarkDetection:
    detected: bool
    landmarks_2d: Optional[np.ndarray]  # (478, 2) float32 in pixels
    mp_yaw_deg: Optional[float]
    mp_pitch_deg: Optional[float]
    mp_roll_deg: Optional[float]
    iris_right_px: Optional[float]  # person's right eye (image left, MP 469-471)
    iris_left_px: Optional[float]   # person's left  eye (image right, MP 474-476)
    mouth_open_score: float
    blur_score: float
    face_bbox: Optional[tuple[int, int, int, int]]  # (x0, y0, x1, y1)


def _extract_focal_35mm(im: Image.Image) -> Optional[float]:
    try:
        exif = im.getexif()
        if not exif:
            return None
        ifd = exif.get_ifd(34665) if hasattr(exif, "get_ifd") else {}
        f35 = ifd.get(41989) or exif.get(41989)
        if f35 is None:
            return None
        val = float(f35)
        if 8.0 <= val <= 400.0:
            return val
    except Exception:
        return None
    return None


def load_image_info(path: str | Path) -> ImageInfo:
    """Load RGB image with EXIF transpose and extract EXIF focal length if present."""
    path_str = str(path)
    with Image.open(path_str) as im:
        f35 = _extract_focal_35mm(im)
        im_upright = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(im_upright, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if f35 is not None:
        diag = float(np.hypot(w, h))
        focal_px = f35 * diag / FULL_FRAME_DIAG_MM
        focal_from_exif = True
    else:
        focal_px = 1.2 * float(w)
        focal_from_exif = False
    return ImageInfo(
        path=path_str,
        rgb=rgb,
        width=w,
        height=h,
        focal_init_px=float(focal_px),
        focal_from_exif=focal_from_exif,
        focal_35mm=f35,
    )


_LANDMARKER_CACHE: dict[Path, mp_vision.FaceLandmarker] = {}


def get_face_landmarker(assets_dir: Optional[Path | str] = None) -> mp_vision.FaceLandmarker:
    """Return cached MediaPipe FaceLandmarker instance."""
    base = (Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR).resolve()
    model_path = base / "face_landmarker.task"
    if model_path not in _LANDMARKER_CACHE:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        _LANDMARKER_CACHE[model_path] = mp_vision.FaceLandmarker.create_from_options(opts)
    return _LANDMARKER_CACHE[model_path]


def _euler_from_mp_matrix(M: np.ndarray) -> tuple[float, float, float]:
    """Extract approximate (yaw, pitch, roll) in degrees from MediaPipe 4x4 transform."""
    R = M[:3, :3]
    yaw = float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))
    pitch = float(np.degrees(np.arcsin(np.clip(-R[1, 2], -1.0, 1.0))))
    roll = float(np.degrees(np.arctan2(R[1, 0], R[1, 1])))
    return yaw, pitch, roll


def compute_face_blur_score(rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Resolution-normalized Laplacian variance on a 256x256 face crop."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(x0 + 1, min(w, x1))
    y1 = max(y0 + 1, min(h, y1))
    crop = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(resized, cv2.CV_64F)
    return float(lap.var())


def detect_landmarks(
    rgb: np.ndarray,
    assets_dir: Optional[Path | str] = None,
) -> LandmarkDetection:
    """Run MediaPipe Face Landmarker on an upright RGB uint8 image."""
    det = get_face_landmarker(assets_dir)
    h, w = rgb.shape[:2]
    rgb_c = np.ascontiguousarray(rgb)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_c)
    res = det.detect(mp_img)

    if not res.face_landmarks:
        return LandmarkDetection(
            detected=False,
            landmarks_2d=None,
            mp_yaw_deg=None,
            mp_pitch_deg=None,
            mp_roll_deg=None,
            iris_right_px=None,
            iris_left_px=None,
            mouth_open_score=0.0,
            blur_score=0.0,
            face_bbox=None,
        )

    lms = res.face_landmarks[0]
    pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

    yaw, pitch, roll = None, None, None
    if res.facial_transformation_matrixes:
        yaw, pitch, roll = _euler_from_mp_matrix(np.asarray(res.facial_transformation_matrixes[0]))

    iris_right_px = None
    iris_left_px = None
    if pts.shape[0] >= 478:
        iris_right_px = float(np.linalg.norm(pts[469] - pts[471]))
        iris_left_px = float(np.linalg.norm(pts[474] - pts[476]))

    mouth_open = 0.0
    if res.face_blendshapes:
        for cat in res.face_blendshapes[0]:
            if cat.category_name == "jawOpen":
                mouth_open = float(cat.score)
                break

    x0 = int(np.floor(pts[:, 0].min()))
    y0 = int(np.floor(pts[:, 1].min()))
    x1 = int(np.ceil(pts[:, 0].max()))
    y1 = int(np.ceil(pts[:, 1].max()))
    bbox = (x0, y0, x1, y1)
    blur = compute_face_blur_score(rgb_c, bbox)

    return LandmarkDetection(
        detected=True,
        landmarks_2d=pts,
        mp_yaw_deg=yaw,
        mp_pitch_deg=pitch,
        mp_roll_deg=roll,
        iris_right_px=iris_right_px,
        iris_left_px=iris_left_px,
        mouth_open_score=mouth_open,
        blur_score=blur,
        face_bbox=bbox,
    )
