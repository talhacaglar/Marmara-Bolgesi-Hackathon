"""MediaPipe Face Landmarker sarmalayıcısı: 478 nokta + baş pozu (yaw/pitch/roll)."""
from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(os.environ.get("VISION_MODEL_DIR", Path(__file__).parent / "models")) / "face_landmarker.task"

_landmarker = None


@dataclass
class FaceResult:
    points: np.ndarray  # (478, 3) normalize: x,y görüntüye göre 0..1, z x ile aynı ölçek
    yaw: float  # derece; işareti geliştirme setiyle doğrulanmalı (bkz. checks.py)
    pitch: float
    roll: float
    face_count: int


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not MODEL_PATH.exists():
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            num_faces=2,
            output_facial_transformation_matrixes=True,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(opts)
        _landmarker._mp = mp  # Image sınıfına erişim için
    return _landmarker


def _euler_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    r = m[:3, :3]
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


def detect(rgb: np.ndarray) -> FaceResult | None:
    """rgb: (H, W, 3) uint8. Yüz yoksa None."""
    lm = _get_landmarker()
    mp = lm._mp
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = lm.detect(image)
    if not res.face_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
    yaw, pitch, roll = _euler_from_matrix(np.array(res.facial_transformation_matrixes[0]))
    return FaceResult(pts, yaw, pitch, roll, len(res.face_landmarks))


def tesselation() -> np.ndarray:
    """Yüz ağının üçgenleri (852, 3). MediaPipe kenar listesi sıralı üçlülerden oluşur:
    (a,b),(b,c),(c,a) art arda gelir."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C

    edges = [(c.start, c.end) for c in C.FACE_LANDMARKS_TESSELATION]
    return np.array([[edges[i][0], edges[i][1], edges[i + 1][1]] for i in range(0, len(edges), 3)], dtype=np.int32)
