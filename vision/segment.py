"""Kişi / saç / yüz derisi ayrıştırması: MediaPipe Selfie Multiclass (Apache-2.0).

Sınıflar: 0 arka plan, 1 saç, 2 vücut derisi, 3 yüz derisi, 4 kıyafet, 5 diğer (aksesuar).
Model dosyası ilk kullanımda `vision/models/` içine indirilir (landmarks.py ile aynı düzen).
Fotoğraf hızı için uzun kenarı SEG_LONG_SIDE'a küçültülerek işlenir; maskeler bu küçük boyuttadır.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
MODEL_PATH = Path(os.environ.get("VISION_MODEL_DIR", Path(__file__).parent / "models")) / "selfie_multiclass_256x256.tflite"
SEG_LONG_SIDE = 768

BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHERS = range(6)

_segmenter = None


@dataclass
class Segmentation:
    labels: np.ndarray      # (h, w) uint8 sınıf
    probs: np.ndarray       # (h, w, 6) float32 güven
    scale: float            # küçük görüntü pikseli / orijinal piksel

    @property
    def person(self) -> np.ndarray:
        return self.labels != BACKGROUND

    @property
    def hair(self) -> np.ndarray:
        return self.labels == HAIR


def _get():
    global _segmenter
    if _segmenter is None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not MODEL_PATH.exists():
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            output_confidence_masks=True,
            output_category_mask=False,
        )
        _segmenter = vision.ImageSegmenter.create_from_options(opts)
        _segmenter._mp = mp
    return _segmenter


def segment(rgb: np.ndarray) -> Segmentation:
    """rgb: (H, W, 3) uint8."""
    seg = _get()
    mp = seg._mp
    h, w = rgb.shape[:2]
    s = min(1.0, SEG_LONG_SIDE / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    probs = np.stack([m.numpy_view().astype(np.float32) for m in res.confidence_masks], -1)
    if probs.ndim == 4:
        probs = probs[..., 0, :]
    labels = probs.argmax(-1).astype(np.uint8)
    return Segmentation(labels, probs, small.shape[1] / w)
