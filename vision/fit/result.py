"""Sözleşmedeki fit çıktısı tipleri (SOZLESME.md, bölüm 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    K: np.ndarray          # (3, 3) piksel cinsinden iç parametreler
    R: np.ndarray          # (3, 3) dünya → kamera dönmesi
    t: np.ndarray          # (3,)   dünya → kamera ötelemesi, mm
    size: tuple[int, int]  # (genişlik, yükseklik) piksel

    def project(self, X: np.ndarray) -> np.ndarray:
        """(N, 3) dünya noktası, mm → (N, 2) piksel. p = K @ (R @ X + t)."""
        p = (X @ self.R.T + self.t) @ self.K.T
        return p[:, :2] / p[:, 2:3]


@dataclass
class FitResult:
    vertices: np.ndarray        # (5023, 3) float32, mm
    faces: np.ndarray           # (9976, 3) int32
    cameras: dict[str, Camera]  # fotoğraf anahtarı → kamera
    shape: np.ndarray           # FLAME şekil katsayıları
    scale_mm_per_unit: float    # iris ile bulunan ölçek
