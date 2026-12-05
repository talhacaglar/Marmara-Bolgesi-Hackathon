"""refine_nose: sözleşmedeki giriş noktası ve güvenli geri dönüş.

Kural (SOZLESME.md, bölüm 2): yalnız burun maskesindeki vertex'ler değişir; hata olursa
fit.vertices aynen döner, hat burada asla durmaz.
"""
from __future__ import annotations

import logging

import numpy as np

from .masks import N_VERTICES, nose_vertices

log = logging.getLogger(__name__)

MAX_OFFSET_MM = 10.0  # burun noktası bundan fazla oynarsa sonuç güvensiz sayılır


def _solve(fit, images, faces) -> np.ndarray:
    """Burun noktalarının yeni konumları, (379, 3). İP 3'te yazılacak."""
    raise NotImplementedError("İP 3: burun ofset çözücüsü henüz yazılmadı")


def refine_nose_with_status(fit, images, faces) -> tuple[np.ndarray, bool]:
    """(vertices, ok). ok=False ise burun ayarı uygulanmadı (X-Fallback: no_nose)."""
    original = np.asarray(fit.vertices, dtype=np.float32)
    if original.shape != (N_VERTICES, 3):
        raise ValueError(f"fit.vertices (5023, 3) olmalı, gelen {original.shape}")
    out = original.copy()
    try:
        idx = nose_vertices()
        new = np.asarray(_solve(fit, images, faces), dtype=np.float32)
        if new.shape != (len(idx), 3) or not np.isfinite(new).all():
            raise ValueError("Çözücü geçersiz burun noktası döndürdü")
        if np.abs(new - original[idx]).max() > MAX_OFFSET_MM:
            raise ValueError("Burun ofseti fiziksel sınırı aştı")
        out[idx] = new
        return out, True
    except Exception as exc:  # hat durmasın: orijinal geometriyle devam
        log.warning("Burun ince ayarı atlandı: %s", exc)
        return original.copy(), False


def refine_nose(fit, images, faces) -> np.ndarray:
    """Düzeltilmiş (5023, 3) float32 vertex dizisi, mm."""
    return refine_nose_with_status(fit, images, faces)[0]
