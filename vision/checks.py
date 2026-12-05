"""Fotoğraf uygunluk kontrolleri (F2). Uyarılar teknik olmayan dille, Türkçe."""
from __future__ import annotations

import cv2
import numpy as np

from .landmarks import FaceResult, detect

# Beklenen baş dönüşü (derece). Yaw işaretinin sağ/sol ile eşleşmesi geliştirme
# setiyle doğrulanmalı; ters çıkarsa RIGHT_SIGN'ı -1 yapın.
RIGHT_SIGN = 1
FRONT_MAX_YAW = 15
SIDE_MIN_YAW, SIDE_MAX_YAW = 25, 65
BLUR_MIN = 60.0  # Laplace varyansı; geliştirme setine göre ayarlanmalı
MIN_FACE_FRACTION = 0.15  # yüz genişliği / görüntü genişliği

VIEW_NAMES = {"front": "Ön", "right": "Sağ çapraz", "left": "Sol çapraz"}


def _blur_score(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = 800 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def check_view(view: str, rgb: np.ndarray) -> tuple[FaceResult | None, list[str]]:
    name = VIEW_NAMES[view]
    warnings: list[str] = []
    face = detect(rgb)
    if face is None:
        if view in ("right", "left"):
            # En sık sebep: profil (90°) fotoğrafı çapraz kutusuna yüklenmiş; yüz noktaları profilde bulunamıyor
            return None, [f"{name} fotoğrafta yüz bulunamadı. Bu bir profil (tam yandan) fotoğrafıysa isteğe bağlı "
                          f"profil kutusuna yükleyin; bu kutu için başı yaklaşık 45° çevirip yeniden çekin."]
        return None, [f"{name} fotoğrafta yüz bulunamadı. Yüzün kadrajın büyük kısmını kapladığından emin olun."]
    if face.face_count > 1:
        warnings.append(f"{name} fotoğrafta birden fazla yüz var. Karede yalnız bir kişi olmalı.")
    if _blur_score(rgb) < BLUR_MIN:
        warnings.append(f"{name} fotoğraf bulanık görünüyor. Telefonu sabit tutup yeniden çekin.")
    width = face.points[:, 0].max() - face.points[:, 0].min()
    if width < MIN_FACE_FRACTION:
        warnings.append(f"{name} fotoğrafta yüz çok küçük. Biraz daha yakından çekin.")

    yaw = face.yaw * RIGHT_SIGN
    if view == "front" and abs(yaw) > FRONT_MAX_YAW:
        warnings.append("Ön fotoğrafta baş yana dönük. Doğrudan kameraya bakarak çekin.")
    if view in ("right", "left"):
        expected = 1 if view == "right" else -1
        if abs(yaw) < SIDE_MIN_YAW:
            warnings.append(f"{name} fotoğrafta baş yeterince dönük değil. Yaklaşık 45° çevirin.")
        elif abs(yaw) > SIDE_MAX_YAW:
            warnings.append(f"{name} fotoğrafta baş fazla dönük. Yaklaşık 45° yeterli.")
        elif np.sign(yaw) != expected:
            warnings.append(f"{name} fotoğraf diğer yöne dönük görünüyor. Sağ ve sol fotoğraflar yer değiştirmiş olabilir.")
    return face, warnings
