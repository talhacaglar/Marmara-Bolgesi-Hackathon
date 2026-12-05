"""Model üretimi.

ŞU AN GEÇİCİ: ön fotoğraftaki MediaPipe yüz ağı, ön fotoğrafın dokusuyla GLB'ye çevrilir.
Bu, önyüzün ve uçtan uca akışın erkenden çalışması içindir. Asıl hat (FLAME'i 3 görüntüye
oturtma, burun ince ayarı, UV'ye çok görüntülü doku) `build_head` yerine gelecek; arayüz aynı kalır.
"""
from __future__ import annotations

import io

import numpy as np
import trimesh
from PIL import Image

from .landmarks import FaceResult, tesselation

IPD_MM = 63.0  # ortalama göz bebekleri arası mesafe; birimi mm'ye çevirmek için
LEFT_EYE, RIGHT_EYE = 468, 473  # iris merkezleri


def build_head(images: dict[str, np.ndarray], faces: dict[str, FaceResult]) -> bytes:
    rgb, face = images["front"], faces["front"]
    h, w = rgb.shape[:2]
    p = face.points
    verts = np.stack([p[:, 0] * w, -p[:, 1] * h, -p[:, 2] * w], axis=1)
    verts -= verts.mean(axis=0)
    verts *= IPD_MM / np.linalg.norm(verts[LEFT_EYE] - verts[RIGHT_EYE])  # birim: mm

    tris = tesselation()
    # Üçgenlerin önü kameraya baksın
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = n[:, 2] < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]

    uv = np.stack([p[:, 0], 1.0 - p[:, 1]], axis=1)
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(rgb))
    buf = io.BytesIO()
    mesh.export(buf, file_type="glb")
    return buf.getvalue()
