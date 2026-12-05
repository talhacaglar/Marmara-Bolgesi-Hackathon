"""Çene konturu: MediaPipe yüz ovalinin alt yarısını FLAME'in o açıdan görünen dış hattına eşler.

Neden ayrı: fit'in kullandığı 105 gömülü noktanın hiçbiri yüz ovalinde değil; çene hattı ve yüz genişliği
yalnız FLAME istatistiğinden geliyordu. Oval noktaları yüzeyde sabit bir yere değil, o bakıştaki dış hatta
(normalin bakışa dik olduğu yer) oturur. Bu yüzden eşleme sabit değildir: her birkaç adımda bir, kameraya
göre dış hatta kalan aday vertex'ler izdüşürülür ve her oval noktasına en yakını seçilir ("dinamik kontur").
"""

from __future__ import annotations

import numpy as np

# Yüz ovalinin alt yarısı: sağ şakaktan çene ucuna (152), oradan sol şakağa. Üst yarı saç çizgisinde, kullanılmaz.
JAW_OVAL = (234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
            377, 400, 378, 379, 365, 397, 288, 361, 323, 454)
SILHOUETTE_COS = 0.3   # |normal · bakış| bundan küçükse vertex dış hatta sayılır
MAX_MATCH = 0.05       # bundan uzak eşleşme (uzun kenara oranla) atılır


def candidates(masks: dict[str, np.ndarray], n_vertices: int) -> np.ndarray:
    """Çene hattı olabilecek vertex'ler: yüz + boyun + sınır; burun, dudak, göz, kulak, alın, kafatası hariç."""
    keep = np.zeros(n_vertices, bool)
    for k in ("face", "neck", "boundary"):
        keep[masks[k]] = True
    for k in ("nose", "lips", "eye_region", "left_ear", "right_ear", "forehead", "scalp",
              "left_eyeball", "right_eyeball"):
        keep[masks[k]] = False
    return np.flatnonzero(keep)


def vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, faces[:, i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # FLAME sarımı: ön yüzde normaller +Z'ye bakmalı (pose.py ile aynı kontrol).
    if np.median(n[faces[:, 0], 2]) < 0:
        n = -n
    return n


def oval_pixels(points_norm: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """FaceResult.points → (21, 2) piksel; oval noktaları yoksa None."""
    if points_norm.shape[0] < 468:
        return None
    p = points_norm[list(JAW_OVAL), :2]
    if not np.isfinite(p).all() or (np.abs(p).sum(1) == 0).any():
        return None
    w, h = size
    return p * (w, h)


def match(v: np.ndarray, normals: np.ndarray, cand: np.ndarray, R: np.ndarray, t: np.ndarray,
          K: np.ndarray, x_oval: np.ndarray, long_side: float) -> tuple[np.ndarray, np.ndarray]:
    """Her oval noktası için dış hattaki en yakın aday vertex. (vertex no (M,), kullanılan oval maskesi (21,))."""
    vc = v[cand]
    cam_center = -R.T @ t
    d = cam_center - vc
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos = (normals[cand] * d).sum(1)
    sil = cand[np.abs(cos) < SILHOUETTE_COS]
    if len(sil) == 0:
        return np.zeros(0, np.int64), np.zeros(len(x_oval), bool)
    pc = v[sil] @ R.T + t
    uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    dist = np.linalg.norm(x_oval[:, None, :] - uv[None, :, :], axis=2)  # (21, S)
    j = dist.argmin(1)
    ok = dist[np.arange(len(x_oval)), j] < MAX_MATCH * long_side
    return sil[j[ok]], ok
