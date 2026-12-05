"""Görüntü başına kamera pozunun ilk kestirimi (PnP).

MediaPipe'ın 105 noktası FLAME yüzeyine gömülü (mediapipe_landmark_embedding.npz). Bu noktaların
3B konumu FLAME vertex'lerinden, 2B konumu fotoğraftaki MediaPipe sonucundan gelir; PnP kamerayı verir.

Profil ve çapraz fotoğraflarda yüzün öbür yarısı görünmez ve MediaPipe oradaki noktaları tahmin eder.
Bu yüzden yalnız kameraya bakan yüzeydeki noktalar kullanılır. Hangi tarafın görünür olduğu
"sağ/sol" adına güvenmeden bulunur: birkaç baş dönüşü (yaw) adayıyla PnP denenir, en küçük
izdüşüm hatası seçilir. Böylece sağ/sol işaret karışıklığı burada sorun çıkarmaz.

Odak uzaklığı bilinmez; telefon ana kamerasına uygun bir başlangıç verilir, çok görüntülü fit iyileştirir.

Sınır: ortalama kafanın render'larıyla denendi. MediaPipe ±45°'ye kadar iyi (dönme hatası 3–7°,
uzaklık hatası 20–45 mm, başlangıç için yeterli); ±70°'de bozuluyor, ±80–90°'de yüzü hiç bulamıyor.
Profil fotoğraflarının kamerası bu yoldan gelmez: ön/çapraz kameralardan ±90° varsayımıyla başlatılıp
silüetle iyileştirilmeli (çok görüntülü fit adımı).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .result import Camera

MODELS = Path(__file__).resolve().parent.parent / "models"
EMBEDDING_NPZ = MODELS / "mediapipe_landmark_embedding.npz"

# 26 mm (35 mm eşdeğeri) ana kamera, 4:3 kare: f ≈ 0.75 × uzun kenar.
FOCAL_PER_LONG_SIDE = 0.75
YAW_CANDIDATES = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0)
FACING_MIN = 0.15        # nokta normali ile kameraya doğrultu arasındaki kosinüs alt sınırı
INITIAL_DISTANCE_MM = 450.0


@dataclass
class LandmarkEmbedding:
    face_idx: np.ndarray    # (105,) FLAME üçgen numarası
    bary: np.ndarray        # (105, 3) barisentrik ağırlıklar
    mp_idx: np.ndarray      # (105,) MediaPipe nokta numarası

    @classmethod
    def load(cls, path: Path = EMBEDDING_NPZ) -> "LandmarkEmbedding":
        d = np.load(path)
        return cls(d["lmk_face_idx"].astype(np.int64), d["lmk_b_coords"], d["landmark_indices"].astype(np.int64))

    def points(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """(105, 3) gömülü noktaların 3B konumu. vertices numpy ya da torch olabilir."""
        tri = vertices[..., faces[self.face_idx], :]  # (..., 105, 3, 3)
        return (tri * self.bary[:, :, None]).sum(-2)

    def normals(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """(105, 3) noktaların bulunduğu üçgenin dışa bakan birim normali."""
        v = vertices[faces[self.face_idx]]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        # FLAME sarım yönü: normaller ön yüzde +Z'ye bakmalı.
        if np.median(n[:, 2]) < 0:
            n = -n
        return n


def default_K(width: int, height: int) -> np.ndarray:
    f = FOCAL_PER_LONG_SIDE * max(width, height)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)


def yaw_rotation(yaw_deg: float) -> np.ndarray:
    """Önden bakan kameranın, kafa etrafında Y ekseninde yaw kadar dönmüş hâli (dünya → kamera).

    yaw = 0: kamera +Z'de, yüze bakıyor. İşaret sözleşmedeki görünümlerle aynı: pozitif yaw kamerayı
    kişinin kendi sağına (−X) götürür (right_profile = +90°).
    """
    front = np.diag([1.0, -1.0, -1.0])  # dünya +Y yukarı, +Z öne → OpenCV kamera (y aşağı, z ileri)
    a = -np.radians(yaw_deg)
    ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    return front @ ry


def facing(R: np.ndarray, t: np.ndarray, X: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Kameraya bakan noktaların maskesi."""
    cam_center = -R.T @ t
    to_cam = cam_center - X
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    return (n * to_cam).sum(1) > FACING_MIN


def _solve(X, x, K, R0, t0):
    rvec, _ = cv2.Rodrigues(R0)
    ok, rvec, tvec = cv2.solvePnP(
        X, x, K, None, rvec=rvec.copy(), tvec=t0.reshape(3, 1).copy(),
        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.ravel()


def _rms(K, R, t, X, x):
    p = (X @ R.T + t) @ K.T
    if (p[:, 2] <= 0).any():
        return np.inf
    return float(np.sqrt(((p[:, :2] / p[:, 2:3] - x) ** 2).sum(1).mean()))


@dataclass
class PoseEstimate:
    camera: Camera
    yaw_deg: float          # kameranın kafa etrafındaki açısı, +: kişinin kendi sağı (−X), sözleşmedeki gibi
    rms_px: float           # kullanılan noktalarda izdüşüm hatası
    used: np.ndarray        # (105,) bool, PnP'de kullanılan noktalar


def estimate_pose(
    points_2d: np.ndarray,
    X: np.ndarray,
    normals: np.ndarray,
    size: tuple[int, int],
    K: np.ndarray | None = None,
) -> PoseEstimate:
    """points_2d: (105, 2) piksel; X: (105, 3) mm; normals: (105, 3); size: (genişlik, yükseklik)."""
    w, h = size
    K = default_K(w, h) if K is None else K
    X = np.asarray(X, np.float64)
    x = np.asarray(points_2d, np.float64)

    best = None
    for yaw in YAW_CANDIDATES:
        R0 = yaw_rotation(yaw)
        t0 = np.array([0.0, 0.0, INITIAL_DISTANCE_MM])
        mask = facing(R0, t0, X, normals)
        if mask.sum() < 12:
            continue
        sol = _solve(X[mask], x[mask], K, R0, t0)
        if sol is None:
            continue
        R, t = sol
        # Bulunan pozla görünürlüğü yeniden hesapla ve bir kez daha çöz.
        mask2 = facing(R, t, X, normals)
        if mask2.sum() >= 12:
            sol2 = _solve(X[mask2], x[mask2], K, R, t)
            if sol2 is not None:
                R, t, mask = *sol2, mask2
        err = _rms(K, R, t, X[mask], x[mask])
        if best is None or err < best[0]:
            best = (err, R, t, mask)

    if best is None:
        raise RuntimeError("Kamera pozu bulunamadı")
    err, R, t, mask = best
    cam_center = -R.T @ t
    yaw_deg = float(np.degrees(np.arctan2(-cam_center[0], cam_center[2])))
    return PoseEstimate(Camera(K, R, t, (w, h)), yaw_deg, err, mask)


def mediapipe_pixels(points_norm: np.ndarray, size: tuple[int, int], emb: LandmarkEmbedding) -> np.ndarray:
    """FaceResult.points (478, 3, normalize) → gömülü 105 noktanın piksel konumu."""
    w, h = size
    p = points_norm[emb.mp_idx]
    return np.c_[p[:, 0] * w, p[:, 1] * h]
