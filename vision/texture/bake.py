"""Fotoğraflardan FLAME UV dokusu (KARAR.md: kendi NumPy/OpenCV rasterizer'ımız, NC lisanslı araç yok).

Adımlar:
1. UV rasterizasyonu (UV düzeni sabit, bir kez hesaplanıp önbelleğe alınır): her dokunun (texel)
   hangi üçgene düştüğü ve barisentrik ağırlıkları.
2. Her texel'in 3B konumu ve normali, verilen vertex'lerden.
3. Her fotoğraf için: texel'i kameraya izdüşür, görünürlük (derinlik tamponu), ağırlık = cos(normal, bakış)^p.
4. Renk eşitleme: yan fotoğrafların renk kazancı, ön fotoğrafla örtüşen bölgeye göre ayarlanır.
5. Harmanlama: ağırlıklı ortalama. Fotoğraf ağırlığı mesh üzerinde hesaplanır: yüz, alın ve gözlerde 1,
   çevresinde (yanak yanı, çene altı) mesafeyle 0'a iner; kafatası ve kulaklar ten rengi (saç modellemiyoruz).
6. UV adaları arasındaki boşluklar en yakın renkle doldurulur (dikişte ten rengi sızmasın).

Doku görüntüsünde piksel: x = u * W, y = (1 - v) * H. vt olduğu gibi GLB'ye verilir (trimesh v'yi çevirir).
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from ..fit.flame import MASKS_PKL, UvLayout, load_pickle
from ..fit.result import Camera

TEX_SIZE = int(os.environ.get("VISION_TEX_SIZE", "2048"))
COS_POWER = 4.0          # ağırlık = cos^p; büyüdükçe her bölge en dik bakan fotoğraftan gelir
COS_MIN = 0.12           # bundan yatık bakışlar kullanılmaz
DEPTH_EPS_MM = 4.0       # derinlik tamponunda görünürlük toleransı
ZBUF_LONG_SIDE = 400     # derinlik tamponu çözünürlüğü (uzun kenar, piksel)
PHOTO_CORE = ("face", "forehead", "left_eyeball", "right_eyeball")  # fotoğraf ağırlığı 1
EXCLUDE = ("scalp", "left_ear", "right_ear")  # saç ve arka plan karışmasın: ten rengi
EXTEND_MM = 15.0         # çekirdeğin çevresinde tam ağırlıkla genişleme (yanak yanı, çene altı)
RAMP_MM = 30.0           # sonra bu mesafede 0'a iner
EXCLUDE_RAMP_MM = 10.0   # kafatası ve kulağa yaklaşırken 0'a iniş
SMOOTH_ITERS = 6         # ağırlığı mesh komşuluğunda yumuşatma
GAIN_LIMITS = (0.75, 1.35)


_RASTER_CACHE: dict[tuple[bytes, int], tuple[np.ndarray, np.ndarray]] = {}


def raster(uv: UvLayout, size: int = TEX_SIZE):
    """(tri_id (H,W) int32, -1 boş; bary (H,W,3) float32). UV düzeni sabit olduğu için önbellekli."""
    import hashlib

    key = (hashlib.sha1(np.ascontiguousarray(uv.vt).tobytes() + np.ascontiguousarray(uv.ft).tobytes()).digest(), size)
    if key not in _RASTER_CACHE:
        _RASTER_CACHE[key] = _raster(np.asarray(uv.vt, np.float64), np.asarray(uv.ft, np.int64), size)
    return _RASTER_CACHE[key]


def _raster(vt: np.ndarray, ft: np.ndarray, size: int):
    W = H = size
    px = np.c_[vt[:, 0] * W, (1.0 - vt[:, 1]) * H]

    tri_id = np.full((H, W), -1, np.int32)
    # Üçgen numarasını renk olarak çiz; kenarlar cv2'de yarım pikselden kayabilir, barisentrik kırpılır.
    shift = 4
    pts = np.round(px[ft] * (1 << shift)).astype(np.int32)
    for i, tri in enumerate(pts):
        cv2.fillConvexPoly(tri_id, tri, int(i), lineType=cv2.LINE_8, shift=shift)

    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    a, b, c = px[ft[t, 0]], px[ft[t, 1]], px[ft[t, 2]]
    p = np.c_[xs + 0.5, ys + 0.5]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den[np.abs(den) < 1e-12] = 1e-12
    l1 = (d11 * d20 - d01 * d21) / den
    l2 = (d00 * d21 - d01 * d20) / den
    bary = np.clip(np.c_[1 - l1 - l2, l1, l2], 0, 1)
    bary /= bary.sum(1, keepdims=True)

    bary_img = np.zeros((H, W, 3), np.float32)
    bary_img[ys, xs] = bary
    return tri_id, bary_img


@lru_cache(maxsize=1)
def _masks() -> dict[str, np.ndarray]:
    return {k: np.asarray(v, np.int64) for k, v in load_pickle(MASKS_PKL).items()}


@lru_cache(maxsize=1)
def _cheek_mask() -> np.ndarray:
    """(5023,) 1 = ten rengi örneği alınacak yanak/çene bölgesi (burun, dudak, göz, alın hariç)."""
    m = _masks()
    cheek = np.zeros(5023, np.float32)
    cheek[m["face"]] = 1.0
    for k in ("nose", "lips", "eye_region", "forehead", "boundary"):
        cheek[m[k]] = 0.0
    return cheek


@lru_cache(maxsize=1)
def _neighbor_mean_matrix(faces_bytes: bytes, n: int):
    """Mesh komşuluk ortalaması (seyrek, satır toplamı 1)."""
    import scipy.sparse as sp

    f = np.frombuffer(faces_bytes, np.int64).reshape(-1, 3)
    i = np.r_[f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]]
    j = np.r_[f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]]
    A = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return sp.diags(1.0 / np.maximum(deg, 1)) @ A


def _photo_weight(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(5023,) fotoğraf ağırlığı, mesh üzerinde: çekirdekte 1, çevresinde mesafeyle 0'a iner;
    kafatası ve kulaklarda 0. UV'de değil mesh'te hesaplandığı için UV dikişinin iki yanı aynı ağırlığı
    alır ve yüz adasının kenarında keskin çizgi oluşmaz."""
    from scipy.spatial import cKDTree

    m = _masks()
    core = np.unique(np.concatenate([m[k] for k in PHOTO_CORE]))
    excl = np.unique(np.concatenate([m[k] for k in EXCLUDE]))
    excl = np.setdiff1d(excl, core)
    d_core = cKDTree(v[core]).query(v)[0]
    d_excl = cKDTree(v[excl]).query(v)[0]
    w = np.clip(1.0 - (d_core - EXTEND_MM) / RAMP_MM, 0.0, 1.0)
    w = np.minimum(w, np.clip(d_excl / EXCLUDE_RAMP_MM, 0.0, 1.0))
    w[excl] = 0.0
    w[core] = 1.0
    M = _neighbor_mean_matrix(np.ascontiguousarray(f, np.int64).tobytes(), len(v))
    for _ in range(SMOOTH_ITERS):
        w = 0.5 * w + 0.5 * (M @ w)
    w[excl] = 0.0
    eyes = np.r_[m["left_eyeball"], m["right_eyeball"]]
    w[eyes] = 1.0
    return w.astype(np.float32)


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # Dışa baksın: yüz bölgesi (+Z) ortalamada öne bakmalı.
    if (n[:, 2] * (v[:, 2] > np.percentile(v[:, 2], 90))).sum() < 0:
        n = -n
    return n


def _zbuffer(xy: np.ndarray, z: np.ndarray, size: tuple[int, int], scale: float) -> np.ndarray:
    """Noktaları küçültülmüş görüntüye sıçratarak (splat) en yakın derinlik haritası."""
    w, h = int(np.ceil(size[0] * scale)), int(np.ceil(size[1] * scale))
    ij = np.floor(xy * scale).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h) & (z > 0)
    ij, zz = ij[ok], z[ok]
    order = np.argsort(-zz)  # uzaktan yakına yaz: en son yazılan en yakın
    zbuf = np.full(h * w, np.inf, np.float32)
    zbuf[ij[order, 1] * w + ij[order, 0]] = zz[order]
    zbuf = zbuf.reshape(h, w)
    # Küçük delikleri kapat (min filtre = en yakın komşu derinlik)
    return cv2.erode(zbuf, np.ones((3, 3), np.uint8))


def _sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """(M, 2) piksel konumlarında çift doğrusal renk. cv2.remap 32767'den uzun kenar kabul etmediği
    için noktalar 1024 genişlikte bir ızgaraya katlanır."""
    m = len(xy)
    cols = 1024
    rows = (m + cols - 1) // cols
    grid = np.zeros((rows * cols, 2), np.float32)
    grid[:m] = xy
    mx = grid[:, 0].reshape(rows, cols)
    my = grid[:, 1].reshape(rows, cols)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:m].astype(np.float64)


def _project(cam: Camera, X: np.ndarray):
    Xc = X @ cam.R.T + cam.t
    p = Xc @ cam.K.T
    z = p[:, 2]
    xy = p[:, :2] / np.maximum(z[:, None], 1e-6)
    center = -cam.R.T @ cam.t
    return xy, z, center


def bake_texture(
    vertices: np.ndarray,
    cameras: dict[str, Camera],
    images: dict[str, np.ndarray],
    uv: UvLayout,
    size: int = TEX_SIZE,
) -> Image.Image:
    v = np.asarray(vertices, np.float64)
    f3 = uv.flame_id[uv.ft].astype(np.int64)           # 3B üçgenler (FLAME yüzleri)
    tri_id, bary_img = raster(uv, size)
    ys, xs = np.nonzero(tri_id >= 0)
    t = tri_id[ys, xs]
    bary = bary_img[ys, xs].astype(np.float64)
    corners = f3[t]                                     # (M, 3) FLAME vertex numaraları

    X = (v[corners] * bary[:, :, None]).sum(1)          # texel 3B konumu, mm
    vn = _vertex_normals(v, f3)
    N = (vn[corners] * bary[:, :, None]).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    region = (_photo_weight(v, f3)[corners] * bary).sum(1)
    cheek = (_cheek_mask()[corners] * bary).sum(1) > 0.99

    views = [k for k in cameras if k in images]
    acc = np.zeros((len(xs), 3), np.float64)
    wsum = np.zeros(len(xs), np.float64)
    samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in views:
        cam, img = cameras[key], images[key]
        h, w = img.shape[:2]
        xy, z, center = _project(cam, X)
        to_cam = center - X
        to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
        cos = (N * to_cam).sum(1)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < h - 1) & (z > 0)

        scale = ZBUF_LONG_SIDE / max(w, h)
        zbuf = _zbuffer(xy, z, (w, h), scale)
        ij = np.clip(np.floor(xy * scale).astype(np.int64), 0, [zbuf.shape[1] - 1, zbuf.shape[0] - 1])
        visible = inside & (z <= zbuf[ij[:, 1], ij[:, 0]] + DEPTH_EPS_MM)

        weight = np.where(visible & (cos > COS_MIN), np.clip(cos, 0, 1) ** COS_POWER, 0.0)
        samples[key] = (_sample(img, xy), weight)

    # Renk eşitleme: yan fotoğrafları ön fotoğrafa göre (örtüşen, iki tarafın da iyi gördüğü texel'ler)
    ref = "front" if "front" in samples else (views[0] if views else None)
    if ref is not None:
        ref_col, ref_w = samples[ref]
        for key in views:
            if key == ref:
                continue
            col, wk = samples[key]
            both = (ref_w > 0.15) & (wk > 0.15) & (region > 0.5)
            if both.sum() > 200:
                gain = ref_col[both].mean(0) / np.maximum(col[both].mean(0), 1.0)
                samples[key] = (col * np.clip(gain, *GAIN_LIMITS), wk)

    for key in views:
        col, wk = samples[key]
        acc += col * wk[:, None]
        wsum += wk

    seen = wsum > 1e-6
    photo = np.zeros_like(acc)
    photo[seen] = acc[seen] / wsum[seen, None]

    # Ten rengi: ön fotoğrafın iyi gördüğü yanak/çene texel'lerinin medyanı (burun, dudak, göz hariç)
    good = seen & cheek
    if ref is not None:
        good &= samples[ref][1] > 0.3
    skin = np.median(photo[good], axis=0) if good.sum() > 100 else np.array([224.0, 182.0, 160.0])

    # Fotoğrafın katkısı: bölge (mesh üzerinde yumuşak) × görünürlük. UV'de bulanıklaştırma yok:
    # o, UV adası kenarında dikişin iki yanını farklı yapıyordu.
    alpha = (np.clip(region, 0, 1) * np.clip(wsum / 0.05, 0, 1))[:, None]

    out = np.zeros((size, size, 3), np.float32)
    out[ys, xs] = (photo * alpha + skin * (1 - alpha)).astype(np.float32)

    # UV adası dışını en yakın texel rengiyle doldur (dikiş ve mipmap sızıntısı olmasın)
    empty = (tri_id < 0).astype(np.uint8)
    if empty.any():
        _, labels = cv2.distanceTransformWithLabels(empty, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(empty == 0)
        lut = np.zeros((labels.max() + 1, 3), np.float32)
        lut[labels[zy, zx]] = out[zy, zx]
        ey, ex = np.nonzero(empty)
        out[ey, ex] = lut[labels[ey, ex]]

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
