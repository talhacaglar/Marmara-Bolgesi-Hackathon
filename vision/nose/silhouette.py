"""Fotoğraflardan burun silüeti ve çapa hedefleri (İP 2).

İki tür 2D hedef çıkarılır; kameralar her zaman `fit.cameras`'tan gelir:

1. **Çapalar:** 13 burun çapasının (masks.NOSE_LANDMARKS + NOSE_BASE_LANDMARKS) MediaPipe piksel
   konumu, yüz bulunan her görüntüden (ön, ±45°). Kameraya bakmayan çapanın ağırlığı 0'dır
   (gizli taraftaki MediaPipe noktası tahmindir). Üç görüntü birlikte uç çıkıklığını üçgenler.
2. **Silüet:** mevcut burnun bu kameradaki dış hattı (`nose_contour`) izdüşürülür; her noktadan
   dış hat normali boyunca fotoğraftaki en güçlü kenar aranır. ±90° profilde burun arka plana karşı
   görünür (güven 1); ±45°'de burnun arkası yanaktır, ten üstünde ten kenarı zayıftır (güven 0,3).
   Ön görüntüde silüet aranmaz. Profil kamerası `fit.cameras`'ta yoksa (PR #7'den beri profil
   kamerası FitReport.profile_guess'te kalıyor) profil atlanır; Talha'nın silüetle bulduğu profil
   kamerası FitResult'a girince kod değişmeden devreye girer.

İP 3 çözücüsü için:
    çapa:  Σ w · ‖cam.project(anchor_points(V)) − uv‖²
    silüet: Σ conf·w · ‖cam.project(V[vid]) − uv‖²  (ya da her turda nose_contour ile en yakın dış hat noktası)

Hata olursa istisna fırlatılır; refine_nose onu yakalayıp orijinal geometriye döner.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .masks import NOSE_BASE_LANDMARKS, NOSE_LANDMARKS, anchor_points, nose_anchor_table, nose_vertices

log = logging.getLogger(__name__)

ANCHOR_IDS = np.asarray(NOSE_LANDMARKS + NOSE_BASE_LANDMARKS, dtype=np.int64)
FACING_MIN = 0.15        # pose.facing ile aynı eşik: altındaki çapa gizli sayılır
FACING_FULL = 0.5        # bu kosinüsten sonra çapa ağırlığı 1
PROFILE_KEYS = ("right_profile", "left_profile")
OBLIQUE_KEYS = ("right", "left")
CONF = {"profile": 1.0, "oblique": 0.3}
SEARCH_MM = 4.0          # dış hat normali boyunca ± arama mesafesi
SMOOTH_MM = 0.3          # kenar öncesi Gauss bulanıklığı σ, mm (piksele çevrilir, en az 1 px)
OUTER_PEAK_FRAC = 0.4    # en dıştaki zirve, en güçlü zirvenin en az bu oranı olmalı
MIN_PEAK_RATIO = 2.0    # kenar zirvesi, arama çizgisindeki medyan gradyanın en az bu katı olmalı
OUTLIER_MM = 1.5         # komşularının medyan ofsetinden bu kadar sapan nokta atılır
OCCLUDER_RADIUS_MM = 45.0  # görünürlük için burun merkezine bu kadar yakın üçgenler örtücü sayılır
OCCLUSION_TOL_MM = 1.0
HEAD_MARGIN_MM = 2.0     # fit kafasının (burun hariç) dış sınırına bu kadar yakın kenar burnun sayılmaz
DEBUG_DIR =Path(__file__).resolve().parents[2] / "data" / "debug"


# ----------------------------------------------------------------------------- geometri

def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    # FLAME üçgen yönü dışa bakar; yine de emin olmak için kafa merkezine göre çevir
    if (n * (v[faces].mean(1) - v.mean(0))).sum() < 0:
        n = -n
    return n


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Alan ağırlıklı birim vertex normalleri, (N, 3)."""
    fn = _face_normals(vertices, faces)
    vn = np.zeros((len(vertices), 3))
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _cam_center(cam) -> np.ndarray:
    return -np.asarray(cam.R).T @ np.asarray(cam.t)


def nose_contour(vertices: np.ndarray, faces: np.ndarray, cam, idx: np.ndarray | None = None) -> np.ndarray:
    """Burnun bu kameradaki görünen dış hattı: ön/arka yüzlü üçgen sınırındaki burun vertex'leri (sıralı numaralar)."""
    return np.unique(nose_contour_edges(vertices, faces, cam, idx))


def nose_contour_edges(
    vertices: np.ndarray, faces: np.ndarray, cam, idx: np.ndarray | None = None, visible_only: bool = True
) -> np.ndarray:
    """Dış hat kenarları, (E, 2) vertex numarası; varsayılan: iki ucu da görünür olanlar."""
    faces = np.asarray(faces, dtype=np.int64)
    idx = nose_vertices() if idx is None else np.asarray(idx)
    v = np.asarray(vertices, dtype=np.float64)
    fn = _face_normals(v, faces)
    front = (fn * (_cam_center(cam) - v[faces].mean(1))).sum(1) > 0
    # her kenarı iki üçgeniyle eşle
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    f_of_e = np.tile(np.arange(len(faces)), 3)
    e = np.sort(e, axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, f_of_e = e[order], f_of_e[order]
    same = (e[1:] == e[:-1]).all(1)
    a, b = f_of_e[:-1][same], f_of_e[1:][same]
    edges = e[:-1][same][front[a] != front[b]]
    in_nose = np.zeros(len(v), dtype=bool)
    in_nose[idx] = True
    edges = edges[in_nose[edges].all(1)]
    if not visible_only:
        return edges
    vid = np.unique(edges)
    visible = np.zeros(len(v), dtype=bool)
    visible[vid[_visible(v, faces, cam, vid, idx)]] = True
    return edges[visible[edges].all(1)]


def _visible(v: np.ndarray, faces: np.ndarray, cam, vid: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Başka bir burun/yanak üçgeninin arkasında kalmayan vertex'ler (ör. uç arkasındaki uzak kanat)."""
    tip = v[idx].mean(0)
    near = faces[(np.linalg.norm(v[faces].mean(1) - tip, axis=1) < OCCLUDER_RADIUS_MM)]
    pc = v @ np.asarray(cam.R).T + cam.t
    uv = cam.project(v)
    a, b, c = uv[near[:, 0]], uv[near[:, 1]], uv[near[:, 2]]
    p = uv[vid][:, None, :]                                               # (K, 1, 2)
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    l1 = ((b[:, 1] - c[:, 1]) * (p[..., 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[..., 1] - c[:, 1])) / d
    l2 = ((c[:, 1] - a[:, 1]) * (p[..., 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[..., 1] - c[:, 1])) / d
    l3 = 1 - l1 - l2
    inside = (l1 > 0.02) & (l2 > 0.02) & (l3 > 0.02)
    z = l1 * pc[near[:, 0], 2] + l2 * pc[near[:, 1], 2] + l3 * pc[near[:, 2], 2]
    own = (near[None, :, :] == vid[:, None, None]).any(2)                 # vertex'in kendi üçgenleri
    hidden = (inside & ~own & (z < pc[vid, 2][:, None] - OCCLUSION_TOL_MM)).any(1)
    return ~hidden


def _head_outline(v: np.ndarray, faces: np.ndarray, cam, roi: np.ndarray) -> np.ndarray:
    """Burun hariç kafanın dış sınırı (yanak, alın; arka plana karşı), ROI içindeki pikseller, (P, 2) px.

    Kafa burnu çıkarılmış hâliyle ROI içinde boyanır, delikler doldurulur, maskenin sınırı alınır.
    """
    from PIL import Image, ImageDraw

    (x0, y0), (x1, y1) = np.floor(roi[0]).astype(int), np.ceil(roi[1]).astype(int)
    in_nose = np.zeros(len(v), dtype=bool)
    in_nose[nose_vertices()] = True
    keep = faces[~in_nose[faces].all(1)]
    uv = cam.project(v) - (x0, y0)
    tri = uv[keep]
    lo, hi = tri.min(1), tri.max(1)
    tri = tri[(hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] <= x1 - x0) & (lo[:, 1] <= y1 - y0)]
    im = Image.new("1", (max(x1 - x0, 1), max(y1 - y0, 1)), 0)
    draw = ImageDraw.Draw(im)
    for t in tri:
        draw.polygon([tuple(p) for p in t], fill=1)
    mask = ndimage.binary_fill_holes(np.asarray(im, dtype=bool))
    edge = mask & ~ndimage.binary_erosion(mask, border_value=1)
    ys, xs = np.nonzero(edge)
    return np.c_[xs + x0, ys + y0].astype(np.float64)


def _image_normals(cam, X: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Vertex normalinin görüntüdeki birim yönü; dış hatta bu yön burnun dışına bakar."""
    d = cam.project(X + n) - cam.project(X)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def _px_per_mm(cam, X: np.ndarray) -> float:
    z = (np.asarray(X) @ np.asarray(cam.R).T + cam.t)[:, 2]
    return float(cam.K[0, 0] / np.median(z))


def _view_kind(key: str) -> str | None:
    if key in PROFILE_KEYS:
        return "profile"
    if key in OBLIQUE_KEYS:
        return "oblique"
    return None


# ----------------------------------------------------------------------------- çapalar

def _anchor_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    table = nose_anchor_table()
    vn = vertex_normals(vertices, faces)
    tri = np.asarray(faces, dtype=np.int64)[table["face_idx"]]
    n = (vn[tri] * table["bary"][:, :, None]).sum(1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def anchor_targets(fit, faces_mp: dict) -> dict[str, dict]:
    """Yüz bulunan her görüntüde 13 çapanın pikseli ve ağırlığı (kameraya bakmayan → 0)."""
    X = anchor_points(fit.vertices, fit.faces)
    n = _anchor_normals(fit.vertices, fit.faces)
    out = {}
    for key, cam in fit.cameras.items():
        face = faces_mp.get(key)
        if face is None:
            continue
        w, h = cam.size
        p = np.asarray(face.points)[ANCHOR_IDS]
        uv = np.c_[p[:, 0] * w, p[:, 1] * h]
        to_cam = _cam_center(cam) - X
        cos = (n * to_cam).sum(1) / np.linalg.norm(to_cam, axis=1)
        weight = np.clip((cos - FACING_MIN) / (FACING_FULL - FACING_MIN), 0.0, 1.0)
        out[key] = {"landmarks": ANCHOR_IDS.copy(), "uv": uv, "w": weight}
    return out


# ----------------------------------------------------------------------------- silüet

def _edge_strength(image: np.ndarray, pts: np.ndarray, nrm: np.ndarray, sigma: float) -> np.ndarray:
    """Arama çizgisi noktalarında (K, S, 2) normal yönündeki renk kenarı gücü, (K, S).

    Gri yerine üç kanal: kenara yakın koyulaşan ten, griye çevrilince arka planla aynı tona düşebiliyor.
    Yalnız arama bölgesi kırpılıp bulanıklaştırılır (2048 px fotoğrafta hızlı kalsın).
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        img = img[..., None]
    h, w = img.shape[:2]
    pad = int(3 * sigma) + 2
    x0, y0 = (np.floor(pts.reshape(-1, 2).min(0)) - pad).astype(int).clip(0)
    x1, y1 = np.ceil(pts.reshape(-1, 2).max(0)) + pad
    x1, y1 = int(min(x1, w)), int(min(y1, h))
    if x1 - x0 < 3 or y1 - y0 < 3:
        raise ValueError("Burun görüntünün dışında kalıyor")
    crop = img[y0:y1, x0:x1]
    coords = [pts[..., 1].ravel() - y0, pts[..., 0].ravel() - x0]
    total = np.zeros(pts.shape[:2], dtype=np.float64)
    for c in range(crop.shape[2]):
        ch = ndimage.gaussian_filter(crop[..., c], sigma)
        gy, gx = np.gradient(ch)
        gxs = ndimage.map_coordinates(gx, coords, order=1, mode="nearest").reshape(pts.shape[:2])
        gys = ndimage.map_coordinates(gy, coords, order=1, mode="nearest").reshape(pts.shape[:2])
        total += (gxs * nrm[:, None, 0] + gys * nrm[:, None, 1]) ** 2
    return np.sqrt(total)


def silhouette_targets(fit, image: np.ndarray, key: str, conf: float) -> dict:
    """Tek görüntüde burun dış hattına oturan kenar noktaları.

    Dönen sözlük: uv (M, 2) px, w (M,) 0..1 nokta güveni, vid (M,) eşlenen FLAME vertex'i,
    model_uv (M, 2) mevcut burnun izdüşümü, conf görüntü güveni.
    """
    cam = fit.cameras[key]
    v = np.asarray(fit.vertices, dtype=np.float64)
    faces = np.asarray(fit.faces, dtype=np.int64)
    vid = nose_contour(v, faces, cam)
    if len(vid) < 5:
        raise ValueError(f"{key}: burun dış hattı bulunamadı ({len(vid)} nokta)")
    X = v[vid]
    p0 = cam.project(X)
    nrm = _image_normals(cam, X, vertex_normals(v, faces)[vid])
    ppm = _px_per_mm(cam, X)

    r = SEARCH_MM * ppm
    s = np.linspace(-r, r, max(int(2 * r) + 1, 9))
    pts = p0[:, None, :] + s[None, :, None] * nrm[:, None, :]          # (K, S, 2)
    g = _edge_strength(image, pts, nrm, max(1.0, SMOOTH_MM * ppm))
    # ±45°'de burun ucu uzak yanağın dış hattına çok yaklaşır; o kenar burnun sanılmasın diye
    # fit'in burun dışı dış hattına HEAD_MARGIN_MM'den yakın örnekler aranmaz.
    flat = pts.reshape(-1, 2)
    head = _head_outline(v, faces, cam, np.array([flat.min(0), flat.max(0)]))
    if len(head):
        near_head = cKDTree(head).query(flat)[0].reshape(g.shape) < HEAD_MARGIN_MM * ppm
        g = np.where(near_head, 0.0, g)
    # Dış hat nesnenin en dıştaki kenarıdır: yeterince güçlü yerel zirvelerden en dıştakini (en büyük s) seç.
    # En güçlüsü çoğu zaman içerideki gölge/kıvrım kenarı oluyor (kenara doğru koyulaşan ten).
    local = np.zeros_like(g, dtype=bool)
    local[:, 1:-1] = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] >= g[:, 2:])
    strong = local & (g >= OUTER_PEAK_FRAC * g.max(1, keepdims=True))
    strong[np.arange(len(g)), g.argmax(1)] = True
    best = len(s) - 1 - np.argmax(strong[:, ::-1], axis=1)
    peak = g[np.arange(len(g)), best]
    ratio = peak / np.maximum(np.median(g, axis=1), 1e-6)
    offset = s[best]
    inside = (pts[np.arange(len(g)), best] >= 0).all(1) & (pts[np.arange(len(g)), best, 0] < cam.size[0] - 1) \
        & (pts[np.arange(len(g)), best, 1] < cam.size[1] - 1)
    ok = (ratio >= MIN_PEAK_RATIO) & inside

    # komşularıyla tutarsız ofsetleri at (dış hat düzgün bir eğridir)
    if ok.sum() >= 5:
        tree = cKDTree(p0[ok])
        k = min(6, int(ok.sum()))
        _, nb = tree.query(p0, k=k)
        med = np.median(offset[ok][nb], axis=1)
        ok &= np.abs(offset - med) <= OUTLIER_MM * ppm
    if ok.sum() < 5:
        raise ValueError(f"{key}: burun kenarı bulunamadı ({int(ok.sum())} nokta)")

    strength = np.clip((ratio[ok] - MIN_PEAK_RATIO) / MIN_PEAK_RATIO, 0.2, 1.0)
    uv = p0[ok] + offset[ok, None] * nrm[ok]
    return {"uv": uv, "w": strength, "vid": vid[ok], "model_uv": p0[ok], "conf": conf}


def extract_targets(fit, images, faces) -> dict:
    """Çapa ve silüet hedefleri.

    {"anchors": {key: {"landmarks", "uv" (13,2), "w" (13,)}},
     "silhouette": {key: {"uv" (M,2), "w" (M,), "vid" (M,), "model_uv" (M,2), "conf"}},
     "skipped": {key: neden}}
    """
    out = {"anchors": anchor_targets(fit, faces), "silhouette": {}, "skipped": {}}
    for key, img in images.items():
        kind = _view_kind(key)
        if kind is None:
            continue
        if key not in fit.cameras:
            out["skipped"][key] = "kamera FitResult'ta yok"
            log.info("Burun silüeti: %s atlandı (kamera yok)", key)
            continue
        try:
            out["silhouette"][key] = silhouette_targets(fit, img, key, CONF[kind])
        except ValueError as exc:  # bir görüntü bozuksa diğerleriyle devam
            out["skipped"][key] = str(exc)
            log.warning("Burun silüeti: %s", exc)
    if not out["anchors"] and not out["silhouette"]:
        raise ValueError("Hiçbir görüntüden burun hedefi çıkmadı")
    return out


# ----------------------------------------------------------------------------- hata ayıklama

def debug_overlays(fit, images, targets: dict, out_dir: Path = DEBUG_DIR, prefix: str = "") -> list[Path]:
    """Her görüntü için kırmızı: FLAME burnu ve dış hattı; yeşil: çıkarılan silüet ve çapalar."""
    from PIL import Image, ImageDraw

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = nose_vertices()
    written = []
    for key, cam in fit.cameras.items():
        if key not in images:
            continue
        im = Image.fromarray(np.asarray(images[key], dtype=np.uint8)).convert("RGB")
        d = ImageDraw.Draw(im)
        rad = max(2, im.width // 400)
        for x, y in cam.project(np.asarray(fit.vertices, dtype=np.float64)[idx]):
            d.point((x, y), fill=(200, 40, 40))
        contour = nose_contour(fit.vertices, fit.faces, cam)
        for x, y in cam.project(np.asarray(fit.vertices, dtype=np.float64)[contour]):
            d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=(255, 0, 0))
        sil = targets["silhouette"].get(key)
        if sil is not None:
            for (x, y), w in zip(sil["uv"], sil["w"]):
                d.ellipse((x - rad, y - rad, x + rad, y + rad), fill=(0, int(120 + 135 * w), 0))
        anc = targets["anchors"].get(key)
        if anc is not None:
            model = cam.project(anchor_points(fit.vertices, fit.faces))
            for (x, y), (mx, my), w in zip(anc["uv"], model, anc["w"]):
                d.line((mx, my, x, y), fill=(255, 255, 0), width=max(1, rad // 2))
                color = (0, 255, 0) if w > 0 else (120, 120, 120)
                d.rectangle((x - 2 * rad, y - 2 * rad, x + 2 * rad, y + 2 * rad), outline=color, width=rad)
        # burun çevresine kırp, okunur olsun
        pts = cam.project(np.asarray(fit.vertices, dtype=np.float64)[idx])
        lo, hi = pts.min(0), pts.max(0)
        pad = 0.6 * (hi - lo).max()
        box = tuple(int(c) for c in (lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad))
        path = out_dir / f"{prefix}{key}_nose.png"
        im.crop(box).save(path)
        written.append(path)
    return written
