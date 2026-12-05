"""Fotoğraflardan FLAME UV dokusu (KARAR.md: kendi NumPy/OpenCV rasterizer'ımız, NC lisanslı araç yok).

Adımlar:
1. UV rasterizasyonu (UV düzeni sabit, bir kez hesaplanıp önbelleğe alınır): her dokunun (texel)
   hangi üçgene düştüğü ve barisentrik ağırlıkları.
2. Her texel'in 3B konumu ve normali, verilen vertex'lerden.
3. Her fotoğraf için: texel'i kameraya izdüşür, görünürlük (derinlik tamponu), ağırlık = cos(normal, bakış)^p.
   Kafa/çene kenarlarında duvar/arka plan sızıntısı kenar rengiyle bastırılır.
4. Renk eşitleme: yan fotoğrafların renk kazancı, ön fotoğrafla örtüşen yüz bölgesinin medyanına göre ayarlanır.
5. Harmanlama: yüz, alın, göz küreleri, kulaklar, görünen kafatası/saç ve çene altı üst boyun fotoğraftan alınır.
   Görünmeyen arka kafatası, görünen üst/yan kafatasından 3B pürüzsüz tamamlama ile (saçlıda saç, kelde ten);
   arka kulak kulak tonuyla; alt boyun doğal gölgeli boyun tonuyla kapatılır.
6. UV adaları arasındaki boşluklar en yakın renkle doldurulur (dikişte sızıntı olmasın).

Doku görüntüsünde piksel: x = u * W, y = (1 - v) * H. vt olduğu gibi GLB'ye verilir (trimesh v'yi çevirir).
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..fit.flame import MASKS_PKL, UvLayout, load_pickle
from ..fit.result import Camera

TEX_SIZE = int(os.environ.get("VISION_TEX_SIZE", "2048"))
PROFILE_FACE_W = 0.15    # profil fotoğrafının saç dışı bölgelerdeki ağırlık çarpanı
PROFILE_EAR_CLEAR_MM = 15.0  # profil fotoğrafı kulağa bu kadar yakın yerlere hiç boya vermez,
PRIOR_W_SCALP = 0.4      # saçsız modda kel kafatası alın rengine güçlü bağlı (boyun/kulak tonu yayılıp koyulaştırmasın)
PRIOR_W_NOSE = 0.5       # burunda güçlü ten çapası: görülmeyen burun altı, delik koyuluğu/dudak kırmızısıyla dolmasın
DEPTH_JUMP_MM = (10.0, 30.0)  # bu fotoğrafta modelin dış kenarı / örtme sınırı: derinlik sıçraması bu aralıkta 0→1
EDGE_DAMP = 0.85         # kenara düşen texel'in fotoğraf ağırlığı bu oranda düşer (arka plan/saç kenardan sızmasın)
HAIR_PRIOR_W = 0.05      # saç alanında FLAME maskesi zayıf çapa: fotoğrafta görülmeyen yerde (kafa arkası) maske kalır
HAIR_SMOOTH = 0.5        # saç alanının mesh üzerinde yumuşaklığı (ense saç çizgisi keskin basamak olmasın)
HAIR_EDGE = (0.35, 0.65) # yumuşak alan bu aralıkta 0→1 geçer (geniş gri bant olmasın)
NECK_FACE_TONE = 0.5     # boyun çapası: üst boyun tonu ile (biraz koyu) yanak tonunun karışımı
PROFILE_EAR_RAMP_MM = 20.0   # sonra bu mesafede tam ağırlığa çıkar. Fotoğraftaki gerçek kulak, ortalama FLAME
                             # kulağından birkaç cm farklı yerde; kulağın altına/arkasına ikinci kulak boyanıyordu.
COS_POWER = 6.0          # ağırlık = cos^p; dik bakan fotoğraf baskın, çaprazda çift görüntü azalır
COS_MIN = 0.14           # yüz için en yatık bakış
COS_MIN_SCALP = 0.24     # kafatasında kenar/arka plan sızıntısını azaltmak için daha sıkı açı
COS_MIN_EAR = 0.18       # kulakta makul bakış açısı
DEPTH_EPS_MM = 3.0       # derinlik tamponunda görünürlük toleransı
ZBUF_LONG_SIDE = 800     # derinlik tamponu çözünürlüğü (burun kanadı/çene keskinliği)
GAIN_LIMITS = (0.75, 1.35)
BG_DIST_THRESH = 28.0    # üst köşe arka plan rengine bu kadar yakın kenar örnekleri bastırılır
NECK_FADE_TOP_MM = 2.0   # çene ucunun bu kadar altından başlayıp
NECK_FADE_BOT_MM = 16.0  # bu kadar altında boyun fotoğraf katkısı 0'a iner (yaka/kıyafet girmesin)
EAR_PHOTO_W = 0.0        # kulak fotoğraftan alınmaz: ortalama FLAME kulağı gerçek kulağa oturmuyor, saç/boyun
                         # parçaları kulağa boyanıyordu. Kulak rengi çevre tenden yayılır, şekli ışıkla görünür.
DIFFUSE_SMOOTH = 0.3     # renk yayılımında komşu farkı cezası (büyüdükçe renk daha uzağa yayılır)
PRIOR_W = 0.01           # yüz/boyun ten rengi çapası: fotoğraftan uzak yerler yavaşça bu tona döner
PRIOR_W_EAR = 0.05       # kulakta ten çapası biraz daha güçlü (favori/saç koyuluğu kulağa taşmasın)
NAPE_TOP_Y_MM = -50.0    # kafatası (saç) maskesi kulak memesi altında boyuna yumuşakça geçer
NAPE_BOT_Y_MM = -80.0    # bunun altında kalan FLAME 'scalp' vertex'leri aslında ense/boyundur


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
def _nose_mask() -> np.ndarray:
    out = np.zeros(5023, np.float32)
    out[np.asarray(load_pickle(MASKS_PKL)["nose"], np.int64)] = 1.0
    return out


@lru_cache(maxsize=1)
def _region_masks() -> dict[str, np.ndarray]:
    """FLAME bölge maskeleri (5023,) float32."""
    masks = {k: np.asarray(v, np.int64) for k, v in load_pickle(MASKS_PKL).items()}

    def _m(*names: str) -> np.ndarray:
        out = np.zeros(5023, np.float32)
        for name in names:
            out[masks[name]] = 1.0
        return out

    face = _m("face", "forehead", "left_eyeball", "right_eyeball")
    scalp = _m("scalp")
    # Yüzle kesişen 23 kafatası vertex'i alın/şakak geçişi: yüz tarafında kalsa da yumuşak geçiş olur
    scalp_only = np.clip(scalp - face, 0.0, 1.0)
    ear = _m("left_ear", "right_ear")
    neck = _m("neck", "boundary")
    # Hiçbir maskede olmayan 200 geçiş vertex'i (ağız/göz içi, çene kenarı) yüz tarafına dahil
    assigned = np.clip(face + scalp_only + ear + neck, 0.0, 1.0)
    face = np.clip(face + (1.0 - assigned), 0.0, 1.0)

    cheek = _m("face")
    for k in ("nose", "lips", "eye_region", "forehead", "boundary"):
        cheek[masks[k]] = 0.0

    return {
        "face": face,
        "forehead": _m("forehead"),
        "scalp": scalp_only,
        "ear": ear,
        "neck": neck,
        "cheek": cheek,
        "face_idx": masks["face"],
        "forehead_idx": masks["forehead"],
    }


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


def _estimate_bg_color(img: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Üst köşelerden arka plan rengini kestirir; iki köşe tutarlıysa (renk, True) döner."""
    h, w = img.shape[:2]
    p = max(12, min(h, w) // 25)
    c1 = img[:p, :p].reshape(-1, 3).astype(np.float64)
    c2 = img[:p, -p:].reshape(-1, 3).astype(np.float64)
    m1, m2 = np.median(c1, axis=0), np.median(c2, axis=0)
    # İki üst köşe birbirine yakın ve kendi içinde düzgünse tekdüze arka plan vardır
    if np.linalg.norm(m1 - m2) < 35.0 and max(c1.std(), c2.std()) < 30.0:
        return 0.5 * (m1 + m2), True
    return None, False


def _fill_unseen_scalp(
    X: np.ndarray,
    photo: np.ndarray,
    wsum: np.ndarray,
    is_scalp: np.ndarray,
    forehead_top_y: float,
    skin: np.ndarray,
) -> np.ndarray:
    """Görünmeyen kafatası texel'leri için 3B pürüzsüz tamamlama (saçlıda saç, kelde ten).

    Alın üstü ve yan şakak/tepe bölgesindeki görünen kafatası örneklerinden (alın derisi hariç)
    3B en yakın komşu ortalaması + hafif doğal saç dokusu üretilir.
    """
    n = len(X)
    fallback = np.broadcast_to(skin, (n, 3)).copy()
    if not is_scalp.any():
        return fallback

    # Üst tepe veya şakak/kulak arkası: yüksek alınlı kişilerde alın teninin arka kafaya taşmasını engeller
    crown_or_side = (X[:, 1] > forehead_top_y) | (X[:, 2] < -35.0)
    src_mask = is_scalp & (wsum > 0.08) & crown_or_side
    if src_mask.sum() < 200:
        src_mask = is_scalp & (wsum > 0.05)
    if src_mask.sum() < 50:
        return fallback

    src_col = photo[src_mask]
    # Eğer görünen kafatasının en az %20'si ten renginden belirgin koyuysa (saçlı kafa, yüksek alınlılar dahil),
    # yalnızca gerçek saç kümesini al ki alın teni tepeye/arka kafaya bulaşmasın. Kel kişide hepsi ten tonunda kalır.
    skin_luma = float(skin.mean())
    src_luma = src_col.mean(1)
    p20 = float(np.percentile(src_luma, 20))
    if p20 < skin_luma - 40.0:
        keep = src_luma <= min(skin_luma - 48.0, p20 + 42.0)
        src_idx = np.flatnonzero(src_mask)[keep] if keep.sum() >= 50 else np.flatnonzero(src_mask)
    else:
        src_idx = np.flatnonzero(src_mask)

    hair_med = np.median(photo[src_idx], axis=0)
    hair_std = np.clip(np.std(photo[src_idx], axis=0), 2.0, 16.0)

    # 3B uzayda alt-örneklenmiş kaynaklardan hızlı ve dikişsiz kNN harmanlaması
    step = max(1, len(src_idx) // 800)
    sub = src_idx[::step]
    tree = cKDTree(X[sub])

    scalp_idx = np.flatnonzero(is_scalp)
    k = min(8, len(sub))
    dists, nn = tree.query(X[scalp_idx], k=k, workers=-1)
    if k == 1:
        dists, nn = dists[:, None], nn[:, None]
    w = 1.0 / (dists + 18.0) ** 2
    w /= w.sum(1, keepdims=True)
    interp = (photo[sub[nn]] * w[:, :, None]).sum(1)

    # Arka kafa tamamen tek renk plastik durmasın diye 3B koordinata bağlı çok hafif mat saç dokusu
    p = X[scalp_idx]
    theta = np.arctan2(p[:, 0], p[:, 2] + 75.0)
    grain = (
        0.55 * np.sin(theta * 58.0 + p[:, 1] * 0.08)
        + 0.30 * np.sin(theta * 113.0 - p[:, 1] * 0.14)
        + 0.15 * np.cos(p[:, 1] * 0.35 + theta * 29.0)
    )
    back_shade = np.clip(0.92 + 0.08 * (p[:, 1] / 120.0), 0.86, 1.02)
    base_scalp = (0.45 * interp + 0.55 * hair_med) * back_shade[:, None] + grain[:, None] * (0.25 * hair_std[None, :])
    fallback[scalp_idx] = np.clip(base_scalp, 0.0, 255.0)
    return fallback


def _seg_probs(img: np.ndarray, xy: np.ndarray) -> np.ndarray | None:
    """(M, 3) texel izdüşümlerinde [saç, arka plan, kıyafet] olasılığı (MediaPipe Selfie Multiclass, Apache-2.0).
    Hata olursa None (kapı uygulanmaz)."""
    try:
        from ..segment import BACKGROUND, CLOTHES, HAIR, segment

        seg = segment(img)
    except Exception:
        return None
    p = np.ascontiguousarray(seg.probs[..., [HAIR, BACKGROUND, CLOTHES]])
    return np.clip(_sample(p, xy * seg.scale), 0.0, 1.0)


def _depth_edge(zbuf: np.ndarray) -> np.ndarray:
    """Derinlik tamponunda sıçrama (modelin dış hattı, burun/kulak örtme sınırı): 0..1."""
    z = np.where(np.isfinite(zbuf), zbuf, 1e4).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    jump = cv2.dilate(z, k) - cv2.erode(z, k)
    lo, hi = DEPTH_JUMP_MM
    e = np.clip((jump - lo) / (hi - lo), 0.0, 1.0)
    return cv2.dilate(e, k)


def _diffuse_colors(
    v: np.ndarray,
    f: np.ndarray,
    corners: np.ndarray,
    bary: np.ndarray,
    photo: np.ndarray,
    conf: np.ndarray,
    prior: np.ndarray,
    prior_w: np.ndarray,
    smooth: float = DIFFUSE_SMOOTH,
) -> np.ndarray:
    """Texel'lerin fotoğraf rengini vertex'lere toplar, mesh üzerinde yayar; texel başına rengi döner.

    Çözülen: min Σ g_i |c_i - o_i|² + Σ p_i |c_i - prior_i|² + λ Σ_kenar |c_i - c_j|²,
    g_i = vertex'in ortalama fotoğraf güveni. 5023 bilinmeyenli seyrek sistem, ~30 ms.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    n = len(v)
    num = np.zeros((n, 3))
    den = np.zeros(n)
    mass = np.zeros(n)
    for c in range(3):
        idx = corners[:, c]
        w = conf * bary[:, c]
        den += np.bincount(idx, w, n)
        mass += np.bincount(idx, bary[:, c], n)
        for ch in range(3):
            num[:, ch] += np.bincount(idx, w * photo[:, ch], n)
    obs = num / np.maximum(den, 1e-9)[:, None]
    g = den / np.maximum(mass, 1e-9)

    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    M = (sp.diags(g + prior_w + 1e-6) + smooth * L).tocsc()
    rhs = g[:, None] * obs + prior_w[:, None] * prior
    c_v = splu(M).solve(rhs)
    return (c_v[corners] * bary[:, :, None]).sum(1)


def bake_texture(
    vertices: np.ndarray,
    cameras: dict[str, Camera],
    images: dict[str, np.ndarray],
    uv: UvLayout,
    size: int = TEX_SIZE,
    hair: bool = True,
) -> Image.Image:
    """hair=False: kafatası fotoğraftan (saç) alınmaz, ten rengi yayılımıyla dolar (saçsız model)."""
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

    rm = _region_masks()
    w_face = (rm["face"][corners] * bary).sum(1)
    w_scalp_raw = (rm["scalp"][corners] * bary).sum(1)
    w_ear = (rm["ear"][corners] * bary).sum(1)
    w_neck_raw = (rm["neck"][corners] * bary).sum(1)
    cheek = (rm["cheek"][corners] * bary).sum(1) > 0.99

    # FLAME 'scalp' maskesi ense/boyun yanlarında y=-158 mm'ye kadar iner; kulak altı enseyi boyuna aktar
    # ki yaka/kordon/kapüşon kafatası üstünden boyuna boyanmasın ve ense geçişi yumuşak olsun.
    scalp_keep = np.clip((X[:, 1] - NAPE_BOT_Y_MM) / (NAPE_TOP_Y_MM - NAPE_BOT_Y_MM), 0.0, 1.0)
    w_scalp = w_scalp_raw * scalp_keep
    w_neck = w_neck_raw + w_scalp_raw * (1.0 - scalp_keep)

    chin_y = float(v[rm["face_idx"], 1].min())
    forehead_top_y = float(np.percentile(v[rm["forehead_idx"], 1], 85))

    # Boyun: yalnızca çene altı ön bölgede (y > chin_y-16, z > -60) yumuşakça fotoğraf alınır;
    # yan ve alt boyundaki kapüşon/yaka/kordon dışarıda kalır.
    neck_y = np.clip((X[:, 1] - (chin_y - NECK_FADE_BOT_MM)) / (NECK_FADE_BOT_MM - NECK_FADE_TOP_MM), 0.0, 1.0)
    neck_z = np.clip((X[:, 2] - (-65.0)) / 30.0, 0.0, 1.0)
    neck_photo = neck_y * neck_z
    photo_region = np.clip(w_face + (w_scalp if hair else 0.0) + EAR_PHOTO_W * w_ear + w_neck * neck_photo, 0.0, 1.0)

    is_scalp = w_scalp > 0.5
    is_ear = w_ear > 0.5
    is_lower_chin = X[:, 1] < chin_y + 18.0
    cos_min = np.where(is_scalp, COS_MIN_SCALP, np.where(is_ear, COS_MIN_EAR, COS_MIN))

    # Kulağa uzaklık (vertex'te hesaplanıp texel'e aktarılır): profil fotoğrafı kulak çevresine boya vermez
    ear_idx = np.nonzero(rm["ear"] > 0.5)[0]
    d_ear_v = cKDTree(v[ear_idx]).query(v)[0]
    d_ear = (d_ear_v[corners] * bary).sum(1)
    profile_ear_keep = np.clip((d_ear - PROFILE_EAR_CLEAR_MM) / PROFILE_EAR_RAMP_MM, 0.0, 1.0)
    # Kulağın altı/arkası (yüz dışı): çapraz fotoğraflar da kulak memesini buraya boyuyordu → hiçbir fotoğraf
    # boya vermez, renk yayılımından dolar. Yüz tarafı (favori) etkilenmez.
    ear_mid_y = float(np.median(v[ear_idx, 1]))
    below_ear = (w_face < 0.5) & (X[:, 1] < ear_mid_y)
    all_ear_keep = np.where(below_ear, profile_ear_keep, 1.0)
    # Saçsız modda saçın bastırılacağı bölge: kaşların üstü (alın/kafatası) ve kulak ortasından yukarıda şakaklar
    brow_y = float(np.percentile(v[rm["forehead_idx"], 1], 5))
    zone_top = np.clip((X[:, 1] - brow_y) / 8.0, 0.0, 1.0)
    zone_side = np.clip((np.abs(X[:, 0]) - 48.0) / 8.0, 0.0, 1.0) * np.clip((X[:, 1] - ear_mid_y) / 8.0, 0.0, 1.0)
    hair_zone = np.maximum(zone_top, zone_side)
    hair_num = np.zeros(len(xs))
    hair_den = np.zeros(len(xs))

    views = [k for k in cameras if k in images]
    samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in views:
        cam, img = cameras[key], images[key]
        h, w = img.shape[:2]
        bg_col, has_bg = _estimate_bg_color(img)
        xy, z, center = _project(cam, X)
        to_cam = center - X
        to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
        cos = (N * to_cam).sum(1)
        inside = (xy[:, 0] >= 2) & (xy[:, 0] < w - 3) & (xy[:, 1] >= 2) & (xy[:, 1] < h - 3) & (z > 0)

        scale = ZBUF_LONG_SIDE / max(w, h)
        zbuf = _zbuffer(xy, z, (w, h), scale)
        ij = np.clip(np.floor(xy * scale).astype(np.int64), 0, [zbuf.shape[1] - 1, zbuf.shape[0] - 1])
        visible = inside & (z <= zbuf[ij[:, 1], ij[:, 0]] + DEPTH_EPS_MM)

        col = _sample(img, xy)
        weight = np.where(visible & (cos > cos_min), np.clip(cos, 0, 1) ** COS_POWER, 0.0)
        weight = weight * all_ear_keep
        # Derinlik sıçraması: modelin bu fotoğraftaki dış kenarına düşen texel'de fotoğraf arka plana/saça kayar
        weight = weight * (1.0 - EDGE_DAMP * _depth_edge(zbuf)[ij[:, 1], ij[:, 0]])
        # Semantik kapı: arka plan ve kıyafet pikseli hiçbir yere boya vermez; saçsız modda saç pikseli
        # alın üstü ve şakaklara boya vermez (kaş ve sakal bu bölgenin dışında).
        sp = _seg_probs(img, xy)
        if sp is not None:
            p_hair, p_bg, p_cloth = sp[:, 0], sp[:, 1], sp[:, 2]
            hw = np.where(visible & (cos > 0.2), cos ** 2, 0.0)
            hair_num += hw * p_hair
            hair_den += hw
            gate = (1.0 - p_bg) * (1.0 - p_cloth)
            if not hair:
                ph = np.clip((p_hair - 0.3) / 0.4, 0.0, 1.0)
                gate = gate * (1.0 - hair_zone * ph)
            weight = weight * gate

        # Arka plan sızıntısı koruması: çene ucu, kulak çevresi ve eğik kafatası kenarında
        # arka plan duvar rengine düşen pikselleri bastır (çene altı beyaz leke ve kulak kenarı temizlenir).
        if has_bg and bg_col is not None:
            bg_dist = np.linalg.norm(col - bg_col[None, :], axis=1)
            edge_risk = is_lower_chin | is_ear | (is_scalp & (cos < 0.50))
            bg_like = edge_risk & (bg_dist < BG_DIST_THRESH)
            if bg_like.any():
                damp = np.clip((bg_dist - 12.0) / (BG_DIST_THRESH - 12.0), 0.0, 1.0) ** 2
                weight = np.where(bg_like, weight * damp, weight)

        # Kulak kenarı saç/kıyafet koruması: kulak her zaman sıcak ten tonundadır;
        # kenardan sızan nötr-koyu siyah/gri saç veya kapüşon örneklerini (R-B düşük ve koyu) bastır.
        if is_ear.any():
            luma = col.mean(1)
            warmth = col[:, 0] - col[:, 2]
            non_skin_ear = is_ear & (luma < 95.0) & (warmth < 24.0)
            if non_skin_ear.any():
                weight = np.where(non_skin_ear, 0.0, weight)

        # Üst boyunda yaka/kordon/kapüşon sızıntısı: çok koyu ve nötr pikselleri (sakal sıcak/kahve kalır) bastır
        is_neck_zone = (w_neck > 0.3) & (neck_photo > 0.01)
        if is_neck_zone.any():
            luma = col.mean(1)
            warmth = col[:, 0] - col[:, 2]
            dark_collar = is_neck_zone & (luma < 52.0) & (warmth < 15.0)
            if dark_collar.any():
                weight = np.where(dark_collar, 0.0, weight)

        # Profil fotoğrafları (silüetle kestirilen kamera): kafatası/saçta tam, kulakta hiç (birkaç mm
        # kayma kulağı çift boyuyordu), yüzde az (yüzü ön/çapraz fotoğraflar daha keskin görüyor).
        if key.endswith("_profile"):
            weight = weight * np.where(is_ear, 0.0, np.where(is_scalp, 1.0, PROFILE_FACE_W))
            weight = weight * profile_ear_keep

        samples[key] = (col, weight)

    # Renk eşitleme: yan fotoğrafları ön fotoğrafa göre (örtüşen yüz bölgesinin medyanıyla; sakal/parlama etkilenmez)
    ref = "front" if "front" in samples else (views[0] if views else None)
    if ref is not None:
        ref_col, ref_w = samples[ref]
        for key in views:
            if key == ref:
                continue
            col, wk = samples[key]
            both = (ref_w > 0.12) & (wk > 0.12) & (w_face > 0.8)
            if both.sum() > 200:
                gain = np.median(ref_col[both], axis=0) / np.maximum(np.median(col[both], axis=0), 1.0)
                samples[key] = (col * np.clip(gain, *GAIN_LIMITS), wk)

    acc = np.zeros((len(xs), 3), np.float64)
    wsum = np.zeros(len(xs), np.float64)
    for key in views:
        col, wk = samples[key]
        acc += col * wk[:, None]
        wsum += wk

    # Saç / ten ayrımı (yüz dışında): fotoğrafların saç kanıtı mesh üzerinde yayılır; görülmeyen yerde FLAME
    # kafatası maskesi (ense rampasıyla) zayıf çapa. Maske sınırı ensede yataydı, saç düz çizgiyle bitiyordu.
    if hair:
        ev = hair_den > 1e-6
        hair_obs = np.where(ev, hair_num / np.maximum(hair_den, 1e-9), 0.0)
        hair_conf = np.clip(hair_den / 0.3, 0.0, 1.0)
        keep_v = np.clip((v[:, 1] - NAPE_BOT_Y_MM) / (NAPE_TOP_Y_MM - NAPE_BOT_Y_MM), 0.0, 1.0)
        prior_h = (rm["scalp"] * keep_v)[:, None].repeat(3, 1)
        field = _diffuse_colors(v, f3, corners, bary, hair_obs[:, None].repeat(3, 1), hair_conf, prior_h,
                                np.full(len(v), HAIR_PRIOR_W), smooth=HAIR_SMOOTH)[:, 0]
        lo, hi = HAIR_EDGE
        hfrac = np.clip((field - lo) / (hi - lo), 0.0, 1.0)
        hfrac = hfrac * hfrac * (3.0 - 2.0 * hfrac)
        nonface = w_scalp + w_neck
        w_scalp, w_neck = nonface * hfrac, nonface * (1.0 - hfrac)
        is_scalp = w_scalp > 0.5
        photo_region = np.clip(w_face + w_scalp + EAR_PHOTO_W * w_ear + w_neck * neck_photo, 0.0, 1.0)

    seen = wsum > 1e-6
    photo = np.zeros_like(acc)
    photo[seen] = acc[seen] / wsum[seen, None]

    # Ten rengi: ön fotoğrafın iyi gördüğü yanak/çene texel'lerinin medyanı
    good = seen & cheek
    if ref is not None:
        good &= samples[ref][1] > 0.25
    skin = np.median(photo[good], axis=0) if good.sum() > 100 else np.array([224.0, 182.0, 160.0])

    # Doğal boyun ten rengi: üst boyundaki ten tonunu kullan (yoksa yanak teninin hafif gölgeli hâli)
    upper_neck = seen & (w_neck > 0.5) & (X[:, 1] > chin_y - 12.0) & (wsum > 0.08)
    if upper_neck.sum() > 150:
        un_col = photo[upper_neck]
        # Koyu sakal ve aşırı parlak gömlek dışındaki üst boyun ten örnekleri
        luma = un_col.mean(1)
        sk_luma = float(skin.mean())
        skin_like = (luma > sk_luma * 0.55) & (luma < sk_luma * 1.10)
        neck_skin = np.median(un_col[skin_like], axis=0) if skin_like.sum() > 50 else skin * 0.88
    else:
        neck_skin = skin * 0.88

    # Kulak arka yüzü tonu: görünen kulak renginin hafif gölgelisi
    seen_ear = seen & is_ear & (wsum > 0.08)
    if seen_ear.sum() > 100:
        ear_col = photo[seen_ear]
        # Saç/duvar aykırılarını dışla: kulak teni ortalamada sıcak ve ten tonuna yakın
        ear_med = np.median(ear_col, axis=0)
        ear_back = np.clip(0.65 * ear_med + 0.35 * skin, 0, 255) * 0.90
    else:
        ear_back = skin * 0.90

    # Kafatası arka/görünmeyen tamamlama (3B uzayda, UV dikişsiz)
    scalp_fill = _fill_unseen_scalp(X, photo, wsum, is_scalp, forehead_top_y, skin)

    # Fotoğrafın katkısı: bölge × yumuşak görünürlük (UV sınırlarından sızıntı yapmadan doğrudan texel ağırlığıyla)
    vis_alpha = np.clip(wsum / 0.04, 0.0, 1.0)
    # Yumuşak S-eğrisi (smoothstep): kenar geçişi sert basamak yapmaz
    vis_alpha = vis_alpha * vis_alpha * (3.0 - 2.0 * vis_alpha)
    alpha = (photo_region * vis_alpha)[:, None]

    # Yüz/kulak/boyunda görülmeyen yerler: bölge başına düz renk yerine mesh üzerinde renk yayılımı.
    # Düz renkler FLAME maske sınırında basamak yapıyordu (kulak altında dikdörtgen, boyunda iki ton,
    # çene altında sakalın keskin bitişi). Yayılımda fotoğrafın iyi gördüğü yerlerin rengi komşuluk boyunca
    # sürer, uzaklaştıkça zayıf bir ten çapasına döner; aynı vertex dikişin iki yanında aynı rengi verir.
    prior = np.zeros((5023, 3))
    prior_w = np.zeros(5023)
    neck_anchor = NECK_FACE_TONE * skin * 0.92 + (1.0 - NECK_FACE_TONE) * neck_skin
    skin_regions = [(rm["face"], skin, PRIOR_W), (rm["neck"], neck_anchor, PRIOR_W)]
    skin_regions.append((_nose_mask(), skin, PRIOR_W_NOSE))
    if not hair:
        # Kel kafatası alın renginde: alnın iyi görülen, saçsız kısmının medyanı (yanak tonu alından farklıydı)
        fh = ((rm["forehead"][corners] * bary).sum(1) > 0.99) & (alpha[:, 0] > 0.7)
        if hair_den.any():
            fh &= np.where(hair_den > 1e-6, hair_num / np.maximum(hair_den, 1e-9), 1.0) < 0.3
        scalp_col = np.median(photo[fh], axis=0) if fh.sum() > 100 else skin
        skin_regions.insert(0, (rm["scalp"], scalp_col, PRIOR_W_SCALP))
    for mask, col, pw in (*skin_regions,
                          (rm["ear"], ear_back, PRIOR_W_EAR)):
        sel = mask > 0.5
        prior[sel], prior_w[sel] = col, pw
    obs_conf = alpha[:, 0] ** 2 * (1.0 - np.clip(w_scalp, 0.0, 1.0))  # kare: yatık görülen yer (burun deliği) az etkilesin   # saç kafatası rengi tene yayılmasın
    diffused = _diffuse_colors(v, f3, corners, bary, photo, obs_conf, prior, prior_w)

    # Bölge başına dolgu rengi (görünmeyen yerler için)
    w_skin = w_face + w_ear + w_neck + (0.0 if hair else w_scalp)
    if not hair:
        w_scalp = np.zeros_like(w_scalp)
    w_tot = np.maximum(w_skin + w_scalp, 1e-6)
    bg_fill = (w_skin[:, None] * diffused + w_scalp[:, None] * scalp_fill) / w_tot[:, None]

    out = np.zeros((size, size, 3), np.float32)
    out[ys, xs] = (photo * alpha + bg_fill * (1.0 - alpha)).astype(np.float32)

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
