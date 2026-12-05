"""Silüet kanıtı: segmentasyondan işaretli uzaklık haritaları, profil kamerası ve kontur seçimi.

Neden: 105 landmark yalnız yüzün içini bağlıyor; burun profili, alın, çene ucu, yanak dış hattı ve saç
hacmi FLAME istatistiğine kalıyordu ve iki farklı kişi aynı ortalama kafaya çöküyordu. Burada her
fotoğraftaki kişi/saç/yüz derisi ayrıştırması (vision/segment.py) şu kayıplara çevrilir:

  skin   modelin DIŞ hattı (yüz, alın, burun, dudak, üst boyun) ↔ ten–arka plan sınırı (iki yönlü)
  hair   kafatası/alın dış hattı ↔ saç–arka plan sınırı (iki yönlü; "saç kabuğu" hacmi buradan gelir)
  inside dış hattaki model noktası kişi maskesinin dışına taşamaz (tek yönlü)
  jaw    ön/çapraz bakışta çenenin örtme konturu ↔ yüz derisi–boyun sınırı (iki yönlü)

Kayıp, model noktasının izdüşümünde işaretli uzaklık haritasından (SDF, piksel; dışarısı +) çift doğrusal
örneklenir; böylece türevlenebilir ve eşleme aramaya gerek kalmaz. Her nokta, en yakın fotoğraf sınırı
doğru türdeyse kullanılır (ör. alın noktası saç kenarına çekilmesin): D_B(p) < |sdf(p)| + TOL.

Profil fotoğraflarında MediaPipe yüz bulamadığı için kamera burada kestirilir: birkaç yaw/pitch adayıyla
model kafa maskesi fotoğrafın kafa maskesine (yüz derisi +, saç yarım +, arka plan −) kaba ölçek ve
öteleme taramasıyla oturtulur; ince ayar landmark_fit içindeki silüet kayıplarıyla yapılır.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from ..segment import BACKGROUND, BODY_SKIN, CLOTHES, FACE_SKIN, HAIR, Segmentation, segment
from .pose import yaw_rotation
from .result import Camera

GATE = 0.07          # iki yönlü kayıpta en uzak sınır, segmentasyon uzun kenarına oranla
GATE_HAIR = 0.12     # saç kabuğu 4–5 cm büyüyebilsin diye daha geniş
TOL_PX = 2.5         # en yakın sınırın doğru türde sayılması için pay (segmentasyon pikseli)
SIL_COS = 0.55       # dış hat noktası: |normal · bakış| bundan küçük
JAW_COS = 0.30       # örtme konturu (çene) noktası
MIN_PERSON_FRAC = 0.02  # kişi maskesi bundan küçükse görünüm kullanılmaz (sentetik siyah görüntü vb.)


@dataclass
class ViewTarget:
    scale: float                   # segmentasyon pikseli / orijinal piksel
    size: tuple[int, int]          # segmentasyon (w, h)
    seg: Segmentation
    sdf_person: np.ndarray         # (h, w) dışarısı +
    sdf_face: np.ndarray           # yüz derisi (+ saç) maskesi için
    d_skin: np.ndarray             # ten–arka plan sınırına uzaklık
    d_hair: np.ndarray             # saç–arka plan sınırına uzaklık
    d_jaw: np.ndarray              # yüz derisi–boyun/kıyafet sınırına uzaklık
    t_person: torch.Tensor | None = None
    t_face: torch.Tensor | None = None


def _sdf(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    inn = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    sdf = (out - inn).astype(np.float32)
    return cv2.GaussianBlur(sdf, (0, 0), 1.2)  # merdiven etkisi gradyanı bozmasın


def _dist_to(boundary: np.ndarray) -> np.ndarray:
    if not boundary.any():
        return np.full(boundary.shape, 1e6, np.float32)
    return cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 5)


def _clean(mask: np.ndarray) -> np.ndarray:
    """Küçük adacıkları at, en büyük bileşen kalsın."""
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2:
        return mask
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == big


def prepare(images: dict[str, np.ndarray], device) -> dict[str, ViewTarget]:
    """Her fotoğraf için segmentasyon ve uzaklık haritaları. Kişi bulunamayan görünüm atlanır."""
    out: dict[str, ViewTarget] = {}
    k3 = np.ones((3, 3), np.uint8)
    for key, img in images.items():
        try:
            seg = segment(img)
        except Exception:
            continue
        lab = seg.labels
        person = _clean(lab != BACKGROUND)
        if person.mean() < MIN_PERSON_FRAC:
            continue
        face = lab == FACE_SKIN
        hair = lab == HAIR
        skin = face | (lab == BODY_SKIN)
        # Kişi sınırı: içteki piksel kişi, komşusu arka plan
        edge = person & cv2.dilate((~person).astype(np.uint8), k3).astype(bool)
        near = lambda m: cv2.dilate(m.astype(np.uint8), k3, iterations=2).astype(bool)  # noqa: E731
        b_skin = edge & near(skin) & ~near(hair & ~skin)
        b_hair = edge & near(hair)
        # Çene hattı: yüz derisinin vücut derisi ya da kıyafete komşu kenarı
        face_m = _clean(face) if face.any() else face
        f_edge = face_m & cv2.dilate((~face_m).astype(np.uint8), k3).astype(bool)
        b_jaw = f_edge & near((lab == BODY_SKIN) | (lab == CLOTHES))
        h, w = lab.shape
        vt = ViewTarget(seg.scale, (w, h), seg, _sdf(person), _sdf(face_m),
                        _dist_to(b_skin), _dist_to(b_hair), _dist_to(b_jaw))
        vt.t_person = torch.tensor(vt.sdf_person, device=device)[None, None]
        vt.t_face = torch.tensor(vt.sdf_face, device=device)[None, None]
        out[key] = vt
    return out


def _sample_np(img: np.ndarray, q: np.ndarray) -> np.ndarray:
    h, w = img.shape
    j = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
    i = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    return np.where(inside, img[i, j], np.inf)


def sample_t(sdf_t: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """(N, 2) segmentasyon pikseli → SDF, çift doğrusal ve türevlenebilir."""
    h, w = sdf_t.shape[-2:]
    g = torch.stack([q[:, 0] / (w - 1) * 2 - 1, q[:, 1] / (h - 1) * 2 - 1], 1)
    return torch.nn.functional.grid_sample(sdf_t, g[None, None], mode="bilinear",
                                           padding_mode="border", align_corners=True)[0, 0, 0]


def to_seg(p: np.ndarray | torch.Tensor, scale: float):
    """Orijinal piksel → segmentasyon pikseli (piksel merkezleri hizalı)."""
    return (p + 0.5) * scale - 0.5


def vertex_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, faces[:, i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.median(n[faces[:, 0], 2]) < 0:
        n = -n
    return n


@dataclass
class Subsets:
    """Vertex alt kümeleri (bool, 5023)."""
    outer: np.ndarray     # dış hat kayıplarına girebilenler (kulak, göz küresi, alt boyun hariç)
    hairable: np.ndarray  # saç kabuğu olabilecekler (kafatası + alın)
    jaw: np.ndarray       # alt yüz (çene örtme konturu)
    render: np.ndarray    # model maskesine çizilen üçgenler (F,) bool
    head_tri: np.ndarray  # profil kaba taraması için baş üçgenleri (boyun hariç)
    beard: np.ndarray     # alt yüz + ön üst boyun: sakal "saç" sınıfına düşse de yüz silüetidir


def subsets(v: np.ndarray, faces: np.ndarray, masks: dict[str, np.ndarray]) -> Subsets:
    n = len(v)

    def m(*names):
        out = np.zeros(n, bool)
        for k in names:
            out[masks[k]] = True
        return out

    chin_y = float(v[masks["face"], 1].min())
    nose_tip_y = float(v[masks["nose"]][np.argmax(v[masks["nose"], 2]), 1])
    neck = m("neck", "boundary")
    upper_neck = neck & (v[:, 1] > chin_y - 45.0) & (v[:, 2] > -40.0)
    outer = (m("face", "forehead", "nose", "lips", "scalp") | upper_neck) & ~m(
        "left_ear", "right_ear", "left_eyeball", "right_eyeball")
    outer &= ~(neck & ~upper_neck)
    hairable = m("scalp", "forehead") & ~m("left_ear", "right_ear")
    jaw = m("face") & (v[:, 1] < nose_tip_y - 10.0) & ~m("lips", "nose")
    render = np.ones(len(faces), bool)
    head_v = ~neck
    head_tri = head_v[faces].all(1)
    beard = (jaw | m("lips") | (upper_neck & (v[:, 2] > -15.0))) & outer
    return Subsets(outer, hairable, jaw, render, head_tri, beard)


def _project(cam_R, cam_t, K, X):
    pc = X @ cam_R.T + cam_t
    p = pc @ K.T
    return p[:, :2] / p[:, 2:3], pc[:, 2]


def _raster(q: np.ndarray, faces: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    pts = np.round(q[faces] * 4).astype(np.int32)
    cv2.fillPoly(mask, list(pts), 1, lineType=cv2.LINE_8, shift=2)
    return mask


def select(v: np.ndarray, faces: np.ndarray, normals: np.ndarray, R: np.ndarray, t: np.ndarray,
           K: np.ndarray, tgt: ViewTarget, sub: Subsets, use_jaw: bool,
           use_skin: bool = True, use_hair: bool = True) -> dict[str, np.ndarray]:
    """Bu bakışta hangi vertex hangi kayba girer. Döner: terim adı → vertex numaraları.

    use_skin=False (ön/çapraz): yanak dış hattının en yakın "ten" sınırı çoğu zaman kulağın kenarı;
    yanak oraya çekilince yüz 15 mm genişliyordu. Bu görünümlerde yüz hattını landmark + çene konturu taşır.
    """
    xy, z = _project(R, t, K, v)
    q = to_seg(xy, tgt.scale)
    w, h = tgt.size
    mask = _raster(q, faces[sub.render], (w, h))
    # Delikleri (göz yuvası, ağız) doldur: yalnız DIŞ kenar silüettir
    cn, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, cn, -1, 1, -1)
    din = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    on_edge = _sample_np(din, q) < 1.8
    cam_c = -R.T @ t
    d = cam_c - v
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos = (normals * d).sum(1)
    long_seg = max(w, h)

    cand = sub.outer & on_edge & (np.abs(cos) < SIL_COS)
    sp = _sample_np(tgt.sdf_person, q)
    asp = np.abs(sp)
    ds = _sample_np(tgt.d_skin, q)
    dh = _sample_np(tgt.d_hair, q)
    sel_skin = cand & (asp < GATE * long_seg) & (ds < asp + TOL_PX)
    # Sakallı çene/boyun: kişi sınırının türü ne olursa olsun yüz silüetidir (sakal saç sınıfına düşüyor;
    # bu olmadan profilde çene altı hiç bağlanmıyor ve sarkık kalıyordu)
    sel_skin |= cand & sub.beard & (asp < GATE * long_seg)
    if not use_skin:
        sel_skin = np.zeros_like(sel_skin)
    sel_hair = cand & sub.hairable & ~sel_skin & (asp < GATE_HAIR * long_seg) & (dh < asp + TOL_PX)
    if not use_hair:
        sel_hair = np.zeros_like(sel_hair)
    sel_in = cand & ~sel_skin & ~sel_hair & (sp > 0) & np.isfinite(sp)
    out = {"skin": np.flatnonzero(sel_skin), "hair": np.flatnonzero(sel_hair), "inside": np.flatnonzero(sel_in)}

    if use_jaw:
        # Örtme konturu: görünür ve normali bakışa dik alt yüz noktaları (z-tamponu ile görünürlük)
        zb = np.full((h, w), np.inf, np.float32)
        ij = np.clip(np.round(q).astype(int), 0, [w - 1, h - 1])
        order = np.argsort(-z)
        zb[ij[order, 1], ij[order, 0]] = z[order]
        zb = cv2.erode(zb, np.ones((3, 3), np.uint8))
        vis = z <= zb[ij[:, 1], ij[:, 0]] + 4.0
        jc = sub.jaw & vis & (np.abs(cos) < JAW_COS)
        sf = _sample_np(tgt.sdf_face, q)
        dj = _sample_np(tgt.d_jaw, q)
        sel_jaw = jc & (np.abs(sf) < GATE * long_seg) & (dj < np.abs(sf) + TOL_PX)
        out["jaw"] = np.flatnonzero(sel_jaw)
    return out


def hair_cover(v: np.ndarray, normals: np.ndarray, views: list) -> np.ndarray:
    """Her vertex için, onu önden gören fotoğraflarda saç etiketine düşme oranı; hiç görülmeyen NaN.

    views: (R, t, K, ViewTarget) listesi. Saç kabuğunun nerede başlayacağını FLAME'in alın maskesi değil,
    kişinin fotoğraftaki gerçek saç çizgisi belirlesin diye.
    """
    hit = np.zeros(len(v))
    seen = np.zeros(len(v))
    for R, t, K, tgt in views:
        xy, _ = _project(R, t, K, v)
        q = to_seg(xy, tgt.scale)
        cam_c = -R.T @ t
        d = cam_c - v
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        facing = (normals * d).sum(1) > 0.35
        h, w = tgt.seg.labels.shape
        j = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
        i = np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
        lab = tgt.seg.labels[i, j]
        ok = facing & (lab != BACKGROUND)
        seen += ok
        hit += ok & (lab == HAIR)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(seen > 0, hit / np.maximum(seen, 1), np.nan)


def _rx(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def init_profile_camera(v: np.ndarray, faces: np.ndarray, sub: Subsets, tgt: ViewTarget,
                        f_px: float, size: tuple[int, int], yaw_sign: float) -> tuple[Camera, float]:
    """Profil kamerası kaba kestirimi. Döner: (kamera, skor ∈ [-1, 1])."""
    w0, h0 = size
    lab = tgt.seg.labels
    # Kaba tarama yarım çözünürlükte
    s2 = 0.5
    labs = cv2.resize(lab, None, fx=s2, fy=s2, interpolation=cv2.INTER_NEAREST)
    score_map = np.zeros(labs.shape, np.float32)
    score_map[labs == FACE_SKIN] = 1.0
    score_map[labs == HAIR] = 0.5
    score_map[labs == BACKGROUND] = -1.0
    hs, ws = labs.shape
    tri = faces[sub.head_tri]
    head = np.unique(tri)
    c = v[head].mean(0)
    sc = tgt.scale * s2
    # Fotoğraftaki baş yüksekliği (saç + yüz derisi) → ölçek başlangıcı
    rows = np.flatnonzero(((labs == FACE_SKIN) | (labs == HAIR)).any(1))
    head_h = (rows[-1] - rows[0]) if len(rows) > 1 else hs * 0.4
    best = (-np.inf, None)
    for sgn in (yaw_sign, -yaw_sign):
        for yaw in (75.0, 90.0, 105.0):
            for pitch in (-12.0, 0.0, 12.0):
                R = _rx(pitch) @ yaw_rotation(sgn * yaw)
                D0 = 600.0
                t0 = -R @ c + np.array([0.0, 0.0, D0])
                K = np.array([[f_px, 0, w0 / 2], [0, f_px, h0 / 2], [0, 0, 1.0]])
                xy, _ = _project(R, t0, K, v)
                q0 = xy * sc
                hm = q0[head, 1].max() - q0[head, 1].min()
                for k in np.linspace(0.80, 1.05, 6):
                    s = head_h * k / max(hm, 1e-6)
                    q = (q0 - q0[head].mean(0)) * s
                    lo = q[head].min(0)
                    q = q - lo + 1
                    tw, th = np.ceil(q[head].max(0)).astype(int) + 2
                    if tw >= ws or th >= hs or tw < 8 or th < 8:
                        continue
                    templ = _raster(q, tri, (tw, th)).astype(np.float32)
                    area = templ.sum()
                    res = cv2.matchTemplate(score_map, templ, cv2.TM_CCORR)
                    _, mx, _, loc = cv2.minMaxLoc(res)
                    sc_norm = mx / max(area, 1.0)
                    if sc_norm > best[0]:
                        # Şablon sol üstü loc'ta: kafa merkezinin fotoğraftaki yeri ve uzaklık
                        center_seg = np.array(loc, float) + (-lo + 1)
                        center_px = (center_seg + 0.5) / sc - 0.5
                        D = D0 / s
                        tc = np.array([(center_px[0] - w0 / 2) * D / f_px, (center_px[1] - h0 / 2) * D / f_px, D])
                        best = (sc_norm, Camera(K.copy(), R, -R @ c + tc, size))
    return best[1], float(best[0])
