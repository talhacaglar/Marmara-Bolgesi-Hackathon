"""refine_nose: sözleşmedeki giriş noktası, burun ofset çözücüsü ve güvenli geri dönüş.

Kural (SOZLESME.md, bölüm 2): yalnız burun maskesindeki 379 vertex değişir; sınır halkası ve maske dışı
birebir aynı kalır. Hata olursa fit.vertices aynen döner, hat burada asla durmaz.

Çözücü (İP 3, aşama 1): bilinmeyen burun ofseti ΔV (379×3). Gauss–Newton, her turda seyrek normal denklem:
    çapa:      Σ_görüntü Σ_çapa w · ‖(proj(çapa(V₀+ΔV)) − uv − sapma) / px_per_mm‖²   (mm², Huber)
    Laplacian: λ_L ‖L ΔV‖²    (burun + sınır halkası; sınır ΔV = 0 → diferansiyel şekil korunur)
    simetri:   λ_S ‖ΔV_i − S ΔV_ayna(i)‖²,  S = diag(−1, 1, 1)  (tek taraftaki gürültü burnu yamultmasın)
    düzenleme: λ_R ‖ΔV / soft_weight‖²  (sınıra yakın noktalar daha sıkı)
    silüet:    λ_Sil Σ conf · w · (n̂ · (uv − sapma − proj(V_c)) / px_per_mm)²   (aşama 2; nokta–doğru, Huber)
Silüet kenar noktaları (silhouette.extract_targets) bir kez, başlangıç burnundan çıkarılır. Burun oynadıkça dış
hattı oluşturan vertex'ler değiştiği için eşleme her turda yenilenir (ICP): mevcut burnun dış hattından kenar
noktasına en yakın vertex V_c, n̂ onun görüntüdeki normali. Kenar yalnız normal yönünde bilgi verir.
Silüet yalnız profil (±90°) görüntülerinden kullanılır: 05.12 ölçümünde ±45° kenar hedefleri (burun arkası yanak)
medyan 0,5–1 mm, uçta 3 mm sapıyordu ve sentetik burunlarda sonucu kötüleştirdi. Profil kamerası FitResult'a
girene kadar silüet terimi devreye girmez (davranış aşama 1 ile aynı).
`sapma`: o görüntüde burun dışındaki yakın MediaPipe noktalarının medyan izdüşüm hatası (kamera kayması
burna yüklenmesin).
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .masks import (
    N_VERTICES,
    anchor_points,
    nose_anchor_table,
    nose_laplacian,
    nose_mirror_map,
    nose_soft_weights,
    nose_vertices,
)

log = logging.getLogger(__name__)

MAX_OFFSET_MM = 10.0  # burun noktası bundan fazla oynarsa sonuç güvensiz sayılır

# Ağırlıklar 05.12'de araç deformasyonlarından (tools.json) üretilen sentetik burunlarla seçildi:
# kemer −3, uç çıkıklığı +3, ikisi birlikte → burun vertex hatası %60–75 azalıyor; 0,7 mm çapa gürültüsünde %50.
LAMBDA_LAP = 0.2
LAMBDA_SYM = 1.0
LAMBDA_REG = 0.001
HUBER_MM = 3.0        # bundan büyük çapa artığının etkisi doğrusal büyür
ITERATIONS = 4
MIN_ANCHOR_WEIGHT = 6.0  # tüm görüntülerde toplam çapa ağırlığı bundan azsa çözülmez
BIAS_RADIUS_MM = 45.0    # kamera sapması için burun ucuna bu kadar yakın burun dışı noktalar
MIN_BIAS_POINTS = 8
LAMBDA_SIL = 1.0
HUBER_SIL_MM = 0.5
SIL_MATCH_MM = 1.0       # kenar noktası mevcut dış hatta bundan uzaksa o turda kullanılmaz (aykırı kenar)
SIL_MIN_CONF = 0.5       # bu güvenin altındaki görüntülerin silüeti kullanılmaz (±45° = 0,3; profil = 1)
ERROR_TOL_MM = 0.05      # düzenleme yüzünden çapa hatası bu kadar artabilir; fazlası güvensiz sayılır
FLIP_BACKOFF = (0.8, 0.6, 0.4)  # ters üçgen çıkarsa ofset bu oranlarla kısılıp yeniden denenir


# ----------------------------------------------------------------------------- sabit matrisler

@lru_cache(maxsize=1)
def _system() -> dict:
    """Topolojiye bağlı, fit'ten bağımsız seyrek matrisler (bir kez kurulur)."""
    idx = nose_vertices()
    n = len(idx)
    pos = np.full(N_VERTICES, -1, dtype=np.int64)
    pos[idx] = np.arange(n)
    I3 = sparse.identity(3, format="csr")

    L_u, idx_u = nose_laplacian()
    cols = pos[idx_u]
    keep = np.flatnonzero(cols >= 0)                      # sınır sütunları sabit (ΔV = 0)
    order = keep[np.argsort(cols[keep])]                  # sütunlar idx sırasında
    L = L_u.tocsc()[:, order].tocsr()
    L3 = sparse.kron(L, I3, format="csr")

    mirror = pos[nose_mirror_map()]
    P = sparse.csr_matrix((np.ones(n), (np.arange(n), mirror)), shape=(n, n))
    D = sparse.identity(3 * n, format="csr") - sparse.kron(P, sparse.diags([-1.0, 1.0, 1.0]), format="csr")

    reg = LAMBDA_REG / np.maximum(nose_soft_weights(), 1e-3) ** 2
    prior = (LAMBDA_LAP * (L3.T @ L3) + LAMBDA_SYM * (D.T @ D)
             + sparse.diags(np.repeat(reg, 3))).tocsr()
    return {"idx": idx, "pos": pos, "prior": prior}


def _anchor_jacobian(faces: np.ndarray, pos: np.ndarray) -> sparse.csr_matrix:
    """(13, 379) barycentrik ağırlık: çapa = Σ b · V; burun dışı köşeler sabit sayılır."""
    table = nose_anchor_table()
    tri = np.asarray(faces, dtype=np.int64)[table["face_idx"]]     # (13, 3)
    p = pos[tri]
    rows, cols = np.nonzero(p >= 0)
    return sparse.csr_matrix(
        (table["bary"][rows, cols], (rows, p[rows, cols])), shape=(len(tri), int(pos.max()) + 1)
    )


def _proj_jacobian(cam, X: np.ndarray) -> np.ndarray:
    """(N, 2, 3) ∂(u, v)/∂X. p = K (R X + t)."""
    p = (X @ cam.R.T + cam.t) @ cam.K.T
    uv = p[:, :2] / p[:, 2:3]
    KR = cam.K @ cam.R                                              # (3, 3)
    return (KR[None, :2, :] - uv[:, :, None] * KR[None, 2:3, :]) / p[:, 2, None, None]


def _px_per_mm(cam, X: np.ndarray) -> float:
    z = (X @ cam.R.T + cam.t)[:, 2].mean()
    return float(np.sqrt(abs(np.linalg.det(cam.K[:2, :2]))) / z)


def _camera_bias(fit, cam, face, center: np.ndarray) -> np.ndarray:
    """Burun dışı yakın MediaPipe noktalarının medyan izdüşüm hatası, px (kamera/fit kayması)."""
    from ..fit.pose import FACING_MIN

    emb = _embedding()
    v = np.asarray(fit.vertices, dtype=np.float64)
    P = emb.points(v, np.asarray(fit.faces, dtype=np.int64))
    nrm = emb.normals(v, np.asarray(fit.faces, dtype=np.int64))
    to_cam = -cam.R.T @ cam.t - P
    cos = (nrm * to_cam).sum(1) / np.linalg.norm(to_cam, axis=1)
    nose_ids = nose_anchor_table()["landmarks"]
    use = (~np.isin(emb.mp_idx, nose_ids)) & (cos > FACING_MIN) \
        & (np.linalg.norm(P - center, axis=1) < BIAS_RADIUS_MM)
    if use.sum() < MIN_BIAS_POINTS:
        return np.zeros(2)
    w, h = cam.size
    pts = np.asarray(face.points)[emb.mp_idx[use]]
    uv = np.c_[pts[:, 0] * w, pts[:, 1] * h]
    return np.median(uv - cam.project(P[use]), axis=0)


@lru_cache(maxsize=1)
def _embedding():
    from ..fit.pose import LandmarkEmbedding

    return LandmarkEmbedding.load()


# ----------------------------------------------------------------------------- çözücü

def _targets(fit, faces_mp) -> list[dict]:
    """Görüntü başına çapa hedefleri (sapma düzeltilmiş), px/mm ile."""
    from .silhouette import anchor_targets

    X0 = anchor_points(fit.vertices, fit.faces)
    out = []
    for key, a in anchor_targets(fit, faces_mp or {}).items():
        cam = fit.cameras[key]
        w = np.asarray(a["w"], dtype=np.float64)
        if w.sum() <= 0:
            continue
        bias = _camera_bias(fit, cam, faces_mp[key], X0[5])
        out.append({"key": key, "cam": cam, "uv": a["uv"] - bias, "w": w,
                    "ppm": _px_per_mm(cam, X0), "bias": bias})
    return out


def _silhouette_terms(fit, images, faces_mp, bias: dict) -> list[dict]:
    """Görüntü başına sabit silüet kenar noktaları (px, sapma düzeltilmiş) ve ağırlıkları."""
    from .silhouette import extract_targets

    if not images:
        return []
    try:
        sil = extract_targets(fit, images, faces_mp or {})["silhouette"]
    except ValueError as exc:  # silüet yoksa yalnız çapalarla devam
        log.info("Burun silüeti kullanılamadı: %s", exc)
        return []
    v = np.asarray(fit.vertices, dtype=np.float64)
    return [{"key": key, "cam": fit.cameras[key], "uv": t["uv"] - bias.get(key, np.zeros(2)),
             "w": float(t["conf"]) * np.asarray(t["w"], dtype=np.float64),
             "ppm": _px_per_mm(fit.cameras[key], v[t["vid"]])}
            for key, t in sil.items() if float(t["conf"]) >= SIL_MIN_CONF]


def _silhouette_match(v: np.ndarray, faces: np.ndarray, t: dict, pos: np.ndarray):
    """Kenar noktası → mevcut burnun dış hattındaki en yakın vertex. (seçili kenar, vertex, görüntü normali)."""
    from scipy.spatial import cKDTree

    from .silhouette import _image_normals, nose_contour, vertex_normals

    cam = t["cam"]
    vid = nose_contour(v, faces, cam)
    vid = vid[pos[vid] >= 0]
    if len(vid) < 5:
        return np.zeros(0, dtype=np.int64), vid, np.zeros((0, 2))
    d, j = cKDTree(cam.project(v[vid])).query(t["uv"])
    use = np.flatnonzero(d < SIL_MATCH_MM * t["ppm"])
    vid = vid[j[use]]
    n = _image_normals(cam, v[vid], vertex_normals(v, faces)[vid])
    return use, vid, n


def silhouette_error_mm(vertices, faces, terms: list[dict]) -> float:
    """Ağırlıklı ortalama: kenar noktasının mevcut burun dış hat eğrisine uzaklığı, mm."""
    from .silhouette import nose_contour_edges

    v = np.asarray(vertices, dtype=np.float64)
    num = den = 0.0
    for t in terms:
        e = nose_contour_edges(v, faces, t["cam"])
        if not len(e):
            continue
        a, b = t["cam"].project(v[e[:, 0]]), t["cam"].project(v[e[:, 1]])
        ab = b - a
        s = np.clip(((t["uv"][:, None] - a) * ab).sum(2) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
        d = np.linalg.norm(t["uv"][:, None] - (a + s[..., None] * ab), axis=2).min(1) / t["ppm"]
        num += float((t["w"] * np.minimum(d, SIL_MATCH_MM)).sum())
        den += float(t["w"].sum())
    return num / den if den else 0.0


def anchor_error_mm(fit_or_vertices, faces, targets: list[dict]) -> float:
    """Ağırlıklı ortalama çapa izdüşüm hatası, mm (görüntüde px / px_per_mm)."""
    X = anchor_points(fit_or_vertices, faces)
    num = den = 0.0
    for t in targets:
        e = np.linalg.norm(t["cam"].project(X) - t["uv"], axis=1) / t["ppm"]
        num += float((t["w"] * e).sum())
        den += float(t["w"].sum())
    return num / max(den, 1e-9)


def _flipped(v0: np.ndarray, v1: np.ndarray, faces: np.ndarray, idx: np.ndarray) -> int:
    """Burun noktası içeren üçgenlerden normali ters dönenlerin sayısı."""
    f = faces[np.isin(faces, idx).any(1)]

    def nrm(v):
        return np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])

    return int(((nrm(v0) * nrm(v1)).sum(1) <= 0).sum())


def solve_offsets(fit, faces_mp, images=None) -> tuple[np.ndarray, dict]:
    """(379, 3) yeni burun konumları ve ölçüm sözlüğü. Güvensiz sonuçta ValueError."""
    if fit.faces is None or not fit.cameras:
        raise ValueError("Fit'te üçgen ya da kamera yok")
    S = _system()
    idx, pos = S["idx"], S["pos"]
    faces = np.asarray(fit.faces, dtype=np.int64)
    v0 = np.asarray(fit.vertices, dtype=np.float64)
    targets = _targets(fit, faces_mp)
    if sum(float(t["w"].sum()) for t in targets) < MIN_ANCHOR_WEIGHT:
        raise ValueError("Yeterli burun çapası görünmüyor")

    sil = _silhouette_terms(fit, images, faces_mp, {t["key"]: t["bias"] for t in targets})
    B = _anchor_jacobian(faces, pos)                                 # (13, n)
    B3 = sparse.kron(B, sparse.identity(3), format="csr")           # (39, 3n)
    n3 = 3 * len(idx)
    delta = np.zeros(n3)
    v = v0.copy()
    for _ in range(ITERATIONS):
        X = anchor_points(v, faces)
        H = S["prior"].copy()
        g = np.zeros(n3)
        for t in targets:
            J = _proj_jacobian(t["cam"], X) / t["ppm"]               # (13, 2, 3) mm/mm
            r = (t["uv"] - t["cam"].project(X)) / t["ppm"]           # (13, 2) mm
            e = np.linalg.norm(r, axis=1)
            w = t["w"] * np.where(e > HUBER_MM, HUBER_MM / np.maximum(e, 1e-9), 1.0)
            Jb = sparse.block_diag([sparse.csr_matrix(j) for j in J], format="csr")   # (26, 39)
            A = Jb @ B3                                              # (26, 3n)
            W = sparse.diags(np.repeat(w, 2))
            H = H + A.T @ W @ A
            g = g + A.T @ (W @ (r.ravel() + A @ delta))
        for t in sil:
            use, vid, nrm = _silhouette_match(v, faces, t, pos)
            if len(use) < 5:
                continue
            X = v[vid]
            a = np.einsum("kd,kdc->kc", nrm, _proj_jacobian(t["cam"], X)) / t["ppm"]      # (k, 3)
            r = ((t["uv"][use] - t["cam"].project(X)) * nrm).sum(1) / t["ppm"]           # (k,) mm
            w = LAMBDA_SIL * t["w"][use] * np.where(np.abs(r) > HUBER_SIL_MM,
                                               HUBER_SIL_MM / np.maximum(np.abs(r), 1e-9), 1.0)
            k = len(r)
            A = sparse.csr_matrix((a.ravel(), (np.repeat(np.arange(k), 3),
                                               (3 * pos[vid][:, None] + np.arange(3)).ravel())), shape=(k, n3))
            W = sparse.diags(w)
            H = H + A.T @ W @ A
            g = g + A.T @ (W @ (r + A @ delta))
        delta = spsolve(H.tocsc(), g)
        v = v0.copy()
        v[idx] += delta.reshape(-1, 3)

    # Ters üçgen varsa ofseti kısarak dene: burun kanadı kıvrımındaki iğne gibi ince üçgenler 0,1 mm'lik
    # harekette bile 90°+ dönebiliyor (05.12, Stirling saçsız + profil: 0,18 mm²'lik tek üçgen, ×0,8'de düzeliyor).
    # Kısmi düzeltme hiç düzeltmeden iyidir; hata artışı kontrolü aşağıda aynen uygulanır.
    scale = 1.0
    if _flipped(v0, v, faces, idx):
        for a in FLIP_BACKOFF:
            va = v0.copy()
            va[idx] += a * delta.reshape(-1, 3)
            if not _flipped(v0, va, faces, idx):
                v, delta, scale = va, a * delta, a
                break

    before = anchor_error_mm(v0, faces, targets)
    after = anchor_error_mm(v, faces, targets)
    sil_before, sil_after = silhouette_error_mm(v0, faces, sil), silhouette_error_mm(v, faces, sil)
    flips = _flipped(v0, v, faces, idx)
    info = {"before_mm": before, "after_mm": after, "sil_before_mm": sil_before, "sil_after_mm": sil_after,
            "sil_views": [t["key"] for t in sil], "max_offset_mm": float(np.abs(delta).max()),
            "flipped": flips, "scale": scale, "views": {t["key"]: t["bias"].round(1).tolist() for t in targets}}
    log.info("Burun çözücüsü: %s", info)
    if not np.isfinite(v).all():
        raise ValueError("Çözücü NaN/Inf üretti")
    if flips:
        raise ValueError(f"{flips} üçgen ters döndü")
    if after + sil_after > before + sil_before + ERROR_TOL_MM:
        raise ValueError(f"Hedef hatası arttı (çapa {before:.2f} → {after:.2f}, "
                         f"silüet {sil_before:.2f} → {sil_after:.2f} mm)")
    return v[idx], info


def _solve(fit, images, faces) -> np.ndarray:
    """Burun noktalarının yeni konumları, (379, 3)."""
    return solve_offsets(fit, faces, images)[0]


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
