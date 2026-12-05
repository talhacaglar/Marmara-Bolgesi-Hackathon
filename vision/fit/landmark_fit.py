"""Çok görüntülü landmark fit: ortak FLAME şekli + görüntü başına kamera.

Adımlar:
1. MediaPipe'ın yüz bulduğu her fotoğrafta ortalama kafayla PnP (pose.py) → kamera başlangıcı.
2. Yüz bulunamayan profil fotoğraflarında kamera, ön kameranın kafa etrafında ±90° döndürülmüş hâli.
3. PyTorch'ta birlikte optimizasyon: şekil (+ küçük ifade), her kameranın dönmesi ve ötelemesi,
   ortak odak uzaklığı. Kayıp: kameraya bakan noktalarda sağlam (robust) izdüşüm hatası +
   şekil/ifade düzenlemesi. Gizli taraftaki noktalar MediaPipe'ın tahmini olduğu için dışarıda kalır.

Çıktıdaki vertex'ler nötr ifadeli kafadır (ifade yalnız fotoğraftaki noktaları açıklamak için kullanılır).
Son adımda ön fotoğraftaki iris çapıyla (11,7 mm) mm ölçeği bulunur (iris.py, scale_mm_per_unit).
Profil kameraları burada yalnız tahmin edilir ve FitResult'a girmez (FitReport.profile_guess);
silüetle iyileştirme ayrı adım. Gerçek çekimde tahmin dokuyu bozuyordu (kulak yanağa boyanıyordu).

Ölçülen (rastgele şekilli 6 FLAME kafası, ön + ±45° render, gerçek MediaPipe, ölçek hizalı ortalama hata):
ortalama kafa yüz 4,4 mm / burun 4,9 mm → fit yüz 3,6 mm / burun 3,6 mm.
Çene konturu (contour.py): ön ve çapraz fotoğraflarda yüz ovalinin alt yarısı, modelin dış hattına eşlenir;
105 gömülü noktanın hiçbiri ovalde olmadığı için çene hattı ve yüz genişliği başka türlü fotoğrafa oturmuyordu. Kusursuz noktalarla (sentetik)
yüz ~1 mm'ye iniyor; aradaki fark MediaPipe noktalarının sistematik sapması. Burnun kalan hatası
Enes'in silüet ince ayarının, ölçek hatası iris adımının işi.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import contour, silhouette
from .flame import Flame
from .iris import IrisScale, iris_scale
from .pose import LandmarkEmbedding, PoseEstimate, estimate_pose, facing, mediapipe_pixels
from .result import Camera, FitResult

N_SHAPE_FIT = 80        # kullanılan şekil katsayısı sayısı (ilk 80; üst modlar kafatasını şişirmesin)
N_EXPR_FIT = 20
SHAPE_REG = 1.5e-2      # katsayılar birim varyanslı; ceza: SHAPE_REG * ||shape||²
EXPR_REG = 1.5e-1       # şekilden belirgin sıkı: kalıcı yüz yapısı ifadeye kaçıp v_neutral'da kaybolmasın
LOG_F_BOUNDS = (-0.30, 1.55)  # odak çarpanı: f/uzun_kenar ≈ [0.55, 3.53] (geniş açı → 3x portre)
FOCAL_REG = 5e-3        # uçlara kaçışı engelleyen hafif düzenleme
HUBER_PX = 0.004        # sağlam kayıp eşiği, görüntü uzun kenarına oranla (~16 px / 4000 px)
STEPS = 400
POSE_POLISH_STEPS = 40  # v_neutral sonrası kamera ince hizası (doku kaymasın)
LR = 0.02
VISIBILITY_EVERY = 100  # görünür nokta maskesi bu kadar adımda bir yenilenir
CONTOUR_W = 0.55        # çene konturu kaybının ağırlığı (ön görünüm)
CONTOUR_OBLIQUE_W = 0.45  # çapraz görünümlerde uzak çene + çene ucu kontur ağırlığı
CONTOUR_VIEWS = ("front", "left", "right")
CONTOUR_EVERY = 50      # kontur eşlemesi bu kadar adımda bir yenilenir (contour.py)

# Silüet aşaması (silhouette.py): profil kameraları + FLAME üstüne vertex başına ofset alanı
SILHOUETTE = True
PROFILE_CAM_STEPS = 120
DETAIL_STEPS = 300
SIL_EVERY = 15          # silüet kontur seçimi bu kadar adımda bir yenilenir
SIL_HUBER_PX = 2.0      # silüet hatası birimi (segmentasyon pikseli, uzun kenar 768)
SIL_W = {"skin": 1.0, "hair": 0.6, "inside": 0.5, "jaw": 0.5}
SIL_VIEW_W = {"front": 0.8, "left": 0.7, "right": 0.7, "right_profile": 1.0, "left_profile": 1.0}
DIFFUSE_K = 10          # normal ofsetinin komşuluk ortalamasıyla yayılma sayısı (~1,5–2 cm yarıçap)
OFFSET_LR = 0.3         # h (mm) öğrenme hızı
LAP_W = 1e-3            # yayılmış ofsetin Laplace düzgünlüğü: ||L h||²
OFFSET_W_FACE = 2e-5    # ofsetin büyüklük cezası (yüz/boyun/kulak), mm² başına
HAIR_DIFFUSE_K = 30     # saç alanı çok geniş yayılır: koni/şerit değil düzgün kask hacmi
HAIR_MAX_MM = 25.0      # saç kabuğu kalınlık sınırı (tanh ile yumuşak)
HAIRLINE_BLUR = 10      # saç kabuğu göstergesinin yayılması (yumuşak saç çizgisi)
OFFSET_W_HAIR = 1e-7    # saç kabuğu olabilecek kafatası/alında çok gevşek: saç 4–5 cm hacim verebilir
PROFILE_MIN_SCORE = 0.25  # profil kaba eşleme skoru bundan düşükse profil kullanılmaz
PROFILE_TO_TEXTURE = True  # silüetle bulunan profil kameraları FitResult.cameras'a (dokuya) girsin mi

PROFILE_YAW = {"right_profile": 90.0, "left_profile": -90.0}


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    """(3,) eksen-açı → (3, 3) dönme matrisi."""
    theta = torch.sqrt((r * r).sum() + 1e-12)
    k = r / theta
    z = torch.zeros((), dtype=r.dtype, device=r.device)
    K = torch.stack([
        torch.stack([z, -k[2], k[1]]),
        torch.stack([k[2], z, -k[0]]),
        torch.stack([-k[1], k[0], z]),
    ])
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    return eye + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


def _ry(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])


def profile_camera(front: Camera, yaw_deg: float, size: tuple[int, int]) -> Camera:
    """Ön kameranın kafa etrafında yaw kadar dönmüş hâli (işaret sözleşmedeki gibi: + kişinin sağı)."""
    w, h = size
    K = front.K.copy()
    K[0, 2], K[1, 2] = w / 2, h / 2
    return Camera(K, front.R @ _ry(-yaw_deg), front.t.copy(), size)


@dataclass
class FitReport:
    """Hata ayıklama ve sunum için: her görüntüde kullanılan nokta sayısı ve hata."""
    rms_px: dict[str, float] = field(default_factory=dict)
    contour_px: dict[str, float] = field(default_factory=dict)  # çene konturu rms hatası
    contour_used: dict[str, int] = field(default_factory=dict)
    used: dict[str, int] = field(default_factory=dict)
    init: dict[str, str] = field(default_factory=dict)   # "pnp" | "profile"
    # ±90° varsayımıyla tahmin edilen profil kameraları. FitResult'a girmez: gerçek çekimde kişi kadrajda
    # farklı yer ve uzaklıkta durduğu için bu tahmin yüzü kulağın üstüne düşürüyor, doku bozuluyor.
    # Silüetle iyileştirilince FitResult.cameras'a eklenecek.
    profile_guess: dict[str, Camera] = field(default_factory=dict)
    iris: IrisScale | None = None                         # ön fotoğraf yoksa None
    seconds: float = 0.0


def fit(images: dict[str, np.ndarray], faces: dict, device: str | None = None,
        flame: Flame | None = None, hair: bool = True) -> FitResult:
    """Sözleşmedeki giriş noktası: images anahtar → (H, W, 3) RGB; faces anahtar → FaceResult ya da None.

    flame verilirse onun cihazı kullanılır ve `device` yok sayılır; her çağrıda yüklememek için hat
    modeli bir kez `Flame("cuda")` ile oluşturup verebilir.
    """
    return fit_with_report(images, faces, device, flame, hair)[0]


def fit_with_report(images: dict[str, np.ndarray], faces: dict, device: str | None = None,
                    flame: Flame | None = None, hair: bool = True) -> tuple[FitResult, FitReport]:
    """fit ile aynı; ek olarak görüntü başına hata, kullanılan nokta sayısı ve süre döner.

    hair=False (Abdulsamet): saç kabuğu açılmaz ve saç silüeti şekli çekmez; saçsız (ten rengi kafatası) model için.
    """
    t0 = time.time()
    # Verilen model taşınmaz (hat onu tekrar kullanabilir); fit onun cihazında çalışır.
    if flame is None:
        flame = Flame(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    device = flame.v_template.device
    emb = LandmarkEmbedding.load()
    report = FitReport()

    with torch.no_grad():
        mean_v = flame()[0].cpu().numpy().astype(np.float64)
    X0 = emb.points(mean_v, flame.faces)
    N0 = emb.normals(mean_v, flame.faces)

    # 1) Kamera başlangıçları
    sizes = {k: (img.shape[1], img.shape[0]) for k, img in images.items()}
    cams: dict[str, Camera] = {}
    obs: dict[str, np.ndarray] = {}
    for key, face in faces.items():
        if face is None:
            continue
        x = mediapipe_pixels(face.points, sizes[key], emb)
        est: PoseEstimate = estimate_pose(x, X0, N0, sizes[key])
        cams[key], obs[key] = est.camera, x
        report.init[key] = "pnp"
    if not cams:
        raise RuntimeError("Hiçbir fotoğrafta yüz bulunamadı")
    ref = cams.get("front") or next(iter(cams.values()))
    for key in images:
        if key not in cams:
            cams[key] = profile_camera(ref, PROFILE_YAW.get(key, 0.0), sizes[key])
            report.init[key] = "profile"

    # Odak uzaklığı ortak tek bir çarpanla iyileştirilir (aynı telefon varsayımı).
    keys = list(obs)
    dt = torch.float32
    tt = lambda a: torch.tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
    K0 = {k: tt(cams[k].K) for k in cams}
    R0 = {k: tt(cams[k].R) for k in cams}
    long_side = {k: float(max(sizes[k])) for k in cams}
    x_obs = {k: tt(obs[k]) for k in keys}
    # Ön fotoğrafta tüm alt oval; çaprazlarda yalnız uzak çene + çene ucu (contour.py içinde seçilir).
    ovals = {k: o for k in keys if k in CONTOUR_VIEWS
             and (o := contour.oval_pixels(np.asarray(faces[k].points), sizes[k])) is not None}
    cand = contour.candidates(flame.masks, flame.v_template.shape[0])

    shape = torch.zeros(1, N_SHAPE_FIT, dtype=dt, device=device, requires_grad=True)
    expr = torch.zeros(1, N_EXPR_FIT, dtype=dt, device=device, requires_grad=True)
    log_f = torch.zeros((), dtype=dt, device=device, requires_grad=True)
    drot = {k: torch.zeros(3, dtype=dt, device=device, requires_grad=True) for k in cams}
    trans = {k: tt(cams[k].t).clone().requires_grad_(True) for k in cams}

    face_idx = torch.tensor(emb.face_idx, device=device)
    faces_t = torch.tensor(flame.faces.astype(np.int64), device=device)
    bary = tt(emb.bary)

    def landmarks(v):  # (5023, 3) → (105, 3)
        return (v[faces_t[face_idx]] * bary[:, :, None]).sum(1)

    def camera_R(k):
        return _rodrigues(drot[k]) @ R0[k]

    def focal_scale():
        return torch.exp(torch.clamp(log_f, *LOG_F_BOUNDS))

    def camera_t(k):
        # Odak (f) ve derinlik (t_z) ayrıştırılır: f değişince t_z aynı oranda büyür, görüntü boyu sabit kalır.
        # Böylece Adam dar vadide takılmadan perspektif kısalmasından gerçek odak uzaklığını bulur.
        f = focal_scale()
        tk = trans[k]
        return torch.stack([tk[0], tk[1], tk[2] * f])

    def project(k, X):
        pc = X @ camera_R(k).T + camera_t(k)
        K = K0[k]
        f = focal_scale()
        u = f * K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
        v = f * K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        return torch.stack([u, v], 1)

    # Öteleme mm cinsinden; diğerleriyle aynı adım boyuna gelsin diye kendi grubunda daha hızlı.
    opt = torch.optim.Adam([
        {"params": [shape, expr, log_f, *drot.values()], "lr": LR},
        {"params": list(trans.values()), "lr": LR * 50},
    ])
    huber = torch.nn.HuberLoss(reduction="sum", delta=1.0)
    # Üst şekil modlarına artan düzenleme: gürültülü ince modlar kafatasını/yanakları bozmasın.
    shape_w = torch.linspace(1.0, 2.5, N_SHAPE_FIT, dtype=dt, device=device)[None, :]

    masks: dict[str, torch.Tensor] = {}

    def update_masks():
        with torch.no_grad():
            v = flame(shape=_pad(shape, 300), expr=_pad(expr, 100))[0].double().cpu().numpy()
            X = emb.points(v, flame.faces)
            n = emb.normals(v, flame.faces)
            for k in keys:
                R = camera_R(k).double().cpu().numpy()
                t = camera_t(k).detach().double().cpu().numpy()
                masks[k] = torch.tensor(facing(R, t, X, n), device=device)

    sel: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def update_contour(offset=None):
        with torch.no_grad():
            v = flame(shape=_pad(shape, 300), expr=_pad(expr, 100))[0]
            if offset is not None:
                v = v + offset
            v = v.double().cpu().numpy()
            nrm = contour.vertex_normals(v, flame.faces)
            f = float(focal_scale())
            for k, x_oval in ovals.items():
                K = cams[k].K.copy()
                K[0, 0] *= f
                K[1, 1] *= f
                idx, ok = contour.match(v, nrm, cand, camera_R(k).double().cpu().numpy(),
                                        camera_t(k).detach().double().cpu().numpy(), K, x_oval, long_side[k])
                if len(idx) >= 3:
                    sel[k] = (torch.tensor(idx, device=device), tt(x_oval[ok]))
                else:
                    sel.pop(k, None)

    for step in range(STEPS):
        if step % VISIBILITY_EVERY == 0:
            update_masks()
        if step % CONTOUR_EVERY == 0 and ovals:
            update_contour()
        opt.zero_grad()
        v = flame(shape=_pad(shape, 300), expr=_pad(expr, 100))[0]
        X = landmarks(v)
        loss = torch.zeros((), dtype=dt, device=device)
        for k in keys:
            m = masks[k]
            # Pikseller uzun kenara bölünür: farklı çözünürlükteki fotoğraflar eşit ağırlık alır.
            err = (project(k, X[m]) - x_obs[k][m]) / (long_side[k] * HUBER_PX)
            loss = loss + huber(err, torch.zeros_like(err)) / m.sum()
        for k, (idx, x_c) in sel.items():
            cw = CONTOUR_W if k == "front" else CONTOUR_OBLIQUE_W
            err = (project(k, v[idx]) - x_c) / (long_side[k] * HUBER_PX)
            loss = loss + cw * huber(err, torch.zeros_like(err)) / len(idx)
        lf_c = torch.clamp(log_f, *LOG_F_BOUNDS)
        loss = (loss
                + SHAPE_REG * (shape_w * shape ** 2).sum()
                + EXPR_REG * (expr ** 2).sum()
                + FOCAL_REG * ((lf_c - 0.5) ** 2))
        loss.backward()
        opt.step()

    # 3) Silüet aşaması: profil kameraları ve FLAME uzayının dışına çıkabilen kişiye özgü ofsetler
    offset = torch.zeros(flame.v_template.shape[0], 3, dtype=dt, device=device)
    sil_keys: list[str] = []
    if SILHOUETTE:
        try:
            offset, sil_keys = _silhouette_stage(
                images, flame, shape, expr, cams, keys, sizes, long_side, K0, R0, drot, trans,
                focal_scale, project, landmarks, x_obs, masks, sel, update_contour, ovals, report, dt, device,
                hair=hair)
        except Exception as e:  # silüet adımı hat için isteğe bağlı: hata olursa landmark fit'i kalır
            report.init["silhouette_error"] = repr(e)
            offset = torch.zeros(flame.v_template.shape[0], 3, dtype=dt, device=device)
            sil_keys = []

    # Çıktı nötr kafa (expr=0): doku ve kamera tam örtüşsün diye kamera pozlarını nötr kafaya ince hizala.
    with torch.no_grad():
        v_neutral_t = flame(shape=_pad(shape, 300))[0] + offset
        X_neutral_t = landmarks(v_neutral_t)
    pose_opt = torch.optim.Adam([
        {"params": [drot[k] for k in keys], "lr": LR * 0.5},
        {"params": [trans[k] for k in keys], "lr": LR * 25},
    ])
    for _ in range(POSE_POLISH_STEPS):
        pose_opt.zero_grad()
        loss = torch.zeros((), dtype=dt, device=device)
        for k in keys:
            m = masks[k]
            err = (project(k, X_neutral_t[m]) - x_obs[k][m]) / (long_side[k] * HUBER_PX)
            loss = loss + huber(err, torch.zeros_like(err)) / m.sum()
        loss.backward()
        pose_opt.step()

    # Sonuç (rapordaki hata artık gerçek çıktı olan nötr kafa üzerinden ölçülür)
    with torch.no_grad():
        for k in keys:
            m = masks[k]
            d = project(k, X_neutral_t[m]) - x_obs[k][m]
            report.rms_px[k] = float(torch.sqrt((d ** 2).sum(1).mean()))
            report.used[k] = int(m.sum())
        f_scale = float(focal_scale())
        v_neutral_np = v_neutral_t.double().cpu().numpy()
        if ovals:
            nrm = contour.vertex_normals(v_neutral_np, flame.faces)
            for k, x_oval in ovals.items():
                K = cams[k].K.copy()
                K[0, 0] *= f_scale
                K[1, 1] *= f_scale
                idx, ok = contour.match(v_neutral_np, nrm, cand, camera_R(k).double().cpu().numpy(),
                                        camera_t(k).detach().double().cpu().numpy(), K, x_oval, long_side[k])
                if len(idx) >= 3:
                    d = project(k, v_neutral_t[torch.tensor(idx, device=device)]) - tt(x_oval[ok])
                    report.contour_px[k] = float(torch.sqrt((d ** 2).sum(1).mean()))
                    report.contour_used[k] = len(idx)
        v_neutral = v_neutral_np.astype(np.float32)
        out_cams = {}
        for k in keys:
            K = cams[k].K.copy()
            K[0, 0] *= f_scale
            K[1, 1] *= f_scale
            out_cams[k] = Camera(K, camera_R(k).double().cpu().numpy(), camera_t(k).double().cpu().numpy(), sizes[k])
        ref_out = out_cams.get("front") or next(iter(out_cams.values()))
        for k in cams:
            if k not in obs:
                if k in sil_keys:
                    # Silüetle kestirilen profil kamerası: artık güvenilir, dokuya da girer.
                    K = cams[k].K.copy()
                    K[0, 0] *= f_scale
                    K[1, 1] *= f_scale
                    cam = Camera(K, camera_R(k).double().cpu().numpy(),
                                 camera_t(k).detach().double().cpu().numpy(), sizes[k])
                    report.profile_guess[k] = cam
                    if PROFILE_TO_TEXTURE:
                        out_cams[k] = Camera(cam.K.copy(), cam.R.copy(), cam.t.copy(), cam.size)
                else:
                    report.profile_guess[k] = profile_camera(ref_out, PROFILE_YAW.get(k, 0.0), sizes[k])

    # 4) İris ile mm ölçeği (iris.py). Vertex'ler ve ötelemeler aynı çarpanla büyür; izdüşüm değişmez.
    scale = 1.0
    front = faces.get("front")
    if front is not None and "front" in out_cams:
        report.iris = iris_scale(v_neutral, flame.pupils, out_cams["front"], np.asarray(front.points))
        scale = report.iris.scale
    if scale != 1.0:
        v_neutral = (v_neutral * scale).astype(np.float32)
        for cam in {id(c): c for c in (*out_cams.values(), *report.profile_guess.values())}.values():
            cam.t = cam.t * scale

    report.seconds = time.time() - t0
    result = FitResult(
        vertices=v_neutral,
        faces=flame.faces.astype(np.int32),
        cameras=out_cams,
        shape=shape.detach().cpu().numpy()[0],
        scale_mm_per_unit=scale,
    )
    return result, report


def _pad(x: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.pad(x, (0, n - x.shape[1]))


def _laplacian(faces: np.ndarray, n: int, device) -> torch.Tensor:
    """Satır normalize uniform Laplace (I - D⁻¹A), seyrek torch."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    e = np.unique(np.sort(e, 1), axis=0)
    rows = np.r_[e[:, 0], e[:, 1]]
    cols = np.r_[e[:, 1], e[:, 0]]
    deg = np.bincount(rows, minlength=n).astype(np.float64)
    vals = -1.0 / deg[rows]
    rows = np.r_[rows, np.arange(n)]
    cols = np.r_[cols, np.arange(n)]
    vals = np.r_[vals, np.ones(n)]
    idx = torch.tensor(np.stack([rows, cols]), device=device)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=torch.float32, device=device), (n, n)).coalesce()


_POWER_CACHE: dict = {}


def _averaging_power(faces: np.ndarray, n: int, device, k: int) -> torch.Tensor:
    """A^k (yoğun, n×n float32). FLAME topolojisi sabit olduğu için bir kez hesaplanır ve önbelleklenir
    (5023² float32 ≈ 100 MB GPU belleği her k için)."""
    key = (str(device), n, k, hash(faces.tobytes()))
    if key not in _POWER_CACHE:
        A = _averaging(faces, n, device)
        M = torch.eye(n, dtype=torch.float32, device=device)
        with torch.no_grad():
            for _ in range(k):
                M = torch.sparse.mm(A, M)
        _POWER_CACHE[key] = M
    return _POWER_CACHE[key]


def _averaging(faces: np.ndarray, n: int, device) -> torch.Tensor:
    """Komşuluk ortalaması (kendisi dahil), satır normalize seyrek matris."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    e = np.unique(np.sort(e, 1), axis=0)
    rows = np.r_[e[:, 0], e[:, 1], np.arange(n)]
    cols = np.r_[e[:, 1], e[:, 0], np.arange(n)]
    deg = np.bincount(rows, minlength=n).astype(np.float64)
    idx = torch.tensor(np.stack([rows, cols]), device=device)
    return torch.sparse_coo_tensor(idx, torch.tensor(1.0 / deg[rows], dtype=torch.float32, device=device),
                                   (n, n)).coalesce()


def _silhouette_stage(images, flame, shape, expr, cams, keys, sizes, long_side, K0, R0, drot, trans,
                      focal_scale, project, landmarks, x_obs, masks, sel, update_contour, ovals, report,
                      dt, device, hair=True):
    """Profil kameralarını silüetle kestirir, sonra tüm fotoğrafların silüetleriyle (+ landmark ve çene
    konturu) FLAME şeklini ve vertex başına ofset alanını birlikte iyileştirir.

    Ofset alanı Laplace ile düzgün tutulur; böylece yüz FLAME'in 100 katsayılık uzayının dışına
    yalnız fotoğrafların istediği yerde (burun profili, alın, çene ucu, yanak dış hattı, saç hacmi) çıkar.
    Döner: (ofset (5023, 3) torch, silüetle kamera kestirilen profil anahtarları).
    """
    n_v = flame.v_template.shape[0]
    faces_np = flame.faces.astype(np.int64)
    targets = silhouette.prepare(images, device)
    if not targets:
        return torch.zeros(n_v, 3, dtype=dt, device=device), []
    with torch.no_grad():
        v0 = flame(shape=_pad(shape, 300))[0].double().cpu().numpy()
    sub = silhouette.subsets(v0, faces_np, flame.masks)

    # a) Profil kameraları: kaba tarama
    f_now = float(focal_scale())
    prof_keys = []
    for k in PROFILE_YAW:
        if k not in cams or k in x_obs or k not in targets:
            continue
        cam, score = silhouette.init_profile_camera(v0, faces_np, sub, targets[k], f_now * cams[k].K[0, 0],
                                                    sizes[k], np.sign(PROFILE_YAW[k]))
        report.init[k] = f"silhouette {score:.2f}"
        if cam is None or score < PROFILE_MIN_SCORE:
            continue
        with torch.no_grad():
            R0[k] = torch.tensor(cam.R, dtype=dt, device=device)
            drot[k].zero_()
            trans[k].copy_(torch.tensor([cam.t[0], cam.t[1], cam.t[2] / f_now], dtype=dt, device=device))
        prof_keys.append(k)

    sil_views = [k for k in targets if k in x_obs or k in prof_keys]
    huber = torch.nn.HuberLoss(reduction="sum", delta=1.0)
    sil_sel: dict[str, dict[str, torch.Tensor]] = {}

    def camera_np(k):
        f = float(focal_scale())
        K = cams[k].K.copy()
        K[0, 0] *= f
        K[1, 1] *= f
        R = (_rodrigues(drot[k]) @ R0[k]).detach().double().cpu().numpy()
        tk = trans[k].detach().double().cpu().numpy()
        return R, np.array([tk[0], tk[1], tk[2] * f]), K

    def refresh(v_np, views, terms=None):
        nrm = silhouette.vertex_normals(v_np, faces_np)
        for k in views:
            R, t, K = camera_np(k)
            yaw = abs(np.degrees(np.arctan2(-(-R.T @ t)[0], (-R.T @ t)[2])))
            s = silhouette.select(v_np, faces_np, nrm, R, t, K, targets[k], sub, use_jaw=yaw < 60,
                                  use_skin=k not in x_obs)
            sil_sel[k] = {name: torch.tensor(idx, device=device) for name, idx in s.items()
                          if len(idx) > 0 and (terms is None or name in terms)}

    def sil_loss(v, views, wscale=None):
        loss = torch.zeros((), dtype=dt, device=device)
        for k in views:
            tg = targets[k]
            for name, idx in sil_sel.get(k, {}).items():
                q = silhouette.to_seg(project(k, v[idx]), tg.scale)
                s = silhouette.sample_t(tg.t_face if name == "jaw" else tg.t_person, q)
                if name == "inside":
                    s = torch.relu(s)
                e = s / SIL_HUBER_PX
                w = SIL_W[name] * (wscale or {}).get(name, 1.0) * SIL_VIEW_W.get(k, 0.8)
                loss = loss + w * huber(e, torch.zeros_like(e)) / len(idx)
        return loss

    # b) Profil kameraları ince ayar (şekil sabit): ten sınırı + içeride kalma, saça az güven
    if prof_keys:
        v_fix = torch.tensor(v0, dtype=dt, device=device)
        opt = torch.optim.Adam([
            {"params": [drot[k] for k in prof_keys], "lr": 0.01},
            {"params": [trans[k] for k in prof_keys], "lr": 1.0},
        ])
        for step in range(PROFILE_CAM_STEPS):
            if step % 10 == 0:
                refresh(v0, prof_keys)
            opt.zero_grad()
            loss = sil_loss(v_fix, prof_keys, {"hair": 0.3})
            if loss.requires_grad:
                loss.backward()
                opt.step()
        # Yerleşme kalitesi: ten sınırı noktalarının ortanca hatası (segmentasyon pikseli)
        refresh(v0, prof_keys)
        good = []
        with torch.no_grad():
            for k in prof_keys:
                idx = sil_sel.get(k, {}).get("skin")
                if idx is None or len(idx) < 15:
                    continue
                q = silhouette.to_seg(project(k, v_fix[idx]), targets[k].scale)
                err = float(silhouette.sample_t(targets[k].t_person, q).abs().median())
                report.contour_px[k] = round(err / targets[k].scale, 2)
                if err < 6.0:
                    good.append(k)
        prof_keys = good
        sil_views = [k for k in targets if k in x_obs or k in prof_keys]

    # c) Birlikte iyileştirme: şekil + ifade + ofset + kameralar
    # Ofset: vertex başına NORMAL yönünde skaler h, komşuluk ortalamasıyla DIFFUSE_K kez yayılır.
    # Tek tek vertex'e verilen ofset Laplace cezasında boğuluyordu (en fazla 1,3 mm); yayılan alan
    # silüet kanıtını 1–2 cm'lik bölgelere taşır ve kendiliğinden düzgündür.
    # İki alan: yüz alanı h (DIFFUSE_K, her yerde aynı ceza) ve saç alanı hh (HAIR_DIFFUSE_K ile çok geniş
    # yayılır, yalnız fotoğrafta saç görünen yerde açılır, HAIR_MAX_MM ile sınırlı). Tek alanla saç kabuğu
    # kafa derisinin seyrek ağında koni/şerit yapıyor, alın derisine taşıp basamak açıyordu.
    h = torch.zeros(n_v, 1, dtype=dt, device=device, requires_grad=True)
    hh = torch.zeros(n_v, 1, dtype=dt, device=device, requires_grad=True)
    A = _averaging(faces_np, n_v, device)
    L = _laplacian(faces_np, n_v, device)
    n0 = torch.tensor(silhouette.vertex_normals(v0, faces_np), dtype=dt, device=device)
    # Saç kabuğu nerede açılır: FLAME kafatası/alın maskesi ∩ fotoğraflarda saç görünen (ya da hiç
    # görülmeyen) yer; gösterge komşulukla yayılır, saç çizgisinde rampa olur.
    views = []
    for k in sil_views:
        R, t, K = camera_np(k)
        views.append((R, t, K, targets[k]))
    cover = silhouette.hair_cover(v0, silhouette.vertex_normals(v0, faces_np), views)
    ind = (sub.hairable & (np.isnan(cover) | (np.nan_to_num(cover) >= 0.5))).astype(np.float32)
    ind_t = torch.tensor(ind[:, None], dtype=dt, device=device)
    with torch.no_grad():
        for _ in range(HAIRLINE_BLUR):
            ind_t = torch.sparse.mm(A, ind_t)
    report.init["hair_shell_vertices"] = str(int(ind.sum()))
    # Göz küreleri katı: kendi göz çevresinin ortalama ofsetiyle birlikte kayar (kapak içine girmesin)
    free = torch.ones(n_v, 1, dtype=dt, device=device)
    eye_sets = []
    for side in ("left", "right"):
        ball = torch.tensor(flame.masks[f"{side}_eyeball"], device=device)
        ring = torch.tensor(flame.masks[f"{side}_eye_region"], device=device)
        free[ball] = 0.0
        eye_sets.append((ball, ring))

    # Hız (Abdulsamet): A^k · x her adımda k seyrek çarpım + geri yayılımda k tane daha demekti
    # (adım başına ~160 küçük GPU işlemi, silüet aşaması ~35 sn). A^k bir kez yoğun matris olarak
    # hesaplanıp önbellekte tutuluyor; sonuç aynı, adım başına tek matris çarpımı.
    powers = {k: _averaging_power(faces_np, n_v, device, k) for k in (DIFFUSE_K, HAIR_DIFFUSE_K)}

    def diffuse(x, k):
        if k in powers:
            return powers[k] @ x
        for _ in range(k):
            x = torch.sparse.mm(A, x)
        return x

    def hair_h():
        if not hair:  # saçsız modda kabuk yok (kel kafa şişmesin)
            return torch.zeros_like(hh)
        x = diffuse(hh, HAIR_DIFFUSE_K)
        return ind_t * HAIR_MAX_MM * torch.tanh(x / HAIR_MAX_MM)

    def full_offset():
        d = n0 * (diffuse(h, DIFFUSE_K) + hair_h()) * free
        for ball, ring in eye_sets:
            d = d.index_add(0, ball, d[ring].mean(0, keepdim=True).expand(len(ball), 3))
        return d

    shape_w = torch.linspace(1.0, 2.5, shape.shape[1], dtype=dt, device=device)[None, :]
    lm_keys = [k for k in keys if k in x_obs]
    opt = torch.optim.Adam([g for g in [
        {"params": [h, hh], "lr": OFFSET_LR},
        {"params": [shape, expr], "lr": LR * 0.5},
        {"params": [drot[k] for k in lm_keys], "lr": LR * 0.1},
        {"params": [trans[k] for k in lm_keys], "lr": LR * 5},
        {"params": [drot[k] for k in prof_keys], "lr": 0.003},
        {"params": [trans[k] for k in prof_keys], "lr": 0.3},
    ] if g["params"]])
    for step in range(DETAIL_STEPS):
        if step % SIL_EVERY == 0:
            with torch.no_grad():
                v_np = (flame(shape=_pad(shape, 300))[0] + full_offset()).double().cpu().numpy()
            refresh(v_np, sil_views)
        if step % CONTOUR_EVERY == 0 and ovals:
            update_contour(full_offset().detach())
        opt.zero_grad()
        d = full_offset()
        v_e = flame(shape=_pad(shape, 300), expr=_pad(expr, 100))[0] + d
        v_n = flame(shape=_pad(shape, 300))[0] + d
        X = landmarks(v_e)
        loss = torch.zeros((), dtype=dt, device=device)
        for k in lm_keys:
            m = masks[k]
            err = (project(k, X[m]) - x_obs[k][m]) / (long_side[k] * HUBER_PX)
            loss = loss + huber(err, torch.zeros_like(err)) / m.sum()
        for k, (idx, x_c) in sel.items():
            cw = CONTOUR_W if k == "front" else CONTOUR_OBLIQUE_W
            err = (project(k, v_e[idx]) - x_c) / (long_side[k] * HUBER_PX)
            loss = loss + cw * huber(err, torch.zeros_like(err)) / len(idx)
        loss = loss + sil_loss(v_n, sil_views, None if hair else {"hair": 0.0})
        hs = diffuse(h, DIFFUSE_K)
        hr = hair_h()
        loss = (loss
                + LAP_W * (torch.sparse.mm(L, hs) ** 2).sum()
                + OFFSET_W_FACE * ((1 + 50 * ind_t) * hs ** 2).sum()  # saç bölgesini saç alanı taşısın
                + OFFSET_W_HAIR * (hr ** 2).sum()
                + SHAPE_REG * (shape_w * shape ** 2).sum()
                + EXPR_REG * (expr ** 2).sum())
        loss.backward()
        opt.step()

    with torch.no_grad():
        d = full_offset().detach()
        dn = d.norm(dim=1)
        hair = torch.tensor(sub.hairable, device=device)
        report.init["offset_mm"] = (f"yüz max {float(dn[~hair].max()):.1f} ort {float(dn[~hair].mean()):.1f}, "
                                    f"saç max {float(dn[hair].max()):.1f} ort {float(dn[hair].mean()):.1f}")
    return d, prof_keys
