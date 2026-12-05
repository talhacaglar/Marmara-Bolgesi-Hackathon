"""İris çapıyla mm ölçeği (KARAR.md: ön fotoğrafta iris çapı 11,7 mm; IPD ile kontrol).

Neden gerekli: tek telefondan çekilen fotoğraflarda "büyük kafa uzakta" ile "küçük kafa yakında" aynı görünür.
Fit, şekil düzenlemesi yüzünden kafayı ortalama boya çeker; kamerayı da ona göre uzağa ya da yakına koyar.
İris çapı insanlarda neredeyse sabit olduğu için (11,7 ± 0,5 mm) bu belirsizliği çözer.

Hesap: ön fotoğrafta MediaPipe iris çemberinin piksel çapı, göz bebeğinin kameraya uzaklığı (z) ve
odak uzaklığıyla (f) modelin birimine çevrilir: d_model = d_px · z / f. Model gerçekte k kat büyükse
fit kamerayı k kat uzağa koyar, d_model de k × 11,7 çıkar. Ölçek s = 11,7 / d_model; vertex'ler ve
kamera ötelemeleri s ile çarpılır (izdüşüm değişmez: K(R·sX + s·t) ∝ K(R·X + t)).

Güvenlik: iki gözün ölçümü birbirini tutmuyorsa ya da s makul aralığın dışındaysa ölçek uygulanmaz
(s = 1, FLAME'in kendi metrik boyu). Sonrasında göz bebekleri arası mesafe (IPD) yetişkin aralığında mı
diye bakılır; bu yalnız rapora yazılır.

Kendi fotoğrafınla denemek için:  .venv/bin/python -m vision.fit.iris on.jpg
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from .result import Camera

IRIS_MM = 11.7
# MediaPipe iris noktaları: merkez + çember üzerinde 4 nokta (sağ, üst, sol, alt).
IRIS_POINTS = ((468, 469, 470, 471, 472), (473, 474, 475, 476, 477))
SCALE_MIN, SCALE_MAX = 0.8, 1.2   # bunun dışı ölçüm hatası sayılır
EYE_AGREEMENT = 0.15              # iki gözün iris ölçümü en fazla %15 farklı olabilir
IPD_RANGE_MM = (54.0, 74.0)       # yetişkin göz bebekleri arası mesafe


@dataclass
class IrisScale:
    scale: float                  # uygulanan çarpan (güvenilmezse 1.0)
    measured: float               # ölçülen çarpan (uygulanmasa da)
    iris_model: tuple[float, ...] # her gözün iris çapı, modelin biriminde (mm)
    ipd_mm: float                 # ölçek uygulandıktan sonra göz bebekleri arası mesafe
    ok: bool
    note: str


def _iris_px(points_norm: np.ndarray, size: tuple[int, int]) -> list[tuple[np.ndarray, float]]:
    """Her göz için (merkez piksel, yatay çap piksel). Yatay çap: göz kapakları dikey çapı kırpabilir."""
    w, h = size
    out = []
    for c, r, _t, l, _b in IRIS_POINTS:
        p = points_norm[[c, r, l], :2] * (w, h)
        out.append((p[0], float(np.linalg.norm(p[1] - p[2]))))
    return out


def iris_scale(vertices: np.ndarray, pupils: dict[str, int], camera: Camera,
               points_norm: np.ndarray) -> IrisScale:
    """vertices: (5023, 3) fit sonucu, mm; pupils: Flame.pupils; camera: ön kamera; points_norm: (478, 3)."""
    if points_norm.shape[0] < 478:
        return IrisScale(1.0, 1.0, (), 0.0, False, "iris noktaları yok (MediaPipe 478 nokta vermedi)")

    P = {side: vertices[i].astype(np.float64) for side, i in pupils.items()}
    proj = {side: camera.project(p[None])[0] for side, p in P.items()}
    cam_center = -camera.R.T @ camera.t
    f = float(camera.K[0, 0])

    diam = []
    for center_px, d_px in _iris_px(points_norm, camera.size):
        # MediaPipe'ın hangi gözü hangi numarada verdiğine güvenmeden: en yakın izdüşen göz bebeği.
        side = min(proj, key=lambda s: np.linalg.norm(proj[s] - center_px))
        z = float((camera.R @ P[side] + camera.t)[2])
        # İris öne bakan bir disk; yatay çap baş dönüşüyle cos(yaw) kadar kısalır.
        d = cam_center - P[side]
        cos_yaw = abs(d[2]) / max(np.hypot(d[0], d[2]), 1e-9)
        diam.append(d_px * z / f / max(cos_yaw, 0.5))

    ipd_model = float(np.linalg.norm(P["left"] - P["right"]))
    mean_d = float(np.mean(diam))
    measured = IRIS_MM / mean_d
    spread = abs(diam[0] - diam[1]) / mean_d

    if spread > EYE_AGREEMENT:
        ok, note = False, f"iki gözün iris ölçümü tutmuyor (%{spread * 100:.0f} fark)"
    elif not SCALE_MIN <= measured <= SCALE_MAX:
        ok, note = False, f"ölçek {measured:.3f} makul aralığın dışında"
    else:
        ok, note = True, "iris ölçeği uygulandı"
    scale = measured if ok else 1.0
    ipd = ipd_model * scale
    if not IPD_RANGE_MM[0] <= ipd <= IPD_RANGE_MM[1]:
        note += f"; IPD {ipd:.1f} mm yetişkin aralığının dışında"
    return IrisScale(scale, measured, tuple(diam), ipd, ok, note)


def main(path: str) -> None:
    """Tek ön fotoğrafla fit + iris ölçeği; sonucu yazar."""
    from PIL import Image, ImageOps

    from ..landmarks import detect
    from .landmark_fit import fit_with_report

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((2048, 2048))
    rgb = np.asarray(img)
    face = detect(rgb)
    if face is None:
        sys.exit("Fotoğrafta yüz bulunamadı.")
    res, rep = fit_with_report({"front": rgb}, {"front": face})
    s = rep.iris
    print(f"iris (model biriminde): {', '.join(f'{d:.2f}' for d in s.iris_model)} mm  "
          f"→ ölçek {s.measured:.3f} ({'uygulandı' if s.ok else 'uygulanmadı'})")
    print(f"IPD {s.ipd_mm:.1f} mm, ölçek sonrası kafa genişliği "
          f"{np.ptp(res.vertices[:, 0]):.0f} mm | {s.note} | fit {rep.seconds:.1f} sn")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Kullanım: python -m vision.fit.iris on_foto.jpg")
    main(sys.argv[1])
