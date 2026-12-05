"""Sentetik fit testi: kusursuz noktalar + gürültü + gizli tarafa uydurma noktalar.

Çalıştırma: .venv/bin/python -m vision.fit.tests.synth_fit [tohum ...]
Beklenen: fit'in yüz/burun hatası ortalama kafadan belirgin düşük, profil kamerası ~1° hatada.
Gerçek kafa FLAME'in şekil uzayından k kat büyük/küçük üretilir ve ön fotoğrafa 11,7 mm iris çizilir;
iris ölçeği (iris.py) fit'in boy hatasını düzeltmeli: IPD gerçek ve fit birbirine yakın, ham hata düşük olmalı.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import torch

from ..flame import Flame
from ..iris import IRIS_MM
from ..landmark_fit import fit_with_report
from ..pose import LandmarkEmbedding, default_K, facing, yaw_rotation
from ..result import Camera
from .render import aligned_error, random_shape, raw_error

VIEWS = [("front", 0), ("right", 45), ("left", -45), ("right_profile", 90), ("left_profile", -90)]


def run(seed: int, flame: Flame, emb: LandmarkEmbedding, device: str) -> None:
    rng = np.random.default_rng(seed)
    s_gt = random_shape(rng)
    e_gt = np.zeros(100)
    e_gt[:10] = rng.normal(0, 0.5, 10)
    f32 = lambda a: torch.tensor(a[None], dtype=torch.float32, device=flame.v_template.device)  # noqa: E731
    with torch.no_grad():
        v_gt = flame(shape=f32(s_gt), expr=f32(e_gt))[0].double().cpu().numpy()
        v_neutral = flame(shape=f32(s_gt))[0].double().cpu().numpy()
        v_mean = flame()[0].double().cpu().numpy()
    # Gerçek kişi şekil uzayının verdiğinden biraz büyük ya da küçük olabilir: ölçek belirsizliği.
    size_k = rng.uniform(0.9, 1.1)
    v_gt, v_neutral = v_gt * size_k, v_neutral * size_k
    X = emb.points(v_gt, flame.faces)
    n = emb.normals(v_gt, flame.faces)
    W, H = 3000, 4000
    K = default_K(W, H)
    K[0, 0] = K[1, 1] = 0.9 * H  # varsayılandan farklı odak: fit bulmalı
    images, faces, gt = {}, {}, {}
    for key, yaw in VIEWS:
        R = yaw_rotation(yaw)
        t = np.array([rng.normal(0, 10), rng.normal(0, 10), rng.normal(420, 30)])
        gt[key] = cam = Camera(K, R, t, (W, H))
        images[key] = np.zeros((H, W, 3), np.uint8)
        if abs(yaw) >= 90:
            faces[key] = None
            continue
        x = cam.project(X) + rng.normal(0, 3, (105, 2))
        hidden = ~facing(R, t, X, n)
        x[hidden] += rng.normal(0, 60, (hidden.sum(), 2))
        pts = np.zeros((478, 3), np.float32)
        pts[emb.mp_idx, 0], pts[emb.mp_idx, 1] = x[:, 0] / W, x[:, 1] / H
        # İris: göz bebeğinde, öne bakan 11,7 mm'lik disk (merkez, sağ, üst, sol, alt).
        for c, side in ((468, "right"), (473, "left")):
            P = v_gt[flame.pupils[side]]
            r = IRIS_MM / 2
            ring = [P, P + (-r, 0, 0), P + (0, r, 0), P + (r, 0, 0), P + (0, -r, 0)]
            q = cam.project(np.array(ring)) + rng.normal(0, 1.0, (5, 2))
            pts[c:c + 5, 0], pts[c:c + 5, 1] = q[:, 0] / W, q[:, 1] / H
        faces[key] = SimpleNamespace(points=pts)

    res, rep = fit_with_report(images, faces, device=device, flame=flame)
    fm, nm = flame.masks["face"], flame.masks["nose"]
    v = res.vertices.astype(float)
    prof = []
    for k in ("right_profile", "left_profile"):
        c, g = rep.profile_guess[k], gt[k]
        prof.append(np.degrees(np.arccos(np.clip((np.trace(c.R.T @ g.R) - 1) / 2, -1, 1))))
    ipd = lambda vv: np.linalg.norm(vv[flame.pupils["left"]] - vv[flame.pupils["right"]])  # noqa: E731
    iris = rep.iris
    print(f"[{seed}] k={size_k:.3f} ölçek {iris.scale:.3f} ({iris.note}) | IPD gerçek {ipd(v_neutral):.1f} "
          f"fit {ipd(v):.1f} mm")
    print(f"[{seed}] ortalama: yüz {raw_error(v_mean, v_neutral, fm):.2f} burun {raw_error(v_mean, v_neutral, nm):.2f}"
          f" | fit: yüz {raw_error(v, v_neutral, fm):.2f} burun {raw_error(v, v_neutral, nm):.2f}"
          f" hizalı yüz {aligned_error(v, v_neutral, fm):.2f} mm | profil kamera {max(prof):.1f}° | {rep.seconds:.1f} sn")


def main() -> None:
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    flame, emb = Flame(device), LandmarkEmbedding.load()
    for seed in seeds:
        run(seed, flame, emb, device)


if __name__ == "__main__":
    main()
