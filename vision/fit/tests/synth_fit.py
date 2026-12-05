"""Sentetik fit testi: kusursuz noktalar + gürültü + gizli tarafa uydurma noktalar.

Çalıştırma: .venv/bin/python -m vision.fit.tests.synth_fit [tohum ...]
Beklenen: fit'in yüz/burun hatası ortalama kafadan belirgin düşük, profil kamerası ~1° hatada.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import torch

from ..flame import Flame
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
        faces[key] = SimpleNamespace(points=pts)

    res, rep = fit_with_report(images, faces, device=device, flame=flame)
    fm, nm = flame.masks["face"], flame.masks["nose"]
    v = res.vertices.astype(float)
    prof = []
    for k in ("right_profile", "left_profile"):
        c, g = res.cameras[k], gt[k]
        prof.append(np.degrees(np.arccos(np.clip((np.trace(c.R.T @ g.R) - 1) / 2, -1, 1))))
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
