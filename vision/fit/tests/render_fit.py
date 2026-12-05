"""Gerçek MediaPipe ile fit testi: rastgele şekilli FLAME kafası render edilir, MediaPipe noktaları bulur.

Çalıştırma: .venv/bin/python -m vision.fit.tests.render_fit [tohum ...]
05.12'de 6 kafada ölçek hizalı ortalama: ortalama kafa yüz 4,4 / burun 4,9 mm → fit yüz 3,6 / burun 3,6 mm.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from ...landmarks import detect
from ..flame import Flame
from ..landmark_fit import fit_with_report
from ..pose import default_K, yaw_rotation
from ..result import Camera
from .render import aligned_error, random_shape, render

VIEWS = [("front", 0), ("right", 45), ("left", -45), ("right_profile", 90), ("left_profile", -90)]
W, H = 900, 1200


def make_case(seed: int, flame: Flame):
    rng = np.random.default_rng(seed)
    s_gt = random_shape(rng)
    with torch.no_grad():
        v = flame(shape=torch.tensor(s_gt[None], dtype=torch.float32, device=flame.v_template.device))[0].double().cpu().numpy()
    K = default_K(W, H)
    K[0, 0] = K[1, 1] = 0.9 * H
    images, faces = {}, {}
    for key, yaw in VIEWS:
        cam = Camera(K, yaw_rotation(yaw), np.array([0.0, 15.0, 450.0]), (W, H))
        images[key] = render(v, flame.faces, cam)
        faces[key] = detect(images[key]) if abs(yaw) < 90 else None
    return v, images, faces


def main() -> None:
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    flame = Flame(device)
    with torch.no_grad():
        v_mean = flame()[0].double().cpu().numpy()
    fm, nm = flame.masks["face"], flame.masks["nose"]
    for seed in seeds:
        v, images, faces = make_case(seed, flame)
        res, rep = fit_with_report(images, faces, device=device, flame=flame)
        x = res.vertices.astype(float)
        print(f"[{seed}] hizalı hata — ortalama: yüz {aligned_error(v_mean, v, fm):.2f} burun {aligned_error(v_mean, v, nm):.2f}"
              f" | fit: yüz {aligned_error(x, v, fm):.2f} burun {aligned_error(x, v, nm):.2f} mm"
              f" | rms px {dict((k, round(e, 1)) for k, e in rep.rms_px.items())} | {rep.seconds:.1f} sn", flush=True)


if __name__ == "__main__":
    main()
