"""Testler için basit render: FLAME ağını bilinen bir kameradan, düz ten rengiyle çizer.

Kaş, dudak ve göz rengi yok; MediaPipe gerçek fotoğrafa göre biraz daha sapmalı çalışır.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from ..result import Camera


def render(v: np.ndarray, faces: np.ndarray, cam: Camera, bg=(70, 80, 95)) -> np.ndarray:
    """(5023, 3) mm vertex → (H, W, 3) RGB. Ressam algoritması, ışık kameradan."""
    w, h = cam.size
    pc = v @ cam.R.T + cam.t
    uv = cam.project(v)
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    if np.median(n[:, 2]) < 0:
        n = -n
    view = (-cam.R.T @ cam.t) - v[faces].mean(1)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)
    for i in np.argsort(-pc[faces].mean(1)[:, 2]):
        d = (n[i] * view[i]).sum()
        if d <= 0:
            continue
        s = 0.35 + 0.65 * d
        draw.polygon([tuple(p) for p in uv[faces[i]]], fill=(int(230 * s), int(185 * s), int(160 * s)))
    return np.array(im)


def random_shape(rng: np.random.Generator, n: int = 50, std: float = 1.2) -> np.ndarray:
    s = np.zeros(300)
    s[:n] = rng.normal(0, std, n)
    return s


def aligned_error(pred: np.ndarray, gt: np.ndarray, region: np.ndarray) -> float:
    """Ölçek hizalı ortalama vertex hatası (mm)."""
    a, b = pred[region], gt[region]
    s = (a * b).sum() / (a * a).sum()
    return float(np.linalg.norm(s * a - b, axis=1).mean())


def raw_error(pred: np.ndarray, gt: np.ndarray, region: np.ndarray) -> float:
    return float(np.linalg.norm(pred[region] - gt[region], axis=1).mean())
