"""Gerçek fotoğraflarla sabit değerlendirme: hattın şekil ve dokusunu fotoğrafla yan yana gösterir.

Çalıştırma:  .venv/bin/python -m vision.fit.tests.real_eval <varyant_adı>
Çıktı:       data/eval/<varyant>/<kişi>.jpg  ve  data/eval/<varyant>/metrics.json

Her kişi için 3 satırlık sayfa:
  1. fotoğraflar (sol çapraz, ön, sağ çapraz)
  2. dokulu model, AYNI kameradan (fotoğrafla bire bir karşılaştırılabilir)
  3. dokusuz gölgeli model, aynı kameradan (yalnız şekil) + standart 3/4 ve profil görünüm
Bu dosya karşılaştırma ölçütüdür; varyant denemelerinde DEĞİŞTİRİLMEZ.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ... import pipeline
from ...landmarks import detect
from ..flame import UvLayout
from ..landmark_fit import fit_with_report
from ..pose import default_K, yaw_rotation
from ..result import Camera

DATA = Path(__file__).resolve().parents[3] / "data"
PEOPLE = ("kisiA", "kisiB")
TILE_H = 520
BG = (235, 236, 240)


def _load(p: Path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    im.thumbnail((2048, 2048))
    return np.asarray(im)


def _inputs(person: str):
    d = DATA / person
    raw = {k: _load(d / f"{k}.jpg") for k in ("front", "obl1", "obl2", "prof_nose_right", "prof_nose_left")}
    f1 = detect(raw["obl1"])
    a, b = ("obl1", "obl2") if f1 is not None and f1.yaw > 0 else ("obl2", "obl1")
    images = {"front": raw["front"], "right": raw[a], "left": raw[b],
              "right_profile": raw["prof_nose_right"], "left_profile": raw["prof_nose_left"]}
    faces = {k: detect(images[k]) for k in ("front", "right", "left")}
    return images, faces


def _render(v: np.ndarray, tri: np.ndarray, cam: Camera, tex: np.ndarray | None, uv: UvLayout | None = None):
    """Piksel başına z-tamponlu rasterizer. tex None ise gri gölgeli (şekil); değilse doku UV'den örneklenir."""
    w, h = cam.size
    s = min(1.0, 900 / max(w, h))                # hız için çözünürlüğü düşür
    W, H = int(w * s), int(h * s)
    pc = v @ cam.R.T + cam.t
    xy = cam.project(v) * s
    z = pc[:, 2]
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if np.median(n[:, 2]) < 0:
        n = -n
    view = (-cam.R.T @ cam.t) - v[tri].mean(1)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    light = np.array([0.3, 0.5, 1.0]) / np.linalg.norm([0.3, 0.5, 1.0])
    shade = 0.25 + 0.75 * np.clip(n @ light, 0, 1)
    img = np.empty((H, W, 3), np.float64)
    img[:] = BG
    zbuf = np.full((H, W), np.inf)
    vt = uv.vt if uv is not None else None
    th, tw = (tex.shape[:2] if tex is not None else (0, 0))
    for i in np.flatnonzero((n * view).sum(1) > 0):
        p = xy[tri[i]]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9:
            continue
        l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        zz = l0 * z[tri[i, 0]] + l1 * z[tri[i, 1]] + l2 * z[tri[i, 2]]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        m &= zz < sub
        if not m.any():
            continue
        sub[m] = zz[m]
        if tex is None:
            img[y0:y1 + 1, x0:x1 + 1][m] = np.array([205, 200, 195]) * shade[i]
        else:
            t = vt[uv.ft[i]]
            u = l0[m] * t[0, 0] + l1[m] * t[1, 0] + l2[m] * t[2, 0]
            q = l0[m] * t[0, 1] + l1[m] * t[1, 1] + l2[m] * t[2, 1]
            col = tex[np.clip(((1 - q) * th).astype(int), 0, th - 1), np.clip((u * tw).astype(int), 0, tw - 1)]
            img[y0:y1 + 1, x0:x1 + 1][m] = col * (0.85 + 0.15 * shade[i])
    return np.clip(img, 0, 255).astype(np.uint8)


def _tile(arr: np.ndarray, label: str) -> Image.Image:
    im = Image.fromarray(arr)
    im = im.resize((round(im.width * TILE_H / im.height), TILE_H))
    ImageDraw.Draw(im).text((8, 8), label, fill=(20, 20, 20))
    return im


def _std_cam(yaw: float, v: np.ndarray) -> Camera:
    W, H = 900, 1200
    K = default_K(W, H)
    K[0, 0] = K[1, 1] = 1.6 * H
    c = v.mean(0)
    R = yaw_rotation(yaw)
    t = -R @ c + np.array([0.0, 0.0, 900.0])
    return Camera(K, R, t, (W, H))


def evaluate(person: str) -> tuple[Image.Image, dict]:
    images, faces = _inputs(person)
    t0 = time.perf_counter()
    flame = pipeline._flame()
    fit, rep = fit_with_report(images, faces, flame=flame)
    vertices = fit.vertices
    refine = pipeline._optional(".nose", "refine_nose_with_status")
    nose_ok = False
    if refine is not None:
        new, nose_ok = refine(fit, images, faces)
        vertices = np.asarray(new, np.float32)
    from ...texture import bake_texture
    uv = pipeline._uv()
    tex = np.asarray(bake_texture(vertices, fit.cameras, images, uv).convert("RGB"))
    seconds = time.perf_counter() - t0

    v = vertices.astype(np.float64)
    tri = uv.flame_id[uv.ft].astype(np.int64)
    rows = [[], [], []]
    for k in ("left", "front", "right"):
        cam = fit.cameras[k]
        rows[0].append(_tile(images[k], f"foto {k}"))
        rows[1].append(_tile(_render(v, tri, cam, tex, uv), f"model (doku) {k}"))
        rows[2].append(_tile(_render(v, tri, cam, None), f"model (şekil) {k}"))
    for yaw, name in ((-60, "3/4 sol"), (90, "profil sağ")):
        cam = _std_cam(yaw, v)
        rows[0].append(_tile(_render(v, tri, cam, tex, uv), f"model {name}"))
        rows[1].append(_tile(_render(v, tri, cam, None), f"şekil {name}"))
    rows[2].append(_tile(images["right_profile"], "foto profil (karşılaştırma)"))
    W = max(sum(t.width for t in r) for r in rows)
    sheet = Image.new("RGB", (W, TILE_H * 3), "white")
    for j, r in enumerate(rows):
        x = 0
        for t in r:
            sheet.paste(t, (x, j * TILE_H))
            x += t.width
    metrics = {
        "landmark_rms_px": {k: round(x, 2) for k, x in rep.rms_px.items()},
        "contour_rms_px": {k: round(x, 2) for k, x in getattr(rep, "contour_px", {}).items()},
        "iris_scale": round(rep.iris.scale, 3) if rep.iris else None,
        "ipd_mm": round(rep.iris.ipd_mm, 1) if rep.iris else None,
        "face_width_mm": round(float(np.ptp(v[flame.masks["face"], 0])), 1),
        "nose_refined": bool(nose_ok),
        "seconds": round(seconds, 1),
    }
    return sheet, metrics


def main(variant: str) -> None:
    out = DATA / "eval" / variant
    out.mkdir(parents=True, exist_ok=True)
    all_m = {}
    for person in PEOPLE:
        sheet, m = evaluate(person)
        sheet.save(out / f"{person}.jpg", quality=88)
        all_m[person] = m
        print(person, json.dumps(m, ensure_ascii=False), flush=True)
    (out / "metrics.json").write_text(json.dumps(all_m, ensure_ascii=False, indent=2))
    print(f"yazıldı: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Kullanım: python -m vision.fit.tests.real_eval <varyant_adı>")
    main(sys.argv[1])
