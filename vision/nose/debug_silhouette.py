"""Burun hedeflerini gerçek fotoğrafta gözle kontrol: data/debug/<anahtar>_nose.png.

    python -m vision.nose.debug_silhouette --front ön.jpg --right sag.jpg --left sol.jpg \
        [--right_profile p.jpg] [--left_profile p.jpg] [--cache data/x/case.pkl] [--guess]

Kırmızı nokta: fit burnu; kırmızı daire: bu kameradaki dış hattı; yeşil daire: fotoğrafta bulunan kenar
(koyu = zayıf); yeşil kare: MediaPipe çapası (gri = ağırlık 0), sarı çizgi: fit çapasından ona.
--cache: fit sonucu (31 sn) bir kez hesaplanıp saklanır. --guess: yalnız hata ayıklama, FitResult'ta olmayan
tahmini profil kameralarını da kullan (Talha'nın notu: genelde kayık).
--refine: burun çözücüsünü (İP 3) çalıştır; çapa hatasını önce/sonra yazdır, sonrası için refined_ önekli bindirme üret.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..fit.result import FitResult
from .silhouette import DEBUG_DIR, debug_overlays, extract_targets

KEYS = ("front", "right", "left", "right_profile", "left_profile")


def load(path: str) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((2048, 2048))  # app.py ile aynı
    return np.asarray(im)


def _dist_to_curve(p: np.ndarray, cam, V: np.ndarray, edges: np.ndarray) -> np.ndarray:
    a, b = cam.project(V[edges[:, 0]]), cam.project(V[edges[:, 1]])
    ab = b - a
    t = np.clip(((p[:, None] - a) * ab).sum(2) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(p[:, None] - (a + t[..., None] * ab), axis=2).min(1)


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu: "ı"
    ap = argparse.ArgumentParser()
    for k in KEYS:
        ap.add_argument(f"--{k}")
    ap.add_argument("--cache")
    ap.add_argument("--guess", action="store_true")
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--anchors_only", action="store_true", help="--refine'da silüet terimini kapat (aşama 1)")
    ap.add_argument("--out", default=str(DEBUG_DIR))
    args = ap.parse_args()

    cache = Path(args.cache) if args.cache else None
    if cache and cache.is_file():
        case = pickle.loads(cache.read_bytes())
    else:
        from ..fit import fit_with_report
        from ..landmarks import detect

        images = {k: load(getattr(args, k)) for k in KEYS if getattr(args, k)}
        faces = {k: detect(img) for k, img in images.items()}
        fit, report = fit_with_report(images, faces)
        case = {"images": images, "faces": faces, "fit": fit, "report": report}
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(case))

    fit = case["fit"]
    if args.guess:
        fit = FitResult(fit.vertices, fit.faces, {**fit.cameras, **case["report"].profile_guess},
                        fit.shape, fit.scale_mm_per_unit)
    targets = extract_targets(fit, case["images"], case["faces"])
    for k, a in targets["anchors"].items():
        print(f"çapa  {k}: {int((a['w'] > 0).sum())}/13 görünür")
    for k, s in targets["silhouette"].items():
        shift = np.linalg.norm(s["uv"] - s["model_uv"], axis=1)
        print(f"silüet {k}: {len(s['uv'])} nokta, güven {s['conf']}, fit'ten medyan {np.median(shift):.1f} px")
    for k, why in targets["skipped"].items():
        print(f"atlandı {k}: {why}")
    prefix = "guess_" if args.guess else ""
    for p in debug_overlays(fit, case["images"], targets, Path(args.out), prefix):
        print(p)
    if args.refine:
        import time

        from .masks import anchor_points, nose_vertices
        from .refine import solve_offsets

        t0 = time.perf_counter()
        new, info = solve_offsets(fit, case["faces"], None if args.anchors_only else case["images"])
        print(f"çözücü {time.perf_counter() - t0:.2f} sn: çapa hatası {info['before_mm']:.2f} → "
              f"{info['after_mm']:.2f} mm, silüet {info['sil_before_mm']:.2f} → {info['sil_after_mm']:.2f} mm "
              f"({info['sil_views']}), en büyük ofset {info['max_offset_mm']:.1f} mm, kamera sapması {info['views']}")
        v = np.asarray(fit.vertices).copy()
        v[nose_vertices()] = new
        refined = FitResult(v, fit.faces, fit.cameras, fit.shape, fit.scale_mm_per_unit)
        for k, a in targets["anchors"].items():
            cam = fit.cameras[k]
            e0 = np.linalg.norm(cam.project(anchor_points(fit.vertices, fit.faces)) - a["uv"], axis=1)
            e1 = np.linalg.norm(cam.project(anchor_points(v, fit.faces)) - a["uv"], axis=1)
            m = a["w"] > 0
            print(f"çapa {k}: medyan {np.median(e0[m]):.1f} → {np.median(e1[m]):.1f} px")
        after = extract_targets(refined, case["images"], case["faces"])
        # ölçü: modelin dış hat eğrisinin, çözücüden ÖNCE bulunan (sabit) kenar noktalarına medyan uzaklığı
        from .silhouette import nose_contour_edges

        for k, sil in targets["silhouette"].items():
            cam = fit.cameras[k]
            d = [np.median(_dist_to_curve(sil["uv"], cam, V, nose_contour_edges(V, fit.faces, cam)))
                 for V in (np.asarray(fit.vertices, dtype=np.float64), v.astype(np.float64))]
            print(f"silüet {k}: kenara medyan {d[0]:.1f} → {d[1]:.1f} px")
        for p in debug_overlays(refined, case["images"], after, Path(args.out), prefix + "refined_"):
            print(p)


if __name__ == "__main__":
    main()
