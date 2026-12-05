"""Burun hedeflerini gerçek fotoğrafta gözle kontrol: data/debug/<anahtar>_nose.png.

    python -m vision.nose.debug_silhouette --front ön.jpg --right sag.jpg --left sol.jpg \
        [--right_profile p.jpg] [--left_profile p.jpg] [--cache data/x/case.pkl] [--guess]

Kırmızı nokta: fit burnu; kırmızı daire: bu kameradaki dış hattı; yeşil daire: fotoğrafta bulunan kenar
(koyu = zayıf); yeşil kare: MediaPipe çapası (gri = ağırlık 0), sarı çizgi: fit çapasından ona.
--cache: fit sonucu (31 sn) bir kez hesaplanıp saklanır. --guess: yalnız hata ayıklama, FitResult'ta olmayan
tahmini profil kameralarını da kullan (Talha'nın notu: genelde kayık).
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


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu: "ı"
    ap = argparse.ArgumentParser()
    for k in KEYS:
        ap.add_argument(f"--{k}")
    ap.add_argument("--cache")
    ap.add_argument("--guess", action="store_true")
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
    for p in debug_overlays(fit, case["images"], targets, Path(args.out), "guess_" if args.guess else ""):
        print(p)


if __name__ == "__main__":
    main()
