"""CLI entry point for the geometry workstream.

Usage:
    python -m geometry.cli --images front=a.jpg right45=b.jpg left45=c.jpg \
        [right90=d.jpg left90=e.jpg] [--video-frames f1.jpg f2.jpg ...] \
        [--video clip.mp4] --out jobs/demo/fit.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import fit_person


def _parse_images_arg(items: list[str]) -> dict[str, str]:
    images: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"Görünüm 'ad=yol' biçiminde olmalı, gelen: {item!r}"
            )
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise argparse.ArgumentTypeError(f"Geçersiz görünüm çifti: {item!r}")
        images[name] = path
    return images


def _collect_video_frames(frame_args: list[str] | None, video_path: str | None, out_path: str) -> list[str] | None:
    frames: list[str] = []
    if frame_args:
        for item in frame_args:
            p = Path(item)
            if p.is_dir():
                for ext in ("*.jpg", "*.jpeg", "*.png"):
                    frames.extend(str(f) for f in sorted(p.glob(ext)))
            else:
                frames.append(str(p))

    if video_path:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı: {video_path}")
        frame_dir = Path(out_path).resolve().parent / "video_frames_extracted"
        frame_dir.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Sample up to ~5 frames/sec to stay fast
        step = max(1, int(round(fps / 5.0)))
        idx = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                fpath = frame_dir / f"frame_{saved:04d}.jpg"
                cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                frames.append(str(fpath))
                saved += 1
            idx += 1
        cap.release()

    return frames if frames else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m geometry.cli",
        description="Çok görüşlü FLAME 2023 Open fit, profil burun iyileştirme ve video karesi seçimi.",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="Görünüm=yol çiftleri (örn: front=front.jpg right45=obl1.jpg left45=obl2.jpg)",
    )
    parser.add_argument(
        "--video-frames",
        nargs="*",
        default=None,
        help="Çıkarılmış video kareleri (dosya yolları veya klasör)",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="İsteğe bağlı video dosyası (kareler otomatik çıkarılır)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Çıktı fit.npz yolu (bindirme görüntüleri aynı klasöre yazılır)",
    )
    parser.add_argument(
        "--assets",
        default=None,
        help="assets/ klasörü yolu (varsayılan: repo/assets)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch aygıtı (cpu veya cuda; varsayılan: otomatik)",
    )
    parser.add_argument(
        "--no-overlays",
        action="store_true",
        help="overlay_<görünüm>.jpg dosyalarını yazma",
    )
    args = parser.parse_args(argv)

    images = _parse_images_arg(args.images)
    video_frames = _collect_video_frames(args.video_frames, args.video, args.out)

    result = fit_person(
        images=images,
        video_frames=video_frames,
        out_path=args.out,
        assets_dir=args.assets,
        device=args.device,
        write_overlays=not args.no_overlays,
    )
    q = json.loads(result["quality"])
    print(json.dumps(q, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
