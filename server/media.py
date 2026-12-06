"""EXIF orientation correction, HEIC support, focal length parsing & video frame extraction."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_AVAILABLE = True
except Exception:
    HEIF_AVAILABLE = False

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def is_video_filename(filename: str, content_type: str | None = None) -> bool:
    ext = Path(filename or "").suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return True
    if content_type and content_type.lower().startswith("video/"):
        return True
    return False


def is_image_filename(filename: str, content_type: str | None = None) -> bool:
    ext = Path(filename or "").suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return True
    if content_type and content_type.lower().startswith("image/"):
        return True
    return False


def _extract_focal_length_35mm(img: Image.Image) -> float | None:
    """Extract 35mm-equivalent focal length from EXIF metadata if present."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        ifd = exif.get_ifd(0x8769) if hasattr(exif, "get_ifd") else {}
        for k, v in (ifd or {}).items():
            tag_map[ExifTags.TAGS.get(k, k)] = v

        fl35 = tag_map.get("FocalLengthIn35mmFilm")
        if fl35 is not None:
            val = float(fl35)
            if 12.0 <= val <= 300.0:
                return val

        fl = tag_map.get("FocalLength")
        if fl is not None:
            val = float(fl)
            # Phone sensors typically have ~6.5-7x crop factor (e.g. 4.2mm -> ~28mm)
            if 2.0 <= val <= 12.0:
                return val * 6.5
            if 12.0 < val <= 300.0:
                return val
    except Exception:
        return None
    return None


def decode_and_normalize_image(
    raw_bytes: bytes,
    out_path: str | Path,
    *,
    filename: str = "upload.jpg",
    max_long_side: int = 2048,
) -> dict[str, Any]:
    """Decode JPEG/PNG/WebP/HEIC, apply EXIF transpose, and write a clean sRGB JPEG."""
    ext = Path(filename).suffix.lower()
    if ext in {".heic", ".heif"} and not HEIF_AVAILABLE:
        raise ValueError(
            "HEIC dosyası açmak için 'pillow-heif' paketi kurulu değil. "
            "Fotoğrafı JPEG olarak yükleyin veya pillow-heif kurun."
        )

    with Image.open(io.BytesIO(raw_bytes)) as img_raw:
        focal_35mm = _extract_focal_length_35mm(img_raw)
        img = ImageOps.exif_transpose(img_raw)
        if img.mode != "RGB":
            img = img.convert("RGB")

        w, h = img.size
        long_side = max(w, h)
        if long_side > max_long_side:
            scale = max_long_side / float(long_side)
            img = img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="JPEG", quality=93, optimize=True)
        final_w, final_h = img.size

    return {
        "path": str(out),
        "width": final_w,
        "height": final_h,
        "focal_35mm": focal_35mm,
        "source_name": filename,
    }


def extract_video_frames(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    inspector: Any | None = None,
    max_candidates: int = 48,
    max_selected: int = 12,
    max_long_side: int = 1280,
) -> list[dict[str, Any]]:
    """Decode head-turn video with auto-orientation and pick sharpest frames per 10-deg yaw bin."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    # Respect display rotation metadata in phone videos (MP4/MOV/HEVC)
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1.0)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames > 0:
        sample_indices = np.linspace(0, max(0, total_frames - 1), min(max_candidates, total_frames), dtype=int)
        sample_set = set(int(i) for i in sample_indices)
    else:
        sample_set = None

    candidates: list[dict[str, Any]] = []
    frame_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        take = (frame_idx in sample_set) if sample_set is not None else (frame_idx % 4 == 0)
        if take:
            h, w = bgr.shape[:2]
            if max(h, w) > max_long_side:
                sc = max_long_side / float(max(h, w))
                bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            yaw_deg = None
            has_face = False
            if inspector is not None:
                det = inspector.detect_landmarks(rgb)
                if det is not None:
                    has_face = True
                    yaw_deg = det["yaw_deg"]
                    # Measure sharpness inside the normalized face crop
                    x0, y0, x1, y1 = det["bbox_px"]
                    crop = gray[max(0, y0):min(gray.shape[0], y1), max(0, x0):min(gray.shape[1], x1)]
                    if crop.size > 400:
                        crop_n = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
                        sharpness = float(cv2.Laplacian(crop_n, cv2.CV_64F).var())

            candidates.append(
                {
                    "frame_idx": frame_idx,
                    "bgr": bgr,
                    "sharpness": sharpness,
                    "yaw_deg": yaw_deg,
                    "has_face": has_face,
                }
            )
            if len(candidates) >= max_candidates:
                break
        frame_idx += 1

    cap.release()
    if not candidates:
        return []

    # Group by 10-degree yaw bins in [-70, +70] if landmarks succeeded, else uniform sharp picks
    face_cands = [c for c in candidates if c["has_face"] and c["yaw_deg"] is not None]
    if face_cands:
        bins: dict[int, dict[str, Any]] = {}
        for c in face_cands:
            y = float(c["yaw_deg"])
            if abs(y) > 75.0:
                continue
            b = int(round(y / 10.0) * 10)
            prev = bins.get(b)
            if prev is None or c["sharpness"] > prev["sharpness"]:
                bins[b] = c
        chosen = [bins[k] for k in sorted(bins.keys())][:max_selected]
    else:
        chosen = sorted(candidates, key=lambda c: -c["sharpness"])[: min(max_selected, 8)]
        chosen.sort(key=lambda c: c["frame_idx"])

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    for idx, c in enumerate(chosen):
        fname = f"video_{idx:03d}.jpg"
        fpath = out_path / fname
        cv2.imwrite(str(fpath), c["bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved.append(
            {
                "name": f"video_{idx:03d}",
                "filename": fname,
                "path": str(fpath),
                "yaw_deg": c["yaw_deg"],
                "sharpness": round(c["sharpness"], 2),
            }
        )
    return saved
