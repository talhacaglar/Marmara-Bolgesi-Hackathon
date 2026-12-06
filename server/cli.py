"""S18 UI-independent recovery CLI: produces model.glb, fit.npz, overlays, and changes.json without browser/FastAPI.

Usage:
  python -m server.cli --input data/test/p1 --out jobs/cli_p1 --mode safe
  python -m server.cli --front p1/front.jpg --right45 p1/r45.jpg --left45 p1/l45.jpg --out jobs/cli_p1 --mode quality
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .checks import FaceInspector, inspect_and_assign_inputs
from .ladder import run_reconstruction_ladder
from .media import (
    decode_and_normalize_image,
    extract_video_frames,
    is_image_filename,
    is_video_filename,
)
from .mode import resolve_pipeline_mode

REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical filename -> slot mapping for neatly named folders (falls back to yaw auto-assignment)
_STEM_TO_SLOT: dict[str, str] = {
    "front": "front",
    "on": "front",
    "0": "front",
    "right45": "right45",
    "sag45": "right45",
    "right_45": "right45",
    "right": "right45",
    "left45": "left45",
    "sol45": "left45",
    "left_45": "left45",
    "left": "left45",
    "right90": "right90",
    "sag90": "right90",
    "right_90": "right90",
    "right_profile": "right90",
    "left90": "left90",
    "sol90": "left90",
    "left_90": "left90",
    "left_profile": "left90",
}


def discover_inputs_in_dir(
    input_dir: Path,
) -> tuple[dict[str, Path], list[Path], Path | None]:
    """Scan a person directory for photos and an optional head-turn video."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Girdi klasörü bulunamadı: {input_dir}")

    labeled: dict[str, Path] = {}
    unlabeled: list[Path] = []
    video_path: Path | None = None

    for p in sorted(input_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if is_video_filename(p.name):
            if video_path is None:
                video_path = p
            continue
        if not is_image_filename(p.name):
            continue
        stem = p.stem.lower().replace("-", "_")
        slot = _STEM_TO_SLOT.get(stem)
        if slot is not None and slot not in labeled:
            labeled[slot] = p
        else:
            unlabeled.append(p)

    # If mixed labeled + unlabeled files exist, let yaw auto-assignment inspect everything uniformly
    if labeled and unlabeled:
        all_imgs = list(labeled.values()) + unlabeled
        return {}, all_imgs, video_path

    return labeled, unlabeled, video_path


def build_delivery_changes_json(
    *,
    web_dir: Path,
    model_name: str = "model.glb",
    edits: dict[str, float] | None = None,
    video_frames_used: int = 0,
) -> dict[str, Any]:
    """Build a SOZLESME.md §5 compliant changes.json file."""
    tools_path = web_dir / "tools.json"
    tools_entries: list[dict[str, Any]] = []
    edits_map = edits or {}

    if tools_path.exists():
        spec = json.loads(tools_path.read_text(encoding="utf-8"))
        tools_sorted = sorted(spec.get("tools", []), key=lambda t: t.get("order", 999))
        for t in tools_sorted:
            tid = t["id"]
            tools_entries.append(
                {
                    "id": tid,
                    "label": t.get("label", tid),
                    "unit": t.get("unit", "mm"),
                    "value": round(float(edits_map.get(tid, 0.0)), 3),
                }
            )
    else:
        for tid, val in edits_map.items():
            tools_entries.append({"id": tid, "label": tid, "unit": "mm", "value": round(float(val), 3)})

    return {
        "version": 1,
        "model": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tools": tools_entries,
        "order": ["linear", "rotation", "deviation"],
        "video": {
            "used": video_frames_used > 0,
            "frames": int(video_frames_used),
        },
    }


def run_cli_pipeline(
    *,
    input_dir: Path | None = None,
    explicit_slots: dict[str, Path] | None = None,
    video_path: Path | None = None,
    out_dir: Path,
    assets_dir: Path,
    cache_dir: Path,
    web_dir: Path,
    mode: str | None = None,
    no_video: bool = False,
    ignore_warnings: bool = False,
    edits: dict[str, float] | None = None,
    inspector: FaceInspector | None = None,
) -> dict[str, Any]:
    """Run the full EXIF -> checks -> optional video -> L0-L4 ladder -> GLB + changes.json pipeline."""
    t_start = time.perf_counter()
    cfg = resolve_pipeline_mode(mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    labeled_paths: dict[str, Path] = {}
    unlabeled_paths: list[Path] = []
    chosen_video: Path | None = video_path

    if input_dir is not None:
        disc_labeled, disc_unlabeled, disc_video = discover_inputs_in_dir(input_dir)
        labeled_paths.update(disc_labeled)
        unlabeled_paths.extend(disc_unlabeled)
        if chosen_video is None:
            chosen_video = disc_video

    if explicit_slots:
        for slot, path in explicit_slots.items():
            if path is not None:
                labeled_paths[slot] = Path(path)

    if not labeled_paths and not unlabeled_paths:
        raise ValueError("En az bir yüz fotoğrafı verilmelidir (--input veya --front/--right45/--left45).")

    stages: list[dict[str, Any]] = []
    warnings_list: list[dict[str, str]] = []

    def add_warning(code: str, message: str) -> None:
        for w in warnings_list:
            if w["code"] == code and w["message"] == message:
                return
        warnings_list.append({"code": code, "message": message})

    # 1. Preprocess (EXIF + HEIC)
    t_pre = time.perf_counter()
    labeled_images: dict[str, dict[str, Any]] = {}
    unlabeled_images: list[dict[str, Any]] = []

    for slot, p in labeled_paths.items():
        labeled_images[slot] = decode_and_normalize_image(
            p.read_bytes(), inputs_dir / f"{slot}.jpg", filename=p.name
        )
    for idx, p in enumerate(unlabeled_paths):
        unlabeled_images.append(
            decode_and_normalize_image(p.read_bytes(), inputs_dir / f"multi_{idx:02d}.jpg", filename=p.name)
        )
    stages.append({"name": "preprocess", "seconds": round(time.perf_counter() - t_pre, 2)})

    # 2. Input checks & yaw auto-slot assignment
    t_chk = time.perf_counter()
    insp = inspector if inspector is not None else FaceInspector(assets_dir)
    check_res = inspect_and_assign_inputs(
        insp,
        labeled_images=labeled_images if labeled_images else None,
        unlabeled_images=unlabeled_images if unlabeled_images else None,
    )
    for w in check_res["warnings"]:
        add_warning(w["code"], w["message"])
    stages.append({"name": "checks", "seconds": round(time.perf_counter() - t_chk, 2)})

    if check_res["blocking"] and not ignore_warnings:
        msg = " ".join(w["message"] for w in check_res["warnings"])
        raise RuntimeError(f"Engelleyen girdi hatası: {msg}")
    if "front" not in check_res["assigned"]:
        # If --ignore-warnings was requested and no front slot was assigned, take first available image
        fallback_img = next(iter(labeled_images.values()), None) or (unlabeled_images[0] if unlabeled_images else None)
        if fallback_img is None:
            raise RuntimeError("İşlenecek ön fotoğraf bulunamadı.")
        check_res["assigned"]["front"] = fallback_img

    # 3. Optional video frame extraction (respects S18 mode and --no-video)
    video_frames: list[dict[str, Any]] = []
    if chosen_video is not None and cfg.use_video and not no_video:
        t_vid = time.perf_counter()
        video_frames = extract_video_frames(
            chosen_video,
            out_dir / "video_frames",
            inspector=insp,
            max_candidates=cfg.max_video_candidates,
            max_selected=cfg.max_video_selected,
        )
        stages.append({"name": "video", "seconds": round(time.perf_counter() - t_vid, 2)})

    # 4. Run L0-L4 reconstruction + texture ladder
    ladder_res = run_reconstruction_ladder(
        job_dir=out_dir,
        assets_dir=assets_dir,
        cache_dir=cache_dir,
        assigned=check_res["assigned"],
        seg_masks=check_res["seg_masks"],
        video_frames=video_frames,
        on_stage=lambda _stage, _lvl: None,
        on_stage_done=lambda name, secs: stages.append({"name": name, "seconds": round(float(secs), 2)}),
        on_warning=add_warning,
        mode=cfg,
    )

    # 5. Write SOZLESME.md §5 changes.json + run_summary.json
    changes_payload = build_delivery_changes_json(
        web_dir=web_dir,
        model_name="model.glb",
        edits=edits,
        video_frames_used=len(video_frames),
    )
    changes_path = out_dir / "changes.json"
    changes_path.write_text(json.dumps(changes_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "status": "done",
        "mode": cfg.name,
        "level": ladder_res["level"],
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "stages": stages,
        "warnings": warnings_list,
        "glb_path": ladder_res["glb_path"],
        "fit_path": ladder_res["fit_path"],
        "changes_path": str(changes_path),
        "overlays": [str(out_dir / name) for name in ladder_res["overlays"]],
        "video_frames": len(video_frames),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="S18 UI'dan bağımsız uçtan uca 3D burun üretim CLI'ı (model.glb + fit.npz + changes.json)."
    )
    parser.add_argument("--input", type=Path, default=None, help="Kişinin fotoğraf/video klasörü")
    parser.add_argument("--front", type=Path, default=None, help="Ön (0°) fotoğraf yolu")
    parser.add_argument("--right45", type=Path, default=None, help="Sağ +45° fotoğraf yolu")
    parser.add_argument("--left45", type=Path, default=None, help="Sol -45° fotoğraf yolu")
    parser.add_argument("--right90", type=Path, default=None, help="Sağ +90° profil fotoğrafı")
    parser.add_argument("--left90", type=Path, default=None, help="Sol -90° profil fotoğrafı")
    parser.add_argument("--video", type=Path, default=None, help="İsteğe bağlı 5–10 s baş döndürme videosu")
    parser.add_argument("--out", type=Path, required=True, help="Çıktı klasörü (ör. jobs/cli_p1)")
    parser.add_argument("--mode", choices=["quality", "safe"], default=None, help="S18 çalışma modu (quality|safe)")
    parser.add_argument("--no-video", action="store_true", help="Video dosyasını yoksay (yalnız fotoğraflar)")
    parser.add_argument("--ignore-warnings", action="store_true", help="Engelleyen ön fotoğraf uyarısını zorla geç")
    parser.add_argument("--edits", type=Path, default=None, help="İsteğe bağlı araç değerleri JSON'u ({tool_id: value})")
    parser.add_argument("--assets", type=Path, default=Path(os.environ.get("ASSETS_DIR", str(REPO_ROOT / "assets"))))
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("JOBS_DIR", str(REPO_ROOT / "jobs"))) / "_cache")
    parser.add_argument("--web", type=Path, default=Path(os.environ.get("WEB_DIR", str(REPO_ROOT / "web"))))
    args = parser.parse_args(argv)

    edits_dict = None
    if args.edits is not None:
        edits_dict = json.loads(args.edits.read_text(encoding="utf-8"))

    explicit_slots = {
        k: v
        for k, v in (
            ("front", args.front),
            ("right45", args.right45),
            ("left45", args.left45),
            ("right90", args.right90),
            ("left90", args.left90),
        )
        if v is not None
    }

    summary = run_cli_pipeline(
        input_dir=args.input,
        explicit_slots=explicit_slots or None,
        video_path=args.video,
        out_dir=args.out,
        assets_dir=args.assets,
        cache_dir=args.cache,
        web_dir=args.web,
        mode=args.mode,
        no_video=args.no_video,
        ignore_warnings=args.ignore_warnings,
        edits=edits_dict,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
