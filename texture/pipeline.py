"""High-level S9 + S11 texture baking and GLB export pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .blend import blend_multiview_texture, estimate_hair_and_skin_colors
from .glb_export import export_textured_glb
from .uv_geometry import evaluate_uv_geometry, load_uv_layout
from .visibility import project_view_to_uv


def _load_rgb_image(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def bake_texture_and_export(
    fit_result: dict[str, Any] | str | Path,
    out_glb_path: str | Path,
    *,
    assets_dir: str | Path = "assets",
    cache_dir: str | Path | None = None,
    seg_class_maps: dict[str, np.ndarray] | None = None,
    mode: str = "full",
    texture_size: int = 2048,
    save_texture_path: str | Path | None = None,
) -> dict[str, Any]:
    """Bake UV texture from fit.npz / fit_result dict and write model.glb.

    Args:
      fit_result: SOZLESME.md §1 dict or path to fit.npz.
      out_glb_path: Destination path for model.glb.
      assets_dir: Directory containing flame_uv.npz and FLAME_masks.pkl.
      seg_class_maps: Optional dict[view_name -> (H,W) uint8 selfie_multiclass mask]
                      (0=bg, 1=hair, 2=body_skin, 3=face_skin, 4=clothes, 5=others).
      mode: "single" (S9 ilk sürüm: front-only) or "full" (S9 tam sürüm + S11 scalp).
      texture_size: Output UV texture resolution (default 2048).
    """
    t0 = time.perf_counter()
    if isinstance(fit_result, (str, Path)):
        fit_data = dict(np.load(fit_result, allow_pickle=True))
    else:
        fit_data = fit_result

    verts = np.asarray(fit_data["verts"], dtype=np.float32)
    faces = np.asarray(fit_data["faces"], dtype=np.int32)
    view_names = [str(v) for v in fit_data["view_names"]]
    view_verts = np.asarray(fit_data["view_verts"], dtype=np.float32)
    Ks = np.asarray(fit_data["K"], dtype=np.float32)
    Rs = np.asarray(fit_data["R"], dtype=np.float32)
    ts = np.asarray(fit_data["t"], dtype=np.float32)
    image_paths = [str(p) for p in fit_data["image_paths"]]

    layout = load_uv_layout(assets_dir, size=texture_size, cache_dir=cache_dir)

    # Filter views for single-view mode or skip video frames when photo coverage suffices
    selected_indices: list[int] = []
    if mode == "single":
        front_idx = next((i for i, n in enumerate(view_names) if n == "front"), 0)
        selected_indices = [front_idx]
    else:
        # Prioritize still photos (front, ±45, ±90); optionally include up to 2 sharpest video frames
        still = [i for i, n in enumerate(view_names) if not n.startswith("video_")]
        vids = [i for i, n in enumerate(view_names) if n.startswith("video_")]
        selected_indices = still if still else list(range(len(view_names)))
        if len(still) < 3 and vids:
            selected_indices.extend(vids[:2])

    sel_names: list[str] = []
    sel_images: list[np.ndarray] = []
    sel_seg_list: list[np.ndarray | None] = []
    sampled_rgbs: list[np.ndarray] = []
    weights: list[np.ndarray] = []

    for idx in selected_indices:
        vname = view_names[idx]
        img_rgb = _load_rgb_image(image_paths[idx])
        vv = view_verts[idx] if view_verts.ndim == 3 else verts

        pos_map, norm_map = evaluate_uv_geometry(layout, vv, faces)

        seg_cls = seg_class_maps.get(vname) if seg_class_maps else None
        # Exclude background (0), clothes (4), and accessories/glasses (5) so collars never paint onto neck
        if seg_cls is not None:
            person_mask = ((seg_cls == 1) | (seg_cls == 2) | (seg_cls == 3)).astype(np.uint8)
        else:
            person_mask = None

        rgb_uv, w_uv = project_view_to_uv(
            img_rgb,
            pos_map,
            norm_map,
            layout.valid,
            vv,
            faces,
            Ks[idx],
            Rs[idx],
            ts[idx],
            person_mask=person_mask,
            seg_class_map=seg_cls,
            region_masks=layout.region_masks,
            is_front=(vname == "front"),
        )
        sel_names.append(vname)
        sel_images.append(img_rgb)
        sel_seg_list.append(seg_cls)
        sampled_rgbs.append(rgb_uv)
        weights.append(w_uv)

    hair_color, skin_color = estimate_hair_and_skin_colors(sel_images, sel_seg_list)

    texture_rgb = blend_multiview_texture(
        sel_names,
        sampled_rgbs,
        weights,
        layout.valid,
        layout.region_masks,
        hair_color=hair_color,
        skin_color=skin_color,
        mode=mode,
    )

    if save_texture_path is not None:
        tex_out = Path(save_texture_path)
        tex_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(tex_out),
            cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )

    glb_path = export_textured_glb(
        verts=verts,
        faces=faces,
        layout=layout,
        texture_rgb=texture_rgb,
        out_glb_path=out_glb_path,
    )

    elapsed = time.perf_counter() - t0
    return {
        "glb_path": str(glb_path),
        "glb_bytes": glb_path.stat().st_size,
        "views_used": sel_names,
        "mode": mode,
        "texture_size": texture_size,
        "hair_color": hair_color.tolist() if hair_color is not None else None,
        "skin_color": skin_color.tolist() if skin_color is not None else None,
        "seconds": round(elapsed, 3),
    }
