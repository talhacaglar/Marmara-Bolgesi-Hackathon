"""High-level S9 + S11 texture baking and GLB export pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .blend import blend_multiview_texture, estimate_hair_and_skin_colors
from .glb_export import export_textured_glb
from .hair_shell import build_hair_shell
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
    fit_sidecar_dir: Path | None = None
    if isinstance(fit_result, (str, Path)):
        fit_path = Path(fit_result)
        fit_sidecar_dir = fit_path.resolve().parent
        fit_data = dict(np.load(fit_path, allow_pickle=True))
    else:
        fit_data = fit_result

    # Pick up aligned MoGe-2 depth maps & segmentation maps from runtime dict or sidecar npz
    moge_depths: dict[str, np.ndarray] | None = fit_data.get("_moge_depths")
    if moge_depths is None and fit_sidecar_dir is not None:
        moge_npz = fit_sidecar_dir / "moge_depths.npz"
        if moge_npz.exists():
            try:
                with np.load(moge_npz) as md:
                    moge_depths = {k: md[k].astype(np.float32) for k in md.files}
            except Exception:
                moge_depths = None

    effective_seg_maps: dict[str, np.ndarray] = {}
    if isinstance(fit_data.get("_seg_maps"), dict):
        effective_seg_maps.update(fit_data["_seg_maps"])
    if seg_class_maps:
        effective_seg_maps.update(seg_class_maps)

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

        seg_cls = effective_seg_maps.get(vname) if effective_seg_maps else None
        if seg_cls is None and mode == "full":
            try:
                from geometry.dense_refine import _segment_image

                seg_cls = _segment_image(img_rgb, assets_dir=assets_dir)
                effective_seg_maps[vname] = seg_cls
            except Exception:
                seg_cls = None
        # Exclude background (0), clothes (4), and accessories/glasses (5), with extra dilation
        # around clothes so jacket collars/zippers never leak onto the lower neck.
        # Also build a strict skin-only mask (classes 2 & 3) for the lower neck so dark hoodies
        # mislabeled by selfie_multiclass as hair (class 1) never paint black triangles onto the neck!
        skin_only_img = None
        if seg_cls is not None:
            person_mask = ((seg_cls == 1) | (seg_cls == 2) | (seg_cls == 3)).astype(np.uint8)
            skin_only_img = ((seg_cls == 2) | (seg_cls == 3)).astype(np.uint8)
            clothes = (seg_cls == 4).astype(np.uint8)
            if clothes.any():
                dil = max(25, int(round(min(seg_cls.shape[:2]) * 0.038)) | 1)
                ck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil))
                cl_dil = cv2.dilate(clothes, ck) > 0
                person_mask[cl_dil] = 0
                skin_only_img[cl_dil] = 0
            # Erode skin_only slightly so jacket/hair edges never contaminate lower neck
            ek_n = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            skin_only_img = cv2.erode(skin_only_img, ek_n)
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
        )

        # Gate neck / back-of-neck UV texels strictly to skin-only pixels (kills dark collar/lanyard bleed
        # without cutting artificial brightness holes into natural neck shadows or beards!)
        if skin_only_img is not None:
            neck_uv = layout.region_masks.get("neck")
            bnd_uv = layout.region_masks.get("boundary")
            lower_neck = pos_map[:, :, 1] < -0.050
            if neck_uv is not None:
                lower_neck = lower_neck & (neck_uv | (bnd_uv if bnd_uv is not None else False) | (pos_map[:, :, 1] < -0.088))
            if lower_neck.any():
                img_h, img_w = img_rgb.shape[:2]
                so = (
                    skin_only_img
                    if skin_only_img.shape[:2] == (img_h, img_w)
                    else cv2.resize(skin_only_img, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                )
                ly, lx = np.nonzero(lower_neck & (w_uv > 0.0))
                if len(ly) > 0:
                    p_cam = (pos_map[ly, lx] @ Rs[idx].T) + ts[idx].reshape(1, 3)
                    zc = np.maximum(p_cam[:, 2], 1e-4)
                    ui = np.clip(np.rint(Ks[idx][0, 0] * p_cam[:, 0] / zc + Ks[idx][0, 2]).astype(np.int32), 0, img_w - 1)
                    vi = np.clip(np.rint(Ks[idx][1, 1] * p_cam[:, 1] / zc + Ks[idx][1, 2]).astype(np.int32), 0, img_h - 1)
                    not_skin = so[vi, ui] == 0
                    w_uv[ly[not_skin], lx[not_skin]] = 0.0
            if seg_cls is not None:
                img_h, img_w = img_rgb.shape[:2]
                sc_img = (
                    seg_cls
                    if seg_cls.shape[:2] == (img_h, img_w)
                    else cv2.resize(seg_cls, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                )
                # Exclude hair/bg/clothes pixels from landing on 3D ear rims (prevents dark hair stripe on ear helix!)
                ear_uv = None
                for ek_name in ("left_ear", "right_ear"):
                    em = layout.region_masks.get(ek_name)
                    if em is not None:
                        ear_uv = em if ear_uv is None else (ear_uv | em)
                if ear_uv is not None:
                    ey, ex = np.nonzero(ear_uv & (w_uv > 0.0))
                    if len(ey) > 0:
                        p_cam_e = (pos_map[ey, ex] @ Rs[idx].T) + ts[idx].reshape(1, 3)
                        zc_e = np.maximum(p_cam_e[:, 2], 1e-4)
                        ui_e = np.clip(np.rint(Ks[idx][0, 0] * p_cam_e[:, 0] / zc_e + Ks[idx][0, 2]).astype(np.int32), 0, img_w - 1)
                        vi_e = np.clip(np.rint(Ks[idx][1, 1] * p_cam_e[:, 1] / zc_e + Ks[idx][1, 2]).astype(np.int32), 0, img_h - 1)
                        bad_ear = (sc_img[vi_e, ui_e] == 0) | (sc_img[vi_e, ui_e] == 1) | (sc_img[vi_e, ui_e] == 4)
                        w_uv[ey[bad_ear], ex[bad_ear]] = 0.0
                if vname != "front":
                    scalp_uv = layout.region_masks.get("scalp")
                    if scalp_uv is not None:
                        pure_scalp = scalp_uv.copy()
                        for excl_k in ("neck", "boundary", "left_ear", "right_ear", "face", "forehead"):
                            em = layout.region_masks.get(excl_k)
                            if em is not None:
                                pure_scalp &= ~em
                        sy, sx = np.nonzero(pure_scalp & (w_uv > 0.0))
                        if len(sy) > 0:
                            p_cam_s = (pos_map[sy, sx] @ Rs[idx].T) + ts[idx].reshape(1, 3)
                            zc_s = np.maximum(p_cam_s[:, 2], 1e-4)
                            ui_s = np.clip(np.rint(Ks[idx][0, 0] * p_cam_s[:, 0] / zc_s + Ks[idx][0, 2]).astype(np.int32), 0, img_w - 1)
                            vi_s = np.clip(np.rint(Ks[idx][1, 1] * p_cam_s[:, 1] / zc_s + Ks[idx][1, 2]).astype(np.int32), 0, img_h - 1)
                            not_hair = sc_img[vi_s, ui_s] != 1
                            w_uv[sy[not_hair], sx[not_hair]] = 0.0
        sel_names.append(vname)
        sel_images.append(img_rgb)
        sel_seg_list.append(seg_cls)
        sampled_rgbs.append(rgb_uv)
        weights.append(w_uv)

    hair_color, skin_color = estimate_hair_and_skin_colors(sel_images, sel_seg_list)
    pos_canon, _ = evaluate_uv_geometry(layout, verts, faces)

    texture_rgb = blend_multiview_texture(
        sel_names,
        sampled_rgbs,
        weights,
        layout.valid,
        layout.region_masks,
        hair_color=hair_color,
        skin_color=skin_color,
        mode=mode,
        pos_map=pos_canon,
    )

    if save_texture_path is not None:
        tex_out = Path(save_texture_path)
        tex_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(tex_out),
            cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )

    # Hair volume is now sculpted directly & seamlessly onto the continuous FLAME scalp mesh in
    # geometry/dense_refine.py (eliminating floating helmet/wig seams and speeding up baking 4x!).
    hair_mesh = None
    hair_stats: dict[str, Any] | None = None

    glb_path = export_textured_glb(
        verts=verts,
        faces=faces,
        layout=layout,
        texture_rgb=texture_rgb,
        out_glb_path=out_glb_path,
        hair_mesh=hair_mesh,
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
        "hair_shell": hair_stats,
        "seconds": round(elapsed, 3),
    }
