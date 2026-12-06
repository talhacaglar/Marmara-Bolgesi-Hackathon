"""End-to-end geometry pipeline implementing the SOZLESME.md section 1 contract."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .fit import (
    MP_CHIN_ID,
    MP_JAW_LEFT_IDS,
    MP_JAW_RIGHT_IDS,
    ViewObservation,
    fit_multiview_landmarks,
)
from .flame import FlameModel, get_flame_model
from .landmarks import ImageInfo, LandmarkDetection, detect_landmarks, load_image_info
from .overlay import render_overlay


PROFILE_VIEW_NAMES = {"right90", "left90"}


def save_fit_npz(result: dict, out_path: str | Path) -> Path:
    """Save fit dictionary to `fit.npz` matching SOZLESME.md section 1 schema exactly."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out),
        verts=np.asarray(result["verts"], dtype=np.float32),
        faces=np.asarray(result["faces"], dtype=np.int32),
        shape=np.asarray(result["shape"], dtype=np.float32),
        view_names=np.asarray(result["view_names"], dtype=str),
        view_verts=np.asarray(result["view_verts"], dtype=np.float32),
        K=np.asarray(result["K"], dtype=np.float32),
        R=np.asarray(result["R"], dtype=np.float32),
        t=np.asarray(result["t"], dtype=np.float32),
        image_paths=np.asarray(result["image_paths"], dtype=str),
        image_size=np.asarray(result["image_size"], dtype=np.int32),
        source=np.asarray(result["source"], dtype=str),
        quality=np.asarray(result["quality"], dtype=str),
    )
    return out


def fit_person(
    images: dict[str, str],
    video_frames: Optional[list[str]] = None,
    out_path: Optional[str] = None,
    assets_dir: Optional[str | Path] = None,
    device: Optional[str] = None,
    write_overlays: bool = True,
) -> dict:
    """Fit a person-specific FLAME 2023 Open head to multi-view photos (and optional video frames).

    Matches SOZLESME.md section 1:
        geometry.fit_person(images: dict[str, str], video_frames: list[str] | None = None,
                            out_path: str | None = None) -> dict
    """
    t_total_start = time.perf_counter()
    flame: FlameModel = get_flame_model(assets_dir)

    t_load_start = time.perf_counter()
    loaded_images: dict[str, ImageInfo] = {}
    detections: dict[str, LandmarkDetection] = {}
    observations: list[ViewObservation] = []
    profile_views: dict[str, ImageInfo] = {}
    skipped_views: dict[str, str] = {}

    for view_name, img_path in images.items():
        if view_name == "bottom":
            # Bottom view is viewer-only per SOZLESME.md
            continue
        info = load_image_info(img_path)
        loaded_images[view_name] = info

        if view_name in PROFILE_VIEW_NAMES:
            # ±90° profiles always go through S6 silhouette alignment & nose refinement
            # (MediaPipe landmarks at ~80-90° yaw are unreliable or absent).
            profile_views[view_name] = info
            continue

        det = detect_landmarks(info.rgb, assets_dir=assets_dir)
        detections[view_name] = det

        if det.detected and det.landmarks_2d is not None:
            lmk_107 = det.landmarks_2d[flame.mp_indices]
            has_oval = det.landmarks_2d.shape[0] > max(int(MP_JAW_RIGHT_IDS.max()), int(MP_JAW_LEFT_IDS.max()), MP_CHIN_ID)
            observations.append(
                ViewObservation(
                    name=view_name,
                    image_path=info.path,
                    width=info.width,
                    height=info.height,
                    landmarks_107=lmk_107,
                    focal_init_px=info.focal_init_px,
                    focal_from_exif=info.focal_from_exif,
                    iris_right_px=det.iris_right_px,
                    iris_left_px=det.iris_left_px,
                    mouth_open_score=det.mouth_open_score,
                    source="mp",
                    jaw_right_2d=det.landmarks_2d[MP_JAW_RIGHT_IDS] if has_oval else None,
                    jaw_left_2d=det.landmarks_2d[MP_JAW_LEFT_IDS] if has_oval else None,
                    chin_2d=det.landmarks_2d[MP_CHIN_ID] if has_oval else None,
                )
            )
        else:
            skipped_views[view_name] = "face_not_found"

    t_load_s = float(time.perf_counter() - t_load_start)

    # S8: Video frame yaw binning (-70..+70, 10-deg bins, sharpest per bin)
    t_video_s = 0.0
    video_meta: dict[str, object] = {
        "used": False,
        "total_frames": len(video_frames) if video_frames else 0,
        "selected_frames": 0,
    }
    if video_frames:
        from .video import select_video_observations

        t_vid_start = time.perf_counter()
        vid_obs, vid_imgs, vid_dets, video_meta = select_video_observations(
            video_frames, flame, assets_dir=assets_dir
        )
        t_video_s = float(time.perf_counter() - t_vid_start)
        observations.extend(vid_obs)
        loaded_images.update(vid_imgs)
        detections.update(vid_dets)

    if not observations:
        raise RuntimeError(
            "Hiçbir fotoğrafta MediaPipe yüz noktası bulunamadı "
            f"(denenen görünümler: {list(images.keys())})."
        )

    # S1: Multi-view landmark fit
    fit_res = fit_multiview_landmarks(flame, observations, device=device)

    verts = fit_res.verts.copy()
    view_names = list(fit_res.view_names)
    view_verts_list = [fit_res.view_verts[i].copy() for i in range(len(view_names))]
    K_list = [fit_res.K[i].copy() for i in range(len(view_names))]
    R_list = [fit_res.R[i].copy() for i in range(len(view_names))]
    t_list = [fit_res.t[i].copy() for i in range(len(view_names))]
    image_paths = list(fit_res.image_paths)
    image_size_list = [fit_res.image_size[i].copy() for i in range(len(view_names))]
    source_list = list(fit_res.source)
    vis_by_view = {name: fit_res.visibility_weights[i] for i, name in enumerate(view_names)}

    # S6 hook: profile (±90°) silhouette camera alignment + nose refinement
    nose_refined = False
    silhouette_errors: dict[str, object] = {}
    profile_overlay_data: dict[str, dict] = {}
    t_profile_s = 0.0
    if profile_views:
        try:
            from .profile import refine_nose_from_profiles

            t_prof_start = time.perf_counter()
            prof_out = refine_nose_from_profiles(
                flame=flame,
                base_verts=verts,
                shape=fit_res.shape,
                profile_views=profile_views,
                mp_observations=observations,
                mp_K=fit_res.K,
                mp_R=fit_res.R,
                mp_t=fit_res.t,
                mp_vis=fit_res.visibility_weights,
                assets_dir=assets_dir,
            )
            t_profile_s = float(time.perf_counter() - t_prof_start)
            nose_refined = bool(prof_out.nose_refined)
            silhouette_errors = prof_out.silhouette_errors
            profile_overlay_data = prof_out.overlay_data

            if prof_out.refined_shape is not None:
                fit_res.shape = prof_out.refined_shape.astype(np.float32)
                shaped_verts = flame.evaluate_verts_np(fit_res.shape)
                delta_global = shaped_verts - verts
                verts = shaped_verts
                view_verts_list = [
                    (vv + delta_global).astype(np.float32) for vv in view_verts_list
                ]

            if nose_refined:
                delta_nose = prof_out.refined_verts - verts
                verts = prof_out.refined_verts.astype(np.float32)
                view_verts_list = [
                    (vv + delta_nose).astype(np.float32) for vv in view_verts_list
                ]

            # Append aligned profile cameras to fit.npz (valuable for S9 side/ear texturing too!)
            for pname, pcam in prof_out.aligned_cameras.items():
                pinfo = profile_views[pname]
                view_names.append(pname)
                view_verts_list.append(verts.copy())
                K_list.append(pcam.K.astype(np.float32))
                R_list.append(pcam.R.astype(np.float32))
                t_list.append(pcam.t.astype(np.float32))
                image_paths.append(pinfo.path)
                image_size_list.append(np.array([pinfo.width, pinfo.height], dtype=np.int32))
                source_list.append("silhouette")
        except ImportError:
            silhouette_errors = {"status": "profile_module_not_enabled"}

    # Dense MoGe-2 3D face sculpting + profile ear alignment + throat/jaw/neck silhouette carving
    dense_stats: dict[str, object] = {"enabled": False}
    dense_moge_depths: dict[str, np.ndarray] = {}
    dense_seg_maps: dict[str, np.ndarray] = {}
    t_dense_s = 0.0
    try:
        from .dense_refine import refine_head_dense_moge

        t_d0 = time.perf_counter()
        rgb_by_view = {
            vname: loaded_images[vname].rgb
            for vname in view_names
            if (not vname.startswith("video_")) and (vname in loaded_images)
        }
        front_oval_2d = None
        front_obs = next((o for o in observations if o.name == "front"), None)
        if front_obs is not None and (front_obs.jaw_right_2d is not None or front_obs.jaw_left_2d is not None):
            front_oval_2d = {
                "jaw_right": front_obs.jaw_right_2d,
                "jaw_left": front_obs.jaw_left_2d,
                "chin": front_obs.chin_2d,
            }
        dense_out = refine_head_dense_moge(
            flame=flame,
            verts=verts,
            view_names=view_names,
            view_verts=view_verts_list,
            Ks=K_list,
            Rs=R_list,
            ts=t_list,
            images_rgb=rgb_by_view,
            front_oval_2d=front_oval_2d,
            assets_dir=assets_dir,
            enable_moge=True,
        )
        t_dense_s = float(time.perf_counter() - t_d0)
        verts = dense_out.verts
        view_verts_list = dense_out.view_verts
        dense_moge_depths = dense_out.moge_depths
        dense_seg_maps = dense_out.seg_maps
        dense_stats = dense_out.stats
    except Exception as exc:
        dense_stats = {"enabled": False, "error": str(exc)}

    # Determine fallback level (L0-L3 per SOZLESME.md section 4)
    n_photo_mp = sum(1 for n in view_names if not n.startswith("video_") and n not in PROFILE_VIEW_NAMES)
    if nose_refined:
        level = "L0"
    elif n_photo_mp >= 2 and profile_views:
        level = "L2"  # profiles present but nose refinement did not pass gate / unavailable
    elif n_photo_mp >= 2:
        level = "L1"  # multi-view photos without profiles
    else:
        level = "L3"  # front-only fit

    t_overlay_start = time.perf_counter()
    overlay_paths: dict[str, str] = {}
    if out_path is not None and write_overlays:
        out_dir = Path(out_path).resolve().parent
        for i, vname in enumerate(view_names):
            info = loaded_images.get(vname)
            if info is None:
                continue
            src = source_list[i]
            det = detections.get(vname)
            lmk_107 = det.landmarks_2d[flame.mp_indices] if (det and det.detected and det.landmarks_2d is not None) else None
            err_info = fit_res.reproj_error_px.get(vname, {})
            pdata = profile_overlay_data.get(vname, {})
            ov_path = out_dir / f"overlay_{vname}.jpg"
            render_overlay(
                rgb=info.rgb,
                flame=flame,
                verts=view_verts_list[i],
                K=K_list[i],
                R=R_list[i],
                t=t_list[i],
                view_name=vname,
                source=src,
                out_path=ov_path,
                landmarks_2d=lmk_107,
                vis_weights=vis_by_view.get(vname),
                reproj_err_px=err_info.get("all_visible_mean_px"),
                nose_err_px=err_info.get("nose_mean_px"),
                profile_photo_contour=pdata.get("photo_contour"),
                profile_before_contour=pdata.get("before_contour"),
                profile_after_contour=pdata.get("after_contour"),
                silhouette_err_text=pdata.get("err_text"),
            )
            overlay_paths[vname] = str(ov_path)
    t_overlay_s = float(time.perf_counter() - t_overlay_start)
    t_total_s = float(time.perf_counter() - t_total_start)

    quality_dict = {
        "level": level,
        "nose_refined": nose_refined,
        "reproj_error_px": fit_res.reproj_error_px,
        "silhouette_error_px": silhouette_errors,
        "iris_scale_check": fit_res.iris_scale_check,
        "cam_yaw_deg": fit_res.cam_yaw_deg,
        "video": video_meta,
        "skipped_views": skipped_views,
        "dense_refine": dense_stats,
        "timings_s": {
            "load_and_mediapipe": round(t_load_s, 3),
            "s8_video_select": round(t_video_s, 3),
            "s1_multiview_fit": round(fit_res.runtime_s, 3),
            "s6_profile_refine": round(t_profile_s, 3),
            "dense_moge_refine": round(t_dense_s, 3),
            "overlays": round(t_overlay_s, 3),
            "total": round(t_total_s, 3),
        },
        "overlays": overlay_paths,
    }
    quality_json = json.dumps(quality_dict, ensure_ascii=False)

    result = {
        "verts": verts.astype(np.float32),
        "faces": flame.faces.astype(np.int32),
        "shape": fit_res.shape.astype(np.float32),
        "view_names": np.asarray(view_names, dtype=str),
        "view_verts": np.stack(view_verts_list, axis=0).astype(np.float32),
        "K": np.stack(K_list, axis=0).astype(np.float32),
        "R": np.stack(R_list, axis=0).astype(np.float32),
        "t": np.stack(t_list, axis=0).astype(np.float32),
        "image_paths": np.asarray(image_paths, dtype=str),
        "image_size": np.stack(image_size_list, axis=0).astype(np.int32),
        "source": np.asarray(source_list, dtype=str),
        "quality": quality_json,
    }

    if out_path is not None:
        save_fit_npz(result, out_path)
        if dense_moge_depths:
            sidecar = Path(out_path).resolve().parent / "moge_depths.npz"
            np.savez_compressed(str(sidecar), **{k: v.astype(np.float16) for k, v in dense_moge_depths.items()})

    # Attach non-serialized runtime helpers for downstream texture/hair_shell (keeps fit.npz schema exact)
    if dense_moge_depths:
        result["_moge_depths"] = dense_moge_depths
    if dense_seg_maps:
        result["_seg_maps"] = dense_seg_maps

    return result
