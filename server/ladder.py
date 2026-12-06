"""L0-L4 degradation ladder with per-stage timeouts and guaranteed L4 FLAME fallback."""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import pickle
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from texture.pipeline import bake_texture_and_export

from .mode import PipelineModeConfig, resolve_pipeline_mode


def _run_with_timeout(fn: Callable[[], Any], timeout_s: float, stage_name: str) -> Any:
    """Execute a blocking stage inside a worker thread with a hard timeout."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(fn)
        try:
            return fut.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(f"Aşama zaman aşımına uğradı ({stage_name}, >{timeout_s:.0f}s)") from exc


def _resolve_geometry_fit_fn() -> Callable[..., dict[str, Any]] | None:
    """Dynamically locate geometry.fit_person once G merges it."""
    try:
        import geometry  # type: ignore

        fn = getattr(geometry, "fit_person", None)
        if callable(fn):
            return fn
    except Exception:
        return None
    return None


def _call_geometry_fit(
    fit_fn: Callable[..., dict[str, Any]],
    images: dict[str, str],
    video_frames: list[str] | None,
    out_path: str,
    *,
    assets_dir: Path | None = None,
    refine_nose: bool = True,
) -> dict[str, Any]:
    sig = inspect.signature(fit_fn)
    kwargs: dict[str, Any] = {
        "images": images,
        "video_frames": video_frames,
        "out_path": out_path,
    }
    if assets_dir is not None and "assets_dir" in sig.parameters:
        kwargs["assets_dir"] = str(assets_dir)
    if "refine_nose" in sig.parameters:
        kwargs["refine_nose"] = refine_nose
    return fit_fn(**kwargs)


def _save_fit_npz(fit_dict: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        verts=np.asarray(fit_dict["verts"], dtype=np.float32),
        faces=np.asarray(fit_dict["faces"], dtype=np.int32),
        shape=np.asarray(fit_dict["shape"], dtype=np.float32),
        view_names=np.asarray(fit_dict["view_names"], dtype=str),
        view_verts=np.asarray(fit_dict["view_verts"], dtype=np.float32),
        K=np.asarray(fit_dict["K"], dtype=np.float32),
        R=np.asarray(fit_dict["R"], dtype=np.float32),
        t=np.asarray(fit_dict["t"], dtype=np.float32),
        image_paths=np.asarray(fit_dict["image_paths"], dtype=str),
        image_size=np.asarray(fit_dict["image_size"], dtype=np.int32),
        source=np.asarray(fit_dict["source"], dtype=str),
        quality=str(fit_dict.get("quality", "{}")),
    )


def _render_overlay_image(
    image_path: str,
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    out_path: Path,
) -> Path:
    """Draw projected 3D mesh contour/wireframe overlay onto original photo."""
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return out_path
    h, w = bgr.shape[:2]
    v_cam = (verts @ R.T) + t.reshape(1, 3)
    z = np.maximum(v_cam[:, 2], 1e-4)
    u = K[0, 0] * v_cam[:, 0] / z + K[0, 2]
    v = K[1, 1] * v_cam[:, 1] / z + K[1, 2]

    overlay = bgr.copy()
    pts = np.stack([u, v], axis=1)
    # Draw sparse mesh edges (every 3rd face for clean translucent look)
    front_mask = v_cam[:, 2] > 0.05
    step = 2
    for tri in faces[::step]:
        if not (front_mask[tri[0]] and front_mask[tri[1]] and front_mask[tri[2]]):
            continue
        p = np.rint(pts[tri]).astype(np.int32)
        if np.any(p[:, 0] < -50) or np.any(p[:, 0] > w + 50) or np.any(p[:, 1] < -50) or np.any(p[:, 1] > h + 50):
            continue
        cv2.polylines(overlay, [p], True, (200, 220, 45), 1, cv2.LINE_AA)

    blended = cv2.addWeighted(bgr, 0.72, overlay, 0.28, 0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), blended, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return out_path


def _build_l4_fallback_fit(
    assigned: dict[str, dict[str, Any]],
    assets_dir: Path,
    job_dir: Path,
) -> tuple[dict[str, Any], list[str]]:
    """L4 guaranteed fallback: FLAME 2023 Open mean template aligned via PnP on MediaPipe landmarks."""
    flame_path = assets_dir / "flame2023_Open.pkl"
    emb_path = assets_dir / "mediapipe_landmark_embedding.npz"
    if not flame_path.exists() or not emb_path.exists():
        raise FileNotFoundError("L4 yedeği için assets/flame2023_Open.pkl ve mediapipe_landmark_embedding.npz gerekli.")

    with open(flame_path, "rb") as f:
        flame = pickle.load(f, encoding="latin1")
    v_template = np.asarray(flame["v_template"], dtype=np.float32)
    faces = np.asarray(flame["f"], dtype=np.int32)

    emb = np.load(emb_path, allow_pickle=True)
    lmk_face_idx = np.asarray(emb["lmk_face_idx"], dtype=np.int32)
    lmk_b_coords = np.asarray(emb["lmk_b_coords"], dtype=np.float32)
    mp_indices = np.asarray(emb["landmark_indices"], dtype=np.int32)

    tri_verts = v_template[faces[lmk_face_idx]]  # (105, 3, 3)
    pts_3d = np.einsum("ij,ijk->ik", lmk_b_coords, tri_verts).astype(np.float64)

    view_names: list[str] = []
    view_verts_list: list[np.ndarray] = []
    K_list: list[np.ndarray] = []
    R_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    img_paths: list[str] = []
    img_sizes: list[list[int]] = []
    sources: list[str] = []
    reproj_errors: dict[str, float] = {}
    overlay_files: list[str] = []

    for vname in ("front", "right45", "left45"):
        item = assigned.get(vname)
        if not item or item.get("det") is None:
            continue
        det = item["det"]
        lms = det["landmarks_px"]
        if len(lms) <= int(mp_indices.max()):
            continue

        pts_2d = lms[mp_indices, :2].astype(np.float64)
        w = int(item["width"])
        h = int(item["height"])
        fl35 = item.get("focal_35mm")
        focal = (float(fl35) / 36.0) * max(w, h) if fl35 else 1.15 * max(w, h)
        K = np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            pts_3d,
            pts_2d,
            K,
            None,
            iterationsCount=200,
            reprojectionError=8.0,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(
                pts_3d, pts_2d, K, None, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )

        if not ok or float(tvec.reshape(-1)[2]) <= 0.05:
            # Safe frontal camera fallback
            R = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
            t = np.array([0.0, 0.0, 0.65], dtype=np.float32)
            err_px = 99.0
        else:
            R_mat, _ = cv2.Rodrigues(rvec)
            R = R_mat.astype(np.float32)
            t = tvec.reshape(3).astype(np.float32)
            proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
            err_px = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts_2d, axis=1)))

        view_names.append(vname)
        view_verts_list.append(v_template.copy())
        K_list.append(K.astype(np.float32))
        R_list.append(R)
        t_list.append(t)
        img_paths.append(item["path"])
        img_sizes.append([w, h])
        sources.append("mp")
        reproj_errors[vname] = round(err_px, 2)

        ov_name = f"overlay_{vname}.jpg"
        _render_overlay_image(item["path"], v_template, faces, K.astype(np.float32), R, t, job_dir / ov_name)
        overlay_files.append(ov_name)

    if not view_names:
        raise RuntimeError("L4 yedeği için hiçbir görünüm hizalanamadı.")

    fit_dict = {
        "verts": v_template,
        "faces": faces,
        "shape": np.zeros((300,), dtype=np.float32),
        "view_names": np.asarray(view_names, dtype=str),
        "view_verts": np.stack(view_verts_list, axis=0),
        "K": np.stack(K_list, axis=0),
        "R": np.stack(R_list, axis=0),
        "t": np.stack(t_list, axis=0),
        "image_paths": np.asarray(img_paths, dtype=str),
        "image_size": np.asarray(img_sizes, dtype=np.int32),
        "source": np.asarray(sources, dtype=str),
        "quality": json.dumps(
            {
                "reproj_error_px": reproj_errors,
                "silhouette_error_px": None,
                "nose_refined": False,
                "level": "L4",
            },
            ensure_ascii=False,
        ),
    }
    _save_fit_npz(fit_dict, job_dir / "fit.npz")
    return fit_dict, overlay_files


def run_reconstruction_ladder(
    *,
    job_dir: Path,
    assets_dir: Path,
    cache_dir: Path,
    assigned: dict[str, dict[str, Any]],
    seg_masks: dict[str, np.ndarray],
    video_frames: list[dict[str, Any]],
    on_stage: Callable[[str, str | None], None],
    on_stage_done: Callable[[str, float], None],
    on_warning: Callable[[str, str], None],
    stage_timeouts: dict[str, float] | None = None,
    mode: str | PipelineModeConfig | None = None,
) -> dict[str, Any]:
    """Run L0 -> L1 -> L2 -> L3 -> L4 ladder with per-stage timeouts until model.glb succeeds."""
    cfg = mode if isinstance(mode, PipelineModeConfig) else resolve_pipeline_mode(mode)
    timeouts = {
        "fit": cfg.fit_timeout_s,
        "texture": cfg.texture_timeout_s,
        **(stage_timeouts or {}),
    }

    fit_fn = _resolve_geometry_fit_fn()
    all_images = {k: v["path"] for k, v in assigned.items()}
    if not cfg.use_profiles:
        all_images = {k: v for k, v in all_images.items() if k not in ("right90", "left90")}
    core_images = {k: v["path"] for k, v in assigned.items() if k in ("front", "right45", "left45")}
    front_only = {"front": assigned["front"]["path"]}
    video_paths = [vf["path"] for vf in video_frames] if (video_frames and cfg.use_video) else None

    fit_npz_path = job_dir / "fit.npz"
    glb_path = job_dir / "model.glb"

    # Ordered ladder plans (SOZLESME.md §4 & S18 quality/safe modes)
    plans: list[dict[str, Any]] = []
    if fit_fn is not None:
        has_extras = bool(video_paths) or ("right90" in all_images) or ("left90" in all_images)
        if has_extras:
            plans.append({"level": "L0", "images": all_images, "video": video_paths, "refine": cfg.refine_nose, "tex_mode": "full"})
        plans.append({"level": "L1", "images": core_images, "video": None, "refine": cfg.refine_nose, "tex_mode": "full"})
        plans.append({"level": "L2", "images": core_images, "video": None, "refine": False, "tex_mode": "full"})
        plans.append({"level": "L3", "images": front_only, "video": None, "refine": False, "tex_mode": "single"})

    # Always include L4 emergency fallback at the bottom of the ladder
    plans.append({"level": "L4", "images": core_images, "video": None, "refine": False, "tex_mode": "full"})

    last_error: Exception | None = None
    for plan in plans:
        lvl = plan["level"]
        try:
            on_stage("fit", lvl)
            t_fit = time.perf_counter()
            if lvl == "L4":
                fit_res, overlay_files = _run_with_timeout(
                    lambda: _build_l4_fallback_fit(assigned, assets_dir, job_dir),
                    timeout_s=timeouts["fit"],
                    stage_name=f"fit_{lvl}",
                )
            else:
                fit_res = _run_with_timeout(
                    lambda p=plan: _call_geometry_fit(
                        fit_fn,  # type: ignore[arg-type]
                        p["images"],
                        p["video"],
                        str(fit_npz_path),
                        assets_dir=assets_dir,
                        refine_nose=p["refine"],
                    ),
                    timeout_s=timeouts["fit"],
                    stage_name=f"fit_{lvl}",
                )
                if not fit_npz_path.exists():
                    _save_fit_npz(fit_res, fit_npz_path)
                overlay_files = sorted(p.name for p in job_dir.glob("overlay_*.jpg"))
                # Generate overlays if geometry module did not write them
                if not overlay_files:
                    for i, vname in enumerate(fit_res["view_names"]):
                        ov_name = f"overlay_{vname}.jpg"
                        vv = fit_res["view_verts"][i] if np.asarray(fit_res["view_verts"]).ndim == 3 else fit_res["verts"]
                        _render_overlay_image(
                            str(fit_res["image_paths"][i]),
                            np.asarray(vv, dtype=np.float32),
                            np.asarray(fit_res["faces"], dtype=np.int32),
                            np.asarray(fit_res["K"][i], dtype=np.float32),
                            np.asarray(fit_res["R"][i], dtype=np.float32),
                            np.asarray(fit_res["t"][i], dtype=np.float32),
                            job_dir / ov_name,
                        )
                        overlay_files.append(ov_name)
            on_stage_done("fit", round(time.perf_counter() - t_fit, 2))

            on_stage("texture", lvl)
            t_tex = time.perf_counter()
            tex_mode = plan["tex_mode"]
            if len(fit_res["view_names"]) == 1:
                tex_mode = "single"
            tex_info = _run_with_timeout(
                lambda: bake_texture_and_export(
                    fit_res,
                    glb_path,
                    assets_dir=assets_dir,
                    cache_dir=cache_dir,
                    seg_class_maps=seg_masks,
                    mode=tex_mode,
                    texture_size=cfg.texture_size,
                ),
                timeout_s=timeouts["texture"],
                stage_name=f"texture_{lvl}",
            )
            on_stage_done("texture", round(time.perf_counter() - t_tex, 2))

            if lvl == "L4" and fit_fn is not None:
                on_warning(
                    "profile_unused",
                    "Geometri aşaması zaman aşımına uğradığı için güvenli yedek basamak (L4) kullanıldı.",
                )
            elif lvl in ("L1", "L2") and (("right90" in all_images) or ("left90" in all_images)):
                on_warning(
                    "profile_unused",
                    "Profil fotoğrafı hizalanamadığı için yalnızca ön ve ±45° açılar kullanıldı.",
                )

            return {
                "level": lvl,
                "mode": cfg.name,
                "glb_path": str(glb_path),
                "fit_path": str(fit_npz_path),
                "overlays": overlay_files,
                "texture_info": tex_info,
            }
        except Exception as exc:
            last_error = exc
            # Fallback down the ladder automatically
            continue

    raise RuntimeError(f"Tüm basamaklar (L0–L4) başarısız oldu: {last_error}")
