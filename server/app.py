"""S16 Local FastAPI backend conforming to SOZLESME.md §4."""

from __future__ import annotations

import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from texture.uv_geometry import load_uv_layout

from .checks import FaceInspector, inspect_and_assign_inputs
from .ladder import run_reconstruction_ladder
from .media import (
    HEIF_AVAILABLE,
    decode_and_normalize_image,
    extract_video_frames,
    is_image_filename,
    is_video_filename,
)
from .mode import resolve_pipeline_mode
from .warmup import warmup_local_runtime

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = Path(os.environ.get("ASSETS_DIR", str(REPO_ROOT / "assets")))
JOBS_DIR = Path(os.environ.get("JOBS_DIR", str(REPO_ROOT / "jobs")))
WEB_DIR = Path(os.environ.get("WEB_DIR", str(REPO_ROOT / "web")))
CACHE_DIR = JOBS_DIR / "_cache"

INSPECTOR = FaceInspector(ASSETS_DIR)
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
WARMUP_REPORT: dict[str, Any] = {}


def _set_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(updates)


def _append_stage(job_id: str, name: str, seconds: float) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job["stages"].append({"name": name, "seconds": round(float(seconds), 2)})


def _append_warning(job_id: str, code: str, message: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        for existing in job["warnings"]:
            if existing["code"] == code and existing["message"] == message:
                return
        job["warnings"].append({"code": code, "message": message})


def _process_job(
    job_id: str,
    job_dir: Path,
    labeled_raw: dict[str, tuple[str, bytes]],
    multi_raw: list[tuple[str, str | None, bytes]],
    video_raw: tuple[str, bytes] | None,
) -> None:
    t_job_start = time.perf_counter()
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Preprocess: EXIF transpose + HEIC decode
        _set_job(job_id, stage="preprocess")
        t_pre = time.perf_counter()

        labeled_images: dict[str, dict[str, Any]] = {}
        unlabeled_images: list[dict[str, Any]] = []
        chosen_video: Path | None = None

        for slot, (fname, data) in labeled_raw.items():
            info = decode_and_normalize_image(data, inputs_dir / f"{slot}.jpg", filename=fname)
            labeled_images[slot] = info

        for idx, (fname, ctype, data) in enumerate(multi_raw):
            if is_video_filename(fname, ctype):
                if chosen_video is None:
                    ext = Path(fname).suffix or ".mp4"
                    vpath = inputs_dir / f"upload_video{ext}"
                    vpath.write_bytes(data)
                    chosen_video = vpath
            elif is_image_filename(fname, ctype):
                info = decode_and_normalize_image(data, inputs_dir / f"multi_{idx:02d}.jpg", filename=fname)
                unlabeled_images.append(info)

        if video_raw is not None and chosen_video is None:
            vname, vdata = video_raw
            ext = Path(vname).suffix or ".mp4"
            vpath = inputs_dir / f"upload_video{ext}"
            vpath.write_bytes(vdata)
            chosen_video = vpath

        _append_stage(job_id, "preprocess", time.perf_counter() - t_pre)

        # 2. Input checks: MediaPipe landmarks, yaw auto-slot, L/R swap, blur, lighting, glasses
        _set_job(job_id, stage="checks")
        t_chk = time.perf_counter()
        check_res = inspect_and_assign_inputs(
            INSPECTOR,
            labeled_images=labeled_images if labeled_images else None,
            unlabeled_images=unlabeled_images if unlabeled_images else None,
        )
        for w in check_res["warnings"]:
            _append_warning(job_id, w["code"], w["message"])
        _append_stage(job_id, "checks", time.perf_counter() - t_chk)

        if check_res["blocking"]:
            _set_job(
                job_id,
                status="error",
                stage="checks",
                elapsed_s=round(time.perf_counter() - t_job_start, 2),
                error=" ".join(w["message"] for w in check_res["warnings"]),
            )
            return

        # 3. Optional video frame extraction (S8 input prep, governed by S18 mode)
        cfg = resolve_pipeline_mode()
        video_frames: list[dict[str, Any]] = []
        if chosen_video is not None and cfg.use_video:
            _set_job(job_id, stage="video")
            t_vid = time.perf_counter()
            video_frames = extract_video_frames(
                chosen_video,
                job_dir / "video_frames",
                inspector=INSPECTOR,
                max_candidates=cfg.max_video_candidates,
                max_selected=cfg.max_video_selected,
            )
            _append_stage(job_id, "video", time.perf_counter() - t_vid)

        # 4. Run L0-L4 reconstruction + texture ladder
        def on_stage(stage_name: str, level: str | None) -> None:
            upd: dict[str, Any] = {"stage": stage_name}
            if level is not None:
                upd["level"] = level
            _set_job(job_id, **upd)

        ladder_res = run_reconstruction_ladder(
            job_dir=job_dir,
            assets_dir=ASSETS_DIR,
            cache_dir=CACHE_DIR,
            assigned=check_res["assigned"],
            seg_masks=check_res["seg_masks"],
            video_frames=video_frames,
            on_stage=on_stage,
            on_stage_done=lambda name, secs: _append_stage(job_id, name, secs),
            on_warning=lambda code, msg: _append_warning(job_id, code, msg),
            mode=cfg,
        )

        overlays_urls = [f"/api/jobs/{job_id}/overlay/{name}" for name in ladder_res["overlays"]]
        video_urls = [f"/api/jobs/{job_id}/video_frames/{vf['filename']}" for vf in video_frames]

        _set_job(
            job_id,
            status="done",
            stage="done",
            level=ladder_res["level"],
            elapsed_s=round(time.perf_counter() - t_job_start, 2),
            glb_url=f"/api/jobs/{job_id}/model.glb",
            fit_url=f"/api/jobs/{job_id}/fit.npz",
            overlays=overlays_urls,
            video_frames=video_urls,
        )
    except Exception as exc:
        _set_job(
            job_id,
            status="error",
            elapsed_s=round(time.perf_counter() - t_job_start, 2),
            error=str(exc),
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    # Warm up CUDA lazy kernels, MediaPipe, FLAME & UV LUT so measured job latency has zero cold-start
    cfg = resolve_pipeline_mode()
    try:
        WARMUP_REPORT.clear()
        WARMUP_REPORT.update(
            warmup_local_runtime(
                assets_dir=ASSETS_DIR,
                cache_dir=CACHE_DIR,
                web_dir=WEB_DIR,
                inspector=INSPECTOR,
                texture_size=cfg.texture_size,
            )
        )
    except Exception:
        pass
    yield


app = FastAPI(title="3D Burun Simülasyonu API", version="1.0.0", lifespan=lifespan)


@app.get("/api/health")
def health() -> dict[str, Any]:
    cfg = resolve_pipeline_mode()
    cuda_ok = False
    gpu_name = None
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    tools_path = WEB_DIR / "tools.json"
    return {
        "ok": True,
        "mode": cfg.name,
        "mode_label": cfg.label,
        "warmed": bool(WARMUP_REPORT),
        "warmup": WARMUP_REPORT,
        "tools_json_present": tools_path.exists(),
        "heif_available": HEIF_AVAILABLE,
        "cuda_available": cuda_ok,
        "gpu": gpu_name,
        "assets_present": {
            name: (ASSETS_DIR / name).exists()
            for name in (
                "flame2023_Open.pkl",
                "FLAME_masks.pkl",
                "mediapipe_landmark_embedding.npz",
                "face_landmarker.task",
                "selfie_multiclass_256x256.tflite",
                "flame_uv.npz",
            )
        },
    }


@app.post("/api/jobs")
async def create_job(
    request: Request,
    front: UploadFile | None = File(default=None),
    right45: UploadFile | None = File(default=None),
    left45: UploadFile | None = File(default=None),
    right90: UploadFile | None = File(default=None),
    left90: UploadFile | None = File(default=None),
    video: UploadFile | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
) -> JSONResponse:
    labeled_raw: dict[str, tuple[str, bytes]] = {}
    for slot_name, uf in (
        ("front", front),
        ("right45", right45),
        ("left45", left45),
        ("right90", right90),
        ("left90", left90),
    ):
        if uf is not None and uf.filename:
            data = await uf.read()
            if data:
                labeled_raw[slot_name] = (uf.filename, data)

    video_raw: tuple[str, bytes] | None = None
    if video is not None and video.filename:
        vdata = await video.read()
        if vdata:
            video_raw = (video.filename, vdata)

    multi_raw: list[tuple[str, str | None, bytes]] = []
    if files:
        for uf in files:
            if uf is not None and uf.filename:
                data = await uf.read()
                if data:
                    multi_raw.append((uf.filename, uf.content_type, data))

    if not labeled_raw and not multi_raw:
        raise HTTPException(status_code=400, detail="En az bir yüz fotoğrafı yükleyin.")

    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "mode": resolve_pipeline_mode().name,
            "status": "running",
            "stage": "upload",
            "stages": [],
            "elapsed_s": 0.0,
            "level": "L0",
            "warnings": [],
            "glb_url": None,
            "fit_url": None,
            "overlays": [],
            "video_frames": [],
            "error": None,
            "_started_at": time.perf_counter(),
        }

    worker = threading.Thread(
        target=_process_job,
        args=(job_id, job_dir, labeled_raw, multi_raw, video_raw),
        daemon=True,
    )
    worker.start()
    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="İş bulunamadı.")
        elapsed = (
            round(time.perf_counter() - job["_started_at"], 2)
            if job["status"] == "running"
            else job["elapsed_s"]
        )
        return {
            "status": job["status"],
            "mode": job.get("mode", resolve_pipeline_mode().name),
            "stage": job["stage"],
            "stages": list(job["stages"]),
            "elapsed_s": elapsed,
            "level": job["level"],
            "warnings": list(job["warnings"]),
            "glb_url": job["glb_url"],
            "fit_url": job["fit_url"],
            "overlays": list(job["overlays"]),
            "video_frames": list(job["video_frames"]),
            **({"error": job["error"]} if job.get("error") else {}),
        }


def _safe_job_file(job_id: str, *rel_parts: str) -> Path:
    base = (JOBS_DIR / job_id).resolve()
    target = base.joinpath(*rel_parts).resolve()
    if not str(target).startswith(str(base)) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Dosya bulunamadı.")
    return target


@app.get("/api/jobs/{job_id}/model.glb")
def get_job_glb(job_id: str) -> FileResponse:
    path = _safe_job_file(job_id, "model.glb")
    return FileResponse(path, media_type="model/gltf-binary", filename="model.glb")


@app.get("/api/jobs/{job_id}/fit.npz")
def get_job_fit(job_id: str) -> FileResponse:
    path = _safe_job_file(job_id, "fit.npz")
    return FileResponse(path, media_type="application/octet-stream", filename="fit.npz")


@app.get("/api/jobs/{job_id}/overlay/{filename}")
def get_job_overlay(job_id: str, filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
    path = _safe_job_file(job_id, filename)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}/video_frames/{filename}")
def get_job_video_frame(job_id: str, filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
    path = _safe_job_file(job_id, "video_frames", filename)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/tools.json")
def get_tools_json() -> FileResponse:
    tools_path = WEB_DIR / "tools.json"
    if not tools_path.exists():
        raise HTTPException(status_code=404, detail="tools.json henüz oluşturulmadı.")
    return FileResponse(tools_path, media_type="application/json")


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
