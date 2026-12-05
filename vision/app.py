"""Görüntü işleme sunucusu. Yerelde ya da Colab'da aynı şekilde çalışır.

    uvicorn vision.app:app --port 8000

Fotoğraflar diske yazılmaz; istek bitince bellekten düşer.
"""
from __future__ import annotations

import hmac
import io
import json
import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageOps

from . import checks, pipeline
from .checks import check_view

TOKEN = os.environ.get("VISION_TOKEN", "")
ALLOW_NO_AUTH = os.environ.get("VISION_ALLOW_NO_AUTH") == "1"  # yalnız yerel geliştirme için
if not TOKEN and not ALLOW_NO_AUTH:
    raise RuntimeError("VISION_TOKEN ayarlı değil. Yerel denemede VISION_ALLOW_NO_AUTH=1 verin.")

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    pipeline.warmup()  # FLAME'i baştan yükle; ilk istek beklemesin
    yield


app = FastAPI(title="vision", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Timings", "X-Fallback"],
)


class BadPhoto(Exception):
    pass


@app.exception_handler(BadPhoto)
def _bad_photo(_, exc: BadPhoto):
    return JSONResponse(status_code=422, content={"warnings": [str(exc)]})


def require_token(x_token: str = Header(default="")):
    if ALLOW_NO_AUTH and not TOKEN:
        return
    if not hmac.compare_digest(x_token.encode(), TOKEN.encode()):
        raise HTTPException(status_code=401, detail="Geçersiz token")


def _load(upload: UploadFile) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(upload.file.read()))
        img = ImageOps.exif_transpose(img).convert("RGB")  # telefon döndürmesini düzelt
    except Exception:
        raise BadPhoto(f"{upload.filename} bir fotoğraf olarak açılamadı.")
    img.thumbnail((2048, 2048))
    return np.asarray(img)


@app.get("/health")
def health():
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu (torch yok)"
    return {"ok": True, "device": device}


def _check_all(images: dict) -> tuple[dict, list[str]]:
    faces, warnings = {}, []
    for view in ("front", "right", "left"):
        face, w = check_view(view, images[view])
        faces[view] = face
        warnings += w
    return faces, warnings


def _sides_swapped(faces: dict) -> bool:
    """Sağ çapraz sola, sol çapraz sağa dönük (ikisi de 45° civarında) → fotoğraflar yer değiştirmiş."""
    r, lf = faces.get("right"), faces.get("left")
    if r is None or lf is None:
        return False
    yr, yl = r.yaw * checks.RIGHT_SIGN, lf.yaw * checks.RIGHT_SIGN
    in_range = all(checks.SIDE_MIN_YAW <= abs(y) <= checks.SIDE_MAX_YAW for y in (yr, yl))
    return in_range and yr < 0 < yl


@app.post("/reconstruct", dependencies=[Depends(require_token)])
def reconstruct(
    front: UploadFile = File(...),
    right: UploadFile = File(...),
    left: UploadFile = File(...),
    right_profile: UploadFile | None = File(None),
    left_profile: UploadFile | None = File(None),
    hair: str | None = Form(None),  # "0" = saçsız model; yoksa VISION_HAIR
):
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    images = {"front": _load(front), "right": _load(right), "left": _load(left)}

    faces, warnings = _check_all(images)
    if _sides_swapped(faces):
        # "Baş sola dönük" kişinin kendi solu mu, ekranın solu mu belirsiz; ters çekilen çaprazları reddetmek
        # yerine yer değiştir (yalnız ikisi de açıkça ters ve 45° civarındaysa).
        images["right"], images["left"] = images["left"], images["right"]
        faces, warnings = _check_all(images)
        log.info("sağ ve sol çapraz fotoğraflar yer değiştirmişti, düzeltildi")
    timings["checks"] = round(time.perf_counter() - t0, 3)
    if any(f is None for f in faces.values()) or warnings:
        return JSONResponse(status_code=422, content={"warnings": warnings, "timings": timings})

    # ±90° fotoğraflarda MediaPipe yüzü bulamıyor (bkz. fit/pose.py); kontrol edilmeden hatta verilir.
    for key, upload in (("right_profile", right_profile), ("left_profile", left_profile)):
        if upload is not None:
            images[key] = _load(upload)

    hair_flag = None if hair is None else hair.strip().lower() not in ("0", "false", "no", "off")
    result = pipeline.run(images, faces, hair=hair_flag)
    for note in result.notes:
        log.info("pipeline: %s", note)
    timings.update({k: v for k, v in result.timings.items() if k != "total"})
    timings["total"] = round(time.perf_counter() - t0, 3)
    log.info("pipeline: %s, %s", result.fallback, timings)
    return Response(
        content=result.glb,
        media_type="model/gltf-binary",
        headers={"X-Timings": json.dumps(timings), "X-Fallback": result.fallback},
    )
