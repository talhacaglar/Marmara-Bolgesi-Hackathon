"""Fotoğraftan dokulu kafaya giden hat: kontrol → fit → burun → doku → GLB.

Her adımın süresi ölçülür (`X-Timings`) ve hat hiçbir adımda durmaz. Bir parça yoksa ya da hata verirse
bir alt kademeye düşülür; hangi kademenin kullanıldığı `X-Fallback`'te döner (SOZLESME.md, bölüm 3):

    full        fit + burun ince ayarı
    no_nose     fit var, burun ayarı yok ya da hata verdi / süre doldu
    mean_flame  fit yok ya da hata verdi: ortalama FLAME kafası, kameralar PnP ile
    face_mesh   FLAME hiç kurulamadı: MediaPipe yüz ağı + ön doku (vision/reconstruct.py)

Parçalar hazır oldukça kendiliğinden devreye girer; bunun için şu adlarla dışa açılmaları yeterli:

    vision.fit.fit(images, faces) -> FitResult              (Talha)
    vision.nose.refine_nose(fit, images, faces) -> (5023,3)  (Enes)
    vision.texture.bake_texture(vertices, cameras, images, uv) -> PIL.Image  (Abdulsamet)

Doku yoksa model düz ten rengiyle yazılır.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import time
import traceback
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .landmarks import FaceResult

log = logging.getLogger("vision.pipeline")

# Toplam süre bütçesi (sn). Bu süre aşılmışsa isteğe bağlı adımlar (burun) atlanır.
# Amaç rapordaki kişi başı 10 dk sınırını korumak. Burun adımı ~0,1 sn sürdüğü için hız bonusu uğruna
# atlamak bir şey kazandırmaz; eski 50 sn sınırı yavaş fit'te kişiye özgü burnu boşuna kaybettiriyordu.
DEADLINE_S = float(os.environ.get("VISION_DEADLINE_S", "300"))
POSE_VIEWS = ("front", "right", "left")


@dataclass
class PipelineResult:
    glb: bytes
    fallback: str
    timings: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)  # sunucu loguna; kullanıcıya gösterilmez


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# Fit'in çalıştığı cihaz. Ölçüm (RTX 4060 laptop, Stirling, 05.12 20:10): fit CPU'da 22 sn, GPU'da 29 sn.
# Problem küçük (5023 vertex) ve adım başına binlerce küçük işlem var; CPU'da işlem başı ek yük daha az.
FIT_DEVICE = os.environ.get("VISION_FIT_DEVICE", "cpu")
# Saç: açıkken saç kafatasına boyanır ve fit saç kabuğu ekler; kapalıyken kafatası ten rengi (saçsız model).
# İstek başına `hair` form alanıyla değiştirilebilir (app.py).
HAIR_DEFAULT = os.environ.get("VISION_HAIR", "1") != "0"


@lru_cache(maxsize=1)
def _flame():
    from .fit.flame import Flame

    return Flame(FIT_DEVICE if FIT_DEVICE != "cuda" else _device())


@lru_cache(maxsize=1)
def _uv():
    from .fit.flame import UvLayout

    return UvLayout.load()


@lru_cache(maxsize=1)
def _mean_vertices() -> np.ndarray:
    import torch

    with torch.no_grad():
        return _flame()()[0].cpu().numpy().astype(np.float32)


def warmup() -> None:
    """FLAME, UV ve ortalama kafayı belleğe alır; ilk isteğin süresi düşsün diye sunucu açılırken çağrılır."""
    try:
        _mean_vertices()
        _uv()
        raster = _optional(".texture", "raster")
        if raster is not None:
            raster(_uv())  # UV rasterizasyonu sabit; bir kez hesaplanır
        # Fit'in silüet aşamasındaki A^k matrisleri (topoloji sabit): ilk istek beklemesin
        power = _optional(".fit.landmark_fit", "_averaging_power")
        if power is not None:
            from .fit import landmark_fit as lf

            fl = _flame()
            for k in (getattr(lf, "DIFFUSE_K", None), getattr(lf, "HAIR_DIFFUSE_K", None)):
                if k:
                    power(fl.faces.astype(np.int64), len(fl.v_template), fl.v_template.device, k)
    except Exception:
        log.warning("FLAME yüklenemedi, hat face_mesh kademesinde çalışacak:\n%s", traceback.format_exc())


def _optional(module: str, name: str):
    """Henüz yazılmamış parçalar için: modül ya da fonksiyon yoksa None."""
    try:
        fn = getattr(importlib.import_module(module, __package__), name, None)
    except ImportError:
        return None
    return fn if callable(fn) else None


def _mean_fit(images: dict[str, np.ndarray], faces: dict[str, FaceResult], notes: list[str]):
    """Ortalama FLAME kafası + her fotoğraf için PnP kamerası (fit gelene kadar)."""
    from .fit.pose import LandmarkEmbedding, estimate_pose, mediapipe_pixels
    from .fit.result import FitResult

    v = _mean_vertices()
    tri = _flame().faces
    emb = LandmarkEmbedding.load()
    X, n = emb.points(v, tri), emb.normals(v, tri)
    cameras = {}
    for view in POSE_VIEWS:
        face = faces.get(view)
        if face is None or view not in images:
            continue
        h, w = images[view].shape[:2]
        try:
            pose = estimate_pose(mediapipe_pixels(face.points, (w, h), emb), X, n, (w, h))
            cameras[view] = pose.camera
            notes.append(f"pose {view}: yaw {pose.yaw_deg:.0f}°, hata {pose.rms_px:.1f} px")
        except Exception as e:  # kamera yoksa o fotoğraf dokuya katılmaz
            notes.append(f"pose {view} bulunamadı: {e}")
    return FitResult(v, tri, cameras, np.zeros(0, np.float32), 1.0)


def run(images: dict[str, np.ndarray], faces: dict[str, FaceResult], hair: bool | None = None) -> PipelineResult:
    """images/faces kontrol edilmiş olmalı (vision/checks.py). Her zaman bir GLB döner."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    notes: list[str] = []

    def lap(name: str, t0: float) -> None:
        timings[name] = round(time.perf_counter() - t0, 3)

    # 1. Geometri: fit → yoksa ortalama kafa → o da yoksa yüz ağı
    t0 = time.perf_counter()
    fallback = "no_nose"
    fit_result = None
    fit_fn = _optional(".fit", "fit")
    if fit_fn is not None:
        try:
            kwargs = {}
            if "hair" in inspect.signature(fit_fn).parameters:
                kwargs["hair"] = HAIR_DEFAULT if hair is None else hair
            if "flame" in inspect.signature(fit_fn).parameters:
                kwargs["flame"] = _flame()  # FLAME'i her istekte yeniden yükleme
            fit_result = fit_fn(images, faces, **kwargs)
        except Exception:
            notes.append("fit hata verdi:\n" + traceback.format_exc())
    if fit_result is None:
        fallback = "mean_flame"
        try:
            fit_result = _mean_fit(images, faces, notes)
        except Exception:
            notes.append("ortalama FLAME kurulamadı:\n" + traceback.format_exc())
    lap("fit", t0)

    if fit_result is None:
        from .reconstruct import build_head

        t0 = time.perf_counter()
        glb = build_head(images, faces)
        lap("glb", t0)
        timings["total"] = round(time.perf_counter() - t_start, 3)
        return PipelineResult(glb, "face_mesh", timings, notes)

    vertices = fit_result.vertices

    # 2. Burun ince ayarı (yalnız gerçek fit varsa; ortalama kafada anlamı yok)
    t0 = time.perf_counter()
    # refine_nose hata olunca sessizce orijinali döner; durumunu bilmek için _with_status tercih edilir.
    refine_status = _optional(".nose", "refine_nose_with_status")
    refine = _optional(".nose", "refine_nose")
    if fallback == "no_nose" and (refine_status or refine) is not None:
        if time.perf_counter() - t_start > DEADLINE_S:
            notes.append("süre doldu, burun ayarı atlandı")
        else:
            try:
                if refine_status is not None:
                    new_vertices, ok = refine_status(fit_result, images, faces)
                else:
                    new_vertices, ok = refine(fit_result, images, faces), True
                if ok:
                    vertices = np.asarray(new_vertices, np.float32)
                    fallback = "full"
                else:
                    notes.append("burun ayarı uygulanmadı (refine_nose_with_status ok=False)")
            except Exception:
                notes.append("burun ayarı hata verdi:\n" + traceback.format_exc())
    lap("nose", t0)

    # 3. Doku
    t0 = time.perf_counter()
    texture = None
    bake = _optional(".texture", "bake_texture")
    if bake is not None and fit_result.cameras:
        try:
            bkw = {"hair": HAIR_DEFAULT if hair is None else hair} if "hair" in inspect.signature(bake).parameters else {}
            texture = bake(vertices, fit_result.cameras, images, _uv(), **bkw)
        except Exception:
            notes.append("doku hata verdi, düz ten rengi kullanıldı:\n" + traceback.format_exc())
    elif bake is None:
        notes.append("doku modülü yok, düz ten rengi kullanıldı")
    lap("texture", t0)

    # 4. GLB
    from .fit.flame import to_glb

    t0 = time.perf_counter()
    glb = to_glb(vertices, texture, _uv())
    lap("glb", t0)

    timings["total"] = round(time.perf_counter() - t_start, 3)
    return PipelineResult(glb, fallback, timings, notes)
