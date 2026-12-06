"""MediaPipe input checks: face-crop blur, yaw auto-slot & L/R swap, lighting, glasses, Turkish warnings."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False

# MediaPipe 478 landmark indices for eye region & cheeks
_LEFT_EYE_RING = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
_RIGHT_EYE_RING = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
_LEFT_CHEEK_PTS = [118, 117, 123, 147, 187, 205, 50]
_RIGHT_CHEEK_PTS = [347, 346, 352, 376, 411, 425, 280]

# Thresholds calibrated for 512 px normalized face crop (calisma_ortami_hiz_lisans.md)
BLUR_LAPLACIAN_THRESHOLD = 35.0
MIN_FACE_WIDTH_RATIO = 0.22
FRONT_MAX_YAW_DEG = 16.0
MAX_PITCH_ROLL_DEG = 20.0
GLASSES_ACCESSORY_RATIO = 0.14
LIGHTING_CHEEK_L_DIFF = 22.0


def _euler_from_transform_matrix(mat4: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw_deg, pitch_deg, roll_deg) from MediaPipe 4x4 facial transform matrix."""
    R = np.asarray(mat4[:3, :3], dtype=np.float64)
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


class FaceInspector:
    """Thread-safe wrapper around MediaPipe FaceLandmarker and Selfie Multiclass Segmenter."""

    def __init__(self, assets_dir: str | Path = "assets"):
        self.assets_dir = Path(assets_dir)
        self._lock = threading.Lock()
        self._landmarker = None
        self._segmenter = None
        self._initialized = False

    def warmup(self) -> dict[str, bool]:
        """Preload MediaPipe models so the first user job has zero cold-start latency."""
        with self._lock:
            if not self._initialized:
                self._init_models_locked()
            status = {
                "mediapipe": MEDIAPIPE_AVAILABLE,
                "landmarker": self._landmarker is not None,
                "segmenter": self._segmenter is not None,
            }
            if self._landmarker is not None:
                dummy = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.zeros((128, 128, 3), dtype=np.uint8),
                )
                self._landmarker.detect(dummy)
            if self._segmenter is not None:
                dummy = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.zeros((128, 128, 3), dtype=np.uint8),
                )
                self._segmenter.segment(dummy)
            return status

    def _init_models_locked(self) -> None:
        self._initialized = True
        if not MEDIAPIPE_AVAILABLE:
            return

        lm_path = self.assets_dir / "face_landmarker.task"
        if lm_path.exists():
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(lm_path)),
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

        seg_path = self.assets_dir / "selfie_multiclass_256x256.tflite"
        if seg_path.exists():
            sopts = mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(seg_path)),
                output_category_mask=True,
            )
            self._segmenter = mp_vision.ImageSegmenter.create_from_options(sopts)

    def detect_landmarks(self, rgb: np.ndarray) -> dict[str, Any] | None:
        """Run MediaPipe FaceLandmarker on an RGB uint8 image."""
        with self._lock:
            if not self._initialized:
                self._init_models_locked()
            if self._landmarker is None:
                return None
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._landmarker.detect(mp_img)

        if not res.face_landmarks:
            return None

        h, w = rgb.shape[:2]
        lms = res.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)

        x0 = max(0, int(np.floor(pts[:, 0].min())))
        y0 = max(0, int(np.floor(pts[:, 1].min())))
        x1 = min(w, int(np.ceil(pts[:, 0].max())))
        y1 = min(h, int(np.ceil(pts[:, 1].max())))

        yaw, pitch, roll = 0.0, 0.0, 0.0
        if res.facial_transformation_matrixes:
            mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            yaw, pitch, roll = _euler_from_transform_matrix(mat)
        else:
            # Fallback geometric yaw estimate from nose tip (1) vs ear/cheek edges (234, 454)
            lx = float(pts[234, 0])
            rx = float(pts[454, 0])
            nx = float(pts[1, 0])
            span = max(abs(rx - lx), 1.0)
            mid = 0.5 * (lx + rx)
            yaw = float(np.clip(((nx - mid) / (0.5 * span)) * 60.0, -75.0, 75.0))

        return {
            "landmarks_px": pts,
            "bbox_px": (x0, y0, x1, y1),
            "face_width_ratio": (x1 - x0) / float(max(w, 1)),
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "roll_deg": roll,
        }

    def segment_multiclass(self, rgb: np.ndarray) -> np.ndarray | None:
        """Run selfie_multiclass segmenter (0=bg, 1=hair, 2=body_skin, 3=face_skin, 4=clothes, 5=others)."""
        with self._lock:
            if not self._initialized:
                self._init_models_locked()
            if self._segmenter is None:
                return None
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = self._segmenter.segment(mp_img)

        if res.category_mask is None:
            return None
        return np.squeeze(res.category_mask.numpy_view()).astype(np.uint8).copy()


def _estimate_profile_facing_side(seg_mask: np.ndarray | None) -> str:
    """Distinguish right90 vs left90 when MediaPipe finds 0 faces using face-skin centroid vs hair/head."""
    if seg_mask is None:
        return "right90"
    face = seg_mask == 3
    head = (seg_mask == 1) | face
    if face.sum() < 50 or head.sum() < 100:
        return "right90"
    _, fx = np.nonzero(face)
    _, hx = np.nonzero(head)
    # If face skin is to the right of head centroid, person faces viewer's right -> person's right profile
    return "right90" if float(fx.mean()) >= float(hx.mean()) else "left90"


def _measure_crop_blur(rgb: np.ndarray, bbox_px: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = bbox_px
    crop = rgb[y0:y1, x0:x1]
    if crop.size < 400:
        return 0.0
    crop_512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop_512, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _check_glasses(rgb: np.ndarray, pts: np.ndarray, seg_mask: np.ndarray | None) -> bool:
    if seg_mask is None or len(pts) < 468:
        return False
    h, w = rgb.shape[:2]
    s = seg_mask if seg_mask.shape[:2] == (h, w) else cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    eye_mask = np.zeros((h, w), dtype=np.uint8)
    for ring in (_LEFT_EYE_RING, _RIGHT_EYE_RING):
        poly = np.rint(pts[ring, :2]).astype(np.int32)
        cv2.fillConvexPoly(eye_mask, poly, 1)
    # Dilate slightly to cover eyeglass rims around eyes
    k = max(5, int(round(w * 0.015)))
    eye_mask = cv2.dilate(eye_mask, np.ones((k, k), np.uint8))
    area = int(eye_mask.sum())
    if area < 50:
        return False
    accessory_px = int(((s == 5) & (eye_mask > 0)).sum())
    return (accessory_px / float(area)) > GLASSES_ACCESSORY_RATIO


def _check_uneven_lighting(rgb: np.ndarray, pts: np.ndarray) -> bool:
    if len(pts) < 468:
        return False
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)

    def region_mean(idxs: list[int]) -> float | None:
        m = np.zeros((h, w), dtype=np.uint8)
        poly = np.rint(pts[idxs, :2]).astype(np.int32)
        cv2.fillConvexPoly(m, poly, 1)
        vals = l_ch[m > 0]
        return float(vals.mean()) if vals.size > 30 else None

    l_left = region_mean(_LEFT_CHEEK_PTS)
    l_right = region_mean(_RIGHT_CHEEK_PTS)
    if l_left is None or l_right is None:
        return False
    return abs(l_left - l_right) > LIGHTING_CHEEK_L_DIFF


def inspect_and_assign_inputs(
    inspector: FaceInspector,
    *,
    labeled_images: dict[str, dict[str, Any]] | None = None,
    unlabeled_images: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run MediaPipe checks, auto-assign slots by yaw, auto-swap L/R obliques, emit Turkish warnings."""
    warnings: list[dict[str, str]] = []
    warn_seen: set[tuple[str, str]] = set()

    def add_warn(code: str, message: str) -> None:
        key = (code, message)
        if key not in warn_seen:
            warn_seen.add(key)
            warnings.append({"code": code, "message": message})

    def analyze_item(item: dict[str, Any]) -> dict[str, Any]:
        bgr = cv2.imread(item["path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = inspector.detect_landmarks(rgb)
        seg = inspector.segment_multiclass(rgb)
        return {**item, "rgb": rgb, "det": det, "seg": seg}

    assigned: dict[str, dict[str, Any]] = {}

    if unlabeled_images:
        analyzed = [analyze_item(it) for it in unlabeled_images]
        detected = [a for a in analyzed if a["det"] is not None]
        undetected = [a for a in analyzed if a["det"] is None]

        if detected:
            # Front = closest to yaw 0
            detected.sort(key=lambda a: abs(a["det"]["yaw_deg"]))
            assigned["front"] = detected[0]
            rest = detected[1:]

            # Separate positive and negative yaw for oblique slots
            # Calibrated on kisiA/kisiD against FLAME (+x = person's left):
            # yaw_deg > 0 -> person's right side faces camera (right45/right90, cam_x < 0)
            # yaw_deg < 0 -> person's left side faces camera (left45/left90, cam_x > 0)
            pos = [a for a in rest if a["det"]["yaw_deg"] > 0]
            neg = [a for a in rest if a["det"]["yaw_deg"] <= 0]
            pos.sort(key=lambda a: abs(abs(a["det"]["yaw_deg"]) - 40.0))
            neg.sort(key=lambda a: abs(abs(a["det"]["yaw_deg"]) - 40.0))

            if pos:
                assigned["right45"] = pos[0]
                for extra in pos[1:]:
                    if "right90" not in assigned:
                        assigned["right90"] = extra
            if neg:
                assigned["left45"] = neg[0]
                for extra in neg[1:]:
                    if "left90" not in assigned:
                        assigned["left90"] = extra

        # Remaining undetected images are likely ±90 profiles
        for prof in undetected:
            side = _estimate_profile_facing_side(prof["seg"])
            if side not in assigned:
                assigned[side] = prof
            else:
                other = "left90" if side == "right90" else "right90"
                if other not in assigned:
                    assigned[other] = prof
    else:
        for slot, item in (labeled_images or {}).items():
            assigned[slot] = analyze_item(item)

        # Auto-swap left45 and right45 if yaw signs are clearly reversed
        if "right45" in assigned and "left45" in assigned:
            r_det = assigned["right45"]["det"]
            l_det = assigned["left45"]["det"]
            if r_det is not None and l_det is not None:
                ry = r_det["yaw_deg"]
                ly = l_det["yaw_deg"]
                # Calibrated on kisiA/kisiD: right45 has yaw_deg > 0, left45 has yaw_deg < 0
                if ry < -12.0 and ly > 12.0:
                    assigned["right45"], assigned["left45"] = assigned["left45"], assigned["right45"]
                    add_warn(
                        "pose",
                        "Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyordu; otomatik olarak düzelttik.",
                    )

    # Blocking checks (SOZLESME.md §4: ONLY front_missing and face_not_found_front block!)
    if "front" not in assigned:
        add_warn("front_missing", "Ön fotoğraf eksik. Yüzün tam karşıdan çekildiği bir fotoğraf ekleyin.")
        return {
            "blocking": True,
            "assigned": {},
            "seg_masks": {},
            "detections": {},
            "warnings": warnings,
        }

    front_det = assigned["front"]["det"]
    if front_det is None:
        add_warn(
            "face_not_found_front",
            "Ön fotoğrafta yüz bulunamadı. Aydınlık ve düz karşıdan çekilmiş bir fotoğraf yükleyin.",
        )
        return {
            "blocking": True,
            "assigned": assigned,
            "seg_masks": {k: v["seg"] for k, v in assigned.items() if v["seg"] is not None},
            "detections": {},
            "warnings": warnings,
        }

    # Non-blocking quality checks on detected photos (never fail ±90 profiles for 0 MP faces)
    slot_labels = {
        "front": "Ön fotoğraf",
        "right45": "Sağ çapraz fotoğraf",
        "left45": "Sol çapraz fotoğraf",
    }

    for slot, label in slot_labels.items():
        if slot not in assigned:
            continue
        item = assigned[slot]
        det = item["det"]
        if det is None:
            add_warn(
                "pose",
                f"{label} içinde yüz noktaları net bulunamadı; mevcut diğer açılarla devam ediliyor.",
            )
            continue

        blur_val = _measure_crop_blur(item["rgb"], det["bbox_px"])
        if blur_val < BLUR_LAPLACIAN_THRESHOLD:
            add_warn(
                "blur",
                f"{label} biraz bulanık görünüyor. Telefonu sabit tutup yeniden çekmeniz kaliteyi artırır.",
            )

        if det["face_width_ratio"] < MIN_FACE_WIDTH_RATIO:
            add_warn(
                "face_small",
                f"{label} içinde yüz kadrajda küçük görünüyor; biraz daha yakından çekmek ayrıntıyı artırır.",
            )

        if slot == "front":
            if abs(det["yaw_deg"]) > FRONT_MAX_YAW_DEG:
                add_warn(
                    "pose",
                    "Ön fotoğrafta baş hafif yana dönük görünüyor; yine de model oluşturulabilir.",
                )
            if abs(det["pitch_deg"]) > MAX_PITCH_ROLL_DEG or abs(det["roll_deg"]) > MAX_PITCH_ROLL_DEG:
                add_warn(
                    "pose",
                    "Ön fotoğrafta baş öne/arkaya veya yana eğik görünüyor.",
                )
            if _check_glasses(item["rgb"], det["landmarks_px"], item["seg"]):
                add_warn(
                    "glasses",
                    "Gözlük algılandı. Gözlüksüz bir fotoğraf burun kökü ve göz çevresinde daha temiz sonuç verir.",
                )
            if _check_uneven_lighting(item["rgb"], det["landmarks_px"]):
                add_warn(
                    "lighting",
                    "Yüzün bir tarafı diğerinden belirgin şekilde daha karanlık; dengeli ışık doku kalitesini artırır.",
                )

    seg_masks = {k: v["seg"] for k, v in assigned.items() if v["seg"] is not None}
    detections = {k: v["det"] for k, v in assigned.items() if v["det"] is not None}

    return {
        "blocking": False,
        "assigned": assigned,
        "seg_masks": seg_masks,
        "detections": detections,
        "warnings": warnings,
    }
