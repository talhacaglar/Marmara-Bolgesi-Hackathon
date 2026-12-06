"""FLAME 2023 Open model, masks, and MediaPipe landmark embedding loader."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets"

# Verified against flame2023_Open.pkl + FLAME_masks.pkl + MediaPipe FaceLandmarker:
#   FLAME +x = person's left (viewer's right), +y = up, +z = forward (face direction)
#   Person's right eye (x < 0, image left): MP 468 (center), 469 (+x), 470 (+y), 471 (-x), 472 (-y)
#   Person's left  eye (x > 0, image right): MP 473 (center), 474 (+x), 475 (+y), 476 (-x), 477 (-y)
# Pupil center vertex IDs on FLAME eyeballs (verified r=6.02mm limbus ring: 4544/4512/4480/4576 & 3998/3966/3934/4030):
IRIS_CENTER_MP_INDICES = np.array([468, 473], dtype=np.int64)
IRIS_CENTER_FLAME_VERTS = np.array([4597, 4051], dtype=np.int64)  # [right_eye(x<0), left_eye(x>0)]

# MediaPipe nose landmarks in the 105-point embedding:
#   Midline: 168 (nasion), 6, 197, 195, 5, 4 (pronasale), 2 (subnasale)
#   Right ala (x < 0): 129, 98, 97
#   Left  ala (x > 0): 326, 327, 358
NOSE_MIDLINE_MP_IDS = {168, 6, 197, 195, 5, 4, 2}
NOSE_RIGHT_MP_IDS = {129, 98, 97}
NOSE_LEFT_MP_IDS = {326, 327, 358}
EYE_CORNER_MP_IDS = {33, 133, 362, 263}

# FLAME nose midline chain from nasion to subnasale (verified on flame2023_Open.pkl)
NOSE_MIDLINE_CHAIN_VERTS = np.array(
    [3560, 3516, 3518, 3561, 3548, 3521, 3501, 3508, 3526, 3564,
     3563, 3668, 3534, 3571, 3573, 3527, 3575, 3552, 3551],
    dtype=np.int64,
)
NASION_VERT_ID = 3560
PRONASALE_VERT_ID = 3564
SUBNASALE_VERT_ID = 3551


def _load_pickle_quiet(path: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with open(path, "rb") as f:
            return pickle.load(f, encoding="latin1")


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit per-vertex normals for a triangle mesh (N, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-12)


def compute_face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute unit per-face normals for a triangle mesh (F, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    return fn / np.maximum(norms, 1e-12)


def compute_submental_weight(
    v_template: np.ndarray, vertex_normals: np.ndarray, masks: dict[str, np.ndarray]
) -> np.ndarray:
    """Per-vertex weight (0..1) of the under-chin surface (gıdı) that FLAME files under `neck`.

    FLAME's `face` mask stops exactly at the chin tip (vertex 3414); the whole downward-facing
    surface under the jaw down to the cervicomental angle sits in `neck`. Treating it as neck lets
    it slide with the throat and splits the chin off. 1.0 = under-jaw (normal points down),
    fading to 0.0 where the surface turns into the throat (normal y ≈ -0.35).
    """
    n = len(v_template)
    neck = np.zeros(n, dtype=bool)
    if "neck" in masks:
        neck[masks["neck"]] = True
    under_jaw = neck & (v_template[:, 1] > -0.125) & (v_template[:, 2] > -0.025)
    w = np.clip((-vertex_normals[:, 1] - 0.35) / 0.30, 0.0, 1.0)
    return np.where(under_jaw, w, 0.0).astype(np.float32)


class FlameModel:
    """Lightweight FLAME 2023 Open wrapper with precomputed MediaPipe landmark basis."""

    def __init__(self, assets_dir: Optional[Path | str] = None):
        self.assets_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        flame_path = self.assets_dir / "flame2023_Open.pkl"
        masks_path = self.assets_dir / "FLAME_masks.pkl"
        emb_path = self.assets_dir / "mediapipe_landmark_embedding.npz"

        raw = _load_pickle_quiet(flame_path)
        self.v_template: np.ndarray = np.asarray(raw["v_template"], dtype=np.float32)  # (5023, 3)
        self.faces: np.ndarray = np.asarray(raw["f"], dtype=np.int32)  # (9976, 3)
        shapedirs = np.asarray(raw["shapedirs"], dtype=np.float32)  # (5023, 3, 400)
        self.shape_dirs: np.ndarray = shapedirs[:, :, :300].copy()
        self.expr_dirs: np.ndarray = shapedirs[:, :, 300:400].copy()

        self.num_verts: int = int(self.v_template.shape[0])
        self.num_faces: int = int(self.faces.shape[0])
        self.num_shape: int = int(self.shape_dirs.shape[2])
        self.num_expr: int = int(self.expr_dirs.shape[2])

        raw_masks = _load_pickle_quiet(masks_path)
        self.masks: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int64) for k, v in raw_masks.items()
        }

        emb = np.load(emb_path, allow_pickle=True)
        self.emb_face_idx: np.ndarray = emb["lmk_face_idx"].astype(np.int64)  # (105,)
        self.emb_b_coords: np.ndarray = emb["lmk_b_coords"].astype(np.float32)  # (105, 3)
        self.emb_mp_indices: np.ndarray = emb["landmark_indices"].astype(np.int64)  # (105,)

        # Build combined 107-landmark linear basis: 105 barycentric + 2 iris centers (MP 468, 473)
        self.mp_indices: np.ndarray = np.concatenate([self.emb_mp_indices, IRIS_CENTER_MP_INDICES])
        self.num_landmarks: int = int(self.mp_indices.shape[0])

        f_verts = self.faces[self.emb_face_idx]  # (105, 3)
        w = self.emb_b_coords  # (105, 3)

        lmk_tmpl_105 = np.einsum("ni,nij->nj", w, self.v_template[f_verts])
        lmk_sd_105 = np.einsum("ni,nijk->njk", w, self.shape_dirs[f_verts])
        lmk_ed_105 = np.einsum("ni,nijk->njk", w, self.expr_dirs[f_verts])

        self.lmk_template: np.ndarray = np.concatenate(
            [lmk_tmpl_105, self.v_template[IRIS_CENTER_FLAME_VERTS]], axis=0
        ).astype(np.float32)
        self.lmk_shape_dirs: np.ndarray = np.concatenate(
            [lmk_sd_105, self.shape_dirs[IRIS_CENTER_FLAME_VERTS]], axis=0
        ).astype(np.float32)
        self.lmk_expr_dirs: np.ndarray = np.concatenate(
            [lmk_ed_105, self.expr_dirs[IRIS_CENTER_FLAME_VERTS]], axis=0
        ).astype(np.float32)

        # Region boolean masks over the 107 landmarks
        n105 = len(self.emb_mp_indices)
        self.is_brow = np.zeros(self.num_landmarks, dtype=bool)
        self.is_brow[:20] = True
        self.is_eye = np.zeros(self.num_landmarks, dtype=bool)
        self.is_eye[20:52] = True
        self.is_nose = np.zeros(self.num_landmarks, dtype=bool)
        self.is_nose[52:65] = True
        self.is_mouth = np.zeros(self.num_landmarks, dtype=bool)
        self.is_mouth[65:n105] = True
        self.is_iris = np.zeros(self.num_landmarks, dtype=bool)
        self.is_iris[n105:] = True

        self.is_nose_midline = np.array(
            [int(m) in NOSE_MIDLINE_MP_IDS for m in self.mp_indices], dtype=bool
        )
        self.is_eye_corner = np.array(
            [int(m) in EYE_CORNER_MP_IDS for m in self.mp_indices], dtype=bool
        )

        # Precompute template normals and nose boundary/mirror helpers
        self.template_vertex_normals: np.ndarray = compute_vertex_normals(
            self.v_template.astype(np.float64), self.faces
        ).astype(np.float32)
        self.template_face_normals: np.ndarray = compute_face_normals(
            self.v_template.astype(np.float64), self.faces
        ).astype(np.float32)
        self.lmk_normals: np.ndarray = self.compute_landmark_normals(self.v_template)
        # Under-chin (gıdı) weight: refined and textured together with the chin, not the throat
        self.submental_w: np.ndarray = compute_submental_weight(
            self.v_template, self.template_vertex_normals, self.masks
        )

        # Precompute face-only triangles (used for fast self-occlusion tests & profile rendering)
        face_mask_verts = np.unique(
            np.concatenate([
                self.masks["face"],
                self.masks["nose"],
                self.masks["forehead"],
                self.masks["lips"],
                self.masks["eye_region"],
            ])
        )
        in_face = np.zeros(self.num_verts, dtype=bool)
        in_face[face_mask_verts] = True
        self.face_tri_mask: np.ndarray = in_face[self.faces].all(axis=1)

        # Precompute nose mask boundary vertices & nose mirror map (exact involution)
        nose_idx = self.masks["nose"]
        self.nose_mask = np.zeros(self.num_verts, dtype=bool)
        self.nose_mask[nose_idx] = True
        self.nose_border_verts = self._compute_mask_border(self.nose_mask)
        self.nose_mirror_idx = self._compute_nose_mirror(nose_idx)

    def _compute_mask_border(self, mask: np.ndarray) -> np.ndarray:
        """Vertices inside `mask` that share an edge with a vertex outside `mask`."""
        border = np.zeros(self.num_verts, dtype=bool)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            va = self.faces[:, a]
            vb = self.faces[:, b]
            cross = mask[va] != mask[vb]
            border[va[cross & mask[va]]] = True
            border[vb[cross & mask[vb]]] = True
        return np.where(border)[0].astype(np.int64)

    def _compute_nose_mirror(self, nose_idx: np.ndarray) -> np.ndarray:
        """Mirror vertex index mapping within the nose mask (exact 379/379 involution on FLAME)."""
        pts = self.v_template[nose_idx].astype(np.float64)
        # Optimal symmetry plane x = mean(nose_x) (~+0.12 mm) yields a perfect involution
        cx_mid = float(pts[:, 0].mean())
        reflected = pts.copy()
        reflected[:, 0] = 2.0 * cx_mid - reflected[:, 0]
        diff = reflected[:, None, :] - pts[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        nearest_local = np.argmin(dist2, axis=1)
        return nose_idx[nearest_local].astype(np.int64)

    def compute_landmark_normals(self, verts: np.ndarray) -> np.ndarray:
        """Compute outward unit normals at all 107 landmark positions for given mesh `verts`."""
        v64 = np.asarray(verts, dtype=np.float64)
        vn = compute_vertex_normals(v64, self.faces)
        f_verts = self.faces[self.emb_face_idx]
        n105 = np.einsum("ni,nij->nj", self.emb_b_coords.astype(np.float64), vn[f_verts])
        n_iris = vn[IRIS_CENTER_FLAME_VERTS]
        n_all = np.concatenate([n105, n_iris], axis=0)
        norms = np.linalg.norm(n_all, axis=1, keepdims=True)
        return (n_all / np.maximum(norms, 1e-12)).astype(np.float32)

    def evaluate_verts_np(
        self,
        shape: np.ndarray,
        expr: Optional[np.ndarray] = None,
        offsets: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Evaluate 5023×3 vertices in meters (float32)."""
        shape = np.asarray(shape, dtype=np.float32)
        v = self.v_template + np.tensordot(self.shape_dirs, shape, axes=([2], [0]))
        if expr is not None:
            expr = np.asarray(expr, dtype=np.float32)
            v = v + np.tensordot(self.expr_dirs, expr, axes=([2], [0]))
        if offsets is not None:
            v = v + np.asarray(offsets, dtype=np.float32)
        return v.astype(np.float32)

    def evaluate_landmarks_np(
        self,
        shape: np.ndarray,
        expr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Evaluate 107×3 landmark positions in meters (float32)."""
        shape = np.asarray(shape, dtype=np.float32)
        p = self.lmk_template + np.tensordot(self.lmk_shape_dirs, shape, axes=([2], [0]))
        if expr is not None:
            expr = np.asarray(expr, dtype=np.float32)
            p = p + np.tensordot(self.lmk_expr_dirs, expr, axes=([2], [0]))
        return p.astype(np.float32)

    def landmarks_from_verts_np(self, verts: np.ndarray) -> np.ndarray:
        """Extract all 107 landmark 3D points directly from arbitrary (5023, 3) vertices."""
        verts = np.asarray(verts, dtype=np.float32)
        p105 = np.einsum("ni,nij->nj", self.emb_b_coords, verts[self.faces[self.emb_face_idx]])
        p_iris = verts[IRIS_CENTER_FLAME_VERTS]
        return np.concatenate([p105, p_iris], axis=0).astype(np.float32)

    def to_torch_landmark_basis(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (lmk_template, lmk_shape_dirs, lmk_expr_dirs) as float32 tensors on device."""
        return (
            torch.from_numpy(self.lmk_template).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.lmk_shape_dirs).to(device=device, dtype=torch.float32),
            torch.from_numpy(self.lmk_expr_dirs).to(device=device, dtype=torch.float32),
        )


_MODEL_CACHE: dict[Path, FlameModel] = {}


def get_flame_model(assets_dir: Optional[Path | str] = None) -> FlameModel:
    """Return a cached FlameModel instance."""
    key = (Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR).resolve()
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = FlameModel(key)
    return _MODEL_CACHE[key]
