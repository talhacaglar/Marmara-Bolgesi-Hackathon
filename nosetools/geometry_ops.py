"""Mesh operators, mirror involution, and biharmonic weights on FLAME 2023 Open."""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets"


def _load_pickle_quiet(path: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with open(path, "rb") as f:
            return pickle.load(f, encoding="latin1")


@dataclass
class FlameTemplate:
    """Lightweight FLAME 2023 Open template container (no PyTorch dependency)."""

    verts: np.ndarray  # (5023, 3) float64, meters
    faces: np.ndarray  # (9976, 3) int32
    shape_dirs: np.ndarray  # (5023, 3, 300) float32
    masks: dict[str, np.ndarray]
    mirror: np.ndarray  # (5023,) int64 exact involution
    midline_x: float  # meters
    side_sign: np.ndarray  # (5023,) float64: +1 left (+x), -1 right (-x), 0 midline
    edge_graph: sparse.csr_matrix  # (5023, 5023) edge lengths in mm
    cotan_L: sparse.csc_matrix  # (5023, 5023) symmetric cotan Laplacian
    mass_M: np.ndarray  # (5023,) lumped vertex areas
    bilaplacian_Q: sparse.csc_matrix  # (5023, 5023) L M^-1 L
    hard_pin_mask: np.ndarray  # (5023,) bool: eyes, eyeballs, lips, scalp, neck, ears


def compute_face_normals_and_areas(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit face normals (F, 3) and triangle areas (F,)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(dbl_area[:, None], 1e-12)
    return normals, 0.5 * dbl_area


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return area-weighted unit vertex normals (N, 3)."""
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


def build_edge_graph_mm(verts_m: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    """Undirected mesh edge graph weighted by Euclidean edge length in millimeters."""
    n = len(verts_m)
    verts_mm = verts_m * 1000.0
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    r_all = np.concatenate([rows, cols])
    c_all = np.concatenate([cols, rows])
    lengths = np.linalg.norm(verts_mm[r_all] - verts_mm[c_all], axis=1)
    # Deduplicate parallel half-edges using minimum (identical for shared edges)
    g = sparse.coo_matrix((lengths, (r_all, c_all)), shape=(n, n)).tocsr()
    # Replace summed duplicate entries with exact lengths
    coo = g.tocoo()
    exact_len = np.linalg.norm(verts_mm[coo.row] - verts_mm[coo.col], axis=1)
    return sparse.csr_matrix((exact_len, (coo.row, coo.col)), shape=(n, n))


def build_cotan_bilaplacian(
    verts_m: np.ndarray, faces: np.ndarray
) -> tuple[sparse.csc_matrix, np.ndarray, sparse.csc_matrix]:
    """Assemble cotangent Laplacian L, lumped area M, and bilaplacian Q = L M^-1 L."""
    n = len(verts_m)
    v0 = verts_m[faces[:, 0]]
    v1 = verts_m[faces[:, 1]]
    v2 = verts_m[faces[:, 2]]

    e0 = v2 - v1  # opposite v0
    e1 = v0 - v2  # opposite v1
    e2 = v1 - v0  # opposite v2

    dbl_area = np.linalg.norm(np.cross(e2, -e1), axis=1)
    safe_area = np.maximum(dbl_area, 1e-12)

    # Cotangents clamped slightly positive for numerical stability on obtuse triangles
    cot0 = np.clip(np.sum((v1 - v0) * (v2 - v0), axis=1) / safe_area, 1e-4, 1e4)
    cot1 = np.clip(np.sum((v2 - v1) * (v0 - v1), axis=1) / safe_area, 1e-4, 1e4)
    cot2 = np.clip(np.sum((v0 - v2) * (v1 - v2), axis=1) / safe_area, 1e-4, 1e4)

    i = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1]])
    j = np.concatenate([faces[:, 2], faces[:, 1], faces[:, 0], faces[:, 2], faces[:, 1], faces[:, 0]])
    w = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])

    W = sparse.coo_matrix((w, (i, j)), shape=(n, n)).tocsc()
    diag = np.asarray(W.sum(axis=1)).ravel()
    L = sparse.diags(diag, format="csc") - W

    # Lumped barycentric area mass (1/3 of incident triangle area per vertex)
    tri_area = 0.5 * dbl_area
    M = np.zeros(n, dtype=np.float64)
    np.add.at(M, faces[:, 0], tri_area / 3.0)
    np.add.at(M, faces[:, 1], tri_area / 3.0)
    np.add.at(M, faces[:, 2], tri_area / 3.0)
    M = np.maximum(M, 1e-12)

    Minv = sparse.diags(1.0 / M, format="csc")
    Q = (L @ Minv @ L).tocsc()
    return L, M, Q


def compute_exact_mirror_map(
    verts_m: np.ndarray, nose_idx: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute a 100% involutive mirror map for all 5023 vertices.

    - Locks the 379-vertex FLAME nose mask to its exact reflection involution (379/379).
    - Pairs the remaining 4644 vertices into exact involutive pairs / midline self-maps.
    """
    n = len(verts_m)
    cx = float(verts_m[nose_idx, 0].mean())
    mirror = np.full(n, -1, dtype=np.int64)

    # 1. Exact nose mask involution
    nose_pts = verts_m[nose_idx]
    nose_ref = nose_pts.copy()
    nose_ref[:, 0] = 2.0 * cx - nose_ref[:, 0]
    d2_nose = np.sum((nose_ref[:, None, :] - nose_pts[None, :, :]) ** 2, axis=-1)
    nn_nose = np.argmin(d2_nose, axis=1)
    assert np.all(nn_nose[nn_nose] == np.arange(len(nose_idx))), "Nose mirror must be an exact involution"
    for loc_i, vid in enumerate(nose_idx):
        mirror[int(vid)] = int(nose_idx[int(nn_nose[loc_i])])

    # 2. Remaining vertices: greedy symmetric pairing so mirror[mirror[v]] == v everywhere
    rem = np.where(mirror < 0)[0]
    rem_pts = verts_m[rem]
    rem_ref = rem_pts.copy()
    rem_ref[:, 0] = 2.0 * cx - rem_ref[:, 0]

    # Pairwise reflected distances among remaining vertices
    from scipy.spatial import cKDTree

    tree = cKDTree(rem_pts)
    k = min(8, len(rem))
    dists, nbrs = tree.query(rem_ref, k=k)

    # Collect candidate pairs (sym_cost, u_local, v_local)
    candidates: list[tuple[float, int, int]] = []
    for u_loc in range(len(rem)):
        for slot in range(k):
            v_loc = int(nbrs[u_loc, slot])
            if v_loc < u_loc:
                continue
            d_uv = float(dists[u_loc, slot])
            if u_loc == v_loc:
                # Self-map only reasonable near midline
                if abs(rem_pts[u_loc, 0] - cx) < 0.0025:
                    candidates.append((d_uv, u_loc, u_loc))
            else:
                d_vu = float(np.linalg.norm(rem_ref[v_loc] - rem_pts[u_loc]))
                candidates.append((0.5 * (d_uv + d_vu), u_loc, v_loc))

    candidates.sort(key=lambda item: item[0])
    used = np.zeros(len(rem), dtype=bool)
    for _, u_loc, v_loc in candidates:
        if used[u_loc] or used[v_loc]:
            continue
        used[u_loc] = True
        used[v_loc] = True
        u_vid = int(rem[u_loc])
        v_vid = int(rem[v_loc])
        mirror[u_vid] = v_vid
        mirror[v_vid] = u_vid

    # Any leftovers (rare extreme boundary vertices): self-map if near center else greedy nearest unused
    leftover = np.where(~used)[0]
    if len(leftover) > 0:
        left_used = set()
        for loc in leftover:
            if int(loc) in left_used:
                continue
            p_ref = rem_ref[loc]
            best_j = int(loc)
            best_d = float(np.linalg.norm(p_ref - rem_pts[loc]))
            for other in leftover:
                oi = int(other)
                if oi == int(loc) or oi in left_used:
                    continue
                d = float(np.linalg.norm(p_ref - rem_pts[oi]))
                if d < best_d:
                    best_d = d
                    best_j = oi
            left_used.add(int(loc))
            left_used.add(best_j)
            u_vid = int(rem[int(loc)])
            v_vid = int(rem[best_j])
            mirror[u_vid] = v_vid
            mirror[v_vid] = u_vid

    assert np.all(mirror >= 0) and np.all(mirror[mirror] == np.arange(n)), "Full mirror map must be involutive"

    # Consistent lateral side sign derived from mirror pairs (+1 for person's left/+x, -1 right/-x, 0 midline)
    side_sign = np.zeros(n, dtype=np.float64)
    for v in range(n):
        m = int(mirror[v])
        if m == v:
            side_sign[v] = 0.0
        elif verts_m[v, 0] > verts_m[m, 0]:
            side_sign[v] = 1.0
        else:
            side_sign[v] = -1.0

    return mirror, cx, side_sign


def load_flame_template(assets_dir: Optional[Path | str] = None) -> FlameTemplate:
    """Load FLAME 2023 Open template and precompute geometry operators (~35 ms)."""
    adir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
    raw = _load_pickle_quiet(adir / "flame2023_Open.pkl")
    raw_masks = _load_pickle_quiet(adir / "FLAME_masks.pkl")

    verts = np.asarray(raw["v_template"], dtype=np.float64)
    faces = np.asarray(raw["f"], dtype=np.int32)
    shape_dirs = np.asarray(raw["shapedirs"], dtype=np.float32)[:, :, :300].copy()
    masks = {k: np.asarray(v, dtype=np.int64) for k, v in raw_masks.items()}

    mirror, cx, side_sign = compute_exact_mirror_map(verts, masks["nose"])
    edge_graph = build_edge_graph_mm(verts, faces)
    cotan_L, mass_M, bilaplacian_Q = build_cotan_bilaplacian(verts, faces)

    # Regions that must never deform during nose editing (eyeballs, eye sockets, lips, ears, scalp, neck)
    hard_pin_mask = np.zeros(len(verts), dtype=bool)
    for key in (
        "left_eyeball",
        "right_eyeball",
        "lips",
        "left_ear",
        "right_ear",
        "scalp",
        "neck",
    ):
        if key in masks:
            hard_pin_mask[masks[key]] = True
    # Pin eye sockets / eyelids while leaving the central glabellar bridge (|x - cx| < 12 mm) free for radix
    for key in ("left_eye_region", "right_eye_region", "eye_region"):
        if key in masks:
            ev = masks[key]
            lateral = np.abs(verts[ev, 0] - cx) >= 0.012
            hard_pin_mask[ev[lateral]] = True
    # Ensure nose vertices themselves are never accidentally pinned by adjacent region overlap
    hard_pin_mask[masks["nose"]] = False
    # Symmetrize hard pin mask
    hard_pin_mask = hard_pin_mask | hard_pin_mask[mirror]

    return FlameTemplate(
        verts=verts,
        faces=faces,
        shape_dirs=shape_dirs,
        masks=masks,
        mirror=mirror,
        midline_x=cx,
        side_sign=side_sign,
        edge_graph=edge_graph,
        cotan_L=cotan_L,
        mass_M=mass_M,
        bilaplacian_Q=bilaplacian_Q,
        hard_pin_mask=hard_pin_mask,
    )


def solve_biharmonic_weights(
    tmpl: FlameTemplate,
    anchors: Iterable[int],
    r_core_mm: float,
    r_out_mm: float,
    pin_verts: Iterable[int] = (),
    pin_radius_mm: float = 0.0,
    restrict_to_nose: bool = False,
    pin_midline: bool = False,
    min_weight_eps: float = 1e-4,
) -> np.ndarray:
    """Solve symmetric C1 biharmonic weight field w in [0, 1] on FLAME.

    Guarantees:
    - w[a] == 1.0 exactly for every anchor in `anchors`
    - w[v] == w[mirror[v]] identically (machine-exact symmetry)
    - w[v] == 0.0 outside geodesic radius `r_out_mm` and on all hard-pinned / custom-pinned regions
    """
    n = len(tmpl.verts)
    anchor_list = sorted({int(a) for a in anchors} | {int(tmpl.mirror[int(a)]) for a in anchors})

    # Geodesic distance (mm) from anchor set
    dist_mm = dijkstra(tmpl.edge_graph, directed=False, indices=anchor_list, min_only=True)
    # Symmetrize distances so boundary masks are symmetric before solving
    dist_mm = 0.5 * (dist_mm + dist_mm[tmpl.mirror])

    one_mask = dist_mm <= float(r_core_mm)
    one_mask[anchor_list] = True

    zero_mask = (dist_mm >= float(r_out_mm)) | tmpl.hard_pin_mask

    if restrict_to_nose:
        in_nose = np.zeros(n, dtype=bool)
        in_nose[tmpl.masks["nose"]] = True
        zero_mask |= ~in_nose

    if pin_midline:
        mid_mask = tmpl.mirror == np.arange(n)
        zero_mask |= mid_mask

    pin_list = sorted({int(p) for p in pin_verts} | {int(tmpl.mirror[int(p)]) for p in pin_verts})
    if pin_list:
        if pin_radius_mm > 0.0:
            pdist = dijkstra(tmpl.edge_graph, directed=False, indices=pin_list, min_only=True)
            pdist = 0.5 * (pdist + pdist[tmpl.mirror])
            zero_mask |= pdist <= float(pin_radius_mm)
        else:
            zero_mask[pin_list] = True

    # Symmetrize constraint masks and ensure anchors always stay 1 (never overwritten by zero_mask)
    zero_mask = zero_mask | zero_mask[tmpl.mirror]
    one_mask = (one_mask | one_mask[tmpl.mirror]) & ~zero_mask
    one_mask[anchor_list] = True
    zero_mask[anchor_list] = False

    free_mask = ~(one_mask | zero_mask)
    w = np.zeros(n, dtype=np.float64)
    w[one_mask] = 1.0

    if np.any(free_mask):
        Q = tmpl.bilaplacian_Q
        Q_ff = Q[free_mask][:, free_mask]
        rhs = -Q[free_mask][:, one_mask] @ w[one_mask]
        sol = spsolve(Q_ff, rhs)
        w[free_mask] = sol

    # Exact symmetrization, clamp [0, 1], pin enforcement, and anchor normalization
    w = 0.5 * (w + w[tmpl.mirror])
    w = np.clip(w, 0.0, 1.0)
    w[zero_mask] = 0.0
    w[w < min_weight_eps] = 0.0
    w[anchor_list] = 1.0
    # Final symmetry pass after threshold
    w = 0.5 * (w + w[tmpl.mirror])
    return w


def solve_linear_ramp_weights(
    tmpl: FlameTemplate,
    anchors: Iterable[int],
    fixed_origin: int,
    r_core_mm: float,
    r_out_mm: float,
    pin_verts: Iterable[int] = (),
    pin_radius_mm: float = 0.0,
) -> np.ndarray:
    """Solve smooth biharmonic weight field tailored for tip/length translation with smooth bridge ramp."""
    return solve_biharmonic_weights(
        tmpl=tmpl,
        anchors=anchors,
        r_core_mm=r_core_mm,
        r_out_mm=r_out_mm,
        pin_verts=list(pin_verts) + [fixed_origin],
        pin_radius_mm=pin_radius_mm,
        restrict_to_nose=False,
        pin_midline=False,
    )
