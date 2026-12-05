"""FLAME burun maskesi ve MediaPipe burun çapaları.

Burun maskesi (379), dış sınır halkası, yumuşak ağırlık, seyrek uniform Laplacian,
alt bölgeler (tools.json için), sol–sağ ayna eşlemesi ve 13 çapanın gömme tablosu.
Koordinatlar mm: +Y yukarı, +Z öne, +X kişinin solu.
"""
from __future__ import annotations

import pickle
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

# vision/fit/flame.py ile aynı klasör; dosyalar git'e girmez (.gitignore: vision/models/)
MODELS = Path(__file__).resolve().parent.parent / "models"
MASKS_PKL = MODELS / "FLAME_masks.pkl"
EMBEDDING_NPZ = MODELS / "mediapipe_landmark_embedding.npz"
FLAME_PKL = MODELS / "flame2023_Open.pkl"

N_VERTICES = 5023

# MediaPipe gömme tablosunda burun üstündeki 8 nokta + burun tabanındaki 5 komşu
NOSE_LANDMARKS = (168, 6, 197, 195, 5, 4, 129, 358)
NOSE_BASE_LANDMARKS = (2, 97, 98, 326, 327)

# Alt bölge eşikleri, mm. Ortalama FLAME'de ölçülerek seçildi: maske y∈[-22, 22];
# 168 (kök) ve 2 (subnazal) çapaları maskenin hemen dışında kalıyor, bu yüzden
# yarıçap yerine çapalara göre kutu kuralı kullanılır.
R_TIP = 8.0           # uç: 4 çapasına mesafe
ROOT_DEPTH = 12.0     # kök: 168'in y'sinden bu kadar aşağıya kadar
ROOT_HALF_WIDTH = 8.0
DORSUM_HALF_WIDTH = 6.0
COL_HALF_WIDTH = 4.0
ALAR_MIN_X = 7.0      # kanat: orta hattan en az bu kadar yanda
TIP_MARGIN = 4.0      # uç y'sine göre sırt/kolumella/kanat ayrımı


@lru_cache(maxsize=1)
def nose_vertices() -> np.ndarray:
    """FLAME burun maskesinin vertex numaraları, sıralı (379 adet)."""
    with MASKS_PKL.open("rb") as fh:
        masks = pickle.load(fh, encoding="latin1")  # FLAME pkl'leri latin1 ister
    idx = np.unique(np.asarray(masks["nose"], dtype=np.int64))
    if idx.min() < 0 or idx.max() >= N_VERTICES:
        raise ValueError("Burun maskesi FLAME vertex aralığının dışında")
    return idx


@lru_cache(maxsize=1)
def flame_template() -> tuple[np.ndarray, np.ndarray]:
    """Ortalama FLAME vertex'lerini mm, üçgenlerini int64 olarak yükle."""
    if not FLAME_PKL.is_file():
        raise FileNotFoundError(f"FLAME model dosyası bulunamadı: {FLAME_PKL}")
    with FLAME_PKL.open("rb") as fh:
        model = pickle.load(fh, encoding="latin1")
    vertices = np.asarray(model["v_template"], dtype=np.float64) * 1000.0
    faces = np.asarray(model["f"], dtype=np.int64)
    if vertices.shape != (N_VERTICES, 3) or faces.shape != (9976, 3):
        raise ValueError("FLAME şablonunun vertex veya üçgen boyutu beklenenden farklı")
    return vertices, faces


def vertex_neighbors(faces: np.ndarray, n_vertices: int) -> sparse.csr_matrix:
    """Üçgen kenarlarından simetrik, köşegeni sıfır bool komşuluk üret."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])
    )
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)),
        shape=(n_vertices, n_vertices),
        dtype=bool,
    )
    adjacency.setdiag(False)
    adjacency.eliminate_zeros()
    return adjacency


def boundary_ring(region: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    """Bölgenin dışındaki, bölgeye bir kenarla bağlı vertex'leri sırala."""
    region = np.asarray(region, dtype=np.int64)
    adjacency = vertex_neighbors(faces, n)
    return np.setdiff1d(adjacency[region].indices, region).astype(np.int64)


def soft_weights(
    region: np.ndarray, faces: np.ndarray, n: int, falloff_rings: int = 3
) -> np.ndarray:
    """Dış sınırdan BFS mesafesine göre, region sırasıyla (0, 1] ağırlık ver."""
    if not isinstance(falloff_rings, (int, np.integer)) or falloff_rings < 1:
        raise ValueError("falloff_rings pozitif bir tam sayı olmalı")
    region = np.asarray(region, dtype=np.int64)
    adjacency = vertex_neighbors(faces, n)
    boundary = np.setdiff1d(adjacency[region].indices, region)

    # Sınıra erişmeyen bileşenler ve uzak iç noktalar tam ağırlık alır.
    distances = np.full(n, falloff_rings, dtype=np.int64)
    distances[boundary] = 0
    queue = deque(int(i) for i in boundary)
    while queue:
        current = queue.popleft()
        distance = distances[current] + 1
        if distance >= falloff_rings:
            continue
        start, end = adjacency.indptr[current:current + 2]
        for neighbor in adjacency.indices[start:end]:
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                queue.append(int(neighbor))
    return distances[region].astype(np.float64) / falloff_rings


def laplacian(idx: np.ndarray, faces: np.ndarray, n: int) -> sparse.csr_matrix:
    """Yalnız idx içindeki kenarlardan, idx sırasıyla L = D - A oluştur."""
    idx = np.asarray(idx, dtype=np.int64)
    adjacency = vertex_neighbors(faces, n)[idx][:, idx].astype(np.float64)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return (sparse.diags(degree, format="csr") - adjacency).tocsr()


def nose_regions(
    vertices: np.ndarray,
    region_idx: np.ndarray,
    anchors: dict[int, np.ndarray],
) -> dict[str, np.ndarray]:
    """Çapaların çevresinde alt bölgeler seç; +X kişinin solu, +Y üst, +Z ön."""
    vertices = np.asarray(vertices, dtype=np.float64)
    region_idx = np.asarray(region_idx, dtype=np.int64)
    x, y, _ = vertices[region_idx].T
    root_y = float(anchors[168][1])
    tip = np.asarray(anchors[4], dtype=np.float64)
    # Orta hat: iki kanat çapasının ortası (çapa 4'ün x'i hafif kayık olabilir).
    mid_x = 0.5 * float(anchors[129][0] + anchors[358][0])
    dx = x - mid_x

    tip_mask = np.linalg.norm(vertices[region_idx] - tip, axis=1) < R_TIP
    root = (y > root_y - ROOT_DEPTH) & (np.abs(dx) < ROOT_HALF_WIDTH)
    dorsum = (
        (y <= root_y - ROOT_DEPTH) & (y > tip[1] + TIP_MARGIN)
        & (np.abs(dx) < DORSUM_HALF_WIDTH) & ~tip_mask
    )
    columella = (np.abs(dx) < COL_HALF_WIDTH) & (y < tip[1] - TIP_MARGIN) & ~tip_mask
    lower = y < tip[1] + TIP_MARGIN
    return {
        "root": region_idx[root],
        "dorsum": region_idx[dorsum],
        "tip": region_idx[tip_mask],
        "alar_left": region_idx[lower & (dx > ALAR_MIN_X)],    # +X: kişinin solu
        "alar_right": region_idx[lower & (dx < -ALAR_MIN_X)],
        "columella": region_idx[columella],
    }


def mirror_map(vertices: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """X aynasına idx içinde en yakın vertex'in global numarasını döndür."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return np.empty(0, dtype=np.int64)
    points = np.asarray(vertices, dtype=np.float64)[idx]
    mirrored = points.copy()
    mirrored[:, 0] *= -1.0
    _, nearest = cKDTree(points).query(mirrored)
    return idx[nearest]


def mirror_reciprocity(
    vertices: np.ndarray, idx: np.ndarray, m: np.ndarray
) -> float:
    """Global numaralı eşlemenin iki uygulamada başlangıca dönüş oranını ver."""
    idx = np.asarray(idx, dtype=np.int64)
    m = np.asarray(m, dtype=np.int64)
    if idx.ndim != 1 or m.shape != idx.shape:
        raise ValueError("idx ve m aynı uzunlukta tek boyutlu diziler olmalı")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("idx tekrarlanan vertex içermemeli")
    if (
        np.any(idx < 0)
        or np.any(idx >= len(vertices))
        or not np.isin(m, idx).all()
    ):
        raise ValueError(
            "Ayna eşlemesi yalnız idx içindeki geçerli vertex'leri içermeli"
        )
    if idx.size == 0:
        return 1.0
    positions = {int(vertex): i for i, vertex in enumerate(idx)}
    partners = np.array(
        [positions[int(vertex)] for vertex in m], dtype=np.int64
    )
    return float(np.mean(m[partners] == idx))


@lru_cache(maxsize=1)
def nose_anchor_table() -> dict[str, np.ndarray]:
    """13 burun çapasının gömme tablosunu, FLAME pkl dosyasını açmadan yükle."""
    landmarks = np.asarray(
        NOSE_LANDMARKS + NOSE_BASE_LANDMARKS, dtype=np.int64
    )
    with np.load(EMBEDDING_NPZ, allow_pickle=False) as embedding:
        available = np.asarray(
            embedding["landmark_indices"], dtype=np.int64
        )
        missing = landmarks[~np.isin(landmarks, available)]
        if missing.size:
            raise ValueError(
                f"Gömme tablosunda eksik burun landmark'ları: {missing.tolist()}"
            )
        rows = np.array(
            [np.flatnonzero(available == landmark)[0] for landmark in landmarks]
        )
        return {
            "landmarks": landmarks,
            "face_idx": np.asarray(
                embedding["lmk_face_idx"][rows], dtype=np.int64
            ),
            "bary": np.asarray(
                embedding["lmk_b_coords"][rows], dtype=np.float64
            ),
        }


def anchor_points(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Gömme tablosundaki üçgenlerin barycentrik toplamıyla 13 çapa hesapla."""
    table = nose_anchor_table()
    triangles = np.asarray(faces, dtype=np.int64)[table["face_idx"]]
    corners = np.asarray(vertices, dtype=np.float64)[triangles]
    return np.sum(corners * table["bary"][:, :, None], axis=1)


@lru_cache(maxsize=1)
def default_nose_regions() -> dict[str, np.ndarray]:
    """Ortalama FLAME için alt bölgeleri önbelleğe al."""
    vertices, faces = flame_template()
    anchors = dict(
        zip(nose_anchor_table()["landmarks"], anchor_points(vertices, faces))
    )
    return nose_regions(vertices, nose_vertices(), anchors)


@lru_cache(maxsize=1)
def nose_boundary() -> np.ndarray:
    """Ortalama FLAME burun maskesinin dış sınır halkasını önbelleğe al."""
    vertices, faces = flame_template()
    return boundary_ring(nose_vertices(), faces, len(vertices))


@lru_cache(maxsize=1)
def nose_soft_weights() -> np.ndarray:
    """Burun maskesi sırasındaki üç halkalı ağırlıkları önbelleğe al."""
    vertices, faces = flame_template()
    return soft_weights(nose_vertices(), faces, len(vertices))


@lru_cache(maxsize=1)
def nose_laplacian() -> tuple[sparse.csr_matrix, np.ndarray]:
    """Burun ve dış sınırın sıralı birleşimi için (L, idx) önbelleğe al."""
    vertices, faces = flame_template()
    idx = np.union1d(nose_vertices(), nose_boundary())
    return laplacian(idx, faces, len(vertices)), idx


@lru_cache(maxsize=1)
def nose_mirror_map() -> np.ndarray:
    """Burun maskesi sırasındaki global ayna numaralarını önbelleğe al."""
    vertices, _ = flame_template()
    return mirror_map(vertices, nose_vertices())
