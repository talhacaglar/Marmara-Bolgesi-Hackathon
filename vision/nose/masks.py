"""FLAME burun maskesi ve MediaPipe burun çapaları.

İP 0: yalnız burun vertex listesi. İP 1'de sınır halkası, alt bölgeler, ayna eşlemesi
ve seyrek Laplacian buraya eklenecek.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

# vision/fit/flame.py ile aynı klasör; dosyalar git'e girmez (.gitignore: vision/models/)
MODELS = Path(__file__).resolve().parent.parent / "models"
MASKS_PKL = MODELS / "FLAME_masks.pkl"
EMBEDDING_NPZ = MODELS / "mediapipe_landmark_embedding.npz"

N_VERTICES = 5023

# MediaPipe gömme tablosunda burun üstündeki 8 nokta + burun tabanındaki 5 komşu
NOSE_LANDMARKS = (168, 6, 197, 195, 5, 4, 129, 358)
NOSE_BASE_LANDMARKS = (2, 97, 98, 326, 327)


@lru_cache(maxsize=1)
def nose_vertices() -> np.ndarray:
    """FLAME burun maskesinin vertex numaraları, sıralı (379 adet)."""
    with MASKS_PKL.open("rb") as fh:
        masks = pickle.load(fh, encoding="latin1")  # FLAME pkl'leri latin1 ister
    idx = np.unique(np.asarray(masks["nose"], dtype=np.int64))
    if idx.min() < 0 or idx.max() >= N_VERTICES:
        raise ValueError("Burun maskesi FLAME vertex aralığının dışında")
    return idx
