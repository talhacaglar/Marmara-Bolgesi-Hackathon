"""Tests for FLAME 2023 Open loading, +x convention, masks, and fit.npz contract."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from geometry.flame import (
    IRIS_CENTER_FLAME_VERTS,
    NOSE_MIDLINE_CHAIN_VERTS,
    get_flame_model,
)
from geometry.pipeline import save_fit_npz


def test_flame_topology_and_plus_x_convention() -> None:
    flame = get_flame_model()
    assert flame.v_template.shape == (5023, 3)
    assert flame.faces.shape == (9976, 3)
    assert flame.shape_dirs.shape == (5023, 3, 300)
    assert flame.expr_dirs.shape == (5023, 3, 100)
    assert flame.num_landmarks == 107  # 105 embedded + 2 iris centers

    # Verify +x = person's left (viewer's right), -x = person's right
    left_ear_x = float(flame.v_template[flame.masks["left_ear"], 0].mean())
    right_ear_x = float(flame.v_template[flame.masks["right_ear"], 0].mean())
    assert left_ear_x > 0.05, f"Expected left_ear +x > 0.05 m, got {left_ear_x}"
    assert right_ear_x < -0.05, f"Expected right_ear -x < -0.05 m, got {right_ear_x}"

    # Verify iris vertex ordering: [0] = person's right (x<0), [1] = person's left (x>0)
    assert flame.v_template[IRIS_CENTER_FLAME_VERTS[0], 0] < -0.02
    assert flame.v_template[IRIS_CENTER_FLAME_VERTS[1], 0] > 0.02

    # Verify nose mask and exact mirror involution
    nose_idx = flame.masks["nose"]
    assert len(nose_idx) == 379
    assert len(flame.nose_border_verts) == 38
    nose_set = set(nose_idx.tolist())
    assert all(int(v) in nose_set for v in NOSE_MIDLINE_CHAIN_VERTS)
    idx_to_pos = {int(v): i for i, v in enumerate(nose_idx)}
    for i, v in enumerate(nose_idx):
        m = int(flame.nose_mirror_idx[i])
        m_back = int(flame.nose_mirror_idx[idx_to_pos[m]])
        assert m_back == int(v), f"Mirror not an involution at vertex {v}"


def test_fit_npz_schema_contract() -> None:
    flame = get_flame_model()
    V = 3
    dummy = {
        "verts": flame.v_template.astype(np.float32),
        "faces": flame.faces.astype(np.int32),
        "shape": np.zeros(300, dtype=np.float32),
        "view_names": np.array(["front", "right45", "left45"], dtype=str),
        "view_verts": np.repeat(flame.v_template[None, :, :], V, axis=0).astype(np.float32),
        "K": np.repeat(np.eye(3, dtype=np.float32)[None, :, :], V, axis=0),
        "R": np.repeat(np.eye(3, dtype=np.float32)[None, :, :], V, axis=0),
        "t": np.zeros((V, 3), dtype=np.float32),
        "image_paths": np.array(["a.jpg", "b.jpg", "c.jpg"], dtype=str),
        "image_size": np.array([[1000, 1200]] * V, dtype=np.int32),
        "source": np.array(["mp", "mp", "mp"], dtype=str),
        "quality": json.dumps({"level": "L1", "nose_refined": False}),
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fit.npz"
        save_fit_npz(dummy, p)
        with np.load(p, allow_pickle=False) as loaded:
            expected_keys = {
                "verts", "faces", "shape", "view_names", "view_verts",
                "K", "R", "t", "image_paths", "image_size", "source", "quality",
            }
            assert set(loaded.files) == expected_keys
            assert loaded["verts"].shape == (5023, 3) and loaded["verts"].dtype == np.float32
            assert loaded["faces"].shape == (9976, 3) and loaded["faces"].dtype == np.int32
            assert loaded["shape"].shape == (300,) and loaded["shape"].dtype == np.float32
            assert loaded["view_verts"].shape == (V, 5023, 3) and loaded["view_verts"].dtype == np.float32
            assert loaded["K"].shape == (V, 3, 3)
            assert loaded["R"].shape == (V, 3, 3)
            assert loaded["t"].shape == (V, 3)
            assert loaded["image_size"].shape == (V, 2) and loaded["image_size"].dtype == np.int32
            q = json.loads(str(loaded["quality"].item()))
            assert q["level"] == "L1" and q["nose_refined"] is False


if __name__ == "__main__":
    test_flame_topology_and_plus_x_convention()
    test_fit_npz_schema_contract()
    print("test_flame_and_contract: ALL PASSED")
