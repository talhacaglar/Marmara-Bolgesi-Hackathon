"""Burun modülünün sözleşme testi. Çalıştırma: python -m vision.nose.test_nose"""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np

from vision.nose import refine, refine_nose, refine_nose_with_status
from vision.nose.masks import N_VERTICES, nose_vertices


def _dummy_fit(seed: int = 0):
    rng = np.random.default_rng(seed)
    verts = rng.normal(0, 50, (N_VERTICES, 3)).astype(np.float32)
    return SimpleNamespace(vertices=verts, faces=None, cameras={}, shape=None, scale_mm_per_unit=1.0)


def test_mask():
    idx = nose_vertices()
    assert len(idx) == 379, len(idx)


def test_fallback_when_solver_missing():
    fit = _dummy_fit()
    out, ok = refine_nose_with_status(fit, {}, {})
    assert not ok
    assert out.shape == (N_VERTICES, 3) and out.dtype == np.float32
    assert np.array_equal(out, fit.vertices)
    assert out is not fit.vertices  # kopya döner, girdi değişmez


def test_only_nose_changes():
    fit = _dummy_fit(1)
    idx = nose_vertices()
    with mock.patch.object(refine, "_solve", lambda f, i, fc: f.vertices[idx] + 1.0):
        out, ok = refine_nose_with_status(fit, {}, {})
    assert ok
    outside = np.setdiff1d(np.arange(N_VERTICES), idx)
    assert len(outside) == 4644
    assert np.array_equal(out[outside], fit.vertices[outside])
    assert np.allclose(out[idx], fit.vertices[idx] + 1.0)


def test_rejects_bad_solver_output():
    fit = _dummy_fit(2)
    idx = nose_vertices()
    bad = [
        lambda f, i, fc: np.full((len(idx), 3), np.nan),     # NaN
        lambda f, i, fc: f.vertices[idx] + 50.0,             # aşırı ofset
        lambda f, i, fc: np.zeros((10, 3)),                  # yanlış boyut
    ]
    for solver in bad:
        with mock.patch.object(refine, "_solve", solver):
            out, ok = refine_nose_with_status(fit, {}, {})
        assert not ok and np.array_equal(out, fit.vertices)


def test_plain_api():
    fit = _dummy_fit(3)
    out = refine_nose(fit, {}, {})
    assert isinstance(out, np.ndarray) and out.shape == (N_VERTICES, 3)


def _apply_tool(verts: np.ndarray, tool: dict, value: float) -> np.ndarray:
    """SOZLESME.md Bölüm 4 translate formülü: yeni = eski + değer × ağırlık × yön."""
    out = verts.copy()
    direction = np.asarray(tool["direction"], dtype=np.float64)
    for k, (vid, w) in enumerate(zip(tool["vertices"], tool["weights"])):
        d = direction[k] if direction.ndim == 2 else direction
        out[vid] += value * w * d
    return out


def test_tools_json():
    import json

    from vision.nose.make_tools import OUT_JSON, TOOL_META

    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert [t["id"] for t in data["tools"]] == [m["id"] for m in TOOL_META]
    tool = next(t for t in data["tools"] if t["id"] == "dorsal_hump")
    assert (tool["unit"], tool["min"], tool["max"], tool["step"]) == ("mm", -4, 2, 0.1)
    assert (tool["view"], tool["kind"]) == ("right_profile", "translate")
    v, w = np.asarray(tool["vertices"]), np.asarray(tool["weights"])
    assert len(v) == len(w) > 0 and len(set(v.tolist())) == len(v)
    assert np.all((w > 0) & (w <= 1)) and np.isclose(w.max(), 1.0)
    assert np.all(np.isin(v, nose_vertices()))  # yalnız burun maskesi içinde

    # Ağırlığı 1 olan çapa tam değer kadar, yön boyunca hareket eder; başka hiçbir şey kaymaz
    verts = _dummy_fit(4).vertices.astype(np.float64)
    anchor = v[np.argmax(w)]
    for value in (tool["min"], tool["max"], 1.3):
        moved = _apply_tool(verts, tool, value)
        assert np.allclose(moved[anchor] - verts[anchor], [0, 0, value])
        others = np.setdiff1d(np.arange(N_VERTICES), v)
        assert np.array_equal(moved[others], verts[others])


if __name__ == "__main__":
    import logging

    logging.disable(logging.WARNING)
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} test geçti")
