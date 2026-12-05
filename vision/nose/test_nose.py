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


if __name__ == "__main__":
    import logging

    logging.disable(logging.WARNING)
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} test geçti")
