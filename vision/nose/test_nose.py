"""Burun modülünün sözleşme testi. Çalıştırma: python -m vision.nose.test_nose"""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from vision.nose import refine, refine_nose, refine_nose_with_status
from vision.nose.masks import N_VERTICES, nose_vertices
from vision.nose.masks import (
    FLAME_PKL,
    NOSE_BASE_LANDMARKS,
    NOSE_LANDMARKS,
    anchor_points,
    boundary_ring,
    default_nose_regions,
    flame_template,
    laplacian,
    mirror_map,
    mirror_reciprocity,
    nose_anchor_table,
    nose_boundary,
    nose_laplacian,
    nose_mirror_map,
    nose_soft_weights,
    soft_weights,
    vertex_neighbors,
)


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


def _rotate_tool(verts: np.ndarray, tool: dict, value: float) -> np.ndarray:
    """SOZLESME.md Bölüm 4 rotate: açı = değer × ağırlık, pivot etrafında, axis ekseni (Rodrigues)."""
    out = verts.copy()
    pivot = np.asarray(tool["pivot"], dtype=np.float64)
    k = np.asarray(tool["axis"], dtype=np.float64)
    k /= np.linalg.norm(k)
    for vid, w in zip(tool["vertices"], tool["weights"]):
        a = np.radians(value * w)
        d = verts[vid] - pivot
        out[vid] = pivot + d * np.cos(a) + np.cross(k, d) * np.sin(a) + k * (k @ d) * (1 - np.cos(a))
    return out


def _apply_any(verts: np.ndarray, tool: dict, value: float) -> np.ndarray:
    return (_rotate_tool if tool["kind"] == "rotate" else _apply_tool)(verts, tool, value)


SYMMETRIC_TOOLS = ("tip_width", "alar_base_width", "dorsal_width")


def test_all_tools_contract():
    """6 araç: maske içinde, ağırlık (0, 1], çapa tam değer kadar; rotate'te tam açı."""
    import json

    from vision.nose.make_tools import OUT_JSON, TOOL_META

    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    tools = {t["id"]: t for t in data["tools"]}
    assert set(tools) == {m["id"] for m in TOOL_META}
    verts = _dummy_fit(5).vertices.astype(np.float64)
    for tid, tool in tools.items():
        v, w = np.asarray(tool["vertices"]), np.asarray(tool["weights"])
        assert len(v) == len(w) > 0 and len(set(v.tolist())) == len(v), tid
        assert np.all((w > 0) & (w <= 1)) and np.isclose(w.max(), 1.0), tid
        assert np.all(np.isin(v, nose_vertices())), tid
        others = np.setdiff1d(np.arange(N_VERTICES), v)
        for value in (tool["min"], tool["max"]):
            moved = _apply_any(verts, tool, value)
            assert np.array_equal(moved[others], verts[others]), tid
        if tool["kind"] == "rotate":
            assert len(tool["pivot"]) == 3 and len(tool["axis"]) == 3
            continue
        direction = np.asarray(tool["direction"], dtype=np.float64)
        if direction.ndim == 1:  # tek yön: çapa tam değer kadar
            anchor = v[np.argmax(w)]
            for value in (tool["min"], tool["max"], 1.3):
                moved = _apply_tool(verts, tool, value)
                assert np.allclose(moved[anchor] - verts[anchor], value * direction), tid


def test_flame_tools_exact():
    """Ortalama FLAME'de: genişlik araçlarında çapa çiftinin aralığı tam değer kadar değişir,
    ayna çiftleri eşit ağırlık ve zıt X yönü alır; tip_rotation'da çapa açısı tam değer."""
    _require_flame()
    import json

    from vision.nose.make_tools import OUT_JSON, mean_flame

    verts, _ = mean_flame()
    idx = nose_vertices()
    mirror = dict(zip(idx.tolist(), mirror_map(verts, idx).tolist()))
    tools = {t["id"]: t for t in json.loads(OUT_JSON.read_text(encoding="utf-8"))["tools"]}

    for tid in SYMMETRIC_TOOLS:
        tool = tools[tid]
        wmap = dict(zip(tool["vertices"], tool["weights"]))
        dmap = dict(zip(tool["vertices"], tool["direction"]))
        pairs = [(i, mirror[i]) for i in tool["vertices"]
                 if mirror[i] != i and mirror[mirror[i]] == i and verts[i, 0] > 0]
        assert len(pairs) >= 0.8 * len(tool["vertices"]) / 2, tid
        for i, j in pairs:
            assert wmap[i] == wmap.get(j), (tid, i, j)
            assert dmap[i][0] > 0 > dmap[j][0] and dmap[i][0] == -dmap[j][0], (tid, i, j)
        i, j = next((i, j) for i, j in pairs if wmap[i] == 1.0)
        for value in (tool["min"], tool["max"]):
            moved = _apply_tool(verts, tool, value)
            width = moved[i, 0] - moved[j, 0] - (verts[i, 0] - verts[j, 0])
            assert np.isclose(width, value), (tid, value, width)
            assert np.allclose(moved[[i, j], 1:], verts[[i, j], 1:]), tid

    tool = tools["tip_rotation"]
    pivot = np.asarray(tool["pivot"])
    anchor = tool["vertices"][int(np.argmax(tool["weights"]))]
    for value in (tool["min"], tool["max"], 7.0):
        moved = _rotate_tool(verts, tool, value)
        a, b = verts[anchor] - pivot, moved[anchor] - pivot
        angle = np.degrees(np.arctan2(b[1], b[2]) - np.arctan2(a[1], a[2]))  # YZ düzleminde
        assert np.isclose(angle, value, atol=1e-6), (value, angle)
        assert np.isclose(moved[anchor, 0], verts[anchor, 0])
    tip = tool["vertices"][int(np.argmax(verts[tool["vertices"], 2]))]
    assert _rotate_tool(verts, tool, 10.0)[tip, 1] > verts[tip, 1]  # + = uç yukarı


def test_flame_tools_smooth():
    """Basamak yok: uç değerde komşu iki vertex arasındaki fark kenar boyunun %60'ını geçmez."""
    _require_flame()
    import json

    from vision.nose.make_tools import OUT_JSON, mean_flame

    verts, faces = mean_flame()
    adj = vertex_neighbors(faces, N_VERTICES).tocoo()
    edge = np.linalg.norm(verts[adj.row] - verts[adj.col], axis=1)
    for tool in json.loads(OUT_JSON.read_text(encoding="utf-8"))["tools"]:
        for value in (tool["min"], tool["max"]):
            disp = _apply_any(verts, tool, value) - verts
            slope = np.linalg.norm(disp[adj.row] - disp[adj.col], axis=1) / edge
            assert slope.max() < 0.6, (tool["id"], value, slope.max())


class Skip(Exception):
    """Yerel model yoksa testi başarısız saymadan atla."""


def _require_flame():
    if not FLAME_PKL.is_file():
        raise Skip("flame2023_Open.pkl yok")


def _grid():
    """X ekseninde simetrik 6x6 düzlem ve üçgenleri."""
    vertices = np.array(
        [(x - 2.5, y - 2.5, 0.0) for y in range(6) for x in range(6)],
        dtype=np.float64,
    )
    faces = []
    for y in range(5):
        for x in range(5):
            a = y * 6 + x
            faces.extend(((a, a + 1, a + 6), (a + 1, a + 7, a + 6)))
    region = np.array(
        [y * 6 + x for y in range(1, 5) for x in range(1, 5)],
        dtype=np.int64,
    )
    return vertices, np.asarray(faces, dtype=np.int64), region


def test_anchor_table():
    table = nose_anchor_table()
    assert table["landmarks"].dtype == np.int64
    assert table["landmarks"].shape == (13,)
    np.testing.assert_array_equal(
        table["landmarks"], NOSE_LANDMARKS + NOSE_BASE_LANDMARKS
    )
    assert table["face_idx"].shape == (13,)
    assert table["face_idx"].dtype == np.int64
    assert np.all((table["face_idx"] >= 0) & (table["face_idx"] < 9976))
    assert table["bary"].shape == (13, 3)
    assert table["bary"].dtype == np.float64
    assert np.isfinite(table["bary"]).all()
    assert np.all(table["bary"] >= -1e-6)
    np.testing.assert_allclose(
        table["bary"].sum(axis=1), 1.0, atol=1e-6, rtol=0
    )


def test_grid_neighbors_and_boundary():
    vertices, faces, region = _grid()
    adjacency = vertex_neighbors(faces, len(vertices))
    assert sparse.isspmatrix_csr(adjacency)
    assert adjacency.dtype == np.bool_
    assert (adjacency != adjacency.T).nnz == 0
    assert not adjacency.diagonal().any()
    assert adjacency[0, 1] and adjacency[0, 6]
    assert not adjacency[0, 7]

    ring = boundary_ring(region, faces, len(vertices))
    assert ring.dtype == np.int64 and ring.size > 0
    assert np.intersect1d(ring, region).size == 0
    np.testing.assert_array_equal(ring, np.unique(ring))

    # Beklenen halkayı seyrek komşuluk uygulamasından bağımsız hesapla.
    inside = set(region.tolist())
    expected = set()
    for triangle in faces:
        edges = (
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        )
        for a, b in edges:
            if a in inside and b not in inside:
                expected.add(int(b))
            if b in inside and a not in inside:
                expected.add(int(a))
    np.testing.assert_array_equal(ring, sorted(expected))


def test_grid_laplacian():
    vertices, faces, region = _grid()
    idx = region[::-1]  # Satır ve sütun sırası sıralı olmak zorunda değil.
    matrix = laplacian(idx, faces, len(vertices))
    assert sparse.isspmatrix_csr(matrix) and matrix.dtype == np.float64
    assert matrix.shape == (len(idx), len(idx))
    np.testing.assert_array_equal(
        np.asarray(matrix.sum(axis=1)).ravel(), 0.0
    )

    expected = np.zeros(matrix.shape, dtype=np.float64)
    positions = {int(vertex): i for i, vertex in enumerate(idx)}
    for triangle in faces:
        edges = (
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        )
        for a, b in edges:
            if a in positions and b in positions and a != b:
                expected[positions[a], positions[b]] = -1.0
                expected[positions[b], positions[a]] = -1.0
    degree = -expected.sum(axis=1)
    np.fill_diagonal(expected, degree)
    np.testing.assert_array_equal(matrix.diagonal(), degree)
    np.testing.assert_array_equal(matrix.toarray(), expected)


def test_grid_soft_weights():
    vertices, faces, region = _grid()
    weights = soft_weights(region, faces, len(vertices))
    assert weights.shape == region.shape and weights.dtype == np.float64
    assert np.all((weights > 0) & (weights <= 1))
    assert np.any(weights < 1)

    # 4x4 iç bölgenin çevresi dış halkaya bir, merkezdeki 2x2 iki kenar uzak.
    expected = np.array(
        [
            2 / 3 if x in (2, 3) and y in (2, 3) else 1 / 3
            for y in range(1, 5)
            for x in range(1, 5)
        ]
    )
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_allclose(
        soft_weights(region[::-1], faces, len(vertices)), expected[::-1]
    )
    np.testing.assert_array_equal(
        soft_weights(region, faces, len(vertices), 1), 1.0
    )
    np.testing.assert_allclose(
        soft_weights(region, faces, len(vertices), 2),
        np.minimum(expected * 1.5, 1.0),
    )

    # Dış sınırı olmayan bileşende tam ağırlık kullanılır.
    np.testing.assert_array_equal(
        soft_weights(np.arange(len(vertices)), faces, len(vertices)), 1.0
    )


def test_grid_mirror():
    vertices, _, _ = _grid()
    # Seyrek ve karışık global numaralar, yerel/global indis karışmasını yakalar.
    idx = np.array(
        [29, 6, 28, 7, 27, 8, 26, 9, 25, 10, 24, 11],
        dtype=np.int64,
    )
    mapping = mirror_map(vertices, idx)
    expected = (idx // 6) * 6 + (5 - idx % 6)
    assert mapping.dtype == np.int64
    np.testing.assert_array_equal(mapping, expected)
    assert mirror_reciprocity(vertices, idx, mapping) == 1.0
    mirrored = vertices[idx].copy()
    mirrored[:, 0] *= -1.0
    np.testing.assert_array_equal(vertices[mapping], mirrored)


def test_flame_template_and_boundary():
    _require_flame()
    vertices, faces = flame_template()
    assert vertices.shape == (5023, 3) and vertices.dtype == np.float64
    assert faces.shape == (9976, 3) and faces.dtype == np.int64
    assert np.isfinite(vertices).all()
    assert np.all((faces >= 0) & (faces < N_VERTICES))
    idx = nose_vertices()
    assert len(idx) == 379
    boundary = nose_boundary()
    assert boundary.size > 0 and boundary.dtype == np.int64
    assert np.intersect1d(idx, boundary).size == 0
    np.testing.assert_array_equal(
        boundary, boundary_ring(idx, faces, len(vertices))
    )


def test_flame_laplacian_and_weights():
    _require_flame()
    matrix, idx = nose_laplacian()
    assert sparse.isspmatrix_csr(matrix) and matrix.dtype == np.float64
    assert matrix.shape == (len(idx), len(idx))
    assert np.max(np.abs(np.asarray(matrix.sum(axis=1)))) < 1e-9
    np.testing.assert_array_equal(
        idx, np.union1d(nose_vertices(), nose_boundary())
    )
    weights = nose_soft_weights()
    assert weights.shape == nose_vertices().shape
    assert np.all((weights > 0) & (weights <= 1))
    assert np.any(weights < 1) and np.any(weights == 1)


def test_flame_anchor_points():
    _require_flame()
    vertices, faces = flame_template()
    points = anchor_points(vertices, faces)
    assert points.shape == (13, 3) and points.dtype == np.float64
    assert np.isfinite(points).all()
    distances, _ = cKDTree(vertices[nose_vertices()]).query(points)
    assert np.all(distances < 15.0), distances


def test_flame_regions():
    _require_flame()
    vertices, _ = flame_template()
    regions = default_nose_regions()
    assert set(regions) == {
        "root", "dorsum", "tip", "alar_left", "alar_right", "columella"
    }
    for name, idx in regions.items():
        assert idx.size > 0, name
        assert idx.dtype == np.int64
        assert np.isin(idx, nose_vertices()).all(), name
    assert np.intersect1d(regions["tip"], regions["columella"]).size == 0
    assert np.intersect1d(regions["dorsum"], regions["root"]).size == 0
    assert np.intersect1d(regions["dorsum"], regions["tip"]).size == 0
    assert vertices[regions["alar_left"], 0].mean() > 0
    assert vertices[regions["alar_right"], 0].mean() < 0
    left, right = len(regions["alar_left"]), len(regions["alar_right"])
    assert abs(left - right) <= 0.2 * max(left, right), (left, right)  # kabaca simetrik


def test_flame_mirror():
    _require_flame()
    vertices, _ = flame_template()
    idx = nose_vertices()
    mapping = nose_mirror_map()
    assert mapping.shape == idx.shape and mapping.dtype == np.int64
    assert np.isin(mapping, idx).all()
    assert mirror_reciprocity(vertices, idx, mapping) >= 0.8
    mirrored = vertices[idx].copy()
    mirrored[:, 0] *= -1.0
    assert np.linalg.norm(mirrored - vertices[mapping], axis=1).mean() < 2.0


# ----------------------------------------------------------------------------- İP 2: silüet ve çapalar

SHIFT_MM = np.array([0.0, -1.0, 2.5])  # "fit" burnu gerçeğe göre bu kadar kaymış (iki yandan da görünür)


def _synthetic_case(yaws: dict[str, float]):
    """Gerçek kafa = ortalama FLAME; fit = burnu SHIFT_MM kaymış kopya. Kameralar ve render'lar kusursuz."""
    from vision.fit.pose import default_K, yaw_rotation
    from vision.fit.result import Camera, FitResult
    from vision.fit.tests.render import render

    gt, faces = flame_template()
    idx = nose_vertices()
    w = nose_soft_weights()
    fit_v = gt.copy()
    fit_v[idx] += w[:, None] * SHIFT_MM
    center = gt[idx].mean(0)
    W = H = 900
    K = default_K(W, H)
    K[0, 0] = K[1, 1] = 2.5 * H  # burun kadrajın büyük kısmını kaplasın (gerçek fotoğrafta ~1 mm ≈ 6 px)
    cams, images = {}, {}
    for key, yaw in yaws.items():
        R = yaw_rotation(yaw)
        cams[key] = Camera(K, R, -R @ center + np.array([0.0, 0.0, 450.0]), (W, H))
        images[key] = render(gt, faces, cams[key])
    fit = FitResult(fit_v.astype(np.float32), faces.astype(np.int32), cams, np.zeros(1), 1.0)
    return gt, fit, images


def _fake_face(cam, X):
    from vision.landmarks import FaceResult

    points = np.zeros((478, 3), dtype=np.float32)
    uv = cam.project(X)
    points[list(NOSE_LANDMARKS + NOSE_BASE_LANDMARKS), 0] = uv[:, 0] / cam.size[0]
    points[list(NOSE_LANDMARKS + NOSE_BASE_LANDMARKS), 1] = uv[:, 1] / cam.size[1]
    return FaceResult(points, 0.0, 0.0, 0.0, 1)


def _dist_to_segments(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p[:, None] - a) * ab).sum(2) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(p[:, None] - (a + t[..., None] * ab), axis=2).min(1)


def _silhouette_error(gt, fit, targets, key):
    """Medyan uzaklık, px: (çıkarılan noktalar, fit modelinin dış hattı) → gerçek kafanın dış hat eğrisi.

    Yalnız burun ağırlığı ~1 olan (katı kaymış) bölge sayılır; kenar arama yalnız normal yönünde
    düzelttiği için ölçü eğriye uzaklıktır, vertex eşlemesi değil.
    """
    from vision.nose.silhouette import nose_contour_edges

    cam = fit.cameras[key]
    sil = targets["silhouette"][key]
    w = np.zeros(N_VERTICES)
    w[nose_vertices()] = nose_soft_weights()
    keep = w[sil["vid"]] > 0.95
    assert keep.sum() >= 5, f"{key}: değerlendirilecek nokta az ({keep.sum()})"
    # gerçek kafanın bütün dış hat kenarları (görünürlük süzmesi olmadan): kenar arama doğruysa
    # çıkarılan nokta bunlardan birinin üstündedir
    e = nose_contour_edges(gt, fit.faces, cam, visible_only=False)
    a, b = cam.project(gt[e[:, 0]]), cam.project(gt[e[:, 1]])
    got = _dist_to_segments(sil["uv"][keep], a, b)
    model = _dist_to_segments(sil["model_uv"][keep], a, b)
    return float(np.median(got)), float(np.median(model))


def test_silhouette_synthetic():
    _require_flame()
    from vision.nose.silhouette import extract_targets

    gt, fit, images = _synthetic_case(
        {"right": 45.0, "left": -45.0, "right_profile": 90.0, "left_profile": -90.0}
    )
    targets = extract_targets(fit, images, {})
    assert set(targets["silhouette"]) == set(images), targets["skipped"]
    # plandaki bitiş ölçütü: profil < 2 px, ±45° < 4 px (bu render'da 1 mm ≈ 5 px); ölçüm 05.12:
    # sağ 3,8 / sol 1,3 / sağ profil 0,3 / sol profil 1,4 px, fit modelinin kendisi 7–8 px
    for key, limit in (("right", 4.0), ("left", 4.0), ("right_profile", 2.0), ("left_profile", 2.0)):
        got, model = _silhouette_error(gt, fit, targets, key)
        print(f"    {key}: hedef {got:.2f} px, model {model:.2f} px")
        assert got < limit and got < 0.5 * model, (key, got, model)
    assert targets["silhouette"]["right_profile"]["conf"] == 1.0
    assert targets["silhouette"]["right"]["conf"] < 0.5


def test_anchor_targets_weights():
    _require_flame()
    from vision.nose.silhouette import extract_targets

    gt, fit, images = _synthetic_case({"front": 0.0, "right": 45.0, "right_profile": 90.0})
    X = anchor_points(gt, fit.faces)
    faces = {k: _fake_face(cam, X) for k, cam in fit.cameras.items()}
    targets = extract_targets(fit, {"front": images["front"]}, faces)
    front, obl, prof = (targets["anchors"][k] for k in ("front", "right", "right_profile"))
    assert np.allclose(front["uv"], fit.cameras["front"].project(X), atol=0.05)
    assert (front["w"] == 1.0).all()
    ids = list(NOSE_LANDMARKS + NOSE_BASE_LANDMARKS)
    # sağ çapraz: orta hat (kök, sırt, uç) ve sağ kanat görünür
    for lmk in (168, 6, 4, 129, 98):
        assert obl["w"][ids.index(lmk)] > 0.5, (lmk, obl["w"])
    # sağ profil kişinin sağında: sol kanat (358, 326, 327) görünmez → 0; orta hat yandan görünür → 0
    for lmk in (358, 326, 327, 168):
        assert prof["w"][ids.index(lmk)] == 0.0, (lmk, prof["w"])
    assert prof["w"][ids.index(98)] > 0.5, prof["w"]


def test_profile_skipped_without_camera():
    _require_flame()
    from vision.nose.silhouette import extract_targets

    gt, fit, images = _synthetic_case({"right": 45.0})
    images["right_profile"] = images["right"]
    targets = extract_targets(fit, images, {})
    assert "right_profile" in targets["skipped"] and "right" in targets["silhouette"]


def test_nose_contour_visibility():
    """Önden dış hat yok denecek kadar az; profilde uzak kanat görünmez."""
    _require_flame()
    from vision.nose.silhouette import nose_contour

    gt, fit, _ = _synthetic_case({"right_profile": 90.0})
    vid = nose_contour(gt, fit.faces, fit.cameras["right_profile"])
    assert len(vid) >= 10
    left = gt[vid, 0] > 10.0  # kişinin solu (+X), uzak taraf
    assert left.sum() == 0, gt[vid[left]]


# ----------------------------------------------------------------------------- İP 3: burun çözücüsü

def _solver_case(changes: dict[str, float], noise_mm: float = 0.0, seed: int = 0):
    """Gerçek burun = ortalama FLAME + tools.json deformasyonları; fit = ortalama FLAME.

    Ön ve ±45° kameralar kusursuz; MediaPipe'ın 105 gömülü noktası gerçek kafadan izdüşürülür
    (çapalara isteğe bağlı gürültü, mm).
    """
    import json
    from pathlib import Path

    from vision.fit.pose import LandmarkEmbedding, default_K, yaw_rotation
    from vision.fit.result import Camera, FitResult
    from vision.landmarks import FaceResult

    tools_path = Path(__file__).resolve().parents[2] / "web" / "public" / "tools.json"
    tools = {t["id"]: t for t in json.loads(tools_path.read_text(encoding="utf-8"))["tools"]}
    base, faces = flame_template()
    gt = base.copy()
    for key, value in changes.items():
        gt = _apply_any(gt, tools[key], value)
    rng = np.random.default_rng(seed)
    W, H = 1536, 2048
    K = default_K(W, H)
    center = base[nose_vertices()].mean(0)
    emb = LandmarkEmbedding.load()
    P, A = emb.points(gt, faces), anchor_points(gt, faces)
    ids = list(NOSE_LANDMARKS + NOSE_BASE_LANDMARKS)
    cams, faces_mp = {}, {}
    for key, yaw in {"front": 0.0, "right": 45.0, "left": -45.0}.items():
        R = yaw_rotation(yaw)
        cam = Camera(K, R, -R @ center + np.array([0.0, 0.0, 450.0]), (W, H))
        pts = np.zeros((478, 3), dtype=np.float32)
        uv = cam.project(P)
        pts[emb.mp_idx, 0], pts[emb.mp_idx, 1] = uv[:, 0] / W, uv[:, 1] / H
        uv = cam.project(A) + rng.normal(0.0, noise_mm * 6.5, (len(ids), 2))  # ~6,5 px/mm
        pts[ids, 0], pts[ids, 1] = uv[:, 0] / W, uv[:, 1] / H
        cams[key], faces_mp[key] = cam, FaceResult(pts, 0.0, 0.0, 0.0, 1)
    fit = FitResult(base.astype(np.float32), faces.astype(np.int32), cams, np.zeros(1), 1.0)
    return gt, fit, faces_mp


def test_solver_recovers_synthetic_nose():
    """Bitiş ölçütü: bilinen deformasyonda burun vertex hatası en az yarıya iner, süre < 2 sn."""
    import time

    _require_flame()
    idx = nose_vertices()
    for changes, noise in (({"dorsal_hump": -3.0}, 0.0), ({"tip_projection": 3.0}, 0.0),
                           ({"tip_projection": 2.0, "dorsal_hump": 2.0}, 0.0), ({"tip_projection": 3.0}, 0.7)):
        gt, fit, faces_mp = _solver_case(changes, noise)
        t0 = time.perf_counter()
        out, ok = refine_nose_with_status(fit, {}, faces_mp)
        elapsed = time.perf_counter() - t0
        assert ok and elapsed < 2.0, (changes, ok, elapsed)
        moved = np.linalg.norm(fit.vertices[idx] - gt[idx], axis=1) > 0.3
        before = np.linalg.norm(fit.vertices[idx] - gt[idx], axis=1)[moved].mean()
        after = np.linalg.norm(out[idx] - gt[idx], axis=1)[moved].mean()
        print(f"    {changes} gürültü {noise}: {before:.2f} → {after:.2f} mm, {elapsed:.2f} sn")
        assert after < 0.6 * before, (changes, before, after)
        # sözleşme: maske dışı bit-birebir, sınır halkası sabit
        outside = np.setdiff1d(np.arange(N_VERTICES), idx)
        assert np.array_equal(out[outside], fit.vertices[outside])
        assert np.array_equal(out[nose_boundary()], fit.vertices[nose_boundary()])


def test_solver_symmetric():
    """Simetrik deformasyon simetrik ofset verir; tek taraf gürültüsü burnu yamultmaz."""
    _require_flame()
    idx = nose_vertices()
    pos = np.full(N_VERTICES, -1)
    pos[idx] = np.arange(len(idx))
    mirror = pos[nose_mirror_map()]
    gt, fit, faces_mp = _solver_case({"tip_projection": 3.0})
    out, ok = refine_nose_with_status(fit, {}, faces_mp)
    d = (out[idx] - fit.vertices[idx]).astype(np.float64)
    flipped = d[mirror] * np.array([-1.0, 1.0, 1.0])
    assert ok and np.abs(d - flipped).max() < 0.2, np.abs(d - flipped).max()
    # yalnız sağ çaprazda uç çapaları 2 mm yana kaymış (MediaPipe gürültüsü): orta hat x'te yarım mm'den az oynar
    gt, fit, faces_mp = _solver_case({})
    pts = faces_mp["right"].points.copy()
    for lmk in (195, 5, 4):
        pts[lmk, 0] += 2.0 * 5.9 / fit.cameras["right"].size[0]
    faces_mp["right"] = type(faces_mp["right"])(pts, 0.0, 0.0, 0.0, 1)
    out, ok = refine_nose_with_status(fit, {}, faces_mp)
    mid = np.abs(fit.vertices[idx, 0]) < 1.0
    assert ok and np.abs(out[idx][mid, 0] - fit.vertices[idx][mid, 0]).max() < 0.5


def test_solver_fallbacks():
    """Çapa yoksa ya da sonuç güvensizse no_nose: orijinal geometri, ok=False."""
    _require_flame()
    gt, fit, faces_mp = _solver_case({"tip_projection": 3.0})
    out, ok = refine_nose_with_status(fit, {}, {})  # hiç çapa yok
    assert not ok and np.array_equal(out, fit.vertices)
    # ters üçgen kalkanı: çözücünün çıktısı bir burun noktasını içeri katlarsa reddedilir
    with mock.patch.object(refine, "_flipped", lambda *a: 3):
        out, ok = refine_nose_with_status(fit, {}, faces_mp)
    assert not ok and np.array_equal(out, fit.vertices)
    # çapa hatası artarsa reddedilir
    with mock.patch.object(refine, "anchor_error_mm", side_effect=[1.0, 2.0]):
        out, ok = refine_nose_with_status(fit, {}, faces_mp)
    assert not ok and np.array_equal(out, fit.vertices)


def _with_profiles(gt, fit):
    """Ön kamerayı ±90° döndürüp profil kameraları ekle; ±45° ve profil render'larını döndür."""
    from vision.fit.pose import yaw_rotation
    from vision.fit.result import Camera
    from vision.fit.tests.render import render

    front = fit.cameras["front"]
    center = gt[nose_vertices()].mean(0)
    for key, yaw in (("right_profile", 90.0), ("left_profile", -90.0)):
        R = yaw_rotation(yaw)
        fit.cameras[key] = Camera(front.K, R, -R @ center + np.array([0.0, 0.0, 450.0]), front.size)
    faces = fit.faces.astype(np.int64)
    return {k: render(gt, faces, cam) for k, cam in fit.cameras.items() if k != "front"}


def _profile_error(gt, verts) -> float:
    """Orta hat burun profili z(y) hatası, mm (jüri A3: burun profili)."""
    idx = nose_vertices()
    base = flame_template()[0]
    mid = np.abs(base[idx, 0]) < 1.5
    g, v = gt[idx][mid], np.asarray(verts, dtype=np.float64)[idx][mid]
    order = np.argsort(g[:, 1])
    return float(np.abs(np.interp(v[:, 1], g[order, 1], g[order, 2]) - v[:, 2]).mean())


def test_solver_silhouette_profile():
    """Aşama 2: profil silüeti, gürültülü çapalarla burun profilini düzeltir; ±45° silüeti kullanılmaz."""
    import time

    _require_flame()
    gt, fit, faces_mp = _solver_case({"tip_projection": 3.0}, noise_mm=0.7, seed=1)
    images = _with_profiles(gt, fit)
    anchors_only, ok0 = refine_nose_with_status(fit, {}, faces_mp)
    t0 = time.perf_counter()
    both, ok1 = refine_nose_with_status(fit, images, faces_mp)
    elapsed = time.perf_counter() - t0
    e0, e1 = _profile_error(gt, anchors_only), _profile_error(gt, both)
    print(f"    profil hatası: başlangıç {_profile_error(gt, fit.vertices):.2f}, yalnız çapa {e0:.2f}, "
          f"çapa + profil silüeti {e1:.2f} mm, {elapsed:.2f} sn")
    assert ok0 and ok1 and elapsed < 2.0
    assert e1 < 0.85 * e0, (e0, e1)
    # yalnız ±45° görüntü varsa silüet terimi devreye girmez: sonuç çapa çözümüyle aynı
    oblique = {k: images[k] for k in ("right", "left")}
    out, ok = refine_nose_with_status(fit, oblique, faces_mp)
    assert ok and np.array_equal(out, anchors_only)


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolu: "ı"
    import logging

    logging.disable(logging.WARNING)
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    passed = skipped = 0
    for test in tests:
        try:
            test()
        except Skip as exc:
            skipped += 1
            print(f"atlandı  {test.__name__} ({exc})")
        else:
            passed += 1
            print(f"ok  {test.__name__}")
    print(f"{passed} geçti, {skipped} atlandı")
