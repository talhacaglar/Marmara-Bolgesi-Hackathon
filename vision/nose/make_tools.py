"""Burun araçlarının deformasyon tanımını üretir → web/public/tools.json (SOZLESME.md Bölüm 4).

FLAME topolojisi sabit: vertex listesi ve ağırlıklar ortalama FLAME kafasında (mm, orijin göz
bebekleri ortası) bir kez hesaplanır, her kişinin kafasında aynı numaralara uygulanır.

Ağırlıklar bölge ortasında 1, burun maskesinin sınırına doğru yumuşak (smoothstep) 0'a iner.
Genişlik araçları (tip_width, alar_base_width, dorsal_width) simetriktir: ağırlık sol yarıda
(+X) hesaplanır, sağa ayna eşlemesiyle kopyalanır; yön vertex başına ±0,5 X. Böylece değer
toplam genişlik değişimidir (her taraf yarısı kadar); ayna çiftleri eşit ve zıt hareket eder.

Çalıştırma: python -m vision.nose.make_tools [çıktı.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from vision.nose.masks import EMBEDDING_NPZ, boundary_ring, mirror_map, nose_vertices

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "web" / "public" / "tools.json"

# Burun sırtı orta çizgisi boyunca MediaPipe çapaları: kök (168) → uç (4)
DORSUM_LANDMARKS = (168, 6, 197, 195, 5, 4)
TIP, SUBNASALE, ALAR_BASE_LEFT = 4, 2, 327  # 327: kişinin solu (+X) kanat tabanı
BOUNDARY_FADE = 5.0  # mm: maske sınırından bu kadar içeride ağırlık tam açılır

TOOL_META = [
    dict(id="dorsal_hump", label="Burun sırtı kemeri", unit="mm", min=-4, max=2, step=0.1,
         view="right_profile", kind="translate"),
    dict(id="tip_projection", label="Burun ucu çıkıklığı", unit="mm", min=-4, max=4, step=0.1,
         view="right_profile", kind="translate"),
    dict(id="tip_rotation", label="Burun ucu kalkıklığı", unit="deg", min=-15, max=15, step=0.5,
         view="right_profile", kind="rotate"),
    dict(id="tip_width", label="Burun ucu genişliği", unit="mm", min=-3, max=1, step=0.1,
         view="front", kind="translate"),
    dict(id="alar_base_width", label="Kanat tabanı genişliği", unit="mm", min=-4, max=2, step=0.1,
         view="basal", kind="translate"),
    dict(id="dorsal_width", label="Burun sırtı genişliği", unit="mm", min=-2, max=2, step=0.1,
         view="front", kind="translate"),
]


def mean_flame() -> tuple[np.ndarray, np.ndarray]:
    """Ortalama FLAME vertex'leri (5023, 3, mm, orijin göz bebekleri ortası) ve yüzler."""
    import torch

    from vision.fit.flame import Flame

    flame = Flame()
    with torch.no_grad():
        return flame()[0].numpy().astype(np.float64), flame.faces


def landmark_points(verts: np.ndarray, faces: np.ndarray, ids) -> np.ndarray:
    """MediaPipe numaralarının FLAME yüzeyindeki noktaları (barisentrik gömme)."""
    emb = np.load(EMBEDDING_NPZ)
    order = list(emb["landmark_indices"])
    pts = []
    for lid in ids:
        i = order.index(lid)
        tri = verts[faces[emb["lmk_face_idx"][i]]]
        pts.append((tri * emb["lmk_b_coords"][i][:, None]).sum(0))
    return np.asarray(pts)


def dorsal_hump(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Burun sırtı: orta çizgide, kök ile uç arasında, burnun üst-ön yüzü; +Z yönünde."""
    line = landmark_points(verts, faces, DORSUM_LANDMARKS)  # y azalan sırada
    y_root, y_tip = line[0, 1], line[-1, 1]
    idx = nose_vertices()
    p = verts[idx]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Kök→uç boyunca 0..1; kemer ortada en yüksek, iki uçta sıfıra iner (kök ve uç oynamaz)
    s = np.clip((y_root - y) / (y_root - y_tip), 0.0, 1.0)
    w_len = np.sin(np.pi * s) ** 2
    # Orta çizgiden yana doğru yumuşak düşüş
    w_side = np.exp(-(x / 6.0) ** 2)
    # Yalnız üst-ön yüz: orta çizgi profilinin (aynı y'de) en çok birkaç mm gerisi
    z_line = np.interp(-y, -line[:, 1], line[:, 2])
    depth = np.clip(z_line - z, 0.0, None)
    w_depth = np.exp(-(depth / 4.0) ** 2)

    w = w_len * w_side * w_depth
    w /= w.max()  # en büyük ağırlık = 1 (çapa)
    keep = w >= 0.01
    weights = np.round(w[keep], 3)
    weights[np.argmax(weights)] = 1.0
    return dict(vertices=[int(i) for i in idx[keep]], weights=[float(v) for v in weights],
                direction=[0, 0, 1])


def smoothstep(x, a: float, b: float) -> np.ndarray:
    """a'da 0, b'de 1, arada türevi sürekli geçiş (a > b ise ters yön)."""
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bump(d, r_full: float, r_zero: float) -> np.ndarray:
    """Mesafe r_full'a kadar 1, r_zero'da yumuşakça 0."""
    return smoothstep(d, r_zero, r_full)


def boundary_fade(verts: np.ndarray, faces: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Maskenin dış sınır halkasına mesafeye göre 0→1 çarpan; sınırda basamak olmaz."""
    ring = boundary_ring(idx, faces, len(verts))
    dist, _ = cKDTree(verts[ring]).query(verts[idx])
    return smoothstep(dist, 0.0, BOUNDARY_FADE)


def _pack(idx: np.ndarray, w: np.ndarray, direction=None) -> dict:
    """En büyük ağırlığı 1'e ölçekle, ihmal edilebilirleri at, 3 haneye yuvarla."""
    w = w / w.max()
    keep = w >= 0.01
    weights = np.round(w[keep], 3)
    weights[weights >= 0.999] = 1.0
    out = dict(vertices=[int(i) for i in idx[keep]], weights=[float(v) for v in weights])
    if isinstance(direction, np.ndarray):
        out["direction"] = [[float(c) for c in d] for d in direction[keep]]
    elif direction is not None:
        out["direction"] = direction
    return out


def _symmetric(verts: np.ndarray, idx: np.ndarray, w_left: np.ndarray) -> dict:
    """Sol yarıdaki (+X) ağırlığı sağa aynala; yön ±0,5 X (değer = toplam genişlik değişimi)."""
    x = verts[idx, 0]
    pos = {int(v): k for k, v in enumerate(idx)}
    mirror = np.array([pos[int(m)] for m in mirror_map(verts, idx)])
    w = np.where(x > 0, w_left, w_left[mirror])
    direction = np.zeros((len(idx), 3))
    direction[:, 0] = 0.5 * np.sign(x)
    return _pack(idx, w, direction)


def tip_projection(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Burun ucu (4) çevresi, +Z: uç öne/geri, sırt ve kanatlar yumuşak geçişle izler."""
    idx = nose_vertices()
    tip = landmark_points(verts, faces, [TIP])[0]
    d = np.linalg.norm(verts[idx] - tip, axis=1)
    w = bump(d, 4.0, 18.0) * boundary_fade(verts, faces, idx)
    return _pack(idx, w, [0, 0, 1])


def tip_rotation(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Uç + kolumella + uç altı lobül subnazale (2) etrafında döner; + = uç yukarı."""
    idx = nose_vertices()
    tip, sn = landmark_points(verts, faces, [TIP, SUBNASALE])
    d = np.linalg.norm(verts[idx] - 0.5 * (tip + sn), axis=1)  # lobül ortasına mesafe
    w = bump(d, 8.0, 18.0) * boundary_fade(verts, faces, idx)
    # Rodrigues, eksen -X: pozitif açı pivotun önündeki noktaları yukarı kaldırır
    pivot = [round(float(c), 2) for c in sn]
    return {**_pack(idx, w), "pivot": pivot, "axis": [-1, 0, 0]}


def tip_width(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Uç lobülünün yan kubbeleri (sol/sağ), ±X simetrik; orta çizgi kıpırdamaz."""
    idx = nose_vertices()
    tip = landmark_points(verts, faces, [TIP])[0]
    p = verts[idx]
    dome = tip + np.array([5.0, 0.0, -2.5])  # sol uç kubbesi
    d = np.linalg.norm(p - dome, axis=1)
    w = bump(d, 3.0, 10.0) * smoothstep(p[:, 0], 0.0, 3.0) * boundary_fade(verts, faces, idx)
    return _symmetric(verts, idx, w)


def alar_base_width(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Kanat tabanları (327/98 çevresi), ±X simetrik."""
    idx = nose_vertices()
    base = landmark_points(verts, faces, [ALAR_BASE_LEFT])[0]
    p = verts[idx]
    center = base + np.array([-1.0, 5.0, 3.0])  # maskenin içinde, kanat kıvrımının üstü
    d = np.linalg.norm(p - center, axis=1)
    w = bump(d, 3.0, 14.0) * smoothstep(p[:, 0], 3.0, 9.0) * boundary_fade(verts, faces, idx)
    return _symmetric(verts, idx, w)


def dorsal_width(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Burun sırtının yan duvarları, kök ile uç arası, ±X simetrik."""
    line = landmark_points(verts, faces, DORSUM_LANDMARKS)
    y_root, y_tip = line[0, 1], line[-1, 1]
    idx = nose_vertices()
    p = verts[idx]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    s = np.clip((y_root - y) / (y_root - y_tip), 0.0, 1.0)
    w_len = smoothstep(s, 0.05, 0.3) * smoothstep(s, 0.9, 0.65)
    w_side = smoothstep(x, 0.0, 3.0) * smoothstep(x, 11.0, 6.0)
    z_line = np.interp(-y, -line[:, 1], line[:, 2])
    w_depth = smoothstep(z_line - z, 9.0, 4.0)
    w = w_len * w_side * w_depth * boundary_fade(verts, faces, idx)
    return _symmetric(verts, idx, w)


def build_tools(verts: np.ndarray, faces: np.ndarray) -> dict:
    makers = dict(dorsal_hump=dorsal_hump, tip_projection=tip_projection,
                  tip_rotation=tip_rotation, tip_width=tip_width,
                  alar_base_width=alar_base_width, dorsal_width=dorsal_width)
    geom = {k: f(verts, faces) for k, f in makers.items()}
    return {"version": 1, "tools": [{**meta, **geom.get(meta["id"], {})} for meta in TOOL_META]}


def main(out: str | Path = OUT_JSON) -> None:
    verts, faces = mean_flame()
    data = build_tools(verts, faces)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for t in data["tools"]:
        print(f"{t['id']}: {len(t.get('vertices', []))} vertex")
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT_JSON)
