"""Burun araçlarının deformasyon tanımını üretir → web/public/tools.json (SOZLESME.md Bölüm 4).

FLAME topolojisi sabit: vertex listesi ve ağırlıklar ortalama FLAME kafasında (mm, orijin göz
bebekleri ortası) bir kez hesaplanır, her kişinin kafasında aynı numaralara uygulanır.

Şimdilik geometrisi olan tek araç `dorsal_hump`. Diğer 5 araç kaydırıcılar arayüzde görünsün
diye yalnız üst bilgiyle yazılır (vertices yok → web tarafı onları atlar).

Çalıştırma: python -m vision.nose.make_tools [çıktı.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from vision.nose.masks import EMBEDDING_NPZ, nose_vertices

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "web" / "public" / "tools.json"

# Burun sırtı orta çizgisi boyunca MediaPipe çapaları: kök (168) → uç (4)
DORSUM_LANDMARKS = (168, 6, 197, 195, 5, 4)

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


def build_tools(verts: np.ndarray, faces: np.ndarray) -> dict:
    geom = {"dorsal_hump": dorsal_hump(verts, faces)}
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
