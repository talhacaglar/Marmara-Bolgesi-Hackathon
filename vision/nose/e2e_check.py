"""Uçtan uca kontrol: /reconstruct'ın verdiği GLB'yi fit sonucuyla karşılaştırır (İP 4).

    curl -s -o data/e2e/out.glb -D data/e2e/out.h -X POST localhost:8000/reconstruct \
        -F front=@ön.jpg -F right=@sag.jpg -F left=@sol.jpg [-F right_profile=@p.jpg -F left_profile=@p.jpg]
    python -m vision.nose.e2e_check data/e2e/out.glb [--case data/e2e/case.pkl]

Yazar: `_FLAME_ID` var mı ve 5023 FLAME vertex'ini kapsıyor mu, UV dikişindeki kopyalar aynı konumda mı,
--case verilirse (debug_silhouette --cache ile aynı fotoğraflardan kaydedilmiş fit) burun dışı vertex'lerin
fit'le birebir aynı olup olmadığı ve burnun ne kadar oynadığı. Fit CPU'da da belirlenimci olduğundan
aynı fotoğraflarla kaydedilen fit, sunucudakiyle aynıdır.
"""
from __future__ import annotations

import argparse
import json
import pickle
import struct
import sys

import numpy as np

from .masks import N_VERTICES, nose_vertices

_TYPES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}
_DTYPES = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}


def read_glb(path: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """(POSITION, _FLAME_ID, glTF JSON) — tek mesh, tek primitive."""
    b = open(path, "rb").read()
    n_json = struct.unpack("<I", b[12:16])[0]
    gltf = json.loads(b[20:20 + n_json])
    blob = b[20 + n_json + 8:]

    def accessor(i: int) -> np.ndarray:
        a = gltf["accessors"][i]
        view = gltf["bufferViews"][a["bufferView"]]
        k = _TYPES[a["type"]]
        arr = np.frombuffer(blob, _DTYPES[a["componentType"]], a["count"] * k,
                            view.get("byteOffset", 0) + a.get("byteOffset", 0))
        return arr.reshape(a["count"], k) if k > 1 else arr

    attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
    if "_FLAME_ID" not in attrs:
        raise ValueError(f"GLB'de _FLAME_ID yok: {list(attrs)}")
    return accessor(attrs["POSITION"]), accessor(attrs["_FLAME_ID"]), gltf


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--case", help="debug_silhouette --cache ile kaydedilmiş fit (aynı fotoğraflar)")
    args = ap.parse_args()

    pos, fid, gltf = read_glb(args.glb)
    ids = np.rint(fid).astype(int)
    V = np.zeros((N_VERTICES, 3))
    V[ids] = pos
    seam = float(np.abs(pos - V[ids]).max())
    print(f"GLB vertex {len(pos)}, benzersiz FLAME id {len(np.unique(ids))}/{N_VERTICES}, "
          f"doku {[i.get('mimeType') for i in gltf.get('images', [])]}")
    print(f"dikiş kopyaları arası en büyük fark: {seam:.2e} mm")
    if args.case:
        fit = pickle.loads(open(args.case, "rb").read())["fit"]
        d = np.linalg.norm(V - np.asarray(fit.vertices, np.float64), axis=1)
        nose = np.zeros(N_VERTICES, bool)
        nose[nose_vertices()] = True
        print(f"burun dışı ({(~nose).sum()} vertex) en büyük fark: {d[~nose].max():.2e} mm")
        print(f"burun ({nose.sum()} vertex) fark: medyan {np.median(d[nose]):.2f}, en büyük {d[nose].max():.2f} mm")


if __name__ == "__main__":
    main()
