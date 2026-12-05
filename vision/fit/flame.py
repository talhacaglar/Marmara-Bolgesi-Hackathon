"""FLAME 2023 Open: yükleme, şekil/ifade katsayılarından vertex üretme ve GLB yazma.

Sözleşmedeki kurallara göre çıktı mm cinsindendir, orijin iki göz bebeğinin ortasıdır,
eksenler FLAME ile aynıdır (+Y yukarı, +Z öne, +X kişinin soluna).

Şimdilik yalnız şekil ve ifade var; kafa pozu sözleşmede kameralarda tutulduğu için eklem
dönmeleri (LBS) yok. Çene açıklığı gerekirse buraya eklenir.

Ortalama kafayı yazmak için: .venv/bin/python -m vision.fit.flame data/flame_mean.glb
"""

from __future__ import annotations

import io
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

MODELS = Path(__file__).resolve().parent.parent / "models"
FLAME_PKL = MODELS / "flame2023_Open.pkl"
MASKS_PKL = MODELS / "FLAME_masks.pkl"
UV_NPZ = MODELS / "flame_uv.npz"

N_SHAPE = 300  # shapedirs'in ilk 300'ü şekil, son 100'ü ifade
N_EXPR = 100
SKIN_RGB = (224, 182, 160)  # doku yokken kullanılan düz ten rengi


def load_pickle(path: Path):
    # FLAME ve maskeleri resmî olarak yalnız pickle biçiminde dağıtılıyor. Dosyalar
    # flame.is.tue.mpg.de'den indirildi; içlerinde yalnız numpy ve scipy.sparse nesneleri var
    # (opcode'larla kontrol edildi). Başka kaynaktan gelen pkl'yi bununla açma.
    with open(path, "rb") as fh:
        return pickle.load(fh, encoding="latin1")


class Flame(torch.nn.Module):
    """FLAME şablonu + şekil ve ifade tabanları. Çıktı mm, orijin göz bebeklerinin ortası."""

    def __init__(self, device: str | torch.device = "cpu"):
        super().__init__()
        model = load_pickle(FLAME_PKL)
        masks = load_pickle(MASKS_PKL)
        f32 = dict(dtype=torch.float32)
        # FLAME metre cinsinden; mm'ye burada çeviriyoruz.
        self.register_buffer("v_template", torch.tensor(np.asarray(model["v_template"]) * 1000.0, **f32))
        dirs = np.asarray(model["shapedirs"]) * 1000.0
        self.register_buffer("shapedirs", torch.tensor(dirs[:, :, :N_SHAPE], **f32))
        self.register_buffer("exprdirs", torch.tensor(dirs[:, :, N_SHAPE:N_SHAPE + N_EXPR], **f32))
        self.faces = np.asarray(model["f"], dtype=np.int32)
        self.masks = {k: np.asarray(v, dtype=np.int64) for k, v in masks.items()}
        # Göz bebeği: her göz küresinin en önde (+Z) kalan vertex'i.
        tmpl = np.asarray(model["v_template"])
        self.pupils = {
            side: int(self.masks[f"{side}_eyeball"][np.argmax(tmpl[self.masks[f"{side}_eyeball"], 2])])
            for side in ("left", "right")
        }
        self.to(device)

    def forward(self, shape: torch.Tensor | None = None, expr: torch.Tensor | None = None) -> torch.Tensor:
        """(B, 300) şekil ve (B, 100) ifade katsayısından (B, 5023, 3) vertex, mm."""
        batch = next((x.shape[0] for x in (shape, expr) if x is not None), 1)
        v = self.v_template.expand(batch, -1, -1)
        if shape is not None:
            v = v + torch.einsum("bk,vck->bvc", shape, self.shapedirs[:, :, : shape.shape[1]])
        if expr is not None:
            v = v + torch.einsum("bk,vck->bvc", expr, self.exprdirs[:, :, : expr.shape[1]])
        origin = 0.5 * (v[:, self.pupils["left"]] + v[:, self.pupils["right"]])
        return v - origin[:, None, :]


@dataclass
class UvLayout:
    vt: np.ndarray        # (N, 2) v yukarı
    ft: np.ndarray        # (9976, 3)
    flame_id: np.ndarray  # (N,) uint16

    @classmethod
    def load(cls, path: Path = UV_NPZ) -> "UvLayout":
        d = np.load(path)
        return cls(d["vt"], d["ft"], d["flame_id"])


def to_glb(vertices: np.ndarray, texture: Image.Image | None = None, uv: UvLayout | None = None) -> bytes:
    """FLAME vertex'lerinden (5023, 3, mm) sözleşmeye uygun GLB üretir.

    UV dikişlerinde vertex'ler kopyalanır; her GLB vertex'inin FLAME numarası `_FLAME_ID`'de.
    Normaller FLAME topolojisinde hesaplanır, dikiş kopyaları aynı normali taşır (ışık çizgisi olmaz).
    """
    uv = uv or UvLayout.load()
    if texture is None:
        texture = Image.new("RGB", (256, 256), SKIN_RGB)
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices, np.float32)[uv.flame_id], faces=uv.ft, process=False)
    # Açık malzeme: metallicFactor yazılmazsa glTF 1 sayar (metalik/koyu görünür).
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=texture,
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.0,
        roughnessFactor=0.65,
        name="skin",
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv.vt, material=mat)
    # Alan ağırlıklı yüz normallerini FLAME vertex'inde topla, kopyalara aynı normali dağıt.
    tri = mesh.vertices[mesh.faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros((int(uv.flame_id.max()) + 1, 3))
    face_ids = uv.flame_id[mesh.faces]
    for corner in range(3):
        np.add.at(normals, face_ids[:, corner], face_n)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    np.divide(normals, lengths, out=normals, where=lengths > 0)
    mesh.vertex_normals = normals[uv.flame_id]
    # float32 tek bileşen: uint16 yazınca trimesh 4 bayt hizası için VEC2 üretiyor.
    # 5023'e kadar tam sayılar float32'de birebir korunur.
    mesh.vertex_attributes["_FLAME_ID"] = uv.flame_id.astype(np.float32)
    buf = io.BytesIO()
    mesh.export(buf, file_type="glb", include_normals=True)
    return buf.getvalue()


def main(out: str) -> None:
    flame = Flame()
    with torch.no_grad():
        v = flame()[0].numpy()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(to_glb(v))
    size = v.max(0) - v.min(0)
    print(f"{out}: {len(v)} vertex, boyut (mm) x={size[0]:.0f} y={size[1]:.0f} z={size[2]:.0f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/flame_mean.glb")
