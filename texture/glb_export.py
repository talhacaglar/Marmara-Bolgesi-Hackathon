"""Single-mesh GLB export conforming to SOZLESME.md §2 (_FLAME_ID + 2048 JPEG)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .uv_geometry import UVLayout, compute_seam_aware_normals


def export_textured_glb(
    verts: np.ndarray,
    faces: np.ndarray,
    layout: UVLayout,
    texture_rgb: np.ndarray,
    out_glb_path: str | Path,
    jpeg_quality: int = 90,
) -> Path:
    """Export a single-mesh FLAME GLB with `_FLAME_ID` attribute and embedded JPEG texture."""
    out_path = Path(out_glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verts_f32 = np.asarray(verts, dtype=np.float32)
    faces_i32 = np.asarray(faces, dtype=np.int32)
    flame_id = layout.flame_id.astype(np.int32)

    split_verts = verts_f32[flame_id]
    topo_normals = compute_seam_aware_normals(verts_f32, faces_i32)
    split_normals = topo_normals[flame_id]

    # Encode texture explicitly as JPEG so trimesh embeds image/jpeg (~1.2 MB instead of ~9 MB PNG)
    pil_rgb = Image.fromarray(np.clip(texture_rgb, 0, 255).astype(np.uint8), mode="RGB")
    jpg_buf = io.BytesIO()
    pil_rgb.save(jpg_buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    jpg_buf.seek(0)
    jpg_image = Image.open(jpg_buf)
    jpg_image.load()

    material = trimesh.visual.material.PBRMaterial(
        name="flame_face_material",
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        baseColorTexture=jpg_image,
        metallicFactor=0.0,
        roughnessFactor=0.72,
    )

    mesh = trimesh.Trimesh(
        vertices=split_verts,
        faces=layout.ft.astype(np.int32),
        vertex_normals=split_normals,
        process=False,
        visual=trimesh.visual.TextureVisuals(
            uv=layout.vt.astype(np.float32),
            material=material,
        ),
    )
    # glTF 2.0 custom vertex attribute read by three.js as geometry.attributes._flame_id
    mesh.vertex_attributes["_FLAME_ID"] = flame_id.astype(np.float32)

    glb_bytes = mesh.export(file_type="glb")
    out_path.write_bytes(glb_bytes)
    return out_path
