"""Single-mesh GLB export conforming to SOZLESME.md §2 (_FLAME_ID + 2048 JPEG)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .uv_geometry import UVLayout, compute_seam_aware_normals


def _encode_jpeg_pil(texture_rgb: np.ndarray, jpeg_quality: int) -> Image.Image:
    pil_rgb = Image.fromarray(np.clip(texture_rgb, 0, 255).astype(np.uint8), mode="RGB")
    jpg_buf = io.BytesIO()
    pil_rgb.save(jpg_buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    jpg_buf.seek(0)
    jpg_image = Image.open(jpg_buf)
    jpg_image.load()
    return jpg_image


def export_textured_glb(
    verts: np.ndarray,
    faces: np.ndarray,
    layout: UVLayout,
    texture_rgb: np.ndarray,
    out_glb_path: str | Path,
    jpeg_quality: int = 90,
    hair_mesh: dict | None = None,
) -> Path:
    """Export FLAME GLB with `_FLAME_ID` attribute, embedded JPEG texture, and optional 3D hair shell."""
    out_path = Path(out_glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verts_f32 = np.asarray(verts, dtype=np.float32)
    faces_i32 = np.asarray(faces, dtype=np.int32)
    flame_id = layout.flame_id.astype(np.int32)

    split_verts = verts_f32[flame_id]
    topo_normals = compute_seam_aware_normals(verts_f32, faces_i32)
    split_normals = topo_normals[flame_id]

    jpg_image = _encode_jpeg_pil(texture_rgb, jpeg_quality)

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

    if hair_mesh is not None and len(hair_mesh.get("verts", [])) > 0 and len(hair_mesh.get("faces", [])) > 0:
        h_verts = np.asarray(hair_mesh["verts"], dtype=np.float32)
        h_faces = np.asarray(hair_mesh["faces"], dtype=np.int32)
        h_uv = np.asarray(hair_mesh["uv"], dtype=np.float32)
        h_norms = hair_mesh.get("normals")
        if h_norms is None:
            h_norms = compute_seam_aware_normals(h_verts, h_faces)
        else:
            h_norms = np.asarray(h_norms, dtype=np.float32)

        h_jpg = _encode_jpeg_pil(hair_mesh["texture_rgb"], max(82, int(jpeg_quality) - 4))
        hair_mat = trimesh.visual.material.PBRMaterial(
            name="hair_shell_material",
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            baseColorTexture=h_jpg,
            metallicFactor=0.0,
            roughnessFactor=0.88,
            doubleSided=True,
        )
        h_mesh = trimesh.Trimesh(
            vertices=h_verts,
            faces=h_faces,
            vertex_normals=h_norms,
            process=False,
            visual=trimesh.visual.TextureVisuals(
                uv=h_uv,
                material=hair_mat,
            ),
        )
        scene = trimesh.Scene()
        scene.add_geometry(mesh, node_name="flame_head", geom_name="flame_head")
        scene.add_geometry(h_mesh, node_name="hair_shell", geom_name="hair_shell")
        glb_bytes = scene.export(file_type="glb")
    else:
        glb_bytes = mesh.export(file_type="glb")

    out_path.write_bytes(glb_bytes)
    return out_path
