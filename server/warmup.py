"""S18 pre-test warmup script eliminating CUDA/MediaPipe/FLAME/UV cold-start latency.

Usage:
  # Warm a running FastAPI server (recommended before 12:30 test window):
  python -m server.warmup --url http://127.0.0.1:8000 --person data/kisiA

  # Run standalone local runtime warmup & readiness check:
  python -m server.warmup --local [--person data/kisiA] [--mode safe]
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from .checks import FaceInspector
from .media import is_image_filename, is_video_filename
from .mode import resolve_pipeline_mode

REPO_ROOT = Path(__file__).resolve().parent.parent


def warmup_local_runtime(
    *,
    assets_dir: Path,
    cache_dir: Path,
    web_dir: Path,
    inspector: FaceInspector | None = None,
    texture_size: int = 2048,
) -> dict[str, Any]:
    """Warm up local models, CUDA lazy-loaded kernels, UV cache, and tools.json."""
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "assets_dir": str(assets_dir),
        "timings_s": {},
        "cuda": {"available": False, "gpu": None, "warmed": False},
        "mediapipe": {},
        "flame_loaded": False,
        "uv_layout_warmed": False,
        "tools_json": {"present": False, "count": 0},
    }

    # 1. CUDA lazy-loading warmup (NVIDIA CUDA 12.3+ defers kernel loading until first op)
    t_cuda = time.perf_counter()
    try:
        import torch

        if torch.cuda.is_available():
            report["cuda"]["available"] = True
            report["cuda"]["gpu"] = torch.cuda.get_device_name(0)
            a = torch.randn((512, 512), device="cuda", dtype=torch.float32)
            b = torch.randn((512, 512), device="cuda", dtype=torch.float32)
            _ = a @ b
            torch.cuda.synchronize()
            report["cuda"]["warmed"] = True
    except Exception as exc:
        report["cuda"]["error"] = str(exc)
    report["timings_s"]["cuda"] = round(time.perf_counter() - t_cuda, 3)

    # 2. MediaPipe FaceLandmarker + Selfie Multiclass warmup
    t_mp = time.perf_counter()
    try:
        insp = inspector if inspector is not None else FaceInspector(assets_dir)
        report["mediapipe"] = insp.warmup()
    except Exception as exc:
        report["mediapipe"] = {"error": str(exc)}
    report["timings_s"]["mediapipe"] = round(time.perf_counter() - t_mp, 3)

    # 3. FLAME 2023 Open preload (geometry cache or nosetools template fallback)
    t_flame = time.perf_counter()
    try:
        if (assets_dir / "flame2023_Open.pkl").exists() and (assets_dir / "FLAME_masks.pkl").exists():
            if (assets_dir / "mediapipe_landmark_embedding.npz").exists():
                try:
                    from geometry.flame import get_flame_model

                    _ = get_flame_model(assets_dir)
                    report["flame_loaded"] = True
                except Exception:
                    from nosetools.geometry_ops import load_flame_template

                    _ = load_flame_template(assets_dir)
                    report["flame_loaded"] = True
            else:
                from nosetools.geometry_ops import load_flame_template

                _ = load_flame_template(assets_dir)
                report["flame_loaded"] = True
    except Exception as exc:
        report["flame_error"] = str(exc)
    report["timings_s"]["flame"] = round(time.perf_counter() - t_flame, 3)

    # 4. UV rasterization LUT cache (flame_uv.npz -> jobs/_cache/uv_layout_2048.npz)
    t_uv = time.perf_counter()
    try:
        if (assets_dir / "flame_uv.npz").exists():
            from texture.uv_geometry import load_uv_layout

            load_uv_layout(assets_dir, size=texture_size, cache_dir=cache_dir)
            report["uv_layout_warmed"] = True
    except Exception as exc:
        report["uv_error"] = str(exc)
    report["timings_s"]["uv_layout"] = round(time.perf_counter() - t_uv, 3)

    # 4b. MoGe-2 depth/normal model preload (eliminates ~2s cold start on first job)
    t_moge = time.perf_counter()
    report["moge_loaded"] = False
    try:
        from geometry.dense_refine import get_moge_model

        bundle = get_moge_model(assets_dir)
        report["moge_loaded"] = bundle is not None
    except Exception as exc:
        report["moge_error"] = str(exc)
    report["timings_s"]["moge"] = round(time.perf_counter() - t_moge, 3)

    # 5. Verify web/tools.json availability & tool count
    tools_path = web_dir / "tools.json"
    if tools_path.exists():
        try:
            spec = json.loads(tools_path.read_text(encoding="utf-8"))
            tools = spec.get("tools", [])
            report["tools_json"] = {
                "present": True,
                "version": spec.get("version"),
                "count": len(tools),
                "core_count": sum(1 for t in tools if t.get("level") == "temel"),
                "extra_count": sum(1 for t in tools if t.get("level") == "ek"),
            }
        except Exception as exc:
            report["tools_json"] = {"present": True, "error": str(exc), "count": 0}

    report["total_s"] = round(time.perf_counter() - t0, 3)
    return report


def _encode_multipart(files: list[tuple[str, str, bytes]]) -> tuple[bytes, str]:
    """Encode multipart/form-data payload using stdlib only (no external HTTP deps)."""
    boundary = f"----WarmupBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for field_name, filename, data in files:
        ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        header = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
        chunks.append(header)
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _http_json(url: str, *, method: str = "GET", body: bytes | None = None, content_type: str | None = None, timeout: float = 30.0) -> dict[str, Any]:
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def warmup_remote_server(base_url: str, person_dir: Path | None = None, poll_timeout_s: float = 180.0) -> dict[str, Any]:
    """Verify live FastAPI server health and optionally run a full warm-pass job on `person_dir`."""
    url = base_url.rstrip("/")
    health = _http_json(f"{url}/api/health", timeout=15.0)
    tools = _http_json(f"{url}/tools.json", timeout=15.0)
    result: dict[str, Any] = {
        "url": url,
        "health": health,
        "tools_count": len(tools.get("tools", [])),
    }

    if person_dir is not None:
        files_payload: list[tuple[str, str, bytes]] = []
        for p in sorted(person_dir.iterdir()):
            if not p.is_file():
                continue
            if is_image_filename(p.name) or is_video_filename(p.name):
                files_payload.append(("files", p.name, p.read_bytes()))
        if not files_payload:
            raise FileNotFoundError(f"Isınma klasöründe fotoğraf/video bulunamadı: {person_dir}")

        t_job = time.perf_counter()
        body, ctype = _encode_multipart(files_payload)
        created = _http_json(f"{url}/api/jobs", method="POST", body=body, content_type=ctype, timeout=30.0)
        job_id = created["job_id"]

        deadline = time.perf_counter() + poll_timeout_s
        status_payload: dict[str, Any] = {}
        while time.perf_counter() < deadline:
            status_payload = _http_json(f"{url}/api/jobs/{job_id}", timeout=15.0)
            if status_payload.get("status") in {"done", "error"}:
                break
            time.sleep(0.5)

        result["dry_run"] = {
            "job_id": job_id,
            "status": status_payload.get("status"),
            "level": status_payload.get("level"),
            "mode": status_payload.get("mode"),
            "elapsed_s": status_payload.get("elapsed_s"),
            "wall_s": round(time.perf_counter() - t_job, 2),
            "stages": status_payload.get("stages", []),
            "warnings": status_payload.get("warnings", []),
            "error": status_payload.get("error"),
        }
        if status_payload.get("status") != "done":
            raise RuntimeError(f"Sunucu ısınma turu başarısız: {status_payload.get('error') or status_payload}")

    return result


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="S18 ısınma ve hazırlık doğrulama betiği.")
    parser.add_argument("--url", default=None, help="Çalışan sunucu adresi (ör. http://127.0.0.1:8000)")
    parser.add_argument("--local", action="store_true", help="Yerel süreç içi ısınma ve varlık kontrolü çalıştır")
    parser.add_argument("--person", type=Path, default=None, help="İsteğe bağlı sıcak tur klasörü (ör. data/kisiA)")
    parser.add_argument("--mode", choices=["quality", "safe"], default=None, help="Yerel sıcak tur modu")
    parser.add_argument("--assets", type=Path, default=Path(os.environ.get("ASSETS_DIR", str(REPO_ROOT / "assets"))))
    parser.add_argument("--jobs", type=Path, default=Path(os.environ.get("JOBS_DIR", str(REPO_ROOT / "jobs"))))
    parser.add_argument("--web", type=Path, default=Path(os.environ.get("WEB_DIR", str(REPO_ROOT / "web"))))
    args = parser.parse_args(argv)

    if args.url and not args.local:
        res = warmup_remote_server(args.url, person_dir=args.person)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    cfg = resolve_pipeline_mode(args.mode)
    res = warmup_local_runtime(
        assets_dir=args.assets,
        cache_dir=args.jobs / "_cache",
        web_dir=args.web,
        texture_size=cfg.texture_size,
    )
    res["mode"] = cfg.to_dict()

    if args.person is not None:
        from .cli import run_cli_pipeline

        dry_out = args.jobs / "_warmup_dry_run"
        res["dry_run"] = run_cli_pipeline(
            input_dir=args.person,
            out_dir=dry_out,
            assets_dir=args.assets,
            cache_dir=args.jobs / "_cache",
            web_dir=args.web,
            mode=cfg.name,
        )

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
