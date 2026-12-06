"""Automated tests for S18 quality/safe mode flag, warmup script, and UI-independent CLI."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from nosetools.geometry_ops import DEFAULT_ASSETS_DIR, REPO_ROOT
from server.cli import (
    build_delivery_changes_json,
    discover_inputs_in_dir,
    run_cli_pipeline,
)
from server.mode import resolve_pipeline_mode
from server.warmup import warmup_local_runtime


def test_s18_mode_resolution() -> None:
    """Verify quality/safe presets, env vars, Turkish aliases, and validation."""
    old_mode = os.environ.pop("PIPELINE_MODE", None)
    old_safe_vid = os.environ.pop("SAFE_USE_VIDEO", None)
    try:
        q = resolve_pipeline_mode("quality")
        s = resolve_pipeline_mode("safe")
        assert q.name == "quality" and q.use_video is True and q.fit_timeout_s > s.fit_timeout_s
        assert s.name == "safe" and s.use_video is False and s.use_profiles is True

        assert resolve_pipeline_mode("kalite").name == "quality"
        assert resolve_pipeline_mode("güvenli").name == "safe"

        os.environ["PIPELINE_MODE"] = "safe"
        assert resolve_pipeline_mode().name == "safe"
        os.environ["SAFE_USE_VIDEO"] = "1"
        assert resolve_pipeline_mode().use_video is True

        bad_raised = False
        try:
            resolve_pipeline_mode("ultra_turbo")
        except ValueError:
            bad_raised = True
        assert bad_raised, "Invalid PIPELINE_MODE must raise ValueError"
    finally:
        if old_mode is not None:
            os.environ["PIPELINE_MODE"] = old_mode
        else:
            os.environ.pop("PIPELINE_MODE", None)
        if old_safe_vid is not None:
            os.environ["SAFE_USE_VIDEO"] = old_safe_vid
        else:
            os.environ.pop("SAFE_USE_VIDEO", None)


def test_s18_local_warmup_and_tools_json_check() -> None:
    """Verify local warmup preloads FLAME and validates 12-tool web/tools.json cleanly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        rep = warmup_local_runtime(
            assets_dir=DEFAULT_ASSETS_DIR,
            cache_dir=Path(tmpdir) / "_cache",
            web_dir=REPO_ROOT / "web",
        )
        assert rep["flame_loaded"] is True
        assert rep["tools_json"]["present"] is True
        assert rep["tools_json"]["count"] == 12
        assert rep["tools_json"]["core_count"] == 6
        assert rep["tools_json"]["extra_count"] == 6
        assert rep["total_s"] >= 0.0


def test_s18_cli_discovery_and_changes_json() -> None:
    """Verify CLI directory discovery and SOZLESME.md §5 changes.json schema."""
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        for fname in ("front.jpg", "right45.jpg", "left45.jpg", "right90.jpg", "turn.mp4"):
            (d / fname).write_bytes(b"stub")
        labeled, unlabeled, vid = discover_inputs_in_dir(d)
        assert set(labeled.keys()) == {"front", "right45", "left45", "right90"}
        assert unlabeled == []
        assert vid is not None and vid.name == "turn.mp4"

    payload = build_delivery_changes_json(
        web_dir=REPO_ROOT / "web",
        edits={"dorsal_hump": -2.5, "tip_rotation": 8.0},
        video_frames_used=9,
    )
    assert payload["version"] == 1
    assert payload["model"] == "model.glb"
    assert payload["order"] == ["linear", "rotation", "deviation"]
    assert payload["video"] == {"used": True, "frames": 9}
    assert len(payload["tools"]) == 12
    by_id = {t["id"]: t["value"] for t in payload["tools"]}
    assert by_id["dorsal_hump"] == -2.5
    assert by_id["tip_rotation"] == 8.0
    assert by_id["tip_projection"] == 0.0


def test_s18_cli_end_to_end_safe_and_quality_modes() -> None:
    """Verify CLI runs EXIF decode -> checks -> mode-gated video -> ladder -> delivery files without UI."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        in_dir = root / "person_p1"
        in_dir.mkdir()
        # Write 3 valid JPEGs + stub mp4
        for name in ("front.jpg", "right45.jpg", "left45.jpg"):
            img = Image.fromarray(np.full((128, 128, 3), 180, dtype=np.uint8))
            img.save(in_dir / name, format="JPEG")
        (in_dir / "head_turn.mp4").write_bytes(b"fake_mp4")

        captured_calls: list[dict] = []

        def fake_inspect(_insp, labeled_images=None, unlabeled_images=None):
            return {
                "assigned": labeled_images or {},
                "seg_masks": {},
                "warnings": [],
                "blocking": False,
            }

        def fake_extract(_vpath, _out_dir, **_kwargs):
            return [{"filename": "vf_00.jpg", "path": str(in_dir / "front.jpg")}]

        def fake_ladder(**kwargs):
            job_dir: Path = kwargs["job_dir"]
            glb = job_dir / "model.glb"
            fit = job_dir / "fit.npz"
            glb.write_bytes(b"glTF_stub")
            fit.write_bytes(b"npz_stub")
            captured_calls.append(
                {
                    "mode": kwargs["mode"].name,
                    "video_count": len(kwargs["video_frames"]),
                }
            )
            return {
                "level": "L0",
                "mode": kwargs["mode"].name,
                "glb_path": str(glb),
                "fit_path": str(fit),
                "overlays": [],
                "texture_info": {},
            }

        with (
            patch("server.cli.inspect_and_assign_inputs", side_effect=fake_inspect),
            patch("server.cli.extract_video_frames", side_effect=fake_extract),
            patch("server.cli.run_reconstruction_ladder", side_effect=fake_ladder),
        ):
            # Safe mode skips video extraction by default
            out_safe = root / "out_safe"
            sum_safe = run_cli_pipeline(
                input_dir=in_dir,
                out_dir=out_safe,
                assets_dir=DEFAULT_ASSETS_DIR,
                cache_dir=root / "_cache",
                web_dir=REPO_ROOT / "web",
                mode="safe",
            )
            assert sum_safe["status"] == "done"
            assert sum_safe["mode"] == "safe"
            assert sum_safe["video_frames"] == 0
            assert (out_safe / "model.glb").exists()
            assert (out_safe / "changes.json").exists()
            assert (out_safe / "run_summary.json").exists()

            # Quality mode enables video extraction
            out_qual = root / "out_qual"
            sum_qual = run_cli_pipeline(
                input_dir=in_dir,
                out_dir=out_qual,
                assets_dir=DEFAULT_ASSETS_DIR,
                cache_dir=root / "_cache",
                web_dir=REPO_ROOT / "web",
                mode="quality",
            )
            assert sum_qual["status"] == "done"
            assert sum_qual["mode"] == "quality"
            assert sum_qual["video_frames"] == 1
            changes_q = json.loads((out_qual / "changes.json").read_text(encoding="utf-8"))
            assert changes_q["video"] == {"used": True, "frames": 1}

        assert captured_calls == [
            {"mode": "safe", "video_count": 0},
            {"mode": "quality", "video_count": 1},
        ]


def test_s18_fastapi_health_reports_mode_and_tools() -> None:
    """Verify server.app.health reports S18 mode and tools.json status when FastAPI is installed."""
    try:
        from server.app import health
    except ImportError:
        return

    old_mode = os.environ.get("PIPELINE_MODE")
    try:
        os.environ["PIPELINE_MODE"] = "safe"
        h = health()
        assert h["ok"] is True
        assert h["mode"] == "safe"
        assert h["tools_json_present"] is True
    finally:
        if old_mode is not None:
            os.environ["PIPELINE_MODE"] = old_mode
        else:
            os.environ.pop("PIPELINE_MODE", None)
