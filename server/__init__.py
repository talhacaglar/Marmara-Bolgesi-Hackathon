"""S16/S18 local FastAPI backend, media preprocessing, input checks, L0-L4 ladder, warmup & CLI."""

from __future__ import annotations

from typing import Any

__all__ = ["app"]


def __getattr__(name: str) -> Any:
    if name == "app":
        from .app import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
