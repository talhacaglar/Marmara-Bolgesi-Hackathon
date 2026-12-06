"""Run local FastAPI server: python -m server [--mode quality|safe] [--host ...] [--port ...]"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import uvicorn

from .mode import resolve_pipeline_mode


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="3D Burun Simülasyonu yerel FastAPI sunucusu (S16/S18).")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="Dinlenecek adres (varsayılan: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")), help="Port (varsayılan: 8000)")
    parser.add_argument(
        "--mode",
        choices=["quality", "safe"],
        default=None,
        help="S18 çalışma modu: quality (Makine A) veya safe (Makine B). Boşsa PIPELINE_MODE ortam değişkeni kullanılır.",
    )
    args = parser.parse_args(argv)

    cfg = resolve_pipeline_mode(args.mode)
    os.environ["PIPELINE_MODE"] = cfg.name
    print(f"[server] Mod: {cfg.name} ({cfg.label}) — http://{args.host}:{args.port}")
    uvicorn.run("server.app:app", host=args.host, port=args.port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
