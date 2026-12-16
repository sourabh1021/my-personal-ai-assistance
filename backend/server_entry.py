"""Packaged PyInstaller entrypoint for JARVIS AI 3.0 FastAPI backend."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path

# Ensure backend directory is importable when running either frozen or unfrozen.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def main() -> None:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="JARVIS AI 3.0 Backend Server")
    parser.add_argument("--host", default=os.environ.get("JARVIS_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("JARVIS_PORT", "8000")),
    )
    args = parser.parse_args()

    import uvicorn

    from main import create_app

    app = create_app()
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=os.environ.get("JARVIS_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
