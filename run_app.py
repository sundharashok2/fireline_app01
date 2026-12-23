"""Unified launcher for Fireline (supports normal server launch and `download-tiles` subcommand)."""

from __future__ import annotations

import os
import sys
import threading
import time
import webbrowser

import uvicorn

from backend import paths
from backend.main import app


def _open_browser_when_ready(url: str) -> None:
    """Open default web browser shortly after server startup."""
    time.sleep(1.2)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "download-tiles":
        from scripts.download_tiles import main as download_main

        download_main(sys.argv[2:])
        return

    paths.ensure_data_dirs()
    host = os.environ.get("HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.environ.get("PORT", "8000"))
    url = f"http://{host}:{port}"

    if os.environ.get("FIRELINE_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    uvicorn.run(app, host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
