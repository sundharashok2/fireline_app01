#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PYI=".venv/bin/pyinstaller"
if [ ! -x "$PYI" ]; then
  PYI="pyinstaller"
fi

"$PYI" --noconfirm --onefile --name Fireline \
  --add-data "frontend:frontend" \
  --collect-submodules uvicorn \
  --hidden-import backend.main \
  --hidden-import scripts.download_tiles \
  run_app.py

echo "Build complete: dist/Fireline"
