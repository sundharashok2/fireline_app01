#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv .venv
fi

if [ -d "wheels" ]; then
  echo "Installing dependencies offline from local wheels folder..."
  .venv/bin/pip install --no-index --find-links=wheels -r requirements.txt
else
  echo "Installing dependencies from PyPI..."
  .venv/bin/pip install -r requirements.txt
fi

echo "Starting Fireline..."
.venv/bin/python run_app.py "$@"
