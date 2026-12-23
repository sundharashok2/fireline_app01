"""Filesystem paths that work both from source and inside a PyInstaller bundle."""

from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running from a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_bundle_root() -> Path:
    """Return root directory for read-only bundled assets (e.g. frontend/)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parent.parent


def get_runtime_root() -> Path:
    """Return writable runtime root (next to executable when frozen, else project root)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


BUNDLE_ROOT: Path = get_bundle_root()
RUNTIME_ROOT: Path = get_runtime_root()

FRONTEND_DIR: Path = BUNDLE_ROOT / "frontend"
VENDOR_DIR: Path = FRONTEND_DIR / "vendor"

DATA_DIR: Path = RUNTIME_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
TILES_DIR: Path = DATA_DIR / "tiles"

TERRAIN_NPZ_PATH: Path = PROCESSED_DIR / "terrain.npz"
RISK_NPY_PATH: Path = PROCESSED_DIR / "risk.npy"
QUALITY_REPORT_PATH: Path = PROCESSED_DIR / "data_quality_report.json"
MODEL_METRICS_PATH: Path = PROCESSED_DIR / "risk_model_metrics.json"
ADAPTION_LOG_PATH: Path = PROCESSED_DIR / "adaption_evidence.json"


def ensure_data_dirs() -> None:
    """Ensure writable data subdirectories exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TILES_DIR.mkdir(parents=True, exist_ok=True)
