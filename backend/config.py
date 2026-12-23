"""Simulation grid constants and geographic configuration for Fireline."""

from __future__ import annotations

import math
import os
from typing import Tuple

N: int = 64
CELL_M: float = 100.0
STEP_MIN: int = 10
MAX_STEPS: int = 220

# NW corner of the 6.4 km x 6.4 km grid (default near Ooty / Nilgiris).
# Override with FIRELINE_ORIGIN_LAT / FIRELINE_ORIGIN_LON to relocate to another dataset region.
ORIGIN_LAT: float = float(os.environ.get("FIRELINE_ORIGIN_LAT", "11.4400"))
ORIGIN_LON: float = float(os.environ.get("FIRELINE_ORIGIN_LON", "76.6700"))

DLAT: float = CELL_M / 111320.0
DLON: float = CELL_M / (111320.0 * math.cos(math.radians(ORIGIN_LAT)))

NORTH: float = ORIGIN_LAT
SOUTH: float = ORIGIN_LAT - N * DLAT
WEST: float = ORIGIN_LON
EAST: float = ORIGIN_LON + N * DLON

# (south, north, west, east)
BOUNDS: Tuple[float, float, float, float] = (SOUTH, NORTH, WEST, EAST)

# Firefighting base station cell (x, y)
BASE: Tuple[int, int] = (32, 60)

# Vegetation classes: 0 water/rock, 1 grass, 2 shrub, 3 forest
VEG_NAMES: Tuple[str, ...] = ("Water/Rock", "Grass", "Shrub", "Forest")
FLAMMABILITY: Tuple[float, ...] = (0.0, 0.9, 1.0, 1.1)
BURN_DURATION: Tuple[int, ...] = (0, 3, 5, 8)

# Firefighting unit constants
MAX_UNITS: int = 10
UNIT_MAX_MOVE_CELLS: int = 3
UNIT_SUPPRESS_CAPACITY: int = 6
UNIT_COOLDOWN_STEPS: int = 4
UNIT_WET_DURATION_STEPS: int = 8
UNIT_WET_MULTIPLIER: float = 0.12
STRATEGIES: Tuple[str, ...] = ("none", "random", "nearest", "smart")


def cell_to_latlon(x: int, y: int) -> Tuple[float, float]:
    """Return the (lat, lon) center of grid cell (x, y)."""
    lat = ORIGIN_LAT - (y + 0.5) * DLAT
    lon = ORIGIN_LON + (x + 0.5) * DLON
    return (lat, lon)


def latlon_to_cell(lat: float, lon: float) -> Tuple[int, int]:
    """Convert (lat, lon) to grid cell (x, y), clamped to [0, N-1]."""
    x = int(math.floor((lon - ORIGIN_LON) / DLON))
    y = int(math.floor((ORIGIN_LAT - lat) / DLAT))
    x = max(0, min(N - 1, x))
    y = max(0, min(N - 1, y))
    return (x, y)
