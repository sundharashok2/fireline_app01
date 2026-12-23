"""Terrain layers, seeded synthetic landscape generator, and LRU cache."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from . import config, paths

_FLAM_LUT = np.array(config.FLAMMABILITY, dtype=np.float32)
_BURN_LUT = np.array(config.BURN_DURATION, dtype=np.int32)


@dataclass(frozen=True)
class Terrain:
    """Immutable 64x64 terrain layers for simulation and API responses."""

    elev: np.ndarray
    veg: np.ndarray
    moist: np.ndarray
    base_moist: np.ndarray
    risk: np.ndarray
    flam: np.ndarray
    burn_steps: np.ndarray
    real_data: bool
    real_risk: bool
    seed: int
    dryness: int


def _value_noise_2d(size: int, grid_res: int, rng: np.random.Generator) -> np.ndarray:
    """Generate smooth 2D bilinearly interpolated value noise on [0, 1]."""
    coarse = rng.random((grid_res + 1, grid_res + 1), dtype=np.float32)
    coords = np.linspace(0.0, float(grid_res), size, endpoint=False, dtype=np.float32)
    y0 = np.floor(coords).astype(np.int32)
    x0 = np.floor(coords).astype(np.int32)
    dy = (coords - y0)[:, None]
    dx = (coords - x0)[None, :]
    # Smoothstep interpolation
    sy = dy * dy * (3.0 - 2.0 * dy)
    sx = dx * dx * (3.0 - 2.0 * dx)

    y1 = np.minimum(y0 + 1, grid_res)
    x1 = np.minimum(x0 + 1, grid_res)

    c00 = coarse[y0[:, None], x0[None, :]]
    c10 = coarse[y1[:, None], x0[None, :]]
    c01 = coarse[y0[:, None], x1[None, :]]
    c11 = coarse[y1[:, None], x1[None, :]]

    top = c00 * (1.0 - sx) + c01 * sx
    bot = c10 * (1.0 - sx) + c11 * sx
    return top * (1.0 - sy) + bot * sy


def _fbm(size: int, rng: np.random.Generator, octaves: int = 4) -> np.ndarray:
    """Multi-octave fractal value noise normalized to [0, 1]."""
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    freq = 4
    total_amp = 0.0
    for _ in range(octaves):
        acc += amp * _value_noise_2d(size, freq, rng)
        total_amp += amp
        amp *= 0.5
        freq *= 2
    acc /= max(total_amp, 1e-6)
    lo, hi = float(acc.min()), float(acc.max())
    if hi - lo > 1e-6:
        acc = (acc - lo) / (hi - lo)
    return acc


def _smooth_3x3(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    """Apply separable 3x3 smoothing with edge clamping in pure NumPy."""
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    out = arr.astype(np.float32, copy=True)
    for _ in range(passes):
        padded_x = np.pad(out, ((0, 0), (1, 1)), mode="edge")
        out = (
            kernel[0] * padded_x[:, :-2]
            + kernel[1] * padded_x[:, 1:-1]
            + kernel[2] * padded_x[:, 2:]
        )
        padded_y = np.pad(out, ((1, 1), (0, 0)), mode="edge")
        out = (
            kernel[0] * padded_y[:-2, :]
            + kernel[1] * padded_y[1:-1, :]
            + kernel[2] * padded_y[2:, :]
        )
    return out


def _generate_synthetic_layers(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic Ooty-like elevation, vegetation, and moisture layers."""
    n = config.N
    rng = np.random.default_rng(int(seed))

    elev_noise = _fbm(n, rng, octaves=4)
    ridge_noise = _fbm(n, rng, octaves=3)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    # Gentle NE-SW ridge + valley topography around 1950m - 2450m
    macro_slope = 0.25 * (1.0 - yy / n) + 0.15 * np.sin((xx + yy) / 14.0)
    elev = 1950.0 + 480.0 * np.clip(0.65 * elev_noise + 0.25 * ridge_noise + macro_slope, 0.0, 1.0)
    elev = elev.astype(np.float32)

    # Moisture: higher in valleys & near stream channel, lower on exposed ridges
    moist_noise = _fbm(n, rng, octaves=4)
    elev_norm = (elev - elev.min()) / max(float(elev.max() - elev.min()), 1.0)
    valley_wetness = 1.0 - elev_norm
    base_moist = np.clip(0.22 + 0.35 * moist_noise + 0.22 * valley_wetness, 0.08, 0.85).astype(
        np.float32
    )

    # Vegetation classes: 0 water/rock, 1 grass, 2 shrub, 3 forest
    veg_noise = _fbm(n, rng, octaves=4)
    veg = np.ones((n, n), dtype=np.uint8)  # grass default
    veg[veg_noise > 0.38] = 2  # shrub
    veg[(veg_noise > 0.56) | ((base_moist > 0.52) & (elev_norm < 0.65))] = 3  # forest

    # Carve a narrow stream / lake bed and high rocky outcrops as water/rock (0)
    stream_center = 18.0 + 8.0 * np.sin(yy / 10.0 + (seed % 7))
    stream_dist = np.abs(xx - stream_center)
    water_mask = (stream_dist < 1.15) & (elev_norm < 0.55)
    rock_mask = (elev_norm > 0.94) & (veg_noise < 0.45)
    veg[water_mask | rock_mask] = 0
    base_moist[water_mask] = 0.95
    base_moist[rock_mask] = 0.10

    # Guarantee base station and its immediate 3x3 pad are passable grass/shrub
    bx, by = config.BASE
    y_lo, y_hi = max(0, by - 1), min(n, by + 2)
    x_lo, x_hi = max(0, bx - 1), min(n, bx + 2)
    veg[y_lo:y_hi, x_lo:x_hi] = np.where(
        veg[y_lo:y_hi, x_lo:x_hi] == 0, 1, veg[y_lo:y_hi, x_lo:x_hi]
    )

    return elev, veg, base_moist


def adjust_moisture_for_dryness(
    base_moist: np.ndarray, veg: np.ndarray, dryness: int
) -> np.ndarray:
    """Adjust moisture array by dryness slider (0 = wettest, 50 = baseline, 100 = driest)."""
    d = float(np.clip(dryness, 0, 100)) / 100.0
    if d <= 0.5:
        t = (0.5 - d) * 2.0
        moist = base_moist + t * (0.85 - base_moist) * 0.60
    else:
        t = (d - 0.5) * 2.0
        moist = base_moist * (1.0 - 0.78 * t)

    moist = np.clip(moist, 0.02, 0.98).astype(np.float32)
    # Keep water/rock non-flammable moisture high where water exists
    moist[veg == 0] = np.maximum(base_moist[veg == 0], 0.0)
    return moist


def compute_heuristic_risk(flam: np.ndarray, moist: np.ndarray) -> np.ndarray:
    """Compute heuristic fire risk = smoothed(flammability * (1 - moisture))."""
    raw = flam * (1.0 - moist)
    smoothed = _smooth_3x3(raw, passes=2)
    # Normalize softly into [0, 1] while preserving zero for non-flammable cells
    max_val = max(float(smoothed.max()), 1e-6)
    risk = np.clip(smoothed / max(max_val, 0.9), 0.0, 1.0).astype(np.float32)
    risk[flam <= 0.0] = 0.0
    return risk


def _load_real_terrain() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load processed terrain.npz if present and valid."""
    path = paths.TERRAIN_NPZ_PATH
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            elev = np.asarray(data["elev"], dtype=np.float32)
            veg = np.asarray(data["veg"], dtype=np.uint8)
            moist = np.asarray(data["moist"], dtype=np.float32)
        expected = (config.N, config.N)
        if elev.shape != expected or veg.shape != expected or moist.shape != expected:
            return None
        veg = np.clip(veg, 0, 3).astype(np.uint8)
        moist = np.clip(moist, 0.0, 1.0).astype(np.float32)
        return elev, veg, moist
    except Exception:
        return None


def _load_real_risk() -> np.ndarray | None:
    """Load ML-predicted risk.npy if present and valid."""
    path = paths.RISK_NPY_PATH
    if not path.is_file():
        return None
    try:
        risk = np.asarray(np.load(path), dtype=np.float32)
        if risk.shape != (config.N, config.N):
            return None
        return np.clip(risk, 0.0, 1.0).astype(np.float32)
    except Exception:
        return None


@lru_cache(maxsize=64)
def get_terrain(seed: int = 42, dryness: int = 50) -> Terrain:
    """Return cached Terrain layers for (seed, dryness)."""
    dryness_clamped = int(max(0, min(100, dryness)))
    real = _load_real_terrain()
    if real is not None:
        elev, veg, base_moist = real
        real_data = True
    else:
        elev, veg, base_moist = _generate_synthetic_layers(int(seed))
        real_data = False

    moist = adjust_moisture_for_dryness(base_moist, veg, dryness_clamped)
    flam = _FLAM_LUT[veg]
    burn_steps = _BURN_LUT[veg]

    loaded_risk = _load_real_risk()
    if loaded_risk is not None:
        risk = loaded_risk
        real_risk = True
    else:
        risk = compute_heuristic_risk(flam, moist)
        real_risk = False

    # Mark arrays read-only so cached instances cannot be accidentally mutated
    for arr in (elev, veg, moist, base_moist, risk, flam, burn_steps):
        arr.setflags(write=False)

    return Terrain(
        elev=elev,
        veg=veg,
        moist=moist,
        base_moist=base_moist,
        risk=risk,
        flam=flam,
        burn_steps=burn_steps,
        real_data=real_data,
        real_risk=real_risk,
        seed=int(seed),
        dryness=dryness_clamped,
    )


def clear_terrain_cache() -> None:
    """Clear the cached Terrain objects (e.g. after regenerating processed data)."""
    get_terrain.cache_clear()
