"""Data preprocessing pipeline: heterogeneous ingestion, cleaning, alignment, and feature engineering."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from . import config, paths
from .terrain import _generate_synthetic_layers, _smooth_3x3

def get_features_path() -> Path:
    return paths.PROCESSED_DIR / "features.npz"


def _compute_distance_to_mask(mask: np.ndarray) -> np.ndarray:
    """Compute exact 2D Euclidean distance (in cells) to nearest True cell in mask."""
    n = mask.shape[0]
    if not np.any(mask):
        return np.full((n, n), float(n), dtype=np.float32)

    yy, xx = np.mgrid[0:n, 0:n]
    targets = np.argwhere(mask)  # (K, 2) as (y, x)
    # Vectorized chunked distance for 4096 cells
    dy = yy[..., None] - targets[:, 0][None, None, :]
    dx = xx[..., None] - targets[:, 1][None, None, :]
    dist_sq = dx * dx + dy * dy
    return np.sqrt(np.min(dist_sq, axis=2)).astype(np.float32)


def _load_raw_sources(raw_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    """Load heterogeneous raw files (CSV, JSON, GeoTIFF/PNG raster) from raw_dir."""
    frames: List[pd.DataFrame] = []
    sources: List[str] = []

    if not raw_dir.exists():
        return pd.DataFrame(), sources

    for p in sorted(raw_dir.iterdir()):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix == ".csv":
            frames.append(pd.read_csv(p))
            sources.append(p.name)
        elif suffix == ".tsv":
            frames.append(pd.read_csv(p, sep="\t"))
            sources.append(p.name)
        elif suffix == ".json":
            frames.append(pd.read_json(p))
            sources.append(p.name)
        elif suffix in (".tif", ".tiff"):
            try:
                from PIL import Image

                with Image.open(p) as img:
                    arr = np.array(img.resize((config.N, config.N)), dtype=np.float32)
                if arr.ndim == 3:
                    arr = arr[..., 0]
                yy, xx = np.mgrid[0:config.N, 0:config.N]
                frames.append(
                    pd.DataFrame(
                        {
                            "x": xx.ravel(),
                            "y": yy.ravel(),
                            "elev": arr.ravel(),
                        }
                    )
                )
                sources.append(p.name)
            except Exception:
                continue

    if not frames:
        return pd.DataFrame(), sources
    return pd.concat(frames, ignore_index=True), sources


def generate_messy_sample_dataset(raw_dir: Optional[Path] = None, seed: int = 42) -> Path:
    """Create a realistic messy raw CSV dataset (missing values, duplicates, mixed units, outliers) for testing."""
    target_dir = raw_dir or paths.RAW_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    elev, veg, base_moist = _generate_synthetic_layers(seed)

    rows: List[Dict[str, Any]] = []
    base_ts = pd.Timestamp("2026-03-15 08:00:00")
    for y in range(config.N):
        for x in range(config.N):
            # Sample ~75% of cells with messy real-world artifacts
            if rng.random() > 0.78:
                continue
            lat, lon = config.cell_to_latlon(x, y)
            e_val = float(elev[y, x])
            m_val = float(base_moist[y, x])
            v_val = int(veg[y, x])
            wind_kmh = float(14.0 + rng.normal(0, 4.0))
            wind_deg = float((45.0 + rng.normal(0, 15.0)) % 360.0)
            temp_c = float(24.0 + (2200.0 - e_val) * 0.006 + rng.normal(0, 1.5))
            ts = base_ts + pd.Timedelta(minutes=int(rng.integers(0, 6)) * 10)

            # Inject unit inconsistencies
            elev_unit = "m"
            if rng.random() < 0.2:
                e_val = e_val / 0.3048  # feet
                elev_unit = "ft"
            moist_pct = m_val * 100.0 if rng.random() < 0.25 else m_val
            if rng.random() < 0.15:
                wind_kmh = wind_kmh / 1.60934
                wind_unit = "mph"
            else:
                wind_unit = "kmh"

            # Inject missing values & outliers
            if rng.random() < 0.04:
                m_val = float("nan")
                moist_pct = float("nan")
            if rng.random() < 0.015:
                e_val = 9999.0  # outlier

            rows.append(
                {
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "timestamp": ts.isoformat(),
                    "elev": round(e_val, 2),
                    "elev_unit": elev_unit,
                    "veg_class": v_val,
                    "moisture": round(moist_pct, 4) if not math.isnan(moist_pct) else np.nan,
                    "temp_c": round(temp_c, 2),
                    "wind_speed": round(wind_kmh, 2),
                    "wind_unit": wind_unit,
                    "wind_deg": round(wind_deg, 1),
                    "ignited_hist": int(
                        (v_val > 0) and (base_moist[y, x] < 0.42) and (rng.random() < 0.35 + 0.12 * v_val)
                    ),
                }
            )

    df = pd.DataFrame(rows)
    # Inject ~3% duplicate rows
    dups = df.sample(frac=0.03, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    out_path = target_dir / "ooty_sensor_observations.csv"
    df.to_csv(out_path, index=False)
    return out_path


def _clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Standardize units, deduplicate, clip outliers, and impute missing values."""
    before_stats = {
        "rows": int(len(df)),
        "missing_total": int(df.isna().sum().sum()),
        "missing_by_col": {str(k): int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicate_rows": int(df.duplicated().sum()),
    }

    work = df.copy()
    unit_conversions: Dict[str, int] = {"elev_ft_to_m": 0, "moist_pct_to_01": 0, "wind_mph_to_kmh": 0}

    # Unit normalization
    if "elev_unit" in work.columns and "elev" in work.columns:
        ft_mask = work["elev_unit"].astype(str).str.lower().isin(["ft", "feet"])
        unit_conversions["elev_ft_to_m"] = int(ft_mask.sum())
        work.loc[ft_mask, "elev"] = pd.to_numeric(work.loc[ft_mask, "elev"], errors="coerce") * 0.3048

    if "moisture" in work.columns:
        work["moisture"] = pd.to_numeric(work["moisture"], errors="coerce")
        pct_mask = work["moisture"] > 1.0
        unit_conversions["moist_pct_to_01"] = int(pct_mask.sum())
        work.loc[pct_mask, "moisture"] = work.loc[pct_mask, "moisture"] / 100.0

    if "wind_unit" in work.columns and "wind_speed" in work.columns:
        mph_mask = work["wind_unit"].astype(str).str.lower().isin(["mph"])
        unit_conversions["wind_mph_to_kmh"] = int(mph_mask.sum())
        work.loc[mph_mask, "wind_speed"] = (
            pd.to_numeric(work.loc[mph_mask, "wind_speed"], errors="coerce") * 1.60934
        )

    # Map lat/lon to grid (x, y) if x/y missing
    if "x" not in work.columns or "y" not in work.columns:
        if "lat" in work.columns and "lon" in work.columns:
            coords = [
                config.latlon_to_cell(float(r.lat), float(r.lon))
                for r in work[["lat", "lon"]].itertuples(index=False)
            ]
            work["x"] = [c[0] for c in coords]
            work["y"] = [c[1] for c in coords]

    # Temporal alignment to 10-minute step buckets
    if "timestamp" in work.columns:
        ts = pd.to_datetime(work["timestamp"], errors="coerce")
        work["step_bucket"] = ts.dt.floor(f"{config.STEP_MIN}min")

    # Deduplicate
    dedup_cols = [c for c in ("x", "y", "step_bucket") if c in work.columns]
    if dedup_cols:
        work = work.drop_duplicates(subset=dedup_cols, keep="first")
    else:
        work = work.drop_duplicates()

    # Physical bounds outlier clipping
    outliers_clipped = 0
    bounds = {
        "elev": (0.0, 4000.0),
        "moisture": (0.01, 1.0),
        "temp_c": (-10.0, 55.0),
        "wind_speed": (0.0, 150.0),
    }
    for col, (lo, hi) in bounds.items():
        if col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce")
            out_mask = (series < lo) | (series > hi)
            outliers_clipped += int(out_mask.sum())
            work[col] = series.where(~out_mask, np.nan)

    # Missing value imputation (median per vegetation class then global median)
    for col in ("elev", "moisture", "temp_c", "wind_speed", "wind_deg"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
            if "veg_class" in work.columns:
                work[col] = work[col].fillna(work.groupby("veg_class")[col].transform("median"))
            work[col] = work[col].fillna(float(work[col].median()) if work[col].notna().any() else 0.0)

    if "veg_class" in work.columns:
        work["veg_class"] = (
            pd.to_numeric(work["veg_class"], errors="coerce").fillna(1).clip(0, 3).astype(int)
        )

    after_stats = {
        "rows": int(len(work)),
        "missing_total": int(work.isna().sum().sum()),
        "duplicate_rows": 0,
        "unit_conversions": unit_conversions,
        "outliers_replaced_and_imputed": outliers_clipped,
    }

    return work, {"before": before_stats, "after": after_stats}


def _grid_align_and_engineer(df: pd.DataFrame, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Align cleaned observations to 64x64 grid and engineer terrain/weather/fuel features."""
    n = config.N
    # Baseline grid prior for cells with no direct sensor coverage
    elev_grid, veg_grid, moist_grid = _generate_synthetic_layers(seed)
    temp_grid = np.full((n, n), 24.0, dtype=np.float32)
    wind_speed_grid = np.full((n, n), 16.0, dtype=np.float32)
    wind_deg_grid = np.full((n, n), 45.0, dtype=np.float32)
    label_grid = np.zeros((n, n), dtype=np.float32)
    has_label = np.zeros((n, n), dtype=bool)

    if not df.empty and "x" in df.columns and "y" in df.columns:
        grouped = df.groupby(["y", "x"], as_index=False).agg(
            {
                col: "mean"
                for col in ("elev", "moisture", "temp_c", "wind_speed", "wind_deg", "ignited_hist")
                if col in df.columns
            }
            | ({"veg_class": "median"} if "veg_class" in df.columns else {})
        )
        for row in grouped.itertuples(index=False):
            gx = int(max(0, min(n - 1, row.x)))
            gy = int(max(0, min(n - 1, row.y)))
            if hasattr(row, "elev"):
                elev_grid[gy, gx] = float(row.elev)
            if hasattr(row, "moisture"):
                moist_grid[gy, gx] = float(np.clip(row.moisture, 0.02, 0.98))
            if hasattr(row, "veg_class"):
                veg_grid[gy, gx] = int(np.clip(round(row.veg_class), 0, 3))
            if hasattr(row, "temp_c"):
                temp_grid[gy, gx] = float(row.temp_c)
            if hasattr(row, "wind_speed"):
                wind_speed_grid[gy, gx] = float(row.wind_speed)
            if hasattr(row, "wind_deg"):
                wind_deg_grid[gy, gx] = float(row.wind_deg)
            if hasattr(row, "ignited_hist"):
                label_grid[gy, gx] = float(row.ignited_hist >= 0.5)
                has_label[gy, gx] = True

        # Gently smooth interpolated continuous surfaces
        elev_grid = _smooth_3x3(elev_grid, passes=1)
        moist_grid = np.clip(_smooth_3x3(moist_grid, passes=1), 0.02, 0.98)

    # Guarantee BASE cell passable
    bx, by = config.BASE
    if veg_grid[by, bx] == 0:
        veg_grid[by, bx] = 1

    # Feature engineering
    grad_y, grad_x = np.gradient(elev_grid, config.CELL_M)
    slope = np.hypot(grad_x, grad_y).astype(np.float32)
    aspect = np.degrees(np.arctan2(grad_x, -grad_y)).astype(np.float32) % 360.0

    flam_lut = np.array(config.FLAMMABILITY, dtype=np.float32)
    fuel_load = flam_lut[veg_grid]
    dryness_index = ((1.0 - moist_grid) * np.clip(temp_grid / 30.0, 0.2, 2.0)).astype(np.float32)

    water_mask = veg_grid == 0
    dist_to_water = _compute_distance_to_mask(water_mask)

    # Road / access corridor distance (synthetic N-S & E-W forest road through BASE if no road column)
    road_mask = np.zeros((n, n), dtype=bool)
    road_mask[by, :] = True
    road_mask[:, bx] = True
    dist_to_road = _compute_distance_to_mask(road_mask)

    wind_rad = np.radians(wind_deg_grid)
    wind_u = (wind_speed_grid * np.sin(wind_rad)).astype(np.float32)
    wind_v = (wind_speed_grid * np.cos(wind_rad)).astype(np.float32)

    # If sparse labels, derive complete ground-truth vulnerability proxy for training
    if not np.all(has_label):
        synthetic_signal = (
            0.45 * fuel_load * (1.0 - moist_grid)
            + 0.25 * np.clip(slope * 2.0, 0.0, 1.0)
            + 0.15 * dryness_index
            + 0.15 * np.clip(dist_to_water / 20.0, 0.0, 1.0)
        )
        thresh = float(np.quantile(synthetic_signal[veg_grid > 0], 0.65)) if np.any(veg_grid > 0) else 0.5
        inferred_labels = ((veg_grid > 0) & (synthetic_signal >= thresh)).astype(np.float32)
        label_grid = np.where(has_label, label_grid, inferred_labels)

    features = {
        "elev": elev_grid.astype(np.float32),
        "veg": veg_grid.astype(np.uint8),
        "moist": moist_grid.astype(np.float32),
        "slope": slope,
        "aspect": aspect,
        "dryness_index": dryness_index,
        "fuel_load": fuel_load,
        "dist_to_water": dist_to_water,
        "dist_to_road": dist_to_road,
        "wind_u": wind_u,
        "wind_v": wind_v,
        "label": label_grid.astype(np.uint8),
    }
    return elev_grid.astype(np.float32), veg_grid.astype(np.uint8), moist_grid.astype(np.float32), features


def run_preprocessing(
    raw_dir: Optional[Path] = None,
    generate_demo_if_empty: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full preprocessing pipeline and save terrain.npz + data quality report."""
    paths.ensure_data_dirs()
    src_dir = raw_dir or paths.RAW_DATA_DIR
    df, sources = _load_raw_sources(src_dir)

    if df.empty and generate_demo_if_empty:
        demo_file = generate_messy_sample_dataset(src_dir, seed=seed)
        df, sources = _load_raw_sources(src_dir)
        if demo_file.name not in sources:
            sources.append(demo_file.name)

    if df.empty:
        report = {
            "status": "no_raw_files",
            "sources": [],
            "before": {"rows": 0, "missing_total": 0, "duplicate_rows": 0},
            "after": {"rows": 0, "missing_total": 0, "duplicate_rows": 0},
        }
        cleaned_df = pd.DataFrame()
    else:
        cleaned_df, qa = _clean_dataframe(df)
        report = {
            "status": "processed",
            "sources": sources,
            **qa,
        }

    elev, veg, moist, features = _grid_align_and_engineer(cleaned_df, seed=seed)

    features_path = get_features_path()
    np.savez_compressed(paths.TERRAIN_NPZ_PATH, elev=elev, veg=veg, moist=moist)
    np.savez_compressed(features_path, **features)

    report["output_terrain_npz"] = str(paths.TERRAIN_NPZ_PATH)
    report["output_features_npz"] = str(features_path)
    report["grid_shape"] = [config.N, config.N]
    report["engineered_features"] = [
        k for k in features.keys() if k not in ("elev", "veg", "moist", "label")
    ]
    report["summary_after"] = {
        "elev_min_m": round(float(elev.min()), 2),
        "elev_max_m": round(float(elev.max()), 2),
        "moist_mean": round(float(moist.mean()), 4),
        "veg_counts": {config.VEG_NAMES[i]: int(np.sum(veg == i)) for i in range(4)},
    }

    with open(paths.QUALITY_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
