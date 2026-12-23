"""Blackout dataset ingestion, cleaning, schema validation, and strict cutoff leakage guard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .. import config, paths

BLACKOUT_RAW_DIR: Path = paths.DATA_DIR / "blackout"
BLACKOUT_PROCESSED_DIR: Path = paths.PROCESSED_DIR / "blackout"
BLACKOUT_QUALITY_REPORT_PATH: Path = paths.PROCESSED_DIR / "blackout_quality_report.json"
BLACKOUT_OUTPUTS_DIR: Path = paths.RUNTIME_ROOT / "outputs"
BLACKOUT_RESULTS_DIR: Path = paths.RUNTIME_ROOT / "results"

REQUIRED_FILES: Tuple[str, ...] = (
    "scenario_catalog.csv",
    "checkpoints.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
    "sensor_sources.csv",
    "calibration_truth.csv",
    "core_reference/terrain.csv",
    "core_reference/weather.csv",
    "core_reference/resources.csv",
    "core_reference/historical_transitions.csv",
)

CUTOFF_STEPS: Tuple[int, ...] = (18, 30, 42, 54, 66)


def cell_id_to_xy(cell_id: str) -> Tuple[int, int]:
    """Map cell_id C0000..C4095 to (x, y) on the 64x64 grid (x=East, y=North)."""
    idx = int(str(cell_id).strip()[1:])
    return idx % config.N, idx // config.N


def cell_id_to_idx(cell_id: str) -> int:
    """Map cell_id C0000..C4095 to integer index 0..4095."""
    return int(str(cell_id).strip()[1:])


def xy_to_cell_id(x: int, y: int) -> str:
    """Map (x, y) grid coordinates to C0000..C4095."""
    return f"C{int(y) * config.N + int(x):04d}"


def check_raw_files(raw_dir: Optional[Path] = None) -> List[str]:
    """Return list of missing required Blackout dataset files."""
    base = raw_dir or BLACKOUT_RAW_DIR
    return [rel for rel in REQUIRED_FILES if not (base / rel).is_file()]


def clean_terrain(raw_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean core_reference/terrain.csv into exact 4096-row cell-ordered DataFrame."""
    base = raw_dir or BLACKOUT_RAW_DIR
    raw = pd.read_csv(base / "core_reference" / "terrain.csv")

    raw_rows = int(len(raw))
    unique_cells = int(raw["cell_id"].nunique())
    dup_rows = raw_rows - unique_cells
    ft_rows = int((raw["elevation_unit"].astype(str).str.lower() == "ft").sum())
    sentinel_fuel = int((raw["fuel_density"] == -999).sum())
    missing_moisture = int(raw["fuel_moisture"].isna().sum())
    raw_rock_rows = int((raw["land_cover"].astype(str).str.lower() == "rock").sum())

    df = raw.copy()
    df["idx"] = df["cell_id"].map(cell_id_to_idx)
    df["x"] = df["x_m"].astype(int) // int(config.CELL_M)
    df["y"] = df["y_m"].astype(int) // int(config.CELL_M)
    mapping_verified = bool((df["idx"] == df["y"] * config.N + df["x"]).all())

    # Convert elevation ft -> m
    ft_mask = df["elevation_unit"].astype(str).str.lower().isin(["ft", "feet"])
    df.loc[ft_mask, "elevation_m"] = df.loc[ft_mask, "elevation"].astype(float) * 0.3048
    df.loc[~ft_mask, "elevation_m"] = df.loc[~ft_mask, "elevation"].astype(float)

    # Sentinel -999 in fuel_density -> NaN
    df["fuel_density"] = pd.to_numeric(df["fuel_density"], errors="coerce")
    df.loc[df["fuel_density"] == -999, "fuel_density"] = np.nan
    df.loc[df["fuel_density"] < 0, "fuel_density"] = np.nan

    df["fuel_moisture"] = pd.to_numeric(df["fuel_moisture"], errors="coerce")
    df["land_cover"] = df["land_cover"].astype(str).str.lower().str.strip()

    # Deduplicate by cell_id: prefer rows with non-null fuel_density and fuel_moisture
    df["_completeness"] = df["fuel_density"].notna().astype(int) + df["fuel_moisture"].notna().astype(int)
    df = df.sort_values(["idx", "_completeness"], ascending=[True, False])
    df = df.drop_duplicates(subset=["cell_id"], keep="first").drop(columns=["_completeness"])
    df = df.sort_values("idx").reset_index(drop=True)

    # Burnable flag: rock is non-burnable (0), all vegetation cover is burnable (1)
    df["burnable"] = (df["land_cover"] != "rock").astype(int)

    # Impute missing fuel_density and fuel_moisture by land_cover median, then global median
    df["fuel_density"] = df["fuel_density"].fillna(
        df.groupby("land_cover")["fuel_density"].transform("median")
    )
    df["fuel_density"] = df["fuel_density"].fillna(float(df["fuel_density"].median()))
    df.loc[df["burnable"] == 0, "fuel_density"] = 0.0
    df["fuel_density"] = df["fuel_density"].clip(0.0, 1.5)

    df["fuel_moisture"] = df["fuel_moisture"].fillna(
        df.groupby("land_cover")["fuel_moisture"].transform("median")
    )
    df["fuel_moisture"] = df["fuel_moisture"].fillna(float(df["fuel_moisture"].median()))
    df["fuel_moisture"] = df["fuel_moisture"].clip(0.01, 1.0)

    report = {
        "raw_rows": raw_rows,
        "after_rows": int(len(df)),
        "unique_cells": unique_cells,
        "duplicate_rows_removed": dup_rows,
        "cell_id_mapping_verified": mapping_verified,
        "mapping_rule": "C{idx:04d} -> x = x_m // 100 = idx % 64 (East), y = y_m // 100 = idx // 64 (North)",
        "elevation_ft_converted": ft_rows,
        "elevation_m_remaining": int((~ft_mask).sum()),
        "fuel_density_sentinel_neg999": sentinel_fuel,
        "fuel_moisture_missing_imputed": missing_moisture,
        "rock_rows_raw": raw_rock_rows,
        "rock_cells_deduped": int((df["burnable"] == 0).sum()),
        "remaining_nulls": int(df[["elevation_m", "fuel_density", "fuel_moisture", "burnable"]].isna().sum().sum()),
    }
    return df, report


def clean_thermal_packets(raw_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean thermal_packets.csv: unit normalization, sentinel removal, artifact flagging, dedup."""
    base = raw_dir or BLACKOUT_RAW_DIR
    raw = pd.read_csv(base / "thermal_packets.csv")

    raw_rows = int(len(raw))
    unit_counts = {str(k): int(v) for k, v in raw["thermal_unit"].value_counts(dropna=False).items()}
    missing_raw = int(raw["thermal_value"].isna().sum())
    dup_key_count = int(
        raw.duplicated(subset=["scenario_id", "source_id", "cell_id", "event_step"]).sum()
    )
    delay_raw = raw["available_step"] - raw["event_step"]

    df = raw.copy()
    is_pct = df["thermal_unit"].astype(str).str.lower() == "pct"
    raw_val = pd.to_numeric(df["thermal_value"], errors="coerce")
    is_sentinel = raw_val == -999.0
    sentinel_count = int(is_sentinel.sum())

    norm_val = np.where(is_pct, raw_val / 100.0, raw_val)
    norm_series = pd.Series(norm_val, index=df.index, dtype="float64")
    norm_series[is_sentinel] = np.nan

    # Flag out-of-bounds artifacts (e.g. -0.35, 1.35, 1.90) separately from -999 sentinels
    artifact_neg = int(((norm_series < 0.0) & norm_series.notna()).sum())
    artifact_high = int(((norm_series > 1.0) & norm_series.notna()).sum())
    df["is_sentinel"] = is_sentinel
    df["is_artifact"] = (norm_series < 0.0) | (norm_series > 1.0)
    df["thermal_norm"] = norm_series.clip(0.0, 1.0)
    df["delay_steps"] = (df["available_step"] - df["event_step"]).astype(int)
    df["cell_idx"] = df["cell_id"].map(cell_id_to_idx)

    # Sort so valid non-NaN, non-artifact, earliest available_step packets survive deduplication
    df["_rank"] = (
        df["thermal_norm"].isna().astype(int) * 4
        + df["is_artifact"].astype(int) * 2
    )
    df = df.sort_values(
        ["scenario_id", "source_id", "cell_id", "event_step", "_rank", "available_step"],
        ascending=[True, True, True, True, True, True],
    )
    df = df.drop_duplicates(
        subset=["scenario_id", "source_id", "cell_id", "event_step"], keep="first"
    ).drop(columns=["_rank"])
    df = df.reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "after_dedup_rows": int(len(df)),
        "after_valid_rows": int(df["thermal_norm"].notna().sum()),
        "thermal_unit_counts": unit_counts,
        "missing_thermal_value_raw": missing_raw,
        "sentinel_neg999_raw": sentinel_count,
        "artifact_negative_raw": artifact_neg,
        "artifact_above_1_raw": artifact_high,
        "duplicate_key_rows_removed": dup_key_count,
        "delay_steps_min": int(delay_raw.min()),
        "delay_steps_max": int(delay_raw.max()),
        "delay_steps_mean": round(float(delay_raw.mean()), 3),
        "scenario_counts_after_dedup": {str(k): int(v) for k, v in df["scenario_id"].value_counts().items()},
    }
    return df, report


def clean_weather_packets(raw_dir: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean weather_packets.csv without cross-checkpoint imputation (zero leakage)."""
    base = raw_dir or BLACKOUT_RAW_DIR
    raw = pd.read_csv(base / "weather_packets.csv")

    raw_rows = int(len(raw))
    speed_units = {str(k): int(v) for k, v in raw["speed_unit"].value_counts(dropna=False).items()}
    missing_speed = int(raw["wind_speed"].isna().sum())
    missing_temp = int(raw["temp_c"].isna().sum())
    missing_hum = int(raw["humidity_pct"].isna().sum())
    dir_out_of_range = int(((raw["wind_from_deg"] < 0) | (raw["wind_from_deg"] >= 360)).sum())
    dup_rows = int(raw.duplicated(subset=["scenario_id", "station_id", "event_step"]).sum())

    df = raw.copy()
    is_kmh = df["speed_unit"].astype(str).str.lower() == "km/h"
    ws_raw = pd.to_numeric(df["wind_speed"], errors="coerce")
    ws_sentinel = int((ws_raw == -999.0).sum())
    ws_raw = ws_raw.where(ws_raw != -999.0, np.nan)
    ws_ms = np.where(is_kmh, ws_raw / 3.6, ws_raw)
    ws_ms_series = pd.Series(ws_ms, index=df.index, dtype="float64")
    ws_outliers = int(((ws_ms_series < 0.0) | (ws_ms_series > 60.0)).sum())
    ws_ms_series = ws_ms_series.where((ws_ms_series >= 0.0) & (ws_ms_series <= 60.0), np.nan)
    df["wind_speed_ms"] = ws_ms_series

    wdir = pd.to_numeric(df["wind_from_deg"], errors="coerce")
    wdir_sentinel = int((wdir == -999.0).sum())
    wdir = wdir.where(wdir != -999.0, np.nan)
    df["wind_from_deg_clean"] = wdir % 360.0
    df["wind_toward_deg"] = (df["wind_from_deg_clean"] + 180.0) % 360.0

    temp = pd.to_numeric(df["temp_c"], errors="coerce")
    temp_sentinel = int((temp == -999.0).sum())
    df["temp_c_clean"] = temp.where((temp > -50.0) & (temp < 70.0), np.nan)

    hum = pd.to_numeric(df["humidity_pct"], errors="coerce")
    hum_sentinel = int((hum == -999.0).sum())
    hum_gt_100 = int((hum > 100.0).sum())
    df["humidity_pct_clean"] = hum.where((hum >= 0.0) & (hum <= 100.0), np.nan)

    df["delay_steps"] = (df["available_step"] - df["event_step"]).astype(int)

    # Deduplicate (scenario, station, event_step) keeping most complete / earliest arrival
    df["_missing_cnt"] = (
        df["wind_speed_ms"].isna().astype(int)
        + df["wind_toward_deg"].isna().astype(int)
        + df["temp_c_clean"].isna().astype(int)
        + df["humidity_pct_clean"].isna().astype(int)
    )
    df = df.sort_values(
        ["scenario_id", "station_id", "event_step", "_missing_cnt", "available_step"]
    )
    df = df.drop_duplicates(subset=["scenario_id", "station_id", "event_step"], keep="first")
    df = df.drop(columns=["_missing_cnt"]).reset_index(drop=True)

    report = {
        "raw_rows": raw_rows,
        "after_dedup_rows": int(len(df)),
        "speed_unit_counts": speed_units,
        "missing_wind_speed_raw": missing_speed,
        "missing_temp_c_raw": missing_temp,
        "missing_humidity_pct_raw": missing_hum,
        "wind_from_deg_outside_0_360_raw": dir_out_of_range,
        "wind_from_deg_sentinel_neg999": wdir_sentinel,
        "wind_speed_sentinel_neg999": ws_sentinel,
        "wind_speed_outliers_dropped": ws_outliers,
        "temp_sentinel_neg999": temp_sentinel,
        "humidity_sentinel_neg999": hum_sentinel,
        "humidity_above_100_dropped": hum_gt_100,
        "duplicate_rows_removed": dup_rows,
        "delay_steps_min": int(df["delay_steps"].min()),
        "delay_steps_max": int(df["delay_steps"].max()),
    }
    return df, report


def clean_core_weather_and_transitions(
    raw_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean core_reference/weather.csv and core_reference/historical_transitions.csv."""
    base = raw_dir or BLACKOUT_RAW_DIR
    cw = pd.read_csv(base / "core_reference" / "weather.csv")
    is_kmh = cw["speed_unit"].astype(str).str.lower() == "km/h"
    cw["wind_speed_ms"] = np.where(is_kmh, cw["wind_speed"] / 3.6, cw["wind_speed"])
    cw_missing_ws = int(cw["wind_speed_ms"].isna().sum())
    cw["wind_speed_ms"] = cw["wind_speed_ms"].fillna(
        cw.groupby("hour")["wind_speed_ms"].transform("median")
    )
    cw["wind_speed_ms"] = cw["wind_speed_ms"].fillna(float(cw["wind_speed_ms"].median()))
    cw["wind_toward_deg"] = (cw["wind_from_deg"] % 360.0 + 180.0) % 360.0

    ht = pd.read_csv(base / "core_reference" / "historical_transitions.csv")
    ht_missing_moist = int(ht["moisture"].isna().sum())
    ht["moisture"] = ht["moisture"].fillna(float(ht["moisture"].median()))

    report = {
        "core_weather_rows": int(len(cw)),
        "core_weather_speed_unit": {str(k): int(v) for k, v in cw["speed_unit"].value_counts().items()},
        "core_weather_missing_wind_speed_imputed": cw_missing_ws,
        "historical_transitions_rows": int(len(ht)),
        "historical_transitions_missing_moisture_imputed": ht_missing_moist,
    }
    return cw, ht, report


def filter_packets_at_cutoff(
    df: pd.DataFrame, scenario_id: str, cutoff_step: int
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """HARD LEAKAGE GUARD: return only packets with available_step <= cutoff_step (and event_step <= cutoff_step)."""
    filtered = df[
        (df["scenario_id"] == scenario_id)
        & (df["available_step"] <= int(cutoff_step))
        & (df["event_step"] <= int(cutoff_step))
    ].copy()

    max_avail = int(filtered["available_step"].max()) if len(filtered) > 0 else -1
    if max_avail > int(cutoff_step):
        raise AssertionError(
            f"Leakage violation: max available_step={max_avail} > cutoff_step={cutoff_step}"
        )

    audit = {
        "scenario_id": scenario_id,
        "cutoff_step": int(cutoff_step),
        "packets_used": int(len(filtered)),
        "max_available_step_used": max_avail,
    }
    return filtered, audit


def run_blackout_ingest(raw_dir: Optional[Path] = None, save: bool = True) -> Dict[str, Any]:
    """Ingest and clean all Blackout files, returning cleaned tables and quality report."""
    base = raw_dir or BLACKOUT_RAW_DIR
    missing = check_raw_files(base)
    if missing:
        raise FileNotFoundError(f"Missing Blackout dataset files in {base}: {missing}")

    catalog = pd.read_csv(base / "scenario_catalog.csv")
    checkpoints = pd.read_csv(base / "checkpoints.csv")
    sources = pd.read_csv(base / "sensor_sources.csv")
    cal_truth = pd.read_csv(base / "calibration_truth.csv")
    cal_truth["cell_idx"] = cal_truth["cell_id"].map(cell_id_to_idx)
    resources = pd.read_csv(base / "core_reference" / "resources.csv")

    terrain_df, terrain_rep = clean_terrain(base)
    thermal_df, thermal_rep = clean_thermal_packets(base)
    weather_df, weather_rep = clean_weather_packets(base)
    core_weather_df, hist_trans_df, core_rep = clean_core_weather_and_transitions(base)

    report: Dict[str, Any] = {
        "raw_dir": str(base),
        "scenarios": catalog.to_dict(orient="records"),
        "terrain": terrain_rep,
        "thermal_packets": thermal_rep,
        "weather_packets": weather_rep,
        "core_reference": core_rep,
        "cleaning_rules": [
            "cell_id C0000..C4095 verified against x_m//100 + 64*(y_m//100) (x=East, y=North)",
            "thermal_unit=='pct' divided by 100.0; -999 set to NaN; <0 and >1 flagged as artifacts and clipped to [0,1]",
            "thermal packets deduplicated on (scenario_id, source_id, cell_id, event_step) preferring non-null/non-artifact/earliest arrival",
            "weather speed_unit=='km/h' divided by 3.6 to m/s; -999 sentinels set to NaN; wind_from_deg wrapped mod 360 and converted to wind_toward_deg = (wind_from + 180) % 360",
            "terrain deduplicated on cell_id (4186->4096); ft converted to m (*0.3048); fuel_density=-999 imputed by land_cover median; rock marked burnable=0",
            "strict cutoff filter: available_step <= cutoff_step enforced before any model sees packets",
        ],
    }

    if save:
        paths.ensure_data_dirs()
        BLACKOUT_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        terrain_df.to_parquet(BLACKOUT_PROCESSED_DIR / "terrain.parquet", index=False) if False else terrain_df.to_csv(
            BLACKOUT_PROCESSED_DIR / "terrain_clean.csv", index=False
        )
        thermal_df.to_csv(BLACKOUT_PROCESSED_DIR / "thermal_clean.csv", index=False)
        weather_df.to_csv(BLACKOUT_PROCESSED_DIR / "weather_clean.csv", index=False)
        core_weather_df.to_csv(BLACKOUT_PROCESSED_DIR / "core_weather_clean.csv", index=False)
        hist_trans_df.to_csv(BLACKOUT_PROCESSED_DIR / "hist_transitions_clean.csv", index=False)
        BLACKOUT_QUALITY_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        "catalog": catalog,
        "checkpoints": checkpoints,
        "sources": sources,
        "cal_truth": cal_truth,
        "resources": resources,
        "terrain": terrain_df,
        "thermal": thermal_df,
        "weather": weather_df,
        "core_weather": core_weather_df,
        "hist_transitions": hist_trans_df,
        "quality_report": report,
    }


def main() -> None:
    bundle = run_blackout_ingest(save=True)
    print(json.dumps(bundle["quality_report"], indent=2))


if __name__ == "__main__":
    main()
