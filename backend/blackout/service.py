"""Cached Blackout service powering the FastAPI checkpoint endpoint and one-command pipeline."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .. import config
from ..adaption_layer import generate_blackout_decision_briefing
from .containment import evaluate_containment_strategies
from .forecaster import fit_full_cal01_model, forecast_checkpoint
from .ingest import CUTOFF_STEPS, cell_id_to_xy, filter_packets_at_cutoff, run_blackout_ingest


def _circular_mean_deg(angles_deg: np.ndarray) -> float:
    """Compute circular mean compass direction in [0, 360)."""
    rad = np.radians(angles_deg.astype(np.float64))
    mean_rad = np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))
    return float((np.degrees(mean_rad) + 360.0) % 360.0)


def _circular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Shortest unsigned circular angular distance in [0, 180]."""
    diff = (float(b_deg) - float(a_deg) + 180.0) % 360.0 - 180.0
    return abs(diff)


def detect_wind_shift_at_cutoff(
    weather_df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    threshold_deg: float = 45.0,
) -> Dict[str, Any]:
    """Detect whether recent vs earlier wind direction shifted > threshold_deg using available_step <= cutoff_step."""
    wp_filt, _ = filter_packets_at_cutoff(weather_df, scenario_id, cutoff_step)
    valid = wp_filt.dropna(subset=["wind_toward_deg"]).copy()
    if len(valid) == 0:
        return {
            "detected": False,
            "from_deg": 0.0,
            "to_deg": 0.0,
            "step_detected": None,
            "delta_deg": 0.0,
        }

    step_dirs: List[Tuple[int, float]] = []
    for estep, grp in valid.groupby("event_step", sort=True):
        cmean = _circular_mean_deg(grp["wind_toward_deg"].to_numpy(dtype=np.float64))
        step_dirs.append((int(estep), cmean))

    if len(step_dirs) < 2:
        d0 = round(step_dirs[0][1], 1)
        return {
            "detected": False,
            "from_deg": d0,
            "to_deg": d0,
            "step_detected": None,
            "delta_deg": 0.0,
        }

    dirs_arr = np.array([d for _, d in step_dirs], dtype=np.float64)
    # Walk backwards along steps 1..m-1 while staying inside the current recent wind regime;
    # the first earlier step deviating > threshold_deg from post_mean marks the exact shift onset.
    for idx in range(len(step_dirs) - 1, 0, -1):
        post_slice = dirs_arr[idx:]
        post_mean = _circular_mean_deg(post_slice)
        step_jump = _circular_diff_deg(float(dirs_arr[idx - 1]), post_mean)
        if step_jump > float(threshold_deg):
            pre_slice = dirs_arr[max(0, idx - 4) : idx]
            pre_mean = _circular_mean_deg(pre_slice)
            regime_delta = _circular_diff_deg(pre_mean, post_mean)
            if regime_delta > float(threshold_deg):
                return {
                    "detected": True,
                    "from_deg": round(pre_mean, 1),
                    "to_deg": round(post_mean, 1),
                    "step_detected": int(step_dirs[idx][0]),
                    "delta_deg": round(regime_delta, 1),
                }

    # Fallback check for gradual wind drift exceeding threshold_deg between earlier and recent halves
    earlier_mean = _circular_mean_deg(dirs_arr[: max(1, len(dirs_arr) // 2)])
    recent_mean = _circular_mean_deg(dirs_arr[-min(2, len(dirs_arr)) :])
    drift_delta = _circular_diff_deg(earlier_mean, recent_mean)
    if drift_delta > float(threshold_deg):
        onset_idx = next(
            (
                i
                for i in range(1, len(step_dirs))
                if _circular_diff_deg(earlier_mean, float(dirs_arr[i])) > float(threshold_deg)
            ),
            len(step_dirs) - 1,
        )
        return {
            "detected": True,
            "from_deg": round(earlier_mean, 1),
            "to_deg": round(recent_mean, 1),
            "step_detected": int(step_dirs[onset_idx][0]),
            "delta_deg": round(drift_delta, 1),
        }

    return {
        "detected": False,
        "from_deg": round(earlier_mean, 1),
        "to_deg": round(recent_mean, 1),
        "step_detected": None,
        "delta_deg": round(drift_delta, 1),
    }


@lru_cache(maxsize=1)
def _get_bundle_and_model() -> Dict[str, Any]:
    bundle = run_blackout_ingest(save=True)
    cal_model = fit_full_cal01_model(bundle, n_particles=24, seed=2026)
    return {"bundle": bundle, "cal_model": cal_model}


@lru_cache(maxsize=20)
def get_blackout_checkpoint_payload(scenario: str = "CAL01", cutoff: int = 18) -> Dict[str, Any]:
    """Compute and cache full Blackout checkpoint state, forecast, containment, and conflicts."""
    ctx = _get_bundle_and_model()
    bundle = ctx["bundle"]
    cal_model = ctx["cal_model"]

    catalog = bundle["catalog"].set_index("scenario_id")
    scen_id = scenario if scenario in catalog.index else "CAL01"
    cutoff_step = int(cutoff) if int(cutoff) in CUTOFF_STEPS else CUTOFF_STEPS[0]
    init_cell = str(catalog.loc[scen_id, "initial_ignition_cell"])
    ix, iy = cell_id_to_xy(init_cell)

    fc = forecast_checkpoint(
        scenario_id=scen_id,
        cutoff_step=cutoff_step,
        initial_ignition_cell=init_cell,
        terrain_arrays=cal_model["terrain_arrays"],
        spread_law=cal_model["spread_law"],
        thermal_df=bundle["thermal"],
        weather_df=bundle["weather"],
        reliability_profile=cal_model["reliability_profile"],
        calibrators=cal_model["calibrators"],
        n_particles=24,
        seed=2026,
    )

    containment = evaluate_containment_strategies(
        forecast_res=fc,
        resources_df=bundle["resources"],
        terrain_arrays=cal_model["terrain_arrays"],
        spread_law=cal_model["spread_law"],
        horizon_steps=12,
        n_rollouts=4,
        seed=2026,
    )

    obs = fc["obs_result"]
    probs = fc["probs"]
    wu, wv = fc["weather_timeline"][cutoff_step]
    wind_toward_deg = float((np.degrees(np.arctan2(wu, wv)) + 360.0) % 360.0)
    wind_speed_ms = float(np.hypot(wu, wv))
    wind_shift_info = detect_wind_shift_at_cutoff(
        bundle["weather"], scenario_id=scen_id, cutoff_step=cutoff_step
    )

    briefing = generate_blackout_decision_briefing(
        scenario_id=scen_id,
        cutoff_step=cutoff_step,
        probs=probs,
        obs_result=obs,
        containment=containment,
        wind_toward_deg=wind_toward_deg,
        wind_speed_ms=wind_speed_ms,
    )

    return {
        "scenario_id": scen_id,
        "cutoff_step": cutoff_step,
        "cutoff_min": cutoff_step * config.STEP_MIN,
        "n": config.N,
        "cell_m": config.CELL_M,
        "bounds": list(config.BOUNDS),
        "coord_convention": "cartesian_y_north",
        "initial_ignition_cell": init_cell,
        "initial_ignition_xy": [ix, iy],
        "wind_toward_deg": round(wind_toward_deg, 1),
        "wind_speed_ms": round(wind_speed_ms, 2),
        "wind_shift": wind_shift_info,
        "burnable": cal_model["terrain_arrays"]["burnable"].ravel().tolist(),
        "p_burning_now": [round(float(v), 4) for v in probs["p_burning_now"].ravel()],
        "p_affected_now": [round(float(v), 4) for v in probs["p_affected_now"].ravel()],
        "p_new_30": [round(float(v), 4) for v in probs["p_new_30"].ravel()],
        "p_new_60": [round(float(v), 4) for v in probs["p_new_60"].ravel()],
        "p_burning_30": [round(float(v), 4) for v in probs["p_burning_30"].ravel()],
        "p_burning_60": [round(float(v), 4) for v in probs["p_burning_60"].ravel()],
        "p_affected_30": [round(float(v), 4) for v in probs["p_affected_30"].ravel()],
        "p_affected_60": [round(float(v), 4) for v in probs["p_affected_60"].ravel()],
        "uncertainty": [round(float(v), 4) for v in fc["uncertainty"].ravel()],
        "coverage": obs["coverage"].ravel().tolist(),
        "coverage_counts": {
            "blackout": obs["blackout_cells"],
            "observed": obs["observed_cells"],
            "conflicting": obs["conflicting_cells"],
        },
        "source_reliability": obs["source_summary"],
        "conflicts": obs["conflicts"][:40],
        "leakage_audit": fc["leakage_audit"],
        "quality_report": bundle["quality_report"],
        "containment": containment,
        "decision_briefing": briefing,
    }
