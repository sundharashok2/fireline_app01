"""Cached Blackout service powering the FastAPI checkpoint endpoint and one-command pipeline."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict
import numpy as np

from .. import config
from ..adaption_layer import generate_blackout_decision_briefing
from .containment import evaluate_containment_strategies
from .forecaster import fit_full_cal01_model, forecast_checkpoint
from .ingest import CUTOFF_STEPS, cell_id_to_xy, run_blackout_ingest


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
