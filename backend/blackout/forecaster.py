"""+30 min and +60 min probabilistic wildfire spread forecaster with CAL01 LOOCV calibration."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence
import zlib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .. import config
from .ingest import CUTOFF_STEPS, filter_packets_at_cutoff
from .reliability import fit_source_reliability
from .state_estimator import (
    _logit,
    build_terrain_arrays,
    compute_physics_prior_at_cutoff,
    fit_spread_law,
    reconstruct_state_at_checkpoint,
    step_ensemble_ca,
)


def rollout_horizon_ensemble(
    state_res: Dict[str, Any],
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    horizon_steps: Sequence[int] = (3, 6),
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """Roll posterior ensemble forward to +3 (30m) and +6 (60m) steps."""
    cutoff_step = int(state_res["cutoff_step"])
    scen = str(state_res["scenario_id"])
    rng = np.random.default_rng([seed, zlib.crc32(scen.encode("utf-8")) % 100000, cutoff_step, 99])

    burning = state_res["particles_burning"].copy()
    affected = state_res["particles_affected"].copy()
    burn_age = state_res["particles_age"].copy()
    affected_now = affected.copy()

    n_particles = burning.shape[0]
    wu_base, wv_base = state_res["weather_timeline"][cutoff_step]
    wind_u_bias = rng.normal(0.0, 1.35, size=n_particles)
    wind_v_bias = rng.normal(0.0, 1.35, size=n_particles)
    dir_terms = state_res["dir_terms"]
    burnable = terrain_arrays["burnable"] > 0

    max_h = max(horizon_steps)
    outputs: Dict[str, np.ndarray] = {}

    for h in range(1, max_h + 1):
        wu_step = wu_base + wind_u_bias + rng.normal(0.0, 0.55, size=n_particles)
        wv_step = wv_base + wind_v_bias + rng.normal(0.0, 0.55, size=n_particles)
        burning, affected, burn_age = step_ensemble_ca(
            burning, affected, burn_age, terrain_arrays, dir_terms, spread_law, wu_step, wv_step, rng
        )
        if h in horizon_steps:
            suffix = "30" if h == 3 else ("60" if h == 6 else str(h * config.STEP_MIN))
            p_b = np.where(burnable, burning.mean(axis=0), 0.0)
            p_a = np.where(burnable, affected.mean(axis=0), 0.0)
            p_new = np.where(
                burnable,
                ((affected == 1) & (affected_now == 0)).mean(axis=0),
                0.0,
            )
            outputs[f"p_burning_{suffix}"] = np.clip(p_b, 0.0, 1.0)
            outputs[f"p_affected_{suffix}"] = np.clip(p_a, 0.0, 1.0)
            outputs[f"p_new_{suffix}"] = np.clip(p_new, 0.0, 1.0)

    return outputs


def fit_calibrators_from_samples(
    raw_forecasts: List[Dict[str, np.ndarray]],
    truth_targets: List[Dict[str, np.ndarray]],
    burnable_mask: np.ndarray,
    method: str = "platt",
) -> Dict[str, Any]:
    """Fit probability calibrators for burning_now, affected_now, new_30, new_60 on CAL01 checkpoints."""
    calibrators: Dict[str, Any] = {"method": method, "models": {}}
    burn_flat = burnable_mask.ravel() > 0

    for target_key in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for rf, tf in zip(raw_forecasts, truth_targets):
            p = rf[target_key].ravel()[burn_flat]
            y = tf[target_key].ravel()[burn_flat]
            xs.append(p)
            ys.append(y)

        X_arr = np.concatenate(xs)
        y_arr = np.concatenate(ys).astype(np.int32)

        if len(np.unique(y_arr)) < 2:
            calibrators["models"][target_key] = None
            continue

        if method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(X_arr, y_arr)
            calibrators["models"][target_key] = iso
        else:
            # Platt scaling on logit(p) + raw p for smooth well-behaved probability calibration
            X_feat = np.column_stack([_logit(X_arr), X_arr])
            lr = LogisticRegression(max_iter=500)
            lr.fit(X_feat, y_arr)
            calibrators["models"][target_key] = lr

    return calibrators


def apply_calibrators(
    raw_forecast: Dict[str, np.ndarray],
    calibrators: Optional[Dict[str, Any]],
    burnable_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Apply fitted calibrators and enforce [0,1], burnable=0->0, and temporal consistency."""
    out = {k: np.array(v, dtype=np.float64, copy=True) for k, v in raw_forecast.items()}
    burnable = burnable_mask > 0

    if calibrators is not None:
        method = calibrators.get("method", "platt")
        models = calibrators.get("models", {})
        for key in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
            model = models.get(key)
            if model is None or key not in out:
                continue
            p_flat = out[key].ravel()
            if method == "isotonic":
                cal_flat = model.predict(p_flat)
            else:
                X_feat = np.column_stack([_logit(p_flat), p_flat])
                cal_flat = model.predict_proba(X_feat)[:, 1]
            out[key] = cal_flat.reshape(out[key].shape)

    # Enforce physical bounds, burnable=0 constraint, and cumulative monotonicity
    for key in list(out.keys()):
        out[key] = np.where(burnable, np.clip(out[key], 0.0, 1.0), 0.0)

    out["p_affected_now"] = np.maximum(out["p_affected_now"], out["p_burning_now"])
    out["p_new_30"] = np.minimum(out["p_new_30"], 1.0 - out["p_affected_now"])
    out["p_new_60"] = np.minimum(
        np.maximum(out["p_new_60"], out["p_new_30"]),
        1.0 - out["p_affected_now"],
    )
    out["p_affected_30"] = np.clip(
        np.maximum(out["p_affected_30"], out["p_affected_now"] + out["p_new_30"]),
        0.0,
        1.0,
    )
    out["p_affected_60"] = np.clip(
        np.maximum(out["p_affected_60"], np.maximum(out["p_affected_30"], out["p_affected_now"] + out["p_new_60"])),
        0.0,
        1.0,
    )
    for key in list(out.keys()):
        out[key] = np.where(burnable, np.clip(out[key], 0.0, 1.0), 0.0)

    return out


def forecast_checkpoint(
    scenario_id: str,
    cutoff_step: int,
    initial_ignition_cell: str,
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    thermal_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    reliability_profile: Dict[str, Any],
    calibrators: Optional[Dict[str, Any]] = None,
    n_particles: int = 24,
    seed: int = 2026,
    use_observations: bool = True,
    use_reliability: bool = True,
    use_latency: bool = True,
    use_weather_packets: bool = True,
    fusion_gain_burn: float = 2.0,
    fusion_gain_aff: float = 1.0,
    precomputed_prior: Optional[Dict[str, Any]] = None,
    precomputed_obs: Optional[Dict[str, Any]] = None,
    precomputed_audits: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run state estimation + +30m/+60m ensemble rollout + probability calibration."""
    state_res = reconstruct_state_at_checkpoint(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step,
        initial_ignition_cell=initial_ignition_cell,
        terrain_arrays=terrain_arrays,
        spread_law=spread_law,
        thermal_df=thermal_df,
        weather_df=weather_df,
        reliability_profile=reliability_profile,
        n_particles=n_particles,
        seed=seed,
        use_observations=use_observations,
        use_reliability=use_reliability,
        use_latency=use_latency,
        use_weather_packets=use_weather_packets,
        fusion_gain_burn=fusion_gain_burn,
        fusion_gain_aff=fusion_gain_aff,
        precomputed_prior=precomputed_prior,
        precomputed_obs=precomputed_obs,
        precomputed_audits=precomputed_audits,
    )

    horizons = rollout_horizon_ensemble(
        state_res=state_res,
        terrain_arrays=terrain_arrays,
        spread_law=spread_law,
        horizon_steps=(3, 6),
        seed=seed,
    )

    raw_probs = {
        "p_burning_now": state_res["p_burning_now"],
        "p_affected_now": state_res["p_affected_now"],
        **horizons,
    }
    cal_probs = apply_calibrators(raw_probs, calibrators, terrain_arrays["burnable"])

    return {
        "scenario_id": scenario_id,
        "cutoff_step": int(cutoff_step),
        "raw_probs": raw_probs,
        "probs": cal_probs,
        "uncertainty": state_res["uncertainty"],
        "obs_result": state_res["obs_result"],
        "weather_timeline": state_res["weather_timeline"],
        "leakage_audit": state_res["leakage_audit"],
        "particles_burning": state_res["particles_burning"],
        "particles_affected": state_res["particles_affected"],
        "particles_age": state_res["particles_age"],
    }


def fit_full_cal01_model(
    bundle: Dict[str, Any],
    n_particles: int = 24,
    seed: int = 2026,
    precomputed_priors: Optional[Dict[int, Dict[str, Any]]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Calibrate spread law, source reliability, and Platt calibrators strictly on CAL01."""
    t0 = time.perf_counter()
    terrain_arrays = build_terrain_arrays(bundle["terrain"])
    spread_law = fit_spread_law(bundle["hist_transitions"])
    rel_profile = fit_source_reliability(bundle["thermal"], bundle["cal_truth"])
    cal_truth = bundle["cal_truth"]

    raw_list: List[Dict[str, np.ndarray]] = []
    truth_list: List[Dict[str, np.ndarray]] = []

    for idx, cs in enumerate(CUTOFF_STEPS, start=1):
        prior_cs = precomputed_priors.get(cs) if precomputed_priors else None
        if prior_cs is None:
            wp_f, _ = filter_packets_at_cutoff(bundle["weather"], "CAL01", cs)
            prior_cs = compute_physics_prior_at_cutoff(
                "CAL01", cs, "C2015", terrain_arrays, spread_law, wp_f, n_particles=n_particles, seed=seed
            )
        fc = forecast_checkpoint(
            scenario_id="CAL01",
            cutoff_step=cs,
            initial_ignition_cell="C2015",
            terrain_arrays=terrain_arrays,
            spread_law=spread_law,
            thermal_df=bundle["thermal"],
            weather_df=bundle["weather"],
            reliability_profile=rel_profile,
            calibrators=None,
            n_particles=n_particles,
            seed=seed,
            precomputed_prior=prior_cs,
        )
        sub = cal_truth[cal_truth["cutoff_step"] == cs].sort_values("cell_idx")
        n = config.N
        truth_list.append(
            {
                "p_burning_now": sub["burning_now"].to_numpy().reshape(n, n),
                "p_affected_now": sub["affected_now"].to_numpy().reshape(n, n),
                "p_new_30": sub["new_affected_3"].to_numpy().reshape(n, n),
                "p_new_60": sub["new_affected_6"].to_numpy().reshape(n, n),
            }
        )
        raw_list.append(fc["raw_probs"])
        if verbose:
            print(
                f"[calibrate] CAL01 cutoff={cs} ({idx}/{len(CUTOFF_STEPS)}) elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    calibrators = fit_calibrators_from_samples(
        raw_list, truth_list, terrain_arrays["burnable"], method="platt"
    )
    if verbose:
        print(
            f"[calibrate] Done ({n_particles} particles) in {time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    return {
        "terrain_arrays": terrain_arrays,
        "spread_law": spread_law,
        "reliability_profile": rel_profile,
        "calibrators": calibrators,
    }
