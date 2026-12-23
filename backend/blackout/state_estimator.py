"""Probabilistic hidden-state reconstruction combining calibrated physics prior and sensor Bayesian update."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import zlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from .. import config
from .ingest import cell_id_to_xy, filter_packets_at_cutoff
from .reliability import score_packets_at_cutoff

_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)
_SQRT2 = math.sqrt(2.0)

_BURN_DURATION_BY_COVER = {
    "rock": 0,
    "grass": 3,
    "shrub": 5,
    "forest": 8,
}


def _direction_slices(d: int, n: int) -> Tuple[slice, slice]:
    if d == -1:
        return slice(1, n), slice(0, n - 1)
    if d == 1:
        return slice(0, n - 1), slice(1, n)
    return slice(0, n), slice(0, n)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Normalized binary Shannon entropy in [0, 1] bits."""
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def build_terrain_arrays(terrain_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Convert cleaned 4096-row terrain_df into 64x64 NumPy arrays indexed [y, x] (y=North, x=East)."""
    n = config.N
    df = terrain_df.sort_values("idx")
    elev = df["elevation_m"].to_numpy(dtype=np.float32).reshape(n, n)
    fuel = df["fuel_density"].to_numpy(dtype=np.float32).reshape(n, n)
    moist = df["fuel_moisture"].to_numpy(dtype=np.float32).reshape(n, n)
    burnable = df["burnable"].to_numpy(dtype=np.uint8).reshape(n, n)
    burn_steps = (
        df["land_cover"]
        .map(lambda c: _BURN_DURATION_BY_COVER.get(str(c).lower(), 4))
        .to_numpy(dtype=np.int32)
        .reshape(n, n)
    )
    return {
        "elev": elev,
        "fuel": fuel,
        "moist": moist,
        "burnable": burnable,
        "burn_steps": burn_steps,
    }


def fit_spread_law(hist_transitions_df: pd.DataFrame) -> Dict[str, Any]:
    """Calibrate spread probability law on core_reference/historical_transitions.csv."""
    ht = hist_transitions_df.copy()
    is_diag = (ht["distance_m"].to_numpy(dtype=np.float64) > 120.0).astype(np.float64)
    X = np.column_stack(
        [
            ht["fuel_density"].to_numpy(dtype=np.float64),
            ht["moisture"].to_numpy(dtype=np.float64),
            ht["slope_deg"].to_numpy(dtype=np.float64),
            ht["wind_toward_target_ms"].to_numpy(dtype=np.float64),
            is_diag,
        ]
    )
    y = ht["ignited_next_step"].to_numpy(dtype=np.int32)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    probs = clf.predict_proba(X)[:, 1]
    return {
        "intercept": float(clf.intercept_[0]),
        "coef_fuel": float(clf.coef_[0][0]),
        "coef_moist": float(clf.coef_[0][1]),
        "coef_slope_deg": float(clf.coef_[0][2]),
        "coef_wind_ms": float(clf.coef_[0][3]),
        "coef_diag": float(clf.coef_[0][4]),
        "train_auc": round(float(roc_auc_score(y, probs)), 4),
        "train_brier": round(float(brier_score_loss(y, probs)), 4),
    }


def extract_causal_weather_timeline(
    weather_filtered: pd.DataFrame,
    max_step: int,
    cutoff_step: int,
) -> List[Tuple[float, float]]:
    """Build per-step (wind_u_east_ms, wind_v_north_ms) strictly from packets with available_step <= cutoff_step.

    For step t <= cutoff_step, uses causal packets (event_step <= t) with recency decay;
    for forecast steps t > cutoff_step, persists the latest observed wind vector at cutoff_step.
    """
    if len(weather_filtered) > 0:
        max_avail = int(weather_filtered["available_step"].max())
        if max_avail > int(cutoff_step):
            raise AssertionError(f"Weather leakage detected: {max_avail} > {cutoff_step}")

    valid = weather_filtered.dropna(subset=["wind_speed_ms", "wind_toward_deg"]).copy()
    if len(valid) == 0:
        return [(0.0, 0.0)] * (max_step + 1)

    rad = np.radians(valid["wind_toward_deg"].to_numpy(dtype=np.float64))
    ws = valid["wind_speed_ms"].to_numpy(dtype=np.float64)
    valid["wu"] = ws * np.sin(rad)
    valid["wv"] = ws * np.cos(rad)
    esteps = valid["event_step"].to_numpy(dtype=np.float64)
    delays = np.maximum(0.0, valid["delay_steps"].to_numpy(dtype=np.float64))
    w_base = np.exp(-delays / 10.0)

    timeline: List[Tuple[float, float]] = []
    # Fallback earliest available vector if early steps lack packets
    earliest_idx = int(np.argmin(esteps))
    fallback_uv = (float(valid["wu"].iloc[earliest_idx]), float(valid["wv"].iloc[earliest_idx]))

    for t in range(max_step + 1):
        obs_t = min(t, int(cutoff_step))
        mask = esteps <= obs_t
        if not np.any(mask):
            timeline.append(fallback_uv)
            continue
        age = obs_t - esteps[mask]
        weights = w_base[mask] * np.exp(-age / 5.0)
        wsum = float(np.sum(weights))
        if wsum <= 1e-9:
            timeline.append(fallback_uv)
        else:
            wu_mean = float(np.sum(weights * valid["wu"].to_numpy()[mask]) / wsum)
            wv_mean = float(np.sum(weights * valid["wv"].to_numpy()[mask]) / wsum)
            timeline.append((wu_mean, wv_mean))
    return timeline


def _precompute_static_logits(
    terrain_arrays: Dict[str, np.ndarray], spread_law: Dict[str, Any]
) -> List[Tuple[slice, slice, slice, slice, float, float, float, np.ndarray]]:
    """Precompute static terrain logit terms per 8-neighbor direction on the 64x64 grid."""
    n = config.N
    elev = terrain_arrays["elev"]
    fuel = terrain_arrays["fuel"]
    moist = terrain_arrays["moist"]

    base_logit = (
        spread_law["intercept"]
        + spread_law["coef_fuel"] * fuel
        + spread_law["coef_moist"] * moist
    )

    dir_terms = []
    for dx, dy in _OFFSETS:
        is_diag = dx != 0 and dy != 0
        dist_cells = _SQRT2 if is_diag else 1.0
        dist_m = config.CELL_M * dist_cells
        sy_i, sy_j = _direction_slices(dy, n)
        sx_i, sx_j = _direction_slices(dx, n)

        slope_deg = np.degrees(np.arctan((elev[sy_j, sx_j] - elev[sy_i, sx_i]) / dist_m))
        slope_deg = np.clip(slope_deg, -35.0, 35.0)

        static_logit = (
            base_logit[sy_j, sx_j]
            + spread_law["coef_slope_deg"] * slope_deg
            + (spread_law["coef_diag"] if is_diag else 0.0)
        ).astype(np.float64)

        ux = dx / dist_cells
        uy = dy / dist_cells
        dir_terms.append((sy_i, sy_j, sx_i, sx_j, ux, uy, dist_cells, static_logit))
    return dir_terms


def step_ensemble_ca(
    burning_particles: np.ndarray,
    affected_particles: np.ndarray,
    burn_age_particles: np.ndarray,
    terrain_arrays: Dict[str, np.ndarray],
    dir_terms: List[Tuple[slice, slice, slice, slice, float, float, float, np.ndarray]],
    spread_law: Dict[str, Any],
    wind_u: np.ndarray,
    wind_v: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance M ensemble particles by 1 step (10 min) with vectorized spread law."""
    m, n, _ = burning_particles.shape
    burnable = terrain_arrays["burnable"] > 0
    burn_steps = terrain_arrays["burn_steps"]

    no_ignite = np.ones((m, n, n), dtype=np.float64)
    eligible = (affected_particles == 0) & burnable[None, :, :]

    coef_w = spread_law["coef_wind_ms"]
    for sy_i, sy_j, sx_i, sx_j, ux, uy, _, static_logit in dir_terms:
        active = (burning_particles[:, sy_i, sx_i] == 1) & eligible[:, sy_j, sx_j]
        pm, py_rel, px_rel = np.nonzero(active)
        if len(pm) == 0:
            continue
        wind_toward = wind_u[pm] * ux + wind_v[pm] * uy
        logits = static_logit[py_rel, px_rel] + coef_w * wind_toward
        p_vals = _sigmoid(logits)
        sub_no_ign = no_ignite[:, sy_j, sx_j]
        sub_no_ign[pm, py_rel, px_rel] *= 1.0 - p_vals

    ignite_prob = 1.0 - no_ignite
    rand_u = rng.random((m, n, n))
    new_ignitions = eligible & (rand_u < ignite_prob)

    # Age burning cells and burn out
    next_age = np.where(burning_particles == 1, burn_age_particles + 1, 0)
    burned_out = (burning_particles == 1) & (next_age >= burn_steps[None, :, :])

    next_burning = np.where(burned_out, 0, burning_particles)
    next_burning = np.where(new_ignitions, 1, next_burning)
    next_age = np.where(burned_out, 0, next_age)
    next_age = np.where(new_ignitions, 0, next_age)
    next_affected = np.where(new_ignitions, 1, affected_particles)

    return next_burning, next_affected, next_age


def _assimilate_observations_into_particles(
    p_burn: np.ndarray,
    p_aff: np.ndarray,
    terrain_arrays: Dict[str, np.ndarray],
    obs_result: Dict[str, Any],
    n_particles: int,
    rng: np.random.Generator,
    use_observations: bool = True,
    fusion_gain_burn: float = 2.0,
    fusion_gain_aff: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fuse physics prior probabilities with reliability-weighted thermal observations in log-odds space."""
    burnable = terrain_arrays["burnable"] > 0
    burn_steps = terrain_arrays["burn_steps"]

    if not use_observations:
        post_burn = np.where(burnable, np.clip(p_burn, 0.0, 1.0), 0.0)
        post_aff = np.where(burnable, np.clip(np.maximum(p_aff, post_burn), 0.0, 1.0), 0.0)
    else:
        obs_b = obs_result["obs_burn_prob"]
        w_b = obs_result["obs_burn_weight"]
        obs_a = obs_result["obs_aff_prob"]
        w_a = obs_result["obs_aff_weight"]

        # Log-odds Bayesian fusion without damping the entropy gate on fresh observations
        has_b = np.isfinite(obs_b) & (w_b > 0.0)
        near_fire = (p_aff > 0.01) | (p_burn > 0.01)
        llr_burn = np.where(has_b & near_fire, fusion_gain_burn * np.minimum(w_b, 1.5) * (obs_b - 0.42), 0.0)
        post_burn = np.asarray(_sigmoid(_logit(p_burn) + llr_burn), dtype=np.float64)
        post_burn = np.where(burnable, np.clip(post_burn, 0.0, 1.0), 0.0)

        # Log-odds Bayesian fusion for cumulative affected_now
        has_a = np.isfinite(obs_a) & (w_a > 0.0)
        llr_aff = np.where(has_a & near_fire, fusion_gain_aff * np.minimum(w_a, 1.2) * (obs_a - 0.46), 0.0)
        post_aff = np.asarray(_sigmoid(_logit(p_aff) + llr_aff), dtype=np.float64)
        post_aff = np.where(burnable, np.clip(np.maximum(post_aff, post_burn), 0.0, 1.0), 0.0)

    # Sample posterior particle states consistent with (post_burn, post_aff) for forecasting
    u_draw = rng.random((n_particles, config.N, config.N))
    p_b_part = (u_draw < post_burn[None, :, :]).astype(np.uint8)
    # Cells not burning are affected with conditional probability (post_aff - post_burn)/(1 - post_burn)
    cond_burned_out = np.where(
        post_burn < 0.999,
        np.clip((post_aff - post_burn) / np.maximum(1.0 - post_burn, 1e-4), 0.0, 1.0),
        0.0,
    )
    u_draw2 = rng.random((n_particles, config.N, config.N))
    p_a_part = np.where(p_b_part == 1, 1, (u_draw2 < cond_burned_out[None, :, :]).astype(np.uint8))

    # Assign plausible remaining burn age for active cells
    max_age = np.maximum(1, burn_steps - 1)
    age_part = np.where(
        p_b_part == 1,
        rng.integers(0, np.maximum(1, max_age[None, :, :]), size=(n_particles, config.N, config.N)),
        0,
    ).astype(np.int32)

    return post_burn, post_aff, p_b_part, p_a_part, age_part


def compute_physics_prior_at_cutoff(
    scenario_id: str,
    cutoff_step: int,
    initial_ignition_cell: str,
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    weather_filtered: pd.DataFrame,
    n_particles: int = 24,
    seed: int = 2026,
    use_weather_packets: bool = True,
) -> Dict[str, Any]:
    """Run causal physics ensemble from step 0..cutoff_step once so observation/LOOCV variants can reuse it."""
    n = config.N
    rng = np.random.default_rng([seed, zlib.crc32(scenario_id.encode("utf-8")) % 100000, int(cutoff_step)])

    weather_timeline = extract_causal_weather_timeline(weather_filtered, cutoff_step, cutoff_step)
    if not use_weather_packets:
        weather_timeline = [weather_timeline[0]] * len(weather_timeline)

    dir_terms = _precompute_static_logits(terrain_arrays, spread_law)

    ix, iy = cell_id_to_xy(initial_ignition_cell)
    burning = np.zeros((n_particles, n, n), dtype=np.uint8)
    affected = np.zeros((n_particles, n, n), dtype=np.uint8)
    burn_age = np.zeros((n_particles, n, n), dtype=np.int32)
    burning[:, iy, ix] = 1
    affected[:, iy, ix] = 1

    wind_u_bias = rng.normal(0.0, 1.35, size=n_particles)
    wind_v_bias = rng.normal(0.0, 1.35, size=n_particles)

    for t in range(1, int(cutoff_step) + 1):
        wu_base, wv_base = weather_timeline[t]
        wu_step = wu_base + wind_u_bias + rng.normal(0.0, 0.5, size=n_particles)
        wv_step = wv_base + wind_v_bias + rng.normal(0.0, 0.5, size=n_particles)
        burning, affected, burn_age = step_ensemble_ca(
            burning, affected, burn_age, terrain_arrays, dir_terms, spread_law, wu_step, wv_step, rng
        )

    return {
        "prior_burn": burning.mean(axis=0),
        "prior_aff": affected.mean(axis=0),
        "weather_timeline": weather_timeline,
        "dir_terms": dir_terms,
        "rng_state": rng.bit_generator.state,
    }


def reconstruct_state_at_checkpoint(
    scenario_id: str,
    cutoff_step: int,
    initial_ignition_cell: str,
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    thermal_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    reliability_profile: Dict[str, Any],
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
    """Reconstruct probabilistic hidden fire state at cutoff_step with zero future leakage."""
    n = config.N
    if precomputed_audits is not None and precomputed_obs is not None:
        th_audit = precomputed_audits["thermal"]
        wp_audit = precomputed_audits["weather"]
        obs_result = precomputed_obs
        wp_filt = None
    else:
        th_filt, th_audit = filter_packets_at_cutoff(thermal_df, scenario_id, cutoff_step)
        wp_filt, wp_audit = filter_packets_at_cutoff(weather_df, scenario_id, cutoff_step)
        obs_result = score_packets_at_cutoff(
            th_filt,
            reliability_profile,
            cutoff_step,
            use_reliability=use_reliability,
            use_latency=use_latency,
        )

    if precomputed_prior is not None:
        prior_burn = precomputed_prior["prior_burn"]
        prior_aff = precomputed_prior["prior_aff"]
        weather_timeline = precomputed_prior["weather_timeline"]
        dir_terms = precomputed_prior["dir_terms"]
        rng = np.random.default_rng()
        rng.bit_generator.state = precomputed_prior["rng_state"]
    else:
        if wp_filt is None:
            wp_filt, wp_audit = filter_packets_at_cutoff(weather_df, scenario_id, cutoff_step)
        prior_ctx = compute_physics_prior_at_cutoff(
            scenario_id=scenario_id,
            cutoff_step=cutoff_step,
            initial_ignition_cell=initial_ignition_cell,
            terrain_arrays=terrain_arrays,
            spread_law=spread_law,
            weather_filtered=wp_filt,
            n_particles=n_particles,
            seed=seed,
            use_weather_packets=use_weather_packets,
        )
        prior_burn = prior_ctx["prior_burn"]
        prior_aff = prior_ctx["prior_aff"]
        weather_timeline = prior_ctx["weather_timeline"]
        dir_terms = prior_ctx["dir_terms"]
        rng = np.random.default_rng()
        rng.bit_generator.state = prior_ctx["rng_state"]

    burnable = terrain_arrays["burnable"] > 0
    post_burn, post_aff, post_b_part, post_a_part, post_age_part = _assimilate_observations_into_particles(
        prior_burn,
        prior_aff,
        terrain_arrays,
        obs_result,
        n_particles=n_particles,
        rng=rng,
        use_observations=use_observations,
        fusion_gain_burn=fusion_gain_burn,
        fusion_gain_aff=fusion_gain_aff,
    )

    # Uncertainty map: entropy of burning + affected, boosted where sensors conflict or blackout
    entropy_grid = 0.5 * binary_entropy(post_burn) + 0.5 * binary_entropy(post_aff)
    cov = obs_result["coverage"]
    uncertainty = np.where(cov == 2, np.clip(entropy_grid + 0.20, 0.0, 1.0), entropy_grid)
    uncertainty = np.where(burnable, uncertainty, 0.0)

    return {
        "scenario_id": scenario_id,
        "cutoff_step": int(cutoff_step),
        "prior_burning_now": prior_burn,
        "prior_affected_now": prior_aff,
        "p_burning_now": post_burn,
        "p_affected_now": post_aff,
        "uncertainty": uncertainty,
        "particles_burning": post_b_part,
        "particles_affected": post_a_part,
        "particles_age": post_age_part,
        "weather_timeline": weather_timeline,
        "dir_terms": dir_terms,
        "obs_result": obs_result,
        "leakage_audit": {
            "thermal": th_audit,
            "weather": wp_audit,
        },
    }
