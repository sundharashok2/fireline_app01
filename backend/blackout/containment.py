"""Uncertainty-aware multi-agent containment planning & baseline comparison for Blackout."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .. import config
from .ingest import cell_id_to_xy, xy_to_cell_id
from .state_estimator import _precompute_static_logits, step_ensemble_ca

_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)
_DIAG_STEP_DIST = 1.414


def parse_units(resources_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Parse U1..U6 constraints from core_reference/resources.csv."""
    units: List[Dict[str, Any]] = []
    for row in resources_df.itertuples(index=False):
        sx, sy = cell_id_to_xy(str(row.start_cell))
        speed_m_per_min = float(row.speed_m_per_min)
        cooldown_min = float(row.cooldown_min)
        move_cells = max(1, int(round(speed_m_per_min * config.STEP_MIN / config.CELL_M)))
        cooldown_steps = max(1, int(math.ceil(cooldown_min / config.STEP_MIN)))
        units.append(
            {
                "unit_id": str(row.unit_id),
                "start_cell": str(row.start_cell),
                "start_xy": [sx, sy],
                "speed_m_per_min": speed_m_per_min,
                "max_move_cells": move_cells,
                "capacity_cells": int(row.capacity_cells),
                "cooldown_min": cooldown_min,
                "cooldown_steps": cooldown_steps,
            }
        )
    return units


def compute_expected_threat_map(probs: Dict[str, np.ndarray]) -> np.ndarray:
    """Compute cell-level expected spread threat combining active burning and +30m/+60m spread."""
    p_burn = probs["p_burning_now"]
    spread_pot = 0.6 * probs["p_new_30"] + 0.4 * probs["p_new_60"]
    padded = np.pad(spread_pot, 1, mode="constant")
    neigh_spread = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    )
    return p_burn * (0.5 + neigh_spread)


def plan_uncertainty_aware_dispatch(
    units_spec: List[Dict[str, Any]],
    probs: Dict[str, np.ndarray],
    uncertainty: np.ndarray,
    burnable: np.ndarray,
    uncertainty_penalty: float = 0.55,
    exclusion_radius: float = 4.0,
) -> List[Dict[str, Any]]:
    """Plan initial unit dispatch from forecast probabilities & uncertainty with anti-pileup."""
    n = config.N
    p_burn = probs["p_burning_now"]
    threat_map = compute_expected_threat_map(probs)

    # Candidate active-fire cells (p_burning_now >= 0.08 and burnable)
    cand_y, cand_x = np.nonzero((p_burn >= 0.08) & (burnable > 0))
    if len(cand_x) == 0:
        cand_y, cand_x = np.nonzero((probs["p_new_30"] >= 0.05) & (burnable > 0))

    if len(cand_x) == 0:
        return [
            {
                "unit_id": u["unit_id"],
                "start_cell": u["start_cell"],
                "target_cell": None,
                "target_xy": None,
                "p_burning": 0.0,
                "uncertainty": 0.0,
                "expected_threat": 0.0,
                "distance_cells": 0.0,
                "reason": "No high-threat active cells above threshold.",
            }
            for u in units_spec
        ]

    cx_f = cand_x.astype(np.float64)
    cy_f = cand_y.astype(np.float64)
    c_threat = threat_map[cand_y, cand_x]
    c_unc = uncertainty[cand_y, cand_x]
    c_pburn = p_burn[cand_y, cand_x]
    robust_threat = c_threat * np.maximum(0.15, 1.0 - uncertainty_penalty * c_unc)

    eligible = np.ones(len(cand_x), dtype=bool)
    plan: List[Dict[str, Any]] = []

    for u in units_spec:
        ux, uy = u["start_xy"]
        dists = np.hypot(cx_f - ux, cy_f - uy)
        scores = robust_threat / (1.0 + dists / 4.0)
        masked_scores = np.where(eligible, scores, -1.0)
        best_idx = int(np.argmax(masked_scores))

        # Fall back to best non-excluded if all cells were within exclusion radius
        if masked_scores[best_idx] <= 0.0:
            best_idx = int(np.argmax(scores))

        tx, ty = int(cand_x[best_idx]), int(cand_y[best_idx])
        eligible &= np.hypot(cx_f - tx, cy_f - ty) >= exclusion_radius

        pb_val = float(c_pburn[best_idx])
        unc_val = float(c_unc[best_idx])
        th_val = float(c_threat[best_idx])
        d_val = float(dists[best_idx])
        t_cell = xy_to_cell_id(tx, ty)

        plan.append(
            {
                "unit_id": u["unit_id"],
                "start_cell": u["start_cell"],
                "target_cell": t_cell,
                "target_xy": [tx, ty],
                "p_burning": round(pb_val, 3),
                "uncertainty": round(unc_val, 3),
                "expected_threat": round(th_val, 3),
                "distance_cells": round(d_val, 1),
                "reason": (
                    f"{u['unit_id']} -> {t_cell} ({tx},{ty}): P(burn)={pb_val:.2f}, "
                    f"uncertainty={unc_val:.2f}, threat={th_val:.2f}, dist={d_val:.1f} cells."
                ),
            }
        )

    return plan


def _move_unit_fast(
    ux: int,
    uy: int,
    tx: int,
    ty: int,
    burning: np.ndarray,
    burnable: np.ndarray,
    max_moves: int,
) -> Tuple[int, int, float]:
    n = config.N
    cx, cy = ux, uy
    dist_cells = 0.0
    for _ in range(max_moves):
        if max(abs(cx - tx), abs(cy - ty)) <= 1:
            break
        cur_d = math.hypot(tx - cx, ty - cy)
        best_next = None
        best_d = cur_d - 1e-6
        for dx, dy in _OFFSETS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < n and 0 <= ny < n and burnable[ny, nx] > 0 and burning[ny, nx] == 0:
                nd = math.hypot(tx - nx, ty - ny)
                if nd < best_d:
                    best_d = nd
                    best_next = (nx, ny)
        if best_next is None:
            break
        nx, ny = best_next
        dist_cells += _DIAG_STEP_DIST if (nx != cx and ny != cy) else 1.0
        cx, cy = nx, ny
    return cx, cy, dist_cells


def evaluate_containment_strategies(
    forecast_res: Dict[str, Any],
    resources_df: pd.DataFrame,
    terrain_arrays: Dict[str, np.ndarray],
    spread_law: Dict[str, Any],
    horizon_steps: int = 12,
    n_rollouts: int = 6,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compare uncertainty-aware forecast dispatch vs nearest, random, and none over identical rollouts."""
    n = config.N
    units_spec = parse_units(resources_df)
    probs = forecast_res["probs"]
    uncertainty = forecast_res["uncertainty"]
    burnable = terrain_arrays["burnable"]
    cutoff_step = int(forecast_res["cutoff_step"])
    wu_base, wv_base = forecast_res["weather_timeline"][cutoff_step]
    dir_terms = _precompute_static_logits(terrain_arrays, spread_law)

    # Initial dispatch plan from checkpoint forecast
    smart_plan = plan_uncertainty_aware_dispatch(
        units_spec, probs, uncertainty, burnable
    )

    p_b_part = forecast_res["particles_burning"]
    p_a_part = forecast_res["particles_affected"]
    p_age_part = forecast_res["particles_age"]
    k_roll = min(n_rollouts, p_b_part.shape[0])

    burnable_coords = np.argwhere(burnable > 0)
    threat_map_static = compute_expected_threat_map(probs)
    robust_static = threat_map_static * np.maximum(0.15, 1.0 - 0.55 * uncertainty)

    strategies = ("none", "random", "nearest", "smart_uncertainty")
    summary: Dict[str, Dict[str, float]] = {}

    for strat in strategies:
        burned_total_list: List[float] = []
        additional_burned_list: List[float] = []
        travel_km_list: List[float] = []
        suppressed_list: List[float] = []
        contained_cnt = 0

        for r_idx in range(k_roll):
            burning = p_b_part[r_idx].copy()
            affected = p_a_part[r_idx].copy()
            burn_age = p_age_part[r_idx].copy()
            wet_timer = np.zeros((n, n), dtype=np.int32)
            init_aff = int(np.sum(affected))

            units = [
                {
                    "id": u["unit_id"],
                    "x": u["start_xy"][0],
                    "y": u["start_xy"][1],
                    "max_move": u["max_move_cells"],
                    "cap": u["capacity_cells"],
                    "cd_steps": u["cooldown_steps"],
                    "cd": 0,
                    "target": None,
                }
                for u in units_spec
            ]

            rng_fire = np.random.default_rng([seed, cutoff_step, r_idx, 505])
            rng_strat = np.random.default_rng([seed, cutoff_step, r_idx, 909])
            travel_cells = 0.0
            suppressed = 0

            for step in range(1, horizon_steps + 1):
                # Advance single-particle fire spread (with wet firebreak attenuation 0.12)
                b_m = burning[None, :, :]
                a_m = affected[None, :, :]
                age_m = burn_age[None, :, :]
                wu = np.array([wu_base + rng_fire.normal(0.0, 0.5)])
                wv = np.array([wv_base + rng_fire.normal(0.0, 0.5)])
                nb, na, nage = step_ensemble_ca(
                    b_m, a_m, age_m, terrain_arrays, dir_terms, spread_law, wu, wv, rng_fire
                )
                # Apply wet firebreak protection to newly ignited cells
                newly = (na[0] == 1) & (affected == 0)
                if np.any(newly & (wet_timer > 0)):
                    keep = rng_fire.random((n, n)) < config.UNIT_WET_MULTIPLIER
                    blocked = newly & (wet_timer > 0) & (~keep)
                    nb[0][blocked] = 0
                    na[0][blocked] = 0
                burning, affected, burn_age = nb[0], na[0], nage[0]

                if np.any(wet_timer > 0):
                    wet_timer[wet_timer > 0] -= 1

                if strat == "none" or not np.any(burning == 1):
                    continue

                b_y, b_x = np.nonzero(burning == 1)
                b_xf = b_x.astype(np.float64)
                b_yf = b_y.astype(np.float64)
                eligible = np.ones(len(b_x), dtype=bool)

                if strat == "smart_uncertainty":
                    unburned_fuel = ((affected == 0) & (burnable > 0)).astype(np.float64)
                    pad_uf = np.pad(unburned_fuel, 1, mode="constant")
                    live_neighbors = (
                        pad_uf[:-2, :-2] + pad_uf[:-2, 1:-1] + pad_uf[:-2, 2:]
                        + pad_uf[1:-1, :-2] + pad_uf[1:-1, 2:]
                        + pad_uf[2:, :-2] + pad_uf[2:, 1:-1] + pad_uf[2:, 2:]
                    )
                    live_threat_arr = (
                        (0.3 + live_neighbors[b_y, b_x])
                        * np.maximum(0.2, 1.0 - 0.45 * uncertainty[b_y, b_x])
                        + 0.35 * robust_static[b_y, b_x]
                    )

                for u in units:
                    if u["cd"] > 0:
                        u["cd"] -= 1
                        continue

                    ux, uy = u["x"], u["y"]
                    target = None
                    if strat == "random":
                        if u["target"] is None or (step - 1) % 8 == 0:
                            pick = burnable_coords[int(rng_strat.integers(0, len(burnable_coords)))]
                            u["target"] = (int(pick[1]), int(pick[0]))
                        target = u["target"]
                    elif strat == "nearest":
                        dists = np.hypot(b_xf - ux, b_yf - uy)
                        bi = int(np.argmin(dists))
                        target = (int(b_x[bi]), int(b_y[bi]))
                    elif strat == "smart_uncertainty":
                        dists = np.hypot(b_xf - ux, b_yf - uy)
                        scores = live_threat_arr / (1.0 + dists / 5.0)
                        masked = np.where(eligible, scores, -1.0)
                        bi = int(np.argmax(masked))
                        if masked[bi] <= 0.0:
                            bi = int(np.argmax(scores))
                        tx, ty = int(b_x[bi]), int(b_y[bi])
                        target = (tx, ty)
                        eligible &= np.hypot(b_xf - tx, b_yf - ty) >= 4.0

                    if target is not None:
                        nx, ny, moved = _move_unit_fast(
                            ux, uy, target[0], target[1], burning, burnable, u["max_move"]
                        )
                        u["x"], u["y"] = nx, ny
                        travel_cells += moved

                    # Suppress up to capacity_cells in 3x3 neighborhood
                    y0, y1 = max(0, u["y"] - 1), min(n, u["y"] + 2)
                    x0, x1 = max(0, u["x"] - 1), min(n, u["x"] + 2)
                    cands = []
                    for yy in range(y0, y1):
                        for xx in range(x0, x1):
                            if burning[yy, xx] == 1:
                                cands.append((float(robust_static[yy, xx]), xx, yy))
                    if cands:
                        cands.sort(key=lambda item: item[0], reverse=True)
                        for _, xx, yy in cands[: u["cap"]]:
                            burning[yy, xx] = 0
                            burn_age[yy, xx] = 0
                            suppressed += 1
                        wy0, wy1 = max(0, u["y"] - 2), min(n, u["y"] + 3)
                        wx0, wx1 = max(0, u["x"] - 2), min(n, u["x"] + 3)
                        wet_timer[wy0:wy1, wx0:wx1] = np.maximum(
                            wet_timer[wy0:wy1, wx0:wx1], config.UNIT_WET_DURATION_STEPS
                        )
                        u["cd"] = u["cd_steps"]

            tot_aff = int(np.sum(affected))
            burned_total_list.append(float(tot_aff))
            additional_burned_list.append(float(max(0, tot_aff - init_aff)))
            travel_km_list.append(travel_cells * (config.CELL_M / 1000.0))
            suppressed_list.append(float(suppressed))
            if int(np.sum(burning)) == 0:
                contained_cnt += 1

        summary[strat] = {
            "mean_total_burned_ha": round(float(np.mean(burned_total_list)), 2),
            "mean_additional_burned_ha": round(float(np.mean(additional_burned_list)), 2),
            "mean_travel_km": round(float(np.mean(travel_km_list)), 2),
            "mean_suppressed": round(float(np.mean(suppressed_list)), 1),
            "containment_rate": round(contained_cnt / max(k_roll, 1), 3),
        }

    return {
        "units_spec": units_spec,
        "initial_plan": smart_plan,
        "horizon_steps": horizon_steps,
        "rollouts": k_roll,
        "strategy_comparison": summary,
    }
