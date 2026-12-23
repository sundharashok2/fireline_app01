"""Vectorized cellular-automaton wildfire spread and multi-agent suppression simulator."""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from . import config
from .terrain import Terrain, get_terrain

# 8-connected neighbor offsets: (dx, dy)
_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)

_SQRT2 = math.sqrt(2.0)
_DIAG_STEP_DIST = 1.414


def _direction_slices(d: int, n: int) -> Tuple[slice, slice]:
    """Return (source_slice_i, target_slice_j) for offset d along one axis."""
    if d == -1:
        return slice(1, n), slice(0, n - 1)
    if d == 1:
        return slice(0, n - 1), slice(1, n)
    return slice(0, n), slice(0, n)


def _build_dir_tables(
    terrain: Terrain, wind_deg: float, wind_speed: float
) -> List[Tuple[slice, slice, slice, slice, np.ndarray]]:
    """Precompute static per-direction spread factors (flam * moist * wind * slope * diag)."""
    n = config.N
    base_no_wet = 0.12 * terrain.flam * (1.0 - 0.85 * terrain.moist)
    wind_rad = math.radians(wind_deg)
    sin_w = math.sin(wind_rad)
    cos_w = math.cos(wind_rad)

    tables: List[Tuple[slice, slice, slice, slice, np.ndarray]] = []
    for dx, dy in _OFFSETS:
        is_diag = dx != 0 and dy != 0
        dist = _SQRT2 if is_diag else 1.0
        diag_factor = 0.72 if is_diag else 1.0
        cos_angle = (dx * sin_w - dy * cos_w) / dist
        wind_factor = math.exp(0.045 * wind_speed * cos_angle)

        sy_i, sy_j = _direction_slices(dy, n)
        sx_i, sx_j = _direction_slices(dx, n)

        slope = (terrain.elev[sy_j, sx_j] - terrain.elev[sy_i, sx_i]) / (
            config.CELL_M * dist
        )
        slope_factor = np.exp(np.clip(slope * 2.2, -1.0, 1.5))
        p_raw = (base_no_wet[sy_j, sx_j] * wind_factor * slope_factor * diag_factor).astype(
            np.float64
        )
        tables.append((sy_i, sy_j, sx_i, sx_j, p_raw))
    return tables


def compute_spread_and_threat(
    state: np.ndarray,
    terrain: Terrain,
    wet_timer: np.ndarray,
    wind_deg: float,
    wind_speed: float,
    dir_tables: Optional[List[Tuple[slice, slice, slice, slice, np.ndarray]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-cell ignition probability and per-burning-cell threat score.

    Returns:
        ignite_prob: (N, N) float64 probability that an unburned cell ignites this step.
        threat_grid: (N, N) float64 threat score for each currently burning cell.
    """
    n = config.N
    no_ignite_prob = np.ones((n, n), dtype=np.float64)
    threat_grid = np.zeros((n, n), dtype=np.float64)

    burning_mask = state == 1
    if not np.any(burning_mask):
        return np.zeros((n, n), dtype=np.float64), threat_grid

    target_mask = (state == 0) & (terrain.flam > 0.0)
    has_wet = bool(np.any(wet_timer > 0))
    wet_mult = np.where(wet_timer > 0, config.UNIT_WET_MULTIPLIER, 1.0) if has_wet else None

    if dir_tables is None:
        dir_tables = _build_dir_tables(terrain, wind_deg, wind_speed)

    for sy_i, sy_j, sx_i, sx_j, p_raw in dir_tables:
        active = burning_mask[sy_i, sx_i] & target_mask[sy_j, sx_j]
        if not np.any(active):
            continue

        p = p_raw * wet_mult[sy_j, sx_j] if wet_mult is not None else p_raw
        p = np.minimum(p, 0.9)
        p_active = np.where(active, p, 0.0)

        no_ignite_prob[sy_j, sx_j] *= 1.0 - p_active
        threat_grid[sy_i, sx_i] += p_active / 0.12

    ignite_prob = 1.0 - no_ignite_prob
    ignite_prob[~target_mask] = 0.0
    return ignite_prob, threat_grid


def _find_bfs_next_steps(
    ux: int,
    uy: int,
    tx: int,
    ty: int,
    passable: np.ndarray,
    max_moves: int,
    max_expansions: int = 350,
) -> List[Tuple[int, int]]:
    """Bounded fallback BFS to route around water/rock or fire walls toward target (tx, ty)."""
    n = config.N
    visited = np.zeros((n, n), dtype=bool)
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    q: deque[Tuple[int, int]] = deque([(ux, uy)])
    visited[uy, ux] = True

    best_node = (ux, uy)
    best_dist = math.hypot(tx - ux, ty - uy)
    goal_node: Optional[Tuple[int, int]] = None
    expansions = 0

    while q and expansions < max_expansions:
        cx, cy = q.popleft()
        expansions += 1
        if max(abs(cx - tx), abs(cy - ty)) <= 1:
            goal_node = (cx, cy)
            break
        d = math.hypot(tx - cx, ty - cy)
        if d < best_dist:
            best_dist = d
            best_node = (cx, cy)

        for dx, dy in _OFFSETS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < n and 0 <= ny < n and not visited[ny, nx] and passable[ny, nx]:
                visited[ny, nx] = True
                parent[(nx, ny)] = (cx, cy)
                q.append((nx, ny))

    end = goal_node if goal_node is not None else best_node
    if end == (ux, uy):
        return []

    path: List[Tuple[int, int]] = []
    cur = end
    while cur != (ux, uy):
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path[:max_moves]


def _move_unit_toward(
    ux: int,
    uy: int,
    tx: int,
    ty: int,
    state: np.ndarray,
    veg: np.ndarray,
    max_moves: int = config.UNIT_MAX_MOVE_CELLS,
) -> Tuple[int, int, float]:
    """Move a unit up to max_moves 8-directionally toward (tx, ty), avoiding water/fire."""
    n = config.N
    passable = (veg != 0) & (state != 1)
    cx, cy = ux, uy
    dist_traveled = 0.0

    for _ in range(max_moves):
        # Stop if already in 3x3 neighborhood of target
        if max(abs(cx - tx), abs(cy - ty)) <= 1:
            break

        cur_dist = math.hypot(tx - cx, ty - cy)
        best_next: Optional[Tuple[int, int]] = None
        best_dist = cur_dist - 1e-6

        for dx, dy in _OFFSETS:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < n and 0 <= ny < n and passable[ny, nx]:
                nd = math.hypot(tx - nx, ty - ny)
                if nd < best_dist:
                    best_dist = nd
                    best_next = (nx, ny)

        if best_next is None:
            # Greedy blocked by obstacle/fire; compute BFS detour
            detour = _find_bfs_next_steps(cx, cy, tx, ty, passable, max_moves)
            for nx, ny in detour:
                if max(abs(cx - tx), abs(cy - ty)) <= 1:
                    break
                step_d = _DIAG_STEP_DIST if (nx != cx and ny != cy) else 1.0
                cx, cy = nx, ny
                dist_traveled += step_d
            break

        nx, ny = best_next
        step_d = _DIAG_STEP_DIST if (nx != cx and ny != cy) else 1.0
        cx, cy = nx, ny
        dist_traveled += step_d

    return cx, cy, dist_traveled


def _suppress_around_unit(
    ux: int,
    uy: int,
    state: np.ndarray,
    burn_age: np.ndarray,
    wet_timer: np.ndarray,
    threat_grid: np.ndarray,
) -> List[int]:
    """Suppress up to 6 burning cells in 3x3 neighborhood and wet 5x5 firebreak area."""
    n = config.N
    y0, y1 = max(0, uy - 1), min(n, uy + 2)
    x0, x1 = max(0, ux - 1), min(n, ux + 2)

    candidates: List[Tuple[float, int, int]] = []
    for y in range(y0, y1):
        for x in range(x0, x1):
            if state[y, x] == 1:
                candidates.append((float(threat_grid[y, x]), x, y))

    if not candidates:
        return []

    # Prioritize highest-threat burning cells in the 3x3 neighborhood
    candidates.sort(key=lambda item: item[0], reverse=True)
    suppressed_indices: List[int] = []
    for _, x, y in candidates[: config.UNIT_SUPPRESS_CAPACITY]:
        state[y, x] = 2
        burn_age[y, x] = 0
        suppressed_indices.append(y * n + x)

    # Wet 5x5 area centered on unit
    wy0, wy1 = max(0, uy - 2), min(n, uy + 3)
    wx0, wx1 = max(0, ux - 2), min(n, ux + 3)
    wet_timer[wy0:wy1, wx0:wx1] = np.maximum(
        wet_timer[wy0:wy1, wx0:wx1], config.UNIT_WET_DURATION_STEPS
    )

    return suppressed_indices


def _ensure_valid_ignition(ix: int, iy: int, terrain: Terrain) -> Tuple[int, int]:
    """Snap ignition point to nearest flammable cell if user/caller hits water/rock."""
    n = config.N
    ix = max(0, min(n - 1, int(ix)))
    iy = max(0, min(n - 1, int(iy)))
    if terrain.veg[iy, ix] != 0:
        return ix, iy

    best = (ix, iy)
    best_d = 1e9
    for y in range(n):
        for x in range(n):
            if terrain.veg[y, x] != 0:
                d = (x - ix) ** 2 + (y - iy) ** 2
                if d < best_d:
                    best_d = d
                    best = (x, y)
    return best


def run_simulation(
    ignition: Tuple[int, int] = (20, 20),
    wind_deg: float = 45.0,
    wind_speed: float = 20.0,
    wind_shift: bool = False,
    dryness: int = 50,
    units: int = 4,
    strategy: str = "smart",
    seed: int = 42,
    fire_seed: int = 101,
    include_frames: bool = True,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Run a full wildfire + firefighting simulation up to max_steps (default MAX_STEPS)."""
    n = config.N
    strategy = strategy if strategy in config.STRATEGIES else "smart"
    num_units = max(1, min(config.MAX_UNITS, int(units)))
    terrain = get_terrain(int(seed), int(dryness))

    ix, iy = _ensure_valid_ignition(ignition[0], ignition[1], terrain)

    state = np.zeros((n, n), dtype=np.uint8)  # 0 unburned, 1 burning, 2 burned
    burn_age = np.zeros((n, n), dtype=np.int32)
    wet_timer = np.zeros((n, n), dtype=np.int32)

    state[iy, ix] = 1
    burn_age[iy, ix] = 0

    bx, by = config.BASE
    unit_list: List[Dict[str, Any]] = [
        {
            "id": u_idx + 1,
            "x": bx,
            "y": by,
            "cd": 0,
            "act": "idle" if strategy == "none" else "ready",
            "target": None,
            "last_logged_target": None,
        }
        for u_idx in range(num_units)
    ]

    strat_rng = np.random.default_rng([int(fire_seed), 99991])
    flammable_coords = np.argwhere(terrain.veg != 0)  # rows of (y, x)

    total_travel_cells = 0.0
    total_suppressed = 0
    decision_log: List[Dict[str, Any]] = []
    frames: List[Dict[str, Any]] = []

    ha_per_cell = (config.CELL_M * config.CELL_M) / 10000.0

    def snapshot_units() -> List[Dict[str, Any]]:
        return [
            {"id": u["id"], "x": u["x"], "y": u["y"], "cd": u["cd"], "act": u["act"]}
            for u in unit_list
        ]

    if include_frames:
        frames.append(
            {
                "t": 0,
                "wind_deg": float(wind_deg),
                "new_burning": [iy * n + ix],
                "new_burned": [],
                "units": snapshot_units(),
                "wet": [],
                "metrics": {
                    "burned_ha": round(float(np.sum(state > 0)) * ha_per_cell, 2),
                    "burning": int(np.sum(state == 1)),
                    "time_min": 0,
                    "travel_km": 0.0,
                    "suppressed": 0,
                },
            }
        )

    contained = False
    final_step = 0
    current_wind_deg = float(wind_deg)
    dir_tables = _build_dir_tables(terrain, current_wind_deg, float(wind_speed))
    shifted_applied = False

    step_limit = config.MAX_STEPS if max_steps is None else max(1, min(config.MAX_STEPS, int(max_steps)))
    for step in range(1, step_limit + 1):
        final_step = step
        if wind_shift and step >= 18 and not shifted_applied:
            current_wind_deg = float((wind_deg + 90.0) % 360.0)
            dir_tables = _build_dir_tables(terrain, current_wind_deg, float(wind_speed))
            shifted_applied = True

        # 1. Compute fire spread probabilities and threat scores for current burning cells
        ignite_prob, threat_grid = compute_spread_and_threat(
            state, terrain, wet_timer, current_wind_deg, float(wind_speed), dir_tables=dir_tables
        )

        # 2. Sample ignitions using deterministic RNG keyed by (fire_seed, step)
        step_rng = np.random.default_rng([int(fire_seed), step])
        rand_grid = step_rng.random((n, n))
        newly_ignited_mask = (state == 0) & (terrain.flam > 0.0) & (rand_grid < ignite_prob)

        # 3. Age burning cells and burn out those reaching vegetation duration
        burning_mask = state == 1
        burn_age[burning_mask] += 1
        burnout_mask = burning_mask & (burn_age >= terrain.burn_steps)
        state[burnout_mask] = 2
        burn_age[burnout_mask] = 0

        # Apply newly ignited cells
        state[newly_ignited_mask] = 1
        burn_age[newly_ignited_mask] = 0

        new_burning_indices = np.flatnonzero(newly_ignited_mask).tolist()
        suppressed_indices_step: List[int] = []

        # 4. Decrement existing wet timers before new unit suppression sets wet=8
        wet_mask = wet_timer > 0
        if np.any(wet_mask):
            wet_timer[wet_mask] -= 1

        # 5. Firefighting units action
        if strategy != "none" and np.any(state == 1):
            # Update threat grid after spread/burnout for smart unit decision making
            _, post_threat = compute_spread_and_threat(
                state,
                terrain,
                wet_timer,
                current_wind_deg,
                float(wind_speed),
                dir_tables=dir_tables,
            )
            b_y, b_x = np.nonzero(state == 1)
            b_y_f = b_y.astype(np.float64)
            b_x_f = b_x.astype(np.float64)
            b_th = post_threat[b_y, b_x]
            assigned_targets: List[Tuple[int, int]] = []
            eligible_mask = np.ones(len(b_x), dtype=bool)

            for u in unit_list:
                if u["cd"] > 0:
                    u["cd"] -= 1
                    u["act"] = "cooldown"
                    continue

                ux, uy = u["x"], u["y"]
                target: Optional[Tuple[int, int]] = None

                if strategy == "random":
                    if u["target"] is None or (step - 1) % 8 == 0:
                        if len(flammable_coords) > 0:
                            pick = flammable_coords[int(strat_rng.integers(0, len(flammable_coords)))]
                            target = (int(pick[1]), int(pick[0]))
                            u["target"] = target
                    else:
                        target = u["target"]

                elif strategy == "nearest":
                    dists = np.hypot(b_x_f - ux, b_y_f - uy)
                    best_idx = int(np.argmin(dists))
                    target = (int(b_x[best_idx]), int(b_y[best_idx]))
                    u["target"] = target

                elif strategy == "smart":
                    if np.any(eligible_mask):
                        dists = np.hypot(b_x_f - ux, b_y_f - uy)
                        scores = (b_th + 0.05) / (1.0 + dists / 3.0)
                        scores = np.where(eligible_mask, scores, -1.0)
                        best_idx = int(np.argmax(scores))

                        if scores[best_idx] > 0.0:
                            tx_best = int(b_x[best_idx])
                            ty_best = int(b_y[best_idx])
                            best_threat = float(b_th[best_idx])
                            best_dist = float(dists[best_idx])
                            target = (tx_best, ty_best)
                            u["target"] = target
                            assigned_targets.append(target)

                            # Exclude candidates within 4 cells of assigned target for subsequent units
                            too_close = np.hypot(b_x_f - tx_best, b_y_f - ty_best) < 4.0
                            eligible_mask &= ~too_close

                            prev_t = u["last_logged_target"]
                            should_log = (
                                prev_t is None
                                or math.hypot(target[0] - prev_t[0], target[1] - prev_t[1]) >= 2.5
                            )
                            if should_log:
                                u["last_logged_target"] = target
                                decision_log.append(
                                    {
                                        "step": step,
                                        "time_min": step * config.STEP_MIN,
                                        "unit": u["id"],
                                        "target": [target[0], target[1]],
                                        "threat": round(best_threat, 2),
                                        "distance": round(best_dist, 1),
                                        "wind_deg": round(current_wind_deg, 1),
                                        "message": (
                                            f"Unit {u['id']} -> ({target[0]},{target[1]}), "
                                            f"threat {best_threat:.1f}, {best_dist:.0f} cells away"
                                        ),
                                    }
                                )
                        else:
                            u["target"] = None
                    else:
                        u["target"] = None

                # Move toward target if one is assigned
                moved = False
                if target is not None:
                    new_x, new_y, moved_cells = _move_unit_toward(
                        ux, uy, target[0], target[1], state, terrain.veg, config.UNIT_MAX_MOVE_CELLS
                    )
                    if moved_cells > 0.0:
                        moved = True
                        u["x"], u["y"] = new_x, new_y
                        total_travel_cells += moved_cells

                # Suppress if ready and any burning cell is within 3x3 neighborhood
                sup_cells = _suppress_around_unit(
                    u["x"], u["y"], state, burn_age, wet_timer, post_threat
                )
                if sup_cells:
                    suppressed_indices_step.extend(sup_cells)
                    total_suppressed += len(sup_cells)
                    u["cd"] = config.UNIT_COOLDOWN_STEPS
                    u["act"] = "suppress"
                    u["last_logged_target"] = None
                else:
                    u["act"] = "move" if moved else "ready"
        elif strategy != "none":
            for u in unit_list:
                if u["cd"] > 0:
                    u["cd"] -= 1
                    u["act"] = "cooldown"
                else:
                    u["act"] = "ready"
                    u["target"] = None

        # Combined burned cells this step (burnout + suppressed)
        new_burned_indices = np.flatnonzero(burnout_mask).tolist() + suppressed_indices_step

        # Decrement existing wet timers from previous steps, preserving newly wetted cells at 8
        # (We handle this cleanly by only decrementing cells not in suppressed 5x5, OR doing it before unit loop.
        # Let's do it cleanly: we'll rewrite those 3 lines right after writing? Wait - let's check:
        # if we haven't written the file yet, we ARE writing it right now! Let's place wet_timer decrement
        # right before step 5!).
        burning_count = int(np.sum(state == 1))
        travel_km = round(total_travel_cells * (config.CELL_M / 1000.0), 3)
        burned_ha = round(float(np.sum(state > 0)) * ha_per_cell, 2)

        if include_frames:
            frames.append(
                {
                    "t": step,
                    "wind_deg": current_wind_deg,
                    "new_burning": new_burning_indices,
                    "new_burned": new_burned_indices,
                    "units": snapshot_units(),
                    "wet": np.flatnonzero(wet_timer > 0).tolist(),
                    "metrics": {
                        "burned_ha": burned_ha,
                        "burning": burning_count,
                        "time_min": step * config.STEP_MIN,
                        "travel_km": travel_km,
                        "suppressed": total_suppressed,
                    },
                }
            )

        if burning_count == 0:
            contained = True
            break

    final_metrics = {
        "burned_ha": round(float(np.sum(state > 0)) * ha_per_cell, 2),
        "burning": int(np.sum(state == 1)),
        "time_min": final_step * config.STEP_MIN,
        "travel_km": round(total_travel_cells * (config.CELL_M / 1000.0), 3),
        "suppressed": total_suppressed,
    }

    return {
        "frames": frames,
        "decision_log": decision_log,
        "contained": contained,
        "final_metrics": final_metrics,
        "ignition": [ix, iy],
        "strategy": strategy,
        "real_data": terrain.real_data,
        "real_risk": terrain.real_risk,
    }


def _sample_benchmark_ignitions(
    terrain: Terrain, count: int = 12, seed: int = 42, fire_seed: int = 101
) -> List[Tuple[int, int]]:
    """Sample deterministic flammable ignition coordinates across the grid."""
    rng = np.random.default_rng([int(seed), int(fire_seed), 777])
    bx, by = config.BASE
    # Prefer interior flammable cells away from immediate grid border & base
    candidates = np.argwhere(terrain.veg != 0)
    filtered = [
        (int(x), int(y))
        for y, x in candidates
        if 6 <= x <= config.N - 7
        and 6 <= y <= config.N - 7
        and math.hypot(x - bx, y - by) >= 8.0
    ]
    if len(filtered) < count:
        filtered = [(int(x), int(y)) for y, x in candidates]

    indices = rng.choice(len(filtered), size=min(count, len(filtered)), replace=False)
    return [filtered[int(i)] for i in indices]


def run_benchmark(
    wind_deg: float = 45.0,
    wind_speed: float = 20.0,
    wind_shift: bool = False,
    dryness: int = 50,
    units: int = 4,
    seed: int = 42,
    fire_seed: int = 101,
    num_scenarios: int = 12,
) -> Dict[str, Any]:
    """Run num_scenarios random ignition points x 4 strategies under identical conditions."""
    terrain = get_terrain(int(seed), int(dryness))
    ignitions = _sample_benchmark_ignitions(
        terrain, count=num_scenarios, seed=seed, fire_seed=fire_seed
    )

    results: List[Dict[str, Any]] = []
    by_strategy: Dict[str, Dict[str, float]] = {}

    for strat in config.STRATEGIES:
        burned_list: List[float] = []
        time_list: List[float] = []
        travel_list: List[float] = []
        suppressed_list: List[float] = []
        contained_count = 0

        for idx, ig in enumerate(ignitions):
            res = run_simulation(
                ignition=ig,
                wind_deg=wind_deg,
                wind_speed=wind_speed,
                wind_shift=wind_shift,
                dryness=dryness,
                units=units,
                strategy=strat,
                seed=seed,
                fire_seed=int(fire_seed) + idx * 17,
                include_frames=False,
            )
            fm = res["final_metrics"]
            burned_list.append(float(fm["burned_ha"]))
            time_list.append(float(fm["time_min"]))
            travel_list.append(float(fm["travel_km"]))
            suppressed_list.append(float(fm["suppressed"]))
            if res["contained"]:
                contained_count += 1

        row = {
            "strategy": strat,
            "mean_burned_ha": round(float(np.mean(burned_list)), 2),
            "mean_time_min": round(float(np.mean(time_list)), 1),
            "mean_travel_km": round(float(np.mean(travel_list)), 2),
            "mean_suppressed": round(float(np.mean(suppressed_list)), 1),
            "containment_rate": round(contained_count / max(len(ignitions), 1), 3),
        }
        results.append(row)
        by_strategy[strat] = row

    best_row = min(results, key=lambda r: r["mean_burned_ha"])
    smart_ha = by_strategy["smart"]["mean_burned_ha"]

    def pct_cut(other_ha: float) -> float:
        if other_ha <= 1e-6:
            return 0.0
        return round(100.0 * (other_ha - smart_ha) / other_ha, 1)

    cut_none = pct_cut(by_strategy["none"]["mean_burned_ha"])
    cut_rand = pct_cut(by_strategy["random"]["mean_burned_ha"])
    cut_near = pct_cut(by_strategy["nearest"]["mean_burned_ha"])

    summary = (
        f"AI cut burned area {cut_none}% vs no action, "
        f"{cut_rand}% vs random, {cut_near}% vs nearest-fire "
        f"across {len(ignitions)} scenarios."
    )

    return {
        "scenarios": len(ignitions),
        "ignition_points": [[x, y] for x, y in ignitions],
        "results": results,
        "best_strategy": best_row["strategy"],
        "summary": summary,
    }
