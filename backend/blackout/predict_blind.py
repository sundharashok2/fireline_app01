"""Deterministic offline prediction runner for BLIND01 and BLIND02 across all 5 checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from .. import config
from .forecaster import fit_full_cal01_model, forecast_checkpoint
from .ingest import (
    BLACKOUT_OUTPUTS_DIR,
    CUTOFF_STEPS,
    run_blackout_ingest,
    xy_to_cell_id,
)

SUBMISSION_COLUMNS: List[str] = [
    "scenario_id",
    "cutoff_step",
    "cell_id",
    "p_burning_now",
    "p_affected_now",
    "p_new_30",
    "p_new_60",
]


def predict_blind_scenarios(
    scenarios: tuple[str, ...] = ("BLIND01", "BLIND02"),
    n_particles: int = 24,
    seed: int = 2026,
    out_dir: Path | None = None,
    bundle: Optional[Dict[str, Any]] = None,
    cal_model: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Calibrate strictly on CAL01, predict BLIND01/BLIND02 at all 5 cutoffs, and write outputs/*.csv.

    Submission format assumption (documented in README): writes one CSV per blind scenario
    (`outputs/<scenario_id>_predictions.csv`) with all 4,096 cells per cutoff_step (20,480 rows),
    columns: scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_new_30, p_new_60.
    Non-burnable (rock) cells have 0.0 for all fire probabilities.
    """
    t0 = time.perf_counter()
    data = bundle or run_blackout_ingest(save=True)
    model = cal_model or fit_full_cal01_model(data, n_particles=n_particles, seed=seed, verbose=verbose)

    catalog = data["catalog"].set_index("scenario_id")
    target_dir = out_dir or BLACKOUT_OUTPUTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    n = config.N
    cell_ids = [xy_to_cell_id(idx % n, idx // n) for idx in range(n * n)]

    written_files: Dict[str, str] = {}
    audits: List[Dict[str, Any]] = []

    total_steps = len(scenarios) * len(CUTOFF_STEPS)
    done = 0

    for scen_id in scenarios:
        init_cell = str(catalog.loc[scen_id, "initial_ignition_cell"])
        frames: List[pd.DataFrame] = []

        for cs in CUTOFF_STEPS:
            fc = forecast_checkpoint(
                scenario_id=scen_id,
                cutoff_step=cs,
                initial_ignition_cell=init_cell,
                terrain_arrays=model["terrain_arrays"],
                spread_law=model["spread_law"],
                thermal_df=data["thermal"],
                weather_df=data["weather"],
                reliability_profile=model["reliability_profile"],
                calibrators=model["calibrators"],
                n_particles=n_particles,
                seed=seed,
            )
            done += 1

            th_aud = fc["leakage_audit"]["thermal"]
            wp_aud = fc["leakage_audit"]["weather"]
            if verbose:
                print(
                    f"[predict {done}/{total_steps}] {scen_id} cutoff={cs} elapsed={time.perf_counter()-t0:.1f}s | "
                    f"thermal_packets={th_aud['packets_used']} (max_avail={th_aud['max_available_step_used']}), "
                    f"weather_packets={wp_aud['packets_used']} (max_avail={wp_aud['max_available_step_used']})",
                    flush=True,
                )
            audits.append(
                {
                    "scenario_id": scen_id,
                    "cutoff_step": cs,
                    "thermal": th_aud,
                    "weather": wp_aud,
                }
            )

            probs = fc["probs"]
            df_cs = pd.DataFrame(
                {
                    "scenario_id": scen_id,
                    "cutoff_step": int(cs),
                    "cell_id": cell_ids,
                    "p_burning_now": np.round(probs["p_burning_now"].ravel(), 6),
                    "p_affected_now": np.round(probs["p_affected_now"].ravel(), 6),
                    "p_new_30": np.round(probs["p_new_30"].ravel(), 6),
                    "p_new_60": np.round(probs["p_new_60"].ravel(), 6),
                }
            )
            frames.append(df_cs)

        full_df = pd.concat(frames, ignore_index=True)[SUBMISSION_COLUMNS]
        out_path = target_dir / f"{scen_id}_predictions.csv"
        full_df.to_csv(out_path, index=False)
        written_files[scen_id] = str(out_path)

    if verbose:
        print(f"[predict] Completed in {time.perf_counter()-t0:.2f}s", flush=True)
    return {"files": written_files, "audits": audits, "elapsed_sec": round(time.perf_counter() - t0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Blackout blind predictions.")
    parser.add_argument("--particles", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fast", action="store_true", help="Use 8 particles for quick smoke tests")
    args = parser.parse_args()
    n_p = 8 if args.fast else args.particles
    res = predict_blind_scenarios(n_particles=n_p, seed=args.seed)
    print(json.dumps(res["files"], indent=2))


if __name__ == "__main__":
    main()
