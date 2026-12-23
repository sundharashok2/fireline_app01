"""One-command reproducible Blackout runner: clean, calibrate, evaluate, and predict BLIND01/02."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict

from .. import paths
from .evaluate import evaluate_cal01_loocv
from .forecaster import fit_full_cal01_model
from .ingest import run_blackout_ingest
from .predict_blind import predict_blind_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Blackout pipeline steps cleanly with progress logging.")
    parser.add_argument(
        "--step",
        choices=["all", "clean", "calibrate", "evaluate", "predict"],
        default="all",
        help="Run all steps or an individual reproducible step.",
    )
    parser.add_argument("--particles", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quick smoke-test mode using 8 particles (default 24 for final results).",
    )
    args = parser.parse_args()
    n_particles = 8 if args.fast else args.particles
    t_total = time.perf_counter()

    out: Dict[str, Any] = {"particles": n_particles}
    bundle = None
    cal_model = None
    cached_cal01_priors = None

    if args.step in ("all", "clean", "calibrate", "evaluate", "predict"):
        t_step = time.perf_counter()
        print("[step:clean] Ingesting and cleaning Blackout raw files...", flush=True)
        bundle = run_blackout_ingest(save=(args.step in ("all", "clean")))
        out["quality_report"] = bundle["quality_report"]
        print(f"[step:clean] Done in {time.perf_counter()-t_step:.2f}s", flush=True)

    if args.step == "calibrate":
        t_step = time.perf_counter()
        print(f"[step:calibrate] Calibrating spread law, reliability, and Platt scalers on CAL01 ({n_particles} particles)...", flush=True)
        cal_model = fit_full_cal01_model(bundle, n_particles=n_particles, seed=args.seed, verbose=True)
        cal_summary = {
            "particles": n_particles,
            "spread_law": cal_model["spread_law"],
            "reliability_sources": {
                k: {kk: vv for kk, vv in v.items()}
                for k, v in cal_model["reliability_profile"]["sources"].items()
            },
            "calibrated_targets": list(cal_model["calibrators"]["models"].keys()),
        }
        paths.ensure_data_dirs()
        cal_path = paths.PROCESSED_DIR / "blackout_calibration_summary.json"
        cal_path.write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")
        out["calibration"] = cal_summary
        print(f"[step:calibrate] Done in {time.perf_counter()-t_step:.2f}s -> {cal_path}", flush=True)

    if args.step in ("all", "evaluate"):
        t_step = time.perf_counter()
        print(f"[step:evaluate] Running CAL01 LOOCV evaluation ({n_particles} particles)...", flush=True)
        eval_rep = evaluate_cal01_loocv(
            bundle=bundle, n_particles=n_particles, seed=args.seed, save=True, verbose=True
        )
        cached_cal01_priors = eval_rep.pop("_cached_cal01_priors", None)
        out["evaluation_summary"] = {
            m: {
                k: {"auc": v["auc"], "brier": v["brier"], "log_loss": v["log_loss"]}
                for k, v in vals.items()
            }
            for m, vals in eval_rep["methods"].items()
        }
        print(f"[step:evaluate] Done in {time.perf_counter()-t_step:.2f}s", flush=True)

    if args.step in ("all", "predict"):
        t_step = time.perf_counter()
        print(f"[step:predict] Calibrating full CAL01 model & predicting BLIND01/BLIND02 ({n_particles} particles)...", flush=True)
        if cal_model is None:
            cal_model = fit_full_cal01_model(
                bundle,
                n_particles=n_particles,
                seed=args.seed,
                precomputed_priors=cached_cal01_priors,
                verbose=True,
            )
        pred_res = predict_blind_scenarios(
            n_particles=n_particles,
            seed=args.seed,
            bundle=bundle,
            cal_model=cal_model,
            verbose=True,
        )
        out["predictions"] = pred_res["files"]
        print(f"[step:predict] Done in {time.perf_counter()-t_step:.2f}s", flush=True)

    print(f"[run_all] Total runtime ({args.step}, {n_particles} particles): {time.perf_counter()-t_total:.2f}s", flush=True)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
