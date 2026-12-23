"""One-command reproducible data preprocessing, Adaption curation, and ML risk training pipeline."""

from __future__ import annotations

import argparse
import json

from . import paths
from .adaption_layer import curate_wildfire_dataset_with_adaption
from .preprocessing import generate_messy_sample_dataset, run_preprocessing
from .risk_model import train_risk_model
from .terrain import clear_terrain_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fireline preprocessing and ML risk pipeline.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate messy demo raw data if data/raw is empty",
    )
    parser.add_argument(
        "--allow-adaption-run",
        action="store_true",
        help="Allow credit-consuming Adaption datasets.run(estimate=False) after estimate check",
    )
    args = parser.parse_args()

    paths.ensure_data_dirs()
    raw_csvs = list(paths.RAW_DATA_DIR.glob("*.csv"))
    if not raw_csvs and args.demo:
        demo_path = generate_messy_sample_dataset(paths.RAW_DATA_DIR, seed=args.seed)
        raw_csvs = [demo_path]

    qa_report = run_preprocessing(generate_demo_if_empty=args.demo, seed=args.seed)
    adaption_ev = (
        curate_wildfire_dataset_with_adaption(
            raw_csvs[0], qa_report, allow_run=args.allow_adaption_run
        )
        if raw_csvs
        else {"notes": "No raw CSV found; skipped Adaption upload."}
    )
    ml_metrics = train_risk_model(seed=args.seed)
    clear_terrain_cache()

    print(
        json.dumps(
            {
                "preprocessing": qa_report,
                "adaption": adaption_ev,
                "risk_model": ml_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
