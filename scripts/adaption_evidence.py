"""Generate checkable Adaption AI evidence from CAL01 Blackout data without spending credits by default.

Usage:
  python scripts/adaption_evidence.py           # Build <=500-row CAL01 JSONL, upload, estimate=True only
  python scripts/adaption_evidence.py --real    # Also run estimate=False (max_rows=100), wait<=300s, get_evaluation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend import paths  # noqa: E402
from backend.adaption_layer import (  # noqa: E402
    MAX_WAIT_TIMEOUT_SEC,
    _get_api_key,
    build_cal01_adaption_dataset,
    curate_wildfire_dataset_with_adaption,
)


def run_adaption_evidence(
    *,
    real_run: bool = False,
    rows: int = 500,
    max_rows: int = 100,
    wait_timeout: float = 180.0,
    seed: int = 42,
    dataset_name: str = "fireline_cal01_blackout",
    evidence_out: Path | None = None,
) -> Dict[str, Any]:
    """Build CAL01 prompt/completion JSONL, call Adaption (estimate-only unless real_run=True), and write evidence."""
    jsonl_path = paths.PROCESSED_DIR / "adaption_cal01.jsonl"
    out_path = evidence_out or (paths.RUNTIME_ROOT / "adaption_evidence.json")
    capped_wait = min(max(1.0, float(wait_timeout)), MAX_WAIT_TIMEOUT_SEC)

    built_path, row_count, cal_meta = build_cal01_adaption_dataset(
        out_path=jsonl_path,
        max_rows=min(int(rows), 500),
        seed=seed,
    )
    print(
        f"[adaption_evidence] Built {row_count} CAL01 prompt/completion rows "
        f"(BLIND rows excluded: 0) -> {built_path}"
    )

    api_key = _get_api_key()
    if not api_key or api_key == "your_key_here":
        print(
            "[adaption_evidence] ADAPTION_API_KEY is not configured. "
            "Skipping cloud upload (status='not_run'); core simulation stays 100% offline."
        )

    evidence = curate_wildfire_dataset_with_adaption(
        data_path=built_path,
        quality_report={"cal01_dataset": cal_meta},
        allow_run=bool(real_run),
        timeout=15.0,
        wait_timeout=capped_wait,
        max_rows=int(max_rows),
        dataset_name=dataset_name,
        prebuilt_jsonl=True,
        extra_evidence_paths=[out_path],
    )

    est = evidence.get("estimate") or {}
    if evidence.get("online_mode") and est:
        print(
            f"[adaption_evidence] Dataset ID: {evidence.get('dataset_id')} | "
            f"Rows: {evidence.get('row_count')} | "
            f"Estimate: {est.get('estimated_credits_consumed')} credits "
            f"(~{est.get('estimated_minutes')} min)"
        )
    if real_run and evidence.get("online_mode"):
        print(
            f"[adaption_evidence] Real run status: {evidence.get('run_status')} | "
            f"Output ID: {evidence.get('output_dataset_id')} | "
            f"Quality score: {evidence.get('quality_score')}"
        )
    if evidence.get("errors"):
        for err in evidence["errors"]:
            print(
                f"[adaption_evidence] Warning ({err.get('stage')}): "
                f"{err.get('error_type')}: {err.get('error_message')}"
            )
    if evidence.get("run_status") == "not_run":
        print(
            "[adaption_evidence] Run did not execute (status='not_run'). "
            "Core simulation and Blackout forecasting remain offline and unaffected."
        )

    print(
        f"[adaption_evidence] Wrote evidence (UTC {evidence.get('utc_timestamp')}) -> "
        f"{out_path} and {paths.ADAPTION_LOG_PATH}"
    )
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build CAL01 Blackout text dataset and record checkable Adaption AI evidence."
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Execute credit-spending datasets.run(estimate=False) with max_rows cap and wait for evaluation",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=500,
        help="Max CAL01 rows to include in data/processed/adaption_cal01.jsonl (hard cap: 500)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=100,
        help="job_specification max_rows passed to Adaption datasets.run (default: 100)",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=180.0,
        help="Timeout in seconds for wait_for_completion when --real is passed (<=300)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument(
        "--name",
        type=str,
        default="fireline_cal01_blackout",
        help="Dataset name in Adaption",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional override path for root adaption_evidence.json",
    )
    args = parser.parse_args()

    run_adaption_evidence(
        real_run=args.real,
        rows=args.rows,
        max_rows=args.max_rows,
        wait_timeout=args.wait_timeout,
        seed=args.seed,
        dataset_name=args.name,
        evidence_out=args.out,
    )


if __name__ == "__main__":
    main()
