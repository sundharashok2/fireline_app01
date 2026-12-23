"""Adaption AI integration for dataset curation, SFT fine-tuning, and Incident Commander briefings.

Core simulation and forecasting run 100% offline without an API key.
The API key is loaded strictly from ADAPTION_API_KEY (or a local .env file via python-dotenv)
and is never hardcoded, printed, or written to disk.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from dotenv import load_dotenv
import pandas as pd

from . import config, paths

# Load .env from project root if present; does not override existing environment variables.
load_dotenv(dotenv_path=paths.RUNTIME_ROOT / ".env", override=False)

DEFAULT_SDK_TIMEOUT_SEC = 10.0
DEFAULT_WAIT_TIMEOUT_SEC = 120.0
MAX_WAIT_TIMEOUT_SEC = 300.0
COLUMN_MAPPING: Dict[str, str] = {"prompt": "prompt", "completion": "completion"}
_TOKEN_REDACT_RE = re.compile(r"pt_" + r"live_[A-Za-z0-9_\-]+")
_BEARER_REDACT_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_SENSITIVE_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _redact_secrets(text: str, api_key: str = "") -> str:
    """Remove any configured key, sensitive env var values, or bearer/secret tokens from text."""
    out = text
    if api_key and api_key in out:
        out = out.replace(api_key, "[REDACTED]")
    for env_name, env_val in os.environ.items():
        if len(env_val) >= 8 and any(m in env_name.upper() for m in _SENSITIVE_ENV_MARKERS):
            if env_val in out:
                out = out.replace(env_val, "[REDACTED]")
    out = _TOKEN_REDACT_RE.sub("[REDACTED]", out)
    out = _BEARER_REDACT_RE.sub(r"\1[REDACTED]", out)
    return out


def _sanitize_error(exc: Exception, api_key: str = "") -> Dict[str, str]:
    """Return structured exception type/message while ensuring no API key or stack trace is exposed."""
    msg = _redact_secrets(str(exc), api_key).splitlines()[0] if str(exc) else type(exc).__name__
    return {
        "error_type": type(exc).__name__,
        "error_message": msg[:500],
    }


def _get_api_key() -> str:
    """Read ADAPTION_API_KEY from environment without any hardcoded fallback."""
    return os.environ.get("ADAPTION_API_KEY", "").strip()


def _get_adaption_client(
    timeout: float = DEFAULT_SDK_TIMEOUT_SEC,
) -> Tuple[Optional[Any], Optional[Dict[str, str]]]:
    """Return (Adaption client, error_info). Returns (None, None) if no key is configured."""
    api_key = _get_api_key()
    if not api_key or api_key == "your_key_here":
        return None, None
    try:
        from adaption import Adaption

        client = Adaption(api_key=api_key, timeout=timeout, max_retries=1)
        return client, None
    except Exception as exc:
        return None, _sanitize_error(exc, api_key)


def _read_saved_evidence() -> Dict[str, Any]:
    if paths.ADAPTION_LOG_PATH.is_file():
        try:
            return json.loads(paths.ADAPTION_LOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _write_evidence(
    evidence: Dict[str, Any],
    extra_paths: Optional[Sequence[Path]] = None,
) -> None:
    paths.ensure_data_dirs()
    api_key = _get_api_key()
    serialized = _redact_secrets(json.dumps(evidence, indent=2), api_key)
    paths.ADAPTION_LOG_PATH.write_text(serialized, encoding="utf-8")
    for extra in extra_paths or ():
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(serialized, encoding="utf-8")


def _model_to_dict(obj: Any) -> Any:
    """Safely serialize Pydantic/SDK response models into JSON-compatible dicts."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return str(obj)


def build_adaption_text_dataset(
    source_path: Path,
    out_path: Optional[Path] = None,
    max_rows: int = 1000,
) -> Tuple[Path, int]:
    """Convert cleaned wildfire or CAL01 reliability/conflict data into prompt/completion JSONL.

    Enforces leakage protection: any rows belonging to BLIND scenarios are strictly excluded.
    """
    paths.ensure_data_dirs()
    target_path = out_path or (paths.PROCESSED_DIR / "adaption_text_dataset.jsonl")
    records: List[Dict[str, str]] = []

    if source_path.suffix.lower() == ".jsonl":
        for line in source_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            scen = str(item.get("scenario_id", ""))
            if scen.upper().startswith("BLIND"):
                continue
            if "prompt" in item and "completion" in item:
                records.append(
                    {"prompt": str(item["prompt"]), "completion": str(item["completion"])}
                )
            if len(records) >= max_rows:
                break
    else:
        df = pd.read_csv(source_path)
        if "scenario_id" in df.columns:
            df = df[~df["scenario_id"].astype(str).str.upper().str.startswith("BLIND")]

        if "prompt" in df.columns and "completion" in df.columns:
            for row in df[["prompt", "completion"]].dropna().head(max_rows).itertuples(index=False):
                records.append({"prompt": str(row.prompt), "completion": str(row.completion)})
        elif {"source_id", "cell_id"}.issubset(df.columns) or "burning_now" in df.columns:
            # Blackout CAL01-only sensor reliability & conflict explanation pairs
            for row in df.head(max_rows).itertuples(index=False):
                row_dict = row._asdict()
                scen = row_dict.get("scenario_id", "CAL01")
                cell = row_dict.get("cell_id", "unknown")
                src = row_dict.get("source_id", "MULTI_SOURCE")
                step = row_dict.get("cutoff_step", row_dict.get("event_step", 0))
                therm = row_dict.get("thermal_value", row_dict.get("p_burning_now", "N/A"))
                truth_b = row_dict.get("burning_now", "N/A")
                truth_a = row_dict.get("affected_now", "N/A")
                conflict = row_dict.get("conflict", False)
                rel = row_dict.get("reliability_weight", "calibrated")
                prompt = (
                    f"Scenario {scen} step {step} cell {cell}: sensor {src} reported "
                    f"thermal={therm} (conflict={conflict}). Assess reliability and CAL01 state."
                )
                completion = (
                    f"CAL01 ground truth: burning_now={truth_b}, affected_now={truth_a}. "
                    f"Apply reliability weight={rel} and down-weight conflicting or stale packets."
                )
                records.append({"prompt": prompt, "completion": completion})
        else:
            # Standard Fireline sensor observation -> risk & fuel assessment text pairs
            for row in df.head(max_rows).itertuples(index=False):
                row_dict = row._asdict()
                veg_raw = row_dict.get("veg_class", row_dict.get("veg", 1))
                try:
                    veg_idx = max(0, min(3, int(round(float(veg_raw)))))
                    veg_name = config.VEG_NAMES[veg_idx]
                except Exception:
                    veg_name = str(veg_raw)
                elev = row_dict.get("elev", "N/A")
                moist = row_dict.get("moisture", row_dict.get("moist", "N/A"))
                temp = row_dict.get("temp_c", "N/A")
                ws = row_dict.get("wind_speed", "N/A")
                wd = row_dict.get("wind_deg", "N/A")
                ign = row_dict.get("ignited_hist", row_dict.get("label", 0))
                prompt = (
                    f"Cell observation: vegetation={veg_name}, elevation={elev} m, "
                    f"moisture={moist}, temp={temp} C, wind={ws} km/h at {wd} deg."
                )
                risk_label = "high ignition risk" if float(ign or 0) >= 0.5 else "low ignition risk"
                completion = (
                    f"Assessed as {risk_label} based on {veg_name} fuel flammability, "
                    f"moisture={moist}, and wind vector {ws} km/h toward {wd} deg."
                )
                records.append({"prompt": prompt, "completion": completion})

    if not records:
        records.append(
            {
                "prompt": "Wildfire dataset quality check with no tabular observations.",
                "completion": "Fallback to seeded multi-octave synthetic terrain and heuristic risk.",
            }
        )

    target_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    return target_path, len(records)


def build_cal01_adaption_dataset(
    raw_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
    max_rows: int = 500,
    seed: int = 42,
) -> Tuple[Path, int, Dict[str, Any]]:
    """Build prompt/completion JSONL from CAL01 Blackout checkpoints, truth, terrain, weather, and sensors.

    Strictly uses CAL01 only (never BLIND01/BLIND02) and filters packets per cutoff_step with
    available_step <= cutoff_step before summarizing weather or sensor observations.
    """
    from .blackout.ingest import filter_packets_at_cutoff, run_blackout_ingest
    from .blackout.state_estimator import extract_causal_weather_timeline

    paths.ensure_data_dirs()
    cap_rows = max(1, min(int(max_rows), 500))
    target_path = out_path or (paths.PROCESSED_DIR / "adaption_cal01.jsonl")
    bundle = run_blackout_ingest(raw_dir=raw_dir, save=False)

    cal_truth = bundle["cal_truth"]
    cal_truth = cal_truth[cal_truth["scenario_id"] == "CAL01"].copy()
    if not cal_truth["scenario_id"].eq("CAL01").all():
        raise AssertionError("Non-CAL01 truth rows found when building CAL01 Adaption dataset.")

    checkpoints = bundle["checkpoints"]
    cal_ckpts = checkpoints[checkpoints["scenario_id"] == "CAL01"].sort_values("cutoff_step")

    terrain_df = bundle["terrain"].sort_values("idx").reset_index(drop=True)
    n = config.N
    elev_2d = terrain_df["elevation_m"].to_numpy(dtype=np.float64).reshape(n, n)
    gy, gx = np.gradient(elev_2d, float(config.CELL_M))
    slope_deg_flat = np.degrees(np.arctan(np.hypot(gx, gy))).ravel()

    terrain_df = terrain_df.copy()
    terrain_df["slope_deg"] = slope_deg_flat

    thermal_df = bundle["thermal"]
    weather_df = bundle["weather"]

    rng = np.random.default_rng(seed)
    cutoff_list = [int(c) for c in cal_ckpts["cutoff_step"].tolist()]
    n_ckpts = max(1, len(cutoff_list))
    base_quota = cap_rows // n_ckpts
    remainder = cap_rows % n_ckpts

    selected_records: List[Dict[str, str]] = []
    leakage_audits: List[Dict[str, Any]] = []

    for ck_idx, ck_row in enumerate(cal_ckpts.itertuples(index=False)):
        cutoff = int(ck_row.cutoff_step)
        cutoff_min = int(ck_row.cutoff_minute)
        h1_min = int(ck_row.forecast_horizon_steps_1) * config.STEP_MIN
        h2_min = int(ck_row.forecast_horizon_steps_2) * config.STEP_MIN
        quota = base_quota + (1 if ck_idx < remainder else 0)

        th_filt, th_audit = filter_packets_at_cutoff(thermal_df, "CAL01", cutoff)
        wp_filt, wp_audit = filter_packets_at_cutoff(weather_df, "CAL01", cutoff)
        leakage_audits.append(
            {
                "cutoff_step": cutoff,
                "thermal_packets_used": th_audit["packets_used"],
                "thermal_max_available_step": th_audit["max_available_step_used"],
                "weather_packets_used": wp_audit["packets_used"],
                "weather_max_available_step": wp_audit["max_available_step_used"],
            }
        )

        # Causal weather summary at cutoff
        timeline = extract_causal_weather_timeline(wp_filt, max_step=cutoff, cutoff_step=cutoff)
        wu, wv = timeline[cutoff]
        wind_speed_ms = float(np.hypot(wu, wv))
        wind_toward_deg = (np.degrees(np.arctan2(wu, wv)) + 360.0) % 360.0
        temp_vals = wp_filt["temp_c_clean"].dropna()
        hum_vals = wp_filt["humidity_pct_clean"].dropna()
        temp_str = f"{float(temp_vals.mean()):.1f} C" if len(temp_vals) > 0 else "N/A"
        hum_str = f"{float(hum_vals.mean()):.0f}%" if len(hum_vals) > 0 else "N/A"

        # Causal per-cell sensor state summary at cutoff
        valid_th = th_filt[th_filt["thermal_norm"].notna()].copy()
        sensor_by_cell: Dict[int, str] = {}
        if len(valid_th) > 0:
            stats = valid_th.groupby(["cell_idx", "event_step"], sort=False)["thermal_norm"].agg(
                ["min", "max", "count"]
            )
            conflict_cells = set(
                int(cidx)
                for cidx, _estep in stats[
                    (stats["count"] >= 2) & ((stats["max"] - stats["min"]) >= 0.35)
                ].index
            )
            valid_th_sorted = valid_th.sort_values(["cell_idx", "event_step", "available_step"])
            latest = valid_th_sorted.groupby("cell_idx", sort=False).tail(1)
            counts = valid_th_sorted.groupby("cell_idx", sort=False).size().to_dict()
            for row in latest.itertuples(index=False):
                cidx = int(row.cell_idx)
                age = cutoff - int(row.event_step)
                n_obs = int(counts.get(cidx, 1))
                conf_tag = "CONFLICT" if cidx in conflict_cells else "consistent"
                sensor_by_cell[cidx] = (
                    f"{n_obs} packet(s), latest {row.source_id}={float(row.thermal_norm):.2f} "
                    f"at step {int(row.event_step)} (age {age} steps, {conf_tag})"
                )

        tr_ck = cal_truth[cal_truth["cutoff_step"] == cutoff].merge(
            terrain_df[
                ["cell_id", "idx", "x", "y", "elevation_m", "slope_deg", "fuel_density", "fuel_moisture", "land_cover"]
            ],
            on="cell_id",
            how="inner",
        )

        # Stratified deterministic sample across wildfire regimes
        b_mask = tr_ck["burning_now"] == 1
        new_mask = (tr_ck["burning_now"] == 0) & (
            (tr_ck["new_affected_3"] == 1) | (tr_ck["new_affected_6"] == 1)
        )
        old_mask = (tr_ck["affected_now"] == 1) & (tr_ck["burning_now"] == 0)
        bg_mask = ~b_mask & ~new_mask & ~old_mask

        buckets = [
            tr_ck[b_mask],
            tr_ck[new_mask],
            tr_ck[old_mask],
            tr_ck[bg_mask],
        ]
        per_bucket = max(1, quota // len(buckets))
        picked_parts: List[pd.DataFrame] = []
        picked_ids: set[int] = set()

        for bdf in buckets:
            take = min(len(bdf), per_bucket)
            if take > 0:
                idx_sample = rng.choice(bdf.index.to_numpy(), size=take, replace=False)
                picked_parts.append(tr_ck.loc[idx_sample])
                picked_ids.update(int(i) for i in idx_sample)

        selected_df = pd.concat(picked_parts, ignore_index=True) if picked_parts else tr_ck.head(0)
        if len(selected_df) < quota:
            remaining_idx = [int(i) for i in tr_ck.index if int(i) not in picked_ids]
            need = min(len(remaining_idx), quota - len(selected_df))
            if need > 0:
                extra_idx = rng.choice(np.array(remaining_idx), size=need, replace=False)
                selected_df = pd.concat([selected_df, tr_ck.loc[extra_idx]], ignore_index=True)

        selected_df = selected_df.sort_values("idx").head(quota)

        for row in selected_df.itertuples(index=False):
            sensor_desc = sensor_by_cell.get(
                int(row.idx),
                "no valid thermal packets (blackout zone)",
            )
            prompt = (
                f"CAL01 wildfire state & forecast check | cutoff_step={cutoff} ({cutoff_min} min) | "
                f"cell={row.cell_id} (x={int(row.x)}, y={int(row.y)}): "
                f"terrain cover={row.land_cover}, burnable={int(row.burnable)}, "
                f"fuel_density={float(row.fuel_density):.3f}, moisture={float(row.fuel_moisture):.3f}, "
                f"elevation={float(row.elevation_m):.1f} m, slope={float(row.slope_deg):.1f} deg; "
                f"weather wind={wind_speed_ms:.1f} m/s toward {wind_toward_deg:.0f} deg, "
                f"temp={temp_str}, humidity={hum_str}; "
                f"sensors={sensor_desc}. "
                f"Predict burning_now, affected_now, new_fire_{h1_min}m, new_fire_{h2_min}m."
            )

            flags: List[str] = []
            if int(row.burning_now) == 1:
                flags.append("actively burning at cutoff")
            elif int(row.affected_now) == 1:
                flags.append("already burned out by cutoff")
            elif int(row.new_affected_3) == 1:
                flags.append(f"unburned at cutoff, new fire within {h1_min} min")
            elif int(row.new_affected_6) == 1:
                flags.append(f"unburned at cutoff, new fire within {h2_min} min")
            elif int(row.burnable) == 0:
                flags.append("non-burnable rock")
            else:
                flags.append(f"unburned through +{h2_min} min")

            completion = (
                f"CAL01 outcome for {row.cell_id} at cutoff {cutoff}: "
                f"burning_now={int(row.burning_now)}, affected_now={int(row.affected_now)}, "
                f"new_affected_30m={int(row.new_affected_3)}, new_affected_60m={int(row.new_affected_6)} "
                f"({'; '.join(flags)})."
            )
            selected_records.append({"prompt": prompt, "completion": completion})

    selected_records = selected_records[:cap_rows]
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        "\n".join(json.dumps(r) for r in selected_records) + "\n",
        encoding="utf-8",
    )
    meta = {
        "scenario": "CAL01",
        "checkpoints": cutoff_list,
        "row_count": len(selected_records),
        "blind_rows_included": 0,
        "leakage_audits": leakage_audits,
    }
    return target_path, len(selected_records), meta


def curate_wildfire_dataset_with_adaption(
    data_path: Path,
    quality_report: Optional[Dict[str, Any]] = None,
    allow_run: bool = False,
    timeout: float = DEFAULT_SDK_TIMEOUT_SEC,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT_SEC,
    max_rows: int = 4096,
    dataset_name: Optional[str] = None,
    prebuilt_jsonl: bool = False,
    extra_evidence_paths: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Convert cleaned wildfire/CAL01 data to prompt/completion JSONL and optionally run Adaption.

    Flow when API key & connectivity are present:
      1. Build prompt/completion JSONL (strictly excluding BLIND scenarios).
      2. Upload via datasets.upload_file(..., processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"}).
      3. Call datasets.run(..., column_mapping=..., estimate=True) and save credit estimate.
      4. Only if allow_run=True, call datasets.run(..., column_mapping=..., estimate=False),
         wait_for_completion(..., timeout=min(wait_timeout, 300)), and get_evaluation(...) to record
         before/after quality scores.
    """
    paths.ensure_data_dirs()
    api_key = _get_api_key()
    client, init_err = _get_adaption_client(timeout=timeout)
    errors: List[Dict[str, str]] = []
    if init_err:
        errors.append({"stage": "client_init", **init_err})

    capped_wait = min(float(wait_timeout), MAX_WAIT_TIMEOUT_SEC)
    evidence: Dict[str, Any] = {
        "utc_timestamp": utc_now_iso(),
        "sdk_installed": False,
        "key_configured": bool(api_key and api_key != "your_key_here"),
        "online_mode": False,
        "allow_run": bool(allow_run),
        "max_rows": int(max_rows),
        "text_dataset_path": None,
        "row_count": 0,
        "text_rows": 0,
        "dataset_id": None,
        "output_dataset_id": None,
        "estimate": None,
        "status": "not_run",
        "run_status": "not_run",
        "completion_status": None,
        "evaluation": None,
        "quality_score": None,
        "quality_scores": None,
        "quality_report": quality_report or {},
        "errors": errors,
        "notes": "",
    }

    try:
        import adaption  # noqa: F401

        evidence["sdk_installed"] = True
    except Exception as exc:
        errors.append({"stage": "import_sdk", **_sanitize_error(exc, api_key)})

    text_dataset_path: Optional[Path] = None
    if data_path.is_file():
        try:
            if prebuilt_jsonl and data_path.suffix.lower() == ".jsonl":
                text_dataset_path = data_path
                valid_lines = 0
                for raw_line in data_path.read_text(encoding="utf-8").splitlines():
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    item = json.loads(raw_line)
                    if str(item.get("scenario_id", "")).upper().startswith("BLIND"):
                        raise AssertionError("BLIND scenario data is not allowed in Adaption JSONL.")
                    if "prompt" in item and "completion" in item:
                        valid_lines += 1
                row_count = valid_lines
            else:
                text_dataset_path, row_count = build_adaption_text_dataset(data_path)
            evidence["text_dataset_path"] = str(text_dataset_path)
            evidence["row_count"] = row_count
            evidence["text_rows"] = row_count
        except Exception as exc:
            errors.append({"stage": "build_text_dataset", **_sanitize_error(exc, api_key)})

    if client is not None and text_dataset_path is not None and text_dataset_path.is_file():
        try:
            upload = client.datasets.upload_file(
                str(text_dataset_path),
                name=dataset_name or text_dataset_path.stem,
                processing_mode="raw",
                column_mapping=COLUMN_MAPPING,
            )
            dataset_id = getattr(upload, "dataset_id", None)
            evidence["dataset_id"] = dataset_id
            evidence["online_mode"] = True

            if dataset_id:
                # Step 1: Always run estimate=True first to price credits safely
                estimate_ok = False
                try:
                    est_resp = client.datasets.run(
                        dataset_id,
                        column_mapping=COLUMN_MAPPING,
                        job_specification={"max_rows": int(max_rows)},
                        estimate=True,
                        timeout=timeout,
                    )
                    evidence["estimate"] = {
                        "estimate": getattr(est_resp, "estimate", True),
                        "estimated_credits_consumed": getattr(est_resp, "estimated_credits_consumed", None),
                        "estimated_minutes": getattr(est_resp, "estimated_minutes", None),
                        "multimodal_pricing_applied": getattr(est_resp, "multimodal_pricing_applied", False),
                        "credit_multiplier": getattr(est_resp, "credit_multiplier", None),
                    }
                    estimate_ok = True
                    if not allow_run:
                        evidence["status"] = "estimate_only"
                        evidence["run_status"] = "estimate_only"
                except Exception as exc:
                    errors.append({"stage": "datasets_run_estimate", **_sanitize_error(exc, api_key)})
                    evidence["status"] = "not_run"
                    evidence["run_status"] = "not_run"

                # Step 2: Only trigger a real credit-consuming run if allow_run=True
                if allow_run:
                    try:
                        run_resp = client.datasets.run(
                            dataset_id,
                            column_mapping=COLUMN_MAPPING,
                            job_specification={"max_rows": int(max_rows)},
                            estimate=False,
                            timeout=timeout,
                        )
                        output_dataset_id = getattr(run_resp, "dataset_id", None) or dataset_id
                        evidence["output_dataset_id"] = output_dataset_id
                        evidence["run_status"] = "submitted"
                        evidence["status"] = "submitted"

                        try:
                            status_resp = client.datasets.wait_for_completion(
                                output_dataset_id,
                                timeout=capped_wait,
                            )
                            comp_status = getattr(status_resp, "status", None)
                            evidence["completion_status"] = comp_status
                            if comp_status:
                                evidence["run_status"] = str(comp_status)
                                evidence["status"] = str(comp_status)
                        except Exception as exc:
                            errors.append(
                                {"stage": "datasets_wait_for_completion", **_sanitize_error(exc, api_key)}
                            )

                        try:
                            eval_resp = client.datasets.get_evaluation(
                                output_dataset_id,
                                timeout=timeout,
                            )
                            evidence["evaluation"] = _model_to_dict(eval_resp)
                            quality_obj = getattr(eval_resp, "quality", None)
                            if quality_obj is not None:
                                q_dict = _model_to_dict(quality_obj)
                                evidence["quality_scores"] = q_dict
                                evidence["quality_score"] = (
                                    q_dict.get("score_after")
                                    if isinstance(q_dict, dict)
                                    else q_dict
                                )
                        except Exception as exc:
                            errors.append(
                                {"stage": "datasets_get_evaluation", **_sanitize_error(exc, api_key)}
                            )
                    except Exception as exc:
                        errors.append({"stage": "datasets_run_real", **_sanitize_error(exc, api_key)})
                        evidence["run_status"] = "not_run"
                        evidence["status"] = "not_run"

            evidence["notes"] = (
                "Uploaded prompt/completion dataset and completed Adaption run + evaluation."
                if allow_run and not errors
                else "Uploaded prompt/completion dataset and saved credit estimate (estimate-only, no credits spent)."
                if not allow_run and not errors
                else "Adaption run encountered error(s); recorded sanitized diagnostics."
            )
        except Exception as exc:
            evidence["online_mode"] = False
            evidence["status"] = "not_run"
            evidence["run_status"] = "not_run"
            errors.append({"stage": "datasets_upload_file", **_sanitize_error(exc, api_key)})
            evidence["notes"] = "Adaption API call failed; recorded sanitized error and local quality audit."
    else:
        evidence["status"] = "not_run"
        evidence["run_status"] = "not_run"
        evidence["notes"] = (
            "ADAPTION_API_KEY not configured or offline mode; recorded local deterministic quality evidence."
        )

    _write_evidence(evidence, extra_paths=extra_evidence_paths)
    return evidence


def export_dispatch_training_jsonl(
    sim_result: Dict[str, Any],
    out_path: Optional[Path] = None,
) -> Path:
    """Convert simulation dispatch decisions (state -> target -> reason) into SFT JSONL."""
    paths.ensure_data_dirs()
    target_path = out_path or (paths.PROCESSED_DIR / "dispatch_sft_dataset.jsonl")
    logs: List[Dict[str, Any]] = sim_result.get("decision_log", [])
    metrics = sim_result.get("final_metrics", {})

    rows: List[str] = []
    for entry in logs:
        prompt = (
            f"Time {entry.get('time_min', 0)} min | Wind {entry.get('wind_deg', 0)} deg | "
            f"Unit {entry.get('unit')} evaluating active fire fronts."
        )
        completion = (
            f"Dispatch Unit {entry.get('unit')} to cell {entry.get('target')} "
            f"(threat={entry.get('threat')}, distance={entry.get('distance')} cells) "
            f"to intercept highest threat-per-travel front and avoid unit pile-up."
        )
        rows.append(json.dumps({"prompt": prompt, "completion": completion}))

    if not rows:
        rows.append(
            json.dumps(
                {
                    "prompt": f"Simulation summary: burned={metrics.get('burned_ha', 0)} ha.",
                    "completion": "No active dispatch events logged for current strategy.",
                }
            )
        )

    target_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return target_path


def fine_tune_dispatch_model_with_adaption(
    jsonl_path: Path,
    base_model: Optional[str] = None,
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Upload SFT JSONL and launch an AutoScientist instruction fine-tuning run on Adaption."""
    api_key = _get_api_key()
    client, init_err = _get_adaption_client(timeout=timeout)
    errors: List[Dict[str, str]] = []
    if init_err:
        errors.append({"stage": "client_init", **init_err})

    result: Dict[str, Any] = {
        "submitted": False,
        "dataset_id": None,
        "experiment_id": None,
        "model": None,
        "errors": errors,
    }

    if client is None or not jsonl_path.is_file():
        result["notes"] = "Adaption fine-tuning skipped (missing API key or JSONL file)."
        return result

    try:
        upload = client.datasets.upload_file(
            str(jsonl_path),
            name=jsonl_path.stem,
            processing_mode="raw",
            column_mapping=COLUMN_MAPPING,
        )
        dataset_id = getattr(upload, "dataset_id", None)
        result["dataset_id"] = dataset_id

        if dataset_id:
            kwargs: Dict[str, Any] = {
                "dataset_id": dataset_id,
                "training_method": "instruction",
                "data_format": "instruction",
                "column_mapping": COLUMN_MAPPING,
                "timeout": timeout,
            }
            if base_model:
                kwargs["model"] = base_model
            run = client.autoscientist.create(**kwargs)
            result["submitted"] = True
            result["experiment_id"] = getattr(run, "id", None)
            result["model"] = getattr(run, "model", None)
            result["status"] = getattr(run, "status", None)

            evidence = _read_saved_evidence()
            evidence["fine_tune"] = result
            _write_evidence(evidence)
    except Exception as exc:
        errors.append({"stage": "autoscientist_create", **_sanitize_error(exc, api_key)})
        result["notes"] = "Adaption fine-tuning request failed; error recorded."

    return result


def _local_commander_template(
    sim_result: Dict[str, Any],
    wind_deg: float,
    wind_speed: float,
    wind_shift: bool,
    strategy: str,
) -> str:
    metrics = sim_result.get("final_metrics", {})
    contained = bool(sim_result.get("contained", False))
    logs = sim_result.get("decision_log", [])

    status_txt = "CONTAINED" if contained else "ACTIVE / UNCONTAINED AT HORIZON"
    peak_threat = max((float(l.get("threat", 0.0)) for l in logs), default=0.0)
    top_targets = [str(tuple(l["target"])) for l in logs[:3] if "target" in l]

    shift_note = (
        f" A +90 deg wind shift at 180 min (step 18) turned the spread vector toward {(wind_deg + 90) % 360:.0f} deg."
        if wind_shift
        else ""
    )

    return (
        f"Status: {status_txt} in {metrics.get('time_min', 0)} min "
        f"({metrics.get('burned_ha', 0)} ha burned, {metrics.get('suppressed', 0)} cells suppressed, "
        f"{metrics.get('travel_km', 0)} km unit travel) using '{strategy}' dispatch. "
        f"Wind {wind_speed:.0f} km/h toward {wind_deg:.0f} deg.{shift_note} "
        + (
            f"Priority AI intercepts targeted {', '.join(top_targets)} (peak threat {peak_threat:.1f})."
            if logs
            else "No AI dispatch decisions logged under this strategy."
        )
    )


def generate_commander_briefing(
    sim_result: Dict[str, Any],
    wind_deg: float,
    wind_speed: float,
    wind_shift: bool,
    strategy: str,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Produce an Incident Commander briefing using Adaption model if available, else local fallback."""
    logs = sim_result.get("decision_log", [])
    metrics = sim_result.get("final_metrics", {})
    local_text = _local_commander_template(sim_result, wind_deg, wind_speed, wind_shift, strategy)

    api_key = _get_api_key()
    client, init_err = _get_adaption_client(timeout=timeout)
    error_info: Optional[Dict[str, str]] = init_err

    saved_ft = _read_saved_evidence().get("fine_tune", {})
    model_id = (
        os.environ.get("ADAPTION_MODEL", "").strip()
        or str(saved_ft.get("model") or "").strip()
    )

    if client is not None and model_id:
        prompt_summary = (
            f"Contained={sim_result.get('contained')}, time_min={metrics.get('time_min')}, "
            f"burned_ha={metrics.get('burned_ha')}, suppressed={metrics.get('suppressed')}, "
            f"travel_km={metrics.get('travel_km')}, strategy={strategy}, "
            f"wind={wind_speed:.0f}km/h@{wind_deg:.0f}deg, wind_shift={wind_shift}. "
            f"Top decisions: {json.dumps(logs[:5])}"
        )
        try:
            resp = client.responses.create(
                model=model_id,
                instructions=(
                    "You are a concise wildfire Incident Commander. Summarize fire status, "
                    "containment effectiveness, and priority flanks in 2-3 crisp sentences."
                ),
                input=prompt_summary,
                max_output_tokens=160,
                timeout=timeout,
            )
            text = (getattr(resp, "output_text", None) or "").strip()
            if text:
                return {
                    "mode": "adaption_model",
                    "source_label": f"Adaption Model ({model_id})",
                    "briefing": text,
                    "decision_count": len(logs),
                    "error": None,
                }
        except Exception as exc:
            error_info = _sanitize_error(exc, api_key)

    return {
        "mode": "local_fallback",
        "source_label": "Local Fallback",
        "briefing": local_text,
        "decision_count": len(logs),
        "error": error_info,
    }


def build_blackout_cal01_reliability_csv(
    thermal_df: pd.DataFrame,
    cal_truth: pd.DataFrame,
    reliability_profile: Dict[str, Any],
    out_path: Optional[Path] = None,
    max_rows: int = 800,
) -> Path:
    """Build CAL01-only sensor-conflict & reliability explanation CSV (never uses BLIND data)."""
    paths.ensure_data_dirs()
    target = out_path or (paths.PROCESSED_DIR / "blackout_cal01_reliability_pairs.csv")
    cal_th = thermal_df[
        (thermal_df["scenario_id"] == "CAL01") & thermal_df["thermal_norm"].notna()
    ].copy()
    cal_tr = cal_truth[cal_truth["scenario_id"] == "CAL01"].copy()
    merged = cal_th.merge(
        cal_tr,
        left_on=["cell_id", "event_step"],
        right_on=["cell_id", "cutoff_step"],
        how="inner",
    )
    merged = merged[merged["available_step"] <= merged["cutoff_step"]].head(max_rows)
    sources_cfg = reliability_profile.get("sources", {})

    rows: List[Dict[str, Any]] = []
    for r in merged.itertuples(index=False):
        src = str(r.source_id)
        w = sources_cfg.get(src, {}).get("base_weight", 0.5)
        rows.append(
            {
                "scenario_id": "CAL01",
                "cutoff_step": int(r.cutoff_step),
                "cell_id": str(r.cell_id),
                "source_id": src,
                "thermal_value": round(float(r.thermal_norm), 4),
                "burning_now": int(r.burning_now),
                "affected_now": int(r.affected_now),
                "conflict": bool(r.is_artifact),
                "reliability_weight": round(float(w), 4),
            }
        )
    pd.DataFrame(rows).to_csv(target, index=False)
    return target


def curate_blackout_cal01_with_adaption(
    thermal_df: pd.DataFrame,
    cal_truth: pd.DataFrame,
    reliability_profile: Dict[str, Any],
    quality_report: Optional[Dict[str, Any]] = None,
    allow_run: bool = False,
) -> Dict[str, Any]:
    """Curate CAL01-only sensor-conflict/reliability text dataset on Adaption (BLIND excluded)."""
    cal_csv = build_blackout_cal01_reliability_csv(thermal_df, cal_truth, reliability_profile)
    return curate_wildfire_dataset_with_adaption(
        cal_csv,
        quality_report=quality_report,
        allow_run=allow_run,
    )


def generate_blackout_decision_briefing(
    scenario_id: str,
    cutoff_step: int,
    probs: Dict[str, Any],
    obs_result: Dict[str, Any],
    containment: Dict[str, Any],
    wind_toward_deg: float,
    wind_speed_ms: float,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Generate 'Why this decision?' briefing using Adaption model if configured, else local fallback."""
    plan = containment.get("initial_plan", [])
    comp = containment.get("strategy_comparison", {})
    smart_stats = comp.get("smart_uncertainty", {})
    near_stats = comp.get("nearest", {})
    top_targets = [f"{p['unit_id']}->{p['target_cell']}" for p in plan[:3] if p.get("target_cell")]
    blackout_cnt = obs_result.get("blackout_cells", 0)
    conflict_cnt = obs_result.get("conflicting_cells", 0)
    exp_burn_ha = float(probs["p_burning_now"].sum())
    exp_new60_ha = float(probs["p_new_60"].sum())

    local_text = (
        f"[{scenario_id} @ step {cutoff_step} ({cutoff_step*10} min)] "
        f"Expected active front: {exp_burn_ha:.1f} ha, +{exp_new60_ha:.1f} ha projected over +60 min "
        f"(wind {wind_speed_ms:.1f} m/s toward {wind_toward_deg:.0f} deg). "
        f"Observability: {blackout_cnt} blackout cells, {conflict_cnt} conflicting cells down-weighted. "
        f"Dispatching {', '.join(top_targets)} via uncertainty-penalized threat/distance with 4-cell anti-pileup "
        f"(expected burned {smart_stats.get('mean_total_burned_ha', 'N/A')} ha vs "
        f"{near_stats.get('mean_total_burned_ha', 'N/A')} ha nearest-fire)."
    )

    api_key = _get_api_key()
    client, init_err = _get_adaption_client(timeout=timeout)
    error_info: Optional[Dict[str, str]] = init_err
    saved_ft = _read_saved_evidence().get("fine_tune", {})
    model_id = (
        os.environ.get("ADAPTION_MODEL", "").strip()
        or str(saved_ft.get("model") or "").strip()
    )

    if client is not None and model_id:
        prompt = (
            f"Scenario={scenario_id}, step={cutoff_step}, wind={wind_speed_ms:.1f}m/s@{wind_toward_deg:.0f}deg, "
            f"blackout_cells={blackout_cnt}, conflicting_cells={conflict_cnt}, "
            f"expected_burning_ha={exp_burn_ha:.1f}, expected_new_60_ha={exp_new60_ha:.1f}, "
            f"plan={json.dumps(plan[:6])}, comparison={json.dumps(comp)}"
        )
        try:
            resp = client.responses.create(
                model=model_id,
                instructions=(
                    "Explain 'Why this decision?' for an uncertainty-aware wildfire dispatch plan in 2-3 crisp sentences, "
                    "highlighting blackout/conflict handling and expected containment advantage."
                ),
                input=prompt,
                max_output_tokens=160,
                timeout=timeout,
            )
            text = (getattr(resp, "output_text", None) or "").strip()
            if text:
                return {
                    "mode": "adaption_model",
                    "source_label": f"Adaption Model ({model_id})",
                    "briefing": text,
                    "error": None,
                }
        except Exception as exc:
            error_info = _sanitize_error(exc, api_key)

    return {
        "mode": "local_fallback",
        "source_label": "Local Fallback",
        "briefing": local_text,
        "error": error_info,
    }
