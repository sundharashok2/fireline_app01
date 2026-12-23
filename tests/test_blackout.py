"""Automated tests for THE BLACKOUT mission: leakage guard, cleaning, probabilities, containment, API, and Adaption."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend import config
from backend.adaption_layer import (
    build_blackout_cal01_reliability_csv,
    generate_blackout_decision_briefing,
)
from backend.blackout.containment import evaluate_containment_strategies, parse_units
from backend.blackout.evaluate import _naive_sensor_avg_forecast, _persistence_forecast
from backend.blackout.forecaster import fit_full_cal01_model, forecast_checkpoint
from backend.blackout.ingest import (
    CUTOFF_STEPS,
    cell_id_to_xy,
    filter_packets_at_cutoff,
    run_blackout_ingest,
)
from backend.blackout.predict_blind import SUBMISSION_COLUMNS, predict_blind_scenarios
from backend.blackout.reliability import fit_source_reliability
from backend.main import app

client = TestClient(app)


def test_ingest_unit_normalisation_and_sentinels():
    bundle = run_blackout_ingest(save=False)
    ter = bundle["terrain"]
    th = bundle["thermal"]
    wp = bundle["weather"]

    # Terrain deduplicated to 4096, no -999, no NaN
    assert len(ter) == 4096
    assert (ter["fuel_density"] < 0).sum() == 0
    assert ter[["elevation_m", "fuel_density", "fuel_moisture", "burnable"]].isna().sum().sum() == 0
    assert int((ter["burnable"] == 0).sum()) == 206  # rock cells

    # Cell ID mapping verified (C2015 -> (31, 31))
    assert cell_id_to_xy("C2015") == (31, 31)
    assert (ter["idx"] == ter["y"] * config.N + ter["x"]).all()

    # Thermal normalized to [0, 1] with -999 removed to NaN
    valid_th = th["thermal_norm"].dropna()
    assert ((valid_th >= 0.0) & (valid_th <= 1.0)).all()
    assert th.duplicated(subset=["scenario_id", "source_id", "cell_id", "event_step"]).sum() == 0

    # Weather speeds >= 0 (m/s), wind directions in [0, 360)
    valid_ws = wp["wind_speed_ms"].dropna()
    assert ((valid_ws >= 0.0) & (valid_ws <= 60.0)).all()
    valid_wd = wp["wind_from_deg_clean"].dropna()
    assert ((valid_wd >= 0.0) & (valid_wd < 360.0)).all()
    valid_wt = wp["wind_toward_deg"].dropna()
    assert ((valid_wt >= 0.0) & (valid_wt < 360.0)).all()


def test_hard_leakage_guard_packets_and_invariance():
    bundle = run_blackout_ingest(save=False)
    cal_model = fit_full_cal01_model(bundle, n_particles=12, seed=2026)

    # 1. Every cutoff strictly excludes available_step > cutoff_step
    for scen in ("CAL01", "BLIND01", "BLIND02"):
        for cs in CUTOFF_STEPS:
            th_f, th_a = filter_packets_at_cutoff(bundle["thermal"], scen, cs)
            wp_f, wp_a = filter_packets_at_cutoff(bundle["weather"], scen, cs)
            assert th_a["max_available_step_used"] <= cs
            assert wp_a["max_available_step_used"] <= cs
            assert (th_f["available_step"] <= cs).all()
            assert (wp_f["available_step"] <= cs).all()

    # 2. Mutating future packets (available_step > 30) and BLIND packets cannot change CAL01 @ 30
    fc_orig = forecast_checkpoint(
        "CAL01",
        30,
        "C2015",
        cal_model["terrain_arrays"],
        cal_model["spread_law"],
        bundle["thermal"],
        bundle["weather"],
        cal_model["reliability_profile"],
        cal_model["calibrators"],
        n_particles=12,
        seed=2026,
    )

    th_corrupt = bundle["thermal"].copy()
    wp_corrupt = bundle["weather"].copy()
    future_mask = (th_corrupt["scenario_id"] == "CAL01") & (th_corrupt["available_step"] > 30)
    th_corrupt.loc[future_mask, "thermal_norm"] = 0.99
    blind_mask = th_corrupt["scenario_id"].isin(["BLIND01", "BLIND02"])
    th_corrupt.loc[blind_mask, "thermal_norm"] = 0.01

    w_future_mask = (wp_corrupt["scenario_id"] == "CAL01") & (wp_corrupt["available_step"] > 30)
    wp_corrupt.loc[w_future_mask, "wind_speed_ms"] = 45.0

    # Refit reliability strictly on CAL01 with mutated BLIND data -> must stay identical
    rel_corrupt = fit_source_reliability(th_corrupt, bundle["cal_truth"], allowed_cutoffs=[18, 30])
    rel_clean = fit_source_reliability(bundle["thermal"], bundle["cal_truth"], allowed_cutoffs=[18, 30])
    assert rel_corrupt == rel_clean

    fc_corrupt = forecast_checkpoint(
        "CAL01",
        30,
        "C2015",
        cal_model["terrain_arrays"],
        cal_model["spread_law"],
        th_corrupt,
        wp_corrupt,
        cal_model["reliability_profile"],
        cal_model["calibrators"],
        n_particles=12,
        seed=2026,
    )
    for key in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
        assert np.allclose(fc_orig["probs"][key], fc_corrupt["probs"][key], atol=1e-12)


def test_probability_bounds_burnable_zero_and_determinism():
    bundle = run_blackout_ingest(save=False)
    cal_model = fit_full_cal01_model(bundle, n_particles=12, seed=2026)
    burnable = cal_model["terrain_arrays"]["burnable"]

    fc1 = forecast_checkpoint(
        "BLIND01",
        42,
        "C2015",
        cal_model["terrain_arrays"],
        cal_model["spread_law"],
        bundle["thermal"],
        bundle["weather"],
        cal_model["reliability_profile"],
        cal_model["calibrators"],
        n_particles=12,
        seed=2026,
    )
    fc2 = forecast_checkpoint(
        "BLIND01",
        42,
        "C2015",
        cal_model["terrain_arrays"],
        cal_model["spread_law"],
        bundle["thermal"],
        bundle["weather"],
        cal_model["reliability_profile"],
        cal_model["calibrators"],
        n_particles=12,
        seed=2026,
    )

    for key, arr in fc1["probs"].items():
        assert np.isfinite(arr).all(), f"Non-finite values in {key}"
        assert ((arr >= 0.0) & (arr <= 1.0)).all(), f"Out-of-bounds [0,1] in {key}"
        assert np.all(arr[burnable == 0] == 0.0), f"Non-burnable rock cell non-zero in {key}"
        assert np.array_equal(arr, fc2["probs"][key]), f"Non-deterministic output in {key}"


def test_blackout_containment_and_adaption_offline(monkeypatch, tmp_path):
    bundle = run_blackout_ingest(save=False)
    units_spec = parse_units(bundle["resources"])
    assert len(units_spec) == 6
    assert [u["unit_id"] for u in units_spec] == ["U1", "U2", "U3", "U4", "U5", "U6"]

    cal_model = fit_full_cal01_model(bundle, n_particles=10, seed=2026)
    fc = forecast_checkpoint(
        "CAL01",
        42,
        "C2015",
        cal_model["terrain_arrays"],
        cal_model["spread_law"],
        bundle["thermal"],
        bundle["weather"],
        cal_model["reliability_profile"],
        cal_model["calibrators"],
        n_particles=10,
        seed=2026,
    )
    cont = evaluate_containment_strategies(
        fc, bundle["resources"], cal_model["terrain_arrays"], cal_model["spread_law"], horizon_steps=8, n_rollouts=3
    )
    comp = cont["strategy_comparison"]
    assert comp["smart_uncertainty"]["mean_total_burned_ha"] <= comp["none"]["mean_total_burned_ha"]

    # Adaption CAL01 CSV must never contain BLIND rows and briefing must work with no key
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.delenv("ADAPTION_MODEL", raising=False)
    cal_csv = build_blackout_cal01_reliability_csv(
        bundle["thermal"],
        bundle["cal_truth"],
        cal_model["reliability_profile"],
        out_path=tmp_path / "cal01_rel.csv",
    )
    df_csv = pd.read_csv(cal_csv)
    assert set(df_csv["scenario_id"].unique()) == {"CAL01"}

    brief = generate_blackout_decision_briefing(
        "CAL01", 42, fc["probs"], fc["obs_result"], cont, wind_toward_deg=180.0, wind_speed_ms=8.0
    )
    assert brief["mode"] == "local_fallback"
    assert "CAL01" in brief["briefing"]


def test_predict_blind_deterministic_csv(tmp_path):
    res1 = predict_blind_scenarios(scenarios=("BLIND01",), n_particles=8, seed=2026, out_dir=tmp_path / "r1")
    res2 = predict_blind_scenarios(scenarios=("BLIND01",), n_particles=8, seed=2026, out_dir=tmp_path / "r2")

    df1 = pd.read_csv(res1["files"]["BLIND01"])
    df2 = pd.read_csv(res2["files"]["BLIND01"])
    assert list(df1.columns) == SUBMISSION_COLUMNS
    assert len(df1) == 5 * 4096
    assert df1.equals(df2)


def test_api_blackout_checkpoint_endpoint():
    resp = client.get("/api/blackout/checkpoint?scenario=CAL01&cutoff=18")
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenario_id"] == "CAL01"
    assert data["cutoff_step"] == 18
    assert len(data["p_burning_now"]) == 4096
    assert len(data["p_new_30"]) == 4096
    assert len(data["p_new_60"]) == 4096
    assert data["leakage_audit"]["thermal"]["max_available_step_used"] <= 18
    assert len(data["source_reliability"]) == 4
    assert "initial_plan" in data["containment"]
    assert "briefing" in data["decision_briefing"]


def test_persistence_distinct_from_naive_sensor_avg():
    """Verify baseline_persistence and baseline_naive_sensor_avg are genuinely distinct baselines."""
    bundle = run_blackout_ingest(save=False)
    cal_model = fit_full_cal01_model(bundle, n_particles=8, seed=2026)
    burnable = cal_model["terrain_arrays"]["burnable"]

    naive_p = _naive_sensor_avg_forecast(bundle["thermal"], 42, burnable)
    pers_p = _persistence_forecast(bundle["thermal"], 42, burnable)

    # Naive average aggregates all packets and diffuses to neighbors; persistence keeps last value and predicts 0 new spread
    assert not np.allclose(naive_p["p_burning_now"], pers_p["p_burning_now"])
    assert not np.allclose(naive_p["p_affected_now"], pers_p["p_affected_now"])
    assert np.all(pers_p["p_new_30"] == 0.0)
    assert np.all(pers_p["p_new_60"] == 0.0)
    assert np.any(naive_p["p_new_30"] > 0.0)


def test_reliability_suppresses_flipped_sensor_and_weather_shift_used():
    """Verify flipped sensor is down-weighted near zero and weather_packets change mid-run state."""
    bundle = run_blackout_ingest(save=False)
    cal_model = fit_full_cal01_model(bundle, n_particles=10, seed=2026)

    # Flip DRONE_A on CAL01
    th_flip = bundle["thermal"].copy()
    mask = (th_flip["scenario_id"] == "CAL01") & (th_flip["source_id"] == "DRONE_A") & th_flip["thermal_norm"].notna()
    th_flip.loc[mask, "thermal_norm"] = 1.0 - th_flip.loc[mask, "thermal_norm"]
    rel_flip = fit_source_reliability(th_flip, bundle["cal_truth"])
    assert rel_flip["sources"]["DRONE_A"]["corr_burning"] < 0.0
    assert rel_flip["sources"]["DRONE_A"]["base_weight"] <= 0.05
    assert rel_flip["sources"]["DRONE_B"]["base_weight"] >= 0.5

    # Weather shift sensitivity at cutoff 42
    fc_dyn = forecast_checkpoint(
        "CAL01", 42, "C2015", cal_model["terrain_arrays"], cal_model["spread_law"],
        bundle["thermal"], bundle["weather"], cal_model["reliability_profile"],
        cal_model["calibrators"], n_particles=10, seed=2026, use_weather_packets=True,
    )
    fc_stat = forecast_checkpoint(
        "CAL01", 42, "C2015", cal_model["terrain_arrays"], cal_model["spread_law"],
        bundle["thermal"], bundle["weather"], cal_model["reliability_profile"],
        cal_model["calibrators"], n_particles=10, seed=2026, use_weather_packets=False,
    )
    assert not np.allclose(fc_dyn["probs"]["p_affected_now"], fc_stat["probs"]["p_affected_now"])


def test_adaption_cal01_evidence_script_offline_and_mocked(monkeypatch, tmp_path):
    """Verify CAL01 prompt/completion JSONL builder and scripts/adaption_evidence.py without spending credits."""
    import json
    from types import SimpleNamespace
    from backend import adaption_layer, paths as bpaths
    from scripts import adaption_evidence

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bpaths, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(bpaths, "ADAPTION_LOG_PATH", proc_dir / "adaption_evidence.json")
    root_ev = tmp_path / "adaption_evidence.json"

    # 1. Missing key -> writes status='not_run', offline simulation unaffected, 500 CAL01 rows, 0 BLIND rows
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    ev_no_key = adaption_evidence.run_adaption_evidence(
        real_run=False,
        rows=600,  # should cap at 500
        max_rows=100,
        evidence_out=root_ev,
    )
    assert ev_no_key["run_status"] == "not_run"
    assert ev_no_key["status"] == "not_run"
    assert ev_no_key["row_count"] == 500
    assert ev_no_key["utc_timestamp"].endswith("Z")
    assert root_ev.is_file()
    assert (proc_dir / "adaption_cal01.jsonl").is_file()

    lines = (proc_dir / "adaption_cal01.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 500
    for line in lines:
        assert "BLIND" not in line
        obj = json.loads(line)
        assert set(obj.keys()) == {"prompt", "completion"}
        assert "wind=" in obj["prompt"] and "slope=" in obj["prompt"]
        assert "fuel_density=" in obj["prompt"] and "sensors=" in obj["prompt"]
        assert "new_affected_60m=" in obj["completion"]

    # 2. Mocked Adaption client -> default estimate-only vs --real
    calls = {"run": [], "wait": [], "eval": []}

    class FakeQuality:
        def model_dump(self):
            return {"score_before": 6.5, "score_after": 9.2, "grade_after": "A"}

    class FakeEval:
        status = "succeeded"
        quality = FakeQuality()

        def model_dump(self):
            return {"status": "succeeded", "quality": self.quality.model_dump()}

    class FakeDatasets:
        def upload_file(self, path, **kwargs):
            assert kwargs["processing_mode"] == "raw"
            assert kwargs["column_mapping"] == {"prompt": "prompt", "completion": "completion"}
            return SimpleNamespace(dataset_id="ds_cal_1")

        def run(self, dataset_id, **kwargs):
            calls["run"].append((dataset_id, kwargs))
            if kwargs.get("estimate"):
                return SimpleNamespace(
                    dataset_id=None,
                    estimate=True,
                    estimated_credits_consumed=1.25,
                    estimated_minutes=0.5,
                    multimodal_pricing_applied=False,
                    credit_multiplier=None,
                )
            return SimpleNamespace(dataset_id="ds_cal_out_1", estimate=False)

        def wait_for_completion(self, dataset_id, **kwargs):
            calls["wait"].append((dataset_id, kwargs))
            return SimpleNamespace(dataset_id=dataset_id, status="succeeded")

        def get_evaluation(self, dataset_id, **kwargs):
            calls["eval"].append((dataset_id, kwargs))
            return FakeEval()

    monkeypatch.setenv("ADAPTION_API_KEY", "test_key_should_not_leak")
    monkeypatch.setattr(
        adaption_layer,
        "_get_adaption_client",
        lambda timeout=15.0: (SimpleNamespace(datasets=FakeDatasets()), None),
    )

    ev_est = adaption_evidence.run_adaption_evidence(
        real_run=False, rows=500, max_rows=100, evidence_out=root_ev
    )
    assert ev_est["run_status"] == "estimate_only"
    assert ev_est["dataset_id"] == "ds_cal_1"
    assert ev_est["estimate"]["estimated_credits_consumed"] == 1.25
    assert len(calls["run"]) == 1
    assert calls["run"][0][1]["estimate"] is True
    assert calls["wait"] == []

    calls["run"].clear()
    ev_real = adaption_evidence.run_adaption_evidence(
        real_run=True, rows=500, max_rows=100, wait_timeout=999.0, evidence_out=root_ev
    )
    assert len(calls["run"]) == 2
    assert calls["run"][1][1]["estimate"] is False
    assert calls["run"][1][1]["job_specification"] == {"max_rows": 100}
    assert calls["wait"][0][1]["timeout"] <= 300.0
    assert ev_real["run_status"] == "succeeded"
    assert ev_real["quality_score"] == 9.2
    assert len((proc_dir / "adaption_cal01.jsonl").read_text(encoding="utf-8").splitlines()) == 500
    assert "test_key_should_not_leak" not in root_ev.read_text(encoding="utf-8")


def test_blackout_demo_tour_ui_and_api_steps():
    """Verify Blackout Demo tour UI elements, JS hooks, CSS pulse/caption styles, and all 6 tour API steps."""
    index_html = client.get("/").text
    for elem_id in (
        "btn-bo-tour",
        "btn-bo-tour-skip",
        "btn-bo-tour-stop",
        "bo-tour-status",
        "tour-caption-bar",
        "bo-panel-state",
        "bo-panel-reliability",
        "bo-panel-conflicts",
    ):
        assert elem_id in index_html

    app_js = client.get("/static/app.js").text
    assert "BLACKOUT_TOUR_STEPS" in app_js
    assert "TOUR_STEP_MS = 6000" in app_js
    assert "fitBounds" in app_js
    assert "panel-pulse" in app_js
    assert "setTourUnavailable" in app_js

    style_css = client.get("/static/style.css").text
    assert ".tour-caption" in style_css
    assert ".panel-pulse" in style_css

    # Verify all tour stops (CAL01 18->66 and BLIND01 42) respond with live metrics used by the caption
    for scen, cutoff in (("CAL01", 18), ("CAL01", 30), ("CAL01", 42), ("CAL01", 54), ("CAL01", 66), ("BLIND01", 42)):
        resp = client.get(f"/api/blackout/checkpoint?scenario={scen}&cutoff={cutoff}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["scenario_id"] == scen
        assert body["cutoff_step"] == cutoff
        assert "blackout" in body["coverage_counts"]
        assert "observed" in body["coverage_counts"]
        assert isinstance(body["conflicts"], list)
        assert isinstance(body["source_reliability"], list)


def test_wind_shift_detection_causal_and_stable():
    """Verify wind_shift detection on shifts >45 deg, stable silence, and strict available_step <= cutoff guard."""
    from backend.blackout.service import detect_wind_shift_at_cutoff

    # 1. Synthetic stable wind -> detected False
    stable_df = pd.DataFrame(
        {
            "scenario_id": ["TEST"] * 5,
            "event_step": [0, 6, 12, 18, 24],
            "available_step": [1, 7, 13, 19, 25],
            "wind_toward_deg": [245.0, 250.0, 255.0, 248.0, 252.0],
        }
    )
    res_stable = detect_wind_shift_at_cutoff(stable_df, "TEST", cutoff_step=24)
    assert res_stable["detected"] is False
    assert res_stable["step_detected"] is None
    assert res_stable["delta_deg"] <= 45.0

    # 2. Future shift packet with available_step > cutoff MUST be ignored at cutoff=30
    shift_df = pd.DataFrame(
        {
            "scenario_id": ["TEST"] * 5,
            "event_step": [0, 6, 12, 24, 30],
            "available_step": [1, 7, 13, 25, 36],  # step 30 arrives late at 36!
            "wind_toward_deg": [250.0, 252.0, 248.0, 255.0, 65.0],
        }
    )
    res_before_arrival = detect_wind_shift_at_cutoff(shift_df, "TEST", cutoff_step=30)
    assert res_before_arrival["detected"] is False

    res_after_arrival = detect_wind_shift_at_cutoff(shift_df, "TEST", cutoff_step=36)
    assert res_after_arrival["detected"] is True
    assert res_after_arrival["step_detected"] == 30
    assert res_after_arrival["delta_deg"] > 45.0

    # 3. API payload includes causal wind_shift & UI assets include alert banner
    r_cal18 = client.get("/api/blackout/checkpoint?scenario=CAL01&cutoff=18")
    assert r_cal18.status_code == 200
    assert r_cal18.json()["wind_shift"]["detected"] is False

    r_b42 = client.get("/api/blackout/checkpoint?scenario=BLIND01&cutoff=42")
    assert r_b42.status_code == 200
    ws_b42 = r_b42.json()["wind_shift"]
    assert ws_b42["detected"] is True
    assert ws_b42["delta_deg"] > 45.0
    assert ws_b42["step_detected"] == 27

    assert "bo-wind-shift-banner" in client.get("/").text
    assert "Wind shift detected:" in client.get("/static/app.js").text
    assert ".wind-shift-banner" in client.get("/static/style.css").text
