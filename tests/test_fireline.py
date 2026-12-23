"""Automated test suite for Fireline backend API, simulation physics, strategy ordering, and ML pipeline."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.preprocessing import run_preprocessing
from backend.risk_model import train_risk_model
from backend.sim import run_benchmark, run_simulation
from backend.terrain import clear_terrain_cache, get_terrain


client = TestClient(app)


def test_static_and_index_routes():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "FIRELINE" in resp.text
    assert "/static/vendor/leaflet/leaflet.js" in resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200

    css_resp = client.get("/static/style.css")
    assert css_resp.status_code == 200

    leaflet_resp = client.get("/static/vendor/leaflet/leaflet.js")
    assert leaflet_resp.status_code == 200


def test_api_grid_shape_and_bounds():
    resp = client.get("/api/grid?seed=42&dryness=50")
    assert resp.status_code == 200
    data = resp.json()
    assert data["n"] == config.N == 64
    assert data["cell_m"] == 100
    assert data["step_min"] == 10
    assert data["base"] == [32, 60]
    assert len(data["bounds"]) == 4
    expected_len = 64 * 64
    for key in ("veg", "elev", "moist", "risk"):
        assert len(data[key]) == expected_len


def test_api_simulate_and_wind_shift():
    payload = {
        "ignition": [24, 24],
        "wind_deg": 45,
        "wind_speed": 22,
        "wind_shift": True,
        "dryness": 60,
        "units": 4,
        "strategy": "smart",
        "seed": 42,
        "fire_seed": 101,
    }
    resp = client.post("/api/simulate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["frames"]) >= 2
    assert "commander" in data
    assert "briefing" in data["commander"]

    # Check wind shift at step 18 if simulation runs at least 18 steps
    if len(data["frames"]) > 18:
        assert data["frames"][17]["wind_deg"] == 45.0
        assert data["frames"][18]["wind_deg"] == 135.0


def test_deterministic_seeded_simulation():
    res1 = run_simulation(ignition=(25, 25), strategy="smart", seed=42, fire_seed=101)
    res2 = run_simulation(ignition=(25, 25), strategy="smart", seed=42, fire_seed=101)
    assert res1["final_metrics"] == res2["final_metrics"]
    assert res1["decision_log"] == res2["decision_log"]


def test_strategy_ordering_12_scenarios_default():
    """Verify smart <= nearest < random <= none in mean burned area over 12 scenarios."""
    bench = run_benchmark(
        wind_deg=45.0,
        wind_speed=20.0,
        wind_shift=False,
        dryness=50,
        units=4,
        seed=42,
        fire_seed=101,
        num_scenarios=12,
    )
    by_strat = {row["strategy"]: row for row in bench["results"]}
    smart_ha = by_strat["smart"]["mean_burned_ha"]
    nearest_ha = by_strat["nearest"]["mean_burned_ha"]
    random_ha = by_strat["random"]["mean_burned_ha"]
    none_ha = by_strat["none"]["mean_burned_ha"]

    assert smart_ha <= nearest_ha, f"Expected smart ({smart_ha}) <= nearest ({nearest_ha})"
    assert nearest_ha < random_ha, f"Expected nearest ({nearest_ha}) < random ({random_ha})"
    assert random_ha <= none_ha, f"Expected random ({random_ha}) <= none ({none_ha})"


def test_api_benchmark_endpoint():
    resp = client.post("/api/benchmark", json={"units": 4, "dryness": 50})
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenarios"] == 12
    assert len(data["results"]) == 4
    assert "AI cut burned area" in data["summary"]


def test_preprocessing_and_ml_pipeline_in_temp_dir(monkeypatch, tmp_path):
    """Verify preprocessing + ML pipeline writes valid terrain.npz & risk.npy without polluting repo."""
    from backend import paths as bpaths

    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(bpaths, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(bpaths, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(bpaths, "TILES_DIR", tmp_path / "tiles")
    monkeypatch.setattr(bpaths, "TERRAIN_NPZ_PATH", proc_dir / "terrain.npz")
    monkeypatch.setattr(bpaths, "RISK_NPY_PATH", proc_dir / "risk.npy")
    monkeypatch.setattr(bpaths, "QUALITY_REPORT_PATH", proc_dir / "data_quality_report.json")
    monkeypatch.setattr(bpaths, "MODEL_METRICS_PATH", proc_dir / "risk_model_metrics.json")

    qa = run_preprocessing(raw_dir=raw_dir, generate_demo_if_empty=True, seed=42)
    assert qa["after"]["missing_total"] == 0
    assert qa["after"]["duplicate_rows"] == 0
    assert (proc_dir / "terrain.npz").is_file()

    metrics = train_risk_model(seed=42)
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert (proc_dir / "risk.npy").is_file()

    clear_terrain_cache()
    t = get_terrain(seed=42, dryness=50)
    assert t.real_data is True
    assert t.real_risk is True
    clear_terrain_cache()


def test_no_hardcoded_secret_pattern_in_repo():
    """Ensure no hardcoded Adaption secret token prefix exists anywhere in the repo."""
    repo_root = Path(__file__).resolve().parent.parent
    skip_dirs = {".venv", "__pycache__", ".pytest_cache", "dist", "build", "wheels"}
    skip_names = {".env"}
    forbidden_prefix = "pt_" + "live_"
    offenders = []
    for p in repo_root.rglob("*"):
        if any(part in skip_dirs for part in p.parts) or not p.is_file():
            continue
        if p.name in skip_names:
            continue
        if p.suffix.lower() in {".png", ".jpg", ".npz", ".npy", ".pyc", ".exe", ".zip"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if forbidden_prefix in text:
            offenders.append(str(p))
    assert offenders == [], f"Forbidden secret pattern found in: {offenders}"


def test_adaption_layer_offline_and_error_handling(monkeypatch, tmp_path):
    """Verify Adaption integration works offline with no key and records sanitized errors."""
    from backend import adaption_layer, paths as bpaths

    monkeypatch.setattr(bpaths, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(bpaths, "ADAPTION_LOG_PATH", tmp_path / "adaption_evidence.json")
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    monkeypatch.delenv("ADAPTION_MODEL", raising=False)

    sim_res = run_simulation(ignition=(24, 24), strategy="smart", seed=42, fire_seed=101)
    brief = adaption_layer.generate_commander_briefing(
        sim_res, wind_deg=45.0, wind_speed=20.0, wind_shift=False, strategy="smart"
    )
    assert brief["mode"] == "local_fallback"
    assert brief["source_label"] == "Local Fallback"
    assert "Status:" in brief["briefing"]

    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("x,y\n1,2\n", encoding="utf-8")
    ev = adaption_layer.curate_wildfire_dataset_with_adaption(csv_file)
    assert ev["key_configured"] is False
    assert ev["online_mode"] is False
    assert (tmp_path / "adaption_evidence.json").is_file()

    # Verify error sanitization never leaks the key
    fake_secret = "secret_token_should_not_leak_12345"
    monkeypatch.setenv("ADAPTION_API_KEY", fake_secret)
    err = adaption_layer._sanitize_error(RuntimeError(f"Auth failed for {fake_secret}"), fake_secret)
    assert err["error_type"] == "RuntimeError"
    assert fake_secret not in err["error_message"]
    assert "[REDACTED]" in err["error_message"]


def test_adaption_curate_and_commander_with_mocked_client(monkeypatch, tmp_path):
    """Verify Adaption curation flow (estimate -> allow_run -> wait -> evaluate) and commander with mocked SDK."""
    import json
    from types import SimpleNamespace
    from backend import adaption_layer, paths as bpaths

    monkeypatch.setattr(bpaths, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(bpaths, "ADAPTION_LOG_PATH", tmp_path / "adaption_evidence.json")
    monkeypatch.setenv("ADAPTION_API_KEY", "fake_unit_test_key_xyz")

    calls = {"upload": [], "run": [], "wait": [], "eval": [], "responses": []}

    class FakeQuality:
        def model_dump(self):
            return {
                "grade_before": "C",
                "grade_after": "A",
                "score_before": 6.2,
                "score_after": 9.1,
                "percentile_after": 92.0,
                "improvement_percent": 46.8,
            }

    class FakeEvalResp:
        dataset_id = "ds_out_1"
        status = "succeeded"
        quality = FakeQuality()

        def model_dump(self):
            return {
                "dataset_id": self.dataset_id,
                "status": self.status,
                "quality": self.quality.model_dump(),
            }

    class FakeDatasets:
        def upload_file(self, path, **kwargs):
            calls["upload"].append((path, kwargs))
            return SimpleNamespace(dataset_id="ds_raw_1")

        def run(self, dataset_id, **kwargs):
            calls["run"].append((dataset_id, kwargs))
            if kwargs.get("estimate"):
                return SimpleNamespace(
                    dataset_id=None,
                    estimate=True,
                    estimated_credits_consumed=2.5,
                    estimated_minutes=1.0,
                    multimodal_pricing_applied=False,
                    credit_multiplier=None,
                )
            return SimpleNamespace(dataset_id="ds_out_1", estimate=False)

        def wait_for_completion(self, dataset_id, **kwargs):
            calls["wait"].append((dataset_id, kwargs))
            return SimpleNamespace(dataset_id=dataset_id, status="succeeded")

        def get_evaluation(self, dataset_id, **kwargs):
            calls["eval"].append((dataset_id, kwargs))
            return FakeEvalResp()

    class FakeResponses:
        def create(self, **kwargs):
            calls["responses"].append(kwargs)
            return SimpleNamespace(output_text="Fire contained along NE flank by AI units.")

    fake_client = SimpleNamespace(datasets=FakeDatasets(), responses=FakeResponses())
    monkeypatch.setattr(adaption_layer, "_get_adaption_client", lambda timeout=10.0: (fake_client, None))

    # Include both CAL01 and BLIND01 rows to prove BLIND rows are stripped before text export
    csv_file = tmp_path / "blackout_cal.csv"
    csv_file.write_text(
        "scenario_id,cutoff_step,cell_id,source_id,thermal_value,burning_now,affected_now,conflict\n"
        "CAL01,18,C2015,DRONE_A,0.85,1,1,True\n"
        "BLIND01,18,C2015,DRONE_A,0.99,1,1,False\n",
        encoding="utf-8",
    )

    # 1. Estimate-only run (allow_run=False)
    ev_est = adaption_layer.curate_wildfire_dataset_with_adaption(csv_file, allow_run=False)
    assert ev_est["text_rows"] == 1
    jsonl_text = Path(ev_est["text_dataset_path"]).read_text(encoding="utf-8")
    assert "CAL01" in jsonl_text
    assert "BLIND01" not in jsonl_text
    assert calls["upload"][0][1]["processing_mode"] == "raw"
    assert calls["upload"][0][1]["column_mapping"] == {"prompt": "prompt", "completion": "completion"}
    assert len(calls["run"]) == 1
    assert calls["run"][0][1]["estimate"] is True
    assert calls["run"][0][1]["column_mapping"] == {"prompt": "prompt", "completion": "completion"}
    assert ev_est["estimate"]["estimated_credits_consumed"] == 2.5
    assert calls["wait"] == []
    assert calls["eval"] == []

    # 2. Real run (allow_run=True)
    calls["run"].clear()
    ev_real = adaption_layer.curate_wildfire_dataset_with_adaption(csv_file, allow_run=True)
    assert len(calls["run"]) == 2
    assert calls["run"][0][1]["estimate"] is True
    assert calls["run"][1][1]["estimate"] is False
    assert calls["wait"][0][0] == "ds_out_1"
    assert calls["wait"][0][1]["timeout"] == 120.0
    assert calls["eval"][0][0] == "ds_out_1"
    assert ev_real["completion_status"] == "succeeded"
    assert ev_real["quality_scores"]["grade_before"] == "C"
    assert ev_real["quality_scores"]["grade_after"] == "A"
    assert ev_real["quality_scores"]["improvement_percent"] == 46.8

    saved = json.loads((tmp_path / "adaption_evidence.json").read_text(encoding="utf-8"))
    assert saved["quality_scores"]["score_after"] == 9.1

    # 3. Commander briefing uses Adaption model when configured, falls back on error
    monkeypatch.setenv("ADAPTION_MODEL", "ft-fireline-cmd")
    sim_res = run_simulation(ignition=(24, 24), strategy="smart", seed=42, fire_seed=101)
    brief_ok = adaption_layer.generate_commander_briefing(
        sim_res, wind_deg=45.0, wind_speed=20.0, wind_shift=False, strategy="smart"
    )
    assert brief_ok["mode"] == "adaption_model"
    assert "Adaption Model" in brief_ok["source_label"]
    assert "NE flank" in brief_ok["briefing"]

    def failing_create(**kwargs):
        raise TimeoutError("SDK timed out with key fake_unit_test_key_xyz")

    fake_client.responses.create = failing_create
    brief_err = adaption_layer.generate_commander_briefing(
        sim_res, wind_deg=45.0, wind_speed=20.0, wind_shift=False, strategy="smart"
    )
    assert brief_err["mode"] == "local_fallback"
    assert brief_err["error"]["error_type"] == "TimeoutError"
    assert "fake_unit_test_key_xyz" not in brief_err["error"]["error_message"]
    assert "[REDACTED]" in brief_err["error"]["error_message"]


def test_security_cors_validation_and_safe_errors(monkeypatch):
    """Verify strict CORS, Pydantic 422 range validation, no secret/traceback leaks, and run_app defaults."""
    import uvicorn
    import run_app
    from backend import main as bmain

    # 1. CORS restricted to 127.0.0.1:8000 and localhost:8000
    r_ok1 = client.get("/api/grid", headers={"Origin": "http://127.0.0.1:8000"})
    assert r_ok1.status_code == 200
    assert r_ok1.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

    r_ok2 = client.get("/api/grid", headers={"Origin": "http://localhost:8000"})
    assert r_ok2.status_code == 200
    assert r_ok2.headers.get("access-control-allow-origin") == "http://localhost:8000"

    r_bad_origin = client.get("/api/grid", headers={"Origin": "https://evil.example.com"})
    assert r_bad_origin.headers.get("access-control-allow-origin") is None

    # 2. Pydantic 422 validation on /api/simulate, /api/grid, and /api/blackout/checkpoint
    invalid_sim_payloads = [
        {"ignition": [-1, 20]},
        {"ignition": [64, 20]},
        {"ignition": [20, 64]},
        {"ignition": [20]},
        {"wind_deg": -5.0},
        {"wind_deg": 361.0},
        {"wind_speed": -1.0},
        {"wind_speed": 200.0},
        {"units": 0},
        {"units": 11},
        {"steps": 0},
        {"steps": 221},
        {"strategy": "invalid_strategy"},
    ]
    for bad in invalid_sim_payloads:
        resp = client.post("/api/simulate", json=bad)
        assert resp.status_code == 422, f"Expected 422 for {bad}, got {resp.status_code}"
        assert "Traceback" not in resp.text

    assert client.get("/api/grid?dryness=101").status_code == 422
    assert client.get("/api/blackout/checkpoint?scenario=EVIL&cutoff=18").status_code == 422
    assert client.get("/api/blackout/checkpoint?scenario=CAL01&cutoff=25").status_code == 422
    assert client.get("/api/blackout/checkpoint?scenario=CAL01&cutoff=999").status_code == 422

    # 3. Unhandled errors never expose stack traces, env vars, or API keys
    secret_marker = "SECRET_ENV_VALUE_SHOULD_NEVER_LEAK"
    monkeypatch.setenv("ADAPTION_API_KEY", secret_marker)

    def boom(**_kwargs):
        raise RuntimeError(f"Traceback internal failure with {secret_marker}")

    monkeypatch.setattr(bmain, "run_simulation", boom)
    non_raising_client = TestClient(app, raise_server_exceptions=False)
    err_resp = non_raising_client.post("/api/simulate", json={"ignition": [20, 20]})
    assert err_resp.status_code == 500
    assert err_resp.json() == {"error": "Internal server error."}
    assert secret_marker not in err_resp.text
    assert "Traceback" not in err_resp.text

    # 4. run_app.py defaults to host 127.0.0.1 and reload=False
    captured = {}

    def fake_uvicorn_run(app_arg, **kwargs):
        captured.update(kwargs)

    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setenv("FIRELINE_NO_BROWSER", "1")
    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)
    monkeypatch.setattr("sys.argv", ["run_app.py"])
    run_app.main()
    assert captured["host"] == "127.0.0.1"
    assert captured["reload"] is False

