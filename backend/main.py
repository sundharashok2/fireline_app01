"""FastAPI application serving the Fireline simulation API, cached tiles, and frontend."""

from __future__ import annotations

import json
from typing import List, Optional
from fastapi import Body, FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, paths
from .adaption_layer import (
    curate_blackout_cal01_with_adaption,
    export_dispatch_training_jsonl,
    fine_tune_dispatch_model_with_adaption,
    generate_commander_briefing,
)
from .blackout.service import _get_bundle_and_model, get_blackout_checkpoint_payload
from .sim import run_benchmark, run_simulation
from .terrain import get_terrain

paths.ensure_data_dirs()

app = FastAPI(title="Fireline — Wildfire Simulation & Dispatch", version="1.0.0")


class SimulateRequest(BaseModel):
    ignition: List[int] = Field(default_factory=lambda: [20, 20], min_length=2, max_length=2)
    wind_deg: float = Field(default=45.0, ge=0.0, le=360.0)
    wind_speed: float = Field(default=20.0, ge=0.0, le=120.0)
    wind_shift: bool = False
    dryness: int = Field(default=50, ge=0, le=100)
    units: int = Field(default=4, ge=1, le=config.MAX_UNITS)
    strategy: str = Field(default="smart")
    seed: int = Field(default=42)
    fire_seed: int = Field(default=101)


class BenchmarkRequest(BaseModel):
    wind_deg: float = Field(default=45.0, ge=0.0, le=360.0)
    wind_speed: float = Field(default=20.0, ge=0.0, le=120.0)
    wind_shift: bool = False
    dryness: int = Field(default=50, ge=0, le=100)
    units: int = Field(default=4, ge=1, le=config.MAX_UNITS)
    seed: int = Field(default=42)
    fire_seed: int = Field(default=101)


@app.get("/api/grid")
def get_grid(
    seed: int = Query(default=42),
    dryness: int = Query(default=50, ge=0, le=100),
):
    """Return 64x64 grid metadata and flattened vegetation, elevation, moisture, and risk layers."""
    terrain = get_terrain(seed=seed, dryness=dryness)
    return {
        "n": config.N,
        "cell_m": config.CELL_M,
        "step_min": config.STEP_MIN,
        "max_steps": config.MAX_STEPS,
        "bounds": list(config.BOUNDS),
        "base": list(config.BASE),
        "real_data": terrain.real_data,
        "real_risk": terrain.real_risk,
        "veg": terrain.veg.ravel().tolist(),
        "elev": [round(float(v), 1) for v in terrain.elev.ravel()],
        "moist": [round(float(v), 3) for v in terrain.moist.ravel()],
        "risk": [round(float(v), 3) for v in terrain.risk.ravel()],
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    """Run full wildfire + multi-agent suppression simulation and return frames & AI dispatch log."""
    res = run_simulation(
        ignition=(req.ignition[0], req.ignition[1]),
        wind_deg=req.wind_deg,
        wind_speed=req.wind_speed,
        wind_shift=req.wind_shift,
        dryness=req.dryness,
        units=req.units,
        strategy=req.strategy,
        seed=req.seed,
        fire_seed=req.fire_seed,
        include_frames=True,
    )
    res["commander"] = generate_commander_briefing(
        res,
        wind_deg=req.wind_deg,
        wind_speed=req.wind_speed,
        wind_shift=req.wind_shift,
        strategy=res["strategy"],
    )
    return res


@app.post("/api/benchmark")
def benchmark(req: Optional[BenchmarkRequest] = Body(default=None)):
    """Run 12 random ignition points x 4 strategies under identical weather/terrain conditions."""
    cfg = req or BenchmarkRequest()
    return run_benchmark(
        wind_deg=cfg.wind_deg,
        wind_speed=cfg.wind_speed,
        wind_shift=cfg.wind_shift,
        dryness=cfg.dryness,
        units=cfg.units,
        seed=cfg.seed,
        fire_seed=cfg.fire_seed,
        num_scenarios=12,
    )


@app.post("/api/export-sft")
def export_sft(req: SimulateRequest, submit_fine_tune: bool = Query(default=False)):
    """Export dispatch decision log to JSONL dataset for Adaption fine-tuning."""
    res = run_simulation(
        ignition=(req.ignition[0], req.ignition[1]),
        wind_deg=req.wind_deg,
        wind_speed=req.wind_speed,
        wind_shift=req.wind_shift,
        dryness=req.dryness,
        units=req.units,
        strategy=req.strategy,
        seed=req.seed,
        fire_seed=req.fire_seed,
        include_frames=False,
    )
    out_path = export_dispatch_training_jsonl(res)
    payload = {
        "exported_path": str(out_path),
        "examples": len(res.get("decision_log", [])) or 1,
    }
    if submit_fine_tune:
        payload["fine_tune"] = fine_tune_dispatch_model_with_adaption(out_path)
    return payload


@app.get("/api/pipeline-status")
def pipeline_status():
    """Return latest preprocessing quality report, ML metrics, and Adaption evidence if present."""
    def _read_json(p):
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    return {
        "quality_report": _read_json(paths.QUALITY_REPORT_PATH),
        "model_metrics": _read_json(paths.MODEL_METRICS_PATH),
        "adaption_evidence": _read_json(paths.ADAPTION_LOG_PATH),
    }


@app.get("/api/blackout/checkpoint")
def blackout_checkpoint(
    scenario: str = Query(default="CAL01"),
    cutoff: int = Query(default=18),
):
    """Return reconstructed Blackout probabilities, coverage, reliability, conflicts, and containment plan."""
    try:
        return get_blackout_checkpoint_payload(scenario=scenario, cutoff=cutoff)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


@app.post("/api/blackout/adaption-curate")
def blackout_adaption_curate(allow_run: bool = Query(default=False)):
    """Build CAL01-only sensor-conflict/reliability prompt-completion dataset and optionally run on Adaption."""
    ctx = _get_bundle_and_model()
    bundle = ctx["bundle"]
    rel = ctx["cal_model"]["reliability_profile"]
    return curate_blackout_cal01_with_adaption(
        thermal_df=bundle["thermal"],
        cal_truth=bundle["cal_truth"],
        reliability_profile=rel,
        quality_report=bundle["quality_report"],
        allow_run=allow_run,
    )


@app.get("/")
def serve_index():
    """Serve the Fireline SPA entrypoint."""
    index_path = paths.FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        return JSONResponse({"error": "Frontend index.html not found"}, status_code=404)
    return FileResponse(index_path)


@app.get("/tiles/sat/{z}/{x}/{y}.jpg")
def serve_offline_sat_tile(z: int, x: int, y: int):
    """Serve cached offline Esri World Imagery JPEG tile."""
    tile_path = paths.TILES_DIR / "sat" / str(z) / str(x) / f"{y}.jpg"
    if not tile_path.is_file():
        return JSONResponse({"error": "Satellite tile not found"}, status_code=404)
    return FileResponse(tile_path, media_type="image/jpeg")


if paths.FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(paths.FRONTEND_DIR)), name="static")

app.mount("/tiles", StaticFiles(directory=str(paths.TILES_DIR)), name="tiles")
