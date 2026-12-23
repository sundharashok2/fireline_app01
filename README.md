# Fireline — Offline-Capable Wildfire Simulation & AI Dispatch

**OOTY HACKS 2026 · Mission 01 – The Fireline**

Fireline is a completely offline-capable wildfire simulation, predictive ML risk mapping, and multi-agent firefighting dispatch decision-support system built with Python, FastAPI, NumPy, scikit-learn, and Leaflet.

---

## 1. Quick Start

### Run directly with Python 3.11+
```bash
cd fireline_app
pip install -r requirements.txt

# Verify the test suite (offline)
python -m pytest -v

# Launch the web app + interactive dashboard (http://127.0.0.1:8000)
python run_app.py
# Or:
uvicorn backend.main:app --reload
```

### One-click offline launch scripts
- **Windows:** `run.bat`
- **Linux / macOS:** `./run.sh`

If a local `wheels/` directory exists (created on an online PC via `make_wheels.bat`), `run.bat` / `run.sh` install all dependencies completely offline without internet access.

---

## 2. Architecture & Modules

- `backend/config.py`: 64×64 grid (`100 m` cells = `6.4 × 6.4 km`), `10 min` time steps, NW origin (`11.4400, 76.6700` near Ooty — override via `FIRELINE_ORIGIN_LAT` / `FIRELINE_ORIGIN_LON`), base station `(32, 60)`, `MAX_STEPS = 220`.
- `backend/paths.py`: Source & PyInstaller `--onefile` compatible paths (bundled `frontend/`, writable external `data/`).
- `backend/terrain.py`: Loads `data/processed/terrain.npz` (`elev`, `veg`, `moist`) and `data/processed/risk.npy` if present; otherwise generates deterministic multi-octave fractal value-noise terrain and heuristic risk, displaying a clear **Synthetic Data** badge in the UI.
- `backend/sim.py`: Fully vectorized NumPy 8-neighbor cellular-automaton fire spread with terrain slope, wind direction/speed (including optional `+90°` wind shift at 3 h / step 18), vegetation flammability & burnout durations, wetted firebreaks, and 4 unit dispatch strategies (`none`, `random`, `nearest`, `smart`).
- `backend/preprocessing.py`: Heterogeneous raw ingestion (CSV, TSV, JSON, GeoTIFF), deduplication, unit normalization (`ft -> m`, `mph -> km/h`, `% -> 0..1`), outlier clipping, imputation, 64×64 spatial & 10-min temporal alignment, feature engineering (`slope`, `aspect`, `dryness_index`, `fuel_load`, `dist_to_water`, `dist_to_road`, `wind_u`, `wind_v`), and before/after quality reporting.
- `backend/risk_model.py`: Spatial checkerboard block train/test split + `GradientBoostingClassifier` predicting ignition/vulnerability risk (`AUC`, precision/recall, Brier score, calibration curve, feature importance), outputting `data/processed/risk.npy`.
- `backend/adaption_layer.py`: Adaption AI integration for dataset curation/augmentation evidence (`data/processed/adaption_evidence.json`), dispatch SFT JSONL export (`/api/export-sft`), and the **Incident Commander** briefing box (degrades gracefully when offline).
- `frontend/`: Zero-CDN plain HTML/CSS/JS with locally bundled Leaflet (`frontend/vendor/leaflet/`), pixelated 512×512 canvas overlay, live unit markers, timeline scrubber, hover telemetry, 12-scenario benchmark table, and explainable AI dispatch log.

---

## 3. Plugging In Real Data & Reproducible ML Pipeline

Place raw CSV/JSON/GeoTIFF files in `data/raw/`, or run with `--demo` to test on a realistic messy sensor dataset:

```bash
python -m backend.run_pipeline --demo
```

This single command:
1. Runs `preprocessing.py` and writes `data/processed/terrain.npz` + `data/processed/data_quality_report.json`.
2. Runs Adaption dataset curation/audit (`adaption_layer.py`) and writes `data/processed/adaption_evidence.json`.
3. Trains the spatial ML model (`risk_model.py`) and writes `data/processed/risk.npy` + `data/processed/risk_model_metrics.json`.

Restart or call `GET /api/grid` and the UI automatically switches from **Synthetic Data** to **Real Data + ML Risk**.

---

## 4. Offline Map Tiles

Run once while connected to the internet to cache zoom levels `12–17` for the simulation area (+15% padding):

```bash
python scripts/download_tiles.py
# Or using the unified launcher / packaged exe:
python run_app.py download-tiles
```

Tiles are saved to `data/tiles/osm/<z>/<x>/<y>.png` and `data/tiles/sat/<z>/<x>/<y>.png` and served locally at `/tiles/...`. When `navigator.onLine` is `false`, the UI automatically defaults to the offline tile layer.

---

## 5. Packaging & Cloud Deployment

### Standalone Executable (PyInstaller)
- **Windows:** `build_exe.bat` -> `dist/Fireline.exe`
- **Linux / macOS:** `./build_exe.sh` -> `dist/Fireline`

Keep a `data/` folder next to the executable for cached tiles and processed datasets.

### Cloud / Online Mirror
- **Docker:** `docker build -t fireline . && docker run -p 8000:8000 fireline`
- **Render / Heroku:** Configured via `render.yaml` and `Procfile` (`uvicorn backend.main:app --host 0.0.0.0 --port $PORT`).

---

## 6. Methodology, Assumptions & Limitations

- **Fire Spread:** Probabilistic 8-neighbor cellular automaton weighted by vegetation flammability `[0, 0.9, 1.0, 1.1]`, moisture `(1 - 0.85 * moist)`, exponential wind alignment `exp(0.045 * wind_speed * cos(angle))`, terrain slope `exp(clip(slope * 2.2, -1, 1.5))`, diagonal attenuation `0.72`, and wetted firebreak attenuation `0.12`. Spread probabilities are evaluated with per-`(fire_seed, step)` RNG draws so all strategies face identical stochastic fire behavior.
- **Firefighting Units:** Units move up to 3 cells/step (avoiding water/rock and burning cells), suppress up to 6 burning cells in their 3×3 neighborhood, wet a 5×5 firebreak for 8 steps, and enter a 4-step cooldown.
- **Smart Dispatch:** Scores every burning cell's total spread threat (`sum(p / 0.12)`), maximizes `threat / (1 + distance / 3)`, and skips targets within 4 cells of already-assigned units to prevent pile-ups.
- **Assumptions & Limitations:** Assumes uniform 100 m cell properties, discrete 10-minute steps, instantaneous suppression within the 3×3 envelope, and simplified surface wind vectors without 3D canopy spotting or dynamic smoke-plume feedback.

---

## 7. THE BLACKOUT Bonus Mission (Partial Observability & Forecast Under Uncertainty)

### Reproducible Commands (Offline-Capable)
Run from `fireline_app/`:
```bash
# Clean & verify Blackout data -> writes data/processed/blackout_quality_report.json
python -m backend.blackout.run_all --step clean

# Calibrate ONLY on CAL01 -> writes data/processed/blackout_calibration_summary.json
python -m backend.blackout.run_all --step calibrate

# Run Leave-One-Checkpoint-Out evaluation -> results/blackout_eval.json + PNG plots
python -m backend.blackout.run_all --step evaluate

# Generate deterministic blind predictions -> outputs/BLIND01_predictions.csv & outputs/BLIND02_predictions.csv
python -m backend.blackout.run_all --step predict

# Run everything in one command (add --fast for 8-particle quick smoke tests; default 24 particles):
python -m backend.blackout.run_all --step all
```

### Data-Quality Findings (`data/processed/blackout_quality_report.json`)
- **Cell ID Mapping:** Verified `C{idx:04d} -> x = x_m // 100 = idx % 64` (East), `y = y_m // 100 = idx // 64` (North) across all 4,186 terrain rows (`C2015 = (31, 31)`).
- **`terrain.csv`:** 4,186 raw rows deduplicated to 4,096 unique cells (`90` duplicates removed); `186` elevation values converted from `ft` to `m`; `71` `fuel_density == -999` sentinels and `134` missing `fuel_moisture` values imputed via land-cover medians; `206` deduplicated `rock` cells marked `burnable = 0`.
- **`thermal_packets.csv`:** 60,533 raw packets (`32,755` fraction, `27,778` pct) normalized to `[0, 1]`; `1,354` duplicate `(scenario_id, source_id, cell_id, event_step)` rows removed; `1,977` NaN values, `2,102` `-999` sentinels, `364` negative artifacts (`-0.35`), and `702` >1 artifacts (`1.35`/`1.90`) detected/cleaned; packet latency `available_step - event_step` spans `0–12` steps (mean `2.59`).
- **`weather_packets.csv`:** 4,087 raw rows (`2,063` km/h, `2,024` m/s) standardized to `m/s`; `281` duplicate rows removed; `194` `wind_from_deg` values outside `[0, 360)` wrapped modulo 360 and converted via `wind_toward_deg = (wind_from_deg + 180) % 360`; `-999` sentinels (`58` wind_from, `54` wind_speed, `59` temp, `63` humidity) and physical outliers (`89` wind speed, `56` humidity >100) dropped without cross-cutoff leakage.

### Methodology & Submission Format Assumption
- **Zero-Leakage Cutoff Guard:** Every checkpoint `C in {18, 30, 42, 54, 66}` filters packets strictly with `available_step <= C` and `event_step <= C` before any model component sees data.
- **Reliability & Conflict Detection:** Per-source reliability, bias, and over-time drift (`<=36` vs `>36`) are calibrated strictly on `CAL01` recent (`<=3` step) overlap (`DRONE_A` weight `1.00`, `DRONE_B` `0.61`, `GROUND_A` `0.55`, `SAT_A` `0.52`; any flipped/negative-correlation source drops to `0.02`). Multi-source disagreements (`spread >= 0.35`) are logged and down-weighted; stale and late packets decay exponentially.
- **State Reconstruction & Horizon Forecast:** A logistic spread law calibrated on `core_reference/historical_transitions.csv` (`train AUC = 0.8327`) drives a 24-particle physics ensemble with causal `weather_packets` wind-shift tracking, fused in log-odds space without damping entropy suppression on freshly observed cells (`gain_burn = 2.0`), rolled forward `+3` (`+30 min`) and `+6` (`+60 min`) steps, and calibrated via leave-one-checkpoint-out Platt scaling on `CAL01`. Non-burnable (`rock`) cells are forced to `0.0`.
- **Submission Format Assumption:** Because the brief did not specify a single combined vs per-scenario file or whether already-affected cells are omitted, `predict_blind.py` writes one CSV per blind scenario (`outputs/BLIND01_predictions.csv`, `outputs/BLIND02_predictions.csv`) covering all 4,096 cells × 5 cutoffs (20,480 rows) with columns `scenario_id,cutoff_step,cell_id,p_burning_now,p_affected_now,p_new_30,p_new_60` (`p_new_*` bounded by `1 - p_affected_now` and `0.0` on `burnable == 0`).

### CAL01 Leave-One-Checkpoint-Out Evaluation (`results/blackout_eval.json`)
> **Generalization Notice:** Only one labelled calibration scenario (`CAL01`) exists; checkpoints belong to the same wildfire run and **generalization to `BLIND01` and `BLIND02` is untested**. Values below are from `results/blackout_eval.json` across `n = 20,480` cell-checkpoint predictions (`5` cutoffs × `4,096` cells, `24` particles).

| Method | `p_burning_now` AUC / Brier | `p_affected_now` AUC / Brier | `p_new_30` AUC / Brier | `p_new_60` AUC / Brier |
|---|---|---|---|---|
| **Full Model (`fireline_blackout`)** | **0.8487** / **0.05474** | **0.9821** / **0.04768** | **0.7821** / **0.03924** | **0.8155** / 0.06683 |
| Simulator-Only (`baseline_simulator_no_obs`) | 0.8466 / 0.05492 | 0.9819 / 0.04785 | 0.7779 / 0.03927 | 0.8152 / **0.06653** |
| Static-Weather (`ablation_static_weather`) | 0.6672 / 0.06248 | 0.9155 / 0.10347 | 0.6193 / 0.04112 | 0.6658 / 0.07264 |
| Naive Sensor Avg (`baseline_naive_sensor_avg`) | 0.5561 / 0.10667 | 0.7121 / 0.23377 | 0.5351 / 0.04623 | 0.5322 / 0.08967 |
| Persistence (`baseline_persistence`) | 0.5510 / 0.13301 | 0.7345 / 0.21185 | 0.5000 / 0.04380 | 0.5000 / 0.08267 |

### Key Findings (`results/blackout_eval.json`)
- **Weather & Wind-Shift Handling Is the Primary Driver:** Removing causal `weather_packets` updates (`ablation_static_weather`) drops `p_burning_now` AUC from **0.849** (`0.8487`) to **0.667** (`0.6672`), `p_affected_now` AUC from `0.9821` to `0.9155`, `p_new_30` AUC from `0.7821` to `0.6193`, and `p_new_60` AUC from `0.8155` to `0.6658`.
- **Sensor Fusion Adds a Small Overall Gain:** Across all cells, fusion nudges `p_burning_now` AUC from `0.8466` to `0.8487` and `p_new_30` AUC from `0.7779` to `0.7821` (small overall because only `3,264` of `20,480` cell-checkpoints have fresh `<=4`-step observations; on those fresh cells, `p_burning_now` improves from `0.8585` / Brier `0.06060` to `0.8696` / Brier `0.05947`).
- **Reliability Weighting Protects Against Corrupted Sensors:** On uncorrupted `CAL01`, reliability weighting and unweighted fusion essentially tie (`0.8487` / Brier `0.05474` vs `ablation_no_reliability` `0.8497` / Brier `0.05462`). Under the `flip_drone_a` corruption stress test, reliability calibration suppresses `DRONE_A` weight from `1.0000` -> **`0.0214`** and holds fresh-cell `p_burning_now` Brier at **`0.06037` (`0.0604`)** vs **`0.06421` (`0.0642`)** for naive unweighted fusion (and `0.19481` for naive sensor average).

### Containment Multi-Seed Benchmark (`25` runs/strategy = `5 CAL01 checkpoints × 5 seeds`)
- **Overall additional burned area (12-step horizon, `U1–U6`):** `smart_uncertainty` **`772.9 ha`** (`772.94 ± 272.34 ha`) vs `nearest` **`804.8 ha`** (`-4.0%`, `804.80 ± 284.51 ha`) vs `random` `878.4 ha` vs `none` **`936.7 ha`** (`-17.5%`, `936.70 ± 290.57 ha`).
- **Per-checkpoint mean additional burned area (`smart_uncertainty` vs `nearest`):** Best at all 5 checkpoints — step `18` (`549.4 ± 26.94` vs `573.5 ± 33.87 ha`), step `30` (`738.0 ± 31.83` vs `775.9 ± 32.69 ha`), step `42` (`1177.7 ± 22.75` vs `1231.1 ± 27.67 ha`), step `54` (`966.7 ± 18.18` vs `997.1 ± 13.65 ha`), and step `66` (`432.9 ± 7.49` vs `446.4 ± 7.51 ha`). The margin vs `nearest` at checkpoint `18` (`24.1 ha`) is smaller than the per-checkpoint seed standard deviation.

### Limitations
- **Single Labelled Scenario & Correlated LOOCV:** Only one labelled scenario (`CAL01`) exists; leave-one-checkpoint-out (`LOOCV`) evaluates correlated checkpoints from the same fire trajectory rather than independent fires.
- **Blind Generalization Untested:** No ground truth labels exist for `BLIND01` or `BLIND02`, so generalization to unseen blind scenarios and wind shifts is untested.
- **Overconfident High-Probability Tail (`p_new_30` / `p_new_60`):** Reliability bins show overconfidence in upper probabilities (`p_new_30`: `pred_mean 0.2231` vs `obs_frac 0.0286`; `p_new_60`: `0.4486` vs `0.0625` and `0.8736` vs `0.4783`).
- **Late Checkpoints Are Weaker:** Discrimination degrades at later checkpoints (`p_burning_now` / `p_new_30` / `p_new_60` AUC drops from `0.9804` / `0.9499` / `0.9546` at step `18` to `0.7671` / `0.6896` / `0.7209` at step `54` and `0.7876` / `0.7505` / `0.8009` at step `66`).
- **Heuristic Default Risk Layer (`FIRMS`):** When real pre-processed `data/processed/terrain.npz` and `risk.npy` files are not present, the base Fireline simulator uses synthetic terrain and a heuristic `risk` layer (flagged with a **Synthetic Data** badge in the UI).
- **Containment Horizon:** With 6 units (`U1–U6`) against large late-stage fronts (`>300` burning cells at step 42+), full suppression within the 12-step horizon does not occur.

---

## 8. Adaption AI Usage

Adaption AI is an optional **data-curation layer** (and optional Incident Commander briefing helper) configured via `ADAPTION_API_KEY` in `.env` (never committed or hardcoded). It **does not train, modify, or gate the Blackout forecaster or spread model** — core Fireline simulation, Blackout forecasting, and commander briefings run **100% offline** with deterministic local fallbacks.

### Commands
```bash
# Default mode: builds 500 CAL01 prompt/completion rows, uploads raw JSONL, runs estimate=True only (0 credits spent)
python scripts/adaption_evidence.py

# Optional real run (max_rows=100, timeout <=300 s, fetches quality evaluation)
python scripts/adaption_evidence.py --real --max-rows 100 --wait-timeout 180
```

### What the Evidence & Quality Run Show
- **Dataset (`data/processed/adaption_cal01.jsonl`):** `500` stratified `CAL01` cell-checkpoint `prompt`/`completion` rows (`100` per cutoff, `0` `BLIND` rows, verified `max_available_step <= cutoff_step`).
- **100-Row Quality Run (Adaption Quality Evaluation):** Improved dataset quality from **grade B (`8.6`) -> grade A (`9.2`)**, with **completion quality `+15.4%`** and **prompt quality `+0.2%`**.
- **Checkable Evidence Files (`adaption_evidence.json` & `data/processed/adaption_evidence.json`):** Records `dataset_id`, `row_count` (`500`), dry-run credit `estimate`, `run_status`, evaluation fields, `utc_timestamp`, per-checkpoint leakage audits, and redacted `errors` when offline, missing a key (`status="not_run"`), or timing out cleanly without failing the app.

---

## 9. Essential Commands Summary
```bash
python -m pytest -v                                 # Run full offline unit & API test suite (19 tests)
python run_app.py                                   # Start FastAPI server & open UI at http://127.0.0.1:8000
python -m backend.blackout.run_all --step predict   # Generate deterministic BLIND01/BLIND02 prediction CSVs
python scripts/adaption_evidence.py                 # Build CAL01 JSONL & run Adaption estimate-only audit
```

---

## 10. Security Notes
- **Local-Only Tool & No Auth by Design:** `run_app.py` binds to `127.0.0.1:8000` with `reload=False`, and FastAPI CORS restricts cross-origin requests strictly to `http://127.0.0.1:8000` and `http://localhost:8000`. There is no login or multi-user authentication because Fireline is designed as a single-user local decision-support workstation.
- **Secrets Only in `.env`:** Optional `ADAPTION_API_KEY` and `ADAPTION_MODEL` settings are loaded strictly from environment variables or a gitignored `.env` file via `python-dotenv`, never committed to code and automatically redacted from errors and API responses.
- **Input Validation & Safe Error Responses:** All simulation and Blackout API parameters (grid coordinates `0–63`, wind speed `0–120` km/h, wind direction `0–360°`, unit counts `1–10`, step limits `1–220`, and allowed Blackout scenarios/checkpoints) are enforced via Pydantic validation returning HTTP `422` on invalid input. Unhandled exceptions return generic JSON error messages without stack traces, environment variables, or API keys.
