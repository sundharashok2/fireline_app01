# Fireline: Wildfire Simulation, Containment AI and Blackout Intelligence

**OOTY HACKS 2026 · Team HackHere**

Fireline is an offline-first wildfire spread simulator, multi-agent containment dispatcher, and probabilistic partial-observability intelligence workbench that runs on any standard laptop with no database or internet connection required. It combines a vectorized 64×64 cellular-automaton fire physics engine (Mission 01: *The Fireline*) with causal sensor fusion, reliability calibration, and forecast-guided suppression planning under degraded telemetry (Bonus Mission: *THE BLACKOUT*).

---

## Screenshots

### Desktop (`1366×768`) — Standard Sim & Blackout Mode
| Standard Sim | Blackout Mode |
|---|---|
| ![Standard Sim Desktop](docs/screens/responsive_1366x768_standard.png) | ![Blackout Mode Desktop](docs/screens/responsive_1366x768_blackout.png) |

### Tablet (`768×1024`) & Mobile (`360×640`) Responsive Views
| Tablet (`768×1024`) Standard | Tablet (`768×1024`) Blackout | Mobile (`360×640`) Standard | Mobile (`360×640`) Blackout |
|---|---|---|---|
| ![Standard Sim Tablet](docs/screens/responsive_768x1024_standard.png) | ![Blackout Mode Tablet](docs/screens/responsive_768x1024_blackout.png) | ![Standard Sim Mobile](docs/screens/responsive_360x640_standard.png) | ![Blackout Mode Mobile](docs/screens/responsive_360x640_blackout.png) |

---

## What it does

- **Mission 01 — The Fireline:**
  - `64×64` cell grid (`100 m` per cell = `6.4 × 6.4 km`), `10 min` discrete time steps (`MAX_STEPS = 220`), locally bundled Leaflet UI + 512×512 canvas overlay.
  - Probabilistic 8-neighbor fire spread driven by wind speed/direction (with optional `+90°` wind shift at `3 h` / step `18`), terrain slope, vegetation flammability (`Water/Rock`, `Grass`, `Shrub`, `Forest`), burnout duration, and wetted firebreaks.
  - Up to `10` autonomous firefighting units dispatching from `BASE (32,60)` with `none`, `random`, `nearest`, and `smart` (anti-pileup threat/distance) strategies, plus a 12-scenario deterministic benchmark (`POST /api/benchmark`).
- **Bonus Mission — THE BLACKOUT:**
  - **Cleaning & Schema Audit (`ingest.py`):** Normalizes mixed `%`/`fraction` thermal values, converts `ft -> m` elevation and `km/h -> m/s` wind speeds, wraps out-of-range wind angles modulo `360°`, imputes `-999` sentinels, deduplicates packets, and flags non-burnable `rock` cells.
  - **Zero-Leakage Cutoff Guard:** Strictly enforces `available_step <= cutoff_step` and `event_step <= cutoff_step` before any model component inspects thermal or weather packets.
  - **Reliability & Conflict Handling (`reliability.py`):** Calibrates per-source reliability (`DRONE_A`, `DRONE_B`, `GROUND_A`, `SAT_A`), bias, early/late accuracy, and latency decay solely on `CAL01`; detects and down-weights multi-source disagreements.
  - **Physics Ensemble + Bayesian Fusion (`state_estimator.py`, `forecaster.py`):** Fits a logistic spread law on `historical_transitions.csv`, runs a 24-particle stochastic CA ensemble with causal `weather_packets` wind updates, fuses sensor log-odds, rolls forward `+30 min` (`+3` steps) and `+60 min` (`+6` steps), and applies leave-one-checkpoint-out Platt calibration on `CAL01`.
  - **Uncertainty-Aware Containment (`containment.py`):** Plans dispatch for `U1–U6` from `resources.csv` using forecast probabilities with entropy down-weighting and anti-pileup spacing.
  - **Causal Wind-Shift Alert & Demo Tour (`service.py`, `app.js`):** Detects `>45°` causal wind-direction shifts (`available_step <= cutoff_step`), displays an inline SVG old-vs-new compass arrow banner in Blackout Mode, and includes an interactive **Demo tour** stepping `CAL01` (`18 -> 30 -> 42 -> 54 -> 66`) -> `BLIND01` (`42`) with Stop and Skip controls.

---

## Quick start (offline)

### Windows (PowerShell / Command Prompt)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_app.py
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run_app.py
```

Open **http://127.0.0.1:8000** in your browser. Leaflet (`frontend/vendor/leaflet/`) and `1,163` Esri World Imagery JPEG tiles (`data/tiles/sat/`, zoom `12–17`, `16.56 MB`) are bundled locally so the entire simulation, map, and Blackout dashboard work with no internet connection.

### One-click scripts, PyInstaller & Docker
- **One-click offline launchers:** `run.bat` (Windows) and `./run.sh` (Linux/macOS); use `make_wheels.bat` on an online machine to pre-populate `wheels/` for air-gapped installs.
- **Standalone executable:** `build_exe.bat` / `./build_exe.sh` packages `dist/Fireline.exe` (`--onefile`, keeping `data/` external).
- **Docker:** `docker build -t fireline . && docker run -p 8000:8000 fireline` (also includes `render.yaml` and `Procfile`).

---

## Blackout results (CAL01, leave-one-checkpoint-out)

All evaluation metrics below come directly from [results/blackout_eval.json](results/blackout_eval.json) (`n = 20,480` cell-checkpoint predictions across `CAL01` cutoffs `18, 30, 42, 54, 66`; `24` particles; `seed = 2026`). Bootstrap `95%` CIs (`n_boot = 250`) are shown for the full model.

| Method | `p_burning_now` AUC / Brier | `p_affected_now` AUC / Brier | `p_new_30` AUC / Brier | `p_new_60` AUC / Brier |
|---|---|---|---|---|
| **Full model (`fireline_blackout`)** | **0.8487** / **0.05474** | **0.9821** / **0.04768** | **0.7821** / **0.03924** | **0.8155** / 0.06683 |
| Simulator-only (`baseline_simulator_no_obs`) | 0.8466 / 0.05492 | 0.9819 / 0.04785 | 0.7779 / 0.03927 | 0.8152 / **0.06653** |
| Ablation: No reliability (`ablation_no_reliability`) | 0.8497 / 0.05462 | 0.9823 / 0.04742 | 0.7764 / 0.03931 | 0.8138 / 0.06694 |
| Ablation: No latency (`ablation_no_latency`) | 0.8495 / 0.05464 | 0.9819 / 0.04811 | 0.7813 / 0.03927 | 0.8171 / 0.06667 |
| Ablation: Static weather (`ablation_static_weather`) | 0.6672 / 0.06248 | 0.9155 / 0.10347 | 0.6193 / 0.04112 | 0.6658 / 0.07264 |
| Naive sensor average (`baseline_naive_sensor_avg`) | 0.5561 / 0.10667 | 0.7121 / 0.23377 | 0.5351 / 0.04623 | 0.5322 / 0.08967 |
| Persistence (`baseline_persistence`) | 0.551 / 0.13301 | 0.7345 / 0.21185 | 0.5 / 0.0438 | 0.5 / 0.08267 |

**Full model 95% bootstrap CIs (`results/blackout_eval.json`):**
- `p_burning_now`: AUC `[0.8358, 0.8587]`, Brier `[0.0528, 0.05694]`, Log Loss `0.1898 [0.18341, 0.19793]`
- `p_affected_now`: AUC `[0.9806, 0.9836]`, Brier `[0.04575, 0.04949]`, Log Loss `0.16697 [0.16092, 0.17277]`
- `p_new_30`: AUC `[0.7657, 0.7983]`, Brier `[0.03729, 0.0415]`, Log Loss `0.15151 [0.14389, 0.15898]`
- `p_new_60`: AUC `[0.8047, 0.826]`, Brier `[0.06438, 0.06934]`, Log Loss `0.2263 [0.21889, 0.23379]`

### Key findings
1. **Wind-shift aware weather handling is the main driver:** Dropping causal `weather_packets` (`ablation_static_weather`) reduces `p_burning_now` AUC from `0.8487` (`~0.849`) to `0.6672` (`~0.667`), and drops `p_affected_now` (`0.9821 -> 0.9155`), `p_new_30` (`0.7821 -> 0.6193`), and `p_new_60` (`0.8155 -> 0.6658`).
2. **Sensor fusion adds a small gain over the physics prior; value is robustness:** Overall LOOCV metrics are very close to `baseline_simulator_no_obs` (`p_burning_now` AUC `0.8487` vs `0.8466`; `p_new_30` `0.7821` vs `0.7779`), with gains concentrated on cells with fresh observations (`n = 3,264`: `p_burning_now` AUC `0.8696` vs `0.8585`, Brier `0.05947` vs `0.0606`).
3. **Reliability weighting matches naive fusion on clean data, but wins when a source is corrupted:** On clean `CAL01`, weighted vs unweighted fusion essentially tie (`0.8487` / `0.05474` vs `ablation_no_reliability` `0.8497` / `0.05462`). Under the `flip_drone_a` stress test (inverted `DRONE_A`), reliability calibration cuts `DRONE_A` weight from `1.0` -> `0.0214` (`~0.02`) and holds fresh-cell `p_burning_now` Brier at `0.06037` (`~0.0604`) vs `0.06421` (`~0.0642`) for unweighted fusion (and `0.19481` for naive sensor average).
4. **Containment (`25` runs per strategy = `5 CAL01 checkpoints × 5 seeds`, additional ha burned):**
   - Overall mean additional burned area: `smart_uncertainty` **`772.94 ha`** (`772.9 ha`, std `272.34`) vs `nearest` **`804.8 ha`** (`-3.96%`, std `284.51`), `random` `878.4 ha`, and `none` **`936.7 ha`** (`-17.48%`, std `290.57`).
   - `smart_uncertainty` achieves the lowest mean additional burned area at all 5 checkpoints (`18`: `549.4` vs `573.5`; `30`: `738.0` vs `775.9`; `42`: `1177.7` vs `1231.1`; `54`: `966.7` vs `997.1`; `66`: `432.9` vs `446.4` ha), though the margin vs `nearest` at checkpoint `18` (`24.1 ha`) is smaller than the seed standard deviation (`26.94` / `33.87 ha`).
5. **Isotonic calibration experiment (not adopted):** Isotonic regression inside each LOOCV fold improved `p_new_60` (`Brier 0.06683 -> 0.06606`, `Log Loss 0.2263 -> 0.22436`) but worsened `p_new_30` (`Brier 0.03924 -> 0.03930`, `Log Loss 0.15151 -> 0.15202`), so Platt calibration was retained.

### Blind predictions
Deterministic predictions for `BLIND01` and `BLIND02` are saved in `outputs/BLIND01_predictions.csv` and `outputs/BLIND02_predictions.csv` (`20,480` rows each across cutoffs `18, 30, 42, 54, 66` and all `4,096` cells; columns `scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_new_30, p_new_60`).

```bash
python -m backend.blackout.run_all --step predict
# Additional Blackout pipeline commands:
python -m backend.blackout.run_all --step clean
python -m backend.blackout.run_all --step calibrate
python -m backend.blackout.run_all --step evaluate
python -m backend.blackout.run_all --step all
```

---

## Adaption AI

Fireline includes an optional Adaption AI dataset-curation and commander-briefing layer ([backend/adaption_layer.py](backend/adaption_layer.py), [scripts/adaption_evidence.py](scripts/adaption_evidence.py)). Keys are read solely from `ADAPTION_API_KEY` in a gitignored `.env` file (see [.env.example](.env.example)), never hardcoded in code.

- **Dataset & 100-row run:** `scripts/adaption_evidence.py` exports a `500`-row `CAL01` prompt/completion dataset to `data/processed/adaption_cal01.jsonl` (zero `BLIND` rows; verified `max_available_step <= cutoff_step`). In the `100`-row Adaption curation run ([results/adaption_evaluation.json](results/adaption_evaluation.json), `dataset_id: 65b7f0ae-38e7-4982-844f-284c321e50f1`, linked from upload `2dbee51b-aaff-4c40-a253-54f153396c52` in [adaption_evidence.json](adaption_evidence.json)), dataset quality improved from **grade B (`8.6`) -> grade A (`9.2`)**, **percentile `19.2 -> 57.7`**, **completion quality `+15.4%`** (`8.17 -> 9.43`), and **prompt quality `+0.2%`** (`8.99 -> 9.01`).
- **Role in architecture:** Adaption AI is strictly an optional data-curation layer; it **does not train or modify** the physics spread model or Blackout forecaster. Core simulation, Blackout forecasting, and commander briefings run **100% offline** with a deterministic template fallback (`Local Fallback` badge in the UI).

```bash
# Default estimate-only audit (uploads 500 CAL01 rows, estimate=True, 0 credits spent)
python scripts/adaption_evidence.py

# Real curation run (100-row job_specification cap, waits <=300 s, fetches evaluation)
python scripts/adaption_evidence.py --real
```

---

## Limitations

- **Single labelled scenario & correlated LOOCV:** Only `CAL01` has ground-truth labels; leave-one-checkpoint-out evaluates correlated cutoffs along one fire trajectory rather than independent fires.
- **Blind generalisation untested:** `BLIND01` and `BLIND02` have no ground-truth labels in the dataset, so real out-of-scenario accuracy cannot be verified.
- **Overconfident high-probability tail (`p_new_30` / `p_new_60`):** Calibration curves in [results/blackout_eval.json](results/blackout_eval.json) show overconfidence in top probability bins (`p_new_30`: `pred_mean 0.2231` vs `obs_frac 0.0286`; `p_new_60`: `0.4486` vs `0.0625` and `0.8736` vs `0.4783`).
- **Weaker late checkpoints (`54`, `66`):** `p_burning_now` / `p_new_30` / `p_new_60` AUC declines from early cutoffs (`18`: `0.9804` / `0.9499` / `0.9546`) to late cutoffs (`54`: `0.7671` / `0.6896` / `0.7209`; `66`: `0.7876` / `0.7505` / `0.8009`).
- **Small fusion gain:** Only `3,264` of `20,480` cell-checkpoints (`15.9%`) have fresh thermal packets (`age <= 4`), so grid-wide sensor fusion improvements over the physics prior are modest.
- **Heuristic base Fireline risk layer:** Unless pre-built `data/processed/terrain.npz` and `risk.npy` exist, standard Fireline uses synthetic multi-octave terrain and a heuristic risk layer (`Synthetic Data` badge in the UI; a live NASA FIRMS model is not trained in this repo).
- **Adaption evaluation scope:** Adaption curation evaluated `100` rows of the `500`-row `CAL01` JSONL (`adaption_evidence.json` timed out at `180s` during polling while the finished evaluation saved to `results/adaption_evaluation.json`).

---

## Security notes

- **Local-only tool, no auth by design:** `run_app.py` binds to `127.0.0.1` by default (`port 8000`) with `reload=False`, and FastAPI CORS restricts origins to `http://127.0.0.1:8000` and `http://localhost:8000`. Multi-user or public deployment would require adding user authentication.
- **Secrets only in `.env`:** `ADAPTION_API_KEY` and `ADAPTION_MODEL` are loaded via `python-dotenv` from a gitignored `.env` file and automatically redacted from error payloads and logs.
- **Input validation & safe error responses:** Pydantic models enforce ranges on `/api/simulate`, `/api/benchmark`, `/api/grid`, `/api/export-sft`, `/api/blackout/checkpoint`, and `/tiles/sat/{z}/{x}/{y}.jpg` (returning HTTP `422` on invalid coordinates, wind parameters, unit counts, step bounds, or Blackout cutoffs/scenarios), while unhandled exceptions return generic JSON without stack traces or environment variables.

---

## Tests

```bash
python -m pytest -v
```

Runs all **22** automated tests in [tests/test_fireline.py](tests/test_fireline.py) and [tests/test_blackout.py](tests/test_blackout.py), including:
- **Zero-leakage guard (`test_hard_leakage_guard_packets_and_invariance`, `test_wind_shift_detection_causal_and_stable`):** Confirms future packets (`available_step > cutoff_step`) never reach state estimation, wind-shift detection, or predictions.
- **Determinism (`test_deterministic_seeded_simulation`, `test_predict_blind_deterministic_csv`, `test_probability_bounds_burnable_zero_and_determinism`):** Verifies identical seeded simulation metrics, byte-identical blind prediction CSVs, `[0, 1]` probability bounds, and `burnable == 0 -> 0.0`.
- **Secret scan & offline/security guards (`test_no_hardcoded_secret_pattern_in_repo`, `test_adaption_layer_offline_and_error_handling`, `test_security_cors_validation_and_safe_errors`):** Scans the repository to ensure zero hardcoded secret prefixes exist and tests CORS, `422` validation, and sanitized 500 error responses.

---

## Project structure, data and credits

```text
fireline_app/
├── backend/
│   ├── main.py, config.py, paths.py, terrain.py, sim.py
│   ├── preprocessing.py, risk_model.py, run_pipeline.py, adaption_layer.py
│   └── blackout/ (ingest, reliability, state_estimator, forecaster, containment, evaluate, predict_blind, service, run_all)
├── frontend/ (index.html, style.css, app.js, vendor/leaflet/)
├── scripts/ (download_tiles.py, adaption_evidence.py)
├── data/ (blackout/, tiles/sat/{12..17}/*.jpg, processed/)
├── docs/screens/ (responsive_360x640_*.png, responsive_768x1024_*.png, responsive_1366x768_*.png)
├── outputs/ (BLIND01_predictions.csv, BLIND02_predictions.csv)
├── results/ (blackout_eval.json, adaption_evaluation.json, blackout_*.png)
├── tests/ (test_fireline.py, test_blackout.py)
├── run_app.py, run.bat, run.sh, make_wheels.bat, build_exe.bat, build_exe.sh
├── Dockerfile, render.yaml, Procfile, requirements.txt, adaption_evidence.json, .env.example
```

- **Blackout dataset:** Provided by the OOTY HACKS organizers in `data/blackout/` (included for offline reproducibility).
- **Satellite imagery:** Tiles © Esri World Imagery (`server.arcgisonline.com`), pre-cached to `data/tiles/sat/` as JPEG tiles for offline use via `scripts/download_tiles.py`.
- **Note on external hazard layers:** NASA FIRMS and SRTM datasets are not used in this repository; standard terrain falls back to synthetic multi-octave noise unless custom `terrain.npz`/`risk.npy` files are supplied.

## Demo Video
https://drive.google.com/file/d/1UQbpswx6zgKnpGRvJWPd8R1YPwvpKJ8i/view?usp=sharing

