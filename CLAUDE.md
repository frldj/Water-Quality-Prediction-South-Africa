# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Take-home AI Engineer interview challenge: predict 3 water quality indicators for 200 test locations in South Africa using satellite, climate, soil, and topography data.

**Targets:**
- `Total Alkalinity` (TA) — stable, geology-driven
- `Electrical Conductance` (EC) — salinity proxy, influenced by evaporation and agriculture
- `Dissolved Reactive Phosphorus` (DRP) — highly skewed, apply `log1p` transform before training and `expm1` on predictions

**Evaluation metric:** mean R² across the 3 targets. Score > 0.6 is excellent.

## Setup

```bash
# Install uv, then Poetry
uv tool install poetry

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install pandas numpy scikit-learn
poetry install  # to sync with pyproject.toml
```

## Running the pipeline

```bash
# Baseline (runs from project root context, paths are relative to example/)
python example/baseline_example.py

# CatBoost + Optuna training with MLflow tracking (designed to run in a notebook)
# catboost.py uses %matplotlib inline — run cells in Jupyter, not as a plain script

# View MLflow experiments
mlflow ui  # http://localhost:5000

# Serve predictions via FastAPI (update mlruns run ID first)
uvicorn example.api:app --reload
```

## Architecture

### Data flow

All data lives in `data/`. Two granularities exist and must be merged carefully:
- **Per-sample** (by lat/lon/date): `terraclimate.csv`, `landsat_spectral.csv`, `elevation.csv`
- **Per-station** (by lat/lon only): `worldcover.csv`, `soilgrids.csv`, `topography.csv`

The feature-engineered training set is saved to `data/X_train.csv` and `data/X_test.csv` (used by `catboost.py`).

### Key modelling constraints

- **No spatial leakage**: test stations are geographically distinct from train — use spatial cross-validation, not random K-fold
- **Southern hemisphere seasonality**: summer = December–February (month 12–2)
- **DRP log transform**: `y = np.log1p(train["Dissolved Reactive Phosphorus"])` before fit; `np.expm1(preds)` after predict
- `random_state=42` everywhere
- `land_cover_class` from worldcover is a categorical feature for CatBoost

### MLflow experiment

Experiment name: `"Water_Quality_South_Africa"`. One run per target, named `CatBoost_Optuna_<target>`. Models are logged as artifacts; load with `mlflow.catboost.load_model("mlruns/0/<RUN_ID>/artifacts/model")`.

### Submission format

`submission.csv` must have exactly 200 rows and 6 columns: `Latitude`, `Longitude`, `Sample Date`, `Total Alkalinity`, `Electrical Conductance`, `Dissolved Reactive Phosphorus`. No missing values allowed.
