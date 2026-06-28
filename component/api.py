#!/usr/bin/env python3
"""
API de prédiction de qualité de l'eau.

Endpoints :
  POST /predict      → prédit 3 cibles + drift (auth + rate limit)
  GET  /health       → état service, modèles chargés, uptime
  GET  /features     → features attendues par chaque modèle
  GET  /metrics      → Prometheus scraping
  GET  /drift-stats  → statistiques de référence du drift
"""
import asyncio
import json
import logging
import os
import sqlite3 as _sqlite3
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import mlflow
import mlflow.catboost
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

warnings.filterwarnings("ignore", category=UserWarning, module="mlflow")

# ---------------------------------------------------------------------------
# Chemins & Config
# ---------------------------------------------------------------------------
try:
    _HERE = Path(__file__).parent
except NameError:
    _HERE = Path("component")

CONFIG_PATH  = _HERE / "model_config.json"
DRIFT_PATH   = _HERE / "drift_reference.json"
TRACKING_URI = f"sqlite:///{_HERE / 'mlflow.db'}"
_START_TIME  = time.time()

MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "50"))
API_KEY_VALUE  = os.environ.get("API_KEY", "")
RATE_LIMIT     = os.environ.get("RATE_LIMIT", "60/minute")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(_HERE / "api_calls.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
sys.path.insert(0, str(_HERE))
from feature_engineering import engineer_features  # noqa: E402

# ---------------------------------------------------------------------------
# Config modèles
# ---------------------------------------------------------------------------
if not CONFIG_PATH.exists():
    raise RuntimeError(f"model_config.json introuvable ({CONFIG_PATH}).")
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

mlflow.set_tracking_uri(TRACKING_URI)

# ---------------------------------------------------------------------------
# Métriques Prometheus personnalisées
# ---------------------------------------------------------------------------
PREDICTION_HISTOGRAM = Histogram(
    "water_quality_prediction_value",
    "Distribution des valeurs prédites par cible",
    ["target"],
    buckets=[0, 5, 10, 25, 50, 100, 200, 500, 1000, 5000],
)
DRIFT_COUNTER = Counter(
    "water_quality_drift_features_total",
    "Nombre cumulé de features hors distribution détectées",
)
INFERENCE_LATENCY = Histogram(
    "water_quality_inference_seconds",
    "Latence de l'inférence ML (hors feature engineering)",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)
MODELS_LOADED_GAUGE = Gauge(
    "water_quality_models_loaded_total",
    "Nombre de modèles CatBoost effectivement chargés",
)

# ---------------------------------------------------------------------------
# Auth (optionnelle — désactivée si API_KEY non défini)
# ---------------------------------------------------------------------------
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def _check_api_key(key: str = Security(_api_key_header)) -> None:
    if API_KEY_VALUE and key != API_KEY_VALUE:
        raise HTTPException(status_code=403, detail="Clé API invalide ou absente (header X-API-Key)")

# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
_limiter = Limiter(key_func=get_remote_address)

# ---------------------------------------------------------------------------
# Schéma Pydantic
# ---------------------------------------------------------------------------
class WaterQualityInput(BaseModel):
    model_config = {"populate_by_name": True}

    Latitude: float = Field(..., json_schema_extra={"example": -26.86})
    Longitude: float = Field(..., json_schema_extra={"example": 28.88})
    Sample_Date: str = Field(..., alias="Sample Date", json_schema_extra={"example": "2026-06-22"})
    elevation_m: float = Field(..., json_schema_extra={"example": 1519.0})
    land_cover_class: int = Field(..., json_schema_extra={"example": 2})
    slope_deg: float = Field(..., json_schema_extra={"example": 3.5})
    band_blue: float = Field(..., json_schema_extra={"example": 0.06})
    band_green: float = Field(..., json_schema_extra={"example": 0.09})
    band_red: float = Field(..., json_schema_extra={"example": 0.12})
    band_nir: float = Field(..., json_schema_extra={"example": 0.41})
    band_swir1: float = Field(..., json_schema_extra={"example": 0.22})
    band_swir2: float = Field(..., json_schema_extra={"example": 0.15})
    ndvi: float = Field(..., json_schema_extra={"example": 0.55})
    ppt: float = Field(..., json_schema_extra={"example": 45.2})
    tmax: float = Field(..., json_schema_extra={"example": 28.5})
    tmin: float = Field(..., json_schema_extra={"example": 14.1})
    q: float = Field(..., json_schema_extra={"example": 12.4})
    def_: float = Field(..., alias="def", json_schema_extra={"example": 5.1})
    soil_clay: float = Field(..., json_schema_extra={"example": 25.4})
    soil_cec: float = Field(..., json_schema_extra={"example": 18.2})
    soil_phh2o: float = Field(..., json_schema_extra={"example": 6.8})
    soil_soc: float = Field(..., json_schema_extra={"example": 142.5})
    soil_sand: float = Field(..., json_schema_extra={"example": 42.1})

PredictionPayload = Union[WaterQualityInput, List[WaterQualityInput]]

# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------
_DRIFT_STATS: Dict[str, Dict] = {}
if DRIFT_PATH.exists():
    with open(DRIFT_PATH) as f:
        _DRIFT_STATS = json.load(f)
    logger.info(f"Drift stats chargées : {len(_DRIFT_STATS)} features")
else:
    logger.warning(f"{DRIFT_PATH.name} introuvable — drift de z-score désactivé")


def _compute_distribution_drift(df_features: pd.DataFrame, predictions: dict) -> dict:
    dist_ref_path = _HERE / "drift_distribution_reference.json"
    if not dist_ref_path.exists():
        return {
            "features_analysis": {},
            "predictions_distribution_analysis": {},
            "warning": "drift_distribution_reference.json absent — drift désactivé",
            "n_drifted_features": 0,
        }
    with open(dist_ref_path) as f:
        ref_dist = json.load(f)

    drift_report: Dict[str, Any] = {}
    n_drifted = 0
    for col in df_features.columns:
        if col not in ref_dist:
            continue
        val = float(df_features[col].mean())
        ref = ref_dist[col]
        oob = val < ref["min"] or val > ref["max"]
        if oob:
            n_drifted += 1
        drift_report[col] = {
            "value": round(val, 4),
            "train_range": [round(ref["min"], 2), round(ref["max"], 2)],
            "out_of_distribution_bounds": oob,
        }

    if n_drifted:
        DRIFT_COUNTER.inc(n_drifted)

    prediction_drift: Dict[str, Any] = {}
    for target, pred_val in predictions.items():
        if target in ref_dist:
            ref = ref_dist[target]
            prediction_drift[target] = {
                "predicted_value": round(pred_val, 4),
                "train_range": [round(ref["min"], 2), round(ref["max"], 2)],
                "out_of_distribution_bounds": pred_val < ref["min"] or pred_val > ref["max"],
            }

    return {
        "features_analysis": drift_report,
        "predictions_distribution_analysis": prediction_drift,
        "n_drifted_features": n_drifted,
    }

# ---------------------------------------------------------------------------
# Chargement des modèles MLflow
# ---------------------------------------------------------------------------
def _resolve_model_path(run_id: str) -> str:
    """
    Résout le chemin du modèle sans dépendre des artifact_uri absolus de la DB
    (qui pointent vers l'ancienne machine / ancien dossier après réorganisation).
    """
    try:
        conn = _sqlite3.connect(str(_HERE / "mlflow.db"))
        row = conn.execute(
            "SELECT model_id FROM logged_models WHERE source_run_id = ? "
            "ORDER BY creation_timestamp_ms DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        conn.close()
        if row:
            model_id = row[0]
            for exp_dir in (_HERE / "mlruns").iterdir():
                candidate = exp_dir / "models" / model_id / "artifacts"
                if candidate.is_dir():
                    return str(candidate)
    except Exception as exc:
        logger.warning(f"logged_models lookup failed for {run_id}: {exc}")
    return f"runs:/{run_id}/model"


def _select_best_run(target: str, experiment_name: str, max_age_days: int = 30) -> Optional[Dict]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    target_slug = target.replace(" ", "_")
    try:
        runs = mlflow.search_runs(experiment_names=[experiment_name], order_by=["metrics.cv_r2 DESC"])
        if runs.empty:
            return None
        runs = runs[runs["tags.mlflow.runName"].str.contains(target_slug, na=False)]
        if runs.empty:
            return None
        if "end_time" in runs.columns:
            runs["end_time"] = pd.to_datetime(runs["end_time"], utc=True)
            runs = runs[runs["end_time"] >= cutoff]
        if runs.empty:
            return None
        best = runs.iloc[0]
        return {
            "run_id": best["run_id"],
            "cv_r2": float(best.get("metrics.cv_r2", float("nan"))),
            "log_transformed": best.get("params.log_transformed", "False") == "True",
        }
    except Exception as exc:
        logger.warning(f"MLflow search failed for '{target}': {exc}")
        return None


logger.info("Chargement des modèles MLflow...")
MODELS: Dict[str, Any]                    = {}
FEATURES_PER_TARGET: Dict[str, List[str]] = {}
LOG_TRANSFORMED: Dict[str, bool]          = {}
MODEL_METADATA: Dict[str, Dict]           = {}
_LOAD_ERRORS: Dict[str, str]              = {}

_experiment_name = CONFIG.get("experiment_name", "Water_Quality_South_Africa")

for _target, _info in CONFIG["targets"].items():
    try:
        _best   = _select_best_run(_target, _experiment_name, max_age_days=30)
        _run_id = _best["run_id"] if _best else _info["run_id"]
        _is_log = _best["log_transformed"] if _best else _info["log_transformed"]
        _path   = _resolve_model_path(_run_id)
        logger.info(f"Chargement {_target} → {_path}")
        _model  = mlflow.catboost.load_model(_path)
        MODELS[_target]              = _model
        FEATURES_PER_TARGET[_target] = list(_model.feature_names_)
        LOG_TRANSFORMED[_target]     = _is_log
        MODEL_METADATA[_target]      = {
            "run_id": _run_id,
            "cv_r2": _best["cv_r2"] if _best else None,
            "log_transformed": _is_log,
        }
        logger.info(f"✓ {_target} chargé (run={_run_id[:8]})")
    except Exception as _exc:
        logger.error(f"✗ {_target} — échec de chargement : {_exc}")
        _LOAD_ERRORS[_target] = str(_exc)

if not MODELS:
    raise RuntimeError("Aucun modèle chargé — impossible de démarrer l'API.")

MODELS_LOADED_GAUGE.set(len(MODELS))

# ---------------------------------------------------------------------------
# Application FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Water Quality Prediction API",
    description="Prédit les indicateurs de qualité de l'eau (TA, EC, DRP) avec détection de drift.",
    version="3.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Rate limiting
app.state.limiter = _limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Prometheus — expose /metrics automatiquement
Instrumentator().instrument(app).expose(app)

# ---------------------------------------------------------------------------
# Inférence async
# ---------------------------------------------------------------------------
async def _predict_target(
    target: str, model: Any, X: pd.DataFrame, is_log: bool
) -> tuple[str, List[float]]:
    pred = await asyncio.to_thread(model.predict, X)
    pred = pred.astype(float)
    if is_log:
        pred = np.expm1(pred)
    for v in pred:
        PREDICTION_HISTOGRAM.labels(target=target).observe(float(v))
    return target, pred.tolist()

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok" if not _LOAD_ERRORS else "degraded",
        "models_loaded": list(MODELS.keys()),
        "models_failed": list(_LOAD_ERRORS.keys()),
        "model_metadata": MODEL_METADATA,
        "drift_monitoring_active": bool(_DRIFT_STATS),
        "uptime_seconds": round(time.time() - _START_TIME),
        "version": app.version,
    }


@app.get("/features")
async def get_features():
    return {
        target: {"features": feats, "count": len(feats)}
        for target, feats in FEATURES_PER_TARGET.items()
    }


@app.get("/drift-stats")
async def get_drift_stats():
    if not _DRIFT_STATS:
        raise HTTPException(status_code=503, detail="Statistiques de drift non disponibles")
    return _DRIFT_STATS


@app.post("/predict", dependencies=[Depends(_check_api_key)])
@_limiter.limit(RATE_LIMIT)
async def predict(request: Request, payload: PredictionPayload):
    try:
        records = (
            [item.model_dump(by_alias=True) for item in payload]
            if isinstance(payload, list)
            else [payload.model_dump(by_alias=True)]
        )

        if len(records) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=422,
                detail=f"Batch trop grand : {len(records)} enregistrements (max {MAX_BATCH_SIZE})",
            )

        df_raw      = pd.DataFrame(records)
        df_features = engineer_features(df_raw)

        # Indices satellites calculés à la volée si absents
        if "ndwi" not in df_features.columns and "band_green" in df_raw.columns:
            df_features["ndwi"] = (df_raw["band_green"] - df_raw["band_nir"]) / (df_raw["band_green"] + df_raw["band_nir"] + 1e-6)
        if "ndti" not in df_features.columns and "band_swir1" in df_raw.columns:
            df_features["ndti"] = (df_raw["band_swir1"] - df_raw["band_swir2"]) / (df_raw["band_swir1"] + df_raw["band_swir2"] + 1e-6)
        if "ci" not in df_features.columns:
            df_features["ci"] = (df_raw["band_red"] - df_raw["band_blue"]) / (df_raw["band_red"] + df_raw["band_blue"] + 1e-6)
        if "ssi" not in df_features.columns:
            df_features["ssi"] = (df_raw["band_swir2"] - df_raw["band_nir"]) / (df_raw["band_swir2"] + df_raw["band_nir"] + 1e-6)
        if "soil" not in df_features.columns:
            df_features["soil"] = df_raw["band_swir1"] / (df_raw["band_nir"] + 1e-6)
        if "slope_deg" not in df_features.columns and "slope_deg" in df_raw.columns:
            df_features["slope_deg"] = df_raw["slope_deg"]
        if "land_cover_class" in df_features.columns:
            df_features["land_cover_class"] = df_features["land_cover_class"].astype(int)

        # Inférence parallèle avec mesure de latence
        _t0 = time.perf_counter()
        tasks = [
            _predict_target(target, model, df_features[FEATURES_PER_TARGET[target]], LOG_TRANSFORMED[target])
            for target, model in MODELS.items()
        ]
        results = await asyncio.gather(*tasks)
        latency_ms = round((time.perf_counter() - _t0) * 1000, 1)
        INFERENCE_LATENCY.observe(latency_ms / 1000)

        raw_predictions: Dict[str, List[float]] = dict(results)
        flat_predictions = {t: float(np.mean(v)) for t, v in raw_predictions.items()}

        drift_report = _compute_distribution_drift(df_features, flat_predictions)

        logger.info(
            f"PREDICT n={len(records)} latency={latency_ms}ms "
            f"drift={drift_report['n_drifted_features']}feat → "
            f"{ {t: round(v, 3) for t, v in flat_predictions.items()} }"
        )

        if len(records) == 1:
            return {
                "predictions": {t: v[0] for t, v in raw_predictions.items()},
                "drift":       drift_report,
                "latency_ms":  latency_ms,
                "status":      "ok",
            }
        return {
            "predictions": raw_predictions,
            "drift":       drift_report,
            "latency_ms":  latency_ms,
            "n":           len(records),
            "status":      "ok",
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Erreur /predict : {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
