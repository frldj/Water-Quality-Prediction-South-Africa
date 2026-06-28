"""
Tests d'intégration de l'API water quality.

Prérequis : modèles entraînés présents dans component/mlruns/
Lancer avec : pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient

from component.api import app, MODELS, MAX_BATCH_SIZE

client = TestClient(app)

VALID_PAYLOAD = {
    "Latitude": -26.86,
    "Longitude": 28.88,
    "Sample Date": "2024-03-15",
    "elevation_m": 1519.0,
    "land_cover_class": 2,
    "slope_deg": 3.5,
    "band_blue": 0.06,
    "band_green": 0.09,
    "band_red": 0.12,
    "band_nir": 0.41,
    "band_swir1": 0.22,
    "band_swir2": 0.15,
    "ndvi": 0.55,
    "ppt": 45.2,
    "tmax": 28.5,
    "tmin": 14.1,
    "q": 12.4,
    "def": 5.1,
    "soil_clay": 25.4,
    "soil_cec": 18.2,
    "soil_phh2o": 6.8,
    "soil_soc": 142.5,
    "soil_sand": 42.1,
}


# ── /health ────────────────────────────────────────────────────────────────

def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200


def test_health_schema():
    data = client.get("/health").json()
    assert "status" in data
    assert "models_loaded" in data
    assert "uptime_seconds" in data
    assert "model_metadata" in data
    assert data["status"] in ("ok", "degraded")


def test_health_models_loaded():
    data = client.get("/health").json()
    assert len(data["models_loaded"]) > 0, "Aucun modèle chargé"


# ── /features ──────────────────────────────────────────────────────────────

def test_features_returns_200():
    r = client.get("/features")
    assert r.status_code == 200


def test_features_schema():
    data = client.get("/features").json()
    for target in MODELS:
        assert target in data
        assert "features" in data[target]
        assert "count" in data[target]
        assert data[target]["count"] > 0


# ── /predict ───────────────────────────────────────────────────────────────

def test_predict_single():
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "predictions" in data
    assert "latency_ms" in data
    assert "drift" in data


def test_predict_returns_three_targets():
    data = client.post("/predict", json=VALID_PAYLOAD).json()
    preds = data["predictions"]
    assert "Total Alkalinity" in preds
    assert "Electrical Conductance" in preds
    assert "Dissolved Reactive Phosphorus" in preds


def test_predict_values_are_positive():
    preds = client.post("/predict", json=VALID_PAYLOAD).json()["predictions"]
    for target, val in preds.items():
        assert val >= 0, f"{target} négatif : {val}"


def test_predict_batch():
    r = client.post("/predict", json=[VALID_PAYLOAD, VALID_PAYLOAD])
    assert r.status_code == 200
    data = r.json()
    assert data["n"] == 2
    for vals in data["predictions"].values():
        assert len(vals) == 2


def test_predict_batch_too_large():
    oversized = [VALID_PAYLOAD] * (MAX_BATCH_SIZE + 1)
    r = client.post("/predict", json=oversized)
    assert r.status_code == 422


def test_predict_missing_field():
    bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "ndvi"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_drift_report_present():
    data = client.post("/predict", json=VALID_PAYLOAD).json()
    drift = data["drift"]
    assert "features_analysis" in drift
    assert "predictions_distribution_analysis" in drift
    assert "n_drifted_features" in drift


# ── /metrics ───────────────────────────────────────────────────────────────

def test_metrics_endpoint_exists():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "water_quality" in r.text
