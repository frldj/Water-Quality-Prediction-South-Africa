# Water Quality Prediction — South Africa

Prédiction de 3 indicateurs de qualité de l'eau pour 200 stations en Afrique du Sud à partir de données satellitaires, climatiques, pédologiques et topographiques.

## Résultats

| Cible | R² (CV 5-fold) | Transformation |
|-------|---------------|----------------|
| Total Alkalinity (TA) | **0.847** | aucune |
| Electrical Conductance (EC) | **0.859** | aucune |
| Dissolved Reactive Phosphorus (DRP) | **0.630** | log1p → expm1 |
| **Moyenne** | **0.779** | |

## Architecture

```
test-ai/
├── component/
│   ├── api.py                          # FastAPI — /predict, /health, /metrics
│   ├── feature_engineering.py          # Pipeline de features partagé train/inférence
│   ├── train_catboost.py               # Entraînement CatBoost + Optuna + MLflow
│   ├── model_config.json               # run_id MLflow des modèles en production
│   ├── drift_distribution_reference.json  # Enveloppes min/max des features d'entraînement
│   └── mlruns/                         # Artefacts MLflow (modèles, métriques, SHAP)
├── data/                               # Données brutes (non versionnées)
├── notebooks/
│   └── EDA.ipynb                       # Analyse exploratoire + embeddings ResNet50
├── tests/
│   └── test_api.py                     # 13 tests d'intégration
├── Dockerfile                          # Build multi-stage (builder → runtime)
├── docker-compose.yml                  # Déploiement avec volumes et limites mémoire
├── docker-entrypoint.sh                # Gunicorn + UvicornWorker
└── .env.example                        # Variables d'environnement documentées
```

### Sources de données

| Fichier | Granularité | Description |
|---------|------------|-------------|
| `train.csv` / `test_template.csv` | station | Labels et coordonnées |
| `terraclimate.csv` | station × date | Climat mensuel (précip, temp, PET, humidité sol) |
| `landsat_spectral.csv` | station × date | Bandes spectrales Landsat + indices NDVI/NDWI |
| `elevation.csv` | station × date | Altitude (m) |
| `worldcover.csv` | station | Classe d'occupation du sol ESA |
| `soilgrids.csv` | station | Propriétés du sol (argile, sable, pH, SOC, CEC) |
| `topography.csv` | station | Pente, TPI, TRI, aspect |

## Installation (développement local)

```bash
# 1. Installer uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Créer le virtualenv Python 3.11
uv venv --python 3.11
source .venv/bin/activate

# 3. Installer les dépendances runtime
uv pip install -r requirements-api.txt

# 4. Installer les dépendances d'entraînement (optionnel)
uv tool install poetry
poetry install --with train,dev
```

## Entraînement

```bash
# Générer les features (X_train.csv, X_test.csv)
python component/feature_engineering.py

# Entraîner CatBoost + Optuna (15 trials par cible, MLflow tracking)
python component/train_catboost.py

# Visualiser les expériences
mlflow ui --backend-store-uri sqlite:///component/mlflow.db
# → http://localhost:5000
```

L'entraînement sauvegarde automatiquement `component/model_config.json` avec les `run_id` des meilleurs modèles.

## Déploiement Docker

### Pré-requis

Les fichiers suivants doivent exister sur l'hôte (montés en volumes read-only) :

```
component/mlruns/           # artefacts MLflow
component/mlflow.db         # base de tracking
component/model_config.json # run_id des modèles
component/drift_distribution_reference.json  # référence drift
data/                       # données brutes (pour inférence si nécessaire)
```

### Démarrage

```bash
# Copier et adapter les variables d'environnement
cp .env.example .env
# Éditer .env : définir API_KEY pour sécuriser /predict

# Build + démarrage
docker compose up --build

# Vérifier le démarrage (les 3 modèles mettent ~30s à charger)
docker logs -f water-quality-api
```

### Variables d'environnement

| Variable | Défaut | Description |
|----------|--------|-------------|
| `API_KEY` | *(vide)* | Clé API pour `/predict` — désactivée si vide |
| `RATE_LIMIT` | `60/minute` | Requêtes max par IP par période |
| `MAX_BATCH_SIZE` | `50` | Enregistrements max par requête |
| `CORS_ORIGINS` | `*` | Origines CORS autorisées (restreindre en prod) |
| `WORKERS` | `2` | Workers Gunicorn (recommandé : 2×CPU+1) |
| `LOG_LEVEL` | `info` | Niveau de log Gunicorn |

## API

### Endpoints

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/predict` | Prédiction + détection de drift |
| `GET` | `/health` | État du service, modèles chargés, uptime |
| `GET` | `/features` | Features attendues par chaque modèle |
| `GET` | `/drift-stats` | Statistiques de référence (entraînement) |
| `GET` | `/metrics` | Métriques Prometheus |
| `GET` | `/docs` | Documentation OpenAPI interactive |

### Exemple de requête

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: votre_clé"  \
  -d '{
    "Latitude": -26.86,
    "Longitude": 28.88,
    "Sample Date": "2024-03-15",
    "elevation_m": 1519.0,
    "land_cover_class": 2,
    "slope_deg": 3.5,
    "band_blue": 0.06, "band_green": 0.09, "band_red": 0.12,
    "band_nir": 0.41, "band_swir1": 0.22, "band_swir2": 0.15,
    "ndvi": 0.55,
    "ppt": 45.2, "tmax": 28.5, "tmin": 14.1,
    "q": 12.4, "def": 5.1,
    "soil_clay": 25.4, "soil_cec": 18.2, "soil_phh2o": 6.8,
    "soil_soc": 142.5, "soil_sand": 42.1
  }'
```

### Exemple de réponse

```json
{
  "predictions": {
    "Total Alkalinity": 142.3,
    "Electrical Conductance": 87.6,
    "Dissolved Reactive Phosphorus": 0.043
  },
  "drift": {
    "n_drifted_features": 0,
    "features_analysis": { "ndvi": { "value": 0.55, "train_range": [0.1, 0.85], "out_of_distribution_bounds": false } },
    "predictions_distribution_analysis": {}
  },
  "latency_ms": 48.3,
  "status": "ok"
}
```

### Monitoring Prometheus

```bash
# Métriques disponibles
curl http://localhost:8000/metrics | grep water_quality

# Principales métriques
# water_quality_inference_seconds    — latence d'inférence ML
# water_quality_prediction_value     — distribution des prédictions par cible
# water_quality_drift_features_total — features hors distribution cumulées
# water_quality_models_loaded_total  — nombre de modèles chargés
```

## Tests

```bash
# Installer les dépendances de test
uv pip install pytest httpx

# Lancer les tests (nécessite les modèles entraînés)
pytest tests/ -v
```

Les 13 tests couvrent : health check, schéma des features, prédiction unitaire, batch, limite de batch, champ manquant, rapport de drift, endpoint Prometheus.

## Contraintes métier importantes

- **Pas de fuite spatiale** : les stations de test sont géographiquement distinctes des stations d'entraînement — la validation croisée utilise `KFold` sur les stations, pas un split aléatoire.
- **Saisonnalité hémisphère sud** : l'été correspond aux mois 12–2 (décembre–février).
- **DRP** : très asymétrique, toujours transformé en `log1p` avant l'entraînement et `expm1` sur les prédictions.
- **Sélection automatique du modèle** : à chaque démarrage, l'API sélectionne le run MLflow avec le meilleur `cv_r2` parmi les runs des 30 derniers jours. Fallback sur `model_config.json` si aucun run récent.
