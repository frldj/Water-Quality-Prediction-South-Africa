#!/usr/bin/env python3
# Prérequis : python component/feature_engineering.py  (génère data/X_train.csv / X_test.csv)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import mlflow
import mlflow.catboost
import shap
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

#%matplotlib inline

# Chemins — train_catboost.py est dans component/
try:
    _COMPONENT_DIR = Path(__file__).parent           # component/ (même dossier que feature_engineering.py)
    DATA           = _COMPONENT_DIR.parent / "data" # racine/data/
except NameError:                                   # contexte notebook
    _COMPONENT_DIR = Path(".")
    DATA           = Path("../data")

# Tracking URI pointant vers component/mlflow.db
TRACKING_URI = f"sqlite:///{_COMPONENT_DIR / 'mlflow.db'}"
mlflow.set_tracking_uri(TRACKING_URI)

# ---------------------------------------------------------------------------
# Chargement — relance le pipeline FE si les CSVs sont absents
# ---------------------------------------------------------------------------

if not (DATA / "X_train.csv").exists() or not (DATA / "X_test.csv").exists():
    sys.path.insert(0, str(_COMPONENT_DIR))
    from feature_engineering import (
        load_train, load_test, fit_mice, apply_mice, engineer_features
    )
    print("X_train.csv / X_test.csv absents → génération en cours...")
    df_train_raw = load_train()
    df_test_raw  = load_test()
    df_train_imp, mice, impute_cols = fit_mice(df_train_raw)
    df_test_imp  = apply_mice(df_test_raw, mice, impute_cols)
    train = engineer_features(df_train_imp)
    test  = engineer_features(df_test_imp)
    train.to_csv(DATA / "X_train.csv", index=False)
    test.to_csv(DATA / "X_test.csv",  index=False)
    print("Génération terminée.")
else:
    train = pd.read_csv(DATA / "X_train.csv")
    test  = pd.read_csv(DATA / "X_test.csv")

print(f"train : {train.shape} | test : {test.shape}")

# ---------------------------------------------------------------------------
# Features & cibles
# ---------------------------------------------------------------------------

TARGETS  = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]
FEATURES = [c for c in train.columns if c not in TARGETS]

if "land_cover_class" in FEATURES:
    train["land_cover_class"] = train["land_cover_class"].astype(int)
    test["land_cover_class"]  = test["land_cover_class"].astype(int)
    CAT_FEATURES = ["land_cover_class"]
else:
    CAT_FEATURES = []

# ---------------------------------------------------------------------------
# Évaluation CV — R², RMSE, MAE (espace original pour les cibles log-transformées)
# ---------------------------------------------------------------------------

def cross_val_metrics(params, X, y, cat_features, is_log_target=False):
    """
    KFold 5 — retourne R², RMSE, MAE.
    Si is_log_target=True (DRP), y est en espace log1p :
      - r2 / rmse / mae    : métriques en espace log (optimisation)
      - r2_orig / rmse_orig / mae_orig : métriques en espace original (interprétation)
    """
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_scores, rmse_scores, mae_scores = [], [], []
    r2_orig, rmse_orig, mae_orig = [], [], []

    for tr_idx, val_idx in kf.split(X):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        model = CatBoostRegressor(**params, cat_features=cat_features)
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=0)
        preds = model.predict(X_val)

        r2_scores.append(r2_score(y_val, preds))
        rmse_scores.append(mean_squared_error(y_val, preds) ** 0.5)
        mae_scores.append(mean_absolute_error(y_val, preds))

        if is_log_target:
            y_o, p_o = np.expm1(y_val), np.expm1(preds)
            r2_orig.append(r2_score(y_o, p_o))
            rmse_orig.append(mean_squared_error(y_o, p_o) ** 0.5)
            mae_orig.append(mean_absolute_error(y_o, p_o))

    result = {
        "r2":   np.mean(r2_scores),
        "rmse": np.mean(rmse_scores),
        "mae":  np.mean(mae_scores),
    }
    if is_log_target:
        result.update({
            "r2_orig":   np.mean(r2_orig),
            "rmse_orig": np.mean(rmse_orig),
            "mae_orig":  np.mean(mae_orig),
        })
    return result


def objective(trial, X, y, cat_features, is_log_target=False):
    params = {
        "iterations":          trial.suggest_int("iterations", 300, 1500),
        "learning_rate":       trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "depth":               trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "random_strength":     trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
        "border_count":        trial.suggest_int("border_count", 32, 255),
        "random_seed": 42,
        "verbose": 0,
    }
    return cross_val_metrics(params, X, y, cat_features, is_log_target)["r2"]

# ---------------------------------------------------------------------------
# Entraînement par cible
# ---------------------------------------------------------------------------

mlflow.set_experiment("Water_Quality_South_Africa")
final_predictions = {}
model_registry = {}   # collecte les run_id pour model_config.json

for target in TARGETS:
    with mlflow.start_run(run_name=f"CatBoost_Optuna_{target.replace(' ', '_')}"):
        print(f"\n── {target} ──────────────────────────────────────────────────")

        y = np.log1p(train[target]) if target == "Dissolved Reactive Phosphorus" else train[target]

        mlflow.log_param("target", target)
        mlflow.log_param("log_transformed", target == "Dissolved Reactive Phosphorus")
        mlflow.log_param("num_features", len(FEATURES))

        is_log = target == "Dissolved Reactive Phosphorus"

        # Optimisation Optuna (maximise R² en espace d'entraînement)
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: objective(trial, train[FEATURES], y, CAT_FEATURES, is_log),
            n_trials=15,
        )
        mlflow.log_params(study.best_params)

        # Évaluation complète avec les meilleurs hyperparamètres
        cv_metrics = cross_val_metrics(study.best_params, train[FEATURES], y, CAT_FEATURES, is_log)
        for name, value in cv_metrics.items():
            mlflow.log_metric(f"cv_{name}", value)

        print(f"  R²={cv_metrics['r2']:.4f}  RMSE={cv_metrics['rmse']:.4f}  MAE={cv_metrics['mae']:.4f}", end="")
        if is_log:
            print(f"  (original) R²={cv_metrics['r2_orig']:.4f}  RMSE={cv_metrics['rmse_orig']:.2f}  MAE={cv_metrics['mae_orig']:.2f}")

        # Entraînement final
        best_model = CatBoostRegressor(**study.best_params, cat_features=CAT_FEATURES, verbose=500)
        best_model.fit(train[FEATURES], y)
        #mlflow.catboost.log_model(best_model, artifact_path="model")
        mlflow.catboost.log_model(best_model, name="model")
        mlflow.log_dict({"features": FEATURES}, "features.json")
        model_registry[target] = {
            "run_id": mlflow.active_run().info.run_id,
            "log_transformed": is_log,
        }

        # SHAP
        X_sample    = train[FEATURES].sample(min(300, len(train)), random_state=42)
        explainer   = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(X_sample)

        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.title(f"SHAP : {target}")
        shap_path = f"shap_summary_{target.replace(' ', '_')}.png"
        plt.savefig(shap_path, bbox_inches="tight")
        mlflow.log_artifact(shap_path)
        #plt.show()
        plt.close()

        # Prédictions
        preds = best_model.predict(test[FEATURES])
        final_predictions[target] = (
            np.expm1(preds) if target == "Dissolved Reactive Phosphorus" else preds
        )
        print(f"\n✓ {target} — run_id : {mlflow.active_run().info.run_id}")

# Sauvegarde du config pour l'API
_config = {
    "tracking_uri": TRACKING_URI,
    "experiment_name": "Water_Quality_South_Africa",
    "features": FEATURES,
    "targets": model_registry,
}
_config_path = _COMPONENT_DIR / "model_config.json"
with open(_config_path, "w") as _f:
    json.dump(_config, _f, indent=2)
print(f"\n✓ model_config.json sauvegardé → {_config_path}")
