#!/usr/bin/env python3
"""
baseline_example.py — Exemple de baseline simple
Ce script montre comment charger les données et produire une soumission.
Il utilise un modèle très simple (moyenne par station la plus proche).
À vous de faire beaucoup mieux !
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

# ── 1. Charger les données ─────────────────────────────────────────────────
print("Chargement des données...")
train = pd.read_csv("../data/train.csv")
test = pd.read_csv("../data/test_template.csv")

TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]

# ── 2. Features de base ────────────────────────────────────────────────────
# On utilise uniquement lat/lon/mois comme features de base
# À vous d'améliorer en utilisant les autres fichiers de données !
train["month"] = pd.to_datetime(train["Sample Date"], format="%d-%m-%Y").dt.month
test["month"] = pd.to_datetime(test["Sample Date"], format="%d-%m-%Y").dt.month

FEATURES = ["Latitude", "Longitude", "month"]

# ── 3. Entraîner un modèle par cible ───────────────────────────────────────
predictions = {}

for target in TARGETS:
    print(f"\nEntraînement: {target}")
    
    model = GradientBoostingRegressor(
        n_estimators=100, 
        max_depth=5, 
        random_state=42
    )
    
    # Validation croisée
    scores = cross_val_score(model, train[FEATURES], train[target], 
                            cv=5, scoring="r2")
    print(f"  CV R² = {scores.mean():.4f} (+/- {scores.std():.4f})")
    
    # Entraîner sur tout le train
    model.fit(train[FEATURES], train[target])
    predictions[target] = model.predict(test[FEATURES])

# ── 4. Créer la soumission ──────────────────────────────────────────────────
submission = test[["Latitude", "Longitude", "Sample Date"]].copy()
for target in TARGETS:
    submission[target] = predictions[target]

submission.to_csv("submission.csv", index=False)
print(f"\n✓ Soumission créée: submission.csv ({len(submission)} lignes)")
print("\nCe baseline est très simple. Pour améliorer:")
print("  • Mergez les fichiers de features (TerraClimate, Landsat, etc.)")  
print("  • Faites du feature engineering (saison, indices spectraux)")
print("  • Essayez d'autres modèles (XGBoost, LightGBM, Random Forest)")
print("  • Utilisez de la validation spatiale (pas de fuite géographique)")
