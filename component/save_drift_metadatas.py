import json
import numpy as np
import pandas as pd

train = pd.read_csv("data/X_train.csv")
# Ajouter ici tes cibles pour analyser aussi la distribution des prédictions à la fin
features_and_targets = [c for c in train.select_dtypes(include="number").columns]

drift_reference = {}
for col in features_and_targets:
    series = train[col].dropna()
    
    # On crée 10 intervalles (bins) basés sur le train
    counts, bin_edges = np.histogram(series, bins=10, density=True)
    
    drift_reference[col] = {
        "bin_edges": bin_edges.tolist(),
        "train_proportions": (counts / counts.sum()).tolist(), # Distribution de probabilité P
        "min": float(series.min()),
        "max": float(series.max())
    }

with open("example/drift_distribution_reference.json", "w") as f:
    json.dump(drift_reference, f, indent=2)