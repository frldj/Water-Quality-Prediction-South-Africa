"""
Pipeline complet : fusion des données brutes → MICE → feature engineering.

Usage :
    python example/feature_engineering.py

Entrées  (data/) :
    train.csv, test_template.csv
    elevation.csv / elevation_test.csv
    landsat_spectral.csv / landsat_spectral_test.csv
    terraclimate.csv / terraclimate_test.csv
    soilgrids.csv / soilgrids_test.csv
    topography.csv / topography_test.csv
    worldcover.csv / worldcover_test.csv

Sorties (data/) :
    X_train.csv   — features + targets, prêt pour catboost.py
    X_test.csv    — features seules,    prêt pour catboost.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

DATA = Path(__file__).parent.parent / "data"
TARGETS = ["Total Alkalinity", "Electrical Conductance", "Dissolved Reactive Phosphorus"]
SAMPLE_KEYS = ["Latitude", "Longitude", "Sample Date"]
STATION_KEYS = ["Latitude", "Longitude"]


# ---------------------------------------------------------------------------
# 1. Chargement & fusion
# ---------------------------------------------------------------------------

def _load(path):
    df = pd.read_csv(path)
    if "Sample Date" in df.columns:
        df["Sample Date"] = pd.to_datetime(df["Sample Date"], dayfirst=True)
    return df


def _merge(base, suffix=""):
    """Fusionne les 6 sources de features sur le DataFrame de base."""
    df = base.merge(_load(DATA / f"elevation{suffix}.csv"),        on=SAMPLE_KEYS,  how="left")
    df = df.merge(_load(DATA / f"landsat_spectral{suffix}.csv"),   on=SAMPLE_KEYS,  how="left")
    df = df.merge(_load(DATA / f"terraclimate{suffix}.csv"),       on=SAMPLE_KEYS,  how="left")
    df = df.merge(_load(DATA / f"soilgrids{suffix}.csv"),          on=STATION_KEYS, how="left")
    df = df.merge(_load(DATA / f"topography{suffix}.csv"),         on=STATION_KEYS, how="left")
    df = df.merge(_load(DATA / f"worldcover{suffix}.csv"),         on=STATION_KEYS, how="left")
    # elevation_m est présente dans train.csv ET elevation.csv → garder celle d'elevation.csv
    if "elevation_m_y" in df.columns:
        df = df.drop(columns=["elevation_m_y"]).rename(columns={"elevation_m_x": "elevation_m"})
    return df


def load_train():
    return _merge(_load(DATA / "train.csv"), suffix="")


def load_test():
    return _merge(_load(DATA / "test_template.csv"), suffix="_test")


# ---------------------------------------------------------------------------
# 2. Imputation MICE
#    - fit uniquement sur le train (exclut targets et slope_deg trop lacunaire)
#    - transform sur le test (pas de re-fit)
# ---------------------------------------------------------------------------

def fit_mice(df_train):
    numeric = df_train.select_dtypes(include="number").columns.tolist()
    impute_cols = [
        c for c in numeric
        if c not in TARGETS + ["slope_deg"] and df_train[c].isnull().any()
    ]
    mice = IterativeImputer(random_state=42, max_iter=10, n_nearest_features=10)
    df_out = df_train.copy()
    df_out[impute_cols] = mice.fit_transform(df_train[impute_cols])
    return df_out, mice, impute_cols


def apply_mice(df, mice, impute_cols):
    df_out = df.copy()
    # Colonnes présentes dans le train mais absentes du test → NaN
    for c in impute_cols:
        if c not in df_out.columns:
            df_out[c] = np.nan
    df_out[impute_cols] = mice.transform(df_out[impute_cols])
    return df_out


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(df):
    out = df.copy()

    # --- Temporel (hémisphère sud) ---
    out["Sample Date"] = pd.to_datetime(out["Sample Date"], errors="coerce")
    out["month"] = out["Sample Date"].dt.month
    # encodage cyclique : jan et déc sont adjacents
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    # saison humide oct–mars : premières pluies lessivent le phosphore accumulé
    out["is_wet_season"] = out["month"].isin([10, 11, 12, 1, 2, 3]).astype(int)

    # --- Indices spectraux ---
    # BSI — sols nus/érodés → proxy pour TA et EC
    out["BSI"] = (
        (out["band_swir1"] + out["band_red"]) - (out["band_nir"] + out["band_blue"])
    ) / (
        (out["band_swir1"] + out["band_red"]) + (out["band_nir"] + out["band_blue"]) + 1e-6
    )
    # NDMI — humidité de la végétation/surface
    out["NDMI"] = (out["band_nir"] - out["band_swir1"]) / (
        out["band_nir"] + out["band_swir1"] + 1e-6
    )

    # --- Proxies hydrologiques & géologiques ---
    # flush_risk : pluie × argile → transport de DRP par ruissellement
    out["flush_risk"] = out["ppt"] * out["soil_clay"]
    # aridity_index : tmax / (ppt+1) → proxy de concentration saline → EC
    out["aridity_index"] = out["tmax"] / (out["ppt"] + 1)
    # temp_range : amplitude thermique → proxy d'évapotranspiration
    out["temp_range"] = out["tmax"] - out["tmin"]
    # soil_alk_pot : CEC × pH → très corrélé à la Total Alkalinity
    out["soil_alk_pot"] = out["soil_cec"] * out["soil_phh2o"]

    # --- Features DRP ---
    # runoff_coeff : proportion de la pluie devenant ruissellement réel → saturation du sol
    out["runoff_coeff"] = out["q"] / (out["ppt"] + 1)
    # soc_runoff : carbone organique (réservoir de P) × ruissellement réel → vecteur de transport DRP
    out["soc_runoff"] = out["soil_soc"] * out["q"]
    # wet_flush : précipitations uniquement en saison humide → premier lessivage de phosphore accumulé
    out["wet_flush"] = out["is_wet_season"] * out["ppt"]
    # ndvi_ppt : végétation × pluie → absorption du phosphore avant qu'il atteigne l'eau
    out["ndvi_ppt"] = out["ndvi"] * out["ppt"]

    # --- Features EC ---
    # ec_evap_proxy : déficit hydrique × tmax → évaporation concentrant les sels
    out["ec_evap_proxy"] = out["def"] * out["tmax"]
    # dry_concentration : déficit hydrique en saison sèche → concentration saline maximale
    out["dry_concentration"] = out["def"] * (1 - out["is_wet_season"])

    # --- Features TA ---
    # soil_texture_ratio : sable / argile → drainage rapide = moins de dissolution minérale = TA faible
    out["soil_texture_ratio"] = out["soil_sand"] / (out["soil_clay"] + 1)

    out = out.drop(columns=["Sample Date", "month"])
    return out


# ---------------------------------------------------------------------------
# 4. Pipeline principal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("── Chargement & fusion ──────────────────────────────────────────")
    df_train_raw = load_train()
    df_test_raw  = load_test()
    print(f"  train brut : {df_train_raw.shape}")
    print(f"  test brut  : {df_test_raw.shape}")

    print("\n── Imputation MICE ──────────────────────────────────────────────")
    df_train_imp, mice, impute_cols = fit_mice(df_train_raw)
    df_test_imp  = apply_mice(df_test_raw, mice, impute_cols)
    assert df_train_imp[impute_cols].isnull().sum().sum() == 0, "NaN résiduels dans le train !"
    assert df_test_imp[impute_cols].isnull().sum().sum() == 0,  "NaN résiduels dans le test !"
    print(f"  {len(impute_cols)} colonnes imputées — 0 NaN résiduel ✓")

    print("\n── Feature engineering ──────────────────────────────────────────")
    X_train = engineer_features(df_train_imp)
    X_test  = engineer_features(df_test_imp)
    print(f"  X_train : {X_train.shape}")
    print(f"  X_test  : {X_test.shape}")
    print(f"  Features : {[c for c in X_train.columns if c not in TARGETS]}")

    X_train.to_csv(DATA / "X_train.csv", index=False)
    X_test.to_csv(DATA / "X_test.csv",  index=False)
    print("\n✓ Sauvegardé : data/X_train.csv  |  data/X_test.csv")
