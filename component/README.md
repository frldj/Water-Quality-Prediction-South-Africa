# 🌊 AI Engineer — Take-Home Interview Challenge
## Prédiction de la qualité de l'eau en Afrique du Sud

## Contexte

L'Afrique du Sud fait face à des défis majeurs de qualité de l'eau. Le Department of Water 
and Sanitation (DWS) effectue des mesures régulières sur des stations de monitoring réparties
sur les principaux bassins fluviaux du pays — mais certaines zones restent peu couvertes.

**Votre mission** : construire un modèle prédictif capable d'estimer 3 indicateurs 
physico-chimiques de qualité de l'eau à partir de données environnementales (satellite, climat,
sol, topographie, imagerie).

## 🎯 Objectif

Prédire pour **200 points de test** (coordonnées + dates connues, valeurs inconnues) :

| Indicateur | Unité | Plage typique | Description |
|---|---|---|---|
| **Total Alkalinity** (TA) | mg/L | 20 – 200+ | Capacité tampon de l'eau — reflète la géologie du bassin (calcaire, dolomite). Une TA élevée indique des sols riches en carbonates. |
| **Electrical Conductance** (EC) | µS/cm | 50 – 800+ | Proxy de la salinité totale — mesure les ions dissous. Influencée par l'évaporation, l'agriculture irriguée, et la géologie saline. |
| **Dissolved Reactive Phosphorus** (DRP) | µg/L | 5 – 100+ | Forme bio-disponible du phosphore — indicateur clé d'eutrophisation. Les pics sont liés au ruissellement agricole, rejets urbains, et érosion. Distribution très asymétrique (nombreux pics). |

La métrique d'évaluation est le **R² moyen** sur les 3 cibles.

## 📁 Données fournies

```
data/
├── train.csv                    # ~9000 mesures (lat, lon, date, 3 cibles)
├── test_template.csv            # 200 points à prédire (lat, lon, date)
│
├── terraclimate.csv             # Données climatiques mensuelles [train]
├── terraclimate_test.csv        #   (précipitations, temp, humidité sol, ruissellement, déficit hydrique)
├── landsat_spectral.csv         # Indices spectraux Landsat [train]
├── landsat_spectral_test.csv    #   (NDVI, NDWI, bandes spectrales brutes)
├── elevation.csv                # Altitude SRTM (m) [train]
├── elevation_test.csv           
├── worldcover.csv               # Classe d'occupation du sol ESA [par station train]
├── worldcover_test.csv          
├── soilgrids.csv                # Propriétés du sol — pH, argile, sable, carbone [par station train]
├── soilgrids_test.csv           
├── topography.csv               # Topographie — altitude, pente [par station train]
├── topography_test.csv          
│
└── satellite_images/            # 📷 186 images satellite (Landsat RGB, 1 par station)
    └── chip_mXX_XXXXX_XX_XXXXX.png
```

> **Note** : Les features sont réparties dans plusieurs fichiers avec des granularités différentes
> (par sample ou par station). À vous de les fusionner intelligemment.

## 🤖 Modèles autorisés

- **Tous les modèles de Machine Learning** sont autorisés (XGBoost, LightGBM, Random Forest, 
  réseaux de neurones, etc.)
- **Les modèles d'IA générative** (LLMs, modèles de vision) sont autorisés en complément,
  mais **ne doivent pas constituer le workflow principal**. Le cœur de votre pipeline doit
  reposer sur du ML classique. L'IA peut être utilisée pour l'analyse exploratoire, 
  l'extraction de features des images satellite, ou l'enrichissement.

## 📤 Livrable

1. **`submission.csv`** — Fichier de prédictions (même format que `test_template.csv` 
   avec les 3 colonnes cibles remplies)
2. **Notebook ou scripts** — Code commenté, reproductible (`random_state=42`)
3. **Rapport bref** (optionnel mais apprécié) — Analyse exploratoire, choix de modèle, 
   résultats

## 🚀 Pour démarrer

```bash
# Voir l'exemple de baseline
python example/baseline_example.py
```

## 💡 Conseils

- Explorez les données avant de modéliser (distributions, corrélations, valeurs manquantes)
- Les stations de test sont **géographiquement distinctes** du training — attention au spatial overfitting
- DRP a une distribution très asymétrique avec des pics rares mais importants
- EC est fortement lié à la géologie et au climat (évaporation)
- TA est le plus stable des 3 mais varie selon le substrat rocheux
- Les images satellite peuvent révéler le type de paysage (agriculture, urbain, forêt)
- La saisonnalité joue un rôle important (hémisphère sud : été = décembre–février)

Bonne chance ! 🍀
