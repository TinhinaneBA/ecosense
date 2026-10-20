# 🌿 EcoSense — Climate & Social Intelligence Platform

**Plateforme d'analyse de la justice environnementale en Normandie**

> *Les quartiers les plus pauvres sont-ils aussi les plus pollués ?*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

 **App live :** https://ecosense-qsqxwyuxzhn9pktbncp5pg.streamlit.app/

 **Dashboard :** 6 onglets interactifs (voir ci-dessous)

---

##  Sommaire

- [Problématique](#-problématique)
- [Résultats clés](#-résultats-clés)
- [Aperçu du dashboard](#-aperçu-du-dashboard)
- [Structure du projet](#-structure-du-projet)
- [Stack technique](#-stack-technique)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Méthodologie](#-méthodologie)
- [Limites & perspectives](#-limites--perspectives)
- [Auteur](#-auteur)

---

##  Problématique

L'exposition à la pollution atmosphérique n'est pas répartie équitablement sur un territoire : certaines populations, souvent les plus précaires, sont statistiquement plus exposées à des niveaux de pollution élevés. Ce phénomène, documenté dans la littérature scientifique sous le nom de **justice environnementale**, reste peu étudié à l'échelle locale en France.

**EcoSense** croise des données de qualité de l'air, socio-économiques et météorologiques sur **2 644 communes normandes** (avec un focus sur 6 grandes villes : Le Havre, Rouen, Caen, Évreux, Cherbourg, Dieppe) pour :

1. Quantifier la corrélation entre pauvreté et exposition à la pollution (NO2)
2. Identifier des profils de communes via clustering non supervisé
3. Prévoir l'évolution de la pollution à court terme
4. Détecter les épisodes de pollution anormaux
5. Analyser le ressenti citoyen via NLP sur des signalements

---

##  Résultats clés

### Score de Justice Environnementale (JE)

| Ville | Score JE | Statut |
|---|---|---|
| **Le Havre** | 0.9041 | 🔴 CRITIQUE |
| **Rouen** | 0.5451 | 🟠 MODÉRÉ |
| **Caen** | 0.1771 | 🟢 BON |

*Le score JE combine exposition à la pollution et indicateurs socio-économiques (revenu médian, taux de pauvreté) : plus il est élevé, plus la commune cumule pollution forte et précarité.*

### Performance des modèles

| Modèle | Tâche | Métrique | Résultat |
|---|---|---|---|
| Random Forest | Prédiction NO2 | R² | **0.49** |
| SARIMA | Prévision temporelle | MAE | **3.20 µg/m³** ✅ (meilleur) |
| Prophet | Prévision temporelle | MAE | 6.72 µg/m³ |
| BERTopic | Topics citoyens (114 signalements) | Topics extraits | 5 |

---

##  Aperçu du dashboard

Le dashboard Streamlit comprend **6 onglets** :

| Onglet | Contenu |
|---|---|
|  Vue d'ensemble | KPIs globaux, synthèse du projet |
|  Carte interactive | Cartographie Folium des scores JE par commune |
|  Séries temporelles | Évolution NO2, prévisions SARIMA/Prophet |
|  Justice Environnementale | Corrélations pollution × socio-économie |
|  Voix des citoyens | Signalements, topics NLP, nuage de mots |
|  À propos | Méthodologie, sources, contact |



---

##  Structure du projet

```
ecosense/
├── data/
│   └── raw/                        # 5 datasets collectés (air, météo, socio-éco)
├── notebooks/
│   ├── 01_data_collection.ipynb    # Collecte : 2644 communes, 6 villes
│   ├── 02_eda_geospatiale.ipynb    # Cartes Folium, corrélations, heatmaps
│   ├── 03_ml_clustering.ipynb      # Score JE, K-Means, Random Forest, SHAP
│   ├── 04_time_series.ipynb        # ADF test, Prophet, SARIMA
│   └── 05_nlp_citizen.ipynb        # TF-IDF, BERTopic, spaCy NER
├── src/
│   ├── collectors/
│   │   ├── air_quality_collector.py
│   │   ├── socioeconomic_collector.py
│   │   └── weather_collector.py
│   ├── processors/
│   │   ├── data_cleaner.py
│   │   └── geo_processor.py
│   ├── models/
│   │   ├── clustering.py           # K-Means + DBSCAN
│   │   ├── forecasting.py          # SARIMA + Prophet
│   │   └── anomaly_detection.py    # Isolation Forest
│   └── visualization/
│       └── maps.py                 # Fonctions Folium
├── app/
│   └── streamlit_app.py                 # Dashboard Streamlit (6 onglets)
├── models/
│   └── rf_no2_predictor.joblib      # Modèle Random Forest entraîné
├── reports/
│   └── figures/                     # 17 figures exportées
├── requirements.txt
└── README.md
```

---

##  Stack technique

| Domaine | Outils |
|---|---|
| **Collecte** | `requests`, geo.api.gouv.fr, AtmoNormandie |
| **Géospatial** | GeoPandas, Folium, streamlit-folium |
| **Machine Learning** | Scikit-learn (Random Forest, K-Means, DBSCAN) |
| **Séries temporelles** | Prophet, SARIMA (statsmodels) |
| **NLP** | BERTopic, spaCy, TF-IDF, WordCloud |
| **Visualisation** | Plotly, Matplotlib, Seaborn |
| **Dashboard** | Streamlit |
| **Explicabilité** | SHAP |
| **Versioning** | Git / GitHub (Conventional Commits) |

---

##  Installation

```bash
# 1. Cloner le repo
git clone https://github.com/TinhinaneBA/ecosense.git
cd ecosense

# 2. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

---

##  Utilisation

### Lancer le dashboard en local

```bash
streamlit run app/dashboard.py
```

### Utiliser les modules ML directement

```python
from src.models.clustering import EnvironmentalClusterer
from src.models.forecasting import SARIMAForecaster
from src.models.anomaly_detection import PollutionAnomalyDetector

# Exemple : clustering des communes par profil de justice environnementale
clusterer = EnvironmentalClusterer(feature_cols=["score_je", "no2_moyen", "taux_pauvrete"])
result = clusterer.fit_kmeans(df, n_clusters=3)
```

### Reproduire l'analyse complète

Exécuter les notebooks dans l'ordre : `01` → `02` → `03` → `04` → `05`.

---

##  Méthodologie

1. **Collecte** — Agrégation de données air (AtmoNormandie), météo et socio-économiques (INSEE) sur 2 644 communes via l'API geo.api.gouv.fr.
2. **EDA géospatiale** — Cartographie Folium, analyse des corrélations spatiales et saisonnières.
3. **Modélisation prédictive** — Construction du Score JE, clustering K-Means (typologie CRITIQUE/MODÉRÉ/BON) et Random Forest (R²=0.49) avec interprétabilité SHAP.
4. **Séries temporelles** — Test de stationnarité (ADF), comparaison SARIMA vs Prophet ; SARIMA retenu (MAE=3.20 µg/m³).
5. **NLP citoyen** — Analyse de 114 signalements citoyens via TF-IDF et BERTopic (5 topics), extraction d'entités avec spaCy NER.

---

##  Limites & perspectives

- **R² du Random Forest (0.49)** : la pollution NO2 dépend de facteurs non captés dans le dataset (trafic routier fin, topographie, industrie locale) — une piste d'amélioration serait d'intégrer des données de trafic en temps réel.
- **Échantillon NLP réduit** (114 signalements) : les topics BERTopic gagneraient en robustesse avec un corpus plus large.
- **Perspective** : notebook 06 (Anomaly Detection, Isolation Forest) pour détecter les pics de pollution ponctuels et enrichir le dashboard d'un onglet dédié.

---

##  Auteur

**Tinhinane BEN AISSA** — Étudiante M2 IWOCS (Ingénierie Web, Objets Connectés et Systèmes complexes), Université Le Havre Normandie

- GitHub : [@TinhinaneBA](https://github.com/TinhinaneBA)


---

##  Licence

Ce projet est sous licence MIT — voir le fichier [LICENSE](LICENSE) pour plus de détails.
