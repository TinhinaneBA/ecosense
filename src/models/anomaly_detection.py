"""
================================================================================
EcoSense — Module de Détection d'Anomalies
================================================================================
Détecte les pics de pollution anormaux (NO2, PM10, etc.) à l'aide d'Isolation
Forest, un algorithme non supervisé particulièrement adapté ici car :

    - Il ne nécessite AUCUN label "anomalie" préexistant (on ne sait pas à
      l'avance quels jours sont anormaux).
    - Il isole les points atypiques en un nombre réduit de coupures aléatoires
      (les anomalies sont "faciles à isoler" par construction).
    - Il gère bien les données multi-dimensionnelles (croiser NO2, météo,
      trafic, etc. simultanément).

Ce module correspond au notebook 06 (optionnel) mentionné dans le projet,
et vient compléter les résultats de justice environnementale en identifiant
les épisodes de pollution ponctuels qui méritent une investigation.

Auteur : Tinhinane — EcoSense (M2 IWOCS, Université Le Havre Normandie)
================================================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("ecosense.anomaly_detection")

# Seuils réglementaires indicatifs pour le NO2 (µg/m³), à titre de contexte
# métier lors de l'interprétation des anomalies détectées :
#   - Seuil OMS (2021)      : 10  µg/m³ (moyenne annuelle)
#   - Seuil réglementaire UE : 40  µg/m³ (moyenne annuelle)
#   - Seuil d'alerte horaire  : 400 µg/m³
NO2_THRESHOLDS = {"oms_annuel": 10, "ue_annuel": 40, "alerte_horaire": 400}


# ------------------------------------------------------------------------- #
# 1. Détecteur principal : Isolation Forest
# ------------------------------------------------------------------------- #
@dataclass
class PollutionAnomalyDetector:
    """
    Wrapper autour de sklearn.ensemble.IsolationForest, avec standardisation
    intégrée et méthodes de reporting orientées "justice environnementale".

    Parameters
    ----------
    contamination : proportion attendue d'anomalies dans les données
        (0.05 = on s'attend à ~5% de jours atypiques). À ajuster selon le
        contexte : plus la valeur est basse, plus le modèle est strict.
    n_estimators : nombre d'arbres de la forêt (plus = plus stable, plus lent)
    random_state : graine aléatoire pour la reproductibilité
    """

    feature_cols: list[str]
    contamination: float = 0.05
    n_estimators: int = 200
    random_state: int = 42

    scaler: Optional[StandardScaler] = field(default=None, repr=False)
    model: Optional[IsolationForest] = field(default=None, repr=False)

    # -- Fit ---------------------------------------------------------------#
    def fit(self, df: pd.DataFrame) -> "PollutionAnomalyDetector":
        """
        Étape 1 : standardise les features puis ajuste l'Isolation Forest.

        Isolation Forest fonctionne en isolant récursivement les points par
        des coupures aléatoires sur des features tirées au hasard : les
        anomalies, étant "différentes", nécessitent en moyenne MOINS de
        coupures pour être isolées que les points normaux. Le score de
        chaque point reflète cette profondeur moyenne d'isolement.
        """
        X = self._prepare(df, fit_scaler=True)

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X)
        logger.info(
            "Isolation Forest ajusté sur %d observations (contamination=%.1f%%)",
            len(df),
            self.contamination * 100,
        )
        return self

    def _prepare(self, df: pd.DataFrame, fit_scaler: bool = False) -> np.ndarray:
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Colonnes manquantes : {missing}")

        X_raw = df[self.feature_cols].fillna(df[self.feature_cols].median(numeric_only=True))

        if fit_scaler:
            self.scaler = StandardScaler()
            return self.scaler.fit_transform(X_raw)

        if self.scaler is None:
            raise RuntimeError("Le modèle doit être ajusté avec .fit() avant de transformer")
        return self.scaler.transform(X_raw)

    # -- Prédiction ----------------------------------------------------------#
    def predict(self, df: pd.DataFrame) -> pd.Series:
        """
        Étape 2 : prédit -1 (anomalie) ou 1 (normal) pour chaque ligne.
        """
        if self.model is None:
            raise RuntimeError("Le modèle doit être ajusté avec .fit() avant de prédire")
        X = self._prepare(df)
        return pd.Series(self.model.predict(X), index=df.index, name="anomaly_flag")

    def get_anomaly_scores(self, df: pd.DataFrame) -> pd.Series:
        """
        Retourne un score continu d'anomalie (plus le score est négatif/bas,
        plus le point est considéré comme anormal). Utile pour trier les
        observations par degré de sévérité plutôt que par simple binaire.
        """
        if self.model is None:
            raise RuntimeError("Le modèle doit être ajusté avec .fit() avant de scorer")
        X = self._prepare(df)
        return pd.Series(self.model.decision_function(X), index=df.index, name="anomaly_score")

    # -- Reporting métier ----------------------------------------------------#
    def get_anomaly_report(
        self, df: pd.DataFrame, date_col: Optional[str] = None, top_n: int = 10
    ) -> pd.DataFrame:
        """
        Étape 3 : construit un rapport lisible des anomalies détectées,
        trié par sévérité (score le plus négatif = anomalie la plus forte),
        avec un rappel du contexte réglementaire NO2 si la colonne existe.

        Parameters
        ----------
        date_col : nom de la colonne date (si présente) pour situer chaque
                   anomalie dans le temps
        top_n : nombre d'anomalies les plus sévères à retourner

        Returns
        -------
        DataFrame des top_n anomalies avec colonnes d'origine + score + flag
        """
        flags = self.predict(df)
        scores = self.get_anomaly_scores(df)

        report = df.copy()
        report["anomaly_flag"] = flags
        report["anomaly_score"] = scores

        anomalies = report[report["anomaly_flag"] == -1].sort_values("anomaly_score")

        # Contexte réglementaire si une colonne NO2 identifiable est présente
        no2_col = next((c for c in self.feature_cols if "no2" in c.lower()), None)
        if no2_col:
            anomalies["depasse_seuil_ue"] = anomalies[no2_col] > NO2_THRESHOLDS["ue_annuel"]

        cols_order = ([date_col] if date_col else []) + [
            c for c in anomalies.columns if c not in (date_col or [])
        ]
        logger.info(
            "%d anomalies détectées sur %d observations (%.1f%%)",
            len(anomalies),
            len(df),
            100 * len(anomalies) / len(df),
        )
        return anomalies[cols_order].head(top_n)

    # -- Sauvegarde / chargement ---------------------------------------------#
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "scaler": self.scaler, "feature_cols": self.feature_cols},
            path,
        )
        logger.info("Détecteur sauvegardé -> %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "PollutionAnomalyDetector":
        obj = joblib.load(path)
        instance = cls(feature_cols=obj["feature_cols"])
        instance.model = obj["model"]
        instance.scaler = obj["scaler"]
        return instance


# ------------------------------------------------------------------------- #
# 2. Complément : anomalies saisonnières par z-score glissant
# ------------------------------------------------------------------------- #
def detect_seasonal_anomalies(
    series: pd.Series, window: int = 30, z_threshold: float = 3.0
) -> pd.DataFrame:
    """
    Approche complémentaire, plus simple et interprétable qu'Isolation Forest :
    calcule un z-score glissant (écart à la moyenne mobile, en unités
    d'écart-type mobile) pour repérer les valeurs extrêmes PAR RAPPORT À LA
    SAISON en cours, et pas seulement par rapport à la moyenne globale.

    Utile pour distinguer "un NO2 élevé normal en hiver" d'un
    "pic anormal même pour la saison".

    Returns
    -------
    DataFrame avec colonnes [value, rolling_mean, rolling_std, z_score, is_anomaly]
    """
    rolling_mean = series.rolling(window, center=True, min_periods=window // 2).mean()
    rolling_std = series.rolling(window, center=True, min_periods=window // 2).std()
    z_score = (series - rolling_mean) / rolling_std

    result = pd.DataFrame(
        {
            "value": series,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "z_score": z_score,
            "is_anomaly": z_score.abs() > z_threshold,
        }
    )
    logger.info(
        "Z-score glissant (fenêtre=%d) — %d anomalies détectées (|z|>%.1f)",
        window,
        result["is_anomaly"].sum(),
        z_threshold,
    )
    return result


# ------------------------------------------------------------------------- #
# 3. Exemple d'utilisation
# ------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = pd.date_range("2024-01-01", periods=200, freq="D")
    np.random.seed(7)
    day_of_year = np.asarray(rng.dayofyear, dtype=float)
    base_no2 = 22 + 8 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 2, len(rng))
    base_no2 = np.asarray(base_no2, dtype=float)

    # Injection de quelques pics anormaux (ex : épisode de pollution)
    base_no2[[40, 41, 120]] += np.array([35, 28, 40])

    demo = pd.DataFrame(
        {
            "date": rng,
            "no2": base_no2,
            "temperature": 12 + 8 * np.sin(2 * np.pi * rng.dayofyear / 365) + np.random.normal(0, 1, len(rng)),
        }
    )

    print("=== Isolation Forest ===")
    detector = PollutionAnomalyDetector(feature_cols=["no2", "temperature"], contamination=0.03)
    detector.fit(demo)
    print(detector.get_anomaly_report(demo, date_col="date", top_n=5))

    print("\n=== Z-score glissant (complément saisonnier) ===")
    seasonal = detect_seasonal_anomalies(demo.set_index("date")["no2"], window=30)
    print(seasonal[seasonal["is_anomaly"]])