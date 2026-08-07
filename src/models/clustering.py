"""
================================================================================
EcoSense — Module de Clustering
================================================================================
Segmente les communes normandes selon leur profil de justice environnementale
(pollution, socio-économie) à l'aide de deux algorithmes complémentaires :

    - K-Means     : clusters sphériques, nombre de clusters fixé à l'avance
                     -> utile pour typer les communes (ex : "critique",
                        "modéré", "bon") de manière interprétable.
    - DBSCAN      : clusters de forme arbitraire, détecte aussi les points
                     isolés (bruit / outliers) sans fixer le nombre de clusters
                     -> utile pour repérer des communes "atypiques" qui ne
                        rentrent dans aucun profil standard.

Résultats de référence du projet (05/2026) :
    Le Havre  -> Score JE 0.9041 (CRITIQUE)
    Rouen     -> Score JE 0.5451 (MODÉRÉ)
    Caen      -> Score JE 0.1771 (BON)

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
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("ecosense.clustering")


# ------------------------------------------------------------------------- #
# 1. Préparation des features
# ------------------------------------------------------------------------- #
def prepare_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    scale: bool = True,
) -> tuple[np.ndarray, Optional[StandardScaler]]:
    """
    Étape 1 : sélectionne et standardise les colonnes utilisées pour le clustering.

    Le clustering est sensible à l'échelle des variables : sans standardisation,
    une variable comme "revenu médian" (valeurs ~20000) écraserait une variable
    comme "score JE" (valeurs entre 0 et 1). On centre-réduit donc chaque
    colonne (moyenne 0, écart-type 1) avant de passer à l'algorithme.

    Parameters
    ----------
    df : DataFrame contenant au minimum les colonnes de feature_cols
    feature_cols : liste des colonnes numériques à utiliser
        (ex : ["score_je", "no2_moyen", "taux_pauvrete", "revenu_median"])
    scale : si True, applique un StandardScaler (recommandé pour K-Means/DBSCAN)

    Returns
    -------
    X : np.ndarray, matrice des features prête pour le clustering
    scaler : le StandardScaler ajusté (None si scale=False), à réutiliser
             pour transformer de nouvelles données de la même manière
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le DataFrame : {missing}")

    X_raw = df[feature_cols].copy()

    n_nan = X_raw.isna().sum().sum()
    if n_nan > 0:
        logger.warning("%d valeurs manquantes détectées -> imputation par la médiane", n_nan)
        X_raw = X_raw.fillna(X_raw.median(numeric_only=True))

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)
        logger.info("Features standardisées : %s", feature_cols)
        return X, scaler

    return X_raw.to_numpy(), None


# ------------------------------------------------------------------------- #
# 2. Choix du nombre optimal de clusters (K-Means)
# ------------------------------------------------------------------------- #
def find_optimal_k(
    X: np.ndarray,
    k_range: range = range(2, 8),
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Étape 2 (K-Means uniquement) : teste plusieurs valeurs de k et retourne
    les métriques d'évaluation pour chacune, afin de choisir k "au coude"
    (méthode du coude) ou via le meilleur score de silhouette.

    - Inertie          : somme des distances au carré aux centroïdes
                          (diminue toujours avec k -> chercher le "coude")
    - Silhouette score : entre -1 et 1, mesure la cohésion intra-cluster vs
                          séparation inter-clusters (plus haut = meilleur)
    - Davies-Bouldin    : plus bas = meilleur (clusters compacts et séparés)

    Returns
    -------
    DataFrame indexé par k avec les colonnes [inertia, silhouette, davies_bouldin]
    """
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        results.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X, labels),
                "davies_bouldin": davies_bouldin_score(X, labels),
            }
        )
    df_scores = pd.DataFrame(results).set_index("k")
    best_k = df_scores["silhouette"].idxmax()
    logger.info(
        "Meilleur k selon silhouette : %d (score=%.3f)", best_k, df_scores.loc[best_k, "silhouette"]
    )
    return df_scores


# ------------------------------------------------------------------------- #
# 3. Classe principale : EnvironmentalClusterer
# ------------------------------------------------------------------------- #
@dataclass
class EnvironmentalClusterer:
    """
    Wrapper unifié pour clusteriser les communes avec K-Means et/ou DBSCAN,
    et associer des labels métier lisibles (ex : "Critique", "Modéré", "Bon")
    aux clusters obtenus.

    Attributes
    ----------
    feature_cols : colonnes utilisées pour le clustering
    scaler       : StandardScaler ajusté lors du fit
    kmeans_model : modèle K-Means ajusté (None avant fit_kmeans)
    dbscan_model : modèle DBSCAN ajusté (None avant fit_dbscan)
    """

    feature_cols: list[str]
    scaler: Optional[StandardScaler] = field(default=None, repr=False)
    kmeans_model: Optional[KMeans] = field(default=None, repr=False)
    dbscan_model: Optional[DBSCAN] = field(default=None, repr=False)

    # -- K-Means ----------------------------------------------------------- #
    def fit_kmeans(
        self, df: pd.DataFrame, n_clusters: int = 3, random_state: int = 42
    ) -> pd.DataFrame:
        """
        Ajuste un K-Means avec n_clusters clusters (par défaut 3, cohérent
        avec la typologie CRITIQUE / MODÉRÉ / BON du projet).

        Returns
        -------
        Le DataFrame d'entrée enrichi d'une colonne 'cluster_kmeans'
        """
        X, self.scaler = prepare_features(df, self.feature_cols)
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = self.kmeans_model.fit_predict(X)

        out = df.copy()
        out["cluster_kmeans"] = labels
        out["cluster_kmeans"] = self._label_clusters_by_severity(out, "cluster_kmeans")

        sil = silhouette_score(X, labels)
        logger.info("K-Means (k=%d) ajusté — silhouette=%.3f", n_clusters, sil)
        return out

    # -- DBSCAN -------------------------------------------------------------#
    def fit_dbscan(
        self, df: pd.DataFrame, eps: float = 0.8, min_samples: int = 3
    ) -> pd.DataFrame:
        """
        Ajuste un DBSCAN. Contrairement à K-Means, DBSCAN peut classer des
        points comme "bruit" (label = -1), ce qui correspond ici à des
        communes dont le profil ne ressemble à aucun groupe dense
        -> intéressant pour repérer des cas atypiques à investiguer.

        Parameters
        ----------
        eps : rayon de voisinage (à ajuster selon la densité des données ;
              utiliser un k-distance plot si besoin d'affiner)
        min_samples : nombre minimal de points pour former une zone dense

        Returns
        -------
        Le DataFrame d'entrée enrichi d'une colonne 'cluster_dbscan'
        (-1 = outlier / bruit)
        """
        X, self.scaler = prepare_features(df, self.feature_cols)
        self.dbscan_model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = self.dbscan_model.fit_predict(X)

        out = df.copy()
        out["cluster_dbscan"] = labels

        n_outliers = int((labels == -1).sum())
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        logger.info(
            "DBSCAN ajusté — %d clusters trouvés, %d communes classées bruit/outlier",
            n_clusters,
            n_outliers,
        )
        return out

    # -- Labellisation métier ---------------------------------------------- #
    def _label_clusters_by_severity(self, df: pd.DataFrame, cluster_col: str) -> pd.Series:
        """
        Transforme les labels numériques K-Means (0, 1, 2, ...) en labels
        métier ordonnés selon la sévérité moyenne du score JE par cluster,
        pour que le cluster le plus pollué/défavorisé soit toujours nommé
        "CRITIQUE", peu importe l'ordre attribué arbitrairement par K-Means.

        Nécessite que 'score_je' fasse partie de feature_cols.
        """
        if "score_je" not in self.feature_cols:
            # Pas de score JE disponible -> on garde les labels numériques
            return df[cluster_col]

        severity_order = (
            df.groupby(cluster_col)["score_je"].mean().sort_values(ascending=False).index.tolist()
        )
        n = len(severity_order)
        base_labels = ["CRITIQUE", "MODÉRÉ", "BON"] if n <= 3 else [f"Cluster {i}" for i in range(n)]
        mapping = {cluster_id: base_labels[i] for i, cluster_id in enumerate(severity_order)}
        return df[cluster_col].map(mapping)

    # -- Évaluation ---------------------------------------------------------#
    def evaluate(self, df: pd.DataFrame, cluster_col: str) -> dict:
        """
        Calcule silhouette score et Davies-Bouldin pour un clustering donné.
        Ignore automatiquement les points de bruit DBSCAN (label -1).
        """
        X, _ = prepare_features(df, self.feature_cols, scale=True)
        labels = df[cluster_col].to_numpy()

        mask = labels != -1 if cluster_col == "cluster_dbscan" else np.ones(len(labels), dtype=bool)
        if len(set(labels[mask])) < 2:
            logger.warning("Impossible d'évaluer : moins de 2 clusters valides")
            return {"silhouette": None, "davies_bouldin": None}

        return {
            "silhouette": silhouette_score(X[mask], labels[mask]),
            "davies_bouldin": davies_bouldin_score(X[mask], labels[mask]),
        }

    # -- Sauvegarde / chargement -------------------------------------------#
    def save(self, path: str | Path, model: str = "kmeans") -> None:
        """Sauvegarde le modèle (kmeans ou dbscan) + le scaler avec joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "model": self.kmeans_model if model == "kmeans" else self.dbscan_model,
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
        }
        joblib.dump(obj, path)
        logger.info("Modèle '%s' sauvegardé -> %s", model, path)

    @classmethod
    def load(cls, path: str | Path, model: str = "kmeans") -> "EnvironmentalClusterer":
        """Recharge un clusterer précédemment sauvegardé."""
        obj = joblib.load(path)
        instance = cls(feature_cols=obj["feature_cols"], scaler=obj["scaler"])
        if model == "kmeans":
            instance.kmeans_model = obj["model"]
        else:
            instance.dbscan_model = obj["model"]
        return instance


# ------------------------------------------------------------------------- #
# 4. Exemple d'utilisation (exécution directe du script)
# ------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Jeu de données factice reproduisant l'échelle des résultats réels du projet
    demo = pd.DataFrame(
        {
            "commune": ["Le Havre", "Rouen", "Caen", "Évreux", "Cherbourg", "Dieppe"],
            "score_je": [0.9041, 0.5451, 0.1771, 0.42, 0.31, 0.55],
            "no2_moyen": [38.2, 27.5, 14.1, 22.0, 18.4, 25.9],
            "taux_pauvrete": [21.4, 15.2, 9.8, 13.1, 11.0, 16.7],
        }
    )

    clusterer = EnvironmentalClusterer(
        feature_cols=["score_je", "no2_moyen", "taux_pauvrete"]
    )

    print("=== Recherche du k optimal ===")
    print(find_optimal_k(prepare_features(demo, clusterer.feature_cols)[0], k_range=range(2, 5)))

    print("\n=== K-Means (k=3) ===")
    result_km = clusterer.fit_kmeans(demo, n_clusters=3)
    print(result_km[["commune", "score_je", "cluster_kmeans"]])

    print("\n=== DBSCAN ===")
    result_db = clusterer.fit_dbscan(demo, eps=1.2, min_samples=2)
    print(result_db[["commune", "score_je", "cluster_dbscan"]])