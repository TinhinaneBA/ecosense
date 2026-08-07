"""
================================================================================
EcoSense — Module de Prévision (Time Series Forecasting)
================================================================================
Prévoit l'évolution des niveaux de pollution (NO2) à partir de séries
temporelles, avec deux approches complémentaires :

    - SARIMA   : modèle statistique classique (AR + différenciation +
                 saisonnalité). Résultat de référence du projet : MAE=3.20 µg/m³
                 (meilleur modèle retenu en notebook 04).
    - Prophet  : modèle additif de Facebook, robuste aux données manquantes
                 et aux jours fériés. Résultat de référence : MAE=6.72 µg/m³.

Le module inclut aussi le test de stationnarité (ADF), préalable obligatoire
avant d'ajuster un SARIMA.

Auteur : Tinhinane — EcoSense (M2 IWOCS, Université Le Havre Normandie)
================================================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.stattools import adfuller

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    SARIMA_AVAILABLE = True
except ImportError:
    SARIMA_AVAILABLE = False

try:
    from prophet import Prophet

    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("ecosense.forecasting")


# ------------------------------------------------------------------------- #
# 1. Test de stationnarité (préalable au SARIMA)
# ------------------------------------------------------------------------- #
def check_stationarity(series: pd.Series, alpha: float = 0.05) -> dict:
    """
    Étape 1 : test de Dickey-Fuller augmenté (ADF).

    SARIMA suppose une série stationnaire (moyenne et variance constantes
    dans le temps) après différenciation. Ce test permet de vérifier si
    une différenciation est nécessaire (paramètre 'd' de SARIMA).

    Hypothèse nulle (H0) : la série N'EST PAS stationnaire (racine unitaire).
    Si p-value < alpha -> on rejette H0 -> la série EST stationnaire.

    Returns
    -------
    dict avec adf_stat, p_value, is_stationary, n_lags_used, critical_values
    """
    result = adfuller(series.dropna())
    is_stationary = result[1] < alpha

    logger.info(
        "ADF test : statistique=%.3f, p-value=%.4f -> %s",
        result[0],
        result[1],
        "STATIONNAIRE" if is_stationary else "NON STATIONNAIRE (différenciation requise)",
    )
    return {
        "adf_stat": result[0],
        "p_value": result[1],
        "is_stationary": is_stationary,
        "n_lags_used": result[2],
        "critical_values": result[4],
    }


# ------------------------------------------------------------------------- #
# 2. Split train / test chronologique
# ------------------------------------------------------------------------- #
def train_test_split_ts(series: pd.Series, test_size: float = 0.2) -> tuple[pd.Series, pd.Series]:
    """
    Étape 2 : découpe chronologique (PAS de shuffle — on prédit le futur
    à partir du passé, jamais l'inverse).

    Parameters
    ----------
    test_size : proportion des données réservées au test (fin de série)
    """
    n_test = int(len(series) * test_size)
    train, test = series.iloc[:-n_test], series.iloc[-n_test:]
    logger.info("Split : %d points train / %d points test", len(train), len(test))
    return train, test


def _evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcule MAE et RMSE — métriques utilisées pour comparer les modèles du projet."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


# ------------------------------------------------------------------------- #
# 3. SARIMA
# ------------------------------------------------------------------------- #
@dataclass
class SARIMAForecaster:
    """
    Wrapper autour de statsmodels SARIMAX.

    order : (p, d, q) — composante ARIMA non saisonnière
    seasonal_order : (P, D, Q, s) — composante saisonnière
        s=7  -> saisonnalité hebdomadaire (typique pour la pollution urbaine :
                moins de trafic le week-end)
        s=365 -> saisonnalité annuelle (chauffage l'hiver, etc.)
    """

    order: tuple[int, int, int] = (1, 1, 1)
    seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 7)
    model_fit: Optional[object] = field(default=None, repr=False)

    def fit(self, train: pd.Series) -> "SARIMAForecaster":
        if not SARIMA_AVAILABLE:
            raise ImportError("statsmodels non installé : pip install statsmodels")

        model = SARIMAX(
            train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.model_fit = model.fit(disp=False)
        logger.info(
            "SARIMA%s x %s ajusté — AIC=%.1f", self.order, self.seasonal_order, self.model_fit.aic
        )
        return self

    def predict(self, n_periods: int) -> pd.Series:
        """Prévoit n_periods pas dans le futur au-delà des données d'entraînement."""
        if self.model_fit is None:
            raise RuntimeError("Le modèle doit être ajusté avec .fit() avant de prédire")
        forecast = self.model_fit.forecast(steps=n_periods)
        return forecast

    def evaluate(self, test: pd.Series) -> dict:
        """Évalue le modèle sur un jeu de test (MAE, RMSE)."""
        preds = self.predict(len(test))
        metrics = _evaluate_forecast(test.to_numpy(), preds.to_numpy())
        logger.info("SARIMA — MAE=%.2f, RMSE=%.2f", metrics["mae"], metrics["rmse"])
        return metrics


# ------------------------------------------------------------------------- #
# 4. Prophet
# ------------------------------------------------------------------------- #
@dataclass
class ProphetForecaster:
    """
    Wrapper autour de Prophet (Facebook/Meta).

    Prophet attend un DataFrame avec exactement 2 colonnes : 'ds' (date) et
    'y' (valeur). Il gère nativement les tendances non linéaires, la
    saisonnalité multiple (hebdo + annuelle) et les points manquants.
    """

    yearly_seasonality: bool = True
    weekly_seasonality: bool = True
    daily_seasonality: bool = False
    model: Optional[object] = field(default=None, repr=False)

    @staticmethod
    def _to_prophet_format(series: pd.Series) -> pd.DataFrame:
        """Convertit une Series pandas indexée par date en format attendu par Prophet."""
        df = series.reset_index()
        df.columns = ["ds", "y"]
        return df

    def fit(self, train: pd.Series) -> "ProphetForecaster":
        if not PROPHET_AVAILABLE:
            raise ImportError("prophet non installé : pip install prophet")

        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
        )
        self.model.fit(self._to_prophet_format(train))
        logger.info("Prophet ajusté sur %d points", len(train))
        return self

    def predict(self, n_periods: int, freq: str = "D") -> pd.DataFrame:
        """
        Retourne le DataFrame complet des prévisions Prophet, incluant
        les intervalles de confiance (yhat_lower, yhat_upper).
        """
        if self.model is None:
            raise RuntimeError("Le modèle doit être ajusté avec .fit() avant de prédire")
        future = self.model.make_future_dataframe(periods=n_periods, freq=freq)
        return self.model.predict(future)

    def evaluate(self, train: pd.Series, test: pd.Series, freq: str = "D") -> dict:
        """Évalue sur les n derniers points correspondant au test."""
        forecast = self.predict(len(test), freq=freq)
        preds = forecast.set_index("ds")["yhat"].iloc[-len(test):]
        metrics = _evaluate_forecast(test.to_numpy(), preds.to_numpy())
        logger.info("Prophet — MAE=%.2f, RMSE=%.2f", metrics["mae"], metrics["rmse"])
        return metrics


# ------------------------------------------------------------------------- #
# 5. Comparaison de modèles
# ------------------------------------------------------------------------- #
def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """
    Compare plusieurs modèles sur la base de leur MAE et désigne le meilleur.

    Parameters
    ----------
    results : dict {nom_du_modele: {"mae": ..., "rmse": ...}}
        ex : {"SARIMA": {"mae": 3.20, "rmse": 4.1}, "Prophet": {"mae": 6.72, "rmse": 8.9}}

    Returns
    -------
    DataFrame trié par MAE croissant (le meilleur modèle en premier)
    """
    df = pd.DataFrame(results).T.sort_values("mae")
    best = df.index[0]
    logger.info("Meilleur modèle : %s (MAE=%.2f)", best, df.loc[best, "mae"])
    return df


# ------------------------------------------------------------------------- #
# 6. Exemple d'utilisation
# ------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Série factice reproduisant l'ordre de grandeur des données NO2 réelles
    rng = pd.date_range("2024-01-01", periods=365, freq="D")
    np.random.seed(42)
    seasonal = 10 * np.sin(2 * np.pi * rng.dayofyear / 365)
    weekly = np.where(rng.dayofweek < 5, 5, -3)  # + pollué en semaine
    noise = np.random.normal(0, 2, len(rng))
    values = 25 + seasonal + weekly + noise
    demo_series = pd.Series(values, index=rng, name="no2")

    print("=== Test de stationnarité ===")
    check_stationarity(demo_series)

    train, test = train_test_split_ts(demo_series, test_size=0.1)

    print("\n=== SARIMA ===")
    sarima = SARIMAForecaster(order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)).fit(train)
    sarima_metrics = sarima.evaluate(test)

    results_summary = {"SARIMA": sarima_metrics}

    if PROPHET_AVAILABLE:
        print("\n=== Prophet ===")
        prophet = ProphetForecaster().fit(train)
        prophet_metrics = prophet.evaluate(train, test)
        results_summary["Prophet"] = prophet_metrics
    else:
        logger.warning("Prophet non disponible dans cet environnement — comparaison SARIMA seule")

    print("\n=== Comparaison des modèles ===")
    print(compare_models(results_summary))