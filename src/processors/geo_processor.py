"""
geo_processor.py — Traitement géospatial des données
Auteure : TinhinaneBA
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler


def compute_justice_env_score(df_air: pd.DataFrame,
                              df_socio: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule le Score de Justice Environnementale (JE) par ville.

    Formule :
    Score JE = 0.35 * pollution + 0.25 * vulnerabilite
             + 0.25 * revenu_inversé + 0.15 * industrie

    Score proche de 1 = situation critique
    Score proche de 0 = situation favorable

    Args:
        df_air   : DataFrame qualite de l'air (agrege par ville)
        df_socio : DataFrame indicateurs socio-economiques

    Returns:
        DataFrame avec scores par ville
    """
    # Agreger la qualite de l'air par ville
    air_agg = df_air.groupby('ville').agg(
        NO2_mean  = ('NO2_ug_m3',  'mean'),
        PM25_mean = ('PM25_ug_m3', 'mean'),
        IQA_mean  = ('IQA',        'mean'),
        n_depass  = ('NO2_ug_m3',  lambda x: (x > 40).sum())
    ).reset_index()

    df = air_agg.merge(df_socio, on='ville')
    scaler = MinMaxScaler()

    # Composantes du score
    df['score_pollution'] = scaler.fit_transform(
        df[['NO2_mean']]).flatten()

    df['score_vulnerabilite'] = scaler.fit_transform(
        df[['pop_pauvrete_pct']]).flatten()

    df['score_industrie'] = scaler.fit_transform(
        df[['densite_industrie']]).flatten()

    df['score_revenu_inv'] = 1 - scaler.fit_transform(
        df[['revenu_median']]).flatten()

    # Score composite
    df['score_JE'] = (
        0.35 * df['score_pollution']     +
        0.25 * df['score_vulnerabilite'] +
        0.25 * df['score_revenu_inv']    +
        0.15 * df['score_industrie']
    ).round(4)

    # Categorie
    df['categorie_JE'] = df['score_JE'].apply(
        lambda s: 'CRITIQUE' if s > 0.6
        else 'MODERE' if s > 0.35
        else 'BON'
    )

    return df.sort_values('score_JE', ascending=False)


def compute_city_correlations(df_main: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule les correlations entre pollution et indicateurs sociaux.

    Args:
        df_main : DataFrame avec toutes les variables

    Returns:
        DataFrame de correlations
    """
    cols = ['NO2_mean', 'PM25_mean', 'revenu_median',
            'taux_chomage', 'pop_pauvrete_pct', 'densite_industrie']
    available = [c for c in cols if c in df_main.columns]
    return df_main[available].corr().round(4)


def add_seasonal_features(df: pd.DataFrame,
                          date_col: str = 'date') -> pd.DataFrame:
    """
    Ajoute des features temporelles et saisonnieres.

    Args:
        df       : DataFrame avec colonne date
        date_col : nom de la colonne date

    Returns:
        DataFrame enrichi avec features temporelles
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    df['year']       = df[date_col].dt.year
    df['month']      = df[date_col].dt.month
    df['dayofweek']  = df[date_col].dt.dayofweek
    df['quarter']    = df[date_col].dt.quarter
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['is_winter']  = df['month'].isin([12, 1, 2]).astype(int)
    df['is_summer']  = df['month'].isin([6, 7, 8]).astype(int)

    # Saisonnalite cyclique (meilleure representation pour ML)
    df['month_sin']  = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos']  = np.cos(2 * np.pi * df['month'] / 12)
    df['dow_sin']    = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dow_cos']    = np.cos(2 * np.pi * df['dayofweek'] / 7)

    return df


def build_ml_dataset(df_air: pd.DataFrame,
                     df_meteo: pd.DataFrame,
                     df_socio: pd.DataFrame,
                     target: str = 'NO2_ug_m3') -> pd.DataFrame:
    """
    Construit le dataset ML complet pour la prediction de pollution.

    Args:
        df_air   : donnees qualite de l'air
        df_meteo : donnees meteo
        df_socio : donnees socio-economiques
        target   : variable cible

    Returns:
        DataFrame pret pour l'entrainement ML
    """
    # Merge air + meteo
    df = df_air.merge(
        df_meteo[['date', 'ville', 'temp_celsius',
                  'humidity_pct', 'wind_speed_ms',
                  'precipitation_mm', 'pressure_hpa']],
        on=['date', 'ville'], how='left'
    )

    # Merge socio-economique
    df = df.merge(df_socio, on='ville', how='left')

    # Ajouter features temporelles
    df = add_seasonal_features(df)

    # Supprimer les lignes avec target manquant
    df = df.dropna(subset=[target])

    print(f"✅ Dataset ML construit : {df.shape}")
    print(f"   Target : {target}")
    print(f"   Lignes : {len(df):,}")

    return df


def save_processed_data(df: pd.DataFrame,
                        filename: str,
                        output_dir: Path) -> None:
    """
    Sauvegarde un DataFrame dans le dossier processed.

    Args:
        df         : DataFrame a sauvegarder
        filename   : nom du fichier (sans extension)
        output_dir : dossier de sortie
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f'{filename}.csv'
    df.to_csv(path, index=False, encoding='utf-8')
    print(f"✅ Sauvegarde → {path} ({len(df):,} lignes)")


if __name__ == "__main__":
    from pathlib import Path

    raw  = Path('data/raw')
    proc = Path('data/processed')

    df_air   = pd.read_csv(raw / 'air_quality.csv',
                           parse_dates=['date'])
    df_socio = pd.read_csv(raw / 'socioeconomic.csv')
    df_meteo = pd.read_csv(raw / 'weather.csv',
                           parse_dates=['date'])

    df_scored = compute_justice_env_score(df_air, df_socio)
    print(df_scored[['ville', 'score_JE', 'categorie_JE']].to_string())
    save_processed_data(df_scored, 'cities_scored', proc)