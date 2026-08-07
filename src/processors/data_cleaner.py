"""
data_cleaner.py — Nettoyage et validation des données
Auteure : TinhinaneBA
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path


# Seuils de validation
SEUILS_VALIDES = {
    'NO2_ug_m3'       : (0, 400),
    'PM25_ug_m3'      : (0, 300),
    'PM10_ug_m3'      : (0, 600),
    'O3_ug_m3'        : (0, 400),
    'temp_celsius'    : (-20, 45),
    'humidity_pct'    : (0, 100),
    'wind_speed_ms'   : (0, 60),
    'precipitation_mm': (0, 200),
    'pressure_hpa'    : (900, 1100)
}


def validate_ranges(df: pd.DataFrame,
                    col_ranges: dict = None) -> pd.DataFrame:
    """
    Valide et filtre les valeurs hors bornes.

    Args:
        df         : DataFrame a valider
        col_ranges : dict {colonne: (min, max)}

    Returns:
        DataFrame nettoye
    """
    if col_ranges is None:
        col_ranges = SEUILS_VALIDES

    df = df.copy()
    for col, (vmin, vmax) in col_ranges.items():
        if col in df.columns:
            n_before = df[col].notna().sum()
            df[col]  = df[col].where(
                (df[col] >= vmin) & (df[col] <= vmax), np.nan
            )
            n_after  = df[col].notna().sum()
            if n_before != n_after:
                print(f"   {col}: {n_before - n_after} valeurs "
                      f"hors bornes remplacees par NaN")
    return df


def handle_missing_values(df: pd.DataFrame,
                          strategy: str = 'interpolate',
                          numeric_cols: list = None) -> pd.DataFrame:
    """
    Gere les valeurs manquantes.

    Args:
        df           : DataFrame
        strategy     : 'interpolate', 'ffill', 'mean', 'drop'
        numeric_cols : colonnes numeriques a traiter

    Returns:
        DataFrame avec valeurs manquantes traitees
    """
    df = df.copy()
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    n_missing = df[numeric_cols].isna().sum().sum()
    if n_missing == 0:
        print("✅ Aucune valeur manquante detectee")
        return df

    print(f"   {n_missing} valeurs manquantes trouvees")

    if strategy == 'interpolate':
        df[numeric_cols] = df[numeric_cols].interpolate(
            method='linear', limit_direction='both'
        )
    elif strategy == 'ffill':
        df[numeric_cols] = df[numeric_cols].ffill().bfill()
    elif strategy == 'mean':
        for col in numeric_cols:
            df[col].fillna(df[col].mean(), inplace=True)
    elif strategy == 'drop':
        df.dropna(subset=numeric_cols, inplace=True)

    remaining = df[numeric_cols].isna().sum().sum()
    print(f"✅ Valeurs manquantes apres traitement : {remaining}")
    return df


def remove_duplicates(df: pd.DataFrame,
                      subset: list = None) -> pd.DataFrame:
    """
    Supprime les doublons.

    Args:
        df     : DataFrame
        subset : colonnes pour identifier les doublons

    Returns:
        DataFrame sans doublons
    """
    n_before = len(df)
    df       = df.drop_duplicates(subset=subset, keep='first')
    n_after  = len(df)
    if n_before != n_after:
        print(f"   {n_before - n_after} doublons supprimes")
    else:
        print("✅ Aucun doublon detecte")
    return df


def clean_air_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline de nettoyage specifique aux donnees air quality.

    Args:
        df : DataFrame brut qualite de l'air

    Returns:
        DataFrame nettoye et valide
    """
    print("Nettoyage donnees qualite de l'air...")
    df = df.copy()

    # Convertir la date
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])

    # Supprimer les doublons
    df = remove_duplicates(df, subset=['date', 'ville'])

    # Valider les plages
    df = validate_ranges(df)

    # Gerer les valeurs manquantes par interpolation
    num_cols = ['NO2_ug_m3', 'PM25_ug_m3', 'PM10_ug_m3', 'O3_ug_m3']
    df = handle_missing_values(df, strategy='interpolate',
                               numeric_cols=num_cols)

    # Arrondir
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].round(2)

    print(f"✅ {len(df):,} lignes propres")
    return df


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline de nettoyage specifique aux donnees meteo.

    Args:
        df : DataFrame brut meteo

    Returns:
        DataFrame nettoye
    """
    print("Nettoyage donnees meteo...")
    df = df.copy()

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])

    df = remove_duplicates(df, subset=['date', 'ville'])
    df = validate_ranges(df)

    num_cols = ['temp_celsius', 'humidity_pct',
                'wind_speed_ms', 'precipitation_mm', 'pressure_hpa']
    df = handle_missing_values(df, strategy='interpolate',
                               numeric_cols=num_cols)

    print(f"✅ {len(df):,} lignes propres")
    return df


def clean_text_nlp(text: str,
                   stopwords: set = None) -> str:
    """
    Nettoie un texte pour l'analyse NLP.

    Args:
        text      : texte brut
        stopwords : ensemble de mots a supprimer

    Returns:
        texte nettoye
    """
    if stopwords is None:
        stopwords = {
            'le', 'la', 'les', 'de', 'du', 'des', 'un', 'une',
            'et', 'en', 'au', 'aux', 'a', 'par', 'sur', 'dans',
            'est', 'sont', 'que', 'qui', 'ce', 'se', 'sa', 'son',
            'nous', 'vous', 'ils', 'elle', 'notre', 'leur', 'plus',
            'pas', 'ne', 'si', 'mais', 'ou', 'car', 'comme', 'il'
        }

    text = text.lower()
    text = re.sub(r'[^a-zàâäéèêëîïôùûüç\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [w for w in text.split()
              if w not in stopwords and len(w) > 2]
    return ' '.join(tokens)


def run_full_cleaning_pipeline(raw_dir: Path,
                               processed_dir: Path) -> dict:
    """
    Lance le pipeline complet de nettoyage sur tous les datasets.

    Args:
        raw_dir       : dossier des donnees brutes
        processed_dir : dossier de sortie

    Returns:
        dict avec les DataFrames nettoyes
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # Air quality
    air_path = raw_dir / 'air_quality.csv'
    if air_path.exists():
        df_air = pd.read_csv(air_path, parse_dates=['date'])
        df_air = clean_air_quality(df_air)
        df_air.to_csv(processed_dir / 'air_quality_clean.csv',
                      index=False)
        results['air_quality'] = df_air

    # Meteo
    weather_path = raw_dir / 'weather.csv'
    if weather_path.exists():
        df_weather = pd.read_csv(weather_path, parse_dates=['date'])
        df_weather = clean_weather(df_weather)
        df_weather.to_csv(processed_dir / 'weather_clean.csv',
                          index=False)
        results['weather'] = df_weather

    print(f"\n✅ Pipeline nettoyage termine — {len(results)} datasets")
    return results


if __name__ == "__main__":
    run_full_cleaning_pipeline(
        Path('data/raw'),
        Path('data/processed')
    )