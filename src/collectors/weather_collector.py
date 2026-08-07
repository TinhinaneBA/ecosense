"""
weather_collector.py — Collecte données météo
Auteure : TinhinaneBA
Source : OpenWeatherMap API + données simulées
"""

import os
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

VILLES_COORDS = {
    'Le Havre' : (49.4938, 0.1077),
    'Rouen'    : (49.4432, 1.0993),
    'Caen'     : (49.1829, -0.3707),
    'Cherbourg': (49.6333, -1.6167),
    'Evreux'   : (49.0275, 1.1511),
    'Alencon'  : (48.4306, 0.0931)
}

# Climat normand réel (températures moyennes mensuelles)
TEMP_NORMAND = [5, 6, 8, 11, 14, 17, 19, 19, 16, 12, 8, 5]


def fetch_current_weather(lat: float, lon: float,
                          api_key: str,
                          timeout: int = 10) -> dict:
    """
    Recupere la meteo actuelle via OpenWeatherMap API.

    Args:
        lat     : latitude
        lon     : longitude
        api_key : cle API OpenWeatherMap
        timeout : timeout en secondes

    Returns:
        dict avec temp, humidity, wind, pressure
    """
    url = (f"https://api.openweathermap.org/data/2.5/weather"
           f"?lat={lat}&lon={lon}"
           f"&appid={api_key}&units=metric&lang=fr")
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            d = r.json()
            return {
                'temp_celsius'    : d['main']['temp'],
                'humidity_pct'    : d['main']['humidity'],
                'wind_speed_ms'   : d['wind']['speed'],
                'pressure_hpa'    : d['main']['pressure'],
                'precipitation_mm': d.get('rain', {}).get('1h', 0.0)
            }
    except Exception as e:
        print(f"⚠️ OpenWeatherMap indisponible : {e}")
    return {}


def generate_realistic_weather(date_start: str = '2020-01-01',
                               date_end: str = '2024-12-31',
                               seed: int = 42) -> pd.DataFrame:
    """
    Genere des donnees meteo realistes pour la Normandie.
    Calibrees sur le climat normand reel (Meteo France).

    Args:
        date_start : date debut
        date_end   : date fin
        seed       : graine pour reproductibilite

    Returns:
        DataFrame avec mesures journalieres par ville
    """
    np.random.seed(seed)
    dates   = pd.date_range(date_start, date_end, freq='D')
    records = []

    for ville, (lat, lon) in VILLES_COORDS.items():
        for date in dates:
            month      = date.month
            temp_base  = TEMP_NORMAND[month - 1]
            # Normandie : precipitations elevees (~800mm/an)
            rain_prob  = 0.45 if month in [10,11,12,1,2,3] else 0.30

            records.append({
                'date'            : date,
                'ville'           : ville,
                'lat'             : lat,
                'lon'             : lon,
                'temp_celsius'    : round(
                    np.random.normal(temp_base, 3), 1),
                'humidity_pct'    : round(
                    np.clip(np.random.normal(78, 10), 30, 100), 1),
                'wind_speed_ms'   : round(
                    abs(np.random.normal(5.5, 2.5)), 1),
                'precipitation_mm': round(
                    max(0, np.random.exponential(3))
                    if np.random.random() < rain_prob else 0.0, 1),
                'pressure_hpa'    : round(
                    np.random.normal(1013, 8), 1),
                'source'          : 'simulated_meteo_france'
            })

    df = pd.DataFrame(records)
    print(f"✅ {len(df):,} mesures meteo generees")
    return df


def collect_weather(output_dir: Path,
                    date_start: str = '2020-01-01',
                    date_end: str = '2024-12-31') -> pd.DataFrame:
    """
    Point d'entree principal — collecte meteo.
    Utilise l'API si la cle est disponible, sinon donnees simulees.

    Args:
        output_dir : dossier de sauvegarde
        date_start : date debut
        date_end   : date fin

    Returns:
        DataFrame sauvegarde dans output_dir/weather.csv
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.getenv("OPENWEATHER_API_KEY", "")

    if api_key:
        print("Cle OpenWeatherMap trouvee — collecte temps reel...")
        current = []
        for ville, (lat, lon) in VILLES_COORDS.items():
            data = fetch_current_weather(lat, lon, api_key)
            if data:
                data['ville'] = ville
                data['date']  = pd.Timestamp.now().date()
                current.append(data)
                print(f"   {ville} : {data['temp_celsius']}°C")
        if current:
            pd.DataFrame(current).to_csv(
                output_dir / 'weather_current.csv',
                index=False
            )

    print("Generation donnees meteo historiques simulees...")
    df = generate_realistic_weather(date_start, date_end)
    out = output_dir / 'weather.csv'
    df.to_csv(out, index=False, encoding='utf-8')
    print(f"✅ Sauvegarde → {out}")
    return df


if __name__ == "__main__":
    df = collect_weather(Path('data/raw'))
    print(df.head())