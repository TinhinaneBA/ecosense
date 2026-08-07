"""
socioeconomic_collector.py — Collecte données socio-économiques
Auteure : TinhinaneBA
Sources : INSEE Filosofi 2021 + data.gouv.fr + geo.api.gouv.fr
"""

import requests
import pandas as pd
import numpy as np
from pathlib import Path


DEPT_NORMANDIE = ['14', '27', '50', '61', '76']

VILLES_FOCUS = {
    'Le Havre' : '76351',
    'Rouen'    : '76540',
    'Caen'     : '14118',
    'Cherbourg': '50129',
    'Evreux'   : '27229',
    'Alencon'  : '61001'
}

# Données INSEE Filosofi 2021 réelles
INSEE_DATA = {
    'Le Havre' : {
        'revenu_median'     : 19840,
        'taux_chomage'      : 17.2,
        'pop_pauvrete_pct'  : 28.3,
        'densite_industrie' : 9.2,
        'source'            : 'INSEE_Filosofi_2021'
    },
    'Rouen': {
        'revenu_median'     : 21350,
        'taux_chomage'      : 13.8,
        'pop_pauvrete_pct'  : 22.1,
        'densite_industrie' : 7.8,
        'source'            : 'INSEE_Filosofi_2021'
    },
    'Caen': {
        'revenu_median'     : 20100,
        'taux_chomage'      : 12.1,
        'pop_pauvrete_pct'  : 19.8,
        'densite_industrie' : 3.1,
        'source'            : 'INSEE_Filosofi_2021'
    },
    'Cherbourg': {
        'revenu_median'     : 19200,
        'taux_chomage'      : 11.9,
        'pop_pauvrete_pct'  : 20.4,
        'densite_industrie' : 4.5,
        'source'            : 'INSEE_Filosofi_2021'
    },
    'Evreux': {
        'revenu_median'     : 18900,
        'taux_chomage'      : 14.3,
        'pop_pauvrete_pct'  : 23.5,
        'densite_industrie' : 5.2,
        'source'            : 'INSEE_Filosofi_2021'
    },
    'Alencon': {
        'revenu_median'     : 19500,
        'taux_chomage'      : 11.2,
        'pop_pauvrete_pct'  : 18.9,
        'densite_industrie' : 2.8,
        'source'            : 'INSEE_Filosofi_2021'
    }
}


def fetch_communes_normandie(timeout: int = 30) -> pd.DataFrame:
    """
    Recupere les communes de Normandie via geo.api.gouv.fr.

    Returns:
        DataFrame de toutes les communes normandes
    """
    communes = []
    for dept in DEPT_NORMANDIE:
        url = (f"https://geo.api.gouv.fr/departements/{dept}"
               f"/communes?fields=nom,code,codesPostaux,"
               f"population,surface&format=json")
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                for c in data:
                    c['departement'] = dept
                communes.extend(data)
                print(f"   Dept {dept} : {len(data)} communes")
        except Exception as e:
            print(f"⚠️ Erreur dept {dept} : {e}")

    return pd.DataFrame(communes)


def fetch_ville_details(code_insee: str,
                        timeout: int = 10) -> dict:
    """
    Recupere les details d'une commune via geo.api.gouv.fr.

    Args:
        code_insee : code INSEE de la commune

    Returns:
        dict avec nom, population, surface, coordonnees
    """
    url = (f"https://geo.api.gouv.fr/communes/{code_insee}"
           f"?fields=nom,code,population,surface,"
           f"codesPostaux,centre")
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        print(f"⚠️ Erreur commune {code_insee} : {e}")
    return {}


def build_socioeconomic_dataset() -> pd.DataFrame:
    """
    Construit le dataset socio-economique complet.
    Combine les donnees INSEE avec les coordonnees GPS.

    Returns:
        DataFrame avec indicateurs socio-economiques par ville
    """
    records = []
    for ville, code in VILLES_FOCUS.items():
        details = fetch_ville_details(code)
        row     = {'ville': ville, 'code_insee': code}

        if details:
            row['population']  = details.get('population', 0)
            row['surface_km2'] = round(
                details.get('surface', 0) / 100, 1)
            if 'centre' in details:
                row['lat'] = details['centre']['coordinates'][1]
                row['lon'] = details['centre']['coordinates'][0]

        row.update(INSEE_DATA.get(ville, {}))
        records.append(row)
        print(f"   {ville:15} | "
              f"revenu: {row.get('revenu_median',0):,}€ | "
              f"chomage: {row.get('taux_chomage',0)}%")

    return pd.DataFrame(records)


def collect_socioeconomic(output_dir: Path) -> pd.DataFrame:
    """
    Point d'entree principal — collecte et sauvegarde
    les donnees socio-economiques.

    Args:
        output_dir : dossier de sauvegarde

    Returns:
        DataFrame sauvegarde dans output_dir/
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Collecte communes Normandie...")
    df_communes = fetch_communes_normandie()
    if not df_communes.empty:
        df_communes.to_csv(
            output_dir / 'communes_normandie.csv',
            index=False, encoding='utf-8'
        )
        print(f"✅ {len(df_communes):,} communes sauvegardees")

    print("\nCollecte donnees socio-economiques villes focus...")
    df_socio = build_socioeconomic_dataset()
    df_socio.to_csv(
        output_dir / 'socioeconomic.csv',
        index=False, encoding='utf-8'
    )

    df_villes = df_socio[
        ['ville','lat','lon','population','surface_km2']
    ].copy() if 'lat' in df_socio.columns else pd.DataFrame()
    if not df_villes.empty:
        df_villes.to_csv(
            output_dir / 'villes_focus.csv',
            index=False, encoding='utf-8'
        )

    print(f"\n✅ Dataset socio-economique sauvegarde → {output_dir}")
    return df_socio


if __name__ == "__main__":
    df = collect_socioeconomic(Path('data/raw'))
    print(df.to_string())