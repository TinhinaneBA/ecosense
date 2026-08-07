"""
================================================================================
EcoSense — Module de Visualisation Cartographique
================================================================================
Fournit les fonctions Folium utilisées par l'onglet "🗺️ Carte interactive"
du dashboard Streamlit. Trois types de représentation sont proposés,
chacun répondant à un besoin différent :

    - Marqueurs colorés   : vue commune par commune, avec popup détaillé
                             (idéal pour explorer un nombre limité de villes,
                             ex : les 6 villes principales du projet).
    - Choroplèthe          : remplissage des polygones communaux selon le
                             score JE (idéal pour une vue d'ensemble sur les
                             2644 communes, nécessite un GeoJSON des contours).
    - Heatmap de pollution : densité de chaleur pondérée par le niveau de NO2
                             (idéal pour repérer visuellement les zones les
                             plus polluées sans se soucier des limites
                             administratives).

Ce module est conçu pour être appelé directement depuis app/dashboard.py via
streamlit-folium (st_folium ou folium_static).

Auteur : Tinhinane — EcoSense (M2 IWOCS, Université Le Havre Normandie)
================================================================================
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import folium
import pandas as pd
from folium.plugins import HeatMap, MarkerCluster

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("ecosense.visualization.maps")

# Centre par défaut : Normandie (approximativement entre Le Havre, Rouen, Caen)
NORMANDIE_CENTER = (49.2, 0.6)
DEFAULT_ZOOM = 8

# Seuils de sévérité du Score JE, cohérents avec src/models/clustering.py
JE_THRESHOLDS = {"critique": 0.7, "modere": 0.35}

# Palette couleur associée à chaque niveau de sévérité
SEVERITY_COLORS = {
    "CRITIQUE": "#d73027",   # rouge
    "MODÉRÉ": "#fee08b",     # orange/jaune
    "BON": "#1a9850",        # vert
}


# ------------------------------------------------------------------------- #
# 1. Utilitaires
# ------------------------------------------------------------------------- #
def _severity_from_score(score_je: float) -> str:
    """
    Convertit un score JE numérique en catégorie de sévérité, avec les mêmes
    seuils que la labellisation utilisée dans src/models/clustering.py.
    """
    if score_je >= JE_THRESHOLDS["critique"]:
        return "CRITIQUE"
    if score_je >= JE_THRESHOLDS["modere"]:
        return "MODÉRÉ"
    return "BON"


def create_base_map(
    center: tuple[float, float] = NORMANDIE_CENTER,
    zoom_start: int = DEFAULT_ZOOM,
    tiles: str = "CartoDB positron",
) -> folium.Map:
    """
    Étape 1 : crée la carte Folium de base, centrée sur la Normandie.

    Parameters
    ----------
    center : (latitude, longitude) du centre de la carte
    zoom_start : niveau de zoom initial (plus haut = plus zoomé)
    tiles : fond de carte. "CartoDB positron" est épuré et met bien en valeur
            les couleurs de données superposées (recommandé pour un dashboard
            data-viz plutôt que pour une carte touristique).
    """
    m = folium.Map(location=center, zoom_start=zoom_start, tiles=tiles)
    logger.info("Carte de base créée — centre=%s, zoom=%d", center, zoom_start)
    return m


# ------------------------------------------------------------------------- #
# 2. Marqueurs colorés par commune
# ------------------------------------------------------------------------- #
def add_commune_markers(
    m: folium.Map,
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    name_col: str = "commune",
    score_col: str = "score_je",
    popup_extra_cols: Optional[list[str]] = None,
    cluster: bool = False,
) -> folium.Map:
    """
    Étape 2 : ajoute un marqueur circulaire par commune, coloré selon la
    sévérité du score JE (rouge=CRITIQUE, orange=MODÉRÉ, vert=BON), avec un
    popup détaillé au clic.

    Parameters
    ----------
    popup_extra_cols : colonnes additionnelles à afficher dans le popup
        (ex : ["no2_moyen", "taux_pauvrete", "population"])
    cluster : si True, regroupe les marqueurs proches en clusters cliquables
        (utile si on affiche beaucoup de communes plutôt que 6 villes)

    Returns
    -------
    La carte enrichie (modification in-place + retour pour chaînage)
    """
    required = [lat_col, lon_col, name_col, score_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le DataFrame : {missing}")

    target = MarkerCluster().add_to(m) if cluster else m
    popup_extra_cols = popup_extra_cols or []

    for _, row in df.iterrows():
        severity = _severity_from_score(row[score_col])
        color = SEVERITY_COLORS[severity]

        extra_lines = "".join(
            f"<b>{col}:</b> {row[col]}<br>" for col in popup_extra_cols if col in df.columns
        )
        popup_html = (
            f"<b>{row[name_col]}</b><br>"
            f"<b>Score JE:</b> {row[score_col]:.3f} ({severity})<br>"
            f"{extra_lines}"
        )

        folium.CircleMarker(
            location=(row[lat_col], row[lon_col]),
            radius=8 + 10 * row[score_col],  # rayon proportionnel à la sévérité
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=1.5,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{row[name_col]} — {severity}",
        ).add_to(target)

    logger.info("%d marqueurs ajoutés à la carte", len(df))
    return m


# ------------------------------------------------------------------------- #
# 3. Choroplèthe (nécessite un GeoJSON des contours communaux)
# ------------------------------------------------------------------------- #
def add_choropleth(
    m: folium.Map,
    df: pd.DataFrame,
    geojson_path: str | Path,
    key_on: str = "feature.properties.code",
    commune_code_col: str = "code_commune",
    score_col: str = "score_je",
    legend_name: str = "Score de Justice Environnementale",
) -> folium.Map:
    """
    Étape 3 (optionnelle) : ajoute une couche choroplèthe colorant chaque
    commune selon son score JE, à partir d'un fichier GeoJSON des contours
    (ex : récupéré via geo.api.gouv.fr ou l'IGN).

    Parameters
    ----------
    geojson_path : chemin vers le fichier .geojson des contours communaux
    key_on : chemin de la propriété du GeoJSON servant de clé de jointure
             (à adapter selon la structure exacte du fichier utilisé)
    commune_code_col : colonne du DataFrame contenant le code INSEE, utilisée
                        pour la jointure avec le GeoJSON
    score_col : colonne à représenter en couleur

    Notes
    -----
    Cette fonction nécessite que geojson_path existe et que les codes communes
    du DataFrame correspondent exactement au format des clés du GeoJSON
    (ex : "76351" pour Le Havre). Si ce n'est pas encore disponible dans le
    projet, utiliser add_commune_markers() en attendant, qui ne nécessite
    aucun GeoJSON.
    """
    geojson_path = Path(geojson_path)
    if not geojson_path.exists():
        raise FileNotFoundError(
            f"GeoJSON introuvable : {geojson_path}. "
            "Utilise add_commune_markers() si tu n'as pas encore de contours communaux."
        )

    folium.Choropleth(
        geo_data=str(geojson_path),
        data=df,
        columns=[commune_code_col, score_col],
        key_on=key_on,
        fill_color="RdYlGn_r",  # rouge = score élevé (mauvais), vert = score bas (bon)
        fill_opacity=0.75,
        line_opacity=0.3,
        legend_name=legend_name,
        nan_fill_color="lightgray",
    ).add_to(m)

    logger.info("Choroplèthe ajoutée à partir de %s", geojson_path)
    return m


# ------------------------------------------------------------------------- #
# 4. Heatmap de pollution
# ------------------------------------------------------------------------- #
def add_pollution_heatmap(
    m: folium.Map,
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    weight_col: str = "no2_moyen",
    radius: int = 25,
    blur: int = 15,
) -> folium.Map:
    """
    Étape 4 : superpose une heatmap pondérée par le niveau de NO2, pour une
    lecture visuelle immédiate des zones de forte concentration, sans passer
    par les limites administratives (complémentaire à la choroplèthe).

    Parameters
    ----------
    weight_col : colonne utilisée comme poids de chaque point (plus la valeur
                 est haute, plus la zone apparaît "chaude")
    radius, blur : paramètres visuels de la heatmap (plus radius est grand,
                   plus les zones de chaleur sont étendues)
    """
    required = [lat_col, lon_col, weight_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le DataFrame : {missing}")

    heat_data = df[[lat_col, lon_col, weight_col]].dropna().values.tolist()
    HeatMap(heat_data, radius=radius, blur=blur, max_zoom=13).add_to(m)

    logger.info("Heatmap de pollution ajoutée (%d points, pondérée par '%s')", len(heat_data), weight_col)
    return m


# ------------------------------------------------------------------------- #
# 5. Fonction haut niveau pour le dashboard
# ------------------------------------------------------------------------- #
def create_dashboard_map(
    df: pd.DataFrame,
    mode: str = "markers",
    geojson_path: Optional[str | Path] = None,
    show_heatmap: bool = False,
    **kwargs,
) -> folium.Map:
    """
    Point d'entrée unique utilisé par app/dashboard.py — construit la carte
    complète en une seule fonction, en combinant éventuellement plusieurs
    couches (marqueurs OU choroplèthe, + heatmap optionnelle).

    Parameters
    ----------
    mode : "markers" (par défaut, aucun GeoJSON requis) ou "choropleth"
           (nécessite geojson_path)
    show_heatmap : si True, superpose la heatmap de pollution en plus
    **kwargs : transmis à add_commune_markers() ou add_choropleth()
               (ex : cluster=True, popup_extra_cols=[...])

    Returns
    -------
    folium.Map prêt à être rendu avec st_folium(m) ou folium_static(m)
    dans app/dashboard.py

    Example
    -------
    >>> m = create_dashboard_map(df, mode="markers", show_heatmap=True)
    >>> # Dans dashboard.py :
    >>> # from streamlit_folium import st_folium
    >>> # st_folium(m, width=800, height=500)
    """
    m = create_base_map()

    if mode == "markers":
        add_commune_markers(m, df, **kwargs)
    elif mode == "choropleth":
        if geojson_path is None:
            raise ValueError("geojson_path est requis pour mode='choropleth'")
        add_choropleth(m, df, geojson_path=geojson_path, **kwargs)
    else:
        raise ValueError(f"mode inconnu : '{mode}' (attendu : 'markers' ou 'choropleth')")

    if show_heatmap:
        add_pollution_heatmap(m, df)

    folium.LayerControl().add_to(m)
    return m


# ------------------------------------------------------------------------- #
# 6. Export autonome
# ------------------------------------------------------------------------- #
def save_map_html(m: folium.Map, path: str | Path) -> None:
    """Sauvegarde la carte en fichier HTML autonome (utile hors Streamlit)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    logger.info("Carte exportée -> %s", path)


# ------------------------------------------------------------------------- #
# 7. Exemple d'utilisation
# ------------------------------------------------------------------------- #
if __name__ == "__main__":
    demo = pd.DataFrame(
        {
            "commune": ["Le Havre", "Rouen", "Caen", "Évreux", "Cherbourg", "Dieppe"],
            "latitude": [49.4944, 49.4431, 49.1829, 49.0242, 49.6337, 49.9219],
            "longitude": [0.1079, 1.0993, -0.3707, 1.1509, -1.6222, 1.0772],
            "score_je": [0.9041, 0.5451, 0.1771, 0.42, 0.31, 0.55],
            "no2_moyen": [38.2, 27.5, 14.1, 22.0, 18.4, 25.9],
            "taux_pauvrete": [21.4, 15.2, 9.8, 13.1, 11.0, 16.7],
        }
    )

    print("=== Carte avec marqueurs + heatmap ===")
    carte = create_dashboard_map(
        demo,
        mode="markers",
        show_heatmap=True,
        popup_extra_cols=["no2_moyen", "taux_pauvrete"],
    )
    save_map_html(carte, "/tmp/ecosense_demo_map.html")
    print("Carte générée avec succès.")