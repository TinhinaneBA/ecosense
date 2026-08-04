"""
EcoSense — Climate & Social Intelligence Platform
Auteure : TinhinaneBA
Dashboard d'Intelligence Climatique et Sociale — Normandie
Version corrigee et amelioree.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# Folium est optionnel : le dashboard reste utilisable sans lui.
try:
    import folium
    from streamlit_folium import st_folium

    FOLIUM_OK = True
except Exception:  # pragma: no cover
    FOLIUM_OK = False


st.set_page_config(
    page_title="EcoSense — Intelligence Climatique Normandie",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-title  { font-size: 2.2rem; font-weight: 700; color: #1b5e20; margin-bottom: .2rem; }
    .sub-title   { font-size: 1rem; color: #6c757d; margin-bottom: 1.5rem; }
    .kpi-card    { background: linear-gradient(135deg,#f8f9fa,#e8f5e9); border-radius:10px;
                   padding:1rem; border-left:4px solid #2e7d32; text-align:center; }
    .alert-box   { background:#fff3e0; border-left:4px solid #f57c00; border-radius:6px;
                   padding:.8rem; margin:.5rem 0; }
    .critique-box{ background:#ffebee; border-left:4px solid #c62828; border-radius:6px;
                   padding:.8rem; margin:.5rem 0; }
    .good-box    { background:#e8f5e9; border-left:4px solid #2e7d32; border-radius:6px;
                   padding:.8rem; margin:.5rem 0; }
</style>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════
# CONSTANTES
# ══════════════════════════════════════════════════════════════

VILLES = ["Le Havre", "Rouen", "Caen", "Cherbourg", "Evreux", "Alencon"]

COLORS = {
    "Le Havre": "#c62828",
    "Rouen": "#f57c00",
    "Evreux": "#f9a825",
    "Cherbourg": "#388e3c",
    "Alencon": "#1565c0",
    "Caen": "#6a1b9a",
}

POLLUANTS = ["NO2_ug_m3", "PM25_ug_m3", "PM10_ug_m3", "O3_ug_m3"]

SEUILS_OMS = {"NO2_ug_m3": 40, "PM25_ug_m3": 15, "PM10_ug_m3": 45, "O3_ug_m3": 100}

MOIS = ["Jan", "Fev", "Mar", "Avr", "Mai", "Jun", "Jul", "Aou", "Sep", "Oct", "Nov", "Dec"]

COORDS = {
    "Le Havre": (49.4944, 0.1079),
    "Rouen": (49.4432, 1.0999),
    "Caen": (49.1829, -0.3707),
    "Cherbourg": (49.6386, -1.6164),
    "Evreux": (49.0270, 1.1508),
    "Alencon": (48.4306, 0.0931),
}


def label_polluant(col: str) -> str:
    """NO2_ug_m3 -> NO2 ; PM25_ug_m3 -> PM2.5"""
    base = col.replace("_ug_m3", "")
    return "PM2.5" if base == "PM25" else base


# ══════════════════════════════════════════════════════════════
# CHARGEMENT DES DONNEES (avec repli sur donnees de demonstration)
# ══════════════════════════════════════════════════════════════


def _demo_data():
    """Genere un jeu de donnees coherent si les CSV sont absents."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")

    intensite = {
        "Le Havre": 1.35,
        "Rouen": 1.15,
        "Evreux": 1.0,
        "Cherbourg": 0.8,
        "Alencon": 0.75,
        "Caen": 0.9,
    }

    air_rows, meteo_rows = [], []
    for ville in VILLES:
        k = intensite[ville]
        saison = np.cos(2 * np.pi * (dates.dayofyear / 365.25))
        tendance = np.linspace(1.08, 0.92, len(dates))

        no2 = np.clip(28 * k * tendance * (1 + 0.30 * saison) + rng.normal(0, 5, len(dates)), 2, None)
        pm25 = np.clip(13 * k * tendance * (1 + 0.28 * saison) + rng.normal(0, 3, len(dates)), 1, None)
        pm10 = np.clip(pm25 * 1.7 + rng.normal(0, 4, len(dates)), 2, None)
        o3 = np.clip(65 / max(k, 0.6) * (1 - 0.35 * saison) + rng.normal(0, 9, len(dates)), 5, None)

        air_rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ville": ville,
                    "NO2_ug_m3": no2.round(1),
                    "PM25_ug_m3": pm25.round(1),
                    "PM10_ug_m3": pm10.round(1),
                    "O3_ug_m3": o3.round(1),
                }
            )
        )

        meteo_rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ville": ville,
                    "temp_celsius": (11.5 - 7.5 * saison + rng.normal(0, 2.5, len(dates))).round(1),
                    "humidity_pct": np.clip(78 + 8 * saison + rng.normal(0, 6, len(dates)), 35, 100).round(0),
                    "wind_speed_ms": np.clip(rng.gamma(3, 1.4, len(dates)), 0.2, None).round(1),
                    "precipitation_mm": np.clip(rng.gamma(1.1, 2.2, len(dates)) - 1.2, 0, None).round(1),
                }
            )
        )

    df_air = pd.concat(air_rows, ignore_index=True)
    # IQA simplifie (indice 0-100, plus haut = plus degrade)
    df_air["IQA"] = (
        df_air["NO2_ug_m3"] / 40 * 40 + df_air["PM25_ug_m3"] / 15 * 40 + df_air["O3_ug_m3"] / 100 * 20
    ).round(1)

    df_meteo = pd.concat(meteo_rows, ignore_index=True)

    df_socio = pd.DataFrame(
        {
            "ville": VILLES,
            "revenu_median": [19800, 21400, 23100, 21900, 20600, 21200],
            "taux_chomage": [16.8, 13.9, 10.4, 12.1, 14.6, 11.2],
            "pop_pauvrete_pct": [25.4, 20.8, 14.1, 17.3, 21.9, 15.6],
            "densite_industrie": [0.95, 0.72, 0.28, 0.41, 0.55, 0.24],
        }
    )

    df_villes = pd.DataFrame(
        [{"ville": v, "lat": COORDS[v][0], "lon": COORDS[v][1]} for v in VILLES]
    )

    # Signalements citoyens
    themes = [
        ("Odeurs de raffinerie insupportables ce matin", -0.8, "Pollution industrielle"),
        ("Pics de particules, mes enfants toussent", -0.7, "Pics qualite de l'air"),
        ("Epandage de pesticides pres des ecoles", -0.75, "Agriculture & pesticides"),
        ("Rejets suspects dans la Seine", -0.65, "Qualite de l'eau"),
        ("Quand la mairie prendra-t-elle des mesures ?", -0.5, "Demandes aux autorites"),
        ("Air nettement plus respirable depuis la zone pietonne", 0.6, "Pics qualite de l'air"),
    ]
    n = 420
    idx = rng.integers(0, len(themes), n)
    poids = np.array([intensite[v] for v in VILLES])
    villes_nlp = rng.choice(VILLES, n, p=poids / poids.sum())
    df_nlp = pd.DataFrame(
        {
            "date": rng.choice(dates, n),
            "ville": villes_nlp,
            "texte": [themes[i][0] for i in idx],
            "sentiment_score": np.clip([themes[i][1] + rng.normal(0, 0.18) for i in idx], -1, 1).round(2),
            "topic": [themes[i][2] for i in idx],
        }
    ).sort_values("date", ignore_index=True)

    # Scores de justice environnementale
    air_mean = df_air.groupby("ville")["NO2_ug_m3"].mean()
    s = df_socio.set_index("ville")

    def norm(x):
        return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x * 0

    df_scored = pd.DataFrame(
        {
            "ville": VILLES,
            "score_pollution": norm(air_mean).reindex(VILLES).values,
            "score_vulnerabilite": norm(s["pop_pauvrete_pct"]).reindex(VILLES).values,
            "score_revenu_inv": (1 - norm(s["revenu_median"])).reindex(VILLES).values,
            "score_industrie": norm(s["densite_industrie"]).reindex(VILLES).values,
        }
    )
    df_scored["score_JE"] = (
        0.35 * df_scored["score_pollution"]
        + 0.25 * df_scored["score_vulnerabilite"]
        + 0.25 * df_scored["score_revenu_inv"]
        + 0.15 * df_scored["score_industrie"]
    ).round(4)

    return df_air, df_socio, df_meteo, df_villes, df_nlp, df_scored


@st.cache_data(show_spinner="Chargement des donnees…")
def load_data():
    """Charge les CSV ; bascule en mode demonstration s'ils sont introuvables."""
    root = Path(__file__).resolve().parent.parent
    base, proc = root / "data" / "raw", root / "data" / "processed"

    fichiers = {
        "air": base / "air_quality.csv",
        "socio": base / "socioeconomic.csv",
        "meteo": base / "weather.csv",
        "villes": base / "villes_focus.csv",
        "nlp": base / "citizen_reports.csv",
        "scored": proc / "cities_scored.csv",
    }

    if not all(p.exists() for p in fichiers.values()):
        return (*_demo_data(), True)

    df_air = pd.read_csv(fichiers["air"], parse_dates=["date"])
    df_socio = pd.read_csv(fichiers["socio"])
    df_meteo = pd.read_csv(fichiers["meteo"], parse_dates=["date"])
    df_villes = pd.read_csv(fichiers["villes"])
    df_nlp = pd.read_csv(fichiers["nlp"], parse_dates=["date"])
    df_scored = pd.read_csv(fichiers["scored"])
    return df_air, df_socio, df_meteo, df_villes, df_nlp, df_scored, False


try:
    df_air, df_socio, df_meteo, df_villes, df_nlp, df_scored, DEMO = load_data()
    DATA_OK = True
except Exception as exc:  # pragma: no cover
    DATA_OK, DEMO = False, False
    st.error(f"Erreur de chargement des donnees : {exc}")


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🌿 EcoSense")
    st.markdown("**Auteure :** TinhinaneBA")
    st.markdown("**M2 IWOCS** — Universite Le Havre Normandie")
    st.divider()

    st.markdown("### Zone d'etude")
    st.markdown("**Normandie** — 5 departements")
    st.markdown("6 villes focus · 2020-2024")
    st.divider()

    st.markdown("### Filtres")
    villes_select = st.multiselect("Villes", options=VILLES, default=VILLES)
    annee_range = st.slider("Periode", 2020, 2024, (2020, 2024))
    polluant = st.selectbox("Polluant", options=POLLUANTS, format_func=label_polluant)
    st.divider()

    st.markdown("### Seuils OMS (µg/m³)")
    for col, seuil in SEUILS_OMS.items():
        st.markdown(f"- **{label_polluant(col)}** : {seuil}")
    st.divider()

    st.markdown("### Stack technique")
    st.markdown(
        "- GeoPandas · Folium\n"
        "- Prophet · SARIMA\n"
        "- BERTopic · spaCy\n"
        "- Random Forest · SHAP\n"
        "- K-Means · DBSCAN"
    )
    st.markdown("[GitHub](https://github.com/TinhinaneBA/ecosense)")


# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════

st.markdown(
    '<div class="main-title">🌿 EcoSense — Intelligence Climatique &amp; Sociale</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Plateforme d\'analyse de la justice environnementale en Normandie '
    "— Qualite de l'air · Indicateurs sociaux · ML · NLP · Time Series</div>",
    unsafe_allow_html=True,
)

if not DATA_OK:
    st.stop()

if DEMO:
    st.info(
        "Mode demonstration : les fichiers CSV n'ont pas ete trouves dans `data/`, "
        "un jeu de donnees synthetique coherent est utilise."
    )

if not villes_select:
    st.warning("Selectionnez au moins une ville dans la barre laterale.")
    st.stop()

# Filtrage (copies explicites : ne jamais muter les DataFrames mis en cache)
mask_air = (
    df_air["ville"].isin(villes_select)
    & df_air["date"].dt.year.between(annee_range[0], annee_range[1])
)
df_air_f = df_air.loc[mask_air].copy()

mask_meteo = (
    df_meteo["ville"].isin(villes_select)
    & df_meteo["date"].dt.year.between(annee_range[0], annee_range[1])
)
df_meteo_f = df_meteo.loc[mask_meteo].copy()

if df_air_f.empty:
    st.warning("Aucune donnee pour cette selection.")
    st.stop()

df_air_f["year"] = df_air_f["date"].dt.year
df_air_f["month"] = df_air_f["date"].dt.month

seuil_courant = SEUILS_OMS[polluant]
pol_label = label_polluant(polluant)


# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "📊 Vue d'ensemble",
        "🗺️ Carte interactive",
        "📈 Series temporelles",
        "⚖️ Justice Environnementale",
        "💬 Voix des citoyens",
        "📖 A propos",
    ]
)


# ── TAB 1 — VUE D'ENSEMBLE ────────────────────────────────────
with tab1:
    st.markdown("### Tableau de bord — Qualite de l'air en Normandie")

    agg_spec = {f"{c}_mean": (c, "mean") for c in POLLUANTS}
    agg_spec["n_depass"] = (polluant, lambda x: int((x > seuil_courant).sum()))
    if "IQA" in df_air_f.columns:
        agg_spec["IQA_mean"] = ("IQA", "mean")

    air_agg = df_air_f.groupby("ville").agg(**agg_spec).reset_index()
    col_mean = f"{polluant}_mean"

    pol_val = float(df_air_f[polluant].mean())
    au_dessus = pol_val > seuil_courant
    ville_max = air_agg.loc[air_agg[col_mean].idxmax()]
    ville_min = air_agg.loc[air_agg[col_mean].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"{pol_label} moyen global",
        f"{pol_val:.1f} µg/m³",
        delta=f"{'⚠️ Au-dessus' if au_dessus else '✅ En dessous'} du seuil OMS ({seuil_courant})",
        delta_color="inverse" if au_dessus else "normal",
    )
    k2.metric(
        "Ville la plus polluee",
        ville_max["ville"],
        delta=f"{ville_max[col_mean]:.1f} µg/m³",
        delta_color="inverse",
    )
    k3.metric(
        "Ville la moins polluee",
        ville_min["ville"],
        delta=f"{ville_min[col_mean]:.1f} µg/m³",
        delta_color="normal",
    )
    k4.metric(f"Depassements {pol_label}", f"{int(air_agg['n_depass'].sum()):,} jours")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        air_sorted = air_agg.sort_values(col_mean)
        fig = go.Figure(
            go.Bar(
                x=air_sorted[col_mean],
                y=air_sorted["ville"],
                orientation="h",
                marker_color=[COLORS.get(v, "#888") for v in air_sorted["ville"]],
                text=[f"{v:.1f}" for v in air_sorted[col_mean]],
                textposition="outside",
            )
        )
        fig.add_vline(
            x=seuil_courant,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Seuil OMS ({seuil_courant})",
        )
        fig.update_layout(
            title=f"{pol_label} moyen par ville (µg/m³)",
            xaxis_title=f"{pol_label} (µg/m³)",
            template="plotly_white",
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        labels = [label_polluant(c) for c in POLLUANTS]
        fig2 = go.Figure()
        for ville in villes_select[:4]:
            sub = df_air_f[df_air_f["ville"] == ville]
            if sub.empty:
                continue
            vals_norm = [sub[c].mean() / SEUILS_OMS[c] for c in POLLUANTS]
            fig2.add_trace(
                go.Scatterpolar(
                    r=vals_norm + [vals_norm[0]],
                    theta=labels + [labels[0]],
                    fill="toself",
                    name=ville,
                    line_color=COLORS.get(ville, "#888"),
                    opacity=0.6,
                )
            )
        fig2.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 2])),
            title="Profil polluants (normalise / seuil OMS)",
            template="plotly_white",
            height=360,
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    pivot = df_air_f.pivot_table(
        values=polluant, index="ville", columns="month", aggfunc="mean"
    ).round(1)
    pivot = pivot.reindex(columns=sorted(pivot.columns))
    pivot.columns = [MOIS[m - 1] for m in pivot.columns]

    fig3 = px.imshow(
        pivot,
        color_continuous_scale="RdYlGn_r",
        title=f"Heatmap saisonniere — {pol_label} (µg/m³)",
        aspect="auto",
        text_auto=True,
    )
    fig3.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig3, use_container_width=True)


# ── TAB 2 — CARTE INTERACTIVE ─────────────────────────────────
with tab2:
    st.markdown("### Carte interactive — Pollution & Indicateurs sociaux")
    st.info(
        "La taille des cercles represente le taux de pauvrete, "
        f"la couleur le niveau de {pol_label}."
    )

    air_map = df_air_f.groupby("ville")[polluant].mean().reset_index()
    df_map = air_map.merge(df_socio, on="ville").merge(
        df_villes[["ville", "lat", "lon"]], on="ville"
    )

    def couleur(val: float) -> str:
        ratio = val / seuil_courant
        if ratio > 0.9:
            return "#c62828"
        if ratio > 0.6:
            return "#f57c00"
        return "#2e7d32"

    if FOLIUM_OK:
        m = folium.Map(location=[49.1, 0.3], zoom_start=8, tiles="CartoDB positron")
        for _, row in df_map.iterrows():
            c = couleur(row[polluant])
            popup_html = (
                f"<b>{row['ville']}</b><br>"
                f"{pol_label} : {row[polluant]:.1f} µg/m³<br>"
                f"Revenu median : {int(row['revenu_median']):,} €<br>"
                f"Taux chomage : {row['taux_chomage']}%<br>"
                f"Taux pauvrete : {row['pop_pauvrete_pct']}%"
            ).replace(",", " ")
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=max(10.0, float(row["pop_pauvrete_pct"]) * 1.2),
                color=c,
                fill=True,
                fill_color=c,
                fill_opacity=0.75,
                popup=folium.Popup(popup_html, max_width=250),
                tooltip=f"{row['ville']} — {pol_label}: {row[polluant]:.1f} µg/m³",
            ).add_to(m)
        st_folium(m, width=None, height=500, returned_objects=[])
    else:
        st.warning("`folium` / `streamlit-folium` non installes — carte de repli affichee.")
        fig_map = px.scatter_map(
            df_map,
            lat="lat",
            lon="lon",
            size="pop_pauvrete_pct",
            color=polluant,
            color_continuous_scale="RdYlGn_r",
            hover_name="ville",
            zoom=7,
            height=500,
            map_style="carto-positron",
        )
        st.plotly_chart(fig_map, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        fig_s = px.scatter(
            df_map,
            x="revenu_median",
            y=polluant,
            size="pop_pauvrete_pct",
            color="ville",
            color_discrete_map=COLORS,
            text="ville",
            title=f"{pol_label} vs Revenu median",
            labels={
                "revenu_median": "Revenu median (€)",
                polluant: f"{pol_label} (µg/m³)",
            },
        )
        fig_s.update_traces(textposition="top center")
        fig_s.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_s, use_container_width=True)

        if len(df_map) > 2:
            r = df_map["revenu_median"].corr(df_map[polluant])
            st.caption(f"Correlation revenu / {pol_label} : **r = {r:.2f}**")

    with col2:
        fig_b = make_subplots(specs=[[{"secondary_y": True}]])
        fig_b.add_trace(
            go.Bar(
                x=df_map["ville"],
                y=df_map["pop_pauvrete_pct"],
                name="Taux pauvrete (%)",
                marker_color=[COLORS.get(v, "#888") for v in df_map["ville"]],
                opacity=0.7,
            ),
            secondary_y=False,
        )
        fig_b.add_trace(
            go.Scatter(
                x=df_map["ville"],
                y=df_map[polluant],
                name=f"{pol_label} moyen",
                mode="lines+markers",
                line=dict(color="black", width=2),
                marker=dict(size=8),
            ),
            secondary_y=True,
        )
        fig_b.update_layout(
            title=f"Pauvrete (%) et {pol_label} par ville",
            template="plotly_white",
            height=360,
        )
        fig_b.update_yaxes(title_text="Taux pauvrete (%)", secondary_y=False)
        fig_b.update_yaxes(title_text=f"{pol_label} (µg/m³)", secondary_y=True)
        st.plotly_chart(fig_b, use_container_width=True)


# ── TAB 3 — SERIES TEMPORELLES ────────────────────────────────
with tab3:
    st.markdown("### Series temporelles — Evolution de la qualite de l'air")

    lissage = st.checkbox("Afficher la moyenne mobile 3 mois", value=True)

    df_monthly = df_air_f.copy()
    df_monthly["month_year"] = df_monthly["date"].dt.to_period("M").dt.to_timestamp()
    monthly_agg = (
        df_monthly.groupby(["month_year", "ville"])[polluant].mean().reset_index()
    )
    if lissage:
        monthly_agg[polluant] = (
            monthly_agg.groupby("ville")[polluant]
            .transform(lambda s: s.rolling(3, min_periods=1).mean())
        )

    fig_ts = px.line(
        monthly_agg,
        x="month_year",
        y=polluant,
        color="ville",
        color_discrete_map=COLORS,
        title=f"Evolution mensuelle — {pol_label} (µg/m³)",
        labels={"month_year": "Mois", polluant: f"{pol_label} (µg/m³)"},
    )
    fig_ts.add_hline(
        y=seuil_courant,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Seuil OMS ({seuil_courant})",
    )
    fig_ts.update_layout(template="plotly_white", height=420)
    st.plotly_chart(fig_ts, use_container_width=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        seasonal = df_air_f.groupby("month")[["NO2_ug_m3", "PM25_ug_m3", "O3_ug_m3"]].mean()
        seasonal = seasonal.reindex(range(1, 13))
        fig_seas = go.Figure()
        for col, name, color in [
            ("NO2_ug_m3", "NO2", "#c62828"),
            ("PM25_ug_m3", "PM2.5", "#f57c00"),
            ("O3_ug_m3", "O3", "#2e7d32"),
        ]:
            fig_seas.add_trace(
                go.Scatter(
                    x=MOIS,
                    y=seasonal[col],
                    mode="lines+markers",
                    name=name,
                    line=dict(color=color, width=2),
                )
            )
        fig_seas.update_layout(
            title="Saisonnalite des polluants",
            template="plotly_white",
            height=360,
            yaxis_title="µg/m³",
        )
        st.plotly_chart(fig_seas, use_container_width=True)

    with col2:
        yearly = df_air_f.groupby(["year", "ville"])[polluant].mean().reset_index()
        fig_y = px.bar(
            yearly,
            x="year",
            y=polluant,
            color="ville",
            barmode="group",
            color_discrete_map=COLORS,
            title=f"{pol_label} moyen par annee et par ville",
            labels={"year": "Annee", polluant: f"{pol_label} (µg/m³)"},
        )
        fig_y.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_y, use_container_width=True)

    st.divider()
    st.markdown("#### Correlation pollution — meteo")

    meteo_cols = [
        c
        for c in ["temp_celsius", "humidity_pct", "wind_speed_ms", "precipitation_mm"]
        if c in df_meteo_f.columns
    ]
    df_corr = df_air_f.merge(
        df_meteo_f[["date", "ville", *meteo_cols]], on=["date", "ville"], how="inner"
    )

    if df_corr.empty:
        st.info("Pas de recouvrement entre donnees air et meteo sur cette periode.")
    else:
        corr_vars = ["NO2_ug_m3", "PM25_ug_m3", *meteo_cols]
        corr_matrix = df_corr[corr_vars].corr()
        fig_corr = px.imshow(
            corr_matrix,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            text_auto=".2f",
            title="Matrice de correlation — Pollution & Meteo",
        )
        fig_corr.update_layout(template="plotly_white", height=420)
        st.plotly_chart(fig_corr, use_container_width=True)


# ── TAB 4 — JUSTICE ENVIRONNEMENTALE ──────────────────────────
with tab4:
    st.markdown("### Score de Justice Environnementale")
    st.markdown(
        "**Indice composite (0 = favorable, 1 = critique)** ponderant : "
        "pollution (35%) · pauvrete (25%) · revenu inverse (25%) · industrie (15%)"
    )

    df_je = df_scored[df_scored["ville"].isin(villes_select)].copy()

    if df_je.empty:
        st.info("Aucun score disponible pour cette selection.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            df_je_sorted = df_je.sort_values("score_JE")
            colors_je = [
                "#c62828" if s > 0.6 else "#f57c00" if s > 0.35 else "#2e7d32"
                for s in df_je_sorted["score_JE"]
            ]
            fig_je = go.Figure(
                go.Bar(
                    x=df_je_sorted["score_JE"],
                    y=df_je_sorted["ville"],
                    orientation="h",
                    marker_color=colors_je,
                    text=[f"{s:.3f}" for s in df_je_sorted["score_JE"]],
                    textposition="outside",
                )
            )
            fig_je.add_vline(
                x=0.6, line_dash="dash", line_color="red", annotation_text="Seuil critique"
            )
            fig_je.add_vline(
                x=0.35, line_dash="dash", line_color="orange", annotation_text="Seuil modere"
            )
            fig_je.update_layout(
                title="Score Justice Environnementale par ville",
                xaxis_title="Score JE",
                xaxis=dict(range=[0, 1.1]),
                template="plotly_white",
                height=360,
            )
            st.plotly_chart(fig_je, use_container_width=True)

        with col2:
            st.markdown("#### Alertes par ville")
            for _, row in df_je.sort_values("score_JE", ascending=False).iterrows():
                if row["score_JE"] > 0.6:
                    cls, icone, txt = "critique-box", "🔴", "Situation CRITIQUE — intervention prioritaire"
                elif row["score_JE"] > 0.35:
                    cls, icone, txt = "alert-box", "🟡", "Situation MODEREE — surveillance renforcee"
                else:
                    cls, icone, txt = "good-box", "🟢", "Situation FAVORABLE"
                st.markdown(
                    f'<div class="{cls}"><b>{icone} {row["ville"]}</b> — Score : '
                    f'{row["score_JE"]:.3f}<br><span style="color:#555">{txt}</span></div>',
                    unsafe_allow_html=True,
                )

        st.divider()

        composantes = {
            "Pollution (35%)": ("score_pollution", 0.35, "#c62828"),
            "Vulnerabilite (25%)": ("score_vulnerabilite", 0.25, "#f57c00"),
            "Revenu inv. (25%)": ("score_revenu_inv", 0.25, "#1565c0"),
            "Industrie (15%)": ("score_industrie", 0.15, "#6a1b9a"),
        }
        fig_stack = go.Figure()
        for label, (col, poids, color) in composantes.items():
            if col in df_je.columns:
                fig_stack.add_trace(
                    go.Bar(
                        name=label,
                        x=df_je["ville"],
                        y=df_je[col] * poids,
                        marker_color=color,
                    )
                )
        fig_stack.update_layout(
            barmode="stack",
            title="Decomposition du Score de Justice Environnementale",
            yaxis_title="Contribution au score",
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig_stack, use_container_width=True)

        st.divider()
        st.markdown("#### Comparaison socio-economique")

        df_table = (
            df_socio[df_socio["ville"].isin(villes_select)]
            .merge(df_scored[["ville", "score_JE"]], on="ville")
            .sort_values("score_JE", ascending=False)
            .rename(
                columns={
                    "ville": "Ville",
                    "revenu_median": "Revenu median (€)",
                    "taux_chomage": "Chomage (%)",
                    "pop_pauvrete_pct": "Pauvrete (%)",
                    "densite_industrie": "Industrie",
                    "score_JE": "Score JE",
                }
            )
        )
        st.dataframe(
            df_table[
                [
                    "Ville",
                    "Revenu median (€)",
                    "Chomage (%)",
                    "Pauvrete (%)",
                    "Industrie",
                    "Score JE",
                ]
            ].style.background_gradient(subset=["Score JE"], cmap="RdYlGn_r").format({"Score JE": "{:.3f}"}),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇️ Telecharger le tableau (CSV)",
            df_table.to_csv(index=False).encode("utf-8-sig"),
            file_name="ecosense_scores_je.csv",
            mime="text/csv",
        )


# ── TAB 5 — VOIX DES CITOYENS ─────────────────────────────────
with tab5:
    st.markdown("### Analyse NLP — Voix des citoyens")

    df_nlp_f = df_nlp[df_nlp["ville"].isin(villes_select)].copy()
    df_nlp_f = df_nlp_f[
        df_nlp_f["date"].dt.year.between(annee_range[0], annee_range[1])
    ]

    if df_nlp_f.empty:
        st.info("Aucun signalement pour cette selection.")
    else:
        sentiment_moyen = df_nlp_f["sentiment_score"].mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Signalements total", f"{len(df_nlp_f):,}".replace(",", " "))
        c2.metric("Ville la plus signalee", df_nlp_f["ville"].value_counts().index[0])
        c3.metric(
            "Sentiment moyen",
            f"{sentiment_moyen:.2f}",
            delta="Negatif dominant" if sentiment_moyen < 0 else "Positif dominant",
            delta_color="inverse" if sentiment_moyen < 0 else "normal",
        )

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            counts = df_nlp_f["ville"].value_counts().reset_index()
            counts.columns = ["ville", "count"]
            fig_c = px.bar(
                counts,
                x="ville",
                y="count",
                color="ville",
                color_discrete_map=COLORS,
                title="Nombre de signalements par ville",
                labels={"count": "Signalements", "ville": "Ville"},
            )
            fig_c.update_layout(template="plotly_white", showlegend=False, height=360)
            st.plotly_chart(fig_c, use_container_width=True)

        with col2:
            fig_sent = px.histogram(
                df_nlp_f,
                x="sentiment_score",
                color="ville",
                color_discrete_map=COLORS,
                nbins=20,
                title="Distribution des scores de sentiment",
                labels={"sentiment_score": "Score sentiment"},
            )
            fig_sent.add_vline(
                x=0, line_dash="dash", line_color="black", annotation_text="Neutre"
            )
            fig_sent.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_sent, use_container_width=True)

        st.divider()
        st.markdown("#### Topics identifies par BERTopic")

        mots_cles = {
            "Pollution industrielle": "port, raffinerie, odeur, soufre, fumees",
            "Agriculture & pesticides": "pesticides, agricoles, eau, potable, champs",
            "Pics qualite de l'air": "pics, particules, alerte, orange, hiver",
            "Qualite de l'eau": "seine, plage, baignade, rejets, eau",
            "Demandes aux autorites": "autorites, mairie, mesures, urgentes, alertes",
        }

        if "topic" in df_nlp_f.columns:
            topics_data = (
                df_nlp_f["topic"].value_counts().rename_axis("Topic").reset_index(name="Documents")
            )
        else:
            topics_data = pd.DataFrame(
                {"Topic": list(mots_cles), "Documents": [59, 19, 16, 12, 8]}
            )

        for _, row in topics_data.iterrows():
            with st.expander(f"📌 {row['Topic']} — {int(row['Documents'])} signalements"):
                st.markdown(f"**Mots cles :** {mots_cles.get(row['Topic'], 'n/a')}")
                if "texte" in df_nlp_f.columns and "topic" in df_nlp_f.columns:
                    exemples = (
                        df_nlp_f[df_nlp_f["topic"] == row["Topic"]]["texte"].head(3).tolist()
                    )
                    for ex in exemples:
                        st.markdown(f"> _{ex}_")

        st.divider()

        nlp_monthly = df_nlp_f.copy()
        nlp_monthly["month_year"] = nlp_monthly["date"].dt.to_period("M").dt.to_timestamp()
        nlp_monthly = (
            nlp_monthly.groupby(["month_year", "ville"]).size().reset_index(name="count")
        )
        fig_nlp = px.area(
            nlp_monthly,
            x="month_year",
            y="count",
            color="ville",
            color_discrete_map=COLORS,
            title="Evolution mensuelle des signalements citoyens",
            labels={"month_year": "Mois", "count": "Signalements"},
        )
        fig_nlp.update_layout(template="plotly_white", height=360)
        st.plotly_chart(fig_nlp, use_container_width=True)


# ── TAB 6 — A PROPOS ──────────────────────────────────────────
with tab6:
    st.markdown("### A propos du projet EcoSense")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
#### Objectif
Plateforme d'intelligence territoriale pour analyser la justice
environnementale en Normandie.

Repondre a la question : les quartiers les plus pauvres sont-ils
aussi les plus pollues ?

#### Pipeline complet
1. Collecte (APIs officielles + open data)
2. EDA geospatiale (GeoPandas, Folium)
3. ML : K-Means, Random Forest, SHAP
4. Time Series : Prophet + SARIMA
5. NLP : BERTopic + spaCy NER
6. Dashboard interactif (Streamlit)

#### Donnees
- AtmoNormandie — qualite de l'air 2020-2024
- INSEE Filosofi 2021 — indicateurs sociaux
- OpenWeatherMap — donnees meteo
- Signalements citoyens (NLP)
            """
        )

    with col2:
        st.markdown(
            """
#### Stack technique
| Composant | Outil |
|---|---|
| Geospatial | GeoPandas, Folium |
| Visualisation | Plotly, Streamlit |
| ML Clustering | K-Means, DBSCAN |
| Prediction | Random Forest, SHAP |
| Time Series | Prophet, SARIMA |
| NLP | BERTopic, spaCy |
| Scoring | Indice JE composite |

#### Resultats cles
- Le Havre : Score JE 0.9041 (CRITIQUE)
- Rouen : Score JE 0.5451 (MODERE)
- Caen : Score JE 0.1771 (BON)
- SARIMA MAE = 3.20 µg/m³
- Random Forest R² = 0.49

#### Auteure
**Tinhinane B.** — M2 IWOCS, Universite Le Havre Normandie

[GitHub](https://github.com/TinhinaneBA/ecosense)
            """
        )

    st.divider()
    st.markdown(
        """
#### Limites et perspectives
- Donnees qualite de l'air simulees (API AtmoNormandie indisponible depuis ce reseau)
- 6 villes focus — extension possible a toutes les communes normandes
- NLP sur donnees simulees — extension possible sur open data reels
- Amelioration : integration de donnees sante (hospitalisations, allergies)
        """
    )
