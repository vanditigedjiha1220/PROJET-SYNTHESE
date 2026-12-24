"""
Streamlit web app for pragmatic prospective household electricity simulation.

Run locally:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scenario_engine import (  # noqa: E402
    CAMEROON_CLIMATE_PROFILES,
    ApplianceEvent,
    ApplianceItem,
    MeterReading,
    ScenarioConfig,
    compare_scenarios,
    load_trained_models,
)

ARTIFACTS_DIR = BASE_DIR / "artifacts"

LOCALITY_LABELS = {
    "Maroua (Extrême-Nord — Soudano-sahélien)": "Maroua",
    "Yaoundé (Centre — Équatorial tempéré)": "Yaoundé",
    "Douala (Littoral — Équatorial humide)": "Douala",
    "Aucun ajustement climatique (REFIT brut)": "Sans ajustement climatique",
}
LABEL_TO_LOCALITY = {v: k for k, v in LOCALITY_LABELS.items()}

MODEL_LABELS = {
    "MLP PyTorch": "MLP_PyTorch",
    "Random Forest": "RandomForest",
    "Régression Linéaire": "LinearRegression",
}

CATEGORY_OPTIONS = {
    "Gros appareil": "intermittent_heavy",
    "Cyclique (froid)": "cyclic_baseload",
    "Moyen": "intermittent_medium",
    "Veille / continu": "always_on_standby",
}
CODE_TO_CATEGORY = {v: k for k, v in CATEGORY_OPTIONS.items()}

ACTION_OPTIONS = {
    "Arrêt temp.": "pause",
    "Reprise": "resume",
    "Ajout": "add",
    "Retrait": "remove",
}
CODE_TO_ACTION = {v: k for k, v in ACTION_OPTIONS.items()}

MONTH_OPTIONS = [
    f"{year}-{month:02d}"
    for year in range(2025, 2029)
    for month in range(1, 13)
]

st.set_page_config(
    page_title="Simulateur électrique ménager",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Chargement des modèles...")
def get_models() -> dict:
    return load_trained_models(ARTIFACTS_DIR)


@st.cache_data
def get_metrics() -> dict:
    return json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))


def default_readings_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Date": date(2025, 11, 1), "Index (kWh)": 1200.0, "Coeff": 1.0},
            {"Date": date(2025, 12, 1), "Index (kWh)": 1560.0, "Coeff": 1.0},
            {"Date": date(2026, 1, 1), "Index (kWh)": 1932.0, "Coeff": 1.0},
        ]
    )


def default_appliances_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Appareil": "Réfrigérateur", "Puissance (W)": 120.0, "Heures/j": 10.0, "Catégorie": "Cyclique (froid)", "Clim.": True},
            {"Appareil": "Éclairage & Veilles", "Puissance (W)": 80.0, "Heures/j": 6.0, "Catégorie": "Veille / continu", "Clim.": False},
            {"Appareil": "Ventilateur", "Puissance (W)": 65.0, "Heures/j": 8.0, "Catégorie": "Moyen", "Clim.": True},
            {"Appareil": "Climatiseur (1.5 CV)", "Puissance (W)": 1350.0, "Heures/j": 6.0, "Catégorie": "Gros appareil", "Clim.": True},
        ]
    )


def default_events_a_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Mois": pd.Series(dtype="object"),
            "Action": pd.Series(dtype="object"),
            "Appareil": pd.Series(dtype="object"),
            "Puissance (W)": pd.Series(dtype="float64"),
            "Heures/j": pd.Series(dtype="float64"),
            "Catégorie": pd.Series(dtype="object"),
            "Clim.": pd.Series(dtype="bool"),
        }
    )


def default_events_b_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Mois": "2026-07", "Action": "Arrêt temp.", "Appareil": "Climatiseur (1.5 CV)", "Puissance (W)": 0.0, "Heures/j": 0.0, "Catégorie": "Gros appareil", "Clim.": True},
            {"Mois": "2026-10", "Action": "Reprise", "Appareil": "Climatiseur (1.5 CV)", "Puissance (W)": 0.0, "Heures/j": 0.0, "Catégorie": "Gros appareil", "Clim.": True},
            {"Mois": "2026-12", "Action": "Arrêt temp.", "Appareil": "Climatiseur (1.5 CV)", "Puissance (W)": 0.0, "Heures/j": 0.0, "Catégorie": "Gros appareil", "Clim.": True},
        ]
    )


def parse_readings(df: pd.DataFrame) -> list[MeterReading]:
    readings: list[MeterReading] = []
    for _, row in df.dropna(subset=["Date", "Index (kWh)"]).iterrows():
        d_val = row["Date"]
        d_str = d_val.isoformat() if isinstance(d_val, date) else str(d_val)[:10]
        coeff = float(row["Coeff"]) if pd.notna(row.get("Coeff")) else 1.0
        readings.append(MeterReading(reading_date=d_str, index_kwh=float(row["Index (kWh)"]), meter_coeff=coeff))
    return readings


def parse_appliances(df: pd.DataFrame) -> list[ApplianceItem]:
    items: list[ApplianceItem] = []
    for _, row in df.dropna(subset=["Appareil", "Puissance (W)", "Heures/j"]).iterrows():
        name = str(row["Appareil"]).strip()
        if not name:
            continue
        cat_label = str(row.get("Catégorie", "Moyen"))
        items.append(
            ApplianceItem(
                name=name,
                power_w=float(row["Puissance (W)"]),
                hours_per_day=float(row["Heures/j"]),
                category=CATEGORY_OPTIONS.get(cat_label, "intermittent_medium"),
                climate_sensitive=bool(row.get("Clim.", False)),
            )
        )
    return items


def parse_events(df: pd.DataFrame) -> list[ApplianceEvent]:
    events: list[ApplianceEvent] = []
    for _, row in df.dropna(subset=["Mois", "Action", "Appareil"]).iterrows():
        month = str(row["Mois"]).strip()
        app_name = str(row["Appareil"]).strip()
        if not month or not app_name:
            continue
        action_label = str(row["Action"])
        action_code = ACTION_OPTIONS.get(action_label, "pause")
        cat_label = row.get("Catégorie")
        power_w = float(row["Puissance (W)"]) if pd.notna(row.get("Puissance (W)")) else 0.0
        hours_day = float(row["Heures/j"]) if pd.notna(row.get("Heures/j")) else 0.0
        cat_code = CATEGORY_OPTIONS.get(str(cat_label), "intermittent_heavy" if power_w >= 800 else "intermittent_medium")
        clim = bool(row["Clim."]) if pd.notna(row.get("Clim.")) else False
        events.append(
            ApplianceEvent(
                month=month,
                action=action_code,
                appliance_name=app_name,
                power_w=power_w,
                hours_per_day=hours_day,
                category=cat_code,
                climate_sensitive=clim,
            )
        )
    return events


# Minimal custom styling for a cleaner, more spacious layout
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.8rem; padding-bottom: 2rem; max-width: 1120px; }
      div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
      }
      .app-subtitle { color: #64748b; font-size: 0.98rem; margin-top: -0.6rem; margin-bottom: 1.2rem; }
      .app-footnote { color: #64748b; font-size: 0.82rem; margin-top: 0.8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ Simulateur électrique ménager")
st.markdown(
    "<p class='app-subtitle'>Comparez deux scénarios de consommation mois par mois.</p>",
    unsafe_allow_html=True,
)

# --- Sidebar: concise parameters ---
with st.sidebar:
    st.header("Paramètres")
    locality_label = st.selectbox(
        "Ville / climat",
        options=[LOCALITY_LABELS[k] for k in CAMEROON_CLIMATE_PROFILES.keys()],
        index=1,  # Maroua
    )
    locality = LABEL_TO_LOCALITY[locality_label]

    model_label = st.selectbox(
        "Modèle",
        options=list(MODEL_LABELS.keys()),
        index=0,  # MLP PyTorch
    )
    model_name = MODEL_LABELS[model_label]

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        start_month = st.selectbox(
            "Départ",
            options=MONTH_OPTIONS,
            index=MONTH_OPTIONS.index("2026-02"),
        )
    with col_s2:
        horizon_months = st.number_input("Horizon (mois)", min_value=1, max_value=24, value=12, step=1)

    with st.expander("Relevés de compteur", expanded=False):
        readings_df = st.data_editor(
            default_readings_df(),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "Index (kWh)": st.column_config.NumberColumn("Index (kWh)", min_value=0.0, step=1.0),
                "Coeff": st.column_config.NumberColumn("Coeff", min_value=0.1, step=0.1),
            },
            key="readings_editor",
        )

    with st.expander("Appareils initiaux", expanded=False):
        appliances_df = st.data_editor(
            default_appliances_df(),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Puissance (W)": st.column_config.NumberColumn("W", min_value=0.0, step=10.0),
                "Heures/j": st.column_config.NumberColumn("h/j", min_value=0.0, max_value=24.0, step=0.5),
                "Catégorie": st.column_config.SelectboxColumn("Catégorie", options=list(CATEGORY_OPTIONS.keys())),
                "Clim.": st.column_config.CheckboxColumn("Clim."),
            },
            key="appliances_editor",
        )

# --- Scenario customization (collapsed by default for a clean landing screen) ---
with st.expander("Personnaliser les scénarios A et B", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        sc_a_name = st.text_input("Nom du scénario A", value="Scénario A — Référence")
        events_a_df = st.data_editor(
            default_events_a_df(),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Mois": st.column_config.SelectboxColumn("Mois", options=MONTH_OPTIONS),
                "Action": st.column_config.SelectboxColumn("Action", options=list(ACTION_OPTIONS.keys())),
                "Puissance (W)": st.column_config.NumberColumn("W (ajout)", min_value=0.0, step=10.0),
                "Heures/j": st.column_config.NumberColumn("h/j", min_value=0.0, max_value=24.0, step=0.5),
                "Catégorie": st.column_config.SelectboxColumn("Catégorie", options=list(CATEGORY_OPTIONS.keys())),
                "Clim.": st.column_config.CheckboxColumn("Clim."),
            },
            key="events_a_editor",
        )
    with col_b:
        sc_b_name = st.text_input("Nom du scénario B", value="Scénario B — Clim coupée en saison fraîche")
        events_b_df = st.data_editor(
            default_events_b_df(),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            column_config={
                "Mois": st.column_config.SelectboxColumn("Mois", options=MONTH_OPTIONS),
                "Action": st.column_config.SelectboxColumn("Action", options=list(ACTION_OPTIONS.keys())),
                "Puissance (W)": st.column_config.NumberColumn("W (ajout)", min_value=0.0, step=10.0),
                "Heures/j": st.column_config.NumberColumn("h/j", min_value=0.0, max_value=24.0, step=0.5),
                "Catégorie": st.column_config.SelectboxColumn("Catégorie", options=list(CATEGORY_OPTIONS.keys())),
                "Clim.": st.column_config.CheckboxColumn("Clim."),
            },
            key="events_b_editor",
        )

# --- Run simulation directly so results appear immediately ---
try:
    readings = parse_readings(readings_df)
    appliances = parse_appliances(appliances_df)
    events_a = parse_events(events_a_df)
    events_b = parse_events(events_b_df)

    if not sc_a_name.strip() or not sc_b_name.strip():
        raise ValueError("Les noms des scénarios ne peuvent pas être vides.")
    if sc_a_name.strip() == sc_b_name.strip():
        raise ValueError("Les deux scénarios doivent avoir des noms différents.")
    if not appliances:
        raise ValueError("Ajoutez au moins un appareil initial.")

    sc_a = ScenarioConfig(
        name=sc_a_name.strip(),
        start_month=start_month,
        horizon_months=int(horizon_months),
        locality=locality,
        initial_appliances=appliances,
        events=events_a,
        meter_readings=readings,
    )
    sc_b = ScenarioConfig(
        name=sc_b_name.strip(),
        start_month=start_month,
        horizon_months=int(horizon_months),
        locality=locality,
        initial_appliances=appliances,
        events=events_b,
        meter_readings=readings,
    )

    models = get_models()
    result = compare_scenarios([sc_a, sc_b], model_name=model_name, models=models)

    out_a, out_b = result["scenarios"][0], result["scenarios"][1]
    total_a = out_a["total_horizon_kwh"]
    total_b = out_b["total_horizon_kwh"]
    diff_kwh = total_b - total_a
    diff_pct = (100.0 * diff_kwh / total_a) if total_a > 0 else 0.0

    # KPIs
    c1, c2, c3 = st.columns(3)
    c1.metric(out_a["scenario_name"], f"{total_a:,.0f} kWh".replace(",", " "))
    c2.metric(out_b["scenario_name"], f"{total_b:,.0f} kWh".replace(",", " "))
    c3.metric(
        "Écart (B vs A)",
        f"{diff_kwh:+,.0f} kWh".replace(",", " "),
        delta=f"{diff_pct:+.1f} %",
        delta_color="inverse",
    )

    # Chart
    comp_df = pd.DataFrame(result["comparison_table"])
    chart_df = comp_df.set_index("month")[[out_a["scenario_name"], out_b["scenario_name"]]]
    st.line_chart(chart_df, height=340, color=["#1d4ed8", "#0f766e"])

    # Monthly details table
    table_rows = []
    for idx, row in enumerate(result["comparison_table"]):
        ev_b = out_b["monthly"][idx]["events"]
        table_rows.append(
            {
                "Mois": row["month"],
                "Temp. (°C)": row["temp_ref_c"],
                out_a["scenario_name"] + " (kWh)": row[out_a["scenario_name"]],
                out_b["scenario_name"] + " (kWh)": row[out_b["scenario_name"]],
                "Écart (kWh)": row["diff_sc2_vs_sc1_kwh"],
                "Événement (B)": ev_b,
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown(
        f"<p class='app-footnote'>Modèle actif : <strong>{model_label}</strong> · "
        f"Localité : <strong>{locality_label}</strong>. "
        "Estimation conditionnelle basée sur les hypothèses saisies "
        "(modèles entraînés sur REFIT, climat Cameroun simulé).</p>",
        unsafe_allow_html=True,
    )

except Exception as exc:
    st.error(f"Simulation impossible : {exc}")

# --- Optional technical details tucked away ---
with st.expander("Performances des modèles (jeu de test REFIT — 593 jours)", expanded=False):
    metrics = get_metrics()
    bench_rows = []
    for m_key, vals in metrics["models"].items():
        bench_rows.append(
            {
                "Modèle": m_key,
                "1-step MAE (kWh/j)": vals["daily_1step"]["mae"],
                "1-step RMSE (kWh/j)": vals["daily_1step"]["rmse"],
                "1-step R²": vals["daily_1step"]["r2"],
                "Multi-mois MAE (kWh/mois)": vals["monthly_rollout_multimonth"]["mae"],
                "Multi-mois RMSE (kWh/mois)": vals["monthly_rollout_multimonth"]["rmse"],
                "Multi-mois R²": vals["monthly_rollout_multimonth"]["r2"],
            }
        )
    st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)
