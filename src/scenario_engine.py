"""
Prospective scenario engine for monthly household electricity forecasting.

Translates meter reading history, initial appliances, future monthly events
(add, remove, pause, resume), and Cameroon locality climate profiles (explicitly
flagged as contextual simulation profiles) into daily tabular features fed
autoregressively to the trained models (PyTorch MLP, Random Forest, Linear Regression).
"""

from __future__ import annotations

import calendar
import pickle
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch

from features import FEATURE_COLS
from train_models import TabularMLP

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"

CategoryType = Literal[
    "intermittent_heavy",
    "cyclic_baseload",
    "intermittent_medium",
    "always_on_standby",
]
EventAction = Literal["add", "remove", "pause", "resume"]

# Documented reference monthly average temperatures (°C) for Cameroon localities
# Flagged as contextual reference climate profiles for prospective simulation
CAMEROON_CLIMATE_PROFILES: dict[str, dict] = {
    "Aucun ajustement climatique (REFIT brut)": {
        "temps_c": [20.0] * 12,
        "description": "Utilisation directe des durées saisies sans modulation thermique.",
        "is_simulated_context": False,
    },
    "Maroua (Extrême-Nord — Soudano-sahélien)": {
        "temps_c": [24.5, 27.5, 31.5, 33.5, 32.0, 29.0, 26.8, 26.0, 26.8, 28.5, 27.5, 25.0],
        "description": "Forte chaleur de mars à mai (~31.5–33.5 °C), saison des pluies plus fraîche en juil.–sept. (~26–27 °C).",
        "is_simulated_context": True,
    },
    "Yaoundé (Centre — Équatorial tempéré)": {
        "temps_c": [24.8, 25.5, 25.4, 24.8, 24.2, 23.4, 22.6, 22.5, 23.2, 23.6, 24.2, 24.4],
        "description": "Climat modéré d'altitude (~22.5–25.5 °C) avec légère fraîcheur de juin à septembre.",
        "is_simulated_context": True,
    },
    "Douala (Littoral — Équatorial humide)": {
        "temps_c": [27.8, 28.4, 28.3, 27.9, 27.3, 26.2, 25.1, 25.0, 25.6, 26.3, 27.1, 27.6],
        "description": "Chaud et humide toute l'année (~25.0–28.4 °C), pic thermique en fév.–avr.",
        "is_simulated_context": True,
    },
}

DEFAULT_APPLIANCE_PRESETS: list[dict] = [
    {"name": "Réfrigérateur", "power_w": 120.0, "hours_per_day": 10.0, "category": "cyclic_baseload", "climate_sensitive": True},
    {"name": "Congélateur", "power_w": 150.0, "hours_per_day": 9.0, "category": "cyclic_baseload", "climate_sensitive": True},
    {"name": "Éclairage & Veilles", "power_w": 80.0, "hours_per_day": 6.0, "category": "always_on_standby", "climate_sensitive": False},
    {"name": "Télévision & Box", "power_w": 90.0, "hours_per_day": 5.0, "category": "intermittent_medium", "climate_sensitive": False},
    {"name": "Ventilateur", "power_w": 65.0, "hours_per_day": 8.0, "category": "intermittent_medium", "climate_sensitive": True},
    {"name": "Climatiseur (1.5 CV)", "power_w": 1350.0, "hours_per_day": 6.0, "category": "intermittent_heavy", "climate_sensitive": True},
    {"name": "Fer à repasser", "power_w": 1200.0, "hours_per_day": 0.5, "category": "intermittent_heavy", "climate_sensitive": False},
    {"name": "Chauffe-eau / Bouilloire", "power_w": 1800.0, "hours_per_day": 0.4, "category": "intermittent_heavy", "climate_sensitive": False},
]


@dataclass
class MeterReading:
    reading_date: str  # YYYY-MM-DD
    index_kwh: float
    meter_coeff: float = 1.0


@dataclass
class ApplianceItem:
    name: str
    power_w: float
    hours_per_day: float
    category: CategoryType = "intermittent_medium"
    climate_sensitive: bool = False
    active: bool = True


@dataclass
class ApplianceEvent:
    month: str  # YYYY-MM
    action: EventAction
    appliance_name: str
    power_w: float = 0.0
    hours_per_day: float = 0.0
    category: CategoryType = "intermittent_medium"
    climate_sensitive: bool = False


@dataclass
class ScenarioConfig:
    name: str
    start_month: str  # YYYY-MM
    horizon_months: int
    locality: str
    initial_appliances: list[ApplianceItem]
    events: list[ApplianceEvent] = field(default_factory=list)
    baseline_daily_kwh: float | None = None
    meter_readings: list[MeterReading] = field(default_factory=list)
    reference_house_id: str | None = None


def compute_baseline_from_readings(readings: list[MeterReading]) -> dict:
    """Compute interval consumptions and weighted daily baseline from meter index readings."""
    if len(readings) < 2:
        raise ValueError("Au moins 2 relevés d'index sont nécessaires pour calculer un historique.")
    ordered = sorted(readings, key=lambda r: r.reading_date)
    intervals = []
    total_kwh = 0.0
    total_days = 0
    for r1, r2 in zip(ordered[:-1], ordered[1:]):
        d1 = date.fromisoformat(r1.reading_date)
        d2 = date.fromisoformat(r2.reading_date)
        days = (d2 - d1).days
        if days <= 0:
            raise ValueError(f"Dates invalides ou identiques : {r1.reading_date} -> {r2.reading_date}")
        delta_idx = r2.index_kwh - r1.index_kwh
        if delta_idx < 0:
            raise ValueError(f"Index décroissant ({r1.index_kwh} -> {r2.index_kwh}).")
        kwh = delta_idx * r2.meter_coeff
        intervals.append({
            "from": r1.reading_date,
            "to": r2.reading_date,
            "days": days,
            "kwh": round(kwh, 2),
            "daily_kwh": round(kwh / days, 2),
        })
        total_kwh += kwh
        total_days += days

    return {
        "intervals": intervals,
        "total_kwh": round(total_kwh, 2),
        "total_days": total_days,
        "avg_daily_kwh": round(total_kwh / total_days, 3),
        "last_date": ordered[-1].reading_date,
    }


def load_trained_models(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    """Load Linear Regression, Random Forest, and PyTorch MLP from artifacts."""
    with open(artifacts_dir / "sklearn_models.pkl", "rb") as fp:
        sk_bundle = pickle.load(fp)

    ckpt = torch.load(artifacts_dir / "mlp_model.pt", map_location="cpu", weights_only=False)
    mlp = TabularMLP(
        in_features=ckpt["in_features"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=ckpt["dropout"],
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()

    mean_arr = np.array(ckpt["scaler_mean"], dtype=np.float32)
    scale_arr = np.array(ckpt["scaler_scale"], dtype=np.float32)

    def predict_mlp(x: np.ndarray) -> np.ndarray:
        x_s = ((x - mean_arr) / scale_arr).astype(np.float32)
        with torch.no_grad():
            preds = mlp(torch.from_numpy(x_s)).numpy()
        return np.clip(preds, 0.0, None)

    def predict_lin(x: np.ndarray) -> np.ndarray:
        return np.clip(
            sk_bundle["lin_model"].predict(sk_bundle["lin_scaler"].transform(x)),
            0.0,
            None,
        )

    def predict_rf(x: np.ndarray) -> np.ndarray:
        return np.clip(sk_bundle["rf_model"].predict(x), 0.0, None)

    return {
        "MLP_PyTorch": predict_mlp,
        "RandomForest": predict_rf,
        "LinearRegression": predict_lin,
    }


def _climate_multiplier(temp_c: float, category: str, climate_sensitive: bool) -> float:
    """
    Transparent thermal modulation factor for climate-sensitive appliances.
    Reference baseline temperature = 25.0 °C.
    """
    if not climate_sensitive:
        return 1.0
    delta_t = temp_c - 25.0
    if category == "intermittent_heavy":
        # Cooling (AC) increases ~7% per °C above 25°C, decreases ~6% per °C below 25°C
        return float(np.clip(1.0 + 0.07 * delta_t, 0.40, 1.70))
    if category == "cyclic_baseload":
        # Fridge/freezer compressor works slightly harder in hotter weather (~2% per °C)
        return float(np.clip(1.0 + 0.02 * delta_t, 0.85, 1.30))
    # Fans / medium climate-sensitive loads
    return float(np.clip(1.0 + 0.04 * delta_t, 0.55, 1.50))


def _month_range(start_ym: str, horizon_months: int) -> list[tuple[int, int]]:
    year, month = map(int, start_ym.split("-"))
    out = []
    for _ in range(horizon_months):
        out.append((year, month))
        month += 1
        if month > 12:
            month = 1
            year += 1
    return out


def _seed_history(config: ScenarioConfig) -> tuple[list[float], list[float]]:
    """Initialize 30-day rolling history from house data, meter readings, or manual baseline."""
    base_apps_kwh = sum(
        (a.power_w * a.hours_per_day) / 1000.0
        for a in config.initial_appliances
        if a.active
    )

    if config.reference_house_id:
        df = pd.read_csv(DATA_DIR / "modeling_daily.csv")
        sub = df[df["house_id"] == config.reference_house_id].sort_values("date")
        if len(sub) >= 30:
            agg_hist = list(sub["agg_kwh"].tail(30).to_numpy(dtype=float))
            res_hist = list(sub["est_residual_kwh"].tail(30).to_numpy(dtype=float))
            return agg_hist, res_hist

    if config.meter_readings and len(config.meter_readings) >= 2:
        info = compute_baseline_from_readings(config.meter_readings)
        daily_base = float(info["avg_daily_kwh"])
    elif config.baseline_daily_kwh is not None:
        daily_base = float(config.baseline_daily_kwh)
    else:
        # Sensible household baseline if none supplied: initial appliances + ~4.5 kWh/day unmeasured base
        daily_base = max(base_apps_kwh + 4.5, base_apps_kwh * 1.35)

    res_base = max(0.5, daily_base - base_apps_kwh)
    return [daily_base] * 30, [res_base] * 30


def simulate_scenario(
    config: ScenarioConfig,
    models: dict | None = None,
    model_name: str = "MLP_PyTorch",
) -> dict:
    """
    Run day-by-day autoregressive simulation for a scenario and aggregate monthly results.
    """
    if models is None:
        models = load_trained_models()
    if model_name not in models:
        raise ValueError(f"Modèle inconnu: {model_name}. Choix: {list(models.keys())}")
    predict_fn = models[model_name]

    climate_info = CAMEROON_CLIMATE_PROFILES.get(
        config.locality,
        CAMEROON_CLIMATE_PROFILES["Aucun ajustement climatique (REFIT brut)"],
    )

    # Deep copy appliance list for stateful monthly transitions
    appliances: dict[str, ApplianceItem] = {
        a.name: ApplianceItem(
            name=a.name,
            power_w=a.power_w,
            hours_per_day=a.hours_per_day,
            category=a.category,
            climate_sensitive=a.climate_sensitive,
            active=a.active,
        )
        for a in config.initial_appliances
    }

    events_by_month: dict[str, list[ApplianceEvent]] = {}
    for ev in config.events:
        events_by_month.setdefault(ev.month, []).append(ev)

    agg_hist, res_hist = _seed_history(config)
    months = _month_range(config.start_month, config.horizon_months)

    monthly_rows = []
    daily_rows = []

    for year, month in months:
        ym = f"{year:04d}-{month:02d}"
        applied_events = []
        for ev in events_by_month.get(ym, []):
            if ev.action == "add":
                appliances[ev.appliance_name] = ApplianceItem(
                    name=ev.appliance_name,
                    power_w=ev.power_w,
                    hours_per_day=ev.hours_per_day,
                    category=ev.category,
                    climate_sensitive=ev.climate_sensitive,
                    active=True,
                )
                applied_events.append(f"+ Ajout: {ev.appliance_name} ({ev.power_w:.0f}W, {ev.hours_per_day:.1f}h/j)")
            elif ev.action == "remove":
                if ev.appliance_name in appliances:
                    del appliances[ev.appliance_name]
                    applied_events.append(f"- Retrait: {ev.appliance_name}")
            elif ev.action == "pause":
                if ev.appliance_name in appliances:
                    appliances[ev.appliance_name].active = False
                    applied_events.append(f"|| Arrêt: {ev.appliance_name}")
            elif ev.action == "resume":
                if ev.appliance_name in appliances:
                    appliances[ev.appliance_name].active = True
                    applied_events.append(f"> Reprise: {ev.appliance_name}")

        temp_c = float(climate_info["temps_c"][month - 1])
        is_sim_climate = bool(climate_info["is_simulated_context"])

        # Compute effective equipment features for this month
        est_apps_kwh = 0.0
        est_heavy_kwh = 0.0
        est_cyclic_kwh = 0.0
        est_other_kwh = 0.0
        total_hours = 0.0
        n_active = 0
        max_power_w = 0.0

        for app in appliances.values():
            if not app.active or app.hours_per_day <= 0 or app.power_w <= 0:
                continue
            mult = _climate_multiplier(temp_c, app.category, app.climate_sensitive) if is_sim_climate else 1.0
            eff_hours = min(24.0, app.hours_per_day * mult)
            kwh_day = (app.power_w * eff_hours) / 1000.0
            est_apps_kwh += kwh_day
            total_hours += eff_hours
            if eff_hours >= 0.1:
                n_active += 1
            if app.power_w > max_power_w:
                max_power_w = app.power_w

            if app.category == "intermittent_heavy":
                est_heavy_kwh += kwh_day
            elif app.category == "cyclic_baseload":
                est_cyclic_kwh += kwh_day
            else:
                est_other_kwh += kwh_day

        n_days = calendar.monthrange(year, month)[1]
        month_pred_kwh = 0.0

        for day_num in range(1, n_days + 1):
            d = date(year, month, day_num)
            doy = d.timetuple().tm_yday
            dow = d.weekday()
            is_wknd = 1 if dow >= 5 else 0

            last_30_agg = agg_hist[-30:]
            last_7_agg = agg_hist[-7:]
            last_30_res = res_hist[-30:]

            feat_map = {
                "hist_agg_7d": float(np.mean(last_7_agg)),
                "hist_agg_30d": float(np.mean(last_30_agg)),
                "hist_agg_std_30d": float(np.std(last_30_agg, ddof=1)) if len(last_30_agg) > 2 else 0.0,
                "hist_residual_30d": float(np.mean(last_30_res)),
                "hist_lag_1d": float(agg_hist[-1]),
                "hist_lag_7d": float(agg_hist[-7]) if len(agg_hist) >= 7 else float(np.mean(last_30_agg)),
                "est_apps_kwh": est_apps_kwh,
                "est_heavy_kwh": est_heavy_kwh,
                "est_cyclic_kwh": est_cyclic_kwh,
                "est_other_kwh": est_other_kwh,
                "total_app_hours_on": total_hours,
                "n_active_appliances": n_active,
                "max_active_power_w": max_power_w,
                "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
                "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
                "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
                "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
                "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
                "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
                "is_weekend": is_wknd,
            }

            x_row = np.array([[feat_map[c] for c in FEATURE_COLS]], dtype=np.float64)
            # Total household consumption cannot be physically lower than active declared appliances
            y_hat = float(max(est_apps_kwh, predict_fn(x_row)[0]))

            agg_hist.append(y_hat)
            res_hist.append(max(0.0, y_hat - est_apps_kwh))
            month_pred_kwh += y_hat

            daily_rows.append({
                "date": d.isoformat(),
                "month_ym": ym,
                "pred_agg_kwh": round(y_hat, 3),
                "est_apps_kwh": round(est_apps_kwh, 3),
            })

        monthly_rows.append({
            "month": ym,
            "days": n_days,
            "temp_ref_c": temp_c,
            "n_active_appliances": n_active,
            "est_apps_kwh_month": round(est_apps_kwh * n_days, 2),
            "pred_total_kwh": round(month_pred_kwh, 2),
            "pred_daily_mean_kwh": round(month_pred_kwh / n_days, 2),
            "events": "; ".join(applied_events) if applied_events else "-",
        })

    total_kwh = round(sum(r["pred_total_kwh"] for r in monthly_rows), 2)
    return {
        "scenario_name": config.name,
        "model_name": model_name,
        "locality": config.locality,
        "is_simulated_climate": bool(climate_info["is_simulated_context"]),
        "total_horizon_kwh": total_kwh,
        "monthly": monthly_rows,
        "daily": daily_rows,
        "disclaimer": (
            "Estimation conditionnelle basée sur les hypothèses saisies (équipements, durées, "
            "historique) et les profils climatiques de référence. Ne constitue pas une valeur certaine."
        ),
    }


def compare_scenarios(
    scenarios: list[ScenarioConfig],
    model_name: str = "MLP_PyTorch",
    models: dict | None = None,
) -> dict:
    """Run multiple scenarios with the same trained model and build a monthly comparison table."""
    if models is None:
        models = load_trained_models()
    outputs = [simulate_scenario(sc, models=models, model_name=model_name) for sc in scenarios]

    base = outputs[0]
    comparison = []
    for idx_m, m_row in enumerate(base["monthly"]):
        entry = {"month": m_row["month"], "temp_ref_c": m_row["temp_ref_c"]}
        for out in outputs:
            sc_m = out["monthly"][idx_m]
            entry[out["scenario_name"]] = sc_m["pred_total_kwh"]
        if len(outputs) >= 2:
            entry["diff_sc2_vs_sc1_kwh"] = round(
                outputs[1]["monthly"][idx_m]["pred_total_kwh"] - m_row["pred_total_kwh"],
                2,
            )
        comparison.append(entry)

    return {
        "model_name": model_name,
        "scenarios": outputs,
        "comparison_table": comparison,
        "disclaimer": base["disclaimer"],
    }


if __name__ == "__main__":
    # Quick end-to-end verification test: Maroua AC all year vs AC paused in cool/rainy months
    base_apps = [
        ApplianceItem("Réfrigérateur", 120.0, 10.0, "cyclic_baseload", climate_sensitive=True),
        ApplianceItem("Éclairage & Veilles", 80.0, 6.0, "always_on_standby", climate_sensitive=False),
        ApplianceItem("Ventilateur", 65.0, 8.0, "intermittent_medium", climate_sensitive=True),
        ApplianceItem("Climatiseur (1.5 CV)", 1350.0, 6.0, "intermittent_heavy", climate_sensitive=True),
    ]
    readings = [
        MeterReading("2025-11-01", 1200.0),
        MeterReading("2025-12-01", 1560.0),
        MeterReading("2026-01-01", 1932.0),
    ]
    sc_all_year = ScenarioConfig(
        name="Scénario A : Climatiseur toute l'année",
        start_month="2026-02",
        horizon_months=12,
        locality="Maroua (Extrême-Nord — Soudano-sahélien)",
        initial_appliances=base_apps,
        meter_readings=readings,
    )
    sc_seasonal = ScenarioConfig(
        name="Scénario B : Clim arrêtée juil.–sept. & déc.–jan.",
        start_month="2026-02",
        horizon_months=12,
        locality="Maroua (Extrême-Nord — Soudano-sahélien)",
        initial_appliances=base_apps,
        meter_readings=readings,
        events=[
            ApplianceEvent("2026-07", "pause", "Climatiseur (1.5 CV)"),
            ApplianceEvent("2026-10", "resume", "Climatiseur (1.5 CV)"),
            ApplianceEvent("2026-12", "pause", "Climatiseur (1.5 CV)"),
        ],
    )
    res = compare_scenarios([sc_all_year, sc_seasonal], model_name="MLP_PyTorch")
    print(f"Total {res['scenarios'][0]['scenario_name']}: {res['scenarios'][0]['total_horizon_kwh']} kWh")
    print(f"Total {res['scenarios'][1]['scenario_name']}: {res['scenarios'][1]['total_horizon_kwh']} kWh")
    for row in res["comparison_table"]:
        print(row)
