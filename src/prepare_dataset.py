"""
Data cleaning and aggregation pipeline for the REFIT household electricity datasets.

Reads raw high-frequency CSV files (CLEAN_House*.csv), removes flagged sensor issues
and physical outliers, integrates power (W) over valid time steps into energy (kWh),
and exports clean daily, monthly, and appliance-profile tables in `data/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

HOUSE_FILES: dict[str, str] = {
    "House1": "CLEAN_House1.csv",
    "House2": "CLEAN_House2.csv",
    "House3": "CLEAN_House3.csv",
    "House4": "CLEAN_House4.csv",
    "House5": "CLEAN_House5.csv",
    "House11": "CLEAN_House11.csv",
}

APPLIANCE_COLS = [f"Appliance{i}" for i in range(1, 10)]
USE_COLS = ["Time", "Unix", "Aggregate"] + APPLIANCE_COLS + ["Issues"]

# Cleaning & physical plausibility thresholds
MAX_DT_SECONDS = 120          # Larger gaps are treated as missing intervals, not constant power
MAX_AGGREGATE_WATTS = 15000   # Upper bound for residential total power (removes 30kW-65kW glitches)
MAX_APPLIANCE_WATTS = 4000    # Upper bound for a single residential plug/circuit appliance
ACTIVE_THRESHOLD_WATTS = 5.0  # Threshold above which an appliance is considered active
MIN_DAILY_HOURS = 18.0        # Minimum recorded hours (75% of 24h) to keep a day as clean


def classify_appliance(active_pct: float, mean_on_w: float) -> str:
    """Assign a behavioral category based on duty cycle and active power."""
    if active_pct >= 70.0 and mean_on_w < 100.0:
        return "always_on_standby"
    if active_pct >= 15.0 and mean_on_w < 250.0:
        return "cyclic_baseload"
    if mean_on_w >= 800.0:
        return "intermittent_heavy"
    return "intermittent_medium"


def process_house(house_id: str, csv_path: Path) -> tuple[pd.DataFrame, list[dict], dict]:
    """Load, clean, integrate energy, and aggregate one house CSV to daily granularity."""
    dtypes = {c: "int32" for c in ["Unix", "Aggregate", "Issues"] + APPLIANCE_COLS}
    df = pd.read_csv(csv_path, usecols=USE_COLS, dtype=dtypes)

    raw_rows = len(df)
    unix = df["Unix"].to_numpy()
    dt = np.diff(unix, prepend=unix[0])
    # Only integrate intervals with strictly positive delta <= MAX_DT_SECONDS
    dt_valid = np.where((dt > 0) & (dt <= MAX_DT_SECONDS), dt, 0).astype(np.float64)

    issues_mask = df["Issues"].to_numpy() > 0
    agg_raw = df["Aggregate"].to_numpy()
    apps_raw = df[APPLIANCE_COLS].to_numpy()

    outlier_agg_mask = (agg_raw < 0) | (agg_raw > MAX_AGGREGATE_WATTS)
    outlier_app_mask = ((apps_raw < 0) | (apps_raw > MAX_APPLIANCE_WATTS)).any(axis=1)
    valid_mask = (~issues_mask) & (~outlier_agg_mask) & (~outlier_app_mask)

    dt_clean_hours = np.where(valid_mask, dt_valid, 0.0) / 3600.0

    # Parse date from Time string (YYYY-MM-DD HH:MM:SS -> YYYY-MM-DD)
    dates = df["Time"].str.slice(0, 10)

    # Build lightweight calculation DataFrame for fast vectorized groupby
    calc = pd.DataFrame({
        "date": dates,
        "valid_row": valid_mask.astype(np.int32),
        "issue_row": issues_mask.astype(np.int32),
        "outlier_row": ((~issues_mask) & (outlier_agg_mask | outlier_app_mask)).astype(np.int32),
        "recorded_hours": dt_clean_hours,
        "agg_kwh_measured": (np.where(valid_mask, agg_raw, 0.0) * dt_clean_hours) / 1000.0,
    })

    app_profiles = []
    total_valid_hours = float(dt_clean_hours.sum())
    total_agg_kwh = float(calc["agg_kwh_measured"].sum())

    for idx, col in enumerate(APPLIANCE_COLS, start=1):
        vals = apps_raw[:, idx - 1]
        vals_clean = np.where(valid_mask, vals, 0.0)
        active = valid_mask & (vals > ACTIVE_THRESHOLD_WATTS)
        on_hours = np.where(active, dt_clean_hours, 0.0)
        kwh = (vals_clean * dt_clean_hours) / 1000.0

        calc[f"app{idx}_kwh_measured"] = kwh
        calc[f"app{idx}_hours_on_measured"] = on_hours

        # House-level appliance profile
        app_total_kwh = float(kwh.sum())
        app_total_on_h = float(on_hours.sum())
        active_vals = vals[active]
        active_pct = (100.0 * app_total_on_h / total_valid_hours) if total_valid_hours > 0 else 0.0
        mean_on_w = float(active_vals.mean()) if len(active_vals) > 0 else 0.0
        median_on_w = float(np.median(active_vals)) if len(active_vals) > 0 else 0.0
        p95_on_w = float(np.percentile(active_vals, 95)) if len(active_vals) > 0 else 0.0

        app_profiles.append({
            "house_id": house_id,
            "appliance_id": col,
            "total_kwh": round(app_total_kwh, 2),
            "share_of_agg_pct": round(100.0 * app_total_kwh / total_agg_kwh, 2) if total_agg_kwh > 0 else 0.0,
            "active_time_pct": round(active_pct, 2),
            "avg_hours_per_day": round(app_total_on_h / (total_valid_hours / 24.0), 2) if total_valid_hours > 0 else 0.0,
            "mean_on_w": round(mean_on_w, 1),
            "median_on_w": round(median_on_w, 1),
            "p95_on_w": round(p95_on_w, 1),
            "category": classify_appliance(active_pct, mean_on_w),
        })

    # Daily aggregation
    daily = calc.groupby("date", sort=True).sum(numeric_only=True).reset_index()
    daily.insert(0, "house_id", house_id)

    # Raw row count per day
    raw_counts = dates.value_counts()
    daily["raw_rows"] = daily["date"].map(raw_counts).astype(int)

    # Calendar features
    dt_index = pd.to_datetime(daily["date"])
    daily["year"] = dt_index.dt.year
    daily["month"] = dt_index.dt.month
    daily["day"] = dt_index.dt.day
    daily["dayofweek"] = dt_index.dt.dayofweek
    daily["is_weekend"] = (daily["dayofweek"] >= 5).astype(int)
    daily["dayofyear"] = dt_index.dt.dayofyear
    daily["completeness"] = (daily["recorded_hours"] / 24.0).clip(upper=1.0)

    # Scale energy & active hours to a full 24h day where recorded_hours > 0
    scale = np.where(daily["recorded_hours"] > 0, 24.0 / daily["recorded_hours"], 0.0)
    daily["agg_kwh"] = daily["agg_kwh_measured"] * scale

    apps_kwh_measured = np.zeros(len(daily), dtype=np.float64)
    total_app_hours_measured = np.zeros(len(daily), dtype=np.float64)
    n_active_apps = np.zeros(len(daily), dtype=np.int32)

    for idx in range(1, 10):
        kwh_m = daily[f"app{idx}_kwh_measured"].to_numpy()
        hrs_m = daily[f"app{idx}_hours_on_measured"].to_numpy()
        apps_kwh_measured += kwh_m
        total_app_hours_measured += hrs_m

        daily[f"app{idx}_kwh"] = kwh_m * scale
        daily[f"app{idx}_hours_on"] = np.clip(hrs_m * scale, 0.0, 24.0)
        daily[f"app{idx}_mean_on_w"] = np.where(hrs_m > 1e-4, (kwh_m * 1000.0) / hrs_m, 0.0)
        n_active_apps += ((hrs_m * scale) >= 0.1).astype(np.int32)

    daily["apps_kwh_measured"] = apps_kwh_measured
    daily["apps_kwh"] = apps_kwh_measured * scale
    daily["residual_kwh"] = daily["agg_kwh"] - daily["apps_kwh"]
    daily["total_app_hours_on"] = total_app_hours_measured * scale
    daily["n_active_appliances"] = n_active_apps
    daily["is_clean_day"] = (
        (daily["recorded_hours"] >= MIN_DAILY_HOURS) & (daily["agg_kwh"] > 0)
    ).astype(int)

    audit = {
        "house_id": house_id,
        "raw_rows": int(raw_rows),
        "issues_rows_removed": int(issues_mask.sum()),
        "outlier_rows_removed": int(((~issues_mask) & (outlier_agg_mask | outlier_app_mask)).sum()),
        "valid_rows": int(valid_mask.sum()),
        "valid_rows_pct": round(100.0 * valid_mask.sum() / raw_rows, 2),
        "total_days_seen": int(len(daily)),
        "clean_days_kept": int(daily["is_clean_day"].sum()),
        "partial_days_flagged": int((daily["is_clean_day"] == 0).sum()),
        "clean_total_kwh_measured": round(total_agg_kwh, 2),
    }
    return daily, app_profiles, audit


def build_monthly_table(daily_clean: pd.DataFrame) -> pd.DataFrame:
    """Aggregate clean daily records into monthly household summaries."""
    df = daily_clean.copy()
    dt_index = pd.to_datetime(df["date"])
    df["calendar_days_in_month"] = dt_index.dt.days_in_month

    agg_dict: dict[str, str] = {
        "calendar_days_in_month": "first",
        "date": "count",
        "recorded_hours": "sum",
        "agg_kwh_measured": "sum",
        "agg_kwh": "mean",
        "apps_kwh": "mean",
        "residual_kwh": "mean",
        "total_app_hours_on": "mean",
        "n_active_appliances": "mean",
    }
    for idx in range(1, 10):
        agg_dict[f"app{idx}_kwh"] = "mean"
        agg_dict[f"app{idx}_hours_on"] = "mean"

    monthly = (
        df.groupby(["house_id", "year", "month"], as_index=False)
        .agg(agg_dict)
        .rename(columns={
            "date": "clean_days",
            "agg_kwh": "mean_daily_agg_kwh",
            "apps_kwh": "mean_daily_apps_kwh",
            "residual_kwh": "mean_daily_residual_kwh",
            "total_app_hours_on": "mean_daily_app_hours_on",
            "n_active_appliances": "mean_daily_active_appliances",
        })
    )

    monthly["month_completeness"] = (
        monthly["clean_days"] / monthly["calendar_days_in_month"]
    ).clip(upper=1.0)
    monthly["agg_kwh_est_month"] = (
        monthly["mean_daily_agg_kwh"] * monthly["calendar_days_in_month"]
    )
    monthly["apps_kwh_est_month"] = (
        monthly["mean_daily_apps_kwh"] * monthly["calendar_days_in_month"]
    )
    monthly["residual_kwh_est_month"] = (
        monthly["mean_daily_residual_kwh"] * monthly["calendar_days_in_month"]
    )

    for idx in range(1, 10):
        monthly = monthly.rename(columns={
            f"app{idx}_kwh": f"mean_daily_app{idx}_kwh",
            f"app{idx}_hours_on": f"mean_daily_app{idx}_hours_on",
        })
        monthly[f"app{idx}_kwh_est_month"] = (
            monthly[f"mean_daily_app{idx}_kwh"] * monthly["calendar_days_in_month"]
        )

    return monthly.sort_values(["house_id", "year", "month"]).reset_index(drop=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_daily = []
    all_profiles = []
    audits = []

    for house_id, filename in HOUSE_FILES.items():
        csv_path = BASE_DIR / filename
        print(f"Processing {house_id} ({filename})...")
        daily, profiles, audit = process_house(house_id, csv_path)
        all_daily.append(daily)
        all_profiles.extend(profiles)
        audits.append(audit)
        print(
            f"  -> valid_rows={audit['valid_rows']:,}/{audit['raw_rows']:,} "
            f"({audit['valid_rows_pct']}%), clean_days={audit['clean_days_kept']}/{audit['total_days_seen']}"
        )

    daily_all_df = pd.concat(all_daily, ignore_index=True).sort_values(["house_id", "date"])
    daily_clean_df = daily_all_df[daily_all_df["is_clean_day"] == 1].drop(columns=["is_clean_day"]).reset_index(drop=True)
    monthly_df = build_monthly_table(daily_clean_df)
    profiles_df = pd.DataFrame(all_profiles)

    daily_all_path = DATA_DIR / "daily_consumption_all.csv"
    daily_clean_path = DATA_DIR / "daily_consumption_clean.csv"
    monthly_path = DATA_DIR / "monthly_consumption.csv"
    profiles_path = DATA_DIR / "appliance_profiles.csv"
    audit_path = DATA_DIR / "cleaning_report.json"

    daily_all_df.to_csv(daily_all_path, index=False)
    daily_clean_df.to_csv(daily_clean_path, index=False)
    monthly_df.to_csv(monthly_path, index=False)
    profiles_df.to_csv(profiles_path, index=False)
    audit_path.write_text(json.dumps(audits, indent=2), encoding="utf-8")

    print("\n=== Cleaning Complete ===")
    print(f"Saved: {daily_all_path} ({len(daily_all_df):,} rows)")
    print(f"Saved: {daily_clean_path} ({len(daily_clean_df):,} rows)")
    print(f"Saved: {monthly_path} ({len(monthly_df):,} rows)")
    print(f"Saved: {profiles_path} ({len(profiles_df):,} rows)")
    print(f"Saved: {audit_path}")


if __name__ == "__main__":
    main()
