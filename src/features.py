"""
Feature engineering and leakage-free temporal splitting for household electricity forecasting.

All household-level appliance nominal powers and historical consumption statistics are
computed strictly from past observations (and training-only nominal powers) so that
the resulting features match what a prospective scenario engine can supply at inference.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

FEATURE_COLS = [
    # Historical electrical consumption (strictly past)
    "hist_agg_7d",
    "hist_agg_30d",
    "hist_agg_std_30d",
    "hist_residual_30d",
    "hist_lag_1d",
    "hist_lag_7d",
    # Appliance & utilization features (scenario-controllable)
    "est_apps_kwh",
    "est_heavy_kwh",
    "est_cyclic_kwh",
    "est_other_kwh",
    "total_app_hours_on",
    "n_active_appliances",
    "max_active_power_w",
    # Temporal & seasonal context
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]

TARGET_COL = "agg_kwh"


def compute_train_appliance_metadata(
    train_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
) -> dict[tuple[str, int], dict[str, float | str]]:
    """
    Compute robust nominal power (W) and category per (house_id, appliance_idx)
    using only the training period to prevent test leakage.
    """
    cat_lookup = {
        (row["house_id"], int(row["appliance_id"].replace("Appliance", ""))): row["category"]
        for _, row in profiles_df.iterrows()
    }
    meta: dict[tuple[str, int], dict[str, float | str]] = {}
    for house_id, grp in train_df.groupby("house_id"):
        for idx in range(1, 10):
            hrs = grp[f"app{idx}_hours_on"].to_numpy()
            kwh = grp[f"app{idx}_kwh"].to_numpy()
            active = hrs >= 0.1
            if active.any():
                # Total energy divided by total active hours in train gives a stable nominal power
                nominal_w = float((kwh[active].sum() * 1000.0) / max(hrs[active].sum(), 1e-6))
            else:
                nominal_w = 0.0
            meta[(house_id, idx)] = {
                "nominal_w": nominal_w,
                "category": cat_lookup.get((house_id, idx), "intermittent_medium"),
            }
    return meta


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar encodings (month, day of year, day of week)."""
    out = df.copy()
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["dayofyear"] / 365.25)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dayofweek"] / 7.0)
    return out


def build_feature_dataset(
    daily_clean_path: Path | None = None,
    profiles_path: Path | None = None,
    train_ratio: float = 0.80,
) -> tuple[pd.DataFrame, dict]:
    """
    Build the full feature table with a per-house chronological train/val/test split.

    Split strategy per house (chronological):
      - First 65% of clean days -> 'train'
      - Next 15% of clean days  -> 'val' (for MLP early stopping & hyperparameter choice)
      - Last 20% of clean days  -> 'test' (held-out future evaluation)
    """
    daily_clean_path = daily_clean_path or (DATA_DIR / "daily_consumption_clean.csv")
    profiles_path = profiles_path or (DATA_DIR / "appliance_profiles.csv")

    raw = pd.read_csv(daily_clean_path)
    profiles = pd.read_csv(profiles_path)
    raw["date_dt"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values(["house_id", "date_dt"]).reset_index(drop=True)

    # Assign chronological split per house BEFORE computing train-only appliance metadata
    splits = np.empty(len(raw), dtype=object)
    split_dates: dict[str, dict[str, str]] = {}
    for house_id, idx_vals in raw.groupby("house_id").groups.items():
        pos = np.sort(np.array(list(idx_vals)))
        n = len(pos)
        n_train = int(round(n * (train_ratio - 0.15)))  # 65%
        n_val = int(round(n * 0.15))                    # 15%
        splits[pos[:n_train]] = "train"
        splits[pos[n_train : n_train + n_val]] = "val"
        splits[pos[n_train + n_val :]] = "test"
        split_dates[house_id] = {
            "train_end": str(raw.loc[pos[n_train - 1], "date"]),
            "val_end": str(raw.loc[pos[n_train + n_val - 1], "date"]),
            "test_start": str(raw.loc[pos[n_train + n_val], "date"]),
            "test_end": str(raw.loc[pos[-1], "date"]),
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n - n_train - n_val,
        }
    raw["split"] = splits

    train_only = raw[raw["split"].isin(["train", "val"])]
    app_meta = compute_train_appliance_metadata(train_only, profiles)

    # Build equipment features from train-period nominal powers * daily hours_on
    est_apps = np.zeros(len(raw), dtype=np.float64)
    est_heavy = np.zeros(len(raw), dtype=np.float64)
    est_cyclic = np.zeros(len(raw), dtype=np.float64)
    est_other = np.zeros(len(raw), dtype=np.float64)
    max_power = np.zeros(len(raw), dtype=np.float64)

    house_arr = raw["house_id"].to_numpy()
    for i in range(len(raw)):
        h = house_arr[i]
        tot_e = 0.0
        heavy_e = 0.0
        cyc_e = 0.0
        oth_e = 0.0
        max_w = 0.0
        for app_idx in range(1, 10):
            hrs = float(raw.at[i, f"app{app_idx}_hours_on"])
            info = app_meta[(h, app_idx)]
            nom_w = float(info["nominal_w"])
            cat = str(info["category"])
            e_kwh = (nom_w * hrs) / 1000.0
            tot_e += e_kwh
            if cat == "intermittent_heavy":
                heavy_e += e_kwh
            elif cat == "cyclic_baseload":
                cyc_e += e_kwh
            else:
                oth_e += e_kwh
            if hrs >= 0.1 and nom_w > max_w:
                max_w = nom_w
        est_apps[i] = tot_e
        est_heavy[i] = heavy_e
        est_cyclic[i] = cyc_e
        est_other[i] = oth_e
        max_power[i] = max_w

    raw["est_apps_kwh"] = est_apps
    raw["est_heavy_kwh"] = est_heavy
    raw["est_cyclic_kwh"] = est_cyclic
    raw["est_other_kwh"] = est_other
    raw["max_active_power_w"] = max_power
    raw["est_residual_kwh"] = raw["agg_kwh"] - raw["est_apps_kwh"]

    # Compute strictly past historical consumption features on a continuous calendar grid per house
    enriched_parts = []
    for house_id, grp in raw.groupby("house_id", sort=False):
        grp = grp.sort_values("date_dt").copy()
        full_dates = pd.date_range(grp["date_dt"].min(), grp["date_dt"].max(), freq="D")
        cal = pd.DataFrame({"date_dt": full_dates}).merge(
            grp[["date_dt", "agg_kwh", "est_residual_kwh"]],
            on="date_dt",
            how="left",
        )
        # Strictly past values (shift by 1 calendar day)
        agg_past = cal["agg_kwh"].shift(1)
        res_past = cal["est_residual_kwh"].shift(1)

        cal["hist_agg_7d"] = agg_past.rolling(window=7, min_periods=1).mean()
        cal["hist_agg_30d"] = agg_past.rolling(window=30, min_periods=1).mean()
        cal["hist_agg_std_30d"] = agg_past.rolling(window=30, min_periods=3).std().fillna(0.0)
        cal["hist_residual_30d"] = res_past.rolling(window=30, min_periods=1).mean()
        cal["hist_lag_1d"] = agg_past.ffill(limit=5)
        cal["hist_lag_7d"] = cal["agg_kwh"].shift(7).ffill(limit=5)

        # Fallback if a 7-day/30-day window had an extended outage > 7 days
        cal["hist_agg_7d"] = cal["hist_agg_7d"].ffill()
        cal["hist_agg_30d"] = cal["hist_agg_30d"].ffill()
        cal["hist_residual_30d"] = cal["hist_residual_30d"].ffill()
        cal["hist_lag_1d"] = cal["hist_lag_1d"].fillna(cal["hist_agg_7d"])
        cal["hist_lag_7d"] = cal["hist_lag_7d"].fillna(cal["hist_agg_30d"])

        merged = grp.merge(
            cal[
                [
                    "date_dt",
                    "hist_agg_7d",
                    "hist_agg_30d",
                    "hist_agg_std_30d",
                    "hist_residual_30d",
                    "hist_lag_1d",
                    "hist_lag_7d",
                ]
            ],
            on="date_dt",
            how="left",
        )
        # Drop the very first few warm-up days per house where history is NaN
        merged = merged.dropna(subset=["hist_agg_7d", "hist_agg_30d", "hist_residual_30d"])
        enriched_parts.append(merged)

    df_out = pd.concat(enriched_parts, ignore_index=True)
    df_out = add_calendar_features(df_out)
    df_out = df_out.drop(columns=["date_dt"]).sort_values(["house_id", "date"]).reset_index(drop=True)

    metadata = {
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "split_dates": split_dates,
        "appliance_metadata": {
            f"{h}_App{idx}": vals for (h, idx), vals in app_meta.items()
        },
    }
    return df_out, metadata


if __name__ == "__main__":
    import json

    df_feat, meta = build_feature_dataset()
    out_path = DATA_DIR / "modeling_daily.csv"
    df_feat.to_csv(out_path, index=False)
    (DATA_DIR / "modeling_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved {out_path}: {df_feat.shape}")
    print(df_feat["split"].value_counts())
    print("NaNs in feature_cols + target:", int(df_feat[FEATURE_COLS + [TARGET_COL]].isna().sum().sum()))
