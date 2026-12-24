"""
Train, evaluate, and compare Linear Regression, PyTorch MLP, and Random Forest
on the prepared daily household electricity dataset (1-day-ahead and multi-month rollout).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from features import FEATURE_COLS, TARGET_COL

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularMLP(nn.Module):
    """Residual Multi-Layer Perceptron for tabular daily electricity consumption prediction."""

    def __init__(self, in_features: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.15) -> None:
        super().__init__()
        self.skip = nn.Linear(in_features, 1)
        layers: list[nn.Module] = []
        prev_dim = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.skip(x) + self.net(x)).squeeze(-1)


def _fit_mlp_epochs(
    x_tr_s: np.ndarray,
    y_tr: np.ndarray,
    epochs: int,
    batch_size: int = 64,
    lr: float = 1e-3,
    x_va_s: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
) -> tuple[TabularMLP, dict]:
    """Internal helper to train TabularMLP either with val tracking or for fixed epochs."""
    set_seed(SEED)
    train_ds = TensorDataset(torch.from_numpy(x_tr_s), torch.from_numpy(y_tr.astype(np.float32)))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = TabularMLP(in_features=x_tr_s.shape[1], hidden_dims=(64, 32), dropout=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    criterion = nn.MSELoss()

    history: dict = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch = epochs
    best_state = None
    patience_counter = 0

    x_va_t = torch.from_numpy(x_va_s) if x_va_s is not None else None
    y_va_t = torch.from_numpy(y_va.astype(np.float32)) if y_va is not None else None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)
        train_loss = running_loss / len(train_ds)
        history["train_loss"].append(train_loss)

        if x_va_t is not None and y_va_t is not None:
            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(x_va_t), y_va_t).item())
            history["val_loss"].append(val_loss)
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 30:
                    break

    if best_state is not None and x_va_t is not None:
        model.load_state_dict(best_state)
    model.eval()
    history["best_epoch"] = best_epoch
    history["best_val_rmse"] = float(np.sqrt(best_val_loss)) if x_va_t is not None else None
    return model, history


def train_pytorch_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_trainval: np.ndarray,
    y_trainval: np.ndarray,
    max_epochs: int = 200,
) -> tuple[TabularMLP, StandardScaler, dict]:
    """Select optimal epoch on val split, then refit on full train+val for fair comparison."""
    val_scaler = StandardScaler()
    x_tr_s = val_scaler.fit_transform(x_train).astype(np.float32)
    x_va_s = val_scaler.transform(x_val).astype(np.float32)
    _, val_hist = _fit_mlp_epochs(
        x_tr_s, y_train, epochs=max_epochs, x_va_s=x_va_s, y_va=y_val
    )

    best_epoch = max(30, int(val_hist["best_epoch"]))
    full_scaler = StandardScaler()
    x_tv_s = full_scaler.fit_transform(x_trainval).astype(np.float32)
    model, full_hist = _fit_mlp_epochs(x_tv_s, y_trainval, epochs=best_epoch)

    val_hist["refit_train_loss"] = full_hist["train_loss"]
    return model, full_scaler, val_hist


def predict_mlp(model: TabularMLP, scaler: StandardScaler, x: np.ndarray) -> np.ndarray:
    """Predict non-negative daily kWh using a trained PyTorch MLP."""
    x_s = scaler.transform(x).astype(np.float32)
    with torch.no_grad():
        preds = model(torch.from_numpy(x_s)).numpy()
    return np.clip(preds, 0.0, None)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R2."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}


def autoregressive_test_rollout(
    df_all: pd.DataFrame,
    predict_fn,
) -> pd.DataFrame:
    """
    Simulate prospective multi-month forecasting on the held-out test set.

    For each house, historical consumption features are seeded strictly from train+val
    observations before the test start date, and then updated autoregressively day-by-day
    using the model's own predictions while using the test period's appliance schedule
    and calendar features.
    """
    results = []
    for _, grp in df_all.groupby("house_id", sort=False):
        grp = grp.sort_values("date").reset_index(drop=True)
        pre_test = grp[grp["split"].isin(["train", "val"])]
        test_grp = grp[grp["split"] == "test"].copy()

        agg_hist = list(pre_test["agg_kwh"].tail(30).to_numpy(dtype=float))
        res_hist = list(pre_test["est_residual_kwh"].tail(30).to_numpy(dtype=float))

        preds = []
        for _, row in test_grp.iterrows():
            row_dict = row[FEATURE_COLS].to_dict()
            last_30_agg = agg_hist[-30:]
            last_7_agg = agg_hist[-7:]
            last_30_res = res_hist[-30:]

            row_dict["hist_agg_7d"] = float(np.mean(last_7_agg))
            row_dict["hist_agg_30d"] = float(np.mean(last_30_agg))
            row_dict["hist_agg_std_30d"] = float(np.std(last_30_agg, ddof=1)) if len(last_30_agg) > 2 else 0.0
            row_dict["hist_residual_30d"] = float(np.mean(last_30_res))
            row_dict["hist_lag_1d"] = float(agg_hist[-1])
            row_dict["hist_lag_7d"] = float(agg_hist[-7]) if len(agg_hist) >= 7 else float(np.mean(last_30_agg))

            x_row = np.array([[row_dict[c] for c in FEATURE_COLS]], dtype=np.float64)
            y_hat = float(max(0.0, predict_fn(x_row)[0]))
            preds.append(y_hat)

            agg_hist.append(y_hat)
            res_hist.append(y_hat - float(row["est_apps_kwh"]))

        test_grp["pred_rollout"] = preds
        results.append(test_grp[["house_id", "date", "year", "month", TARGET_COL, "pred_rollout"]])

    return pd.concat(results, ignore_index=True)


def monthly_aggregation_metrics(df_pred: pd.DataFrame, pred_col: str) -> dict[str, float]:
    """Aggregate daily predictions by (house_id, year, month) and compute monthly MAE/RMSE."""
    monthly = (
        df_pred.groupby(["house_id", "year", "month"], as_index=False)
        .agg(
            n_days=("date", "count"),
            true_kwh=(TARGET_COL, "sum"),
            pred_kwh=(pred_col, "sum"),
        )
    )
    full_enough = monthly[monthly["n_days"] >= 10]
    metrics = compute_metrics(full_enough["true_kwh"].to_numpy(), full_enough["pred_kwh"].to_numpy())
    metrics["n_months"] = int(len(full_enough))
    return metrics


def main() -> None:
    set_seed(SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "modeling_daily.csv")
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    trainval_df = df[df["split"].isin(["train", "val"])]
    test_df = df[df["split"] == "test"].copy()

    x_train = train_df[FEATURE_COLS].to_numpy()
    y_train = train_df[TARGET_COL].to_numpy()
    x_val = val_df[FEATURE_COLS].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()
    x_trainval = trainval_df[FEATURE_COLS].to_numpy()
    y_trainval = trainval_df[TARGET_COL].to_numpy()
    x_test = test_df[FEATURE_COLS].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    # 1. Linear Regression (baseline)
    lin_scaler = StandardScaler()
    x_tv_s = lin_scaler.fit_transform(x_trainval)
    lin_model = LinearRegression()
    lin_model.fit(x_tv_s, y_trainval)

    def pred_lin(x: np.ndarray) -> np.ndarray:
        return np.clip(lin_model.predict(lin_scaler.transform(x)), 0.0, None)

    # 2. PyTorch MLP (Deep Learning model)
    mlp_model, mlp_scaler, mlp_history = train_pytorch_mlp(
        x_train, y_train, x_val, y_val, x_trainval, y_trainval
    )

    def pred_mlp(x: np.ndarray) -> np.ndarray:
        return predict_mlp(mlp_model, mlp_scaler, x)

    # 3. Random Forest (comparison tree ensemble)
    rf_model = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=3,
        random_state=SEED,
        n_jobs=1,
    )
    rf_model.fit(x_trainval, y_trainval)

    def pred_rf(x: np.ndarray) -> np.ndarray:
        return np.clip(rf_model.predict(x), 0.0, None)

    predictors = {
        "LinearRegression": pred_lin,
        "MLP_PyTorch": pred_mlp,
        "RandomForest": pred_rf,
    }

    metrics_report: dict[str, dict] = {
        "mlp_training": {
            "best_epoch": mlp_history["best_epoch"],
            "best_val_rmse": round(mlp_history["best_val_rmse"], 4) if mlp_history["best_val_rmse"] else None,
        },
        "models": {},
        "per_house_test_1step": {},
    }

    test_preds_df = test_df[["house_id", "date", "year", "month", TARGET_COL, "est_apps_kwh"]].copy()

    for name, fn in predictors.items():
        y_hat_1step = fn(x_test)
        test_preds_df[f"pred_{name}_1step"] = y_hat_1step

        rollout_df = autoregressive_test_rollout(df, fn)
        test_preds_df[f"pred_{name}_rollout"] = rollout_df["pred_rollout"].to_numpy()

        daily_1step = compute_metrics(y_test, y_hat_1step)
        monthly_1step = monthly_aggregation_metrics(test_preds_df, f"pred_{name}_1step")
        daily_rollout = compute_metrics(y_test, rollout_df["pred_rollout"].to_numpy())
        monthly_rollout = monthly_aggregation_metrics(rollout_df, "pred_rollout")

        metrics_report["models"][name] = {
            "daily_1step": daily_1step,
            "monthly_1step": monthly_1step,
            "daily_rollout_multimonth": daily_rollout,
            "monthly_rollout_multimonth": monthly_rollout,
        }

        house_metrics = {}
        for h, h_grp in test_preds_df.groupby("house_id"):
            house_metrics[h] = compute_metrics(
                h_grp[TARGET_COL].to_numpy(),
                h_grp[f"pred_{name}_1step"].to_numpy(),
            )
        metrics_report["per_house_test_1step"][name] = house_metrics

    # Feature importance from Random Forest
    rf_importances = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(FEATURE_COLS, rf_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }
    metrics_report["rf_feature_importances"] = rf_importances

    test_preds_df.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "mlp_history.json").write_text(json.dumps(mlp_history, indent=2), encoding="utf-8")

    torch.save(
        {
            "state_dict": mlp_model.state_dict(),
            "in_features": len(FEATURE_COLS),
            "hidden_dims": (64, 32),
            "dropout": 0.15,
            "feature_cols": FEATURE_COLS,
            "scaler_mean": mlp_scaler.mean_.tolist(),
            "scaler_scale": mlp_scaler.scale_.tolist(),
        },
        ARTIFACTS_DIR / "mlp_model.pt",
    )

    with open(ARTIFACTS_DIR / "sklearn_models.pkl", "wb") as fp:
        pickle.dump(
            {
                "lin_scaler": lin_scaler,
                "lin_model": lin_model,
                "rf_model": rf_model,
                "feature_cols": FEATURE_COLS,
            },
            fp,
        )

    print("=== Model Evaluation Summary (Test Set) ===")
    for name, m in metrics_report["models"].items():
        print(
            f"{name:18s} | 1-step daily MAE={m['daily_1step']['mae']:.3f}, RMSE={m['daily_1step']['rmse']:.3f}, R2={m['daily_1step']['r2']:.3f} "
            f"| Rollout multi-month MAE={m['monthly_rollout_multimonth']['mae']:.1f} kWh/mo, RMSE={m['monthly_rollout_multimonth']['rmse']:.1f} kWh/mo"
        )


if __name__ == "__main__":
    main()
