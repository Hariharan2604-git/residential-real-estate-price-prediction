from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "kc_house_data.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def evaluate(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2_Score": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Place kc_house_data.csv in data/. See data/README.md for the source."
        )

    data = pd.read_csv(DATA_PATH)
    print("Raw dataset shape:", data.shape)
    print("Duplicate rows:", int(data.duplicated().sum()))
    print("Missing values:", int(data.isna().sum().sum()))

    data = data.drop_duplicates().copy()
    if "date" in data.columns:
        parsed = pd.to_datetime(
            data["date"].astype(str), format="%Y%m%dT%H%M%S", errors="coerce"
        )
        if parsed.isna().all():
            parsed = pd.to_datetime(data["date"], errors="coerce")
        data["sale_year"] = parsed.dt.year
        data["sale_month"] = parsed.dt.month
        data = data.drop(columns=["date"])
    if "id" in data.columns:
        data = data.drop(columns=["id"])

    if data.isna().any().any():
        raise ValueError("Dataset contains missing values. Resolve them before training.")
    for column in ("price", "sqft_living"):
        if column in data and (data[column] <= 0).any():
            raise ValueError(f"Dataset contains non-positive values in {column}.")

    X = data.drop(columns=["price", "zipcode"], errors="ignore")
    y = data["price"]
    feature_columns = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    xgb_params = {
        "n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "objective": "reg:squarederror", "eval_metric": "rmse",
        "random_state": 42, "n_jobs": -1, "tree_method": "hist",
    }
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=5, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=20, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(**xgb_params),
    }

    rows, predictions = [], {}
    for name, estimator in models.items():
        print(f"Training {name}...")
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        predictions[name] = pred
        rows.append({"Model": name, **evaluate(y_test, pred)})

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(rows).sort_values("R2_Score", ascending=False)
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    xgb_model = models["XGBoost"]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        xgb_model, X_train, y_train, cv=cv, scoring="r2", n_jobs=1
    )
    final_metrics = evaluate(y_test, predictions["XGBoost"])
    final_metrics["CV_R2_Mean"] = float(cv_scores.mean())
    final_metrics["CV_R2_Std"] = float(cv_scores.std())

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    xgb_model.get_booster().save_model(str(MODEL_DIR / "xgboost_house_price_model.json"))
    metadata = {
        "model_name": "XGBoost Regressor",
        "model_version": "1.0.0",
        "target": "price",
        "feature_columns": feature_columns,
        "metrics": final_metrics,
        "training": {
            "dataset": "King County House Sales",
            "dataset_records": int(len(data)),
            "train_test_split": {"test_size": 0.2, "random_state": 42},
            "cross_validation": {
                "strategy": "KFold", "n_splits": 5,
                "shuffle": True, "random_state": 42,
            },
            "excluded_columns": ["id", "date", "zipcode"],
            "date_features": ["sale_year", "sale_month"],
        },
        "hyperparameters": xgb_params,
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": xgb_model.feature_importances_,
    }).sort_values("Importance", ascending=False)
    importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(y_test, predictions["XGBoost"], alpha=0.35)
    bounds = [
        min(float(y_test.min()), float(np.min(predictions["XGBoost"]))),
        max(float(y_test.max()), float(np.max(predictions["XGBoost"]))),
    ]
    ax.plot(bounds, bounds, "r--", label="Perfect prediction")
    ax.set(
        xlabel="Actual price (USD)",
        ylabel="Predicted price (USD)",
        title="XGBoost: actual vs predicted prices",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    print("Saved model, metadata, and reports.")
    print("XGBoost metrics:", final_metrics)


if __name__ == "__main__":
    main()
