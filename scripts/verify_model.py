from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "xgboost_house_price_model.json.gz"
METADATA_PATH = ROOT / "models" / "model_metadata.json"


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    features = metadata["feature_columns"]
    model = XGBRegressor()
    model.load_model(bytearray(gzip.decompress(MODEL_PATH.read_bytes())))
    if len(features) != 19:
        raise ValueError(f"Expected 19 features, found {len(features)}")

    sample = {
        "bedrooms": 3, "bathrooms": 1.0, "sqft_living": 1180, "sqft_lot": 5650,
        "floors": 1.0, "waterfront": 0, "view": 0, "condition": 3, "grade": 7,
        "sqft_above": 1180, "sqft_basement": 0, "yr_built": 1955, "yr_renovated": 0,
        "lat": 47.5112, "long": -122.257, "sqft_living15": 1340, "sqft_lot15": 5650,
        "sale_year": 2014, "sale_month": 10,
    }
    frame = pd.DataFrame([[sample[name] for name in features]], columns=features)
    prediction = float(model.predict(frame)[0])
    if not pd.notna(prediction):
        raise ValueError("Model returned a non-finite prediction")

    print("MODEL LOADED SUCCESSFULLY")
    print(f"Feature count: {len(features)}")
    print("Sample prediction:", chr(36) + f"{prediction:,.2f}")
    print("Recorded metrics:")
    for name, value in metadata["metrics"].items():
        print(f"  {name}: {value:.6f}")


if __name__ == "__main__":
    main()
