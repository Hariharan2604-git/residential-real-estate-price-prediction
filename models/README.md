# Model artifacts

This directory contains:

- `xgboost_house_price_model.json.gz` — gzip-compressed XGBoost native JSON model loaded by the Streamlit application.
- `model_metadata.json` — expected feature order, training configuration, and recorded evaluation metrics.

The compressed model file is required to run the application. Use `python scripts/verify_model.py` to confirm that the file loads and produces a finite sample prediction.

The model was trained for King County, Washington. See the root [README](../README.md) and [model card](../MODEL_CARD.md) for intended use and limitations.
