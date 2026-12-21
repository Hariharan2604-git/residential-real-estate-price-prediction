# Reports

Running `python scripts/train_model.py` writes:

- `model_comparison.csv` — held-out test metrics for all four regression algorithms.
- `feature_importance.csv` — XGBoost feature-importance scores.
- `actual_vs_predicted.png` — XGBoost prediction scatter plot.

The headline metrics in `README.md` and `MODEL_CARD.md` are the results recorded in the supplied trained model bundle. Re-run the training script to regenerate reports from the dataset you download.
