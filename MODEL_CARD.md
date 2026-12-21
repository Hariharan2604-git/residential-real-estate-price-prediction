# Model Card: XGBoost House Price Regressor

## Model overview

- **Task:** Supervised regression
- **Target:** `price` (USD)
- **Model family:** Gradient-boosted decision trees (XGBoost)
- **Intended use:** Educational demonstration and exploratory estimation of residential sale prices in King County, Washington.
- **Out-of-scope use:** Formal appraisals, lending or underwriting decisions, legal decisions, or estimating properties outside the dataset geography without retraining and validation.

## Data

The project uses the King County House Sales dataset, with 21,613 records as reported in the supplied notebook workflow. The raw sale date is transformed into `sale_year` and `sale_month`. The `id`, `date`, and `zipcode` columns are excluded from the feature matrix.

## Features

The model uses 19 inputs: bedrooms, bathrooms, living and lot area, floors, waterfront indicator, view, condition, grade, above-ground and basement area, year built, year renovated, latitude, longitude, nearby living area, nearby lot area, sale year, and sale month.

## Training configuration

- Train/test split: 80% / 20%
- Split random state: 42
- Cross-validation: 5-fold shuffled KFold on training data, random state 42
- `n_estimators`: 500
- `max_depth`: 6
- `learning_rate`: 0.05
- `subsample`: 0.8
- `colsample_bytree`: 0.8
- Objective: `reg:squarederror`
- Evaluation metric: `rmse`

## Evaluation

| Metric | Held-out test result |
|---|---:|
| MAE | $66,883.60 |
| RMSE | $138,981.79 |
| R² | 0.8722 |
| 5-fold mean R² (training split) | 0.8976 |
| 5-fold R² standard deviation | 0.0083 |

The model was selected because it had the strongest recorded held-out R² and lowest MAE/RMSE among the four compared algorithms in this project. The five-fold mean is a separate training-split validation statistic and should not be compared as if it were the held-out test score.

## Known limitations and risks

- The dataset represents a particular geography and historical time period. Market conditions and geographic distributions may change.
- The model may perform differently across neighborhoods and property subgroups. No subgroup fairness or calibration study is included.
- Feature importance is not causal evidence.
- Prediction error is substantial in dollar terms; users should not treat a single prediction as a valuation.
- The recorded metrics are from the supplied notebook/model bundle; a full independent retraining and audit should be performed before any consequential use.

## Artifact format

The application loads `models/xgboost_house_price_model.json` using XGBoost's native model loader. `models/model_metadata.json` stores the feature list, metrics, split information, and hyperparameters.
