# Residential Real Estate Price Intelligence

An end-to-end machine-learning application for estimating residential sale prices in King County, Washington. The project compares four regression algorithms, selects an XGBoost model using held-out test results, and presents predictions and model insights through an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-EC6B23)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

## Project overview

The application uses property characteristics such as living area, lot area, grade, condition, waterfront status, geographic coordinates, and sale date features to estimate a property's sale price.

**Problem type:** Supervised regression  
**Target:** `price` (USD)  
**Dataset:** King County House Sales  
**Selected model:** XGBoost Regressor  
**Interface:** Streamlit

## Dashboard preview

The Streamlit application provides overview KPIs, model comparisons, property-price predictions, model-performance metrics, feature insights, and optional dataset exploration.

![Residential Real Estate Price Intelligence dashboard](assets/dashboard-overview.jpg)

## Model performance

All four models were evaluated using the same 80/20 train-test split (random state 42).

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Linear Regression | 127,642.48 | 213,958.27 | 0.6972 |
| Decision Tree | 92,587.92 | 178,791.62 | 0.7885 |
| Random Forest | 72,712.43 | 146,958.34 | 0.8571 |
| **XGBoost** | **66,883.60** | **138,981.79** | **0.8722** |

The selected XGBoost model recorded a five-fold cross-validation mean R² of **0.8976** (standard deviation **0.0083**) on the training split. This cross-validation result is separate from the held-out test score.

## Features

- **Interactive price prediction:** enter property characteristics and receive an estimated sale price.
- **Model comparison:** compare Linear Regression, Decision Tree, Random Forest, and XGBoost.
- **Model performance page:** review MAE, RMSE, R², and cross-validation statistics.
- **Feature insights:** explore XGBoost feature-importance rankings.
- **Data explorer:** optionally upload the source CSV to explore property-level summaries and market charts.
- **Native model artifact:** the app loads the XGBoost JSON model rather than deserializing a Python pickle.

## Repository structure

```text
residential-real-estate-price-prediction/
├── app.py
├── requirements.txt
├── MODEL_CARD.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   └── README.md
├── models/
│   ├── model_metadata.json
│   └── xgboost_house_price_model.json
├── reports/
│   └── README.md
└── scripts/
    ├── train_model.py
    └── verify_model.py
```

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Hariharan2604-git/residential-real-estate-price-prediction.git
cd residential-real-estate-price-prediction
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify the model

```bash
python scripts/verify_model.py
```

The verification script loads the native XGBoost model, checks the expected 19-feature input contract, and runs a sample prediction.

### 5. Start the Streamlit app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501). Keep the terminal process running while using the dashboard. Stop the server with `Ctrl+C`.

## Optional: retrain the models

1. Download the **House Sales in King County, USA** CSV dataset from [Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction).
2. Place it at `data/kc_house_data.csv`.
3. Run:

```bash
python scripts/train_model.py
```

The training script compares the four regressors, evaluates XGBoost using five-fold cross-validation on the training split, and writes an updated native model, metadata, and reports.

The raw CSV is intentionally excluded from this repository. Refer to [data/README.md](data/README.md) for dataset instructions.

## Model inputs

The trained model expects these 19 features in the saved order:

`bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `waterfront`, `view`, `condition`, `grade`, `sqft_above`, `sqft_basement`, `yr_built`, `yr_renovated`, `lat`, `long`, `sqft_living15`, `sqft_lot15`, `sale_year`, `sale_month`.

The training workflow excludes `id`, `date`, and `zipcode`; it derives `sale_year` and `sale_month` from the sale date.

## Important limitations

- This model is based on historical King County, Washington sales data. Its location features and learned relationships are not suitable for other markets without retraining and validation.
- Predictions are educational estimates, not professional appraisals, guaranteed market values, or financial advice.
- Prediction errors remain material in dollar terms; users should consider the MAE and RMSE when interpreting an estimate.
- Feature importance describes how the fitted model uses inputs; it does not establish causation.
- No subgroup fairness, calibration, or prospective validation study is included.

See [MODEL_CARD.md](MODEL_CARD.md) for training details, intended use, evaluation, and limitations.

## Dataset acknowledgement

House Sales in King County, USA — [Kaggle dataset](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction). Please follow the dataset provider's terms and attribution requirements.

## License

No open-source license has been added. Unless a license is added, standard copyright restrictions apply to reuse of this repository.
