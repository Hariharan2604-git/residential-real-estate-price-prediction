from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "xgboost_house_price_model.json.gz"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(
    page_title="Residential Real Estate | Price Intelligence",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: #f3f7fb; }
      [data-testid="stSidebar"] { background: #102b55; }
      [data-testid="stSidebar"] * { color: #eef5ff !important; }
      .main-title { font-size: 2rem; font-weight: 750; color: #143b70; }
      .main-subtitle { color: #60758f; margin-bottom: 1.2rem; }
      .metric-card { background: white; border: 1px solid #e3ebf4; border-radius: 14px;
                     padding: 15px 17px; box-shadow: 0 5px 16px rgba(23,52,88,.06); }
      .metric-label { font-size: .82rem; color: #667b94; margin-bottom: 4px; }
      .metric-value { font-size: 1.55rem; font-weight: 750; color: #183f70; }
      .section-heading { color: #173d6b; font-size: 1.1rem; font-weight: 700; margin: .4rem 0 .7rem; }
      div[data-testid="stForm"] { background: white; padding: 1rem 1.1rem; border-radius: 14px;
                                  border: 1px solid #e4ebf3; }
    </style>
    """,
    unsafe_allow_html=True,
)

def money(value: float | int) -> str:
    return chr(36) + f"{value:,.0f}"

def metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )

@st.cache_resource(show_spinner="Loading trained XGBoost model...")
def load_model(model_path: str) -> XGBRegressor:
    estimator = XGBRegressor()
    estimator.load_model(bytearray(gzip.decompress(Path(model_path).read_bytes())))
    return estimator

def prepare_housing_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    if "date" in df.columns:
        parsed = pd.to_datetime(
            df["date"].astype(str), format="%Y%m%dT%H%M%S", errors="coerce"
        )
        if parsed.isna().all():
            parsed = pd.to_datetime(df["date"], errors="coerce")
        df["sale_year"] = parsed.dt.year
        df["sale_month"] = parsed.dt.month
        df = df.drop(columns=["date"])
    for column in ("id", "zipcode"):
        if column in df.columns:
            df = df.drop(columns=[column])
    return df

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("The trained model or its metadata is missing from the models directory.")
    st.stop()

with METADATA_PATH.open("r", encoding="utf-8") as handle:
    metadata: dict[str, Any] = json.load(handle)
feature_columns = list(metadata["feature_columns"])
metrics = metadata["metrics"]
model = load_model(str(MODEL_PATH))

st.sidebar.markdown("# 🏡 Real Estate")
st.sidebar.caption("PRICE INTELLIGENCE PLATFORM")
page = st.sidebar.radio(
    "ANALYSIS PAGES",
    ["Overview", "Predict a Property", "Model Performance", "Feature Insights", "Data Explorer"],
)
st.sidebar.divider()
st.sidebar.markdown("### Dataset")
uploaded_csv = st.sidebar.file_uploader(
    "Optional: upload kc_house_data.csv", type=["csv"],
    help="Upload the original King County CSV to enable property-level market analysis.",
)
housing_df = None
if uploaded_csv is not None:
    try:
        housing_df = prepare_housing_data(pd.read_csv(uploaded_csv))
    except Exception as exc:
        st.sidebar.error(f"Could not read the CSV: {exc}")

st.sidebar.divider()
st.sidebar.caption("Model: XGBoost Regressor")
st.sidebar.caption("Dataset: King County House Sales")
st.sidebar.caption("Currency: USD")

st.markdown('<div class="main-title">Residential Real Estate Price Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-subtitle">Machine-learning price estimates and housing-market analytics · King County, Washington</div>',
    unsafe_allow_html=True,
)

benchmark = pd.DataFrame({
    "Model": ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost"],
    "MAE": [127642.48, 92587.92, 72712.43, float(metrics["MAE"])],
    "RMSE": [213958.27, 178791.62, 146958.34, float(metrics["RMSE"])],
    "R²": [0.6972, 0.7885, 0.8571, float(metrics["R2_Score"])],
})

if page == "Overview":
    st.markdown('<div class="section-heading">Model snapshot</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Selected model", "XGBoost")
    with c2: metric_card("Test R² score", f'{float(metrics["R2_Score"]):.4f}')
    with c3: metric_card("Test MAE", money(float(metrics["MAE"])))
    with c4: metric_card("Test RMSE", money(float(metrics["RMSE"])))
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("### Regression model comparison")
        st.dataframe(
            benchmark.style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R²": "{:.4f}"}),
            width="stretch", hide_index=True,
        )
    with right:
        st.markdown("### R² score by model")
        fig = px.bar(
            benchmark.sort_values("R²"), x="R²", y="Model", orientation="h",
            range_x=[0, 1], text="R²", labels={"R²": "R² score", "Model": ""},
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside", marker_color="#2876d8")
        fig.update_layout(height=340, margin=dict(l=10, r=35, t=10, b=10), plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch")
    if housing_df is not None and "price" in housing_df.columns:
        st.markdown("### Uploaded dataset snapshot")
        p1, p2, p3 = st.columns(3)
        p1.metric("Properties", f"{len(housing_df):,}")
        p2.metric("Average actual sale price", money(housing_df["price"].mean()))
        p3.metric("Median actual sale price", money(housing_df["price"].median()))
    else:
        st.info("Upload kc_house_data.csv in the sidebar to show property counts, price summaries, and market charts.")

elif page == "Predict a Property":
    st.markdown("### Enter property characteristics")
    with st.form("property_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            bedrooms = st.number_input("Bedrooms", 0, 15, 3)
            bathrooms = st.number_input("Bathrooms", 0.0, 10.0, 2.0, step=0.25)
            sqft_living = st.number_input("Living area (sqft)", 100, 15000, 1800, step=50)
            sqft_lot = st.number_input("Lot area (sqft)", 100, 500000, 5000, step=100)
            floors = st.number_input("Floors", 1.0, 4.0, 1.0, step=0.5)
            waterfront = st.selectbox("Waterfront", [0, 1], format_func=lambda x: "Yes" if x else "No")
            view = st.selectbox("View rating", [0, 1, 2, 3, 4])
        with c2:
            condition = st.selectbox("Property condition", [1, 2, 3, 4, 5], index=2)
            grade = st.selectbox("Construction grade", list(range(1, 14)), index=6)
            sqft_above = st.number_input("Above-ground area (sqft)", 0, 15000, 1500, step=50)
            sqft_basement = st.number_input("Basement area (sqft)", 0, 10000, 300, step=50)
            yr_built = st.number_input("Year built", 1900, 2015, 1990)
            yr_renovated = st.number_input("Year renovated (0 = never)", 0, 2015, 0)
        with c3:
            lat = st.number_input("Latitude", 47.15, 47.78, 47.50, step=0.0001, format="%.4f")
            longitude = st.number_input("Longitude", -122.52, -121.31, -122.20, step=0.0001, format="%.4f")
            sqft_living15 = st.number_input("Nearby average living area (sqft)", 100, 15000, 1800, step=50)
            sqft_lot15 = st.number_input("Nearby average lot area (sqft)", 100, 500000, 5000, step=100)
            sale_year = st.selectbox("Sale year", [2014, 2015], index=1)
            sale_month = st.selectbox("Sale month", list(range(1, 13)), index=4)
        submitted = st.form_submit_button("Predict house price", type="primary", width="stretch")
    if submitted:
        if yr_built > sale_year:
            st.error("Year built cannot be later than the sale year.")
        else:
            values = {
                "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
                "sqft_lot": sqft_lot, "floors": floors, "waterfront": waterfront,
                "view": view, "condition": condition, "grade": grade,
                "sqft_above": sqft_above, "sqft_basement": sqft_basement,
                "yr_built": yr_built, "yr_renovated": yr_renovated,
                "lat": lat, "long": longitude, "sqft_living15": sqft_living15,
                "sqft_lot15": sqft_lot15, "sale_year": sale_year, "sale_month": sale_month,
            }
            input_df = pd.DataFrame([[values[name] for name in feature_columns]], columns=feature_columns)
            prediction = float(model.predict(input_df)[0])
            st.success("Prediction generated successfully.")
            st.metric("Estimated sale price", money(prediction))
            st.caption("Academic estimate only; not a professional appraisal or guaranteed market value.")
            with st.expander("Review model input values"):
                st.dataframe(input_df, width="stretch", hide_index=True)

elif page == "Model Performance":
    st.markdown("### Held-out test performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Absolute Error", money(float(metrics["MAE"])))
    c2.metric("Root Mean Squared Error", money(float(metrics["RMSE"])))
    c3.metric("R² score", f'{float(metrics["R2_Score"]):.4f}')
    cv1, cv2 = st.columns(2)
    cv1.metric("5-fold mean CV R²", f'{float(metrics["CV_R2_Mean"]):.4f}')
    cv2.metric("CV R² standard deviation", f'{float(metrics["CV_R2_Std"]):.4f}')
    st.dataframe(benchmark, width="stretch", hide_index=True)

elif page == "Feature Insights":
    st.markdown("### XGBoost feature importance")
    importance = pd.DataFrame({
        "Feature": feature_columns, "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)
    fig = px.bar(
        importance.head(15).sort_values("Importance"), x="Importance", y="Feature",
        orientation="h", title="Top 15 features used by the trained XGBoost model",
    )
    fig.update_traces(marker_color="#2876d8")
    fig.update_layout(height=580, plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.caption("Feature importance describes model-specific use; it does not establish causal effects.")
    st.dataframe(importance, width="stretch", hide_index=True)

elif page == "Data Explorer":
    st.markdown("### King County housing dataset explorer")
    if housing_df is None:
        st.info("Upload the original kc_house_data.csv from the sidebar to activate this page.")
    elif "price" not in housing_df.columns:
        st.error("The uploaded CSV must contain a price column.")
    else:
        df = housing_df.copy()
        if "grade" in df.columns:
            grade_values = sorted(df["grade"].dropna().unique().tolist())
            selected = st.multiselect("Filter by grade", grade_values, default=grade_values)
            if selected:
                df = df[df["grade"].isin(selected)]
        p1, p2, p3 = st.columns(3)
        p1.metric("Properties", f"{len(df):,}")
        p2.metric("Average sale price", money(df["price"].mean()))
        p3.metric("Median sale price", money(df["price"].median()))
        left, right = st.columns(2)
        with left:
            if "grade" in df.columns:
                by_grade = df.groupby("grade", as_index=False)["price"].mean()
                st.plotly_chart(px.bar(by_grade, x="grade", y="price", title="Average sale price by grade"), width="stretch")
        with right:
            if "sqft_living" in df.columns:
                sample = df.sample(min(len(df), 3000), random_state=42)
                st.plotly_chart(px.scatter(sample, x="sqft_living", y="price", opacity=0.45, title="Living area vs actual sale price"), width="stretch")
        st.markdown("#### Dataset preview")
        st.dataframe(df.head(100), width="stretch", hide_index=True)

st.markdown("---")
st.caption("Academic machine-learning project · King County House Sales · Estimates are not appraisals.")
