"""
Retail Demand Forecasting & Inventory Optimization
----------------------------------------------------
Streamlit app with 4 pages:
    Demand Forecast, Inventory Optimization, Model Performance, About

Place these files in the SAME folder as this app.py before running:
    - lgb_model.pkl
    - lstm_model.keras
    - ensemble_config.pkl
    - all_model_metrics_with_model.csv

Run with:
    streamlit run app.py
"""

import os
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Retail Demand Forecast & Inventory Optimizer",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LGB_MODEL_PATH = os.path.join(BASE_DIR, "lgb_model.pkl")
LSTM_MODEL_PATH = os.path.join(BASE_DIR, "lstm_model.keras")
ENSEMBLE_CFG_PATH = os.path.join(BASE_DIR, "ensemble_config.pkl")
METRICS_CSV_PATH = os.path.join(BASE_DIR, "1all_model_metrics.csv")

# Feature order MUST match training (from lgb_model.feature_name())
FEATURE_COLS = [
    "day_of_week", "month", "year", "quarter", "is_weekend",
    "is_month_start", "is_month_end", "week_of_year",
    "lag_28", "lag_35", "lag_42", "lag_56",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28", "rolling_mean_56",
    "rolling_std_7", "rolling_std_14", "rolling_std_28", "rolling_std_56",
    "sell_price", "price_change_pct", "price_vs_dept", "price_vs_store",
    "has_event", "event_type_encoded", "snap", "days_to_christmas",
    "item_id", "dept_id", "cat_id",
]

Z_SCORES = {"90%": 1.28, "95%": 1.65, "97.5%": 1.96, "99%": 2.33}

# --------------------------------------------------------------------------------------
# CACHED LOADERS
# --------------------------------------------------------------------------------------
@st.cache_resource
def load_lgb_model():
    if not os.path.exists(LGB_MODEL_PATH):
        return None
    try:
        return joblib.load(LGB_MODEL_PATH)
    except Exception as e:
        st.error(f"Could not load LightGBM model: {e}")
        return None


@st.cache_resource
def load_lstm_model():
    if not os.path.exists(LSTM_MODEL_PATH):
        return None
    try:
        from tensorflow.keras.models import load_model
        return load_model(LSTM_MODEL_PATH)
    except Exception:
        return None


@st.cache_resource
def load_ensemble_config():
    if not os.path.exists(ENSEMBLE_CFG_PATH):
        return {"Model": "LightGBM + CatBoost", "LightGBM weight": 0.7, "CatBoost weight": 0.3}
    try:
        return joblib.load(ENSEMBLE_CFG_PATH)
    except Exception:
        with open(ENSEMBLE_CFG_PATH, "rb") as f:
            return pickle.load(f)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_CSV_PATH):
        return None
    df = pd.read_csv(METRICS_CSV_PATH)
    df.columns = [c.strip() for c in df.columns]
    return df


# --------------------------------------------------------------------------------------
# STYLE
# --------------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg,#1f2937,#111827);
        padding: 18px 22px; border-radius: 14px; color: white;
        border: 1px solid #374151;
    }
    .action-restock { color:#22c55e; font-weight:700; }
    .action-reduce  { color:#ef4444; font-weight:700; }
    .action-hold    { color:#eab308; font-weight:700; }
    .small-note { color:#9ca3af; font-size:0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------------------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🔮 Demand Forecast", "📦 Inventory Optimization", "📈 Model Performance", "ℹ️ About"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption("Retail Demand Forecasting System")
st.sidebar.caption("Models: XGBoost · LightGBM · CatBoost · LSTM · Ensemble")

# session state defaults used to pass data between pages
for key, default in [
    ("last_prediction", None),
    ("last_lag_28", None),
    ("last_rolling_std_28", None),
    ("last_sell_price", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ========================================================================================
# PAGE 1 : DEMAND FORECAST
# ========================================================================================
def page_demand_forecast():
    st.title("🔮 Demand Forecast")
    st.write("Enter the feature values below to generate a next-period demand forecast "
             "using the trained **LightGBM** model (core of the production ensemble).")

    lgb_model = load_lgb_model()
    if lgb_model is None:
        st.error("`lgb_model.pkl` not found. Place it in the app folder and reload.")
        return

    with st.form("forecast_form"):
        st.subheader("📅 Calendar Features")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            date_input = st.date_input("Forecast date", value=pd.Timestamp.today())
        with c2:
            is_weekend = st.selectbox("Is weekend?", ["No", "Yes"])
        with c3:
            is_month_start = st.selectbox("Is month start?", ["No", "Yes"])
        with c4:
            is_month_end = st.selectbox("Is month end?", ["No", "Yes"])

        st.subheader("📈 Recent Sales History (lags & rolling stats)")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            lag_28 = st.number_input("Sales 28 days ago (lag_28)", min_value=0.0, value=3.0, step=0.5)
            rolling_mean_7 = st.number_input("Rolling mean (7d)", min_value=0.0, value=3.0, step=0.5)
            rolling_std_7 = st.number_input("Rolling std (7d)", min_value=0.0, value=1.0, step=0.1)
        with c2:
            lag_35 = st.number_input("Sales 35 days ago (lag_35)", min_value=0.0, value=3.0, step=0.5)
            rolling_mean_14 = st.number_input("Rolling mean (14d)", min_value=0.0, value=3.0, step=0.5)
            rolling_std_14 = st.number_input("Rolling std (14d)", min_value=0.0, value=1.0, step=0.1)
        with c3:
            lag_42 = st.number_input("Sales 42 days ago (lag_42)", min_value=0.0, value=3.0, step=0.5)
            rolling_mean_28 = st.number_input("Rolling mean (28d)", min_value=0.0, value=3.0, step=0.5)
            rolling_std_28 = st.number_input("Rolling std (28d)", min_value=0.0, value=1.0, step=0.1)
        with c4:
            lag_56 = st.number_input("Sales 56 days ago (lag_56)", min_value=0.0, value=3.0, step=0.5)
            rolling_mean_56 = st.number_input("Rolling mean (56d)", min_value=0.0, value=3.0, step=0.5)
            rolling_std_56 = st.number_input("Rolling std (56d)", min_value=0.0, value=1.0, step=0.1)

        st.subheader("💲 Price Features")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sell_price = st.number_input("Sell price", min_value=0.0, value=5.0, step=0.1)
        with c2:
            price_change_pct = st.number_input("Price change %", value=0.0, step=0.5)
        with c3:
            price_vs_dept = st.number_input("Price vs dept avg (ratio)", min_value=0.0, value=1.0, step=0.05)
        with c4:
            price_vs_store = st.number_input("Price vs store avg (ratio)", min_value=0.0, value=1.0, step=0.05)

        st.subheader("🎉 Events & Promotions")
        c1, c2, c3 = st.columns(3)
        with c1:
            has_event = st.selectbox("Event on this date?", ["No", "Yes"])
        with c2:
            event_type_encoded = st.number_input("Event type (encoded)", min_value=0, value=0, step=1)
        with c3:
            snap = st.selectbox("SNAP benefits day?", ["No", "Yes"])

        st.subheader("🏷️ Product Identifiers (label-encoded, as used in training)")
        c1, c2, c3 = st.columns(3)
        with c1:
            item_id = st.number_input("Item ID (encoded)", min_value=0, value=1, step=1)
        with c2:
            dept_id = st.number_input("Department ID (encoded)", min_value=0, value=1, step=1)
        with c3:
            cat_id = st.number_input("Category ID (encoded)", min_value=0, value=1, step=1)

        submitted = st.form_submit_button("🚀 Generate Forecast", use_container_width=True)

    if submitted:
        d = pd.Timestamp(date_input)
        days_to_christmas = (pd.Timestamp(year=d.year, month=12, day=25) - d).days
        if days_to_christmas < 0:
            days_to_christmas = (pd.Timestamp(year=d.year + 1, month=12, day=25) - d).days

        row = {
            "day_of_week": d.dayofweek,
            "month": d.month,
            "year": d.year,
            "quarter": d.quarter,
            "is_weekend": 1 if is_weekend == "Yes" else 0,
            "is_month_start": 1 if is_month_start == "Yes" else 0,
            "is_month_end": 1 if is_month_end == "Yes" else 0,
            "week_of_year": int(d.isocalendar().week),
            "lag_28": lag_28, "lag_35": lag_35, "lag_42": lag_42, "lag_56": lag_56,
            "rolling_mean_7": rolling_mean_7, "rolling_mean_14": rolling_mean_14,
            "rolling_mean_28": rolling_mean_28, "rolling_mean_56": rolling_mean_56,
            "rolling_std_7": rolling_std_7, "rolling_std_14": rolling_std_14,
            "rolling_std_28": rolling_std_28, "rolling_std_56": rolling_std_56,
            "sell_price": sell_price, "price_change_pct": price_change_pct,
            "price_vs_dept": price_vs_dept, "price_vs_store": price_vs_store,
            "has_event": 1 if has_event == "Yes" else 0,
            "event_type_encoded": event_type_encoded,
            "snap": 1 if snap == "Yes" else 0,
            "days_to_christmas": days_to_christmas,
            "item_id": item_id, "dept_id": dept_id, "cat_id": cat_id,
        }
        X = pd.DataFrame([row])[FEATURE_COLS]

        pred = lgb_model.predict(X)
        pred = float(np.clip(pred, 0, None)[0])

        st.session_state["last_prediction"] = pred
        st.session_state["last_lag_28"] = lag_28
        st.session_state["last_rolling_std_28"] = rolling_std_28
        st.session_state["last_sell_price"] = sell_price

        st.success("Forecast generated successfully!")

        m1, m2, m3 = st.columns(3)
        m1.markdown(f'<div class="metric-card"><h4>Predicted Demand</h4>'
                     f'<h1>{pred:,.2f} units</h1></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><h4>Recent Avg (lag_28)</h4>'
                     f'<h1>{lag_28:,.2f} units</h1></div>', unsafe_allow_html=True)
        delta_pct = ((pred - lag_28) / lag_28 * 100) if lag_28 else 0
        m3.markdown(f'<div class="metric-card"><h4>Change vs Recent Avg</h4>'
                     f'<h1>{delta_pct:+.1f}%</h1></div>', unsafe_allow_html=True)

        st.markdown("")
        chart_df = pd.DataFrame({
            "Series": ["lag_28", "lag_35", "lag_42", "lag_56", "Forecast"],
            "Units": [lag_28, lag_35, lag_42, lag_56, pred],
        })
        fig = px.bar(chart_df, x="Series", y="Units", color="Series",
                     title="Historical Lags vs Forecasted Demand", text_auto=".2f")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.info("➡️ Head to **📦 Inventory Optimization** to turn this forecast into a "
                "restock recommendation.")


# ========================================================================================
# PAGE 2 : INVENTORY OPTIMIZATION
# ========================================================================================
def page_inventory_optimization():
    st.title("📦 Inventory Optimization")
    st.write("Safety-stock and reorder-point recommendation, based on predicted demand, "
             "demand variability, lead time, and target service level.")

    has_forecast = st.session_state["last_prediction"] is not None
    if has_forecast:
        st.success(f"Using forecast from the Demand Forecast page: "
                    f"**{st.session_state['last_prediction']:.2f} units**")
    else:
        st.warning("No forecast found yet — enter values manually below, "
                    "or generate one first on the 🔮 Demand Forecast page.")

    c1, c2, c3 = st.columns(3)
    with c1:
        predicted_demand = st.number_input(
            "Predicted demand (units)", min_value=0.0, step=0.5,
            value=float(st.session_state["last_prediction"] or 3.0),
        )
        recent_avg_sales = st.number_input(
            "Recent average sales (units)", min_value=0.01, step=0.5,
            value=float(st.session_state["last_lag_28"] or 3.0),
        )
    with c2:
        demand_std = st.number_input(
            "Demand std deviation", min_value=0.0, step=0.1,
            value=float(st.session_state["last_rolling_std_28"] or 1.0),
        )
        lead_time = st.number_input("Lead time (days)", min_value=1, value=7, step=1)
    with c3:
        service_level = st.selectbox("Target service level", list(Z_SCORES.keys()), index=1)
        z = Z_SCORES[service_level]

    # ---- Inventory calculations (mirrors training notebook logic) ----
    safety_stock = z * demand_std * np.sqrt(lead_time)
    reorder_point = predicted_demand + safety_stock
    predicted_vs_recent_pct = ((predicted_demand - recent_avg_sales) / recent_avg_sales) * 100

    if predicted_vs_recent_pct > 15:
        action, css_class, emoji = "Restock", "action-restock", "🟢"
    elif predicted_vs_recent_pct < -15:
        action, css_class, emoji = "Reduce", "action-reduce", "🔴"
    else:
        action, css_class, emoji = "Hold", "action-hold", "🟡"

    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Safety Stock", f"{safety_stock:,.2f} units")
    m2.metric("Reorder Point", f"{reorder_point:,.2f} units")
    m3.metric("Vs Recent Avg", f"{predicted_vs_recent_pct:+.1f}%")
    m4.markdown(f"**Recommended Action**<br><span class='{css_class}' style='font-size:1.6rem;'>"
                f"{emoji} {action}</span>", unsafe_allow_html=True)

    st.caption(f"Formula: Safety Stock = z({service_level}={z}) × σ({demand_std}) × "
               f"√(lead time={lead_time}) &nbsp;|&nbsp; Reorder Point = Forecast + Safety Stock "
               f"&nbsp;|&nbsp; Restock if Δ>15%, Reduce if Δ<-15%, else Hold.")

    st.markdown("### Visual Summary")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=["Recent Avg", "Predicted Demand", "Safety Stock", "Reorder Point"],
                          y=[recent_avg_sales, predicted_demand, safety_stock, reorder_point],
                          marker_color=["#60a5fa", "#a78bfa", "#fbbf24", "#34d399"],
                          text=[f"{v:,.1f}" for v in
                                [recent_avg_sales, predicted_demand, safety_stock, reorder_point]],
                          textposition="outside"))
    fig.update_layout(title="Inventory Planning Overview", yaxis_title="Units")
    st.plotly_chart(fig, use_container_width=True)


# ========================================================================================
# PAGE 3 : MODEL PERFORMANCE
# ========================================================================================
def page_model_performance():
    st.title("📈 Model Performance")
    st.write("Comparison of all trained models on the validation set.")

    metrics_df = load_metrics()
    if metrics_df is None:
        st.error("`1all_model_metrics.csv` not found in the app folder.")
        return

    metric_cols = [c for c in metrics_df.columns if c != "Model"]

    best_row = metrics_df.loc[metrics_df["RMSE"].idxmin()]
    st.success(f"🏆 Best model by RMSE: **{best_row['Model']}** "
               f"(RMSE = {best_row['RMSE']:.4f}, R² = {best_row['R2']:.4f})")

    st.markdown("#### Metrics Table")
    st.dataframe(
        metrics_df.style.highlight_min(subset=[c for c in metric_cols if c != "R2"], color="#c8ffde")
                         .highlight_max(subset=["R2"], color="#e1ffed"),
        use_container_width=True,
    )

    st.markdown("#### Metric Comparison Charts")
    tabs = st.tabs(metric_cols)
    for tab, col in zip(tabs, metric_cols):
        with tab:
            fig = px.bar(metrics_df.sort_values(col), x="Model", y=col, color="Model",
                         text_auto=".3f", title=f"{col} by Model")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Ensemble Configuration")
    cfg = load_ensemble_config()
    c1, c2, c3 = st.columns(3)
    c1.metric("Ensemble Strategy", cfg.get("Model", "N/A"))
    c2.metric("LightGBM Weight", cfg.get("LightGBM weight", "N/A"))
    c3.metric("CatBoost Weight", cfg.get("CatBoost weight", "N/A"))

    lstm_model = load_lstm_model()
    if lstm_model is not None:
        with st.expander("🔎 LSTM Model Architecture"):
            summary_lines = []
            lstm_model.summary(print_fn=lambda x: summary_lines.append(x))
            st.code("\n".join(summary_lines))

# ========================================================================================
# PAGE 4 : ABOUT
# ========================================================================================
def page_about():
    st.title("ℹ️ About This Project")

    st.markdown("""
### 📌 Project Overview
This application forecasts daily retail product **demand** and converts those forecasts into
actionable **inventory recommendations** (safety stock, reorder point, restock/hold/reduce),
using a set of models trained on historical retail sales data.

### 🗂️ Dataset
- Style: Walmart / M5-style retail sales dataset, trimmed to a single store's recent history
  for fast experimentation.
- Granularity: daily sales per item, with calendar, price, promotion/event, and SNAP features.
- Key engineered features: sales **lags** (28/35/42/56 days), **rolling mean/std** windows
  (7/14/28/56 days), price ratios vs department & store averages, and a Christmas countdown
  feature to capture seasonality.

### 🤖 Models Trained
| Model | Description |
|---|---|
| **XGBoost** | Gradient-boosted trees, tuned with early stopping |
| **LightGBM** | Gradient-boosted trees with native categorical feature support (used for live prediction in this app) |
| **CatBoost** | Gradient-boosted trees optimized for categorical features |
| **LSTM** | Sequential neural network capturing temporal demand patterns |
| **Ensemble** | Weighted blend of LightGBM (70%) + CatBoost (30%) |

Models are evaluated using **RMSE, MAE, MAPE, R²**, and an approximate **WRMSSE**
(weighted root mean squared scaled error) computed per item and revenue-weighted.

### 🧮 Inventory Logic
- **Safety Stock** = z-score(service level) × demand std-dev × √(lead time)
- **Reorder Point** = Forecasted demand + Safety Stock
- **Action**: Restock if forecast is >15% above recent average, Reduce if >15% below, else Hold.

### 🛠️ Tech Stack
`Python` · `Streamlit` · `LightGBM` · `CatBoost` · `XGBoost` · `TensorFlow / Keras` ·
`scikit-learn` · `pandas` · `Plotly`

### 👨‍💻 Developer
- **Name:** _(Antony R)_
- **Email:** _(antonyr943@gmail.com)_
- **GitHub:** _(https://github.com/Antony6001)_
- **LinkedIn:** _(https://www.linkedin.com/in/anthony-r-183296144/)_

---
<span class="small-note">Forecasts are for demonstration/educational purposes and should be
validated before use in production inventory decisions.</span>
    """, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# ROUTER
# --------------------------------------------------------------------------------------
if page == "🔮 Demand Forecast":
    page_demand_forecast()
elif page == "📦 Inventory Optimization":
    page_inventory_optimization()
elif page == "📈 Model Performance":
    page_model_performance()
elif page == "ℹ️ About":
    page_about()
