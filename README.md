# 🛒 Enterprise Retail Intelligence Platform

### Demand Forecasting • Inventory Optimization • Decision Support

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen)]()

An end-to-end retail analytics platform that forecasts SKU-level demand across thousands of products and stores, and translates those forecasts into actionable inventory and business decisions — built on the M5 Forecasting (Walmart) dataset.

---

## 📌 Problem Statement

Large retail organizations operate thousands of products across multiple stores, regions, and categories. Accurately forecasting product demand is critical for maintaining product availability while minimizing inventory costs.

Traditional forecasting systems often fail to capture seasonality, promotions, local events, and changing consumer behavior — leading to stockouts, excess inventory, and inefficient resource allocation.

This project builds an **Enterprise Retail Intelligence Platform** capable of:
- Forecasting SKU-level demand across multiple stores and hierarchy levels
- Generating actionable inventory replenishment recommendations
- Supporting business decision-making with AI-assisted insights

---

## 🎯 Business Use Cases

| Use Case | Description |
|---|---|
| **Demand Forecasting** | Forecast future sales at SKU, department, category, and store levels |
| **Inventory Optimization** | Recommend replenishment quantities and safety stock levels |
| **Revenue Planning** | Identify high-growth product categories |
| **Demand Anomaly Detection** | Detect unusual demand spikes and sudden sales declines |
| **Executive Decision Support** | Generate automated business insights using AI |
| **Supply Chain Optimization** | Improve warehouse and distribution planning |

---

## 🗂️ Dataset

**Source:** [M5 Forecasting Competition Dataset](https://www.kaggle.com/c/m5-forecasting-accuracy)

| File | Description |
|---|---|
| `sales_train_validation.csv` | Daily unit sales per product per store |
| `calendar.csv` | Dates, events, SNAP allowances |
| `sell_prices.csv` | Weekly selling prices per product/store |

**Scale:**
- 30,490 products
- 10 stores
- 3 states
- 42,840 hierarchical time series

---

## 🧭 Project Approach

### Phase 1 — Data Understanding
- Product hierarchy analysis
- Store hierarchy analysis
- Calendar analysis

### Phase 2 — Data Cleaning
- Missing value treatment
- Outlier treatment
- Data consistency checks

### Phase 3 — Exploratory Data Analysis (EDA)
- Product-level analysis
- Store-level analysis
- Seasonal demand analysis
- Regional demand analysis

### Phase 4 — Feature Engineering
- Lag features
- Rolling statistics
- Price elasticity features
- Seasonal features
- Event features

### Phase 5 — Forecasting Models
- XGBoost
- LightGBM
- CatBoost
- LSTM (Deep Learning)

### Phase 6 — Inventory Optimization
- Safety stock estimation
- Reorder point calculation

### Phase 7 — Explainable AI
- Feature importance analysis

### Phase 8 — Deployment
- Interactive Streamlit dashboard

---

## 🧠 Skills Demonstrated

- Time Series Forecasting
- Hierarchical Forecasting
- Retail Analytics
- Feature Engineering
- Machine Learning
- Deep Learning (LSTM)
- Demand Forecasting
- Inventory Optimization
- Streamlit Deployment

---

## 📊 Evaluation Metrics

**Forecasting Metrics**
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- WRMSSE (Weighted Root Mean Squared Scaled Error — official M5 metric)

**Business Metrics**
- Forecast Accuracy
- Inventory Reduction Potential
- Stockout Reduction Potential

---

## 🏗️ Project Structure

```
enterprise-retail-intelligence-platform/
│
├── data/
│   ├── raw/                     # Original M5 dataset files
│   └── processed/                # Cleaned & feature-engineered data
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_modeling.ipynb
│   └── 06_inventory_optimization.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── models/
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   ├── catboost_model.py
│   │   └── lstm_model.py
│   ├── inventory_optimization.py
│   └── evaluation_metrics.py
│
├── app/
│   └── streamlit_app.py          # Deployment dashboard
│
├── models/                        # Saved/trained model artifacts
├── reports/                       # Generated insights & visualizations
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/<Antony6001>/enterprise-retail-intelligence-platform.git
cd enterprise-retail-intelligence-platform

# Create a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

**1. Data Preparation**
```bash
python src/data_preprocessing.py
```

**2. Feature Engineering**
```bash
python src/feature_engineering.py
```

**3. Train Models**
```bash
python src/models/xgboost_model.py
python src/models/lightgbm_model.py
python src/models/catboost_model.py
python src/models/lstm_model.py
```

**4. Run Inventory Optimization**
```bash
python src/inventory_optimization.py
```

**5. Launch the Dashboard**
```bash
streamlit run app/streamlit_app.py
```

---

## 📈 Results

By the end of this project, the platform is able to:
- Forecast sales across multiple hierarchy levels (SKU → Department → Category → Store → State)
- Generate inventory replenishment and safety stock recommendations
- Detect demand anomalies and flag them for review
- Provide an interactive Streamlit dashboard for business decision-making

---

## 🏷️ Technical Tags

`Retail Analytics` `M5 Forecasting` `Hierarchical Forecasting` `Demand Forecasting` `Inventory Optimization` `Supply Chain Analytics` `XGBoost` `LightGBM` `LSTM`

---

## 🌐 Domain

Retail Analytics · Supply Chain Analytics · Artificial Intelligence

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙌 Acknowledgements

- [M5 Forecasting Competition](https://www.kaggle.com/c/m5-forecasting-accuracy) by Walmart & University of Nicosia
- Streamlit, XGBoost, LightGBM, CatBoost, and TensorFlow/Keras open-source communities
