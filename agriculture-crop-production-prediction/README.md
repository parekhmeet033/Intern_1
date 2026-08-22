# 🥥 Agricultural Mandi Price Prediction — Coconut (Goa, India)

An end-to-end machine learning project that predicts the **Modal Price**
(the most commonly traded price of the day) of coconuts sold in Goa's
agricultural markets (mandis), using real historical mandi price data.

> **A note on the project title:** This project was originally scoped as
> "Prediction of Agriculture Crop Production in India." After inspecting the
> actual dataset provided, it turned out to contain **mandi price records**
> (Arrival Date, Market, Variety, Grade, Max/Min/Modal Price) for a single
> crop — Coconut — in Goa, with **no production, yield, or area column**
> anywhere in the data. Rather than invent columns or fabricate results, the
> project was honestly reframed around what the data actually supports:
> **price prediction**. The full ML workflow (cleaning, EDA, feature
> engineering, model comparison, tuning, deployment) is otherwise exactly
> what was originally planned.

---

## 1. Overview

Agricultural commodity prices in India fluctuate daily across hundreds of
local markets (mandis), driven by supply, location, quality grade, and
seasonal patterns. This project builds a supervised regression model that
learns from historical mandi records to predict the Modal Price for a
given Market, Variety, Grade, and Date — and ships that model in an
interactive Streamlit web app.

## 2. Problem Statement

**Given** the market, coconut variety, quality grade, and date of arrival,
**predict** the Modal Price (Rs. per quintal, as recorded in the source
data) that the coconut is likely to sell for.

This is useful for farmers, traders, and mandi committees who want a
data-driven reference price instead of relying purely on daily quotes.

## 3. Dataset

- **Source:** User-provided historical mandi price CSV (Goa, India)
- **Rows (raw):** 9,019 | **Columns (raw):** 11
- **Time span:** 2001 – 2026
- **Original columns:** `Arrival_Date, Commodity, Commodity_Code, District,
  Grade, Market, Max_Price, Min_Price, Modal_Price, State, Variety`
- **Scope of the data:** Single commodity (Coconut), single state (Goa),
  8 markets, 8 varieties, 2 grades (FAQ / Local)
- **No missing values, no duplicate rows** in the raw data
- **10 rows removed** during cleaning for logically invalid prices
  (e.g. `Max_Price < Min_Price`, `Min_Price == 0`)

Full raw file: `data/coconut_price_goa.csv`

## 4. Workflow

1. **Inspect** — shape, dtypes, missing values, duplicates, summary stats, unique value counts
2. **Clean** — parse dates, drop invalid price rows, drop constant columns (`Commodity`, `Commodity_Code`, `State`, `District`)
3. **EDA** — price distribution, price by market/variety, yearly trend, correlation heatmap
4. **Feature engineering** — `Year, Month, Day, DayOfWeek, Quarter` from `Arrival_Date`
5. **Leakage check** — `Max_Price` and `Min_Price` correlate 0.89–0.99 with the target and are **excluded** from features
6. **Encoding** — One-Hot Encoding for `Market`, `Variety`, `Grade`; Standard Scaling for numeric date features
7. **Train/test split** — 80/20, `random_state=42`
8. **Model training** — Linear Regression, Decision Tree, Random Forest, Gradient Boosting
9. **Evaluation** — MAE, RMSE, R² on train and test sets, overfitting gap
10. **Model selection** — ranked by `Test R² − Overfitting Gap` (not raw R² alone)
11. **Tuning** — GridSearchCV on the selected model
12. **Feature importance** — extracted from the tuned tree-based model
13. **Pipeline saving** — full preprocessing + model saved as one `joblib` file
14. **Deployment** — Streamlit app for interactive predictions

## 5. Technologies

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib · Streamlit

## 6. Models Compared

| Model | Notes |
|---|---|
| Linear Regression | Baseline |
| Decision Tree | Single tree, prone to overfitting |
| Random Forest | Ensemble of trees — **final selected model** |
| Gradient Boosting | Boosted ensemble |

All models were wrapped with a `TransformedTargetRegressor` (log target
transform) inside the same scikit-learn `Pipeline`, since raw Modal Price
is strongly right-skewed.

## 7. Evaluation & Results

*(Actual results from running `src/train_model.py` on the provided dataset — see `outputs/model_comparison.csv` for the exact, reproducible numbers.)*

| Model | Train R² | Test R² | MAE | RMSE |
|---|---|---|---|---|
| Linear Regression | -0.028 | -0.023 | 29,771.93 | 165,020.66 |
| Decision Tree | 1.000 | 0.936 | 2,595.80 | 41,327.23 |
| Random Forest | 0.977 | 0.931 | 3,297.64 | 42,848.98 |
| Gradient Boosting | 0.536 | 0.519 | 18,522.69 | 113,191.36 |
| **Random Forest (Tuned)** | **0.976** | **0.933** | **3,247.49** | **42,373.35** |

**Best model: Random Forest (tuned)**, selected using `Test R² − (Train R² − Test R²)`
instead of raw Test R². Decision Tree reaches a **Train R² of 1.0000** — a clear
overfitting signal — while Random Forest generalizes more reliably with a smaller
train-test gap, at a very similar test performance.

**Tuned hyperparameters:** `n_estimators=100, max_depth=15, min_samples_leaf=1`
(via `GridSearchCV`, 3-fold CV, scored on R²)

**Top predictive features:** `Year`, `Variety_Other`, `Market_Canacona`,
`Variety_Coconut`, `Month` (see `outputs/feature_importance.csv` and
`outputs/figures/feature_importance.png`)

### Known limitation
Tree-based models don't extrapolate well outside the numeric ranges they were
trained on. For Market+Variety combinations whose historical data stops years
ago, predictions for recent/future dates can be unreliable. The Streamlit app
surfaces this as a caution note.

## 8. Installation

```bash
git clone <your-repo-url>
cd agriculture-crop-production-prediction
pip install -r requirements.txt
```

## 9. Usage

**Train the model** (reproduces cleaning, EDA artifacts, model comparison, tuning, and saves the pipeline):
```bash
python src/train_model.py
```

**Run a quick command-line prediction test:**
```bash
python src/predict.py
```

**Launch the Streamlit app:**
```bash
streamlit run app.py
```

**Explore the full analysis notebook:**
```bash
jupyter notebook notebooks/crop_production_analysis.ipynb
```

## 10. Project Structure

```
agriculture-crop-production-prediction/
├── data/
│   └── coconut_price_goa.csv          # Raw dataset (as provided)
├── notebooks/
│   └── crop_production_analysis.ipynb # Full EDA + modelling walkthrough (executed, with real outputs)
├── src/
│   ├── data_preprocessing.py          # Cleaning + feature engineering (shared by training & inference)
│   ├── train_model.py                 # Full training pipeline, saves the final model
│   └── predict.py                     # Reusable prediction functions
├── models/
│   ├── crop_price_model.joblib        # Full trained pipeline (preprocessing + model)
│   └── model_metadata.joblib          # Feature options, scores, used by the Streamlit app
├── outputs/
│   ├── model_comparison.csv           # MAE/RMSE/R2 for every model
│   ├── feature_importance.csv
│   └── figures/                       # All EDA + evaluation charts (.png)
├── weekly_reports/
│   └── weekly_report_template.md      # Reusable weekly report template
├── app.py                             # Streamlit prediction app
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
└── .gitignore
```

## 11. Challenges

- The dataset did not match the originally planned "crop production" scope
  — required re-defining the problem honestly around price prediction
  instead of fabricating a production target.
- Strong right-skew and scale differences in `Modal_Price` across markets
  (likely different price-quoting bases) required a log-transformed target.
- `Max_Price` / `Min_Price` are highly correlated with the target and had
  to be deliberately excluded to avoid data leakage.
- Some Market + Variety combinations have very few historical records,
  limiting the model's reliability for those specific inputs.

## 12. Future Scope

- Extend the pipeline to additional crops/states if similar mandi data
  becomes available (the code is already generic to any commodity/market/
  variety/grade schema).
- Add rolling/lag price features (e.g. previous week's average) for a
  time-series-aware model.
- Add prediction confidence intervals (e.g. via quantile regression).
- If a genuine crop *production* dataset (Area, Production, Yield, Season,
  Crop, State, District) is obtained, this same workflow structure can be
  reused to build the originally envisioned production-prediction model.

## 13. Conclusion

This project delivers a complete, honest, reproducible ML pipeline —
from raw mandi data to a deployed prediction app — built strictly on the
actual data provided, with an explicit data-leakage check and a
generalization-aware model selection process. Final selected model:
**Random Forest Regressor, Test R² ≈ 0.93**.
