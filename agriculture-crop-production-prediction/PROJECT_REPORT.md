# PROJECT REPORT

## Agricultural Mandi Price Prediction — Coconut (Goa, India)

**Prepared by:** Meet
**Project Type:** Machine Learning Internship Project

---

## About UCT

> ⚠️ **Placeholder — please replace with verified information.**
> No verified details about "UCT" (the institution/organization this
> internship is associated with) were provided or available to confirm.
> Replace this section with the actual, accurate description of the
> institution before submitting this report — do not leave placeholder
> text in the final submission.

*[Institution name], [brief accurate description of the institution/organization
– its focus area, location, and relevance to this internship, to be filled in
by the student].*

---

## 1. Background

Agricultural markets (mandis) in India record daily transaction prices —
minimum, maximum, and modal (most common) price — for commodities traded
at each market. This data is publicly tracked to help farmers, traders,
and policymakers understand price movements. Predicting these prices from
historical patterns is a practical, well-scoped machine learning problem
that touches real economic decision-making for agricultural stakeholders.

## 2. Problem Statement & Relevance

This project was initially scoped as **"Prediction of Agriculture Crop
Production in India."** Upon inspecting the actual dataset supplied for
this internship project, it was found to contain **mandi price records**
(Arrival Date, Commodity, District, Grade, Market, Max/Min/Modal Price,
State, Variety) for a **single crop (Coconut) in a single state (Goa)** —
with **no production, yield, or cultivated-area column present anywhere**
in the data.

Per the project's own integrity requirements — never fabricate columns,
data, or results — the problem was honestly reframed to match what the
data can actually support:

> **Predict the Modal Price of coconuts in Goa's mandis, given the
> market, variety, quality grade, and arrival date.**

This remains highly relevant: accurate price prediction helps farmers
decide when/where to sell, helps traders benchmark fair prices, and
demonstrates the same end-to-end regression skillset (cleaning, EDA,
feature engineering, model comparison, tuning, deployment) that a crop
production model would have required.

## 3. Objectives

1. Inspect and understand the real structure of the provided dataset.
2. Clean the data and handle invalid records without discarding useful
   information.
3. Perform exploratory data analysis to understand price behavior across
   markets, varieties, and time.
4. Engineer meaningful features from the date field.
5. Identify and eliminate a data-leakage risk before modelling.
6. Train and fairly compare multiple regression algorithms.
7. Select the best model using a criterion that accounts for
   overfitting, not just raw accuracy.
8. Tune the selected model's hyperparameters.
9. Package the entire pipeline (preprocessing + model) into a single
   reusable artifact.
10. Deploy the model behind a simple, usable interface (Streamlit).

## 4. Dataset

| Property | Value |
|---|---|
| Rows (raw) | 9,019 |
| Columns (raw) | 11 |
| Rows after cleaning | 9,009 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Invalid rows removed | 10 (illogical Min/Max/Modal price relationships) |
| Time span | 2001 – 2026 |
| Commodity | Coconut (single value — dropped as a feature) |
| State | Goa (single value — dropped as a feature) |
| Markets | 8 (Canacona, Canacona APMC, Curchorem, Curchorem APMC, Margao, Margao APMC, Ponda, Ponda APMC) |
| Varieties | 8 (Coconut, Big, Medium, Small, Grade-I, Grade-II, Grade-III, Other) |
| Grades | 2 (FAQ, Local) |
| Target variable | `Modal_Price` |

## 5. Design

**Architecture:**

```
Raw CSV -> data_preprocessing.py (clean + feature engineer)
        -> ColumnTransformer (OneHotEncoder + StandardScaler)
        -> TransformedTargetRegressor (log1p target transform)
        -> Regressor (Linear Regression / Decision Tree / Random Forest / Gradient Boosting)
        -> joblib pipeline (single saved artifact)
        -> predict.py (reusable inference function)
        -> app.py (Streamlit UI)
```

The preprocessing logic lives in one shared module
(`src/data_preprocessing.py`) so training and inference always apply
identical transformations — preventing train/serve skew.

## 6. Preprocessing & EDA

**Cleaning steps:**
- Parsed `Arrival_Date` (format `DD/MM/YYYY`) into a real datetime.
- Removed 10 rows with logically invalid prices (`Max_Price < Min_Price`,
  `Modal_Price` outside `[Min_Price, Max_Price]`, or `Min_Price == 0`).
- Dropped constant columns (`Commodity`, `Commodity_Code`, `State`,
  `District`) — zero variance, zero predictive value in this dataset.

**Key EDA findings** (see `notebooks/crop_production_analysis.ipynb` and
`outputs/figures/`):
- `Modal_Price` is strongly right-skewed (log-scale histogram needed to
  visualize it meaningfully) — most trades are in the hundreds/low
  thousands of rupees, with a smaller number of records reaching into the
  lakhs, likely reflecting different price-quoting bases across markets.
- Median price varies noticeably by `Market` and by `Variety` — both are
  strong candidate predictors.
- Record counts are uneven across markets — the four "APMC" markets have
  far fewer transactions logged than the four main markets.
- **Leakage check:** `Modal_Price` correlates **0.99** with `Min_Price`
  and **0.89** with `Max_Price`. Including either as a model feature
  would let the model shortcut the problem instead of learning genuine
  market/time patterns, so **both were excluded** from the feature set.

## 7. Implementation

- **Language/Libraries:** Python, Pandas, NumPy, Matplotlib, Seaborn,
  Scikit-learn, Joblib, Streamlit.
- **Features (X):** `Market`, `Variety`, `Grade` (categorical, one-hot
  encoded) and `Year`, `Month`, `Day`, `DayOfWeek`, `Quarter` (numeric,
  standard scaled).
- **Target (y):** `Modal_Price`, log-transformed internally via
  `TransformedTargetRegressor` (predictions are automatically converted
  back to the original price scale).
- **Split:** 80% train / 20% test, `random_state=42` for reproducibility.

## 8. Models & Evaluation

Four regression models were trained inside identical pipelines and
evaluated on the held-out test set using MAE, RMSE, and R², alongside
the train set to check for overfitting:

| Model | Train R² | Test R² | Test MAE (Rs.) | Test RMSE (Rs.) |
|---|---|---|---|---|
| Linear Regression | -0.028 | -0.023 | 29,771.93 | 165,020.66 |
| Decision Tree | 1.000 | 0.936 | 2,595.80 | 41,327.23 |
| Random Forest | 0.977 | 0.931 | 3,297.64 | 42,848.98 |
| Gradient Boosting | 0.536 | 0.519 | 18,522.69 | 113,191.36 |

**Model selection methodology:** rather than simply picking the highest
Test R², models were ranked by `Generalization Score = Test R² −
Overfitting Gap (Train R² − Test R²)`. This is a deliberate, defensible
choice: Decision Tree's Train R² of **1.0000** is a textbook overfitting
signal (the tree has memorized the training data), so despite a
marginally higher raw Test R², it is a riskier choice for production use
than Random Forest, which achieves nearly identical test performance with
a meaningfully smaller train-test gap.

**Selected model: Random Forest**, then tuned via `GridSearchCV` (3-fold
cross-validation, scored on R²) over:
- `n_estimators`: [100, 200]
- `max_depth`: [None, 15, 25]
- `min_samples_leaf`: [1, 2, 4]

**Best parameters found:** `n_estimators=100, max_depth=15,
min_samples_leaf=1` (Best CV R² = 0.9505)

## 9. Results

| Metric | Tuned Random Forest (Test set) |
|---|---|
| R² | 0.9326 |
| MAE | Rs. 3,247.49 |
| RMSE | Rs. 42,373.35 |

**Top feature importances:**

| Feature | Importance |
|---|---|
| Year | 0.697 |
| Variety_Other | 0.092 |
| Market_Canacona | 0.055 |
| Variety_Coconut | 0.048 |
| Month | 0.034 |

(Full list in `outputs/feature_importance.csv`; chart in
`outputs/figures/feature_importance.png`)

The final pipeline (preprocessing + tuned Random Forest) is saved as a
single file: `models/crop_price_model.joblib`, and deployed via a
Streamlit app (`app.py`) that exposes exactly the four input fields the
model was trained on: Market, Variety, Grade, and Arrival Date.

## 10. Challenges

- **Scope mismatch:** the dataset did not contain crop production data as
  originally planned, requiring an honest re-scoping of the problem
  rather than fabricating data to fit the original title.
- **Skewed target:** raw Modal Price spans several orders of magnitude;
  addressed with a log target transform inside the pipeline.
- **Leakage risk:** Max_Price/Min_Price are near-proxies for the target
  and had to be deliberately excluded.
- **Sparse combinations:** some Market+Variety combinations have very few
  or old records, which limits prediction reliability for those specific
  inputs — tree-based models don't extrapolate well outside the ranges
  they were trained on for a given category.

## 11. Learnings

- The importance of inspecting a dataset before writing a single line of
  modelling code — the "problem" a model can actually solve is defined
  by the data, not by the original title of the assignment.
- How to detect and prevent data leakage using correlation analysis, not
  just intuition.
- Why raw accuracy/R² alone is an incomplete model-selection criterion,
  and how to build a simple generalization-aware selection rule.
- How to package an entire preprocessing + modelling workflow into a
  single deployable artifact using scikit-learn `Pipeline` +
  `TransformedTargetRegressor` + `joblib`.
- How to connect a trained model to a simple, usable Streamlit interface.

## 12. Future Scope

- Apply the same pipeline structure to a genuine crop **production**
  dataset (Area, Production, Yield, Season, Crop, State, District) if
  one becomes available — the code is written generically enough to
  support this with minimal changes.
- Add lag/rolling-average price features for time-aware forecasting.
- Add prediction uncertainty (e.g., quantile regression / prediction
  intervals) so users can see a price range, not just a point estimate.
- Expand to more commodities/states if more mandi data is available.

## 13. Conclusion

This project delivers a complete, honest, end-to-end machine learning
system — from raw data inspection through to a deployed prediction app —
built strictly on the real dataset provided. Rather than fabricate a
"crop production" target that didn't exist in the data, the problem was
transparently reframed around coconut mandi price prediction, and every
reported result (R² = 0.93, MAE ≈ Rs. 3,247) comes directly from running
the included code on the actual dataset (`data/coconut_price_goa.csv`).
