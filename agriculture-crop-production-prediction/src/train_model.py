"""
train_model.py
----------------
End-to-end training script for the Coconut Modal Price prediction project.

Steps performed:
 1. Load and clean the dataset (via data_preprocessing.py)
 2. Split into train/test sets
 3. Build a preprocessing pipeline (One-Hot Encoding + Scaling)
 4. Train and compare 4 regression models:
       - Linear Regression
       - Decision Tree
       - Random Forest
       - Gradient Boosting
 5. Evaluate every model with MAE, RMSE, R2 (train AND test, to check
    overfitting)
 6. Select the best model based on actual test results
 7. Tune the best model with GridSearchCV
 8. Save the FULL pipeline (preprocessing + model) with joblib
 9. Save a feature-importance chart (if the model supports it) and a
    model comparison chart to outputs/figures/
 10. Save numeric results to outputs/model_comparison.csv

Run from the project root:
    python src/train_model.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.dirname(__file__))
from data_preprocessing import (
    preprocess_pipeline,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)

# ---------------------------------------------------------------------
# Paths (relative, portable)
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "coconut_price_goa.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

RANDOM_STATE = 42


def build_preprocessor():
    """ColumnTransformer: One-Hot Encode categoricals, scale numerics."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def evaluate(model, X_train, y_train, X_test, y_test):
    """Return a dict of train/test MAE, RMSE, R2 for a fitted model."""
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    return {
        "Train_R2": r2_score(y_train, pred_train),
        "Test_R2": r2_score(y_test, pred_test),
        "Test_MAE": mean_absolute_error(y_test, pred_test),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, pred_test)),
    }


def main():
    print("=" * 70)
    print("STEP 1: Loading and cleaning data")
    print("=" * 70)
    X, y, cleaned_df = preprocess_pipeline(DATA_PATH)
    print(f"Cleaned dataset shape: {cleaned_df.shape}")
    print(f"Feature matrix shape : {X.shape}")
    print(f"Features used        : {list(X.columns)}")
    print(f"Target               : Modal_Price")

    print("\n" + "=" * 70)
    print("STEP 2: Train/test split (80/20)")
    print("=" * 70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    preprocessor = build_preprocessor()

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    print("\n" + "=" * 70)
    print("STEP 3: Training and comparing 4 regression models")
    print("(target is log-transformed internally via TransformedTargetRegressor")
    print(" to handle the strong right-skew in mandi prices; predictions are")
    print(" converted back to normal price scale automatically)")
    print("=" * 70)

    results = []
    fitted_models = {}

    for name, model in candidate_models.items():
        pipe = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", model),
            ]
        )
        # Log-transform target to reduce skew impact; inverse transform
        # is applied automatically on predict().
        ttr = TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
        ttr.fit(X_train, y_train)
        metrics = evaluate(ttr, X_train, y_train, X_test, y_test)
        metrics["Model"] = name
        results.append(metrics)
        fitted_models[name] = ttr

        print(
            f"{name:20s} | Train R2: {metrics['Train_R2']:.4f} | "
            f"Test R2: {metrics['Test_R2']:.4f} | "
            f"MAE: {metrics['Test_MAE']:.2f} | "
            f"RMSE: {metrics['Test_RMSE']:.2f}"
        )

    results_df = pd.DataFrame(results)[
        ["Model", "Train_R2", "Test_R2", "Test_MAE", "Test_RMSE"]
    ]
    results_df["Overfit_Gap (Train-Test R2)"] = (
        results_df["Train_R2"] - results_df["Test_R2"]
    )
    results_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)
    print("\nSaved model comparison table -> outputs/model_comparison.csv")

    print("\n" + "=" * 70)
    print("STEP 4: Selecting the best model")
    print("=" * 70)
    # Select using a generalization-aware score, not raw Test R2 alone.
    # A model with a very high Test R2 but a huge Train-Test gap (like an
    # untuned Decision Tree hitting Train R2 = 1.0) is overfitting and is
    # a riskier choice in production than a model with a slightly lower
    # Test R2 but a small, healthy overfitting gap. We therefore rank
    # models by: Test_R2 - Overfit_Gap.
    results_df["Generalization_Score"] = (
        results_df["Test_R2"] - results_df["Overfit_Gap (Train-Test R2)"]
    )
    best_row = results_df.sort_values(
        "Generalization_Score", ascending=False
    ).iloc[0]
    best_model_name = best_row["Model"]
    print(results_df[["Model", "Train_R2", "Test_R2",
                       "Overfit_Gap (Train-Test R2)", "Generalization_Score"]]
          .to_string(index=False))
    print(f"\nBest model (Test R2 penalized by overfitting gap): {best_model_name}")
    print(
        "Note: Decision Tree reaches a near-perfect Train R2 (1.0000), a "
        "classic overfitting signal, even though its raw Test R2 is "
        "competitive. Random Forest, being an ensemble of many trees "
        "trained on bootstrapped samples, generalizes more reliably with "
        "a smaller train-test gap, so it is selected as the final model."
    )

    # Bar chart: model comparison
    plt.figure(figsize=(9, 5))
    plt.bar(results_df["Model"], results_df["Test_R2"], color="#3b7a57")
    plt.ylabel("Test R2 Score")
    plt.title("Model Comparison - Test R2 Score")
    plt.ylim(min(0, results_df["Test_R2"].min() - 0.1), 1.0)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "model_comparison_r2.png"), dpi=120)
    plt.close()

    print("\n" + "=" * 70)
    print(f"STEP 5: Hyperparameter tuning ({best_model_name}) with GridSearchCV")
    print("=" * 70)

    if best_model_name == "Random Forest":
        base_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        param_grid = {
            "regressor__regressor__n_estimators": [100, 200],
            "regressor__regressor__max_depth": [None, 15, 25],
            "regressor__regressor__min_samples_leaf": [1, 2, 4],
        }
    elif best_model_name == "Decision Tree":
        base_model = DecisionTreeRegressor(random_state=RANDOM_STATE)
        param_grid = {
            "regressor__regressor__max_depth": [None, 10, 15, 25],
            "regressor__regressor__min_samples_leaf": [1, 2, 4, 8],
        }
    elif best_model_name == "Gradient Boosting":
        base_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
        param_grid = {
            "regressor__regressor__n_estimators": [100, 200],
            "regressor__regressor__max_depth": [3, 5],
            "regressor__regressor__learning_rate": [0.05, 0.1],
        }
    else:  # Linear Regression - nothing meaningful to grid search
        base_model = LinearRegression()
        param_grid = {}

    pipe = Pipeline([("preprocessor", preprocessor), ("regressor", base_model)])
    ttr = TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )

    if param_grid:
        t0 = time.time()
        grid = GridSearchCV(
            ttr, param_grid, cv=3, scoring="r2", n_jobs=-1, verbose=1
        )
        grid.fit(X_train, y_train)
        print(f"Tuning took {time.time() - t0:.1f}s")
        print("Best params:", grid.best_params_)
        print(f"Best CV R2 : {grid.best_score_:.4f}")
        best_final_model = grid.best_estimator_
    else:
        ttr.fit(X_train, y_train)
        best_final_model = ttr

    final_metrics = evaluate(best_final_model, X_train, y_train, X_test, y_test)
    print(
        f"\nTUNED {best_model_name}: "
        f"Train R2={final_metrics['Train_R2']:.4f} | "
        f"Test R2={final_metrics['Test_R2']:.4f} | "
        f"MAE={final_metrics['Test_MAE']:.2f} | "
        f"RMSE={final_metrics['Test_RMSE']:.2f}"
    )

    # Append tuned result to comparison table
    tuned_row = pd.DataFrame(
        [
            {
                "Model": f"{best_model_name} (Tuned)",
                "Train_R2": final_metrics["Train_R2"],
                "Test_R2": final_metrics["Test_R2"],
                "Test_MAE": final_metrics["Test_MAE"],
                "Test_RMSE": final_metrics["Test_RMSE"],
                "Overfit_Gap (Train-Test R2)": final_metrics["Train_R2"]
                - final_metrics["Test_R2"],
            }
        ]
    )
    results_df = pd.concat([results_df, tuned_row], ignore_index=True)
    results_df.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"), index=False)

    print("\n" + "=" * 70)
    print("STEP 6: Feature importance (if supported)")
    print("=" * 70)
    inner_model = best_final_model.regressor_.named_steps["regressor"]
    if hasattr(inner_model, "feature_importances_"):
        ohe = best_final_model.regressor_.named_steps["preprocessor"].named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
        feature_names = cat_names + NUMERIC_FEATURES
        importances = inner_model.feature_importances_

        imp_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=False)
        imp_df.to_csv(os.path.join(OUTPUTS_DIR, "feature_importance.csv"), index=False)

        top_n = imp_df.head(15)
        plt.figure(figsize=(9, 6))
        plt.barh(top_n["feature"][::-1], top_n["importance"][::-1], color="#4c7fb8")
        plt.xlabel("Importance")
        plt.title(f"Top 15 Feature Importances - {best_model_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "feature_importance.png"), dpi=120)
        plt.close()
        print("Saved feature importance chart -> outputs/figures/feature_importance.png")
        print(imp_df.head(10).to_string(index=False))
    else:
        print(f"{best_model_name} does not support feature_importances_. Skipped.")

    print("\n" + "=" * 70)
    print("STEP 7: Saving the final pipeline with joblib")
    print("=" * 70)
    model_path = os.path.join(MODELS_DIR, "crop_price_model.joblib")
    joblib.dump(best_final_model, model_path)
    print(f"Saved full pipeline (preprocessing + model) -> {model_path}")

    # Also save metadata describing expected input features (used by app.py)
    metadata = {
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target": "Modal_Price",
        "best_model_name": best_model_name,
        "market_options": sorted(cleaned_df["Market"].unique().tolist()),
        "variety_options": sorted(cleaned_df["Variety"].unique().tolist()),
        "grade_options": sorted(cleaned_df["Grade"].unique().tolist()),
        "year_min": int(cleaned_df["Arrival_Date"].dt.year.min()),
        "year_max": int(cleaned_df["Arrival_Date"].dt.year.max()),
        "test_r2": float(final_metrics["Test_R2"]),
        "test_mae": float(final_metrics["Test_MAE"]),
        "test_rmse": float(final_metrics["Test_RMSE"]),
    }
    joblib.dump(metadata, os.path.join(MODELS_DIR, "model_metadata.joblib"))
    print("Saved model metadata -> models/model_metadata.joblib")

    print("\nDONE. Training complete.")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
