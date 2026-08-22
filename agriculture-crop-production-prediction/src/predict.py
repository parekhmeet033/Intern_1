"""
predict.py
-----------
Reusable prediction utilities. Loads the saved joblib pipeline
(preprocessing + trained model bundled together) and exposes a
simple function to predict Modal_Price for new inputs.

This module is used by app.py (Streamlit) and can also be run
directly from the command line for a quick manual test.

Usage (from project root):
    python src/predict.py
"""

import os
import joblib
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "crop_price_model.joblib")
METADATA_PATH = os.path.join(PROJECT_ROOT, "models", "model_metadata.joblib")


def load_model_and_metadata(model_path: str = MODEL_PATH, metadata_path: str = METADATA_PATH):
    """Load the trained pipeline and its metadata (feature options, scores)."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            "Run `python src/train_model.py` first to train and save the model."
        )
    model = joblib.load(model_path)
    metadata = joblib.load(metadata_path)
    return model, metadata


def predict_price(model, market: str, variety: str, grade: str,
                   year: int, month: int, day: int) -> float:
    """
    Predict Modal_Price (Rs. per quintal, as recorded in the source
    mandi data) for a single set of inputs.

    Parameters
    ----------
    model  : the loaded joblib pipeline (preprocessing + regressor)
    market : mandi market name, e.g. "Margao"
    variety: coconut variety/grade label, e.g. "Big"
    grade  : quality grade, e.g. "FAQ" or "Local"
    year, month, day : arrival date components

    Returns
    -------
    Predicted Modal_Price as a float.
    """
    date = pd.Timestamp(year=year, month=month, day=day)
    row = pd.DataFrame(
        [
            {
                "Market": market,
                "Variety": variety,
                "Grade": grade,
                "Year": date.year,
                "Month": date.month,
                "Day": date.day,
                "DayOfWeek": date.dayofweek,
                "Quarter": date.quarter,
            }
        ]
    )
    prediction = model.predict(row)[0]
    return float(prediction)


if __name__ == "__main__":
    model, metadata = load_model_and_metadata()
    print("Model loaded. Best model type:", metadata["best_model_name"])
    print("Available markets :", metadata["market_options"])
    print("Available varieties:", metadata["variety_options"])
    print("Available grades   :", metadata["grade_options"])

    # Simple manual example
    example = predict_price(
        model,
        market=metadata["market_options"][0],
        variety=metadata["variety_options"][0],
        grade=metadata["grade_options"][0],
        year=2025,
        month=6,
        day=15,
    )
    print(f"\nExample prediction: Rs. {example:.2f} per quintal")
