"""
data_preprocessing.py
----------------------
Loads the raw mandi (agricultural market) price dataset, cleans it,
removes invalid/duplicate records, and engineers date-based features.

This module is shared by both train_model.py (training time) and
predict.py (inference time) so that the exact same cleaning logic
is applied everywhere.

Dataset: Coconut mandi prices from Goa markets (Arrival_Date, Commodity,
Commodity_Code, District, Grade, Market, Max_Price, Min_Price,
Modal_Price, State, Variety).

Target column : Modal_Price
Feature columns used for modelling : Market, Variety, Grade,
                                      Year, Month, Day, DayOfWeek, Quarter

NOTE ON LEAKAGE:
Max_Price and Min_Price are intentionally EXCLUDED from the feature set.
Modal_Price is, by definition of how mandi data is recorded, always a
value between Min_Price and Max_Price, so using them as predictors would
let the model "see" a near-answer instead of genuinely learning from
market, variety, grade and time patterns. This module drops them before
returning the feature matrix.
"""

import pandas as pd

# Columns that are constant across the whole dataset (single commodity,
# single state) and therefore carry zero predictive information.
CONSTANT_COLUMNS = ["Commodity", "Commodity_Code", "State", "District"]

# Columns dropped to avoid target leakage (see module docstring).
LEAKAGE_COLUMNS = ["Max_Price", "Min_Price"]

CATEGORICAL_FEATURES = ["Market", "Variety", "Grade"]
NUMERIC_FEATURES = ["Year", "Month", "Day", "DayOfWeek", "Quarter"]
TARGET_COLUMN = "Modal_Price"

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_raw_data(csv_path: str) -> pd.DataFrame:
    """Read the raw CSV file exactly as provided."""
    df = pd.read_csv(csv_path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe:
      - Parse Arrival_Date as a proper datetime.
      - Drop exact duplicate rows.
      - Drop rows with logically invalid prices:
          * Max_Price < Min_Price
          * Modal_Price outside the [Min_Price, Max_Price] range
          * Min_Price == 0 (no valid trading floor recorded)
      - Drop the constant columns (Commodity, Commodity_Code, State,
        District) since they have only one unique value in this
        dataset and add no information.
    Returns a cleaned copy of the dataframe (original is not modified).
    """
    data = df.copy()

    # Parse dates (source format is DD/MM/YYYY)
    data["Arrival_Date"] = pd.to_datetime(
        data["Arrival_Date"], format="%d/%m/%Y", errors="coerce"
    )
    data = data.dropna(subset=["Arrival_Date"])

    # Remove duplicate rows
    data = data.drop_duplicates()

    # Remove logically invalid price rows
    data = data[data["Max_Price"] >= data["Min_Price"]]
    data = data[
        (data["Modal_Price"] >= data["Min_Price"])
        & (data["Modal_Price"] <= data["Max_Price"])
    ]
    data = data[data["Min_Price"] > 0]

    # Drop constant / non-informative columns if present
    cols_to_drop = [c for c in CONSTANT_COLUMNS if c in data.columns]
    data = data.drop(columns=cols_to_drop)

    return data.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create date-based features from Arrival_Date:
      Year, Month, Day, DayOfWeek (0=Monday), Quarter
    """
    data = df.copy()
    data["Year"] = data["Arrival_Date"].dt.year
    data["Month"] = data["Arrival_Date"].dt.month
    data["Day"] = data["Arrival_Date"].dt.day
    data["DayOfWeek"] = data["Arrival_Date"].dt.dayofweek
    data["Quarter"] = data["Arrival_Date"].dt.quarter
    return data


def build_feature_target(df: pd.DataFrame):
    """
    Given a cleaned + feature-engineered dataframe, return (X, y)
    where X contains only the modelling features (categorical + numeric)
    and y is the Modal_Price target. Max_Price / Min_Price are dropped
    here to prevent leakage (see module docstring).
    """
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def preprocess_pipeline(csv_path: str):
    """
    Convenience function that runs the full preprocessing pipeline:
    load -> clean -> engineer features -> split into X, y.

    Returns: X (DataFrame), y (Series), cleaned_df (full cleaned dataframe,
    useful for EDA / reporting)
    """
    raw_df = load_raw_data(csv_path)
    cleaned_df = clean_data(raw_df)
    featured_df = engineer_features(cleaned_df)
    X, y = build_feature_target(featured_df)
    return X, y, featured_df


if __name__ == "__main__":
    # Simple manual test when run directly
    X, y, df = preprocess_pipeline("../data/coconut_price_goa.csv")
    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print(X.head())
