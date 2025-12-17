from __future__ import annotations

import pandas as pd


YES_NO_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

ORDINAL_MAPS = {
    "furnishingstatus": {"unfurnished": 0, "semi-furnished": 1, "furnished": 2},
}


def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw CSV with proper dtypes."""
    df = pd.read_csv(path)
    return df


def _cap_outliers(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    """Cap outliers using IQR method."""
    capped = df.copy()
    for col in cols:
        q1 = capped[col].quantile(0.25)
        q3 = capped[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        capped[col] = capped[col].clip(lower, upper)
    return capped


def _encode_yes_no(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    for col in YES_NO_COLS:
        if col in encoded:
            encoded[col] = encoded[col].map({"yes": 1, "no": 0})
    return encoded


def _encode_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    encoded = df.copy()
    for col, mapping in ORDINAL_MAPS.items():
        if col in encoded:
            encoded[col] = encoded[col].map(mapping)
    return encoded


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    # Avoid division by zero with safe denominator
    engineered["total_rooms"] = engineered["bedrooms"] + engineered["bathrooms"]
    engineered["bath_per_bedroom"] = engineered["bathrooms"] / engineered["bedrooms"].replace(0, pd.NA)
    engineered["area_per_room"] = engineered["area"] / engineered["total_rooms"].replace(0, pd.NA)
    engineered["has_parking"] = (engineered["parking"] > 0).astype(int)
    engineered = engineered.fillna(0)
    return engineered


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full preprocessing pipeline."""
    processed = df.copy()

    # Encode categorical
    processed = _encode_yes_no(processed)
    processed = _encode_ordinal(processed)

    # Feature engineering
    processed = _feature_engineering(processed)

    # Cap numeric outliers (exclude target to preserve label)
    numeric_cols = processed.select_dtypes(include=["int64", "float64"]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "price"]
    processed = _cap_outliers(processed, numeric_cols)

    return processed


def split_features_target(df: pd.DataFrame, target: str = "price"):
    X = df.drop(columns=[target])
    y = df[target]
    return X, y

