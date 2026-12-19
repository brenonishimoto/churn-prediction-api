"""Raw data loading and deterministic cleaning for Telco Customer Churn."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import (
    ALL_FEATURES,
    BINARY_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)

logger = logging.getLogger(__name__)

TARGET_MAPPING: dict[str, int] = {"No": 0, "Yes": 1}


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV file from disk after verifying it exists."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Download Telco Customer Churn from Kaggle and save it to "
            "data/raw/telco_churn.csv."
        )

    df = pd.read_csv(path)
    logger.info(
        "Loaded raw dataset from '%s': %d rows, %d columns.",
        path,
        df.shape[0],
        df.shape[1],
    )
    return df


def clean_data(df: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Apply deterministic cleaning to a customer DataFrame.

    Steps performed:
    - Drop the identifier column ``customerID`` when present.
    - Validate that all expected feature columns exist.
    - Coerce ``TotalCharges`` (and other numeric columns) to numeric, turning
      whitespace-only strings into ``NaN`` so they are safely imputed inside
      the scikit-learn ``Pipeline`` without data leakage or dropping rows.
    - Strip surrounding whitespace on categorical string columns.
    - Map the target ``Churn`` (``Yes``/``No``) to binary integers (``1``/``0``).
    """
    cleaned = df.copy()

    if ID_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COLUMN])
        logger.info("Dropped identifier column '%s'.", ID_COLUMN)

    expected_features = set(ALL_FEATURES)
    missing_features = sorted(expected_features - set(cleaned.columns))
    if missing_features:
        raise ValueError(
            f"Missing required feature columns in dataset: {missing_features}"
        )

    for col in NUMERIC_FEATURES + BINARY_NUMERIC_FEATURES:
        if cleaned[col].dtype == "object" or pd.api.types.is_string_dtype(cleaned[col]):
            series = cleaned[col].where(
                cleaned[col].isna(), cleaned[col].astype(str).str.strip()
            )
        else:
            series = cleaned[col]
        cleaned[col] = pd.to_numeric(series, errors="coerce")

    missing_total_charges = int(cleaned["TotalCharges"].isna().sum())
    if missing_total_charges > 0:
        zero_tenure_missing = int(
            (cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)).sum()
        )
        logger.info(
            "TotalCharges has %d missing/blank values after numeric coercion "
            "(%d with tenure == 0). Rows kept for in-Pipeline imputation.",
            missing_total_charges,
            zero_tenure_missing,
        )

    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].where(
            cleaned[col].isna(), cleaned[col].astype(str).str.strip()
        )

    if require_target:
        if TARGET_COLUMN not in cleaned.columns:
            raise ValueError(f"Missing target column '{TARGET_COLUMN}' in dataset.")

        target_series = cleaned[TARGET_COLUMN]
        if pd.api.types.is_numeric_dtype(target_series):
            invalid_mask = ~target_series.isin([0, 1])
            if invalid_mask.any():
                invalid_values = target_series[invalid_mask].unique().tolist()
                raise ValueError(
                    f"Invalid values in target column '{TARGET_COLUMN}': "
                    f"{invalid_values}"
                )
            cleaned[TARGET_COLUMN] = target_series.astype(int)
        else:
            normalized_target = target_series.astype(str).str.strip()
            mapped_target = normalized_target.map(TARGET_MAPPING)
            if mapped_target.isna().any():
                invalid_values = (
                    target_series[mapped_target.isna()].unique().tolist()
                )
                raise ValueError(
                    f"Invalid values in target column '{TARGET_COLUMN}': "
                    f"{invalid_values}"
                )
            cleaned[TARGET_COLUMN] = mapped_target.astype(int)

    return cleaned


def load_and_clean_data(
    path: Path = RAW_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load, clean, and split features (X) and binary target (y)."""
    raw_df = load_raw_data(path)
    cleaned_df = clean_data(raw_df, require_target=True)

    X = cleaned_df[list(ALL_FEATURES)].copy()
    y = cleaned_df[TARGET_COLUMN].copy()

    positive_count = int((y == 1).sum())
    negative_count = int((y == 0).sum())
    churn_rate = positive_count / len(y) * 100.0
    logger.info(
        "Dataset ready for modeling: %d samples, %d features | "
        "Churn=1: %d (%.2f%%), Churn=0: %d (%.2f%%).",
        len(y),
        X.shape[1],
        positive_count,
        churn_rate,
        negative_count,
        100.0 - churn_rate,
    )
    return X, y
