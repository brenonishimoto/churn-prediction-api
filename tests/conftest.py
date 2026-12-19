"""Shared fixtures for unit and integration tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import ALL_FEATURES, RANDOM_STATE
from src.data.loader import clean_data
from src.features.preprocessing import build_model_pipeline


@pytest.fixture
def sample_raw_dataframe() -> pd.DataFrame:
    """Build a realistic synthetic DataFrame matching the raw Telco Churn schema."""
    rows: list[dict[str, Any]] = []
    for idx in range(40):
        is_churn = idx % 2 == 0
        tenure = 0 if idx in (0, 1) else (3 + (idx % 6) if is_churn else 36 + idx)
        monthly_charges = 85.0 + (idx % 5) * 4.0 if is_churn else 45.0 + (idx % 5) * 3.0
        total_charges: str | float = (
            " " if tenure == 0 else f"{tenure * monthly_charges:.2f}"
        )

        rows.append(
            {
                "customerID": f"CUST-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": 1 if is_churn and idx % 4 == 0 else 0,
                "Partner": "No" if is_churn else "Yes",
                "Dependents": "No" if is_churn else "Yes",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "Yes" if idx % 3 == 0 else "No",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "OnlineSecurity": "No" if is_churn else "Yes",
                "OnlineBackup": "No" if is_churn else "Yes",
                "DeviceProtection": "No" if is_churn else "Yes",
                "TechSupport": "No" if is_churn else "Yes",
                "StreamingTV": "Yes" if is_churn else "No",
                "StreamingMovies": "Yes" if is_churn else "No",
                "Contract": "Month-to-month" if is_churn else "Two year",
                "PaperlessBilling": "Yes" if is_churn else "No",
                "PaymentMethod": (
                    "Electronic check" if is_churn else "Credit card (automatic)"
                ),
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def high_risk_payload() -> dict[str, Any]:
    """Valid customer payload representing a typical high-risk churn profile."""
    return {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 98.5,
        "TotalCharges": 197.0,
    }


@pytest.fixture
def low_risk_payload() -> dict[str, Any]:
    """Valid customer payload representing a typical low-risk churn profile."""
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 50.0,
        "TotalCharges": 3000.0,
    }


@pytest.fixture
def trained_artifacts(
    tmp_path: Path,
    sample_raw_dataframe: pd.DataFrame,
) -> tuple[Path, Path]:
    """Train and serialize a lightweight Pipeline artifact in a temp directory."""
    cleaned = clean_data(sample_raw_dataframe, require_target=True)
    X = cleaned[list(ALL_FEATURES)]
    y = cleaned["Churn"]

    pipeline = build_model_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=RANDOM_STATE,
        )
    )
    pipeline.fit(X, y)

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(
        json.dumps({"best_model": "logistic_regression"}),
        encoding="utf-8",
    )
    return model_path, metrics_path
