"""Unit tests for data cleaning, preprocessing, and training pipelines."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import ALL_FEATURES, RANDOM_STATE
from src.data.loader import clean_data
from src.features.preprocessing import build_model_pipeline, build_preprocessor
from src.models.train import (
    CANDIDATE_MODELS,
    compute_scale_pos_weight,
    select_best_model,
    train_and_save,
)


def test_clean_data_removes_customer_id_and_maps_target(
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    cleaned = clean_data(sample_raw_dataframe, require_target=True)

    assert "customerID" not in cleaned.columns
    assert set(ALL_FEATURES).issubset(cleaned.columns)
    assert set(cleaned["Churn"].unique()) == {0, 1}
    assert pd.api.types.is_integer_dtype(cleaned["Churn"])


def test_clean_data_handles_whitespace_total_charges(
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    cleaned = clean_data(sample_raw_dataframe, require_target=True)

    assert len(cleaned) == len(sample_raw_dataframe)
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert int(cleaned["TotalCharges"].isna().sum()) == 2


def test_clean_data_raises_on_missing_required_columns(
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    broken_df = sample_raw_dataframe.drop(columns=["Contract", "MonthlyCharges"])
    with pytest.raises(ValueError, match="Missing required feature columns"):
        clean_data(broken_df, require_target=True)


def test_clean_data_raises_on_invalid_target_values(
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    invalid_df = sample_raw_dataframe.copy()
    invalid_df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Invalid values"):
        clean_data(invalid_df, require_target=True)


def test_clean_data_without_target_for_inference(
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    inference_df = sample_raw_dataframe.drop(columns=["Churn"])
    cleaned = clean_data(inference_df, require_target=False)

    assert "Churn" not in cleaned.columns
    assert "customerID" not in cleaned.columns
    assert len(cleaned) == len(inference_df)


def test_preprocessor_produces_no_nans_and_handles_unknown_categories(
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    cleaned = clean_data(sample_raw_dataframe, require_target=True)
    X_train = cleaned[list(ALL_FEATURES)].iloc[:30].copy()
    X_val = cleaned[list(ALL_FEATURES)].iloc[30:].copy()
    X_val.iloc[0, X_val.columns.get_loc("TotalCharges")] = np.nan
    X_val.iloc[1, X_val.columns.get_loc("PaymentMethod")] = "Unknown payment method"

    preprocessor = build_preprocessor()
    train_transformed = preprocessor.fit_transform(X_train)
    val_transformed = preprocessor.transform(X_val)

    assert not np.isnan(train_transformed).any()
    assert not np.isnan(val_transformed).any()
    assert train_transformed.shape[1] == val_transformed.shape[1]


def test_pipeline_serialization_roundtrip(
    tmp_path: Path,
    sample_raw_dataframe: pd.DataFrame,
) -> None:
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
    expected_proba = pipeline.predict_proba(X.iloc[:5])[:, 1]

    artifact_path = tmp_path / "pipeline.joblib"
    joblib.dump(pipeline, artifact_path)
    reloaded = joblib.load(artifact_path)
    reloaded_proba = reloaded.predict_proba(X.iloc[:5])[:, 1]

    assert np.allclose(expected_proba, reloaded_proba)
    assert ((reloaded_proba >= 0.0) & (reloaded_proba <= 1.0)).all()


def test_compute_scale_pos_weight() -> None:
    y = pd.Series([0, 0, 0, 1])
    assert compute_scale_pos_weight(y) == pytest.approx(3.0)

    with pytest.raises(ValueError, match="No positive samples"):
        compute_scale_pos_weight(pd.Series([0, 0, 0]))


def test_select_best_model_uses_roc_auc_then_f1() -> None:
    cv_results = {
        "logistic_regression": {
            "roc_auc": {"mean": 0.85, "std": 0.01},
            "f1": {"mean": 0.62, "std": 0.02},
        },
        "random_forest": {
            "roc_auc": {"mean": 0.85, "std": 0.01},
            "f1": {"mean": 0.64, "std": 0.01},
        },
        "xgboost": {
            "roc_auc": {"mean": 0.83, "std": 0.02},
            "f1": {"mean": 0.68, "std": 0.01},
        },
    }
    assert select_best_model(cv_results) == "random_forest"


def test_train_and_save_end_to_end(
    tmp_path: Path,
    sample_raw_dataframe: pd.DataFrame,
) -> None:
    csv_path = tmp_path / "telco_sample.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    sample_raw_dataframe.to_csv(csv_path, index=False)

    report = train_and_save(
        data_path=csv_path,
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert report["best_model"] in CANDIDATE_MODELS
    assert set(report["cv_results"].keys()) == set(CANDIDATE_MODELS)
    assert set(report["holdout_results"]["confusion_matrix"].keys()) == {
        "tn",
        "fp",
        "fn",
        "tp",
    }

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["best_model"] == report["best_model"]

    loaded_pipeline = joblib.load(model_path)
    cleaned = clean_data(sample_raw_dataframe, require_target=False)
    proba = loaded_pipeline.predict_proba(cleaned[list(ALL_FEATURES)].iloc[:3])[:, 1]
    assert proba.shape == (3,)
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
