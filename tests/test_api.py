"""Integration tests for the FastAPI service using TestClient."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.main import classify_risk, create_app
from src.config import PREDICTION_THRESHOLD


@pytest.mark.parametrize(
    ("probability", "expected_risk"),
    [
        (0.0, "low"),
        (0.3499, "low"),
        (0.35, "medium"),
        (0.6499, "medium"),
        (0.65, "high"),
        (1.0, "high"),
    ],
)
def test_classify_risk_boundaries(probability: float, expected_risk: str) -> None:
    assert classify_risk(probability) == expected_risk


def test_health_ok_when_model_loaded(trained_artifacts: tuple[Path, Path]) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_name": "logistic_regression",
    }


def test_predict_valid_payloads_return_expected_contract(
    trained_artifacts: tuple[Path, Path],
    high_risk_payload: dict[str, Any],
    low_risk_payload: dict[str, Any],
) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)

    with TestClient(app) as client:
        high_res = client.post("/predict", json=high_risk_payload)
        low_res = client.post("/predict", json=low_risk_payload)

    assert high_res.status_code == 200
    assert low_res.status_code == 200

    high_body = high_res.json()
    low_body = low_res.json()

    for body in (high_body, low_body):
        assert set(body.keys()) == {
            "churn_prediction",
            "churn_probability",
            "risk_level",
        }
        assert isinstance(body["churn_prediction"], bool)
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["risk_level"] == classify_risk(body["churn_probability"])
        assert body["churn_prediction"] is (
            body["churn_probability"] >= PREDICTION_THRESHOLD
        )

    assert high_body["churn_probability"] > low_body["churn_probability"]


def test_predict_accepts_null_total_charges_for_new_customer(
    trained_artifacts: tuple[Path, Path],
    high_risk_payload: dict[str, Any],
) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)
    new_customer = {**high_risk_payload, "tenure": 0, "TotalCharges": None}

    with TestClient(app) as client:
        response = client.post("/predict", json=new_customer)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0


def test_predict_rejects_invalid_category_with_422(
    trained_artifacts: tuple[Path, Path],
    high_risk_payload: dict[str, Any],
) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)
    invalid_payload = {**high_risk_payload, "Contract": "Weekly"}

    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_rejects_negative_numeric_with_422(
    trained_artifacts: tuple[Path, Path],
    high_risk_payload: dict[str, Any],
) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)
    invalid_payload = {**high_risk_payload, "tenure": -3}

    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_predict_rejects_extra_fields_with_422(
    trained_artifacts: tuple[Path, Path],
    high_risk_payload: dict[str, Any],
) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)
    invalid_payload = {**high_risk_payload, "unexpected_field": "abc"}

    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422


def test_degraded_mode_when_model_missing(
    tmp_path: Path,
    high_risk_payload: dict[str, Any],
) -> None:
    app = create_app(
        model_path=tmp_path / "missing_model.joblib",
        metrics_path=tmp_path / "missing_metrics.json",
    )

    with TestClient(app) as client:
        health_res = client.get("/health")
        predict_res = client.post("/predict", json=high_risk_payload)

    assert health_res.status_code == 200
    assert health_res.json() == {
        "status": "degraded",
        "model_loaded": False,
        "model_name": None,
    }
    assert predict_res.status_code == 503


def test_predict_internal_error_returns_500_without_leaking_details(
    trained_artifacts: tuple[Path, Path],
    high_risk_payload: dict[str, Any],
) -> None:
    model_path, metrics_path = trained_artifacts
    app = create_app(model_path=model_path, metrics_path=metrics_path)

    class BrokenModel:
        def predict_proba(self, _df: Any) -> Any:
            raise RuntimeError("sensitive_internal_error")

    with TestClient(app) as client:
        app.state.model = BrokenModel()
        response = client.post("/predict", json=high_risk_payload)

    assert response.status_code == 500
    assert "sensitive_internal_error" not in response.json()["detail"]
