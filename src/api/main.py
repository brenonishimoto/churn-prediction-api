"""FastAPI application for real-time customer churn inference."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status

from src.api.schemas import (
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
    RiskLevel,
)
from src.config import (
    ALL_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTION_THRESHOLD,
    RISK_HIGH_THRESHOLD,
    RISK_LOW_THRESHOLD,
    configure_logging,
)

logger = logging.getLogger(__name__)


def classify_risk(probability: float) -> RiskLevel:
    """Map a churn probability score to an operational risk tier."""
    if probability < RISK_LOW_THRESHOLD:
        return "low"
    if probability < RISK_HIGH_THRESHOLD:
        return "medium"
    return "high"


def _load_model_name(metrics_path: Path, model: Any) -> str | None:
    """Read the model name from metrics.json or fall back to the Pipeline step."""
    if metrics_path.exists():
        try:
            metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
            best_model = metrics_data.get("best_model")
            if isinstance(best_model, str) and best_model:
                return best_model
        except (OSError, json.JSONDecodeError):
            logger.warning(
                "Could not read model metadata from '%s'.", metrics_path
            )

    if model is not None and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier")
        if classifier is not None:
            return type(classifier).__name__

    return None


def create_app(
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> FastAPI:
    """Create the FastAPI app with one-time artifact loading during lifespan."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        application.state.model = None
        application.state.model_name = None

        if model_path.exists():
            try:
                loaded_model = joblib.load(model_path)
                application.state.model = loaded_model
                application.state.model_name = _load_model_name(
                    metrics_path, loaded_model
                )
                logger.info(
                    "Successfully loaded model '%s' from '%s'.",
                    application.state.model_name or "unknown",
                    model_path,
                )
            except Exception:
                logger.exception(
                    "Failed to load model artifact from '%s'.", model_path
                )
        else:
            logger.warning(
                "Model artifact not found at '%s'. "
                "Starting API in degraded mode.",
                model_path,
            )

        yield

        application.state.model = None
        application.state.model_name = None
        logger.info("Shut down churn-prediction-api cleanly.")

    application = FastAPI(
        title="Churn Prediction API",
        description=(
            "Production-ready REST API for telecom customer churn prediction "
            "powered by a full scikit-learn Pipeline."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get(
        "/health",
        response_model=HealthResponse,
        summary="Check service health and model availability",
        tags=["Observability"],
    )
    def health(request: Request) -> HealthResponse:
        model_loaded = getattr(request.app.state, "model", None) is not None
        model_name = getattr(request.app.state, "model_name", None)
        return HealthResponse(
            status="ok" if model_loaded else "degraded",
            model_loaded=model_loaded,
            model_name=model_name,
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        summary="Predict customer churn probability and risk tier",
        tags=["Inference"],
    )
    def predict(
        payload: CustomerFeatures,
        request: Request,
    ) -> PredictionResponse:
        model = getattr(request.app.state, "model", None)
        if model is None:
            logger.error("Rejected /predict request: model is not loaded.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Model unavailable. Run 'python -m src.models.train' "
                    "to generate the model artifact before requesting predictions."
                ),
            )

        try:
            input_df = pd.DataFrame(
                [payload.model_dump()],
                columns=list(ALL_FEATURES),
            )
            probability = float(model.predict_proba(input_df)[0, 1])
            prediction = bool(probability >= PREDICTION_THRESHOLD)
            risk_level = classify_risk(probability)
        except Exception as exc:
            logger.exception("Unexpected error during churn inference.")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal error while processing the prediction.",
            ) from exc

        logger.info(
            "Prediction completed | probability=%.4f | prediction=%s | risk_level=%s",
            probability,
            prediction,
            risk_level,
        )
        return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=round(probability, 4),
            risk_level=risk_level,
        )

    return application


app = create_app()
