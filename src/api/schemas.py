"""Pydantic v2 schemas for API request validation and response contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]
RiskLevel = Literal["low", "medium", "high"]


class CustomerFeatures(BaseModel):
    """Input payload representing a customer in the raw Telco dataset schema."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 3,
                "PhoneService": "Yes",
                "MultipleLines": "No",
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
                "MonthlyCharges": 95.5,
                "TotalCharges": 286.5,
            }
        },
    )

    gender: Literal["Female", "Male"] = Field(
        ..., description="Customer gender."
    )
    SeniorCitizen: Literal[0, 1] = Field(
        ..., description="Whether the customer is a senior citizen (0 = No, 1 = Yes)."
    )
    Partner: YesNo = Field(..., description="Whether the customer has a partner.")
    Dependents: YesNo = Field(..., description="Whether the customer has dependents.")
    tenure: int = Field(
        ..., ge=0, description="Number of months the customer has stayed."
    )
    PhoneService: YesNo = Field(
        ..., description="Whether the customer has phone service."
    )
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(
        ..., description="Whether the customer has multiple phone lines."
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Customer internet service provider type."
    )
    OnlineSecurity: InternetAddon = Field(
        ..., description="Whether the customer has online security add-on."
    )
    OnlineBackup: InternetAddon = Field(
        ..., description="Whether the customer has online backup add-on."
    )
    DeviceProtection: InternetAddon = Field(
        ..., description="Whether the customer has device protection add-on."
    )
    TechSupport: InternetAddon = Field(
        ..., description="Whether the customer has technical support add-on."
    )
    StreamingTV: InternetAddon = Field(
        ..., description="Whether the customer has streaming TV add-on."
    )
    StreamingMovies: InternetAddon = Field(
        ..., description="Whether the customer has streaming movies add-on."
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="Customer contract term."
    )
    PaperlessBilling: YesNo = Field(
        ..., description="Whether the customer uses paperless billing."
    )
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ] = Field(..., description="Customer payment method.")
    MonthlyCharges: float = Field(
        ..., ge=0.0, description="Amount charged to the customer monthly."
    )
    TotalCharges: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Total amount charged to the customer so far (may be omitted for "
            "brand-new customers with tenure == 0)."
        ),
    )


class PredictionResponse(BaseModel):
    """Standardized response payload for churn predictions."""

    churn_prediction: bool = Field(
        ..., description="Binary churn prediction using the configured threshold."
    )
    churn_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Estimated churn probability (0 to 1)."
    )
    risk_level: RiskLevel = Field(
        ..., description="Operational risk tier (low, medium, or high)."
    )


class HealthResponse(BaseModel):
    """Response payload for the service health check endpoint."""

    status: Literal["ok", "degraded"] = Field(
        ..., description="Operational service status."
    )
    model_loaded: bool = Field(
        ..., description="Whether the serialized Pipeline is loaded in memory."
    )
    model_name: str | None = Field(
        default=None, description="Identifier of the loaded model."
    )
