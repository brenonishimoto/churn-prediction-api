"""Configurações centrais, caminhos e schema de features do projeto."""

from __future__ import annotations

import logging
from pathlib import Path

# Diretórios e artefatos
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "telco_churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Reprodutibilidade e validação
RANDOM_STATE = 42
CV_FOLDS = 5
TEST_SIZE = 0.2

# Definição de schema do dataset Telco Customer Churn
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

BINARY_NUMERIC_FEATURES: tuple[str, ...] = ("SeniorCitizen",)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

ALL_FEATURES: tuple[str, ...] = (
    NUMERIC_FEATURES + BINARY_NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

# Threshold binário e faixas de risco usadas no treino e na camada de inferência
PREDICTION_THRESHOLD = 0.5
RISK_LOW_THRESHOLD = 0.35
RISK_HIGH_THRESHOLD = 0.65


def configure_logging(level: int = logging.INFO) -> None:
    """Configura o logging padrão do projeto sem duplicar handlers."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(level)
        return

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
