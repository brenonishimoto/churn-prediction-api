"""Model training, stratified cross-validation, and best-pipeline serialization."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTION_THRESHOLD,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
    configure_logging,
)
from src.data.loader import load_and_clean_data
from src.features.preprocessing import build_model_pipeline

logger = logging.getLogger(__name__)

CANDIDATE_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)


def compute_scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    """Compute the negative-to-positive class ratio for XGBoost balancing."""
    y_arr = np.asarray(y)
    positive_count = int((y_arr == 1).sum())
    negative_count = int((y_arr == 0).sum())
    if positive_count == 0:
        raise ValueError("No positive samples available to compute scale_pos_weight.")
    return float(negative_count / positive_count)


def build_estimator(
    model_name: str,
    *,
    scale_pos_weight: float | None = None,
    random_state: int = RANDOM_STATE,
) -> BaseEstimator:
    """Instantiate a classifier configured with class-imbalance handling."""
    if model_name == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "xgboost":
        spw = scale_pos_weight if scale_pos_weight is not None else 1.0
        return XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )

    raise ValueError(f"Unsupported model: '{model_name}'.")


def _summarize_metric(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values, ddof=1)), 4),
    }


def evaluate_model_cv(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluate a candidate model with Stratified K-Fold without data leakage.

    Both preprocessing statistics and XGBoost ``scale_pos_weight`` are computed
    strictly on each fold's training split.
    """
    roc_auc_scores: list[float] = []
    f1_scores: list[float] = []
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    fit_times: list[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train), start=1
    ):
        X_fold_tr = X_train.iloc[train_idx]
        y_fold_tr = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]

        fold_spw = (
            compute_scale_pos_weight(y_fold_tr) if model_name == "xgboost" else None
        )
        estimator = build_estimator(
            model_name,
            scale_pos_weight=fold_spw,
            random_state=random_state,
        )
        pipeline = build_model_pipeline(estimator)

        start = perf_counter()
        pipeline.fit(X_fold_tr, y_fold_tr)
        fit_times.append(perf_counter() - start)

        y_val_proba = pipeline.predict_proba(X_fold_val)[:, 1]
        y_val_pred = (y_val_proba >= PREDICTION_THRESHOLD).astype(int)

        roc_auc_scores.append(float(roc_auc_score(y_fold_val, y_val_proba)))
        f1_scores.append(float(f1_score(y_fold_val, y_val_pred, zero_division=0)))
        precision_scores.append(
            float(precision_score(y_fold_val, y_val_pred, zero_division=0))
        )
        recall_scores.append(
            float(recall_score(y_fold_val, y_val_pred, zero_division=0))
        )

        logger.debug(
            "[%s | fold %d/%d] roc_auc=%.4f f1=%.4f precision=%.4f recall=%.4f",
            model_name,
            fold_idx,
            cv.get_n_splits(),
            roc_auc_scores[-1],
            f1_scores[-1],
            precision_scores[-1],
            recall_scores[-1],
        )

    summary = {
        "roc_auc": _summarize_metric(roc_auc_scores),
        "f1": _summarize_metric(f1_scores),
        "precision": _summarize_metric(precision_scores),
        "recall": _summarize_metric(recall_scores),
        "fit_time_seconds": _summarize_metric(fit_times),
    }

    logger.info(
        "CV %d-fold [%s] | AUC-ROC: %.4f ± %.4f | F1: %.4f ± %.4f | "
        "Precision: %.4f ± %.4f | Recall: %.4f ± %.4f",
        cv.get_n_splits(),
        model_name,
        summary["roc_auc"]["mean"],
        summary["roc_auc"]["std"],
        summary["f1"]["mean"],
        summary["f1"]["std"],
        summary["precision"]["mean"],
        summary["precision"]["std"],
        summary["recall"]["mean"],
        summary["recall"]["std"],
    )
    return summary


def select_best_model(cv_results: dict[str, dict[str, Any]]) -> str:
    """Select the best model by mean ROC-AUC, using mean F1-score as tie-breaker."""
    return max(
        cv_results,
        key=lambda name: (
            cv_results[name]["roc_auc"]["mean"],
            cv_results[name]["f1"]["mean"],
        ),
    )


def evaluate_holdout(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluate the selected model on the untouched holdout test set."""
    train_spw = compute_scale_pos_weight(y_train) if model_name == "xgboost" else None
    estimator = build_estimator(
        model_name,
        scale_pos_weight=train_spw,
        random_state=random_state,
    )
    pipeline = build_model_pipeline(estimator)
    pipeline.fit(X_train, y_train)

    y_test_proba = pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= PREDICTION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()

    holdout_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_test_proba)), 4),
        "f1": round(float(f1_score(y_test, y_test_pred, zero_division=0)), 4),
        "precision": round(
            float(precision_score(y_test, y_test_pred, zero_division=0)), 4
        ),
        "recall": round(float(recall_score(y_test, y_test_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

    logger.info(
        "Holdout [%s] | AUC-ROC: %.4f | F1: %.4f | Precision: %.4f | Recall: %.4f | "
        "CM(tn=%d, fp=%d, fn=%d, tp=%d)",
        model_name,
        holdout_metrics["roc_auc"],
        holdout_metrics["f1"],
        holdout_metrics["precision"],
        holdout_metrics["recall"],
        tn,
        fp,
        fn,
        tp,
    )
    return holdout_metrics


def train_and_save(
    data_path: Path = RAW_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Run the end-to-end training, comparison, holdout evaluation, and export flow."""
    X, y = load_and_clean_data(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    logger.info(
        "Stratified split completed: train=%d samples, holdout=%d samples.",
        len(y_train),
        len(y_test),
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    cv_results: dict[str, dict[str, Any]] = {}
    for model_name in CANDIDATE_MODELS:
        cv_results[model_name] = evaluate_model_cv(
            model_name,
            X_train,
            y_train,
            cv,
            random_state=RANDOM_STATE,
        )

    best_model_name = select_best_model(cv_results)
    logger.info(
        "Selected best model (criterion: mean ROC-AUC, tie-breaker F1): '%s'.",
        best_model_name,
    )

    holdout_metrics = evaluate_holdout(
        best_model_name,
        X_train,
        y_train,
        X_test,
        y_test,
        random_state=RANDOM_STATE,
    )

    # Refit the winning Pipeline on 100% of the data to maximize production signal
    full_spw = compute_scale_pos_weight(y) if best_model_name == "xgboost" else None
    final_estimator = build_estimator(
        best_model_name,
        scale_pos_weight=full_spw,
        random_state=RANDOM_STATE,
    )
    final_pipeline = build_model_pipeline(final_estimator)
    final_pipeline.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_pipeline, model_path)
    logger.info("Saved full Pipeline artifact to '%s'.", model_path)

    report: dict[str, Any] = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "total_samples": int(len(y)),
            "train_samples": int(len(y_train)),
            "holdout_samples": int(len(y_test)),
            "positive_rate": round(float(y.mean()), 4),
            "num_features": int(X.shape[1]),
        },
        "validation": {
            "strategy": "StratifiedKFold",
            "n_splits": CV_FOLDS,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "prediction_threshold": PREDICTION_THRESHOLD,
            "selection_metric": "roc_auc",
            "tie_breaker_metric": "f1",
        },
        "best_model": best_model_name,
        "cv_results": cv_results,
        "holdout_results": {
            "model": best_model_name,
            **holdout_metrics,
        },
    }

    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Saved evaluation metrics to '%s'.", metrics_path)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train, compare, and serialize the best customer churn pipeline."
        )
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=RAW_DATA_PATH,
        help="Path to the raw Telco Customer Churn CSV file.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="Output path for the serialized Pipeline artifact (.joblib).",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=METRICS_PATH,
        help="Output path for the evaluation metrics report (.json).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for model training."""
    configure_logging()
    args = _parse_args()
    train_and_save(
        data_path=args.data_path,
        model_path=args.model_path,
        metrics_path=args.metrics_path,
    )


if __name__ == "__main__":
    main()
