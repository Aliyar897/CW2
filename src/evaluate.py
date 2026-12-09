from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .pipeline import positive_class_probabilities, split_features_target


def tune_threshold(
    probabilities: np.ndarray, target: pd.Series, positive_class: Any
) -> float:
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], probabilities)))
    scores = [
        f1_score(target == positive_class, probabilities >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    best_score = max(scores)
    return float(
        min(
            (threshold for threshold, score in zip(thresholds, scores) if score == best_score),
            key=lambda threshold: abs(threshold - 0.5),
        )
    )


def classification_metrics(
    target: pd.Series, probabilities: np.ndarray, threshold: float, positive_class: Any
) -> dict[str, float]:
    actual = target == positive_class
    predicted = probabilities >= threshold
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "average_precision": float(average_precision_score(actual, probabilities)),
    }


def numeric_drift(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]
) -> dict[str, float]:
    drift: dict[str, float] = {}
    for column in columns:
        reference_values = pd.to_numeric(reference[column], errors="coerce").dropna()
        current_values = pd.to_numeric(current[column], errors="coerce").dropna()
        if reference_values.empty or current_values.empty:
            continue
        scale = max(float(reference_values.std()), 1e-9)
        drift[column] = float(
            abs(float(current_values.mean()) - float(reference_values.mean())) / scale
        )
    return drift


def categorical_drift(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]
) -> dict[str, float]:
    drift: dict[str, float] = {}
    for column in columns:
        reference_values = reference[column].fillna("<missing>").astype(str)
        current_values = current[column].fillna("<missing>").astype(str)
        categories = set(reference_values) | set(current_values)
        reference_share = reference_values.value_counts(normalize=True)
        current_share = current_values.value_counts(normalize=True)
        drift[column] = float(
            0.5
            * sum(
                abs(
                    float(reference_share.get(category, 0.0))
                    - float(current_share.get(category, 0.0))
                )
                for category in categories
            )
        )
    return drift


def slice_metrics(
    features: pd.DataFrame,
    target: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    positive_class: Any,
    columns: list[str],
) -> dict[str, dict[str, dict[str, float]]]:
    results: dict[str, dict[str, dict[str, float]]] = {}
    for column in columns:
        if column not in features.columns:
            raise ValueError(f"Slice column {column!r} is not a feature.")
        values = features[column].fillna("<missing>").astype(str)
        column_results: dict[str, dict[str, float]] = {}
        for value in values.unique():
            mask = values == value
            if mask.sum() < 2 or target[mask].nunique() != 2:
                continue
            column_results[value] = classification_metrics(
                target[mask], probabilities[mask.to_numpy()], threshold, positive_class
            )
        results[column] = column_results
    return results


def evaluate(
    model_path: Path,
    test_path: Path,
    train_path: Path,
    target_column: str,
    threshold_data_path: Path | None,
    slice_columns: list[str],
) -> dict[str, Any]:
    model = joblib.load(model_path)
    expected_columns = list(model.feature_names_in_)
    test_frame = pd.read_parquet(test_path)
    test_features, test_target = split_features_target(test_frame, target_column)
    if set(test_features.columns) != set(expected_columns):
        raise ValueError("Test feature columns do not match the features used during training.")
    test_features = test_features[expected_columns]
    positive_class = model.classes_[1]
    threshold = 0.5

    if threshold_data_path:
        threshold_frame = pd.read_parquet(threshold_data_path)
        threshold_features, threshold_target = split_features_target(
            threshold_frame, target_column
        )
        if set(threshold_features.columns) != set(expected_columns):
            raise ValueError(
                "Threshold-data feature columns do not match the features used during training."
            )
        threshold_features = threshold_features[expected_columns]
        threshold = tune_threshold(
            positive_class_probabilities(model, threshold_features),
            threshold_target,
            positive_class,
        )

    probabilities = positive_class_probabilities(model, test_features)
    metrics = classification_metrics(test_target, probabilities, threshold, positive_class)
    train_features, _ = split_features_target(
        pd.read_parquet(train_path), target_column
    )
    if set(train_features.columns) != set(expected_columns):
        raise ValueError("Train feature columns do not match the features used during training.")
    train_features = train_features[expected_columns]
    numeric_columns = test_features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in test_features.columns if column not in numeric_columns
    ]
    return {
        "metrics": metrics,
        "numeric_drift_standardized_mean_shift": numeric_drift(
            train_features, test_features, numeric_columns
        ),
        "categorical_drift_total_variation": categorical_drift(
            train_features, test_features, categorical_columns
        ),
        "slices": slice_metrics(
            test_features,
            test_target,
            probabilities,
            threshold,
            positive_class,
            slice_columns,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained classifier.")
    parser.add_argument("--model", type=Path, default=Path("models/best_model.joblib"))
    parser.add_argument("--test", type=Path, default=Path("data/test_clean.parquet"))
    parser.add_argument("--train", type=Path, default=Path("data/train_clean.parquet"))
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--threshold-data",
        type=Path,
        help="Optional validation parquet used to tune the classification threshold.",
    )
    parser.add_argument(
        "--slice-column",
        action="append",
        default=[],
        help="Feature column to report per-value metrics for; can be repeated.",
    )
    args = parser.parse_args()
    for path in (args.model, args.test, args.train):
        if not path.is_file():
            parser.error(f"Required file not found: {path}")
    if args.threshold_data and not args.threshold_data.is_file():
        parser.error(f"Threshold data file not found: {args.threshold_data}")
    print(
        json.dumps(
            evaluate(
                args.model,
                args.test,
                args.train,
                args.target,
                args.threshold_data,
                args.slice_column,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
