from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate import categorical_drift, numeric_drift
from .pipeline import positive_class_probabilities, split_features_target


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target_column: str,
    numeric_threshold: float,
    categorical_threshold: float,
    target_prevalence_threshold: float,
    model_path: Path | None = None,
) -> dict[str, Any]:
    if target_column not in reference.columns or target_column not in current.columns:
        raise ValueError(f"Target column {target_column!r} must exist in both datasets.")

    reference_features = reference.drop(columns=[target_column])
    current_features = current.drop(columns=[target_column])
    missing = set(reference_features.columns) - set(current_features.columns)
    extra = set(current_features.columns) - set(reference_features.columns)
    if missing or extra:
        raise ValueError(
            f"Feature columns differ: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    current_features = current_features[reference_features.columns]

    numeric_columns = reference_features.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column for column in reference_features.columns if column not in numeric_columns
    ]
    numeric = numeric_drift(reference_features, current_features, numeric_columns)
    categorical = categorical_drift(
        reference_features, current_features, categorical_columns
    )

    reference_prevalence = float(reference[target_column].mean())
    current_prevalence = float(current[target_column].mean())
    prevalence_shift = abs(current_prevalence - reference_prevalence)

    numeric_columns_drifted = sorted(
        column
        for column, shift in numeric.items()
        if shift >= numeric_threshold
    )
    categorical_columns_drifted = sorted(
        column
        for column, shift in categorical.items()
        if shift >= categorical_threshold
    )

    performance: dict[str, float] | None = None
    if model_path is not None:
        model = joblib.load(model_path)
        expected_columns = list(model.feature_names_in_)
        if set(current_features.columns) != set(expected_columns):
            raise ValueError(
                "Monitoring data feature columns do not match the deployed model."
            )
        ordered_features = current_features[expected_columns]
        probabilities = positive_class_probabilities(model, ordered_features)
        actual = current[target_column].to_numpy()
        performance = {
            "roc_auc": float(roc_auc_score(actual, probabilities)),
            "average_precision": float(
                average_precision_score(actual, probabilities)
            ),
        }

    drift_detected = bool(
        numeric_columns_drifted
        or categorical_columns_drifted
        or prevalence_shift >= target_prevalence_threshold
    )

    return {
        "numeric_drift_standardized_mean_shift": numeric,
        "categorical_drift_total_variation": categorical,
        "target_prevalence": {
            "reference": reference_prevalence,
            "current": current_prevalence,
            "absolute_shift": prevalence_shift,
        },
        "numeric_columns_drifted": numeric_columns_drifted,
        "categorical_columns_drifted": categorical_columns_drifted,
        "target_prevalence_shift": prevalence_shift,
        "performance_on_current_labels": performance,
        "drift_detected": drift_detected,
        "thresholds": {
            "numeric_standardized_mean_shift": numeric_threshold,
            "categorical_total_variation": categorical_threshold,
            "target_prevalence_absolute_shift": target_prevalence_threshold,
        },
    }


def should_retrain(report: dict[str, Any]) -> bool:
    return bool(report["drift_detected"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect data or target drift and decide whether retraining is needed."
    )
    parser.add_argument("--reference", type=Path, default=Path("data/train_clean.parquet"))
    parser.add_argument("--current", type=Path, default=Path("data/test_clean.parquet"))
    parser.add_argument("--target", default="failed_build")
    parser.add_argument("--model", type=Path, default=Path("models/best_model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("monitoring/drift_report.json"))
    parser.add_argument("--numeric-threshold", type=float, default=0.5)
    parser.add_argument("--categorical-threshold", type=float, default=0.2)
    parser.add_argument("--target-prevalence-threshold", type=float, default=0.1)
    args = parser.parse_args()

    if not args.reference.is_file():
        parser.error(f"Reference file not found: {args.reference}")
    if not args.current.is_file():
        parser.error(f"Current file not found: {args.current}")

    model_path = args.model if args.model.is_file() else None
    reference = pd.read_parquet(args.reference)
    current = pd.read_parquet(args.current)
    split_features_target(reference, args.target)
    split_features_target(current, args.target)
    report = build_drift_report(
        reference,
        current,
        args.target,
        args.numeric_threshold,
        args.categorical_threshold,
        args.target_prevalence_threshold,
        model_path=model_path,
    )
    report["retrain_recommended"] = should_retrain(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["retrain_recommended"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
