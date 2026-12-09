from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .pipeline import (
    MODEL_NAMES,
    build_model,
    make_validation_split,
    positive_class_probabilities,
    split_features_target,
)


def _metrics(model: Any, features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    probabilities = positive_class_probabilities(model, features)
    predictions = probabilities >= 0.5
    return {
        "accuracy_at_0_5": float(accuracy_score(target, predictions)),
        "precision_at_0_5": float(
            precision_score(target, predictions, zero_division=0)
        ),
        "recall_at_0_5": float(recall_score(target, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "average_precision": float(average_precision_score(target, probabilities)),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def passes_regression_gate(
    metrics: dict[str, float],
    minimum_roc_auc: float,
    minimum_average_precision: float,
) -> bool:
    return (
        metrics["roc_auc"] >= minimum_roc_auc
        and metrics["average_precision"] >= minimum_average_precision
    )


def select_best_candidate(
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    passing = [candidate for candidate in candidates if candidate["gate_passed"]]
    if not passing:
        return None
    return max(
        passing,
        key=lambda candidate: (
            candidate["metrics"]["average_precision"],
            candidate["metrics"]["roc_auc"],
            candidate["metrics"]["f1_at_0_5"],
        ),
    )


def train(
    train_path: Path,
    target_column: str,
    iterations: int,
    experiment_name: str,
    registered_model_name: str,
    output_dir: Path,
    minimum_roc_auc: float = 0.80,
) -> dict[str, Any]:
    if iterations < 1:
        raise ValueError("Iterations must be at least 1.")
    if not 0.5 <= minimum_roc_auc <= 1:
        raise ValueError("Minimum ROC-AUC must be between 0.5 and 1.")

    frame = pd.read_parquet(train_path)
    features, target = split_features_target(frame, target_column)
    X_fit, X_validation, y_fit, y_validation = make_validation_split(
        features, target
    )
    train_hash = _sha256(train_path)
    minimum_average_precision = float(y_validation.mean())

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    candidates: list[dict[str, Any]] = []
    for iteration in range(iterations):
        for model_name in MODEL_NAMES:
            model = build_model(model_name, features, random_state=42 + iteration)
            model.fit(X_fit, y_fit)
            metrics = _metrics(model, X_validation, y_validation)
            gate_passed = passes_regression_gate(
                metrics, minimum_roc_auc, minimum_average_precision
            )
            with mlflow.start_run(
                run_name=f"{model_name}-{iteration + 1}"
            ) as run:
                mlflow.log_params(
                    {
                        "model": model_name,
                        "iteration": iteration + 1,
                        "target_column": target_column,
                        "validation_strategy": "stratified_random_80_20",
                        "training_rows": len(X_fit),
                        "validation_rows": len(X_validation),
                        "feature_count": features.shape[1],
                        "training_data_sha256": train_hash,
                        "random_state": 42 + iteration,
                        "minimum_validation_roc_auc": minimum_roc_auc,
                        "minimum_average_precision": minimum_average_precision,
                    }
                )
                mlflow.log_metrics(
                    {
                        **metrics,
                        "regression_gate_passed": float(gate_passed),
                    }
                )
                mlflow.sklearn.log_model(
                    model,
                    artifact_path="model",
                    serialization_format="cloudpickle",
                )

            candidate = {
                "model_name": model_name,
                "random_state": 42 + iteration,
                "metrics": metrics,
                "run_id": run.info.run_id,
                "gate_passed": gate_passed,
            }
            candidates.append(candidate)

    best = select_best_candidate(candidates)
    if best is None:
        if not candidates:
            raise RuntimeError("Training completed without a candidate model.")
        best_overall = max(
            candidates,
            key=lambda candidate: (
                candidate["metrics"]["average_precision"],
                candidate["metrics"]["roc_auc"],
                candidate["metrics"]["f1_at_0_5"],
            ),
        )
        raise RuntimeError(
            "Best validation candidate failed the regression gate: "
            f"ROC-AUC {best_overall['metrics']['roc_auc']:.4f} "
            f"(minimum {minimum_roc_auc:.4f}); "
            f"average precision {best_overall['metrics']['average_precision']:.4f} "
            f"(minimum {minimum_average_precision:.4f}, validation prevalence)."
        )

    final_model = build_model(
        best["model_name"], features, random_state=best["random_state"]
    )
    final_model.fit(features, target)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "best_model.joblib"
    metadata_path = output_dir / "metadata.json"
    joblib.dump(final_model, model_path)
    metadata = {
        "target_column": target_column,
        "threshold": 0.5,
        "model_name": best["model_name"],
        "validation_strategy": "stratified_random_80_20",
        "validation_metrics": best["metrics"],
        "minimum_validation_roc_auc": minimum_roc_auc,
        "minimum_validation_average_precision": minimum_average_precision,
        "training_data_sha256": train_hash,
        "feature_columns": features.columns.tolist(),
        "positive_class": 1,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=f"final-{best['model_name']}") as run:
        mlflow.log_params(
            {
                "model": best["model_name"],
                "target_column": target_column,
                "training_rows": len(features),
                "selected_random_state": best["random_state"],
                "validation_strategy": "stratified_random_80_20",
                "training_data_sha256": train_hash,
            }
        )
        mlflow.log_metrics(
            {f"validation_{key}": value for key, value in best["metrics"].items()}
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metadata_path))
        model_info = mlflow.sklearn.log_model(
            final_model,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

    registered = mlflow.register_model(model_info.model_uri, registered_model_name)
    return {
        "model_path": str(model_path),
        "registered_model_name": registered_model_name,
        "registered_model_version": registered.version,
        "best_model": best["model_name"],
        "validation_metrics": best["metrics"],
        "minimum_validation_roc_auc": minimum_roc_auc,
        "minimum_validation_average_precision": minimum_average_precision,
        "validation_strategy": "stratified_random_80_20",
        "training_data_sha256": train_hash,
        "run_id": run.info.run_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register binary classifiers.")
    parser.add_argument("--train", type=Path, default=Path("data/train_clean.parquet"))
    parser.add_argument("--target", default=os.environ.get("TARGET_COLUMN", "failed_build"))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--experiment", default="cw2-classification")
    parser.add_argument("--registered-model-name", default="cw2-classifier")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--minimum-roc-auc", type=float, default=0.80)
    args = parser.parse_args()

    if not args.train.is_file():
        parser.error(f"Training parquet file not found: {args.train}")
    result = train(
        args.train,
        args.target,
        args.iterations,
        args.experiment,
        args.registered_model_name,
        args.output_dir,
        minimum_roc_auc=args.minimum_roc_auc,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
