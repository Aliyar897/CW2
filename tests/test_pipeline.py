from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import f1_score, roc_auc_score

from src.app import app
from src.evaluate import categorical_drift
from src.monitor import build_drift_report, should_retrain
from src.pipeline import (
    MODEL_NAMES,
    build_model,
    make_validation_split,
    split_features_target,
    validate_frame,
)
from src.train import passes_regression_gate, select_best_candidate


EXPECTED_FEATURES = {
    "num_commits",
    "num_committers",
    "num_jobs",
    "hours_since_prev",
    "fail_streak",
    "fail_rate_5",
    "is_pr",
    "is_master",
    "first_build",
    "prev_failed",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "lang_java",
    "lang_ruby",
}


def test_target_is_separated_from_model_features() -> None:
    frame = pd.DataFrame(
        {"signal": [0.0, 1.0, 0.0, 1.0], "label": [0, 1, 0, 1]}
    )
    features, target = split_features_target(frame, "label")
    assert features.columns.tolist() == ["signal"]
    assert target.name == "label"


def test_validation_rejects_bad_target_and_unprocessed_features() -> None:
    with pytest.raises(ValueError, match="encoded as 0 and 1"):
        validate_frame(pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0, 1, 2]}), "y")
    with pytest.raises(ValueError, match="missing values"):
        validate_frame(pd.DataFrame({"x": [1.0, None, 3.0], "y": [0, 1, 0]}), "y")
    with pytest.raises(ValueError, match="must be numeric"):
        validate_frame(pd.DataFrame({"x": ["a", "b"], "y": [0, 1]}), "y")
    with pytest.raises(ValueError, match="finite"):
        validate_frame(pd.DataFrame({"x": [np.inf, 0.0], "y": [0, 1]}), "y")


def test_validation_split_is_reproducible_and_stratified() -> None:
    features = pd.DataFrame({"signal": range(100)})
    target = pd.Series([0] * 70 + [1] * 30)
    first = make_validation_split(features, target)
    second = make_validation_split(features, target)
    assert first[1].index.tolist() == second[1].index.tolist()
    assert abs(float(first[3].mean()) - float(target.mean())) < 0.02


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_candidate_models_train_on_preprocessed_numeric_features(
    model_name: str,
) -> None:
    features = pd.DataFrame(
        {
            "signal": np.linspace(-2, 2, 100),
            "flag": [0, 1] * 50,
        }
    )
    target = pd.Series([0] * 50 + [1] * 50)
    X_fit, X_validation, y_fit, y_validation = make_validation_split(
        features, target
    )
    model = build_model(model_name, X_fit, random_state=7)
    assert list(model.named_steps) == ["classifier"]
    model.fit(X_fit, y_fit)
    probabilities = model.predict_proba(X_validation)[:, 1]
    assert probabilities.shape == (len(y_validation),)
    assert np.isfinite(probabilities).all()
    assert roc_auc_score(y_validation, probabilities) >= 0.8
    assert f1_score(y_validation, probabilities >= 0.5) >= 0.8


def test_regression_gate_rejects_metrics_below_floor() -> None:
    assert passes_regression_gate(
        {"roc_auc": 0.81, "average_precision": 0.31},
        minimum_roc_auc=0.80,
        minimum_average_precision=0.30,
    )
    assert not passes_regression_gate(
        {"roc_auc": 0.79, "average_precision": 0.40},
        minimum_roc_auc=0.80,
        minimum_average_precision=0.30,
    )
    assert not passes_regression_gate(
        {"roc_auc": 0.90, "average_precision": 0.29},
        minimum_roc_auc=0.80,
        minimum_average_precision=0.30,
    )


def test_candidate_selection_prefers_best_candidate_that_passes_gate() -> None:
    candidates = [
        {
            "gate_passed": False,
            "metrics": {
                "average_precision": 0.9,
                "roc_auc": 0.79,
                "f1_at_0_5": 0.8,
            },
        },
        {
            "gate_passed": True,
            "metrics": {
                "average_precision": 0.8,
                "roc_auc": 0.85,
                "f1_at_0_5": 0.7,
            },
        },
    ]
    assert select_best_candidate(candidates) is candidates[1]
    assert select_best_candidate([candidates[0]]) is None


def test_inference_serializes_negative_numpy_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = pd.DataFrame({"signal": [0.0, 1.0, 2.0, 3.0]})
    target = pd.Series([0, 0, 1, 1])
    model = build_model("logistic_regression", features, random_state=4).fit(
        features, target
    )
    metadata = {
        "feature_columns": ["signal"],
        "positive_class": 1,
        "threshold": 1.0,
    }
    monkeypatch.setattr("src.app._load_model", lambda: (model, metadata))
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    response = client.post("/predict", json={"records": [{"signal": 0.0}]})

    assert response.status_code == 200
    assert response.json()["predictions"] == [0]


def test_health_reports_missing_model_as_unready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_model() -> tuple[object, dict[str, object]]:
        raise FileNotFoundError("model files missing")

    monkeypatch.setattr("src.app._load_model", missing_model)
    response = TestClient(app).get("/health")
    assert response.status_code == 503


def test_categorical_drift_detects_distribution_change() -> None:
    reference = pd.DataFrame({"group": ["a", "a", "b", "b"]})
    current = pd.DataFrame({"group": ["a", "a", "a", "a"]})
    assert categorical_drift(reference, current, ["group"])["group"] == 0.5


def test_real_parquet_schema_target_and_leakage_contract() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    train_path = data_dir / "train_clean.parquet"
    test_path = data_dir / "test_clean.parquet"
    if not train_path.is_file() or not test_path.is_file():
        pytest.skip("CW1 parquet datasets have not been added.")

    target_column = os.environ.get("TARGET_COLUMN", "failed_build")
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    train_features, train_target = split_features_target(train, target_column)
    test_features, test_target = split_features_target(test, target_column)

    assert set(train_features.columns) == EXPECTED_FEATURES
    assert set(test_features.columns) == EXPECTED_FEATURES
    assert target_column not in train_features.columns
    assert train_features.select_dtypes(exclude=["number", "bool"]).empty
    assert test_features.select_dtypes(exclude=["number", "bool"]).empty
    assert not train_features.isna().any().any()
    assert not test_features.isna().any().any()
    assert set(train_target.unique()) == {0, 1}
    assert set(test_target.unique()) == {0, 1}


def test_drift_report_and_retraining_trigger() -> None:
    reference = pd.DataFrame(
        {
            "signal": [0.0, 0.0, 1.0, 1.0],
            "lang_java": [0, 1, 0, 1],
            "group": ["a", "a", "b", "b"],
            "failed_build": [0, 0, 1, 1],
        }
    )
    current = pd.DataFrame(
        {
            "signal": [5.0, 5.0, 6.0, 6.0],
            "lang_java": [1, 1, 1, 1],
            "group": ["a", "a", "a", "a"],
            "failed_build": [1, 1, 1, 1],
        }
    )

    report = build_drift_report(
        reference,
        current,
        target_column="failed_build",
        numeric_threshold=0.5,
        categorical_threshold=0.2,
        target_prevalence_threshold=0.1,
    )

    assert (
        report["numeric_drift_standardized_mean_shift"]["signal"] > 0.5
    )
    assert report["categorical_drift_total_variation"]["group"] == 0.5
    assert report["target_prevalence_shift"] == 0.5
    assert report["drift_detected"] is True
    assert should_retrain(report) is True


def test_drift_report_is_not_triggered_at_reference_distribution() -> None:
    reference = pd.DataFrame(
        {"signal": [0.0, 1.0, 2.0, 3.0], "failed_build": [0, 0, 1, 1]}
    )
    current = reference.copy()
    report = build_drift_report(
        reference,
        current,
        target_column="failed_build",
        numeric_threshold=0.5,
        categorical_threshold=0.2,
        target_prevalence_threshold=0.1,
    )
    assert report["drift_detected"] is False
    assert should_retrain(report) is False
