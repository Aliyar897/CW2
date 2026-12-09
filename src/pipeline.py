from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


MODEL_NAMES = ("logistic_regression", "hist_gradient_boosting")


def validate_frame(frame: pd.DataFrame, target_column: str) -> None:
    if frame.empty:
        raise ValueError("Dataset must contain at least one row.")
    if frame.columns.duplicated().any():
        raise ValueError("Dataset contains duplicate column names.")
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing.")
    target = frame[target_column]
    if target.isna().any():
        raise ValueError(f"Target column {target_column!r} contains missing values.")
    if set(target.unique()) != {0, 1}:
        raise ValueError("This pipeline requires a binary target encoded as 0 and 1.")

    features = frame.drop(columns=[target_column])
    if features.empty:
        raise ValueError("Dataset must contain at least one feature.")
    non_numeric = features.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Features must be numeric and preprocessed: {non_numeric}")
    if features.isna().any().any():
        raise ValueError("Preprocessed features must not contain missing values.")
    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError("Preprocessed features must contain only finite values.")


def split_features_target(
    frame: pd.DataFrame, target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    validate_frame(frame, target_column)
    return frame.drop(columns=[target_column]), frame[target_column]


def make_validation_split(
    features: pd.DataFrame,
    target: pd.Series,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if not 0 < validation_size < 1:
        raise ValueError("Validation size must be between 0 and 1.")
    if target.nunique() != 2 or target.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two rows for stratification.")
    return train_test_split(
        features,
        target,
        test_size=validation_size,
        random_state=random_state,
        stratify=target,
    )


def build_model(
    model_name: str, features: pd.DataFrame, random_state: int
) -> Pipeline:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; choose from {MODEL_NAMES}.")
    if features.empty:
        raise ValueError("Model training requires at least one feature.")
    if not all(
        pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes
    ):
        raise ValueError("Model features must already be numeric and preprocessed.")

    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        )
    else:
        classifier = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=False,
            l2_regularization=1.0,
            max_iter=200,
            max_leaf_nodes=31,
            random_state=random_state,
        )

    return Pipeline([("classifier", classifier)])


def positive_class_probabilities(model: Pipeline, features: pd.DataFrame) -> Any:
    probabilities = model.predict_proba(features)
    return probabilities[:, 1]
