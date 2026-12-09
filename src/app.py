from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import positive_class_probabilities


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)


class PredictionResponse(BaseModel):
    predictions: list[Any]
    positive_probabilities: list[float]
    threshold: float


app = FastAPI(title="CW2 Classifier API", version="1.0.0")


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, dict[str, Any]]:
    model_path = Path(os.environ.get("MODEL_PATH", "models/best_model.joblib"))
    metadata_path = Path(
        os.environ.get("MODEL_METADATA_PATH", "models/metadata.json")
    )
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Model or model metadata is missing; train the model first.")
    return joblib.load(model_path), json.loads(metadata_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    try:
        _load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        model, metadata = _load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    expected_columns = metadata.get("feature_columns", [])
    frame = pd.DataFrame(request.records)
    missing_columns = [column for column in expected_columns if column not in frame.columns]
    if missing_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required feature columns: {missing_columns}",
        )
    frame = frame[expected_columns]
    probabilities = positive_class_probabilities(model, frame)
    threshold = float(metadata.get("threshold", 0.5))
    positive_class = metadata["positive_class"]
    negative_class = model.classes_[0]
    if hasattr(negative_class, "item"):
        negative_class = negative_class.item()
    predictions = [
        positive_class if probability >= threshold else negative_class
        for probability in probabilities
    ]
    return PredictionResponse(
        predictions=predictions,
        positive_probabilities=[float(value) for value in probabilities],
        threshold=threshold,
    )
