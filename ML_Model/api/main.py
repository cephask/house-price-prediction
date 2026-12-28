from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "gradient_boosting_pipeline.joblib"
if not MODEL_PATH.is_file():
    raise RuntimeError(
        f"Model artifact not found at {MODEL_PATH}. "
        "Run `python ML_Model/api/train_model.py` from the repository root first."
    )

model = joblib.load(MODEL_PATH)
feature_names = list(model.feature_names_in_)
model_name = type(model.named_steps["model"]).__name__


class PredictionRequest(BaseModel):
    features: dict[str, Any]


class PredictionResponse(BaseModel):
    model: str
    sale_price: float


app = FastAPI(title="House Price Prediction API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": model_name}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    supplied_features = request.features
    missing_features = sorted(set(feature_names) - supplied_features.keys())
    unknown_features = sorted(supplied_features.keys() - set(feature_names) - {"Id"})

    if missing_features or unknown_features:
        details = []
        if missing_features:
            details.append(f"Missing required features: {missing_features}")
        if unknown_features:
            details.append(f"Unknown features: {unknown_features}")
        raise HTTPException(status_code=422, detail="; ".join(details))

    row = {name: supplied_features[name] for name in feature_names}
    prediction = float(model.predict(pd.DataFrame([row], columns=feature_names))[0])
    return PredictionResponse(model=model_name, sale_price=prediction)
