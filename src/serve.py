"""FastAPI service that serves the model baked into the Docker image."""
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "model"))

app = FastAPI(title="Breast Cancer Classifier", version="1.0")


@lru_cache
def load_artifacts():
    model = joblib.load(MODEL_DIR / "model.joblib")
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
    return model, metadata


class PredictRequest(BaseModel):
    # One dict per sample: {feature name: value}, all 30 features required.
    instances: list[dict[str, float]] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    _, metadata = load_artifacts()
    return {"status": "ok", "model_version": metadata["model_version"]}


@app.get("/model-info")
def model_info():
    _, metadata = load_artifacts()
    return {k: v for k, v in metadata.items() if k != "features"} | {"n_features": len(metadata["features"])}


@app.post("/predict")
def predict(req: PredictRequest):
    model, metadata = load_artifacts()
    features = metadata["features"]
    for i, row in enumerate(req.instances):
        missing = [f for f in features if f not in row]
        if missing:
            raise HTTPException(422, f"instance {i} is missing {len(missing)} features, e.g. {missing[:3]}")
    X = pd.DataFrame(req.instances)[features]
    probs = model.predict_proba(X)
    classes = metadata["classes"]
    return {
        "model_version": metadata["model_version"],
        "predictions": [
            {"diagnosis": classes[int(p.argmax())], "probability_malignant": round(float(p[0]), 4)}
            for p in probs
        ],
    }
