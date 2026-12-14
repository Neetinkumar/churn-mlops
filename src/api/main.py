"""Churn prediction API. Serves the model registered as `churn-model@champion`.

Run:  uvicorn src.api.main:app --reload
Docs: http://127.0.0.1:8000/docs
MLflow settings come from the same environment variables as training (.env).
"""
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from mlflow.models import get_model_info
from pydantic import BaseModel, Field

MODEL_URI = os.getenv("MODEL_URI", "models:/churn-model@champion")
PREDICTION_LOG = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))


def log_prediction(features: dict, probability: float, will_churn: bool, path: Path | None = None):
    """Append one prediction to a JSON-lines file. The monitor reads this file later."""
    path = path or PREDICTION_LOG
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **features,
        "churn_probability": probability,
        "will_churn": will_churn,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


class Customer(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(gt=0)
    TotalCharges: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
                "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
                "MultipleLines": "No", "InternetService": "Fiber optic",
                "OnlineSecurity": "No", "OnlineBackup": "No",
                "DeviceProtection": "No", "TechSupport": "No",
                "StreamingTV": "No", "StreamingMovies": "No",
                "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.35, "TotalCharges": 140.7,
            }
        }
    }


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    threshold: float
    model_version: str


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not on every request
    state["model"] = mlflow.sklearn.load_model(MODEL_URI)
    state["version"] = get_model_info(MODEL_URI).model_uuid
    state["threshold"] = float(
        os.getenv("THRESHOLD") or yaml.safe_load(open("params.yaml"))["train"]["threshold"]
    )
    yield
    state.clear()


app = FastAPI(title="Churn Prediction API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_uri": MODEL_URI, "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    if "model" not in state:
        raise HTTPException(503, "Model not loaded")
    row = pd.DataFrame([customer.model_dump()])
    proba = float(state["model"].predict_proba(row)[0, 1])
    will_churn = proba >= state["threshold"]
    try:
        log_prediction(customer.model_dump(), round(proba, 4), bool(will_churn))
    except OSError:
        pass  # never fail a prediction because logging failed
    return Prediction(
        churn_probability=round(proba, 4),
        will_churn=will_churn,
        threshold=state["threshold"],
        model_version=state["version"],
    )
