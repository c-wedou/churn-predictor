import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import MODEL_DIR
from src.model import load
from src.explainability import explain_single

logger = logging.getLogger(__name__)

model_store: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model_store["pipeline"] = load()
        logger.info("Model loaded successfully")
    except FileNotFoundError:
        logger.error("Model not found. Run train.py first.")
    yield
    model_store.clear()


app = FastAPI(
    title="Churn Predictor API",
    description="Predicts customer churn probability for telecom clients.",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    gender: int
    SeniorCitizen: int
    Partner: int
    Dependents: int
    tenure: int
    PhoneService: int
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: int
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    @field_validator("tenure")
    @classmethod
    def tenure_positive(cls, v):
        if v < 0:
            raise ValueError("tenure must be non-negative")
        return v

    @field_validator("MonthlyCharges", "TotalCharges")
    @classmethod
    def charges_positive(cls, v):
        if v < 0:
            raise ValueError("Charges must be non-negative")
        return v


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    risk_level: str
    explanation: dict


def risk_label(probability: float) -> str:
    if probability >= 0.7:
        return "high"
    elif probability >= 0.4:
        return "medium"
    return "low"

def risk_label2(probability : float) -> str :
    if probability >= 0.8:
        return "high"
    elif probability >= 0.4 :
        return "medium"
    return "low"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in model_store}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    if "pipeline" not in model_store:
        raise HTTPException(status_code=503, detail="Model not loaded")

    pipeline = model_store["pipeline"]
    X = pd.DataFrame([customer.model_dump()])

    try:
        proba = pipeline.predict_proba(X)[0][1]
        prediction = int(proba >= 0.5)
        explanation = explain_single(pipeline, X)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))

    return PredictionResponse(
        churn_probability=round(float(proba), 4),
        churn_prediction=prediction,
        risk_level=risk_label(proba),
        explanation=explanation,
    )


@app.post("/predict/batch")
def predict_batch(customers: list[CustomerFeatures]):
    if "pipeline" not in model_store:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(customers) > 500:
        raise HTTPException(status_code=400, detail="Batch size limited to 500")

    pipeline = model_store["pipeline"]
    X = pd.DataFrame([c.model_dump() for c in customers])

    try:
        probas = pipeline.predict_proba(X)[:, 1]
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=str(e))

    return [
        {
            "index": i,
            "churn_probability": round(float(p), 4),
            "churn_prediction": int(p >= 0.5),
            "risk_level": risk_label(p),
        }
        for i, p in enumerate(probas)
    ]
