import joblib
import os
import pandas as pd
from fastapi import FastAPI
from functools import lru_cache
from pydantic import BaseModel, ConfigDict
from telco_feature_engineering import engineer_features

app = FastAPI(title="Telco Churn Inference", version="1.0.0")


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@lru_cache(maxsize=1)
def load_model():
    """Load only a trusted artifact produced by telco_training_pipeline.py."""
    model_path = os.getenv("MODEL_PATH", "models/candidate_pipeline.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    return joblib.load(model_path)

@app.post("/predict")
def predict(request: CustomerFeatures):
    model = load_model()
    df = pd.DataFrame([request.model_dump()])
    df = engineer_features(df)
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "model_version": "candidate_pipeline"
    }
