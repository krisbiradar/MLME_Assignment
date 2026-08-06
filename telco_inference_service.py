import joblib
import pandas as pd
from fastapi import FastAPI
from telco_feature_engineering import engineer_features

app = FastAPI()

# Load candidate pipeline
model = joblib.load("models/candidate_pipeline.pkl")

@app.post("/predict")
def predict(request: dict):
    df = pd.DataFrame([request])
    df = engineer_features(df)
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "model_version": "candidate_pipeline"
    }
