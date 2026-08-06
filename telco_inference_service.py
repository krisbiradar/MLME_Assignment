from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load candidate model by default
model = joblib.load("models/candidate_model.pkl")
model_version = "candidate_v1"

@app.post("/predict")
def predict(input_data: dict):
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]
    return {
        "prediction": int(prediction),
        "probability": float(prob),
        "model_version": model_version
    }
