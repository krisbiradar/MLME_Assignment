import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import json
import os

from telco_feature_engineering import engineer_features

def train_pipeline(data_path="data/training_data.csv"):
    # Load raw dataset
    df = pd.read_csv(data_path)

    # Target
    y = df["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Churn must contain only Yes/No values")
    if y.value_counts().min() < 2:
        raise ValueError("Each Churn class needs at least two rows for stratified splitting")
    X = df.drop(columns=["customerID", "Churn"])

    # Stratified train/val split on raw data (avoid leakage)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Apply feature engineering separately
    X_train = engineer_features(X_train)
    X_val = engineer_features(X_val)

    # Separate categorical vs numeric
    cat_cols = [
        column for column in X_train.columns
        if isinstance(X_train[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(X_train[column].dtype)
    ]
    num_cols = X_train.select_dtypes(include="number").columns.tolist()

    # Preprocessor
    def build_preprocessor():
        return ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                ("num", StandardScaler(), num_cols),
            ]
        )

    results = {}
    os.makedirs("models", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    # Baseline model
    baseline = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(max_iter=500, class_weight="balanced"))
    ])
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_val)
    y_prob_base = baseline.predict_proba(X_val)[:, 1]
    results["baseline"] = {
        "accuracy": accuracy_score(y_val, y_pred_base),
        "roc_auc": roc_auc_score(y_val, y_prob_base),
        "precision": precision_score(y_val, y_pred_base, zero_division=0),
        "recall": recall_score(y_val, y_pred_base, zero_division=0),
    }
    joblib.dump(baseline, "models/baseline_pipeline.pkl")

    # Candidate model
    candidate = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ))
    ])
    candidate.fit(X_train, y_train)
    y_pred_cand = candidate.predict(X_val)
    y_prob_cand = candidate.predict_proba(X_val)[:, 1]
    results["candidate"] = {
        "accuracy": accuracy_score(y_val, y_pred_cand),
        "roc_auc": roc_auc_score(y_val, y_prob_cand),
        "precision": precision_score(y_val, y_pred_cand, zero_division=0),
        "recall": recall_score(y_val, y_pred_cand, zero_division=0),
    }
    joblib.dump(candidate, "models/candidate_pipeline.pkl")

    # Save evaluation report
    with open("artifacts/eval_report.json", "w") as f:
        json.dump(results, f, indent=4)

    print("Training complete. Results:", results)

if __name__ == "__main__":
    train_pipeline()
