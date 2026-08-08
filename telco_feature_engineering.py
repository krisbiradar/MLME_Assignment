import pandas as pd

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature-enriched copy without mutating the caller's DataFrame."""
    required = {
        "TotalCharges", "MonthlyCharges", "tenure", "Partner", "Dependents",
        "PhoneService", "InternetService", "OnlineSecurity", "OnlineBackup",
        "TechSupport", "StreamingTV", "StreamingMovies",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()

    # Ensure numeric conversion
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["MonthlyCharges"] * df["tenure"]
    )

    # Tenure bucket
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72, float("inf")],
        labels=["0-12", "12-24", "24-48", "48-72", "72+"],
        include_lowest=True,
    )

    # Charges ratio
    df["charges_ratio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1)

    # Binary encodings
    df["is_partner"] = df["Partner"].map({"Yes": 1, "No": 0})
    df["is_dependents"] = df["Dependents"].map({"Yes": 1, "No": 0})

    # Services count
    service_cols = [
        "PhoneService", "InternetService", "OnlineSecurity",
        "OnlineBackup", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    service_active = df[service_cols].eq("Yes")
    service_active["InternetService"] = df["InternetService"].ne("No")
    df["services_count"] = service_active.sum(axis=1)

    # Interaction feature
    df["tenure_monthly_interaction"] = df["tenure"] * df["MonthlyCharges"]

    return df

if __name__ == "__main__":
    # Training data
    df = pd.read_csv("data/training_data.csv")
    df = engineer_features(df)
    df.to_csv("data/processed_data.csv", index=False)
    print("✅ Feature engineering complete. Saved to data/processed_data.csv")

    # Recent batch
    df_recent = pd.read_csv("data/recent_batch.csv")
    df_recent = engineer_features(df_recent)
    df_recent.to_csv("data/recent_batch_processed.csv", index=False)
    print("✅ Recent batch processed and saved to data/recent_batch_processed.csv")
