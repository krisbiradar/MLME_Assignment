import pandas as pd

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure numeric conversion
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"], inplace=True)

    # Tenure bucket
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72, float("inf")],
        labels=["0-12", "12-24", "24-48", "48-72", "72+"]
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
    df["services_count"] = df[service_cols].apply(
        lambda row: sum([1 if val == "Yes" else 0 for val in row]), axis=1
    )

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
