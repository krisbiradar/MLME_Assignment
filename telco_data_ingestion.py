import pandas as pd
import os
import datetime

def ingest_data(file_path, output_path="data/training_data.csv"):
    """Append a batch idempotently using customerID as the stable record key."""
    df = pd.read_csv(file_path)
    if "customerID" not in df.columns:
        raise ValueError("Input batch must contain customerID")
    df = df.drop_duplicates(subset=["customerID"], keep="last")
    n_rows = len(df)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # Log ingestion
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log_entry = f"{timestamp} - Read {n_rows} unique rows from {file_path}\n"
    with open("data/ingestion_log.txt", "a") as log_file:
        log_file.write(log_entry)
    
    # Append to training data
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        combined = pd.concat([existing, df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["customerID"], keep="last")
    else:
        combined = df
    
    combined.to_csv(output_path, index=False)
    print(f"Ingested {n_rows} rows. Training data now has {len(combined)} rows.")

if __name__ == "__main__":
    ingest_data("data/new_batch.csv")
