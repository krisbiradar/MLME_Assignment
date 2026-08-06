import pandas as pd
import os
import datetime

def ingest_data(file_path, output_path="data/training_data.csv"):
    # Load new batch
    df = pd.read_csv(file_path)
    n_rows = len(df)
    
    # Log ingestion
    log_entry = f"{datetime.datetime.now()} - Ingested {n_rows} rows from {file_path}\n"
    with open("data/ingestion_log.txt", "a") as log_file:
        log_file.write(log_entry)
    
    # Append to training data
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        combined = pd.concat([existing, df], ignore_index=True)
    else:
        combined = df
    
    combined.to_csv(output_path, index=False)
    print(f"Ingested {n_rows} rows. Training data now has {len(combined)} rows.")

if __name__ == "__main__":
    ingest_data("data/new_batch.csv")
