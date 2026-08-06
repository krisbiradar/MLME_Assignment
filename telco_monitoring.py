import pandas as pd

def drift_check(train_path="data/processed_data.csv", recent_path="data/recent_batch_processed.csv"):
    train = pd.read_csv(train_path)
    recent = pd.read_csv(recent_path)

    features = ["MonthlyCharges","TotalCharges","tenure","services_count"]
    warnings = []

    for feat in features:
        train_mean, recent_mean = train[feat].mean(), recent[feat].mean()
        train_std, recent_std = train[feat].std(), recent[feat].std()

        if abs(train_mean - recent_mean) > 0.1 * train_std:
            warnings.append(f"Drift detected in {feat}: mean shift")
        if abs(train_std - recent_std) > 0.1 * train_std:
            warnings.append(f"Drift detected in {feat}: std shift")

    return warnings

def retraining_trigger(drift_warnings, auc_drop=0.0, new_data_days=0):
    """
    Decide whether to retrain based on drift, performance, or new data.
    """
    if drift_warnings:
        return "Retrain: drift detected"
    if auc_drop > 0.05:
        return "Retrain: performance drop"
    if new_data_days >= 7:
        return "Retrain: new data available"
    return "No retraining needed"

if __name__ == "__main__":
    # Run drift check
    drift_warnings = drift_check()
    if drift_warnings:
        print("⚠️ Drift warnings:", drift_warnings)
    else:
        print("✅ No drift detected")

    # Example retraining decision (simulate inputs)
    decision = retraining_trigger(drift_warnings, auc_drop=0.06, new_data_days=8)
    print("Retraining decision:", decision)
