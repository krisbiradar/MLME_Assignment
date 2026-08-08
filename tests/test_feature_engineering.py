import pandas as pd
import pytest

from telco_feature_engineering import engineer_features


def sample_frame():
    return pd.DataFrame([{
        "TotalCharges": None,
        "MonthlyCharges": 50.0,
        "tenure": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "PhoneService": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
    }])


def test_engineering_handles_zero_tenure_and_non_yes_internet_service():
    source = sample_frame()
    result = engineer_features(source)

    assert str(result.loc[0, "tenure_bucket"]) == "0-12"
    assert result.loc[0, "TotalCharges"] == 0.0
    assert result.loc[0, "services_count"] == 4
    assert "services_count" not in source.columns


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="Missing required columns"):
        engineer_features(pd.DataFrame([{"tenure": 1}]))
