from telco_monitoring import retraining_trigger


def test_retraining_trigger_priority():
    assert retraining_trigger(["drift"], auc_drop=0.2, new_data_days=30) == "Retrain: drift detected"
    assert retraining_trigger([], auc_drop=0.06) == "Retrain: performance drop"
    assert retraining_trigger([], new_data_days=7) == "Retrain: new data available"
    assert retraining_trigger([]) == "No retraining needed"
