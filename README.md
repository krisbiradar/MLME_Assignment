# MLME Assignment - Telco Customer Churn

An end-to-end machine-learning engineering assignment covering ingestion, feature engineering, model training, FastAPI inference, drift monitoring, and retraining decisions.

## Student

- Name: Krushnkant Biradar
- BITS ID: 2025em1100359
- Email: 2025em1100359@bitspilani-digital.edu.in

## Repository contents

- `telco_data_ingestion.py` - idempotent CSV ingestion and logging.
- `telco_feature_engineering.py` - reusable churn features.
- `telco_training_pipeline.py` - stratified baseline/candidate training and evaluation.
- `telco_inference_service.py` - validated FastAPI `/predict` endpoint.
- `telco_monitoring.py` - drift checks and retraining trigger logic.
- `tests/` - focused regression tests for reviewed behavior.

## Setup and validation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python telco_feature_engineering.py
python telco_training_pipeline.py
uvicorn telco_inference_service:app --reload
```

The tracked model files must be treated as trusted course artifacts. For a fresh production artifact, run the training pipeline and set `MODEL_PATH` before starting the API.

## Provenance

This repository retains the Git history of the course example at `Ravibhushan-jha/MLME_Assignment`. The review fixes, documentation, validation, and student metadata were added for Krushnkant Biradar's submission.
