# Cloud Infrastructure Failure Prediction using LSTM

This repository contains an end-to-end cloud infrastructure failure prediction system. It uses the Google 2019 Cluster Sample Dataset, builds a cleaned feature store, trains baseline models and an LSTM sequence model, serves predictions through FastAPI, and monitors the service with Prometheus and Grafana.

## Pipeline

```text
Raw Data EDA
  -> Preprocessing
  -> Feature Engineering
  -> Feature Store
  -> Baseline Models
  -> SHAP Explainability
  -> LSTM Model
  -> Prediction API
  -> Prometheus Metrics
  -> Grafana Dashboard
```

## Key Artifacts

```text
data/raw/borg_traces_data.csv
data/processed/borg_traces_preprocessed.csv
data/processed/feature_store/borg_feature_store.csv
notebooks/eda.ipynb
src/preprocessing/preprocess_data.py
src/features/build_feature_store.py
src/training/train_baselines.py
src/training/train_lstm.py
src/api/main.py
models/model_comparison_report.md
monitoring/prometheus.yml
monitoring/grafana/failure_prediction_dashboard.json
monitoring_setup_debugging.md
PROJECT_WHITE_PAPER.md
```

## Run The Prediction API

From the project root:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Useful endpoints:

```text
http://127.0.0.1:8000/health
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/metrics
```

Seed dashboard metrics with a test prediction:

```zsh
curl -X POST http://127.0.0.1:8000/predict/from-feature-store/755686677250
```

## Monitoring

Prometheus scrapes the FastAPI metrics endpoint:

```text
http://localhost:8000/metrics
```

Grafana dashboard:

```text
http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
```

The dashboard is provisioned under:

```text
Folder: Cloud Failure Prediction
Dashboard: Cloud Infrastructure Failure Prediction
Datasource UID: prometheus
```

For full setup and troubleshooting, see:

```text
monitoring_setup_debugging.md
```

## Project Structure

```text
data/
  raw/
  processed/
notebooks/
src/
  preprocessing/
  features/
  training/
  api/
  inference/
models/
monitoring/
requirements.txt
README.md
```
