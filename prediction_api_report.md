# Prediction API, Prometheus Metrics, and Grafana Dashboard

## Serving Pipeline

```text
Feature Store
  -> LSTM Prediction API
  -> Prometheus Metrics
  -> Grafana Dashboard
```

## Prediction API

API file:

```text
src/api/main.py
```

Run from the project root:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Interactive docs:

```text
http://localhost:8000/docs
```

## API Endpoints

```text
GET  /health
GET  /model-info
POST /predict
POST /predict/from-feature-store/{collection_id}
GET  /metrics
```

## Prediction Input

The `/predict` endpoint expects exactly 24 ordered records because the LSTM was trained with:

```text
sequence_length = 24
group_column = collection_id
```

Each sequence row is a dictionary of feature values. Missing feature columns are filled with `0.0`.

Example:

```json
{
  "sequence": [
    {
      "average_cpus": 0.02,
      "average_memory": 0.01,
      "maximum_cpus": 0.05,
      "maximum_memory": 0.02
    }
  ]
}
```

The real request must contain 24 records.

For testing with existing feature-store data, use:

```zsh
curl -X POST http://127.0.0.1:8000/predict/from-feature-store/755686677250
```

## Prediction Output

```json
{
  "failure_probability": 0.82,
  "risk_label": "high_risk",
  "threshold": 0.5,
  "sequence_length": 24,
  "model_type": "lstm"
}
```

## Prometheus Metrics

Prometheus scrape config:

```text
monitoring/prometheus.yml
```

Metrics endpoint:

```text
http://localhost:8000/metrics
```

Custom metrics:

```text
failure_prediction_requests_total
failure_prediction_request_latency_seconds
failure_prediction_predictions_total
failure_prediction_latest_probability
failure_prediction_model_info
cpu_usage_percent
memory_usage_percent
network_usage_percent
disk_usage_percent
prediction_count_total
failure_risk_score
prediction_latency_ms
high_risk_machines
critical_alerts_total
predicted_failures_total
missing_feature_count
feature_pipeline_runtime
```

## Grafana Dashboard

Dashboard JSON:

```text
monitoring/grafana/failure_prediction_dashboard.json
```

Dashboard panels:

```text
- Infrastructure
  - cpu_usage_percent
  - memory_usage_percent
  - network_usage_percent
  - disk_usage_percent

- Model
  - prediction_count_total
  - failure_risk_score
  - prediction_latency_ms

- Business Metrics
  - high_risk_machines
  - critical_alerts_total
  - predicted_failures_total

- Data Quality
  - missing_feature_count
  - feature_pipeline_runtime
```

Note: the current Kaggle dataset does not include explicit network or disk telemetry. The API exposes `network_usage_percent` and `disk_usage_percent` as dashboard-ready gauges, currently defaulting to `0.0` unless those fields are supplied in a prediction request.

## Local Monitoring Setup

Prometheus runs at:

```text
http://127.0.0.1:9090
```

Grafana runs at:

```text
http://localhost:3000
```

Dashboard URL:

```text
http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
```

The dashboard is provisioned under:

```text
Folder: Cloud Failure Prediction
Dashboard: Cloud Infrastructure Failure Prediction
Datasource UID: prometheus
```

For setup and troubleshooting, see:

```text
monitoring_setup_debugging.md
```

## Model Artifacts Used by API

```text
models/lstm_failure_model.pt
models/lstm_feature_scaler.joblib
models/lstm_model_report.json
models/baseline_model_report.json
```
