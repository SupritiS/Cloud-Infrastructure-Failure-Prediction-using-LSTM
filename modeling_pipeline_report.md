# Modeling Pipeline Report

## Pipeline Stages

The project now has the following modeling path:

```text
Feature Store
  -> Baseline Models
  -> SHAP Explainability
  -> LSTM Sequence Model
  -> Prediction API
  -> Prometheus Metrics
  -> Grafana Dashboard
  -> Model Comparison
```

## Step 5: Train Baseline Models First

Before training an LSTM, the project trains simpler and stronger tabular baselines:

```text
Logistic Regression
Random Forest
XGBoost
```

Script:

```text
src/training/train_baselines.py
```

Input:

```text
data/processed/feature_store/borg_feature_store.csv
```

Outputs:

```text
models/baselines/logistic_regression.joblib
models/baselines/random_forest.joblib
models/baselines/xgboost.joblib
models/baseline_model_report.json
```

Command for quick iteration:

```zsh
.venv/bin/python src/training/train_baselines.py
```

Command for full feature store:

```zsh
.venv/bin/python src/training/train_baselines.py --sample-rows 0
```

Why baseline models first:

```text
- faster iteration
- easier debugging
- strong benchmark
- feature importance available
- often competitive with or better than LSTM on telemetry datasets
```

The script uses a time-ordered split:

```text
70% train
15% validation
15% test
```

Metrics reported:

```text
accuracy
precision
recall
F1
ROC-AUC
```

## Step 6: Explainability with SHAP

SHAP explains which features contributed most to model predictions.

Script:

```text
src/training/explain_with_shap.py
```

Default model:

```text
models/baselines/xgboost.joblib
```

Output:

```text
models/shap_summary.json
```

Command:

```zsh
.venv/bin/python src/training/explain_with_shap.py
```

Example interpretation format:

```text
Failure Prediction = 92%

Top Contributors:
- Memory utilization: +38%
- CPU volatility: +24%
- Network spikes: +12%
```

Note: the current Kaggle dataset contains CPU and memory metrics, but not explicit network or disk metrics.

## Step 7: Build LSTM Version

After the baselines work, the project trains an LSTM model using machine-level time sequences.

Script:

```text
src/training/train_lstm.py
```

Concept:

```text
24 records of machine metrics
        ↓
LSTM
        ↓
Failure probability
```

Command:

```zsh
.venv/bin/python src/training/train_lstm.py
```

Useful options:

```zsh
.venv/bin/python src/training/train_lstm.py --sequence-length 24 --epochs 5
```

Output:

```text
models/lstm_failure_model.pt
models/lstm_feature_scaler.joblib
models/lstm_model_report.json
```

## Step 8: Prediction API

The trained LSTM model is served with FastAPI.

API:

```text
src/api/main.py
```

Run command:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Endpoints:

```text
GET  /health
GET  /model-info
POST /predict
POST /predict/from-feature-store/{collection_id}
GET  /metrics
```

## Step 9: Prometheus Metrics

The API exposes Prometheus metrics at:

```text
http://localhost:8000/metrics
```

Prometheus config:

```text
monitoring/prometheus.yml
```

Local Prometheus URL:

```text
http://127.0.0.1:9090
```

Main model-serving metrics:

```text
prediction_count_total
failure_risk_score
prediction_latency_ms
failure_prediction_requests_total
failure_prediction_predictions_total
```

## Step 10: Grafana Dashboard

Grafana dashboard:

```text
monitoring/grafana/failure_prediction_dashboard.json
```

Dashboard URL:

```text
http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
```

Setup and debugging guide:

```text
monitoring_setup_debugging.md
```

## Model Comparison Table

The final comparison should use the same metrics across models:

| Model | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.1536 | 0.2081 | 0.6795 |
| Random Forest | 0.6385 | 0.7530 | 0.8838 |
| XGBoost | 0.7236 | 0.6621 | 0.8965 |
| LSTM | 0.8760 | 0.9090 | 0.9859 |

For failure prediction, recall is especially important because missing an actual failure can be costly.
