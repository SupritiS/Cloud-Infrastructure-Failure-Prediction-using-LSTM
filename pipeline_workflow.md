# Project Pipeline Workflow

This project follows an end-to-end workflow:

```text
Raw Data EDA -> Preprocessing -> Feature Engineering -> Feature Store
  -> Baseline Models -> SHAP Explainability -> LSTM
  -> Prediction API -> Prometheus Metrics -> Grafana Dashboard
```

## 1. Raw Data EDA

Notebook:

```text
notebooks/pipeline_raw_to_processed_analysis.ipynb
```

Input:

```text
data/raw/borg_traces_data.csv
```

Purpose:

```text
- inspect raw shape and schema
- check missing values
- inspect event and failure distribution
- examine raw time coverage
- identify raw string fields that require parsing
```

## 2. Preprocessing

Script:

```text
src/preprocessing/preprocess_data.py
```

Command:

```zsh
.venv/bin/python src/preprocessing/preprocess_data.py
```

Input:

```text
data/raw/borg_traces_data.csv
```

Output:

```text
data/processed/borg_traces_preprocessed.csv
```

Purpose:

```text
- drop the raw CSV index column
- parse resource request dictionaries
- parse usage dictionaries
- parse CPU percentile arrays
- add measurement duration
- remove leakage columns
- fill missing values
- sort records for time-series sequence modeling
```

## 3. Processed Data Analysis

Notebook:

```text
notebooks/pipeline_raw_to_processed_analysis.ipynb
```

Input:

```text
data/processed/borg_traces_preprocessed.csv
```

Purpose:

```text
- verify processed schema
- analyze CPU and memory metrics
- detect unavailable network/disk metrics
- perform outlier analysis
- plot time-series trends
- calculate rolling statistics
- study class imbalance
- compare healthy vs failed resource usage
- approximate resource usage before failure
- generate correlation matrix
```

## 4. Feature Engineering Pipeline

Script:

```text
src/features/build_feature_store.py
```

Command:

```zsh
.venv/bin/python src/features/build_feature_store.py
```

Input:

```text
data/processed/borg_traces_preprocessed.csv
```

Output:

```text
data/processed/feature_store/borg_feature_store.csv
```

Metadata:

```text
data/processed/feature_store/feature_store_metadata.json
```

Purpose:

```text
- create CPU and memory ratio features
- create CPU percentile spread features
- create time-derived features
- create per-machine lag features
- create per-machine rolling mean and rolling standard deviation
- create machine failure history features
- frequency encode high-cardinality categorical fields
```

## Main Pipeline Output

The main processed dataset is:

```text
data/processed/borg_traces_preprocessed.csv
```

Current processed dataset summary:

```text
Rows: 405,894
Columns: 53
Missing values: 0
```

The feature-store dataset for modeling is:

```text
data/processed/feature_store/borg_feature_store.csv
```

Current feature-store summary:

```text
Rows: 405,894
Columns: 102
```

## 5. Baseline Modeling

Script:

```text
src/training/train_baselines.py
```

Command:

```zsh
.venv/bin/python src/training/train_baselines.py
```

Models:

```text
Logistic Regression
Random Forest
XGBoost
```

## 6. SHAP Explainability

Script:

```text
src/training/explain_with_shap.py
```

Command:

```zsh
.venv/bin/python src/training/explain_with_shap.py
```

## 7. LSTM Modeling

Script:

```text
src/training/train_lstm.py
```

Command:

```zsh
.venv/bin/python src/training/train_lstm.py
```

## 8. Prediction API

API:

```text
src/api/main.py
```

Command:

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

Seed dashboard metrics with a known feature-store collection:

```zsh
curl -X POST http://127.0.0.1:8000/predict/from-feature-store/755686677250
```

## 9. Prometheus Metrics

Scrape config:

```text
monitoring/prometheus.yml
```

Metrics endpoint:

```text
http://localhost:8000/metrics
```

Prometheus service URL:

```text
http://127.0.0.1:9090
```

Prometheus target:

```text
job_name: failure-prediction-api
target: localhost:8000
```

Main exported dashboard metrics:

```text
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

## 10. Grafana Dashboard

Dashboard JSON:

```text
monitoring/grafana/failure_prediction_dashboard.json
```

Dashboard URL:

```text
http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
```

Provisioned dashboard location:

```text
Folder: Cloud Failure Prediction
Dashboard: Cloud Infrastructure Failure Prediction
Datasource UID: prometheus
```

Detailed monitoring setup and debugging guide:

```text
monitoring_setup_debugging.md
```
