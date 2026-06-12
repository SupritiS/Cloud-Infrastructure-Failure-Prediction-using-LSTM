# Cloud Infrastructure Failure Prediction Using LSTM

## White Paper

**Project:** Cloud Infrastructure Failure Prediction using LSTM  
**Dataset:** Google 2019 Cluster Sample Dataset  
**Primary Model:** LSTM sequence classifier  
**Benchmark Models:** Logistic Regression, Random Forest, XGBoost  
**Deployment Layer:** FastAPI prediction service with Prometheus metrics and Grafana dashboard  

---

## Executive Summary

Modern cloud infrastructure operates at massive scale, where failures can affect service availability, latency, customer experience, and operational cost. Traditional reactive monitoring detects incidents after symptoms appear. A predictive failure detection system can provide earlier warning by learning patterns in workload behavior, resource usage, and scheduling metadata.

This project builds an end-to-end machine learning system for cloud infrastructure failure prediction using the Google 2019 Cluster Sample Dataset. The solution begins with raw telemetry exploration, transforms the dataset into a clean feature store, trains baseline machine learning models, compares them against an LSTM sequence model, and exposes the selected model through a FastAPI prediction API. The API exports Prometheus metrics and includes a Grafana dashboard design for infrastructure, model, business, and data-quality observability.

The final experiment shows that the LSTM model outperforms the tabular XGBoost baseline on the current test split:

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost | 0.6103 | 0.7236 | 0.6621 | 0.8965 |
| LSTM | 0.9446 | 0.8760 | 0.9090 | 0.9859 |

The LSTM is selected as the best-performing model, while XGBoost is retained as an explainable benchmark model through SHAP.

---

## 1. Problem Statement

Cloud systems generate large volumes of telemetry, including CPU usage, memory usage, resource requests, scheduling metadata, task events, and workload behavior over time. Infrastructure failures are often preceded by subtle changes in these signals, such as increasing resource pressure, volatility, scheduling changes, or abnormal workload patterns.

The objective of this project is to predict whether a cloud workload is likely to fail using historical resource and scheduling data.

The project addresses four practical goals:

```text
1. Build a clean failure-prediction dataset from raw cloud telemetry.
2. Engineer useful resource, temporal, and sequence features.
3. Compare baseline models against an LSTM sequence model.
4. Serve predictions with observability using Prometheus and Grafana.
```

---

## 2. Dataset Overview

The project uses the Google 2019 Cluster Sample Dataset from Kaggle:

```text
data/raw/borg_traces_data.csv
```

The raw dataset contains:

```text
Rows: 405,894
Columns: 34
Approximate raw size: 313 MB
```

Each row represents a workload instance event from a Google Borg cluster trace sample. The dataset includes workload metadata, scheduling metadata, resource requests, observed usage, event labels, and failure information.

The primary prediction target is:

```text
failed
```

Target definition:

```text
0 = healthy / not failed
1 = failed
```

Class distribution:

```text
Healthy records: 313,216
Failure records: 92,678
```

The dataset contains strong CPU and memory signals. It does not include explicit network or disk telemetry. The serving dashboard still exposes network and disk metrics so the monitoring layer can support future richer telemetry sources.

---

## 3. End-to-End System Architecture

The project follows this workflow:

```text
Raw Data EDA
        ↓
Preprocessing Pipeline
        ↓
Feature Engineering Pipeline
        ↓
Feature Store
        ↓
Baseline Models
        ↓
SHAP Explainability
        ↓
LSTM Sequence Model
        ↓
Prediction API
        ↓
Prometheus Metrics
        ↓
Grafana Dashboard
```

Main project components:

| Stage | Artifact |
|---|---|
| Raw EDA | `notebooks/eda.ipynb` |
| Pipeline notebook | `notebooks/pipeline_raw_to_processed_analysis.ipynb` |
| Preprocessing | `src/preprocessing/preprocess_data.py` |
| Feature engineering | `src/features/build_feature_store.py` |
| Baseline training | `src/training/train_baselines.py` |
| SHAP explainability | `src/training/explain_with_shap.py` |
| LSTM training | `src/training/train_lstm.py` |
| Prediction API | `src/api/main.py` |
| Prometheus config | `monitoring/prometheus.yml` |
| Grafana dashboard | `monitoring/grafana/failure_prediction_dashboard.json` |
| Standalone frontend dashboard | `monitoring/grafana/failure_prediction_dashboard_frontend.html` |

---

## 4. Raw Data Exploration

Initial exploratory data analysis focused on understanding:

```text
- raw schema and data types
- missing values
- failure distribution
- event distribution
- time coverage
- CPU and memory behavior
- unavailable network/disk fields
- raw string fields requiring parsing
```

Important raw fields include:

| Field | Description |
|---|---|
| `time` | Event timestamp relative to trace start |
| `collection_id` | Workload collection/job identifier |
| `machine_id` | Anonymized machine identifier |
| `resource_request` | Stringified CPU and memory request dictionary |
| `average_usage` | Stringified average CPU/memory usage |
| `maximum_usage` | Stringified maximum CPU/memory usage |
| `cpu_usage_distribution` | Stringified CPU percentile array |
| `tail_cpu_usage_distribution` | Stringified high-percentile CPU usage |
| `event` | Human-readable event label |
| `failed` | Binary target label |

The EDA also identifies a data leakage risk: the target column `failed` is derived from the event outcome, so fields like `event`, `instance_events_type`, and `collections_events_type` cannot be used as input features for model training.

---

## 5. Preprocessing Pipeline

Preprocessing is implemented in:

```text
src/preprocessing/preprocess_data.py
```

Input:

```text
data/raw/borg_traces_data.csv
```

Output:

```text
data/processed/borg_traces_preprocessed.csv
```

Processed dataset summary:

```text
Rows: 405,894
Columns: 53
Missing values: 0
```

The preprocessing pipeline performs the following transformations:

```text
1. Drop the raw CSV index column.
2. Parse resource request dictionaries into numeric CPU/memory fields.
3. Parse average, maximum, and random sample usage fields.
4. Parse CPU percentile arrays into separate numeric columns.
5. Add measurement duration.
6. Drop original raw string columns after parsing.
7. Remove leakage columns.
8. Sort records for time-series modeling.
9. Fill missing numeric values with medians.
10. Fill missing categorical values with "unknown".
```

Leakage columns removed by default:

```text
event
instance_events_type
collections_events_type
```

The target column `failed` is retained.

---

## 6. Feature Engineering Pipeline

Feature engineering is implemented in:

```text
src/features/build_feature_store.py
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

Feature store summary:

```text
Rows: 405,894
Columns: 102
```

The feature engineering stage creates features in six major groups.

### 6.1 Resource Ratio Features

These features compare requested resources with observed usage:

```text
cpu_average_to_request_ratio
cpu_max_to_request_ratio
cpu_max_to_average_ratio
memory_average_to_request_ratio
memory_max_to_request_ratio
assigned_to_requested_memory_ratio
page_cache_to_assigned_memory_ratio
```

These features capture over-utilization, under-utilization, and pressure against requested resources.

### 6.2 CPU Distribution Features

These features summarize CPU percentile behavior:

```text
cpu_p90_to_median_ratio
cpu_max_to_p90_ratio
cpu_tail_p99_to_p90_ratio
cpu_iqr
cpu_tail_spread
cpu_full_range
```

They help detect volatility and tail-risk CPU spikes.

### 6.3 Time Features

Generated time-derived features:

```text
time_seconds
time_hours
hour_from_start
day_from_start
hour_of_day
measurement_duration_seconds
```

### 6.4 Rolling and Lag Features

Rolling features are calculated per machine using a default window of 10 previous records.

For key resource metrics, the pipeline creates:

```text
lag_1
rolling_mean_10
rolling_std_10
delta_from_lag_1
```

These features summarize recent behavior and short-term change.

### 6.5 Machine History Features

The feature store includes historical machine-level context:

```text
machine_previous_record_count
machine_previous_failure_count
machine_previous_failure_rate
```

### 6.6 Frequency Encoding

High-cardinality categorical fields are encoded using frequency encoding:

```text
user_frequency
collection_name_frequency
collection_logical_name_frequency
constraint_frequency
start_after_collection_ids_frequency
```

---

## 7. Baseline Modeling

Before training an LSTM, three baseline models were trained:

```text
Logistic Regression
Random Forest
XGBoost
```

Training script:

```text
src/training/train_baselines.py
```

Baseline outputs:

```text
models/baselines/logistic_regression.joblib
models/baselines/random_forest.joblib
models/baselines/xgboost.joblib
models/baseline_model_report.json
```

Baseline models are important because they:

```text
- train faster
- are easier to debug
- provide strong benchmarks
- help validate feature engineering
- expose feature importance more directly
```

Validation metrics:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7592 | 0.3811 | 0.3040 | 0.3382 | 0.7400 |
| Random Forest | 0.8875 | 0.8677 | 0.5242 | 0.6536 | 0.9026 |
| XGBoost | 0.9144 | 0.8196 | 0.7399 | 0.7777 | 0.9543 |

XGBoost was the strongest baseline model by validation ROC-AUC, recall, and F1-score.

---

## 8. Explainability with SHAP

SHAP explainability is implemented in:

```text
src/training/explain_with_shap.py
```

SHAP output:

```text
models/shap_summary.json
```

The XGBoost model is retained as an explainable benchmark because SHAP provides direct insight into feature contribution.

Top SHAP contributors from the latest run:

| Rank | Feature | Mean Abs SHAP |
|---:|---|---:|
| 1 | `time` | 0.4521 |
| 2 | `start_time` | 0.3702 |
| 3 | `vertical_scaling` | 0.3121 |
| 4 | `scheduling_class` | 0.2389 |
| 5 | `cycles_per_instruction` | 0.2145 |
| 6 | `alloc_collection_id` | 0.2104 |
| 7 | `cpu_tail_p99_to_p90_ratio` | 0.2036 |
| 8 | `cpu_max_to_p90_ratio` | 0.1941 |
| 9 | `random_sample_cpus` | 0.1888 |
| 10 | `time_seconds` | 0.1861 |

These results suggest that temporal position, scheduling configuration, CPU efficiency, and CPU volatility are strong drivers of predicted failure risk.

---

## 9. LSTM Sequence Modeling

The LSTM model is implemented in:

```text
src/training/train_lstm.py
```

Model artifacts:

```text
models/lstm_failure_model.pt
models/lstm_feature_scaler.joblib
models/lstm_model_report.json
```

The LSTM is trained on sequences of feature-store records:

```text
24 ordered records
        ↓
LSTM
        ↓
failure probability
```

Initial experimentation attempted to group sequences by `machine_id`, but each machine had too few records for 24-step sequences. The final LSTM groups by:

```text
collection_id
```

LSTM training settings:

| Setting | Value |
|---|---:|
| Group column | `collection_id` |
| Sequence length | 24 |
| Max sequences | 80,000 |
| Feature count | 93 |
| Train sequences | 56,000 |
| Validation sequences | 12,000 |
| Test sequences | 12,000 |

LSTM validation history:

| Epoch | Train Loss | Validation Precision | Validation Recall | Validation F1 | Validation ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4806 | 0.8082 | 0.3121 | 0.4503 | 0.8326 |
| 2 | 0.2303 | 0.9339 | 0.7654 | 0.8413 | 0.9879 |
| 3 | 0.0876 | 0.9289 | 0.8244 | 0.8735 | 0.9908 |
| 4 | 0.0442 | 0.9327 | 0.8649 | 0.8975 | 0.9937 |
| 5 | 0.0296 | 0.9537 | 0.8621 | 0.9056 | 0.9928 |

---

## 10. Model Comparison and Final Selection

Test metrics:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7477 | 0.3223 | 0.1536 | 0.2081 | 0.6795 |
| Random Forest | 0.9096 | 0.9176 | 0.6385 | 0.7530 | 0.8838 |
| XGBoost | 0.8407 | 0.6103 | 0.7236 | 0.6621 | 0.8965 |
| LSTM | N/A | 0.9446 | 0.8760 | 0.9090 | 0.9859 |

For failure prediction, recall and ROC-AUC are especially important. A model that misses true failures may be operationally expensive, even if it has strong precision.

The LSTM is selected as the best current model because it achieves:

```text
Precision: 0.9446
Recall:    0.8760
F1:        0.9090
ROC-AUC:   0.9859
```

XGBoost remains valuable as the explainable benchmark model.

---

## 11. Prediction API

The selected LSTM model is served through FastAPI:

```text
src/api/main.py
```

Run command:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

API endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check |
| `GET /model-info` | Model metadata |
| `POST /predict` | Predict from a 24-record sequence |
| `POST /predict/from-feature-store/{collection_id}` | Test prediction using feature-store rows |
| `GET /metrics` | Prometheus metrics endpoint |

Prediction response:

```json
{
  "failure_probability": 0.82,
  "risk_label": "high_risk",
  "threshold": 0.5,
  "sequence_length": 24,
  "model_type": "lstm"
}
```

The API loads:

```text
models/lstm_failure_model.pt
models/lstm_feature_scaler.joblib
models/lstm_model_report.json
models/baseline_model_report.json
```

---

## 12. Observability: Prometheus and Grafana

Prometheus config:

```text
monitoring/prometheus.yml
```

Grafana dashboard:

```text
monitoring/grafana/failure_prediction_dashboard.json
```

Standalone frontend dashboard:

```text
monitoring/grafana/failure_prediction_dashboard_frontend.html
```

The monitoring layer tracks four categories of metrics.

Local monitoring services:

| Service | URL |
|---|---|
| FastAPI prediction API | `http://127.0.0.1:8000` |
| Prometheus | `http://127.0.0.1:9090` |
| Grafana | `http://localhost:3000` |

Provisioned Grafana dashboard:

```text
Folder: Cloud Failure Prediction
Dashboard: Cloud Infrastructure Failure Prediction
URL: http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
Datasource UID: prometheus
```

### 12.1 Infrastructure Metrics

```text
cpu_usage_percent
memory_usage_percent
network_usage_percent
disk_usage_percent
```

The current dataset supports CPU and memory signals. Network and disk gauges are present for future telemetry integration and currently default to `0.0` unless provided.

### 12.2 Model Metrics

```text
prediction_count_total
failure_risk_score
prediction_latency_ms
```

These metrics track prediction throughput, latest risk score, and model-serving latency.

### 12.3 Business Metrics

```text
high_risk_machines
critical_alerts_total
predicted_failures_total
```

These metrics translate model outputs into operational risk indicators.

### 12.4 Data Quality Metrics

```text
missing_feature_count
feature_pipeline_runtime
```

These metrics help monitor input completeness and feature preparation runtime.

### 12.5 Monitoring Debugging Outcome

During local integration, Grafana initially showed `No data`. The dashboard itself was provisioned correctly, but the data path was incomplete.

Root causes:

```text
1. Prometheus was not installed and running on port 9090.
2. The FastAPI service needed to be running on port 8000 for scraping.
3. Prometheus had no custom values until a prediction request populated the gauges and counters.
4. Prometheus Python counters use the `_total` suffix, so dashboard queries were corrected from names like `prediction_count` to `prediction_count_total`.
```

After installing Prometheus, starting the API, generating a test prediction, and correcting the dashboard query names, Prometheus successfully scraped the `failure-prediction-api` target and Grafana returned live values for prediction count, failure risk score, CPU usage, memory usage, latency, and data quality metrics.

Detailed setup and debugging instructions are maintained in:

```text
monitoring_setup_debugging.md
```

---

## 13. Key Findings

The project produced several important findings:

```text
1. Raw cloud telemetry requires significant parsing before modeling.
2. Event-derived fields create data leakage and must be removed.
3. CPU and memory usage patterns are useful predictors of failure risk.
4. XGBoost is a strong and explainable tabular benchmark.
5. LSTM outperforms XGBoost when sequence structure is constructed correctly.
6. Grouping strategy matters: collection-level sequences worked better than machine-level sequences for this dataset.
7. Serving infrastructure should expose model, infrastructure, business, and data-quality metrics.
```

---

## 14. Limitations

The current system has several limitations:

```text
1. The dataset does not include explicit network or disk telemetry.
2. LSTM sequence grouping uses collection_id because machine-level sequences are too short.
3. The current API is a local prototype and not containerized yet.
4. The model has not been validated on live production telemetry.
5. Threshold tuning has not yet been optimized for operational cost.
6. SHAP explainability is available for XGBoost, but not yet for LSTM.
```

---

## 15. Future Work

Recommended next steps:

```text
1. Add real network and disk telemetry.
2. Tune the failure threshold for recall/precision tradeoff.
3. Add alert severity levels instead of a single high-risk label.
4. Containerize the API, Prometheus, and Grafana stack with Docker Compose.
5. Add MLflow experiment tracking for all training runs.
6. Add model drift and data drift monitoring.
7. Add LSTM explainability using integrated gradients or sequence attention.
8. Build CI checks for preprocessing, feature generation, training, and API startup.
9. Add batch inference for offline scoring.
10. Add streaming inference for near-real-time telemetry.
```

---

## 16. Conclusion

This project demonstrates a complete machine learning workflow for cloud infrastructure failure prediction. It begins with raw Google cluster telemetry, builds a clean processed dataset, creates a feature store, trains multiple models, selects the best-performing LSTM sequence model, and exposes predictions through an observable API.

The final LSTM model achieves strong predictive performance on the current experiment:

```text
Precision: 0.9446
Recall:    0.8760
F1:        0.9090
ROC-AUC:   0.9859
```

The system is designed not only as a model experiment, but as an operationally aware prototype with prediction serving, Prometheus metrics, and Grafana visualization. This makes it a strong foundation for future work in predictive cloud reliability and proactive incident prevention.
