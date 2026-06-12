# Model Comparison Report

## Recommendation

**Best current model: LSTM**

After training the sequence model, LSTM is the best current model on the test split. It beats XGBoost on recall, F1-score, and ROC-AUC. This means the sequence representation is adding useful signal beyond the tabular feature-store baseline.

Important context: the first LSTM attempt grouped sequences by `machine_id`, but the dataset has too few records per machine for 24-step sequences. The corrected LSTM groups by `collection_id`, which has enough sequence depth in this Kaggle sample.

## Validation Metrics for Baseline Models

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7592 | 0.3811 | 0.3040 | 0.3382 | 0.7400 |
| Random Forest | 0.8875 | 0.8677 | 0.5242 | 0.6536 | 0.9026 |
| XGBoost | 0.9144 | 0.8196 | 0.7399 | 0.7777 | 0.9543 |

## Test Metrics: Baselines vs LSTM

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Status |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.7477 | 0.3223 | 0.1536 | 0.2081 | 0.6795 | Trained |
| Random Forest | 0.9096 | 0.9176 | 0.6385 | 0.7530 | 0.8838 | Trained |
| XGBoost | 0.8407 | 0.6103 | 0.7236 | 0.6621 | 0.8965 | Trained |
| LSTM | N/A | 0.9446 | 0.8760 | 0.9090 | 0.9859 | Trained |

## LSTM Training Details

| Setting | Value |
|---|---:|
| Group column | `collection_id` |
| Sequence length | 24 |
| Max sequences | 80,000 |
| Feature count | 93 |
| Total sequences | 80,000 |
| Train sequences | 56,000 |
| Validation sequences | 12,000 |
| Test sequences | 12,000 |
| Model path | `/Users/supriti/Documents/Cloud Infrastructure Failure Prediction using LSTM/models/lstm_failure_model.pt` |
| Scaler path | `/Users/supriti/Documents/Cloud Infrastructure Failure Prediction using LSTM/models/lstm_feature_scaler.joblib` |

## LSTM Validation History

| Epoch | Train Loss | Validation Precision | Validation Recall | Validation F1 | Validation ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4806 | 0.8082 | 0.3121 | 0.4503 | 0.8326 |
| 2 | 0.2303 | 0.9339 | 0.7654 | 0.8413 | 0.9879 |
| 3 | 0.0876 | 0.9289 | 0.8244 | 0.8735 | 0.9908 |
| 4 | 0.0442 | 0.9327 | 0.8649 | 0.8975 | 0.9937 |
| 5 | 0.0296 | 0.9537 | 0.8621 | 0.9056 | 0.9928 |

## Selection Logic

For failure prediction, recall and ROC-AUC are especially important because missing an actual failure is costly. F1-score is also useful because it balances recall and precision.

- XGBoost test recall: 0.7236
- LSTM test recall: 0.8760
- XGBoost test F1: 0.6621
- LSTM test F1: 0.9090
- XGBoost test ROC-AUC: 0.8965
- LSTM test ROC-AUC: 0.9859

Based on these results, LSTM is the best current model. XGBoost remains the strongest explainable tabular benchmark and should still be kept as a baseline.

## XGBoost SHAP Top Contributors

XGBoost remains useful because it provides direct feature explainability. The latest SHAP run identified these top contributors by mean absolute SHAP value:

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

## Serving Status

The selected LSTM model is now wired into the FastAPI prediction service:

```text
src/api/main.py
```

The API exposes Prometheus metrics at `/metrics`, and a Grafana dashboard is available at:

```text
monitoring/grafana/failure_prediction_dashboard.json
```

Local monitoring dashboard:

```text
http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
```

The live monitoring path is:

```text
FastAPI API on 127.0.0.1:8000
  -> Prometheus scrape target failure-prediction-api
  -> Grafana datasource prometheus
  -> Cloud Infrastructure Failure Prediction dashboard
```

Detailed setup and debugging notes:

```text
monitoring_setup_debugging.md
```

## Final Choice

Use **LSTM** as the best-performing model from the current experiment. Keep **XGBoost** as the explainable benchmark model for SHAP-based interpretation and debugging.
