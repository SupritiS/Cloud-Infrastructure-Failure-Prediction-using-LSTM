# Grafana and Prometheus Setup and Debugging

## Purpose

This document explains how the prediction API, Prometheus, and Grafana are connected for the cloud infrastructure failure prediction project.

```text
FastAPI Prediction API
  -> /metrics
  -> Prometheus scrape target
  -> Grafana Prometheus datasource
  -> Failure prediction dashboard
```

## Local Services

| Service | URL | Purpose |
|---|---|---|
| FastAPI | `http://127.0.0.1:8000` | Serves LSTM predictions and Prometheus metrics |
| Prometheus | `http://127.0.0.1:9090` | Scrapes API metrics |
| Grafana | `http://localhost:3000` | Visualizes Prometheus metrics |

Grafana dashboard:

```text
http://localhost:3000/d/cloud-infra-failure-prediction/cloud-infrastructure-failure-prediction
```

## Files

Project files:

```text
src/api/main.py
monitoring/prometheus.yml
monitoring/grafana/failure_prediction_dashboard.json
monitoring/grafana/provisioning/datasources/prometheus.yml
monitoring/grafana/provisioning/dashboards/failure_prediction_dashboard.yml
```

Homebrew Grafana provisioning paths used by the running local service:

```text
/opt/homebrew/opt/grafana/share/grafana/conf/provisioning/datasources/prometheus.yml
/opt/homebrew/opt/grafana/share/grafana/conf/provisioning/dashboards/failure_prediction_dashboard.yml
/opt/homebrew/var/lib/grafana/dashboards/failure-prediction/failure_prediction_dashboard.json
```

Prometheus service config:

```text
/opt/homebrew/etc/prometheus.yml
/opt/homebrew/etc/prometheus.args
```

## Start The Prediction API

Run this from the project root:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Keep this Terminal window open. Prometheus scrapes this process, so closing it will eventually make Grafana panels show no data.

Verify API health:

```zsh
curl -s http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok","model":"lstm"}
```

Seed metrics with a prediction:

```zsh
curl -X POST http://127.0.0.1:8000/predict/from-feature-store/755686677250
```

Verify exported metrics:

```zsh
curl -s http://127.0.0.1:8000/metrics
```

Useful metrics to look for:

```text
cpu_usage_percent
memory_usage_percent
network_usage_percent
disk_usage_percent
prediction_count_total
failure_risk_score
prediction_latency_ms_bucket
high_risk_machines
critical_alerts_total
predicted_failures_total
missing_feature_count
feature_pipeline_runtime
```

## Start Prometheus

Install Prometheus if it is not installed:

```zsh
brew install prometheus
```

Copy the project scrape config into the Homebrew Prometheus config path:

```zsh
cp monitoring/prometheus.yml /opt/homebrew/etc/prometheus.yml
```

Start Prometheus:

```zsh
brew services start prometheus
```

Prometheus scrape config:

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: failure-prediction-api
    metrics_path: /metrics
    static_configs:
      - targets:
          - localhost:8000
```

Check readiness:

```zsh
curl -i http://127.0.0.1:9090/-/ready
```

Check target health:

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/targets'
```

Expected target status:

```text
job: failure-prediction-api
scrapeUrl: http://localhost:8000/metrics
health: up
lastError: ""
```

Check a metric directly:

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/query?query=failure_risk_score'
curl -s 'http://127.0.0.1:9090/api/v1/query?query=sum(prediction_count_total)'
curl -s 'http://127.0.0.1:9090/api/v1/query?query=cpu_usage_percent'
```

## Grafana Provisioning

The Grafana datasource is provisioned with UID:

```text
prometheus
```

Datasource file:

```text
monitoring/grafana/provisioning/datasources/prometheus.yml
```

Dashboard provider file:

```text
monitoring/grafana/provisioning/dashboards/failure_prediction_dashboard.yml
```

Dashboard JSON:

```text
monitoring/grafana/failure_prediction_dashboard.json
```

The dashboard is provisioned as:

```text
Folder: Cloud Failure Prediction
Dashboard: Cloud Infrastructure Failure Prediction
Dashboard route UID: cloud-infra-failure-prediction
```

Restart Grafana after provisioning changes:

```zsh
launchctl kickstart -k gui/501/homebrew.mxcl.grafana
```

Verify Grafana is listening:

```zsh
lsof -nP -iTCP:3000 -sTCP:LISTEN
```

## Why Grafana Showed "No Data"

The dashboard loaded correctly, but Grafana had no values because the data path was incomplete.

Root causes found:

```text
1. Prometheus was not installed/running on port 9090.
2. The FastAPI prediction API was not consistently running on port 8000.
3. Prometheus had no scraped prediction values until at least one prediction request was made.
4. Some dashboard panels queried counter names without the Prometheus `_total` suffix.
```

Fixed dashboard query names:

| Old Query | Correct Query |
|---|---|
| `sum(prediction_count)` | `sum(prediction_count_total)` |
| `sum(rate(prediction_count[5m])) by (risk_label)` | `sum(rate(prediction_count_total[5m])) by (risk_label)` |
| `critical_alerts` | `critical_alerts_total` |
| `predicted_failures` | `predicted_failures_total` |
| `sum(increase(prediction_count[1h])) by (risk_label)` | `sum(increase(prediction_count_total[1h])) by (risk_label)` |

## Debugging Checklist

### 1. API Not Running

Symptom:

```text
Prometheus target is down or curl to :8000 fails.
```

Check:

```zsh
lsof -nP -iTCP:8000 -sTCP:LISTEN
curl -s http://127.0.0.1:8000/health
```

Fix:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### 2. Metrics Exist But Grafana Still Shows No Data

Check Prometheus directly:

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/query?query=failure_risk_score'
```

If Prometheus returns an empty result, seed the API:

```zsh
curl -X POST http://127.0.0.1:8000/predict/from-feature-store/755686677250
```

Wait one scrape interval, usually 15 seconds.

### 3. Prometheus Not Ready

Check:

```zsh
curl -i http://127.0.0.1:9090/-/ready
tail -n 120 /opt/homebrew/var/log/prometheus.err.log
```

Prometheus may briefly return `Service Unavailable` while loading config. Wait until the log says:

```text
Server is ready to receive web requests.
```

### 4. Grafana Dashboard Not Visible

Check provisioning:

```zsh
tail -n 120 /opt/homebrew/var/log/grafana/grafana.log
```

Useful database checks:

```zsh
sqlite3 /opt/homebrew/var/lib/grafana/grafana.db \
  "select uid,name,type,url from data_source;"
```

```zsh
sqlite3 /opt/homebrew/var/lib/grafana/grafana.db \
  "select name, folder from resource where resource='dashboards';"
```

Expected datasource:

```text
prometheus|Prometheus|prometheus|http://localhost:9090
```

Expected dashboard resource:

```text
cloud-infra-failure-prediction
```

### 5. Network And Disk Panels Are Zero

This is expected for the current Kaggle dataset. The API exposes:

```text
network_usage_percent
disk_usage_percent
```

but the dataset does not contain real network or disk telemetry, so these gauges default to `0.0` unless those fields are supplied in a prediction request.

## Current Verified State

The working monitoring state verified locally:

```text
FastAPI API: running on 127.0.0.1:8000
Prometheus: running on 127.0.0.1:9090
Grafana: running on localhost:3000
Prometheus target: failure-prediction-api is up
Dashboard: Cloud Infrastructure Failure Prediction
```

Verified Prometheus queries:

```text
sum(prediction_count_total)
failure_risk_score
cpu_usage_percent
memory_usage_percent
feature_pipeline_runtime
```
