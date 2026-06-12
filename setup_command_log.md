# Project Setup Command Log

Project directory:

```zsh
/Users/supriti/Documents/Cloud Infrastructure Failure Prediction using LSTM
```

## Python Virtual Environment

```zsh
python3 -m venv .venv
```

```zsh
.venv/bin/python --version
# Python 3.13.9
```

## Git Repository Checks

```zsh
git status --short
```

```zsh
git branch --show-current
# main
```

```zsh
git remote -v
# no remote configured yet
```

```zsh
git rev-parse --show-toplevel
# /Users/supriti/Documents/Cloud Infrastructure Failure Prediction using LSTM
```

```zsh
git log --oneline -1
# fatal: your current branch 'main' does not have any commits yet
```

```zsh
command -v gh
# gh not installed / not found
```

```zsh
git status --short
```

```zsh
rg --files -g '!.git' -g '!.venv'
```

```zsh
ls -la
```

## Gitignore

Created `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
.DS_Store
```

## Initial Commit

```zsh
git add .gitignore
```

```zsh
git commit -m "Initial commit"
# [main (root-commit) 64d8c98] Initial commit
```

## GitHub Remote Setup

Initially added remote with username `Supriti`:

```zsh
git remote add origin https://github.com/Supriti/Cloud-Infrastructure-Failure-Prediction-using-LSTM.git
```

Tried HTTPS push:

```zsh
git push -u origin main
# fatal: could not read Username for 'https://github.com': Device not configured
```

Updated username to `SupritiS`:

```zsh
git remote set-url origin https://github.com/SupritiS/Cloud-Infrastructure-Failure-Prediction-using-LSTM.git
```

```zsh
git config user.name SupritiS
```

## SSH Authentication Setup

Checked SSH setup:

```zsh
ls -la ~/.ssh
# /Users/supriti/.ssh: No such file or directory
```

Created SSH folder and key:

```zsh
mkdir -p ~/.ssh
```

```zsh
ssh-keygen -t ed25519 -C SupritiS@users.noreply.github.com -f ~/.ssh/id_ed25519 -N ''
```

Changed remote to SSH:

```zsh
git remote set-url origin git@github.com:SupritiS/Cloud-Infrastructure-Failure-Prediction-using-LSTM.git
```

Printed public SSH key:

```zsh
cat ~/.ssh/id_ed25519.pub
```

Verified remote:

```zsh
git remote -v
# origin git@github.com:SupritiS/Cloud-Infrastructure-Failure-Prediction-using-LSTM.git (fetch)
# origin git@github.com:SupritiS/Cloud-Infrastructure-Failure-Prediction-using-LSTM.git (push)
```

## Push Attempts

First SSH push attempt:

```zsh
git push -u origin main
# Host key verification failed.
```

Added GitHub to SSH known hosts:

```zsh
ssh-keyscan github.com >> ~/.ssh/known_hosts
```

Second push attempt before repo/key was ready:

```zsh
git push -u origin main
# ERROR: Repository not found.
```

Final successful push:

```zsh
git push -u origin main
# To github.com:SupritiS/Cloud-Infrastructure-Failure-Prediction-using-LSTM.git
#  * [new branch]      main -> main
# branch 'main' set up to track 'origin/main'.
```

## Project Folder Structure

Created the requested project directories:

```zsh
mkdir -p data/raw data/processed notebooks src/preprocessing src/training src/api src/inference models
```

Added `.gitkeep` files so Git can track empty directories:

```text
data/raw/.gitkeep
data/processed/.gitkeep
notebooks/.gitkeep
src/preprocessing/.gitkeep
src/training/.gitkeep
src/api/.gitkeep
src/inference/.gitkeep
models/.gitkeep
```

Created starter project files:

```text
requirements.txt
README.md
```

Verified project tree:

```zsh
find . -maxdepth 3 -not -path './.git/*' -not -path './.venv/*' | sort
```

## Python Dependencies

Initial install attempt inside the sandbox:

```zsh
.venv/bin/pip install pandas numpy matplotlib scikit-learn torch jupyter fastapi uvicorn mlflow
# Failed because the sandbox could not reach PyPI.
```

Retried with network access:

```zsh
.venv/bin/pip install pandas numpy matplotlib scikit-learn torch jupyter fastapi uvicorn mlflow
# Successfully installed requested packages and dependencies.
```

Checked package versions:

```zsh
.venv/bin/python -m pip show pandas numpy matplotlib scikit-learn torch jupyter fastapi uvicorn mlflow
```

Updated `requirements.txt`:

```text
pandas==2.3.3
numpy==2.4.6
matplotlib==3.10.9
scikit-learn==1.8.0
torch==2.12.0
jupyter==1.1.1
fastapi==0.136.3
uvicorn==0.48.0
mlflow==3.12.0
```

Verified imports:

```zsh
.venv/bin/python -c "import pandas, numpy, matplotlib, sklearn, torch, jupyter, fastapi, uvicorn, mlflow; print('imports ok')"
# imports ok
```

Matplotlib warning during import:

```text
/Users/supriti/.matplotlib is not a writable directory
Matplotlib created a temporary cache directory.
```

## Kaggle Dataset Download

Searched for the Kaggle dataset and identified this source:

```text
https://www.kaggle.com/datasets/derrickmwiti/google-2019-cluster-sample
```

Checked whether Kaggle CLI and credentials existed:

```zsh
.venv/bin/python -m pip show kaggle
# Package not found
```

```zsh
ls -la ~/.kaggle
# /Users/supriti/.kaggle: No such file or directory
```

```zsh
command -v kaggle
# kaggle not found
```

Installed Kaggle CLI:

```zsh
.venv/bin/pip install kaggle
# Successfully installed kaggle and dependencies.
```

Downloaded and unzipped the Google 2019 Cluster sample dataset into `data/raw/`:

```zsh
.venv/bin/kaggle datasets download -d derrickmwiti/google-2019-cluster-sample -p data/raw --unzip
# Downloaded google-2019-cluster-sample.zip and extracted it.
```

Verified downloaded files:

```zsh
find data/raw -maxdepth 2 -type f | sort
# data/raw/.gitkeep
# data/raw/borg_traces_data.csv
```

Checked raw data size:

```zsh
du -sh data/raw
# 313M data/raw
```

Checked Git status:

```zsh
git status --short
# ?? README.md
# ?? data/
# ?? models/
# ?? notebooks/
# ?? requirements.txt
# ?? setup_command_log.md
# ?? src/
```

## Monitoring Setup: Grafana, Prometheus, and API Metrics

Installed Grafana with Homebrew and verified the version:

```zsh
brew install grafana
```

```zsh
grafana server -v
# Version 13.0.2
```

Started Grafana:

```zsh
brew services start grafana
```

Verified Grafana was listening:

```zsh
lsof -nP -iTCP:3000 -sTCP:LISTEN
# grafana ... TCP *:3000 (LISTEN)
```

Created Grafana dashboard and provisioning files:

```text
monitoring/grafana/failure_prediction_dashboard.json
monitoring/grafana/provisioning/dashboards/failure_prediction_dashboard.yml
monitoring/grafana/provisioning/datasources/prometheus.yml
```

Copied dashboard provisioning files into Grafana's active Homebrew provisioning paths:

```zsh
cp monitoring/grafana/provisioning/dashboards/failure_prediction_dashboard.yml /opt/homebrew/opt/grafana/share/grafana/conf/provisioning/dashboards/failure_prediction_dashboard.yml
```

```zsh
cp monitoring/grafana/provisioning/datasources/prometheus.yml /opt/homebrew/opt/grafana/share/grafana/conf/provisioning/datasources/prometheus.yml
```

```zsh
cp monitoring/grafana/failure_prediction_dashboard.json /opt/homebrew/var/lib/grafana/dashboards/failure-prediction/failure_prediction_dashboard.json
```

Restarted Grafana after provisioning:

```zsh
launchctl kickstart -k gui/501/homebrew.mxcl.grafana
```

Verified Grafana datasource provisioning:

```zsh
sqlite3 /opt/homebrew/var/lib/grafana/grafana.db "select uid,name,type,url from data_source;"
# prometheus|Prometheus|prometheus|http://localhost:9090
```

Verified dashboard provisioning in Grafana's resource table:

```zsh
sqlite3 /opt/homebrew/var/lib/grafana/grafana.db "select name, folder from resource where resource='dashboards';"
# cloud-infra-failure-prediction|...
```

Installed Prometheus:

```zsh
brew install prometheus
```

Copied the project scrape configuration:

```zsh
cp monitoring/prometheus.yml /opt/homebrew/etc/prometheus.yml
```

Started Prometheus:

```zsh
brew services start prometheus
```

Verified Prometheus was listening:

```zsh
lsof -nP -iTCP:9090 -sTCP:LISTEN
# prometheus ... TCP 127.0.0.1:9090 (LISTEN)
```

Verified Prometheus readiness:

```zsh
curl -i http://127.0.0.1:9090/-/ready
# Prometheus Server is Ready.
```

Started the FastAPI prediction API:

```zsh
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Verified API health:

```zsh
curl -s http://127.0.0.1:8000/health
# {"status":"ok","model":"lstm"}
```

Generated a test prediction to populate dashboard metrics:

```zsh
curl -X POST http://127.0.0.1:8000/predict/from-feature-store/755686677250
# {"failure_probability":0.00026757872547023,"risk_label":"healthy","threshold":0.5,"sequence_length":24,"model_type":"lstm"}
```

Verified Prometheus target health:

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/targets'
# failure-prediction-api health: up
```

Verified dashboard metric queries:

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/query?query=sum(prediction_count_total)'
```

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/query?query=failure_risk_score'
```

```zsh
curl -s 'http://127.0.0.1:9090/api/v1/query?query=cpu_usage_percent'
```

Fixed Grafana dashboard queries to match Prometheus counter naming:

```text
prediction_count -> prediction_count_total
critical_alerts -> critical_alerts_total
predicted_failures -> predicted_failures_total
```

Created the monitoring setup and debugging guide:

```text
monitoring_setup_debugging.md
```
