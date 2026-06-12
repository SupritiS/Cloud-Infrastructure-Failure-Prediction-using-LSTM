"""Prediction API for cloud infrastructure failure prediction.

Run from the project root:

    uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.training.train_lstm import FailureLSTM


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_REPORT_PATH = PROJECT_ROOT / "models" / "baseline_model_report.json"
LSTM_REPORT_PATH = PROJECT_ROOT / "models" / "lstm_model_report.json"
MODEL_PATH = PROJECT_ROOT / "models" / "lstm_failure_model.pt"
SCALER_PATH = PROJECT_ROOT / "models" / "lstm_feature_scaler.joblib"
FEATURE_STORE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_store" / "borg_feature_store.csv"
)

REQUEST_COUNT = Counter(
    "failure_prediction_requests_total",
    "Total API requests.",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "failure_prediction_request_latency_seconds",
    "API request latency in seconds.",
    ["endpoint"],
)
PREDICTION_COUNT = Counter(
    "failure_prediction_predictions_total",
    "Total predictions by risk label.",
    ["risk_label"],
)
PREDICTION_PROBABILITY = Gauge(
    "failure_prediction_latest_probability",
    "Latest predicted failure probability.",
)
CPU_USAGE_PERCENT = Gauge(
    "cpu_usage_percent",
    "Latest average CPU usage percent from the prediction sequence.",
)
MEMORY_USAGE_PERCENT = Gauge(
    "memory_usage_percent",
    "Latest average memory usage percent from the prediction sequence.",
)
NETWORK_USAGE_PERCENT = Gauge(
    "network_usage_percent",
    "Latest network usage percent. Current dataset does not include network telemetry.",
)
DISK_USAGE_PERCENT = Gauge(
    "disk_usage_percent",
    "Latest disk usage percent. Current dataset does not include disk telemetry.",
)
PREDICTION_COUNT_METRIC = Counter(
    "prediction_count",
    "Total number of generated predictions.",
    ["risk_label"],
)
FAILURE_RISK_SCORE = Gauge(
    "failure_risk_score",
    "Latest predicted failure risk score.",
)
PREDICTION_LATENCY_MS = Histogram(
    "prediction_latency_ms",
    "Prediction latency in milliseconds.",
    ["endpoint"],
)
HIGH_RISK_MACHINES = Gauge(
    "high_risk_machines",
    "Current count of high-risk machine or collection predictions.",
)
CRITICAL_ALERTS = Counter(
    "critical_alerts",
    "Critical alerts created by high-risk predictions.",
)
PREDICTED_FAILURES = Counter(
    "predicted_failures",
    "Total number of predictions classified as likely failures.",
)
MISSING_FEATURE_COUNT = Gauge(
    "missing_feature_count",
    "Number of missing expected features in the latest request.",
)
FEATURE_PIPELINE_RUNTIME = Gauge(
    "feature_pipeline_runtime",
    "Latest feature preparation runtime in seconds.",
)
MODEL_INFO = Gauge(
    "failure_prediction_model_info",
    "Loaded model metadata.",
    ["model_type", "sequence_length", "group_column"],
)


class PredictionRequest(BaseModel):
    sequence: list[dict[str, float | int | None]] = Field(
        ...,
        description="Ordered sequence of feature rows. Missing feature values are filled with 0.",
    )


class PredictionResponse(BaseModel):
    failure_probability: float
    risk_label: str
    threshold: float
    sequence_length: int
    model_type: str


class ModelBundle:
    def __init__(self) -> None:
        self.baseline_report = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
        self.lstm_report = json.loads(LSTM_REPORT_PATH.read_text(encoding="utf-8"))
        self.feature_columns = self.baseline_report["features"]
        self.sequence_length = int(self.lstm_report["sequence_length"])
        self.group_column = self.lstm_report["group_column"]
        self.scaler = joblib.load(SCALER_PATH)
        self.device = torch.device("cpu")
        self.model = FailureLSTM(
            input_size=len(self.feature_columns),
            hidden_size=64,
            num_layers=1,
            dropout=0.2,
        ).to(self.device)
        state_dict = torch.load(MODEL_PATH, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def prepare_sequence(self, sequence: list[dict[str, Any]]) -> tuple[np.ndarray, int, pd.DataFrame]:
        if len(sequence) != self.sequence_length:
            raise ValueError(
                f"Expected exactly {self.sequence_length} records, received {len(sequence)}."
            )

        frame = pd.DataFrame(sequence)
        missing_feature_count = sum(
            1 for column in self.feature_columns if column not in frame.columns
        )
        for column in self.feature_columns:
            if column not in frame.columns:
                frame[column] = 0.0

        frame = frame[self.feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        values = frame.to_numpy(dtype=np.float32)
        scaled_values = self.scaler.transform(values)
        return (
            scaled_values.reshape(1, self.sequence_length, len(self.feature_columns)),
            missing_feature_count,
            frame,
        )

    def predict_probability(self, sequence: list[dict[str, Any]]) -> tuple[float, int, pd.DataFrame]:
        model_input, missing_feature_count, frame = self.prepare_sequence(sequence)
        tensor = torch.tensor(model_input, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probability = torch.sigmoid(logits).cpu().item()
        return float(probability), missing_feature_count, frame


app = FastAPI(
    title="Cloud Infrastructure Failure Prediction API",
    version="1.0.0",
    description="LSTM-based API for predicting cloud infrastructure failure probability.",
)
model_bundle = ModelBundle()
MODEL_INFO.labels(
    model_type="lstm",
    sequence_length=str(model_bundle.sequence_length),
    group_column=model_bundle.group_column,
).set(1)


def risk_label(probability: float, threshold: float = 0.5) -> str:
    return "high_risk" if probability >= threshold else "healthy"


def update_business_and_infrastructure_metrics(
    probability: float,
    label: str,
    missing_features: int,
    frame: pd.DataFrame,
    feature_runtime_seconds: float,
) -> None:
    latest_row = frame.iloc[-1]
    CPU_USAGE_PERCENT.set(float(latest_row.get("average_cpus", 0.0)) * 100)
    MEMORY_USAGE_PERCENT.set(float(latest_row.get("average_memory", 0.0)) * 100)
    NETWORK_USAGE_PERCENT.set(float(latest_row.get("network_usage_percent", 0.0)))
    DISK_USAGE_PERCENT.set(float(latest_row.get("disk_usage_percent", 0.0)))
    FAILURE_RISK_SCORE.set(probability)
    MISSING_FEATURE_COUNT.set(missing_features)
    FEATURE_PIPELINE_RUNTIME.set(feature_runtime_seconds)
    if label == "high_risk":
        HIGH_RISK_MACHINES.inc()
        CRITICAL_ALERTS.inc()
        PREDICTED_FAILURES.inc()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "lstm"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return {
        "model_type": "lstm",
        "sequence_length": model_bundle.sequence_length,
        "group_column": model_bundle.group_column,
        "feature_count": len(model_bundle.feature_columns),
        "model_path": str(MODEL_PATH),
        "scaler_path": str(SCALER_PATH),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    start_time = time.perf_counter()
    feature_start_time = time.perf_counter()
    endpoint = "/predict"
    try:
        probability, missing_features, frame = model_bundle.predict_probability(request.sequence)
        feature_runtime_seconds = time.perf_counter() - feature_start_time
        label = risk_label(probability)
        REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        PREDICTION_COUNT.labels(risk_label=label).inc()
        PREDICTION_COUNT_METRIC.labels(risk_label=label).inc()
        PREDICTION_PROBABILITY.set(probability)
        update_business_and_infrastructure_metrics(
            probability=probability,
            label=label,
            missing_features=missing_features,
            frame=frame,
            feature_runtime_seconds=feature_runtime_seconds,
        )
        return PredictionResponse(
            failure_probability=probability,
            risk_label=label,
            threshold=0.5,
            sequence_length=model_bundle.sequence_length,
            model_type="lstm",
        )
    except ValueError as exc:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        latency_seconds = time.perf_counter() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency_seconds)
        PREDICTION_LATENCY_MS.labels(endpoint=endpoint).observe(latency_seconds * 1000)


@app.post("/predict/from-feature-store/{collection_id}", response_model=PredictionResponse)
def predict_from_feature_store(collection_id: int) -> PredictionResponse:
    start_time = time.perf_counter()
    feature_start_time = time.perf_counter()
    endpoint = "/predict/from-feature-store"
    try:
        use_columns = list(dict.fromkeys(model_bundle.feature_columns + ["collection_id", "time"]))
        df = pd.read_csv(FEATURE_STORE_PATH, usecols=use_columns)
        collection_df = df[df["collection_id"] == collection_id].sort_values("time")

        if len(collection_df) < model_bundle.sequence_length:
            raise ValueError(
                f"Collection {collection_id} has {len(collection_df)} records; "
                f"{model_bundle.sequence_length} are required."
            )

        sequence = (
            collection_df.tail(model_bundle.sequence_length)[model_bundle.feature_columns]
            .to_dict(orient="records")
        )
        probability, missing_features, frame = model_bundle.predict_probability(sequence)
        feature_runtime_seconds = time.perf_counter() - feature_start_time
        label = risk_label(probability)
        REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
        PREDICTION_COUNT.labels(risk_label=label).inc()
        PREDICTION_COUNT_METRIC.labels(risk_label=label).inc()
        PREDICTION_PROBABILITY.set(probability)
        update_business_and_infrastructure_metrics(
            probability=probability,
            label=label,
            missing_features=missing_features,
            frame=frame,
            feature_runtime_seconds=feature_runtime_seconds,
        )
        return PredictionResponse(
            failure_probability=probability,
            risk_label=label,
            threshold=0.5,
            sequence_length=model_bundle.sequence_length,
            model_type="lstm",
        )
    except ValueError as exc:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        latency_seconds = time.perf_counter() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency_seconds)
        PREDICTION_LATENCY_MS.labels(endpoint=endpoint).observe(latency_seconds * 1000)


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
