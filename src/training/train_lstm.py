"""Train an LSTM failure prediction model from feature-store sequences.

This is intended after the baseline models are working.

Run from the project root:

    python src/training/train_lstm.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_STORE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_store" / "borg_feature_store.csv"
)
DEFAULT_BASELINE_REPORT = PROJECT_ROOT / "models" / "baseline_model_report.json"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "lstm_failure_model.pt"
DEFAULT_SCALER_PATH = PROJECT_ROOT / "models" / "lstm_feature_scaler.joblib"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "models" / "lstm_model_report.json"

TARGET_COLUMN = "failed"


class FailureLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last_step = output[:, -1, :]
        return self.classifier(last_step).squeeze(-1)


def load_feature_columns(report_path: Path) -> list[str]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return report["features"]


def make_sequences(
    df: pd.DataFrame,
    feature_columns: list[str],
    sequence_length: int,
    max_sequences: int | None,
    group_column: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sequences = []
    targets = []
    sequence_end_times = []

    df = df.sort_values([group_column, "time"])
    for _, group_df in df.groupby(group_column, sort=False):
        group_df = group_df.sort_values("time")
        values = group_df[feature_columns].to_numpy(dtype=np.float32)
        labels = group_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
        times = group_df["time"].to_numpy()

        if len(group_df) < sequence_length:
            continue

        for end_index in range(sequence_length, len(group_df) + 1):
            start_index = end_index - sequence_length
            sequences.append(values[start_index:end_index])
            targets.append(labels[end_index - 1])
            sequence_end_times.append(times[end_index - 1])

            if max_sequences and len(sequences) >= max_sequences:
                return (
                    np.array(sequences, dtype=np.float32),
                    np.array(targets, dtype=np.float32),
                    np.array(sequence_end_times),
                )

    return (
        np.array(sequences, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(sequence_end_times),
    )


def make_time_ordered_split(
    X: np.ndarray,
    y: np.ndarray,
    sequence_end_times: np.ndarray,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(sequence_end_times)
    X = X[order]
    y = y[order]

    train_end = int(len(X) * train_fraction)
    validation_end = int(len(X) * (train_fraction + validation_fraction))

    return (
        X[:train_end],
        y[:train_end],
        X[train_end:validation_end],
        y[train_end:validation_end],
        X[validation_end:],
        y[validation_end:],
    )


def scale_sequence_features(
    X_train: np.ndarray,
    X_validation: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    n_train, sequence_length, feature_count = X_train.shape

    X_train_2d = X_train.reshape(-1, feature_count)
    scaler.fit(X_train_2d)

    def transform(values: np.ndarray) -> np.ndarray:
        rows, steps, features = values.shape
        return scaler.transform(values.reshape(-1, features)).reshape(rows, steps, features)

    return transform(X_train), transform(X_validation), transform(X_test), scaler


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    probabilities = []
    targets = []

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            logits = model(batch_X)
            batch_probabilities = torch.sigmoid(logits).cpu().numpy()
            probabilities.extend(batch_probabilities.tolist())
            targets.extend(batch_y.numpy().tolist())

    y_true = np.array(targets)
    y_probability = np.array(probabilities)
    y_pred = (y_probability >= 0.5).astype(int)

    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_probability),
    }


def train_lstm(
    feature_store_path: Path,
    baseline_report_path: Path,
    model_path: Path,
    scaler_path: Path,
    report_path: Path,
    sequence_length: int,
    max_sequences: int | None,
    epochs: int,
    batch_size: int,
    group_column: str,
) -> dict[str, object]:
    feature_columns = load_feature_columns(baseline_report_path)
    use_columns = list(dict.fromkeys(feature_columns + [TARGET_COLUMN, group_column, "time"]))
    df = pd.read_csv(feature_store_path, usecols=use_columns)

    X, y, sequence_end_times = make_sequences(
        df=df,
        feature_columns=feature_columns,
        sequence_length=sequence_length,
        max_sequences=max_sequences,
        group_column=group_column,
    )

    if len(X) == 0:
        raise ValueError(
            "No sequences were created. Reduce sequence_length or choose a group column with more records."
        )

    X_train, y_train, X_validation, y_validation, X_test, y_test = make_time_ordered_split(
        X,
        y,
        sequence_end_times,
    )
    X_train, X_validation, X_test, scaler = scale_sequence_features(
        X_train,
        X_validation,
        X_test,
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.tensor(X_validation), torch.tensor(y_validation)),
        batch_size=batch_size,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
        batch_size=batch_size,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FailureLSTM(
        input_size=X_train.shape[2],
        hidden_size=64,
        num_layers=1,
        dropout=0.2,
    ).to(device)

    positive_count = float((y_train == 1).sum())
    negative_count = float((y_train == 0).sum())
    pos_weight = torch.tensor([negative_count / positive_count if positive_count else 1.0]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_X)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        validation_metrics = evaluate(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(epoch_losses)),
                "validation": validation_metrics,
            }
        )
        print(f"Epoch {epoch}: loss={history[-1]['train_loss']:.4f}, validation_auc={validation_metrics['roc_auc']:.4f}")

    test_metrics = evaluate(model, test_loader, device)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)

    report = {
        "feature_store_path": str(feature_store_path),
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "sequence_length": sequence_length,
        "group_column": group_column,
        "max_sequences": max_sequences,
        "feature_count": int(X_train.shape[2]),
        "sequence_count": int(len(X)),
        "split": {
            "train_sequences": int(len(X_train)),
            "validation_sequences": int(len(X_validation)),
            "test_sequences": int(len(X_test)),
        },
        "history": history,
        "test": test_metrics,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an LSTM on feature-store sequences.")
    parser.add_argument("--feature-store", type=Path, default=DEFAULT_FEATURE_STORE_PATH)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--sequence-length", type=int, default=24)
    parser.add_argument("--group-column", type=str, default="collection_id")
    parser.add_argument("--max-sequences", type=int, default=80_000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    max_sequences = None if args.max_sequences == 0 else args.max_sequences
    report = train_lstm(
        feature_store_path=args.feature_store,
        baseline_report_path=args.baseline_report,
        model_path=args.model,
        scaler_path=args.scaler,
        report_path=args.report,
        sequence_length=args.sequence_length,
        max_sequences=max_sequences,
        epochs=args.epochs,
        batch_size=args.batch_size,
        group_column=args.group_column,
    )
    print(json.dumps(report["test"], indent=2))
    print(f"Saved LSTM report to: {args.report}")


if __name__ == "__main__":
    main()
