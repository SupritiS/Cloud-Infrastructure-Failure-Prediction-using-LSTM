"""Train baseline failure prediction models on the feature store.

Models:
- Logistic Regression
- Random Forest
- XGBoost

Run from the project root:

    python src/training/train_baselines.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install xgboost before running this script.") from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEATURE_STORE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_store" / "borg_feature_store.csv"
)
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "baselines"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "models" / "baseline_model_report.json"

TARGET_COLUMN = "failed"

# Avoid identifiers and target-derived history in first benchmarks. Keeping the
# feature set conservative makes model scores easier to trust.
DEFAULT_DROP_COLUMNS = [
    "failed",
    "machine_id",
    "collection_id",
    "instance_index",
    "user_frequency",
    "collection_name_frequency",
    "collection_logical_name_frequency",
    "machine_previous_failure_count",
    "machine_previous_failure_rate",
]


def load_feature_store(path: Path, sample_rows: int | None) -> pd.DataFrame:
    if sample_rows:
        return pd.read_csv(path, nrows=sample_rows)
    return pd.read_csv(path)


def make_time_split(
    df: pd.DataFrame,
    train_fraction: float,
    validation_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values("time").reset_index(drop=True)
    train_end = int(len(df) * train_fraction)
    validation_end = int(len(df) * (train_fraction + validation_fraction))

    train_df = df.iloc[:train_end]
    validation_df = df.iloc[train_end:validation_end]
    test_df = df.iloc[validation_end:]
    return train_df, validation_df, test_df


def split_features_and_target(
    df: pd.DataFrame,
    drop_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    y = df[TARGET_COLUMN].astype(int)
    columns_to_drop = [column for column in drop_columns if column in df.columns]
    X = df.drop(columns=columns_to_drop)
    X = X.select_dtypes(include=["number"]).fillna(0)
    return X, y


def build_models(random_state: int, scale_pos_weight: float) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def evaluate_model(model: object, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    predictions = model.predict(X)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]
    else:
        probabilities = predictions

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
    }


def train_baselines(
    feature_store_path: Path,
    model_dir: Path,
    report_path: Path,
    sample_rows: int | None,
    random_state: int,
) -> dict[str, object]:
    df = load_feature_store(feature_store_path, sample_rows=sample_rows)
    train_df, validation_df, test_df = make_time_split(
        df,
        train_fraction=0.70,
        validation_fraction=0.15,
    )

    X_train, y_train = split_features_and_target(train_df, DEFAULT_DROP_COLUMNS)
    X_validation, y_validation = split_features_and_target(validation_df, DEFAULT_DROP_COLUMNS)
    X_test, y_test = split_features_and_target(test_df, DEFAULT_DROP_COLUMNS)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count if positive_count else 1.0

    models = build_models(random_state=random_state, scale_pos_weight=scale_pos_weight)
    model_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {
        "feature_store_path": str(feature_store_path),
        "sample_rows": sample_rows,
        "target_column": TARGET_COLUMN,
        "feature_count": int(X_train.shape[1]),
        "features": list(X_train.columns),
        "split": {
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(validation_df)),
            "test_rows": int(len(test_df)),
            "train_positive_rate": float(y_train.mean()),
            "validation_positive_rate": float(y_validation.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
        "models": {},
    }

    best_model_name = None
    best_validation_auc = -1.0

    for model_name, model in models.items():
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)

        validation_metrics = evaluate_model(model, X_validation, y_validation)
        test_metrics = evaluate_model(model, X_test, y_test)

        model_path = model_dir / f"{model_name}.joblib"
        joblib.dump(model, model_path)

        report["models"][model_name] = {
            "model_path": str(model_path),
            "validation": validation_metrics,
            "test": test_metrics,
        }

        if validation_metrics["roc_auc"] > best_validation_auc:
            best_validation_auc = validation_metrics["roc_auc"]
            best_model_name = model_name

    report["best_model_by_validation_roc_auc"] = best_model_name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train baseline ML models.")
    parser.add_argument("--feature-store", type=Path, default=DEFAULT_FEATURE_STORE_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=120_000,
        help="Rows to use for quick iteration. Use 0 for the full feature store.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    sample_rows = None if args.sample_rows == 0 else args.sample_rows
    report = train_baselines(
        feature_store_path=args.feature_store,
        model_dir=args.model_dir,
        report_path=args.report,
        sample_rows=sample_rows,
        random_state=args.random_state,
    )

    print(json.dumps(report["models"], indent=2))
    print(f"Best model: {report['best_model_by_validation_roc_auc']}")
    print(f"Saved report to: {args.report}")


if __name__ == "__main__":
    main()
