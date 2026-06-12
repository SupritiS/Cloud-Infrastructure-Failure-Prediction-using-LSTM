"""Build a feature store table from the preprocessed Google cluster dataset.

Run from the project root:

    python src/features/build_feature_store.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "borg_traces_preprocessed.csv"
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_store" / "borg_feature_store.csv"
)
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_store" / "feature_store_metadata.json"
)

ENTITY_COLUMNS = [
    "machine_id",
    "collection_id",
    "instance_index",
    "cluster",
]

TARGET_COLUMN = "failed"

HIGH_CARDINALITY_COLUMNS = [
    "user",
    "collection_name",
    "collection_logical_name",
    "constraint",
    "start_after_collection_ids",
]

ROLLING_METRICS = [
    "average_cpus",
    "maximum_cpus",
    "average_memory",
    "maximum_memory",
    "assigned_memory",
    "page_cache_memory",
]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two series and replace invalid results with 0."""
    result = numerator.astype(float).div(denominator.astype(float).replace(0, np.nan))
    return result.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_resource_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create resource pressure and utilization features."""
    df["cpu_request_to_average_ratio"] = safe_divide(
        df["requested_cpus"], df["average_cpus"]
    )
    df["cpu_average_to_request_ratio"] = safe_divide(
        df["average_cpus"], df["requested_cpus"]
    )
    df["cpu_max_to_request_ratio"] = safe_divide(df["maximum_cpus"], df["requested_cpus"])
    df["cpu_max_to_average_ratio"] = safe_divide(df["maximum_cpus"], df["average_cpus"])

    df["memory_request_to_average_ratio"] = safe_divide(
        df["requested_memory"], df["average_memory"]
    )
    df["memory_average_to_request_ratio"] = safe_divide(
        df["average_memory"], df["requested_memory"]
    )
    df["memory_max_to_request_ratio"] = safe_divide(
        df["maximum_memory"], df["requested_memory"]
    )
    df["memory_max_to_average_ratio"] = safe_divide(
        df["maximum_memory"], df["average_memory"]
    )

    df["assigned_to_requested_memory_ratio"] = safe_divide(
        df["assigned_memory"], df["requested_memory"]
    )
    df["page_cache_to_assigned_memory_ratio"] = safe_divide(
        df["page_cache_memory"], df["assigned_memory"]
    )

    return df


def add_cpu_distribution_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features from CPU percentile distributions."""
    df["cpu_p90_to_median_ratio"] = safe_divide(df["cpu_usage_p90"], df["cpu_usage_p50"])
    df["cpu_max_to_p90_ratio"] = safe_divide(df["cpu_usage_max"], df["cpu_usage_p90"])
    df["cpu_tail_p99_to_p90_ratio"] = safe_divide(
        df["tail_cpu_usage_p99"], df["cpu_usage_p90"]
    )
    df["cpu_iqr"] = df["cpu_usage_p80"] - df["cpu_usage_p20"]
    df["cpu_tail_spread"] = df["tail_cpu_usage_p99"] - df["tail_cpu_usage_p91"]
    df["cpu_full_range"] = df["cpu_usage_max"] - df["cpu_usage_min"]

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create trace-relative time features."""
    df["time_seconds"] = df["time"] / 1_000_000
    df["time_hours"] = df["time_seconds"] / 3600
    df["hour_from_start"] = df["time_hours"].astype(int)
    df["day_from_start"] = (df["time_hours"] // 24).astype(int)
    df["hour_of_day"] = df["hour_from_start"] % 24
    df["measurement_duration_seconds"] = df["measurement_duration"] / 1_000_000
    return df


def add_machine_rolling_features(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Create rolling mean, std, and lag features per machine."""
    df = df.sort_values(["machine_id", "time", "collection_id", "instance_index"]).copy()

    for metric in ROLLING_METRICS:
        if metric not in df.columns:
            continue

        grouped = df.groupby("machine_id", sort=False)[metric]
        df[f"{metric}_lag_1"] = grouped.shift(1).fillna(0)
        df[f"{metric}_rolling_mean_{window}"] = grouped.transform(
            lambda values: values.rolling(window=window, min_periods=1).mean()
        )
        df[f"{metric}_rolling_std_{window}"] = (
            grouped.transform(lambda values: values.rolling(window=window, min_periods=2).std())
            .fillna(0)
        )
        df[f"{metric}_delta_from_lag_1"] = df[metric] - df[f"{metric}_lag_1"]

    return df


def add_machine_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create historical machine-level failure and event-volume features."""
    df = df.sort_values(["machine_id", "time", "collection_id", "instance_index"]).copy()

    grouped_failed = df.groupby("machine_id", sort=False)[TARGET_COLUMN]
    previous_failures = grouped_failed.cumsum() - df[TARGET_COLUMN]
    previous_records = df.groupby("machine_id", sort=False).cumcount()

    df["machine_previous_failure_count"] = previous_failures
    df["machine_previous_record_count"] = previous_records
    df["machine_previous_failure_rate"] = safe_divide(
        df["machine_previous_failure_count"], df["machine_previous_record_count"]
    )

    return df


def add_frequency_encoding_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode high-cardinality categorical columns by frequency."""
    total_rows = len(df)
    for column in HIGH_CARDINALITY_COLUMNS:
        if column not in df.columns:
            continue
        frequencies = df[column].value_counts(dropna=False) / total_rows
        df[f"{column}_frequency"] = df[column].map(frequencies).fillna(0)

    return df


def drop_non_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop raw text columns after feature extraction."""
    columns_to_drop = [column for column in HIGH_CARDINALITY_COLUMNS if column in df.columns]
    return df.drop(columns=columns_to_drop)


def build_feature_store(
    input_path: Path,
    output_path: Path,
    metadata_path: Path,
    rolling_window: int = 10,
) -> pd.DataFrame:
    """Build and save the feature-store table."""
    df = pd.read_csv(input_path)
    original_columns = list(df.columns)

    df = add_resource_ratio_features(df)
    df = add_cpu_distribution_features(df)
    df = add_time_features(df)
    df = add_machine_rolling_features(df, window=rolling_window)
    df = add_machine_history_features(df)
    df = add_frequency_encoding_features(df)
    df = drop_non_model_columns(df)

    df = df.sort_values(["machine_id", "time", "collection_id", "instance_index"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    metadata = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "target_column": TARGET_COLUMN,
        "entity_columns": ENTITY_COLUMNS,
        "rolling_window_records": rolling_window,
        "original_column_count": len(original_columns),
        "generated_column_count": int(df.shape[1] - len(original_columns)),
        "feature_columns": [column for column in df.columns if column != TARGET_COLUMN],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a feature-store table from the preprocessed dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=10,
        help="Number of previous records to use for rolling features.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    feature_store = build_feature_store(
        input_path=args.input,
        output_path=args.output,
        metadata_path=args.metadata,
        rolling_window=args.rolling_window,
    )

    print(f"Feature-store rows: {feature_store.shape[0]:,}")
    print(f"Feature-store columns: {feature_store.shape[1]:,}")
    print(f"Saved feature store to: {args.output}")
    print(f"Saved metadata to: {args.metadata}")


if __name__ == "__main__":
    main()
