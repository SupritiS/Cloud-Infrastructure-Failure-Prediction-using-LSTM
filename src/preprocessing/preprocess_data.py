"""Preprocess the raw Google cluster sample dataset for modeling.

Run from the project root:

    python src/preprocessing/preprocess_data.py
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "borg_traces_data.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "borg_traces_preprocessed.csv"

LEAKAGE_COLUMNS = [
    "event",
    "instance_events_type",
    "collections_events_type",
]

DICT_COLUMNS = {
    "resource_request": "requested",
    "average_usage": "average",
    "maximum_usage": "maximum",
    "random_sample_usage": "random_sample",
}

CPU_DISTRIBUTION_COLUMNS = {
    "cpu_usage_distribution": [
        "cpu_usage_min",
        "cpu_usage_p10",
        "cpu_usage_p20",
        "cpu_usage_p30",
        "cpu_usage_p40",
        "cpu_usage_p50",
        "cpu_usage_p60",
        "cpu_usage_p70",
        "cpu_usage_p80",
        "cpu_usage_p90",
        "cpu_usage_max",
    ],
    "tail_cpu_usage_distribution": [
        "tail_cpu_usage_p91",
        "tail_cpu_usage_p92",
        "tail_cpu_usage_p93",
        "tail_cpu_usage_p94",
        "tail_cpu_usage_p95",
        "tail_cpu_usage_p96",
        "tail_cpu_usage_p97",
        "tail_cpu_usage_p98",
        "tail_cpu_usage_p99",
    ],
}


def parse_dict_value(value: object) -> dict[str, float | None]:
    """Parse stringified dictionaries like {'cpus': 0.1, 'memory': 0.2}."""
    if pd.isna(value):
        return {"cpus": None, "memory": None}

    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError):
        return {"cpus": None, "memory": None}

    if not isinstance(parsed, dict):
        return {"cpus": None, "memory": None}

    return {
        "cpus": parsed.get("cpus"),
        "memory": parsed.get("memory"),
    }


def parse_numeric_array(value: object) -> list[float]:
    """Parse stringified numeric arrays stored without commas."""
    if pd.isna(value):
        return []

    numbers = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", str(value))
    return [float(number) for number in numbers]


def expand_dict_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Expand dictionary-like CPU/memory columns into numeric columns."""
    for source_column, output_prefix in DICT_COLUMNS.items():
        parsed = df[source_column].apply(parse_dict_value)
        parsed_df = pd.DataFrame(parsed.tolist(), index=df.index)

        df[f"{output_prefix}_cpus"] = pd.to_numeric(parsed_df["cpus"], errors="coerce")
        df[f"{output_prefix}_memory"] = pd.to_numeric(parsed_df["memory"], errors="coerce")

    return df


def expand_cpu_distribution_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Expand CPU percentile arrays into separate numeric columns."""
    for source_column, output_columns in CPU_DISTRIBUTION_COLUMNS.items():
        parsed = df[source_column].apply(parse_numeric_array)

        for index, output_column in enumerate(output_columns):
            df[output_column] = parsed.apply(
                lambda values, position=index: values[position] if len(values) > position else None
            )

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic time-window features."""
    df["measurement_duration"] = df["end_time"] - df["start_time"]
    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values after parsing features."""
    numeric_columns = df.select_dtypes(include=["number"]).columns
    categorical_columns = df.select_dtypes(exclude=["number"]).columns

    for column in numeric_columns:
        if df[column].isna().any():
            non_missing_values = df[column].dropna()
            fill_value = 0.0 if non_missing_values.empty else non_missing_values.median()
            df[column] = df[column].fillna(fill_value)

    for column in categorical_columns:
        if df[column].isna().any():
            df[column] = df[column].fillna("unknown")

    return df


def preprocess_dataset(
    input_path: Path,
    output_path: Path,
    drop_leakage_columns: bool = True,
) -> pd.DataFrame:
    """Load, preprocess, and save the dataset."""
    df = pd.read_csv(input_path)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = expand_dict_columns(df)
    df = expand_cpu_distribution_columns(df)
    df = add_time_features(df)

    columns_to_drop = [
        "resource_request",
        "average_usage",
        "maximum_usage",
        "random_sample_usage",
        "cpu_usage_distribution",
        "tail_cpu_usage_distribution",
    ]

    if drop_leakage_columns:
        columns_to_drop.extend(LEAKAGE_COLUMNS)

    df = df.drop(columns=[column for column in columns_to_drop if column in df.columns])
    df = df.sort_values(["machine_id", "time", "collection_id", "instance_index"])
    df = fill_missing_values(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess the raw Google cluster sample dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the raw CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path where the processed CSV should be written.",
    )
    parser.add_argument(
        "--keep-leakage-columns",
        action="store_true",
        help="Keep event columns that can leak the target label.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    processed_df = preprocess_dataset(
        input_path=args.input,
        output_path=args.output,
        drop_leakage_columns=not args.keep_leakage_columns,
    )

    print(f"Processed rows: {processed_df.shape[0]:,}")
    print(f"Processed columns: {processed_df.shape[1]:,}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
