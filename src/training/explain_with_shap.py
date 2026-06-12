"""Generate SHAP explainability artifacts for a trained XGBoost model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATPLOTLIB_CACHE_DIR = PROJECT_ROOT / ".matplotlib"
MATPLOTLIB_CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CACHE_DIR))

import joblib
import pandas as pd

try:
    import shap
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install shap before running this script.") from exc

DEFAULT_FEATURE_STORE_PATH = (
    PROJECT_ROOT / "data" / "processed" / "feature_store" / "borg_feature_store.csv"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "baselines" / "xgboost.joblib"
DEFAULT_BASELINE_REPORT = PROJECT_ROOT / "models" / "baseline_model_report.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "models" / "shap_summary.json"


def load_feature_columns(report_path: Path) -> list[str]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return report["features"]


def explain_xgboost(
    model_path: Path,
    feature_store_path: Path,
    baseline_report_path: Path,
    output_path: Path,
    sample_rows: int,
) -> dict[str, object]:
    model = joblib.load(model_path)
    feature_columns = load_feature_columns(baseline_report_path)
    df = pd.read_csv(feature_store_path, usecols=feature_columns + ["failed"], nrows=sample_rows)
    X = df[feature_columns].fillna(0)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    mean_abs_shap = pd.Series(abs(shap_values).mean(axis=0), index=feature_columns)
    top_features = mean_abs_shap.sort_values(ascending=False).head(20)

    output = {
        "model_path": str(model_path),
        "sample_rows": int(len(X)),
        "top_contributors_by_mean_abs_shap": [
            {"feature": feature, "mean_abs_shap": float(value)}
            for feature, value in top_features.items()
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Explain XGBoost predictions with SHAP.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--feature-store", type=Path, default=DEFAULT_FEATURE_STORE_PATH)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sample-rows", type=int, default=5000)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    output = explain_xgboost(
        model_path=args.model,
        feature_store_path=args.feature_store,
        baseline_report_path=args.baseline_report,
        output_path=args.output,
        sample_rows=args.sample_rows,
    )
    print(json.dumps(output, indent=2))
    print(f"Saved SHAP summary to: {args.output}")


if __name__ == "__main__":
    main()
