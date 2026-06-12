from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib"))

import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
FIGURE_DIR = DOCS_DIR / "figures"
OUTPUT_DOCX = DOCS_DIR / "Cloud_Infrastructure_Failure_Prediction_White_Paper.docx"

BLUE = "#2E74B5"
DARK_BLUE = "#1F4D78"
INK = "#172033"
MUTED = "#667085"
GREEN = "#16A34A"
RED = "#DC2626"
AMBER = "#B7791F"
VIOLET = "#7C3AED"
TEAL = "#0F766E"
LIGHT_GRAY = "#F2F4F7"
CALLOUT = "#F4F6F9"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill.replace("#", ""))
    tc_pr.append(shading)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(text) < 18 else WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(9.5)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "D9E1EC")


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.width = Inches(widths[index])
        set_cell_shading(cell, LIGHT_GRAY)
        set_cell_text(cell, header, bold=True)

    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].width = Inches(widths[index])
            set_cell_text(cells[index], value)

    doc.add_paragraph()


def add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(102, 112, 133)


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    cell = table.rows[0].cells[0]
    set_cell_shading(cell, CALLOUT)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(4)
    title_run = paragraph.add_run(title)
    title_run.bold = True
    title_run.font.color.rgb = RGBColor(31, 77, 120)
    paragraph.add_run("\n")
    body_run = paragraph.add_run(body)
    body_run.font.size = Pt(10)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    doc.add_paragraph()


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.add_run(item)


def make_architecture_figure(path: Path) -> None:
    steps = [
        "Raw EDA",
        "Preprocess",
        "Feature Store",
        "Baselines",
        "LSTM",
        "API",
        "Prometheus",
        "Grafana",
    ]
    colors = [BLUE, TEAL, VIOLET, AMBER, GREEN, BLUE, RED, DARK_BLUE]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.axis("off")
    for idx, step in enumerate(steps):
        x = idx * 1.35
        ax.add_patch(
            plt.Rectangle((x, 0.6), 1.05, 0.65, color=colors[idx], alpha=0.95)
        )
        ax.text(x + 0.525, 0.925, step, ha="center", va="center", color="white", fontsize=9, weight="bold")
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x + 1.26, 0.925),
                xytext=(x + 1.06, 0.925),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.8),
            )
    ax.set_xlim(-0.1, len(steps) * 1.35 - 0.2)
    ax.set_ylim(0.35, 1.45)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_model_comparison_figure(path: Path, baseline: dict, lstm: dict) -> None:
    labels = ["Logistic\nRegression", "Random\nForest", "XGBoost", "LSTM"]
    recalls = [
        baseline["models"]["logistic_regression"]["test"]["recall"],
        baseline["models"]["random_forest"]["test"]["recall"],
        baseline["models"]["xgboost"]["test"]["recall"],
        lstm["test"]["recall"],
    ]
    f1_scores = [
        baseline["models"]["logistic_regression"]["test"]["f1"],
        baseline["models"]["random_forest"]["test"]["f1"],
        baseline["models"]["xgboost"]["test"]["f1"],
        lstm["test"]["f1"],
    ]
    aucs = [
        baseline["models"]["logistic_regression"]["test"]["roc_auc"],
        baseline["models"]["random_forest"]["test"]["roc_auc"],
        baseline["models"]["xgboost"]["test"]["roc_auc"],
        lstm["test"]["roc_auc"],
    ]
    x = range(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar([i - width for i in x], recalls, width, label="Recall", color=BLUE)
    ax.bar(list(x), f1_scores, width, label="F1", color=TEAL)
    ax.bar([i + width for i in x], aucs, width, label="ROC-AUC", color=VIOLET)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Test Split")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_lstm_history_figure(path: Path, lstm: dict) -> None:
    epochs = [item["epoch"] for item in lstm["history"]]
    losses = [item["train_loss"] for item in lstm["history"]]
    aucs = [item["validation"]["roc_auc"] for item in lstm["history"]]
    f1s = [item["validation"]["f1"] for item in lstm["history"]]
    fig, ax1 = plt.subplots(figsize=(8.5, 4.2))
    ax1.plot(epochs, losses, marker="o", color=RED, label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color=RED)
    ax1.tick_params(axis="y", labelcolor=RED)
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(epochs, aucs, marker="s", color=BLUE, label="Validation ROC-AUC")
    ax2.plot(epochs, f1s, marker="^", color=GREEN, label="Validation F1")
    ax2.set_ylabel("Validation Score")
    ax2.set_ylim(0, 1.05)
    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="center right")
    ax1.set_title("LSTM Training Progress")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_shap_figure(path: Path, shap_summary: dict) -> None:
    top = shap_summary["top_contributors_by_mean_abs_shap"][:10]
    features = [item["feature"] for item in top][::-1]
    values = [item["mean_abs_shap"] for item in top][::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.barh(features, values, color=BLUE)
    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.set_title("XGBoost Top SHAP Contributors")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_observability_figure(path: Path) -> None:
    groups = {
        "Infrastructure": ["cpu_usage_percent", "memory_usage_percent", "network_usage_percent", "disk_usage_percent"],
        "Model": ["prediction_count_total", "failure_risk_score", "prediction_latency_ms"],
        "Business": ["high_risk_machines", "critical_alerts_total", "predicted_failures_total"],
        "Data Quality": ["missing_feature_count", "feature_pipeline_runtime"],
    }
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.axis("off")
    y = 0.84
    group_colors = [TEAL, BLUE, VIOLET, AMBER]
    for idx, (group, metrics) in enumerate(groups.items()):
        ax.add_patch(plt.Rectangle((0.05, y - 0.08), 0.22, 0.11, color=group_colors[idx], alpha=0.95))
        ax.text(0.16, y - 0.025, group, ha="center", va="center", color="white", fontsize=10, weight="bold")
        metric_text = "\n".join(metrics)
        ax.add_patch(plt.Rectangle((0.32, y - 0.12), 0.58, 0.19, fill=False, edgecolor="#D9E1EC", lw=1.4))
        ax.text(0.34, y - 0.025, metric_text, ha="left", va="center", color=INK, fontsize=9)
        ax.annotate("", xy=(0.31, y - 0.025), xytext=(0.27, y - 0.025), arrowprops=dict(arrowstyle="->", color=MUTED))
        y -= 0.23
    ax.set_title("Monitoring Metric Map", fontsize=14, color=INK, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_figures(baseline: dict, lstm: dict, shap_summary: dict) -> dict[str, Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "architecture": FIGURE_DIR / "architecture_flow.png",
        "models": FIGURE_DIR / "model_comparison.png",
        "lstm": FIGURE_DIR / "lstm_history.png",
        "shap": FIGURE_DIR / "shap_contributors.png",
        "monitoring": FIGURE_DIR / "monitoring_metric_map.png",
    }
    make_architecture_figure(figures["architecture"])
    make_model_comparison_figure(figures["models"], baseline, lstm)
    make_lstm_history_figure(figures["lstm"], lstm)
    make_shap_figure(figures["shap"], shap_summary)
    make_observability_figure(figures["monitoring"])
    return figures


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color.replace("#", ""))
        style.font.bold = True
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer_run = footer.add_run("Cloud Infrastructure Failure Prediction White Paper")
    footer_run.font.size = Pt(8.5)
    footer_run.font.color.rgb = RGBColor(102, 112, 133)


def add_title_page(doc: Document) -> None:
    for _ in range(2):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Cloud Infrastructure Failure Prediction Using LSTM")
    run.bold = True
    run.font.size = Pt(26)
    run.font.color.rgb = RGBColor.from_string(DARK_BLUE.replace("#", ""))

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = subtitle.add_run("White Paper with Graphical Findings")
    sub.font.size = Pt(15)
    sub.font.color.rgb = RGBColor(102, 112, 133)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_run = meta.add_run("Dataset: Google 2019 Cluster Sample | Model: LSTM | Serving: FastAPI + Prometheus + Grafana")
    meta_run.font.size = Pt(10)
    meta_run.font.color.rgb = RGBColor(102, 112, 133)

    doc.add_paragraph()
    add_callout(
        doc,
        "Executive finding",
        "The final LSTM sequence model outperformed the XGBoost tabular benchmark on recall, F1-score, and ROC-AUC, making it the best current model for failure prediction in this experiment.",
    )
    doc.add_page_break()


def add_exec_summary(doc: Document, baseline: dict, lstm: dict) -> None:
    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(
        "This white paper presents an end-to-end machine learning system for predicting cloud infrastructure failures from Google Borg cluster telemetry. The project transforms raw workload traces into a feature store, trains baseline models, compares them with an LSTM sequence model, and deploys the selected model behind a monitored prediction API."
    )
    doc.add_paragraph(
        "The final experiment selected the LSTM model because it achieved the strongest failure prediction performance on the test split."
    )
    add_table(
        doc,
        ["Model", "Precision", "Recall", "F1", "ROC-AUC"],
        [
            [
                "XGBoost",
                f"{baseline['models']['xgboost']['test']['precision']:.4f}",
                f"{baseline['models']['xgboost']['test']['recall']:.4f}",
                f"{baseline['models']['xgboost']['test']['f1']:.4f}",
                f"{baseline['models']['xgboost']['test']['roc_auc']:.4f}",
            ],
            [
                "LSTM",
                f"{lstm['test']['precision']:.4f}",
                f"{lstm['test']['recall']:.4f}",
                f"{lstm['test']['f1']:.4f}",
                f"{lstm['test']['roc_auc']:.4f}",
            ],
        ],
        [1.8, 1.1, 1.1, 1.1, 1.1],
    )


def build_document() -> None:
    baseline = load_json(PROJECT_ROOT / "models" / "baseline_model_report.json")
    lstm = load_json(PROJECT_ROOT / "models" / "lstm_model_report.json")
    shap_summary = load_json(PROJECT_ROOT / "models" / "shap_summary.json")
    figures = create_figures(baseline, lstm, shap_summary)

    doc = Document()
    configure_document(doc)
    add_title_page(doc)
    add_exec_summary(doc, baseline, lstm)

    doc.add_heading("1. Problem Statement", level=1)
    doc.add_paragraph(
        "Cloud infrastructure failures can affect availability, latency, customer experience, and operational cost. A predictive failure detection system can provide early warning by learning patterns in workload behavior, resource usage, and scheduling metadata."
    )
    add_bullets(
        doc,
        [
            "Build a clean failure-prediction dataset from raw telemetry.",
            "Engineer resource, temporal, and sequence features.",
            "Compare baseline models against an LSTM sequence model.",
            "Serve predictions with Prometheus and Grafana observability.",
        ],
    )

    doc.add_heading("2. End-to-End Architecture", level=1)
    doc.add_picture(str(figures["architecture"]), width=Inches(6.4))
    add_caption(doc, "Figure 1. End-to-end project architecture from raw EDA to Grafana monitoring.")
    doc.add_paragraph(
        "The architecture follows a production-oriented flow: raw EDA, preprocessing, feature engineering, feature store creation, baseline modeling, explainability, LSTM sequence modeling, API serving, and monitoring."
    )

    doc.add_heading("3. Dataset and Raw EDA", level=1)
    add_table(
        doc,
        ["Dataset Attribute", "Value"],
        [
            ["Source", "Google 2019 Cluster Sample Dataset"],
            ["Raw file", "data/raw/borg_traces_data.csv"],
            ["Rows", "405,894"],
            ["Raw columns", "34"],
            ["Approximate raw size", "313 MB"],
            ["Target", "failed"],
        ],
        [2.4, 4.0],
    )
    doc.add_paragraph(
        "Each row represents a workload instance event with workload metadata, scheduling metadata, resource requests, observed usage, event labels, and a binary failure target."
    )
    add_callout(
        doc,
        "Data leakage control",
        "The columns event, instance_events_type, and collections_events_type are removed from model inputs because they directly reveal the outcome used to derive the failed target.",
    )

    doc.add_heading("4. Preprocessing Pipeline", level=1)
    doc.add_paragraph(
        "The preprocessing pipeline converts raw string-heavy telemetry into a structured modeling table with no missing values."
    )
    add_table(
        doc,
        ["Step", "Transformation"],
        [
            ["1", "Drop raw CSV index column."],
            ["2", "Parse resource request and usage dictionaries into CPU and memory columns."],
            ["3", "Expand CPU distribution arrays into percentile columns."],
            ["4", "Add measurement duration."],
            ["5", "Remove leakage columns."],
            ["6", "Fill numeric and categorical missing values."],
        ],
        [0.8, 5.6],
    )

    doc.add_heading("5. Feature Engineering and Feature Store", level=1)
    doc.add_paragraph(
        "The feature engineering pipeline creates a 102-column feature store containing resource ratios, CPU distribution features, temporal fields, rolling statistics, lag features, machine history, and categorical frequency encodings."
    )
    add_table(
        doc,
        ["Feature Group", "Examples"],
        [
            ["Resource pressure", "cpu_max_to_request_ratio, memory_max_to_average_ratio"],
            ["CPU distribution", "cpu_tail_p99_to_p90_ratio, cpu_iqr, cpu_full_range"],
            ["Time features", "hour_from_start, day_from_start, hour_of_day"],
            ["Rolling behavior", "rolling_mean_10, rolling_std_10, delta_from_lag_1"],
            ["History", "machine_previous_record_count, machine_previous_failure_rate"],
        ],
        [1.7, 4.7],
    )

    doc.add_heading("6. Model Results and Selection", level=1)
    doc.add_picture(str(figures["models"]), width=Inches(6.2))
    add_caption(doc, "Figure 2. Recall, F1-score, and ROC-AUC comparison across baseline models and LSTM.")
    add_table(
        doc,
        ["Model", "Precision", "Recall", "F1", "ROC-AUC"],
        [
            ["Logistic Regression", "0.3223", "0.1536", "0.2081", "0.6795"],
            ["Random Forest", "0.9176", "0.6385", "0.7530", "0.8838"],
            ["XGBoost", "0.6103", "0.7236", "0.6621", "0.8965"],
            ["LSTM", "0.9446", "0.8760", "0.9090", "0.9859"],
        ],
        [1.9, 1.1, 1.1, 1.1, 1.1],
    )
    add_callout(
        doc,
        "Final model choice",
        "The LSTM is selected as the best-performing model because it has the strongest recall, F1-score, and ROC-AUC on the test split. XGBoost remains valuable as an explainable benchmark model.",
    )

    doc.add_heading("7. LSTM Training Findings", level=1)
    doc.add_picture(str(figures["lstm"]), width=Inches(6.2))
    add_caption(doc, "Figure 3. LSTM training loss and validation performance over five epochs.")
    add_table(
        doc,
        ["Setting", "Value"],
        [
            ["Group column", "collection_id"],
            ["Sequence length", "24"],
            ["Max sequences", "80,000"],
            ["Feature count", "93"],
            ["Train / validation / test sequences", "56,000 / 12,000 / 12,000"],
        ],
        [2.5, 3.9],
    )
    doc.add_paragraph(
        "The initial machine-level sequence strategy did not create 24-step sequences because machine groups were too short in this sample. The final model uses collection-level sequences, which provide enough temporal depth."
    )

    doc.add_heading("8. Explainability Findings", level=1)
    doc.add_picture(str(figures["shap"]), width=Inches(6.2))
    add_caption(doc, "Figure 4. XGBoost SHAP contributors used for explainable benchmark interpretation.")
    doc.add_paragraph(
        "The SHAP analysis indicates that temporal fields, vertical scaling, scheduling class, CPU efficiency, and CPU tail volatility are important contributors to failure risk in the XGBoost benchmark."
    )

    doc.add_heading("9. Prediction API and Observability", level=1)
    doc.add_picture(str(figures["monitoring"]), width=Inches(6.2))
    add_caption(doc, "Figure 5. Observability metric map for API, model, business, and data-quality monitoring.")
    add_table(
        doc,
        ["Layer", "Artifact"],
        [
            ["Prediction API", "src/api/main.py"],
            ["Prometheus config", "monitoring/prometheus.yml"],
            ["Grafana dashboard", "monitoring/grafana/failure_prediction_dashboard.json"],
            ["Frontend dashboard", "monitoring/grafana/failure_prediction_dashboard_frontend.html"],
            ["Monitoring runbook", "monitoring_setup_debugging.md"],
        ],
        [2.0, 4.4],
    )
    add_bullets(
        doc,
        [
            "Local services: FastAPI on 127.0.0.1:8000, Prometheus on 127.0.0.1:9090, and Grafana on localhost:3000.",
            "Provisioned dashboard: Cloud Failure Prediction / Cloud Infrastructure Failure Prediction.",
            "Infrastructure metrics: cpu_usage_percent, memory_usage_percent, network_usage_percent, disk_usage_percent.",
            "Model metrics: prediction_count_total, failure_risk_score, prediction_latency_ms.",
            "Business metrics: high_risk_machines, critical_alerts_total, predicted_failures_total.",
            "Data quality metrics: missing_feature_count, feature_pipeline_runtime.",
        ],
    )
    add_callout(
        doc,
        "Monitoring integration finding",
        "Grafana initially showed no data because Prometheus was not running, the API needed to be active on port 8000, at least one prediction was required to populate custom metrics, and Prometheus counters needed the _total suffix in dashboard queries.",
    )

    doc.add_heading("10. Limitations and Future Work", level=1)
    add_table(
        doc,
        ["Limitation", "Recommended Next Step"],
        [
            ["No explicit network/disk telemetry", "Add richer infrastructure metrics when available."],
            ["LSTM grouped by collection_id", "Validate sequence strategy on production telemetry."],
            ["Local API prototype", "Containerize API, Prometheus, and Grafana."],
            ["Limited LSTM explainability", "Add integrated gradients or attention-based explanation."],
            ["Static threshold", "Tune threshold using operational cost and alert tolerance."],
        ],
        [2.5, 3.9],
    )

    doc.add_heading("11. Conclusion", level=1)
    doc.add_paragraph(
        "This project demonstrates a complete cloud failure prediction workflow, from raw telemetry through preprocessing, feature engineering, model training, explainability, serving, and observability. The final LSTM model is the best-performing model in the current experiment, while XGBoost provides a strong explainable benchmark."
    )
    doc.add_paragraph(
        "The system is positioned as an operationally aware prototype for proactive incident prevention and cloud reliability engineering."
    )

    DOCS_DIR.mkdir(exist_ok=True)
    doc.save(OUTPUT_DOCX)
    print(OUTPUT_DOCX)


if __name__ == "__main__":
    build_document()
