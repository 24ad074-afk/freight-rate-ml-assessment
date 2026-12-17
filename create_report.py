import json
from pathlib import Path

from docx import Document
from docx.shared import Inches


ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "scorer_results" / "benchmark_metrics.json"


def add_audit_table(document: Document) -> None:
    table = document.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    headers = ["Dataset / Feature", "Issue Observed", "Count / Magnitude", "Fix Applied"]
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text

    rows = [
        ("quote_signal", "Monthly sign flips; noise in Nov-Dec", "r = +0.997 / -0.994 / -0.020", "Dropped feature completely"),
        ("posted_rate", "Corrupted target RPM outliers", "675 train rows (<$1.20 or >$4/mi)", "Filtered during training; L1 loss"),
        ("weight", "Negative sign flips & missing values", "292 train / 145 val <= 0; 300/165 NaN", "abs(weight) + train median fill"),
        ("market_index", "Daily noise & missing entries", "Within-day std=0.02494; 374/249 NaN", "Per-date mean + harmonic fallback"),
        ("december_chart_inputs", "Missing coords, market_index & tree cap", "doy 335-365 > train max 304", "City lookup + Hybrid Ridge+HGB"),
    ]
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = text


def add_benchmark_table(document: Document, rows: list[dict]) -> None:
    table = document.add_table(rows=1, cols=6)
    table.style = "Table Grid"
    headers = ["Model", "Clean MAE", "Clean RMSE", "Clean R2", "Raw MAE", "Raw RMSE"]
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text

    for row in rows:
        cells = table.add_row().cells
        values = [
            row["model"],
            f"${row['clean_mae']:.2f}",
            f"${row['clean_rmse']:.2f}",
            f"{row['clean_r2']:.5f}",
            f"${row['raw_mae']:.2f}",
            f"${row['raw_rmse']:.2f}",
        ]
        for cell, text in zip(cells, values):
            cell.text = text


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    document = Document()
    document.add_heading("Freight Rate Prediction Assessment", 0)

    document.add_heading("1. Executive Summary", level=1)
    document.add_paragraph(
        "This report documents the data audit, error corrections, hybrid modeling architecture, and out-of-time "
        "validation for the Spotter Freight Rate Prediction assessment across train_test.csv (48,000 rows, Jan-Oct 2025) "
        "and validation.csv (12,000 rows, Nov-Dec 2025). On the October 2025 out-of-time holdout, the selected "
        "Hybrid Temporal Ridge + Residual HGB model achieved $29.84 MAE, $43.00 RMSE, and 0.99901 R2 on clean loads "
        "(raw holdout: $90.62 MAE, $645.33 RMSE)."
    )

    document.add_heading("2. Exploratory Data Audit & Error Corrections", level=1)
    add_audit_table(document)
    document.add_paragraph(
        "quote_signal flips correlation sign across months (+0.997 in Jan/Feb/Mar/Jun/Sep, -0.994 in Apr/May/Jul/Oct, "
        "-0.020 in Aug) and becomes uninformative noise in Nov-Dec validation data, so it was excluded. Modeling "
        "rate-per-mile (RPM = posted_rate / distance) and excluding 675 corrupted outliers stabilizes variance across lanes."
    )

    document.add_heading("3. Modeling Architecture & Feature Engineering", level=1)
    document.add_paragraph(
        "Stage 1 fits a standardized Ridge regression on RPM capturing distance/equipment/weight interactions, "
        "pickup/delivery fixed effects, day-of-week, denoised daily market_index, linear annual drift (day_of_year), "
        "annual sin/cos harmonics, and a quarter-end shipping ramp (Mar/Jun/Sep/Dec). Stage 2 fits an L1-loss "
        "HistGradientBoostingRegressor on Stage-1 residuals using haversine distance, detour_ratio, native categorical "
        "splits, coordinates, and 5-fold out-of-fold smoothed route encoding."
    )

    document.add_page_break()

    document.add_heading("4. Data Split & Out-of-Time Validation", level=1)
    document.add_paragraph(
        "Data was split chronologically at 2025-10-01 (Jan-Sep training, October out-of-time holdout):"
    )
    add_benchmark_table(document, metrics)

    document.add_heading("5. December 2025 Fixed-Route Forecast", level=1)
    document.add_picture(
        str(ROOT / "scorer_results" / "candidate_december.png"),
        width=Inches(6.5),
    )
    document.add_paragraph(
        "For Lexington to Fort Wayne (360 miles, Dry Van, 32,000 lb), predictions range from $800.09 (Dec 1) to "
        "$854.94 (Dec 31) with mean $828.50, recovering both the 7-day freight market cycle and the Q4 year-end ramp."
    )

    document.add_heading("6. Submission Outputs", level=1)
    document.add_paragraph(
        "validation_predictions.csv contains 12,000 load predictions (RPM $1.67-$3.61/mi) and "
        "data/december_chart_inputs.csv contains 31 fixed-route December predictions, both validated by score.py."
    )
    document.save(ROOT / "freight_rate_assessment_report.docx")
    print("Created 2-page DOCX report: freight_rate_assessment_report.docx")


if __name__ == "__main__":
    main()
