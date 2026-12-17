import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "scorer_results" / "benchmark_metrics.json"
OUTPUT = ROOT / "freight_rate_assessment_report.pdf"


def build_styles():
    styles = getSampleStyleSheet()
    styles["Title"].alignment = TA_CENTER
    styles["Title"].fontSize = 20
    styles["Title"].spaceAfter = 4

    styles.add(ParagraphStyle(
        name="Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        fontSize=10.5,
        textColor=colors.HexColor("#455A60"),
        spaceAfter=14,
    ))
    styles["Heading1"].fontSize = 13
    styles["Heading1"].textColor = colors.HexColor("#064A56")
    styles["Heading1"].spaceBefore = 8
    styles["Heading1"].spaceAfter = 5

    styles["BodyText"].fontSize = 9.5
    styles["BodyText"].leading = 13.2
    styles["BodyText"].spaceAfter = 5

    styles.add(ParagraphStyle(
        name="BulletItem",
        parent=styles["BodyText"],
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=10.5,
        textColor=colors.white,
    ))
    styles.add(ParagraphStyle(
        name="TableCell",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=10.2,
        textColor=colors.HexColor("#1B2629"),
    ))
    return styles


def styled_table(data: list[list[str]], col_widths: list[float], right_align_from: int = 1) -> Table:
    table = Table(data, repeatRows=1, colWidths=col_widths)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C7D3D6")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F7")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    if right_align_from is not None:
        cmds.append(("ALIGN", (right_align_from, 1), (-1, -1), "RIGHT"))
    table.setStyle(TableStyle(cmds))
    return table


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    styles = build_styles()

    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=38,
        leftMargin=38,
        topMargin=36,
        bottomMargin=36,
        title="Freight Rate Prediction Assessment",
    )

    def p_hdr(text: str) -> Paragraph:
        return Paragraph(text, styles["TableHeader"])

    def p_cell(text: str) -> Paragraph:
        return Paragraph(text, styles["TableCell"])

    audit_rows = [
        ["Dataset / Feature", "Issue Observed", "Count / Magnitude", "Fix Applied"],
        ["quote_signal", "Monthly sign flips; pure noise in Nov–Dec", "r = +0.997 / -0.994 / -0.020", "Dropped feature completely"],
        ["posted_rate", "Corrupted target RPM outliers", "675 train rows (<$1.20 or >$4/mi)", "Filtered in training; L1 loss"],
        ["weight", "Negative sign flips & missing values", "292 train / 145 val <= 0; 300/165 NaN", "abs(weight) + median fill"],
        ["market_index", "Daily noise & missing entries", "Within-day std=0.02494; 374/249 NaN", "Daily mean + harmonic fallback"],
        ["december_chart_inputs", "Missing coords, market_index & tree cap", "doy 335–365 > train max 304", "City lookup + Hybrid Ridge+HGB"],
    ]
    audit_table = styled_table(
        [[p_hdr(c) for c in audit_rows[0]]] + [[p_cell(c) for c in r] for r in audit_rows[1:]],
        col_widths=[1.45 * inch, 2.0 * inch, 1.8 * inch, 1.75 * inch],
        right_align_from=None,
    )

    bench_rows = [["Model", "Clean MAE", "Clean RMSE", "Clean R2", "Raw MAE", "Raw RMSE"]]
    for row in metrics:
        bench_rows.append([
            row["model"],
            f"${row['clean_mae']:.2f}",
            f"${row['clean_rmse']:.2f}",
            f"{row['clean_r2']:.5f}",
            f"${row['raw_mae']:.2f}",
            f"${row['raw_rmse']:.2f}",
        ])
    bench_table = styled_table(
        bench_rows,
        col_widths=[2.45 * inch, 0.85 * inch, 0.9 * inch, 0.85 * inch, 0.9 * inch, 0.95 * inch],
        right_align_from=1,
    )

    story = [
        # ---------------- PAGE 1 ----------------
        Paragraph("Freight Rate Prediction Assessment", styles["Title"]),
        Paragraph("Data Audit, Hybrid Temporal-Spatial Modeling, and December 2025 Forecast", styles["Subtitle"]),

        Paragraph("1. Executive Summary", styles["Heading1"]),
        Paragraph(
            "This report documents the root-cause analysis, data cleaning, modeling architecture, and out-of-time "
            "validation for the Spotter Freight Rate Prediction assessment. The training corpus (train_test.csv) "
            "comprises 48,000 loads from January 1 to October 31, 2025 across 72 pickup and 72 delivery cities, "
            "while validation.csv contains 12,000 loads from November 1 to December 31, 2025.",
            styles["BodyText"],
        ),
        Paragraph(
            "Resolving five structural data and modeling errors reduced October 2025 out-of-time holdout error "
            "on clean loads to <b>$29.84 MAE</b>, <b>$43.00 RMSE</b>, and <b>0.99901 R²</b> (raw unfiltered "
            "holdout: $90.62 MAE, $645.33 RMSE), and replaced the flat square-wave December chart ($964–$974) "
            "with a realistic weekly-cyclical and Q4 year-end forecast ($800.09 to $854.94).",
            styles["BodyText"],
        ),

        Paragraph("2. Exploratory Data Audit & Error Corrections", styles["Heading1"]),
        audit_table,
        Spacer(1, 0.1 * inch),
        Paragraph(
            "- <b>quote_signal leakage trap:</b> Monthly correlation with clean RPM flips between +0.996/+0.997 "
            "(Jan, Feb, Mar, Jun, Sep) and -0.989/-0.994 (Apr, May, Jul, Oct), collapses to -0.020 in August, "
            "and behaves as uninformative noise (mean ~2.05, uncorrelated with distance or equipment) in Nov–Dec.",
            styles["BulletItem"],
        ),
        Paragraph(
            "- <b>Target variance & outlier robustness:</b> Modeling rate-per-mile (RPM = posted_rate / distance) "
            "stabilizes variance across 70–3,440 mile lanes. Excluding 675 corrupted training rows (1.4%) prevents "
            "extreme labels (up to $14.13/mi and down to $0.33/mi) from distorting parameter estimates.",
            styles["BulletItem"],
        ),

        Paragraph("3. Modeling Architecture & Feature Engineering", styles["Heading1"]),
        Paragraph(
            "Tree-only models cannot extrapolate monotonic date features (day_of_year 335–365 in December vs. <= 304 "
            "in training), causing December predictions to collapse onto a single terminal leaf. We designed a "
            "two-stage <b>HybridFreightModel</b> predicting RPM and scaling predictions back by distance:",
            styles["BodyText"],
        ),
        Paragraph(
            "- <b>Stage 1 — Standardized Temporal & Interaction Ridge (alpha=5.0):</b> Captures linear and "
            "multiplicative effects (equipment x distance, equipment / distance, distance, 1/distance, log(distance), "
            "cleaned weight, weight / distance), pickup/delivery city fixed effects, day-of-week dummies, denoised "
            "daily market_index, linear annual drift (day_of_year), annual sin/cos harmonics, and a quarter-end "
            "shipping surge ramp (q_end_ramp in March, June, September, and December).",
            styles["BulletItem"],
        ),
        Paragraph(
            "- <b>Stage 2 — Residual L1 HistGradientBoostingRegressor:</b> Models nonlinear spatial and load residuals "
            "using absolute_error loss, haversine great-circle distance, detour_ratio (distance / haversine), "
            "native categorical splits on equipment/pickup/delivery, coordinates, denoised market_index, day-of-week, "
            "and 5-fold out-of-fold smoothed route target encoding (sum / (count + 15.0)).",
            styles["BulletItem"],
        ),

        # ---------------- PAGE 2 ----------------
        PageBreak(),
        Paragraph("4. Data Split & Out-of-Time Validation", styles["Heading1"]),
        Paragraph(
            "To prevent temporal leakage and faithfully reflect Nov–Dec evaluation, train_test.csv was split "
            "chronologically at <b>2025-10-01</b> (Jan–Sep 2025 for training; October 2025 reserved as a strict "
            "out-of-time holdout). All models below use the cleaned preprocessing pipeline without quote_signal:",
            styles["BodyText"],
        ),
        bench_table,
        Spacer(1, 0.08 * inch),
        Paragraph(
            "The Hybrid Temporal Ridge + Residual HGB model cuts clean holdout MAE by 60% vs. standalone "
            "Extra Trees ($29.84 vs. $74.26) and by 62% vs. standalone HistGradientBoosting ($78.12), while also "
            "achieving the lowest error on the raw unfiltered October holdout ($90.62 MAE, $645.33 RMSE).",
            styles["BodyText"],
        ),

        Paragraph("5. December 2025 Fixed-Route Forecast", styles["Heading1"]),
        Image(str(ROOT / "scorer_results" / "candidate_december.png"), width=6.95 * inch, height=2.25 * inch),
        Spacer(1, 0.06 * inch),
        Paragraph(
            "For the fixed lane (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb), lookup of city "
            "coordinates and daily December market_index (ranging 0.831 to 1.045) combined with Stage-1 temporal "
            "extrapolation yields predictions from <b>$800.09</b> (Dec 1) to <b>$854.94</b> (Dec 31), averaging "
            "<b>$828.50</b>. The curve accurately recovers both the 7-day freight cycle (mid-week peaks, weekend "
            "troughs) and the Q4 end-of-quarter ramp consistent with observed Q1–Q3 quarter-end behavior.",
            styles["BodyText"],
        ),

        Paragraph("6. Validation Summary & Submission Outputs", styles["Heading1"]),
        Paragraph(
            "- <b>validation_predictions.csv:</b> 12,000 positive predictions aligned with validation.csv load_ids "
            "(predicted RPM range $1.67–$3.61/mi; equipment means: Dry Van $2.13/mi, Flatbed $2.29/mi, Reefer $2.39/mi; "
            "monthly means: Nov $2.20/mi, Dec $2.26/mi).",
            styles["BulletItem"],
        ),
        Paragraph(
            "- <b>data/december_chart_inputs.csv & scorer_results/candidate_december.png:</b> Validated by score.py "
            "(12,000 final predictions + 31 fixed December predictions).",
            styles["BulletItem"],
        ),
        Paragraph(
            "- <b>Reproducibility:</b> Run <i>python eda.py</i>, <i>python train_predict.py --benchmark</i>, "
            "<i>python train_predict.py</i>, <i>python score.py --predictions validation_predictions.csv "
            "--december-predictions data/december_chart_inputs.csv</i>, and <i>python create_pdf_report.py</i>.",
            styles["BulletItem"],
        ),
    ]

    document.build(story)
    print(f"Created 2-page report: {OUTPUT}")


if __name__ == "__main__":
    main()
