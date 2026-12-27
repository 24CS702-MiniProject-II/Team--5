"""
Report Generator Service for HONEST_REVIEWER.

Creates downloadable CSV and professionally styled PDF analysis reports
for any completed batch review detection job.
"""

import csv
import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Brand palette: clean white + purple & blue accents
BRAND_PURPLE = colors.HexColor("#7C3AED")
BRAND_BLUE = colors.HexColor("#2563EB")
SLATE_DARK = colors.HexColor("#0F172A")
SLATE_TEXT = colors.HexColor("#334155")
SLATE_MUTED = colors.HexColor("#64748B")
BORDER_COLOR = colors.HexColor("#E2E8F0")
BG_LIGHT = colors.HexColor("#F8FAFC")
GENUINE_COLOR = colors.HexColor("#059669")
FAKE_COLOR = colors.HexColor("#DC2626")
WARN_BG = colors.HexColor("#FFFBEB")
WARN_BORDER = colors.HexColor("#FDE68A")
WARN_TEXT = colors.HexColor("#92400E")


def generate_csv_report(job: dict, rows: list[dict]) -> io.BytesIO:
    """Build an in-memory UTF-8 CSV report containing batch results."""
    text_stream = io.StringIO()
    writer = csv.writer(text_stream)

    # Write clean metadata header comments or standard flat CSV columns (flat is Excel-friendly!)
    writer.writerow(
        [
            "row_index",
            "predicted_label",
            "raw_model_class",
            "confidence_pct",
            "fake_probability_pct",
            "genuine_probability_pct",
            "verified_true_label",
            "top_word_signals",
            "cleaned_text",
            "original_text",
        ]
    )

    for row in rows:
        signals = "; ".join(row.get("top_signals") or [])
        writer.writerow(
            [
                row.get("row_index", ""),
                row.get("predicted_label", ""),
                row.get("raw_prediction") or "",
                "" if row.get("confidence") is None else f"{row['confidence']:.2f}",
                "" if row.get("fake_probability") is None else f"{row['fake_probability']:.2f}",
                "" if row.get("genuine_probability") is None else f"{row['genuine_probability']:.2f}",
                row.get("true_label") or "",
                signals,
                row.get("cleaned_text", ""),
                row.get("original_text", ""),
            ]
        )

    byte_stream = io.BytesIO(text_stream.getvalue().encode("utf-8-sig"))
    byte_stream.seek(0)
    return byte_stream


def _safe_p(text: str) -> str:
    return escape(str(text or ""))


def generate_pdf_report(job: dict, rows: list[dict]) -> io.BytesIO:
    """Build a polished, multi-section PDF analysis report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"HONEST_REVIEWER Report - {job.get('dataset_name', 'Batch Analysis')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "HRTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=SLATE_DARK,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "HRSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        textColor=BRAND_PURPLE,
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "HRH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=SLATE_DARK,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "HRBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=SLATE_TEXT,
    )
    small_style = ParagraphStyle(
        "HRSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=SLATE_MUTED,
    )
    warn_style = ParagraphStyle(
        "HRWarn",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=WARN_TEXT,
    )

    story = []

    # Header
    story.append(Paragraph("HONEST_REVIEWER", title_style))
    story.append(Paragraph("AI-Powered Fake Review Detection System · Batch Analysis Report", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=BRAND_BLUE, spaceAfter=12))

    # Dataset metadata block
    meta_rows = [
        ["Dataset File", job.get("dataset_name", "—"), "Analyzed On (UTC)", job.get("created_at", "—")],
        ["Review Column", job.get("review_column", "—"), "Prediction Engine", "TF-IDF + MultinomialNB (.pkl)"],
        [
            "Authenticity Label Col",
            job.get("authenticity_column") or "None (Unlabeled)",
            "Sentiment Col(s) Ignored",
            ", ".join(job.get("sentiment_columns") or []) or "None",
        ],
        [
            "Detected Domain",
            job.get("domain_guess") or "General / Unknown",
            "Compatibility",
            job.get("compatibility") or "Verify Separately",
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[1.45 * inch, 2.25 * inch, 1.55 * inch, 2.05 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), BG_LIGHT),
                ("BACKGROUND", (2, 0), (2, -1), BG_LIGHT),
                ("TEXTCOLOR", (0, 0), (0, -1), SLATE_MUTED),
                ("TEXTCOLOR", (2, 0), (2, -1), SLATE_MUTED),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # Prediction KPI Summary
    story.append(Paragraph("Prediction Summary", h2_style))
    kpi_data = [
        ["Total Rows", "Analyzed", "Skipped", "Predicted Fake (CG)", "Predicted Genuine (OR)", "Avg Confidence"],
        [
            str(job.get("total_rows", 0)),
            str(job.get("analyzed_reviews", 0)),
            str(job.get("skipped_reviews", 0)),
            f"{job.get('fake_count', 0)} ({job.get('fake_percentage', 0):.2f}%)",
            f"{job.get('genuine_count', 0)} ({job.get('genuine_percentage', 0):.2f}%)",
            f"{job.get('avg_confidence', 0):.2f}%",
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[0.9 * inch, 0.85 * inch, 0.75 * inch, 1.65 * inch, 1.85 * inch, 1.3 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 1), (-1, 1), 10),
                ("TEXTCOLOR", (3, 1), (3, 1), FAKE_COLOR),
                ("TEXTCOLOR", (4, 1), (4, 1), GENUINE_COLOR),
                ("BACKGROUND", (0, 1), (-1, 1), BG_LIGHT),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(kpi_table)

    # Optional Ground-Truth Evaluation Section
    evaluation = job.get("evaluation")
    if evaluation:
        story.append(Spacer(1, 10))
        story.append(Paragraph("Separate Ground-Truth Evaluation (Verified Authenticity Labels)", h2_style))
        story.append(
            Paragraph(
                f"Evaluated on <b>{evaluation['evaluated_count']}</b> rows using verified authenticity labels "
                f"(never sentiment/rating columns). Observed accuracy: <b>{evaluation['accuracy']:.2f}%</b>.",
                body_style,
            )
        )
        story.append(Spacer(1, 6))
        eval_rows = [
            ["Class", "Precision", "Recall", "F1-Score", "Support"],
            [
                evaluation["fake_class"]["label"],
                f"{evaluation['fake_class']['precision']:.2f}%",
                f"{evaluation['fake_class']['recall']:.2f}%",
                f"{evaluation['fake_class']['f1']:.2f}%",
                str(evaluation["fake_class"]["support"]),
            ],
            [
                evaluation["genuine_class"]["label"],
                f"{evaluation['genuine_class']['precision']:.2f}%",
                f"{evaluation['genuine_class']['recall']:.2f}%",
                f"{evaluation['genuine_class']['f1']:.2f}%",
                str(evaluation["genuine_class"]["support"]),
            ],
        ]
        eval_table = Table(eval_rows, colWidths=[2.5 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch])
        eval_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), BRAND_PURPLE),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(eval_table)

    # Limitations & Warnings Box
    warnings_list = job.get("warnings") or []
    if warnings_list:
        story.append(Spacer(1, 10))
        story.append(Paragraph("Limitations & Data Compatibility Notes", h2_style))
        warn_html = "<br/>".join(f"• {_safe_p(w)}" for w in warnings_list)
        warn_table = Table([[Paragraph(warn_html, warn_style)]], colWidths=[7.3 * inch])
        warn_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                    ("BOX", (0, 0), (-1, -1), 0.8, WARN_BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(warn_table)

    # Sample predictions table (first 30 rows so PDF stays concise and readable)
    story.append(Spacer(1, 12))
    preview_limit = 30
    story.append(
        Paragraph(
            f"Sample Predictions (Showing first {min(len(rows), preview_limit)} of {len(rows)} rows; download CSV for all rows)",
            h2_style,
        )
    )
    sample_data = [["#", "Prediction", "Conf.", "True Label", "Review Excerpt"]]
    for row in rows[:preview_limit]:
        excerpt = (row.get("original_text") or "").replace("\n", " ").strip()
        if len(excerpt) > 120:
            excerpt = excerpt[:117] + "..."
        conf_str = f"{row['confidence']:.1f}%" if row.get("confidence") is not None else "—"
        sample_data.append(
            [
                str(row.get("row_index", "")),
                row.get("predicted_label", ""),
                conf_str,
                row.get("true_label") or "—",
                Paragraph(_safe_p(excerpt), small_style),
            ]
        )

    sample_table = Table(sample_data, colWidths=[0.42 * inch, 1.15 * inch, 0.65 * inch, 0.78 * inch, 4.3 * inch], repeatRows=1)
    sample_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 1), (3, -1), 7.8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(sample_table)

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER_COLOR, spaceAfter=6))
    story.append(
        Paragraph(
            "Generated by HONEST_REVIEWER using the original pre-trained model fraudulent_review_model.pkl "
            "(TF-IDF + Multinomial Naive Bayes, 85.39% on its own Amazon product review test set). "
            "Predictions are probabilistic estimates, not definitive proof of authenticity.",
            small_style,
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer
