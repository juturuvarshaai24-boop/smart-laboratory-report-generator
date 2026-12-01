"""Professional PDF export for domain-aware laboratory reports."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from model.schemas import SectionName

from .domains import (
    DOMAIN_BY_KEY,
    LEGACY_DOMAIN_TITLE,
    LEGACY_REPORT_TEMPLATE,
)
from .service import GeneratedReport

_NAVY = colors.HexColor("#12233B")
_BLUE = colors.HexColor("#245B8F")
_PALE_BLUE = colors.HexColor("#EAF1F8")
_INK = colors.HexColor("#253244")
_MUTED = colors.HexColor("#637083")
_GRID = colors.HexColor("#D7DFE8")


def _register_fonts() -> None:
    if "Vera" in pdfmetrics.getRegisteredFontNames():
        return
    font_dir = Path(reportlab.__file__).parent / "fonts"
    pdfmetrics.registerFont(TTFont("Vera", str(font_dir / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("Vera-Bold", str(font_dir / "VeraBd.ttf")))
    pdfmetrics.registerFontFamily(
        "Vera",
        normal="Vera",
        bold="Vera-Bold",
        italic="Vera",
        boldItalic="Vera-Bold",
    )


def _metadata_list(metadata: dict[str, str], key: str) -> list[str]:
    try:
        value = json.loads(metadata.get(key, "[]"))
    except json.JSONDecodeError:
        value = []
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _metadata_mapping(metadata: dict[str, str], key: str) -> dict[str, str]:
    try:
        value = json.loads(metadata.get(key, "{}"))
    except json.JSONDecodeError:
        value = {}
    if not isinstance(value, dict):
        return {}
    return {str(name): str(item) for name, item in value.items()}


def _paragraph_text(value: object) -> str:
    return escape(str(value)).replace("\n", "<br/>")


class _PageDecorator:
    """Draw consistent report identity, timestamp, and page numbers."""

    @staticmethod
    def draw(canvas, document) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(_NAVY)
        canvas.rect(0, height - 5 * mm, width, 5 * mm, fill=1, stroke=0)
        canvas.setFont("Vera-Bold", 8)
        canvas.drawString(
            18 * mm,
            height - 12 * mm,
            "SMART LABORATORY REPORT",
        )
        canvas.setFont("Vera", 8)
        canvas.setFillColor(_MUTED)
        canvas.drawRightString(
            width - 18 * mm,
            height - 12 * mm,
            document.report_id,
        )
        canvas.setStrokeColor(_GRID)
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, 15 * mm, width - 18 * mm, 15 * mm)
        canvas.setFont("Vera", 7)
        canvas.drawString(
            18 * mm,
            10 * mm,
            f"Generated {document.generated_at} | Not a certified result",
        )
        canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {document.page}")
        canvas.restoreState()


def _section_heading(label: str, styles) -> Paragraph:
    return Paragraph(_paragraph_text(label), styles["SectionHeading"])


def _detail_table(rows: list[tuple[str, object]], document, styles) -> Table:
    table = Table(
        [
            [
                Paragraph(f"<b>{_paragraph_text(label)}</b>", styles["SmallCopy"]),
                Paragraph(_paragraph_text(value), styles["BodyCopy"]),
            ]
            for label, value in rows
        ],
        colWidths=[43 * mm, document.width - 43 * mm],
        hAlign="LEFT",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), _PALE_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, -1), _INK),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, _GRID),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def create_report_pdf(generated: GeneratedReport) -> bytes:
    """Render a reviewed report with explicit data provenance and limitations."""
    _register_fonts()
    output = BytesIO()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Vera-Bold",
            fontSize=22,
            leading=28,
            textColor=_NAVY,
            alignment=TA_CENTER,
            spaceAfter=2 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="DomainTitle",
            parent=styles["BodyText"],
            fontName="Vera",
            fontSize=12,
            leading=16,
            textColor=_BLUE,
            alignment=TA_CENTER,
            spaceAfter=5 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName="Vera-Bold",
            fontSize=12,
            leading=15,
            textColor=_BLUE,
            spaceBefore=5 * mm,
            spaceAfter=2 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCopy",
            parent=styles["BodyText"],
            fontName="Vera",
            fontSize=9,
            leading=13,
            textColor=_INK,
            spaceAfter=2 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallCopy",
            parent=styles["BodyText"],
            fontName="Vera",
            fontSize=8,
            leading=10,
            textColor=_MUTED,
        )
    )

    document = BaseDocTemplate(
        output,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=22 * mm,
        title=generated.report.title,
        author=generated.report.metadata.get("laboratory_name", ""),
    )
    document.generated_at = generated.created_at
    document.report_id = generated.report_id
    frame = Frame(
        document.leftMargin,
        document.bottomMargin,
        document.width,
        document.height,
        id="report",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    document.addPageTemplates(
        [PageTemplate(id="report", frames=[frame], onPage=_PageDecorator.draw)]
    )

    metadata = generated.report.metadata
    domain = DOMAIN_BY_KEY.get(generated.domain_id)
    template = domain.report_template if domain else LEGACY_REPORT_TEMPLATE
    domain_title = metadata.get("domain_title") or (
        domain.title if domain else LEGACY_DOMAIN_TITLE
    )
    story = [
        Spacer(1, 13 * mm),
        Paragraph(_paragraph_text(generated.report.title), styles["ReportTitle"]),
        Paragraph(_paragraph_text(domain_title), styles["DomainTitle"]),
        Paragraph(
            _paragraph_text(template.subtitle),
            styles["DomainTitle"],
        ),
        Paragraph(
            f"<b>Report ID:</b> {_paragraph_text(generated.report_id)}",
            styles["BodyCopy"],
        ),
    ]

    story.append(_section_heading(template.sample_heading, styles))
    story.append(
        _detail_table(
            [
                ("Laboratory", metadata.get("laboratory_name") or "Not provided"),
                ("Sample ID", generated.sample_id or "Not provided"),
                ("Test date", metadata.get("test_date") or "Not provided"),
                (
                    "Sample description",
                    metadata.get("sample_description") or "Not provided",
                ),
                (
                    "Experiment objective",
                    metadata.get("experiment_objective") or "Not provided",
                ),
                ("Report status", generated.report.status.value),
            ],
            document,
            styles,
        )
    )

    context = _metadata_mapping(metadata, "domain_context")
    if domain and domain.context_fields:
        story.append(_section_heading(template.context_heading, styles))
        story.append(
            _detail_table(
                [
                    (field.label, context.get(field.key) or "Not provided")
                    for field in domain.context_fields
                ],
                document,
                styles,
            )
        )

    story.append(_section_heading(template.materials_heading, styles))
    materials = _metadata_list(metadata, "materials")
    story.append(
        Paragraph(
            "<br/>".join(
                f"• {_paragraph_text(item)}" for item in materials
            )
            or "Not provided.",
            styles["BodyCopy"],
        )
    )
    story.append(_section_heading(template.methodology_heading, styles))
    procedure = _metadata_list(metadata, "procedure")
    story.append(
        Paragraph(
            "<br/>".join(
                f"{index}. {_paragraph_text(step)}"
                for index, step in enumerate(procedure, start=1)
            )
            or "Not provided.",
            styles["BodyCopy"],
        )
    )

    story.append(_section_heading(template.results_heading, styles))
    story.append(
        Paragraph(
            "Only supplied measurements are shown as values. Empty optional "
            "fields are explicitly marked as not provided. Source labels are "
            "operator-designated and are not independently verified.",
            styles["SmallCopy"],
        )
    )
    recorded_by_name = {
        item.name.casefold(): item for item in generated.report.measurements
    }
    source_by_name = {
        name.casefold(): source
        for name, source in generated.measurement_sources.items()
    }
    comparison_by_name = {
        name.casefold(): comparison
        for name, comparison in generated.reference_assessments.items()
    }
    measurement_rows = [
        [
            Paragraph("<b>Measurement</b>", styles["SmallCopy"]),
            Paragraph("<b>Value</b>", styles["SmallCopy"]),
            Paragraph("<b>Unit</b>", styles["SmallCopy"]),
            Paragraph("<b>Source</b>", styles["SmallCopy"]),
        ]
    ]
    configured_comparisons: list[str] = []
    configured_fields = domain.measurements if domain else ()
    for measurement_field in configured_fields:
        measurement = recorded_by_name.get(measurement_field.label.casefold())
        reference = measurement_field.reference_range
        if reference is not None:
            comparison = comparison_by_name.get(
                measurement_field.label.casefold()
            )
            if comparison is None:
                comparison = (
                    f"Configured range: {reference.lower:g}–{reference.upper:g} "
                    f"{reference.unit or 'unitless'}; source: {reference.source}"
                )
                if measurement is None:
                    comparison += "; measurement not provided."
            configured_comparisons.append(
                f"{measurement_field.label}: {comparison}"
            )
        value = "Not provided" if measurement is None else format(measurement.value, ".12g")
        unit = (
            "Not provided"
            if measurement is None
            else measurement.unit
        )
        source = (
            "—"
            if measurement is None
            else source_by_name.get(measurement.name.casefold(), "unspecified").title()
        )
        measurement_rows.append(
            [
                Paragraph(_paragraph_text(measurement_field.label), styles["SmallCopy"]),
                Paragraph(_paragraph_text(value), styles["BodyCopy"]),
                Paragraph(_paragraph_text(unit), styles["SmallCopy"]),
                Paragraph(_paragraph_text(source), styles["SmallCopy"]),
            ]
        )
    configured_names = {field.label.casefold() for field in configured_fields}
    for measurement in generated.report.measurements:
        if measurement.name.casefold() in configured_names:
            continue
        measurement_rows.append(
            [
                Paragraph(_paragraph_text(measurement.name), styles["SmallCopy"]),
                Paragraph(
                    _paragraph_text(format(measurement.value, ".12g")),
                    styles["BodyCopy"],
                ),
                Paragraph(
                    _paragraph_text(measurement.unit),
                    styles["SmallCopy"],
                ),
                Paragraph(
                    _paragraph_text(
                        source_by_name.get(
                            measurement.name.casefold(),
                            "unspecified",
                        ).title()
                    ),
                    styles["SmallCopy"],
                ),
            ]
        )
    if len(measurement_rows) == 1:
        measurement_rows.append(
            [
                Paragraph("No measurements provided", styles["SmallCopy"]),
                Paragraph("Not provided", styles["BodyCopy"]),
                Paragraph("—", styles["SmallCopy"]),
                Paragraph("—", styles["SmallCopy"]),
            ]
        )
    measurement_table = Table(
        measurement_rows,
        colWidths=[
            document.width * 0.34,
            document.width * 0.22,
            document.width * 0.18,
            document.width * 0.26,
        ],
        repeatRows=1,
        hAlign="LEFT",
    )
    measurement_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _PALE_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, -1), _INK),
                ("GRID", (0, 0), (-1, -1), 0.4, _GRID),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(measurement_table)
    if configured_comparisons:
        story.append(
            _section_heading(
                "Configured reference comparisons (informational only)",
                styles,
            )
        )
        story.extend(
            Paragraph(_paragraph_text(comparison), styles["SmallCopy"])
            for comparison in configured_comparisons
        )

    story.append(_section_heading("Visualization", styles))
    story.append(
        Paragraph(
            "No chart generated. This report captures individual measurements "
            "without replicate, time-series, or validated cross-analyte "
            "comparability data.",
            styles["SmallCopy"],
        )
    )

    story.append(_section_heading(template.interpretation_heading, styles))
    has_configured_ranges = bool(
        domain and any(field.reference_range for field in domain.measurements)
    )
    interpretation_notice = (
        "Configured range comparisons are sourced and informational only; they "
        "are not a universal standard or a validated domain-specific decision."
        if has_configured_ranges
        else "Not configured. No domain-specific interpretation rules or sourced "
        "reference ranges are active for this report. Recorded values are "
        "provided without an evidence-based pass/fail conclusion."
    )
    story.append(
        Paragraph(_paragraph_text(interpretation_notice), styles["BodyCopy"])
    )

    story.append(
        _section_heading(template.narrative_heading, styles)
    )
    story.append(
        Paragraph(
            "The following narrative combines configured backend text and "
            "domain report templates "
            f"({_paragraph_text(generated.report.model_id)}). It is not a "
            "measured result, validated scientific interpretation, or "
            "domain-specific decision.",
            styles["SmallCopy"],
        )
    )
    for section in generated.report.sections:
        if section.name in (SectionName.TITLE, SectionName.MATERIALS, SectionName.PROCEDURE):
            continue
        story.append(_section_heading(section.name.value.replace("_", " ").title(), styles))
        story.append(
            Paragraph(_paragraph_text(section.content), styles["BodyCopy"])
        )

    story.append(_section_heading("Quality validation", styles))
    story.append(
        Paragraph(
            "Structural and numeric validation passed. This check does not "
            "validate laboratory methods, scientific accuracy, or regulatory "
            "compliance.",
            styles["BodyCopy"],
        )
    )
    for issue in generated.validation_issues:
        story.append(
            Paragraph(
                f"• {_paragraph_text(issue.code)}: {_paragraph_text(issue.message)}",
                styles["BodyCopy"],
            )
        )
    story.append(_section_heading(template.review_heading, styles))
    story.append(
        _detail_table(
            [
                ("Prepared by", metadata.get("prepared_by") or "Not provided"),
                ("Reviewer", metadata.get("reviewer") or "Not provided"),
            ],
            document,
            styles,
        )
    )
    story.append(
        Spacer(1, 3 * mm)
    )
    story.append(
        Paragraph(
            "No approval or certification is implied by these fields. "
            "No medical or safety conclusion is provided.",
            styles["SmallCopy"],
        )
    )

    document.build(story)
    pdf_bytes = output.getvalue()
    output.close()
    if not pdf_bytes.startswith(b"%PDF-") or not pdf_bytes.rstrip().endswith(b"%%EOF"):
        raise RuntimeError("ReportLab did not produce a valid PDF document.")
    return pdf_bytes
