"""Validation and orchestration around the existing report generator."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from model.config import ModelConfig
from model.generator import LabReportGenerator
from model.preprocessing import PreprocessingError, preprocess
from model.schemas import LabReport, SectionName, ValidationIssue
from model.validator import validate_report

from .domains import (
    LEGACY_DOMAIN_KEY,
    LEGACY_DOMAIN_TITLE,
    get_domain,
    validate_domain_measurements,
)


class ReportInputError(ValueError):
    """Raised when a report form cannot safely produce a valid report."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("; ".join(issues))


@dataclass(frozen=True)
class GeneratedReport:
    report_id: str
    sample_id: str
    created_at: str
    report: LabReport
    measurement_sources: dict[str, str]
    validation_issues: tuple[ValidationIssue, ...] = ()
    domain_id: str = LEGACY_DOMAIN_KEY
    reference_assessments: dict[str, str] = field(default_factory=dict)


def _domain_conclusion(label: str, measurement_count: int) -> str:
    if measurement_count == 0:
        summary = f"no supplied {label} measurements"
    elif measurement_count == 1:
        summary = f"1 supplied {label} measurement"
    else:
        summary = f"{measurement_count} supplied {label} measurements"
    return (
        f"This report documents {summary}. No scientific pass/fail "
        "assessment has been configured."
    )


def _validate_form_input(raw: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    required_fields = {
        "title": "Report title",
        "objective": "Experiment objective",
        "sample_id": "Sample ID",
        "laboratory_name": "Laboratory name",
        "sample_description": "Sample description",
        "test_date": "Test date",
    }
    for key, label in required_fields.items():
        value = raw.get(key)
        if value is None or not str(value).strip():
            issues.append(f"{label} is required.")
    if "metadata" in raw and not isinstance(raw["metadata"], dict):
        issues.append("Additional report metadata must be a mapping.")
    if "domain_context" in raw and not isinstance(raw["domain_context"], dict):
        issues.append("Domain-specific report details must be a mapping.")

    test_date = raw.get("test_date")
    if test_date:
        try:
            date.fromisoformat(str(test_date))
        except ValueError:
            issues.append("Test date must be a valid ISO date (YYYY-MM-DD).")

    domain_key = str(raw.get("domain") or LEGACY_DOMAIN_KEY).strip()
    if domain_key != LEGACY_DOMAIN_KEY:
        try:
            domain = get_domain(domain_key)
        except ValueError as exc:
            issues.append(str(exc))
            domain = None
    else:
        domain = None

    measurements = raw.get("measurements")
    if not isinstance(measurements, list):
        issues.append("Measurements must be provided as a list.")
        return issues
    for index, measurement in enumerate(measurements, start=1):
        label = f"Measurement {index}"
        if not isinstance(measurement, dict):
            issues.append(f"{label} must be a measurement record.")
            continue
        name = str(measurement.get("name") or "").strip()
        value = measurement.get("value")
        raw_unit = measurement.get("unit")
        unit = str(raw_unit).strip() if raw_unit is not None else None
        source = str(measurement.get("source") or "").strip().lower()
        if not name:
            issues.append(f"{label}: name is required.")
        if value is None or isinstance(value, bool):
            issues.append(f"{label}: numeric value is required.")
        else:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError):
                issues.append(f"{label}: value must be numeric.")
            else:
                if not math.isfinite(numeric_value):
                    issues.append(f"{label}: value must be finite.")
        if unit is None:
            issues.append(
                f"{label}: choose a unit or explicitly select unitless."
            )
        if source not in {"measured", "calculated"}:
            issues.append(
                f"{label}: source must be measured or calculated."
            )
    if domain is not None:
        domain_issues, _ = validate_domain_measurements(domain, measurements)
        issues.extend(domain_issues)
    return issues


def generate_report(
    raw: dict[str, Any],
    *,
    config: ModelConfig | None = None,
) -> GeneratedReport:
    """Validate form input, call the existing generator, then validate output."""
    if not isinstance(raw, dict):
        raise ReportInputError(["Report input must be a mapping."])

    issues = _validate_form_input(raw)
    if issues:
        raise ReportInputError(issues)

    domain_key = str(raw.get("domain") or LEGACY_DOMAIN_KEY).strip()
    domain = get_domain(domain_key) if domain_key != LEGACY_DOMAIN_KEY else None
    domain_title = domain.title if domain else LEGACY_DOMAIN_TITLE
    reference_assessments: dict[str, str] = {}
    if domain is not None:
        _, reference_assessments = validate_domain_measurements(
            domain,
            raw["measurements"],
        )

    metadata = dict(raw.get("metadata") or {})
    metadata.update(
        {
            "sample_id": str(raw["sample_id"]).strip(),
            "laboratory_name": str(raw["laboratory_name"]).strip(),
            "test_date": str(raw["test_date"]).strip(),
            "sample_description": str(raw["sample_description"]).strip(),
            "experiment_objective": str(raw["objective"]).strip(),
            "domain": domain_key,
            "domain_title": domain_title,
            "prepared_by": str(raw.get("prepared_by") or "").strip(),
            "reviewer": str(raw.get("reviewer") or "").strip(),
            "domain_context": json.dumps(
                {
                    field.key: str(
                        raw.get("domain_context", {}).get(field.key, "")
                    ).strip()
                    for field in (domain.context_fields if domain else ())
                },
                ensure_ascii=False,
            ),
            "reference_assessments": json.dumps(
                reference_assessments,
                ensure_ascii=False,
            ),
        }
    )
    normalized_measurements = [
        {
            "name": str(item["name"]).strip(),
            "value": item["value"],
            "unit": str(item["unit"]).strip(),
        }
        for item in raw["measurements"]
    ]
    generator_input = {
        "title": raw["title"],
        "objective": raw["objective"],
        "materials": raw.get("materials", []),
        "procedure": raw.get("procedure", []),
        "measurements": normalized_measurements,
        "metadata": metadata,
    }

    try:
        experiment = preprocess(generator_input)
    except PreprocessingError as exc:
        raise ReportInputError([str(exc)]) from exc

    experiment.metadata["materials"] = json.dumps(
        experiment.materials,
        ensure_ascii=False,
    )
    experiment.metadata["procedure"] = json.dumps(
        experiment.procedure,
        ensure_ascii=False,
    )
    resolved_config = config or ModelConfig(backend="mock")
    report = LabReportGenerator(config=resolved_config).generate_from_input(
        experiment
    )
    if domain is not None:
        conclusion = report.get_section(SectionName.CONCLUSION)
        if conclusion is not None:
            conclusion.content = _domain_conclusion(
                domain.conclusion_measurement_label,
                len(experiment.measurements),
            )
    validation = validate_report(report)
    if not validation.is_valid:
        raise ReportInputError(
            [issue.message for issue in validation.issues]
        )

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    report_id = str(uuid.uuid4())
    report.metadata["report_id"] = report_id
    report.metadata["report_generated_at"] = created_at

    sources = {
        str(item["name"]).strip(): str(item["source"]).strip().lower()
        for item in raw["measurements"]
    }
    return GeneratedReport(
        report_id=report_id,
        sample_id=str(raw["sample_id"]).strip(),
        created_at=created_at,
        report=report,
        measurement_sources=sources,
        validation_issues=tuple(validation.issues),
        domain_id=domain_key,
        reference_assessments=reference_assessments,
    )


def save_generated_report(generated: GeneratedReport, store: Any) -> None:
    """Create the PDF and persist an already-previewed report."""
    from .pdf import create_report_pdf

    pdf_content = create_report_pdf(generated)
    store.save(generated, pdf_content)


def generate_and_store_report(
    raw: dict[str, Any],
    store: Any,
    *,
    config: ModelConfig | None = None,
) -> GeneratedReport:
    """Generate a report, create its PDF, and persist both as one operation."""
    generated = generate_report(raw, config=config)
    save_generated_report(generated, store)
    return generated
