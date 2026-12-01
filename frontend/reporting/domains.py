"""Configurable domain templates and domain-aware measurement validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from model.units import CANONICAL_UNITS, normalize_unit


@dataclass(frozen=True)
class ReferenceRange:
    """A sourced comparison range; no scientific ranges are assumed by default."""

    lower: float
    upper: float
    source: str
    unit: str = ""

    def __post_init__(self) -> None:
        bounds = (self.lower, self.upper)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in bounds
        ):
            raise ValueError("Reference range bounds must be finite.")
        if self.lower > self.upper:
            raise ValueError("Reference range lower bound must not exceed upper bound.")
        if not self.source.strip():
            raise ValueError("Reference ranges require a source.")


@dataclass(frozen=True)
class MeasurementField:
    key: str
    label: str
    units: tuple[str, ...]
    reference_range: ReferenceRange | None = None

    def __post_init__(self) -> None:
        normalized_units = {normalize_unit(unit) for unit in self.units}
        if not self.units or not normalized_units.issubset(CANONICAL_UNITS):
            raise ValueError(f"{self.label} has an unrecognized configured unit.")
        if (
            self.reference_range is not None
            and normalize_unit(self.reference_range.unit)
            not in normalized_units
        ):
            raise ValueError(
                f"{self.label} reference range unit must be one of its configured units."
            )


@dataclass(frozen=True)
class ContextField:
    key: str
    label: str
    help_text: str = ""


@dataclass(frozen=True)
class ReportTemplate:
    subtitle: str
    sample_heading: str
    context_heading: str
    materials_heading: str
    methodology_heading: str
    results_heading: str
    interpretation_heading: str
    narrative_heading: str
    review_heading: str


@dataclass(frozen=True)
class LaboratoryDomain:
    key: str
    title: str
    description: str
    measurements: tuple[MeasurementField, ...]
    report_template: ReportTemplate
    context_fields: tuple[ContextField, ...] = ()
    default_objective: str = "document the supplied laboratory measurements"
    conclusion_measurement_label: str = "laboratory"


DOMAINS: tuple[LaboratoryDomain, ...] = (
    LaboratoryDomain(
        key="water_quality",
        title="Water Quality Testing",
        description="Record water sample observations and measurements.",
        measurements=(
            MeasurementField("ph", "pH", ("",)),
            MeasurementField("turbidity", "Turbidity", ("NTU",)),
            MeasurementField("dissolved_oxygen", "Dissolved oxygen", ("mg/L",)),
            MeasurementField("conductivity", "Conductivity", ("µS/cm",)),
            MeasurementField("temperature", "Temperature", ("C", "K")),
        ),
        report_template=ReportTemplate(
            subtitle="Water quality analytical report",
            sample_heading="Water sample information",
            context_heading="Water test details",
            materials_heading="Water testing equipment and materials",
            methodology_heading="Water sampling and test methodology",
            results_heading="Water quality results",
            interpretation_heading="Water quality interpretation",
            narrative_heading="Generated narrative — not experimental evidence",
            review_heading="Report preparation and review",
        ),
        default_objective="document the supplied water quality measurements",
        conclusion_measurement_label="water quality",
    ),
    LaboratoryDomain(
        key="soil_testing",
        title="Soil Testing",
        description="Record soil sample characteristics and measurements.",
        measurements=(
            MeasurementField("soil_ph", "Soil pH", ("",)),
            MeasurementField("moisture", "Moisture", ("%",)),
            MeasurementField("nitrogen", "Nitrogen", ("mg/kg", "g/kg")),
            MeasurementField("phosphorus", "Phosphorus", ("mg/kg", "g/kg")),
            MeasurementField("potassium", "Potassium", ("mg/kg", "g/kg")),
        ),
        report_template=ReportTemplate(
            subtitle="Soil analysis report",
            sample_heading="Soil sample information",
            context_heading="Soil test details",
            materials_heading="Soil testing equipment and materials",
            methodology_heading="Soil preparation and test methodology",
            results_heading="Soil test results",
            interpretation_heading="Soil result interpretation",
            narrative_heading="Generated narrative — not experimental evidence",
            review_heading="Report preparation and review",
        ),
        default_objective="document the supplied soil test measurements",
        conclusion_measurement_label="soil",
    ),
    LaboratoryDomain(
        key="chemical_testing",
        title="Chemical Testing",
        description="Record chemical sample identity, methods and measurements.",
        measurements=(
            MeasurementField(
                "concentration",
                "Concentration",
                ("mg/L", "g/L", "mol/L", "%"),
            ),
            MeasurementField("purity", "Purity", ("%",)),
            MeasurementField("sample_quantity", "Sample quantity", ("g", "mg", "mL", "L")),
        ),
        context_fields=(
            ContextField("chemical_name", "Chemical name"),
            ContextField("testing_method", "Testing method"),
        ),
        report_template=ReportTemplate(
            subtitle="Chemical analysis report",
            sample_heading="Chemical sample information",
            context_heading="Chemical identity and test method",
            materials_heading="Analytical equipment and materials",
            methodology_heading="Analytical methodology",
            results_heading="Chemical analytical results",
            interpretation_heading="Chemical result interpretation",
            narrative_heading="Generated narrative — not experimental evidence",
            review_heading="Report preparation and review",
        ),
        default_objective="document the supplied chemical test measurements",
        conclusion_measurement_label="chemical",
    ),
    LaboratoryDomain(
        key="food_quality",
        title="Food Quality Testing",
        description="Record food sample condition and composition measurements.",
        measurements=(
            MeasurementField("moisture", "Moisture", ("%",)),
            MeasurementField("acidity", "Acidity", ("%", "mol/L")),
            MeasurementField("protein", "Protein", ("%",)),
            MeasurementField("fat", "Fat", ("%",)),
        ),
        context_fields=(
            ContextField("sample_condition", "Sample condition"),
        ),
        report_template=ReportTemplate(
            subtitle="Food quality laboratory report",
            sample_heading="Food sample information",
            context_heading="Food sample condition",
            materials_heading="Food testing equipment and materials",
            methodology_heading="Food testing methodology",
            results_heading="Food quality results",
            interpretation_heading="Food result interpretation",
            narrative_heading="Generated narrative — not experimental evidence",
            review_heading="Report preparation and review",
        ),
        default_objective="document the supplied food quality measurements",
        conclusion_measurement_label="food quality",
    ),
)

DOMAIN_BY_KEY = {domain.key: domain for domain in DOMAINS}
LEGACY_DOMAIN_KEY = "general"
LEGACY_DOMAIN_TITLE = "General laboratory report (legacy)"
LEGACY_REPORT_TEMPLATE = ReportTemplate(
    subtitle="General laboratory report",
    sample_heading="Laboratory and sample information",
    context_heading="Additional details",
    materials_heading="Materials and equipment",
    methodology_heading="Methodology",
    results_heading="Measurement results",
    interpretation_heading="Scientific interpretation",
    narrative_heading="Generated narrative — not experimental evidence",
    review_heading="Review and authorization",
)


def get_domain(domain_key: str) -> LaboratoryDomain:
    """Return a configured supported domain."""
    try:
        return DOMAIN_BY_KEY[domain_key]
    except KeyError:
        raise ValueError(f"Unsupported laboratory domain: {domain_key!r}") from None


def validate_domain_measurements(
    domain: LaboratoryDomain,
    measurements: list[dict[str, Any]],
) -> tuple[list[str], dict[str, str]]:
    """Validate field-specific units and report sourced reference comparisons."""
    issues: list[str] = []
    comparisons: dict[str, str] = {}
    fields_by_key = {field.key: field for field in domain.measurements}
    fields_by_label = {field.label.casefold(): field for field in domain.measurements}
    for index, measurement in enumerate(measurements, start=1):
        field_key = measurement.get("field_key")
        name = str(measurement.get("name") or "").strip()
        configured = fields_by_key.get(str(field_key)) if field_key else None
        configured = configured or fields_by_label.get(name.casefold())
        if (
            configured
            and field_key
            and name.casefold() != configured.label.casefold()
        ):
            issues.append(
                f"Measurement {index}: field name does not match the selected "
                f"domain field {configured.label!r}."
            )
            continue
        raw_unit = str(measurement.get("unit") or "")
        unit = normalize_unit(raw_unit.strip())
        if configured and unit not in configured.units:
            allowed = ", ".join(item or "unitless" for item in configured.units)
            issues.append(
                f"Measurement {index} ({configured.label}): unit must be one "
                f"of the configured units: {allowed}."
            )
            continue
        if not configured and unit not in CANONICAL_UNITS:
            issues.append(
                f"Measurement {index} ({name or 'custom'}): unit "
                f"{raw_unit!r} is not recognized."
            )
            continue

        reference = configured.reference_range if configured else None
        if reference is not None:
            reference_unit = normalize_unit(reference.unit)
            source_note = (
                f"reference range {reference.lower:g}–{reference.upper:g} "
                f"{reference_unit or 'unitless'}; source: {reference.source}"
            )
            if reference_unit != unit:
                comparisons[name] = (
                    f"Comparison unavailable: measurement unit {unit or 'unitless'} "
                    f"does not match {source_note}"
                )
                continue
            try:
                value = float(measurement["value"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            result = (
                "Within configured range"
                if reference.lower <= value <= reference.upper
                else "Outside configured range"
            )
            comparisons[name] = f"{result} ({source_note})"
    return issues, comparisons
