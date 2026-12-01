"""Reusable laboratory report generation, PDF, and history services."""

from .domains import (
    DOMAIN_BY_KEY,
    DOMAINS,
    ContextField,
    LaboratoryDomain,
    MeasurementField,
    ReferenceRange,
    ReportTemplate,
)
from .service import (
    GeneratedReport,
    ReportInputError,
    generate_and_store_report,
    generate_report,
    save_generated_report,
)
from .storage import (
    ReportHistoryEntry,
    ReportPDFUnavailableError,
    ReportStorageError,
    ReportStore,
)

__all__ = [
    "GeneratedReport",
    "ContextField",
    "DOMAIN_BY_KEY",
    "DOMAINS",
    "LaboratoryDomain",
    "MeasurementField",
    "ReferenceRange",
    "ReportTemplate",
    "ReportHistoryEntry",
    "ReportInputError",
    "ReportPDFUnavailableError",
    "ReportStorageError",
    "ReportStore",
    "generate_and_store_report",
    "generate_report",
    "save_generated_report",
]
