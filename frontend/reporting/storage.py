"""SQLite-backed report history and durable PDF storage."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from model.schemas import (
    LabReport,
    Measurement,
    ReportSection,
    ReportStatus,
    SectionName,
)

from .domains import LEGACY_DOMAIN_KEY
from .service import GeneratedReport

_REPORT_ID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


class ReportStorageError(RuntimeError):
    """Raised when report metadata cannot be saved or retrieved."""


class ReportPDFUnavailableError(ReportStorageError):
    """Raised when a report PDF is missing or corrupt."""


@dataclass(frozen=True)
class ReportHistoryEntry:
    report_id: str
    sample_id: str
    created_at: str
    status: str
    domain_id: str
    report: LabReport
    measurement_sources: dict[str, str]
    reference_assessments: dict[str, str]
    pdf_available: bool


def _serialize(generated: GeneratedReport) -> str:
    report = generated.report
    payload = {
        "title": report.title,
        "model_id": report.model_id,
        "status": report.status.value,
        "metadata": report.metadata,
        "measurements": [
            {"name": item.name, "value": item.value, "unit": item.unit}
            for item in report.measurements
        ],
        "sections": [
            {"name": section.name.value, "content": section.content}
            for section in report.sections
        ],
        "measurement_sources": generated.measurement_sources,
        "domain_id": generated.domain_id,
        "reference_assessments": generated.reference_assessments,
        "validation_issues": [
            {"code": issue.code, "message": issue.message}
            for issue in generated.validation_issues
        ],
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _deserialize(
    payload: str,
) -> tuple[LabReport, dict[str, str], str, dict[str, str]]:
    try:
        data = json.loads(payload)
        metadata = data.get("metadata") or {}
        report = LabReport(
            title=data["title"],
            sections=[
                ReportSection(
                    name=SectionName(section["name"]),
                    content=section["content"],
                )
                for section in data["sections"]
            ],
            measurements=[
                Measurement(
                    name=item["name"],
                    value=float(item["value"]),
                    unit=item["unit"],
                )
                for item in data["measurements"]
            ],
            status=ReportStatus(data["status"]),
            model_id=data["model_id"],
            metadata={str(key): str(value) for key, value in metadata.items()},
        )
        sources = {
            str(name): str(source)
            for name, source in data.get("measurement_sources", {}).items()
        }
        references = {
            str(name): str(assessment)
            for name, assessment in data.get("reference_assessments", {}).items()
        }
        domain_id = str(
            data.get("domain_id")
            or report.metadata.get("domain")
            or LEGACY_DOMAIN_KEY
        )
        return report, sources, domain_id, references
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ReportStorageError("Stored report data is invalid or corrupted.") from exc


class ReportStore:
    """Persist report metadata in SQLite and PDFs under a stable directory."""

    def __init__(self, root: Path | str | None = None) -> None:
        configured_root = root or os.environ.get("LAB_REPORT_STORAGE_DIR")
        self.root = (
            Path(configured_root).expanduser()
            if configured_root
            else Path(__file__).resolve().parents[2] / "reports" / "generated"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.pdf_dir = self.root / "pdfs"
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = self.root / "report_history.sqlite3"
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection_scope(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        try:
            with self._connection_scope() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reports (
                        report_id TEXT PRIMARY KEY,
                        sample_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        report_json TEXT NOT NULL,
                        pdf_relative_path TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_reports_created_at
                    ON reports(created_at DESC)
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_reports_sample_id
                    ON reports(sample_id)
                    """
                )
        except sqlite3.Error as exc:
            raise ReportStorageError("Could not initialize report history.") from exc

    @staticmethod
    def _validate_id(report_id: str) -> None:
        if not _REPORT_ID_PATTERN.fullmatch(report_id):
            raise ValueError("report_id must be a UUID")

    def _pdf_path(self, report_id: str) -> Path:
        self._validate_id(report_id)
        return self.pdf_dir / f"{report_id}.pdf"

    def save(self, generated: GeneratedReport, pdf_content: bytes) -> None:
        """Save the PDF and report row without replacing an existing report."""
        self._validate_id(generated.report_id)
        if not pdf_content.startswith(b"%PDF-") or not pdf_content.rstrip().endswith(
            b"%%EOF"
        ):
            raise ReportPDFUnavailableError("Generated PDF content is invalid.")

        pdf_path = self._pdf_path(generated.report_id)
        relative_path = pdf_path.relative_to(self.root).as_posix()
        created_pdf = False
        try:
            with pdf_path.open("xb") as pdf_file:
                created_pdf = True
                pdf_file.write(pdf_content)
            with self._connection_scope() as connection:
                connection.execute(
                    """
                    INSERT INTO reports (
                        report_id, sample_id, created_at, status,
                        report_json, pdf_relative_path
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        generated.report_id,
                        generated.sample_id,
                        generated.created_at,
                        generated.report.status.value,
                        _serialize(generated),
                        relative_path,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            if created_pdf:
                pdf_path.unlink(missing_ok=True)
            raise ReportStorageError(
                f"Report ID already exists: {generated.report_id}"
            ) from exc
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            if created_pdf:
                pdf_path.unlink(missing_ok=True)
            raise ReportStorageError(
                f"Could not persist report {generated.report_id}."
            ) from exc

    def _entry(self, row: sqlite3.Row) -> ReportHistoryEntry:
        report, sources, domain_id, references = _deserialize(row["report_json"])
        pdf_path = self._pdf_path(row["report_id"])
        return ReportHistoryEntry(
            report_id=row["report_id"],
            sample_id=row["sample_id"],
            created_at=row["created_at"],
            status=row["status"],
            domain_id=domain_id,
            report=report,
            measurement_sources=sources,
            reference_assessments=references,
            pdf_available=pdf_path.is_file(),
        )

    def get(self, report_id: str) -> ReportHistoryEntry | None:
        """Retrieve one report by its UUID."""
        self._validate_id(report_id)
        try:
            with self._connection_scope() as connection:
                row = connection.execute(
                    "SELECT * FROM reports WHERE report_id = ?",
                    (report_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise ReportStorageError("Could not retrieve report history.") from exc
        return self._entry(row) if row else None

    def list_reports(
        self,
        *,
        report_id_query: str = "",
        sample_id_query: str = "",
        limit: int = 200,
    ) -> list[ReportHistoryEntry]:
        """Search report and sample IDs using case-insensitive substring match."""
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        try:
            with self._connection_scope() as connection:
                rows = connection.execute(
                    """
                    SELECT * FROM reports
                    WHERE instr(lower(report_id), lower(?)) > 0
                      AND instr(lower(sample_id), lower(?)) > 0
                    ORDER BY created_at DESC, report_id DESC
                    LIMIT ?
                    """,
                    (report_id_query.strip(), sample_id_query.strip(), limit),
                ).fetchall()
        except sqlite3.Error as exc:
            raise ReportStorageError("Could not search report history.") from exc
        return [self._entry(row) for row in rows]

    def read_pdf(self, report_id: str) -> bytes:
        """Read a saved PDF, reporting missing or truncated files explicitly."""
        entry = self.get(report_id)
        if entry is None:
            raise ReportPDFUnavailableError(
                f"No saved report exists with ID {report_id}."
            )
        if not entry.pdf_available:
            raise ReportPDFUnavailableError(
                f"The PDF for report {report_id} is missing."
            )
        pdf_path = self._pdf_path(report_id)
        try:
            content = pdf_path.read_bytes()
        except OSError as exc:
            raise ReportPDFUnavailableError(
                f"The PDF for report {report_id} could not be read."
            ) from exc
        if not content.startswith(b"%PDF-") or not content.rstrip().endswith(
            b"%%EOF"
        ):
            raise ReportPDFUnavailableError(
                f"The PDF for report {report_id} is corrupted."
            )
        return content
