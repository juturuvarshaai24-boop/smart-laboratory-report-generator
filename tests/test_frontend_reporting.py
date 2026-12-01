"""Tests for report generation, PDF export, and persistent report history."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from frontend.reporting import (
    ReportInputError,
    ReportPDFUnavailableError,
    ReportStorageError,
    ReportStore,
    generate_and_store_report,
    generate_report,
)
from frontend.reporting.pdf import create_report_pdf


def valid_report_input(
    *,
    sample_id: str = "SAMPLE-001",
) -> dict[str, object]:
    return {
        "title": "Water quality test",
        "objective": "record a pH measurement",
        "sample_id": sample_id,
        "laboratory_name": "Example Laboratory",
        "test_date": "2026-11-29",
        "sample_description": "Submitted water sample",
        "materials": ["pH meter"],
        "procedure": ["Calibrate the meter", "Measure the sample"],
        "measurements": [
            {
                "name": "pH",
                "value": 7.2,
                "unit": "",
                "source": "measured",
            },
            {
                "name": "sample mass",
                "value": 12.5,
                "unit": "g",
                "source": "calculated",
            },
        ],
    }


class ReportGenerationTests(unittest.TestCase):
    def test_valid_report_reuses_existing_generator_and_validator(self) -> None:
        generated = generate_report(valid_report_input())

        self.assertEqual(generated.sample_id, "SAMPLE-001")
        self.assertEqual(generated.report.status.value, "generated")
        self.assertEqual(generated.report.model_id, "mock-lab-v1")
        self.assertEqual(len(generated.report.measurements), 2)
        self.assertEqual(
            generated.measurement_sources,
            {"pH": "measured", "sample mass": "calculated"},
        )
        self.assertEqual(
            generated.report.metadata["laboratory_name"],
            "Example Laboratory",
        )

    def test_invalid_measurement_inputs_are_rejected(self) -> None:
        raw = valid_report_input()
        raw["measurements"] = [
            {
                "name": "pH",
                "value": float("nan"),
                "unit": "",
                "source": "measured",
            }
        ]

        with self.assertRaises(ReportInputError) as raised:
            generate_report(raw)

        self.assertTrue(
            any("finite" in issue for issue in raised.exception.issues)
        )

    def test_unrecognized_units_are_reported_by_existing_validator(self) -> None:
        raw = valid_report_input()
        raw["measurements"] = [
            {
                "name": "pH",
                "value": 7.2,
                "unit": "made-up-unit",
                "source": "measured",
            }
        ]

        with self.assertRaises(ReportInputError) as raised:
            generate_report(raw)

        self.assertTrue(
            any(
                "unrecognized unit" in issue
                for issue in raised.exception.issues
            )
        )

    def test_missing_required_fields_are_rejected(self) -> None:
        raw = valid_report_input()
        raw["sample_id"] = " "
        raw["laboratory_name"] = ""
        raw["measurements"] = []

        with self.assertRaises(ReportInputError) as raised:
            generate_report(raw)

        joined = " ".join(raised.exception.issues)
        self.assertIn("Sample ID is required", joined)
        self.assertIn("Laboratory name is required", joined)

    def test_partial_measurements_are_not_silently_discarded(self) -> None:
        raw = valid_report_input()
        raw["measurements"] = [
            {"name": "pH", "value": None, "unit": "", "source": "measured"}
        ]

        with self.assertRaises(ReportInputError) as raised:
            generate_report(raw)

        self.assertTrue(
            any(
                "numeric value is required" in issue
                for issue in raised.exception.issues
            )
        )


class ReportPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.store = ReportStore(self.root)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _create(self, sample_id: str = "SAMPLE-001"):
        return generate_and_store_report(
            valid_report_input(sample_id=sample_id),
            self.store,
        )

    def test_pdf_generation_returns_nonempty_pdf_content(self) -> None:
        generated = generate_report(valid_report_input())
        content = create_report_pdf(generated)

        self.assertGreater(len(content), 500)
        self.assertTrue(content.startswith(b"%PDF-"))
        self.assertTrue(content.rstrip().endswith(b"%%EOF"))

    def test_pdf_supports_common_non_ascii_report_text(self) -> None:
        raw = valid_report_input()
        raw["title"] = "Micron analysis – α"
        raw["sample_description"] = "Concentration: 5 µg/L"
        generated = generate_report(raw)

        content = create_report_pdf(generated)

        self.assertTrue(content.startswith(b"%PDF-"))
        self.assertTrue(content.rstrip().endswith(b"%%EOF"))

    def test_pdf_is_saved_as_a_nonempty_file(self) -> None:
        generated = self._create()
        entry = self.store.get(generated.report_id)

        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertTrue(entry.pdf_available)
        pdf_path = self.root / "pdfs" / f"{generated.report_id}.pdf"
        self.assertTrue(pdf_path.is_file())
        self.assertGreater(pdf_path.stat().st_size, 500)

    def test_report_ids_are_unique(self) -> None:
        first = self._create()
        second = self._create()

        self.assertNotEqual(first.report_id, second.report_id)

    def test_saved_report_appears_in_history(self) -> None:
        generated = self._create()
        entries = self.store.list_reports()

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].report_id, generated.report_id)
        self.assertEqual(entries[0].sample_id, "SAMPLE-001")
        self.assertEqual(entries[0].status, "generated")

    def test_report_can_be_retrieved_by_id(self) -> None:
        generated = self._create()
        entry = self.store.get(generated.report_id)

        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry.report.title, "Water quality test")
        self.assertEqual(entry.report.metadata["test_date"], "2026-11-29")

    def test_history_search_filters_report_and_sample_ids(self) -> None:
        first = self._create("WATER-001")
        self._create("WATER-002")
        self._create("SOIL-001")

        by_sample = self.store.list_reports(sample_id_query="water-")
        by_report_id = self.store.list_reports(
            report_id_query=first.report_id[:8]
        )

        self.assertEqual(
            {entry.sample_id for entry in by_sample},
            {"WATER-001", "WATER-002"},
        )
        self.assertEqual([entry.report_id for entry in by_report_id], [first.report_id])

    def test_saved_pdf_can_be_downloaded(self) -> None:
        generated = self._create()
        content = self.store.read_pdf(generated.report_id)

        self.assertTrue(content.startswith(b"%PDF-"))
        self.assertTrue(content.rstrip().endswith(b"%%EOF"))

    def test_missing_pdf_is_reported_without_losing_history(self) -> None:
        generated = self._create()
        pdf_path = self.root / "pdfs" / f"{generated.report_id}.pdf"
        pdf_path.unlink()

        entry = self.store.get(generated.report_id)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertFalse(entry.pdf_available)
        with self.assertRaises(ReportPDFUnavailableError):
            self.store.read_pdf(generated.report_id)

    def test_corrupted_pdf_is_reported(self) -> None:
        generated = self._create()
        pdf_path = self.root / "pdfs" / f"{generated.report_id}.pdf"
        pdf_path.write_bytes(b"not-a-pdf")

        with self.assertRaises(ReportPDFUnavailableError):
            self.store.read_pdf(generated.report_id)

    def test_existing_pdf_is_not_overwritten_on_duplicate_report_id(self) -> None:
        generated = generate_report(valid_report_input())
        original_pdf = create_report_pdf(generated)
        self.store.save(generated, original_pdf)

        with self.assertRaises(ReportStorageError):
            self.store.save(generated, create_report_pdf(generated))

        saved_pdf = self.store.read_pdf(generated.report_id)
        self.assertEqual(saved_pdf, original_pdf)


if __name__ == "__main__":
    unittest.main()
