"""Tests for configurable laboratory domains and legacy report compatibility."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from frontend.reporting import (
    DOMAIN_BY_KEY,
    DOMAINS,
    ReferenceRange,
    ReportInputError,
    ReportStore,
    generate_and_store_report,
    generate_report,
)
from frontend.reporting.domains import validate_domain_measurements
from frontend.reporting.pdf import create_report_pdf
from model.schemas import SectionName


def report_input() -> dict[str, object]:
    return {
        "title": "Domain report",
        "objective": "record supplied laboratory values",
        "sample_id": "DOMAIN-001",
        "laboratory_name": "Example Laboratory",
        "test_date": "2026-11-29",
        "sample_description": "Submitted sample",
        "materials": ["Instrument actually used"],
        "procedure": ["Recorded step"],
        "measurements": [],
    }


class LaboratoryDomainTests(unittest.TestCase):
    def test_all_supported_domains_have_independent_field_definitions(self) -> None:
        self.assertEqual(
            {domain.key for domain in DOMAINS},
            {
                "water_quality",
                "soil_testing",
                "chemical_testing",
                "food_quality",
            },
        )
        self.assertEqual(len(DOMAIN_BY_KEY), 4)
        self.assertEqual(len({id(domain.measurements) for domain in DOMAINS}), 4)
        self.assertEqual(
            len({domain.report_template.subtitle for domain in DOMAINS}),
            4,
        )
        self.assertIn("Turbidity", [field.label for field in DOMAIN_BY_KEY["water_quality"].measurements])
        self.assertIn("Nitrogen", [field.label for field in DOMAIN_BY_KEY["soil_testing"].measurements])
        self.assertIn("Chemical name", [field.label for field in DOMAIN_BY_KEY["chemical_testing"].context_fields])
        self.assertIn("Sample condition", [field.label for field in DOMAIN_BY_KEY["food_quality"].context_fields])

    def test_every_domain_generates_a_valid_report_and_pdf(self) -> None:
        for domain in DOMAINS:
            with self.subTest(domain=domain.key):
                raw = report_input()
                field = domain.measurements[0]
                raw["domain"] = domain.key
                raw["measurements"] = [
                    {
                        "field_key": field.key,
                        "name": field.label,
                        "value": 4.5,
                        "unit": field.units[0],
                        "source": "measured",
                    }
                ]

                generated = generate_report(raw)
                pdf = create_report_pdf(generated)

                self.assertEqual(generated.domain_id, domain.key)
                self.assertEqual(generated.report.metadata["domain"], domain.key)
                self.assertEqual(len(generated.report.measurements), 1)
                self.assertTrue(pdf.startswith(b"%PDF-"))
                self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))

    def test_missing_optional_domain_measurements_are_allowed_and_not_inferred(self) -> None:
        raw = report_input()
        raw["domain"] = "water_quality"

        generated = generate_report(raw)
        pdf = create_report_pdf(generated)

        self.assertEqual(generated.report.measurements, [])
        conclusion = generated.report.get_section(SectionName.CONCLUSION)
        self.assertIsNotNone(conclusion)
        assert conclusion is not None
        self.assertEqual(
            conclusion.content,
            "This report documents no supplied water quality measurements. "
            "No scientific pass/fail assessment has been configured.",
        )
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))

    def test_domain_objectives_and_conclusions_use_domain_specific_labels(self) -> None:
        for domain in DOMAINS:
            with self.subTest(domain=domain.key):
                raw = report_input()
                field = domain.measurements[0]
                raw["domain"] = domain.key
                raw["objective"] = domain.default_objective
                raw["measurements"] = [
                    {
                        "field_key": field.key,
                        "name": field.label,
                        "value": 4.5,
                        "unit": field.units[0],
                        "source": "measured",
                    }
                ]

                generated = generate_report(raw)

                objective = generated.report.get_section(SectionName.OBJECTIVE)
                conclusion = generated.report.get_section(SectionName.CONCLUSION)
                self.assertIsNotNone(objective)
                self.assertIsNotNone(conclusion)
                assert objective is not None
                assert conclusion is not None
                self.assertEqual(
                    objective.content,
                    f"The objective of this report is to "
                    f"{domain.default_objective}.",
                )
                self.assertEqual(
                    conclusion.content,
                    "This report documents 1 supplied "
                    f"{domain.conclusion_measurement_label} measurement. "
                    "No scientific pass/fail assessment has been configured.",
                )

    def test_soil_conclusion_counts_all_five_supplied_measurements(self) -> None:
        domain = DOMAIN_BY_KEY["soil_testing"]
        raw = report_input()
        raw["domain"] = domain.key
        raw["objective"] = domain.default_objective
        raw["measurements"] = [
            {
                "field_key": field.key,
                "name": field.label,
                "value": index + 1.0,
                "unit": field.units[0],
                "source": "measured",
            }
            for index, field in enumerate(domain.measurements)
        ]

        generated = generate_report(raw)
        conclusion = generated.report.get_section(SectionName.CONCLUSION)

        self.assertIsNotNone(conclusion)
        assert conclusion is not None
        self.assertEqual(
            conclusion.content,
            "This report documents 5 supplied soil measurements. "
            "No scientific pass/fail assessment has been configured.",
        )

    def test_soil_objective_uses_report_purpose_wording(self) -> None:
        raw = report_input()
        raw["domain"] = "soil_testing"
        raw["objective"] = "document the supplied soil test measurements"

        generated = generate_report(raw)

        objective = generated.report.get_section(SectionName.OBJECTIVE)
        self.assertIsNotNone(objective)
        assert objective is not None
        self.assertEqual(
            objective.content,
            "The objective of this report is to document the supplied soil "
            "test measurements.",
        )

    def test_domain_specific_unit_mismatch_is_rejected(self) -> None:
        raw = report_input()
        raw["domain"] = "water_quality"
        raw["measurements"] = [
            {
                "field_key": "turbidity",
                "name": "Turbidity",
                "value": 3.2,
                "unit": "mg/L",
                "source": "measured",
            }
        ]

        with self.assertRaises(ReportInputError) as raised:
            generate_report(raw)

        self.assertTrue(
            any("configured units" in issue for issue in raised.exception.issues)
        )

    def test_invalid_non_finite_domain_value_is_rejected(self) -> None:
        raw = report_input()
        raw["domain"] = "soil_testing"
        raw["measurements"] = [
            {
                "field_key": "moisture",
                "name": "Moisture",
                "value": float("inf"),
                "unit": "%",
                "source": "measured",
            }
        ]

        with self.assertRaises(ReportInputError) as raised:
            generate_report(raw)

        self.assertTrue(any("finite" in issue for issue in raised.exception.issues))

    def test_reference_ranges_require_source_and_are_reported_as_comparisons(self) -> None:
        domain = DOMAIN_BY_KEY["water_quality"]
        field = replace(
            domain.measurements[0],
            reference_range=ReferenceRange(6.5, 8.5, "Configured lab protocol v1"),
        )
        configured_domain = replace(
            domain,
            measurements=(field, *domain.measurements[1:]),
        )

        issues, comparisons = validate_domain_measurements(
            configured_domain,
            [
                {
                    "field_key": "ph",
                    "name": "pH",
                    "value": 9.0,
                    "unit": "",
                    "source": "measured",
                }
            ],
        )

        self.assertEqual(issues, [])
        self.assertIn("Outside configured range", comparisons["pH"])
        self.assertIn("Configured lab protocol v1", comparisons["pH"])
        with self.assertRaises(ValueError):
            ReferenceRange(0, 1, "")

    def test_saved_domain_and_structured_measurements_are_retrievable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = ReportStore(Path(temporary_directory))
            raw = report_input()
            raw["domain"] = "chemical_testing"
            raw["domain_context"] = {
                "chemical_name": "Compound A",
                "testing_method": "Method recorded by operator",
            }
            raw["measurements"] = [
                {
                    "field_key": "concentration",
                    "name": "Concentration",
                    "value": 1.25,
                    "unit": "mg/L",
                    "source": "calculated",
                }
            ]

            generated = generate_and_store_report(raw, store)
            retrieved = store.get(generated.report_id)

            self.assertIsNotNone(retrieved)
            assert retrieved is not None
            self.assertEqual(retrieved.domain_id, "chemical_testing")
            self.assertEqual(retrieved.report.measurements[0].value, 1.25)
            self.assertEqual(
                json.loads(retrieved.report.metadata["domain_context"])["chemical_name"],
                "Compound A",
            )
            self.assertTrue(store.read_pdf(generated.report_id).startswith(b"%PDF-"))

    def test_pre_upgrade_sqlite_row_remains_searchable_and_downloadable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = ReportStore(Path(temporary_directory))
            report_id = "123e4567-e89b-42d3-a456-426614174000"
            old_json = {
                "title": "Old water report",
                "model_id": "mock-lab-v1",
                "status": "generated",
                "metadata": {
                    "sample_id": "OLD-WATER-01",
                    "laboratory_name": "Legacy lab",
                    "test_date": "2025-01-01",
                    "sample_description": "Legacy sample",
                },
                "measurements": [
                    {"name": "pH", "value": 7.0, "unit": ""}
                ],
                "sections": [
                    {"name": "objective", "content": "Record pH."},
                    {"name": "procedure", "content": "Legacy procedure."},
                    {"name": "results", "content": "pH: 7.0."},
                    {"name": "conclusion", "content": "Legacy conclusion."},
                ],
            }
            pdf_data = b"%PDF-1.4\n%%EOF"
            (store.pdf_dir / f"{report_id}.pdf").write_bytes(pdf_data)
            with store._connection_scope() as connection:
                connection.execute(
                    """
                    INSERT INTO reports (
                        report_id, sample_id, created_at, status,
                        report_json, pdf_relative_path
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report_id,
                        "OLD-WATER-01",
                        "2025-01-01T00:00:00+00:00",
                        "generated",
                        json.dumps(old_json),
                        f"pdfs/{report_id}.pdf",
                    ),
                )

            result = store.list_reports(sample_id_query="OLD-WATER")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].domain_id, "general")
            self.assertEqual(result[0].report.title, "Old water report")
            self.assertEqual(store.read_pdf(report_id), pdf_data)


if __name__ == "__main__":
    unittest.main()
