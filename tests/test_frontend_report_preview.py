"""Regression tests for the rendered soil report preview."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class SoilReportPreviewTests(unittest.TestCase):
    def test_preview_table_uses_supplied_values_and_no_canvas_renderer(self) -> None:
        with tempfile.TemporaryDirectory() as storage_root:
            page_path = (
                Path(__file__).resolve().parents[1]
                / "frontend"
                / "pages"
                / "2_Generate_Report.py"
            )
            with patch.dict(
                os.environ,
                {"LAB_REPORT_STORAGE_DIR": storage_root},
            ):
                app = AppTest.from_file(str(page_path), default_timeout=45).run()
                app.selectbox[0].set_value("Soil Testing")
                app.run()

                for field in app.text_input:
                    if field.label == "Report title *":
                        field.set_value("Soil report")
                    elif field.label == "Sample ID *":
                        field.set_value("SOIL-PREVIEW-01")
                    elif field.label == "Laboratory name *":
                        field.set_value("Preview laboratory")
                objective_field = next(
                    field
                    for field in app.text_input
                    if field.label == "Test objective *"
                )
                self.assertEqual(
                    objective_field.value,
                    "document the supplied soil test measurements",
                )
                for field in app.text_area:
                    if field.label == "Sample description *":
                        field.set_value("Submitted soil")
                app.number_input(key="domain_value_soil_testing_soil_ph").set_value(6.8)
                app.number_input(key="domain_value_soil_testing_moisture").set_value(
                    18.2
                )
                app.selectbox(key="domain_source_soil_testing_moisture").set_value(
                    "Calculated"
                )
                app.get("form_submit_button")[0].click()
                app.run()

                self.assertFalse(app.exception, [str(error) for error in app.exception])
                self.assertEqual(len(app.table), 1)
                self.assertEqual(len(app.dataframe), 0)
                table = app.table[0].value
                self.assertEqual(
                    list(table.columns),
                    ["Measurement", "Value", "Unit", "Source"],
                )
                self.assertEqual(
                    table.to_dict(orient="records"),
                    [
                        {
                            "Measurement": "Soil pH",
                            "Value": 6.8,
                            "Unit": "",
                            "Source": "Measured",
                        },
                        {
                            "Measurement": "Moisture",
                            "Value": 18.2,
                            "Unit": "%",
                            "Source": "Calculated",
                        },
                    ],
                )
                rendered_text = "\n".join(
                    str(element.value) for element in app.get("markdown")
                )
                self.assertIn(
                    "The objective of this report is to document the supplied "
                    "soil test measurements.",
                    rendered_text,
                )
                self.assertIn(
                    "This report documents 2 supplied soil measurements. "
                    "No scientific pass/fail assessment has been configured.",
                    rendered_text,
                )
                self.assertIn("Not provided", rendered_text)
                self.assertNotIn("canvascanvas", rendered_text.casefold())


if __name__ == "__main__":
    unittest.main()
