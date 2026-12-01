"""Streamlit tests for hydraulic model performance monitoring."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.hydraulic.config import (
    ACTIVE_COMPARISON_ID,
    ACTIVE_MODEL_FAMILY,
    DECISION_THRESHOLD,
)
from src.hydraulic.data import ARCHIVE_SHA256, DATASET_DOI, DATASET_NAME
from src.hydraulic.performance import (
    TEST_DATA_CATEGORY,
    PerformanceEvaluation,
    calculate_performance_metrics,
    compare_performance_metrics,
)


def fixture_evaluation() -> PerformanceEvaluation:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.9, 0.3]
    baseline = calculate_performance_metrics(
        labels,
        [0, 0, 1, 0],
        probabilities=probabilities,
        threshold=0.5,
    )
    current = calculate_performance_metrics(
        labels,
        [0, 0, 1, 1],
        probabilities=probabilities,
        threshold=DECISION_THRESHOLD,
    )
    return PerformanceEvaluation(
        comparison_id=ACTIVE_COMPARISON_ID,
        model_family=ACTIVE_MODEL_FAMILY,
        dataset_name=DATASET_NAME,
        dataset_doi=DATASET_DOI,
        archive_sha256=ARCHIVE_SHA256,
        data_category=TEST_DATA_CATEGORY,
        split_name="test",
        cycle_id_start=1935,
        cycle_id_end=2205,
        test_used_for_model_or_threshold_selection=False,
        evaluation_timestamp=datetime(2026, 11, 29, tzinfo=UTC),
        positive_class_definition="Label 1 = pump leakage present.",
        averaging_strategy="Binary metrics use label 1 as positive.",
        baseline=baseline,
        current=current,
        comparisons=compare_performance_metrics(baseline, current),
    )


class PerformanceDashboardTests(unittest.TestCase):
    def test_performance_section_renders_real_provenance_and_metrics(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "4_ML_Monitoring.py"
        )
        tracking_snapshot = {
            "runs": [
                {
                    "start_time": 1794479263548,
                    "candidate": "random_forest",
                    "status": "FINISHED",
                    "comparison_id": ACTIVE_COMPARISON_ID,
                    "run_id": "fixture-run-id",
                    "metrics": {
                        "test.threshold_0_5.accuracy": 0.86,
                        "test.threshold_0_5.f1": 0.87,
                        "test.threshold_0_5.roc_auc": 1.0,
                        "test.validation_selected.recall": 1.0,
                    },
                }
            ]
        }
        with (
            patch(
                "src.hydraulic.performance.evaluate_hydraulic_performance",
                return_value=fixture_evaluation(),
            ),
            patch(
                "frontend.tracking_client.read_tracking_overview",
                return_value=tracking_snapshot,
            ),
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()
            next(
                button
                for button in app.button
                if button.label == "Run retrospective performance evaluation"
            ).click()
            app.run()
            next(
                button
                for button in app.button
                if button.label == "Load historical MLflow runs"
            ).click()
            app.run()

        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertIn(
            "Within configured dashboard thresholds",
            "\n".join(item.value for item in app.success),
        )
        self.assertIn(
            "same held-out UCI test cycles",
            "\n".join(item.value for item in app.info),
        )
        self.assertEqual(len(app.metric), 5)
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertEqual(len(app.dataframe), 2)
        historical_runs = app.dataframe[1].value
        self.assertEqual(len(historical_runs), 1)
        self.assertEqual(
            historical_runs.iloc[0]["Evaluation category"],
            "Historical UCI comparison run",
        )
        self.assertEqual(historical_runs.iloc[0]["Run ID"], "fixture-run-id")
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn(TEST_DATA_CATEGORY, captions)
        self.assertIn("label 1", captions.lower())
        self.assertIn("Cycles 1935–2205", captions)


if __name__ == "__main__":
    unittest.main()
