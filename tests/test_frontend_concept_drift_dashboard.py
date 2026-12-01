"""Streamlit AppTest coverage for hydraulic concept-drift monitoring."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.hydraulic.concept_drift import (
    ASSOCIATION_FEATURE,
    SYNTHETIC_CATEGORY,
    ConceptDriftEvaluation,
    analyze_retrospective_windows,
    simulate_controlled_concept_drift,
)
from src.hydraulic.config import ACTIVE_COMPARISON_ID, ACTIVE_MODEL_FAMILY
from src.hydraulic.data import ARCHIVE_SHA256, DATASET_DOI, DATASET_NAME
from src.hydraulic.drift import FEATURE_NAMES


def fixture_evaluation() -> ConceptDriftEvaluation:
    features = pd.DataFrame(
        np.zeros((240, len(FEATURE_NAMES))),
        columns=FEATURE_NAMES,
    )
    feature_values = np.tile([0.0, 2.0], 120)
    features.loc[:, ASSOCIATION_FEATURE] = feature_values
    labels = (feature_values == 0.0).astype(np.int8)
    probabilities = np.where(labels == 1, 0.9, 0.1)
    cycles = np.arange(1935, 1935 + len(labels))
    dataset_id = "uci-concept-dashboard-fixture"
    retrospective = analyze_retrospective_windows(
        features,
        labels,
        probabilities,
        cycles,
        dataset_id=dataset_id,
        decision_threshold=0.5,
    )
    synthetic = simulate_controlled_concept_drift(
        features,
        labels,
        probabilities,
        cycles,
        dataset_id=dataset_id,
        decision_threshold=0.5,
    )
    return ConceptDriftEvaluation(
        comparison_id=ACTIVE_COMPARISON_ID,
        model_family=ACTIVE_MODEL_FAMILY,
        dataset_name=DATASET_NAME,
        dataset_doi=DATASET_DOI,
        archive_sha256=ARCHIVE_SHA256,
        evaluation_timestamp=datetime(2026, 11, 29, tzinfo=UTC),
        test_cycle_id_start=int(cycles[0]),
        test_cycle_id_end=int(cycles[-1]),
        test_sample_count=len(labels),
        test_used_for_model_or_threshold_selection=False,
        positive_class_definition=(
            "Label 1 = pump leakage present (original grades 1 or 2)."
        ),
        decision_threshold=0.5,
        retrospective=retrospective,
        synthetic=synthetic,
    )


class ConceptDriftDashboardTests(unittest.TestCase):
    def test_dashboard_renders_retrospective_and_synthetic_evidence(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "4_ML_Monitoring.py"
        )
        with patch(
            "src.hydraulic.concept_drift.evaluate_hydraulic_concept_drift",
            return_value=fixture_evaluation(),
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()
            next(
                button
                for button in app.button
                if button.label == "Run retrospective concept-drift analysis"
            ).click()
            app.run()

        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertGreaterEqual(len(app.get("metric")), 7)
        self.assertEqual(len(app.get("plotly_chart")), 4)
        self.assertEqual(len(app.dataframe), 3)
        self.assertIn(
            SYNTHETIC_CATEGORY,
            app.dataframe[2].value["Data category"].tolist(),
        )
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("Retrospective chronological benchmark data", captions)
        self.assertIn("one rig", "\n".join(item.value for item in app.info).lower())
        warnings = "\n".join(item.value for item in app.warning)
        self.assertIn("CONTROLLED RELATIONSHIP SHIFT DEMONSTRATED", warnings)


if __name__ == "__main__":
    unittest.main()
