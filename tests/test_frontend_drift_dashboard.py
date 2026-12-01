"""Streamlit AppTest coverage for the hydraulic drift monitoring page."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from frontend.drift_demo import DriftDemoFrames
from src.hydraulic.drift import (
    FEATURE_NAMES,
    DriftAnalysis,
    DriftDataCategory,
    FeatureDriftResult,
)


class DriftDashboardTests(unittest.TestCase):
    def test_dashboard_renders_labelled_analysis_and_distribution_chart(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "4_ML_Monitoring.py"
        )
        reference = pd.DataFrame(
            np.zeros((120, len(FEATURE_NAMES))),
            columns=FEATURE_NAMES,
        )
        retrospective = pd.DataFrame(
            np.ones((120, len(FEATURE_NAMES))),
            columns=FEATURE_NAMES,
        )
        frames = DriftDemoFrames(
            reference=reference,
            retrospective=retrospective,
            synthetic=retrospective * 1.25,
            reference_dataset_id="uci-fixture-reference-train",
            retrospective_dataset_id="uci-fixture-retrospective-test",
            synthetic_dataset_id="uci-fixture-synthetic-test",
            reference_cycle_range=(1, 120),
            comparison_cycle_range=(121, 240),
            synthetic_source_description="Fixture block-bootstrap sample.",
            synthetic_transformation="Synthetic fixture transformation.",
        )
        feature_results = tuple(
            FeatureDriftResult(
                feature_name=name,
                ks_statistic=0.0,
                wasserstein_distance=0.0,
                block_calibrated_p_value=1.0,
                bh_adjusted_q_value=1.0,
                statistically_significant=False,
                alert_threshold_ks=0.2,
                alert_status=False,
                reference_data_category=DriftDataCategory.REFERENCE_TRAINING.value,
                comparison_data_category=(
                    DriftDataCategory.RETROSPECTIVE_BENCHMARK.value
                ),
            )
            for name in FEATURE_NAMES
        )
        analysis = DriftAnalysis(
            reference_dataset_id=frames.reference_dataset_id,
            comparison_dataset_id=frames.retrospective_dataset_id,
            reference_data_category=DriftDataCategory.REFERENCE_TRAINING.value,
            comparison_data_category=(DriftDataCategory.RETROSPECTIVE_BENCHMARK.value),
            reference_sample_count=len(reference),
            comparison_sample_count=len(retrospective),
            block_size=60,
            bootstrap_replicates=999,
            random_seed=20261129,
            fdr_alpha=0.05,
            alert_quantile=0.99,
            features=feature_results,
            calibration_note="Block-based fixture calibration.",
        )

        with (
            patch(
                "frontend.drift_demo.load_drift_demo_frames",
                return_value=frames,
            ),
            patch(
                "src.hydraulic.drift.analyze_drift",
                return_value=analysis,
            ),
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()
            next(
                button for button in app.button if button.label == "Run drift analysis"
            ).click()
            app.run()

        self.assertFalse(app.exception, [str(error) for error in app.exception])
        warnings = "\n".join(item.value for item in app.warning)
        captions = "\n".join(item.value for item in app.caption)
        codes = "\n".join(item.value for item in app.code)
        self.assertIn("no genuine production", warnings.lower())
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        self.assertEqual(len(app.get("metric")), 3)
        self.assertIn("Reference training data", captions)
        self.assertIn("Retrospective chronological benchmark data", captions)
        self.assertIn("uci-fixture-reference-train", codes)
        rendered_table = app.dataframe[0].value
        self.assertEqual(len(rendered_table), 112)
        self.assertEqual(
            set(rendered_table["Comparison category"]),
            {DriftDataCategory.RETROSPECTIVE_BENCHMARK.value},
        )


if __name__ == "__main__":
    unittest.main()
