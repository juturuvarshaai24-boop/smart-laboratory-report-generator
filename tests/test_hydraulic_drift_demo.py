"""Tests for labelled UCI reference, benchmark, and synthetic drift frames."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from frontend.drift_demo import load_drift_demo_frames
from src.hydraulic.data import (
    FEATURE_STATISTICS,
    PHYSICAL_SENSOR_NAMES,
    SENSOR_SPECS,
    HydraulicDataset,
    feature_name,
)
from src.hydraulic.drift import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RANDOM_SEED,
    _block_bootstrap_index_matrix,
)


class HydraulicDriftDemoTests(unittest.TestCase):
    def test_demo_reuses_chronological_splits_and_labels_synthetic_data(self) -> None:
        cycle_ids = np.arange(1, 2206, dtype=np.int64)
        all_sensors = tuple(SENSOR_SPECS)
        feature_columns = [
            feature_name(sensor, statistic)
            for sensor in all_sensors
            for statistic in FEATURE_STATISTICS
        ]
        features = pd.DataFrame(
            np.ones((len(cycle_ids), len(feature_columns))),
            index=pd.Index(cycle_ids, name="cycle_id"),
            columns=feature_columns,
        )
        dataset = HydraulicDataset(
            cycle_ids=cycle_ids,
            features=features,
            profile_targets=pd.DataFrame(index=features.index),
            pump_leakage_grade=pd.Series(
                np.zeros(len(cycle_ids)),
                index=features.index,
                name="pump_leakage_grade",
            ),
            pump_leakage_binary=pd.Series(
                np.zeros(len(cycle_ids)),
                index=features.index,
                name="pump_leakage_binary",
            ),
            archive_sha256="fixture-sha256",
        )

        with patch("frontend.drift_demo.load_hydraulic_dataset", return_value=dataset):
            demo = load_drift_demo_frames()

        self.assertEqual(demo.reference_cycle_range, (1, 1483))
        self.assertEqual(demo.comparison_cycle_range, (1935, 2205))
        self.assertEqual(len(demo.reference), 1483)
        self.assertEqual(len(demo.retrospective), 271)
        self.assertIn("reference-train-1-1483", demo.reference_dataset_id)
        self.assertIn("retrospective-test-1935-2205", demo.retrospective_dataset_id)
        self.assertIn(
            "synthetic-train-block-bootstrap-60-seed-20261129",
            demo.synthetic_dataset_id,
        )
        self.assertIn("seed 20261129", demo.synthetic_source_description)
        self.assertIn("Synthetic only", demo.synthetic_transformation)

        expected_indexes = _block_bootstrap_index_matrix(
            len(demo.reference),
            len(demo.retrospective),
            DEFAULT_BLOCK_SIZE,
            1,
            np.random.default_rng(DEFAULT_RANDOM_SEED),
        )[0]
        resampled_reference = demo.reference.iloc[expected_indexes]
        pd.testing.assert_index_equal(demo.synthetic.index, resampled_reference.index)
        for statistic in FEATURE_STATISTICS:
            name = feature_name("PS1", statistic)
            np.testing.assert_allclose(
                demo.synthetic[name],
                resampled_reference[name] * 1.25,
            )
        for sensor in PHYSICAL_SENSOR_NAMES:
            if sensor == "PS1":
                continue
            name = feature_name(sensor, FEATURE_STATISTICS[0])
            pd.testing.assert_series_equal(
                demo.synthetic[name],
                resampled_reference[name],
            )


if __name__ == "__main__":
    unittest.main()
