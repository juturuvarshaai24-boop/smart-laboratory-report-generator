"""Tests for schema-safe, block-calibrated hydraulic input drift."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.hydraulic.data import FEATURE_STATISTICS, PHYSICAL_SENSOR_NAMES, feature_name
from src.hydraulic.drift import (
    DEFAULT_RANDOM_SEED,
    FEATURE_NAMES,
    DriftDataCategory,
    DriftInputError,
    _block_bootstrap_index_matrix,
    analyze_drift,
    benjamini_hochberg,
    validate_feature_frame,
)


def random_feature_frame(rows: int, seed: int) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    return pd.DataFrame(
        random_generator.normal(size=(rows, len(FEATURE_NAMES))),
        columns=FEATURE_NAMES,
    )


def analyze(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    bootstrap_replicates: int = 99,
):
    return analyze_drift(
        reference,
        comparison,
        reference_dataset_id="reference-fixture",
        comparison_dataset_id="comparison-fixture",
        comparison_data_category=DriftDataCategory.RETROSPECTIVE_BENCHMARK,
        block_size=8,
        bootstrap_replicates=bootstrap_replicates,
        random_seed=DEFAULT_RANDOM_SEED,
    )


class HydraulicDriftSchemaTests(unittest.TestCase):
    def test_feature_contract_is_exactly_112_names_in_api_order(self) -> None:
        expected = tuple(
            feature_name(sensor, statistic)
            for sensor in PHYSICAL_SENSOR_NAMES
            for statistic in FEATURE_STATISTICS
        )

        self.assertEqual(len(FEATURE_NAMES), 112)
        self.assertEqual(FEATURE_NAMES, expected)

    def test_missing_extra_reordered_and_invalid_columns_are_rejected(self) -> None:
        frame = random_feature_frame(16, 1)

        with self.assertRaisesRegex(DriftInputError, "missing"):
            validate_feature_frame(frame.drop(columns=FEATURE_NAMES[0]), "test")

        extra = frame.assign(UNKNOWN=1.0)
        with self.assertRaisesRegex(DriftInputError, "unexpected"):
            validate_feature_frame(extra, "test")

        reordered = frame.loc[:, list(reversed(FEATURE_NAMES))]
        with self.assertRaisesRegex(DriftInputError, "feature order"):
            validate_feature_frame(reordered, "test")

        invalid = frame.rename(columns={FEATURE_NAMES[0]: "wrong"})
        with self.assertRaisesRegex(DriftInputError, "missing"):
            validate_feature_frame(invalid, "test")

    def test_non_numeric_missing_and_non_finite_values_are_rejected(self) -> None:
        frame = random_feature_frame(16, 2)

        non_numeric = frame.astype({FEATURE_NAMES[0]: "object"})
        non_numeric.loc[0, FEATURE_NAMES[0]] = "invalid"
        with self.assertRaisesRegex(DriftInputError, "non-numeric"):
            validate_feature_frame(non_numeric, "test")

        missing = frame.copy()
        missing.loc[0, FEATURE_NAMES[0]] = np.nan
        with self.assertRaisesRegex(DriftInputError, "missing or non-finite"):
            validate_feature_frame(missing, "test")

        infinite = frame.copy()
        infinite.loc[0, FEATURE_NAMES[0]] = np.inf
        with self.assertRaisesRegex(DriftInputError, "missing or non-finite"):
            validate_feature_frame(infinite, "test")

    def test_duplicate_columns_are_rejected(self) -> None:
        frame = random_feature_frame(16, 3)
        duplicated = frame.copy()
        duplicated.columns = [*FEATURE_NAMES[:-1], FEATURE_NAMES[0]]

        with self.assertRaisesRegex(DriftInputError, "duplicate"):
            validate_feature_frame(duplicated, "test")

    def test_sample_size_must_include_two_blocks_per_group(self) -> None:
        reference = random_feature_frame(16, 4)
        comparison = random_feature_frame(15, 5)

        with self.assertRaisesRegex(DriftInputError, "at least two blocks"):
            analyze(reference, comparison)


class HydraulicDriftStatisticsTests(unittest.TestCase):
    def test_unchanged_distribution_is_not_flagged(self) -> None:
        reference = random_feature_frame(128, 6)

        result = analyze(reference, reference.copy())

        self.assertEqual(len(result.features), 112)
        self.assertEqual(result.status, "NO ALERT")
        self.assertEqual(result.flagged_feature_count, 0)
        self.assertTrue(all(item.ks_statistic == 0 for item in result.features))
        self.assertTrue(
            all(item.block_calibrated_p_value == 1 for item in result.features)
        )
        self.assertTrue(all(item.bh_adjusted_q_value == 1 for item in result.features))
        self.assertTrue(all(item.alert_threshold_ks > 0 for item in result.features))

    def test_moderate_and_strong_shifts_separate_effect_significance_and_alert(
        self,
    ) -> None:
        reference = random_feature_frame(240, 7)
        comparison = random_feature_frame(180, 8)
        comparison.iloc[:, :8] += 0.5
        comparison.iloc[:, 56:64] += 3.0

        result = analyze(reference, comparison, bootstrap_replicates=499)
        by_name = {item.feature_name: item for item in result.features}
        moderate = [by_name[name] for name in FEATURE_NAMES[:8]]
        strong = [by_name[name] for name in FEATURE_NAMES[56:64]]

        self.assertGreater(
            np.mean([item.ks_statistic for item in strong]),
            np.mean([item.ks_statistic for item in moderate]),
        )
        self.assertGreater(
            np.mean([item.wasserstein_distance for item in strong]),
            np.mean([item.wasserstein_distance for item in moderate]),
        )
        self.assertTrue(all(item.alert_status for item in strong))
        self.assertTrue(all(item.statistically_significant for item in strong))
        self.assertTrue(
            all(
                item.comparison_data_category
                == "Retrospective chronological benchmark data"
                for item in result.features
            )
        )

    def test_benjamini_hochberg_adjustment(self) -> None:
        adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.002])

        np.testing.assert_allclose(adjusted, [0.02, 0.04, 0.04, 0.008])

        with self.assertRaises(ValueError):
            benjamini_hochberg([0.1, np.nan])

    def test_block_bootstrap_preserves_contiguous_order_and_is_reproducible(
        self,
    ) -> None:
        first_generator = np.random.default_rng(42)
        second_generator = np.random.default_rng(42)
        first = _block_bootstrap_index_matrix(100, 20, 5, 4, first_generator)
        second = _block_bootstrap_index_matrix(100, 20, 5, 4, second_generator)

        np.testing.assert_array_equal(first, second)
        for sample in first:
            blocks = sample.reshape(4, 5)
            np.testing.assert_array_equal(np.diff(blocks, axis=1), 1)

    def test_analysis_is_reproducible_and_provenance_is_explicit(self) -> None:
        reference = random_feature_frame(64, 9)
        comparison = random_feature_frame(48, 10)

        first = analyze(reference, comparison)
        second = analyze(reference, comparison)

        self.assertEqual(first, second)
        self.assertEqual(
            first.reference_data_category,
            DriftDataCategory.REFERENCE_TRAINING.value,
        )
        self.assertEqual(
            first.comparison_data_category,
            DriftDataCategory.RETROSPECTIVE_BENCHMARK.value,
        )
        self.assertEqual(first.random_seed, DEFAULT_RANDOM_SEED)
        self.assertIn("not definitive", first.calibration_note)
        result_table = first.to_frame()
        self.assertEqual(
            set(result_table["Reference category"]),
            {DriftDataCategory.REFERENCE_TRAINING.value},
        )
        self.assertEqual(
            set(result_table["Comparison category"]),
            {DriftDataCategory.RETROSPECTIVE_BENCHMARK.value},
        )

        synthetic = analyze_drift(
            reference,
            comparison,
            reference_dataset_id="reference-fixture",
            comparison_dataset_id="synthetic-fixture",
            comparison_data_category=DriftDataCategory.SYNTHETIC_CONTROLLED,
            block_size=8,
            bootstrap_replicates=5,
        )
        self.assertEqual(
            synthetic.comparison_data_category,
            DriftDataCategory.SYNTHETIC_CONTROLLED.value,
        )

    def test_invalid_category_and_parameters_are_rejected(self) -> None:
        reference = random_feature_frame(32, 11)
        comparison = random_feature_frame(32, 12)

        with self.assertRaisesRegex(ValueError, "retrospective or synthetic"):
            analyze_drift(
                reference,
                comparison,
                reference_dataset_id="ref",
                comparison_dataset_id="current",
                comparison_data_category=DriftDataCategory.REFERENCE_TRAINING,
                block_size=8,
                bootstrap_replicates=5,
            )

        with self.assertRaisesRegex(ValueError, "block_size"):
            analyze_drift(
                reference,
                comparison,
                reference_dataset_id="ref",
                comparison_dataset_id="current",
                comparison_data_category=DriftDataCategory.SYNTHETIC_CONTROLLED,
                block_size=0,
            )


if __name__ == "__main__":
    unittest.main()
