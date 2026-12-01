"""Tests for cautious hydraulic concept-drift analysis."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.hydraulic.concept_drift import (
    ASSOCIATION_FEATURE,
    MINIMUM_WINDOW_SIZE,
    RETROSPECTIVE_CATEGORY,
    SYNTHETIC_CATEGORY,
    ConceptDriftError,
    analyze_retrospective_windows,
    simulate_controlled_concept_drift,
)
from src.hydraulic.drift import FEATURE_NAMES


def labelled_fixture(rows: int = 240) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if rows % 2:
        raise ValueError("fixture requires an even row count")
    features = pd.DataFrame(np.zeros((rows, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    feature_values = np.tile([0.0, 2.0], rows // 2)
    features.loc[:, ASSOCIATION_FEATURE] = feature_values
    labels = (feature_values == 0.0).astype(np.int8)
    probabilities = np.where(labels == 1, 0.9, 0.1)
    return features, labels, probabilities


class RetrospectiveConceptAnalysisTests(unittest.TestCase):
    def test_stable_relationship_is_descriptive_and_never_raises_an_alert(self) -> None:
        features, labels, probabilities = labelled_fixture()
        cycles = np.arange(1935, 1935 + len(labels))

        result = analyze_retrospective_windows(
            features,
            labels,
            probabilities,
            cycles,
            dataset_id="uci-test-fixture",
            decision_threshold=0.5,
        )

        self.assertEqual(result.status, "INCONCLUSIVE")
        self.assertEqual(len(result.windows), 2)
        self.assertTrue(
            all(
                window.data_category == RETROSPECTIVE_CATEGORY
                for window in result.windows
            )
        )
        self.assertEqual(
            [window.metrics.accuracy for window in result.windows],
            [1.0, 1.0],
        )
        self.assertEqual(
            [
                window.feature_label_association.high_minus_low_rate
                for window in result.windows
            ],
            [-1.0, -1.0],
        )
        self.assertTrue(
            all(
                window.positive_prevalence_interval[0]
                <= window.positive_prevalence
                <= window.positive_prevalence_interval[1]
                for window in result.windows
            )
        )
        self.assertIn("no validated concept-drift alert", result.support_note.lower())

    def test_label_prevalence_change_is_reported_without_claiming_concept_drift(
        self,
    ) -> None:
        features, labels, probabilities = labelled_fixture()
        labels[120:] = 1
        labels[120:][::5] = 0
        cycles = np.arange(1, len(labels) + 1)

        result = analyze_retrospective_windows(
            features,
            labels,
            probabilities,
            cycles,
            dataset_id="prevalence-shift-fixture",
            decision_threshold=0.5,
        )

        self.assertLess(
            result.windows[0].positive_prevalence,
            result.windows[1].positive_prevalence,
        )
        self.assertEqual(result.status, "INCONCLUSIVE")
        self.assertIsNotNone(result.windows[1].metrics.roc_auc)

    def test_small_windows_and_missing_classes_are_handled_cautiously(self) -> None:
        rows = MINIMUM_WINDOW_SIZE - 10
        features, _, _ = labelled_fixture(rows=rows * 2)
        labels = np.zeros(rows * 2, dtype=np.int8)
        probabilities = np.full(rows * 2, 0.1)

        result = analyze_retrospective_windows(
            features,
            labels,
            probabilities,
            np.arange(1, len(labels) + 1),
            dataset_id="small-single-class-fixture",
            decision_threshold=0.5,
        )

        self.assertEqual(result.status, "INCONCLUSIVE")
        self.assertIn("at least", result.support_note)
        self.assertIn("both target classes", result.support_note)
        self.assertTrue(
            all(window.metrics.roc_auc is None for window in result.windows)
        )
        self.assertTrue(
            all(window.conditional_score_separation is None for window in result.windows)
        )

    def test_single_cycle_cannot_be_split_into_chronological_windows(self) -> None:
        features, labels, probabilities = labelled_fixture(rows=2)

        result = analyze_retrospective_windows(
            features.iloc[:1],
            labels[:1],
            probabilities[:1],
            [10],
            dataset_id="one-cycle-fixture",
            decision_threshold=0.5,
        )

        self.assertEqual(result.status, "INCONCLUSIVE")
        self.assertEqual(result.windows, ())
        self.assertIn("Fewer than two", result.support_note)


class SyntheticConceptInterventionTests(unittest.TestCase):
    def test_controlled_label_swaps_change_relationship_not_inputs_or_prevalence(
        self,
    ) -> None:
        features, labels, probabilities = labelled_fixture()
        original_features = features.copy(deep=True)
        original_labels = labels.copy()
        cycles = np.arange(1, len(labels) + 1)

        result = simulate_controlled_concept_drift(
            features,
            labels,
            probabilities,
            cycles,
            dataset_id="uci-test-fixture",
            decision_threshold=0.5,
        )

        self.assertEqual(result.status, "CONTROLLED RELATIONSHIP SHIFT DEMONSTRATED")
        self.assertEqual(result.affected_sample_count, 96)
        self.assertEqual(result.flipped_negative_to_positive, 48)
        self.assertEqual(result.flipped_positive_to_negative, 48)
        self.assertEqual(result.prevalence_change, 0.0)
        self.assertTrue(result.input_features_unchanged)
        self.assertEqual(result.reference.data_category, RETROSPECTIVE_CATEGORY)
        self.assertEqual(result.synthetic.data_category, SYNTHETIC_CATEGORY)
        self.assertAlmostEqual(
            result.synthetic.feature_label_association.high_minus_low_rate
            - result.reference.feature_label_association.high_minus_low_rate,
            0.8,
        )
        self.assertLess(
            result.synthetic.metrics.accuracy,
            result.reference.metrics.accuracy,
        )
        pd.testing.assert_frame_equal(features, original_features)
        np.testing.assert_array_equal(labels, original_labels)

    def test_label_intervention_is_reproducible_with_fixed_seed(self) -> None:
        features, labels, probabilities = labelled_fixture()
        cycles = np.arange(1, len(labels) + 1)

        first = simulate_controlled_concept_drift(
            features,
            labels,
            probabilities,
            cycles,
            dataset_id="repeatable-fixture",
            decision_threshold=0.5,
            random_seed=987,
        )
        second = simulate_controlled_concept_drift(
            features,
            labels,
            probabilities,
            cycles,
            dataset_id="repeatable-fixture",
            decision_threshold=0.5,
            random_seed=987,
        )

        self.assertEqual(first, second)
        self.assertEqual(first.random_seed, 987)

    def test_inadequate_swap_candidates_and_invalid_schema_are_rejected(self) -> None:
        features, labels, probabilities = labelled_fixture()
        no_pairs = np.zeros(len(labels), dtype=np.int8)
        with self.assertRaisesRegex(ConceptDriftError, "does not contain enough"):
            simulate_controlled_concept_drift(
                features,
                no_pairs,
                probabilities,
                np.arange(1, len(labels) + 1),
                dataset_id="no-pairs-fixture",
                decision_threshold=0.5,
            )

        reordered = features.loc[:, list(reversed(FEATURE_NAMES))]
        with self.assertRaisesRegex(ValueError, "feature order"):
            analyze_retrospective_windows(
                reordered,
                labels,
                probabilities,
                np.arange(1, len(labels) + 1),
                dataset_id="bad-schema-fixture",
                decision_threshold=0.5,
            )

    def test_invalid_probability_and_label_alignment_are_rejected(self) -> None:
        features, labels, probabilities = labelled_fixture()
        cycles = np.arange(1, len(labels) + 1)

        invalid_probabilities = probabilities.copy()
        invalid_probabilities[0] = np.nan
        with self.assertRaisesRegex(ConceptDriftError, "probabilities"):
            analyze_retrospective_windows(
                features,
                labels,
                invalid_probabilities,
                cycles,
                dataset_id="invalid-probability-fixture",
                decision_threshold=0.5,
            )
        with self.assertRaisesRegex(ConceptDriftError, "matching row counts"):
            analyze_retrospective_windows(
                features,
                labels[:-1],
                probabilities,
                cycles,
                dataset_id="unaligned-fixture",
                decision_threshold=0.5,
            )
        with self.assertRaisesRegex(ConceptDriftError, "positive finite integers"):
            analyze_retrospective_windows(
                features,
                labels,
                probabilities,
                np.arange(len(labels), dtype=np.float64) + 0.5,
                dataset_id="fractional-cycle-fixture",
                decision_threshold=0.5,
            )
        with self.assertRaisesRegex(ConceptDriftError, "decision threshold"):
            analyze_retrospective_windows(
                features,
                labels,
                probabilities,
                cycles,
                dataset_id="invalid-threshold-fixture",
                decision_threshold=float("nan"),
            )


if __name__ == "__main__":
    unittest.main()
