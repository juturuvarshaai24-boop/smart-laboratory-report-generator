"""Tests for labelled hydraulic model-performance monitoring."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.hydraulic.config import (
    ACTIVE_COMPARISON_ID,
    ACTIVE_MODEL_FAMILY,
    DECISION_THRESHOLD,
)
from src.hydraulic.data import (
    ARCHIVE_SHA256,
    FEATURE_STATISTICS,
    PHYSICAL_SENSOR_NAMES,
    SENSOR_SPECS,
    HydraulicDataset,
    feature_name,
)
from src.hydraulic.performance import (
    PerformanceEvaluationError,
    assess_warning_thresholds,
    calculate_performance_metrics,
    compare_performance_metrics,
    evaluate_hydraulic_performance,
)
from src.hydraulic.splitting import chronological_splits


class FixtureEstimator:
    """Deterministic probability estimator used only by temporary fixtures."""

    def __init__(self, feature_names: list[str]) -> None:
        self.feature_names_in_ = np.asarray(feature_names)
        self.classes_ = np.asarray([0, 1])

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        positive = np.where(features.iloc[:, 0].to_numpy() == 1, 0.3, 0.1)
        return np.column_stack((1 - positive, positive))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int8)


def saved_metrics(metrics) -> dict:
    return {
        "cycle_count": metrics.sample_count,
        "class_counts": {"0": metrics.negative_count, "1": metrics.positive_count},
        "confusion_matrix": [list(row) for row in metrics.confusion_matrix],
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "roc_auc": metrics.roc_auc,
        "decision_threshold": metrics.threshold,
    }


class PerformanceMetricTests(unittest.TestCase):
    def test_confusion_counts_and_binary_metrics(self) -> None:
        metrics = calculate_performance_metrics(
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            probabilities=[0.1, 0.8, 0.9, 0.2],
            threshold=0.5,
        )

        self.assertEqual(metrics.confusion_matrix, ((1, 1), (1, 1)))
        self.assertEqual(
            (
                metrics.true_negative,
                metrics.false_positive,
                metrics.false_negative,
                metrics.true_positive,
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(metrics.accuracy, 0.5)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.f1, 0.5)
        self.assertEqual(metrics.roc_auc, 0.75)

    def test_missing_classes_and_invalid_probabilities_are_safe(self) -> None:
        single_class = calculate_performance_metrics(
            [0, 0],
            [0, 0],
            probabilities=[0.1, 0.2],
            threshold=0.5,
        )
        self.assertIsNone(single_class.roc_auc)
        self.assertIn("both target classes", single_class.roc_auc_unavailable_reason)

        invalid_probabilities = calculate_performance_metrics(
            [0, 1],
            [0, 1],
            probabilities=[0.1, np.nan],
            threshold=0.5,
        )
        self.assertEqual(invalid_probabilities.accuracy, 1.0)
        self.assertIsNone(invalid_probabilities.roc_auc)
        self.assertIn(
            "finite values in [0, 1]",
            invalid_probabilities.roc_auc_unavailable_reason,
        )

        no_probabilities = calculate_performance_metrics(
            [0, 1],
            [0, 0],
            probabilities=None,
            threshold=0.5,
        )
        self.assertIsNone(no_probabilities.roc_auc)
        self.assertEqual(no_probabilities.precision, 0.0)
        self.assertEqual(no_probabilities.recall, 0.0)

    def test_invalid_labels_predictions_and_alignment_are_rejected(self) -> None:
        with self.assertRaisesRegex(PerformanceEvaluationError, "labels"):
            calculate_performance_metrics(
                [0, 2],
                [0, 1],
                probabilities=[0.1, 0.9],
                threshold=0.5,
            )
        with self.assertRaisesRegex(PerformanceEvaluationError, "align"):
            calculate_performance_metrics(
                [0, 1],
                [0],
                probabilities=[0.1, 0.9],
                threshold=0.5,
            )
        with self.assertRaisesRegex(PerformanceEvaluationError, "threshold"):
            calculate_performance_metrics(
                [0, 1],
                [0, 1],
                probabilities=[0.1, 0.9],
                threshold=1.1,
            )

    def test_baseline_changes_and_warning_thresholds(self) -> None:
        baseline = calculate_performance_metrics(
            [0, 0, 1, 1],
            [0, 0, 1, 0],
            probabilities=[0.1, 0.2, 0.9, 0.3],
            threshold=0.5,
        )
        current = calculate_performance_metrics(
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            probabilities=[0.1, 0.2, 0.9, 0.3],
            threshold=0.136,
        )
        comparison = {
            item.metric: item
            for item in compare_performance_metrics(baseline, current)
        }
        self.assertEqual(comparison["recall"].indicator, "improvement")
        self.assertEqual(comparison["recall"].delta, 0.5)
        self.assertEqual(comparison["recall"].percentage_point_change, 50.0)
        self.assertEqual(comparison["roc_auc"].indicator, "unchanged")

        thresholds = {
            "accuracy": 0.9,
            "precision": 0.9,
            "recall": 0.9,
            "f1": 0.9,
            "roc_auc": 0.9,
        }
        assessment = assess_warning_thresholds(baseline, thresholds)
        self.assertEqual(assessment.status, "WARNING")
        self.assertIn("recall", assessment.below_threshold)

        unavailable_auc = calculate_performance_metrics(
            [0, 0],
            [0, 0],
            probabilities=[0.1, 0.2],
            threshold=0.5,
        )
        no_warning_thresholds = dict.fromkeys(thresholds, 0.0)
        self.assertEqual(
            assess_warning_thresholds(
                unavailable_auc,
                no_warning_thresholds,
            ).status,
            "INCOMPLETE",
        )

    def test_evaluation_uses_saved_artifact_and_test_provenance(self) -> None:
        feature_names = [
            feature_name(sensor, statistic)
            for sensor in PHYSICAL_SENSOR_NAMES
            for statistic in FEATURE_STATISTICS
        ]
        all_feature_names = [
            feature_name(sensor, statistic)
            for sensor in SENSOR_SPECS
            for statistic in FEATURE_STATISTICS
        ]
        cycle_ids = np.arange(1, 2206, dtype=np.int64)
        index = pd.Index(cycle_ids, name="cycle_id")
        feature_values = np.zeros((len(cycle_ids), len(all_feature_names)))
        labels = np.zeros(len(cycle_ids), dtype=np.int8)
        splits = chronological_splits(len(cycle_ids))
        test_labels = np.arange(len(splits.test), dtype=np.int8) % 2
        labels[splits.test] = test_labels
        feature_values[splits.test, 0] = test_labels
        features = pd.DataFrame(
            feature_values,
            index=index,
            columns=all_feature_names,
        )
        label_series = pd.Series(labels, index=index, name="pump_leakage_binary")
        grades = pd.Series(
            labels,
            index=index,
            name="pump_leakage_grade",
        )
        dataset = HydraulicDataset(
            cycle_ids=cycle_ids,
            features=features,
            profile_targets=pd.DataFrame(index=index),
            pump_leakage_grade=grades,
            pump_leakage_binary=label_series,
            archive_sha256=ARCHIVE_SHA256,
        )
        estimator = FixtureEstimator(feature_names)
        probabilities = estimator.predict_proba(features.iloc[splits.test])[:, 1]
        true_test = labels[splits.test]
        baseline = calculate_performance_metrics(
            true_test,
            (probabilities >= 0.5).astype(np.int8),
            probabilities=probabilities,
            threshold=0.5,
        )
        current = calculate_performance_metrics(
            true_test,
            (probabilities >= DECISION_THRESHOLD).astype(np.int8),
            probabilities=probabilities,
            threshold=DECISION_THRESHOLD,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_dir = (
                root / "models" / "hydraulic" / "comparisons" / ACTIVE_COMPARISON_ID
            )
            metrics_dir = (
                root / "metrics" / "hydraulic" / "comparisons" / ACTIVE_COMPARISON_ID
            )
            model_dir.mkdir(parents=True)
            metrics_dir.mkdir(parents=True)
            joblib.dump(estimator, model_dir / f"{ACTIVE_MODEL_FAMILY}.joblib")
            (model_dir / "comparison_metadata.json").write_text(
                json.dumps(
                    {
                        "comparison_id": ACTIVE_COMPARISON_ID,
                        "selected_candidate": ACTIVE_MODEL_FAMILY,
                        "archive_sha256": ARCHIVE_SHA256,
                    }
                ),
                encoding="utf-8",
            )
            (metrics_dir / "comparison.json").write_text(
                json.dumps(
                    {
                        "comparison_id": ACTIVE_COMPARISON_ID,
                        "selected_candidate": ACTIVE_MODEL_FAMILY,
                        "archive_sha256": ARCHIVE_SHA256,
                        "positive_class": (
                            "1 = pump leakage present (original grades 1 or 2)"
                        ),
                        "test_used_for_selection": False,
                        "feature_count": len(feature_names),
                        "model_input_features": feature_names,
                        "class_distributions": {
                            "test": {
                                "cycle_id_range": [
                                    int(cycle_ids[splits.test[0]]),
                                    int(cycle_ids[splits.test[-1]]),
                                ],
                                "sample_count": len(splits.test),
                                "binary_class_counts": {
                                    "0": int(np.sum(true_test == 0)),
                                    "1": int(np.sum(true_test == 1)),
                                },
                            }
                        },
                        "candidate_results": {
                            ACTIVE_MODEL_FAMILY: {
                                "test": {
                                    "threshold_0_5": saved_metrics(baseline),
                                    "validation_tuned_threshold": saved_metrics(current),
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            timestamp = datetime(2026, 11, 29, tzinfo=UTC)
            with patch(
                "src.hydraulic.performance.load_hydraulic_dataset",
                return_value=dataset,
            ):
                evaluation = evaluate_hydraulic_performance(
                    project_root=root,
                    data_dir=root / "unused-data-path",
                    evaluation_timestamp=timestamp,
                )

        self.assertEqual(evaluation.data_category, "Retrospective chronological benchmark data")
        self.assertEqual(evaluation.split_name, "test")
        self.assertEqual((evaluation.cycle_id_start, evaluation.cycle_id_end), (1935, 2205))
        self.assertEqual(evaluation.current.sample_count, 271)
        self.assertEqual(evaluation.evaluation_timestamp, timestamp)
        self.assertFalse(evaluation.test_used_for_model_or_threshold_selection)
        self.assertEqual(evaluation.current.accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
