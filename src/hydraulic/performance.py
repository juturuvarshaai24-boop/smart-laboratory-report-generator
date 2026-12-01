"""Retrospective performance evaluation for the active hydraulic model."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import ACTIVE_COMPARISON_ID, ACTIVE_MODEL_FAMILY, DECISION_THRESHOLD
from .data import (
    ARCHIVE_SHA256,
    DATASET_DOI,
    DATASET_NAME,
    FEATURE_STATISTICS,
    PHYSICAL_SENSOR_NAMES,
    feature_name,
    load_hydraulic_dataset,
)
from .splitting import chronological_splits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PERFORMANCE_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
TEST_DATA_CATEGORY = "Retrospective chronological benchmark data"


class PerformanceEvaluationError(ValueError):
    """Raised when saved hydraulic evaluation inputs are incomplete or invalid."""


@dataclass(frozen=True)
class BinaryPerformanceMetrics:
    """Binary classification metrics for positive label 1."""

    sample_count: int
    negative_count: int
    positive_count: int
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    roc_auc_unavailable_reason: str | None
    threshold: float


@dataclass(frozen=True)
class MetricComparison:
    """A signed current-versus-baseline change for one metric."""

    metric: str
    baseline: float | None
    current: float | None
    delta: float | None
    absolute_difference: float | None
    percentage_point_change: float | None
    indicator: str


@dataclass(frozen=True)
class PerformanceEvaluation:
    """Metrics, threshold comparison, and provenance for one evaluation."""

    comparison_id: str
    model_family: str
    dataset_name: str
    dataset_doi: str
    archive_sha256: str
    data_category: str
    split_name: str
    cycle_id_start: int
    cycle_id_end: int
    test_used_for_model_or_threshold_selection: bool
    evaluation_timestamp: datetime
    positive_class_definition: str
    averaging_strategy: str
    baseline: BinaryPerformanceMetrics
    current: BinaryPerformanceMetrics
    comparisons: tuple[MetricComparison, ...]


@dataclass(frozen=True)
class ThresholdAssessment:
    """Result of comparing metrics with an explicitly configured policy."""

    status: str
    below_threshold: tuple[str, ...]
    unavailable: tuple[str, ...]


def _validated_binary_vector(values: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PerformanceEvaluationError(f"{name} must contain numeric labels.") from exc
    if array.ndim != 1 or not len(array):
        raise PerformanceEvaluationError(f"{name} must be a non-empty vector.")
    if not np.isfinite(array).all() or not np.isin(array, (0, 1)).all():
        raise PerformanceEvaluationError(f"{name} must contain only finite labels 0 and 1.")
    return array.astype(np.int8)


def calculate_performance_metrics(
    labels: Any,
    predictions: Any,
    *,
    probabilities: Any | None,
    threshold: float,
) -> BinaryPerformanceMetrics:
    """Calculate positive-class binary metrics and safe ROC-AUC availability."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise PerformanceEvaluationError("threshold must be a finite value in [0, 1].")
    truth = _validated_binary_vector(labels, "labels")
    predicted = _validated_binary_vector(predictions, "predictions")
    if predicted.shape != truth.shape:
        raise PerformanceEvaluationError("predictions must align with labels.")

    probability_values: np.ndarray | None = None
    roc_auc_reason: str | None = None
    if probabilities is None:
        roc_auc_reason = "Positive-class probabilities were not supplied."
    else:
        try:
            candidate = np.asarray(probabilities, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            candidate = np.asarray([], dtype=np.float64)
            roc_auc_reason = "Probabilities must be numeric."
        if roc_auc_reason is None:
            if candidate.ndim != 1 or candidate.shape != truth.shape:
                raise PerformanceEvaluationError(
                    "probabilities must be a vector aligned with labels."
                )
            if not np.isfinite(candidate).all() or np.any(
                (candidate < 0) | (candidate > 1)
            ):
                roc_auc_reason = "Probabilities must be finite values in [0, 1]."
            else:
                probability_values = candidate

    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    roc_auc = None
    if probability_values is not None:
        if np.unique(truth).size != 2:
            roc_auc_reason = "ROC-AUC requires both target classes."
        else:
            roc_auc = float(roc_auc_score(truth, probability_values))

    return BinaryPerformanceMetrics(
        sample_count=len(truth),
        negative_count=int(np.sum(truth == 0)),
        positive_count=int(np.sum(truth == 1)),
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
        true_positive=tp,
        confusion_matrix=((tn, fp), (fn, tp)),
        accuracy=float(accuracy_score(truth, predicted)),
        precision=float(precision_score(truth, predicted, zero_division=0)),
        recall=float(recall_score(truth, predicted, zero_division=0)),
        f1=float(f1_score(truth, predicted, zero_division=0)),
        roc_auc=roc_auc,
        roc_auc_unavailable_reason=roc_auc_reason,
        threshold=float(threshold),
    )


def compare_performance_metrics(
    baseline: BinaryPerformanceMetrics,
    current: BinaryPerformanceMetrics,
) -> tuple[MetricComparison, ...]:
    """Compare metrics on compatible evaluation conditions."""
    comparisons = []
    for metric in PERFORMANCE_METRICS:
        baseline_value = getattr(baseline, metric)
        current_value = getattr(current, metric)
        if baseline_value is None or current_value is None:
            comparisons.append(
                MetricComparison(
                    metric=metric,
                    baseline=baseline_value,
                    current=current_value,
                    delta=None,
                    absolute_difference=None,
                    percentage_point_change=None,
                    indicator="unavailable",
                )
            )
            continue
        delta = float(current_value - baseline_value)
        if math.isclose(delta, 0.0, abs_tol=1e-12):
            indicator = "unchanged"
        elif delta > 0:
            indicator = "improvement"
        else:
            indicator = "degradation"
        comparisons.append(
            MetricComparison(
                metric=metric,
                baseline=float(baseline_value),
                current=float(current_value),
                delta=delta,
                absolute_difference=abs(delta),
                percentage_point_change=delta * 100,
                indicator=indicator,
            )
        )
    return tuple(comparisons)


def assess_warning_thresholds(
    metrics: BinaryPerformanceMetrics,
    thresholds: Mapping[str, float],
) -> ThresholdAssessment:
    """Assess explicit metric thresholds without implying production alerts."""
    if set(thresholds) != set(PERFORMANCE_METRICS):
        raise ValueError("thresholds must configure all five monitored metrics.")
    below_threshold = []
    unavailable = []
    for metric in PERFORMANCE_METRICS:
        threshold = thresholds[metric]
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"{metric} threshold must be a finite value in [0, 1].")
        value = getattr(metrics, metric)
        if value is None:
            unavailable.append(metric)
        elif value < threshold:
            below_threshold.append(metric)
    if below_threshold:
        status = "WARNING"
    elif unavailable:
        status = "INCOMPLETE"
    else:
        status = "WITHIN CONFIGURED THRESHOLDS"
    return ThresholdAssessment(
        status=status,
        below_threshold=tuple(below_threshold),
        unavailable=tuple(unavailable),
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PerformanceEvaluationError(
            f"Could not read required evaluation artifact: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise PerformanceEvaluationError(f"Expected a JSON object in {path}.")
    return value


def _assert_matches_saved_metrics(
    actual: BinaryPerformanceMetrics,
    saved: Mapping[str, Any],
    label: str,
) -> None:
    expected_values = {
        "cycle_count": actual.sample_count,
        "class_counts": {"0": actual.negative_count, "1": actual.positive_count},
        "confusion_matrix": [list(row) for row in actual.confusion_matrix],
        "accuracy": actual.accuracy,
        "precision": actual.precision,
        "recall": actual.recall,
        "f1": actual.f1,
        "roc_auc": actual.roc_auc,
        "decision_threshold": actual.threshold,
    }
    for key, actual_value in expected_values.items():
        saved_value = saved.get(key)
        if isinstance(actual_value, float):
            if not isinstance(saved_value, (int, float)) or not math.isclose(
                float(saved_value), actual_value, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise PerformanceEvaluationError(
                    f"Recomputed {label} {key} does not match the saved baseline."
                )
        elif saved_value != actual_value:
            raise PerformanceEvaluationError(
                f"Recomputed {label} {key} does not match the saved baseline."
            )


def evaluate_hydraulic_performance(
    *,
    project_root: Path = PROJECT_ROOT,
    data_dir: Path | None = None,
    evaluation_timestamp: datetime | None = None,
) -> PerformanceEvaluation:
    """Re-evaluate the saved model on the fixed, labelled chronological test set.

    This function loads the existing estimator and data only. It never trains,
    persists an evaluation result, or writes to MLflow.
    """
    project_root = Path(project_root)
    comparison_dir = (
        project_root
        / "models"
        / "hydraulic"
        / "comparisons"
        / ACTIVE_COMPARISON_ID
    )
    metrics_dir = (
        project_root
        / "metrics"
        / "hydraulic"
        / "comparisons"
        / ACTIVE_COMPARISON_ID
    )
    metadata = _read_json(comparison_dir / "comparison_metadata.json")
    saved_results = _read_json(metrics_dir / "comparison.json")
    if (
        metadata.get("comparison_id") != ACTIVE_COMPARISON_ID
        or saved_results.get("comparison_id") != ACTIVE_COMPARISON_ID
    ):
        raise PerformanceEvaluationError("Saved comparison IDs do not match.")
    if metadata.get("selected_candidate") != ACTIVE_MODEL_FAMILY or (
        saved_results.get("selected_candidate") != ACTIVE_MODEL_FAMILY
    ):
        raise PerformanceEvaluationError("Saved selected model does not match the API.")
    if metadata.get("archive_sha256") != saved_results.get("archive_sha256"):
        raise PerformanceEvaluationError("Saved dataset provenance does not match.")
    if metadata.get("archive_sha256") != ARCHIVE_SHA256:
        raise PerformanceEvaluationError(
            "Saved model was trained from a different UCI source archive."
        )
    if saved_results.get("test_used_for_selection") is not False:
        raise PerformanceEvaluationError(
            "The saved test partition is not documented as held out from selection."
        )
    if saved_results.get("positive_class") != (
        "1 = pump leakage present (original grades 1 or 2)"
    ):
        raise PerformanceEvaluationError(
            "Saved comparison positive-class provenance is unexpected."
        )

    resolved_data_dir = data_dir or (
        project_root
        / "data"
        / "inspection"
        / "uci-hydraulic-condition-monitoring"
        / "extracted"
    )
    dataset = load_hydraulic_dataset(resolved_data_dir)
    if dataset.archive_sha256 != metadata["archive_sha256"]:
        raise PerformanceEvaluationError(
            "Loaded UCI source does not match the saved model provenance."
        )
    features = dataset.model_features()
    expected_names = [
        feature_name(sensor, statistic)
        for sensor in PHYSICAL_SENSOR_NAMES
        for statistic in FEATURE_STATISTICS
    ]
    if list(features.columns) != expected_names:
        raise PerformanceEvaluationError("Hydraulic feature order has changed.")
    if saved_results.get("feature_count") != len(expected_names) or (
        saved_results.get("model_input_features") != expected_names
    ):
        raise PerformanceEvaluationError(
            "Saved comparison feature schema does not match the current API schema."
        )

    splits = chronological_splits(len(dataset.cycle_ids))
    test_indexes = splits.test
    test_features = features.iloc[test_indexes]
    test_labels = dataset.pump_leakage_binary.iloc[test_indexes].to_numpy()
    cycle_start = int(dataset.cycle_ids[test_indexes[0]])
    cycle_end = int(dataset.cycle_ids[test_indexes[-1]])
    test_metadata = saved_results.get("class_distributions", {}).get("test", {})
    if (
        test_metadata.get("cycle_id_range") != [cycle_start, cycle_end]
        or test_metadata.get("sample_count") != len(test_indexes)
    ):
        raise PerformanceEvaluationError(
            "The saved evaluation metadata does not match the fixed test partition."
        )
    actual_class_counts = {
        "0": int(np.sum(test_labels == 0)),
        "1": int(np.sum(test_labels == 1)),
    }
    if test_metadata.get("binary_class_counts") != actual_class_counts:
        raise PerformanceEvaluationError(
            "The saved test class counts do not match the verified UCI labels."
        )

    model_path = comparison_dir / f"{ACTIVE_MODEL_FAMILY}.joblib"
    try:
        estimator = joblib.load(model_path)
    except (OSError, EOFError, ValueError) as exc:
        raise PerformanceEvaluationError(
            f"Could not load the saved model artifact: {model_path}"
        ) from exc
    if list(getattr(estimator, "feature_names_in_", [])) != expected_names:
        raise PerformanceEvaluationError(
            "Saved estimator feature names/order do not match the UCI data."
        )

    classes = np.asarray(getattr(estimator, "classes_", []))
    positive_indexes = np.flatnonzero(classes == 1)
    probabilities: np.ndarray | None = None
    if hasattr(estimator, "predict_proba") and len(positive_indexes) == 1:
        try:
            all_probabilities = np.asarray(
                estimator.predict_proba(test_features), dtype=np.float64
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise PerformanceEvaluationError(
                "The saved estimator returned invalid probabilities."
            ) from exc
        if all_probabilities.shape != (len(test_features), len(classes)):
            raise PerformanceEvaluationError(
                "The saved estimator probabilities do not align with test rows."
            )
        probabilities = all_probabilities[:, int(positive_indexes[0])]
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise PerformanceEvaluationError(
                "The saved estimator returned probabilities outside [0, 1]."
            )
        baseline_predictions = (probabilities >= 0.5).astype(np.int8)
        current_predictions = (probabilities >= DECISION_THRESHOLD).astype(np.int8)
    else:
        try:
            predictions = np.asarray(estimator.predict(test_features))
        except (AttributeError, TypeError, ValueError) as exc:
            raise PerformanceEvaluationError(
                "The saved estimator cannot produce valid test predictions."
            ) from exc
        baseline_predictions = predictions
        current_predictions = predictions

    baseline = calculate_performance_metrics(
        test_labels,
        baseline_predictions,
        probabilities=probabilities,
        threshold=0.5,
    )
    current = calculate_performance_metrics(
        test_labels,
        current_predictions,
        probabilities=probabilities,
        threshold=DECISION_THRESHOLD,
    )
    saved_candidate = saved_results["candidate_results"][ACTIVE_MODEL_FAMILY]["test"]
    _assert_matches_saved_metrics(
        baseline,
        saved_candidate["threshold_0_5"],
        "threshold-0.50 test metrics",
    )
    _assert_matches_saved_metrics(
        current,
        saved_candidate["validation_tuned_threshold"],
        "validation-selected test metrics",
    )

    timestamp = evaluation_timestamp or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("evaluation_timestamp must be timezone-aware.")
    return PerformanceEvaluation(
        comparison_id=ACTIVE_COMPARISON_ID,
        model_family=ACTIVE_MODEL_FAMILY,
        dataset_name=DATASET_NAME,
        dataset_doi=DATASET_DOI,
        archive_sha256=dataset.archive_sha256,
        data_category=TEST_DATA_CATEGORY,
        split_name="test",
        cycle_id_start=cycle_start,
        cycle_id_end=cycle_end,
        test_used_for_model_or_threshold_selection=False,
        evaluation_timestamp=timestamp,
        positive_class_definition=(
            "Label 1 = pump leakage present (original pump grades 1 or 2)."
        ),
        averaging_strategy=(
            "Binary metrics use label 1 as the positive class; precision, recall, "
            "and F1 use zero_division=0. ROC-AUC uses positive-class probabilities."
        ),
        baseline=baseline,
        current=current,
        comparisons=compare_performance_metrics(baseline, current),
    )
