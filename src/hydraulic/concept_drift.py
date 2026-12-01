"""Cautious retrospective and synthetic hydraulic concept-drift analysis."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import ACTIVE_COMPARISON_ID, ACTIVE_MODEL_FAMILY, DECISION_THRESHOLD
from .data import (
    ARCHIVE_SHA256,
    DATASET_DOI,
    DATASET_NAME,
    FEATURE_RECIPE_VERSION,
    load_hydraulic_dataset,
)
from .drift import FEATURE_NAMES, DriftInputError, validate_feature_frame
from .performance import BinaryPerformanceMetrics, calculate_performance_metrics
from .splitting import chronological_splits

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RETROSPECTIVE_CATEGORY = "Retrospective chronological benchmark data"
SYNTHETIC_CATEGORY = "Synthetic controlled concept drift"
ASSOCIATION_FEATURE = "PS1__mean"
# A descriptive support floor, not a statistical power or alert criterion.
MINIMUM_WINDOW_SIZE = 100
DEFAULT_RANDOM_SEED = 20261129
DEFAULT_FLIP_FRACTION = 0.40
_WILSON_Z_95 = 1.959963984540054


class ConceptDriftError(ValueError):
    """Raised when labelled concept-drift inputs violate their data contract."""


@dataclass(frozen=True)
class FeatureLabelAssociation:
    """Exploratory positive-label rates on either side of one feature cutpoint."""

    feature_name: str
    cutpoint: float
    high_count: int
    high_positive_rate: float | None
    high_positive_rate_interval: tuple[float, float] | None
    low_count: int
    low_positive_rate: float | None
    low_positive_rate_interval: tuple[float, float] | None
    high_minus_low_rate: float | None


@dataclass(frozen=True)
class ConceptWindowMetrics:
    """Metrics and conditional indicators for one labelled chronological window."""

    window_name: str
    data_category: str
    dataset_id: str
    cycle_id_start: int
    cycle_id_end: int
    metrics: BinaryPerformanceMetrics
    positive_prevalence: float
    positive_prevalence_interval: tuple[float, float]
    accuracy_interval: tuple[float, float]
    precision_interval: tuple[float, float] | None
    recall_interval: tuple[float, float] | None
    positive_score_mean: float | None
    negative_score_mean: float | None
    conditional_score_separation: float | None
    feature_label_association: FeatureLabelAssociation


@dataclass(frozen=True)
class RetrospectiveConceptAnalysis:
    """Two descriptive windows from the fixed held-out test partition."""

    status: str
    dataset_category: str
    dataset_id: str
    windows: tuple[ConceptWindowMetrics, ...]
    support_note: str
    windowing_method: str


@dataclass(frozen=True)
class SyntheticConceptAnalysis:
    """Paired label intervention demonstrating a controlled X/Y relationship shift."""

    status: str
    dataset_id: str
    reference: ConceptWindowMetrics
    synthetic: ConceptWindowMetrics
    feature_name: str
    feature_cutpoint: float
    flipped_negative_to_positive: int
    flipped_positive_to_negative: int
    affected_sample_count: int
    random_seed: int
    flip_fraction: float
    input_features_unchanged: bool
    prevalence_change: float
    intervention_description: str


@dataclass(frozen=True)
class ConceptDriftEvaluation:
    """Saved-model evaluation results and their dataset/model provenance."""

    comparison_id: str
    model_family: str
    dataset_name: str
    dataset_doi: str
    archive_sha256: str
    evaluation_timestamp: datetime
    test_cycle_id_start: int
    test_cycle_id_end: int
    test_sample_count: int
    test_used_for_model_or_threshold_selection: bool
    positive_class_definition: str
    decision_threshold: float
    retrospective: RetrospectiveConceptAnalysis
    synthetic: SyntheticConceptAnalysis


def _validate_binary_labels(values: Any) -> np.ndarray:
    try:
        labels = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConceptDriftError("labels must be numeric values 0 or 1.") from exc
    if (
        labels.ndim != 1
        or not len(labels)
        or not np.isfinite(labels).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ConceptDriftError(
            "labels must be a non-empty vector containing only values 0 and 1."
        )
    return labels.astype(np.int8)


def _validate_inputs(
    features: pd.DataFrame,
    labels: Any,
    probabilities: Any,
    cycle_ids: Any,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    try:
        validate_feature_frame(features, "Concept-drift features")
    except DriftInputError as exc:
        raise ConceptDriftError(str(exc)) from exc
    target = _validate_binary_labels(labels)
    try:
        scores = np.asarray(probabilities, dtype=np.float64)
        raw_cycles = np.asarray(cycle_ids, dtype=np.float64)
        validated_threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConceptDriftError(
            "probabilities, cycle IDs, and decision threshold must be numeric."
        ) from exc
    if (
        raw_cycles.ndim != 1
        or not np.isfinite(raw_cycles).all()
        or not np.equal(raw_cycles, np.floor(raw_cycles)).all()
        or np.any(raw_cycles < 1)
        or np.any(raw_cycles >= 2**63)
    ):
        raise ConceptDriftError("cycle IDs must contain positive finite integers.")
    cycles = raw_cycles.astype(np.int64)
    if scores.ndim != 1 or scores.shape != target.shape or len(features) != len(target):
        raise ConceptDriftError(
            "features, labels, and probabilities must have matching row counts."
        )
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ConceptDriftError("probabilities must be finite values in [0, 1].")
    if cycles.ndim != 1 or cycles.shape != target.shape:
        raise ConceptDriftError("cycle IDs must align with the labelled rows.")
    if len(cycles) > 1 and np.any(np.diff(cycles) <= 0):
        raise ConceptDriftError("cycle IDs must be strictly increasing.")
    if not math.isfinite(validated_threshold) or not 0 <= validated_threshold <= 1:
        raise ConceptDriftError("decision threshold must be finite and in [0, 1].")
    return target, scores, cycles, validated_threshold


def _wilson_interval(successes: int, observations: int) -> tuple[float, float] | None:
    """Return a nominal two-sided 95% Wilson interval for a proportion."""
    if observations <= 0:
        return None
    proportion = successes / observations
    z_squared = _WILSON_Z_95**2
    denominator = 1 + z_squared / observations
    center = (proportion + z_squared / (2 * observations)) / denominator
    margin = (
        _WILSON_Z_95
        * math.sqrt(
            proportion * (1 - proportion) / observations
            + z_squared / (4 * observations**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _make_window_metrics(
    features: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
    cycle_ids: np.ndarray,
    *,
    window_name: str,
    data_category: str,
    dataset_id: str,
    threshold: float,
    association_cutpoint: float,
) -> ConceptWindowMetrics:
    if not len(labels):
        raise ConceptDriftError(f"{window_name} must contain at least one sample.")
    predictions = (probabilities >= threshold).astype(np.int8)
    metrics = calculate_performance_metrics(
        labels,
        predictions,
        probabilities=probabilities,
        threshold=threshold,
    )
    positive_score_mean = (
        float(probabilities[labels == 1].mean()) if np.any(labels == 1) else None
    )
    negative_score_mean = (
        float(probabilities[labels == 0].mean()) if np.any(labels == 0) else None
    )
    score_separation = (
        positive_score_mean - negative_score_mean
        if positive_score_mean is not None and negative_score_mean is not None
        else None
    )

    feature_values = features[ASSOCIATION_FEATURE].to_numpy(dtype=np.float64)
    is_high = feature_values >= association_cutpoint
    high_count = int(np.sum(is_high))
    low_count = len(labels) - high_count
    high_positive = int(np.sum(labels[is_high] == 1))
    low_positive = int(np.sum(labels[~is_high] == 1))
    high_rate = high_positive / high_count if high_count else None
    low_rate = low_positive / low_count if low_count else None
    association = FeatureLabelAssociation(
        feature_name=ASSOCIATION_FEATURE,
        cutpoint=float(association_cutpoint),
        high_count=high_count,
        high_positive_rate=high_rate,
        high_positive_rate_interval=_wilson_interval(high_positive, high_count),
        low_count=low_count,
        low_positive_rate=low_rate,
        low_positive_rate_interval=_wilson_interval(low_positive, low_count),
        high_minus_low_rate=(
            high_rate - low_rate
            if high_rate is not None and low_rate is not None
            else None
        ),
    )
    prevalence = metrics.positive_count / metrics.sample_count
    interval = _wilson_interval(metrics.positive_count, metrics.sample_count)
    if interval is None:
        raise ConceptDriftError("positive prevalence could not be calculated.")
    accuracy_interval = _wilson_interval(
        metrics.true_positive + metrics.true_negative,
        metrics.sample_count,
    )
    if accuracy_interval is None:
        raise ConceptDriftError("accuracy interval could not be calculated.")
    precision_interval = _wilson_interval(
        metrics.true_positive,
        metrics.true_positive + metrics.false_positive,
    )
    recall_interval = _wilson_interval(
        metrics.true_positive,
        metrics.positive_count,
    )
    return ConceptWindowMetrics(
        window_name=window_name,
        data_category=data_category,
        dataset_id=dataset_id,
        cycle_id_start=int(cycle_ids[0]),
        cycle_id_end=int(cycle_ids[-1]),
        metrics=metrics,
        positive_prevalence=prevalence,
        positive_prevalence_interval=interval,
        accuracy_interval=accuracy_interval,
        precision_interval=precision_interval,
        recall_interval=recall_interval,
        positive_score_mean=positive_score_mean,
        negative_score_mean=negative_score_mean,
        conditional_score_separation=score_separation,
        feature_label_association=association,
    )


def analyze_retrospective_windows(
    features: pd.DataFrame,
    labels: Any,
    probabilities: Any,
    cycle_ids: Any,
    *,
    dataset_id: str,
    decision_threshold: float,
) -> RetrospectiveConceptAnalysis:
    """Compare two contiguous halves of the held-out test data descriptively.

    This function deliberately does not emit a statistical concept-drift alert:
    the available one-rig benchmark has serial dependence and no independent
    run identifiers.
    """
    target, scores, cycles, decision_threshold = _validate_inputs(
        features, labels, probabilities, cycle_ids, decision_threshold
    )
    if not dataset_id.strip():
        raise ConceptDriftError("dataset_id is required.")
    if len(target) < 2:
        return RetrospectiveConceptAnalysis(
            status="INCONCLUSIVE",
            dataset_category=RETROSPECTIVE_CATEGORY,
            dataset_id=dataset_id,
            windows=(),
            support_note=(
                "Fewer than two labelled cycles are available; chronological "
                "windows cannot be formed."
            ),
            windowing_method="Not available",
        )

    window_indexes = np.array_split(np.arange(len(target)), 2)
    cutpoint = float(features[ASSOCIATION_FEATURE].median())
    window_names = ("Earlier held-out test window", "Later held-out test window")
    windows = tuple(
        _make_window_metrics(
            features.iloc[indexes],
            target[indexes],
            scores[indexes],
            cycles[indexes],
            window_name=name,
            data_category=RETROSPECTIVE_CATEGORY,
            dataset_id=(
                f"{dataset_id}-window-{index + 1}-"
                f"{int(cycles[indexes[0]])}-{int(cycles[indexes[-1]])}"
            ),
            threshold=decision_threshold,
            association_cutpoint=cutpoint,
        )
        for index, (indexes, name) in enumerate(
            zip(window_indexes, window_names, strict=True)
        )
    )
    has_class_support = all(
        window.metrics.negative_count > 0 and window.metrics.positive_count > 0
        for window in windows
    )
    has_window_size = all(
        window.metrics.sample_count >= MINIMUM_WINDOW_SIZE for window in windows
    )
    if has_window_size and has_class_support:
        support_note = (
            "Both descriptive windows meet the configured minimum row count and "
            "contain both labels. Results remain inconclusive for concept drift: "
            "the UCI data comes from one rig, lacks independent run identifiers, "
            "and is temporally autocorrelated. No validated concept-drift alert "
            "threshold is configured."
        )
    else:
        reasons = []
        if not has_window_size:
            reasons.append(
                f"each window requires at least {MINIMUM_WINDOW_SIZE} cycles"
            )
        if not has_class_support:
            reasons.append("each window requires both target classes")
        support_note = (
            "INCONCLUSIVE due to limited window support: "
            + "; ".join(reasons)
            + ". No concept-drift alert is emitted."
        )
    return RetrospectiveConceptAnalysis(
        status="INCONCLUSIVE",
        dataset_category=RETROSPECTIVE_CATEGORY,
        dataset_id=dataset_id,
        windows=windows,
        support_note=support_note,
        windowing_method=(
            "The locked chronological test partition is divided once into two "
            "contiguous, near-equal windows; no window-size search or threshold "
            "tuning is performed."
        ),
    )


def simulate_controlled_concept_drift(
    features: pd.DataFrame,
    labels: Any,
    probabilities: Any,
    cycle_ids: Any,
    *,
    dataset_id: str,
    decision_threshold: float,
    random_seed: int = DEFAULT_RANDOM_SEED,
    flip_fraction: float = DEFAULT_FLIP_FRACTION,
) -> SyntheticConceptAnalysis:
    """Demonstrate changed P(Y|X) with paired, deterministic label swaps.

    Features and source labels are never modified. The intervention swaps an
    equal number of outcomes between low/high PS1-mean groups, preserving global
    label prevalence while changing the feature-label association.
    """
    target, scores, cycles, decision_threshold = _validate_inputs(
        features, labels, probabilities, cycle_ids, decision_threshold
    )
    if not dataset_id.strip():
        raise ConceptDriftError("dataset_id is required.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, (int, np.integer)):
        raise ConceptDriftError("random_seed must be an integer.")
    if isinstance(flip_fraction, bool):
        raise ConceptDriftError("flip_fraction must be finite and in (0, 1].")
    try:
        fraction = float(flip_fraction)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConceptDriftError(
            "flip_fraction must be finite and in (0, 1]."
        ) from exc
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ConceptDriftError("flip_fraction must be finite and in (0, 1].")

    cutpoint = float(features[ASSOCIATION_FEATURE].median())
    high_feature = features[ASSOCIATION_FEATURE].to_numpy(dtype=np.float64) >= cutpoint
    high_negative_indexes = np.flatnonzero(high_feature & (target == 0))
    low_positive_indexes = np.flatnonzero(~high_feature & (target == 1))
    pair_capacity = min(len(high_negative_indexes), len(low_positive_indexes))
    pair_count = math.floor(pair_capacity * fraction)
    if pair_count < 1:
        raise ConceptDriftError(
            "The labelled data does not contain enough high-feature negatives "
            "and low-feature positives for paired label swaps."
        )

    random_generator = np.random.default_rng(int(random_seed))
    selected_high_negative = np.sort(
        random_generator.choice(
            high_negative_indexes,
            size=pair_count,
            replace=False,
        )
    )
    selected_low_positive = np.sort(
        random_generator.choice(
            low_positive_indexes,
            size=pair_count,
            replace=False,
        )
    )
    synthetic_labels = target.copy()
    synthetic_labels[selected_high_negative] = 1
    synthetic_labels[selected_low_positive] = 0
    if int(np.sum(synthetic_labels)) != int(np.sum(target)):
        raise ConceptDriftError("Paired label intervention changed class prevalence.")

    reference = _make_window_metrics(
        features.copy(),
        target.copy(),
        scores,
        cycles,
        window_name="Original held-out labels",
        data_category=RETROSPECTIVE_CATEGORY,
        dataset_id=dataset_id,
        threshold=decision_threshold,
        association_cutpoint=cutpoint,
    )
    synthetic = _make_window_metrics(
        features.copy(),
        synthetic_labels,
        scores,
        cycles,
        window_name="After controlled label intervention",
        data_category=SYNTHETIC_CATEGORY,
        dataset_id=(
            f"{dataset_id}-synthetic-paired-label-swaps-"
            f"seed-{int(random_seed)}-pairs-{pair_count}"
        ),
        threshold=decision_threshold,
        association_cutpoint=cutpoint,
    )
    return SyntheticConceptAnalysis(
        status="CONTROLLED RELATIONSHIP SHIFT DEMONSTRATED",
        dataset_id=synthetic.dataset_id,
        reference=reference,
        synthetic=synthetic,
        feature_name=ASSOCIATION_FEATURE,
        feature_cutpoint=cutpoint,
        flipped_negative_to_positive=pair_count,
        flipped_positive_to_negative=pair_count,
        affected_sample_count=2 * pair_count,
        random_seed=int(random_seed),
        flip_fraction=fraction,
        input_features_unchanged=True,
        prevalence_change=(
            synthetic.positive_prevalence - reference.positive_prevalence
        ),
        intervention_description=(
            f"Using the fixed {ASSOCIATION_FEATURE} median ({cutpoint:.6g}) as a "
            f"cutpoint, {pair_count} high-feature negative labels were changed to "
            "positive and the same number of low-feature positive labels to "
            "negative. Inputs and overall class prevalence are unchanged. This "
            "is a synthetic label intervention, not observed system behaviour."
        ),
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConceptDriftError(f"Could not read required artifact: {path}") from exc
    if not isinstance(value, dict):
        raise ConceptDriftError(f"Expected a JSON object in {path}.")
    return value


def evaluate_hydraulic_concept_drift(
    *,
    project_root: Path = PROJECT_ROOT,
    evaluation_timestamp: datetime | None = None,
) -> ConceptDriftEvaluation:
    """Evaluate the saved estimator on held-out test windows and synthetic labels.

    The model, dataset, and MLflow store are read-only. No retraining, threshold
    selection, artifact writing, or tracking calls occur.
    """
    root = Path(project_root)
    comparison_dir = (
        root / "models" / "hydraulic" / "comparisons" / ACTIVE_COMPARISON_ID
    )
    metrics_dir = (
        root / "metrics" / "hydraulic" / "comparisons" / ACTIVE_COMPARISON_ID
    )
    metadata = _read_json_object(comparison_dir / "comparison_metadata.json")
    saved_results = _read_json_object(metrics_dir / "comparison.json")
    if (
        metadata.get("comparison_id") != ACTIVE_COMPARISON_ID
        or saved_results.get("comparison_id") != ACTIVE_COMPARISON_ID
    ):
        raise ConceptDriftError("Saved comparison IDs do not match the active model.")
    if (
        metadata.get("selected_candidate") != ACTIVE_MODEL_FAMILY
        or saved_results.get("selected_candidate") != ACTIVE_MODEL_FAMILY
    ):
        raise ConceptDriftError("Saved selected model does not match the active model.")
    if (
        metadata.get("archive_sha256") != ARCHIVE_SHA256
        or saved_results.get("archive_sha256") != ARCHIVE_SHA256
    ):
        raise ConceptDriftError("Saved model provenance does not match the UCI archive.")
    if saved_results.get("test_used_for_selection") is not False:
        raise ConceptDriftError("The test partition is not documented as held out.")
    if saved_results.get("positive_class") != (
        "1 = pump leakage present (original grades 1 or 2)"
    ):
        raise ConceptDriftError("Saved positive-class provenance is unexpected.")
    if saved_results.get("model_input_features") != list(FEATURE_NAMES):
        raise ConceptDriftError("Saved feature schema does not match the API schema.")

    data_dir = (
        root
        / "data"
        / "inspection"
        / "uci-hydraulic-condition-monitoring"
        / "extracted"
    )
    dataset = load_hydraulic_dataset(data_dir)
    if dataset.archive_sha256 != ARCHIVE_SHA256:
        raise ConceptDriftError("Loaded dataset archive hash does not match the model.")
    all_features = dataset.model_features()
    if list(all_features.columns) != list(FEATURE_NAMES):
        raise ConceptDriftError("Hydraulic feature order does not match the API schema.")

    splits = chronological_splits(len(dataset.cycle_ids))
    test_indexes = splits.test
    test_features = all_features.iloc[test_indexes].copy()
    test_labels = dataset.pump_leakage_binary.iloc[test_indexes].to_numpy(copy=True)
    test_cycles = dataset.cycle_ids[test_indexes].copy()
    cycle_start, cycle_end = int(test_cycles[0]), int(test_cycles[-1])
    saved_test = saved_results.get("class_distributions", {}).get("test", {})
    expected_counts = {
        "0": int(np.sum(test_labels == 0)),
        "1": int(np.sum(test_labels == 1)),
    }
    if (
        saved_test.get("cycle_id_range") != [cycle_start, cycle_end]
        or saved_test.get("sample_count") != len(test_indexes)
        or saved_test.get("binary_class_counts") != expected_counts
    ):
        raise ConceptDriftError(
            "Saved held-out test metadata does not match the verified UCI partition."
        )

    model_path = comparison_dir / f"{ACTIVE_MODEL_FAMILY}.joblib"
    try:
        estimator = joblib.load(model_path)
    except (OSError, EOFError, ValueError) as exc:
        raise ConceptDriftError(f"Could not load saved model artifact: {model_path}") from exc
    model_feature_names = getattr(estimator, "feature_names_in_", None)
    if model_feature_names is None or list(model_feature_names) != list(FEATURE_NAMES):
        raise ConceptDriftError("Saved estimator feature names/order do not match.")
    classes = np.asarray(getattr(estimator, "classes_", []))
    positive_indexes = np.flatnonzero(classes == 1)
    if not hasattr(estimator, "predict_proba") or len(positive_indexes) != 1:
        raise ConceptDriftError(
            "The active estimator must expose positive-class probabilities."
        )
    try:
        all_probabilities = np.asarray(
            estimator.predict_proba(test_features), dtype=np.float64
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConceptDriftError("The saved estimator returned invalid probabilities.") from exc
    if all_probabilities.shape != (len(test_features), len(classes)):
        raise ConceptDriftError("Model probabilities do not align with test rows.")
    probabilities = all_probabilities[:, int(positive_indexes[0])]
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ConceptDriftError("Model probabilities must be finite values in [0, 1].")

    provenance = (
        f"uci-447-sha256-{dataset.archive_sha256}-{FEATURE_RECIPE_VERSION}-"
        f"retrospective-test-{cycle_start}-{cycle_end}"
    )
    retrospective = analyze_retrospective_windows(
        test_features,
        test_labels,
        probabilities,
        test_cycles,
        dataset_id=provenance,
        decision_threshold=DECISION_THRESHOLD,
    )
    synthetic = simulate_controlled_concept_drift(
        test_features,
        test_labels,
        probabilities,
        test_cycles,
        dataset_id=provenance,
        decision_threshold=DECISION_THRESHOLD,
    )
    timestamp = evaluation_timestamp or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("evaluation_timestamp must be timezone-aware.")
    return ConceptDriftEvaluation(
        comparison_id=ACTIVE_COMPARISON_ID,
        model_family=ACTIVE_MODEL_FAMILY,
        dataset_name=DATASET_NAME,
        dataset_doi=DATASET_DOI,
        archive_sha256=dataset.archive_sha256,
        evaluation_timestamp=timestamp,
        test_cycle_id_start=cycle_start,
        test_cycle_id_end=cycle_end,
        test_sample_count=len(test_indexes),
        test_used_for_model_or_threshold_selection=False,
        positive_class_definition=(
            "Label 1 = pump leakage present (original grades 1 or 2)."
        ),
        decision_threshold=DECISION_THRESHOLD,
        retrospective=retrospective,
        synthetic=synthetic,
    )
