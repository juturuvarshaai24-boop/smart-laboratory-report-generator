"""Autocorrelation-aware, per-feature input drift analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from .data import FEATURE_STATISTICS, PHYSICAL_SENSOR_NAMES, feature_name

FEATURE_NAMES = tuple(
    feature_name(sensor_name, statistic)
    for sensor_name in PHYSICAL_SENSOR_NAMES
    for statistic in FEATURE_STATISTICS
)
DEFAULT_BLOCK_SIZE = 60
DEFAULT_BOOTSTRAP_REPLICATES = 999
DEFAULT_RANDOM_SEED = 20261129
DEFAULT_FDR_ALPHA = 0.05
DEFAULT_ALERT_QUANTILE = 0.99
REFERENCE_DATA_CATEGORY = "Reference training data"


class DriftDataCategory(str, Enum):
    """Provenance category for reference and comparison data."""

    REFERENCE_TRAINING = REFERENCE_DATA_CATEGORY
    RETROSPECTIVE_BENCHMARK = "Retrospective chronological benchmark data"
    SYNTHETIC_CONTROLLED = "Synthetic controlled drift data"


class DriftInputError(ValueError):
    """Raised when drift inputs do not match the hydraulic feature contract."""


@dataclass(frozen=True)
class FeatureDriftResult:
    """Distribution effect, block-calibrated evidence, and alert for one input."""

    feature_name: str
    ks_statistic: float
    wasserstein_distance: float
    block_calibrated_p_value: float
    bh_adjusted_q_value: float
    statistically_significant: bool
    alert_threshold_ks: float
    alert_status: bool
    reference_data_category: str
    comparison_data_category: str


@dataclass(frozen=True)
class DriftAnalysis:
    """Reproducible drift result, including data provenance and calibration."""

    reference_dataset_id: str
    comparison_dataset_id: str
    reference_data_category: str
    comparison_data_category: str
    reference_sample_count: int
    comparison_sample_count: int
    block_size: int
    bootstrap_replicates: int
    random_seed: int
    fdr_alpha: float
    alert_quantile: float
    features: tuple[FeatureDriftResult, ...]
    calibration_note: str

    @property
    def flagged_feature_count(self) -> int:
        return sum(feature.alert_status for feature in self.features)

    @property
    def status(self) -> str:
        return "ALERT" if self.flagged_feature_count else "NO ALERT"

    def to_frame(self) -> pd.DataFrame:
        """Return tabular results while retaining explicit provenance labels."""
        return pd.DataFrame(
            [
                {
                    "Feature": feature.feature_name,
                    "KS statistic": feature.ks_statistic,
                    "Wasserstein distance": feature.wasserstein_distance,
                    "Block-calibrated p-value": feature.block_calibrated_p_value,
                    "BH-adjusted q-value": feature.bh_adjusted_q_value,
                    "Statistically significant": feature.statistically_significant,
                    "Calibrated KS alert threshold": feature.alert_threshold_ks,
                    "Alert": feature.alert_status,
                    "Reference category": feature.reference_data_category,
                    "Comparison category": feature.comparison_data_category,
                }
                for feature in self.features
            ]
        )


def validate_feature_frame(frame: pd.DataFrame, name: str) -> np.ndarray:
    """Validate exact API feature names/order and finite numeric values."""
    if not isinstance(frame, pd.DataFrame):
        raise DriftInputError(f"{name} must be a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise DriftInputError(f"{name} contains duplicate feature columns.")

    actual = list(frame.columns)
    expected = list(FEATURE_NAMES)
    if actual != expected:
        missing = [column for column in expected if column not in actual]
        extra = [column for column in actual if column not in expected]
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing: {', '.join(missing)}")
            if extra:
                details.append(f"unexpected: {', '.join(extra)}")
            raise DriftInputError(
                f"{name} feature schema mismatch ({'; '.join(details)})."
            )
        raise DriftInputError(f"{name} columns do not match the API feature order.")

    non_numeric = [
        column
        for column in expected
        if not pd.api.types.is_numeric_dtype(frame[column].dtype)
        or pd.api.types.is_bool_dtype(frame[column].dtype)
    ]
    if non_numeric:
        raise DriftInputError(
            f"{name} has non-numeric feature columns: {', '.join(non_numeric)}."
        )

    values = frame.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        raise DriftInputError(f"{name} contains missing or non-finite feature values.")
    return values


def benjamini_hochberg(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted q-values in original input order."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("p-values must be a non-empty one-dimensional sequence.")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be finite values in [0, 1].")

    order = np.argsort(values, kind="stable")
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def _ks_statistic(first: np.ndarray, second: np.ndarray) -> float:
    """Compute the two-sample empirical KS distance without an IID p-value."""
    first_sorted = np.sort(first)
    second_sorted = np.sort(second)
    pooled = np.sort(np.concatenate((first_sorted, second_sorted)))
    first_cdf = np.searchsorted(first_sorted, pooled, side="right") / len(first_sorted)
    second_cdf = np.searchsorted(second_sorted, pooled, side="right") / len(
        second_sorted
    )
    return float(np.max(np.abs(first_cdf - second_cdf)))


def _block_bootstrap_index_matrix(
    row_count: int,
    sample_size: int,
    block_size: int,
    replicates: int,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Sample rows in contiguous moving blocks, preserving local order."""
    blocks_per_sample = ceil(sample_size / block_size)
    starts = random_generator.integers(
        0,
        row_count - block_size + 1,
        size=(replicates, blocks_per_sample),
    )
    offsets = np.arange(block_size, dtype=np.int64)
    indexes = (starts[:, :, None] + offsets).reshape(replicates, -1)
    return indexes[:, :sample_size]


def _validate_probability(value: float, name: str) -> None:
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError(f"{name} must be finite and strictly between 0 and 1.")


def analyze_drift(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    reference_dataset_id: str,
    comparison_dataset_id: str,
    comparison_data_category: DriftDataCategory,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    random_seed: int = DEFAULT_RANDOM_SEED,
    fdr_alpha: float = DEFAULT_FDR_ALPHA,
    alert_quantile: float = DEFAULT_ALERT_QUANTILE,
) -> DriftAnalysis:
    """Compare the exact 112 API inputs using moving-block bootstrap calibration.

    KS statistics and Wasserstein distances are effect sizes. Block-bootstrap
    p-values are adjusted across all 112 features with Benjamini-Hochberg.
    Alerts use a separate per-feature KS threshold calibrated from resampled
    reference-versus-reference windows.
    """
    if not isinstance(comparison_data_category, DriftDataCategory) or (
        comparison_data_category
        not in {
            DriftDataCategory.RETROSPECTIVE_BENCHMARK,
            DriftDataCategory.SYNTHETIC_CONTROLLED,
        }
    ):
        raise ValueError("comparison data must be retrospective or synthetic.")
    if not reference_dataset_id.strip() or not comparison_dataset_id.strip():
        raise ValueError("reference and comparison dataset IDs are required.")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, (int, np.integer))
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer.")
    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, (int, np.integer))
        or bootstrap_replicates < 1
    ):
        raise ValueError("bootstrap_replicates must be a positive integer.")
    _validate_probability(fdr_alpha, "fdr_alpha")
    _validate_probability(alert_quantile, "alert_quantile")

    reference_values = validate_feature_frame(reference, "Reference data")
    comparison_values = validate_feature_frame(comparison, "Comparison data")
    minimum_sample_size = 2 * block_size
    if len(reference_values) < minimum_sample_size:
        raise DriftInputError(
            "Reference data must contain at least two calibration blocks "
            f"({minimum_sample_size} rows for block_size={block_size})."
        )
    if len(comparison_values) < minimum_sample_size:
        raise DriftInputError(
            "Comparison data must contain at least two blocks "
            f"({minimum_sample_size} rows for block_size={block_size})."
        )

    random_generator = np.random.default_rng(random_seed)
    reference_indexes = _block_bootstrap_index_matrix(
        len(reference_values),
        len(reference_values),
        block_size,
        bootstrap_replicates,
        random_generator,
    )
    comparison_indexes = _block_bootstrap_index_matrix(
        len(reference_values),
        len(comparison_values),
        block_size,
        bootstrap_replicates,
        random_generator,
    )

    observed_ks = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    observed_wasserstein = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    bootstrap_p_values = np.empty(len(FEATURE_NAMES), dtype=np.float64)
    alert_thresholds = np.empty(len(FEATURE_NAMES), dtype=np.float64)

    for feature_index, feature_name_value in enumerate(FEATURE_NAMES):
        reference_feature = reference_values[:, feature_index]
        comparison_feature = comparison_values[:, feature_index]
        observed_ks[feature_index] = _ks_statistic(
            reference_feature,
            comparison_feature,
        )
        observed_wasserstein[feature_index] = float(
            wasserstein_distance(reference_feature, comparison_feature)
        )

        null_statistics = np.empty(bootstrap_replicates, dtype=np.float64)
        for replicate in range(bootstrap_replicates):
            null_statistics[replicate] = _ks_statistic(
                reference_feature[reference_indexes[replicate]],
                reference_feature[comparison_indexes[replicate]],
            )
        bootstrap_p_values[feature_index] = (
            1 + np.count_nonzero(null_statistics >= observed_ks[feature_index])
        ) / (bootstrap_replicates + 1)
        alert_thresholds[feature_index] = float(
            np.quantile(null_statistics, alert_quantile, method="higher")
        )

    q_values = benjamini_hochberg(bootstrap_p_values)
    feature_results = tuple(
        FeatureDriftResult(
            feature_name=feature_name_value,
            ks_statistic=float(observed_ks[index]),
            wasserstein_distance=float(observed_wasserstein[index]),
            block_calibrated_p_value=float(bootstrap_p_values[index]),
            bh_adjusted_q_value=float(q_values[index]),
            statistically_significant=bool(q_values[index] <= fdr_alpha),
            alert_threshold_ks=float(alert_thresholds[index]),
            alert_status=bool(observed_ks[index] > alert_thresholds[index]),
            reference_data_category=DriftDataCategory.REFERENCE_TRAINING.value,
            comparison_data_category=comparison_data_category.value,
        )
        for index, feature_name_value in enumerate(FEATURE_NAMES)
    )

    return DriftAnalysis(
        reference_dataset_id=reference_dataset_id,
        comparison_dataset_id=comparison_dataset_id,
        reference_data_category=DriftDataCategory.REFERENCE_TRAINING.value,
        comparison_data_category=comparison_data_category.value,
        reference_sample_count=len(reference_values),
        comparison_sample_count=len(comparison_values),
        block_size=block_size,
        bootstrap_replicates=bootstrap_replicates,
        random_seed=random_seed,
        fdr_alpha=fdr_alpha,
        alert_quantile=alert_quantile,
        features=feature_results,
        calibration_note=(
            "Null distributions and KS alert thresholds use moving-block "
            "bootstrap resamples of contiguous reference rows. The block size "
            "is a calibration choice, not proof of independence or stationarity. "
            "The source has strong temporal autocorrelation and no independent "
            "run identifiers; block-calibrated p-values and BH q-values are "
            "exploratory evidence, not definitive significance claims."
        ),
    )
