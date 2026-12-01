"""Reproducible, explicitly non-production hydraulic drift demonstration data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.hydraulic.data import (
    FEATURE_RECIPE_VERSION,
    load_hydraulic_dataset,
)
from src.hydraulic.drift import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_RANDOM_SEED,
    _block_bootstrap_index_matrix,
)
from src.hydraulic.splitting import chronological_splits

SYNTHETIC_SENSOR = "PS1"
SYNTHETIC_GAIN = 1.25


@dataclass(frozen=True)
class DriftDemoFrames:
    """Reference, retrospective, and synthetic feature frames with provenance."""

    reference: pd.DataFrame
    retrospective: pd.DataFrame
    synthetic: pd.DataFrame
    reference_dataset_id: str
    retrospective_dataset_id: str
    synthetic_dataset_id: str
    reference_cycle_range: tuple[int, int]
    comparison_cycle_range: tuple[int, int]
    synthetic_source_description: str
    synthetic_transformation: str


def load_drift_demo_frames() -> DriftDemoFrames:
    """Load verified UCI cycles and build a deterministic synthetic variant."""
    dataset = load_hydraulic_dataset()
    splits = chronological_splits(len(dataset.cycle_ids))
    model_features = dataset.model_features()

    reference = model_features.iloc[splits.train].copy()
    retrospective = model_features.iloc[splits.test].copy()
    synthetic_indexes = _block_bootstrap_index_matrix(
        len(reference),
        len(retrospective),
        DEFAULT_BLOCK_SIZE,
        1,
        np.random.default_rng(DEFAULT_RANDOM_SEED),
    )[0]
    synthetic = reference.iloc[synthetic_indexes].copy()
    sensor_columns = [
        column
        for column in synthetic.columns
        if column.startswith(f"{SYNTHETIC_SENSOR}__")
    ]
    synthetic.loc[:, sensor_columns] = synthetic.loc[:, sensor_columns] * SYNTHETIC_GAIN

    reference_cycle_range = (
        int(dataset.cycle_ids[splits.train[0]]),
        int(dataset.cycle_ids[splits.train[-1]]),
    )
    comparison_cycle_range = (
        int(dataset.cycle_ids[splits.test[0]]),
        int(dataset.cycle_ids[splits.test[-1]]),
    )
    synthetic_source_description = (
        f"Deterministic resample of contiguous {DEFAULT_BLOCK_SIZE}-cycle blocks "
        f"from reference cycles {reference_cycle_range[0]}–"
        f"{reference_cycle_range[1]}, seed {DEFAULT_RANDOM_SEED}."
    )
    provenance = f"uci-447-sha256-{dataset.archive_sha256}-{FEATURE_RECIPE_VERSION}"
    reference_dataset_id = (
        f"{provenance}-reference-train-{reference_cycle_range[0]}-"
        f"{reference_cycle_range[1]}"
    )
    retrospective_dataset_id = (
        f"{provenance}-retrospective-test-{comparison_cycle_range[0]}-"
        f"{comparison_cycle_range[1]}"
    )
    transformation = (
        f"Synthetic only: {synthetic_source_description} Then multiply every "
        f"{SYNTHETIC_SENSOR} cycle-summary feature by {SYNTHETIC_GAIN:g} "
        "(equivalent to a positive raw-signal gain before the existing linear "
        "cycle-summary feature extraction)."
    )
    synthetic_dataset_id = (
        f"{provenance}-synthetic-train-block-bootstrap-{DEFAULT_BLOCK_SIZE}-"
        f"seed-{DEFAULT_RANDOM_SEED}-{SYNTHETIC_SENSOR}-gain-{SYNTHETIC_GAIN:g}"
    )
    return DriftDemoFrames(
        reference=reference,
        retrospective=retrospective,
        synthetic=synthetic,
        reference_dataset_id=reference_dataset_id,
        retrospective_dataset_id=retrospective_dataset_id,
        synthetic_dataset_id=synthetic_dataset_id,
        reference_cycle_range=reference_cycle_range,
        comparison_cycle_range=comparison_cycle_range,
        synthetic_source_description=synthetic_source_description,
        synthetic_transformation=transformation,
    )
