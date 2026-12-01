"""Read-only access to the project's MLflow experiment and model registry."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sqlalchemy.exc import SQLAlchemyError

from src.hydraulic.mlflow_tracking import (
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    resolve_tracking_uri,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TrackingUnavailableError(RuntimeError):
    """Raised when tracking metadata cannot be read."""


def _list_run_artifacts(client: MlflowClient, run_id: str) -> list[str]:
    """List actual artifact file paths without downloading artifact contents."""
    pending = [""]
    paths = []
    while pending:
        parent = pending.pop()
        artifacts = client.list_artifacts(run_id, parent or None)
        for artifact in artifacts:
            if artifact.is_dir:
                pending.append(artifact.path)
            else:
                paths.append(artifact.path)
    return sorted(paths)


def read_tracking_overview() -> dict[str, Any]:
    """Read actual experiment, run, and registry metadata without loading models."""
    tracking_uri = resolve_tracking_uri(PROJECT_ROOT)
    if (
        not os.environ.get("MLFLOW_TRACKING_URI")
        and not (PROJECT_ROOT / "mlflow.db").is_file()
    ):
        raise TrackingUnavailableError(
            "The local MLflow database was not found. Configure "
            "MLFLOW_TRACKING_URI or start the project's tracking store."
        )

    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
        runs: list[dict[str, Any]] = []
        if experiment is not None:
            for run in client.search_runs(
                [experiment.experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=100,
            ):
                runs.append(
                    {
                        "run_id": run.info.run_id,
                        "run_name": run.info.run_name,
                        "status": run.info.status,
                        "start_time": run.info.start_time,
                        "end_time": run.info.end_time,
                        "candidate": run.data.tags.get("candidate", "unknown"),
                        "comparison_id": run.data.tags.get("comparison_id", ""),
                        "metrics": dict(run.data.metrics),
                        "parameters": dict(run.data.params),
                        "artifacts": _list_run_artifacts(client, run.info.run_id),
                    }
                )

        registered_models = client.search_registered_models()
        model_exists = any(
            model.name == REGISTERED_MODEL_NAME for model in registered_models
        )
        versions = []
        if model_exists:
            versions = [
                {
                    "version": version.version,
                    "status": version.status,
                    "run_id": version.run_id,
                    "source": version.source,
                    "tags": dict(version.tags),
                    "creation_timestamp": version.creation_timestamp,
                }
                for version in client.search_model_versions(
                    f"name = '{REGISTERED_MODEL_NAME}'"
                )
            ]
            versions.sort(key=lambda item: int(item["version"]))
    except (MlflowException, SQLAlchemyError, OSError) as exc:
        raise TrackingUnavailableError(
            "MLflow tracking metadata could not be read."
        ) from exc

    return {
        "tracking_uri": tracking_uri,
        "experiment": (
            None
            if experiment is None
            else {
                "name": experiment.name,
                "experiment_id": experiment.experiment_id,
                "lifecycle_stage": experiment.lifecycle_stage,
            }
        ),
        "runs": runs,
        "registered_model": (
            {
                "name": REGISTERED_MODEL_NAME,
                "versions": versions,
            }
            if model_exists
            else None
        ),
    }
