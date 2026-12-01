"""Hydraulic MLflow registry inventory, evaluation, and guarded aliases."""

from __future__ import annotations

import getpass
import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sqlalchemy.exc import SQLAlchemyError

from .audit import (
    AuditChainError,
    append_governance_event,
    canonical_event_hash,
)
from .config import ACTIVE_COMPARISON_ID, ACTIVE_MODEL_FAMILY
from .data import (
    ARCHIVE_SHA256,
    DATASET_DOI,
    FEATURE_STATISTICS,
    PHYSICAL_SENSOR_NAMES,
    feature_name,
)
from .mlflow_tracking import REGISTERED_MODEL_NAME, resolve_tracking_uri

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHAMPION_ALIAS = "champion"
SUPPORTED_TEST_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
)
SUPPORTED_TEST_EVALUATIONS = {
    "threshold_0_5",
    "validation_tuned_threshold",
}
AUDIT_FILENAME = "model_registry_audit.sqlite3"

FEATURE_NAMES = tuple(
    feature_name(sensor, statistic)
    for sensor in PHYSICAL_SENSOR_NAMES
    for statistic in FEATURE_STATISTICS
)


class ModelRegistryError(RuntimeError):
    """Raised when registry data or a requested version operation is invalid."""


@dataclass(frozen=True)
class RegistryVersion:
    """Actual registry version metadata and artifact availability."""

    version: str
    model_family: str
    run_id: str
    creation_timestamp: str
    registry_status: str
    lifecycle_status: str
    artifact_source: str
    artifact_available: bool
    artifact_status: str
    comparison_id: str
    artifact_sha256: str


@dataclass(frozen=True)
class RegistrySnapshot:
    """Registry inventory and alias state from one MLflow read."""

    model_name: str
    tracking_uri: str
    champion_version: str | None
    latest_registered_version: str | None
    versions: tuple[RegistryVersion, ...]


@dataclass(frozen=True)
class VersionEvaluation:
    """A saved candidate evaluation on a documented test partition."""

    version: str
    model_family: str
    run_id: str
    comparison_id: str
    archive_sha256: str
    test_cycle_range: tuple[int, int]
    test_sample_count: int
    test_class_counts: tuple[int, int]
    threshold_name: str
    threshold: float
    metrics: dict[str, float | None]
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class VersionComparison:
    """Comparable registry versions evaluated on one exact test partition."""

    threshold_name: str
    test_cycle_range: tuple[int, int]
    test_sample_count: int
    test_class_counts: tuple[int, int]
    evaluations: tuple[VersionEvaluation, ...]


@dataclass(frozen=True)
class PromotionValidation:
    """Compatibility and artifact checks required before promotion."""

    version: str
    valid: bool
    checks: tuple[str, ...]
    artifact_sha256: str
    model_family: str
    run_id: str


def _validate_version_number(version_number: str) -> str:
    value = str(version_number)
    if not value.isdecimal() or int(value) < 1:
        raise ModelRegistryError("Model version must be a positive integer.")
    return str(int(value))


def _client(project_root: Path, tracking_uri: str | None = None) -> MlflowClient:
    return MlflowClient(
        tracking_uri=resolve_tracking_uri(project_root, tracking_uri)
    )


def _utc_timestamp(milliseconds: int | None) -> str:
    if milliseconds is None:
        return "Not recorded"
    return datetime.fromtimestamp(milliseconds / 1000, tz=UTC).isoformat()


def _version_tag(version: Any, key: str) -> str:
    tags = getattr(version, "tags", {}) or {}
    value = tags.get(key)
    return "" if value is None else str(value)


def _artifact_paths(client: MlflowClient, run_id: str, root: str) -> set[str]:
    try:
        return {item.path for item in client.list_artifacts(run_id, root)}
    except (MlflowException, OSError, SQLAlchemyError) as exc:
        raise ModelRegistryError(
            f"Artifacts beneath {root!r} could not be inspected for run {run_id}."
        ) from exc


def _family_from_version(version: Any) -> str:
    family = _version_tag(version, "model_family")
    if not family:
        raise ModelRegistryError(
            f"Registry version {version.version} has no model_family tag."
        )
    return family


def _lifecycle_status(version: Any, aliases: dict[str, str]) -> str:
    version_number = str(version.version)
    if aliases.get(CHAMPION_ALIAS) == version_number:
        return "Promoted (champion alias)"
    stage = str(getattr(version, "current_stage", "") or "").strip()
    if stage and stage.lower() not in {"none", "n/a"}:
        return stage
    explicit = _version_tag(version, "lifecycle_status")
    return explicit or "Registered"


def read_model_registry(
    *,
    project_root: Path = PROJECT_ROOT,
    tracking_uri: str | None = None,
) -> RegistrySnapshot:
    """Read registry versions and verify their referenced artifact paths exist."""
    root = Path(project_root)
    uri = resolve_tracking_uri(root, tracking_uri)
    try:
        client = _client(root, uri)
        registered_models = client.search_registered_models()
        registered_model = next(
            (item for item in registered_models if item.name == REGISTERED_MODEL_NAME),
            None,
        )
        if registered_model is None:
            return RegistrySnapshot(
                model_name=REGISTERED_MODEL_NAME,
                tracking_uri=uri,
                champion_version=None,
                latest_registered_version=None,
                versions=(),
            )
        aliases = {
            str(name): str(version)
            for name, version in (getattr(registered_model, "aliases", {}) or {}).items()
        }
        registry_versions = client.search_model_versions(
            f"name = '{REGISTERED_MODEL_NAME}'"
        )
        versions = []
        for version in registry_versions:
            family = _family_from_version(version)
            run_id = str(version.run_id or "")
            model_paths = _artifact_paths(client, run_id, "model")
            comparison_paths = _artifact_paths(client, run_id, "comparison")
            expected_model = f"model/{family}.joblib"
            has_joblib = expected_model in model_paths
            has_descriptor = "model/MLmodel" in model_paths
            has_evaluation = "comparison/comparison.json" in comparison_paths
            artifact_available = has_joblib and has_descriptor
            missing = []
            if not has_joblib:
                missing.append(expected_model)
            if not has_descriptor:
                missing.append("model/MLmodel")
            if not has_evaluation:
                missing.append("comparison/comparison.json")
            artifact_status = (
                "Model and evaluation artifacts available"
                if not missing
                else f"Missing: {', '.join(missing)}"
            )
            versions.append(
                RegistryVersion(
                    version=str(version.version),
                    model_family=family,
                    run_id=run_id,
                    creation_timestamp=_utc_timestamp(
                        getattr(version, "creation_timestamp", None)
                    ),
                    registry_status=str(getattr(version, "status", "UNKNOWN")),
                    lifecycle_status=_lifecycle_status(version, aliases),
                    artifact_source=str(getattr(version, "source", "") or ""),
                    artifact_available=artifact_available,
                    artifact_status=artifact_status,
                    comparison_id=_version_tag(version, "comparison_id"),
                    artifact_sha256=_version_tag(version, "model_artifact_sha256"),
                )
            )
    except (MlflowException, SQLAlchemyError, OSError) as exc:
        raise ModelRegistryError("MLflow model registry could not be read.") from exc

    versions.sort(key=lambda item: int(item.version))
    latest = versions[-1].version if versions else None
    return RegistrySnapshot(
        model_name=REGISTERED_MODEL_NAME,
        tracking_uri=uri,
        champion_version=aliases.get(CHAMPION_ALIAS),
        latest_registered_version=latest,
        versions=tuple(versions),
    )


def _read_artifact_json(client: MlflowClient, run_id: str, artifact_path: str) -> dict:
    try:
        local_path = Path(client.download_artifacts(run_id, artifact_path))
        value = json.loads(local_path.read_text(encoding="utf-8"))
    except (MlflowException, OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(
            f"Could not read MLflow artifact {artifact_path!r} for run {run_id}."
        ) from exc
    if not isinstance(value, dict):
        raise ModelRegistryError(
            f"MLflow artifact {artifact_path!r} must contain a JSON object."
        )
    return value


def _test_evaluation(
    client: MlflowClient,
    version: Any,
    threshold_name: str,
) -> VersionEvaluation:
    if threshold_name not in SUPPORTED_TEST_EVALUATIONS:
        raise ValueError(
            f"threshold_name must be one of {sorted(SUPPORTED_TEST_EVALUATIONS)}."
        )
    family = _family_from_version(version)
    run_id = str(version.run_id or "")
    comparison = _read_artifact_json(
        client,
        run_id,
        "comparison/comparison.json",
    )
    comparison_id = str(comparison.get("comparison_id", ""))
    if comparison_id != _version_tag(version, "comparison_id"):
        raise ModelRegistryError(
            f"Registry version {version.version} comparison ID does not match "
            "its saved comparison artifact."
        )
    if comparison.get("archive_sha256") != ARCHIVE_SHA256:
        raise ModelRegistryError(
            f"Registry version {version.version} uses an unexpected dataset archive."
        )
    if comparison.get("dataset_doi") != DATASET_DOI:
        raise ModelRegistryError(
            f"Registry version {version.version} uses unexpected dataset metadata."
        )
    if comparison.get("test_used_for_selection") is not False:
        raise ModelRegistryError(
            f"Registry version {version.version} test data is not documented as held out."
        )
    if (
        comparison.get("feature_count") != len(FEATURE_NAMES)
        or comparison.get("model_input_features") != list(FEATURE_NAMES)
    ):
        raise ModelRegistryError(
            f"Registry version {version.version} saved feature schema does not "
            "match the FastAPI feature contract."
        )
    run = client.get_run(run_id)
    run_family = run.data.tags.get("candidate")
    if run_family != family or run.data.tags.get("comparison_id") != comparison_id:
        raise ModelRegistryError(
            f"Registry version {version.version} metadata does not match its run."
        )
    candidate = comparison.get("candidate_results", {}).get(family, {})
    test_results = candidate.get("test", {})
    evaluation = test_results.get(threshold_name)
    if not isinstance(evaluation, dict):
        raise ModelRegistryError(
            f"Saved test evaluation {threshold_name!r} is missing for version "
            f"{version.version}."
        )
    test_metadata = comparison.get("class_distributions", {}).get("test", {})
    cycle_range = test_metadata.get("cycle_id_range")
    class_counts = test_metadata.get("binary_class_counts")
    sample_count = test_metadata.get("sample_count")
    if (
        not isinstance(cycle_range, list)
        or len(cycle_range) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in cycle_range
        )
        or cycle_range[0] < 1
        or cycle_range[1] < cycle_range[0]
        or not isinstance(class_counts, dict)
        or isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count < 1
    ):
        raise ModelRegistryError(
            f"Registry version {version.version} has incomplete test provenance."
        )
    expected_counts = {
        "0": class_counts.get("0"),
        "1": class_counts.get("1"),
    }
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in expected_counts.values()
        )
        or sum(expected_counts.values()) != sample_count
        or evaluation.get("cycle_count") != sample_count
        or evaluation.get("class_counts") != expected_counts
    ):
        raise ModelRegistryError(
            f"Registry version {version.version} metric counts do not match "
            "its documented test partition."
        )
    metrics = {}
    for metric in SUPPORTED_TEST_METRICS:
        value = evaluation.get(metric)
        if value is None:
            metrics[metric] = None
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ModelRegistryError(
                f"Registry version {version.version} has invalid {metric}."
            )
        metrics[metric] = float(value)
    matrix = evaluation.get("confusion_matrix")
    if (
        not isinstance(matrix, list)
        or len(matrix) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
    ):
        raise ModelRegistryError(
            f"Registry version {version.version} has no valid confusion matrix."
        )
    threshold = evaluation.get("decision_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
    ):
        raise ModelRegistryError(
            f"Registry version {version.version} has no valid decision threshold."
        )
    return VersionEvaluation(
        version=str(version.version),
        model_family=family,
        run_id=run_id,
        comparison_id=comparison_id,
        archive_sha256=str(comparison["archive_sha256"]),
        test_cycle_range=(int(cycle_range[0]), int(cycle_range[1])),
        test_sample_count=sample_count,
        test_class_counts=(int(class_counts["0"]), int(class_counts["1"])),
        threshold_name=threshold_name,
        threshold=float(threshold),
        metrics=metrics,
        confusion_matrix=tuple(
            tuple(int(cell) for cell in row) for row in matrix
        ),
    )


def compare_registry_versions(
    version_numbers: list[str] | tuple[str, ...],
    *,
    threshold_name: str = "threshold_0_5",
    project_root: Path = PROJECT_ROOT,
    tracking_uri: str | None = None,
) -> VersionComparison:
    """Compare saved evaluations only when split, labels and threshold align."""
    normalized_versions = [
        _validate_version_number(number) for number in version_numbers
    ]
    if len(set(normalized_versions)) < 2:
        raise ValueError("Select at least two distinct model versions to compare.")
    try:
        client = _client(Path(project_root), tracking_uri)
        versions = [
            client.get_model_version(REGISTERED_MODEL_NAME, str(number))
            for number in normalized_versions
        ]
        evaluations = tuple(
            _test_evaluation(client, version, threshold_name) for version in versions
        )
    except (MlflowException, SQLAlchemyError, OSError) as exc:
        raise ModelRegistryError("Selected MLflow versions could not be compared.") from exc
    reference = evaluations[0]
    for evaluation in evaluations[1:]:
        if (
            evaluation.archive_sha256 != reference.archive_sha256
            or evaluation.test_cycle_range != reference.test_cycle_range
            or evaluation.test_sample_count != reference.test_sample_count
            or evaluation.test_class_counts != reference.test_class_counts
            or evaluation.threshold_name != reference.threshold_name
            or not math.isclose(
                evaluation.threshold,
                reference.threshold,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ModelRegistryError(
                "Selected versions do not share the same held-out test partition "
                "and decision threshold."
            )
    return VersionComparison(
        threshold_name=threshold_name,
        test_cycle_range=reference.test_cycle_range,
        test_sample_count=reference.test_sample_count,
        test_class_counts=reference.test_class_counts,
        evaluations=evaluations,
    )


def _version_artifact(
    client: MlflowClient,
    version: Any,
    family: str,
) -> Path:
    run_id = str(version.run_id or "")
    artifact_path = f"model/{family}.joblib"
    try:
        model_path = Path(client.download_artifacts(run_id, artifact_path))
    except (MlflowException, OSError) as exc:
        raise ModelRegistryError(
            f"Model artifact {artifact_path!r} is unavailable for version "
            f"{version.version}."
        ) from exc
    if not model_path.is_file():
        raise ModelRegistryError(
            f"Model artifact {artifact_path!r} is missing for version {version.version}."
        )
    return model_path


def validate_version_for_promotion(
    version_number: str,
    *,
    project_root: Path = PROJECT_ROOT,
    tracking_uri: str | None = None,
) -> PromotionValidation:
    """Validate readiness, artifact digest, and the exact FastAPI schema."""
    version_number = _validate_version_number(version_number)
    try:
        client = _client(Path(project_root), tracking_uri)
        version = client.get_model_version(REGISTERED_MODEL_NAME, str(version_number))
        if str(version.status).upper() != "READY":
            raise ModelRegistryError(
                f"Version {version_number} is not READY: {version.status}."
            )
        family = _family_from_version(version)
        run = client.get_run(str(version.run_id))
        if str(run.info.status).upper() != "FINISHED":
            raise ModelRegistryError(
                f"Version {version_number} run is not FINISHED: {run.info.status}."
            )
        run_family = run.data.tags.get("candidate")
        if run_family != family:
            raise ModelRegistryError(
                f"Version {version_number} model family does not match its run."
            )
        if (
            run.data.tags.get("comparison_id")
            != _version_tag(version, "comparison_id")
        ):
            raise ModelRegistryError(
                f"Version {version_number} comparison ID does not match its run."
            )
        if str(version.source) != f"runs:/{version.run_id}/model":
            raise ModelRegistryError(
                f"Version {version_number} registry source is not the expected "
                "run model artifact."
            )
        model_paths = _artifact_paths(client, str(version.run_id), "model")
        if "model/MLmodel" not in model_paths:
            raise ModelRegistryError(
                f"Version {version_number} is missing model/MLmodel."
            )
        model_path = _version_artifact(client, version, family)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        expected_digest = _version_tag(version, "model_artifact_sha256")
        if not expected_digest or digest != expected_digest:
            raise ModelRegistryError(
                f"Version {version_number} artifact SHA-256 does not match "
                "the registry metadata."
            )
        if run.data.tags.get("model_artifact_sha256") != expected_digest:
            raise ModelRegistryError(
                f"Version {version_number} artifact digest does not match its run."
            )
        comparison = _read_artifact_json(
            client,
            str(version.run_id),
            "comparison/comparison.json",
        )
        if (
            comparison.get("feature_count") != len(FEATURE_NAMES)
            or comparison.get("model_input_features") != list(FEATURE_NAMES)
            or comparison.get("archive_sha256") != ARCHIVE_SHA256
        ):
            raise ModelRegistryError(
                f"Version {version_number} saved model metadata is incompatible "
                "with the FastAPI feature/data contract."
            )
        _test_evaluation(client, version, "threshold_0_5")
    except (MlflowException, SQLAlchemyError, OSError) as exc:
        raise ModelRegistryError(
            f"Version {version_number} could not be validated for promotion."
        ) from exc

    return PromotionValidation(
        version=str(version.version),
        valid=True,
        checks=(
            "MLflow registry status is READY and source run is FINISHED",
            "Model artifact and MLmodel descriptor exist",
            "Artifact SHA-256 matches registered metadata",
            "Saved comparison confirms the exact ordered 112-feature FastAPI schema",
            "Saved held-out evaluation includes probability-based metrics",
            "Held-out test evaluation and provenance are available",
        ),
        artifact_sha256=digest,
        model_family=family,
        run_id=str(version.run_id),
    )


def _audit_path(project_root: Path) -> Path:
    return model_registry_audit_path(project_root)


def model_registry_audit_path(project_root: Path = PROJECT_ROOT) -> Path:
    """Return the shared local registry and governance audit database path."""
    return Path(project_root) / "reports" / "hydraulic" / AUDIT_FILENAME


def _canonical_event_hash(event: dict[str, Any]) -> str:
    return canonical_event_hash(event)


def _connect_audit(path: Path) -> sqlite3.Connection:
    connection = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=15)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS registry_actions (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                model_name TEXT NOT NULL,
                version TEXT NOT NULL,
                prior_champion_version TEXT,
                champion_version TEXT NOT NULL,
                run_id TEXT NOT NULL,
                artifact_sha256 TEXT NOT NULL,
                previous_event_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL
            )
            """
        )
        return connection
    except (OSError, sqlite3.Error) as exc:
        if connection is not None:
            connection.close()
        raise ModelRegistryError("Registry audit history is not writable.") from exc


def _verify_audit_rows(rows: list[tuple]) -> list[dict[str, Any]]:
    previous_hash = ""
    events = []
    for row in rows:
        (
            sequence,
            timestamp,
            actor,
            action,
            model_name,
            version,
            prior_champion,
            champion,
            run_id,
            digest,
            stored_previous_hash,
            stored_event_hash,
        ) = row
        event = {
            "sequence": sequence,
            "timestamp_utc": timestamp,
            "actor": actor,
            "action": action,
            "model_name": model_name,
            "version": version,
            "prior_champion_version": prior_champion,
            "champion_version": champion,
            "run_id": run_id,
            "artifact_sha256": digest,
            "previous_event_hash": stored_previous_hash,
        }
        if (
            stored_previous_hash != previous_hash
            or _canonical_event_hash(event) != stored_event_hash
        ):
            raise ModelRegistryError(
                "Registry audit history failed its hash-chain integrity check."
            )
        previous_hash = stored_event_hash
        event["event_hash"] = stored_event_hash
        events.append(event)
    return events


def read_registry_audit_history(
    *,
    project_root: Path = PROJECT_ROOT,
) -> list[dict[str, Any]]:
    """Read and verify promotion/rollback events, if the audit table exists."""
    path = _audit_path(Path(project_root))
    if not path.exists():
        return []
    connection = None
    try:
        connection = sqlite3.connect(path, timeout=15)
        registry_actions_exists = connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = 'registry_actions'
            """
        ).fetchone()
        if registry_actions_exists is None:
            return []
        rows = connection.execute(
            """
            SELECT sequence, timestamp_utc, actor, action, model_name, version,
                   prior_champion_version, champion_version, run_id,
                   artifact_sha256, previous_event_hash, event_hash
            FROM registry_actions
            ORDER BY sequence
            """
        ).fetchall()
    except sqlite3.Error as exc:
        raise ModelRegistryError("Registry audit history could not be read.") from exc
    finally:
        if connection is not None:
            connection.close()
    return _verify_audit_rows(rows)


def _insert_audit_event(
    connection: sqlite3.Connection,
    *,
    actor: str,
    action: str,
    version: Any,
    prior_champion: str | None,
    champion: str,
    artifact_sha256: str,
) -> None:
    rows = connection.execute(
        """
        SELECT sequence, timestamp_utc, actor, action, model_name, version,
               prior_champion_version, champion_version, run_id,
               artifact_sha256, previous_event_hash, event_hash
        FROM registry_actions
        ORDER BY sequence
        """
    ).fetchall()
    verified = _verify_audit_rows(rows)
    previous_hash = verified[-1]["event_hash"] if verified else ""
    event = {
        "sequence": (verified[-1]["sequence"] + 1) if verified else 1,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "actor": actor,
        "action": action,
        "model_name": REGISTERED_MODEL_NAME,
        "version": str(version.version),
        "prior_champion_version": prior_champion,
        "champion_version": champion,
        "run_id": str(version.run_id),
        "artifact_sha256": artifact_sha256,
        "previous_event_hash": previous_hash,
    }
    event_hash = _canonical_event_hash(event)
    connection.execute(
        """
        INSERT INTO registry_actions (
            sequence, timestamp_utc, actor, action, model_name, version,
            prior_champion_version, champion_version, run_id,
            artifact_sha256, previous_event_hash, event_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event["sequence"],
            event["timestamp_utc"],
            event["actor"],
            event["action"],
            event["model_name"],
            event["version"],
            event["prior_champion_version"],
            event["champion_version"],
            event["run_id"],
            event["artifact_sha256"],
            event["previous_event_hash"],
            event_hash,
        ),
    )
    try:
        append_governance_event(
            connection,
            actor=actor,
            action=action,
            model_name=REGISTERED_MODEL_NAME,
            version=str(version.version),
            reason=f"MLflow champion alias {action} completed.",
            comments=(
                f"Run ID: {version.run_id}; previous champion: "
                f"{prior_champion or 'None'}; new champion: {champion}."
            ),
            source_registry_sequence=event["sequence"],
        )
    except AuditChainError as exc:
        raise ModelRegistryError(
            "Governance audit history could not be extended."
        ) from exc


def _promote_or_rollback(
    version_number: str,
    *,
    confirmation: str,
    action: str,
    actor: str | None,
    project_root: Path,
    tracking_uri: str | None,
) -> dict[str, str | None]:
    version_number = _validate_version_number(version_number)
    confirmation_verb = "PROMOTE" if action == "promotion" else "ROLLBACK"
    expected_confirmation = f"{confirmation_verb} {version_number}"
    if confirmation.strip() != expected_confirmation:
        raise ModelRegistryError(
            f"Confirmation must exactly match {expected_confirmation!r}."
        )
    validation = validate_version_for_promotion(
        version_number,
        project_root=project_root,
        tracking_uri=tracking_uri,
    )
    try:
        client = _client(Path(project_root), tracking_uri)
        version = client.get_model_version(
            REGISTERED_MODEL_NAME,
            str(version_number),
        )
    except (MlflowException, SQLAlchemyError) as exc:
        raise ModelRegistryError(
            f"Version {version_number} could not be read from MLflow."
        ) from exc
    audit_actor = actor or getpass.getuser() or "unknown"
    path = _audit_path(Path(project_root))
    connection = _connect_audit(path)
    alias_changed = False
    previous_champion: str | None = None
    try:
        connection.execute("BEGIN IMMEDIATE")
        rows = connection.execute(
            """
            SELECT sequence, timestamp_utc, actor, action, model_name, version,
                   prior_champion_version, champion_version, run_id,
                   artifact_sha256, previous_event_hash, event_hash
            FROM registry_actions
            ORDER BY sequence
            """
        ).fetchall()
        _verify_audit_rows(rows)
        try:
            current = client.get_model_version_by_alias(
                REGISTERED_MODEL_NAME,
                CHAMPION_ALIAS,
            )
            previous_champion = str(current.version)
        except MlflowException:
            previous_champion = None
        if previous_champion == str(version_number):
            raise ModelRegistryError(
                f"Version {version_number} is already the champion."
            )
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            CHAMPION_ALIAS,
            str(version_number),
        )
        alias_changed = True
        _insert_audit_event(
            connection,
            actor=audit_actor,
            action=action,
            version=version,
            prior_champion=previous_champion,
            champion=str(version_number),
            artifact_sha256=validation.artifact_sha256,
        )
        connection.commit()
    except (
        MlflowException,
        SQLAlchemyError,
        ModelRegistryError,
        sqlite3.Error,
    ) as exc:
        if alias_changed:
            try:
                if previous_champion is None:
                    client.delete_registered_model_alias(
                        REGISTERED_MODEL_NAME,
                        CHAMPION_ALIAS,
                    )
                else:
                    client.set_registered_model_alias(
                        REGISTERED_MODEL_NAME,
                        CHAMPION_ALIAS,
                        previous_champion,
                    )
            except (MlflowException, SQLAlchemyError) as rollback_exc:
                raise ModelRegistryError(
                    "Registry action or audit failed, and automatic alias "
                    "restoration also failed. Inspect MLflow alias state."
                ) from rollback_exc
        connection.rollback()
        if isinstance(exc, ModelRegistryError):
            raise
        if isinstance(exc, sqlite3.Error):
            raise ModelRegistryError(
                "Registry action could not be committed to the audit history."
            ) from exc
        raise ModelRegistryError("MLflow champion alias could not be changed.") from exc
    finally:
        connection.close()
    return {
        "action": action,
        "version": str(version_number),
        "previous_champion_version": previous_champion,
        "champion_version": str(version_number),
        "run_id": validation.run_id,
    }


def promote_model_version(
    version_number: str,
    *,
    confirmation: str,
    actor: str | None = None,
    project_root: Path = PROJECT_ROOT,
    tracking_uri: str | None = None,
) -> dict[str, str | None]:
    """Set the MLflow champion alias after exact confirmation and validation."""
    return _promote_or_rollback(
        str(version_number),
        confirmation=confirmation,
        action="promotion",
        actor=actor,
        project_root=Path(project_root),
        tracking_uri=tracking_uri,
    )


def rollback_model_version(
    version_number: str,
    *,
    confirmation: str,
    actor: str | None = None,
    project_root: Path = PROJECT_ROOT,
    tracking_uri: str | None = None,
) -> dict[str, str | None]:
    """Move the champion alias to a prior version after explicit confirmation."""
    return _promote_or_rollback(
        str(version_number),
        confirmation=confirmation,
        action="rollback",
        actor=actor,
        project_root=Path(project_root),
        tracking_uri=tracking_uri,
    )


def configured_api_artifact(
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, str | None]:
    """Describe the repository's configured FastAPI default artifact, not a live process."""
    root = Path(project_root)
    path = (
        root
        / "models"
        / "hydraulic"
        / "comparisons"
        / ACTIVE_COMPARISON_ID
        / f"{ACTIVE_MODEL_FAMILY}.joblib"
    )
    digest = None
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "comparison_id": ACTIVE_COMPARISON_ID,
        "model_family": ACTIVE_MODEL_FAMILY,
        "path": str(path),
        "artifact_sha256": digest,
        "version": None,
        "status": "configured default; runtime deployment not verified",
    }


def api_default_registry_version(
    snapshot: RegistrySnapshot,
    api_artifact: dict[str, str | None],
) -> str | None:
    """Match the configured API file to registry metadata by artifact digest."""
    digest = api_artifact.get("artifact_sha256")
    if not digest:
        return None
    matches = [
        version.version
        for version in snapshot.versions
        if version.artifact_sha256 == digest
        and version.model_family == api_artifact.get("model_family")
        and version.comparison_id == api_artifact.get("comparison_id")
    ]
    return matches[0] if len(matches) == 1 else None
