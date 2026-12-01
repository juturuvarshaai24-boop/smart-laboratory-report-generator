"""Local model approval and deployment-authorization workflow."""

from __future__ import annotations

import getpass
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audit import (
    AuditChainError,
    append_governance_event,
    ensure_event_table,
    read_audit_events,
)
from .model_registry import (
    PROJECT_ROOT,
    REGISTERED_MODEL_NAME,
    ModelRegistryError,
    model_registry_audit_path,
    read_model_registry,
)

MAX_REASON_LENGTH = 1000
MAX_COMMENTS_LENGTH = 2000
MAX_ACTOR_LENGTH = 128


class GovernanceError(RuntimeError):
    """Raised when a governance action or its audit state is invalid."""


@dataclass(frozen=True)
class ApprovalRequest:
    request_id: str
    model_name: str
    version: str
    requester: str
    requested_at_utc: str
    reason: str
    status: str
    reviewer: str | None
    reviewed_at_utc: str | None
    comments: str | None


@dataclass(frozen=True)
class GovernanceSnapshot:
    approval_requests: tuple[ApprovalRequest, ...]
    events: tuple[dict[str, Any], ...]
    audit_verified: bool


@dataclass(frozen=True)
class DeploymentAuthorization:
    authorization_id: str
    model_name: str
    version: str
    authorized: bool
    actor: str
    timestamp_utc: str
    approval_request_id: str | None
    reason: str
    comments: str


def current_governance_actor() -> str:
    """Return the local OS account label; this is not authenticated identity."""
    actor = getpass.getuser()
    if not actor:
        raise GovernanceError("The local operating-system account is unavailable.")
    return _validate_actor(actor)


def _validate_actor(actor: str | None) -> str:
    value = getpass.getuser() if actor is None else actor
    if not isinstance(value, str):
        raise GovernanceError("Actor must be text.")
    normalized = value.strip()
    if not normalized or len(normalized) > MAX_ACTOR_LENGTH:
        raise GovernanceError(
            f"Actor must contain 1 to {MAX_ACTOR_LENGTH} characters."
        )
    return normalized


def _validate_model_version(model_name: str, version: str | int) -> tuple[str, str]:
    if not isinstance(model_name, str) or model_name.strip() != REGISTERED_MODEL_NAME:
        raise GovernanceError(f"Model name must be {REGISTERED_MODEL_NAME!r}.")
    if isinstance(version, bool) or not isinstance(version, (str, int)):
        raise GovernanceError("Model version must be a positive integer.")
    raw_version = str(version).strip()
    if (
        not raw_version
        or len(raw_version) > 20
        or not raw_version.isascii()
        or not raw_version.isdecimal()
        or int(raw_version) < 1
    ):
        raise GovernanceError("Model version must be a positive integer.")
    return REGISTERED_MODEL_NAME, str(int(raw_version))


def _validate_text(
    value: str,
    *,
    field: str,
    maximum: int,
    required: bool,
) -> str:
    if not isinstance(value, str):
        raise GovernanceError(f"{field} must be text.")
    normalized = value.strip()
    if required and not normalized:
        raise GovernanceError(f"{field} is required.")
    if len(normalized) > maximum:
        raise GovernanceError(f"{field} must be at most {maximum} characters.")
    return normalized


def _validate_request_id(request_id: str) -> str:
    if not isinstance(request_id, str):
        raise GovernanceError("Approval request ID must be a UUID.")
    try:
        return uuid.UUID(request_id).hex
    except (ValueError, AttributeError) as exc:
        raise GovernanceError("Approval request ID must be a UUID.") from exc


def _connect(path: Path) -> sqlite3.Connection:
    connection = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection
    except (OSError, sqlite3.Error) as exc:
        if connection is not None:
            connection.close()
        raise GovernanceError("The local governance store could not be opened.") from exc


def _ensure_request_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS approval_requests (
            request_id TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            version TEXT NOT NULL,
            requester TEXT NOT NULL,
            requested_at_utc TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected')),
            reviewer TEXT,
            reviewed_at_utc TEXT,
            comments TEXT,
            CHECK (
                (status = 'pending' AND reviewer IS NULL AND reviewed_at_utc IS NULL)
                OR
                (status IN ('approved', 'rejected')
                 AND reviewer IS NOT NULL AND reviewed_at_utc IS NOT NULL)
            )
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS approval_requests_by_version
        ON approval_requests(model_name, version, requested_at_utc)
        """
    )


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone() is not None


def _request_from_row(row: sqlite3.Row) -> ApprovalRequest:
    return ApprovalRequest(
        request_id=row["request_id"],
        model_name=row["model_name"],
        version=row["version"],
        requester=row["requester"],
        requested_at_utc=row["requested_at_utc"],
        reason=row["reason"],
        status=row["status"],
        reviewer=row["reviewer"],
        reviewed_at_utc=row["reviewed_at_utc"],
        comments=row["comments"],
    )


def _verify_requests(
    rows: list[sqlite3.Row],
    events: list[dict[str, Any]],
) -> tuple[ApprovalRequest, ...]:
    request_events: dict[str, dict[str, Any]] = {}
    review_events: dict[str, dict[str, Any]] = {}
    for event in events:
        request_id = event["approval_request_id"]
        if event["action"] == "approval_requested":
            if not request_id or request_id in request_events:
                raise GovernanceError(
                    "Approval history contains an invalid or duplicate request event."
                )
            request_events[request_id] = event
        elif event["action"] in {"approval_granted", "approval_rejected"}:
            if not request_id or request_id in review_events:
                raise GovernanceError(
                    "Approval history contains an invalid or duplicate review event."
                )
            review_events[request_id] = event

    requests = {row["request_id"]: row for row in rows}
    if set(requests) != set(request_events) or not set(review_events).issubset(
        request_events
    ):
        raise GovernanceError(
            "Approval records do not match the verified governance event history."
        )

    verified_requests = []
    for request_id, row in requests.items():
        requested = request_events[request_id]
        reviewed = review_events.get(request_id)
        if reviewed and (
            reviewed["sequence"] <= requested["sequence"]
            or reviewed["model_name"] != requested["model_name"]
            or reviewed["version"] != requested["version"]
            or reviewed["actor"].casefold() == requested["actor"].casefold()
        ):
            raise GovernanceError(
                "Approval review event is inconsistent with its request."
            )
        status = (
            "pending"
            if reviewed is None
            else (
                "approved"
                if reviewed["action"] == "approval_granted"
                else "rejected"
            )
        )
        expected = {
            "model_name": requested["model_name"],
            "version": requested["version"],
            "requester": requested["actor"],
            "requested_at_utc": requested["timestamp_utc"],
            "reason": requested["reason"],
            "status": status,
            "reviewer": reviewed["actor"] if reviewed else None,
            "reviewed_at_utc": reviewed["timestamp_utc"] if reviewed else None,
            "comments": reviewed["comments"] if reviewed else None,
        }
        if any(row[key] != value for key, value in expected.items()):
            raise GovernanceError(
                "Approval request state does not match its verified event history."
            )
        verified_requests.append(_request_from_row(row))
    return tuple(
        sorted(
            verified_requests,
            key=lambda item: (item.requested_at_utc, item.request_id),
            reverse=True,
        )
    )


def _snapshot_from_connection(connection: sqlite3.Connection) -> GovernanceSnapshot:
    requests_exists = _table_exists(connection, "approval_requests")
    events_exist = _table_exists(connection, "governance_events")
    if requests_exists and not events_exist:
        raise GovernanceError(
            "Approval records exist without their required governance event chain."
        )
    try:
        events = read_audit_events(connection)
    except AuditChainError as exc:
        raise GovernanceError(str(exc)) from exc
    if not requests_exists:
        if any(
            event["action"].startswith("approval_")
            for event in events
        ):
            raise GovernanceError(
                "Approval events exist without the approval request table."
            )
        requests: tuple[ApprovalRequest, ...] = ()
    else:
        rows = connection.execute(
            """
            SELECT request_id, model_name, version, requester, requested_at_utc,
                   reason, status, reviewer, reviewed_at_utc, comments
            FROM approval_requests
            """
        ).fetchall()
        requests = _verify_requests(rows, events)
    return GovernanceSnapshot(
        approval_requests=requests,
        events=tuple(events),
        audit_verified=True,
    )


def _registered_version(
    model_name: str,
    version: str,
    project_root: Path,
) -> Any:
    try:
        registry = read_model_registry(project_root=project_root)
    except ModelRegistryError as exc:
        raise GovernanceError("The MLflow model registry could not be read.") from exc
    if registry.model_name != model_name:
        raise GovernanceError(f"Model name must be {registry.model_name!r}.")
    selected = next(
        (item for item in registry.versions if item.version == version),
        None,
    )
    if selected is None:
        raise GovernanceError(
            f"Model version {version} is not present in the configured registry."
        )
    return selected


def _begin_write(connection: sqlite3.Connection) -> None:
    connection.execute("BEGIN IMMEDIATE")
    _ensure_request_table(connection)
    ensure_event_table(connection)
    _snapshot_from_connection(connection)


def request_model_approval(
    model_name: str,
    version: str | int,
    reason: str,
    *,
    actor: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> ApprovalRequest:
    """Persist a pending approval request for an existing registered version."""
    model_name, version_number = _validate_model_version(model_name, version)
    requester = _validate_actor(actor)
    reason = _validate_text(
        reason,
        field="Reason",
        maximum=MAX_REASON_LENGTH,
        required=True,
    )
    _registered_version(model_name, version_number, Path(project_root))
    path = model_registry_audit_path(Path(project_root))
    connection = _connect(path)
    try:
        _begin_write(connection)
        duplicate = connection.execute(
            """
            SELECT 1 FROM approval_requests
            WHERE model_name = ? AND version = ?
              AND status IN ('pending', 'approved')
            LIMIT 1
            """,
            (model_name, version_number),
        ).fetchone()
        if duplicate:
            raise GovernanceError(
                "A pending or approved request already exists for this model version."
            )
        request_id = uuid.uuid4().hex
        event = append_governance_event(
            connection,
            actor=requester,
            action="approval_requested",
            model_name=model_name,
            version=version_number,
            reason=reason,
            approval_request_id=request_id,
        )
        connection.execute(
            """
            INSERT INTO approval_requests (
                request_id, model_name, version, requester, requested_at_utc,
                reason, status, reviewer, reviewed_at_utc, comments
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL)
            """,
            (
                request_id,
                model_name,
                version_number,
                requester,
                event["timestamp_utc"],
                reason,
            ),
        )
        request = _request_from_row(
            connection.execute(
                "SELECT * FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        )
        connection.commit()
        return request
    except (sqlite3.Error, AuditChainError, GovernanceError) as exc:
        connection.rollback()
        if isinstance(exc, GovernanceError):
            raise
        raise GovernanceError("Approval request could not be recorded.") from exc
    finally:
        connection.close()


def review_model_approval(
    request_id: str,
    decision: str,
    comments: str = "",
    *,
    actor: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> ApprovalRequest:
    """Approve or reject one pending request without allowing self-review."""
    request_id = _validate_request_id(request_id)
    if not isinstance(decision, str) or decision.strip().lower() not in {
        "approved",
        "rejected",
    }:
        raise GovernanceError("Decision must be 'approved' or 'rejected'.")
    decision = decision.strip().lower()
    reviewer = _validate_actor(actor)
    comments = _validate_text(
        comments,
        field="Review comments",
        maximum=MAX_COMMENTS_LENGTH,
        required=False,
    )
    connection = _connect(model_registry_audit_path(Path(project_root)))
    try:
        _begin_write(connection)
        row = connection.execute(
            "SELECT * FROM approval_requests WHERE request_id = ?",
            (request_id,),
        ).fetchone()
        if row is None:
            raise GovernanceError("Approval request was not found.")
        if row["status"] != "pending":
            raise GovernanceError(
                f"Only pending requests can be reviewed; current state is "
                f"{row['status']}."
            )
        if row["requester"].casefold() == reviewer.casefold():
            raise GovernanceError("Requesters cannot approve or reject their own request.")
        action = "approval_granted" if decision == "approved" else "approval_rejected"
        event = append_governance_event(
            connection,
            actor=reviewer,
            action=action,
            model_name=row["model_name"],
            version=row["version"],
            reason=row["reason"],
            comments=comments,
            approval_request_id=request_id,
        )
        updated = connection.execute(
            """
            UPDATE approval_requests
            SET status = ?, reviewer = ?, reviewed_at_utc = ?, comments = ?
            WHERE request_id = ? AND status = 'pending'
            """,
            (decision, reviewer, event["timestamp_utc"], comments, request_id),
        )
        if updated.rowcount != 1:
            raise GovernanceError("Approval request state changed during review.")
        reviewed_request = _request_from_row(
            connection.execute(
                "SELECT * FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        )
        connection.commit()
        return reviewed_request
    except (sqlite3.Error, AuditChainError, GovernanceError) as exc:
        connection.rollback()
        if isinstance(exc, GovernanceError):
            raise
        raise GovernanceError("Approval review could not be recorded.") from exc
    finally:
        connection.close()


def authorize_model_deployment(
    model_name: str,
    version: str | int,
    reason: str,
    *,
    actor: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> DeploymentAuthorization:
    """Record an application-level authorization decision; never deploys."""
    model_name, version_number = _validate_model_version(model_name, version)
    actor_name = _validate_actor(actor)
    reason = _validate_text(
        reason,
        field="Authorization reason",
        maximum=MAX_REASON_LENGTH,
        required=True,
    )
    authorization_id = uuid.uuid4().hex

    registry_item = None
    registry_error = None
    try:
        registry_item = _registered_version(
            model_name,
            version_number,
            Path(project_root),
        )
    except GovernanceError as exc:
        registry_error = str(exc)

    connection = _connect(model_registry_audit_path(Path(project_root)))
    try:
        _begin_write(connection)
        approvals = connection.execute(
            """
            SELECT request_id FROM approval_requests
            WHERE model_name = ? AND version = ? AND status = 'approved'
            ORDER BY reviewed_at_utc DESC, request_id DESC
            LIMIT 1
            """,
            (model_name, version_number),
        ).fetchone()
        comments = ""
        authorized = True
        if registry_error:
            authorized = False
            comments = registry_error
        elif approvals is None:
            authorized = False
            comments = "No approved request exists for this model version."
        elif (
            registry_item is None
            or not registry_item.artifact_available
            or registry_item.registry_status.upper() != "READY"
        ):
            authorized = False
            comments = (
                "The registered model artifact is missing or its registry status "
                "is not READY."
            )
        action = (
            "deployment_authorization_granted"
            if authorized
            else "deployment_authorization_denied"
        )
        if authorized:
            comments = "Authorization recorded; no deployment was performed."
        event = append_governance_event(
            connection,
            actor=actor_name,
            action=action,
            model_name=model_name,
            version=version_number,
            reason=reason,
            comments=comments,
            approval_request_id=approvals["request_id"] if approvals else None,
            authorization_id=authorization_id,
        )
        connection.commit()
        return DeploymentAuthorization(
            authorization_id=authorization_id,
            model_name=model_name,
            version=version_number,
            authorized=authorized,
            actor=actor_name,
            timestamp_utc=event["timestamp_utc"],
            approval_request_id=approvals["request_id"] if approvals else None,
            reason=reason,
            comments=comments,
        )
    except (sqlite3.Error, AuditChainError, GovernanceError) as exc:
        connection.rollback()
        if isinstance(exc, GovernanceError):
            raise
        raise GovernanceError(
            "Deployment authorization decision could not be recorded."
        ) from exc
    finally:
        connection.close()


def read_governance_snapshot(
    *,
    project_root: Path = PROJECT_ROOT,
) -> GovernanceSnapshot:
    """Read approvals and verify their event chain and derived state."""
    path = model_registry_audit_path(Path(project_root))
    if not path.exists():
        return GovernanceSnapshot((), (), True)
    connection = None
    try:
        connection = sqlite3.connect(path, timeout=15)
        connection.row_factory = sqlite3.Row
        return _snapshot_from_connection(connection)
    except (sqlite3.Error, AuditChainError) as exc:
        raise GovernanceError("Governance records could not be verified.") from exc
    finally:
        if connection is not None:
            connection.close()
