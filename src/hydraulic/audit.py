"""Shared hash-chained governance event storage."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import UTC, datetime
from typing import Any


class AuditChainError(RuntimeError):
    """Raised when an append-only event chain cannot be trusted or extended."""


EVENT_TABLE = "governance_events"
EVENT_FIELDS = (
    "sequence",
    "event_id",
    "timestamp_utc",
    "actor",
    "action",
    "model_name",
    "version",
    "reason",
    "comments",
    "approval_request_id",
    "authorization_id",
    "source_registry_sequence",
    "previous_hash",
)
ALLOWED_ACTIONS = {
    "approval_requested",
    "approval_granted",
    "approval_rejected",
    "deployment_authorization_granted",
    "deployment_authorization_denied",
    "promotion",
    "rollback",
}


def canonical_event_hash(event: dict[str, Any]) -> str:
    """Hash the canonical JSON representation of an event payload."""
    serialized = json.dumps(event, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def ensure_event_table(connection: sqlite3.Connection) -> None:
    """Create the governance event table inside the caller's transaction."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS governance_events (
            sequence INTEGER PRIMARY KEY,
            event_id TEXT NOT NULL UNIQUE,
            timestamp_utc TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            model_name TEXT NOT NULL,
            version TEXT NOT NULL,
            reason TEXT NOT NULL,
            comments TEXT NOT NULL,
            approval_request_id TEXT,
            authorization_id TEXT,
            source_registry_sequence INTEGER,
            previous_hash TEXT NOT NULL,
            event_hash TEXT NOT NULL UNIQUE
        )
        """
    )


def _row_to_event(row: tuple[Any, ...]) -> dict[str, Any]:
    return dict(zip(EVENT_FIELDS, row, strict=True))


def read_audit_events(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Read and verify the full governance event chain."""
    table = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (EVENT_TABLE,),
    ).fetchone()
    if table is None:
        return []

    rows = connection.execute(
        """
        SELECT sequence, event_id, timestamp_utc, actor, action, model_name,
               version, reason, comments, approval_request_id,
               authorization_id, source_registry_sequence, previous_hash,
               event_hash
        FROM governance_events
        ORDER BY sequence
        """
    ).fetchall()
    previous_hash = ""
    expected_sequence = 1
    verified = []
    for row in rows:
        event = _row_to_event(row[:-1])
        stored_hash = row[-1]
        try:
            valid_event_id = uuid.UUID(event["event_id"]).hex == event["event_id"]
        except (AttributeError, TypeError, ValueError):
            valid_event_id = False
        optional_fields_valid = all(
            event[field] is None or isinstance(event[field], str)
            for field in ("approval_request_id", "authorization_id")
        )
        source_sequence = event["source_registry_sequence"]
        source_sequence_valid = (
            source_sequence is None
            or (
                isinstance(source_sequence, int)
                and not isinstance(source_sequence, bool)
                and source_sequence > 0
            )
        )
        if (
            event["sequence"] != expected_sequence
            or event["previous_hash"] != previous_hash
            or not valid_event_id
            or event["action"] not in ALLOWED_ACTIONS
            or any(
                not isinstance(event[field], str) or not event[field].strip()
                for field in (
                    "timestamp_utc",
                    "actor",
                    "action",
                    "model_name",
                    "version",
                    "reason",
                )
            )
            or not isinstance(event["comments"], str)
            or not isinstance(event["previous_hash"], str)
            or not optional_fields_valid
            or not source_sequence_valid
            or canonical_event_hash(event) != stored_hash
        ):
            raise AuditChainError(
                "Governance audit history failed its hash-chain integrity check."
            )
        event["event_hash"] = stored_hash
        verified.append(event)
        previous_hash = stored_hash
        expected_sequence += 1
    return verified


def append_governance_event(
    connection: sqlite3.Connection,
    *,
    actor: str,
    action: str,
    model_name: str,
    version: str,
    reason: str,
    comments: str = "",
    approval_request_id: str | None = None,
    authorization_id: str | None = None,
    source_registry_sequence: int | None = None,
) -> dict[str, Any]:
    """Append one event; callers must include this in their transaction."""
    if action not in ALLOWED_ACTIONS:
        raise AuditChainError("Governance event action is not supported.")
    if not all(
        isinstance(value, str) and value.strip()
        for value in (actor, model_name, version, reason)
    ):
        raise AuditChainError(
            "Governance events require an actor, model, version, and reason."
        )
    if source_registry_sequence is not None and source_registry_sequence < 1:
        raise AuditChainError("Registry source sequence must be positive.")
    ensure_event_table(connection)
    verified = read_audit_events(connection)
    previous_hash = verified[-1]["event_hash"] if verified else ""
    event = {
        "sequence": (verified[-1]["sequence"] + 1) if verified else 1,
        "event_id": uuid.uuid4().hex,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "actor": actor,
        "action": action,
        "model_name": model_name,
        "version": version,
        "reason": reason,
        "comments": comments,
        "approval_request_id": approval_request_id,
        "authorization_id": authorization_id,
        "source_registry_sequence": source_registry_sequence,
        "previous_hash": previous_hash,
    }
    event_hash = canonical_event_hash(event)
    connection.execute(
        """
        INSERT INTO governance_events (
            sequence, event_id, timestamp_utc, actor, action, model_name,
            version, reason, comments, approval_request_id, authorization_id,
            source_registry_sequence, previous_hash, event_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event["sequence"],
            event["event_id"],
            event["timestamp_utc"],
            event["actor"],
            event["action"],
            event["model_name"],
            event["version"],
            event["reason"],
            event["comments"],
            event["approval_request_id"],
            event["authorization_id"],
            event["source_registry_sequence"],
            event["previous_hash"],
            event_hash,
        ),
    )
    event["event_hash"] = event_hash
    return event
