"""Tests for approval, deployment authorization, and governance audit storage."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.hydraulic.governance import (
    GovernanceError,
    authorize_model_deployment,
    read_governance_snapshot,
    request_model_approval,
    review_model_approval,
)
from src.hydraulic.model_registry import (
    REGISTERED_MODEL_NAME,
    RegistrySnapshot,
    RegistryVersion,
    model_registry_audit_path,
)


def registry_snapshot(
    *,
    artifact_available: bool = True,
    registry_status: str = "READY",
) -> RegistrySnapshot:
    return RegistrySnapshot(
        model_name=REGISTERED_MODEL_NAME,
        tracking_uri="sqlite:///fixture",
        champion_version=None,
        latest_registered_version="1",
        versions=(
            RegistryVersion(
                version="1",
                model_family="random_forest",
                run_id="fixture-run",
                creation_timestamp="2026-11-30T12:00:00+00:00",
                registry_status=registry_status,
                lifecycle_status="Registered",
                artifact_source="runs:/fixture-run/model",
                artifact_available=artifact_available,
                artifact_status=(
                    "Model and evaluation artifacts available"
                    if artifact_available
                    else "Model artifact unavailable"
                ),
                comparison_id="fixture-comparison",
                artifact_sha256="fixture-sha256",
            ),
        ),
    )


class ModelGovernanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.registry_patch = patch(
            "src.hydraulic.governance.read_model_registry",
            return_value=registry_snapshot(),
        )
        self.registry_patch.start()
        self.addCleanup(self.registry_patch.stop)

    def _request(self, actor: str = "requester-account"):
        return request_model_approval(
            REGISTERED_MODEL_NAME,
            "1",
            "Review compatibility and held-out evaluation provenance.",
            actor=actor,
            project_root=self.root,
        )

    def test_creates_persisted_pending_request_and_audit_event(self) -> None:
        request = self._request()
        snapshot = read_governance_snapshot(project_root=self.root)

        self.assertEqual(request.status, "pending")
        self.assertEqual(request.requester, "requester-account")
        self.assertEqual(len(request.request_id), 32)
        self.assertEqual(len(snapshot.approval_requests), 1)
        self.assertEqual(snapshot.events[0]["action"], "approval_requested")
        self.assertEqual(snapshot.events[0]["approval_request_id"], request.request_id)
        self.assertEqual(snapshot.events[0]["previous_hash"], "")
        self.assertTrue(snapshot.events[0]["event_hash"])
        self.assertTrue(snapshot.audit_verified)

    def test_approves_pending_request_and_records_reviewer(self) -> None:
        request = self._request()
        result = review_model_approval(
            request.request_id,
            "approved",
            "Evidence and artifact metadata reviewed.",
            actor="reviewer-account",
            project_root=self.root,
        )
        snapshot = read_governance_snapshot(project_root=self.root)

        self.assertEqual(result.status, "approved")
        self.assertEqual(result.reviewer, "reviewer-account")
        self.assertEqual(result.comments, "Evidence and artifact metadata reviewed.")
        self.assertEqual(
            [event["action"] for event in snapshot.events],
            ["approval_requested", "approval_granted"],
        )
        self.assertEqual(
            snapshot.events[1]["previous_hash"],
            snapshot.events[0]["event_hash"],
        )
        self.assertNotEqual(
            snapshot.events[0]["event_id"],
            snapshot.events[1]["event_id"],
        )

    def test_rejects_pending_request_with_comments(self) -> None:
        request = self._request()
        result = review_model_approval(
            request.request_id,
            "rejected",
            "Insufficient evidence for this version.",
            actor="reviewer-account",
            project_root=self.root,
        )
        self.assertEqual(result.status, "rejected")
        self.assertEqual(result.comments, "Insufficient evidence for this version.")
        self.assertEqual(
            read_governance_snapshot(project_root=self.root).events[-1]["action"],
            "approval_rejected",
        )

    def test_prevents_self_review_and_invalid_state_transitions(self) -> None:
        request = self._request(actor="same-local-account")
        with self.assertRaisesRegex(GovernanceError, "own request"):
            review_model_approval(
                request.request_id,
                "approved",
                actor="same-local-account",
                project_root=self.root,
            )
        approved = review_model_approval(
            request.request_id,
            "approved",
            actor="independent-reviewer",
            project_root=self.root,
        )
        with self.assertRaisesRegex(GovernanceError, "Only pending"):
            review_model_approval(
                approved.request_id,
                "rejected",
                actor="another-reviewer",
                project_root=self.root,
            )
        self.assertEqual(
            len(read_governance_snapshot(project_root=self.root).events),
            2,
        )

    def test_rejects_malformed_requests_and_unregistered_versions(self) -> None:
        with self.assertRaisesRegex(GovernanceError, "positive integer"):
            request_model_approval(
                REGISTERED_MODEL_NAME,
                "1;DROP TABLE approval_requests",
                "Reason",
                actor="requester",
                project_root=self.root,
            )
        with self.assertRaisesRegex(GovernanceError, "Reason is required"):
            request_model_approval(
                REGISTERED_MODEL_NAME,
                "1",
                "   ",
                actor="requester",
                project_root=self.root,
            )
        with self.assertRaisesRegex(GovernanceError, "not present"):
            request_model_approval(
                REGISTERED_MODEL_NAME,
                "2",
                "Reason",
                actor="requester",
                project_root=self.root,
            )

    def test_denies_deployment_authorization_without_approval(self) -> None:
        result = authorize_model_deployment(
            REGISTERED_MODEL_NAME,
            "1",
            "Evaluate release authorization.",
            actor="operator-account",
            project_root=self.root,
        )
        snapshot = read_governance_snapshot(project_root=self.root)

        self.assertFalse(result.authorized)
        self.assertIn("No approved request", result.comments)
        self.assertEqual(
            snapshot.events[-1]["action"],
            "deployment_authorization_denied",
        )
        self.assertEqual(
            snapshot.events[-1]["authorization_id"],
            result.authorization_id,
        )

    def test_grants_deployment_authorization_only_after_approval(self) -> None:
        request = self._request()
        review_model_approval(
            request.request_id,
            "approved",
            "Approved for application-level authorization.",
            actor="reviewer-account",
            project_root=self.root,
        )
        result = authorize_model_deployment(
            REGISTERED_MODEL_NAME,
            "1",
            "Record authorization for a separately managed deployment.",
            actor="operator-account",
            project_root=self.root,
        )
        snapshot = read_governance_snapshot(project_root=self.root)

        self.assertTrue(result.authorized)
        self.assertEqual(result.approval_request_id, request.request_id)
        self.assertEqual(
            snapshot.events[-1]["action"],
            "deployment_authorization_granted",
        )
        self.assertIn("no deployment was performed", result.comments.lower())

    def test_denies_authorization_when_artifact_is_unavailable(self) -> None:
        request = self._request()
        review_model_approval(
            request.request_id,
            "approved",
            actor="reviewer-account",
            project_root=self.root,
        )
        with patch(
            "src.hydraulic.governance.read_model_registry",
            return_value=registry_snapshot(artifact_available=False),
        ):
            result = authorize_model_deployment(
                REGISTERED_MODEL_NAME,
                "1",
                "Check whether this version can be authorized.",
                actor="operator-account",
                project_root=self.root,
            )
        self.assertFalse(result.authorized)
        self.assertIn("artifact is missing", result.comments)

    def test_detects_tampered_event_and_approval_records(self) -> None:
        self._request()
        database = model_registry_audit_path(self.root)
        connection = sqlite3.connect(database)
        try:
            connection.execute(
                "UPDATE governance_events SET reason = 'tampered' WHERE sequence = 1"
            )
            connection.commit()
        finally:
            connection.close()
        with self.assertRaisesRegex(GovernanceError, "hash-chain"):
            read_governance_snapshot(project_root=self.root)

        with tempfile.TemporaryDirectory() as second_root:
            second = Path(second_root)
            with patch(
                "src.hydraulic.governance.read_model_registry",
                return_value=registry_snapshot(),
            ):
                approved_request = request_model_approval(
                    REGISTERED_MODEL_NAME,
                    "1",
                    "Original reason.",
                    actor="requester-account",
                    project_root=second,
                )
                review_model_approval(
                    approved_request.request_id,
                    "approved",
                    "Reviewed.",
                    actor="reviewer-account",
                    project_root=second,
                )
            connection = sqlite3.connect(model_registry_audit_path(second))
            try:
                connection.execute(
                    "UPDATE approval_requests SET reason = 'tampered' WHERE request_id = ?",
                    (approved_request.request_id,),
                )
                connection.commit()
            finally:
                connection.close()
            with self.assertRaisesRegex(GovernanceError, "does not match"):
                read_governance_snapshot(project_root=second)

    def test_missing_and_corrupted_database_handling(self) -> None:
        self.assertEqual(
            read_governance_snapshot(project_root=self.root).approval_requests,
            (),
        )
        database = model_registry_audit_path(self.root)
        database.parent.mkdir(parents=True, exist_ok=True)
        database.write_bytes(b"not a sqlite database")
        with self.assertRaisesRegex(GovernanceError, "could not be verified"):
            read_governance_snapshot(project_root=self.root)

if __name__ == "__main__":
    unittest.main()
